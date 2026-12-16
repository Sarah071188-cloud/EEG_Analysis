"""Rank and select classification features."""

from machine_learning.ml_splits import splits as make_splits
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.metrics import (
    balanced_accuracy_score,
    matthews_corrcoef,
    f1_score,
    accuracy_score,
)
from sklearn.preprocessing import StandardScaler
from machine_learning.ml_models import estimator, candidates


def select(X, y, g, c, seed, grouped=True):
    """Rank features and select a subset using training partitions."""
    p = X.shape[1]
    cap = min(p, c["top"])
    method = c["method"]
    if method == "None":
        return np.arange(p), [], []
    splits = make_splits(
        X,
        y,
        g,
        grouped,
        "LOSO" if grouped else c.get("inner_validation", "K-fold"),
        c.get("inner_k", 3),
        c.get("inner_test", 0.3),
        seed,
        c.get("stratified", True),
    )
    ranks = []
    hits = []
    values = []
    details = []
    for fold, (a, b) in enumerate(splits):
        rf = lambda: RandomForestClassifier(
            n_estimators=c["trees"], random_state=seed, n_jobs=c.get("workers", 1)
        )
        m = (
            rf().fit(X[a], y[a])
            if method not in ("Mutual information", "mRMR")
            else None
        )
        if method == "RF permutation":
            imp = permutation_importance(
                m,
                X[b],
                y[b],
                scoring="balanced_accuracy",
                n_repeats=c.get("permutation_repeats", 5),
                random_state=seed,
            ).importances_mean
        elif method in ("Mutual information", "mRMR"):
            imp = mutual_info_classif(X[a], y[a], random_state=seed)
        else:
            imp = m.feature_importances_
        order = np.argsort(-imp, kind="stable")
        if method == "mRMR":
            corr = np.nan_to_num(np.abs(np.corrcoef(X[a], rowvar=False)), nan=0)
            corr = np.atleast_2d(corr)
            chosen = []
            remaining = list(order)
            relevance = imp / max(imp.max(), 1e-12)
            while remaining:
                j = max(
                    remaining,
                    key=lambda j: relevance[j]
                    - (np.mean(corr[j, chosen]) if chosen else 0),
                )
                chosen.append(j)
                remaining.remove(j)
            order = np.array(chosen)

        def evaluate(cols):
            name = c.get("selection_model", "RF")
            cfg = dict(c, tuning="Fixed", rf_trees=c["trees"])
            param = candidates(name, cfg)[0]
            sc = StandardScaler().fit(X[a][:, cols])
            model = estimator(name, param, cfg, seed).fit(
                sc.transform(X[a][:, cols]), y[a]
            )
            pred = model.predict(sc.transform(X[b][:, cols]))
            metric = {
                "Balanced accuracy": balanced_accuracy_score,
                "MCC": matthews_corrcoef,
                "F1": lambda y, p: f1_score(y, p, pos_label=2, zero_division=0),
                "Accuracy": accuracy_score,
            }[c.get("selection_metric", "Balanced accuracy")]
            return metric(y[b], pred)

        if method == "Sequential forward":
            chosen = []
            remaining = list(range(p))
            while remaining and len(chosen) < cap:
                j = max(remaining, key=lambda j: evaluate(chosen + [j]))
                chosen.append(j)
                remaining.remove(j)
            order = np.array(chosen + remaining)
        scores = (
            [evaluate(order[:n]) for n in range(1, cap + 1)]
            if c["subset"]
            else [0] * cap
        )
        n = int(np.argmax(scores)) + 1 if c["subset"] else cap
        rank = np.empty(p)
        rank[order] = np.arange(1, p + 1)
        hit = np.isin(np.arange(p), order[:n])
        ranks.append(rank)
        hits.append(hit)
        values.append(imp)
        for j in range(p):
            details.append(
                dict(
                    InnerFold=fold + 1,
                    FeatureIndex=j,
                    Rank=rank[j],
                    Selected=bool(hit[j]),
                    Importance=imp[j],
                    BestSubset=n,
                    ValidationScore=scores[n - 1] if c["subset"] else np.nan,
                )
            )
    r = np.mean(ranks, axis=0)
    f = np.mean(hits, axis=0)
    v = np.mean(values, axis=0)
    score = c["weight"] * f + (1 - c["weight"]) * (1 - (r - 1) / max(1, p - 1))
    mode = c["consensus"]
    order = (
        np.lexsort((r, -f))
        if mode == "Frequency"
        else (
            np.argsort(r)
            if mode == "Mean rank"
            else np.argsort(-v) if mode == "Mean importance" else np.argsort(-score)
        )
    )
    size = min(cap, max(1, int(np.median([sum(h) for h in hits]))))
    ix = (
        order[f[order] >= c["threshold"]][:size]
        if mode == "Frequency"
        else order[:size]
    )
    if not len(ix):
        raise ValueError(
            "No features meet consensus threshold; lower threshold explicitly."
        )
    return (
        ix,
        details,
        [
            dict(
                FeatureIndex=j,
                MeanRank=r[j],
                Frequency=f[j],
                MeanImportance=v[j],
                Hybrid=score[j],
                Selected=j in ix,
            )
            for j in range(p)
        ],
    )

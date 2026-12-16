"""Coordinate machine-learning evaluation and reporting."""

from datetime import datetime
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

from machine_learning.ml_data import KEY, metrics
from machine_learning.ml_models import balance, candidates, estimator
from machine_learning.ml_selection import select
from machine_learning.ml_splits import splits


def iqr(x):
    return x.quantile(0.75) - x.quantile(0.25)


def run(wide, counts, root, selections, c, log=print, cancel=None, output=None):
    """Coordinate machine-learning evaluation and reporting."""
    if c["balance"] == "Class weighting" and any(
        m in c["models"] for m in ("KNN", "LDA")
    ):
        raise ValueError("Class weighting unsupported for KNN/LDA")
    if wide.empty:
        raise ValueError("No complete trials")
    out = (
        Path(output)
        if output is not None
        else Path(root) / "ML_Results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    out.mkdir(parents=True, exist_ok=output is not None)
    (out / "Configuration.json").write_text(
        json.dumps(dict(settings=c, selections=selections), indent=2)
    )
    counts.to_csv(out / "TrialCounts.csv")
    if "eligibility" in counts.attrs:
        counts.attrs["eligibility"].to_csv(out / "Eligibility.csv")
    wide.to_csv(out / "FeatureMatrix.csv", index=False)
    names = wide.drop(columns=KEY).columns.to_numpy()
    X = wide[names].to_numpy()
    y = wide.Condition.to_numpy()
    g = wide.Subject.to_numpy()
    rows = []
    pred = []
    audit = []
    rank = []
    cons = []
    tune = []
    membership = []
    bal = []
    errors = []

    def check(a, label, job):
        n1 = int(sum(y[a] == 1))
        n2 = int(sum(y[a] == 2))
        ns = len(set(g[a]))
        status = (
            "Limited"
            if min(n1, n2) < c["warn_trials"]
            or ns < c["warn_subjects"]
            and c["scope"] != "Within"
            else "OK"
        )
        audit.append(
            dict(
                Job=job,
                Stage=label,
                Subjects=ns,
                External=n1,
                Internal=n2,
                Status=status,
            )
        )
        log(f"{job} {label}: {ns} subjects, external={n1}, internal={n2} [{status}]")
        if min(n1, n2) < 1:
            raise ValueError(label + " lacks a class")

    jobs = []
    if c["scope"] == "Within":
        for s in np.unique(g):
            idx = np.flatnonzero(g == s)
            try:
                if min(sum(y[idx] == 1), sum(y[idx] == 2)) < c.get("min_trials", 10):
                    raise ValueError("Below minimum trials per condition")
                for f, (a, b) in enumerate(
                    splits(
                        X[idx],
                        y[idx],
                        g[idx],
                        False,
                        c["validation"],
                        c["k"],
                        c["test"],
                        c["seed"],
                        c.get("stratified", True),
                    )
                ):
                    jobs.append(
                        ("Within", 0, f"{s}-{f+1}", idx[a], np.array([], int), idx[b])
                    )
            except ValueError as e:
                errors.append(dict(Job=str(s), Error=str(e)))
    else:
        for strategy in c["strategies"]:
            for rep in range(c["repeats"] if strategy == "A" else 1):
                for f, (dev, te) in enumerate(LeaveOneGroupOut().split(X, y, g)):
                    try:
                        if strategy == "A":
                            a, b = next(
                                splits(
                                    X[dev],
                                    y[dev],
                                    g[dev],
                                    True,
                                    "Hold-out",
                                    2,
                                    c["split"],
                                    c["seed"] + rep,
                                    c.get("stratified", True),
                                )
                            )
                            tr, mid = dev[a], dev[b]
                        else:
                            tr, mid = dev, np.array([], int)
                        jobs.append((strategy, rep, f"{g[te][0]}", tr, mid, te))
                    except ValueError as e:
                        errors.append(dict(Job=f"{strategy}-{f}", Error=str(e)))
    for number, (strategy, rep, fold, tr, mid, te) in enumerate(jobs, 1):
        if cancel is not None and cancel.is_set():
            break
        log(f"Fold {number}/{len(jobs)}: {strategy} {fold}")
        job = f"{strategy}-{rep}-{fold}"
        seed = c["seed"] + rep
        grouped = strategy != "Within"
        try:
            assert not (
                set(tr) & set(te) or set(tr) & set(mid) or set(mid) & set(te)
            ), "Trial overlap"
            if grouped:
                assert not (
                    set(g[tr]) & set(g[te])
                    or set(g[tr]) & set(g[mid])
                    or set(g[mid]) & set(g[te])
                ), "Subject overlap"
            check(tr, "Training", job)
            check(te, "Outer test", job)
            if len(mid):
                check(mid, "Intermediate test", job)
            if grouped and c["method"] != "None" and len(set(g[tr])) < 2:
                raise ValueError(
                    "At least two training subjects required for inner LOSO"
                )
            for role, idx in [("Train", tr), ("Intermediate", mid), ("Outer", te)]:
                z = wide.iloc[idx][KEY].copy()
                z["Job"] = job
                z["Role"] = role
                membership.append(z)
            log(job + " Feature selection")
            ix, rr, cc = select(X[tr], y[tr], g[tr], c, seed, grouped)
            rank.extend(
                dict(Job=job, Feature=names[r["FeatureIndex"]], **r) for r in rr
            )
            cons.extend(
                dict(Job=job, Feature=names[r["FeatureIndex"]], **r) for r in cc
            )
            cv = []
            if c["tuning"] != "Fixed":
                log(job + " Preparing nested tuning folds")
                for a, b in splits(
                    X[tr],
                    y[tr],
                    g[tr],
                    grouped,
                    c.get("tune_validation", c["validation"]),
                    c.get("tune_k", c["k"]),
                    c.get("tune_test", c["test"]),
                    seed,
                    c.get("stratified", True),
                ):
                    check(tr[a], "Tuning train", job)
                    check(tr[b], "Tuning validation", job)
                    if grouped and len(set(g[tr[a]])) < 2 and c["method"] != "None":
                        raise ValueError(
                            "Nested tuning needs >=2 subjects in each tuning-training partition; reduce K/holdout or use fixed parameters"
                        )
                    j, _, _ = select(X[tr[a]], y[tr[a]], g[tr[a]], c, seed, grouped)
                    sc = StandardScaler().fit(X[tr[a]][:, j])
                    cv.append(
                        (
                            sc.transform(X[tr[a]][:, j]),
                            y[tr[a]],
                            sc.transform(X[tr[b]][:, j]),
                            y[tr[b]],
                            g[tr[b]],
                        )
                    )
            scaler = StandardScaler().fit(X[tr][:, ix])
            xx = scaler.transform(X[tr][:, ix])
            yy = y[tr]
            bx = by = None
            for name in c["models"]:
                if cancel is not None and cancel.is_set():
                    break
                log(job + " Classifier: " + name)
                try:
                    weighted = c["balance"] == "Class weighting" and name in (
                        "SVM",
                        "RF",
                        "LR",
                    )
                    options = candidates(name, c)
                    scores = []
                    for param in options:
                        if name == "KNN" and param["n_neighbors"] > min(
                            [len(yy)] + [len(a) for a, b, d, e, h in cv]
                        ):
                            continue
                        vals = []
                        for a, b, d, e, h in cv:
                            m = estimator(name, param, c, seed, False).fit(a, b)
                            p = m.predict(d)
                            vals.extend(
                                balanced_accuracy_score(e[h == s], p[h == s])
                                for s in np.unique(h)
                            )
                        score = float(np.mean(vals)) if vals else 0.0
                        scores.append((score, param))
                        tune.append(
                            dict(
                                Job=job,
                                Model=name,
                                Parameters=str(param),
                                Score=score if vals else np.nan,
                            )
                        )
                    if not scores:
                        raise ValueError("No feasible classifier parameters")
                    best, param = max(scores, key=lambda x: x[0])
                    if bx is None:
                        bx, by, msg = balance(xx, yy, c, seed)
                        log(job + " " + msg)
                        bal.append(
                            dict(
                                Job=job,
                                BeforeExternal=int(sum(yy == 1)),
                                BeforeInternal=int(sum(yy == 2)),
                                AfterExternal=int(sum(by == 1)),
                                AfterInternal=int(sum(by == 2)),
                                Method=msg,
                            )
                        )
                    m = estimator(name, param, c, seed, weighted).fit(bx, by)
                    if c["save_models"]:
                        joblib.dump(
                            dict(
                                model=m,
                                scaler=scaler,
                                features=names[ix],
                                parameters=param,
                            ),
                            out / f"{job}_{name}.joblib",
                        )
                    for role, idx in [("Intermediate", mid), ("Outer", te)]:
                        for s in np.unique(g[idx]):
                            a = idx[g[idx] == s]
                            z = scaler.transform(X[a][:, ix])
                            p = m.predict(z)
                            score = (
                                m.decision_function(z)
                                if name == "SVM"
                                else m.predict_proba(z)[:, list(m.classes_).index(2)]
                            )
                            rows.append(
                                dict(
                                    Job=job,
                                    Strategy=strategy,
                                    Repeat=rep,
                                    Role=role,
                                    Subject=s,
                                    Model=name,
                                    NFeatures=len(ix),
                                    TrainN=len(tr),
                                    TestN=len(a),
                                    AUC=(
                                        roc_auc_score(y[a] == 2, score)
                                        if len(set(y[a])) == 2
                                        else np.nan
                                    ),
                                    **metrics(y[a], p),
                                )
                            )
                            d = wide.iloc[a][KEY].copy()
                            d["Job"] = job
                            d["Strategy"] = strategy
                            d["Repeat"] = rep
                            d["Role"] = role
                            d["Model"] = name
                            d["Prediction"] = p
                            d["Score"] = score
                            pred.append(d)
                except Exception as e:
                    errors.append(dict(Job=job, Model=name, Error=str(e)))
                    log(f"{job} {name}: {e}")
        except Exception as e:
            errors.append(dict(Job=job, Error=str(e)))
            log(f"Skipped {job}: {e}")
        for filename, data in [
            ("FoldMetrics", rows),
            ("Errors", errors),
            ("DataAudit", audit),
        ]:
            pd.DataFrame(data).to_csv(out / (filename + ".csv"), index=False)
        if pred:
            pd.concat(pred).to_csv(out / "Predictions.csv", index=False)
    for filename, data in [
        ("FoldMetrics", rows),
        ("DataAudit", audit),
        ("FeatureRanking", rank),
        ("Consensus", cons),
        ("Hyperparameters", tune),
        ("Balancing", bal),
        ("Errors", errors),
    ]:
        pd.DataFrame(data).to_csv(out / (filename + ".csv"), index=False)
    if membership:
        pd.concat(membership).to_csv(out / "SplitMembership.csv", index=False)
    if cancel is not None and cancel.is_set():
        (out / "Cancelled.txt").write_text(
            "Stopped cooperatively; partial results only."
        )
    if not pred and cancel is not None and cancel.is_set():
        return out
    if not pred:
        raise ValueError(f"No successful predictions. See {out}/Errors.csv")
    p = pd.concat(pred)
    p.to_csv(out / "Predictions.csv", index=False)
    r = pd.DataFrame(rows)
    cols = [
        "Accuracy",
        "BalancedAccuracy",
        "MCC",
        "F1",
        "Sensitivity",
        "Specificity",
        "AUC",
    ]
    per = r.groupby(["Strategy", "Role", "Model", "Subject"])[cols].mean().reset_index()
    per.to_csv(out / "SubjectMetrics.csv", index=False)
    per.groupby(["Strategy", "Role", "Model"])[cols].agg(
        ["mean", "std", "median", "count", iqr]
    ).to_csv(out / "Summary_EqualSubjectWeight.csv")
    pd.DataFrame(
        [
            dict(Strategy=a, Role=b, Model=m, **metrics(z.Condition, z.Prediction))
            for (a, b, m), z in p.groupby(["Strategy", "Role", "Model"])
        ]
    ).to_csv(out / "Summary_PooledTrials.csv", index=False)
    from machine_learning.ml_visualization import plots

    plots(out, per, p, pd.DataFrame(cons), pd.DataFrame(bal), c)
    if cancel is not None and cancel.is_set():
        log("Cancelled: partial results only")
    log(f"Finished: {out}; {len(errors)} errors/skips")
    return out

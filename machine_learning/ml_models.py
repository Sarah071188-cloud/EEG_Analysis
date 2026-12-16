"""Construct classifiers and balance training data."""

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import ParameterGrid


def estimator(name, param, c, seed, weighted=False):
    """Construct the requested classifier with its selected settings."""
    w = "balanced" if weighted else None
    if name == "SVM":
        m = SVC(class_weight=w, **param)
    elif name == "RF":
        m = RandomForestClassifier(
            n_estimators=c.get("rf_trees", c["trees"]),
            random_state=seed,
            n_jobs=c.get("workers", 1),
            class_weight=w,
            **param,
        )
    elif name == "LDA":
        m = LinearDiscriminantAnalysis(**param)
    elif name == "LR":
        param = dict(param)
        penalty = param.pop("penalty", "l2")
        param.update(solver="saga", l1_ratio=1.0 if penalty == "l1" else 0.0)
        m = LogisticRegression(
            class_weight=w, max_iter=5000, random_state=seed, **param
        )
    else:
        m = KNeighborsClassifier(**param)
    return m


def candidates(name, c):
    """Build candidate classifier hyperparameter settings."""
    base = {
        "LDA": dict(solver="lsqr", shrinkage="auto"),
        "LR": dict(C=1, solver="liblinear", penalty="l2"),
        "SVM": dict(C=1, kernel="rbf", gamma="scale"),
        "RF": dict(max_features="sqrt", max_depth=None),
        "KNN": dict(n_neighbors=c["neighbors"], weights="uniform"),
    }[name]
    base.update(
        {
            "SVM": dict(
                C=c.get("svm_c", 1),
                kernel=c.get("svm_kernel", "rbf"),
                gamma=c.get("svm_gamma", "scale"),
            ),
            "RF": dict(
                max_depth=c.get("rf_depth"),
                max_features=(
                    None
                    if c.get("rf_features") == "All"
                    else c.get("rf_features", "sqrt")
                ),
            ),
            "KNN": dict(
                metric=c.get("knn_metric", "euclidean"),
                weights=c.get("knn_weights", "uniform"),
            ),
            "LDA": (
                dict(solver="svd", shrinkage=None)
                if c.get("lda_mode") == "Standard"
                else {}
            ),
            "LR": dict(C=c.get("lr_c", 1), penalty=c.get("lr_penalty", "l2")),
        }[name]
    )
    if c["tuning"] == "Fixed":
        return [base]
    grid = {
        "LDA": dict(solver=["lsqr"], shrinkage=[None, "auto", 0.1, 0.5]),
        "LR": dict(C=[0.1, 1, 10], solver=["liblinear"], penalty=["l1", "l2"]),
        "SVM": dict(C=[0.1, 1, 10], kernel=["rbf", "linear"], gamma=["scale"]),
        "RF": dict(max_features=["sqrt", 0.5], max_depth=[None, 5]),
        "KNN": dict(
            n_neighbors=sorted(set([3, 5, 7, c["neighbors"]])),
            weights=["uniform", "distance"],
        ),
    }[name]
    options = list(ParameterGrid(grid))
    if c["tuning"] == "Randomized":
        rng = np.random.default_rng(c["seed"])
        options = [
            options[i]
            for i in rng.choice(
                len(options), min(len(options), c.get("iterations", 10)), replace=False
            )
        ]
    return options


def balance(X, y, c, seed):
    """Apply the selected training-data balancing method."""
    if c["balance"] in ("None", "Class weighting"):
        return X, y, "No resampling requested"
    from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN, RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.combine import SMOTETomek

    method = c["balance"]
    n = min(np.sum(y == 1), np.sum(y == 2))
    ratio = n / max(np.sum(y == 1), np.sum(y == 2))
    target = c["ratio"]
    if method in ("None", "Class weighting") or ratio >= target:
        return X, y, "No resampling needed or requested"
    k = min(c["smote_k"], n - 1)
    if method in ("SMOTE", "Borderline-SMOTE", "ADASYN", "SMOTE-Tomek") and k < 1:
        raise ValueError("Synthetic sampling needs >=2 minority trials")
    kw = dict(random_state=seed, sampling_strategy=target)
    sampler = {
        "SMOTE": lambda: SMOTE(k_neighbors=k, **kw),
        "Borderline-SMOTE": lambda: BorderlineSMOTE(k_neighbors=k, **kw),
        "ADASYN": lambda: ADASYN(n_neighbors=k, **kw),
        "Random oversampling": lambda: RandomOverSampler(**kw),
        "Random undersampling": lambda: RandomUnderSampler(**kw),
        "SMOTE-Tomek": lambda: SMOTETomek(
            smote=SMOTE(k_neighbors=k, **kw), random_state=seed
        ),
    }[method]()
    a, b = sampler.fit_resample(X, y)
    return (
        a,
        b,
        f'{method}; effective synthetic neighbors={k if method not in ("Random oversampling","Random undersampling") else "NA"}',
    )

"""Split trials or entire subjects; never silently fall back."""

import numpy as np
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    ShuffleSplit,
    StratifiedShuffleSplit,
    GroupKFold,
    StratifiedGroupKFold,
    GroupShuffleSplit,
    LeaveOneGroupOut,
)


def splits(X, y, g, grouped, mode, k, test, seed, strat=True):
    """Generate validation partitions using the selected splitting strategy."""
    if mode == "LOSO":
        iterator = LeaveOneGroupOut().split(X, y, g)
    elif grouped and mode == "K-fold":
        cls = StratifiedGroupKFold if strat else GroupKFold
        iterator = cls(n_splits=k, shuffle=True, random_state=seed).split(X, y, g)
    elif grouped:
        candidates = GroupShuffleSplit(
            128 if strat else 1, test_size=test, random_state=seed
        ).split(X, y, g)
        valid = [(a, b) for a, b in candidates if len(set(y[a])) == len(set(y[b])) == 2]
        if not valid:
            raise ValueError("No feasible group hold-out with both classes")
        a, b = min(
            valid,
            key=lambda ab: sum(abs(np.mean(y[z] == 2) - np.mean(y == 2)) for z in ab),
        )
        iterator = [(a, b)]
    elif mode == "K-fold":
        if strat and min(np.sum(y == 1), np.sum(y == 2)) < k:
            raise ValueError("Too few trials per class for stratified folds")
        iterator = (StratifiedKFold if strat else KFold)(
            k, shuffle=True, random_state=seed
        ).split(X, y)
    else:
        iterator = (StratifiedShuffleSplit if strat else ShuffleSplit)(
            1, test_size=test, random_state=seed
        ).split(X, y)
    for a, b in iterator:
        if len(set(y[a])) != 2 or len(set(y[b])) != 2:
            raise ValueError("Split lacks both classes")
        if grouped and set(g[a]) & set(g[b]):
            raise AssertionError("Subject leakage")
        yield a, b

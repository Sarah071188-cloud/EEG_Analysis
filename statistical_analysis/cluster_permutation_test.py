"""Perform cluster-based permutation testing."""

import numpy as np
from scipy import stats, ndimage


def cluster_test(
    a,
    b,
    paired=False,
    statistic="independent",
    permutations=5000,
    alpha=0.05,
    seed=42,
    valid=None,
    progress=None,
):
    """Two-sided max absolute cluster mass; 1D or 2D nearest-neighbor adjacency.
    Paired exchangeability is independent of the chosen t-statistic.
    Unpaired mode assumes exchangeable trials; do not use for confounded sessions.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape[1:] != b.shape[1:] or a.ndim not in (2, 3) or min(len(a), len(b)) < 2:
        raise ValueError("Invalid observation arrays")
    if paired and a.shape != b.shape:
        raise ValueError("Matched observations required")
    if statistic not in ("independent", "paired") or (
        statistic == "paired" and not paired
    ):
        raise ValueError("Invalid statistic")
    valid = np.ones(a.shape[1:], bool) if valid is None else np.asarray(valid, bool)
    if valid.shape != a.shape[1:]:
        raise ValueError("Invalid mask")
    a = np.where(valid, a, 0)
    b = np.where(valid, b, 0)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite data")
    df = len(a) - 1 if statistic == "paired" else len(a) + len(b) - 2
    threshold = stats.t.ppf(1 - alpha / 2, df)

    def t(x, y):
        if statistic == "paired":
            z = x - y
            num = z.mean(0)
            den = z.std(0, ddof=1) / np.sqrt(len(z))
        else:
            num = x.mean(0) - y.mean(0)
            var = (
                (len(x) - 1) * x.var(0, ddof=1) + (len(y) - 1) * y.var(0, ddof=1)
            ) / df
            den = np.sqrt(var * (1 / len(x) + 1 / len(y)))
        return np.divide(num, den, out=np.zeros_like(num), where=den > 0)

    def clusters(v):
        result = []
        for sign in (1, -1):
            labels, n = ndimage.label((sign * v > threshold) & valid)
            masses = np.bincount(
                labels.ravel(), weights=(sign * v).ravel(), minlength=n + 1
            )
            result.extend(
                (labels == i, float(masses[i]), sign) for i in range(1, n + 1)
            )
        return result

    observed = t(a, b)
    found = clusters(observed)
    rng = np.random.default_rng(seed)
    null = np.zeros(permutations)
    pool = np.concatenate((a, b))
    if progress:
        progress(0, permutations)
    for i in range(permutations):
        if paired:
            swap = (
                rng.integers(0, 2, len(a))
                .astype(bool)
                .reshape((-1,) + (1,) * (a.ndim - 1))
            )
            x, y = np.where(swap, b, a), np.where(swap, a, b)
        else:
            order = rng.permutation(len(pool))
            x, y = pool[order[: len(a)]], pool[order[len(a) :]]
        null[i] = max((mass for _, mass, _ in clusters(t(x, y))), default=0)
        if progress and (
            (i + 1) % max(1, permutations // 100) == 0 or i + 1 == permutations
        ):
            progress(i + 1, permutations)
    p = np.ones_like(observed)
    ids = np.zeros_like(observed, dtype=int)
    records = []
    for i, (mask, mass, sign) in enumerate(found, 1):
        prob = (1 + np.count_nonzero(null >= mass)) / (permutations + 1)
        p[mask] = prob
        ids[mask] = i
        records.append(dict(cluster=i, mass=mass, sign=sign, p=prob))
    return dict(
        t=observed,
        p=p,
        cluster_ids=ids,
        null=null,
        records=records,
        threshold=threshold,
    )

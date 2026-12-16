"""Trial-level classification; no subject overlap in across-subject evaluation."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)

NETWORKS = ["FPCN", "DMN", "DAN", "VAN"]
BANDS = {
    "HFA": ["HFA"],
    "FFT": ["Theta", "Alpha", "Beta", "LowGamma50"],
    "IRASA": ["Theta", "Alpha", "Beta"],
    "Morlet": ["Theta", "Alpha", "Beta", "LowGamma50", "LowGamma75", "HighGamma"],
}
CONFIG = [
    "PowerType",
    "Method",
    "HFABaseline",
    "MorletBaseline",
    "ConditionMode",
    "Replacement",
    "TimeStart",
    "TimeEnd",
]
KEY = ["Subject", "Condition", "Trial"]


def load(path):
    """Load and prepare trial-level classification features."""
    d = pd.read_csv(path) if str(path).lower().endswith(".csv") else pd.read_excel(path)
    if "Trial" not in d:
        raise ValueError("Select trial-level feature workbook")
    if "Site" in d and d.groupby("Subject").Site.nunique().gt(1).any():
        raise ValueError("Subject identifiers must be unique across sites")
    for c in CONFIG:
        d[c] = d[c].fillna("").astype(str)
    d["Condition"] = pd.to_numeric(d.Condition, errors="raise")
    d["Power"] = pd.to_numeric(d.Power, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    return d


def configurations(d, a):
    """List available feature configurations for an analysis."""
    return sorted(set(map(tuple, d.loc[d.Analysis.eq(a), CONFIG].to_numpy())))


def prepare(d, selections, networks=NETWORKS):
    """Build trial-level classification features for selected networks."""
    if (
        not networks
        or len(set(networks)) != len(networks)
        or not set(networks) <= set(NETWORKS)
    ):
        raise ValueError("Invalid networks")
    if tuple(selections) not in [(a,) for a in BANDS] + [
        ("HFA", a) for a in BANDS if a != "HFA"
    ]:
        raise ValueError("Choose one analysis or HFA plus one other analysis.")
    blocks = []
    original = set()
    before = []
    shared = {
        tuple(
            c[CONFIG.index(k)] for k in ["HFABaseline", "ConditionMode", "Replacement"]
        )
        for c in selections.values()
    }
    if len(shared) != 1:
        raise ValueError(
            "Select matching HFA baseline, condition mode and replacement across analyses."
        )
    for a, c in selections.items():
        s = d[
            d.Analysis.eq(a) & d.Network.isin(NETWORKS) & d.Condition.isin([1, 2])
        ].copy()
        for k, v in zip(CONFIG, c):
            s = s[s[k].eq(v)]
        original.update(s.Subject.unique())
        before.append(s[KEY].drop_duplicates())
        if s.duplicated(KEY + ["ElectrodeIndex", "Network", "Frequency"]).any():
            raise ValueError("Duplicate electrode features: " + a)
        p = (
            s.groupby(KEY + ["Network", "Frequency"])
            .Power.mean()
            .unstack(["Network", "Frequency"])
        )
        p = p.reindex(
            columns=pd.MultiIndex.from_product(
                [networks, BANDS[a]], names=["Network", "Frequency"]
            )
        )
        p.columns = [f"{a}_{n}_{f}" for n, f in p.columns]
        blocks.append(p)
    wide = pd.concat(blocks, axis=1, join="inner").dropna().reset_index()
    eligible = wide.groupby("Subject").Condition.nunique()
    wide = wide[wide.Subject.isin(eligible[eligible == 2].index)].reset_index(drop=True)
    counts = (
        wide.groupby(["Subject", "Condition"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[1, 2], fill_value=0)
    )
    raw = (
        pd.concat(before)
        .drop_duplicates()
        .groupby(["Subject", "Condition"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[1, 2], fill_value=0)
    )
    counts.attrs["eligibility"] = (
        raw.rename(columns={1: "OriginalExternal", 2: "OriginalInternal"})
        .join(counts.rename(columns={1: "RetainedExternal", 2: "RetainedInternal"}))
        .fillna(0)
        .assign(
            Status=lambda z: np.where(
                (z.RetainedExternal > 0) & (z.RetainedInternal > 0),
                "Eligible",
                "Excluded: incomplete network/features or missing condition",
            )
        )
    )
    return wide, counts


def metrics(y, p):
    """Compute classification performance measures."""
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[1, 2]).ravel()
    return dict(
        Accuracy=accuracy_score(y, p),
        BalancedAccuracy=balanced_accuracy_score(y, p),
        MCC=matthews_corrcoef(y, p),
        F1=f1_score(y, p, pos_label=2, zero_division=0),
        Sensitivity=tp / (tp + fn),
        Specificity=tn / (tn + fp),
        TN=int(tn),
        FP=int(fp),
        FN=int(fn),
        TP=int(tp),
    )

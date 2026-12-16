"""Independent network experiments with optional matched trial cohorts."""

from itertools import combinations
from machine_learning.ml_data import NETWORKS, KEY, prepare
from machine_learning.ml_analysis import run
from pathlib import Path
from datetime import datetime
import pandas as pd
import json

COMBINATIONS = ["_".join(x) for n in range(1, 5) for x in combinations(NETWORKS, n)]


def prepare_networks(data, selections, names, common=False, subjects=None):
    """Prepare eligible datasets for selected network combinations."""
    if not names or not set(names) <= set(COMBINATIONS):
        raise ValueError("Select valid network combinations")
    datasets = {}
    for name in names:
        w, c = prepare(data, selections, name.split("_"))
        if subjects:
            w = w[w.Subject.astype(str).isin(subjects)]
        datasets[name] = (w, c)
    if common:
        keys = None
        for w, c in datasets.values():
            idx = pd.MultiIndex.from_frame(w[KEY])
            keys = idx if keys is None else keys.intersection(idx)
        datasets = {
            n: (w[pd.MultiIndex.from_frame(w[KEY]).isin(keys)], c)
            for n, (w, c) in datasets.items()
        }
    for n, (w, c) in datasets.items():
        valid = w.groupby("Subject").Condition.nunique()
        w = (
            w[w.Subject.isin(valid[valid == 2].index)]
            .sort_values(KEY)
            .reset_index(drop=True)
        )
        counts = (
            w.groupby(["Subject", "Condition"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=[1, 2], fill_value=0)
        )
        audit = c.attrs["eligibility"].copy()
        audit = (
            audit.drop(columns=["RetainedExternal", "RetainedInternal", "Status"])
            .join(counts.rename(columns={1: "RetainedExternal", 2: "RetainedInternal"}))
            .fillna(0)
        )
        audit["Status"] = [
            (
                "Eligible"
                if a > 0 and b > 0
                else "Excluded: incomplete features or cohort restriction"
            )
            for a, b in zip(audit.RetainedExternal, audit.RetainedInternal)
        ]
        counts.attrs["eligibility"] = audit
        datasets[n] = (w, counts)
    return datasets


def run_networks(datasets, root, selections, c, log=print, cancel=None):
    """Evaluate selected network combinations and export comparisons."""
    out = Path(root) / "ML_Results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    (out / "Configuration.json").write_text(
        json.dumps(
            dict(settings=c, selections=selections, networks=list(datasets)), indent=2
        )
    )
    summaries = []
    statuses = []
    for name, (w, counts) in datasets.items():
        if cancel is not None and cancel.is_set():
            break
        log("Network combination: " + name)
        dest = out / name
        dest.mkdir()
        counts.to_csv(dest / "TrialCounts.csv")
        counts.attrs["eligibility"].to_csv(dest / "Eligibility.csv")
        try:
            if w.empty:
                raise ValueError("No eligible trials")
            result = run(
                w,
                counts,
                root,
                selections,
                dict(
                    c, network_combination=name, top=min(c["top"], len(w.columns) - 3)
                ),
                log,
                cancel,
                output=dest,
            )
            for filename in ["Summary_PooledTrials.csv", "SubjectMetrics.csv"]:
                if (result / filename).exists():
                    z = pd.read_csv(result / filename)
                    z.insert(0, "NetworkCombination", name)
                    summaries.append((filename, z))
            statuses.append(
                dict(
                    NetworkCombination=name,
                    Status=(
                        "Cancelled"
                        if cancel is not None and cancel.is_set()
                        else "Completed; inspect Errors.csv"
                    ),
                )
            )
        except Exception as e:
            statuses.append(dict(NetworkCombination=name, Status=str(e)))
            log(f"{name}: {e}")
    pd.DataFrame(statuses).to_csv(out / "NetworkStatus.csv", index=False)
    if cancel is not None and cancel.is_set():
        (out / "Cancelled.txt").write_text("Partial results")
    for filename in ["Summary_PooledTrials.csv", "SubjectMetrics.csv"]:
        parts = [z for f, z in summaries if f == filename]
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(out / filename, index=False)
    if (out / "SubjectMetrics.csv").exists():
        z = pd.read_csv(out / "SubjectMetrics.csv")
        metrics = [
            "Accuracy",
            "BalancedAccuracy",
            "MCC",
            "F1",
            "Sensitivity",
            "Specificity",
            "AUC",
        ]
        mean = (
            z.groupby(["NetworkCombination", "Strategy", "Role", "Model"])[metrics]
            .mean()
            .reset_index()
        )
        mean.to_csv(out / "NetworkComparison_EqualSubjectWeight.csv", index=False)
        if c.get("network_heatmap", True):
            from matplotlib.figure import Figure
            import numpy as np

            for (strategy, role), g in mean.groupby(["Strategy", "Role"]):
                for metric in metrics:
                    p = g.pivot(
                        index="NetworkCombination", columns="Model", values=metric
                    ).reindex([n for n in datasets if n in set(g.NetworkCombination)])
                    fig = Figure(figsize=(7, max(3, len(p) * 0.45 + 1.5)))
                    ax = fig.subplots()
                    im = ax.imshow(
                        p.to_numpy(),
                        vmin=-1 if metric == "MCC" else 0,
                        vmax=1,
                        cmap="viridis",
                        aspect="auto",
                    )
                    ax.set_xticks(range(len(p.columns)), p.columns)
                    ax.set_yticks(range(len(p)), p.index)
                    ax.set_title(f"{strategy} | {role} | {metric}")
                    fig.colorbar(im, ax=ax)
                    for i in range(len(p)):
                        for j in range(len(p.columns)):
                            v = p.iloc[i, j]
                            if np.isfinite(v):
                                ax.text(
                                    j,
                                    i,
                                    f"{v:.2f}",
                                    ha="center",
                                    va="center",
                                    color="white" if v < 0.6 else "black",
                                    fontsize=8,
                                )
                    fig.tight_layout()
                    for fmt in c["formats"]:
                        fig.savefig(
                            out / f"Networks_{strategy}_{role}_{metric}.{fmt}",
                            dpi=c["dpi"],
                        )
    return out

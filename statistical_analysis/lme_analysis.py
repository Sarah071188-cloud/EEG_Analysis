"""Across-subject mixed models; independent variance components within subject."""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy.stats import norm
from matplotlib.figure import Figure

CONFIG = [
    "Analysis",
    "PowerType",
    "Method",
    "HFABaseline",
    "MorletBaseline",
    "ConditionMode",
    "Replacement",
    "TimeStart",
    "TimeEnd",
]
NETWORKS = ["FPCN", "DMN", "DAN", "VAN"]
SUBNETWORKS = [
    "FPCN-A",
    "FPCN-B",
    "DMN-A",
    "DMN-B",
    "DMN-C",
    "DMN-D",
    "DAN-A",
    "DAN-B",
    "VAN-A",
    "VAN-B",
]


def load(root, level):
    """Fit and visualize mixed-effects models."""
    stem = "EEG_LME_Features" if level == "Trial" else "EEG_AvgTrial_Features"
    paths = [
        p
        for p in (Path(root) / (stem + ".xlsx"), Path(root) / (stem + ".csv"))
        if p.exists()
    ]
    if not paths:
        raise FileNotFoundError(stem)
    p = max(paths, key=lambda p: p.stat().st_mtime)
    d = (
        pd.read_excel(p, sheet_name="Features")
        if p.suffix == ".xlsx"
        else pd.read_csv(p)
    )
    for c in CONFIG:
        d[c] = d[c].fillna("").astype(str)
    d["Power"] = pd.to_numeric(d.Power, errors="coerce")
    d["Condition"] = pd.to_numeric(d.Condition, errors="coerce")
    return d, p


def fit(d, level, min_subjects=5):
    """Fit a condition contrast using a mixed-effects model."""
    d = d.dropna(
        subset=["Power", "Subject", "ElectrodeIndex", "Site", "Condition"]
    ).copy()
    d = d[np.isfinite(d.Power) & d.Condition.isin([1, 2])]
    paired = d.groupby("Subject").Condition.nunique()
    d = d[d.Subject.isin(paired[paired == 2].index)].copy()
    if d.Subject.nunique() < min_subjects:
        raise ValueError(
            f"{d.Subject.nunique()} paired subjects; minimum {min_subjects}"
        )
    d["Internal"] = (d.Condition == 2).astype(int)
    d["Subject"] = d.Subject.astype(str)
    d["ElectrodeID"] = d.ElectrodeIndex.astype(str)
    keys = ["Subject", "ElectrodeID", "Condition"] + (
        ["Trial"] if level == "Trial" else []
    )
    if d.duplicated(keys).any():
        raise ValueError("Duplicate observation identities")
    vc = {"Electrode": "0+C(ElectrodeID)"}
    if level == "Trial":
        if d.Trial.isna().any():
            raise ValueError("Missing trial ID")
        d["TrialID"] = d.Condition.astype(str) + ":" + d.Trial.astype(str)
        vc["Trial"] = "0+C(TrialID)"
    formula = "Power ~ Internal" + (" + C(Site)" if d.Site.nunique() > 1 else "")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = smf.mixedlm(formula, d, groups=d.Subject, re_formula="1", vc_formula=vc)
        r = m.fit(reml=True, method="lbfgs", maxiter=300)
    names = r.fe_params.index
    cov = r.cov_params().loc[names, names].to_numpy()
    b = r.fe_params.to_numpy()
    i = list(names).index("Internal")
    se = float(np.sqrt(cov[i, i]))
    beta = float(b[i])
    p = float(2 * norm.sf(abs(beta / se))) if se > 0 else np.nan
    # Equal weighting of represented sites, same weights for both conditions.
    sites = sorted(d.Site.unique())
    means = []
    for c in [0, 1]:
        # Reuse fitted fixed-effect design rows for each site, setting condition explicitly.
        design = np.asarray(m.exog)
        site_values = d.Site.to_numpy()
        x = np.mean(
            [design[np.flatnonzero(site_values == site)[0]].copy() for site in sites],
            axis=0,
        )
        x[i] = c
        means.append((float(x @ b), float(np.sqrt(max(0, x @ cov @ x)))))
    variances = np.r_[np.diag(r.cov_re), r.vcomp]
    boundary = bool(np.any(variances <= max(r.scale, 1e-12) * 1e-6))
    warning = "; ".join(dict.fromkeys(str(a.message) for a in w))
    reliable = bool(
        r.converged
        and not boundary
        and np.isfinite(p)
        and not any(
            s in warning.lower()
            for s in [
                "singular",
                "not positive definite",
                "failed to converge",
                "boundary",
            ]
        )
    )
    row = dict(
        Beta=beta,
        SE=se,
        Z=beta / se if se > 0 else np.nan,
        P=p,
        Lower=beta - 1.96 * se,
        Upper=beta + 1.96 * se,
        Subjects=d.Subject.nunique(),
        Rows=len(d),
        Converged=r.converged,
        Boundary=boundary,
        Reliable=reliable,
        Warnings=warning,
        Formula=formula,
        RandomEffects="Subject + Electrode within Subject"
        + (" + Trial within Subject" if level == "Trial" else ""),
        Test="Wald z (asymptotic)",
    )
    return d, r, row, means


def plots(d, row, means, out, formats, dpi):
    """Fit and visualize mixed-effects models."""
    colors = ["#3576AD", "#D77B32"]
    sig = row["Reliable"] and row["PAdjusted"] < 0.05
    higher = 2 if row["Beta"] > 0 else 1
    title = f"{row['Network']} — {row['Frequency']}"
    subtitle = (
        f"β (Int−Ext) = {row['Beta']:.4g} | p = {row['P']:.3g} | adjusted p = {row['PAdjusted']:.3g}"
        + (" | fit caution" if not row["Reliable"] else "")
    )
    fig = Figure(figsize=(5.5, 5))
    ax = fig.subplots()
    rng = np.random.default_rng(42)
    for c, col in enumerate(colors, 1):
        y = d.loc[d.Condition == c, "Power"].to_numpy()
        lw = 2.8 if sig and c == higher else 1.2
        ax.boxplot(
            y,
            positions=[c],
            widths=0.38,
            showfliers=False,
            patch_artist=True,
            boxprops=dict(facecolor=col, alpha=0.25, edgecolor=col, linewidth=lw),
            medianprops=dict(color=col, linewidth=lw),
            whiskerprops=dict(color=col, linewidth=lw),
            capprops=dict(color=col, linewidth=lw),
        )
        ax.scatter(
            c + rng.uniform(-0.16, 0.16, len(y)),
            y,
            s=6,
            color=col,
            alpha=0.25,
            rasterized=True,
        )
    ax.errorbar(
        [1, 2],
        [x[0] for x in means],
        yerr=[1.96 * x[1] for x in means],
        color="black",
        marker="o",
        capsize=4,
        label="LME adjusted means ± 95% CI",
    )
    ax.legend(fontsize=8)
    ax.set(
        xticks=[1, 2],
        xticklabels=["External", "Internal"],
        ylabel=row["PowerType"],
        title=title + "\n" + subtitle,
    )
    fig.tight_layout()
    for ext in formats:
        fig.savefig(out / f"Boxplot.{ext}", dpi=dpi)
    s = (
        d.groupby(["Subject", "Condition", "ElectrodeID"], as_index=False)
        .Power.mean()
        .groupby(["Subject", "Condition"], as_index=False)
        .Power.mean()
    )
    s.to_csv(out / "SubjectMeans.csv", index=False)
    fig = Figure(figsize=(5.5, 5))
    ax = fig.subplots()
    for _, g in s.groupby("Subject"):
        g = g.sort_values("Condition")
        ax.plot(g.Condition, g.Power, color=".65", lw=0.9)
        ax.scatter(
            g.Condition,
            g.Power,
            c=[colors[int(c) - 1] for c in g.Condition],
            s=25,
            zorder=3,
        )
    ax.set(
        xticks=[1, 2],
        xticklabels=["External", "Internal"],
        ylabel=row["PowerType"],
        title=title
        + "\n"
        + subtitle
        + "\nSubject means; statistics from electrode model",
    )
    fig.tight_layout()
    for ext in formats:
        fig.savefig(out / f"Paired.{ext}", dpi=dpi)


def run(
    d,
    level,
    network_sets,
    correction,
    out,
    formats=("png",),
    dpi=600,
    progress=print,
    min_subjects=5,
):
    """Fit and visualize mixed-effects models."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    jobs = []
    for field in network_sets:
        for network in NETWORKS if field == "Network" else SUBNETWORKS:
            for freq in sorted(d.Frequency.dropna().unique()):
                progress(f"Fitting {field}: {network} / {freq}")
                sub = d[(d[field] == network) & (d.Frequency == freq)]
                row = dict(
                    NetworkSet=field,
                    Network=network,
                    Frequency=freq,
                    PowerType=d.PowerType.iloc[0],
                    P=np.nan,
                    Reliable=False,
                )
                try:
                    clean, r, stats, means = fit(sub, level, min_subjects)
                    row.update(stats)
                    folder = out / field / network / str(freq)
                    folder.mkdir(parents=True)
                    r.save(folder / "Model.pickle")
                    pd.DataFrame(
                        {
                            "Term": r.fe_params.index,
                            "Estimate": r.fe_params.values,
                            "SE": r.bse_fe.values,
                        }
                    ).to_csv(folder / "FixedEffects.csv", index=False)
                    pd.DataFrame(means, columns=["Mean", "SE"]).assign(
                        Condition=[1, 2]
                    ).to_csv(folder / "EstimatedMeans.csv", index=False)
                    jobs.append((clean, row, means, folder))
                except Exception as e:
                    row["Error"] = str(e)
                    progress(str(e))
                rows.append(row)
    # Separate multiplicity families for main and subnetwork sets; include all planned tests (failed tests as p=1).
    for field in network_sets:
        rr = [r for r in rows if r["NetworkSet"] == field]
        p = [r["P"] if np.isfinite(r["P"]) else 1 for r in rr]
        adj = p if correction == "none" else multipletests(p, method=correction)[1]
        for r, a in zip(rr, adj):
            r["PAdjusted"] = float(a) if np.isfinite(r["P"]) else np.nan
    pd.DataFrame(rows).to_csv(out / "Condition_Contrasts.csv", index=False)
    for clean, row, means, folder in jobs:
        progress(f"Plotting {row['Network']} / {row['Frequency']}")
        plots(clean, row, means, folder, formats, dpi)
    return rows

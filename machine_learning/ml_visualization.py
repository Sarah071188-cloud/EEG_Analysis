"""Plot machine-learning evaluation results."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve


def plots(out, per, p, cons, bal, c):
    """Plot machine-learning evaluation results."""

    def save(fig, name):
        if not any(
            name.endswith(x)
            for x in c.get(
                "figures",
                [
                    "Performance",
                    "Subjects",
                    "Confusion",
                    "ROC",
                    "FeatureFrequency",
                    "FeatureStability",
                    "Balancing",
                    "FeatureImportance",
                    "Tuning",
                    "TrialDistribution",
                ],
            )
        ):
            plt.close(fig)
            return
        fig.tight_layout()
        for ext in c["formats"]:
            fig.savefig(out / f"{name}.{ext}", dpi=c["dpi"], bbox_inches="tight")
        plt.close(fig)

    for (strategy, role), d in per.groupby(["Strategy", "Role"]):
        cols = [
            "Accuracy",
            "BalancedAccuracy",
            "MCC",
            "F1",
            "Sensitivity",
            "Specificity",
        ]
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(cols))
        models = list(d.Model.unique())
        for i, m in enumerate(models):
            a = d[d.Model == m][cols]
            ax.bar(
                x + (i - (len(models) - 1) / 2) * 0.23,
                a.mean(),
                0.22,
                yerr=a.sem().fillna(0),
                label=m,
            )
        ax.set_xticks(x, cols, rotation=20)
        ax.legend()
        ax.axhline(0, color="gray")
        save(fig, f"{strategy}_{role}_Performance")
        fig, ax = plt.subplots(figsize=(9, 4))
        d.pivot(index="Subject", columns="Model", values="BalancedAccuracy").plot.bar(
            ax=ax
        )
        ax.set_ylabel("Balanced accuracy")
        save(fig, f"{strategy}_{role}_Subjects")
    for (a, b, m), d in p.groupby(["Strategy", "Role", "Model"]):
        cm = confusion_matrix(d.Condition, d.Prediction, labels=[1, 2])
        fig, ax = plt.subplots()
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], ["External", "Internal"])
        ax.set_yticks([0, 1], ["External", "Internal"])
        ax.set(xlabel="Predicted", ylabel="Actual")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
        save(fig, f"{a}_{b}_{m}_Confusion")
        fig, ax = plt.subplots()
        grid = np.linspace(0, 1, 101)
        curves = []
        for _, z in d.groupby(["Job", "Subject"]):
            f, t, _ = roc_curve(z.Condition == 2, z.Score)
            curves.append(np.interp(grid, f, t))
        ax.plot(grid, np.mean(curves, axis=0))
        ax.plot([0, 1], [0, 1], "--")
        ax.set(xlabel="False positive rate", ylabel="True positive rate")
        save(fig, f"{a}_{b}_{m}_ROC")
    if not cons.empty:
        fig, ax = plt.subplots(figsize=(8, max(4, len(cons.Feature.unique()) * 0.25)))
        cons.groupby("Feature").Selected.mean().sort_values().plot.barh(ax=ax)
        ax.set_xlabel("Fraction of final selections")
        save(fig, "FeatureFrequency")
        fig, ax = plt.subplots(figsize=(10, 6))
        v = cons.pivot(index="Feature", columns="Job", values="Selected").astype(float)
        ax.imshow(v, aspect="auto", cmap="Blues")
        ax.set_yticks(range(len(v)), v.index, fontsize=7)
        ax.set_xlabel("Outer job")
        save(fig, "FeatureStability")
    if not bal.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        bal.set_index("Job")[
            ["BeforeExternal", "BeforeInternal", "AfterExternal", "AfterInternal"]
        ].plot.bar(ax=ax)
        save(fig, "Balancing")

    for file, key, column in [
        ("Consensus.csv", "FeatureImportance", "MeanImportance"),
        ("Hyperparameters.csv", "Tuning", "Score"),
        ("DataAudit.csv", "TrialDistribution", "External"),
    ]:
        import pandas as pd

        if key not in c.get("figures", []):
            continue
        try:
            d = pd.read_csv(out / file)
        except pd.errors.EmptyDataError:
            continue
        if d.empty or column not in d:
            continue
        fig, ax = plt.subplots(figsize=(9, 4))
        if key == "FeatureImportance":
            d.groupby("Feature")[column].mean().plot.bar(ax=ax)
        elif key == "Tuning":
            d.groupby("Model")[column].max().plot.bar(ax=ax)
        else:
            d.groupby("Stage")[["External", "Internal"]].sum().plot.bar(ax=ax)
        save(fig, key)

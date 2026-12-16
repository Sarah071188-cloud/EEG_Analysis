"""Provide shared plotting and export utilities."""

import matplotlib

matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from visualization.plot_configuration import STYLE, COLORS


def draw_curve(ax, x, row, label, time=False):
    """Draw a condition comparison on the supplied axes."""
    a, b, n, mask, result = row
    for y, c, l in zip((a, b), COLORS, ("External switching", "Internal switching")):
        m = np.where(mask, y.mean(0), np.nan)
        ax.plot(x, m, color=c, label=l)
        if len(y) > 1:
            e = y.std(0, ddof=1) / np.sqrt(len(y))
            ax.fill_between(x, m - e, m + e, color=c, alpha=0.18, linewidth=0)
    if time:
        ax.axvline(0, color=".5", ls="--")
        ax.axhline(0, color=".6", lw=0.6)
    if result is not None:
        ids = result["cluster_ids"]
        for r in result["records"]:
            if r["p"] <= 0.05:
                z = x[ids == r["cluster"]]
                ax.plot(
                    [z[0], z[-1]],
                    [0.04, 0.04],
                    transform=ax.get_xaxis_transform(),
                    color="black",
                    lw=2.5,
                )
    ax.set_ylabel(label)
    ax.set_xlabel("Time (s)" if time else "Frequency (Hz)")
    ax.text(0.98, 0.97, n, transform=ax.transAxes, ha="right", va="top", fontsize=7)


def plot_curves(x, components, nets, title, dest, formats, dpi, time=False):
    """Create network-level comparison curves and export the figure."""
    multi = len(components) > 1
    nr = len(nets) if multi else (len(nets) + 1) // 2
    nc = len(components) if multi else 2
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            nr, nc, figsize=(4 * nc, 2.8 * nr), squeeze=False, layout="constrained"
        )
        for ax in axes.flat:
            ax.set_visible(False)
        for i, net in enumerate(nets):
            for j, (label, rows) in enumerate(components):
                ax = axes[i, j] if multi else axes.flat[i]
                ax.set_visible(True)
                ax.set_title(
                    net + (" — " + label if multi else ""),
                    loc="left",
                    fontweight="bold",
                )
                if net in rows:
                    draw_curve(ax, x, rows[net], label, time)
                else:
                    ax.text(
                        0.5,
                        0.5,
                        "No eligible observations",
                        transform=ax.transAxes,
                        ha="center",
                    )
        fig.legend(
            handles=[
                Line2D([0], [0], color=c, label=l)
                for c, l in zip(COLORS, ("External switching", "Internal switching"))
            ]
            + [Line2D([0], [0], color="black", label="Cluster p ≤ 0.05")],
            loc="outside lower center",
            ncol=3,
            fontsize=8,
        )
        fig.suptitle(title)
        save(fig, dest, formats, dpi)


def save(fig, dest, formats, dpi):
    """Export a figure in the requested formats."""
    for ext in formats:
        fig.savefig(str(dest) + "." + ext, dpi=dpi, facecolor="white")
    plt.close(fig)

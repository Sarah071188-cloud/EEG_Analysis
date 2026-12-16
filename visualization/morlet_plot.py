"""Time-frequency visualization."""

import numpy as np
import matplotlib.pyplot as plt
from visualization.plot_configuration import STYLE
from visualization.plot_utilities import save


def plot_morlet(
    f, t, rows, nets, title, dest, formats, dpi, db=True, ratio_average=True
):
    """Plot and export morlet results."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            len(nets),
            3,
            figsize=(11, 2.7 * len(nets)),
            squeeze=False,
            layout="constrained",
        )
        for i, net in enumerate(nets):
            for j, lab in enumerate(("External", "Internal", "External − Internal")):
                axes[i, j].set_title(net + " — " + lab)
            if net not in rows:
                continue
            a, b, n, mask, result = rows[net]

            def mean(x):
                return (
                    10 * np.log10(np.mean(10 ** (x / 10), axis=0))
                    if db and ratio_average
                    else x.mean(0)
                )

            a, b = [np.where(mask, mean(x), np.nan) for x in (a, b)]
            diff = a - b
            if not mask.any():
                continue
            lim = max(np.nanmax(np.abs(a)), np.nanmax(np.abs(b)), 1e-12)
            dl = max(np.nanmax(np.abs(diff)), 1e-12)
            for j, z in enumerate((a, b, diff)):
                ax = axes[i, j]
                bound = dl if j == 2 else lim
                im = ax.pcolormesh(
                    t,
                    f,
                    z,
                    shading="auto",
                    cmap="RdBu_r" if db or j == 2 else "viridis",
                    vmin=-bound if db or j == 2 else 0,
                    vmax=bound,
                )
                ax.set_yscale("log")
                ax.set_xlabel("Time (s)")
                ax.set_ylabel("Frequency (Hz)")
                ax.axvline(0, color="k", ls="--", lw=0.7)
                fig.colorbar(im, ax=ax, label="dB" if db else "Power")
                if j == 2 and result is not None:
                    sig = (result["p"] <= 0.05) & mask
                    if sig.any() and not sig.all():
                        ax.contour(
                            t,
                            f,
                            sig.astype(float),
                            levels=[0.5],
                            colors="k",
                            linewidths=0.8,
                        )
            axes[i, 0].text(
                0.02, 0.97, n, transform=axes[i, 0].transAxes, va="top", fontsize=7
            )
        fig.suptitle(title)
        save(fig, dest, formats, dpi)

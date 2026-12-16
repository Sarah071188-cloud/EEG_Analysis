"""IRASA network visualization."""

from visualization.plot_utilities import plot_curves


def plot_irasa(x, components, nets, title, dest, formats, dpi):
    """Plot and export irasa results."""
    plot_curves(x, components, nets, title, dest, formats, dpi, time=False)
    plot_curves(
        x,
        [components[-1]],
        nets,
        title + " oscillatory",
        str(dest) + "_oscillatory",
        formats,
        dpi,
    )

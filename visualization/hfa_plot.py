"""HFA network visualization."""

from visualization.plot_utilities import plot_curves


def plot_hfa(x, components, nets, title, dest, formats, dpi):
    """Plot and export hfa results."""
    plot_curves(x, components, nets, title, dest, formats, dpi, time=True)

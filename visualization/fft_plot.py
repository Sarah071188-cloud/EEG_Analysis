"""FFT network visualization."""

from visualization.plot_utilities import plot_curves


def plot_fft(x, components, nets, title, dest, formats, dpi):
    """Plot and export fft results."""
    plot_curves(x, components, nets, title, dest, formats, dpi, time=False)

"""Default EEG analysis settings."""

BASELINE_WINDOWS = {"Calgary": (1.3, 1.5), "CPMC": (1.3, 1.5), "WashU": (0.3, 0.5)}
TRIAL_BASELINE_WINDOW = (-0.300, -0.050)
ANALYSIS_WINDOW = (0, 3)
DEFAULTS = dict(
    frequency_range=(70, 160),
    frequency_step=10,
    filter_order=4,
    bootstrap_iterations=1000,
    bootstrap_samples=200,
    block_size=10,
    z_threshold=1.96,
    min_duration=0.05,
)

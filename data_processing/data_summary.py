"""Display EEG dataset and network summaries."""


def display_summary(data, details):
    """Print sampling, trial and network information."""
    print(
        f"{data['condition']}: {data['fsample']} Hz; {len(data['label'])} channels; {data['selected_trials']}/{data['total_trials']} trials"
    )
    print(", ".join(f"{k}: {v['n_channels']}" for k, v in details.items()))

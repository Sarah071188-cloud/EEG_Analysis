"""Prepare retained raw EEG trials for spectral and time-frequency analyses."""

import numpy as np


def channel_metadata(data: dict, indices: np.ndarray, prefix: str) -> dict:
    """Return shared channel metadata in the existing output format."""
    return dict(
        channel_indices=indices,
        matlab_indices=indices + 1,
        channel_labels=np.asarray(data["label"])[indices],
        network_labels=np.asarray(data["yeonetwork"])[indices],
        hfa_source=prefix,
    )


def trial_positions(data: dict, numbers) -> list[int]:
    """Map original trial identifiers to positions without changing their order."""
    lookup = {int(number): i for i, number in enumerate(data["trial_numbers"])}
    return [lookup[int(number)] for number in numbers]


def prepare_eeg(
    data: dict, positions: list[int], indices: np.ndarray, analysis: str
) -> tuple[np.ndarray, np.ndarray]:
    """Stack raw EEG and preserve the analysis-specific time-grid checks."""
    time = np.asarray(data["time"][positions[0]]).ravel()
    if analysis == "Morlet":
        if any(
            not np.array_equal(np.asarray(data["time"][i]).ravel(), time)
            for i in positions
        ):
            raise ValueError("Morlet requires matching time grids")
    else:
        if any(
            np.asarray(data["time"][i]).size != time.size
            or not np.allclose(
                np.asarray(data["time"][i]).ravel(), time, rtol=0, atol=1e-7
            )
            for i in positions
        ):
            raise ValueError(
                f"{analysis} requires matching time grids within each condition."
            )
    eeg = np.stack([data["trial"][i][indices, :] for i in positions])
    return eeg, time

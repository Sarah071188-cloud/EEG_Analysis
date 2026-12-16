"""Trial-level Morlet power using real EEG context, without explicit input padding."""

import numpy as np
import warnings


def morlet_analysis(
    data,
    fsample,
    time,
    analysis_window=(-0.2, 3),
    frequency_range=(1, 150),
    n_frequencies=48,
    cycle_range=(2, 12),
    time_step=0.05,
):
    """Compute Morlet power on the available EEG epoch and select the output window."""
    from mne.time_frequency import tfr_array_morlet

    data = np.asarray(data, dtype=float)
    time = np.asarray(time).ravel()
    lo, hi = frequency_range
    if not (
        0 < lo < hi < fsample / 2
        and n_frequencies >= 2
        and 0 < cycle_range[0] <= cycle_range[1]
    ):
        raise ValueError("Invalid Morlet frequencies or cycles")
    if data.ndim != 3 or data.shape[-1] != time.size or not np.isfinite(data).all():
        raise ValueError("Expected finite trial × channel × time EEG")
    dt = np.diff(time)

    print("Sampling frequency:", fsample)
    print("Number of EEG samples:", data.shape[-1])
    print("Number of time points:", len(time))
    print("Time vector dtype:", time.dtype)
    print("Start time:", time[0])
    print("End time:", time[-1])
    print("Expected interval:", 1 / fsample)
    print("Mean interval:", np.mean(dt))
    print("Minimum interval:", np.min(dt))
    print("Maximum interval:", np.max(dt))
    print("Maximum deviation:", np.max(np.abs(dt - 1 / fsample)))
    print("Estimated sampling frequency:", 1 / np.mean(dt))
    if not np.allclose(np.diff(time), 1 / fsample, atol=1e-7, rtol=0):
        raise ValueError("Time grid does not match sampling frequency")
    a, b = analysis_window
    if not (time[0] - 1e-7 <= a < b <= time[-1] + 1e-7 and time_step > 0):
        raise ValueError("Invalid or unavailable output window")
    target = a + np.arange(int(np.floor((b - a) / time_step + 1e-8)) + 1) * time_step
    idx = np.rint((target - time[0]) * fsample).astype(int)
    if np.any(idx < 0) or np.any(idx >= time.size) or len(np.unique(idx)) != len(idx):
        raise ValueError("Invalid output sampling grid")
    frequencies = np.geomspace(lo, hi, n_frequencies)
    cycles = np.linspace(*cycle_range, n_frequencies)
    half = 5 * cycles / (2 * np.pi * frequencies)
    valid = (time[idx][None, :] - time[0] >= half[:, None]) & (
        time[-1] - time[idx][None, :] >= half[:, None]
    )
    if not valid.all():
        warnings.warn(
            "Some Morlet points lack full real EEG support; see edge_valid mask."
        )
    # One trial at a time limits peak memory; convolution uses the entire epoch.
    power = np.empty((data.shape[0], data.shape[1], n_frequencies, len(idx)))
    for i, trial in enumerate(data):
        p = tfr_array_morlet(
            trial[None],
            fsample,
            frequencies,
            n_cycles=cycles,
            zero_mean=True,
            use_fft=True,
            output="power",
            n_jobs=1,
        )
        power[i] = p[0][..., idx]
    return dict(
        power=power,
        frequencies=frequencies,
        cycles=cycles,
        time=time[idx],
        edge_valid=valid,
    )


def baseline_correct(power, baseline_power):
    """Broadcast a common or trial-specific reference; invalid ratios become NaN."""
    baseline_power = np.asarray(baseline_power)
    reference = np.nanmean(baseline_power, axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        corrected = 10 * np.log10(
            np.where((reference > 0) & (power > 0), power / reference, np.nan)
        )
    return corrected, reference

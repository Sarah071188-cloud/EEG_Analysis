"""Trial-level IRASA decomposition using PyRASA 1.1.1."""

import numpy as np
from scipy.signal import windows


def irasa_analysis(
    data,
    fsample,
    time,
    analysis_window=(0, 3),
    frequency_range=(3, 30),
    h_min=1.1,
    h_max=1.9,
    h_step=0.05,
    taper="hann",
    padding="nextpow2",
    detrend=True,
    segmentation="native",
    segment_fraction=0.9,
    n_segments=10,
    internal_overlap=0.5,
):
    """Return trial × channel × frequency PSDs; average only external segments."""
    from pyrasa.irasa import irasa

    x = np.asarray(data, dtype=float)
    t = np.asarray(time).ravel()
    fs = int(fsample)
    if (
        fs <= 0
        or fs != fsample
        or x.ndim != 3
        or x.shape[-1] != t.size
        or not all(x.shape)
    ):
        raise ValueError(
            "Expected nonempty trial × channel × sample data and integer sampling rate."
        )
    a, b = analysis_window
    low, high = frequency_range
    if (
        not np.all(np.isfinite(t))
        or not np.all(np.diff(t) > 0)
        or not t[0] <= a < b <= t[-1] + 1 / fs + 1e-8
    ):
        raise ValueError("Invalid analysis window or time grid.")
    start, stop = [int(np.argmin(abs(t - v))) if v <= t[-1] else len(t) for v in (a, b)]
    x = x[..., start:stop]
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite EEG samples.")
    if not 1 < h_min <= h_max or not h_step > 0 or not 0 < low < high:
        raise ValueError("Invalid frequency or resampling limits.")
    # PyRASA uses an exclusive upper bound. Include the requested endpoint.
    h_info = (h_min, h_max + h_step * 1e-5, h_step)
    hs = np.round(np.arange(*h_info), 4)
    hs = hs[hs % 1 != 0]
    if not hs.size or high * max(hs) >= fs / 2:
        raise ValueError("Invalid h-factors or resampling-adjusted Nyquist limit.")
    n = x.shape[-1]
    if segmentation == "native":
        length, starts = n, np.array([0])
    elif segmentation == "external":
        length = round(n * segment_fraction)
        if not 0 < segment_fraction <= 1 or not 1 <= n_segments <= n - length + 1:
            raise ValueError("Invalid external segmentation settings.")
        starts = np.rint(np.linspace(0, n - length, n_segments)).astype(int)
    else:
        raise ValueError("Unknown segmentation mode.")
    # Common Welch length safe for all reciprocal resampling pairs.
    nperseg = int(np.floor(length / max(hs)))
    if nperseg < 2 or not 0 <= internal_overlap < 1:
        raise ValueError("Invalid internal Welch settings.")
    noverlap = int(nperseg * internal_overlap)
    if padding == "nextpow2":
        nfft = 1 << (nperseg - 1).bit_length()
    elif padding is None:
        nfft = nperseg
    else:
        nfft = round(float(padding) * fs)
    if nfft < nperseg:
        raise ValueError("FFT length must cover internal Welch window.")
    win = {
        "hann": windows.hann,
        "hamming": windows.hamming,
        "blackman": windows.blackman,
        "boxcar": windows.boxcar,
    }[taper]
    output = {k: [] for k in ("original", "aperiodic", "oscillatory")}
    freqs = None
    for trial in x:
        spectra = []
        for s in starts:
            r = irasa(
                trial[:, s : s + length],
                fs=fs,
                band=(low, high),
                nperseg=nperseg,
                noverlap=noverlap,
                nfft=nfft,
                detrend="constant" if detrend else False,
                scaling="density",
                average="mean",
                win_func=win,
                hset_info=h_info,
            )
            f = np.asarray(r.freqs)
            if not f.size or (freqs is not None and not np.array_equal(freqs, f)):
                raise ValueError("Empty or inconsistent IRASA frequency grid.")
            freqs = f
            spectra.append(
                np.stack(
                    [
                        np.asarray(v).reshape(x.shape[1], f.size)
                        for v in (r.raw_spectrum, r.aperiodic, r.periodic)
                    ]
                )
            )
        averaged = np.mean(spectra, axis=0)
        for k, v in zip(output, averaged):
            output[k].append(v)
    return dict(
        **{k: np.stack(v) for k, v in output.items()},
        frequencies=freqs,
        h_factors=hs,
        nfft=nfft,
        nperseg=nperseg,
        noverlap=noverlap,
        segment_starts=starts,
        segment_samples=length,
        fsample=fs,
        analysis_window=np.asarray(analysis_window),
        frequency_range=np.asarray(frequency_range)
    )

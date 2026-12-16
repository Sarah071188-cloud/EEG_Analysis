"""Trial-level, one-sided FFT power spectral density estimation."""

from numbers import Real
import numpy as np
from scipy.signal import periodogram, welch
from scipy.signal.windows import dpss


def fft_analysis(
    data,
    fsample,
    time,
    analysis_window=(0, 3),
    frequency_range=(1, 50),
    taper="hann",
    padding="nextpow2",
    detrend=True,
    method="single",
    segment_duration=2.0,
    overlap=0.5,
    nw=2.0,
    n_tapers=3,
):
    """Return PSD (trial x channel x frequency), in input units squared/Hz.

    Time windows are half-open using nearest sample boundaries. Padding is
    None, 'nextpow2', or total padded duration in seconds. No baseline correction.
    """
    x = np.asarray(data)
    t = np.asarray(time, dtype=float).ravel()
    fs = float(fsample)
    if x.ndim != 3 or x.shape[-1] != t.size or not x.shape[0] or not x.shape[1]:
        raise ValueError("Expected nonempty trial x channel x time data.")
    if (
        not np.isfinite(fs)
        or fs <= 0
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Invalid sampling frequency or time vector.")
    a, b = map(float, analysis_window)
    if not t[0] <= a < b <= t[-1] + 1 / fs + 1e-9:
        raise ValueError("Analysis window outside available data.")
    start = int(np.argmin(abs(t - a)))
    stop = t.size if b > t[-1] else int(np.argmin(abs(t - b)))
    x = x[..., start:stop]
    n = x.shape[-1]
    if n < 2 or not np.isfinite(x).all() or np.iscomplexobj(x):
        raise ValueError("Expected finite real EEG with at least two samples.")
    if method not in ("single", "welch", "multitaper"):
        raise ValueError("Unknown spectral method.")
    length = n
    if method == "welch":
        length = round(float(segment_duration) * fs)
        if not 2 <= length <= n or not 0 <= overlap < 1:
            raise ValueError("Invalid Welch segment duration or overlap.")
    if padding is None or padding == "none":
        nfft = length
    elif padding == "nextpow2":
        nfft = 1 << (length - 1).bit_length()
    elif (
        isinstance(padding, Real)
        and not isinstance(padding, bool)
        and np.isfinite(padding)
    ):
        nfft = round(float(padding) * fs)
        if nfft < length:
            raise ValueError("Padded duration cannot be shorter than the signal.")
    else:
        raise ValueError("Padding must be None, nextpow2, or duration in seconds.")
    low, high = map(float, frequency_range)
    if not 0 <= low < high <= fs / 2:
        raise ValueError("Frequency range must be within Nyquist limits.")
    options = dict(
        fs=fs,
        nfft=nfft,
        detrend="constant" if detrend else False,
        return_onesided=True,
        scaling="density",
        axis=-1,
    )
    if method == "single":
        frequencies, power = periodogram(x, window=taper, **options)
    elif method == "welch":
        frequencies, power = welch(
            x, window=taper, nperseg=length, noverlap=int(length * overlap), **options
        )
    else:
        if (
            not 0 < nw < n / 2
            or not isinstance(n_tapers, (int, np.integer))
            or not 1 <= n_tapers <= min(n, int(2 * nw))
        ):
            raise ValueError("Invalid DPSS time-bandwidth product or taper count.")
        windows = dpss(n, nw, Kmax=n_tapers, sym=False)
        power = None
        for window in windows:
            frequencies, estimate = periodogram(x, window=window, **options)
            power = estimate if power is None else power + estimate
        power /= n_tapers
        taper = "dpss"
    keep = (frequencies >= low) & (frequencies <= high)
    if not keep.any():
        raise ValueError("No FFT bins within requested frequency range.")
    return dict(
        power=power[..., keep],
        frequencies=frequencies[keep],
        fsample=fs,
        nfft=nfft,
        n_samples=n,
        analysis_window=np.asarray(analysis_window),
        frequency_range=np.asarray(frequency_range),
        taper=taper,
        padding=str(padding),
        detrend=detrend,
        scaling="density",
        method=method,
        segment_samples=length,
        overlap=overlap if method == "welch" else 0.0,
        nw=nw if method == "multitaper" else np.nan,
        n_tapers=n_tapers if method == "multitaper" else 1,
    )

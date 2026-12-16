"""Compute and normalize high-frequency amplitude."""

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from config import DEFAULTS, BASELINE_WINDOWS, TRIAL_BASELINE_WINDOW, ANALYSIS_WINDOW
from data_processing.temporal_selector import EEGTemporalSelector


class EEGHFAAnalysis:
    """Compute baseline-normalized HFA and identify responsive electrodes."""

    def __init__(self, config=None):
        """Initialize the analysis object."""
        self.cfg = DEFAULTS | dict(config or {})
        self.temporal = EEGTemporalSelector()
        self.rng = np.random.default_rng(self.cfg.get("random_seed"))

    def get_frequency_bands(self):
        """Construct the configured HFA frequency bins."""
        lo, hi = self.cfg["frequency_range"]
        step = self.cfg["frequency_step"]
        return [(a, a + step) for a in range(lo, hi, step)]

    def get_baseline_window(self, site, mode):
        return TRIAL_BASELINE_WINDOW if mode == "trial" else BASELINE_WINDOWS[site]

    def bandpass_filter(self, x, fs, band):
        return sosfiltfilt(
            butter(
                self.cfg["filter_order"], band, btype="bandpass", fs=fs, output="sos"
            ),
            x,
            axis=-1,
        )

    def hilbert_amplitude(self, x):
        return abs(hilbert(x, axis=-1))

    def compute_hfa(self, x, fs):
        """Compute amplitude envelopes for the HFA frequency bins."""
        if not np.all(np.isfinite(x)):
            raise ValueError("Nonfinite EEG")
        return np.stack(
            [
                self.hilbert_amplitude(self.bandpass_filter(x, fs, b))
                for b in self.get_frequency_bands()
            ],
            axis=1,
        )

    def extract_baseline(self, d, indices, window):
        """Select baseline samples for the requested electrodes."""
        return [
            self.temporal.select_time_window(
                self.compute_hfa(x[indices], d["fsample"]), t, window, True
            )
            for x, t in zip(d["trial"], d["time"])
        ]

    def block_bootstrap(self, segments):
        # Sample blocks within recordings, never across boundaries; uniform over valid starts.
        """Estimate baseline statistics using block resampling."""
        k = self.cfg["block_size"]
        n = self.cfg["bootstrap_samples"]
        it = self.cfg["bootstrap_iterations"]
        nb = (n + k - 1) // k
        counts = np.array([s.shape[-1] - k + 1 for s in segments])
        if np.any(counts <= 0):
            raise ValueError("Baseline shorter than block")
        ends = np.cumsum(counts)
        starts = np.r_[0, ends[:-1]]
        shape = segments[0].shape[:2]
        mu = np.empty(shape)
        sd = np.empty(shape)
        for c, f in np.ndindex(shape):
            blocks = np.concatenate(
                [np.lib.stride_tricks.sliding_window_view(s[c, f], k) for s in segments]
            )
            draws = self.rng.integers(0, ends[-1], size=(it, nb))
            means = blocks[draws].reshape(it, -1)[:, :n].mean(axis=1)
            mu[c, f] = means.mean()
            sd[c, f] = means.std(ddof=1)
        if np.any(sd <= 0) or not np.all(np.isfinite(sd)):
            raise ValueError("Invalid baseline SD")
        return mu, sd

    def pooled_bootstrap(self, segments):
        """Sample individual amplitudes from pooled trial baselines."""
        pool = np.concatenate(segments, axis=-1)
        n = self.cfg["bootstrap_samples"]
        it = self.cfg["bootstrap_iterations"]
        replace = self.cfg.get("replacement", "with") == "with"
        if not replace and pool.shape[-1] < n:
            raise ValueError("Fewer than 200 pooled baseline samples")
        mu = np.empty(pool.shape[:2])
        sd = np.empty_like(mu)
        for c, f in np.ndindex(mu.shape):
            values = pool[c, f]
            if replace:
                means = self.rng.choice(values, size=(it, n), replace=True).mean(axis=1)
            else:
                means = np.array(
                    [
                        self.rng.choice(values, n, replace=False).mean()
                        for _ in range(it)
                    ]
                )
            mu[c, f], sd[c, f] = means.mean(), means.std(ddof=1)
        if np.any(sd <= 0) or not np.all(np.isfinite(sd)):
            raise ValueError("Invalid pooled baseline SD")
        return mu, sd

    def normalize_hfa(self, x, stats):
        """Normalize HFA using the supplied baseline statistics."""
        mu, sd = stats
        return (x - mu[..., None]) / sd[..., None]

    def identify_responsive_channels(self, avg, time):
        """Identify channels meeting the response threshold and duration."""
        result = []
        for c, row in enumerate(avg):
            edges = np.flatnonzero(
                np.diff(np.r_[False, row >= self.cfg["z_threshold"], False])
            )
            if any(
                time[b - 1] - time[a] + 1e-12 >= self.cfg["min_duration"]
                for a, b in zip(edges[::2], edges[1::2])
            ):
                result.append(c)
        return np.array(result, dtype=int)

    def remove_outliers(self, a, b, active):
        """Identify and exclude channels and trials using artifact thresholds."""
        bad = np.zeros(a.shape[1], bool)
        for x in (a, b):
            bad |= (x.max(axis=-1) > 25).sum(axis=0) > 5
        kept = active[~bad[active]]
        removed = [
            (
                np.flatnonzero((x[:, kept, :].max(axis=-1) > 40).any(axis=1))
                if len(kept)
                else np.array([], int)
            )
            for x in (a, b)
        ]
        return kept, active[bad[active]], removed

    def run_analysis(
        self,
        external_data,
        internal_data,
        baseline_data,
        channel_indices,
        site_name,
        subject_id,
    ):
        """Compute HFA and determine retained electrodes and trials."""
        mode = self.cfg.get("baseline_mode", "recording")
        combined = self.cfg.get("condition_mode", "separate") == "combined"
        ds = [external_data, internal_data]
        idx = np.asarray(channel_indices)
        window = self.get_baseline_window(site_name, mode)
        if not len(idx):
            raise ValueError("No eligible channels")
        if mode == "trial":
            segments = [self.extract_baseline(d, idx, window) for d in ds]
        else:
            segments = [self.extract_baseline(d, idx, window) for d in baseline_data]
            if site_name != "WashU":
                segments = [s[:1] for s in segments]
        if mode == "trial":
            if combined:
                stats = self.pooled_bootstrap(segments[0] + segments[1])
                stats_by_trial = [[stats] * len(d["trial"]) for d in ds]
            else:
                stats_by_trial = [
                    [self.pooled_bootstrap(ss)] * len(d["trial"])
                    for d, ss in zip(ds, segments)
                ]
        elif site_name == "WashU":
            stats_by_trial = []
            for d, ss in zip(ds, segments):
                if len(ss) != 2 or "session_ids" not in d:
                    raise ValueError(
                        "WashU requires two baseline trials and session IDs"
                    )
                st = [self.block_bootstrap([v]) for v in ss]
                stats_by_trial.append([st[i] for i in d["session_ids"]])
        elif combined and baseline_data[0] is baseline_data[1]:
            stats = self.block_bootstrap(segments[0])
            stats_by_trial = [[stats] * len(d["trial"]) for d in ds]
        else:
            # Subject 109 retains condition-specific recording statistics.
            stats_by_trial = [
                [self.block_bootstrap(ss)] * len(d["trial"])
                for d, ss in zip(ds, segments)
            ]
        save_window = (-0.3 if mode == "trial" else -0.2, 3)
        outputs = []
        time = None
        for d, stats in zip(ds, stats_by_trial):
            rows = []
            for x, t, st in zip(d["trial"], d["time"], stats):
                sl = self.temporal.get_time_indices(t, save_window)
                tt = np.asarray(t).ravel()[sl]
                if time is None:
                    time = tt
                if tt.shape != time.shape or not np.allclose(
                    tt, time, atol=1e-7, rtol=0
                ):
                    raise ValueError("Task time grids differ")
                h = self.compute_hfa(x[idx], d["fsample"])
                z = self.normalize_hfa(h, st)
                rows.append(z[..., sl].mean(axis=1))
            outputs.append(np.stack(rows))
        a, b = outputs
        task = (
            self.temporal.get_time_indices(time, ANALYSIS_WINDOW)
            if time[-1] >= 3
            else slice(int(np.argmin(abs(time))), len(time))
        )
        task_time = time[task]
        task_outputs = [x[..., task] for x in outputs]
        ext, intr = [
            self.identify_responsive_channels(x.mean(axis=0), task_time)
            for x in task_outputs
        ]
        active = (
            self.identify_responsive_channels(
                np.concatenate(task_outputs).mean(axis=0), task_time
            )
            if combined
            else np.union1d(ext, intr)
        )
        kept, bad, removed = self.remove_outliers(*task_outputs, active)
        return dict(
            external_responsive_indices=idx[ext],
            internal_responsive_indices=idx[intr],
            time=time,
            frequency_bands=np.array(self.get_frequency_bands()),
            channel_indices=idx,
            external_hfa=a,
            internal_hfa=b,
            responsive_indices=idx[active],
            final_indices=idx[kept],
            removed_channel_indices=idx[bad],
            external_trial_numbers=ds[0]["trial_numbers"],
            internal_trial_numbers=ds[1]["trial_numbers"],
            external_removed_trials=ds[0]["trial_numbers"][removed[0]],
            internal_removed_trials=ds[1]["trial_numbers"][removed[1]],
            external_final_trials=np.delete(ds[0]["trial_numbers"], removed[0]),
            internal_final_trials=np.delete(ds[1]["trial_numbers"], removed[1]),
        )

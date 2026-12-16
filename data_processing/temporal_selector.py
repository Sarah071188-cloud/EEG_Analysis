"""Select EEG time windows using sample indices."""

import numpy as np


class EEGTemporalSelector:
    """Validate and select EEG time windows."""

    @staticmethod
    def validate_time_window(time, window) -> np.ndarray:
        """Check that the requested window lies within the time axis."""
        t = np.asarray(time).ravel()
        a, b = window
        if not len(t) or not t[0] <= a < b <= t[-1]:
            raise ValueError(f"Window {window} outside time axis")
        return t

    def get_time_indices(self, time, window, baseline: bool = False) -> slice:
        """Return a slice using the task or baseline endpoint convention."""
        t = self.validate_time_window(time, window)
        a, b = [int(np.argmin(abs(t - v))) for v in window]
        # MATLAB baseline (start,end]; task [start,end).
        return slice(a + int(baseline), b + int(baseline))

    def select_time_window(self, data, time, window, baseline: bool = False):
        """Select samples along the final data axis."""
        return data[..., self.get_time_indices(time, window, baseline)]

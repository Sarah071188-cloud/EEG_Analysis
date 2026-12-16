"""Validate compatibility of EEG datasets."""

import numpy as np


class EEGDataValidator:
    """Check compatibility of extracted EEG datasets."""

    @staticmethod
    def validate_data(a, b):
        """Check compatibility of two EEG datasets."""
        for key in ("fsample", "label"):
            if a[key] != b[key]:
                raise ValueError(f"Mismatch: {key}")
        if (
            "yeonetwork" in a
            and "yeonetwork" in b
            and a["yeonetwork"] != b["yeonetwork"]
        ):
            raise ValueError("Network mismatch")
        for d in (a, b):
            if len(set(d["label"])) != len(d["label"]):
                raise ValueError("Duplicate channel labels")
            if not len(d["trial"]) or len(d["trial"]) != len(d["time"]):
                raise ValueError("Invalid trial/time counts")
            for x, t in zip(d["trial"], d["time"]):
                t = np.asarray(t).ravel()
                if (
                    x.shape != (len(d["label"]), len(t))
                    or not np.all(np.isfinite(t))
                    or not np.all(np.diff(t) > 0)
                ):
                    raise ValueError("Invalid trial dimensions or time axis")

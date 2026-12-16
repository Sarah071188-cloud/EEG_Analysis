"""Extract EEG trials and metadata from MATLAB structures."""

import numpy as np
import warnings


class EEGDataExtractor:
    """Extract trials and metadata from loaded EEG recordings."""

    def __init__(self, loaded_data, condition):
        """Initialize the analysis object."""
        self.data = loaded_data["data_preproc"][0, 0]
        self.condition = condition.lower()

        if self.condition not in ("external", "internal", "baseline"):
            raise ValueError(f"Invalid condition: {condition}")

    # ---------------------------------------------------------
    # Extract sampling frequency and channel information
    # ---------------------------------------------------------

    def get_sampling_frequency(self):
        """Read the sampling frequency from the recording."""
        return float(self.data["fsample"].item())

    def get_channel_labels(self):
        """Read electrode labels from the recording."""
        return [str(x.item()) for x in self.data["label"].ravel()]

    def get_network_labels(self):
        """Read network labels from the recording."""
        return [str(x.item()) for x in self.data["yeonetwork"].ravel()]

    # ---------------------------------------------------------
    # Validate and correct the EEG time vector
    # ---------------------------------------------------------

    @staticmethod
    def validate_time_vector(time, fsample, n_samples):
        """
        Validate the EEG time vector against the sampling
        frequency and correct minor temporal inconsistencies.

        EEG samples are not modified or resampled.
        """

        time = np.asarray(time, dtype=float).ravel()

        # Validate sampling frequency
        if not np.isfinite(fsample) or fsample <= 0:
            raise ValueError("Invalid sampling frequency.")

        # Validate number of time points
        if len(time) != n_samples:
            raise ValueError("Number of time points does not match EEG samples.")

        # Validate time-vector values
        if len(time) < 2 or not np.all(np.isfinite(time)):
            raise ValueError("Invalid time vector.")

        expected_dt = 1.0 / fsample
        actual_dt = np.diff(time)

        # Ensure strictly increasing time points
        if np.any(actual_dt <= 0):
            raise ValueError("Time vector is not strictly increasing.")

        # Reconstruct the expected time vector
        corrected_time = time[0] + np.arange(n_samples) / fsample

        # Calculate relative sampling interval error
        relative_error = np.max(np.abs(actual_dt - expected_dt)) / expected_dt

        # Calculate maximum cumulative temporal deviation
        maximum_drift = np.max(np.abs(time - corrected_time))

        # Retain an already accurate time vector
        if relative_error <= 1e-8 and maximum_drift <= 1e-8:
            return time

        # Correct minor inconsistencies:
        # Maximum relative interval error: 0.1%
        # Maximum cumulative drift: approximately one sample
        if relative_error <= 0.001 and maximum_drift <= 1.01 / fsample:

            warnings.warn(
                "Minor time-vector discrepancy detected. "
                "Reconstructing time vector using sampling frequency.",
                RuntimeWarning,
            )

            return corrected_time

        # Reject larger inconsistencies
        raise ValueError(
            "Significant time-vector inconsistency detected. "
            f"Relative error: {relative_error * 100:.6f}%. "
            f"Maximum drift: {maximum_drift * 1000:.6f} ms. "
            "Please verify the original sampling frequency."
        )

    # ---------------------------------------------------------
    # Validate time vectors for all selected trials
    # ---------------------------------------------------------

    def validate_trial_time_vectors(self, trials, time, fsample):
        """Validate the time grid of each trial."""
        if len(trials) != len(time):
            raise ValueError("Number of EEG trials and time vectors do not match.")

        validated_time = np.empty(len(trials), dtype=object)

        for i in range(len(trials)):

            validated_time[i] = self.validate_time_vector(
                time=time[i], fsample=fsample, n_samples=trials[i].shape[-1]
            )

        return validated_time

    # ---------------------------------------------------------
    # Extract and validate selected trial numbers
    # ---------------------------------------------------------

    def get_trial_numbers(self):
        """Read original trial identifiers for the selected condition."""
        a = self.data[f"{self.condition}_switching_trials"].ravel()

        return a[~np.isnan(a)]

    def validate_trial_numbers(self, a):
        """Validate trial identifiers before indexing."""
        if (
            not a.size
            or not np.all(
                (a >= 1) & (a <= self.data["trial"].size) & (a == np.floor(a))
            )
            or len(np.unique(a)) != len(a)
        ):

            raise ValueError("Invalid selected trial numbers.")

    # ---------------------------------------------------------
    # Select valid switching trials
    # ---------------------------------------------------------

    def select_trials(self):
        """Select trials for the requested condition."""
        a = self.get_trial_numbers()

        self.validate_trial_numbers(a)

        # Convert MATLAB indices to Python indices
        idx = a.astype(int) - 1

        return dict(
            trial_numbers=a.astype(int),
            trial_indices=idx,
            trial=self.data["trial"].ravel()[idx],
            time=self.data["time"].ravel()[idx],
            trialinfo=self.data["trialinfo"][idx, :],
            sampleinfo=self.data["sampleinfo"][idx, :],
        )

    # ---------------------------------------------------------
    # Extract external or internal switching data
    # ---------------------------------------------------------

    def extract_data(self):
        """Extract switching trials and associated metadata."""
        d = self.select_trials()

        d.update(
            condition=self.condition,
            fsample=self.get_sampling_frequency(),
            label=self.get_channel_labels(),
            yeonetwork=self.get_network_labels(),
            total_trials=self.data["trial"].size,
            selected_trials=len(d["trial"]),
        )

        # Validate and correct selected trial time vectors
        d["time"] = self.validate_trial_time_vectors(
            trials=d["trial"], time=d["time"], fsample=d["fsample"]
        )

        # Identify recording sessions
        if "trialsfirstsession" in self.data.dtype.names:

            n = int(self.data["trialsfirstsession"].item())

            m = int(self.data["trialssecondsession"].item())

            if n + m != d["total_trials"]:

                raise ValueError(
                    "Session counts do not match original trials; " "verify metadata."
                )

            d["session_ids"] = (d["trial_indices"] >= n).astype(int)

        return d

    # ---------------------------------------------------------
    # Extract recording baseline data
    # ---------------------------------------------------------

    def extract_baseline_data(self):
        """Extract recording baseline trials and metadata."""
        fsample = self.get_sampling_frequency()

        trials = self.data["trial"].ravel()
        time = self.data["time"].ravel()

        # Validate and correct baseline time vectors
        validated_time = self.validate_trial_time_vectors(
            trials=trials, time=time, fsample=fsample
        )

        return dict(
            fsample=fsample,
            label=self.get_channel_labels(),
            trial=trials,
            time=validated_time,
        )

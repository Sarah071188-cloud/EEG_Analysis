"""Generate artificial MATLAB EEG recordings; never use patient data."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import savemat


def generate(root, subjects=6, trials=30, seed=42):
    """Create a new demonstration directory using the Calgary file convention."""
    if subjects < 1 or trials < 1:
        raise ValueError("Subjects and trials must be positive.")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    (root / "SYNTHETIC_ONLY.txt").write_text(
        f"Simulated EEG, not patient data. Seed={seed}\n"
    )
    rng = np.random.default_rng(seed)
    fs = 1000
    labels = np.array([f"SIM{i+1:02d}" for i in range(16)], dtype=object)
    networks = np.repeat(["FPCN-A", "DMN-A", "DAN-A", "VAN-A"], 4).astype(object)

    def recording(n, condition):
        t = -2 + np.arange(7000) / fs
        cells = np.empty((1, n), dtype=object)
        times = np.empty_like(cells)
        for i in range(n):
            white = rng.normal(size=(16, t.size))
            spectrum = np.fft.rfft(white, axis=-1)
            f = np.fft.rfftfreq(t.size, 1 / fs)
            colored = np.fft.irfft(
                spectrum / np.sqrt(np.maximum(f, 1)), n=t.size, axis=-1
            )
            x = white + colored / colored.std(axis=-1, keepdims=True)
            gate = ((t >= 0) & (t < 3)) if condition != "baseline" else np.zeros(t.size)
            for j, freq in enumerate([6, 10, 20, 40]):
                amp = (
                    2
                    if (condition == "external" and j >= 2)
                    or (condition == "internal" and j < 2)
                    else 0.7
                )
                x[j * 4 : (j + 1) * 4] += (
                    amp
                    * gate
                    * np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi, (4, 1)))
                )
            # Moderate broadband activation in every network during the task.
            for freq in range(75, 160, 10):
                x += (
                    0.35
                    * gate
                    * np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi, (16, 1)))
                )
            cells[0, i] = x.astype(np.float32)
            times[0, i] = t
        return dict(
            trial=cells,
            time=times,
            label=labels,
            yeonetwork=networks,
            fsample=fs,
            trialinfo=np.ones((n, 1)),
            sampleinfo=np.column_stack(
                (np.arange(n) * 7000 + 1, np.arange(1, n + 1) * 7000)
            ),
            external_switching_trials=np.arange(1, n + 1),
            internal_switching_trials=np.arange(1, n + 1),
        )

    for sid in range(901, 901 + subjects):
        folder = root / f"Calgary{sid}" / "Switching" / "Pre-processed"
        folder.mkdir(parents=True)
        for suffix, condition, n in [
            ("ItoE_external_switching", "external", trials),
            ("EtoI_internal_switching", "internal", trials),
            ("baseline", "baseline", 1),
        ]:
            savemat(
                folder / f"S{sid}_Switching_preprocessed_data_{suffix}.mat",
                {"data_preproc": recording(n, condition)},
                do_compression=True,
            )
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="Synthetic_Data")
    parser.add_argument("--subjects", type=int, default=6)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(generate(args.output, args.subjects, args.trials, args.seed))

"""Small deterministic tests for existing toolbox functions."""

import tempfile
import unittest
from pathlib import Path
import numpy as np
from examples.generate_synthetic import generate
from data_processing.data_loader import load_data
from data_processing.data_extractor import EEGDataExtractor
from data_processing.data_validator import EEGDataValidator
from data_processing.file_path_loader import EEGFilePathLoader
from data_processing.network_selector import EEGNetworkSelector
from data_processing.temporal_selector import EEGTemporalSelector
from signal_processing.fft_analysis import fft_analysis
from signal_processing.hfa_analysis import EEGHFAAnalysis
from signal_processing.morlet_analysis import baseline_correct
from machine_learning.ml_splits import splits


class ToolboxTests(unittest.TestCase):
    def test_mat_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = generate(Path(tmp) / "demo", 1, 2)
            loader = EEGFilePathLoader(root)
            self.assertEqual(loader.discover_subjects(), ["Calgary901"])
            a, b = [
                EEGDataExtractor(load_data(p), c).extract_data()
                for p, c in zip(
                    loader.get_file_paths("Calgary901"), ["external", "internal"]
                )
            ]
            EEGDataValidator.validate_data(a, b)
            self.assertEqual(a["trial"][0].shape, (16, 7000))
            self.assertEqual(len(a["label"]), 16)
            base = EEGDataExtractor(
                load_data(loader.get_baseline_paths("Calgary901")[0]), "baseline"
            ).extract_baseline_data()
            EEGDataValidator.validate_data(a, base)
            with self.assertRaises(FileNotFoundError):
                load_data(root / "missing.mat")
            with self.assertRaises(FileExistsError):
                generate(root, 1, 2)

    def test_networks(self):
        s = EEGNetworkSelector(dict(label=["a", "b"], yeonetwork=["FPCN-A", "WM"]))
        self.assertEqual(s.classify_network("FPCN-A"), ["FPCN", "FPCN-A"])
        np.testing.assert_array_equal(
            s.get_selected_indices(s.get_network_details()), [0]
        )

    def test_time_windows(self):
        t = np.arange(10)
        s = EEGTemporalSelector()
        np.testing.assert_array_equal(s.select_time_window(t, t, (2, 5)), [2, 3, 4])
        np.testing.assert_array_equal(
            s.select_time_window(t, t, (2, 5), True), [3, 4, 5]
        )
        with self.assertRaises(ValueError):
            s.get_time_indices(t, (-1, 5))

    def test_fft_peak(self):
        t = np.arange(3000) / 1000
        x = np.sin(2 * np.pi * 10 * t)[None, None, :]
        for method in ("single", "welch", "multitaper"):
            r = fft_analysis(x, 1000, t, method=method)
            self.assertLess(abs(r["frequencies"][r["power"].argmax()] - 10), 1)

    def test_bootstrap_seed(self):
        segments = [np.random.default_rng(1).random((2, 3, 250))]
        cfg = dict(random_seed=42, bootstrap_iterations=50)
        a = EEGHFAAnalysis(cfg).block_bootstrap(segments)
        b = EEGHFAAnalysis(cfg).block_bootstrap(segments)
        np.testing.assert_array_equal(a, b)

    def test_baseline_ratio(self):
        corrected, _ = baseline_correct(
            np.full((1, 1, 1, 3), 2.0), np.ones((1, 1, 1, 2))
        )
        np.testing.assert_allclose(corrected, 10 * np.log10(2))

    def test_group_separation(self):
        g = np.repeat(np.arange(4), 10)
        y = np.tile([1, 2], 20)
        for a, b in splits(np.zeros((40, 2)), y, g, True, "LOSO", 4, 0.3, 42):
            self.assertFalse(set(g[a]) & set(g[b]))
            self.assertFalse(set(a) & set(b))


if __name__ == "__main__":
    unittest.main()

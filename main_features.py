"""Coordinate feature extraction and export."""

from pathlib import Path
import logging
from utils.logging_config import configure_logging

import re
from feature_extraction.feature_extractor import extract, PATTERN
from feature_extraction.feature_exporter import save_features


def run(root, selected, progress):
    """Coordinate feature extraction and export."""
    root = Path(root)
    jobs = []
    for folder in sorted(root.iterdir()):
        m = re.fullmatch(r"(Calgary|CPMC|WashU)\s*(\d+)", folder.name, re.I)
        if not m or not folder.is_dir():
            continue
        for p in sorted((folder / "Switching" / "Analysis").glob("*.npz")):
            match = PATTERN.fullmatch(p.name)
            if match and match[1] in selected:
                jobs.append((p, int(m[2]), m[1]))
    frames = []
    errors = []
    for i, (p, s, site) in enumerate(jobs, 1):
        progress(i - 1, len(jobs), f"{site}{s}: {p.name}")
        try:
            df = extract(p, s, site)
            if not df.empty:
                frames.append(df)
        except Exception as e:
            logging.getLogger(__name__).exception("Feature extraction failed")
            errors.append(f"{site}{s}: {p.name}: {e}")
            progress(i, len(jobs), errors[-1])
    logging.getLogger(__name__).info("Writing consolidated datasets")
    progress(len(jobs), len(jobs), "Writing consolidated datasets...")
    outputs = save_features(root, frames)
    return outputs, errors


if __name__ == "__main__":
    configure_logging("main_features")
    from gui.feature_gui import launch

    launch(run)

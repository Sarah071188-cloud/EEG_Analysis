"""Resolve subject directories and recording paths."""

from pathlib import Path
import re


class EEGFilePathLoader:
    """Resolve recording paths within a subject directory tree."""

    def __init__(self, data_dir):
        """Initialize the analysis object."""
        self.data_dir = Path(data_dir)
        if not self.data_dir.is_dir():
            raise NotADirectoryError(data_dir)

    def discover_subjects(self) -> list[str]:
        """Return subject directory names sorted by numeric identifier."""
        return sorted(
            [
                p.name
                for p in self.data_dir.iterdir()
                if p.is_dir() and re.fullmatch(r"[A-Za-z]+\d+", p.name)
            ],
            key=lambda x: int(self.get_subject_info(x)[1]),
        )

    def get_subject_info(self, subject_folder: str) -> tuple[str, str]:
        """Split a subject directory name into site and identifier."""
        m = re.fullmatch(r"([A-Za-z]+)(\d+)", subject_folder)
        if not m:
            raise ValueError(subject_folder)
        return m.groups()

    def get_file_paths(self, subject_folder: str) -> tuple[Path, Path]:
        """Return external and internal switching recording paths."""
        _, sid = self.get_subject_info(subject_folder)
        p = self.data_dir / subject_folder / "Switching" / "Pre-processed"
        prefix = f"S{sid}_Switching_preprocessed_data_"
        return p / (prefix + "ItoE_external_switching.mat"), p / (
            prefix + "EtoI_internal_switching.mat"
        )

    def get_baseline_paths(self, subject_folder: str) -> tuple[Path, Path]:
        """Return the applicable recording baseline paths for both conditions."""
        site, sid = self.get_subject_info(subject_folder)
        p = self.get_file_paths(subject_folder)[0].parent
        prefix = f"S{sid}_Switching_preprocessed_data_baseline"
        if sid == "109" or site == "WashU":
            return p / (prefix + "_external_switch.mat"), p / (
                prefix + "_internal_switch.mat"
            )
        return (p / (prefix + ".mat"),) * 2

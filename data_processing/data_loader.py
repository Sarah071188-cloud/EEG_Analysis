"""Load supported EEG and tabular file formats."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat


def load_data(file_path: str | Path):
    """Load a supported file using its filename extension."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    readers = {
        ".mat": loadmat,
        ".csv": pd.read_csv,
        ".xlsx": pd.read_excel,
        ".txt": np.loadtxt,
        ".npy": lambda p: np.load(p, allow_pickle=False),
    }
    if path.suffix.lower() not in readers:
        raise ValueError(f"Unsupported format: {path.suffix}")
    return readers[path.suffix.lower()](path)

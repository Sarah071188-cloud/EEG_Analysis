"""Configure a local execution log without changing GUI callbacks."""

import logging
from datetime import datetime
from pathlib import Path


def configure_logging(name: str) -> Path | None:
    """Create a timestamped log; continue if the folder is not writable."""
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    directory = Path(__file__).resolve().parents[1] / "logs"
    path = directory / f"{name}_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    try:
        directory.mkdir(exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
    except OSError as exc:
        logging.getLogger(__name__).warning("Cannot create execution log: %s", exc)
        return None
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    root.addHandler(handler)
    logging.getLogger(name).info("Application started")
    return path

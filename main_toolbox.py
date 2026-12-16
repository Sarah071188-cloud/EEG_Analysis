"""Launch the master EEG toolbox interface."""

import tkinter as tk

from gui.toolbox_app import EEGToolboxApp
from utils.logging_config import configure_logging


def main() -> None:
    """Create and run the master application."""
    configure_logging("main_toolbox")
    EEGToolboxApp(tk.Tk()).run()


if __name__ == "__main__":
    main()

"""Launch the EEG signal analysis interface or command-line workflow."""

import argparse

from gui.analysis_gui import get_hfa_configuration
from signal_processing.analysis_pipeline import EEGAnalysisPipeline
from utils.logging_config import configure_logging


def main() -> None:
    """Launch the application entry point."""
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir")
    p.add_argument("--hfa-seed", type=int, default=None)
    p.add_argument("--perform-morlet", action="store_true")
    p.add_argument("--reuse-hfa", dest="perform_hfa", action="store_false")
    p.add_argument("--perform-irasa", action="store_true")
    p.add_argument(
        "--baseline-mode", choices=["recording", "trial"], default="recording"
    )
    p.add_argument(
        "--condition-mode", choices=["separate", "combined", "both"], default="separate"
    )
    p.add_argument("--replacement", choices=["with", "without"], default="with")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--all-subjects", action="store_true")
    group.add_argument("--subject")
    args = p.parse_args()
    config = vars(args) if args.data_dir else get_hfa_configuration()
    if not config:
        return
    if args.hfa_seed is not None:
        if args.hfa_seed < 0:
            p.error("--hfa-seed must be nonnegative")
        config["random_seed"] = args.hfa_seed
    EEGAnalysisPipeline(config).run()


if __name__ == "__main__":
    configure_logging("main")
    main()

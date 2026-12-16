"""Install the toolbox runtime dependencies."""

import sys, subprocess
from pathlib import Path


def check_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(Path(__file__).with_name("requirements.txt")),
        ],
        check=True,
    )


if __name__ == "__main__":
    check_dependencies()

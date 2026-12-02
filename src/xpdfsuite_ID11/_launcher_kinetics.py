
"""Launcher CLI for the kinetics extraction Streamlit app."""

import subprocess
import sys
from pathlib import Path


def main():
    """Launch the kinetics extraction application."""

    app_path = Path(__file__).parent / "kin_app" / "kinetics_app.py"

    if not app_path.exists():
        raise FileNotFoundError(
            f"Kinetics application not found: {app_path}"
        )

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        *sys.argv[1:],
    ]

    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()

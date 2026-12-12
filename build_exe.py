"""Run on Windows after installing requirements.txt and PyInstaller."""

from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--onefile",
            "--console",
            "--name",
            "图片查重工具",
            "image_dedup.py",
        ],
        cwd=Path(__file__).resolve().parent,
        check=True,
    )

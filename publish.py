"""PyPI publish helper for DuiZhang."""

import subprocess
import sys


def run(cmd: list[str]) -> None:
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main():
    print("=== DuiZhang PyPI Publisher ===")
    print("1. Cleaning old builds...")
    import shutil
    for d in ["build", "dist", "duizhang.egg-info"]:
        if os.path.exists(d):
            shutil.rmtree(d)

    print("2. Building package...")
    run([sys.executable, "-m", "build"])

    print("3. Uploading to PyPI...")
    run([sys.executable, "-m", "twine", "upload", "dist/*"])

    print("=== Publish complete! ===")


if __name__ == "__main__":
    import os
    main()

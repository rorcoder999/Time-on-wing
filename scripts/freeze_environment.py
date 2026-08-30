"""Record the package versions the committed results were produced with.

`pyproject.toml` states the ranges the project supports; this states the exact
versions that produced the numbers in `RESULTS.md`. Both matter: the first is
what the code needs, the second is what a reproduction should pin to before
concluding that a number has drifted.

    python scripts/freeze_environment.py
"""

from __future__ import annotations

import importlib.metadata as metadata
from pathlib import Path

PACKAGES = (
    "numpy", "pandas", "scikit-learn", "lightgbm", "matplotlib", "PyYAML",
    "ruptures", "tabulate", "pytest", "streamlit", "plotly", "torch",
)

HEADER = """\
# Versions this project's committed results were produced with.
# Regenerate with:  python scripts/freeze_environment.py
# Install with:     pip install -r requirements-lock.txt
#
# PyTorch is the CPU workload here; the pin below is the default PyPI wheel.
# For a much smaller install use the CPU index:
#   pip install torch --index-url https://download.pytorch.org/whl/cpu
"""


def main() -> int:
    lines = [HEADER]
    for name in PACKAGES:
        try:
            lines.append(f"{name}=={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            lines.append(f"# {name}: not installed")
    Path("requirements-lock.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote requirements-lock.txt with {len(PACKAGES)} pins")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

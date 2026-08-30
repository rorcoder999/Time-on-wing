"""Compare two benchmark runs and report whether the numbers actually reproduce.

Fixed seeds are a claim, not a guarantee. This checks the claim: it diffs every
metric in every model artifact of two runs and reports the largest deviation,
ignoring wall-clock timings, which are not part of the result.

    python scripts/check_reproducibility.py results/runs/benchmark path/to/other_run
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# Wall-clock measurements: expected to differ, never part of a result.
IGNORED_KEYS = {"train_seconds"}


def flatten(payload: dict, prefix: str = "") -> dict[str, float]:
    """Every numeric leaf of a model artifact, as a dotted path."""
    out: dict[str, float] = {}
    for key, value in payload.items():
        if key in IGNORED_KEYS:
            continue
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{path}."))
        elif isinstance(value, bool):
            continue
        elif isinstance(value, (int, float)) and math.isfinite(value):
            out[path] = float(value)
    return out


def compare(left: Path, right: Path, tolerance: float) -> int:
    left_files = sorted(left.glob("subsets/*/models/*.json"))
    if not left_files:
        raise SystemExit(f"no model artifacts under {left}")

    missing: list[str] = []
    worst: tuple[float, str] = (0.0, "")
    n_compared = 0

    for path in left_files:
        relative = path.relative_to(left)
        other = right / relative
        if not other.exists():
            missing.append(str(relative))
            continue
        a = flatten(json.loads(path.read_text()))
        b = flatten(json.loads(other.read_text()))
        for key in sorted(set(a) & set(b)):
            n_compared += 1
            scale = max(abs(a[key]), abs(b[key]), 1e-12)
            deviation = abs(a[key] - b[key]) / scale
            if deviation > worst[0]:
                worst = (deviation, f"{relative}::{key}  {a[key]!r} vs {b[key]!r}")

    print(f"compared {n_compared} numbers across {len(left_files)} model artifacts")
    if missing:
        print(f"MISSING from {right}: {len(missing)} artifact(s)")
        for name in missing[:10]:
            print(f"  {name}")
    if worst[0] == 0.0:
        print("identical: every metric matches bit for bit (timings excluded)")
    else:
        print(f"largest relative deviation {worst[0]:.3e} at {worst[1]}")

    failed = bool(missing) or worst[0] > tolerance
    print("REPRODUCIBLE" if not failed else "NOT REPRODUCIBLE")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("left", type=Path)
    ap.add_argument("right", type=Path)
    ap.add_argument(
        "--tolerance", type=float, default=0.0,
        help="largest tolerated relative deviation (default 0: exact)",
    )
    args = ap.parse_args()
    return compare(args.left, args.right, args.tolerance)


if __name__ == "__main__":
    raise SystemExit(main())

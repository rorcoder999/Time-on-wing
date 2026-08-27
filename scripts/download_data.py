"""Fetch the NASA C-MAPSS turbofan degradation data set into ``data/raw/``.

The archive is the one published by NASA's Prognostics Center of Excellence
(Saxena & Goebel, 2008), mirrored on the PHM data S3 bucket. The outer zip
contains a single inner ``CMAPSSData.zip`` which holds the 14 text files.

Usage:  python scripts/download_data.py [--dest data/raw]
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

MIRRORS = [
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
    "https://data.nasa.gov/download/ff5v-kuh6/application%2Fzip",
]

EXPECTED = [f"{split}_FD{n:03d}.txt" for n in (1, 2, 3, 4) for split in ("train", "test", "RUL")]


def _extract(blob: bytes, dest: Path) -> None:
    """Extract the C-MAPSS text files, descending through nested zips."""
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        inner = [n for n in zf.namelist() if n.lower().endswith("cmapssdata.zip")]
        if inner:
            _extract(zf.read(inner[0]), dest)
            return
        members = [n for n in zf.namelist() if Path(n).name in EXPECTED or Path(n).name == "readme.txt"]
        if not members:
            raise RuntimeError("archive did not contain the expected C-MAPSS files")
        for name in members:
            (dest / Path(name).name).write_bytes(zf.read(name))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", default="data/raw", type=Path)
    args = ap.parse_args()
    dest: Path = args.dest
    dest.mkdir(parents=True, exist_ok=True)

    if all((dest / name).exists() for name in EXPECTED):
        print(f"C-MAPSS files already present in {dest}")
        return 0

    last_error: Exception | None = None
    for url in MIRRORS:
        print(f"downloading {url}")
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310
                blob = resp.read()
            _extract(blob, dest)
        except Exception as exc:  # noqa: BLE001 - mirrors fail for many reasons
            print(f"  failed: {exc}")
            last_error = exc
            continue
        missing = [n for n in EXPECTED if not (dest / n).exists()]
        if missing:
            last_error = RuntimeError(f"missing after extract: {missing}")
            print(f"  incomplete: {missing}")
            continue
        print(f"wrote {len(EXPECTED)} files to {dest}")
        return 0

    print(f"all mirrors failed: {last_error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

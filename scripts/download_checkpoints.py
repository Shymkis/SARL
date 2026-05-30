"""Fetch the SARL bulk checkpoint bundle from Zenodo.

The dissertation's full checkpoint set (~5,000 .pth files, ~190 MB) is
distributed via Zenodo with a citable DOI. This script downloads the
bundle, verifies sha256 hashes against the manifest, and unpacks it to
the expected layout under experiments/<topic>/results/.

The repository ships ~80 canonical reference checkpoints under
experiments/common/envs/{gridworld,sam}/models/saved/ so that basic
evaluation runs work without this bundle.

USAGE
-----
    python scripts/download_checkpoints.py
    python scripts/download_checkpoints.py --dest /path/to/SARL
    python scripts/download_checkpoints.py --skip-verify
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

# TODO: replace with real Zenodo URLs once the DOI is minted.
ZENODO_DOI = "10.5281/zenodo.TODO"
BUNDLE_URL = "https://zenodo.org/record/TODO/files/sarl-checkpoints-v1.0.0.zip"
MANIFEST_URL = "https://zenodo.org/record/TODO/files/MANIFEST.tsv"


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    print(f"Downloading {url} -> {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repo root where checkpoints will be unpacked (default: repo root)",
    )
    parser.add_argument(
        "--skip-verify", action="store_true", help="Skip per-file sha256 verification"
    )
    args = parser.parse_args()

    if "TODO" in BUNDLE_URL:
        print("ERROR: Zenodo URLs are not yet finalized in this script.")
        print("Edit scripts/download_checkpoints.py with the real BUNDLE_URL/MANIFEST_URL.")
        return 1

    bundle = args.dest / "sarl-checkpoints.zip"
    manifest = args.dest / "MANIFEST.tsv"
    download(BUNDLE_URL, bundle)
    download(MANIFEST_URL, manifest)

    print(f"Unpacking {bundle} into {args.dest}")
    with zipfile.ZipFile(bundle) as zf:
        zf.extractall(args.dest)

    if not args.skip_verify:
        print("Verifying sha256 hashes against MANIFEST.tsv")
        bad = 0
        with manifest.open() as mf:
            for line in mf:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                rel, expected = line.split("\t", 1)
                got = sha256_of(args.dest / rel)
                if got != expected:
                    bad += 1
                    print(f"  MISMATCH {rel}: expected {expected[:8]}..., got {got[:8]}...")
        if bad:
            print(f"FAILED: {bad} sha256 mismatches")
            return 1
        print("All hashes match.")

    bundle.unlink()
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

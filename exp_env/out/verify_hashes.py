"""Verify baseline hashes of manifest, feature tables, and predictions.

Run from any working directory:
    python exp_env/out/verify_hashes.py
The hash manifest is exp_env/out/baseline_hashes.sha256, with repo-relative paths.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HASH_FILE = Path(__file__).with_name("baseline_hashes.sha256")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    failures = 0
    for line in HASH_FILE.read_text(encoding="utf-8").splitlines():
        expected, relpath = line.split("  ", 1)
        path = ROOT / relpath
        if not path.is_file():
            print(f"MISSING  {relpath}")
            failures += 1
            continue
        actual = sha256(path)
        ok = actual == expected
        print(f"{'OK' if ok else 'MISMATCH'}  {relpath}  {actual}")
        failures += not ok
    print(f"checked={sum(1 for x in HASH_FILE.read_text(encoding='utf-8').splitlines() if x.strip())} failures={failures}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())

"""Merge disjoint LODO shards into a fresh, verifier-ready output root.

Run only after all four source progress files report every requested combo done:
  .venv311/Scripts/python.exe exp_env/out/merge_confirmatory_partitions.py
The script refuses to overwrite an existing destination.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from exp_env.out.run_confirmatory import GROUPS, METHODS, ROOT, SEED_SET, digest, verify_frozen_inputs

RUN = ROOT / "exp_env/out/confirm_20261126"
SOURCE_ROOTS = {
    "initial": RUN / "results_lodo",
    "hybrid": RUN / "results_lodo_hybrid",
    "hilbert_offline": RUN / "results_lodo_offline",
    "hilbert_block": RUN / "results_lodo_block",
}
DESTINATION = RUN / "results_lodo_combined"
ALL_KEYS = {"|".join(("lodo", variant, method))
            for variant in GROUPS for method in METHODS}


def main() -> None:
    verify_frozen_inputs()
    if DESTINATION.exists():
        raise FileExistsError(f"Refusing to overwrite merge destination: {DESTINATION}")
    progress_rows = {}
    completed: set[str] = set()
    source_for_key: dict[str, Path] = {}
    for shard, root in SOURCE_ROOTS.items():
        path = root / "progress.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing shard progress: {path}")
        progress = json.loads(path.read_text(encoding="utf-8"))
        if progress.get("protocol_sha256") != digest(ROOT / "audit/PROTOCOL.md"):
            raise AssertionError(f"{shard}: protocol hash mismatch")
        shard_requested = set(progress.get("requested", []))
        shard_completed = set(progress.get("completed", []))
        if shard == "initial":
            expected_shard = {"lodo|Time|hybrid"}
            if shard_completed != expected_shard:
                raise AssertionError(f"initial shard must contain only its completed first combo: {shard_completed}")
        elif shard == "hybrid":
            expected_shard = {"|".join(("lodo", variant, "hybrid"))
                              for variant in GROUPS if variant != "Time"}
            if shard_requested != expected_shard or shard_completed != expected_shard:
                raise AssertionError("hybrid shard is incomplete or has unexpected combinations")
        else:
            expected_shard = {"|".join(("lodo", variant, shard)) for variant in GROUPS}
            if shard_requested != expected_shard or shard_completed != expected_shard:
                raise AssertionError(f"{shard} shard is incomplete or has unexpected combinations")
        if shard_completed & completed:
            raise AssertionError(f"{shard}: overlapping LODO combination partition")
        if not shard_completed <= ALL_KEYS:
            raise AssertionError(f"{shard}: unexpected combination key")
        completed |= shard_completed
        for key in shard_completed:
            source_for_key[key] = root
        progress_rows[shard] = progress
    if completed != ALL_KEYS:
        raise AssertionError(f"partition union is incomplete: {len(completed)}/{len(ALL_KEYS)}")

    earliest = min(datetime.fromisoformat(p["started_utc"].replace("Z", "+00:00"))
                   for p in progress_rows.values())
    latest = max(
        datetime.fromisoformat(p["started_utc"].replace("Z", "+00:00"))
        + timedelta(seconds=float(p.get("elapsed_total_seconds", 0)))
        for p in progress_rows.values()
    )
    sources = {}
    for key in sorted(ALL_KEYS):
        protocol, variant, method = key.split("|")
        source = source_for_key[key] / protocol / variant / method
        if not all((source / name).is_file()
                   for name in ("predictions_file_level.csv", "predictions_window_level.csv", "run.json")):
            raise FileNotFoundError(f"{key}: incomplete result directory {source}")
        sources[key] = source
    DESTINATION.mkdir(parents=True)
    for key in sorted(ALL_KEYS):
        protocol, variant, method = key.split("|")
        source = sources[key]
        target = DESTINATION / protocol / variant / method
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, target)

    merged_progress = {
        "protocol_sha256": digest(ROOT / "audit/PROTOCOL.md"),
        "seeds": SEED_SET,
        "requested": sorted(ALL_KEYS),
        "completed": sorted(ALL_KEYS),
        "started_utc": earliest.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_elapsed_seconds": max(
            float(json.loads((root / "lodo" / variant / method / "run.json").read_text(encoding="utf-8"))["elapsed_seconds"])
            for variant in GROUPS for method in METHODS for root in SOURCE_ROOTS.values()
            if (root / "lodo" / variant / method / "run.json").is_file()
        ),
        "elapsed_total_seconds": round((latest - earliest).total_seconds(), 2),
    }
    (DESTINATION / "progress.json").write_text(json.dumps(merged_progress, indent=2), encoding="utf-8")
    (DESTINATION / "merge_manifest.json").write_text(json.dumps({
        "protocol_sha256": merged_progress["protocol_sha256"],
        "sources": {name: path.relative_to(ROOT).as_posix() for name, path in SOURCE_ROOTS.items()},
        "combination_count": len(ALL_KEYS),
    }, indent=2), encoding="utf-8")
    print(f"merged={len(ALL_KEYS)}/{len(ALL_KEYS)}; destination={DESTINATION.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()

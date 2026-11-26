"""Resumable locked-protocol CV + seven-way ablation; outputs never overwrite source runs.

Full run estimate: 3 methods x 7 masks x (4 LOLO + 13 LODO folds) x 10 seeds.
Run from repo root: python exp_env/out/run_confirmatory.py
Optional diagnostic: --output-root exp_env/out/probe_protocol --seeds 42 --limit-combinations 1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

from src import config, features_full, mlp_experiment, splitting

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "exp_env/out/confirm_20261126/input/tables"
DEFAULT_OUTPUT = ROOT / "exp_env/out/confirm_20261126/results"
METHODS = {
    "hybrid": "features_mlp_hybrid",
    "hilbert_offline": "features_mlp_hilbert",
    "hilbert_block": "features_mlp_hilbert_block",
}
SEED_SET = list(range(42, 52))
GROUPS = {
    "Time": lambda cols: [c for c in cols if c.startswith("time_")],
    "Order": lambda cols: [c for c in cols if c.startswith("order_")],
    "Envelope": lambda cols: [c for c in cols if c.startswith("envelope_")],
    "Time_Order": lambda cols: [c for c in cols if c.startswith(("time_", "order_"))],
    "Time_Envelope": lambda cols: [c for c in cols if c.startswith(("time_", "envelope_"))],
    "Order_Envelope": lambda cols: [c for c in cols if c.startswith(("order_", "envelope_"))],
    "All_28": lambda cols: list(cols),
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_inputs() -> None:
    expected = Path(ROOT / "audit/PROTOCOL.sha256").read_text(encoding="ascii").split()[0]
    actual = digest(ROOT / "audit/PROTOCOL.md")
    if expected != actual:
        raise RuntimeError("PROTOCOL SHA-256 mismatch; stop before training")
    hash_file = ROOT / "exp_env/out/confirm_20261126/input_hashes.sha256"
    for line in hash_file.read_text(encoding="utf-8").splitlines():
        wanted, rel = line.split("  ", 1)
        path = ROOT / rel
        if not path.is_file() or digest(path) != wanted:
            raise RuntimeError(f"Input hash mismatch: {rel}")
    print(f"protocol_sha256={actual}; input_hashes_verified={len(hash_file.read_text().splitlines())}", flush=True)


def make_folds(manifest: pd.DataFrame, protocol: str, seeds: list[int]):
    if protocol == "lolo":
        base = splitting.leave_one_load_out_splits(manifest)
    elif protocol == "lodo":
        base = splitting.leave_one_defect_out_splits(manifest)
    else:
        raise ValueError(protocol)
    # Validate the split units directly before feeding the generic CV runner.
    load_by_file = manifest.drop_duplicates("file_id").set_index("file_id").load_hp
    defect_by_file = manifest.drop_duplicates("file_id").set_index("file_id").physical_defect_id.astype(str)
    for train, test in base:
        if set(train) & set(test):
            raise AssertionError(f"{protocol}: train/test file overlap")
        if protocol == "lolo" and set(load_by_file.loc[train]) & set(load_by_file.loc[test]):
            raise AssertionError("LOLO load overlap")
        if protocol == "lodo" and set(defect_by_file.loc[train]) & set(defect_by_file.loc[test]):
            raise AssertionError("LODO physical-defect overlap")
    return {seed: base for seed in seeds}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT.as_posix())
    parser.add_argument("--seeds", nargs="+", type=int, default=SEED_SET)
    parser.add_argument("--protocols", nargs="+", choices=("lolo", "lodo"), default=("lolo", "lodo"))
    parser.add_argument("--variants", nargs="+", choices=tuple(GROUPS), default=tuple(GROUPS))
    parser.add_argument("--methods", nargs="+", choices=tuple(METHODS), default=tuple(METHODS))
    parser.add_argument("--limit-combinations", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not set(args.seeds) <= set(SEED_SET):
        parser.error("seeds must be drawn from the locked 42..51 set")
    verify_frozen_inputs()

    output_root = (ROOT / args.output_root).resolve() if not Path(args.output_root).is_absolute() else Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    audit = mlp_experiment.load_and_audit_feature_tables(
        str(INPUT), METHODS, list(METHODS), "hybrid", list(config.CLASSES_4), 4, 12000,
        group_col="file_id", label_col="label", strat_col="class_label",
        expected_feature_count=28, expected_groups=(11, 10, 7),
    )
    tables = audit["feature_tables"]
    feature_cols = audit["feature_cols"]
    manifest = pd.read_csv(INPUT / "manifest_with_folds.csv", dtype={"file_id": str})
    manifest = manifest.drop_duplicates("file_id").reset_index(drop=True)
    variants = {name: set(select(feature_cols)) for name, select in GROUPS.items()}
    if any(len(v) not in (7, 10, 11, 17, 18, 21, 28) for v in variants.values()):
        raise AssertionError({name: len(cols) for name, cols in variants.items()})
    combos = [(protocol, variant, method)
              for protocol in args.protocols
              for variant in args.variants
              for method in args.methods]
    if args.limit_combinations:
        combos = combos[:args.limit_combinations]
    if args.dry_run:
        for protocol in args.protocols:
            folds = make_folds(manifest, protocol, args.seeds)
            print(f"{protocol}: folds/seed={len(next(iter(folds.values())))}; "
                  f"files={manifest.file_id.nunique()}; seeds={len(args.seeds)}")
        print(f"combinations={len(combos)}; model_fits={sum(len(make_folds(manifest, p, args.seeds)[args.seeds[0]]) for p, _, _ in combos) * len(args.seeds)}")
        print("dry_run=PASS; no model fit/output written")
        return 0
    progress_path = output_root / "progress.json"
    completed = set()
    if progress_path.exists():
        completed = set(json.loads(progress_path.read_text(encoding="utf-8")).get("completed", []))
    total_started = time.time()
    progress = {"protocol_sha256": digest(ROOT / "audit/PROTOCOL.md"),
                "seeds": args.seeds, "requested": ["|".join(c) for c in combos],
                "completed": sorted(completed), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    for combo_idx, (protocol, variant, method) in enumerate(combos, start=1):
        key = "|".join((protocol, variant, method))
        if key in completed:
            print(f"[{combo_idx}/{len(combos)}] skip completed {key}", flush=True)
            continue
        folds = make_folds(manifest, protocol, args.seeds)
        excluded = sorted(set(feature_cols) - variants[variant])
        started = time.time()
        print(f"[{combo_idx}/{len(combos)}] start {key}; folds={len(next(iter(folds.values())))} seeds={len(args.seeds)}", flush=True)
        result = mlp_experiment.run_cross_validation(
            method=method,
            table=tables[method],
            feature_cols=feature_cols,
            seeds=args.seeds,
            folds=folds,
            class_names=list(config.CLASSES_4),
            class_to_id={name: idx for idx, name in enumerate(config.CLASSES_4)},
            mlp_kwargs={"hidden_units": (32, 16), "dropout_rate": 0.1, "l2_reg": 1e-4},
            epochs=40, batch_size=32, learning_rate=1e-3,
            use_class_weight=False, variant=variant, keep_state=False,
            group_col="file_id", label_col="label", feature_mask=excluded,
        )
        pred = result["predictions"]
        windows = result["window_predictions"]
        for df in (pred, windows):
            if set(df["seed"].unique()) != set(args.seeds):
                raise AssertionError(f"{key}: missing seed output")
            for seed, group in df.groupby("seed"):
                if group.file_id.astype(str).nunique() != manifest.file_id.nunique():
                    raise AssertionError(f"{key} seed={seed}: not all source files predicted")
        combo_dir = output_root / protocol / variant / method
        combo_dir.mkdir(parents=True, exist_ok=True)
        pred.to_csv(combo_dir / "predictions_file_level.csv", index=False)
        windows.to_csv(combo_dir / "predictions_window_level.csv", index=False)
        (combo_dir / "run.json").write_text(json.dumps({
            "protocol": protocol, "variant": variant, "method": method,
            "feature_masked_to_zero": excluded, "seeds": args.seeds,
            "folds_per_seed": len(next(iter(folds.values()))),
            "elapsed_seconds": result["elapsed_seconds"],
            "protocol_sha256": digest(ROOT / "audit/PROTOCOL.md"),
        }, indent=2), encoding="utf-8")
        completed.add(key)
        progress["completed"] = sorted(completed)
        progress["last_elapsed_seconds"] = result["elapsed_seconds"]
        progress["elapsed_total_seconds"] = round(time.time() - total_started, 2)
        progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
        print(f"[{combo_idx}/{len(combos)}] done {key}; elapsed={result['elapsed_seconds']:.1f}s; files={pred.file_id.nunique()}; windows={len(windows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

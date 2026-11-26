"""Aggregate locked-protocol OOF files and physical-defect cluster bootstrap."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("hybrid", "hilbert_offline", "hilbert_block")
VARIANTS = ("Time", "Order", "Envelope", "Time_Order", "Time_Envelope", "Order_Envelope", "All_28")
CLASSES = ("Normal", "IR", "OR", "B")
CLASS_IDS = {name: i for i, name in enumerate(CLASSES)}
N_BOOT = 2000
BOOT_SEED = 20240
ALPHA = 0.05
NI_MARGIN = 0.03


def fixed_f1(truth: np.ndarray, pred: np.ndarray) -> float:
    code = truth.astype(np.int64) * 4 + pred.astype(np.int64)
    cm = np.bincount(code, minlength=16).reshape(4, 4)
    tp = np.diag(cm).astype(float)
    denom = 2*tp + cm.sum(axis=0)-tp + cm.sum(axis=1)-tp
    f1 = np.divide(2*tp, denom, out=np.zeros(4, dtype=float), where=denom > 0)
    return float(f1.mean())


def summarize_protocol(protocol_dir: Path) -> None:
    protocol = protocol_dir.name
    frames = {}
    files = None
    cluster_map = None
    for variant in VARIANTS:
        for method in METHODS:
            path = protocol_dir / variant / method / "predictions_file_level.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing combination output: {path}")
            df = pd.read_csv(path)
            required = {"seed", "file_id", "y_true", "y_pred", "physical_defect_id"}
            if not required.issubset(df.columns):
                raise ValueError(f"{path}: missing {sorted(required-set(df.columns))}")
            if df.duplicated(["seed", "file_id"]).any():
                raise ValueError(f"{path}: duplicate OOF file prediction")
            this_files = set(df.file_id.astype(str))
            if files is None:
                files = this_files
                cluster_map = df.drop_duplicates("file_id").set_index("file_id").physical_defect_id.astype(str)
            elif this_files != files:
                raise ValueError(f"{path}: file coverage differs from other conditions")
            frames[(variant, method)] = df

    assert files is not None and cluster_map is not None
    cluster_ids = sorted(cluster_map.unique())
    rng = np.random.default_rng(BOOT_SEED)
    # Shared cluster draws across every variant/method preserve pairing.
    draws = [rng.choice(cluster_ids, size=len(cluster_ids), replace=True) for _ in range(N_BOOT)]
    sorted_files = sorted(files)
    file_positions = {fid: idx for idx, fid in enumerate(sorted_files)}
    cluster_positions = {
        cluster: [file_positions[fid] for fid in cluster_map.index[cluster_map == cluster].tolist()]
        for cluster in cluster_ids
    }
    sampled_positions = [np.asarray([i for cluster in draw for i in cluster_positions[cluster]], dtype=int)
                         for draw in draws]
    bootstrap_scores: dict[tuple[str, str], np.ndarray] = {}
    point_scores: dict[tuple[str, str], float] = {}
    seed_rows, class_rows, cm_rows = [], [], []
    for (variant, method), df in frames.items():
        per_seed = []
        seed_arrays = []
        for seed, group in df.groupby("seed", sort=True):
            g = group.set_index(group.file_id.astype(str))
            if len(g) != len(files) or set(g.index) != files:
                raise ValueError(f"{protocol}/{variant}/{method}/seed{seed}: incomplete OOF file predictions")
            ordered = g.loc[sorted_files]
            yt = ordered.y_true.map(CLASS_IDS).to_numpy(dtype=int)
            yp = ordered.y_pred.map(CLASS_IDS).to_numpy(dtype=int)
            acc = float(accuracy_score(yt, yp))
            f1 = fixed_f1(yt, yp)
            recall = recall_score(yt, yp, labels=np.arange(4), average=None, zero_division=0)
            support = np.bincount(yt, minlength=4)
            cm = confusion_matrix(yt, yp, labels=np.arange(4))
            per_seed.append((acc, f1))
            seed_arrays.append((yt, yp))
            seed_rows.append({"protocol": protocol, "variant": variant, "method": method,
                              "seed": int(seed), "accuracy": acc, "macro_f1": f1})
            for idx, label in enumerate(CLASSES):
                class_rows.append({"protocol": protocol, "variant": variant, "method": method,
                                   "seed": int(seed), "class": label,
                                   "support": int(support[idx]), "recall": float(recall[idx])})
            for i, true_label in enumerate(CLASSES):
                for j, pred_label in enumerate(CLASSES):
                    cm_rows.append({"protocol": protocol, "variant": variant, "method": method,
                                    "seed": int(seed), "true": true_label,
                                    "pred": pred_label, "count": int(cm[i, j])})

        point_scores[(variant, method)] = float(np.mean([x[1] for x in per_seed]))
        # For each shared cluster draw, average fixed-four-class F1 across seeds.
        boot_by_draw = np.mean(np.stack([
            np.asarray([fixed_f1(yt[idx], yp[idx]) for idx in sampled_positions])
            for yt, yp in seed_arrays
        ], axis=0), axis=0)
        bootstrap_scores[(variant, method)] = boot_by_draw

    summary_rows = []
    seed_frame = pd.DataFrame(seed_rows)
    for (variant, method), group in seed_frame.groupby(["variant", "method"], sort=False):
        bs = bootstrap_scores[(variant, method)]
        summary_rows.append({
            "protocol": protocol, "variant": variant, "method": method,
            "n_files": len(files), "n_physical_groups": len(cluster_ids),
            "n_seeds": group.seed.nunique(),
            "accuracy_mean": group.accuracy.mean(),
            "accuracy_sd_seeds": group.accuracy.std(ddof=1),
            "macro_f1_mean": group.macro_f1.mean(),
            "macro_f1_sd_seeds": group.macro_f1.std(ddof=1),
            "macro_f1_ci_lo_defect": np.percentile(bs, 100*ALPHA/2),
            "macro_f1_ci_hi_defect": np.percentile(bs, 100*(1-ALPHA/2)),
        })

    delta_rows = []
    for variant in VARIANTS:
        reference = bootstrap_scores[(variant, "hilbert_offline")]
        for candidate in ("hybrid", "hilbert_block"):
            delta = bootstrap_scores[(variant, candidate)] - reference
            lo, hi = np.percentile(delta, [100*ALPHA/2, 100*(1-ALPHA/2)])
            if lo >= -NI_MARGIN:
                decision = "YES"
            elif hi < -NI_MARGIN:
                decision = "NO"
            else:
                decision = "NOT CONCLUSIVE"
            delta_rows.append({"protocol": protocol, "variant": variant,
                               "candidate": candidate, "reference": "hilbert_offline",
                               "delta_macro_f1_mean": point_scores[(variant, candidate)] - point_scores[(variant, "hilbert_offline")],
                               "ci_lo_defect": float(lo), "ci_hi_defect": float(hi),
                               "margin": NI_MARGIN, "noninferiority": decision})

    pd.DataFrame(summary_rows).to_csv(protocol_dir / "summary_by_method_variant.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(protocol_dir / "metrics_by_seed.csv", index=False)
    pd.DataFrame(class_rows).to_csv(protocol_dir / "recall_support_by_class_seed.csv", index=False)
    cm = pd.DataFrame(cm_rows).groupby(
        ["protocol", "variant", "method", "true", "pred"], as_index=False
    )["count"].sum()
    cm.to_csv(protocol_dir / "confusion_counts_over_seeds.csv", index=False)
    pd.DataFrame(delta_rows).to_csv(protocol_dir / "paired_delta_noninferiority.csv", index=False)
    print(f"{protocol}: summaries={len(summary_rows)} deltas={len(delta_rows)} files={len(files)} clusters={len(cluster_ids)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="exp_env/out/confirm_20261126/results")
    parser.add_argument("protocol", choices=("lolo", "lodo", "all"))
    args = parser.parse_args()
    base = Path(args.results)
    for protocol in (("lolo", "lodo") if args.protocol == "all" else (args.protocol,)):
        summarize_protocol(base / protocol)


if __name__ == "__main__":
    main()

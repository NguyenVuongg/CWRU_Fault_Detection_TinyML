"""Generate train-only visual spectrum audits for fixed 2300–3800 Hz band."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

from src import io_utils, splitting

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "exp_env/out/confirm_20261126"
MANIFEST_PATH = RUN / "input/tables/manifest_with_folds.csv"
OUT = RUN / "band_review"
BAND = (2300.0, 3800.0)
FS_TARGET = 12_000.0


def raw_path(file_id: str) -> Path:
    hits = list((ROOT / "data/raw").rglob(f"{file_id}.mat"))
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one raw MAT for {file_id}, found {len(hits)}")
    return hits[0]


def spectra(manifest: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    result = {}
    for row in manifest.itertuples(index=False):
        x = io_utils.load_de_signal_resampled(
            raw_path(str(row.file_id)), row.resolved_sample_rate_hz, FS_TARGET
        )
        f, pxx = welch(x, fs=FS_TARGET, window="hann", nperseg=8192,
                       noverlap=4096, detrend="constant", scaling="density")
        result[str(row.file_id)] = (f, 10*np.log10(np.maximum(pxx, np.finfo(float).tiny)))
    return result


def plot_split(name: str, heldout: str, train_ids: list[str], test_ids: list[str],
               meta: pd.DataFrame, cache: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    split_dir = OUT / name
    split_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True, sharey=True)
    for ax, label in zip(axes, ("IR", "OR", "B", "Normal")):
        ids = [fid for fid in train_ids if str(meta.loc[fid, "label"]) == label]
        stack = np.vstack([cache[fid][1] for fid in ids])
        freqs = cache[ids[0]][0]
        median = np.median(stack, axis=0)
        lo, hi = np.percentile(stack, [10, 90], axis=0)
        ax.plot(freqs, median, lw=1.0, label=f"train median, n={len(ids)}")
        ax.fill_between(freqs, lo, hi, alpha=0.2, label="train P10–P90")
        ax.axvspan(*BAND, color="orange", alpha=0.17, label="fixed BPF 2300–3800 Hz")
        ax.set_xlim(0, 5000)
        ax.set_ylabel(f"{label}\nPSD (dB/Hz)")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Frequency (Hz)")
    fig.suptitle(f"Train-only band review — {name}; held out: {heldout}")
    fig.tight_layout()
    image = split_dir / f"{heldout.replace('|','_').replace(':','_')}.png"
    fig.savefig(image, dpi=120)
    plt.close(fig)
    sidecar = {
        "protocol": name, "heldout_group": heldout,
        "train_file_ids": train_ids, "test_file_ids": test_ids,
        "fixed_band_hz": list(BAND), "review_status": "pending_visual_review",
        "reviewer": None, "qualitative_note": None,
        "plot": image.relative_to(ROOT).as_posix(),
    }
    image.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_PATH, dtype={"file_id": str})
    files = manifest.drop_duplicates("file_id").set_index("file_id")
    cache = spectra(files.reset_index())
    protocols = {
        "lolo": splitting.leave_one_load_out_splits(files.reset_index()),
        "lodo": splitting.leave_one_defect_out_splits(files.reset_index()),
    }
    for protocol, splits in protocols.items():
        for idx, (train_ids, test_ids) in enumerate(splits):
            if protocol == "lolo":
                heldout = f"load_hp={float(files.loc[test_ids[0], 'load_hp']):g}"
            else:
                heldout = str(files.loc[test_ids[0], "physical_defect_id"])
            plot_split(protocol, heldout, train_ids, test_ids, files, cache)
        print(f"{protocol}: folds={len(splits)} plots={len(splits)} train-only")
    print(f"output={OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

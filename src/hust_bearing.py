"""Local HUST Bearing manifest and train-only Hybrid band survey."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import welch

from . import band_survey, config_hust_bearing as cfg, dsp, io_utils
from .config import bearing_fault_frequencies


def discover_manifest() -> pd.DataFrame:
    manifest = io_utils.discover_native_manifest(
        cfg.DATA_ROOT, sampling_rate_hz=cfg.FS_HZ, file_glob="*.mat",
        filename_pattern=r"(?P<label>IB|IO|OB|[BION])(?P<size>[4-8])0(?P<load>[024])",
        signal_key="data", rpm_key="fs", rpm_scale=60.0,
    )
    if manifest["rpm"].isna().any() or set(manifest["label"]) != set(cfg.LABELS):
        raise ValueError("HUST Bearing needs steady-state shaft frequency and all seven labels.")
    manifest["file_id"] = manifest["file_id"].str.removesuffix(".mat")
    manifest["bearing_model"] = "620" + manifest.pop("size")
    manifest["load_w"] = manifest.pop("load").astype(int) * 100
    manifest["physical_defect_id"] = manifest["label"] + "|" + manifest["bearing_model"]
    manifest["resolved_sample_rate_source"] = "HUST Bearing dataset documentation"
    return manifest


def survey_bands(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score harmonic contrast for each band using the supplied training files."""
    psd_rows, scores = [], []
    bands = tuple(dict.fromkeys((*cfg.CANDIDATE_BANDS_HZ, cfg.BAND_HZ)))
    start = cfg.WARMUP
    stop = start + round(cfg.SURVEY_SECONDS * cfg.FS_HZ)
    for row in train.itertuples(index=False):
        raw = io_utils.load_signal(row.file_path, row.signal_key)[:stop]
        freq, raw_psd = welch(raw[start:], cfg.FS_HZ, nperseg=cfg.SURVEY_FFT_SEGMENT)
        psd_rows.append((row.label, raw_psd / raw_psd.sum()))
        if row.label == "N":
            continue
        center = bearing_fault_frequencies(row.rpm, cfg.GEOMETRY_BY_MODEL[str(row.bearing_model)])
        families = [cfg.FAULT_FAMILIES[code] for code in row.label]
        for low, high in bands:
            env = dsp.envelope_by_method(
                raw, cfg.FS_HZ, band=(low, high), method="hybrid",
                lp_cutoff=cfg.LP_CUTOFF_HZ, **cfg.ENVELOPE_OPTIONS["hybrid"],
            )
            env_freq, env_psd = welch(env[start:], cfg.FS_HZ, nperseg=cfg.SURVEY_FFT_SEGMENT)
            contrasts = [
                contrast for family in families
                for contrast in band_survey.harmonic_contrasts_db(env_freq, env_psd, center[family])
            ]
            scores.append({
                "file_id": row.file_id, "label": row.label,
                "band_low_hz": low, "band_high_hz": high,
                "raw_power_pct": 100 * raw_psd[(freq >= low) & (freq <= high)].sum() / raw_psd.sum(),
                "contrast_db": np.median(contrasts),
            })
    by_file = pd.DataFrame(scores)
    summary = band_survey.summarize_bands(by_file, cfg.FS_HZ, cfg.BAND_HZ).rename(
        columns={f"contrast_db_{label}": label for label in cfg.LABELS}
    ).reset_index()
    median_psd = pd.DataFrame({
        label: np.median([psd for name, psd in psd_rows if name == label], axis=0)
        for label in cfg.LABELS
    }, index=pd.Index(freq, name="frequency_hz"))
    return summary, by_file, median_psd

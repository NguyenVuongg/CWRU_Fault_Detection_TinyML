"""Train-set evidence for comparing Hybrid envelope bandpass candidates."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from . import dsp, io_utils
from .config import bearing_fault_frequencies


BAND_COLUMNS = ["band_low_hz", "band_high_hz"]


def harmonic_contrasts_db(freq, power, fundamental):
    """Return local peak-to-background ratios of the first three harmonics."""
    tiny = np.finfo(float).tiny
    contrasts = []
    for harmonic in (1, 2, 3):
        target = harmonic * fundamental
        tolerance = max(4.0, 0.03 * target)
        distance = np.abs(freq - target)
        peak = power[distance <= tolerance].max()
        background = power[
            (distance >= max(10.0, 2 * tolerance)) & (distance <= max(30.0, 4 * tolerance))
        ]
        contrasts.append(10 * np.log10(max(peak, tiny) / max(np.median(background), tiny)))
    return contrasts


def summarize_bands(by_file, fs, selected_band):
    """Aggregate file scores by class and mark the band configured for Hybrid."""
    grouped = by_file.groupby([*BAND_COLUMNS, "label"])
    by_class = grouped["contrast_db"].median().unstack()
    summary = by_class.add_prefix("contrast_db_")
    summary["mean_class_contrast_db"] = by_class.mean(axis=1)
    summary["min_class_contrast_db"] = by_class.min(axis=1)
    summary["weakest_class"] = by_class.idxmin(axis=1)
    summary["n_fault_files"] = by_file.groupby(BAND_COLUMNS)["file_id"].nunique()
    q_errors = []
    for low, high in summary.index:
        scale = dsp.hybrid_sin_wc(fs, band=(low, high), q_mode="minimax")
        extrema = np.array([low, high, np.clip(fs / 4, low, high)])
        gain = np.sin(2 * np.pi * extrema / fs) / scale
        q_errors.append(100 * np.max(np.abs(gain - 1)))
    summary["max_q_gain_error_pct"] = q_errors
    selected_band = tuple(selected_band)
    summary["configured_band"] = summary.index == selected_band
    selected_score = summary.loc[selected_band, "mean_class_contrast_db"]
    summary["delta_mean_vs_configured_db"] = summary["mean_class_contrast_db"] - selected_score
    return summary.sort_values("mean_class_contrast_db", ascending=False)


def comparison_table(summary):
    """Create the readable band comparison displayed in the notebooks."""
    by_class = {
        column: f"{column.removeprefix('contrast_db_')} (dB)"
        for column in summary if column.startswith("contrast_db_")
    }
    names = {
        "configured_band": "BPF đang dùng",
        "mean_class_contrast_db": "Trung bình (dB)",
        "delta_mean_vs_configured_db": "Chênh với BPF đang dùng (dB)",
        "min_class_contrast_db": "Lớp yếu nhất (dB)",
        "weakest_class": "Tên lớp yếu nhất",
        "max_q_gain_error_pct": "Sai lệch Q tối đa (%)",
        **by_class,
    }
    table = summary[list(names)].rename(columns=names).round(2)
    table["BPF đang dùng"] = table["BPF đang dùng"].map({True: "Có", False: ""})
    table.index = pd.Index([f"{low:g}–{high:g}" for low, high in table.index], name="Dải BPF (Hz)")
    return table


def survey_cwru_bands(train, bands, *, fs, warmup, seconds, nperseg, lp_cutoff, geometry, envelope_options):
    """Score CWRU fault records using the dataset's native DSP settings."""
    families = {"B": "BSF", "IR": "BPFI", "OR": "BPFO"}
    stop = warmup + round(seconds * fs)
    rows = []
    for record in train.loc[train["label"].isin(families)].itertuples(index=False):
        raw = io_utils.load_de_signal_resampled(
            Path(record.file_path), record.resolved_sample_rate_hz, fs,
        )[:stop]
        raw_freq, raw_psd = welch(raw[warmup:], fs, nperseg=nperseg)
        fundamental = bearing_fault_frequencies(record.rpm, geometry)[families[record.label]]
        for low, high in bands:
            envelope = dsp.envelope_by_method(
                raw, fs, band=(low, high), method="hybrid", lp_cutoff=lp_cutoff, **envelope_options,
            )
            freq, power = welch(envelope[warmup:], fs, nperseg=nperseg)
            contrasts = harmonic_contrasts_db(freq, power, fundamental)
            in_band = (raw_freq >= low) & (raw_freq <= high)
            rows.append({
                "band_low_hz": low, "band_high_hz": high, "file_id": record.file_id,
                "label": record.label, "load_hp": record.load_hp, "defect_group": record.physical_defect_id,
                "raw_power_pct": 100 * raw_psd[in_band].sum() / raw_psd.sum(),
                "h1_db": contrasts[0], "h2_db": contrasts[1], "h3_db": contrasts[2],
                "contrast_db": np.median(contrasts),
            })
    return pd.DataFrame(rows)

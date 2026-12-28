"""Repeat the CWRU 12 kHz band survey with full-record Hilbert envelopes.

Run from the repository root with .venv/Scripts/python.exe.
The notebook 03 split (seed 42, hold out fold 0) and scoring interval are fixed.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.signal import butter, freqz, sosfreqz, welch

from src import config, dsp, io_utils, splitting
from src.band_survey import harmonic_contrasts_db

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "notebooks/giai_doan_1_tien_xu_ly/outputs/tables"
OUTPUT = ROOT / "reports/BaoCao/khao_sat_hilbert"
FS = config.SCOPE["sampling_rate_hz"]
WARMUP = config.WARMUP_SAMPLES
STOP = WARMUP + 2 * FS
NPERSEG = 8192
SEED = 42
MAIN_BAND = tuple(map(int, config.RESONANCE_BAND_HZ))
BANDS = (
    MAIN_BAND, (2000, 5000), (2300, 3800), (2400, 3400), (2500, 4000),
    (2500, 4500), (3000, 5000), (2500, 3500), (1000, 3000),
)
FAULT_HARMONIC = {"IR": "BPFI", "OR": "BPFO", "B": "BSF"}


def survey(manifest):
    rows = []
    for record in manifest.itertuples(index=False):
        raw = io_utils.load_de_signal_resampled(
            ROOT / record.file_path, record.resolved_sample_rate_hz, FS
        )
        if len(raw) < STOP:
            raise ValueError(f"Record too short for the survey interval: {record.file_id}")
        frequency, power = welch(raw[WARMUP:STOP], FS, nperseg=NPERSEG)
        fundamental = config.bearing_fault_frequencies(record.rpm)[FAULT_HARMONIC[record.label]]
        for low, high in BANDS:
            envelope = dsp.hilbert_envelope(raw, FS, band=(low, high), remove_dc=True)
            env_freq, env_power = welch(envelope[WARMUP:STOP], FS, nperseg=NPERSEG)
            contrasts = harmonic_contrasts_db(env_freq, env_power, fundamental)
            in_band = (frequency >= low) & (frequency <= high)
            rows.append({
                "file_id": record.file_id, "label": record.label, "load_hp": record.load_hp,
                "low_hz": low, "high_hz": high, "raw_power_pct": 100 * power[in_band].sum() / power.sum(),
                "h1_db": contrasts[0], "h2_db": contrasts[1], "h3_db": contrasts[2],
                "median_harmonics_db": float(np.median(contrasts)),
            })
    return pd.DataFrame(rows)


def digital_response():
    h3 = 3 * config.bearing_fault_frequencies(max(config.NOMINAL_RPM_BY_LOAD.values()))["BPFI"]
    nyquist = FS / config.ENV_DECIM / 2

    def gains(cutoff):
        sos = butter(dsp.BENCHMARK_LOWPASS_ORDER, cutoff, fs=FS, output="sos")
        _, response = sosfreqz(sos, worN=[h3, nyquist], fs=FS)
        return 20 * np.log10(np.abs(response))

    lower = brentq(lambda fc: gains(fc)[0] + 1, 100, 2000)
    upper = brentq(lambda fc: gains(fc)[1] + 20, 100, 2000)
    rows = []
    for fc in (500, lower, config.LP_CUTOFF_HZ, upper):
        gain_h3, gain_nyquist = gains(fc)
        rows.append({"cutoff_hz": fc, "bpfi_h3_hz": h3, "h3_gain_db": gain_h3,
                     "nyquist_hz": nyquist, "nyquist_gain_db": gain_nyquist})
    pole = 0.995
    dc_freq = FS / np.pi * np.arctan((1 - pole) / (1 + pole))
    lowest_bsf = min(config.bearing_fault_frequencies(rpm)["BSF"] for rpm in config.NOMINAL_RPM_BY_LOAD.values())
    _, rates = freqz([1, -1], [1, -pole], worN=[lowest_bsf], fs=FS)
    pd.DataFrame([{"pole": pole, "cutoff_relative_to_passband_hz": dc_freq,
                   "lowest_nominal_bsf_hz": lowest_bsf, "gain_at_bsf_db": 20 * np.log10(abs(rates[0]))}
                  ]).to_csv(OUTPUT / "dc_response.csv", index=False)
    return pd.DataFrame(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(TABLES / "manifest_clean.csv")
    folds = splitting.add_stratified_group_fold_assignments(manifest, seeds=(SEED,), n_splits=4)
    training_faults = folds.loc[folds[f"fold_seed_{SEED}"].ne(0) & folds.label.isin(FAULT_HARMONIC)]
    scores = survey(training_faults)
    band_keys = ["low_hz", "high_hz"]
    class_scores = scores.groupby([*band_keys, "label"]).median_harmonics_db.median().unstack()
    summary = class_scores.rename(columns=lambda label: f"{label}_db")
    summary["mean_class_db"] = class_scores.mean(axis=1)
    summary["weakest_class_db"] = class_scores.min(axis=1)
    summary["weakest_class"] = class_scores.idxmin(axis=1)
    summary["n_fault_files"] = scores.groupby(band_keys).file_id.nunique()
    summary = summary.sort_values("mean_class_db", ascending=False)
    scores.to_csv(OUTPUT / "hilbert_band_by_file.csv", index=False)
    summary.to_csv(OUTPUT / "hilbert_band_summary.csv")
    digital_response().to_csv(OUTPUT / "lpf_response.csv", index=False)
    phase = np.arange(65536) * (2 * np.pi / 65536)
    i = np.abs(np.cos(phase))
    rows = []
    for label, gain in (
        ("balanced", 1.0),
        ("2000_or_4000_hz", np.sin(np.pi / 3) / dsp.hybrid_sin_wc(FS, MAIN_BAND)),
        ("3000_hz", 1 / dsp.hybrid_sin_wc(FS, MAIN_BAND)),
    ):
        q = gain * np.abs(np.sin(phase))
        magnitude = dsp.ALPHA_MAX_MINMAX * np.maximum(i, q) + dsp.BETA_MIN_MINMAX * np.minimum(i, q)
        rows.append({"case": label, "q_gain": gain, "phase_mean_gain": magnitude.mean(),
                     "phase_mean_gain_db": 20 * np.log10(magnitude.mean())})
    pd.DataFrame(rows).to_csv(OUTPUT / "tone_bias.csv", index=False)
    print(summary.round(3))


if __name__ == "__main__":
    main()

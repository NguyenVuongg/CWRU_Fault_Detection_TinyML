# -*- coding: utf-8 -*-
"""
src/features_full.py
=========================
"""

import numpy as np
from scipy.stats import kurtosis, skew
from pathlib import Path

from . import dsp
from .config import (bearing_fault_frequencies, make_class_label,
                     SKF_6205_GEOMETRY,
                     SCOPE, WARMUP_SAMPLES)
from .order import MERGE_REFERENCE_RPM, extract_order_features


# ============================================================================
# ĐỊNH DANH FILE GỐC cho File-based Split
# ============================================================================
def make_file_id(file_path) -> str:
    """Định danh FILE GỐC — KHÔNG được chứa chỉ số cửa sổ.
    Đây là khóa mà splitting.file_based_split() dùng để tách train/test và
    ngăn rò rỉ dữ liệu giữa các cửa sổ trượt CHỒNG LẤN của cùng một file.
    """
    return Path(file_path).stem


# ============================================================================
# NHÓM A - Miền thời gian (5 đặc trưng)
# ============================================================================
def extract_time_domain_features(x, prefix="time"):
    """Năm đặc trưng miền thời gian dùng cho MLP."""
    x = np.asarray(x, dtype=np.float64)
    feats = {
        "std": np.std(x),
        "rms": np.sqrt(np.mean(x ** 2)),
        "peak": np.max(np.abs(x)),
        "kurtosis": kurtosis(x),
        "skewness": skew(x),
    }
    return {f"{prefix}_{k}": v for k, v in feats.items()}


# ============================================================================
# NHÓM B - Phổ Order 
# ============================================================================
def extract_order_domain_features(x, fs, rpm, target_names=("f_rot", "BPFO", "BPFI", "BSF"),
                                   harmonics=(1, 2, 3), search_width_hz=3.0,
                                   geometry=SKF_6205_GEOMETRY, reference_rpm=MERGE_REFERENCE_RPM, *,
                                   merge_unresolvable=True):
    freqs, mag = dsp.compute_fft(x, fs)
    return extract_order_features(
        freqs, mag, rpm, target_names=target_names, harmonics=harmonics,
        search_width_hz=search_width_hz, geometry=geometry, prefix="order",
        reference_rpm=reference_rpm, merge_unresolvable=merge_unresolvable,
    )


# ============================================================================
# NHÓM C - Phổ Envelope
# ============================================================================
def extract_envelope_features_from_envelope(envelope, fs, rpm,
                                             target_names=("BPFO", "BPFI", "BSF"),
                                             harmonics=(1, 2, 3), search_width_hz=3.0,
                                             geometry=SKF_6205_GEOMETRY,
                                             reference_rpm=MERGE_REFERENCE_RPM, *,
                                             merge_unresolvable=True):
    envelope = np.asarray(envelope, dtype=np.float64)
    if not target_names:
        return extract_time_domain_features(envelope, prefix="envelope")
    freqs, mag = dsp.compute_fft(envelope, fs)
    return extract_order_features(
        freqs, mag, rpm, target_names=target_names, harmonics=harmonics,
        search_width_hz=search_width_hz, geometry=geometry, prefix="envelope",
        reference_rpm=reference_rpm, merge_unresolvable=merge_unresolvable,
    )


def extract_envelope_features(x, fs, rpm, band_hz=None,
                               lp_cutoff_hz=dsp.BENCHMARK_LP_CUTOFF_HZ,
                               bandpass_order=dsp.BENCHMARK_BANDPASS_ORDER,
                               lowpass_order=dsp.BENCHMARK_LOWPASS_ORDER,
                               target_names=("BPFO", "BPFI", "BSF"),
                               harmonics=(1, 2, 3), search_width_hz=3.0,
                               geometry=SKF_6205_GEOMETRY,
                               *, method="hybrid", envelope_kwargs=None,
                               envelope_decimation=dsp.ENV_DECIM, reference_rpm=MERGE_REFERENCE_RPM,
                               merge_unresolvable=True):
    envelope = dsp.envelope_by_method(
        x, fs, band=band_hz, method=method, lp_cutoff=lp_cutoff_hz,
        bandpass_order=bandpass_order, lowpass_order=lowpass_order,
        rpm=rpm,
        **(envelope_kwargs or {}),
    )
    envelope, envelope_fs = dsp.decimate_envelope(
        envelope, fs, factor=envelope_decimation, lp_cutoff=lp_cutoff_hz
    )
    return extract_envelope_features_from_envelope(
        envelope, envelope_fs, rpm, target_names=target_names, harmonics=harmonics,
        search_width_hz=search_width_hz, geometry=geometry, reference_rpm=reference_rpm,
        merge_unresolvable=merge_unresolvable,
    )


# ============================================================================
# GHÉP CẢ 3 NHÓM
# ============================================================================
def extract_full_feature_vector(x, fs, rpm, band_hz=None, envelope_window=None,
                                 envelope_fs=None,
                                 order_target_names=("f_rot", "BPFO", "BPFI", "BSF"),
                                 envelope_target_names=("BPFO", "BPFI", "BSF"),
                                 harmonics=(1, 2, 3), search_width_hz=3.0,
                                 geometry=SKF_6205_GEOMETRY,
                                 lp_cutoff_hz=dsp.BENCHMARK_LP_CUTOFF_HZ,
                                 bandpass_order=dsp.BENCHMARK_BANDPASS_ORDER,
                                 lowpass_order=dsp.BENCHMARK_LOWPASS_ORDER,
                                 envelope_method="hybrid", envelope_kwargs=None, *,
                                 envelope_decimation=dsp.ENV_DECIM, reference_rpm=MERGE_REFERENCE_RPM,
                                 merge_unresolvable=True):
    """Extract the configured statistics and harmonics for a window.

    Set merge_unresolvable=False to retain a column per harmonic, including
    targets that may use the same FFT bins.
    """
    feats = {}
    feats.update(extract_time_domain_features(x))
    if order_target_names:
        feats.update(extract_order_domain_features(
            x, fs, rpm, target_names=order_target_names, harmonics=harmonics,
            search_width_hz=search_width_hz, geometry=geometry, reference_rpm=reference_rpm,
            merge_unresolvable=merge_unresolvable,
        ))
    
    if envelope_window is not None:
        feats.update(extract_envelope_features_from_envelope(
            envelope_window, fs if envelope_fs is None else envelope_fs,
            rpm, target_names=envelope_target_names,
            harmonics=harmonics, search_width_hz=search_width_hz, geometry=geometry,
            reference_rpm=reference_rpm, merge_unresolvable=merge_unresolvable,
        ))
    else:
        feats.update(extract_envelope_features(
            x, fs, rpm, band_hz=band_hz, lp_cutoff_hz=lp_cutoff_hz,
            bandpass_order=bandpass_order, lowpass_order=lowpass_order,
            target_names=envelope_target_names, harmonics=harmonics,
            search_width_hz=search_width_hz, geometry=geometry,
            method=envelope_method, envelope_kwargs=envelope_kwargs,
            envelope_decimation=envelope_decimation, reference_rpm=reference_rpm,
            merge_unresolvable=merge_unresolvable,
        ))
    return feats


def build_full_feature_table(manifest_df, band_hz=None,
                              load_de_signal_fn=None,
                              window_size=2048, stride=1024,
                              warmup_samples=None,
                              target_fs_hz=None,
                              lp_cutoff_hz=dsp.BENCHMARK_LP_CUTOFF_HZ,
                              bandpass_order=dsp.BENCHMARK_BANDPASS_ORDER,
                              lowpass_order=dsp.BENCHMARK_LOWPASS_ORDER,
                              envelope_method="hybrid",
                              envelope_kwargs=None, *, kurtogram_bands=None,
                              keep_native_rate=False, envelope_decimation=dsp.ENV_DECIM,
                              signal_loader=None, merge_unresolvable=None,
                              geometry_by_model=None, **kwargs):
    """Trích đặc trưng với dải BPF cố định, lấy mặc định theo tần số DSP.

    keep_native_rate uses a single acquisition rate from the manifest and
    keeps separate harmonic columns by default.
    geometry_by_model maps manifest bearing_model values to bearing geometry
    when recordings in one table come from multiple models.
    The only raw conversion allowed is CWRU Normal at 48 kHz in the 12 kHz
    experiment. `kurtogram_bands` is accepted for older callers.
    """
    import pandas as pd
    from . import io_utils

    if signal_loader is not None and (not keep_native_rate or load_de_signal_fn is not None):
        raise ValueError("signal_loader is for the native pipeline and takes (path, signal_key).")
    if merge_unresolvable is None:
        merge_unresolvable = not keep_native_rate
    if geometry_by_model is not None:
        if merge_unresolvable:
            raise ValueError("Keep separate harmonic columns for per-model bearing geometry.")
        if "bearing_model" not in manifest_df:
            raise ValueError("The manifest needs a bearing_model column for per-model geometry.")
        unknown_models = set(manifest_df["bearing_model"].astype(str)) - geometry_by_model.keys()
        if unknown_models:
            raise ValueError(f"Missing geometry for bearing models {sorted(unknown_models)}.")
    if keep_native_rate:
        manifest_df = io_utils.prepare_native_manifest(manifest_df)
        native_rate = manifest_df["resolved_sample_rate_hz"].iloc[0]
        if target_fs_hz is not None and target_fs_hz != native_rate:
            raise ValueError("target_fs_hz differs from the native acquisition rate.")
        target_fs_hz = native_rate
    else:
        target_fs_hz = SCOPE["sampling_rate_hz"] if target_fs_hz is None else target_fs_hz
    target_fs_hz = float(target_fs_hz)
    if not np.isfinite(target_fs_hz) or target_fs_hz <= 0:
        raise ValueError("target_fs_hz must be positive and finite.")
    warmup_samples = WARMUP_SAMPLES if warmup_samples is None else int(warmup_samples)
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size và stride phải là số nguyên dương.")
    if not isinstance(envelope_decimation, (int, np.integer)) or envelope_decimation < 1:
        raise ValueError("envelope_decimation must be a positive integer.")
    if window_size % envelope_decimation or stride % envelope_decimation:
        raise ValueError(
            f"window_size và stride phải chia hết cho envelope_decimation={envelope_decimation}."
        )

    dsp_method = dsp.ENVELOPE_METHOD_ALIASES.get(envelope_method, envelope_method)
    if dsp_method not in dsp.BENCHMARK_ENVELOPE_METHODS:
        raise ValueError(f"envelope_method={envelope_method!r} không được hỗ trợ.")
    fixed_band = dsp.resolve_envelope_band(dsp_method, target_fs_hz, band_hz)
    required_manifest_columns = (
        "resolved_sample_rate_hz", "resolved_sample_rate_source", "rpm", "rpm_source",
    )
    missing_manifest_columns = [
        column for column in required_manifest_columns
        if column not in manifest_df.columns
    ]
    if missing_manifest_columns:
        raise ValueError(
            "manifest_df thiếu cột bắt buộc "
            f"{missing_manifest_columns}; feature build chỉ đọc metadata từ manifest."
        )

    requires_rpm = kwargs.get("order_target_names", ("f_rot",)) or kwargs.get("envelope_target_names", ("BPFO",))
    rows = []
    file_id_registry: dict[str, str] = {}
    for _, row in manifest_df.iterrows():
        if row.get("label") is None or (isinstance(row.get("label"), float)):
            continue

        load_hp = row.get("load_hp")
        rpm_value = row.get("rpm")
        rpm_source = row.get("rpm_source")
        rpm = None if pd.isna(rpm_value) else float(rpm_value)
        if requires_rpm and rpm is None:
            raise ValueError(
                f"Manifest thiếu RPM hợp lệ cho {row.get('file_path')}; "
                "hãy xử lý RPM trong bước lập manifest."
            )
        if rpm is not None and (not np.isfinite(rpm) or rpm <= 0.0):
            raise ValueError(
                f"Manifest có RPM không hợp lệ ({rpm_value!r}) "
                f"cho {row.get('file_path')}."
            )
        if rpm_source is None or pd.isna(rpm_source) or not str(rpm_source).strip():
            raise ValueError(
                f"Manifest thiếu rpm_source cho {row.get('file_path')}."
            )

        file_id_value = row.get("file_id")
        file_id = make_file_id(row["file_path"]) if pd.isna(file_id_value) else str(file_id_value)
        first_seen_path = file_id_registry.setdefault(file_id, str(row["file_path"]))
        if first_seen_path != str(row["file_path"]):
            raise ValueError(f"file_id bị trùng: '{file_id}'")

        resolved_fs = row.get("resolved_sample_rate_hz")
        if pd.isna(resolved_fs) or not np.isfinite(float(resolved_fs)) or float(resolved_fs) <= 0:
            raise ValueError(
                f"Không xác định được sampling rate đáng tin cậy cho {row['file_path']}."
            )

        file_path = Path(row["file_path"])
        source_fs = float(resolved_fs)
        needs_resampling = not np.isclose(source_fs, target_fs_hz, rtol=0, atol=1e-9)
        if needs_resampling and (row["label"] != "Normal" or source_fs != 48000 or target_fs_hz != 12000):
            raise ValueError(f"Unexpected raw rate conversion for {file_path}: {source_fs:g} -> {target_fs_hz:g} Hz.")
        if load_de_signal_fn is not None:
            x_full = load_de_signal_fn(file_path, source_fs, target_fs_hz)
        elif needs_resampling:
            x_full = io_utils.load_de_signal_resampled(file_path, source_fs, target_fs_hz)
        elif keep_native_rate:
            signal_key = row.get("signal_key")
            reader = signal_loader or io_utils.load_signal
            x_full = reader(file_path, None if pd.isna(signal_key) else str(signal_key))
        else:
            x_full = io_utils.load_de_signal(file_path)
        x_full = np.asarray(x_full, dtype=np.float64)
        if x_full.ndim != 1 or not len(x_full) or not np.isfinite(x_full).all():
            raise ValueError(
                f"Expected a finite, nonempty one-dimensional signal: {row['file_path']}."
            )
        fs = target_fs_hz
        num_windows = (len(x_full) - window_size) // stride + 1
        if num_windows <= 0 or (num_windows - 1) * stride < warmup_samples:
            continue

        envelope_full = dsp.envelope_by_method(
            x_full, fs, band=fixed_band, method=dsp_method,
            lp_cutoff=lp_cutoff_hz, bandpass_order=bandpass_order,
            lowpass_order=lowpass_order, **(envelope_kwargs or {}),
        )
        if len(envelope_full) != len(x_full):
            raise ValueError(
                f"Envelope length {len(envelope_full)} không khớp tín hiệu "
                f"length {len(x_full)} tại {row['file_path']}."
            )
        envelope_decimated, envelope_fs = dsp.decimate_envelope(
            envelope_full, fs, factor=envelope_decimation, lp_cutoff=lp_cutoff_hz
        )

        class_label = row.get("class_label")
        if pd.isna(class_label):
            class_label = make_class_label(row["label"], row.get("fault_diameter_mils"))
        feature_options = kwargs
        if geometry_by_model is not None:
            feature_options = {**kwargs, "geometry": geometry_by_model[str(row["bearing_model"])]}
        for i in range(num_windows):
            start_idx = i * stride
            if start_idx < warmup_samples:
                continue
            end_idx = start_idx + window_size
            x_window = x_full[start_idx:end_idx]
            env_start = start_idx // envelope_decimation
            env_end = end_idx // envelope_decimation
            env_window = envelope_decimated[env_start:env_end]
            if len(env_window) != window_size // envelope_decimation:
                raise ValueError(
                    f"Envelope window length {len(env_window)} không đúng "
                    f"{window_size // envelope_decimation} tại {row['file_path']}."
                )

            feats = extract_full_feature_vector(
                x_window, fs=fs, rpm=rpm, band_hz=fixed_band,
                envelope_window=env_window, envelope_fs=envelope_fs,
                lp_cutoff_hz=lp_cutoff_hz, bandpass_order=bandpass_order,
                lowpass_order=lowpass_order, merge_unresolvable=merge_unresolvable,
                **feature_options,
            )

            rows.append({
                "file_id": file_id,
                "window_idx": i,
                "start_idx": start_idx,
                "label": row["label"],
                "class_label": class_label,
                "load_hp": load_hp,
                "fault_diameter_mils": row.get("fault_diameter_mils"),
                "physical_defect_id": row.get("physical_defect_id"),
                "rpm": rpm,
                "rpm_source": str(rpm_source),
                # Preserve acquisition-rate provenance for auditability; these
                # columns are metadata and must never be used as model features.
                "source_sample_rate_hz": source_fs,
                "source_sample_rate_source": str(row.get("resolved_sample_rate_source")),
                "feature_sample_rate_hz": fs,
                "envelope_sample_rate_hz": envelope_fs,
                "dsp_method": dsp_method,
                "dsp_band_low_hz": fixed_band[0],
                "dsp_band_high_hz": fixed_band[1],
                "dsp_band_source": "fixed",
                **feats,
            })

    return pd.DataFrame(rows)


METADATA_COLUMNS = (
    "file_id",
    "window_idx",
    "start_idx",
    "signal_idx",
    "label",
    "class_label",
    "load_hp",
    "fault_diameter_mils",
    "physical_defect_id",
    "rpm",
    "rpm_source",
    "source_sample_rate_hz",
    "source_sample_rate_source",
    "feature_sample_rate_hz",
    "envelope_sample_rate_hz",
    "dsp_method",
    "dsp_band_low_hz",
    "dsp_band_high_hz",
    "dsp_band_source",
)

FEATURE_PREFIXES = ("time_", "order_", "envelope_")

EXPECTED_FEATURE_COUNTS = {
    "proposal_time": 11, "proposal_order": 12, "proposal_envelope": 9,
    "proposal_total": 32,
    "full_time": 5, "full_order": 12, "full_envelope": 9, "full_total": 26,
    "realized_time": 5, "realized_order": 10, "realized_envelope": 7,
    "realized_total": 22,
    "reason": (
        "FFT 2048 @ 12 kHz = 5.86 Hz/bin; BSF_h3 cách BPFO_h2 2.98 Hz và "
        "BPFO_h3 cách BPFI_h2 2.28 Hz -> dưới 1 bin, nên order.py gộp mỗi "
        "cặp thành 1 cột. Việc gộp này đảm bảo tính ổn định của mô hình qua "
        "các mức tải khác nhau trong cùng một tập dữ liệu."
    ),
}

def feature_columns(feature_df, expected_count=None, strict_prefix=True):
    meta = set(METADATA_COLUMNS)
    cols = [c for c in feature_df.columns if c not in meta]

    if strict_prefix:
        la = [c for c in cols if not c.startswith(FEATURE_PREFIXES)]
        if la:
            raise ValueError(
                "Các cột sau không phải metadata nhưng cũng không mang tiền "
                f"tố đặc trưng {FEATURE_PREFIXES}: {la}."
            )

    if expected_count is not None and len(cols) != expected_count:
        raise ValueError(
            f"Kỳ vọng {expected_count} cột đặc trưng nhưng tìm thấy "
            f"{len(cols)}. Danh sách thực tế: {cols}"
        )

    return cols


def project_feature_columns(table, feature_inputs):
    """Select feature columns and take the maximum within each merged harmonic."""
    available = set(feature_columns(table))
    if not feature_inputs:
        raise ValueError("A feature plan must include at least one output column.")

    values = {}
    for name, components in feature_inputs.items():
        if not name.startswith(FEATURE_PREFIXES) or not components or not set(components) <= available:
            raise ValueError(f"Invalid source columns for feature {name!r}: {components!r}.")
        values[name] = (
            table[components[0]] if len(components) == 1
            else table[list(components)].max(axis=1, skipna=False)
        )
    return table.assign(**values)

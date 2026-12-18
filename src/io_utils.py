# -*- coding: utf-8 -*-
"""
src/io_utils.py
===================
Đọc file .mat CWRU, dựng bảng manifest, chạy sanity check.
"""

import re
from pathlib import Path
from typing import Callable, Mapping
import numpy as np
import pandas as pd
from scipy.io import loadmat

from . import config as cfg


KNOWN_SOURCE_CATEGORIES = {
    "12k_Drive_End_Bearing_Fault_Data",
    "24k_Drive_End_Bearing_Fault_Data",
    "48k_Drive_End_Bearing_Fault_Data",
    "12k_Fan_End_Bearing_Fault_Data",
    "24k_Fan_End_Bearing_Fault_Data",
    "48k_Fan_End_Bearing_Fault_Data",
}
# File-level rate evidence supplied/verified during manifest review.
# This is deliberately a separate catalogue, not a claim that the rate is encoded
# in the filename or directory. Keep entries only when there is reliable evidence.
FILE_SAMPLE_RATE_OVERRIDES_HZ = {
    # 97_Normal_0.mat: 243938 mẫu. Hình dạng phổ (trục chu kỳ/mẫu) khớp với
    # 98/99/100 (48 kHz): tương quan log-PSD 0.93 ở hệ số trục x1, chỉ 0.59 (x0.5)
    # và 0.37 (x2). Nghĩa là file này ~5.08 s @ 48 kHz, KHÔNG phải 10.16 s @ 24 kHz.
    # Cảnh báo DURATION_UNEXPECTED_AT_RESOLVED_FS là chủ ý (không bị scope filter loại).
    "97_Normal_0.mat": 48000.0,
}
MANIFEST_SCHEMA_VERSION = 5

def select_de_key(mat, filepath) -> str:
    """Chọn biến '*_DE_time' thuộc ĐÚNG file này.

    Một số file CWRU chứa nhiều biến DE (vd. 99_Normal_2.mat có cả X098_DE_time
    và X099_DE_time). Lấy biến đầu tiên/cuối cùng là sai: so khớp số hiệu trong
    tên biến với số đứng đầu tên file ('99_Normal_2' -> X099_DE_time).
    """
    keys = [k for k in mat if not str(k).startswith("__") and str(k).endswith("_DE_time")]
    if not keys:
        raise KeyError(f"Không tìm thấy biến '_DE_time' trong {filepath}")
    if len(keys) == 1:
        return keys[0]
    match = re.match(r"(\d+)", Path(filepath).stem)
    if match:
        number = int(match.group(1))
        exact = [k for k in keys if re.fullmatch(rf"X0*{number}_DE_time", str(k))]
        if len(exact) == 1:
            return exact[0]
    raise KeyError(
        f"{filepath} có nhiều biến DE {keys} và không xác định được biến thuộc file này."
    )


def resolve_rpm_metadata(rpm_from_file=None, load_hp=None, *, rpm_nominal_map=None) -> dict:
    """Tạo meta RPM theo README: measured nếu có sẵn từ file, hoặc imputed:<quy tắc> nếu dùng giá trị định danh theo tải."""
    rpm_nominal_map = cfg.NOMINAL_RPM_BY_LOAD if rpm_nominal_map is None else rpm_nominal_map
    rpm_nominal = None if load_hp is None else rpm_nominal_map.get(load_hp)

    if rpm_from_file is not None and not pd.isna(rpm_from_file):
        rpm = float(rpm_from_file)
        if rpm > 0 and (rpm_nominal is None or abs(rpm - rpm_nominal) <= 20.0):
            return {"rpm": rpm, "rpm_source": "measured"}

    if rpm_nominal is not None:
        return {"rpm": float(rpm_nominal), "rpm_source": "imputed:nominal_by_load"}

    return {"rpm": float("nan"), "rpm_source": "imputed:manual"}


def parse_metadata_from_filename(filepath: Path) -> dict:
    """Parse label/load/source folder metadata without guessing from sibling folders.

    A Normal file placed at ``data/raw/Normal`` does NOT inherit a 48 kHz rate
    merely because a 48k source folder exists elsewhere. Source rate is resolved
    later from explicit source-folder evidence, embedded MAT metadata, a reviewed
    file-level override, or a clearly marked duration-based inference.
    """
    filepath = Path(filepath)
    parts = filepath.parts
    name = filepath.name
    stem = filepath.stem

    label = None
    diameter_mils = None
    or_position = None
    load_hp = None
    source_category = None
    sensor_location = None
    declared_sample_rate_khz = None
    file_sample_rate_override_hz = None

    # Source category is considered explicit only when it is an actual path component.
    for part in parts:
        if part in KNOWN_SOURCE_CATEGORIES:
            source_category = part
            break

    if source_category is not None:
        if "Fan_End" in source_category:
            sensor_location = "FE"
        elif "Drive_End" in source_category:
            sensor_location = "DE"
        if source_category.startswith("48k"):
            declared_sample_rate_khz = 48
        elif source_category.startswith("24k"):
            declared_sample_rate_khz = 24
        elif source_category.startswith("12k"):
            declared_sample_rate_khz = 12

    label_candidates = {"B", "IR", "OR", "Normal"}
    for part in parts:
        if part in label_candidates:
            label = part
            break
    # Many curated CWRU layouts put the label in the filename instead of a directory.
    if label is None:
        match_label = re.search(r"(?:^|_)(Normal|IR|OR|B)(?:_|$)", stem, flags=re.IGNORECASE)
        if match_label:
            label = match_label.group(1).upper() if match_label.group(1).upper() != "NORMAL" else "Normal"

    # Apply only exact file-level overrides from the reviewed inventory.
    # Do not turn this override into a fictitious source_category/declared rate.
    override = FILE_SAMPLE_RATE_OVERRIDES_HZ.get(name)
    if override is not None:
        file_sample_rate_override_hz = float(override)

    if label == "Normal" and sensor_location is None:
        sensor_location = "DE"

    if label in ("B", "IR", "OR") and label in parts:
        idx = parts.index(label)
        if idx + 1 < len(parts) and parts[idx + 1].isdigit():
            diameter_mils = int(parts[idx + 1])
    elif label in ("B", "IR", "OR"):
        match_diam = re.search(r"(?:^|_)(?:B|IR|OR)_(\d{3})(?:_|$)", stem)
        if match_diam:
            diameter_mils = int(match_diam.group(1))

    if label == "OR":
        or_position_map = {"@3": "Orthogonal", "@6": "Centered", "@12": "Opposite"}
        for part in parts:
            if part in or_position_map:
                or_position = or_position_map[part]
                break
        if or_position is None:
            embedded_match = re.search(r"@(3|6|12)(?=_|$)", stem)
            if embedded_match:
                or_position = or_position_map[f"@{embedded_match.group(1)}"]

    load_match = re.search(r"_(\d+)$", stem)
    if load_match:
        load_hp = int(load_match.group(1))

    return {
        "load_hp": load_hp,
        "label": label,
        "fault_diameter_mils": diameter_mils,
        "or_position": or_position,
        "source_category": source_category,
        "sensor_location": sensor_location,
        "declared_sample_rate_khz": declared_sample_rate_khz,
        "file_sample_rate_override_hz": file_sample_rate_override_hz,
    }


def inspect_mat_file(filepath: Path) -> dict:
    result: dict[str, object] = {
        "n_samples_DE": None, "n_samples_FE": None, "n_samples_BA": None,
        "rpm_from_file": None, "sample_rate_mat_hz": None, "read_error": None,
    }
    try:
        mat = dict(loadmat(str(filepath)))
    except Exception as exc:
        result["read_error"] = str(exc)
        return result

    try:
        de_key = select_de_key(mat, filepath)
    except KeyError:
        de_key = None

    fs_candidates = []
    for key, value in mat.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(value)
        if key == de_key:
            result["n_samples_DE"] = int(arr.size)
        elif key.endswith("_FE_time"):
            result["n_samples_FE"] = int(arr.size)
        elif key.endswith("_BA_time"):
            result["n_samples_BA"] = int(arr.size)
        elif key.endswith("RPM"):
            rpm_arr = arr.ravel()
            if rpm_arr.size > 0:
                result["rpm_from_file"] = float(rpm_arr[0])

        # Synthetic/test files can carry explicit acquisition metadata in the MAT.
        # Common names include sampling_rate_hz, sample_rate_hz, X999_fs_Hz.
        key_l = str(key).lower()
        if ("fs_hz" in key_l or "sampling_rate_hz" in key_l or "sample_rate_hz" in key_l):
            vals = arr.ravel()
            if vals.size == 1:
                try:
                    rate = float(vals[0])
                    if np.isfinite(rate) and rate > 0:
                        fs_candidates.append(rate)
                except (TypeError, ValueError):
                    pass

    if fs_candidates:
        unique_rates = sorted(set(float(v) for v in fs_candidates))
        result["sample_rate_mat_hz"] = unique_rates[0] if len(unique_rates) == 1 else np.nan
        if len(unique_rates) > 1:
            result["read_error"] = (
                "MAT file chứa nhiều trường sampling-rate không nhất quán: "
                f"{unique_rates}"
            )
    return result



def load_de_signal(filepath: Path):
    filepath_str = str(filepath)
    if filepath_str.endswith('.npy'):
        return np.load(filepath_str)

    try:
        mat = dict(loadmat(filepath_str))
    except Exception as e:
        raise IOError(f"Không thể đọc file {filepath_str}: {e}")

    return np.asarray(mat[select_de_key(mat, filepath)]).ravel()


def load_signal(filepath: Path, signal_key: str | None = None) -> np.ndarray:
    """Load one vibration channel at its recorded rate.

    For MAT, signal_key is a variable name (default: data or the CWRU DE
    channel). For CSV it is a column header; a one-column CSV needs no key.
    NPY expects one vibration vector.
    """
    filepath = Path(filepath)
    suffix = filepath.suffix.lower()
    if suffix == ".npy":
        values = np.load(filepath, allow_pickle=False)
    elif suffix == ".mat":
        mat = loadmat(str(filepath), variable_names=[signal_key] if signal_key is not None else None)
        if signal_key is None:
            signal_key = "data" if "data" in mat else select_de_key(mat, filepath)
        values = mat[signal_key]
    elif suffix == ".csv":
        frame = pd.read_csv(filepath)
        if signal_key is None and len(frame.columns) == 1:
            signal_key = frame.columns[0]
        if signal_key is None:
            raise ValueError(f"Specify signal_key for the multi-column CSV {filepath}.")
        values = frame[signal_key].to_numpy()
    else:
        raise ValueError(f"Unsupported vibration file format: {filepath}")

    signal = np.asarray(values, dtype=np.float64).squeeze()
    if signal.ndim != 1 or not len(signal) or not np.isfinite(signal).all():
        raise ValueError(f"Expected a finite one-dimensional vibration signal in {filepath}.")
    return signal


def prepare_native_manifest(manifest: pd.DataFrame | Path | str) -> pd.DataFrame:
    """Read or normalize a manifest for a single nominal acquisition rate.

    Required columns: file_path, label, sampling_rate_hz (or
    resolved_sample_rate_hz). Optional: signal_key, rpm, rpm_source, file_id,
    class_label and physical_defect_id. CSV paths are relative to the CSV.
    """
    if isinstance(manifest, pd.DataFrame):
        result = manifest.copy()
        base_dir = Path.cwd()
    else:
        manifest_path = Path(manifest).resolve()
        result = pd.read_csv(
            manifest_path,
            dtype={"file_id": str, "label": str, "class_label": str, "physical_defect_id": str},
        )
        base_dir = manifest_path.parent

    if "resolved_sample_rate_hz" not in result and "sampling_rate_hz" in result:
        result["resolved_sample_rate_hz"] = result["sampling_rate_hz"]
    required = {"file_path", "label", "resolved_sample_rate_hz"}
    if result.empty or not required.issubset(result):
        raise ValueError(f"Expected a nonempty manifest with columns {sorted(required)}.")
    for column in ("file_path", "label"):
        if result[column].isna().any() or result[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Manifest contains missing {column} values.")
    result["label"] = result["label"].astype(str).str.strip()
    result["file_path"] = result["file_path"].map(lambda path: str((base_dir / str(path)).resolve()))
    if result["file_path"].duplicated().any():
        raise ValueError("The native manifest must contain one row per recording.")
    if "file_id" not in result:
        result["file_id"] = result["file_path"].map(lambda path: Path(str(path)).stem)
    if result["file_id"].isna().any():
        raise ValueError("Manifest contains missing file_id values.")
    result["file_id"] = result["file_id"].astype(str).str.strip()
    if result["file_id"].eq("").any() or result["file_id"].duplicated().any():
        raise ValueError("Each recording needs a unique, nonempty file_id.")
    for column, default in {
        "class_label": result["label"],
        "physical_defect_id": result["file_id"],
        "resolved_sample_rate_source": "manifest",
        "rpm": np.nan,
        "load_hp": np.nan,
        "fault_diameter_mils": np.nan,
    }.items():
        if column not in result:
            result[column] = default
    for column in ("class_label", "physical_defect_id"):
        if result[column].isna().any() or result[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Manifest contains missing {column} values.")
        result[column] = result[column].astype(str).str.strip()

    rates = pd.to_numeric(result["resolved_sample_rate_hz"], errors="raise").astype(float)
    if not np.isfinite(rates).all() or (rates <= 0).any() or rates.nunique() != 1:
        raise ValueError("Use one positive acquisition rate per native experiment.")
    if "sampling_rate_hz" in result:
        declared_rates = pd.to_numeric(result["sampling_rate_hz"], errors="raise")
        if not np.isclose(declared_rates, rates, rtol=0, atol=1e-9).all():
            raise ValueError("sampling_rate_hz and resolved_sample_rate_hz disagree.")
    result["resolved_sample_rate_hz"] = rates
    rpm = pd.to_numeric(result["rpm"], errors="raise").astype(float)
    if (rpm.notna() & (~np.isfinite(rpm) | (rpm <= 0))).any():
        raise ValueError("RPM must be positive and finite wherever it is provided.")
    result["rpm"] = rpm
    rpm_sources = pd.Series(np.where(rpm.notna(), "manifest", "unavailable"), index=result.index)
    result["rpm_source"] = result.get("rpm_source", rpm_sources).fillna(rpm_sources)
    return result


def discover_native_manifest(
    data_root: Path | str,
    *,
    sampling_rate_hz: float,
    file_glob: str | None = None,
    signal_key: str | None = None,
    filename_pattern: str | None = None,
    label_map: Mapping[str, str] | None = None,
    rpm_key: str | None = None,
    rpm_scale: float = 1.0,
    metadata_reader: Callable[[Path], Mapping | None] | None = None,
) -> pd.DataFrame:
    """Discover labelled recordings without a dataset-specific loader.

    Labels default to parent folders. A regex matched against the filename
    stem can supply named fields such as label, rpm or physical_defect_id.
    rpm_key reads a scalar MAT variable and applies rpm_scale. An optional
    metadata_reader can override fields or return None to skip a recording.
    """
    root = Path(data_root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    pattern = re.compile(filename_pattern) if filename_pattern is not None else None
    supported = {".mat", ".npy", ".csv"}
    labels = label_map or {}
    rows = []
    for path in sorted(root.glob(file_glob or "**/*")):
        if not path.is_file() or (file_glob is None and path.suffix.lower() not in supported):
            continue
        fields = {}
        if pattern is not None:
            match = pattern.fullmatch(path.stem)
            if match is None:
                continue
            fields = {name: value for name, value in match.groupdict().items() if value is not None}
        if metadata_reader is not None:
            extra = metadata_reader(path)
            if extra is None:
                continue
            fields.update(extra)
        label = fields.get("label", path.parent.name)
        if rpm_key is not None and "rpm" not in fields and path.suffix.lower() == ".mat":
            rpm_value = loadmat(str(path), variable_names=[rpm_key]).get(rpm_key)
            if rpm_value is not None:
                if np.size(rpm_value) != 1:
                    raise ValueError(f"{path}: {rpm_key!r} must hold one steady-state speed.")
                fields["rpm"] = float(np.asarray(rpm_value).item()) * rpm_scale
                fields["rpm_source"] = f"MAT:{rpm_key}"
        rows.append({
            "sampling_rate_hz": sampling_rate_hz,
            "resolved_sample_rate_source": "dataset configuration",
            "signal_key": signal_key,
            **fields,
            "file_path": str(path),
            "file_id": fields.get("file_id", path.relative_to(root).as_posix()),
            "label": labels.get(label, label),
        })
    if not rows:
        raise ValueError(f"No matching recordings in {root}. Check file_glob and filename_pattern.")
    return prepare_native_manifest(pd.DataFrame(rows))


def load_de_signal_resampled(filepath: Path, source_fs_hz, target_fs_hz: float):
    from fractions import Fraction
    from scipy.signal import resample_poly

    x = load_de_signal(filepath)

    if source_fs_hz is None or not np.isfinite(float(source_fs_hz)):
        raise ValueError(
            f"Không xác định được sampling rate thực đáng tin cậy cho {filepath}."
        )

    source_fs_hz = float(source_fs_hz)
    target_fs_hz = float(target_fs_hz)
    if source_fs_hz <= 0.0 or target_fs_hz <= 0.0:
        raise ValueError("Sampling rate nguồn và đích phải lớn hơn 0.")
    if x.ndim != 1 or not len(x):
        raise ValueError(
            f"Tín hiệu DE phải là mảng 1D không rỗng: {filepath}."
        )

    if np.isclose(source_fs_hz, target_fs_hz, rtol=0.0, atol=1e-9):
        return np.asarray(x)

    frac = Fraction(int(round(target_fs_hz)), int(round(source_fs_hz))).limit_denominator(1000)
    result = resample_poly(x, frac.numerator, frac.denominator)
    expected_length = int(np.ceil(len(x) * target_fs_hz / source_fs_hz))
    if len(result) != expected_length:
        raise RuntimeError(
            f"Resampling length mismatch for {filepath}: got {len(result)}, "
            f"expected {expected_length}."
        )
    return result


def _as_finite_rate(value):
    if value is None or pd.isna(value):
        return None
    try:
        rate = float(value)
    except (TypeError, ValueError):
        return None
    return rate if np.isfinite(rate) and rate > 0 else None


def _resolve_sampling_rate_hz(
    n_samples,
    candidates,
    expected_duration,
    tolerance,
    *,
    declared_rate_hz=None,
    override_rate_hz=None,
    mat_rate_hz=None,
):
    """Resolve source fs while preserving evidence/provenance.

    Priority is not used to hide contradictions: if multiple explicit metadata
    sources disagree, the rate remains unresolved and the caller emits a warning.
    When no explicit metadata exists, inference is allowed only if exactly one
    candidate rate implies a recording duration inside the configured window.
    """
    if n_samples is None or pd.isna(n_samples) or float(n_samples) <= 0:
        return None, "unresolved:no_sample_count", "FS_KHONG_DANG_TIN_CAY"

    explicit = []
    for source, value in (
        ("source_category", declared_rate_hz),
        ("file_catalog:user_reviewed", override_rate_hz),
        ("embedded_mat_metadata", mat_rate_hz),
    ):
        rate = _as_finite_rate(value)
        if rate is not None:
            explicit.append((source, rate))

    valid_candidates = {float(v) for v in candidates}
    invalid = [(source, rate) for source, rate in explicit if rate not in valid_candidates]
    if invalid:
        return None, "unresolved:rate_outside_candidate_set", "FS_KHONG_DANG_TIN_CAY"

    distinct_rates = sorted({rate for _, rate in explicit})
    if len(distinct_rates) > 1:
        details = ", ".join(f"{src}={rate:g}" for src, rate in explicit)
        return None, f"unresolved:conflicting_metadata[{details}]", "FS_CONFLICT_METADATA"

    n = int(float(n_samples))
    if explicit:
        rate = distinct_rates[0]
        # When metadata sources agree, retain the most direct provenance.
        source_order = {
            "embedded_mat_metadata": 0,
            "file_catalog:user_reviewed": 1,
            "source_category": 2,
        }
        source = sorted(
            (src for src, value in explicit if value == rate),
            key=lambda src: source_order.get(src, 99),
        )[0]
        duration = n / rate
        warning = None
        if abs(duration - float(expected_duration)) > float(tolerance):
            warning = "DURATION_UNEXPECTED_AT_RESOLVED_FS"
        return rate, source, warning

    low = float(expected_duration) - float(tolerance)
    high = float(expected_duration) + float(tolerance)
    plausible = []
    for candidate in candidates:
        rate = float(candidate)
        duration = n / rate
        if low <= duration <= high:
            plausible.append((rate, duration))

    if len(plausible) == 1:
        rate, _ = plausible[0]
        return rate, "inferred:sample_count_and_expected_duration", "FS_INFERRED_FROM_DURATION"
    if len(plausible) > 1:
        rates = [int(rate) for rate, _ in plausible]
        return None, f"unresolved:ambiguous_duration_candidates{rates}", "FS_KHONG_DANG_TIN_CAY"
    return None, "unresolved:duration_does_not_identify_rate", "FS_KHONG_DANG_TIN_CAY"


def run_sanity_checks(df: pd.DataFrame, *, fault_source_fs_hz: float | None = None) -> pd.DataFrame:
    fault_source_fs_hz = float(
        cfg.SCOPE["sampling_rate_hz"] if fault_source_fs_hz is None else fault_source_fs_hz
    )
    if fault_source_fs_hz not in cfg.CANDIDATE_SAMPLING_RATES_HZ:
        raise ValueError(f"Unsupported CWRU source rate: {fault_source_fs_hz:g} Hz.")
    df = df.copy()
    warnings_list: list[list[str]] = [[] for _ in range(len(df))]
    resolved_fs_list: list = [None] * len(df)
    resolved_fs_sources: list[str] = ["unresolved"] * len(df)
    record_duration_list: list = [np.nan] * len(df)
    rpm_values: list = [np.nan] * len(df)
    rpm_sources: list[str] = ["imputed:manual"] * len(df)

    for i, (_, row) in enumerate(df.iterrows()):
        read_error = row.get("read_error")
        if pd.notna(read_error):
            warnings_list[i].append(f"LOI_DOC_FILE: {read_error}")

        n = row.get("n_samples_DE")
        if n is None or pd.isna(n):
            warnings_list[i].append("THIEU_TIN_HIEU_DE")
        declared_khz = row.get("declared_sample_rate_khz")
        declared_hz = None if declared_khz is None or pd.isna(declared_khz) else float(declared_khz) * 1000.0
        resolved_fs, fs_source, fs_note = _resolve_sampling_rate_hz(
            n,
            cfg.CANDIDATE_SAMPLING_RATES_HZ,
            cfg.EXPECTED_DURATION_SEC,
            cfg.DURATION_TOLERANCE_SEC,
            declared_rate_hz=declared_hz,
            override_rate_hz=row.get("file_sample_rate_override_hz"),
            mat_rate_hz=row.get("sample_rate_mat_hz"),
        )
        resolved_fs_list[i] = resolved_fs
        resolved_fs_sources[i] = fs_source
        if resolved_fs is not None and n is not None and not pd.isna(n):
            record_duration_list[i] = float(n) / float(resolved_fs)
        if fs_note is not None:
            warnings_list[i].append(fs_note)

        load_hp = row.get("load_hp")
        rpm_meta = resolve_rpm_metadata(row.get("rpm_from_file"), load_hp)
        rpm_values[i] = rpm_meta["rpm"]
        rpm_sources[i] = rpm_meta["rpm_source"]

        rpm_file = row.get("rpm_from_file")
        if load_hp in cfg.NOMINAL_RPM_BY_LOAD and rpm_file is not None and not pd.isna(rpm_file):
            rpm_nominal = cfg.NOMINAL_RPM_BY_LOAD[load_hp]
            if abs(float(rpm_file) - rpm_nominal) > 20:
                warnings_list[i].append("RPM_LECH")

        diam = row.get("fault_diameter_mils")
        if diam is not None and not pd.isna(diam):
            diam = int(diam)
            if diam in cfg.NTN_FAULT_DIAMETERS_MILS:
                warnings_list[i].append("VONG_BI_NTN")
            elif diam not in cfg.SKF_VALID_FAULT_DIAMETERS_MILS:
                warnings_list[i].append("DUONG_KINH_LA")

        label = row.get("label")
        or_pos = row.get("or_position")
        if label == "OR":
            if or_pos is None or (isinstance(or_pos, float) and pd.isna(or_pos)):
                warnings_list[i].append("OR_THIEU_VI_TRI")
            elif cfg.SCOPE["outer_race_position"].lower() not in str(or_pos).lower():
                warnings_list[i].append("OR_NGOAI_PHAM_VI")

        if label is None or (isinstance(label, float) and pd.isna(label)):
            warnings_list[i].append("THIEU_NHAN")
        if load_hp is None or (isinstance(load_hp, float) and pd.isna(load_hp)):
            warnings_list[i].append("THIEU_TAI")

        sensor_location = row.get("sensor_location")
        target_sensor = cfg.SCOPE["sensor_location"]
        if pd.notna(sensor_location) and sensor_location != target_sensor:
            warnings_list[i].append("NGOAI_PHAM_VI_CAM_BIEN")

        # The 12 kHz experiment alone accepts 48 kHz Normal as well.
        resolved_fs = resolved_fs_list[i]
        allow_normal_48k = label == "Normal" and fault_source_fs_hz == 12000 and resolved_fs == 48000
        if resolved_fs is not None and resolved_fs != fault_source_fs_hz and not allow_normal_48k:
            warnings_list[i].append("NGOAI_PHAM_VI_TAN_SO_KHAI_BAO")

    df["warnings"] = ["; ".join(w) if w else "" for w in warnings_list]
    df["has_warning"] = df["warnings"] != ""
    df["resolved_sample_rate_hz"] = resolved_fs_list
    df["resolved_sample_rate_source"] = resolved_fs_sources
    df["record_duration_sec"] = record_duration_list
    df["rpm"] = rpm_values
    df["rpm_source"] = rpm_sources
    df["cwru_fault_source_fs_hz"] = fault_source_fs_hz
    return df


def apply_scope_filter(manifest: pd.DataFrame,
                        exclude_warning_keywords: list[str] | None = None) -> pd.DataFrame:
    if exclude_warning_keywords is None:
        exclude_warning_keywords = [
            "VONG_BI_NTN", "OR_NGOAI_PHAM_VI", "OR_THIEU_VI_TRI",
            "THIEU_NHAN", "THIEU_TAI", "DUONG_KINH_LA",
            "NGOAI_PHAM_VI_CAM_BIEN", "NGOAI_PHAM_VI_TAN_SO_KHAI_BAO",
            "THIEU_TIN_HIEU_DE", "LOI_DOC_FILE",
            "FS_KHONG_DANG_TIN_CAY", "FS_CONFLICT_METADATA",
        ]

    df = manifest.copy()
    warnings_text = df["warnings"].fillna("")
    exclude_mask = pd.Series(False, index=df.index)

    for kw in exclude_warning_keywords:
        kw_mask = warnings_text.str.contains(kw, regex=False)
        exclude_mask = exclude_mask | kw_mask

    kept = df.loc[~exclude_mask].reset_index(drop=True)
    kept = add_physical_defect_id(kept)
    return kept


def add_physical_defect_id(manifest: pd.DataFrame) -> pd.DataFrame:
    """Attach a stable defect-family key; Normal uses one recording per key.

    Fault keys follow (4-class label, seeded diameter, OR position). Normal
    recordings have no defect geometry, so each source file is its own group.
    """
    required = {"label", "fault_diameter_mils", "or_position"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest thiếu cột tạo physical_defect_id: {sorted(missing)}")
    out = manifest.copy()
    if "file_id" in out.columns:
        file_ids = out["file_id"].astype(str)
    elif "file_path" in out.columns:
        file_ids = out["file_path"].map(lambda value: Path(str(value)).stem)
    else:
        raise ValueError("Manifest cần file_id hoặc file_path cho physical_defect_id.")

    ids = []
    for label, diameter, position, file_id in zip(
        out["label"], out["fault_diameter_mils"], out["or_position"], file_ids
    ):
        label = str(label).strip()
        if label == "Normal":
            ids.append(f"Normal|{file_id}")
            continue
        if pd.isna(diameter):
            raise ValueError(f"Thiếu fault_diameter_mils cho {label} file {file_id}.")
        diameter_value = float(diameter)
        diameter_text = str(int(diameter_value)) if diameter_value.is_integer() else str(diameter_value)
        position_text = "NA" if pd.isna(position) or not str(position).strip() else str(position).strip()
        ids.append(f"{label}|{diameter_text}|{position_text}")
    out["physical_defect_id"] = ids
    return out


def build_manifest(data_root: Path, *, fault_source_fs_hz: float | None = None) -> pd.DataFrame:
    data_root = Path(data_root).resolve()
    mat_files = sorted(data_root.rglob("*.mat"))
    if not mat_files:
        raise FileNotFoundError(f"Không tìm thấy file .mat nào trong {data_root}.")

    rows = []
    for fp in mat_files:
        resolved_fp = fp.resolve()
        meta = parse_metadata_from_filename(resolved_fp)
        content = inspect_mat_file(resolved_fp)
        rows.append({"file_path": str(resolved_fp), **meta, **content})

    manifest = run_sanity_checks(pd.DataFrame(rows), fault_source_fs_hz=fault_source_fs_hz)
    manifest = add_physical_defect_id(manifest)
    manifest["manifest_schema_version"] = MANIFEST_SCHEMA_VERSION
    return manifest

# -*- coding: utf-8 -*-
"""
src/features_dynamic.py
=========================
Trích xuất đặc trưng động dựa trên band_hz cố định và các phương pháp
giải điều chế benchmark.

Quy ước RQ:
    - Mọi phương pháp dùng chung dsp.BENCHMARK_LP_CUTOFF_HZ.
    - Envelope phải được tính trên tín hiệu nguyên trước khi cắt cửa sổ.
"""

import warnings
import numpy as np
import pandas as pd

from .config import (NOMINAL_RPM_BY_LOAD, RESONANCE_BAND_HZ,  # noqa: F401
                     WARMUP_SAMPLES)
from . import dsp, features_full
from .dsp import hybrid_envelope  # noqa: F401


# --- HÀM CHỌN PHƯƠNG PHÁP GIẢI ĐIỀU CHẾ ---
def apply_envelope_method(window_data, fs, band_hz=None, method='hybrid',
                          lp_cutoff=dsp.BENCHMARK_LP_CUTOFF_HZ,
                          bandpass_order=dsp.BENCHMARK_BANDPASS_ORDER,
                          lowpass_order=dsp.BENCHMARK_LOWPASS_ORDER, **kwargs):
    """Uỷ quyền cho dsp.envelope_by_method() với chung cấu hình lọc."""
    return dsp.envelope_by_method(
        window_data, fs=fs, band=band_hz, method=method, lp_cutoff=lp_cutoff,
        bandpass_order=bandpass_order, lowpass_order=lowpass_order, **kwargs)


# --- HÀM TRÍCH XUẤT ĐẶC TRƯNG ĐỘNG (TƯƠNG THÍCH FEATURES_FULL) ---
def extract_features_dynamic_from_signals(signals_series, band_hz=None, fs=12000,
                                          rpm=1750, load_hp_series=None,
                                          rpm_series=None,
                                          method='hybrid',
                                          window_size=2048, stride=1024,
                                          warmup_samples=None,
                                          envelope_kwargs=None, *,
                                          envelope_decimation=dsp.ENV_DECIM,
                                          **feature_kwargs):
    """
    Trích đặc trưng từ các TÍN HIỆU NGUYÊN (chưa cắt cửa sổ), với
    phương pháp giải điều chế được chỉ định.

    Cấu hình CWRU 12 kHz mặc định trích 22 đặc trưng.
    Envelope được tính MỘT LẦN trên toàn bộ tín hiệu rồi mới cắt thành cửa sổ.
    """
    signals_list = [np.asarray(s, dtype=np.float64) for s in signals_series]
    n_signals = len(signals_list)

    if rpm_series is not None:
        rpm_list = [float(v) for v in rpm_series]
        if len(rpm_list) != n_signals:
            raise ValueError("rpm_series phải cùng độ dài với signals_series")
    elif load_hp_series is not None:
        load_list = list(load_hp_series)
        if len(load_list) != n_signals:
            raise ValueError("load_hp_series phải cùng độ dài với signals_series")
        rpm_list = [float(NOMINAL_RPM_BY_LOAD.get(load, rpm)) for load in load_list]
    else:
        rpm_list = [float(rpm)] * n_signals

    warmup_samples = WARMUP_SAMPLES if warmup_samples is None else int(warmup_samples)
    if not isinstance(envelope_decimation, (int, np.integer)) or envelope_decimation < 1:
        raise ValueError("envelope_decimation must be a positive integer.")
    if window_size % envelope_decimation or stride % envelope_decimation:
        raise ValueError(
            f"window_size và stride phải chia hết cho envelope_decimation={envelope_decimation}."
        )
    envelope_kwargs = dict(envelope_kwargs or {})
    dsp_method = dsp.ENVELOPE_METHOD_ALIASES.get(method, method)

    rows = []
    n_skipped = 0
    for signal_idx, (sig, current_rpm) in enumerate(zip(signals_list, rpm_list)):
        num_windows = (len(sig) - window_size) // stride + 1
        
        if num_windows <= 0 or (num_windows - 1) * stride < warmup_samples:
            n_skipped += 1
            continue

        env_full = apply_envelope_method(sig, fs, band_hz, method,
                                         rpm=current_rpm, **envelope_kwargs)
        env_full, env_fs = dsp.decimate_envelope(
            env_full, fs, factor=envelope_decimation,
            lp_cutoff=envelope_kwargs.get("lp_cutoff", dsp.BENCHMARK_LP_CUTOFF_HZ),
        )

        for i in range(num_windows):
            s0 = i * stride
            if s0 < warmup_samples:
                continue
            
            x_window = sig[s0:s0 + window_size]
            env_start = s0 // envelope_decimation
            env_end = (s0 + window_size) // envelope_decimation
            env_window = env_full[env_start:env_end]

            feats = features_full.extract_full_feature_vector(
                x_window, fs=fs, rpm=current_rpm, envelope_window=env_window,
                envelope_fs=env_fs, **feature_kwargs,
            )
            
            rows.append({"signal_idx": signal_idx, "window_idx": i,
                         "start_idx": s0, "dsp_method": dsp_method, **feats})

    if n_skipped:
        print(f"[CẢNH BÁO] Bỏ qua {n_skipped}/{n_signals} tín hiệu do quá ngắn hoặc rơi vào vùng warmup.")

    return pd.DataFrame(rows)


def extract_features_dynamic(windows_series, band_hz=None, fs=12000, rpm=1750,
                              load_hp_series=None, method='hybrid'):
    """
    [DEPRECATED — không dùng cho kết quả RQ trong báo cáo.]
    """
    warnings.warn(
        "extract_features_dynamic() lọc envelope trên TỪNG CỬA SỔ đã cắt "
        "sẵn -> reset trạng thái bộ lọc nhân quả ở mỗi cửa sổ (transient). "
        "Hãy chuyển sang extract_features_dynamic_from_signals()",
        DeprecationWarning,
        stacklevel=2,
    )

    features_list = []
    windows_list = list(windows_series)
    
    if load_hp_series is not None:
        load_hp_list = list(load_hp_series)
        if len(load_hp_list) != len(windows_list):
            raise ValueError("load_hp_series phải cùng độ dài với windows_series")
    else:
        load_hp_list = None

    for i, window in enumerate(windows_list):
        w_raw = np.array(window, dtype=np.float32)

        if load_hp_list is not None:
            current_rpm = NOMINAL_RPM_BY_LOAD.get(load_hp_list[i], rpm)
        else:
            current_rpm = rpm

        time_feats = features_full.extract_time_domain_features(w_raw)
        order_feats = features_full.extract_order_domain_features(w_raw, fs=fs, rpm=current_rpm)

        env_feats = features_full.extract_envelope_features(
            w_raw, fs=fs, rpm=current_rpm, band_hz=band_hz, method=method
        )

        all_feats = {}
        all_feats.update(time_feats)
        all_feats.update(order_feats)
        all_feats.update(env_feats)

        features_list.append(all_feats)

    return pd.DataFrame(features_list)

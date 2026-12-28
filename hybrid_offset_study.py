"""Reproduce the locked Hybrid band-offset experiment from the repository root."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
from pathlib import Path
import warnings

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src import config, dsp, io_utils, splitting
from src.dsp_benchmark import BenchConfig, amplitude_spectrum, compare_spectra
from src.features_full import extract_envelope_features_from_envelope

OUT = Path(os.getenv("CWRU_HYBRID_OFFSET_OUT", "reports/BaoCao/hybrid_offset"))
TABLES = Path("notebooks/giai_doan_1_tien_xu_ly/outputs/tables")
BANDS = ((500, 1500), (1000, 3000), (2000, 4000), (3000, 5000), (4000, 5500))
MODES = ("minimax", "fixed")
METHODS = ("hilbert", *MODES)
PROTOCOLS = ("file", "size", "defect")
SETS = ("envelope", "all22")
SEEDS = range(42, 52)
CLASSES = tuple(config.CLASSES_4)
COLUMNS = list(config.CWRU_12_MERGED_FEATURE_COLUMNS)
ENV_COLUMNS = COLUMNS[-7:]
FS = 12000
ENV_FS = FS // 2
WARM = 2048
CFG = BenchConfig(fs=FS, fault_names=("BPFO", "BPFI", "BSF"))
FIXED = 0.933


def inputs():
    manifest = pd.read_csv(TABLES / "features_26_fixed_band_2000_4000_hz/manifest_with_folds.csv")
    base = pd.read_parquet(next(TABLES.glob("features_22*/features_mlp_hybrid.parquet")))
    assert len(manifest) == manifest.file_id.nunique() == 40
    assert len(base) == 4563 and not base[["file_id", "start_idx"]].duplicated().any()
    assert set(base.file_id) == set(manifest.file_id)
    assert (base.start_idx % 2 == 0).all()
    return manifest, base


def band_name(band):
    return f"{band[0]}-{band[1]}"


def c_value(band, mode):
    return FIXED if mode == "fixed" else dsp.hybrid_sin_wc(FS, band, q_mode="minimax")


def band_record(band):
    center = sum(band) / 2
    return dict(band=band_name(band), low_hz=band[0], high_hz=band[1],
                center_hz=center, offset_hz=center - FS / 4)


def demodulate(x, band):
    bp = dsp.bandpass_filter(x, FS, band[0], band[1], order=4)
    delay = np.r_[0.0, bp[:-1]]
    diff = (bp - np.r_[0.0, 0.0, bp[:-2]]) / 2
    raw = {"hilbert": np.r_[0.0, np.abs(signal.hilbert(bp))[:-1]]}
    for mode in MODES:
        i, q = abs(delay), abs(diff) / c_value(band, mode)
        raw[mode] = dsp.ALPHA_MAX_MINMAX * np.maximum(i, q) + dsp.BETA_MIN_MINMAX * np.minimum(i, q)
    lp = {method: dsp.lowpass_filter(values, FS, 750, order=2) for method, values in raw.items()}
    dc = {method: dsp.dc_blocker(values, pole=0.995) for method, values in lp.items()}
    return raw, lp, dc


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def rel_rms(error, ref):
    scale = rms(ref)
    return rms(error) / scale if scale > 1e-15 else np.nan


def waveform(candidate, reference):
    return dict(
        nrmse=rel_rms(candidate - reference, reference),
        pearson=float(np.corrcoef(candidate, reference)[0, 1])
        if min(candidate.std(), reference.std()) > 1e-15 else np.nan,
        bias_db=float(20 * np.log10(candidate.mean() / reference.mean()))
        if min(candidate.mean(), reference.mean()) > 1e-15 else np.nan,
    )


def decimation_alias(x, reference_ac):
    """Relative RMS change after discarding the frequencies above the new Nyquist."""
    n = len(x) // 2 * 2
    x = x[:n]
    spectrum = np.fft.rfft(x)
    spectrum[np.fft.rfftfreq(n, 1 / FS) > ENV_FS / 2] = 0
    alias = x[::2] - np.fft.irfft(spectrum, n)[::2]
    return rel_rms(alias, reference_ac[:n // 2])


def folded(f, fs):
    return abs((f + fs / 2) % fs - fs / 2)


def write(table, filename):
    pd.DataFrame(table).to_csv(OUT / filename, index=False, encoding="utf-8-sig")


def q_table():
    rows = []
    for band, mode in product(BANDS, MODES):
        frequencies = [*band, np.clip(FS / 4, *band)]
        c = c_value(band, mode)
        gain = np.sin(2 * np.pi * np.array(frequencies) / FS) / c
        rows.append(dict(**band_record(band), mode=mode, c=c,
                         q_min=gain.min(), q_max=gain.max(),
                         q_worst_pct=100 * abs(gain - 1).max()))
    write(rows, "q_gain.csv")


def synthetic():
    q_table()
    t = np.arange(FS * 6) / FS
    truth = 1 + 0.40 * np.cos(2 * np.pi * 113 * t) + 0.12 * np.cos(2 * np.pi * 226 * t)
    rows = []
    for band, shift, phase, case in product(BANDS, (0, 31), (0, np.pi / 8, np.pi / 4), ("tone", "am")):
        carrier = sum(band) / 2 + shift
        env = truth if case == "am" else np.ones(t.shape)
        x = env * np.cos(2 * np.pi * carrier * t + phase)
        raw, lp, dc = demodulate(x, band)
        ref_low = dsp.lowpass_filter(np.r_[0.0, env[:-1]], FS, 750, order=2)
        ref_dc = dsp.dc_blocker(ref_low, pole=0.995)[WARM::2]
        for mode in METHODS:
            pre, post, ac = raw[mode][WARM:], lp[mode][WARM:], dc[mode][WARM::2]
            comparison = waveform(post, ref_low[WARM:])
            f, a = amplitude_spectrum(ac, ENV_FS)
            use = (f > 0) & (f <= 500)
            peak = int(a[use].argmax())
            folded_4f = folded(4 * carrier, FS)
            folded_8f = folded(8 * carrier, FS)
            line_4f = a[np.argmin(abs(f - folded_4f))]
            line_8f = a[np.argmin(abs(f - folded_8f))]
            off = ac - ref_dc
            f_err, a_err = amplitude_spectrum(off, ENV_FS)
            in_band = (f_err > 0) & (f_err <= 500)
            rows.append(dict(
                **band_record(band), mode=mode, case=case, phase_rad=phase, carrier_hz=carrier,
                fold_2f_hz=folded(2 * carrier, FS), fold_4f_hz=folded_4f, fold_8f_hz=folded_8f,
                fold_2f_after_decimation_hz=folded(2 * carrier, ENV_FS),
                fold_4f_after_decimation_hz=folded(4 * carrier, ENV_FS),
                fold_8f_after_decimation_hz=folded(8 * carrier, ENV_FS),
                **comparison,
                nrmse_ac_vs_truth=rel_rms(off, ref_dc) if case == "am" else np.nan,
                ac_error_spectrum_nrmse=rel_rms(a_err[in_band], amplitude_spectrum(ref_dc, ENV_FS)[1][in_band])
                if case == "am" else np.nan,
                ripple_before_lpf_pct=100 * pre.std() / pre.mean() if case == "tone" else np.nan,
                ripple_after_lpf_pct=100 * post.std() / post.mean() if case == "tone" else np.nan,
                spur_0_500_hz=f[use][peak] if case == "tone" else np.nan,
                spur_amp_pct_of_mean=100 * a[use][peak] / post.mean() if case == "tone" else np.nan,
                fold_4f_line_pct_of_mean=100 * line_4f / post.mean()
                if case == "tone" and 0 < folded_4f <= 500 else np.nan,
                fold_8f_line_pct_of_mean=100 * line_8f / post.mean()
                if case == "tone" and 0 < folded_8f <= 500 else np.nan,
                alias_rms_pct_of_mean=100 * decimation_alias(dc[mode][WARM:], np.full_like(ac, post.mean())),
                alias_rel_ac_rms=decimation_alias(dc[mode][WARM:], ref_dc) if case == "am" else np.nan,
            ))
    write(rows, "synthetic.csv")
    print("Synthetic experiments complete.", flush=True)


def load_signal(row):
    return io_utils.load_de_signal_resampled(
        Path("data/clean") / (row.file_id + ".mat"), row.resolved_sample_rate_hz, FS
    ).astype(float)


def feature_matrix(values, starts, rpm):
    res = [extract_envelope_features_from_envelope(values[s:s + 1024], ENV_FS, rpm)
           for s in starts]
    return pd.DataFrame(res)[ENV_COLUMNS].to_numpy()


def cwru():
    manifest, base = inputs()
    waves, peaks, deviations = [], [], []
    matrices = np.empty((len(BANDS), len(METHODS), len(base), len(ENV_COLUMNS)))
    for number, row in enumerate(manifest.itertuples(), 1):
        x = load_signal(row)
        ix = np.flatnonzero(base.file_id.eq(row.file_id))
        starts = base.start_idx.iloc[ix].to_numpy(dtype=int) // 2
        assert starts.min() >= WARM // 2 and starts.max() + 1024 <= (len(x) + 1) // 2
        metadata = dict(file_id=row.file_id, label=row.label, rpm=row.rpm, load_hp=row.load_hp,
                        diameter_mils=row.fault_diameter_mils, defect_id=row.physical_defect_id)
        faults = config.bearing_fault_frequencies(row.rpm) if row.label != "Normal" else {}
        for bi, band in enumerate(BANDS):
            info = {**metadata, **band_record(band)}
            _, lp, dc = demodulate(x, band)
            for mi, method in enumerate(METHODS):
                matrices[bi, mi, ix, :] = feature_matrix(dc[method][::2], starts, row.rpm)
            ref = lp["hilbert"][WARM:]
            ref_ac = dc["hilbert"][WARM::2]
            for mi, mode in enumerate(MODES, 1):
                wave = waveform(lp[mode][WARM:], ref)
                ac = dc[mode][WARM::2]
                ac_wave = waveform(ac, ref_ac)
                spec, lines, _ = compare_spectra(ac, ref_ac, ENV_FS, faults, CFG)
                waves.append(dict(**info, mode=mode, c=c_value(band, mode),
                                  **wave, nrmse_ac=ac_wave["nrmse"], pearson_ac=ac_wave["pearson"],
                                  hybrid_alias_rel_ac_rms=decimation_alias(dc[mode][WARM:], ref_ac - ref_ac.mean()),
                                  hilbert_alias_rel_ac_rms=decimation_alias(dc["hilbert"][WARM:], ref_ac - ref_ac.mean()),
                                  **spec))
                reference_features = matrices[bi, 0, ix, :]
                candidate_features = matrices[bi, mi, ix, :]
                for j, feature in enumerate(ENV_COLUMNS):
                    r, h = reference_features[:, j], candidate_features[:, j]
                    deviations.append(dict(**info, mode=mode, feature=feature, windows=len(ix),
                                           reference_rms=rms(r), rmse=rms(h - r),
                                           relative_rmse=rel_rms(h - r, r),
                                           mean_signed_difference=np.mean(h - r)))
                peaks.extend(dict(**info, mode=mode, **line) for line in lines)
        if number % 10 == 0:
            print(f"CWRU DSP {number}/40", flush=True)
    assert np.isfinite(matrices).all()
    np.testing.assert_allclose(matrices[2, 1], base[ENV_COLUMNS], rtol=1e-5, atol=1e-9)
    write(waves, "cwru_envelope.csv")
    write(peaks, "cwru_fault_peaks.csv")
    write(deviations, "cwru_feature_errors.csv")
    np.savez_compressed(OUT / "features.npz", envelope=matrices)


def file_folds(manifest, protocol, seed):
    if protocol == "file":
        return [manifest.file_id[manifest[f"fold_seed_{seed}"].eq(i)].tolist() for i in range(4)]
    if protocol == "size":
        return [manifest.file_id[manifest.fault_diameter_mils.eq(size) |
                                 (manifest.label.eq("Normal") & (manifest.load_hp % 3 == i))].tolist()
                for i, size in enumerate((7, 14, 21))]
    return [test for _, test in splitting.leave_one_defect_out_splits(manifest)]


def init_training():
    global MANIFEST, BASE, FEATURES, Y, FILE_WINDOWS
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    MANIFEST, BASE = inputs()
    with np.load(OUT / "features.npz") as cache:
        FEATURES = cache["envelope"]
    Y = BASE.label.to_numpy()
    FILE_WINDOWS = {file: np.flatnonzero(BASE.file_id.eq(file)) for file in MANIFEST.file_id}
    assert (BASE.label == BASE.file_id.map(MANIFEST.set_index("file_id").label)).all()


def fit(x, train, seed):
    scaler = StandardScaler().fit(x[train])
    net = MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
                        learning_rate_init=0.001, max_iter=30, batch_size=64, alpha=0.0001,
                        early_stopping=False, tol=0, n_iter_no_change=31, random_state=seed)
    return scaler, net.fit(scaler.transform(x[train]), Y[train])


def train_task(task):
    bi, feature_set, seed = task
    name = band_name(BANDS[bi])
    path = OUT / "prediction_parts" / f"{name}_{feature_set}_{seed}.csv"
    if path.is_file():
        return path
    features = FEATURES[bi]
    if feature_set == "all22":
        time_order = BASE[COLUMNS[:-7]].to_numpy()
        features = np.array([np.column_stack([time_order, values]) for values in features])
    assert np.isfinite(features).all()
    rows = []
    for protocol in PROTOCOLS:
        folds = file_folds(MANIFEST, protocol, seed)
        assert sorted(file for fold in folds for file in fold) == sorted(MANIFEST.file_id)
        for fold, files in enumerate(folds, 1):
            windows = np.concatenate([FILE_WINDOWS[file] for file in files])
            train = ~BASE.file_id.isin(files).to_numpy()
            assert set(Y[train]) == set(CLASSES)
            for source, x in zip(METHODS, features):
                scaler, net = fit(x, train, seed * 100 + fold)
                targets = zip(METHODS, features) if source == "hilbert" else [(source, x)]
                for target, x_test in targets:
                    prob = net.predict_proba(scaler.transform(x_test[windows]))
                    start = 0
                    for file in files:
                        count = len(FILE_WINDOWS[file])
                        avg = prob[start:start + count].mean(axis=0)
                        rows.append(dict(band=name, feature_set=feature_set, seed=seed,
                                         protocol=protocol, fold=fold, file_id=file,
                                         source=source, target=target, n_windows=count,
                                         y_true=Y[windows[start]], y_pred=net.classes_[avg.argmax()],
                                         **{f"p_{cls}": value for cls, value in zip(net.classes_, avg)}))
                        start += count
                    assert start == len(windows)
    assert len(rows) == 600
    temp_path = path.with_suffix(f".{os.getpid()}.tmp")
    pd.DataFrame(rows).to_csv(temp_path, index=False)
    temp_path.replace(path)
    return path


def train_models(workers, trailing_parts=None):
    (OUT / "prediction_parts").mkdir(exist_ok=True)
    tasks = list(product(range(len(BANDS)), SETS, SEEDS))
    if trailing_parts:
        tasks = list(reversed(tasks[-trailing_parts:]))
    with ProcessPoolExecutor(max_workers=workers, initializer=init_training) as pool:
        paths = []
        for i, path in enumerate(pool.map(train_task, tasks), 1):
            paths.append(path)
            if i % 5 == 0:
                print(f"Training and file inference {i}/{len(tasks)}", flush=True)
    if trailing_parts is None:
        pd.concat([pd.read_csv(path) for path in paths], ignore_index=True).to_csv(
            OUT / "model_file_predictions.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dsp", "model", "all"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--trailing-parts", type=int, choices=range(1, 101), metavar="N",
                        help="train the last N checkpoints and skip aggregate export")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("dsp", "all"):
        synthetic()
        cwru()
    if args.stage in ("model", "all"):
        train_models(args.workers, args.trailing_parts)

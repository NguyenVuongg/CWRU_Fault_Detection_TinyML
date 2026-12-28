"""Aggregate the paired Hybrid experiment, make reproducible figures and CSVs."""
import argparse
from itertools import product

from hybrid_offset_study import (
    BANDS, CLASSES, ENV_FS, FS, MODES, OUT, PROTOCOLS, SEEDS, SETS, WARM,
    amplitude_spectrum, band_name, c_value, config, demodulate, inputs, load_signal,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

N_BOOT = 5000
COLORS = {"hilbert": "#252535", "minimax": "#076692", "fixed": "#BA4C19"}
LABELS = {"hilbert": "Hilbert", "minimax": "Hybrid, c theo dải", "fixed": "Hybrid, c cố định"}
PROTOCOL_LABELS = {"file": "Chia theo tệp", "size": "Giữ lại kích thước", "defect": "Giữ lại nhóm khuyết tật"}
CENTRAL = band_name(BANDS[2])
SHOWN = (BANDS[0], BANDS[2], BANDS[-1])


def read(name):
    return pd.read_csv(OUT / f"{name}.csv")


def write(table, name):
    pd.DataFrame(table).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")


def dsp_summary():
    wave = read("cwru_envelope")
    reference = wave[wave.band.eq(CENTRAL)][["file_id", "mode", "nrmse_ac"]]
    joined = wave.merge(reference.rename(columns={"nrmse_ac": "central_nrmse_ac"}),
                        on=["file_id", "mode"], validate="many_to_one")
    joined["paired_delta_nrmse_ac"] = joined.nrmse_ac - joined.central_nrmse_ac
    fields = ("bias_db", "nrmse", "pearson", "nrmse_ac", "pearson_ac", "envspec_nrmse_ref_norm",
              "envspec_nrmse_own_norm", "paired_delta_nrmse_ac", "hybrid_alias_rel_ac_rms",
              "hilbert_alias_rel_ac_rms")
    group = joined.groupby(["band", "mode", "center_hz", "offset_hz"], sort=False)
    summary = group[list(fields)].median().add_suffix("_median")
    for quantile, tag in [(0.25, "q25"), (0.75, "q75")]:
        data = group[list(fields)].quantile(quantile).add_suffix("_" + tag)
        summary = summary.join(data)
    write(summary.reset_index(), "cwru_envelope_summary")
    write(joined[["file_id", "band", "mode", "nrmse_ac", "central_nrmse_ac", "paired_delta_nrmse_ac"]],
          "cwru_envelope_paired")
    peaks = read("cwru_fault_peaks")
    peaks["true_fault_family"] = peaks.fault_component.eq(peaks.label.map({"OR": "BPFO", "IR": "BPFI", "B": "BSF"}))
    usable = peaks[peaks.true_fault_family & peaks.peak_invalid_reason.ne("out_of_band")]
    peaks_out = usable.groupby(["band", "mode", "fault_component"]).agg(
        evaluated=("peak_valid", "size"), valid=("peak_valid", "sum"),
        median_amplitude_db=("peak_amplitude_error_db", "median"),
        median_abs_amplitude_db=("abs_peak_amplitude_error_db", "median"),
        median_frequency_hz=("peak_frequency_error_hz", "median"),
        median_abs_frequency_hz=("abs_peak_frequency_error_hz", "median"),
        p90_abs_amplitude_db=("abs_peak_amplitude_error_db", lambda x: x.quantile(.9)),
    )
    write(peaks_out.reset_index(), "cwru_fault_peak_summary")
    features = read("cwru_feature_errors")
    feat = features.groupby(["band", "mode", "feature"]).agg(
        relative_rmse_median=("relative_rmse", "median"),
        valid_files=("relative_rmse", "count"),
    ).reset_index()
    write(feat, "cwru_feature_summary")
    ranks = feat[feat.band.ne(CENTRAL)].groupby("feature").relative_rmse_median.median()
    write(ranks.sort_values(ascending=False).reset_index(name="off_center_sensitivity"),
          "cwru_feature_ranking")
    universe = wave[wave["mode"].eq("fixed") & wave.label.ne("Normal")
                    & wave.band.isin([band_name(band) for band in (BANDS[0], BANDS[-1])])]
    ranked = universe.groupby("file_id").nrmse_ac.mean().rename("ranking_score").reset_index()
    ranked["distance_to_median"] = abs(ranked.ranking_score - ranked.ranking_score.median())
    ranked["selection"] = ""
    median = ranked.sort_values(["distance_to_median", "file_id"]).iloc[0].file_id
    worst = ranked.sort_values(["ranking_score", "file_id"], ascending=[False, True]).iloc[0].file_id
    ranked.loc[ranked.file_id.eq(median), "selection"] = "median"
    ranked.loc[ranked.file_id.eq(worst), "selection"] = "worst"
    assert len(ranked) == 36 and median != worst
    write(ranked, "illustration_selection")
    return summary.reset_index(), median, worst


def macro_f1(cm):
    diagonal = np.diagonal(cm, axis1=-2, axis2=-1)
    denominator = cm.sum(-2) + cm.sum(-1)
    return np.mean(np.divide(2 * diagonal, denominator, out=np.zeros_like(denominator, dtype=float),
                             where=denominator != 0), axis=-1)


def outcome(a, b, low, high):
    if min(a, b) >= 98:
        return "ceiling"
    if max(a, b) <= 35:
        return "floor"
    if low > -2 and high < 2:
        return "equivalent"
    if high < -2 or low > 2:
        return "outside"
    return "inconclusive"


def bootstrap_summary():
    df = read("model_file_predictions")
    manifest, _ = inputs()
    files = sorted(manifest.file_id)
    label_codes = {label: i for i, label in enumerate(CLASSES)}
    y = manifest.set_index("file_id").loc[files].label.map(label_codes).to_numpy()
    k = len(CLASSES)
    rng = np.random.default_rng(42)
    weights = np.zeros((N_BOOT, len(files)), dtype=np.float64)
    for label in range(k):
        idx = np.flatnonzero(y == label)
        weights[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=N_BOOT)
    rows, deltas, disagreements = [], [], []
    expected = list(product(SEEDS, files))
    for keys, group in df.groupby(["band", "feature_set", "protocol"], sort=False):
        band, feature_set, protocol = keys
        entries = {}
        for edge, est in group.groupby(["source", "target"], sort=False):
            est = est.set_index(["seed", "file_id"]).sort_index()
            assert list(est.index) == expected
            assert (est.y_true.map(label_codes).to_numpy().reshape(-1, len(files)) == y).all()
            p = est.y_pred.map(label_codes).to_numpy().reshape(-1, len(files))
            fold_id = est.fold.to_numpy().reshape(-1, len(files))
            indicators = np.eye(k * k, dtype=float)[y * k + p]
            counts = indicators.sum(axis=1).reshape(len(SEEDS), k, k)
            draws = weights @ indicators.transpose(1, 0, 2).reshape(len(files), -1)
            f1_draws = macro_f1(draws.reshape(N_BOOT, len(SEEDS), k, k)).mean(axis=1)
            entries[edge] = (macro_f1(counts), f1_draws, p, fold_id)
        assert len(entries) == 5
        ref, ref_boot, ref_predictions, ref_fold = entries["hilbert", "hilbert"]
        for mode, contrast in product(MODES, ("same", "transfer")):
            point, boot, predictions, fold = entries[mode if contrast == "same" else "hilbert", mode]
            np.testing.assert_array_equal(fold, ref_fold)
            lo, hi = np.percentile(100 * (boot - ref_boot), [2.5, 97.5])
            a, b = 100 * ref.mean(), 100 * point.mean()
            changes = predictions != ref_predictions
            info = dict(band=band, feature_set=feature_set, protocol=protocol, mode=mode, contrast=contrast)
            rows.append(dict(**info, ref_f1_pct=a, candidate_f1_pct=b, delta_pp=b - a,
                             ci_low_pp=lo, ci_high_pp=hi, changed_files_mean=changes.sum(axis=1).mean(),
                             changed_files_ever=changes.any(axis=0).sum(), decision=outcome(a, b, lo, hi)))
            deltas.extend(dict(**info, seed=seed, ref_f1_pct=100 * ref[i], candidate_f1_pct=100 * point[i],
                               delta_pp=100 * (point[i] - ref[i]), changed_files=changes[i].sum())
                          for i, seed in enumerate(SEEDS))
            disagreements.extend(dict(**info, seed=SEEDS[i], file_id=files[j], y_true=CLASSES[y[j]],
                                      reference_pred=CLASSES[ref_predictions[i, j]],
                                      candidate_pred=CLASSES[predictions[i, j]])
                                 for i, j in zip(*np.where(changes)))
    assert len(rows) == 120
    write(rows, "model_paired_summary")
    write(deltas, "model_paired_seeds")
    write(disagreements, "model_changed_files")
    return pd.DataFrame(rows)


def save(fig, filename):
    fig.savefig(OUT / filename, dpi=185, facecolor="white", bbox_inches="tight", pad_inches=.14)
    plt.close(fig)


def setup_plots():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 14, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#e0e5e9",
        "axes.axisbelow": True, "legend.frameon": False, "axes.titleweight": "bold",
        "figure.facecolor": "white", "savefig.transparent": False,
    })


def draw_q():
    q = read("q_gain")
    f = np.linspace(0, FS / 2, 1201)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10.4, 5.65), layout="constrained")
    colors = ["#146B84", "#57651D", "#981946", "#8B4D15", "#584BA6"]
    for ax, mode in zip(axes, ("fixed", "minimax")):
        ax.axhline(1, color="#232529", lw=1, ls="--", label="Q lý tưởng")
        ax.axvline(FS / 4, color="#666666", lw=1, ls=":")
        if mode == "fixed":
            ax.plot(f, np.sin(2 * np.pi * f / FS) / .933, color=COLORS[mode], lw=2)
            for band in BANDS:
                ax.axvline(np.mean(band), color="#8b5c46", alpha=.4, lw=.9)
        else:
            for color, band in zip(colors, BANDS):
                inside = (f >= band[0]) & (f <= band[1])
                ax.plot(f[inside], np.sin(2 * np.pi * f[inside] / FS) / c_value(band, mode),
                        color=color, lw=2, label=band_name(band))
        ax.set_ylim(0, 1.55)
        ax.set_ylabel("Hệ số khuếch đại Q")
        ax.set_title(("c cố định = 0,933" if mode == "fixed" else "c tính lại cho từng dải"), loc="left")
    axes[0].text(3035, 0.09, "3.000 Hz", color="#333333")
    axes[1].legend(loc="lower center", ncol=3, fontsize=11)
    axes[1].set(xlim=(0, 6000), xlabel="Tần số (Hz)")
    assert len(q) == 10
    save(fig, "hinh_1_q_gain.png")


def illustration(median, worst):
    manifest, _ = inputs()
    displayed_waves, displayed_spectra = [], []
    fig_time, axes = plt.subplots(4, 3, sharex=True, figsize=(12.15, 7.55), layout="constrained",
                                 gridspec_kw={"height_ratios": [1.6, 1, 1.6, 1]})
    fig_spec, spectral_axes = plt.subplots(2, 3, sharex=True, sharey=True,
                                          figsize=(12.15, 5.9), layout="constrained")
    time = np.arange(600) / ENV_FS * 1000
    for i, (file, file_kind) in enumerate(((median, "Trung vị"), (worst, "Xấu nhất"))):
        row = next(r for r in manifest.itertuples() if r.file_id == file)
        x = load_signal(row)
        fault = {"IR": "BPFI", "OR": "BPFO", "B": "BSF"}[row.label]
        target = config.bearing_fault_frequencies(row.rpm)[fault]
        for j, band in enumerate(SHOWN):
            _, _, dc = demodulate(x, band)
            wave = {m: v[WARM::2] for m, v in dc.items()}
            starts = {m: v[:len(time)] for m, v in wave.items()}
            ref = starts["hilbert"]
            normalization = np.sqrt(np.mean(wave["hilbert"] ** 2))
            ax, er = axes[2 * i, j], axes[2 * i + 1, j]
            specax = spectral_axes[i, j]
            f, a_ref = amplitude_spectrum(wave["hilbert"], ENV_FS)
            use = (f > 0) & (f <= 500)
            top = a_ref[use].max()
            hz_bins = np.floor(f[use]).astype(int)
            hz, first = np.unique(hz_bins, return_index=True)
            ax.set_title(f"{file_kind} {file}\n{band_name(band)} Hz", fontsize=13)
            specax.set_title(f"{file_kind} {file}\n{band_name(band)} Hz", fontsize=13)
            ax.set_xticks([0, 25, 50, 75, 100])
            for line in (1, 2, 3):
                harmonic = line * target
                if harmonic <= 500:
                    specax.axvline(harmonic, color="#727784", ls=":", lw=1, zorder=5)
                    specax.text(harmonic, 0, f"{line}×", fontsize=11, color="#424755",
                                ha="center", va="bottom", zorder=6)
            for method, v in wave.items():
                color = COLORS[method]
                ax.plot(time, starts[method] / normalization, color=color, lw=1.15, alpha=.88)
                _, a = amplitude_spectrum(v, ENV_FS)
                display_amplitude = np.maximum.reduceat(a[use], first)
                relative_db = 20 * np.log10(np.maximum(display_amplitude / top, 1e-9))
                specax.plot(hz, relative_db, color=color, lw=1.05, alpha=.82,
                            linestyle="--" if method == "hilbert" else "-",
                            zorder=4 if method == "hilbert" else 3)
                residual = (starts[method] - ref) / normalization
                if method != "hilbert":
                    er.plot(time, residual, color=color, lw=1.05)
                displayed_waves.append(pd.DataFrame(dict(
                    file_id=file, band=band_name(band), mode=method, time_ms=time,
                    envelope_over_reference_rms=starts[method] / normalization,
                    residual_over_reference_rms=residual, hilbert_rms=normalization,
                )))
                displayed_spectra.append(pd.DataFrame(dict(
                    file_id=file, band=band_name(band), mode=method, interval_start_hz=hz,
                    max_amplitude=display_amplitude, relative_db=relative_db,
                    reference_max_amplitude=top, fault_family=fault, fundamental_hz=target,
                )))
            er.axhline(0, color="#555555", lw=.7)
            specax.text(0.98, .94, fault, ha="right", va="top", transform=specax.transAxes,
                        fontsize=11, color="#333333")
            if j == 0:
                ax.set_ylabel("Envelope / RMS")
                er.set_ylabel("Sai số / RMS")
                specax.set_ylabel("Biên độ (dB)")
            if i == 1:
                er.set_xlabel("Sau warm-up (ms)")
                specax.set_xlabel("Tần số envelope (Hz)")
    handles = [Line2D([], [], color=color, label=LABELS[key]) for key, color in COLORS.items()]
    fig_time.legend(handles=handles, loc="outside upper center", ncol=3)
    fig_spec.legend(handles=handles, loc="outside upper center", ncol=3)
    spectral_axes[0, 0].set(xlim=(0, 500), ylim=(-64, 4), xticks=[0, 125, 250, 375, 500])
    save(fig_time, "hinh_2_envelope.png")
    save(fig_spec, "hinh_3_spectrum.png")
    write(pd.concat(displayed_waves, ignore_index=True), "illustration_waveforms")
    write(pd.concat(displayed_spectra, ignore_index=True), "illustration_spectra")


def draw_offset(summary):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), layout="constrained")
    for ax, field, title, unit in zip(axes, ("nrmse_ac", "bias_db"),
                                     ("Sai số dạng sóng sau khử DC", "Thiên lệch mức trước khử DC"),
                                     ("NRMSE (%)", "Bias (dB)")):
        scale = 100 if field == "nrmse_ac" else 1
        for mode in MODES:
            s = summary[summary["mode"].eq(mode)].sort_values("offset_hz")
            x = s.offset_hz.to_numpy()
            ax.plot(x, s[f"{field}_median"] * scale, "o-", color=COLORS[mode], label=LABELS[mode])
            ax.fill_between(x, s[f"{field}_q25"] * scale, s[f"{field}_q75"] * scale,
                            color=COLORS[mode], alpha=.15)
        ax.axhline(0, color="#81818B", lw=.7)
        ax.axvline(0, color="#81818B", ls=":", lw=1)
        ax.set_title(title, fontsize=13)
        ax.set(xlabel="Tâm dải − 3.000 Hz (Hz)", ylabel=unit,
               xticks=[-2000, -1000, 0, 1000, 1750])
    axes[0].legend(loc="upper left", fontsize=11)
    save(fig, "hinh_4_offset.png")


def draw_model(data):
    styles = {
        ("minimax", "same"): ("o", -0.27),
        ("minimax", "transfer"): ("^", -0.09),
        ("fixed", "same"): ("o", .09),
        ("fixed", "transfer"): ("^", .27),
    }
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.5), sharex=True, sharey=True,
                             layout="constrained")
    low, high = data.ci_low_pp.min(), data.ci_high_pp.max()
    margin = max(1, (high - low) / 50)
    for i, feature_set in enumerate(SETS):
        for j, protocol in enumerate(PROTOCOLS):
            ax = axes[i, j]
            ax.axvspan(-2, 2, color="#DCECDD")
            ax.axvline(0, color="#666666", lw=1)
            for y, band in enumerate(BANDS):
                selected = data[data.band.eq(band_name(band)) & data.feature_set.eq(feature_set)
                                & data.protocol.eq(protocol)]
                for row in selected.itertuples():
                    marker, dy = styles[row.mode, row.contrast]
                    color = COLORS[row.mode]
                    ax.hlines(y + dy, row.ci_low_pp, row.ci_high_pp, color=color, lw=1.2)
                    ax.plot(row.delta_pp, y + dy, marker=marker, color=color, ms=4.8)
            ax.set_title(f"{'Envelope' if i == 0 else '22 đặc trưng'}\n{PROTOCOL_LABELS[protocol]}",
                         fontsize=13)
            ax.set(xlim=(min(-3, low - margin), max(3, high + margin)),
                   yticks=range(len(BANDS)), yticklabels=[band_name(b) for b in BANDS])
            if i == 1:
                ax.set_xlabel("Δ Macro-F1 (điểm %)", fontsize=13)
            if j == 0:
                ax.set_ylabel("Dải BPF (Hz)")
    axes[0, 0].invert_yaxis()
    handles = [Line2D([], [], color=COLORS[m], marker=marker, ms=5,
                      label=f"{'c theo dải' if m == 'minimax' else 'c cố định'}, "
                            f"{'cùng phương pháp' if contrast == 'same' else 'Hilbert → Hybrid'}")
               for (m, contrast), (marker, _) in styles.items()]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, fontsize=14)
    save(fig, "hinh_5_macro_f1.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dsp", "model", "all"))
    args = parser.parse_args()
    setup_plots()
    if args.stage in ("dsp", "all"):
        summary, median, worst = dsp_summary()
        draw_q()
        illustration(median, worst)
        draw_offset(summary)
    if args.stage in ("model", "all"):
        draw_model(bootstrap_summary())

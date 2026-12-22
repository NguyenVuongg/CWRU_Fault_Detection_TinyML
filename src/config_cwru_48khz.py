"""Configuration shared by the four independent CWRU 48 kHz notebooks."""

from pathlib import Path

from .config import CWRU_12_MLP_SETTINGS, SKF_6205_GEOMETRY

SOURCE_FS_HZ = 48_000
DSP_FS_HZ = 48_000
WINDOW_SIZE_RAW = 8192
STRIDE_RAW = 4096
WARMUP_SAMPLES = WINDOW_SIZE_RAW
ENV_DECIM = 1
MERGE_UNRESOLVABLE = False
LP_CUTOFF_HZ = 750.0
BAND_HZ = (2000.0, 4000.0)
BAND_POLICY = "fixed_from_train_survey"
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data" / "raw"
OUTPUT_DIR = REPO_ROOT / "notebooks_cwru_48khz" / "outputs"
BAND_OUTPUT_DIR = OUTPUT_DIR / f"band_{BAND_HZ[0]:g}_{BAND_HZ[1]:g}_hz"
GEOMETRY = SKF_6205_GEOMETRY
REFERENCE_RPM = 1797.0
METHODS = ("hybrid",)
ENVELOPE_OPTIONS = {"hybrid": {"remove_dc": True}}
SURVEY_SECONDS = 2.0
SURVEY_FFT_SEGMENT = 32768
SEED = 42
TRAINING_SEEDS = tuple(range(42, 52))
FEATURE_VALIDATION_SEEDS = (42, 43)
N_SPLITS = 4
SPLIT_STRATIFY_COL = "class_label"
HOLDOUT_FOLD = 0
EPOCHS = CWRU_12_MLP_SETTINGS["epochs"]
BATCH_SIZE = CWRU_12_MLP_SETTINGS["batch_size"]
LEARNING_RATE = CWRU_12_MLP_SETTINGS["learning_rate"]
MLP_KWARGS = CWRU_12_MLP_SETTINGS["mlp_kwargs"]
USE_CLASS_WEIGHT = CWRU_12_MLP_SETTINGS["use_class_weight"]
TRAINING_FEATURE_CANDIDATE = "merged"
COMPACT_FEATURE_CANDIDATE = "compact_time_envelope"

FEATURE_SETTINGS = {
    "window_size": WINDOW_SIZE_RAW,
    "stride": STRIDE_RAW,
    "warmup_samples": WARMUP_SAMPLES,
    "envelope_decimation": ENV_DECIM,
    "merge_unresolvable": MERGE_UNRESOLVABLE,
    "lp_cutoff_hz": LP_CUTOFF_HZ,
    "geometry": GEOMETRY,
    "reference_rpm": REFERENCE_RPM,
}

PREPROCESSING = {
    "output_dir": BAND_OUTPUT_DIR,
    "fault_source_fs_hz": SOURCE_FS_HZ,
    "target_fs_hz": DSP_FS_HZ,
    "band_hz": BAND_HZ,
    "lp_cutoff_hz": LP_CUTOFF_HZ,
    "window_size": WINDOW_SIZE_RAW,
    "stride": STRIDE_RAW,
    "warmup_samples": WARMUP_SAMPLES,
    "envelope_decimation": ENV_DECIM,
    "merge_unresolvable": MERGE_UNRESOLVABLE,
    "save_features": True,
}

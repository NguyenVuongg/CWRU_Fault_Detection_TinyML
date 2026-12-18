"""Steady-state Hybrid experiment for the seven HUST Bearing labels."""

from pathlib import Path

from .config import CWRU_12_MLP_SETTINGS

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data" / "HUST_Bearing" / "HUST bearing dataset"
OUTPUT_DIR = REPO_ROOT / "notebooks_hust_bearing" / "outputs"
FS_HZ = 51_200
WINDOW_SIZE = 8192
STRIDE = WINDOW_SIZE
WARMUP = WINDOW_SIZE
LP_CUTOFF_HZ = 750.0
BAND_HZ = (2500.0, 4500.0)
SURVEY_SECONDS = 2
SURVEY_FFT_SEGMENT = 32768
CANDIDATE_BANDS_HZ = (
    (2500, 4500), (2500, 5500), (2500, 6500), (2500, 7000), (2000, 7000),
    (3000, 7000), (3500, 6500), (5000, 7000), (5500, 8500), (6000, 10000),
    (7500, 11000), (8000, 12500), (10000, 15000), (5000, 11000), (11000, 15000),
)
SPLIT_SEED = 42
N_SPLITS = 4
SPLIT_STRATIFY_COL = "label"
HOLDOUT_FOLD = 0
VALIDATION_SEEDS = (42, 43)
TRAINING_SEEDS = tuple(range(42, 52))
EPOCHS = CWRU_12_MLP_SETTINGS["epochs"]
BATCH_SIZE = CWRU_12_MLP_SETTINGS["batch_size"]
LEARNING_RATE = CWRU_12_MLP_SETTINGS["learning_rate"]
MLP_KWARGS = CWRU_12_MLP_SETTINGS["mlp_kwargs"]
USE_CLASS_WEIGHT = CWRU_12_MLP_SETTINGS["use_class_weight"]
TRAINING_FEATURE_CANDIDATE = "time_envelope"
LABELS = ("B", "I", "IB", "IO", "N", "O", "OB")

# Pitch diameters are estimates from Electronics 2024, 13, 375, Table 1.
_BEARING_DIMENSIONS_MM = {
    "6204": (8, 7.6, 33.5),
    "6205": (9, 7.8, 38.5),
    "6206": (9, 9.0, 46.0),
    "6207": (9, 11.0, 53.5),
    "6208": (9, 12.0, 60.0),
}
GEOMETRY_BY_MODEL = {
    model: {
        "n_balls": count,
        "ball_diameter_in": ball_mm / 25.4,
        "pitch_diameter_in": pitch_mm / 25.4,
        "contact_angle_deg": 0.0,
    }
    for model, (count, ball_mm, pitch_mm) in _BEARING_DIMENSIONS_MM.items()
}
FAULT_FAMILIES = {"B": "BSF", "I": "BPFI", "O": "BPFO"}
ENVELOPE_OPTIONS = {"hybrid": {"remove_dc": True}}
FEATURE_SETTINGS = {
    "window_size": WINDOW_SIZE,
    "stride": STRIDE,
    "warmup_samples": WARMUP,
    "lp_cutoff_hz": LP_CUTOFF_HZ,
    "geometry_by_model": GEOMETRY_BY_MODEL,
}

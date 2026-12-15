"""Central configuration for the first runnable AI Engine version."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AI_ENGINE_DIR = Path(__file__).resolve().parent
DATA_DIR = AI_ENGINE_DIR / "data"
TESTING_DATA_DIR = DATA_DIR / "testing"
SAVED_MODELS_DIR = AI_ENGINE_DIR / "saved_models"
REPORTS_DIR = AI_ENGINE_DIR / "reports"

BASELINE_DATA_PATH = TESTING_DATA_DIR / "baseline_normal.csv"
TEST_DATA_PATH = TESTING_DATA_DIR / "test_telemetry.csv"
MODEL_PATH = SAVED_MODELS_DIR / "isolation_forest.joblib"
PREDICTION_PATH = REPORTS_DIR / "predictions.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "baseline_features.csv"

# Fitur yang dipakai model. Urutan ini harus sama saat training dan prediksi.
FEATURE_COLUMNS = [
    "cpu_percent",
    "ram_percent",
    "disk_percent",
    "rx_kbps",
    "tx_kbps",
    "new_ports_count",
]

# Kolom mentah yang diharapkan dari Agent pada versi awal.
REQUIRED_RAW_COLUMNS = [
    "device_id",
    "timestamp",
    "cpu_percent",
    "ram_percent",
    "disk_percent",
    "network_rx_bytes_total",
    "network_tx_bytes_total",
    "new_ports_count",
]

RANDOM_STATE = 42
N_ESTIMATORS = 200

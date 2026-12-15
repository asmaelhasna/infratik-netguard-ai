
"""Train and calibrate an Isolation Forest model."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from ai_engine.config import (
    BASELINE_DATA_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    N_ESTIMATORS,
    RANDOM_STATE,
)
from ai_engine.preprocess import preprocess_telemetry


TARGET_BASELINE_FALSE_POSITIVE_RATE = 0.02


def train_model(
    input_path: Path = BASELINE_DATA_PATH,
    model_path: Path = MODEL_PATH
):
    raw_data = pd.read_csv(input_path)
    processed = preprocess_telemetry(raw_data)

    # Train only on normal observations.
    if "known_label" in processed.columns:
        processed = processed.loc[
            processed["known_label"] == 0
        ].copy()

    if len(processed) < 30:
        raise ValueError(
            "Data baseline terlalu sedikit. "
            "Siapkan minimal 30 baris normal."
        )

    X_train = processed[FEATURE_COLUMNS].astype(float)

    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_train)

    # Calibrate the model using normal baseline scores.
    baseline_scores = model.score_samples(X_train)

    score_threshold = float(
        np.quantile(
            baseline_scores,
            TARGET_BASELINE_FALSE_POSITIVE_RATE
        )
    )

    baseline_predictions = (
        baseline_scores < score_threshold
    )

    flagged_count = int(baseline_predictions.sum())

    # Use a more conservative threshold for individual metrics.
    baseline_upper_bounds_q999 = (
        X_train[
            [
                "cpu_percent",
                "ram_percent",
                "disk_percent",
                "rx_kbps",
                "tx_kbps",
            ]
        ]
        .quantile(0.999)
        .to_dict()
    )

    # Port changes are handled as review warnings,
    # not automatically classified as confirmed anomalies.
    baseline_new_ports_limit = float(
        X_train["new_ports_count"].quantile(0.995)
    )

    artifact = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "score_threshold": score_threshold,
        "target_baseline_false_positive_rate": (
            TARGET_BASELINE_FALSE_POSITIVE_RATE
        ),
        "baseline_upper_bounds_q999": (
            baseline_upper_bounds_q999
        ),
        "baseline_new_ports_limit": baseline_new_ports_limit,
        "trained_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "training_rows": int(len(X_train)),
        "algorithm": "IsolationForest",
        "random_state": RANDOM_STATE,
    }

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(artifact, model_path)

    print("Training dan kalibrasi selesai.")
    print(f"Model tersimpan: {model_path}")
    print(f"Jumlah data normal: {len(X_train)}")

    print(
        "Target alert baseline: "
        f"{TARGET_BASELINE_FALSE_POSITIVE_RATE * 100:.1f}%"
    )

    print(
        "Data baseline ditandai anomali: "
        f"{flagged_count} "
        f"({flagged_count / len(X_train) * 100:.2f}%)"
    )

    print(f"Batas skor model: {score_threshold:.6f}")

    print(
        "Batas jumlah port baru normal: "
        f"{baseline_new_ports_limit:.2f}"
    )

    print(
        "Pemeriksaan metrik individual: "
        "persentil ke-99,9."
    )

    print(
        "Catatan: hasil ini merupakan kalibrasi baseline, "
        "bukan akurasi model."
    )

    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train NetGuard Isolation Forest model."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=BASELINE_DATA_PATH
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH
    )

    args = parser.parse_args()

    train_model(
        args.input,
        args.model
    )


if __name__ == "__main__":
    main()

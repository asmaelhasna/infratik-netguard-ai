
"""Run calibrated anomaly detection against telemetry data."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from ai_engine.config import (
    MODEL_PATH,
    PREDICTION_PATH,
    TEST_DATA_PATH,
)
from ai_engine.preprocess import preprocess_telemetry


def find_metric_reasons(row: pd.Series, upper_bounds: dict) -> list:
    """Find individual metrics exceeding calibrated baseline limits."""

    labels = {
        "cpu_percent": "CPU",
        "ram_percent": "RAM",
        "disk_percent": "Disk",
        "rx_kbps": "trafik masuk (RX)",
        "tx_kbps": "trafik keluar (TX)",
    }

    reasons = []

    for feature, description in labels.items():
        limit = upper_bounds.get(feature)

        if limit is None:
            continue

        if float(row[feature]) > float(limit):
            reasons.append(description)

    return reasons



def build_anomaly_reason(row: pd.Series) -> str:
    """Explain confirmed anomaly indicators."""

    reasons = []

    if row["model_is_anomaly"]:
        reasons.append(
            "Isolation Forest mendeteksi pola gabungan metrik "
            "yang berbeda dari baseline."
        )

    if row["rule_is_anomaly"]:
        rule_reasons = row["rule_reasons"]

        # Support both string and list values.
        if isinstance(rule_reasons, (list, tuple, set)):
            metric_text = ", ".join(rule_reasons)
        else:
            metric_text = str(rule_reasons).strip()

        if metric_text:
            reasons.append(
                f"Metrik yang melewati batas baseline: "
                f"{metric_text}."
            )

    if not reasons:
        return "Tidak ada indikator anomali performa yang ditemukan."

    return " ".join(reasons)

def build_review_reason(row: pd.Series) -> str:
    """Explain port changes that require operator review."""

    if not row["port_review_required"]:
        return "Tidak ada perubahan port yang perlu ditinjau."

    return (
        f"Ditemukan {int(row['new_ports_count'])} port baru "
        "dalam interval pengamatan. Cocokkan dengan whitelist "
        "dan periksa hasil vulnerability scanner."
    )



def build_recommendation(row: pd.Series) -> str:
    """Generate recommendations based on detection results."""

    recommendations = []

    if row["is_anomaly"]:
        if row["model_is_anomaly"]:
            recommendations.append(
                "Periksa grafik historis, proses aktif, "
                "dan log perangkat."
            )

        if row["rule_is_anomaly"]:
            metric_text = str(row["rule_reasons"])

            recommendations.append(
                f"Periksa nilai {metric_text} yang melewati "
                "batas baseline."
            )

    if row["port_review_required"]:
        recommendations.append(
            "Tinjau port baru, cocokkan dengan whitelist, "
            "verifikasi layanan terkait, dan periksa hasil "
            "vulnerability scanner."
        )

    if not recommendations:
        return (
            "Tidak ditemukan indikator yang memerlukan pemeriksaan. "
            "Lanjutkan pemantauan secara berkala."
        )

    recommendations.append(
        "Verifikasi kondisi perangkat sebelum melakukan tindakan."
    )

    return " ".join(recommendations)


def print_evaluation(
    title: str,
    y_true: pd.Series,
    y_pred: pd.Series,
) -> None:
    """Print binary classification evaluation metrics."""

    print(f"\n{title}")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.3f}")
    print(
        f"Precision: "
        f"{precision_score(y_true, y_pred, zero_division=0):.3f}"
    )
    print(
        f"Recall   : "
        f"{recall_score(y_true, y_pred, zero_division=0):.3f}"
    )
    print(
        f"F1-score : "
        f"{f1_score(y_true, y_pred, zero_division=0):.3f}"
    )
    print("Confusion matrix (baris=label asli, kolom=prediksi):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))


def predict_file(
    input_path: Path = TEST_DATA_PATH,
    model_path: Path = MODEL_PATH,
    output_path: Path = PREDICTION_PATH,
) -> pd.DataFrame:

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model belum ditemukan: {model_path}. "
            "Jalankan train_model.py terlebih dahulu."
        )

    artifact = joblib.load(model_path)

    model = artifact["model"]
    feature_columns = artifact["feature_columns"]

    if "score_threshold" not in artifact:
        raise ValueError(
            "Model belum memiliki batas skor kalibrasi. "
            "Jalankan train_model.py kembali."
        )

    if "baseline_upper_bounds_q999" not in artifact:
        raise ValueError(
            "Batas persentil 99,9 belum tersedia. "
            "Jalankan train_model.py versi terbaru."
        )

    if "baseline_new_ports_limit" not in artifact:
        raise ValueError(
            "Batas port baru belum tersedia. "
            "Jalankan train_model.py versi terbaru."
        )

    score_threshold = float(artifact["score_threshold"])
    upper_bounds = artifact["baseline_upper_bounds_q999"]
    new_ports_limit = float(artifact["baseline_new_ports_limit"])

    raw_data = pd.read_csv(input_path)
    processed = preprocess_telemetry(raw_data)

    X = processed[feature_columns].astype(float)

    # Layer 1: calibrated Isolation Forest.
    model_scores = model.score_samples(X)

    model_flags = model_scores < score_threshold

    # Layer 2: individual metric baseline checks.
    all_rule_reasons = []

    for _, row in processed.iterrows():
        reasons = find_metric_reasons(row, upper_bounds)
        all_rule_reasons.append(reasons)

    rule_flags = [
        len(reasons) > 0
        for reasons in all_rule_reasons
    ]

    # Layer 3: port changes are review warnings, not confirmed attacks.
    port_review_flags = (
        processed["new_ports_count"] > new_ports_limit
    ).tolist()

    # Confirmed anomaly indicators combine model and metric rules.
    anomaly_flags = [
        bool(model_flag or rule_flag)
        for model_flag, rule_flag in zip(model_flags, rule_flags)
    ]

    # All alerts include anomalies and port review warnings.
    alert_flags = [
        bool(anomaly_flag or port_flag)
        for anomaly_flag, port_flag in zip(
            anomaly_flags,
            port_review_flags
        )
    ]

    result = processed.copy()

    result["model_is_anomaly"] = model_flags
    result["rule_is_anomaly"] = rule_flags
    result["port_review_required"] = port_review_flags

    result["is_anomaly"] = anomaly_flags
    result["alert_required"] = alert_flags

    # Status priority: anomaly, port review, normal.
    result["status"] = [
        "ANOMALI" if anomaly_flag
        else "PERLU_DITINJAU" if port_flag
        else "NORMAL"
        for anomaly_flag, port_flag in zip(
            anomaly_flags,
            port_review_flags
        )
    ]

    # Lower model score means more unusual.
    # These values are not probabilities or percentages.
    result["model_score"] = model_scores.round(6)
    result["anomaly_score"] = (-model_scores).round(6)

    result["rule_reasons"] = [
        ", ".join(reasons)
        for reasons in all_rule_reasons
    ]

    result["anomaly_reason"] = result.apply(
        build_anomaly_reason,
        axis=1
    )

    result["review_reason"] = result.apply(
        build_review_reason,
        axis=1
    )

    result["recommendation"] = result.apply(
        build_recommendation,
        axis=1
    )

    # Save results.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(output_path, index=False)

    anomaly_count = int(result["is_anomaly"].sum())
    review_count = int(result["port_review_required"].sum())
    alert_count = int(result["alert_required"].sum())

    print("\nPrediksi selesai.")
    print(f"Hasil tersimpan: {output_path}")
    print(f"Total data dianalisis: {len(result)}")
    print(f"Anomali performa: {anomaly_count}")
    print(f"Perlu ditinjau (port baru): {review_count}")
    print(f"Total data yang memerlukan perhatian: {alert_count}")
    print(f"Batas skor model: {score_threshold:.6f}")
    print(f"Batas port baru normal: {new_ports_limit:.2f}")

    # Evaluate only when ground-truth labels are available.
    if "known_label" in result.columns:

        valid_labels = result["known_label"].isin([0, 1])
        evaluation_data = result.loc[valid_labels].copy()

        if not evaluation_data.empty:
            y_true = evaluation_data["known_label"].astype(int)

            y_model = (
                evaluation_data["model_is_anomaly"].astype(int)
            )

            y_anomaly = (
                evaluation_data["is_anomaly"].astype(int)
            )

            y_alert = (
                evaluation_data["alert_required"].astype(int)
            )

            print(
                "\nEvaluasi menggunakan label dataset simulasi, "
                "bukan data jaringan OPD."
            )

            print_evaluation(
                "1. Isolation Forest saja:",
                y_true,
                y_model
            )

            print_evaluation(
                "2. Deteksi anomali performa:",
                y_true,
                y_anomaly
            )

            print_evaluation(
                "3. Seluruh alert termasuk perubahan port:",
                y_true,
                y_alert
            )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect anomalies in telemetry CSV."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=TEST_DATA_PATH
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=PREDICTION_PATH
    )

    args = parser.parse_args()

    predict_file(
        args.input,
        args.model,
        args.output
    )


if __name__ == "__main__":
    main()

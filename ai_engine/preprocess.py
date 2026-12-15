
"""Validate raw telemetry and derive model features."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ai_engine.config import (
    BASELINE_DATA_PATH,
    FEATURE_COLUMNS,
    PROCESSED_DATA_PATH,
    REQUIRED_RAW_COLUMNS,
)


def preprocess_telemetry(data: pd.DataFrame) -> pd.DataFrame:
    """Convert raw telemetry into model-ready features.

    RX/TX input fields are cumulative byte counters.
    RX/TX output features are calculated in kilobits per second (kbps).
    The first observation for each device is excluded because no previous
    counter is available to calculate its network rate.
    """

    missing_columns = [
        column
        for column in REQUIRED_RAW_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Kolom wajib tidak ditemukan: "
            + ", ".join(missing_columns)
        )

    result = data.copy()

    result["device_id"] = result["device_id"].astype("string").str.strip()
    result["timestamp"] = pd.to_datetime(
        result["timestamp"],
        errors="coerce"
    )

    numeric_columns = [
        "cpu_percent",
        "ram_percent",
        "disk_percent",
        "network_rx_bytes_total",
        "network_tx_bytes_total",
        "new_ports_count",
    ]

    for column in numeric_columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce"
        )

    if "open_ports_count" in result.columns:
        result["open_ports_count"] = pd.to_numeric(
            result["open_ports_count"],
            errors="coerce"
        )

    result = result.dropna(
        subset=[
            "device_id",
            "timestamp",
            *numeric_columns
        ]
    ).copy()

    result = result.loc[
        result["device_id"].str.len() > 0
    ].copy()

    result = result.sort_values(
        ["device_id", "timestamp"]
    ).reset_index(drop=True)

    valid_percentages = (
        result["cpu_percent"].between(0, 100)
        & result["ram_percent"].between(0, 100)
        & result["disk_percent"].between(0, 100)
    )

    valid_counts = (
        (result["network_rx_bytes_total"] >= 0)
        & (result["network_tx_bytes_total"] >= 0)
        & (result["new_ports_count"] >= 0)
    )

    result = result.loc[
        valid_percentages & valid_counts
    ].copy()

    grouped = result.groupby("device_id", sort=False)

    elapsed_seconds = (
        grouped["timestamp"]
        .diff()
        .dt.total_seconds()
    )

    rx_delta = grouped["network_rx_bytes_total"].diff()
    tx_delta = grouped["network_tx_bytes_total"].diff()

    valid_interval = (
        elapsed_seconds.gt(0)
        & rx_delta.ge(0)
        & tx_delta.ge(0)
    )

    result["rx_kbps"] = (
        rx_delta * 8 / elapsed_seconds / 1000
    ).where(valid_interval)

    result["tx_kbps"] = (
        tx_delta * 8 / elapsed_seconds / 1000
    ).where(valid_interval)

    output_columns = [
        "device_id",
        "timestamp",
        *FEATURE_COLUMNS
    ]

    if "known_label" in result.columns:
        result["known_label"] = pd.to_numeric(
            result["known_label"],
            errors="coerce"
        )

        result = result.dropna(
            subset=["known_label"]
        ).copy()

        result["known_label"] = result["known_label"].astype(int)
        output_columns.append("known_label")

    processed = result[output_columns].copy()

    processed = processed.replace(
        [np.inf, -np.inf],
        np.nan
    )

    processed = processed.dropna(
        subset=FEATURE_COLUMNS
    ).reset_index(drop=True)

    if processed.empty:
        raise ValueError(
            "Tidak ada baris valid setelah preprocessing. "
            "Periksa data telemetry dan interval timestamp."
        )

    return processed


def preprocess_csv(
    input_path: Path,
    output_path: Path
) -> pd.DataFrame:

    raw_data = pd.read_csv(input_path)
    processed = preprocess_telemetry(raw_data)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    processed.to_csv(output_path, index=False)

    print(f"Preprocessing selesai: {output_path}")
    print(f"Jumlah baris valid: {len(processed)}")
    print(f"Fitur model: {', '.join(FEATURE_COLUMNS)}")
    print("Satuan RX/TX: kbps")

    return processed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess raw telemetry CSV."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=BASELINE_DATA_PATH
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED_DATA_PATH
    )

    args = parser.parse_args()

    preprocess_csv(args.input, args.output)


if __name__ == "__main__":
    main()

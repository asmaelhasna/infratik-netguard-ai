"""Generate deterministic synthetic telemetry for local pipeline testing.

This data is for software testing only. It is not real OPD/device telemetry.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ai_engine.config import BASELINE_DATA_PATH, TEST_DATA_PATH


def make_device_data(
    rng: np.random.Generator,
    device_id: str,
    periods: int,
    start_time: str,
    inject_anomalies: bool = False,
) -> pd.DataFrame:
    """Create one device's time-series telemetry with cumulative network counters."""
    timestamps = pd.date_range(start=start_time, periods=periods, freq="min")

    cpu = np.clip(rng.normal(35, 5, periods), 8, 65)
    ram = np.clip(rng.normal(50, 5, periods), 22, 72)
    disk = np.clip(42 + np.linspace(0, 2, periods) + rng.normal(0, 0.25, periods), 30, 80)

    # Network is represented as cumulative bytes, like common OS network counters.
    rx_kbps = rng.lognormal(mean=5.35, sigma=0.20, size=periods)
    tx_kbps = rng.lognormal(mean=4.85, sigma=0.20, size=periods)

    # A small number of new ports can appear during normal operations.
    new_ports = rng.choice([0, 1], size=periods, p=[0.94, 0.06])
    open_ports = rng.integers(4, 16, size=periods)
    labels = np.zeros(periods, dtype=int)

    if inject_anomalies:
        # Deliberately obvious scenarios so the end-to-end test is easy to inspect.
        cpu[20:30] = rng.normal(94, 2, 10)
        labels[20:30] = 1

        ram[48:57] = rng.normal(95, 1.5, 9)
        labels[48:57] = 1

        rx_kbps[78:87] = rng.uniform(6000, 9000, 9)
        tx_kbps[78:87] = rng.uniform(4000, 7000, 9)
        labels[78:87] = 1

        new_ports[100:106] = rng.integers(4, 9, 6)
        open_ports[100:106] += new_ports[100:106]
        labels[100:106] = 1

    interval_seconds = 60
    rx_total = np.cumsum(rx_kbps * 1024 * interval_seconds)
    tx_total = np.cumsum(tx_kbps * 1024 * interval_seconds)

    data = pd.DataFrame(
        {
            "device_id": device_id,
            "timestamp": timestamps,
            "cpu_percent": np.round(cpu, 2),
            "ram_percent": np.round(ram, 2),
            "disk_percent": np.round(disk, 2),
            "network_rx_bytes_total": np.round(rx_total).astype("int64"),
            "network_tx_bytes_total": np.round(tx_total).astype("int64"),
            "open_ports_count": open_ports.astype(int),
            "new_ports_count": new_ports.astype(int),
        }
    )

    if inject_anomalies:
        data["known_label"] = labels

    return data


def generate_sample_data(
    baseline_path: Path = BASELINE_DATA_PATH,
    test_path: Path = TEST_DATA_PATH,
) -> None:
    """Write normal-only training data and labeled synthetic test data."""
    rng = np.random.default_rng(42)

    baseline_parts = []
    for number in range(1, 7):
        baseline_parts.append(
            make_device_data(
                rng=rng,
                device_id=f"DEVICE-{number:02d}",
                periods=120,
                start_time="2026-12-01 08:00:00",
                inject_anomalies=False,
            )
        )

    test_parts = []
    for number in range(1, 3):
        test_parts.append(
            make_device_data(
                rng=rng,
                device_id=f"TEST-DEVICE-{number:02d}",
                periods=120,
                start_time="2026-12-10 08:00:00",
                inject_anomalies=True,
            )
        )

    baseline = pd.concat(baseline_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)

    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)
    baseline.to_csv(baseline_path, index=False)
    test.to_csv(test_path, index=False)

    print(f"Dataset baseline normal dibuat: {baseline_path} ({len(baseline)} baris)")
    print(f"Dataset pengujian dibuat: {test_path} ({len(test)} baris)")
    print("Catatan: semua data ini simulasi, bukan data perangkat/OPD sungguhan.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic NetGuard telemetry CSV files.")
    parser.add_argument("--baseline", type=Path, default=BASELINE_DATA_PATH)
    parser.add_argument("--test", type=Path, default=TEST_DATA_PATH)
    args = parser.parse_args()
    generate_sample_data(args.baseline, args.test)


if __name__ == "__main__":
    main()


import unittest

import pandas as pd

from ai_engine.preprocess import preprocess_telemetry


class PreprocessTests(unittest.TestCase):

    def test_derives_network_rates_and_keeps_features(self):
        raw = pd.DataFrame(
            {
                "device_id": ["PC-01", "PC-01"],
                "timestamp": [
                    "2026-12-01 08:00:00",
                    "2026-12-01 08:01:00"
                ],
                "cpu_percent": [20, 30],
                "ram_percent": [40, 50],
                "disk_percent": [60, 60],
                "network_rx_bytes_total": [
                    0,
                    1024 * 60 * 10
                ],
                "network_tx_bytes_total": [
                    0,
                    1024 * 60 * 5
                ],
                "new_ports_count": [0, 1],
            }
        )

        processed = preprocess_telemetry(raw)

        # Baris pertama tidak memiliki data sebelumnya.
        self.assertEqual(len(processed), 1)

        # Periksa hasil perhitungan trafik dalam kbps.
        self.assertAlmostEqual(
            processed.loc[0, "rx_kbps"],
            81.92,
            places=5
        )

        self.assertAlmostEqual(
            processed.loc[0, "tx_kbps"],
            40.96,
            places=5
        )

        self.assertIn("new_ports_count", processed.columns)
        self.assertEqual(processed.loc[0, "new_ports_count"], 1)

    def test_missing_required_column_raises_error(self):
        raw = pd.DataFrame({
            "device_id": ["PC-01"]
        })

        with self.assertRaises(ValueError):
            preprocess_telemetry(raw)


if __name__ == "__main__":
    unittest.main()


import unittest

import pandas as pd

from ai_engine.predictor import (
    find_metric_reasons,
    build_anomaly_reason,
    build_review_reason,
    build_recommendation,
)


class PredictorTests(unittest.TestCase):

    def test_detects_metric_above_baseline(self):
        row = pd.Series({
            "cpu_percent": 95,
            "ram_percent": 50,
            "disk_percent": 40,
            "rx_kbps": 500,
            "tx_kbps": 300,
        })

        upper_bounds = {
            "cpu_percent": 80,
            "ram_percent": 90,
            "disk_percent": 85,
            "rx_kbps": 1000,
            "tx_kbps": 1000,
        }

        reasons = find_metric_reasons(
            row,
            upper_bounds
        )

        self.assertEqual(reasons, ["CPU"])

    def test_normal_metrics_have_no_reasons(self):
        row = pd.Series({
            "cpu_percent": 40,
            "ram_percent": 50,
            "disk_percent": 40,
            "rx_kbps": 300,
            "tx_kbps": 200,
        })

        upper_bounds = {
            "cpu_percent": 80,
            "ram_percent": 90,
            "disk_percent": 85,
            "rx_kbps": 1000,
            "tx_kbps": 1000,
        }

        reasons = find_metric_reasons(
            row,
            upper_bounds
        )

        self.assertEqual(reasons, [])

    def test_builds_anomaly_reason(self):
        row = pd.Series({
            "model_is_anomaly": True,
            "rule_is_anomaly": True,
            "rule_reasons": "CPU, RAM",
        })

        reason = build_anomaly_reason(row)

        self.assertIn("Isolation Forest", reason)
        self.assertIn("CPU, RAM", reason)

    def test_builds_port_review_reason(self):
        row = pd.Series({
            "port_review_required": True,
            "new_ports_count": 5,
        })

        reason = build_review_reason(row)

        self.assertIn("5 port baru", reason)
        self.assertIn("whitelist", reason)

    def test_normal_recommendation(self):
        row = pd.Series({
            "is_anomaly": False,
            "model_is_anomaly": False,
            "rule_is_anomaly": False,
            "rule_reasons": "",
            "port_review_required": False,
            "new_ports_count": 0,
        })

        recommendation = build_recommendation(row)

        self.assertIn(
            "pemantauan secara berkala",
            recommendation
        )

    def test_port_review_recommendation(self):
        row = pd.Series({
            "is_anomaly": False,
            "model_is_anomaly": False,
            "rule_is_anomaly": False,
            "rule_reasons": "",
            "port_review_required": True,
            "new_ports_count": 5,
        })

        recommendation = build_recommendation(row)

        self.assertIn("whitelist", recommendation)
        self.assertIn("vulnerability scanner", recommendation)

    def test_combined_anomaly_and_port_review(self):
        row = pd.Series({
            "is_anomaly": True,
            "model_is_anomaly": True,
            "rule_is_anomaly": False,
            "rule_reasons": "",
            "port_review_required": True,
            "new_ports_count": 6,
        })

        recommendation = build_recommendation(row)

        self.assertIn("log perangkat", recommendation)
        self.assertIn("whitelist", recommendation)


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

from kafka_stream import (
    _telemetry_message,
    _validate_telemetry,
    forecast_next_hour,
    kafka_client_config,
)


class ForecastNextHourTests(unittest.TestCase):
    def setUp(self):
        self.observed_at = datetime(2024, 1, 8, 10)

    def test_prefers_same_hour_previous_week(self):
        weekly_timestamp = self.observed_at + timedelta(hours=1) - timedelta(hours=168)
        history = {weekly_timestamp: 125.0, self.observed_at: 300.0}

        self.assertEqual(
            forecast_next_hour(history, self.observed_at),
            (125.0, "weekly_seasonal_naive"),
        )

    def test_uses_same_hour_previous_day_when_week_is_unavailable(self):
        daily_timestamp = self.observed_at + timedelta(hours=1) - timedelta(hours=24)

        self.assertEqual(
            forecast_next_hour({daily_timestamp: 80.0, self.observed_at: 300.0}, self.observed_at),
            (80.0, "daily_seasonal_naive"),
        )

    def test_falls_back_to_latest_observation(self):
        self.assertEqual(
            forecast_next_hour({self.observed_at: 300.0}, self.observed_at),
            (300.0, "last_observation"),
        )


class TelemetrySchemaTests(unittest.TestCase):
    def test_round_trips_supported_telemetry(self):
        timestamp = datetime(2024, 1, 1, 0)
        event = _telemetry_message("M1", timestamp, 42.5)

        self.assertEqual(_validate_telemetry(event), ("M1", timestamp, 42.5))

    def test_rejects_negative_demand(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            _telemetry_message("M1", datetime(2024, 1, 1), -0.1)

    def test_rejects_unknown_schema_version(self):
        event = _telemetry_message("M1", datetime(2024, 1, 1), 42.5)
        event["schema_version"] = 2

        with self.assertRaisesRegex(ValueError, "Unsupported telemetry schema version"):
            _validate_telemetry(event)


class KafkaClientConfigTests(unittest.TestCase):
    def test_builds_tls_sasl_settings_from_environment(self):
        variables = {
            "KAFKA_SECURITY_PROTOCOL": "SASL_SSL",
            "KAFKA_SASL_MECHANISM": "SCRAM-SHA-512",
            "KAFKA_SASL_USERNAME": "test-user",
            "KAFKA_SASL_PASSWORD": "test-password",
        }
        with patch.dict("os.environ", variables, clear=True):
            config = kafka_client_config("broker-a:9092, broker-b:9092")

        self.assertEqual(config["bootstrap_servers"], ["broker-a:9092", "broker-b:9092"])
        self.assertEqual(config["security_protocol"], "SASL_SSL")
        self.assertEqual(config["sasl_mechanism"], "SCRAM-SHA-512")
        self.assertEqual(config["sasl_plain_username"], "test-user")
        self.assertEqual(config["sasl_plain_password"], "test-password")

    def test_rejects_sasl_without_credentials(self):
        with patch.dict("os.environ", {"KAFKA_SECURITY_PROTOCOL": "SASL_SSL"}, clear=True):
            with self.assertRaisesRegex(ValueError, "KAFKA_SASL_USERNAME"):
                kafka_client_config("broker:9092")


class StreamingDependencyTests(unittest.TestCase):
    def test_streaming_module_does_not_import_training_only_sklearn(self):
        self.assertNotIn("sklearn", sys.modules)


if __name__ == "__main__":
    unittest.main()

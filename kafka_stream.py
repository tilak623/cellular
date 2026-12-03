"""Kafka producer and consumer for cellular demand telemetry and forecasts."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

from data_loader import DEFAULT_DATA_PATH, PROJECT_ROOT, TARGET_COL, TIMESTAMP_COL

TELEMETRY_TOPIC = os.getenv("KAFKA_TELEMETRY_TOPIC", "cellular.telemetry")
FORECAST_TOPIC = os.getenv("KAFKA_FORECAST_TOPIC", "cellular.forecasts")
DEFAULT_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
DEFAULT_FORECAST_PATH = PROJECT_ROOT / "results" / "kafka_forecasts.csv"
logger = logging.getLogger("kafka_stream")

History = Dict[datetime, float]


def forecast_next_hour(history: Mapping[datetime, float], observed_at: datetime) -> Tuple[float, str]:
    """Forecast the next hour using a weekly, daily, then last-value baseline."""
    next_hour = observed_at + timedelta(hours=1)
    weekly_reference = next_hour - timedelta(hours=168)
    daily_reference = next_hour - timedelta(hours=24)

    if weekly_reference in history:
        return history[weekly_reference], "weekly_seasonal_naive"
    if daily_reference in history:
        return history[daily_reference], "daily_seasonal_naive"
    return history[observed_at], "last_observation"


def _telemetry_message(cell_id: str, timestamp: datetime, demand_mb: float) -> dict:
    if not cell_id:
        raise ValueError("cell_id must not be empty.")
    if not math.isfinite(demand_mb) or demand_mb < 0:
        raise ValueError("demand_mb must be a finite, non-negative number.")
    timestamp_text = timestamp.isoformat()
    return {
        "schema_version": 1,
        "event_id": f"{cell_id}:{timestamp_text}",
        "timestamp": timestamp_text,
        "cell_id": cell_id,
        "demand_mb": demand_mb,
    }


def _validate_telemetry(payload: object) -> Tuple[str, datetime, float]:
    if not isinstance(payload, dict):
        raise ValueError("Telemetry payload must be a JSON object.")
    required = {"schema_version", "timestamp", "cell_id", "demand_mb"}
    if not required.issubset(payload):
        raise ValueError(f"Telemetry payload is missing fields: {sorted(required - payload.keys())}")
    if payload["schema_version"] != 1:
        raise ValueError(f"Unsupported telemetry schema version: {payload['schema_version']}")
    cell_id = payload["cell_id"]
    if not isinstance(cell_id, str) or not cell_id:
        raise ValueError("Telemetry cell_id must be a non-empty string.")
    try:
        timestamp = datetime.fromisoformat(payload["timestamp"])
        demand_mb = float(payload["demand_mb"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Telemetry timestamp or demand_mb is invalid.") from exc
    if not math.isfinite(demand_mb) or demand_mb < 0:
        raise ValueError("Telemetry demand_mb must be finite and non-negative.")
    return cell_id, timestamp, demand_mb


def produce_csv(
    bootstrap_servers: str,
    topic: str,
    data_path: Path,
    target: str,
    interval_seconds: float,
    limit: Optional[int] = None,
) -> int:
    """Publish hourly rows from the dataset as Kafka telemetry events."""
    if interval_seconds < 0:
        raise ValueError("interval_seconds must be non-negative.")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be greater than zero.")

    from kafka import KafkaProducer

    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers.split(","),
        key_serializer=lambda key: key.encode("utf-8"),
        value_serializer=lambda value: json.dumps(value, allow_nan=False).encode("utf-8"),
        acks="all",
        retries=5,
    )
    count = 0
    try:
        with data_path.open("r", newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames is None or TIMESTAMP_COL not in reader.fieldnames or target not in reader.fieldnames:
                raise ValueError(f"{data_path} must contain '{TIMESTAMP_COL}' and '{target}' columns.")

            for row in reader:
                timestamp = datetime.fromisoformat(row[TIMESTAMP_COL])
                demand_mb = float(row[target])
                event = _telemetry_message(target, timestamp, demand_mb)
                producer.send(topic, key=target, value=event).get(timeout=30)
                count += 1
                logger.info("Published %s demand %.3f MB at %s", target, demand_mb, timestamp.isoformat())
                if limit is not None and count >= limit:
                    break
                if interval_seconds:
                    time.sleep(interval_seconds)
    finally:
        producer.flush(timeout=30)
        producer.close(timeout=30)
    logger.info("Published %d telemetry events to %s.", count, topic)
    return count


def _append_forecast(path: Path, forecast: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "cell_id",
        "observed_timestamp",
        "observed_demand_mb",
        "forecast_timestamp",
        "forecast_demand_mb",
        "forecast_method",
    ]
    write_header = not path.is_file() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow({field: forecast[field] for field in fields})


def consume_telemetry(
    bootstrap_servers: str,
    telemetry_topic: str,
    forecast_topic: str,
    group_id: str,
    output_path: Path,
) -> None:
    """Consume telemetry, publish one-step forecasts, and save a dashboard snapshot."""
    from kafka import KafkaConsumer, KafkaProducer

    consumer = KafkaConsumer(
        telemetry_topic,
        bootstrap_servers=bootstrap_servers.split(","),
        group_id=group_id,
        enable_auto_commit=False,
        auto_offset_reset="earliest",
        value_deserializer=lambda raw: json.loads(raw.decode("utf-8")),
    )
    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers.split(","),
        key_serializer=lambda key: key.encode("utf-8"),
        value_serializer=lambda value: json.dumps(value, allow_nan=False).encode("utf-8"),
        acks="all",
        retries=5,
    )
    histories: Dict[str, History] = defaultdict(dict)
    try:
        for message in consumer:
            cell_id, observed_at, demand_mb = _validate_telemetry(message.value)
            history = histories[cell_id]
            history[observed_at] = demand_mb
            forecast_mb, method = forecast_next_hour(history, observed_at)
            forecast = {
                "schema_version": 1,
                "cell_id": cell_id,
                "observed_timestamp": observed_at.isoformat(),
                "observed_demand_mb": demand_mb,
                "forecast_timestamp": (observed_at + timedelta(hours=1)).isoformat(),
                "forecast_demand_mb": forecast_mb,
                "forecast_method": method,
            }
            producer.send(forecast_topic, key=cell_id, value=forecast).get(timeout=30)
            _append_forecast(output_path, forecast)
            consumer.commit()

            cutoff = observed_at - timedelta(hours=168)
            for old_timestamp in tuple(history):
                if old_timestamp < cutoff:
                    del history[old_timestamp]
            logger.info(
                "Forecast %s demand %.3f MB at %s using %s",
                cell_id, forecast_mb, forecast["forecast_timestamp"], method,
            )
    finally:
        producer.flush(timeout=30)
        producer.close(timeout=30)
        consumer.close()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream cellular demand through Apache Kafka.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    produce = subparsers.add_parser("produce", help="Publish hourly CSV records to Kafka.")
    produce.add_argument("--bootstrap-servers", default=DEFAULT_BOOTSTRAP_SERVERS)
    produce.add_argument("--topic", default=TELEMETRY_TOPIC)
    produce.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    produce.add_argument("--target", default=TARGET_COL)
    produce.add_argument("--interval-seconds", type=float, default=1.0)
    produce.add_argument("--limit", type=int, default=None)

    consume = subparsers.add_parser("consume", help="Consume telemetry and publish forecasts.")
    consume.add_argument("--bootstrap-servers", default=DEFAULT_BOOTSTRAP_SERVERS)
    consume.add_argument("--telemetry-topic", default=TELEMETRY_TOPIC)
    consume.add_argument("--forecast-topic", default=FORECAST_TOPIC)
    consume.add_argument("--group-id", default="cellular-forecast-consumer")
    consume.add_argument("--output-path", type=Path, default=DEFAULT_FORECAST_PATH)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args(argv)
    if args.command == "produce":
        produce_csv(
            args.bootstrap_servers, args.topic, args.data_path, args.target,
            args.interval_seconds, args.limit,
        )
    else:
        consume_telemetry(
            args.bootstrap_servers, args.telemetry_topic, args.forecast_topic,
            args.group_id, args.output_path,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

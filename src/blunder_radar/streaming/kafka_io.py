"""Kafka transport for the live pipeline (kafka-python-ng), plus an in-memory fallback."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator
from typing import Any

from blunder_radar.streaming.worker import ScoringWorker

logger = logging.getLogger("blunder_radar.kafka")


def publish_events(
    events: Iterable[dict[str, Any]],
    bootstrap_servers: str = "localhost:9092",
    topic: str = "chess_game_moves",
) -> int:
    """Publish events to Kafka. Returns the number sent."""
    from kafka import KafkaProducer

    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8"),
        retries=5,
    )
    sent = 0
    try:
        for event in events:
            producer.send(topic, key=str(event.get("game_id", "")), value=event)
            sent += 1
        producer.flush()
    finally:
        producer.close()
    return sent


def consume_and_score(
    worker: ScoringWorker,
    bootstrap_servers: str = "localhost:9092",
    input_topic: str = "chess_game_moves",
    output_topic: str = "blunder_risk_scores",
    group_id: str = "blunder-radar-scorer",
    max_messages: int | None = None,
    idle_timeout_ms: int | None = None,
) -> int:
    """Read events, score them, store them and publish results. Returns the number scored."""
    from kafka import KafkaConsumer, KafkaProducer

    consumer = KafkaConsumer(
        input_topic,
        bootstrap_servers=bootstrap_servers,
        group_id=group_id,
        auto_offset_reset="earliest",
        enable_auto_commit=True,
        value_deserializer=lambda b: json.loads(b.decode("utf-8")),
        consumer_timeout_ms=idle_timeout_ms if idle_timeout_ms else float("inf"),
    )
    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )
    scored = 0
    try:
        for message in consumer:
            result = worker.handle(message.value)
            if result is None:
                logger.warning("Skipped malformed event at offset %s", message.offset)
                continue
            producer.send(output_topic, value=result)
            scored += 1
            if max_messages is not None and scored >= max_messages:
                break
        producer.flush()
    finally:
        consumer.close()
        producer.close()
    return scored


def run_in_memory(events: Iterable[dict[str, Any]], worker: ScoringWorker) -> Iterator[dict[str, Any]]:
    """Same logic without Kafka: handy for demos, tests and machines without Docker."""
    for event in events:
        result = worker.handle(event)
        if result is not None:
            yield result

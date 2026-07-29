"""Compatible ZMQ wire protocol for Octo observations and actions."""

from __future__ import annotations

from dataclasses import asdict
import json
from typing import Any, Sequence

from .action_model import ActionEnvelope, ObservationMetadata

OBSERVATION_PART_COUNT = 3


def encode_observation(
    metadata: ObservationMetadata,
    primary_jpeg: bytes,
    wrist_jpeg: bytes,
) -> list[bytes]:
    if not primary_jpeg or not wrist_jpeg:
        raise ValueError("Observation JPEG payloads must not be empty")
    return [
        json.dumps(asdict(metadata), separators=(",", ":")).encode("utf-8"),
        primary_jpeg,
        wrist_jpeg,
    ]


def decode_observation(
    parts: Sequence[bytes],
) -> tuple[ObservationMetadata, bytes, bytes]:
    if len(parts) != OBSERVATION_PART_COUNT:
        raise ValueError(
            f"Expected {OBSERVATION_PART_COUNT} multipart items, got {len(parts)}")
    try:
        payload = json.loads(parts[0].decode("utf-8"))
        metadata = ObservationMetadata(
            observation_id=int(payload["observation_id"]),
            capture_monotonic=float(payload["capture_monotonic"]),
            protocol_version=int(payload.get("protocol_version", 1)),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid observation metadata: {error}") from error
    if not parts[1] or not parts[2]:
        raise ValueError("Observation contains an empty image")
    return metadata, parts[1], parts[2]


def encode_action_result(payload: dict[str, Any]) -> str:
    return json.dumps(payload, separators=(",", ":"))


def decode_action_result(payload: str) -> ActionEnvelope:
    try:
        decoded = json.loads(payload)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid action JSON: {error}") from error
    if not isinstance(decoded, dict):
        raise ValueError("Action payload must be a JSON object")
    return ActionEnvelope.from_payload(decoded)


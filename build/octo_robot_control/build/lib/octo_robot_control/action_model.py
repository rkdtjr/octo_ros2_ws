"""Typed Octo action and inference-result models."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, ClassVar, Sequence


@dataclass(frozen=True)
class OctoAction:
    """
    Seven-dimensional Octo action.

    Translation is in metres, rotation is an XYZ Euler delta in radians, and
    gripper uses the model's scalar open/close convention.
    """

    DIMENSION: ClassVar[int] = 7
    dx: float
    dy: float
    dz: float
    droll: float
    dpitch: float
    dyaw: float
    gripper: float

    @classmethod
    def from_sequence(cls, values: Sequence[float]) -> "OctoAction":
        if len(values) != cls.DIMENSION:
            raise ValueError(
                f"Octo action must contain exactly 7 values, got {len(values)}")
        converted = tuple(float(value) for value in values)
        if not all(math.isfinite(value) for value in converted):
            raise ValueError("Octo action contains NaN or infinity")
        return cls(*converted)

    def as_list(self) -> list[float]:
        return [
            self.dx, self.dy, self.dz, self.droll,
            self.dpitch, self.dyaw, self.gripper,
        ]

    def arm_values(self) -> list[float]:
        return self.as_list()[:6]


@dataclass(frozen=True)
class ActionEnvelope:
    """Validated inference response carrying observation freshness metadata."""

    observation_id: int
    capture_monotonic: float
    action_age_sec: float
    inference_ms: float
    action: OctoAction
    statistics_key: str

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "ActionEnvelope":
        values = payload.get("first_action")
        if values is None:
            actions = payload.get("actions")
            if not isinstance(actions, list) or not actions:
                raise ValueError("Inference payload has no action")
            values = actions[0] if isinstance(actions[0], list) else actions[:7]
        return cls(
            observation_id=int(payload.get("observation_id", -1)),
            capture_monotonic=float(payload.get("capture_monotonic", 0.0)),
            action_age_sec=float(payload.get("action_age_sec", 0.0)),
            inference_ms=float(payload.get("inference_ms", 0.0)),
            action=OctoAction.from_sequence(values[:7]),
            statistics_key=str(payload.get("statistics_key", "unknown")),
        )

    def is_stale(self, maximum_age_sec: float) -> bool:
        """Match the existing bridge's inference-computed action-age check."""
        return self.action_age_sec > maximum_age_sec


@dataclass(frozen=True)
class ObservationMetadata:
    """Metadata prepended to each ZMQ observation multipart message."""

    observation_id: int
    capture_monotonic: float
    protocol_version: int = 1

    @classmethod
    def capture(cls, observation_id: int) -> "ObservationMetadata":
        return cls(observation_id=observation_id, capture_monotonic=time.monotonic())

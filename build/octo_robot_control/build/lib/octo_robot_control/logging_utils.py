"""Non-blocking JSONL logger for real-robot Octo action execution."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from queue import Empty, Full, Queue
import threading
from typing import Any, Mapping

import numpy as np


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


class ActionLogger:
    """Write structured events on a background thread."""

    def __init__(
        self,
        enabled: bool,
        directory: str,
        queue_size: int = 10000,
    ) -> None:
        self.enabled = enabled
        self.dropped_events = 0
        self.path: Path | None = None
        self._queue: Queue[dict[str, Any] | None] = Queue(
            maxsize=max(100, queue_size))
        self._thread: threading.Thread | None = None
        if not enabled:
            return
        root = Path(directory).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = root / f"octo_robot_actions_{stamp}.jsonl"
        self._thread = threading.Thread(
            target=self._writer, name="octo-action-logger", daemon=True)
        self._thread.start()

    def log(self, event: str, fields: Mapping[str, Any] | None = None) -> None:
        """Queue one event without blocking a ROS callback."""
        if not self.enabled:
            return
        record: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "event": event,
        }
        if fields:
            record.update(fields)
        try:
            self._queue.put_nowait(record)
        except Full:
            self.dropped_events += 1

    def close(self) -> None:
        """Flush queued events and stop the writer."""
        if self._thread is None:
            return
        self._queue.put(None)
        self._thread.join(timeout=5.0)
        self._thread = None

    def _writer(self) -> None:
        assert self.path is not None
        with self.path.open("a", encoding="utf-8") as output:
            while True:
                try:
                    record = self._queue.get(timeout=0.5)
                except Empty:
                    continue
                if record is None:
                    output.flush()
                    return
                output.write(
                    json.dumps(
                        record, default=_json_default, separators=(",", ":"))
                    + "\n"
                )
                output.flush()

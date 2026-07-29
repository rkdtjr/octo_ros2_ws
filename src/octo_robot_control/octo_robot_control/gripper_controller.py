"""RG2 control through the UR driver's SetIO service."""

from __future__ import annotations

import time
from typing import Callable, Optional

from rclpy.node import Node
from ur_msgs.srv import SetIO


class DigitalOutputGripper:
    """Map Octo gripper state changes to one standard digital output."""

    def __init__(
        self,
        node: Node,
        *,
        enabled: bool,
        threshold: float,
        inverted: bool,
        service_name: str,
        pin: int,
        open_state: float,
        close_state: float,
        minimum_interval_sec: float,
        service_timeout_sec: float,
        status_callback: Callable[[str, dict], None],
    ) -> None:
        self._node = node
        self.enabled = enabled
        self.threshold = threshold
        self.inverted = inverted
        self.pin = pin
        self.open_state = open_state
        self.close_state = close_state
        self.minimum_interval_sec = minimum_interval_sec
        self.service_timeout_sec = service_timeout_sec
        self._status = status_callback
        self._client = node.create_client(SetIO, service_name)
        self._commanded_open: Optional[bool] = None
        self._pending_open: Optional[bool] = None
        self._pending_future = None
        self._pending_started = 0.0
        self._last_command_time = -float("inf")
        self._timer = node.create_timer(0.05, self._check_timeout)

    @property
    def client(self):
        return self._client

    def process(self, value: float, action_id: int) -> None:
        if not self.enabled:
            return
        requested_open = value >= self.threshold
        if self.inverted:
            requested_open = not requested_open
        if requested_open == self._commanded_open or requested_open == self._pending_open:
            return
        now = time.monotonic()
        if now - self._last_command_time < self.minimum_interval_sec:
            self._status("gripper_rate_limited", {
                "action_id": action_id, "requested_open": requested_open})
            return
        if self._pending_future is not None:
            self._status("gripper_busy", {
                "action_id": action_id, "requested_open": requested_open})
            return
        if not self._client.service_is_ready():
            self._node.get_logger().warning("SetIO service is not ready; arm continues")
            self._status("gripper_service_unavailable", {
                "action_id": action_id, "requested_open": requested_open})
            return
        request = SetIO.Request()
        request.fun = SetIO.Request.FUN_SET_DIGITAL_OUT
        request.pin = int(self.pin)
        request.state = float(
            self.open_state if requested_open else self.close_state)
        self._pending_open = requested_open
        self._pending_started = now
        self._last_command_time = now
        future = self._client.call_async(request)
        self._pending_future = future
        future.add_done_callback(
            lambda done: self._done(
                done, action_id, request.state, requested_open))
        self._status("gripper_command_sent", {
            "action_id": action_id,
            "requested_open": requested_open,
            "pin": self.pin,
            "output_state": request.state,
        })

    def _done(
        self,
        future,
        action_id: int,
        output_state: float,
        requested_open: bool,
    ) -> None:
        if future is not self._pending_future:
            self._status("gripper_late_result_ignored", {
                "action_id": action_id, "open": requested_open})
            return
        try:
            response = future.result()
            success = bool(response.success)
        except Exception as error:
            self._status("gripper_service_failed", {
                "action_id": action_id, "error": str(error)})
            success = False
        if success:
            self._commanded_open = requested_open
            self._status("gripper_command_succeeded", {
                "action_id": action_id,
                "open": requested_open,
                "output_state": output_state,
            })
        elif requested_open is not None:
            self._status("gripper_service_rejected", {
                "action_id": action_id, "open": requested_open})
        self._pending_future = None
        self._pending_open = None

    def _check_timeout(self) -> None:
        if self._pending_future is None:
            return
        if time.monotonic() - self._pending_started <= self.service_timeout_sec:
            return
        self._status("gripper_service_timeout", {
            "open": self._pending_open,
            "timeout_sec": self.service_timeout_sec,
        })
        self._pending_future.cancel()
        self._pending_future = None
        self._pending_open = None

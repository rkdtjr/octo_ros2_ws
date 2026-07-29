"""Bridge role-based ROS camera topics to the Octo ZMQ inference process."""

from __future__ import annotations

from collections import deque
import json
import time
from typing import Optional

from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, String
import zmq

from .action_model import ObservationMetadata
from .image_utils import encode_model_image
from .zmq_protocol import decode_action_result, encode_observation


class ObservationBridgeNode(Node):
    """Send fresh observations and publish only fresh inference actions."""

    def __init__(self) -> None:
        super().__init__("octo_observation_bridge")
        self._declare_parameters()
        self._load_parameters()
        self._validate_parameters()
        self._bridge = CvBridge()
        self._last_wrist_image: Optional[np.ndarray] = None
        self._last_send_time = 0.0
        self._observation_id = 0
        self._primary_history = deque(maxlen=self.history_length)
        self._wrist_history = deque(maxlen=self.history_length)

        self._zmq_context = zmq.Context()
        self._observation_socket = self._zmq_context.socket(zmq.PUSH)
        self._observation_socket.setsockopt(zmq.SNDHWM, self.zmq_observation_hwm)
        self._observation_socket.setsockopt(zmq.LINGER, 0)
        self._observation_socket.bind(self.zmq_observation_endpoint)
        self._action_socket = self._zmq_context.socket(zmq.PULL)
        self._action_socket.setsockopt(zmq.RCVHWM, self.zmq_action_hwm)
        self._action_socket.setsockopt(zmq.LINGER, 0)
        self._action_socket.bind(self.zmq_action_endpoint)

        self._action_publisher = self.create_publisher(
            Float32MultiArray, self.raw_action_topic, 10)
        self._status_publisher = self.create_publisher(
            String, self.status_topic, 10)
        self._primary_debug_publisher = self.create_publisher(
            Image, self.primary_debug_topic, qos_profile_sensor_data)
        self._wrist_debug_publisher = self.create_publisher(
            Image, self.wrist_debug_topic, qos_profile_sensor_data)
        self.create_subscription(
            Image, self.primary_topic, self._primary_callback,
            qos_profile_sensor_data)
        self.create_subscription(
            Image, self.wrist_topic, self._wrist_callback,
            qos_profile_sensor_data)
        self.create_timer(self.action_receive_period_sec, self._receive_action)
        self.get_logger().info(
            f"Observation bridge: {self.primary_topic} + {self.wrist_topic} "
            f"-> {self.zmq_observation_endpoint}; actions -> {self.raw_action_topic}")

    def _declare_parameters(self) -> None:
        defaults = {
            "primary_topic": "/octo/camera/primary/image_raw",
            "wrist_topic": "/octo/camera/wrist/image_raw",
            "primary_debug_topic": "/octo/debug/primary/image",
            "wrist_debug_topic": "/octo/debug/wrist/image",
            "raw_action_topic": "/octo/action/raw",
            "status_topic": "/octo/action/status",
            "zmq_observation_endpoint": "tcp://127.0.0.1:5555",
            "zmq_action_endpoint": "tcp://127.0.0.1:5556",
            "zmq_observation_hwm": 3,
            "zmq_action_hwm": 1,
            "jpeg_quality": 90,
            "observation_publish_period_sec": 0.05,
            "action_receive_period_sec": 0.005,
            "action_timeout_sec": 5.0,
            "primary_zoom": 1.5,
            "wrist_zoom": 1.0,
            "primary_width": 256,
            "primary_height": 256,
            "wrist_width": 128,
            "wrist_height": 128,
            "history_length": 2,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _load_parameters(self) -> None:
        for name in (
            "primary_topic", "wrist_topic", "primary_debug_topic",
            "wrist_debug_topic", "raw_action_topic", "status_topic",
            "zmq_observation_endpoint", "zmq_action_endpoint",
            "zmq_observation_hwm", "zmq_action_hwm", "jpeg_quality",
            "observation_publish_period_sec", "action_receive_period_sec",
            "action_timeout_sec", "primary_zoom", "wrist_zoom",
            "primary_width", "primary_height", "wrist_width",
            "wrist_height", "history_length",
        ):
            setattr(self, name, self.get_parameter(name).value)

    def _validate_parameters(self) -> None:
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be in [1, 100]")
        if self.observation_publish_period_sec <= 0.0:
            raise ValueError("observation_publish_period_sec must be positive")
        if self.action_timeout_sec <= 0.0:
            raise ValueError("action_timeout_sec must be positive")
        if self.history_length != 2:
            raise ValueError("Current Octo observation requires history_length=2")

    def _wrist_callback(self, message: Image) -> None:
        try:
            image = self._bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
            self._last_wrist_image = np.ascontiguousarray(image)
        except Exception as error:
            self.get_logger().error(f"Wrist image conversion failed: {error}")

    def _primary_callback(self, message: Image) -> None:
        if self._last_wrist_image is None:
            return
        now = time.monotonic()
        if now - self._last_send_time < self.observation_publish_period_sec:
            return
        self._last_send_time = now
        try:
            primary_image = self._bridge.imgmsg_to_cv2(
                message, desired_encoding="bgr8")
            primary_jpeg, primary_rgb = encode_model_image(
                primary_image,
                (self.primary_width, self.primary_height),
                self.primary_zoom,
                self.jpeg_quality,
            )
            wrist_jpeg, wrist_rgb = encode_model_image(
                self._last_wrist_image,
                (self.wrist_width, self.wrist_height),
                self.wrist_zoom,
                self.jpeg_quality,
            )
            self._observation_id += 1
            metadata = ObservationMetadata.capture(self._observation_id)
            self._observation_socket.send_multipart(
                encode_observation(metadata, primary_jpeg, wrist_jpeg),
                flags=zmq.NOBLOCK,
            )
        except zmq.Again:
            self._publish_status("observation_dropped_queue_full", {
                "observation_id": self._observation_id})
            return
        except Exception as error:
            self.get_logger().error(f"Observation processing failed: {error}")
            self._publish_status("observation_failed", {"error": str(error)})
            return
        self._primary_history.append(primary_rgb.copy())
        self._wrist_history.append(wrist_rgb.copy())
        self._publish_debug(self._primary_debug_publisher, primary_rgb, "octo_primary")
        self._publish_debug(self._wrist_debug_publisher, wrist_rgb, "octo_wrist")
        self._publish_status("observation_sent", {
            "observation_id": metadata.observation_id,
            "capture_monotonic": metadata.capture_monotonic,
        })

    def _receive_action(self) -> None:
        try:
            payload = self._action_socket.recv_string(flags=zmq.NOBLOCK)
        except zmq.Again:
            return
        try:
            envelope = decode_action_result(payload)
        except ValueError as error:
            self.get_logger().error(str(error))
            self._publish_status("action_decode_failed", {"error": str(error)})
            return
        if envelope.is_stale(self.action_timeout_sec):
            self.get_logger().warning(
                f"Dropping stale action id={envelope.observation_id}, "
                f"age={envelope.action_age_sec:.3f}s")
            self._publish_status("action_dropped_stale", {
                "observation_id": envelope.observation_id,
                "action_age_sec": envelope.action_age_sec,
            })
            return
        message = Float32MultiArray()
        message.data = envelope.action.as_list()
        self._action_publisher.publish(message)
        self._publish_status("action_published", {
            "observation_id": envelope.observation_id,
            "action_age_sec": envelope.action_age_sec,
            "inference_ms": envelope.inference_ms,
            "statistics_key": envelope.statistics_key,
            "raw_action": envelope.action.as_list(),
        })

    def _publish_debug(self, publisher, image_rgb: np.ndarray, frame_id: str) -> None:
        message = self._bridge.cv2_to_imgmsg(image_rgb, encoding="rgb8")
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = frame_id
        publisher.publish(message)

    def _publish_status(self, event: str, fields: dict) -> None:
        message = String()
        message.data = json.dumps(
            {"event": event, "ros_time_ns": self.get_clock().now().nanoseconds, **fields},
            separators=(",", ":"),
        )
        self._status_publisher.publish(message)

    def destroy_node(self):
        self._observation_socket.close(linger=0)
        self._action_socket.close(linger=0)
        self._zmq_context.term()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ObservationBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

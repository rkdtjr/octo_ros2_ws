#!/usr/bin/env python3

import json
import time

import cv2
import rclpy
import zmq

from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray


class OctoRosBridge(Node):
    def __init__(self):
        super().__init__("octo_ros_bridge")

        self.bridge = CvBridge()

        self.last_azure_image = None
        self.last_send_time = 0.0
        self.send_period = 0.05

        # 가장 최근에 Octo로 보낸 입력의 시작 시각
        self.last_cycle_start = None

        context = zmq.Context.instance()

        self.image_socket = context.socket(zmq.PUSH)
        self.image_socket.setsockopt(zmq.SNDHWM, 1)
        self.image_socket.bind("tcp://127.0.0.1:5555")

        self.action_socket = context.socket(zmq.PULL)
        self.action_socket.setsockopt(zmq.RCVHWM, 1)
        self.action_socket.bind("tcp://127.0.0.1:5556")

        self.realsense_subscription = self.create_subscription(
            Image,
            "/camera/camera/color/image_raw",
            self.realsense_callback,
            qos_profile_sensor_data,
        )

        self.azure_subscription = self.create_subscription(
            Image,
            "/azure_camera/image_raw",
            self.azure_callback,
            qos_profile_sensor_data,
        )

        self.publisher = self.create_publisher(
            Float32MultiArray,
            "/octo/actions",
            10,
        )

        self.timer = self.create_timer(
            0.005,
            self.receive_action,
        )

        self.get_logger().info(
            "ROS-Octo dual-camera bridge started"
        )
        self.get_logger().info(
            "Primary: /camera/camera/color/image_raw"
        )
        self.get_logger().info(
            "Wrist: /azure_camera/image_raw"
        )

    def azure_callback(self, msg):
        try:
            self.last_azure_image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="bgr8",
            )

        except Exception as error:
            self.get_logger().error(
                f"Azure image conversion failed: {error}"
            )

    @staticmethod
    def encode_image(image_bgr, size):
        resized = cv2.resize(
            image_bgr,
            size,
            interpolation=cv2.INTER_AREA,
        )

        success, encoded = cv2.imencode(
            ".jpg",
            resized,
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )

        if not success:
            return None

        return encoded.tobytes()

    def realsense_callback(self, msg):
        if self.last_azure_image is None:
            return

        now = time.perf_counter()

        if now - self.last_send_time < self.send_period:
            return

        self.last_send_time = now

        try:
            realsense_bgr = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="bgr8",
            )

            primary_encoded = self.encode_image(
                realsense_bgr,
                (256, 256),
            )

            wrist_encoded = self.encode_image(
                self.last_azure_image,
                (128, 128),
            )

            if (
                primary_encoded is None
                or wrist_encoded is None
            ):
                return

            # 카메라 전처리 및 ZMQ 전송 직전부터
            # 전체 사이클 시간 측정 시작
            self.last_cycle_start = time.perf_counter()

            try:
                self.image_socket.send_multipart(
                    [
                        primary_encoded,
                        wrist_encoded,
                    ],
                    flags=zmq.NOBLOCK,
                )

            except zmq.Again:
                # 전송되지 않았으면 이번 사이클은 무효
                self.last_cycle_start = None

        except Exception as error:
            self.get_logger().error(
                f"Dual image processing failed: {error}"
            )

    def receive_action(self):
        try:
            payload = self.action_socket.recv_string(
                flags=zmq.NOBLOCK
            )

        except zmq.Again:
            return

        try:
            result = json.loads(payload)

            cycle_ms = None

            if self.last_cycle_start is not None:
                cycle_ms = (
                    time.perf_counter()
                    - self.last_cycle_start
                ) * 1000.0

            msg = Float32MultiArray()
            msg.data = [
                float(value)
                for value in result["actions"]
            ]

            self.publisher.publish(msg)

            if cycle_ms is None:
                cycle_text = "N/A"
            else:
                cycle_text = f"{cycle_ms:.1f} ms"

            self.get_logger().info(
                f'Inference: '
                f'{result["inference_ms"]:.1f} ms | '
                f'Cycle: {cycle_text} | '
                f'first action: '
                f'{result["first_action"]}'
            )

            self.last_cycle_start = None

        except Exception as error:
            self.get_logger().error(
                f"Action processing failed: {error}"
            )


def main(args=None):
    rclpy.init(args=args)

    node = OctoRosBridge()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

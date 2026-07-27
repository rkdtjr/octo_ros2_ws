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

        # 카메라별 중앙 확대 배율
        self.primary_zoom = 1.5
        self.wrist_zoom = 1.0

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
            "Primary: /camera/camera/color/image_raw "
            f"| zoom={self.primary_zoom:.1f}"
        )
        self.get_logger().info(
            "Wrist: /azure_camera/image_raw "
            f"| zoom={self.wrist_zoom:.1f}"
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
    def center_crop_with_zoom(image_bgr, zoom):
        """
        원본 종횡비를 유지하면서 중앙 정사각형 영역을 크롭한다.

        zoom=1.0:
            짧은 변을 기준으로 최대 정사각형 크롭

        zoom=1.5:
            zoom=1.0보다 가로/세로 크롭 영역이 1/1.5로 감소하여
            중앙 부분이 1.5배 확대된 효과
        """
        if image_bgr is None or image_bgr.size == 0:
            return None

        if zoom <= 0.0:
            raise ValueError(
                f"zoom must be greater than zero: {zoom}"
            )

        height, width = image_bgr.shape[:2]

        base_crop_size = min(height, width)
        crop_size = int(round(base_crop_size / zoom))

        crop_size = max(
            1,
            min(crop_size, height, width),
        )

        start_x = (width - crop_size) // 2
        start_y = (height - crop_size) // 2

        end_x = start_x + crop_size
        end_y = start_y + crop_size

        return image_bgr[
            start_y:end_y,
            start_x:end_x,
        ]

    @classmethod
    def encode_image(
        cls,
        image_bgr,
        size,
        zoom=1.0,
    ):
        cropped = cls.center_crop_with_zoom(
            image_bgr,
            zoom,
        )

        if cropped is None or cropped.size == 0:
            return None

        resized = cv2.resize(
            cropped,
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

            # 외부 카메라:
            # 중앙 정사각형 크롭 + 1.5배 확대 + 256x256
            primary_encoded = self.encode_image(
                realsense_bgr,
                (256, 256),
                zoom=self.primary_zoom,
            )

            # Wrist 카메라:
            # 중앙 정사각형 크롭 + 확대 없음 + 128x128
            wrist_encoded = self.encode_image(
                self.last_azure_image,
                (128, 128),
                zoom=self.wrist_zoom,
            )

            if (
                primary_encoded is None
                or wrist_encoded is None
            ):
                self.get_logger().warning(
                    "Image encoding failed"
                )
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

    def destroy_node(self):
        self.image_socket.close(linger=0)
        self.action_socket.close(linger=0)

        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    node = OctoRosBridge()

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
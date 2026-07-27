
#!/usr/bin/env python3

from typing import Optional

import cv2
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class OctoInputDebugNode(Node):
    """Publish preprocessed camera images matching Octo model input."""

    def __init__(self) -> None:
        super().__init__("octo_input_debug_node")

        self.declare_parameter(
            "primary_topic",
            "/camera/camera/color/image_raw",
        )
        self.declare_parameter(
            "wrist_topic",
            "/azure_camera/image_raw",
        )
        self.declare_parameter(
            "primary_output_topic",
            "/octo_debug/image_primary",
        )
        self.declare_parameter(
            "wrist_output_topic",
            "/octo_debug/image_wrist",
        )

        self.primary_topic = str(
            self.get_parameter("primary_topic").value
        )
        self.wrist_topic = str(
            self.get_parameter("wrist_topic").value
        )
        self.primary_output_topic = str(
            self.get_parameter("primary_output_topic").value
        )
        self.wrist_output_topic = str(
            self.get_parameter("wrist_output_topic").value
        )

        self.primary_zoom = 1.5
        self.wrist_zoom = 1.0

        self.bridge = CvBridge()

        self.primary_pub = self.create_publisher(
            Image,
            self.primary_output_topic,
            10,
        )
        self.wrist_pub = self.create_publisher(
            Image,
            self.wrist_output_topic,
            10,
        )

        self.primary_sub = self.create_subscription(
            Image,
            self.primary_topic,
            self.primary_callback,
            qos_profile_sensor_data,
        )

        self.wrist_sub = self.create_subscription(
            Image,
            self.wrist_topic,
            self.wrist_callback,
            qos_profile_sensor_data,
        )

        self.primary_count = 0
        self.wrist_count = 0

        self.get_logger().info(
            "Octo input debug node started"
        )
        self.get_logger().info(
            f"Primary: {self.primary_topic} "
            f"-> {self.primary_output_topic} "
            f"(center crop, zoom={self.primary_zoom:.1f}, 256x256)"
        )
        self.get_logger().info(
            f"Wrist: {self.wrist_topic} "
            f"-> {self.wrist_output_topic} "
            f"(center crop, zoom={self.wrist_zoom:.1f}, 128x128)"
        )

    @staticmethod
    def center_crop_with_zoom(
        image_bgr,
        zoom: float,
    ):
        """
        Preserve aspect ratio and crop a centered square region.

        zoom=1.0:
            Use the largest centered square.

        zoom=1.5:
            Use a square whose side is 1 / 1.5 of the base square,
            producing a 1.5x center zoom effect.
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

    def convert_image(
        self,
        msg: Image,
        width: int,
        height: int,
        zoom: float,
    ) -> Optional[Image]:
        try:
            image_bgr = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="bgr8",
            )

        except CvBridgeError as exc:
            self.get_logger().error(
                f"cv_bridge conversion failed: {exc}"
            )
            return None

        try:
            cropped = self.center_crop_with_zoom(
                image_bgr,
                zoom=zoom,
            )

        except ValueError as exc:
            self.get_logger().error(str(exc))
            return None

        if cropped is None or cropped.size == 0:
            self.get_logger().warning(
                "Image crop failed"
            )
            return None

        resized = cv2.resize(
            cropped,
            (width, height),
            interpolation=cv2.INTER_AREA,
        )

        output_msg = self.bridge.cv2_to_imgmsg(
            resized,
            encoding="bgr8",
        )

        output_msg.header = msg.header
        return output_msg

    def primary_callback(
        self,
        msg: Image,
    ) -> None:
        output_msg = self.convert_image(
            msg,
            width=256,
            height=256,
            zoom=self.primary_zoom,
        )

        if output_msg is None:
            return

        self.primary_pub.publish(output_msg)
        self.primary_count += 1

        if self.primary_count % 100 == 0:
            self.get_logger().info(
                f"Published primary frames: {self.primary_count}"
            )

    def wrist_callback(
        self,
        msg: Image,
    ) -> None:
        output_msg = self.convert_image(
            msg,
            width=128,
            height=128,
            zoom=self.wrist_zoom,
        )

        if output_msg is None:
            return

        self.wrist_pub.publish(output_msg)
        self.wrist_count += 1

        if self.wrist_count % 100 == 0:
            self.get_logger().info(
                f"Published wrist frames: {self.wrist_count}"
            )

    def destroy_node(self) -> bool:
        self.get_logger().info(
            "Octo input debug node shutting down"
        )

        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)

    node = OctoInputDebugNode()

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

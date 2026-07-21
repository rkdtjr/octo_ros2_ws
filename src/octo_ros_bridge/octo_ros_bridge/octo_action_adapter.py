#!/usr/bin/env python3

import time
from collections import deque

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


class OctoActionAdapter(Node):
    def __init__(self):
        super().__init__("octo_action_adapter")

        self.declare_parameter("motion_enabled", False)
        self.declare_parameter("command_frame", "tool0")

        self.declare_parameter("linear_scale", 2.5)
        self.declare_parameter("angular_scale", 1.5)

        self.declare_parameter("max_linear_speed", 0.10)
        self.declare_parameter("max_angular_speed", 0.40)

        self.declare_parameter("publish_period", 0.05)

        self.declare_parameter("filter_window", 10)
        self.declare_parameter("linear_deadband", 0.002)
        self.declare_parameter("angular_deadband", 0.01)

        self.motion_enabled = bool(
            self.get_parameter("motion_enabled").value
        )
        self.command_frame = str(
            self.get_parameter("command_frame").value
        )

        self.linear_scale = float(
            self.get_parameter("linear_scale").value
        )
        self.angular_scale = float(
            self.get_parameter("angular_scale").value
        )

        self.max_linear_speed = float(
            self.get_parameter("max_linear_speed").value
        )
        self.max_angular_speed = float(
            self.get_parameter("max_angular_speed").value
        )

        self.publish_period = float(
            self.get_parameter("publish_period").value
        )

        self.filter_window = int(
            self.get_parameter("filter_window").value
        )
        self.linear_deadband = float(
            self.get_parameter("linear_deadband").value
        )
        self.angular_deadband = float(
            self.get_parameter("angular_deadband").value
        )

        self.last_publish_time = 0.0
        self.action_history = deque(maxlen=self.filter_window)

        self.twist_publisher = self.create_publisher(
            TwistStamped,
            "/servo_node/delta_twist_cmds",
            10,
        )

        self.subscription = self.create_subscription(
            Float32MultiArray,
            "/octo/actions",
            self.action_callback,
            10,
        )

        self.get_logger().info(
            "Octo action adapter started | "
            f"motion_enabled={self.motion_enabled} | "
            f"filter_window={self.filter_window}"
        )

    @staticmethod
    def clamp(value, limit):
        return max(-limit, min(limit, value))

    @staticmethod
    def apply_deadband(value, threshold):
        if abs(value) < threshold:
            return 0.0
        return value

    def calculate_filtered_action(self):
        history_length = len(self.action_history)

        return [
            sum(action[index] for action in self.action_history)
            / history_length
            for index in range(7)
        ]

    def action_callback(self, msg):
        if len(msg.data) < 7:
            self.get_logger().warning(
                f"Invalid action length: {len(msg.data)}"
            )
            return

        self.action_history.append(
            [float(value) for value in msg.data[:7]]
        )

        if len(self.action_history) < self.filter_window:
            return

        now = time.monotonic()

        if now - self.last_publish_time < self.publish_period:
            return

        self.last_publish_time = now

        action = self.calculate_filtered_action()

        linear_x = self.apply_deadband(
            action[0],
            self.linear_deadband,
        )
        linear_y = self.apply_deadband(
            action[1],
            self.linear_deadband,
        )
        linear_z = -self.apply_deadband(
            action[2],
            self.linear_deadband,
        )

        angular_x = self.apply_deadband(
            action[3],
            self.angular_deadband,
        )
        angular_y = self.apply_deadband(
            action[4],
            self.angular_deadband,
        )
        angular_z = self.apply_deadband(
            action[5],
            self.angular_deadband,
        )

        twist = TwistStamped()
        twist.header.stamp = self.get_clock().now().to_msg()
        twist.header.frame_id = self.command_frame

        twist.twist.linear.x = self.clamp(
            linear_x * self.linear_scale,
            self.max_linear_speed,
        )
        twist.twist.linear.y = self.clamp(
            linear_y * self.linear_scale,
            self.max_linear_speed,
        )
        twist.twist.linear.z = self.clamp(
            linear_z * self.linear_scale,
            self.max_linear_speed,
        )

        twist.twist.angular.x = self.clamp(
            angular_x * self.angular_scale,
            self.max_angular_speed,
        )
        twist.twist.angular.y = self.clamp(
            angular_y * self.angular_scale,
            self.max_angular_speed,
        )
        twist.twist.angular.z = self.clamp(
            angular_z * self.angular_scale,
            self.max_angular_speed,
        )

        self.get_logger().info(
            "Filtered Twist | "
            f"linear=({twist.twist.linear.x:.4f}, "
            f"{twist.twist.linear.y:.4f}, "
            f"{twist.twist.linear.z:.4f}) | "
            f"angular=({twist.twist.angular.x:.4f}, "
            f"{twist.twist.angular.y:.4f}, "
            f"{twist.twist.angular.z:.4f}) | "
            f"gripper={action[6]:.4f}"
        )

        if self.motion_enabled:
            self.twist_publisher.publish(twist)


def main(args=None):
    rclpy.init(args=args)

    node = OctoActionAdapter()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        stop_msg = TwistStamped()
        stop_msg.header.stamp = node.get_clock().now().to_msg()
        stop_msg.header.frame_id = node.command_frame

        node.twist_publisher.publish(stop_msg)

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

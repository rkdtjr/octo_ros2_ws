#!/usr/bin/env python3

import math
import time
from typing import List, Sequence

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


class OctoActionAdapter(Node):
    """
    Convert Octo delta-pose actions into MoveIt Servo velocity commands.

    Octo action:
        [dx, dy, dz, drx, dry, drz, gripper]

        dx, dy, dz    : Cartesian displacement [m]
        drx, dry, drz : rotation-vector increment [rad]
        gripper       : gripper action

    MoveIt Servo input:
        /servo_node/delta_twist_cmds
        geometry_msgs/msg/TwistStamped

        linear  : [m/s]
        angular : [rad/s]
    """

    ACTION_DIM = 7

    def __init__(self) -> None:
        super().__init__("octo_action_adapter")

        # --------------------------------------------------------------
        # Parameters
        # --------------------------------------------------------------
        self.declare_parameter("motion_enabled", False)
        self.declare_parameter("command_frame", "tool0")

        # Octo action 하나를 실행할 기본 시간
        self.declare_parameter("action_duration", 0.20)

        # MoveIt Servo에 Twist를 발행하는 주기
        self.declare_parameter("servo_period", 0.02)

        # 한 action에서 허용할 최대 delta
        # 각 축별 제한
        self.declare_parameter("max_translation_per_action", 0.005)
        self.declare_parameter(
            "max_rotation_per_action",
            math.radians(2.0),
        )

        # MoveIt Servo로 보낼 최대 속도
        self.declare_parameter("max_linear_speed", 0.05)
        self.declare_parameter("max_angular_speed", 0.20)

        # 현재 action 실행 중 새 action을 받을지 여부
        # False이면 현재 action이 끝날 때까지 새 action을 버림
        self.declare_parameter(
            "replace_active_action",
            False,
        )

        self.motion_enabled = bool(
            self.get_parameter("motion_enabled").value
        )
        self.command_frame = str(
            self.get_parameter("command_frame").value
        )

        self.action_duration = float(
            self.get_parameter("action_duration").value
        )
        self.servo_period = float(
            self.get_parameter("servo_period").value
        )

        self.max_translation_per_action = float(
            self.get_parameter(
                "max_translation_per_action"
            ).value
        )
        self.max_rotation_per_action = float(
            self.get_parameter(
                "max_rotation_per_action"
            ).value
        )

        self.max_linear_speed = float(
            self.get_parameter("max_linear_speed").value
        )
        self.max_angular_speed = float(
            self.get_parameter("max_angular_speed").value
        )

        self.replace_active_action = bool(
            self.get_parameter(
                "replace_active_action"
            ).value
        )

        self._validate_parameters()

        # --------------------------------------------------------------
        # Current command state
        # --------------------------------------------------------------
        self.command_active = False
        self.command_end_time = 0.0

        self.current_linear_velocity = [0.0, 0.0, 0.0]
        self.current_angular_velocity = [0.0, 0.0, 0.0]
        self.current_gripper = 0.0

        self.zero_twist_sent = True

        # --------------------------------------------------------------
        # ROS interfaces
        # --------------------------------------------------------------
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

        self.command_timer = self.create_timer(
            self.servo_period,
            self.command_timer_callback,
        )

        self.get_logger().info(
            "Octo action adapter started\n"
            f"  motion_enabled: {self.motion_enabled}\n"
            f"  command_frame: {self.command_frame}\n"
            f"  action_duration: {self.action_duration:.3f} s\n"
            f"  servo_period: {self.servo_period:.3f} s\n"
            f"  max translation/action: "
            f"{self.max_translation_per_action:.4f} m\n"
            f"  max rotation/action: "
            f"{math.degrees(self.max_rotation_per_action):.2f} deg\n"
            f"  max linear speed: "
            f"{self.max_linear_speed:.3f} m/s\n"
            f"  max angular speed: "
            f"{self.max_angular_speed:.3f} rad/s"
        )

    def _validate_parameters(self) -> None:
        if self.action_duration <= 0.0:
            raise ValueError(
                "action_duration must be greater than zero"
            )

        if self.servo_period <= 0.0:
            raise ValueError(
                "servo_period must be greater than zero"
            )

        if self.max_translation_per_action <= 0.0:
            raise ValueError(
                "max_translation_per_action must be positive"
            )

        if self.max_rotation_per_action <= 0.0:
            raise ValueError(
                "max_rotation_per_action must be positive"
            )

        if self.max_linear_speed <= 0.0:
            raise ValueError(
                "max_linear_speed must be positive"
            )

        if self.max_angular_speed <= 0.0:
            raise ValueError(
                "max_angular_speed must be positive"
            )

    @staticmethod
    def clamp(value: float, limit: float) -> float:
        return max(-limit, min(limit, value))

    @staticmethod
    def all_finite(values: Sequence[float]) -> bool:
        return all(math.isfinite(value) for value in values)

    def extract_first_action(
        self,
        msg: Float32MultiArray,
    ) -> List[float] | None:
        """
        `/octo/actions`가 다음 중 어느 형태이든 첫 action만 사용한다.

        [7]
        [4 * 7]  : action chunk가 flatten된 경우
        """
        if len(msg.data) < self.ACTION_DIM:
            self.get_logger().warning(
                f"Invalid action length: {len(msg.data)}; "
                f"expected at least {self.ACTION_DIM}"
            )
            return None

        action = [
            float(value)
            for value in msg.data[: self.ACTION_DIM]
        ]

        if not self.all_finite(action):
            self.get_logger().warning(
                f"Non-finite action received: {action}"
            )
            return None

        return action

    def calculate_execution_duration(
        self,
        delta_position: Sequence[float],
        delta_rotation: Sequence[float],
    ) -> float:
        """
        요청 delta를 속도 제한 이내에서 모두 수행할 수 있도록
        필요한 실행 시간을 계산한다.

        기본 action_duration보다 짧아지지는 않는다.
        """
        required_linear_duration = max(
            abs(value) / self.max_linear_speed
            for value in delta_position
        )

        required_angular_duration = max(
            abs(value) / self.max_angular_speed
            for value in delta_rotation
        )

        return max(
            self.action_duration,
            required_linear_duration,
            required_angular_duration,
        )

    def action_callback(
        self,
        msg: Float32MultiArray,
    ) -> None:
        action = self.extract_first_action(msg)

        if action is None:
            return

        if self.command_active:
            if not self.replace_active_action:
                return

            self.publish_zero_twist()
            self.command_active = False

        raw_delta_position = action[:3]
        raw_delta_rotation = action[3:6]
        gripper = action[6]

        # --------------------------------------------------------------
        # Delta safety limits
        # --------------------------------------------------------------
        delta_position = [
            self.clamp(
                value,
                self.max_translation_per_action,
            )
            for value in raw_delta_position
        ]

        delta_rotation = [
            self.clamp(
                value,
                self.max_rotation_per_action,
            )
            for value in raw_delta_rotation
        ]

        translation_was_clipped = any(
            abs(raw - clipped) > 1.0e-9
            for raw, clipped in zip(
                raw_delta_position,
                delta_position,
            )
        )

        rotation_was_clipped = any(
            abs(raw - clipped) > 1.0e-9
            for raw, clipped in zip(
                raw_delta_rotation,
                delta_rotation,
            )
        )

        # --------------------------------------------------------------
        # Delta pose -> Cartesian velocity
        # --------------------------------------------------------------
        execution_duration = (
            self.calculate_execution_duration(
                delta_position,
                delta_rotation,
            )
        )

        linear_velocity = [
            value / execution_duration
            for value in delta_position
        ]

        angular_velocity = [
            value / execution_duration
            for value in delta_rotation
        ]

        # 부동소수점 오차에 대한 마지막 안전 제한
        linear_velocity = [
            self.clamp(value, self.max_linear_speed)
            for value in linear_velocity
        ]

        angular_velocity = [
            self.clamp(value, self.max_angular_speed)
            for value in angular_velocity
        ]

        self.current_linear_velocity = linear_velocity
        self.current_angular_velocity = angular_velocity
        self.current_gripper = gripper

        self.command_end_time = (
            time.monotonic() + execution_duration
        )
        self.command_active = True
        self.zero_twist_sent = False

        self.get_logger().info(
            "New Octo action\n"
            f"  raw delta position [m]: "
            f"({raw_delta_position[0]:+.5f}, "
            f"{raw_delta_position[1]:+.5f}, "
            f"{raw_delta_position[2]:+.5f})\n"
            f"  used delta position [m]: "
            f"({delta_position[0]:+.5f}, "
            f"{delta_position[1]:+.5f}, "
            f"{delta_position[2]:+.5f})\n"
            f"  raw delta rotation [rad]: "
            f"({raw_delta_rotation[0]:+.5f}, "
            f"{raw_delta_rotation[1]:+.5f}, "
            f"{raw_delta_rotation[2]:+.5f})\n"
            f"  raw delta rotation [deg]: "
            f"({math.degrees(raw_delta_rotation[0]):+.2f}, "
            f"{math.degrees(raw_delta_rotation[1]):+.2f}, "
            f"{math.degrees(raw_delta_rotation[2]):+.2f})\n"
            f"  used velocity linear [m/s]: "
            f"({linear_velocity[0]:+.4f}, "
            f"{linear_velocity[1]:+.4f}, "
            f"{linear_velocity[2]:+.4f})\n"
            f"  used velocity angular [rad/s]: "
            f"({angular_velocity[0]:+.4f}, "
            f"{angular_velocity[1]:+.4f}, "
            f"{angular_velocity[2]:+.4f})\n"
            f"  duration: {execution_duration:.3f} s\n"
            f"  gripper: {gripper:.4f}\n"
            f"  translation clipped: "
            f"{translation_was_clipped}\n"
            f"  rotation clipped: "
            f"{rotation_was_clipped}"
        )

    def create_twist_message(
        self,
        linear: Sequence[float],
        angular: Sequence[float],
    ) -> TwistStamped:
        twist = TwistStamped()
        twist.header.stamp = (
            self.get_clock().now().to_msg()
        )
        twist.header.frame_id = self.command_frame

        twist.twist.linear.x = float(linear[0])
        twist.twist.linear.y = float(linear[1])
        twist.twist.linear.z = float(linear[2])

        twist.twist.angular.x = float(angular[0])
        twist.twist.angular.y = float(angular[1])
        twist.twist.angular.z = float(angular[2])

        return twist

    def publish_zero_twist(self) -> None:
        zero_twist = self.create_twist_message(
            linear=[0.0, 0.0, 0.0],
            angular=[0.0, 0.0, 0.0],
        )

        self.twist_publisher.publish(zero_twist)
        self.zero_twist_sent = True

    def command_timer_callback(self) -> None:
        if not self.motion_enabled:
            if not self.zero_twist_sent:
                self.publish_zero_twist()

            self.command_active = False
            return

        if not self.command_active:
            return

        now = time.monotonic()

        if now >= self.command_end_time:
            self.publish_zero_twist()
            self.command_active = False

            self.get_logger().info(
                "Octo action execution completed"
            )
            return

        twist = self.create_twist_message(
            self.current_linear_velocity,
            self.current_angular_velocity,
        )

        self.twist_publisher.publish(twist)

    def stop(self) -> None:
        self.command_active = False
        self.publish_zero_twist()


def main(args=None) -> None:
    rclpy.init(args=args)

    node = OctoActionAdapter()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        node.get_logger().info(
            "Keyboard interrupt received"
        )

    finally:
        node.stop()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
"""ROS 2 node executing Octo Cartesian deltas as UR joint trajectories."""

from __future__ import annotations

import json
from enum import auto, Enum
import threading
from typing import Optional

from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import MoveItErrorCodes, RobotState
from moveit_msgs.srv import GetPositionIK
import numpy as np
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray, String
from std_srvs.srv import SetBool, Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from .action_model import OctoAction
from .gripper_controller import DigitalOutputGripper
from .logging_utils import ActionLogger
from .transform_utils import (
    action_to_delta_transform,
    apply_octo_action,
    euler_angles_to_rotation_matrix,
    pose_msg_to_transform,
    rotation_error_angle,
    transform_to_pose_msg,
    validate_rotation_matrix,
)


class ExecutorState(Enum):
    """Asynchronous command-pipeline states."""

    IDLE = auto()
    WAITING_IK = auto()
    WAITING_TRAJECTORY_ACCEPT = auto()
    EXECUTING = auto()
    RESYNC = auto()


def _duration_message(seconds: float) -> DurationMsg:
    return Duration(seconds=max(0.0, seconds)).to_msg()


class RobotActionController(Node):
    """Accumulate BridgeData-style pose deltas and execute them through MoveIt IK."""

    def __init__(self) -> None:
        super().__init__("octo_robot_action_controller")
        self._callback_group = ReentrantCallbackGroup()
        self._lock = threading.RLock()
        self._declare_parameters()
        self._load_parameters()

        self._state = ExecutorState.IDLE
        self._previous_target_transform: Optional[np.ndarray] = None
        self._latest_joint_state: Optional[JointState] = None
        self._queued_action: Optional[tuple[np.ndarray, int]] = None
        self._active_goal_handle = None
        self._request_serial = 0
        self._tf_failed = False
        self._pending_target_transform: Optional[np.ndarray] = None
        self._action_sequence = 0
        self._active_action_id: Optional[int] = None
        self._action_logger = ActionLogger(
            self.action_logging_enabled,
            self.action_log_directory,
            self.action_log_queue_size,
        )

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._ik_client = self.create_client(
            GetPositionIK, self.ik_service_name, callback_group=self._callback_group
        )
        self._trajectory_client = ActionClient(
            self,
            FollowJointTrajectory,
            self.trajectory_action_name,
            callback_group=self._callback_group,
        )
        self._command_publisher = self.create_publisher(
            Float32MultiArray, self.command_action_topic, 10)
        self._status_publisher = self.create_publisher(
            String, self.status_topic, 10)
        self._gripper = DigitalOutputGripper(
            self,
            enabled=self.gripper_enabled,
            threshold=self.gripper_threshold,
            inverted=self.gripper_inverted,
            service_name=self.gripper_set_io_service,
            pin=self.gripper_digital_output_pin,
            open_state=self.gripper_open_output_state,
            close_state=self.gripper_close_output_state,
            minimum_interval_sec=self.gripper_minimum_command_interval_sec,
            service_timeout_sec=self.gripper_service_timeout_sec,
            status_callback=self._log_event,
        )
        self.create_subscription(
            Float32MultiArray,
            self.action_topic,
            self._action_callback,
            10,
            callback_group=self._callback_group,
        )
        self.create_subscription(
            JointState,
            self.joint_states_topic,
            self._joint_state_callback,
            20,
            callback_group=self._callback_group,
        )
        self.create_service(
            Trigger,
            "~/reset_resync",
            self._reset_service_callback,
            callback_group=self._callback_group,
        )
        self.create_service(
            SetBool,
            "~/set_motion_enabled",
            self._motion_enable_callback,
            callback_group=self._callback_group,
        )
        self.add_on_set_parameters_callback(self._parameter_callback)
        self.get_logger().warning(
            f"Started with motion_enabled={self.motion_enabled}; "
            f"actions map {self.base_frame} -> {self.tcp_frame}"
        )
        if self._action_logger.path is not None:
            self.get_logger().warning(f"Action log: {self._action_logger.path}")
            self._log_event("session_started", {
                "motion_enabled": self.motion_enabled,
                "base_frame": self.base_frame,
                "tcp_frame": self.tcp_frame,
            })

    def _declare_parameters(self) -> None:
        defaults = {
            "action_topic": "/octo/action/raw",
            "command_action_topic": "/octo/action/command",
            "status_topic": "/octo/action/status",
            "joint_states_topic": "/joint_states",
            "base_frame": "base",
            "tcp_frame": "tool0",
            "move_group_name": "ur_manipulator",
            "ik_service_name": "/compute_ik",
            "trajectory_action_name":
                "/scaled_joint_trajectory_controller/follow_joint_trajectory",
            "motion_enabled": False,
            "translation_scale": 1.0,
            "rotation_scale": 1.0,
            "translation_clip": 0.005,
            "rotation_clip": 0.05,
            "translation_deadband": 0.0,
            "rotation_deadband": 0.0,
            "action_duration": 0.2,
            "tf_timeout": 0.2,
            "ik_timeout": 0.1,
            "trajectory_timeout": 1.0,
            "action_timeout": 0.5,
            "target_resync_position_threshold": 0.03,
            "target_resync_rotation_threshold": 0.2,
            "workspace_min": [-1.0, -1.0, 0.0],
            "workspace_max": [1.0, 1.0, 1.5],
            "octo_to_ur_rotation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "gripper_enabled": True,
            "gripper_threshold": 0.5,
            "gripper_inverted": False,
            "gripper_set_io_service": "/io_and_status_controller/set_io",
            "gripper_digital_output_pin": 0,
            "gripper_open_output_state": 0.0,
            "gripper_close_output_state": 1.0,
            "gripper_minimum_command_interval_sec": 0.2,
            "gripper_service_timeout_sec": 1.0,
            "drop_action_while_busy": True,
            "cancel_previous_goal": False,
            "queue_latest_action": False,
            "avoid_collisions": True,
            "verbose_logging": True,
            "action_logging_enabled": True,
            "action_log_directory": "~/octo_robot_logs",
            "action_log_queue_size": 10000,
            "joint_names": [""],
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _load_parameters(self) -> None:
        for name in (
            "action_topic", "command_action_topic", "status_topic",
            "joint_states_topic", "base_frame",
            "tcp_frame", "move_group_name", "ik_service_name",
            "trajectory_action_name", "motion_enabled", "translation_scale",
            "rotation_scale", "translation_clip", "rotation_clip",
            "translation_deadband", "rotation_deadband",
            "action_duration", "tf_timeout", "ik_timeout",
            "trajectory_timeout", "action_timeout",
            "target_resync_position_threshold", "target_resync_rotation_threshold",
            "gripper_enabled", "gripper_threshold", "gripper_inverted",
            "gripper_set_io_service", "gripper_digital_output_pin",
            "gripper_open_output_state", "gripper_close_output_state",
            "gripper_minimum_command_interval_sec",
            "gripper_service_timeout_sec", "drop_action_while_busy",
            "cancel_previous_goal", "queue_latest_action", "avoid_collisions",
            "verbose_logging", "joint_names",
            "action_logging_enabled", "action_log_directory",
            "action_log_queue_size",
        ):
            setattr(self, name, self.get_parameter(name).value)
        self.joint_names = [
            str(name)
            for name in self.joint_names
            if str(name).strip()
        ]
        self.workspace_min = np.asarray(
            self.get_parameter("workspace_min").value, dtype=np.float64
        )
        self.workspace_max = np.asarray(
            self.get_parameter("workspace_max").value, dtype=np.float64
        )
        self.octo_to_ur_rotation = np.asarray(
            self.get_parameter("octo_to_ur_rotation").value, dtype=np.float64
        ).reshape((3, 3))
        if not validate_rotation_matrix(self.octo_to_ur_rotation):
            raise ValueError("octo_to_ur_rotation is not a valid rotation matrix")
        if np.any(self.workspace_min > self.workspace_max):
            raise ValueError("workspace_min must not exceed workspace_max")
        if self.translation_scale < 0.0 or self.rotation_scale < 0.0:
            raise ValueError("Action scales must be non-negative")
        if self.translation_deadband < 0.0 or self.rotation_deadband < 0.0:
            raise ValueError("Action deadbands must be non-negative")
        if not 0 <= self.gripper_digital_output_pin <= 7:
            raise ValueError("Standard digital output pin must be in [0, 7]")
        enabled_policies = sum(
            bool(value)
            for value in (
                self.drop_action_while_busy,
                self.cancel_previous_goal,
                self.queue_latest_action,
            )
        )
        if enabled_policies != 1:
            raise ValueError(
                "Exactly one busy policy must be true: drop, cancel, or queue_latest"
            )

    def _joint_state_callback(self, message: JointState) -> None:
        if len(message.name) == len(message.position) and message.name:
            with self._lock:
                self._latest_joint_state = message

    def _action_callback(self, message: Float32MultiArray) -> None:
        self._action_sequence += 1
        action_id = self._action_sequence
        try:
            typed_action = OctoAction.from_sequence(message.data)
        except ValueError as error:
            self.get_logger().error(f"Dropping invalid action: {error}")
            self._log_event("action_dropped_invalid", {
                "action_id": action_id, "reason": str(error)})
            return
        action = np.asarray(typed_action.as_list(), dtype=np.float64)
        self._log_event("action_received", {
            "action_id": action_id,
            "raw_action": action,
            "executor_state": self._state.name,
        })
        self._gripper.process(typed_action.gripper, action_id)
        with self._lock:
            if self._state != ExecutorState.IDLE:
                self._handle_busy_action(action, action_id)
                return
            self._process_action(action, action_id)

    def _handle_busy_action(self, action: np.ndarray, action_id: int) -> None:
        if self.drop_action_while_busy:
            self.get_logger().info(f"Dropping action while busy ({self._state.name})")
            self._log_event("action_dropped_busy", {
                "action_id": action_id, "executor_state": self._state.name})
        elif self.queue_latest_action:
            self._queued_action = (action.copy(), action_id)
            self.get_logger().info("Replaced queued latest action while busy")
            self._log_event("action_queued_latest", {"action_id": action_id})
        elif self.cancel_previous_goal:
            self._queued_action = (action.copy(), action_id)
            self._log_event("action_queued_after_cancel", {
                "action_id": action_id,
                "cancelled_action_id": self._active_action_id,
            })
            if self._active_goal_handle is not None:
                self.get_logger().warning("Cancelling active trajectory for latest action")
                self._active_goal_handle.cancel_goal_async()
            else:
                self.get_logger().info(
                    "Latest action queued; current request cannot yet be cancelled"
                )

    def _lookup_tcp_transform(self) -> Optional[np.ndarray]:
        try:
            stamped = self._tf_buffer.lookup_transform(
                self.base_frame,
                self.tcp_frame,
                Time(),
                timeout=Duration(seconds=float(self.tf_timeout)),
            )
            translation = stamped.transform.translation
            rotation = stamped.transform.rotation
            pose = transform_to_pose_msg(np.eye(4))
            pose.position.x, pose.position.y, pose.position.z = (
                translation.x, translation.y, translation.z
            )
            pose.orientation.x, pose.orientation.y = rotation.x, rotation.y
            pose.orientation.z, pose.orientation.w = rotation.z, rotation.w
            transform = pose_msg_to_transform(pose)
            if self._tf_failed:
                self._tf_failed = False
                self._resync_to_transform(transform, "TF lookup recovered")
            return transform
        except (TransformException, ValueError) as error:
            self._tf_failed = True
            self.get_logger().error(f"TF lookup failed; action not executed: {error}")
            return None

    def _process_action(
        self, raw_action: np.ndarray, action_id: Optional[int] = None
    ) -> None:
        if action_id is not None:
            self._active_action_id = action_id
        current = self._lookup_tcp_transform()
        if current is None:
            self._log_event("action_failed_tf", {
                "action_id": self._active_action_id})
            self._active_action_id = None
            return
        if self._previous_target_transform is None:
            self._resync_to_transform(current, "node initialization")
        assert self._previous_target_transform is not None

        position_error = float(
            np.linalg.norm(current[:3, 3] - self._previous_target_transform[:3, 3])
        )
        angular_error = rotation_error_angle(
            current[:3, :3], self._previous_target_transform[:3, :3]
        )
        if (
            position_error > self.target_resync_position_threshold
            or angular_error > self.target_resync_rotation_threshold
        ):
            self._resync_to_transform(
                current,
                f"target tracking error position={position_error:.4f} m, "
                f"rotation={angular_error:.4f} rad",
            )

        transformed = raw_action.copy()
        transformed[:3] *= self.translation_scale
        transformed[3:6] *= self.rotation_scale
        transformed[:3][
            np.abs(transformed[:3]) < self.translation_deadband] = 0.0
        transformed[3:6][
            np.abs(transformed[3:6]) < self.rotation_deadband] = 0.0
        clipped = transformed.copy()
        clipped[:3] = np.clip(clipped[:3], -self.translation_clip, self.translation_clip)
        clipped[3:6] = np.clip(clipped[3:6], -self.rotation_clip, self.rotation_clip)
        mapped_xyz = self.octo_to_ur_rotation @ clipped[:3]
        rotation_octo = euler_angles_to_rotation_matrix(clipped[3:6])
        rotation_ur = (
            self.octo_to_ur_rotation @ rotation_octo @ self.octo_to_ur_rotation.T
        )
        delta = action_to_delta_transform(
            clipped[:3], clipped[3:6], current[:3, 3], self.octo_to_ur_rotation
        )
        next_target = apply_octo_action(
            self._previous_target_transform,
            current[:3, 3],
            clipped[:3],
            clipped[3:6],
            self.octo_to_ur_rotation,
        )
        next_target[:3, 3] = np.clip(
            next_target[:3, 3], self.workspace_min, self.workspace_max
        )
        target_pose = PoseStamped()
        target_pose.header.frame_id = self.base_frame
        target_pose.header.stamp = self.get_clock().now().to_msg()
        target_pose.pose = transform_to_pose_msg(next_target)
        previous = self._previous_target_transform.copy()
        self._pending_target_transform = next_target.copy()
        command_message = Float32MultiArray()
        command_message.data = clipped.tolist()
        self._command_publisher.publish(command_message)
        self._log_event("target_computed", {
            "action_id": self._active_action_id,
            "raw_action": raw_action,
            "transformed_action": transformed,
            "clipped_action": clipped,
            "mapped_delta_xyz": mapped_xyz,
            "current_tcp_transform": current,
            "previous_target_transform": previous,
            "delta_transform": delta,
            "next_target_transform": next_target,
            "tracking_position_error_m": position_error,
            "tracking_rotation_error_rad": angular_error,
            "motion_enabled": self.motion_enabled,
        })

        if self.verbose_logging:
            self.get_logger().info(
                "\n".join(
                    (
                        f"raw Octo action: {raw_action}",
                        f"clipped action: {clipped}",
                        f"Octo delta xyz: {clipped[:3]}",
                        f"mapped UR delta xyz: {mapped_xyz}",
                        f"Octo R_delta:\n{rotation_octo}",
                        f"mapped UR R_delta:\n{rotation_ur}",
                        f"current TCP transform:\n{current}",
                        f"previous target transform:\n{previous}",
                        f"T_delta:\n{delta}",
                        f"next target transform:\n{next_target}",
                        f"next target PoseStamped: {target_pose}",
                    )
                )
            )
        if not self.motion_enabled:
            self._pending_target_transform = None
            self.get_logger().info("Dry-run: target computed; IK and trajectory skipped")
            self._log_event("action_dry_run_complete", {
                "action_id": self._active_action_id})
            self._active_action_id = None
            return
        if self._latest_joint_state is None:
            self._fail_and_resync("No valid /joint_states received")
            return
        if not self._ik_client.service_is_ready():
            self._fail_and_resync(f"IK service {self.ik_service_name} is unavailable")
            return
        self._send_ik_request(target_pose)

    def _send_ik_request(self, target_pose: PoseStamped) -> None:
        assert self._latest_joint_state is not None
        request = GetPositionIK.Request()
        request.ik_request.group_name = self.move_group_name
        request.ik_request.robot_state = RobotState()
        request.ik_request.robot_state.joint_state = self._latest_joint_state
        request.ik_request.robot_state.is_diff = False
        request.ik_request.avoid_collisions = bool(self.avoid_collisions)
        request.ik_request.ik_link_name = self.tcp_frame
        request.ik_request.pose_stamped = target_pose
        request.ik_request.timeout = _duration_message(float(self.ik_timeout))
        self._state = ExecutorState.WAITING_IK
        self._request_serial += 1
        serial = self._request_serial
        future = self._ik_client.call_async(request)
        future.add_done_callback(lambda done: self._ik_done(done, serial))
        self._one_shot_timer(
            max(float(self.ik_timeout) + 0.1, 0.1),
            lambda: self._request_timeout(serial, ExecutorState.WAITING_IK, "IK response"),
        )

    def _ik_done(self, future, serial: int) -> None:
        with self._lock:
            if serial != self._request_serial or self._state != ExecutorState.WAITING_IK:
                return
            try:
                response = future.result()
            except Exception as error:  # rclpy future propagates middleware exceptions.
                self._fail_and_resync(f"IK service call failed: {error}")
                return
            if response.error_code.val != MoveItErrorCodes.SUCCESS:
                self._fail_and_resync(
                    f"IK failed code={response.error_code.val}: "
                    f"{response.error_code.message}"
                )
                return
            solution = response.solution.joint_state
            trajectory_data = self._match_trajectory_joints(solution)
            if trajectory_data is None:
                self._fail_and_resync("Could not match IK, configured, and current joint names")
                return
            names, current_positions, target_positions = trajectory_data
            self._log_event("ik_succeeded", {
                "action_id": self._active_action_id,
                "joint_names": names,
                "current_joint_positions": current_positions,
                "target_joint_positions": target_positions,
            })
            if self.verbose_logging:
                self.get_logger().info(
                    f"current joint positions: {dict(zip(names, current_positions))}\n"
                    f"IK target joint positions: {dict(zip(names, target_positions))}"
                )
            self._send_trajectory(names, current_positions, target_positions)

    def _match_trajectory_joints(self, solution: JointState):
        assert self._latest_joint_state is not None
        current_map = dict(zip(self._latest_joint_state.name, self._latest_joint_state.position))
        target_map = dict(zip(solution.name, solution.position))
        names = list(self.joint_names) if self.joint_names else [
            name for name in solution.name if name in current_map
        ]
        if not names or any(name not in current_map or name not in target_map for name in names):
            return None
        return names, [current_map[name] for name in names], [target_map[name] for name in names]

    def _send_trajectory(self, names, current_positions, target_positions) -> None:
        if not self._trajectory_client.server_is_ready():
            self._fail_and_resync(
                f"Trajectory action {self.trajectory_action_name} is unavailable"
            )
            return
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = names
        first = JointTrajectoryPoint()
        first.positions = current_positions
        first.time_from_start = _duration_message(0.001)
        second = JointTrajectoryPoint()
        second.positions = target_positions
        second.time_from_start = _duration_message(float(self.action_duration))
        goal.trajectory.points = [first, second]
        goal.goal_time_tolerance = _duration_message(
            max(0.1, float(self.trajectory_timeout) - float(self.action_duration))
        )
        self._state = ExecutorState.WAITING_TRAJECTORY_ACCEPT
        serial = self._request_serial
        future = self._trajectory_client.send_goal_async(goal)
        future.add_done_callback(lambda done: self._goal_response(done, serial))
        self._one_shot_timer(
            float(self.action_timeout),
            lambda: self._request_timeout(
                serial, ExecutorState.WAITING_TRAJECTORY_ACCEPT, "trajectory acceptance"
            ),
        )

    def _goal_response(self, future, serial: int) -> None:
        with self._lock:
            if (
                serial != self._request_serial
                or self._state != ExecutorState.WAITING_TRAJECTORY_ACCEPT
            ):
                return
            try:
                goal_handle = future.result()
            except Exception as error:
                self._fail_and_resync(f"Trajectory goal request failed: {error}")
                return
            if not goal_handle.accepted:
                self.get_logger().error("Trajectory goal rejected")
                self._fail_and_resync("trajectory reject")
                return
            self.get_logger().info("Trajectory goal accepted")
            self._log_event("trajectory_accepted", {
                "action_id": self._active_action_id})
            self._active_goal_handle = goal_handle
            self._state = ExecutorState.EXECUTING
            result_future = goal_handle.get_result_async()
            result_future.add_done_callback(lambda done: self._trajectory_result(done, serial))
            self._one_shot_timer(
                float(self.trajectory_timeout),
                lambda: self._trajectory_execution_timeout(serial),
            )

    def _one_shot_timer(self, seconds: float, callback) -> None:
        """Schedule a callback once without retaining a periodic timer."""
        timer_holder = {}

        def invoke_once() -> None:
            timer = timer_holder["timer"]
            timer.cancel()
            self.destroy_timer(timer)
            callback()

        timer_holder["timer"] = self.create_timer(
            max(0.001, seconds),
            invoke_once,
            callback_group=self._callback_group,
        )

    def _trajectory_result(self, future, serial: int) -> None:
        with self._lock:
            if serial != self._request_serial or self._state != ExecutorState.EXECUTING:
                return
            self._active_goal_handle = None
            try:
                wrapped = future.result()
                code = wrapped.result.error_code
                text = wrapped.result.error_string
                status = wrapped.status
            except Exception as error:
                self._fail_and_resync(f"Trajectory result exception: {error}")
                return
            self.get_logger().info(
                f"Trajectory result: status={status}, error_code={code}, message={text}"
            )
            self._log_event("trajectory_result", {
                "action_id": self._active_action_id,
                "status": int(status),
                "error_code": int(code),
                "message": text,
            })
            if code != FollowJointTrajectory.Result.SUCCESSFUL:
                self._fail_and_resync(f"trajectory abort/cancel code={code}")
                return
            if self._pending_target_transform is not None:
                self._previous_target_transform = (
                    self._pending_target_transform.copy()
                )
                self._pending_target_transform = None
            self._state = ExecutorState.IDLE
            self._active_action_id = None
            self._run_queued_action()

    def _request_timeout(
        self, serial: int, expected_state: ExecutorState, operation: str
    ) -> None:
        with self._lock:
            if serial == self._request_serial and self._state == expected_state:
                self._fail_and_resync(f"{operation} timeout")

    def _trajectory_execution_timeout(self, serial: int) -> None:
        with self._lock:
            if serial != self._request_serial or self._state != ExecutorState.EXECUTING:
                return
            if self._active_goal_handle is not None:
                self._active_goal_handle.cancel_goal_async()
            self._fail_and_resync("trajectory execution timeout")

    def _fail_and_resync(self, reason: str) -> None:
        self._log_event("action_failed_resync", {
            "action_id": self._active_action_id, "reason": reason})
        self._pending_target_transform = None
        self.get_logger().error(reason)
        self._state = ExecutorState.RESYNC
        self._request_serial += 1
        self._active_goal_handle = None
        current = self._lookup_tcp_transform()
        if current is not None:
            self._resync_to_transform(current, reason)
        else:
            self._previous_target_transform = None
        self._state = ExecutorState.IDLE
        self._active_action_id = None
        self._run_queued_action()

    def _resync_to_transform(self, transform: np.ndarray, reason: str) -> None:
        self._previous_target_transform = transform.copy()
        self.get_logger().warning(f"Resynced previous target to current TCP: {reason}")

    def _run_queued_action(self) -> None:
        if self._state == ExecutorState.IDLE and self._queued_action is not None:
            action, action_id = self._queued_action
            self._queued_action = None
            self._process_action(action, action_id)

    def _log_event(self, event: str, fields=None) -> None:
        """Add common ROS timing and executor state to a log event."""
        payload = dict(fields or {})
        payload.setdefault("ros_time_ns", self.get_clock().now().nanoseconds)
        payload.setdefault("executor_state", self._state.name)
        self._action_logger.log(event, payload)
        if hasattr(self, "_status_publisher") and rclpy.ok():
            message = String()
            message.data = json.dumps(
                {"event": event, **payload},
                default=lambda value: value.tolist()
                if isinstance(value, np.ndarray) else value,
                separators=(",", ":"),
            )
            self._status_publisher.publish(message)

    def destroy_node(self):
        """Flush the action log before destroying ROS resources."""
        self._log_event("session_stopped", {
            "dropped_log_events": self._action_logger.dropped_events})
        self._action_logger.close()
        return super().destroy_node()

    def _reset_service_callback(self, request, response):
        del request
        with self._lock:
            if self._state != ExecutorState.IDLE:
                response.success = False
                response.message = f"Cannot resync while state is {self._state.name}"
                return response
            current = self._lookup_tcp_transform()
            if current is None:
                response.success = False
                response.message = "TF lookup failed"
                return response
            self._resync_to_transform(current, "reset/resync service")
            response.success = True
            response.message = "Previous target resynced to current TCP"
            return response

    def _motion_enable_callback(self, request, response):
        result = self.set_parameters(
            [Parameter("motion_enabled", Parameter.Type.BOOL, request.data)]
        )[0]
        response.success = result.successful
        response.message = result.reason or f"motion_enabled={request.data}"
        return response

    def _parameter_callback(self, parameters):
        with self._lock:
            for parameter in parameters:
                if parameter.name != "motion_enabled":
                    continue
                if parameter.type_ != Parameter.Type.BOOL:
                    return SetParametersResult(
                        successful=False, reason="motion_enabled must be bool"
                    )
                if parameter.value and self._state != ExecutorState.IDLE:
                    return SetParametersResult(
                        successful=False, reason="Cannot enable motion while busy"
                    )
                if parameter.value and (
                    self._latest_joint_state is None
                    or not self._ik_client.service_is_ready()
                    or not self._trajectory_client.server_is_ready()
                ):
                    return SetParametersResult(
                        successful=False,
                        reason="Joint state, IK service, and trajectory server must be ready",
                    )
                self.motion_enabled = parameter.value
                if not parameter.value:
                    self._queued_action = None
                self.get_logger().warning(f"motion_enabled changed to {parameter.value}")
        return SetParametersResult(successful=True)


def main(args=None) -> None:
    """Run the executor in a multi-threaded executor for asynchronous callbacks."""
    rclpy.init(args=args)
    node = RobotActionController()
    executor = rclpy.executors.MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

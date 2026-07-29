"""Homogeneous-transform utilities using BridgeData action conventions."""

from __future__ import annotations

import math
from typing import Sequence

from geometry_msgs.msg import Pose
import numpy as np


def rp_to_transform(rotation: np.ndarray, position: Sequence[float]) -> np.ndarray:
    """Build a homogeneous transform from a 3x3 rotation and xyz position."""
    rotation = np.asarray(rotation, dtype=np.float64)
    position = np.asarray(position, dtype=np.float64)
    if rotation.shape != (3, 3) or position.shape != (3,):
        raise ValueError("rotation must be (3, 3) and position must be (3,)")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = position
    return transform


def transform_inverse(transform: np.ndarray) -> np.ndarray:
    """Invert a rigid transform using its rotation structure (BridgeData TransInv)."""
    transform = np.asarray(transform, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError("transform must be (4, 4)")
    rotation = transform[:3, :3]
    position = transform[:3, 3]
    return rp_to_transform(rotation.T, -(rotation.T @ position))


def euler_angles_to_rotation_matrix(euler: Sequence[float]) -> np.ndarray:
    """Return Rz(yaw) @ Ry(pitch) @ Rx(roll), matching BridgeData."""
    roll, pitch, yaw = np.asarray(euler, dtype=np.float64)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rotation_x = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    rotation_y = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rotation_z = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rotation_z @ rotation_y @ rotation_x


def quaternion_to_rotation_matrix(quaternion: Sequence[float]) -> np.ndarray:
    """Convert ROS-order quaternion [x, y, z, w] to a rotation matrix."""
    quaternion = np.asarray(quaternion, dtype=np.float64)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ValueError("quaternion must contain four finite values")
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-12:
        raise ValueError("zero-norm quaternion")
    x, y, z, w = quaternion / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotation_matrix_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to normalized ROS-order [x, y, z, w]."""
    rotation = np.asarray(rotation, dtype=np.float64)
    if not validate_rotation_matrix(rotation):
        raise ValueError("invalid rotation matrix")
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = np.array(
            [
                (rotation[2, 1] - rotation[1, 2]) / scale,
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[1, 0] - rotation[0, 1]) / scale,
                0.25 * scale,
            ]
        )
    else:
        index = int(np.argmax(np.diag(rotation)))
        if index == 0:
            scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            quaternion = np.array([0.25 * scale, (rotation[0, 1] + rotation[1, 0]) / scale,
                                   (rotation[0, 2] + rotation[2, 0]) / scale,
                                   (rotation[2, 1] - rotation[1, 2]) / scale])
        elif index == 1:
            scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            quaternion = np.array([(rotation[0, 1] + rotation[1, 0]) / scale, 0.25 * scale,
                                   (rotation[1, 2] + rotation[2, 1]) / scale,
                                   (rotation[0, 2] - rotation[2, 0]) / scale])
        else:
            scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            quaternion = np.array([(rotation[0, 2] + rotation[2, 0]) / scale,
                                   (rotation[1, 2] + rotation[2, 1]) / scale, 0.25 * scale,
                                   (rotation[1, 0] - rotation[0, 1]) / scale])
    quaternion /= np.linalg.norm(quaternion)
    return quaternion


def pose_msg_to_transform(pose: Pose) -> np.ndarray:
    """Convert geometry_msgs/Pose to a homogeneous transform."""
    position = [pose.position.x, pose.position.y, pose.position.z]
    quaternion = [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
    return rp_to_transform(quaternion_to_rotation_matrix(quaternion), position)


def transform_to_pose_msg(transform: np.ndarray) -> Pose:
    """Convert a homogeneous transform to geometry_msgs/Pose."""
    transform = np.asarray(transform, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError("transform must be (4, 4)")
    quaternion = rotation_matrix_to_quaternion(transform[:3, :3])
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = transform[:3, 3].tolist()
    (
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
        pose.orientation.w,
    ) = quaternion.tolist()
    return pose


def action_to_delta_transform(
    delta_xyz_octo: Sequence[float],
    delta_euler_octo: Sequence[float],
    current_tcp_position: Sequence[float],
    octo_to_ur_rotation: np.ndarray,
) -> np.ndarray:
    """Map an Octo action and form Teef @ Taction @ Teef^-1."""
    mapping = np.asarray(octo_to_ur_rotation, dtype=np.float64)
    if not validate_rotation_matrix(mapping):
        raise ValueError("octo_to_ur_rotation must be a valid rotation matrix")
    xyz_octo = np.asarray(delta_xyz_octo, dtype=np.float64)

    # Octo translation convention -> UR base convention
    # Octo X축만 반전
    translation_mapping = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    xyz_ur = translation_mapping @ xyz_octo
    rotation_octo = euler_angles_to_rotation_matrix(delta_euler_octo)
    rotation_ur = mapping @ rotation_octo @ mapping.T
    tcp_origin = rp_to_transform(np.eye(3), current_tcp_position)
    action = rp_to_transform(rotation_ur, xyz_ur)
    return tcp_origin @ action @ transform_inverse(tcp_origin)


def apply_octo_action(
    previous_target: np.ndarray,
    current_tcp_position: Sequence[float],
    delta_xyz_octo: Sequence[float],
    delta_euler_octo: Sequence[float],
    octo_to_ur_rotation: np.ndarray,
) -> np.ndarray:
    """Apply a BridgeData-local delta by left-multiplying the previous target."""
    delta = action_to_delta_transform(
        delta_xyz_octo, delta_euler_octo, current_tcp_position, octo_to_ur_rotation
    )
    return delta @ np.asarray(previous_target, dtype=np.float64)


def rotation_error_angle(rotation_a: np.ndarray, rotation_b: np.ndarray) -> float:
    """Return the geodesic angular difference between two rotations in radians."""
    relative = np.asarray(rotation_a).T @ np.asarray(rotation_b)
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(math.acos(cosine))


def validate_rotation_matrix(rotation: np.ndarray, tolerance: float = 1e-6) -> bool:
    """Check shape, finiteness, orthonormality, and determinant +1."""
    rotation = np.asarray(rotation, dtype=np.float64)
    return bool(
        rotation.shape == (3, 3)
        and np.all(np.isfinite(rotation))
        and np.linalg.norm(rotation.T @ rotation - np.eye(3)) < tolerance
        and abs(np.linalg.det(rotation) - 1.0) < tolerance
    )

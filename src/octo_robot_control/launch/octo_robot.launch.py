"""Launch the ROS side of Octo UR5e control."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    config = LaunchConfiguration("config")
    primary_source = LaunchConfiguration("primary_source_topic")
    wrist_source = LaunchConfiguration("wrist_source_topic")
    return LaunchDescription([
        DeclareLaunchArgument(
            "config",
            default_value=PathJoinSubstitution([
                FindPackageShare("octo_robot_control"),
                "config",
                "octo_robot.yaml",
            ]),
        ),
        DeclareLaunchArgument(
            "primary_source_topic",
            default_value="/camera/camera/color/image_raw",
        ),
        DeclareLaunchArgument(
            "wrist_source_topic",
            default_value="/azure_camera/image_raw",
        ),
        Node(
            package="octo_robot_control",
            executable="observation_bridge",
            name="octo_observation_bridge",
            output="screen",
            parameters=[config],
            remappings=[
                ("/octo/camera/primary/image_raw", primary_source),
                ("/octo/camera/wrist/image_raw", wrist_source),
            ],
        ),
        Node(
            package="octo_robot_control",
            executable="robot_action_controller",
            name="octo_robot_action_controller",
            output="screen",
            parameters=[config],
        ),
    ])


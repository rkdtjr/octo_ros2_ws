import sys
if sys.prefix == '/home/sixr/ros_jazzy_venv':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/sixr/octo_ros2_ws/install/octo_robot_control'

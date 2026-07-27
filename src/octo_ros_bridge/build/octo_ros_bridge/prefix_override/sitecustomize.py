import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/sixr/octo_ros2_ws/src/octo_ros_bridge/install/octo_ros_bridge'

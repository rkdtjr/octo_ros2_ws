from setuptools import find_packages, setup

package_name = 'octo_ros_bridge'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/scripts', ['scripts/octo_inference.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='sixr',
    maintainer_email='minwoo1119@naver.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        "console_scripts": [
            (
                "octo_bridge_node = "
                "octo_ros_bridge.octo_bridge_node:main"
            ),
            (
                "octo_action_adapter = "
                "octo_ros_bridge.octo_action_adapter:main"
            ),
            (
                "octo_input_debug_node = "
                "octo_ros_bridge.octo_input_debug_node:main"
            ),
            (
                "ocam_publisher = "
                "octo_ros_bridge.ocam_publisher:main",
            )
        ],
    },
)

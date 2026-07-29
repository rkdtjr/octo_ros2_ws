from setuptools import find_packages, setup

package_name = "octo_robot_control"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", "README.md"]),
        ("share/" + package_name + "/launch", ["launch/octo_robot.launch.py"]),
        ("share/" + package_name + "/config", ["config/octo_robot.yaml"]),
        ("share/" + package_name + "/scripts", ["scripts/octo_inference.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="sixr",
    maintainer_email="minwoo1119@naver.com",
    description="Freshness-safe Octo observation, UR5e pose, and RG2 IO control.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "observation_bridge = "
            "octo_robot_control.observation_bridge_node:main",
            "robot_action_controller = "
            "octo_robot_control.robot_action_controller:main",
        ],
    },
)


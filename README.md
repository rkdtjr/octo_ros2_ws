# octo_ros2_ws

Octo 모델의 추론 결과로 UR5e와 RG2 그리퍼를 제어하는 ROS 2 Jazzy 워크스페이스입니다. ROS 2 노드와 Octo 추론 프로세스를 분리하고, 두 프로세스는 ZMQ로 영상과 Action을 주고받습니다.

```text
Primary / Wrist Camera
  -> observation_bridge        영상 전처리 및 전송
  -> octo_inference.py         Octo 추론 (별도 Python 환경)
  -> observation_bridge        Action 유효 시간 확인 및 발행
  -> robot_action_controller   UR5e 궤적 실행, RG2 개폐
```

토픽, 파라미터, 그리퍼 설정, 실행 전 점검 항목은 [octo_robot_control README](src/octo_robot_control/README.md)에 정리되어 있습니다.

## 빌드

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select octo_robot_control
source install/setup.bash
```

`build/`, `install/`, `log/`는 빌드 시 생성되며 Git에서 제외됩니다.

## 실행 방법

`config/octo_robot.yaml`의 `motion_enabled` 기본값은 `true`입니다. 로봇을 구동하지 않고 확인하려면 launch 전에 `false`로 변경하고 다시 빌드해야 합니다.

UR 드라이버, MoveIt, 카메라 드라이버를 실행한 뒤 ROS 2 노드를 실행합니다.

```bash
ros2 launch octo_robot_control octo_robot.launch.py \
  primary_source_topic:=/camera/camera/color/image_raw \
  wrist_source_topic:=/azure_camera/image_raw
```

추론 스크립트는 Octo가 설치된 Python 환경에서 별도 터미널로 실행합니다.

```bash
source install/setup.bash
python src/octo_robot_control/scripts/octo_inference.py \
  --config src/octo_robot_control/config/octo_robot.yaml
```

모델, 작업 지시문, Action 역정규화 통계는 같은 설정 파일의 `octo_inference` 항목에서 변경합니다.

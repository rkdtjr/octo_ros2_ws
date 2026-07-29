# octo_robot_control

ROS 2 Jazzy에서 두 카메라 observation을 Octo inference 프로세스로 보내고,
fresh action만 UR5e와 RG2에 전달하는 통합 패키지다.

## 구조와 데이터 흐름

```text
primary + wrist Image
  → octo_observation_bridge
  → ZMQ [metadata, primary JPEG, wrist JPEG]
  → scripts/octo_inference.py
  → Octo sample_actions(..., unnormalization_statistics=berkeley_autolab_ur5)
  → ZMQ JSON (observation_id, timestamps, action chunk, first_action)
  → freshness 검사
  → /octo/action/raw
  ├─ arm: world-relative transform → target accumulation → MoveIt IK
  │       → scaled_joint_trajectory_controller
  └─ gripper: threshold → SetIO DO0 → PolyScope RG Grip thread
```

inference는 현재 구현과 동일하게 action chunk의 첫 번째 7D action만 ROS로
전달한다. translation 단위는 m, Euler rotation delta 단위는 rad이다.

## 노드

### `octo_observation_bridge`

- 최신 wrist 이미지와 primary callback의 이미지를 사용한다.
- 20 Hz(`0.05 s`)로 중앙 crop/zoom, resize, JPEG quality 90을 적용한다.
- observation마다 `observation_id`와 `capture_monotonic`을 기록한다.
- inference queue를 위한 ZMQ PUSH/PULL endpoint를 관리한다.
- `action_age_sec > 5.0`인 action은 publish하지 않는다.

### `octo_robot_action_controller`

- `/octo/action/raw`의 정확히 7개인 유한 action만 받는다.
- BridgeData 방식의 world-relative transform과 이전 target 누적을 유지한다.
- TF `base → tcp`, MoveIt `/compute_ik`, 2-point joint trajectory를 사용한다.
- busy 기본 정책은 drop이고, JSONL action log를 비동기로 기록한다.
- 같은 callback에서 유효 gripper action을 SetIO로 처리한다.

## Topic

| 방향 | 기본 이름 | 타입 |
|---|---|---|
| 입력 | `/octo/camera/primary/image_raw` | `sensor_msgs/Image` |
| 입력 | `/octo/camera/wrist/image_raw` | `sensor_msgs/Image` |
| 디버그 | `/octo/debug/primary/image` | `sensor_msgs/Image` |
| 디버그 | `/octo/debug/wrist/image` | `sensor_msgs/Image` |
| Octo raw | `/octo/action/raw` | `std_msgs/Float32MultiArray` |
| 변환/clipping 결과 | `/octo/action/command` | `std_msgs/Float32MultiArray` |
| 상태 | `/octo/action/status` | `std_msgs/String` JSON |
| 입력 | `/joint_states` | `sensor_msgs/JointState` |

이전 `/octo/actions`는 `/octo/action/raw`로 변경됐다.

## Service와 action

- `/compute_ik`: `moveit_msgs/srv/GetPositionIK`
- `/scaled_joint_trajectory_controller/follow_joint_trajectory`:
  `control_msgs/action/FollowJointTrajectory`
- `/io_and_status_controller/set_io`: `ur_msgs/srv/SetIO`
- `~/reset_resync`: `std_srvs/srv/Trigger`
- `~/set_motion_enabled`: `std_srvs/srv/SetBool`

## Octo action

```text
[dx, dy, dz, droll, dpitch, dyaw, gripper]
```

`OctoAction` dataclass로 파싱한다. 처리 단계 이름은 다음과 같다.

- `raw_action`: inference가 역정규화해서 반환한 값
- `transformed_action`: scale와 deadband 적용 결과
- `clipped_action`: safety clip 적용 결과
- `robot_command`: target pose/IK를 거쳐 controller에 전달되는 trajectory

현재 동작 보존값:

- translation scale: `1.0`
- rotation scale: `1.0`
- translation deadband: `0.0 m`
- rotation deadband: `0.0 rad`
- translation clip: `±0.005 m`
- rotation clip: `±0.05 rad`
- Octo→UR rotation: identity
- action duration: `0.2 s`

Euler는 `Rz(dyaw) @ Ry(dpitch) @ Rx(droll)`이며, rotation vector로 직접
해석하지 않는다.

## RG2와 PolyScope

PolyScope 프로그램은 다음 구조를 유지한다.

```text
Thread / Loop / Wait 0.2 s
  DO0 High → RG Grip width 5 mm, force 10 N (close)
  DO0 Low  → RG Grip width 100 mm, force 10 N (open)
External Control
```

ROS는 RG Grip URScript를 보내지 않고 SetIO만 호출한다.

- Octo `gripper >= 0.5`: open → DO0 Low (`0.0`)
- Octo `gripper < 0.5`: close → DO0 High (`1.0`)
- `gripper_inverted=true`로 판단 방향 반전 가능
- 첫 유효 action 전에는 DO를 변경하지 않는다.
- 동일 상태에는 SetIO를 반복 호출하지 않는다.
- SetIO unavailable/failure/timeout은 arm pipeline을 중단하지 않는다.

## ZMQ protocol

Observation multipart 순서는 기존과 같다.

1. UTF-8 JSON metadata
2. primary JPEG
3. wrist JPEG

metadata에는 `observation_id`, `capture_monotonic`, `protocol_version=1`이
들어간다. inference는 queue를 모두 비우고 최신 multipart만 선택하며,
`observation_timeout_sec=0.5`를 넘은 observation을 버린다.

Action JSON은 `observation_id`, `capture_monotonic`, `action_age_sec`,
`actions`, `first_action`, `inference_ms`, model/statistics/task 정보를 가진다.

## Build

```bash
cd ~/octo_ros2_ws
source ~/ros_jazzy_venv/bin/activate
source /opt/ros/jazzy/setup.bash
/home/sixr/ros_jazzy_venv/bin/python -m colcon build \
  --packages-select octo_robot_control
source install/setup.bash
```

## ROS launch와 카메라 remapping

기존 실제 카메라 topic을 역할 기반 이름으로 remap한다.

```bash
ros2 launch octo_robot_control octo_robot.launch.py \
  primary_source_topic:=/camera/camera/color/image_raw \
  wrist_source_topic:=/azure_camera/image_raw
```

다른 카메라 드라이버도 launch argument만 바꾼다.

## Inference

Octo Python 3.10 환경에서 별도로 실행한다.

```bash
source ~/octo_ros2_ws/install/setup.bash
conda run --no-capture-output -n octo_env \
  python ~/octo_ros2_ws/install/octo_robot_control/share/\
octo_robot_control/scripts/octo_inference.py \
  --config ~/octo_ros2_ws/src/octo_robot_control/config/octo_robot.yaml
```

task 변경:

```bash
.../octo_inference.py --language-command "pick up the wooden cube"
```

## JSONL log

```text
~/octo_robot_logs/octo_robot_actions_YYYYMMDD_HHMMSS.jsonl
```

raw/transformed/clipped action, TCP transform, 이전/다음 target, IK joint,
trajectory result, gripper SetIO event와 timestamp를 `action_id`로 연결한다.

```bash
tail -f ~/octo_robot_logs/octo_robot_actions_*.jsonl
ros2 topic echo /octo/action/status
```

## UR5e 실행 전제와 점검

```bash
ros2 service type /compute_ik
ros2 action info /scaled_joint_trajectory_controller/follow_joint_trajectory
ros2 service type /io_and_status_controller/set_io
ros2 topic echo /joint_states --once
ros2 run tf2_ros tf2_echo base tool0
```

실제 TCP가 RG2 끝단이면 `tcp_frame`을 해당 TF frame으로 바꾼다.
protective stop과 controller 상태는 UR dashboard/driver 로그에서 확인한다.

## 이전 패키지와 차이

- `octo_ros_bridge`, `octo_ur5e_pose_control`, `octo_rg2_gripper`를 하나로 통합
- 제품명 기반 camera 변수/topic을 역할 기반 이름으로 변경
- 중복 debug node와 camera-specific V4L2 node 제거
- RG2 URScript publish를 제거하고 검증된 DO0 SetIO 방식으로 변경
- 기존 pose transform, clipping, timeout, first-action, freshness, JSONL 유지

하드웨어 없이 검증할 수 없는 항목은 실제 UR5e에서 확인해야 한다:

- MoveIt SRDF group 및 IK link
- controller joint 순서와 trajectory acceptance
- 실제 TCP frame
- PolyScope thread와 External Control 동시 동작
- DO0 전기/논리 상태와 RG2 open/close

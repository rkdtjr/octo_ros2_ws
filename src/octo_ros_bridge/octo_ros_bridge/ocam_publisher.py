#!/usr/bin/env python3

from __future__ import annotations

import subprocess
import threading
import time
from typing import Optional

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class OCamPublisher(Node):
    """
    oCam-1CGN-U-T2 전용 ROS 2 이미지 publisher.

    영상 획득:
        v4l2-ctl을 이용해 /dev/video*에서 GRBG 8-bit Bayer raw 수신

    영상 처리:
        Bayer GRBG -> BGR

    ROS 출력:
        sensor_msgs/msg/Image
        encoding: bgr8
    """

    def __init__(self) -> None:
        super().__init__('ocam_publisher')

        # ---------------------------------------------------------
        # ROS parameters
        # ---------------------------------------------------------
        self.declare_parameter('video_device', '/dev/video8')
        self.declare_parameter('width', 1280)
        self.declare_parameter('height', 800)
        self.declare_parameter('fps', 60.0)
        self.declare_parameter(
            'topic_name',
            '/azure_camera/image_raw',
        )
        self.declare_parameter(
            'frame_id',
            'ocam_optical_frame',
        )

        self.video_device = str(
            self.get_parameter('video_device').value
        )
        self.width = int(
            self.get_parameter('width').value
        )
        self.height = int(
            self.get_parameter('height').value
        )
        self.fps = float(
            self.get_parameter('fps').value
        )
        self.topic_name = str(
            self.get_parameter('topic_name').value
        )
        self.frame_id = str(
            self.get_parameter('frame_id').value
        )

        if self.width <= 0:
            raise ValueError('width는 1 이상이어야 합니다.')

        if self.height <= 0:
            raise ValueError('height는 1 이상이어야 합니다.')

        if self.fps <= 0.0:
            raise ValueError('fps는 0보다 커야 합니다.')

        # GRBG 8-bit이므로 픽셀당 1 byte
        self.frame_size_bytes = self.width * self.height

        self.bridge = CvBridge()

        self.publisher = self.create_publisher(
            Image,
            self.topic_name,
            qos_profile_sensor_data,
        )

        self.stream_process: Optional[subprocess.Popen] = None
        self.stderr_thread: Optional[threading.Thread] = None

        self.last_warning_time = 0.0
        self.last_restart_time = 0.0
        self.frame_count = 0
        self.first_frame_received = False
        self.shutting_down = False

        # 카메라 포맷 설정
        self._configure_camera()

        # v4l2-ctl 스트리밍 시작
        self._start_stream()

        timer_period = 1.0 / self.fps

        self.timer = self.create_timer(
            timer_period,
            self._capture_and_publish,
        )

        self.get_logger().info(
            'oCam publisher 시작\n'
            f'  device      : {self.video_device}\n'
            f'  resolution  : {self.width}x{self.height}\n'
            f'  fps         : {self.fps:.1f}\n'
            f'  input       : GRBG 8-bit Bayer\n'
            f'  output      : bgr8\n'
            f'  topic       : {self.topic_name}\n'
            f'  frame_id    : {self.frame_id}\n'
            f'  frame bytes : {self.frame_size_bytes}'
        )

    # =============================================================
    # V4L2 설정
    # =============================================================
    def _configure_camera(self) -> None:
        """
        v4l2-ctl로 카메라의 포맷과 FPS를 설정한다.
        """

        fps_integer = int(round(self.fps))

        command = [
            'v4l2-ctl',
            '-d',
            self.video_device,
            '--set-fmt-video',
            (
                f'width={self.width},'
                f'height={self.height},'
                'pixelformat=GRBG'
            ),
            '--set-parm',
            str(fps_integer),
        ]

        self.get_logger().info(
            '카메라 설정 명령: ' + ' '.join(command)
        )

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )

        if result.stdout.strip():
            self.get_logger().info(result.stdout.strip())

        if result.returncode != 0:
            error_message = result.stderr.strip()

            raise RuntimeError(
                'V4L2 카메라 설정 실패: '
                f'{error_message}'
            )

        self._verify_camera_format()

    def _verify_camera_format(self) -> None:
        """
        실제 카메라에 적용된 포맷을 출력한다.
        """

        command = [
            'v4l2-ctl',
            '-d',
            self.video_device,
            '--get-fmt-video',
            '--get-parm',
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode != 0:
            self.get_logger().warning(
                '적용된 카메라 설정을 확인하지 못했습니다: '
                f'{result.stderr.strip()}'
            )
            return

        self.get_logger().info(
            '현재 V4L2 설정:\n'
            f'{result.stdout.strip()}'
        )

    # =============================================================
    # 스트리밍 프로세스
    # =============================================================
    def _start_stream(self) -> None:
        """
        v4l2-ctl MMAP 스트리밍을 시작한다.

        raw GRBG 프레임은 subprocess stdout으로 출력된다.
        """

        self._stop_stream()

        command = [
            'v4l2-ctl',
            '-d',
            self.video_device,
            '--stream-mmap=4',
            '--stream-to=/dev/stdout',
        ]

        self.get_logger().info(
            'V4L2 스트리밍 시작: ' + ' '.join(command)
        )

        self.stream_process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )

        if self.stream_process.stdout is None:
            self._stop_stream()

            raise RuntimeError(
                'v4l2-ctl stdout pipe 생성에 실패했습니다.'
            )

        self.stderr_thread = threading.Thread(
            target=self._read_stream_stderr,
            daemon=True,
        )
        self.stderr_thread.start()

        # 실행 직후 프로세스가 종료되는지 확인
        time.sleep(0.1)

        return_code = self.stream_process.poll()

        if return_code is not None:
            self._stop_stream()

            raise RuntimeError(
                'v4l2-ctl 스트리밍 프로세스가 '
                f'즉시 종료되었습니다. return code={return_code}'
            )

    def _stop_stream(self) -> None:
        """
        실행 중인 v4l2-ctl 프로세스를 정상 종료한다.
        """

        process = self.stream_process
        self.stream_process = None

        if process is None:
            return

        if process.poll() is None:
            process.terminate()

            try:
                process.wait(timeout=2.0)

            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1.0)

        if process.stdout is not None:
            process.stdout.close()

        if process.stderr is not None:
            process.stderr.close()

        self.get_logger().info(
            'V4L2 스트리밍 프로세스를 종료했습니다.'
        )

    def _read_stream_stderr(self) -> None:
        """
        v4l2-ctl 상태 메시지를 별도 thread에서 읽는다.

        stderr를 읽지 않으면 pipe가 가득 차서 스트리밍이
        멈출 수 있으므로 지속적으로 비워준다.
        """

        process = self.stream_process

        if process is None or process.stderr is None:
            return

        try:
            while not self.shutting_down:
                line = process.stderr.readline()

                if not line:
                    break

                text = line.decode(
                    'utf-8',
                    errors='replace',
                ).strip()

                # v4l2-ctl은 프레임마다 "<"를 출력할 수 있으므로
                # 의미 없는 진행 문자는 출력하지 않는다.
                if text and set(text) != {'<'}:
                    self.get_logger().info(
                        f'[v4l2-ctl] {text}'
                    )

        except (ValueError, OSError):
            # 종료 과정에서 pipe가 닫히면 발생할 수 있음
            pass

    # =============================================================
    # 프레임 수신
    # =============================================================
    def _read_exactly(
        self,
        size: int,
    ) -> Optional[bytes]:
        """
        stdout에서 정확히 size byte를 읽는다.

        pipe read는 한 번에 요청한 크기보다 적은 데이터를
        반환할 수 있으므로 반복해서 읽는다.
        """

        process = self.stream_process

        if (
            process is None
            or process.stdout is None
        ):
            return None

        buffer = bytearray()

        while len(buffer) < size:
            chunk = process.stdout.read(
                size - len(buffer)
            )

            if not chunk:
                return None

            buffer.extend(chunk)

        return bytes(buffer)

    def _capture_and_publish(self) -> None:
        """
        raw Bayer 프레임 한 장을 읽고 ROS Image로 발행한다.
        """

        if self.shutting_down:
            return

        if (
            self.stream_process is None
            or self.stream_process.poll() is not None
        ):
            self._warn_throttled(
                'V4L2 스트리밍 프로세스가 실행 중이 아닙니다.'
            )
            self._restart_stream_if_needed()
            return

        frame_bytes = self._read_exactly(
            self.frame_size_bytes
        )

        if frame_bytes is None:
            self._warn_throttled(
                'V4L2 raw frame 읽기에 실패했습니다.'
            )
            self._restart_stream_if_needed()
            return

        try:
            raw_frame = np.frombuffer(
                frame_bytes,
                dtype=np.uint8,
            ).reshape(
                self.height,
                self.width,
            )

        except ValueError as error:
            self._warn_throttled(
                'Raw frame reshape 실패: '
                f'{error}'
            )
            return

        if not self.first_frame_received:
            self.first_frame_received = True

            self.get_logger().info(
                '첫 번째 raw frame 수신 성공\n'
                f'  shape : {raw_frame.shape}\n'
                f'  dtype : {raw_frame.dtype}\n'
                f'  min   : {int(raw_frame.min())}\n'
                f'  max   : {int(raw_frame.max())}'
            )

        try:
            # GRBG Bayer -> BGR
            bgr_frame = cv2.cvtColor(
                raw_frame,
                cv2.COLOR_BayerGR2RGB,
            )

        except cv2.error as error:
            self._warn_throttled(
                'Bayer GRBG 변환 실패: '
                f'{error}'
            )
            return

        try:
            message = self.bridge.cv2_to_imgmsg(
                bgr_frame,
                encoding='bgr8',
            )

        except Exception as error:
            self._warn_throttled(
                'ROS Image 메시지 생성 실패: '
                f'{error}'
            )
            return

        message.header.stamp = (
            self.get_clock().now().to_msg()
        )
        message.header.frame_id = self.frame_id

        self.publisher.publish(message)
        self.frame_count += 1

    def _restart_stream_if_needed(self) -> None:
        """
        스트림이 끊긴 경우 일정 간격 후 재시작한다.
        """

        current_time = time.monotonic()

        if current_time - self.last_restart_time < 2.0:
            return

        self.last_restart_time = current_time

        try:
            self.get_logger().warning(
                'V4L2 스트림 재시작을 시도합니다.'
            )

            self._configure_camera()
            self._start_stream()

        except Exception as error:
            self._warn_throttled(
                'V4L2 스트림 재시작 실패: '
                f'{error}',
                interval=2.0,
            )

    def _warn_throttled(
        self,
        message: str,
        interval: float = 1.0,
    ) -> None:
        """
        반복 warning의 출력 빈도를 제한한다.
        """

        current_time = time.monotonic()

        if current_time - self.last_warning_time < interval:
            return

        self.last_warning_time = current_time
        self.get_logger().warning(message)

    # =============================================================
    # 종료
    # =============================================================
    def destroy_node(self) -> bool:
        self.shutting_down = True

        if hasattr(self, 'timer'):
            self.timer.cancel()

        self._stop_stream()

        self.get_logger().info(
            f'oCam publisher 종료. '
            f'발행 프레임 수: {self.frame_count}'
        )

        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)

    node: Optional[OCamPublisher] = None

    try:
        node = OCamPublisher()
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    except Exception as error:
        if node is not None:
            node.get_logger().error(
                f'실행 오류: {type(error).__name__}: {error}'
            )
        else:
            print(
                '[ocam_publisher] Startup failed: '
                f'{type(error).__name__}: {error}'
            )

        raise

    finally:
        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
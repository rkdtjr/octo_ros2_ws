#!/usr/bin/env python3
"""Octo inference process compatible with the ROS observation bridge."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import signal
import time

import jax
import numpy as np
from octo.model.octo_model import OctoModel
import yaml
import zmq

from octo_robot_control.image_utils import decode_jpeg_rgb
from octo_robot_control.zmq_protocol import (
    decode_observation,
    encode_action_result,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="~/octo_ros2_ws/src/octo_robot_control/config/octo_robot.yaml",
    )
    parser.add_argument("--model-path")
    parser.add_argument("--statistics-key")
    parser.add_argument("--language-command")
    return parser.parse_args()


def load_settings(args: argparse.Namespace) -> dict:
    document = yaml.safe_load(Path(args.config).expanduser().read_text())
    settings = dict(document["octo_inference"]["ros__parameters"])
    if args.model_path:
        settings["model_path"] = args.model_path
    if args.statistics_key:
        settings["statistics_key"] = args.statistics_key
    if args.language_command:
        settings["language_command"] = args.language_command
    return settings


def receive_latest(socket: zmq.Socket):
    try:
        latest = socket.recv_multipart()
    except zmq.Again:
        return None
    while True:
        try:
            latest = socket.recv_multipart(flags=zmq.NOBLOCK)
        except zmq.Again:
            return latest


def main() -> None:
    args = arguments()
    settings = load_settings(args)
    running = True

    def stop_handler(_signum, _frame) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)
    model = OctoModel.load_pretrained(settings["model_path"])
    task = model.create_tasks(texts=[settings["language_command"]])
    statistics = model.dataset_statistics[settings["statistics_key"]]["action"]

    context = zmq.Context()
    observation_socket = context.socket(zmq.PULL)
    observation_socket.setsockopt(zmq.RCVHWM, int(settings["observation_hwm"]))
    observation_socket.setsockopt(zmq.RCVTIMEO, int(settings["receive_timeout_ms"]))
    observation_socket.setsockopt(zmq.LINGER, 0)
    observation_socket.connect(settings["observation_endpoint"])
    action_socket = context.socket(zmq.PUSH)
    action_socket.setsockopt(zmq.SNDHWM, int(settings["action_hwm"]))
    action_socket.setsockopt(zmq.LINGER, 0)
    action_socket.connect(settings["action_endpoint"])

    primary_frames = deque(maxlen=2)
    wrist_frames = deque(maxlen=2)
    rng = jax.random.PRNGKey(int(settings["random_seed"]))
    print(
        f"Octo inference ready: model={settings['model_path']}, "
        f"statistics={settings['statistics_key']}, "
        f"task={settings['language_command']}")
    try:
        while running:
            parts = receive_latest(observation_socket)
            if parts is None:
                continue
            try:
                metadata, primary_jpeg, wrist_jpeg = decode_observation(parts)
                observation_age = time.monotonic() - metadata.capture_monotonic
                if observation_age > float(settings["observation_timeout_sec"]):
                    print(
                        f"[DROP] stale observation id={metadata.observation_id} "
                        f"age={observation_age:.3f}s")
                    continue
                primary_frames.append(decode_jpeg_rgb(primary_jpeg))
                wrist_frames.append(decode_jpeg_rgb(wrist_jpeg))
            except ValueError as error:
                print(f"[DROP] invalid observation: {error}")
                continue
            if len(primary_frames) < 2 or len(wrist_frames) < 2:
                continue
            observation = {
                "image_primary": np.stack(primary_frames)[None],
                "image_wrist": np.stack(wrist_frames)[None],
                "timestep_pad_mask": np.array([[True, True]], dtype=bool),
            }
            rng, sample_rng = jax.random.split(rng)
            started = time.perf_counter()
            actions = model.sample_actions(
                observation,
                task,
                unnormalization_statistics=statistics,
                rng=sample_rng,
            )
            actions.block_until_ready()
            action_array = np.asarray(jax.device_get(actions), dtype=np.float32)
            if (
                action_array.ndim != 3
                or action_array.shape[0] < 1
                or action_array.shape[1] < 1
                or action_array.shape[2] < 7
            ):
                print(f"[DROP] invalid action shape: {action_array.shape}")
                continue
            first_action = action_array[0, 0, :7]
            if not np.all(np.isfinite(first_action)):
                print("[DROP] non-finite action")
                continue
            result = {
                "protocol_version": 1,
                "observation_id": metadata.observation_id,
                "capture_monotonic": metadata.capture_monotonic,
                "observation_age_at_start_sec": observation_age,
                "action_age_sec": time.monotonic() - metadata.capture_monotonic,
                "actions": action_array[0].tolist(),
                "first_action": first_action.tolist(),
                "inference_ms": (time.perf_counter() - started) * 1000.0,
                "model": settings["model_path"],
                "statistics_key": settings["statistics_key"],
                "language_command": settings["language_command"],
            }
            try:
                action_socket.send_string(
                    encode_action_result(result), flags=zmq.NOBLOCK)
            except zmq.Again:
                pass
    finally:
        observation_socket.close(linger=0)
        action_socket.close(linger=0)
        context.term()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

import json
import time
from collections import deque

import cv2
import jax
import numpy as np
import zmq

from octo.model.octo_model import OctoModel


def decode_image(encoded):
    image_bgr = cv2.imdecode(
        np.frombuffer(encoded, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    if image_bgr is None:
        return None

    return cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB,
    )


def main():
    print("Loading Octo.1..")

    model = OctoModel.load_pretrained(
        "hf://rail-berkeley/octo-small-1.5"
    )

    task = model.create_tasks(
        texts=["pick up the bottle"]
    )

    action_statistics = (
        model.dataset_statistics[
            "berkeley_autolab_ur5"
        ]["action"]
    )

    context = zmq.Context.instance()

    image_socket = context.socket(zmq.PULL)
    image_socket.setsockopt(zmq.RCVHWM, 1)
    image_socket.connect("tcp://127.0.0.1:5555")

    action_socket = context.socket(zmq.PUSH)
    action_socket.setsockopt(zmq.SNDHWM, 1)
    action_socket.connect("tcp://127.0.0.1:5556")

    primary_frames = deque(maxlen=2)
    wrist_frames = deque(maxlen=2)

    rng = jax.random.PRNGKey(0)

    print("Octo dual-camera inference started")

    while True:
        parts = image_socket.recv_multipart()

        if len(parts) != 2:
            print(
                f"Invalid multipart image count: {len(parts)}"
            )
            continue

        primary_rgb = decode_image(parts[0])
        wrist_rgb = decode_image(parts[1])

        if primary_rgb is None or wrist_rgb is None:
            continue

        primary_frames.append(primary_rgb)
        wrist_frames.append(wrist_rgb)

        if len(primary_frames) < 2 or len(wrist_frames) < 2:
            continue

        observation = {
            "image_primary": np.stack(
                list(primary_frames),
                axis=0,
            )[None, ...],

            "image_wrist": np.stack(
                list(wrist_frames),
                axis=0,
            )[None, ...],

            "timestep_pad_mask": np.array(
                [[True, True]],
                dtype=bool,
            ),
        }

        rng, sample_rng = jax.random.split(rng)

        start = time.perf_counter()

        actions = model.sample_actions(
            observation,
            task,
            unnormalization_statistics=action_statistics,
            rng=sample_rng,
        )

        actions.block_until_ready()
        actions_np = np.asarray(actions)
        print(
            "actions shape:",
            actions_np.shape,
            "(batch, action_horizon, action_dim)",
        )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000.0

        result = {
            "actions": actions_np[0].tolist(),
            "first_action": actions_np[0, 0].tolist(),
            "inference_ms": elapsed_ms,
        }

        try:
            print("actions:",actions)
            action_socket.send_string(
                json.dumps(result),
                flags=zmq.NOBLOCK,
            )
        except zmq.Again:
            pass


if __name__ == "__main__":
    main()

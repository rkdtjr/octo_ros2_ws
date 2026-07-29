import unittest

from octo_robot_control.action_model import ObservationMetadata
from octo_robot_control.zmq_protocol import (
    decode_action_result,
    decode_observation,
    encode_action_result,
    encode_observation,
)


class ZmqProtocolTest(unittest.TestCase):
    def test_observation_protocol_round_trip(self):
        metadata = ObservationMetadata(42, 123.5)
        parts = encode_observation(metadata, b"primary", b"wrist")
        decoded, primary, wrist = decode_observation(parts)
        self.assertEqual(decoded, metadata)
        self.assertEqual(primary, b"primary")
        self.assertEqual(wrist, b"wrist")

    def test_invalid_multipart_count_is_rejected(self):
        with self.assertRaises(ValueError):
            decode_observation([b"{}", b"one-image"])

    def test_action_result_round_trip_and_legacy_actions_field(self):
        payload = {
            "observation_id": 3,
            "capture_monotonic": 10.0,
            "action_age_sec": 0.2,
            "actions": [[1, 2, 3, 4, 5, 6, 0]],
        }
        envelope = decode_action_result(encode_action_result(payload))
        self.assertEqual(envelope.observation_id, 3)
        self.assertEqual(envelope.action.as_list(), [1, 2, 3, 4, 5, 6, 0])

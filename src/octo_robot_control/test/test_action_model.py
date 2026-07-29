import unittest

from octo_robot_control.action_model import ActionEnvelope, OctoAction


class ActionModelTest(unittest.TestCase):
    def test_octo_action_requires_exactly_seven_finite_values(self):
        action = OctoAction.from_sequence([0, 1, 2, 3, 4, 5, 1])
        self.assertEqual(action.gripper, 1.0)
        with self.assertRaises(ValueError):
            OctoAction.from_sequence([0] * 6)
        with self.assertRaises(ValueError):
            OctoAction.from_sequence([0, 0, 0, 0, 0, 0, float("nan")])

    def test_stale_action_is_not_forwarded_to_arm_or_gripper(self):
        payload = {
            "observation_id": 7,
            "capture_monotonic": 1.0,
            "action_age_sec": 5.1,
            "first_action": [0, 0, 0, 0, 0, 0, 1],
        }
        envelope = ActionEnvelope.from_payload(payload)
        arm_calls = []
        gripper_calls = []
        if not envelope.is_stale(5.0):
            arm_calls.append(envelope.action.arm_values())
            gripper_calls.append(envelope.action.gripper)
        self.assertEqual(arm_calls, [])
        self.assertEqual(gripper_calls, [])

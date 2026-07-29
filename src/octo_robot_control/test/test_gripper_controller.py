from types import SimpleNamespace
import unittest

from octo_robot_control.gripper_controller import DigitalOutputGripper


class ImmediateFuture:
    def __init__(self, success=True):
        self._response = SimpleNamespace(success=success)

    def add_done_callback(self, callback):
        callback(self)

    def result(self):
        return self._response


class FakeClient:
    def __init__(self):
        self.requests = []
        self.ready = True

    def service_is_ready(self):
        return self.ready

    def call_async(self, request):
        self.requests.append(request)
        return ImmediateFuture()


class FakeLogger:
    def warning(self, _message):
        pass


class FakeNode:
    def __init__(self):
        self.client = FakeClient()

    def create_client(self, _service_type, _service_name):
        return self.client

    def create_timer(self, _period, _callback):
        return object()

    def get_logger(self):
        return FakeLogger()


def make_controller():
    node = FakeNode()
    events = []
    controller = DigitalOutputGripper(
        node,
        enabled=True,
        threshold=0.5,
        inverted=False,
        service_name="/set_io",
        pin=0,
        open_state=0.0,
        close_state=1.0,
        minimum_interval_sec=0.0,
        service_timeout_sec=1.0,
        status_callback=lambda event, fields: events.append((event, fields)),
    )
    return node, controller, events


class GripperControllerTest(unittest.TestCase):
    def test_service_called_only_when_state_changes(self):
        node, controller, _events = make_controller()
        controller.process(1.0, 1)
        controller.process(1.0, 2)
        controller.process(0.0, 3)
        controller.process(0.0, 4)
        self.assertEqual(
            [request.state for request in node.client.requests], [0.0, 1.0])

    def test_unavailable_set_io_does_not_raise_or_mark_state(self):
        node, controller, events = make_controller()
        node.client.ready = False
        controller.process(0.0, 1)
        self.assertEqual(node.client.requests, [])
        self.assertEqual(events[-1][0], "gripper_service_unavailable")

"""Offline tests for pipeline/litegrip_compat.py.

The shim is checked against fakes of the two SDK generations it straddles:
the pinned line (``e206ea6``: private MIT entry, no public poll/actions/
get_position, no legacy keywords) and the older line (public methods and
keywords).  No CAN hardware or litegrip package is needed.
"""
from __future__ import annotations

import importlib.util
import sys
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

COMPAT_PATH = (Path(__file__).resolve().parents[1] / "pipeline"
               / "litegrip_compat.py")


class FakeLiteGripError(Exception):
    pass


class _FakeActionsNew:
    def __init__(self):
        self.config = SimpleNamespace(speed_mm_s=50.0, grasp_speed_mm_s=50.0)
        self.calls = []

    def ramp_to(self, target_rad, speed_mm_s=0.0, progress=None):
        self.calls.append(("ramp_to", target_rad, speed_mm_s, progress))
        return "ramp"

    def open(self, speed_mm_s=None, *, progress=None):
        self.calls.append(("open", speed_mm_s, progress))
        return "actions-open"

    def close(self, speed_mm_s=None, *, progress=None):
        self.calls.append(("close", speed_mm_s, progress))
        return "actions-close"

    def grasp(self, force_n=None, hold_s=0.0, *, progress=None):
        self.calls.append(("grasp", force_n, hold_s, progress))
        return "actions-grasp"


class _FakeCanNew:
    def __init__(self):
        self.poll_calls = []

    def poll(self, timeout_s=0.0):
        self.poll_calls.append(timeout_s)
        return True


class FakeLiteGripNew:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._can = _FakeCanNew()
        self._io_lock = threading.RLock()
        self._actions = _FakeActionsNew()
        self._send_calls = []
        self.config = SimpleNamespace(pos_closed_rad=0.0, pos_open_rad=0.0)
        self.enabled = False

    def _send_mit_frame(self, q, kp, kd, dq=0.0, tau=0.0):
        self._send_calls.append((q, kp, kd, dq, tau))
        return True

    def get_state(self, wait=True):
        return SimpleNamespace(position_mm=42.5, fresh=True)

    def open(self, speed_mm_s=None):
        return ("sdk-open", speed_mm_s)

    def close(self, speed_mm_s=None):
        return ("sdk-close", speed_mm_s)

    def grasp(self, force_n=None, hold_s=0.0):
        return ("sdk-grasp", force_n, hold_s)

    def enable(self):
        self.enabled = True
        return "enabled"

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class _FakeActionsOld:
    def __init__(self):
        self.config = SimpleNamespace(speed_mm_s=50.0, grasp_speed_mm_s=50.0)
        self.calls = []

    def open(self, speed_mm_s=None, *, progress=None):
        self.calls.append(("open", speed_mm_s, progress))
        return "old-actions-open"

    def grasp(self, force_n=None, hold_s=0.0, *, progress=None):
        self.calls.append(("grasp", force_n, hold_s, progress))
        return "old-actions-grasp"


class FakeLiteGripOld:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._actions = _FakeActionsOld()
        self._send_calls = []
        self._poll_calls = []
        self._open_calls = []
        self._grasp_calls = []

    @property
    def actions(self):
        return self._actions

    def send_mit_frame(self, q, kp, kd, dq=0.0, tau=0.0):
        self._send_calls.append((q, kp, kd, dq, tau))
        return True

    def poll(self, timeout_s=0.0):
        self._poll_calls.append(timeout_s)
        return True

    def get_position(self):
        return 33.3

    def open(self, *args, **kwargs):
        self._open_calls.append((args, kwargs))
        return "old-open"

    def grasp(self, force_n=None, hold_s=0.0, *, progress=None):
        self._grasp_calls.append((force_n, hold_s, progress))
        return "old-grasp"

    def enable(self):
        return "old-enabled"

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def _load_compat(sdk_cls):
    fake = types.ModuleType("litegrip")
    fake.LiteGrip = sdk_cls
    fake.LiteGripError = FakeLiteGripError
    saved = sys.modules.get("litegrip")
    sys.modules["litegrip"] = fake
    try:
        spec = importlib.util.spec_from_file_location(
            "litegrip_compat_under_test", COMPAT_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if saved is None:
            sys.modules.pop("litegrip", None)
        else:
            sys.modules["litegrip"] = saved


class NewSdkCompatTests(unittest.TestCase):
    def setUp(self):
        self.mod = _load_compat(FakeLiteGripNew)
        self.grip = self.mod.LiteGrip(channel="can1", can_id=0x08,
                                      disable_on_disconnect=False)

    def test_constructor_defaults_and_forwarding(self):
        self.assertEqual(self.grip.kwargs["channel"], "can1")
        self.assertEqual(self.grip.kwargs["can_id"], 0x08)
        self.assertNotIn("mst_id", self.grip.kwargs)
        self.assertFalse(self.grip.kwargs["disable_on_disconnect"])

    def test_constructor_passes_explicit_mst_id(self):
        g = self.mod.LiteGrip(channel="can1", mst_id=0x18)
        self.assertEqual(g.kwargs["mst_id"], 0x18)

    def test_send_mit_frame_uses_private_entry(self):
        self.assertTrue(self.grip.send_mit_frame(1.0, 10.0, 2.0, tau=0.3))
        self.assertEqual(self.grip._sdk._send_calls,
                         [(1.0, 10.0, 2.0, 0.0, 0.3)])

    def test_poll_uses_can_layer(self):
        self.assertTrue(self.grip.poll(timeout_s=0.25))
        self.assertEqual(self.grip._sdk._can.poll_calls, [0.25])

    def test_actions_exposes_private_engine(self):
        self.grip.actions.config.speed_mm_s = 40.0
        self.grip.actions.config.grasp_speed_mm_s = 40.0
        self.assertEqual(self.grip.actions.config.speed_mm_s, 40.0)
        self.assertEqual(self.grip.actions.ramp_to(1.0, speed_mm_s=40.0),
                         "ramp")

    def test_get_position_maps_state_mm(self):
        self.assertEqual(self.grip.get_position(), 42.5)

    def test_open_accepts_legacy_force_n(self):
        self.assertEqual(self.grip.open(force_n=25.0), ("sdk-open", None))
        self.assertEqual(self.grip.open(force_n=25.0),
                         self.grip._sdk.open())

    def test_open_progress_routes_to_actions(self):
        seen = []
        self.assertEqual(self.grip.open(progress=seen.append),
                         "actions-open")
        self.assertEqual(self.grip._sdk._actions.calls[-1],
                         ("open", None, seen.append))

    def test_grasp_progress_routes_to_actions(self):
        cb = lambda p: None  # noqa: E731
        self.assertEqual(self.grip.grasp(force_n=10.0, hold_s=2.0,
                                         progress=cb), "actions-grasp")
        self.assertEqual(self.grip._sdk._actions.calls[-1],
                         ("grasp", 10.0, 2.0, cb))

    def test_grasp_without_progress_uses_top_level(self):
        self.assertEqual(self.grip.grasp(force_n=10.0, hold_s=2.0),
                         ("sdk-grasp", 10.0, 2.0))

    def test_other_attributes_forward(self):
        self.assertEqual(self.grip.enable(), "enabled")
        self.grip.some_setting = 7
        self.assertEqual(self.grip._sdk.some_setting, 7)
        with self.grip as entered:
            self.assertIs(entered, self.grip)


class OldSdkCompatTests(unittest.TestCase):
    def setUp(self):
        self.mod = _load_compat(FakeLiteGripOld)
        self.grip = self.mod.LiteGrip(channel="can0")

    def test_public_entries_win_when_present(self):
        self.assertTrue(self.grip.send_mit_frame(1.0, 2.0, 3.0))
        self.assertTrue(self.grip.poll())
        self.assertEqual(self.grip.get_position(), 33.3)
        self.assertIs(self.grip.actions, self.grip._sdk._actions)
        self.assertEqual(self.grip.open(force_n=25.0), "old-open")
        self.assertEqual(self.grip._sdk._open_calls, [((), {})])
        self.assertEqual(self.grip.grasp(force_n=10.0, hold_s=1.0),
                         "old-grasp")
        self.assertEqual(self.grip._sdk._grasp_calls, [(10.0, 1.0, None)])

    def test_error_is_exposed(self):
        self.assertIs(self.mod.LiteGripError, FakeLiteGripError)


if __name__ == "__main__":
    unittest.main()

"""Run one real pick-and-place and record what the arm's joints actually do.

The serial port is exclusive, so a second program cannot watch the arm while the
pipeline drives it.  This script therefore wraps the pipeline: it patches the
two motion entry points the pipeline uses, samples every joint's state at 50 Hz
for the whole cycle, and writes the trace plus a per-phase summary.

    ~/.venvs/graspnet/bin/python pick_log.py --execute --loop --max-cycles 1

Everything after the script name is passed straight to real_pick_anygrasp.py.
The trace lands in /tmp/pick_jitter.npz; the summary is printed at the end.

How to read the summary:

* ``flips`` -- how often that joint's velocity changed sign inside one move.
  A joint that is not meant to move, flipping dozens of times, is a limit
  cycle (the servo hunting around the setpoint) -- that is "shiver".
* ``moving%`` -- fraction of the phase spent with |dq| above a small floor.
  Near 0 between moves is the start/stop pattern, which is expected and is not
  the same thing as shivering.
* ``peak`` -- the fastest that joint went in the phase.  If a joint that should
  hold still has a peak of the same order as the moving joints, the pose is
  distributing motion where it should not be.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from litearm_paths import add_root, add_sdk_paths  # noqa: E402

add_root()
add_sdk_paths(litearm=True)

import threading
import time

import numpy as np

import litearm as pa
import real_pick_anygrasp as rp

RATE_HZ = 50.0
_TRACE: list[tuple[float, np.ndarray, np.ndarray, int]] = []
_LABELS: list[str] = []
_ARM = {"arm": None}
_STOP = threading.Event()
_LABEL = {"i": 0}


def _current_label(name: str | None = None) -> int:
    """Index of the phase label, appending *name* when it is new."""
    if name is not None:
        if _LABELS and _LABELS[-1] == name:
            return len(_LABELS) - 1
        _LABELS.append(name)
        _LABEL["i"] = len(_LABELS) - 1
    return _LABEL["i"]


def _sampler() -> None:
    while not _STOP.is_set():
        arm = _ARM["arm"]
        if arm is not None:
            try:
                st = arm.get_state(refresh=False).value
                _TRACE.append((time.time(), np.asarray(st.q, float),
                               np.asarray(st.dq, float), _LABEL["i"]))
            except Exception:  # noqa: BLE001 - a dropped read is not fatal
                pass
        time.sleep(1.0 / RATE_HZ)


def _install() -> None:
    """Wrap the pipeline's motion helpers and the arm's own move calls."""
    orig_cart, orig_home = rp.move_cart, rp.move_home
    orig_l, orig_j = pa.Arm.move_l, pa.Arm.movej

    def move_cart(arm, pose, speed, label):
        _ARM["arm"] = arm
        _current_label(f"{label} @{speed:g}")
        return orig_cart(arm, pose, speed, label)

    def move_home(arm, home_q, speed):
        _ARM["arm"] = arm
        _current_label(f"home @{speed:g}")
        return orig_home(arm, home_q, speed)

    def move_l(self, pose, speed=1.0, wait=True):
        _ARM["arm"] = self
        if not _LABELS:
            _current_label("move_l")
        return orig_l(self, pose, speed, wait)

    def movej(self, q, speed=1.0):
        _ARM["arm"] = self
        if not _LABELS:
            _current_label("movej")
        return orig_j(self, q, speed)

    rp.move_cart, rp.move_home = move_cart, move_home
    pa.Arm.move_l, pa.Arm.movej = move_l, movej


def _summary() -> None:
    if not _TRACE:
        print("\nno samples -- the arm never connected?")
        return
    t = np.array([r[0] for r in _TRACE])
    q = np.array([r[1] for r in _TRACE])
    dq = np.array([r[2] for r in _TRACE])
    lab = np.array([r[3] for r in _TRACE])
    t -= t[0]
    np.savez("/tmp/pick_jitter.npz", t=t, q=q, dq=dq, label=lab,
             labels=np.array(_LABELS))

    print(f"\n=== joint trace: {len(t)} samples over {t[-1]:.1f} s ===")
    for k, name in enumerate(_LABELS):
        m = lab == k
        if not m.any():
            continue
        seg_t, seg = t[m], dq[m]
        print(f"\n-- {name}   {seg_t[-1] - seg_t[0]:.2f} s, {int(m.sum())} samples")
        print(f"   {'joint':>5}{'peak|dq|':>10}{'flips':>7}{'moving%':>9}"
              f"{'dq step std':>13}")
        for j in range(seg.shape[1]):
            v = seg[:, j]
            flips = int((np.diff(np.sign(np.where(np.abs(v) < 1e-3, 0, v)))
                         != 0).sum())
            moving = 100.0 * float(np.mean(np.abs(v) > 1e-3))
            jit = float(np.std(np.diff(v))) if v.size > 2 else 0.0
            print(f"   {j + 1:>5}{np.abs(v).max():>10.3f}{flips:>7}"
                  f"{moving:>8.0f}%{jit:>13.3f}")
    print("\nraw trace -> /tmp/pick_jitter.npz")


def main() -> None:
    _install()
    th = threading.Thread(target=_sampler, daemon=True)
    th.start()
    try:
        rp.main()
    finally:
        _STOP.set()
        th.join(timeout=1.0)
        _summary()


if __name__ == "__main__":
    main()

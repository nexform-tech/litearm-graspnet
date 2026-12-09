"""Exercise ONLY the gripper: close/open cycles, no arm, no camera.

What went wrong
---------------
``grasp(force_n, hold_s)`` ends by holding the closing force and — when the
hold time expires normally — **returns without releasing it** (actions.py
``_hold_force``: the last frame it sends is ``kp=kd=0, tau=+2 Nm``).  That frame
stays active on the drive, so the next cycle starts with ~20 N of closing
torque already applied against it:

    close #1 (fresh, nothing residual)  79.5 -> 0.20 mm   ok
    open(25 N)                          fights the 20 N, takes 9 s
    close #2 (20 N vs the residual)     79.5 -> 79.5 mm   10 cycles, stalled
    close #3                            same

The fix is one call: ``LiteGrip.stop()`` — the SDK's public zero-torque frame —
**after** every ``open()``.  Not after ``grasp()``: at that moment the object is
in the jaws, and going limp would drop it.  After ``open()`` the object has
just been released, so a limp gripper costs nothing and leaves the drive clean
for the next cycle.

This script reproduces the failure and the fix, with the numbers:

    # the fix (default): open -> stop, then grasp -> open -> stop, 3 times
    ~/.venvs/graspnet/bin/python grip_cycle_test.py

    # the old behaviour, for comparison
    ~/.venvs/graspnet/bin/python grip_cycle_test.py --baseline

It uses the pipeline's own constants, so the forces and speeds are the real
ones.  Nothing here touches the arm or the camera.  Closing on air ends on the
closed stop, which is loud and fast -- expected, nothing is between the pads.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from litearm_paths import add_root

HOME = add_root()

import real_pick_anygrasp as rp  # noqa: E402


def state_of(result, grip) -> dict:
    """The numbers inside a MoveResult/GraspResult, as a plain dict."""
    st = getattr(result, "state", None)
    d = {
        "ok": bool(getattr(result, "ok", False)),
        "reached": bool(getattr(result, "reached", False)),
        "stalled": bool(getattr(result, "stalled", False)),
        "cycles": getattr(result, "cycles", None),
    }
    for name in ("position_mm", "torque_nm", "force_n"):
        v = getattr(st, name, None) if st is not None else None
        d[name] = float(v) if v is not None else None
    if d["position_mm"] is None:
        d["position_mm"] = float(grip.get_position())
    return d


def line(tag: str, d: dict, seconds: float) -> str:
    pos, tau, frc = d.get("position_mm"), d.get("torque_nm"), d.get("force_n")

    def fmt(v, spec, unit):
        return f"{v:{spec}}{unit}" if v is not None else "n/a"

    return (f"{tag:<20}"
            f" ok={d['ok']!s:<5} reached={d['reached']!s:<5} "
            f"stalled={d['stalled']!s:<5} "
            f"pos={fmt(pos, '6.2f', ' mm')}  tau={fmt(tau, '+6.3f', ' Nm')}  "
            f"F={fmt(frc, '+6.2f', ' N')}  "
            f"cycles={str(d['cycles']):<4} {seconds:5.2f} s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--force", type=float, default=20.0,
                    help="grasp closing force (N), same default as the pipeline")
    ap.add_argument("--hold-s", type=float, default=2.0)
    ap.add_argument("--can-channel", default="can0")
    ap.add_argument("--can-id", type=lambda v: int(v, 0), default=0x08)
    ap.add_argument("--baseline", action="store_true",
                    help="old behaviour: no zero-torque frame after open()")
    ap.add_argument("--out", default="/tmp/grip_cycle_test.json")
    args = ap.parse_args()

    setup = argparse.Namespace(can_channel=args.can_channel,
                               can_id=args.can_id, open_mm=rp.WORK_STROKE_MM)
    print(f"jaw speed {rp.GRIP_SPEED_MM_S:.0f} mm/s   open force "
          f"{rp.OPEN_FORCE_N:.0f} N   close force {args.force:.0f} N   "
          f"hold {args.hold_s:.1f} s   "
          f"release after open: {'NO (baseline)' if args.baseline else 'yes'}")
    grip = rp.setup_gripper(setup)
    if grip is None:
        raise SystemExit("gripper unavailable -- check can0 and the calibration")

    rows = []

    def rec(tag, result, seconds):
        d = state_of(result, grip)
        d.update(step=tag, seconds=round(seconds, 3))
        rows.append(d)
        print("  " + line(tag, d, seconds))
        return d

    def zero_torque(tag):
        """``LiteGrip.stop()``: one zero-torque frame, motor stays enabled."""
        t0 = time.time()
        grip.stop()
        pos = float(grip.get_position())
        d = {"ok": True, "reached": False, "stalled": False, "cycles": None,
             "position_mm": pos, "torque_nm": 0.0, "force_n": 0.0,
             "step": tag, "seconds": round(time.time() - t0, 3)}
        rows.append(d)
        print("  " + line(tag, d, d["seconds"]))
        return d

    # Leave the drive clean before the first close.
    if not args.baseline:
        print("\n[prep] zero-torque before the first grasp")
        zero_torque("stop")

    for k in range(1, args.cycles + 1):
        print(f"\n[cycle {k}]")
        t0 = time.time()
        r = grip.grasp(force_n=args.force, hold_s=args.hold_s)
        g = rec("grasp 20 N", r, time.time() - t0)
        print(f"  -> closed {79.5 - (g['position_mm'] or 0):.1f} mm "
              f"({'NO TRAVEL' if g['stalled'] and (g['position_mm'] or 0) > 70 else 'closed'})")

        t0 = time.time()
        r = grip.open(force_n=rp.OPEN_FORCE_N)
        rec(f"open {rp.OPEN_FORCE_N:.0f} N", r, time.time() - t0)

        if not args.baseline:
            zero_torque("stop (zero torque)")

    print("\n=== summary ===")
    print(f"{'step':<22}{'ok':>6}{'reached':>9}{'stalled':>9}"
          f"{'pos mm':>9}{'tau Nm':>9}{'F N':>8}{'s':>7}")
    for d in rows:
        print(f"{d['step']:<22}{d['ok']!s:>6}{d['reached']!s:>9}"
              f"{d['stalled']!s:>9}{(d['position_mm'] or 0):9.2f}"
              f"{(d['torque_nm'] or 0):+9.3f}{(d['force_n'] or 0):+8.2f}"
              f"{d['seconds']:7.2f}")
    Path(args.out).write_text(json.dumps(rows, indent=1))
    print(f"\nraw numbers -> {args.out}")

    grip.open(force_n=rp.OPEN_FORCE_N)
    grip.stop()


if __name__ == "__main__":
    main()

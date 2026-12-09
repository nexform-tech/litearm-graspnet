"""Frame-by-frame trace of two grasps: what does the second one actually do?

Symptom: the first ``grasp()`` after startup closes normally; every later one
reports ``stalled`` with the jaws still at their opening, while the operator
hears the jaws slam and buzz.  Position ramps (``ramp_to``) work fine, and the
position feedback tracks the command, so the fault is inside the force-budgeted
move itself.

This runs two grasps in a row and prints, every 50 ms, the commanded position,
the measured position and the torque, for both the approach and the hold phase.

    ~/.venvs/graspnet/bin/python grip_grasp_trace.py

It closes on AIR (nothing between the jaws), which drives them into the closed
stop -- that is the condition this rig has already been through several times,
and it is what the trace is meant to show.  Keep the run to two grasps.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from litearm_paths import add_root

HOME = add_root()

import real_pick_anygrasp as rp  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", type=float, default=20.0)
    ap.add_argument("--hold-s", type=float, default=1.0)
    ap.add_argument("--can-channel", default="can0")
    ap.add_argument("--can-id", type=lambda v: int(v, 0), default=0x08)
    args = ap.parse_args()

    setup = argparse.Namespace(can_channel=args.can_channel,
                               can_id=args.can_id, open_mm=rp.WORK_STROKE_MM)
    grip = rp.setup_gripper(setup)
    if grip is None:
        raise SystemExit("gripper unavailable")
    cfg = grip.config

    def mm(rad: float) -> float:
        return (float(cfg.pos_closed_rad) - float(rad)) * float(cfg.rad_to_mm)

    for k, reset in ((1, None), (2, "refresh"), (3, "disable/enable")):
        if reset == "refresh":
            print("\n--- refresh_status() before the grasp ---")
            grip.refresh_status()
        elif reset == "disable/enable":
            print("\n--- disable() / enable() before the grasp ---")
            grip.disable()
            grip.enable()
        print(f"\n=== grasp #{k} (reset: {reset or 'none'}) ===")
        before = grip.get_position()
        print(f"  jaws start at {before:.1f} mm")
        n = [0]
        seen = []

        def cb(p) -> None:
            n[0] += 1
            seen.append((p.phase, mm(p.cmd_rad), mm(p.pos_rad), p.torque_nm))
            if n[0] % 10 == 0:            # every 10 frames = 50 ms
                print(f"   {p.phase:<9} frame {n[0]:5d}   "
                      f"cmd {mm(p.cmd_rad):6.1f} mm   "
                      f"measured {mm(p.pos_rad):6.1f} mm   "
                      f"tau {p.torque_nm:+6.3f}")

        r = grip.grasp(force_n=args.force, hold_s=args.hold_s, progress=cb)
        st = r.state if getattr(r, "state", None) is not None else grip.get_state()
        print(f"  -> ok={r.ok} reached={r.reached} stalled={r.stalled} "
              f"cycles={r.cycles}  ended at {st.position_mm:.1f} mm  "
              f"tau {st.torque_nm:+.3f} Nm  ({n[0]} frames traced)")

        if seen:
            approach = [s for s in seen if s[0] == "approach"]
            if approach:
                cmd0, pos0 = approach[0][1], approach[0][2]
                cmdN, posN = approach[-1][1], approach[-1][2]
                print(f"  approach: cmd {cmd0:.1f} -> {cmdN:.1f} mm   "
                      f"measured {pos0:.1f} -> {posN:.1f} mm   "
                      f"(measured moved {posN - pos0:+.1f} mm)")

        grip.open(force_n=rp.OPEN_FORCE_N)
        print(f"  after open: {grip.get_position():.1f} mm")

    grip.stop()
    print("\nCompare the two 'approach' lines: the first should show the "
          "measured position following the command, the second is the one to "
          "look at.")


if __name__ == "__main__":
    main()

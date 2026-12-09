"""Bring a joint that sits outside its software limit back inside.

    ~/.venvs/graspnet/bin/python recover_joint_limits.py            # read only
    ~/.venvs/graspnet/bin/python recover_joint_limits.py --fix      # moves

WHY THIS EXISTS (2026-11-26): after a zero-g hand-guiding session -- the
calibration touches, the mount-face measurement -- a joint can be left a few
tenths of a degree PAST its limit: zero-g skips the firmware's limit latch, so
nothing stops the operator from parking it there.  The pipeline will then
refuse to move at all, by design, with

    joint 2 would go 0.4 deg OUTSIDE its limit ... nothing sent

``check_joint_path`` looks at the START pose too, so no ordinary move can get
out of this: every move begins outside.

WHAT IT DOES: reads the joints, and with ``--fix`` sends ONE ``movej_sync``
whose target is the current pose with every offending joint pushed 1.5 deg back
inside its limit -- nothing else changes.  Speed 20 %.  It never disables the
arm, never clears faults, never emergency-stops, and if the arm is faulted or
disabled it prints that and sends nothing.

    expected motion: the offending joint only, by at most a couple of degrees
    stop procedure : Ctrl+C, or the arm's own stop; nothing is being driven
    rollback       : none needed -- the move is 1-2 deg toward the middle
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from litearm_paths import add_root  # noqa: E402

add_root()
import real_pick_anygrasp_only as rp

MARGIN_DEG = 1.5
SPEED = 0.2


def report(q):
    bad = []
    print(f"  {'joint':5s} {'now (deg)':>10s} {'limit (deg)':>16s} {'margin (deg)':>13s}")
    for k, (lo, hi) in enumerate(rp.LIMITS):
        v = float(np.degrees(q[k]))          # the SDK reports radians
        lo_d, hi_d = np.degrees(lo), np.degrees(hi)
        m = min(v - lo_d, hi_d - v)
        flag = "  <-- OUTSIDE" if m < 0 else ""
        if m < 0:
            bad.append(k)
        print(f"  J{k + 1:<4d} {v:10.2f} {lo_d:7.1f}..{hi_d:6.1f} {m:13.2f}{flag}")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--fix", action="store_true",
                    help="send the one corrective movej_sync")
    ap.add_argument("--margin-deg", type=float, default=MARGIN_DEG)
    ap.add_argument("--speed", type=float, default=SPEED)
    args = ap.parse_args(argv)

    import litearm as pa
    arm = pa.Arm(port=args.port).connect()
    try:
        st = arm.get_state(refresh=True).value
        print(f"state: enabled={st.enabled} faulted={st.faulted} "
              f"fault={getattr(st, 'fault_detail', '')!r}")
        q = np.asarray(st.q, float)
        bad = report(q)
        if not bad:
            print("every joint is inside its limit -- nothing to do")
            return 0
        print(f"\n{len(bad)} joint(s) outside: "
              + ", ".join(f"J{k + 1}" for k in bad))
        target = q.copy()
        for k in bad:
            lo, hi = rp.LIMITS[k]
            m = np.radians(args.margin_deg)
            target[k] = float(np.clip(q[k], lo + m, hi - m))
        print("  target joints: " + "  ".join(
            f"J{k + 1} {np.degrees(target[k]):+.2f}" for k in bad))
        if not args.fix:
            print("\nread-only.  Re-run with --fix to send that one move.")
            return 0
        if st.faulted or not st.enabled:
            print("refusing to move: the arm is faulted or disabled")
            return 1
        delta = np.degrees(np.abs(target - q)).max()
        print(f"\n  sending movej_sync, speed {args.speed}, largest joint change "
              f"{delta:.2f} deg -- stand clear, keep the stop within reach")
        arm.movej_sync([float(v) for v in target], speed=args.speed)
        import time
        time.sleep(0.3)
        q2 = np.asarray(arm.get_state(refresh=True).value.q, float)
        print("after the move:")
        left = report(q2)
        if left:
            print("still outside -- re-run, or move it by hand in zero-g")
            return 1
        print("inside now; the pipeline's own moves will be accepted again")
        return 0
    finally:
        arm.close()


if __name__ == "__main__":
    raise SystemExit(main())

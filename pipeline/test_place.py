"""Drive ONLY the placement leg, from wherever the arm is standing.

    ~/.venvs/graspnet/bin/python test_place.py                 # dry run: plan only
    ~/.venvs/graspnet/bin/python test_place.py --execute        # move
    ~/.venvs/graspnet/bin/python test_place.py --execute --grip --home

Park the arm anywhere -- ideally where it would be just after the 100 mm lift
(holding nothing is fine) -- and this script performs exactly what
``real_pick_anygrasp_only.place_at_pose()`` does, with nothing else:

    1. J1 ONLY      q[0] = DROP_Q[0], every other joint frozen: the arm turns
                    like a turntable, the tool on an arc of constant radius and
                    constant height.
    2. the rest     movej_sync to DROP_Q, the joints recorded in
                    place_pose.json -- NOT solved by IK.

``DROP_Q`` is read from ``place_pose.json`` (``q_rad``), the configuration the
operator hand-parked the arm in when the drop point was recorded.  Using it as
a constant is the whole point of the design: the drop point never moves, so
its joints do not have to be re-solved every cycle, and re-solving is what
picked a J1=+100 deg branch on 2026-11-19 and sent the arm the long way round
into the camera mount.

Both legs are ``movej_sync`` and both are range-checked (the pipeline's own
``check_joint_path``) BEFORE anything moves; if a joint would leave its range
the script stops with the arm untouched.

What it does NOT do: no camera, no model, no grasp, no lift.  ``--grip`` opens
the jaws at the end, ``--home`` returns to the recorded home pose.  It never
disables or emergency-stops the arm.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from litearm_paths import add_root, add_sdk_paths  # noqa: E402

HOME_DIR = add_root()
add_sdk_paths(litearm=True)

import real_pick_anygrasp_only as rp            # noqa: E402
from scipy.spatial.transform import Rotation as Rot   # noqa: E402


def wrap(a: float) -> float:
    return float(np.arctan2(np.sin(a), np.cos(a)))


def tool_pose(arm):
    """The tool (grasp-face centre) pose, in the base frame."""
    return np.asarray(arm.get_tool_tcp().value[:6], float)


def show_pose(tag, p):
    print(f"      {tag:18s} xyz ({p[0]:+.4f},{p[1]:+.4f},{p[2]:+.4f})  "
          f"rpy ({p[3]:+.3f},{p[4]:+.3f},{p[5]:+.3f})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--place", default=str(HOME_DIR / "place_pose.json"))
    ap.add_argument("--home", default=str(HOME_DIR / "robot_home.json"))
    ap.add_argument("--speed", type=float, default=0.30,
                    help="movej_sync speed, fraction of the firmware limit "
                         "(same as the pipeline's --speed-place)")
    ap.add_argument("--execute", action="store_true",
                    help="actually move; without it the plan is printed only")
    ap.add_argument("--grip", action="store_true",
                    help="open the jaws at the end (needs the gripper)")
    ap.add_argument("--home-after", action="store_true",
                    help="movej_sync home after the release")
    args = ap.parse_args()

    place = json.loads(Path(args.place).read_text())
    drop_q = place.get("q_rad") or []
    if len(drop_q) != 7:
        print(f"{args.place} carries no q_rad[7] -- nothing to test")
        return 1
    DROP_Q = np.asarray(drop_q, float)
    recorded_tool = np.asarray(place["tool_pose"], float)

    print("[1/3] arm")
    import litearm as pa
    try:
        arm = pa.Arm(port=args.port).connect()
    except Exception as exc:            # noqa: BLE001
        print(f"      cannot open {args.port}: {type(exc).__name__}: {exc}")
        return 1
    try:
        st = arm.get_state(refresh=True).value
        print(f"      mode {st.mode_name}  enabled {st.enabled}  "
              f"faulted {st.faulted}")
        if st.faulted:
            print(f"      fault: {st.fault_detail}\n"
                  "      clear it first (reset() + clear_faults()); this "
                  "script will not move a faulted arm")
            return 1
        arm.set_tcp_offset(xyz=(0.0, 0.0, rp.TCP_GRASP_CENTRE))
        q_now = np.asarray(st.q, float)
        now = tool_pose(arm)

        print("\n[2/3] plan")
        show_pose("arm now (tool)", now)
        show_pose("recorded drop", recorded_tool)
        print(f"      recorded drop joints {np.round(np.degrees(DROP_Q), 1)} deg")
        print(f"      arm joints now      {np.round(np.degrees(q_now), 1)} deg")
        m, k = rp._joint_margin(DROP_Q)
        print(f"      DROP_Q margin {m:.2f} rad (J{k + 1})   "
              f"|DROP_Q - now| = {np.linalg.norm(DROP_Q - q_now):.2f} rad")
        swing = wrap(DROP_Q[0] - q_now[0])
        print(f"      J1 swing {np.degrees(swing):+.1f} deg "
              f"(J1 {np.degrees(q_now[0]):+.1f} -> {np.degrees(DROP_Q[0]):+.1f})")
        if abs(np.degrees(swing)) > 90.0:
            print("      WARNING that is a long way round the base -- stand "
                  "clear of the camera mount")
        for k2 in range(7):
            print(f"        J{k2 + 1}: now {np.degrees(q_now[k2]):+7.1f} deg  ->  "
                  f"target {np.degrees(DROP_Q[k2]):+7.1f} deg   "
                  f"(moves {np.degrees(DROP_Q[k2] - q_now[k2]):+7.1f})")

        # The pipeline's own range check, before anything moves.
        print("\n      path check (nothing has moved yet):")
        q_j1 = q_now.copy()
        q_j1[0] = DROP_Q[0]
        try:
            rp.check_joint_path(arm, q_j1, "leg 1: J1 only")
            rp.check_joint_path(arm, DROP_Q, "leg 2: the other six joints")
        except RuntimeError as exc:
            print(f"      REFUSED: {exc}")
            return 1

        if not args.execute:
            print("\n      dry run -- nothing moved.  Add --execute to run it.")
            return 0

        print("\n[3/3] move")
        print("      leg 1: J1 only")
        rp.move_joint(arm, q_j1, args.speed, "leg 1: J1 only")
        show_pose("after leg 1", tool_pose(arm))

        print("      leg 2: the other six joints (movej_sync to DROP_Q)")
        rp.move_joint(arm, DROP_Q, args.speed, "leg 2: to the drop joints")
        here = tool_pose(arm)
        show_pose("at the drop", here)
        d = here[:3] - recorded_tool[:3]
        print(f"      error against the recorded drop pose: "
              f"({d[0] * 1000:+.1f},{d[1] * 1000:+.1f},{d[2] * 1000:+.1f}) mm")

        if args.grip:
            from litearm_paths import litegrip_src
            _p = litegrip_src()
            if _p is not None and str(_p) not in sys.path:
                sys.path.insert(0, str(_p))
            try:
                from litegrip_compat import LiteGrip
                grip = LiteGrip(channel="can0", can_id=0x08)
                grip.connect()
                grip.load_calibration()
                grip.enable()
                grip.open()
                print(f"      jaws opened: {grip.get_position():.1f} mm")
                grip.disconnect()
            except Exception as exc:    # noqa: BLE001
                print(f"      gripper: {type(exc).__name__}: {exc}")

        if args.home_after:
            home = np.asarray(json.loads(Path(args.home).read_text())["q_rad"],
                              float)
            print("      returning home")
            rp.move_joint(arm, home, args.speed, "home")
        else:
            print("      the arm is left AT THE DROP POSE (no --home-after)")
        return 0
    finally:
        arm.close()


if __name__ == "__main__":
    raise SystemExit(main())

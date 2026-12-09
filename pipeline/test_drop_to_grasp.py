"""Drive ONLY the leg "wherever the arm stands -> the next pre-grasp".

    ~/.venvs/graspnet/bin/python test_drop_to_grasp.py                  # plan only
    ~/.venvs/graspnet/bin/python test_drop_to_grasp.py --execute --speed 0.10

This exists to answer one question: after a place, the arm stands at the DROP
pose -- can it go straight to the next pre-grasp, without the trip home?  The
pipeline currently always returns home first, and the comment in
``place_at_pose`` says why: the drop pose leaves a wrist joint 1-1.5 deg from
its stop, and a joint-space line from there was never checked.

What it does, in order, and it stops at the first thing that is wrong:

    1. reads the arm -- joints, mode, and how close the current pose is to a
       limit (nothing moves);
    2. takes one frame with the arm EXACTLY where it is, runs the same object
       detection the pipeline uses, and prints what is on the paper;
    3. runs AnyGrasp + the pipeline's own ``select_grasp`` -- whose "closest to
       where the arm stands now" rule now uses the DROP pose as the reference,
       which is the whole point of the test -- and prints the chosen grasp,
       the pre-grasp joints, the per-joint travel, and the path margins from
       ``check_joint_path`` (still nothing moves);
    4. only with ``--execute``: one ``movej_sync`` to the pre-grasp, at
       ``--speed`` (default 0.10).  No descent, no grasp, no place, no home.

``--goto-drop`` inserts, before step 1's inspection, ONE ``movej_sync`` to the
joints recorded in ``place_pose.json`` -- so the test starts from the pose the
question is actually about.  That move happens even without ``--execute``:
asking to go there is the request to move.

It never disables or emergency-stops the arm.  ``check_joint_path`` only
guards joint LIMITS -- a legal path can still sweep the arm through the camera
mount (2026-11-18), so the first run should be slow, with the operator standing
at the emergency stop.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from litearm_paths import add_root, add_sdk_paths  # noqa: E402

HOME_DIR = add_root()
add_sdk_paths(litearm=True)

import real_pick_anygrasp_only as rp            # noqa: E402
from anygrasp_client import AnyGraspClient      # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ip", default="192.168.31.64")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--home", default=str(HOME_DIR / "robot_home.json"))
    ap.add_argument("--place", default=str(HOME_DIR / "place_pose.json"))
    ap.add_argument("--min-margin", type=float, default=0.15,
                    help="required joint margin (rad), as in the pipeline")
    ap.add_argument("--speed", type=float, default=0.10,
                    help="movej_sync speed for the test leg")
    ap.add_argument("--execute", action="store_true",
                    help="actually move; without it the plan is printed only")
    ap.add_argument("--goto-drop", action="store_true",
                    help="FIRST drive to the joints recorded in --place "
                         "(movej_sync at --speed), then continue.  This one "
                         "moves even without --execute: asking for it is the "
                         "request to move")
    args = ap.parse_args()

    print("[1/4] arm")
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
                  "      clear it first; this script will not move a faulted arm")
            return 1
        q_now = np.asarray(st.q, float)
        place = json.loads(Path(args.place).read_text())
        drop_q = np.asarray(place["q_rad"], float)
        if args.goto_drop:
            print(f"\n      goto the recorded drop joints, speed {args.speed}")
            print(f"      target {np.round(np.degrees(drop_q), 1)} deg")
            try:
                rp.move_joint(arm, drop_q, args.speed, "goto the drop pose")
            except RuntimeError as exc:
                print(f"      REFUSED: {exc}")
                return 1
            q_now = np.asarray(arm.get_state(refresh=True).value.q, float)
            print(f"      now     {np.round(np.degrees(q_now), 1)} deg")
        m, k = rp._joint_margin(q_now)
        print(f"      joints now {np.round(np.degrees(q_now), 1)} deg")
        print(f"      this pose: tightest is J{k + 1} at "
              f"{np.degrees(m):+.1f} deg from its limit")

        print("\n[2/4] one frame, arm exactly where it is")
        arm.set_tcp_offset(xyz=(0.0, 0.0, rp.TCP_GRASP_CENTRE))
        geom = rp.gripper_line(arm)     # geometry of the arm AS IT IS NOW
        scene = rp.look(geom)
        rp.report_scene(scene, dump=True)
        blobs = rp.pickable_blobs(scene, geom)
        print(f"      pickable objects on the white area: {len(blobs)}")
        for b in blobs[:6]:
            print(f"        ({b['center'][0]:+.3f},{b['center'][1]:+.3f})"
                  f"  {b['area']} px")
        if not blobs:
            print("      nothing to pick -- stopping here")
            return 0

        print("\n[3/4] AnyGrasp + selection (still no motion)")
        client = AnyGraspClient(args.ip)
        client.wait_ready(10)
        cands = rp.detect_candidates(client, scene, blobs)
        if not cands:
            print("      no candidates -- stopping here")
            return 0
        home_q = np.asarray(
            json.loads(Path(args.home).read_text())["q_rad"], float)
        sel = SimpleNamespace(min_margin=args.min_margin)
        chosen, _ = rp.select_grasp(arm, sel, scene, cands, home_q,
                                    drop_q=drop_q)
        if chosen is None:
            print("      no candidate survived -- stopping here")
            return 0

        q_pre = np.asarray(chosen["q_pre"], float)
        print(f"\n      chosen grasp at ({chosen['pos'][0]:+.3f},"
              f"{chosen['pos'][1]:+.3f})  width {chosen['width'] * 1000:.1f} mm"
              f"  margin {chosen['margin']:.2f} rad")
        print(f"      pre-grasp joints {np.round(np.degrees(q_pre), 1)} deg")
        print("      travel from where the arm stands now:")
        for j in range(7):
            print(f"        J{j + 1}: {np.degrees(q_now[j]):+7.1f} -> "
                  f"{np.degrees(q_pre[j]):+7.1f}  "
                  f"({np.degrees(q_pre[j] - q_now[j]):+7.1f} deg)")
        print(f"      |q_pre - q_now| = {np.linalg.norm(q_pre - q_now):.2f} rad")

        print("\n      path check (nothing has moved yet):")
        try:
            rp.check_joint_path(arm, q_pre, "drop -> pre-grasp")
        except RuntimeError as exc:
            print(f"      REFUSED: {exc}")
            return 1

        if not args.execute:
            print("\n[4/4] dry run -- nothing moved.  Add --execute to drive it.")
            return 0
        print(f"\n[4/4] movej_sync to the pre-grasp, speed {args.speed}")
        rp.move_joint(arm, q_pre, args.speed, "drop -> pre-grasp")
        t = np.asarray(arm.get_tool_tcp().value, float)
        print(f"      arrived: tool {np.round(t[:3], 4)}")
        print("      the arm is left AT THE PRE-GRASP "
              "(no descent, no grasp, no place, no home)")
        return 0
    finally:
        rp.camera_close()
        arm.close()


if __name__ == "__main__":
    raise SystemExit(main())

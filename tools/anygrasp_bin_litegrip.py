"""AnyGrasp pick-and-drop into the black bin (MuJoCo).

Pipeline, repeated once per object:

    stack_cam RGB-D
     -> detect the black bin (centre + rim height)
     -> AnyGrasp candidates, already ranked by score
     -> walk the ranking, take the first candidate that passes width, workspace,
        bin-footprint, IK and 50-waypoint path checks
     -> pick, lift, move above the bin centre, release, retreat
     -> re-render for the next object

The gripper is never lowered into the bin: the fingers reach 46.5 mm below the
grasp-centre site, so the release pose keeps the fingertips 15 mm above the rim.

    python anygrasp_bin_litegrip.py --hold
"""
import argparse
import atexit
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

from anygrasp_client import (AnyGraspClient, quat_wxyz_to_R,
                             topdown_tcp_pose)
from block_vision import detect_bin
from graspnet_infer import render_rgbd
from litearm_mujoco import MujocoArm
from litegrip_gripper import LiteGripGripper

SCENE = Path.home() / "litearm-mujoco/src/litearm_mujoco/assets/scene_litegrip.xml"
APPROACH_CLEARANCE = 0.12
SEED = [0.0, -0.5, 0.0, -1.0, 0.0, 0.3, 0.0]
OBSERVE = [0.0, -0.3, 0.0, -0.6, 0.0, 0.2, 0.0]
NUM_WAYPOINTS = 50

# Measured on scene_litegrip.xml: lowest finger vertex relative to the
# grasp_center site, with the fingers fully open.
FINGER_BELOW_SITE = 0.0465
PLACE_RIM_CLEARANCE = 0.015   # fingertips above the bin rim at release
SITE_Z_RANGE = (0.055, 0.080)  # keeps the fingers off the table
FINGER_TABLE_CLEARANCE = 0.005  # reject grasps whose fingers touch the table

# Drop points inside the 160 x 160 mm cavity.  Dropping everything at the
# centre builds a tower that the descending fingers then plough through.
PLACE_OFFSETS = [(-0.035, -0.035), (0.035, -0.035),
                 (-0.035, 0.035), (0.035, 0.035)]


#: The camera and the stand that holds it are both obstacles.
CAMERA_BODIES = ("camera_mount", "camera_stand")


def camera_geoms(model) -> set[int]:
    bodies = set()
    for name in CAMERA_BODIES:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            bodies.add(bid)
    return {g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies}


def path_hits_camera(arm, configs) -> bool:
    """True if any joint configuration in *configs* puts the arm in contact
    with the camera.

    MuJoCo only reports contact when it actually happens, so every planned
    segment is sampled before the arm is allowed to move.  The elbow swings
    much wider than the wrist, so the whole chain is checked, not just the TCP.
    """
    model = arm._model
    data = arm._kin_data
    cam = camera_geoms(model)
    if not cam:
        return False
    for q in configs:
        data.qpos[:7] = q
        data.qpos[7] = data.qpos[8] = 0.0
        mujoco.mj_forward(model, data)
        for i in range(data.ncon):
            con = data.contact[i]
            if con.geom1 in cam or con.geom2 in cam:
                return True
    return False


def finger_tip_z(arm, q, width: float) -> float:
    """Lowest world z of the finger meshes at joint configuration *q*.

    The fingers reach 46.5 mm below the grasp centre, so a low grasp command
    puts them straight into the table.  This measures the real mesh, not a
    nominal offset, so a tilted wrist is accounted for too.
    """
    model, data = arm._model, arm._kin_data
    q_f = LiteGripGripper.STROKE - float(width) / 2.0
    data.qpos[:7] = q
    data.qpos[7] = data.qpos[8] = q_f
    mujoco.mj_forward(model, data)
    zmin = float("inf")
    for name in ("litegrip_slider1_vis", "litegrip_slider2_vis"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        mid = model.geom_dataid[gid]
        adr, num = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        verts = model.mesh_vert.reshape(-1, 3)[adr:adr + num]
        world = data.geom_xpos[gid] + verts @ data.geom_xmat[gid].reshape(3, 3).T
        zmin = min(zmin, float(world[:, 2].min()))
    return zmin


def joint_line(q0, q1, n: int = 30):
    """Sampled straight joint-space segment."""
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    return [q0 + (q1 - q0) * t for t in np.linspace(0.0, 1.0, n)]


def _finish(arm: MujocoArm, hold: bool) -> None:
    if hold and arm._viewer is not None:
        print("Viewer stays open. Close the window (or Ctrl+C) to exit.")
        try:
            while arm._viewer.is_running():
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
    arm.close()


def find_grasp(arm, candidates, bin_center, bin_clearance, max_width,
               open_margin, R_cv, cam_p):
    """Return the first candidate that survives every check."""
    reasons = {}
    chosen = None
    for i, cand in enumerate(candidates):
        width = float(cand["width_m"])
        if not (0.012 <= width <= max_width):
            reasons[i] = f"width {width * 1000:.1f} mm out of range"
            continue

        p7 = np.asarray(cand["pose7_cam"], dtype=float)
        p_base = R_cv @ p7[:3] + cam_p
        # Skip grasps inside the bin footprint: they are on the bin itself or
        # on an object that is already inside.
        if (abs(p_base[0] - bin_center[0]) < bin_clearance and
                abs(p_base[1] - bin_center[1]) < bin_clearance):
            reasons[i] = "inside the bin footprint"
            continue
        # 2 cm cubes get raw AnyGrasp heights around 0.006, so the lower
        # bound must sit just above the table, not at the cube centre.
        if not (0.005 <= p_base[2] <= 0.12):
            reasons[i] = f"z {p_base[2]:.3f} m out of range"
            continue

        pos = p_base.copy()
        pos[2] = float(np.clip(pos[2], *SITE_Z_RANGE))
        R_base = quat_wxyz_to_R(p7[3:])
        _, R_our = topdown_tcp_pose(
            pos, R_base[:, 1], ee_offset=0.0, closing_axis="x"
        )
        open_width = float(min(LiteGripGripper.MAX_WIDTH, width + open_margin))
        pre = pos - R_our[:, 2] * APPROACH_CLEARANCE

        q_pre, ok_pre = arm.ik(pre, R_our, SEED)
        if not ok_pre:
            reasons[i] = "pre-grasp IK failed"
            continue
        q_grasp, ok_grasp = arm.ik(pos, R_our, q_pre)
        if not ok_grasp:
            reasons[i] = "grasp IK failed"
            continue
        grasp_path = arm.plan_movel(q_pre, (pos, R_our))
        if len(grasp_path) < NUM_WAYPOINTS + 1:
            reasons[i] = f"grasp path stops at {len(grasp_path) - 1}"
            continue
        # The long fingers must clear the table at the grasp pose.
        if finger_tip_z(arm, q_grasp, open_width) < FINGER_TABLE_CLEARANCE:
            reasons[i] = "fingers would press the table"
            continue
        # Whole-chain camera check: the joint move to the pre-grasp pose and
        # the Cartesian descent both have to stay clear of the camera body.
        with arm._lock:
            q_now = arm._data.qpos[:7].copy()
        if path_hits_camera(arm, joint_line(q_now, q_pre) + grasp_path):
            reasons[i] = "path hits the camera"
            continue

        chosen = (i, pos, R_our, pre, q_pre, q_grasp, open_width)
        print(f"chosen #{i}: width={width * 1000:.1f} mm "
              f"grasp={np.round(pos, 3)}")
        break
    return chosen, reasons


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", default="192.168.31.64")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--hold", action="store_true",
                        help="keep the viewer open after the run")
    parser.add_argument("--objects", nargs="+",
                        default=["block_red", "block_green", "block_blue",
                                 "block_yellow"],
                        help="bodies used only for the final validation print")
    parser.add_argument("--max-picks", type=int, default=4)
    parser.add_argument("--max-attempts", type=int, default=8,
                        help="give up after this many pick attempts")
    parser.add_argument("--max-width", type=float, default=0.080,
                        help="candidate opening limit (LiteGrip work stroke)")
    parser.add_argument("--force", type=float, default=10.0,
                        help="contact-force target for the sim grasp (N)")
    parser.add_argument("--finger-kp", type=float, default=1000.0,
                        help="sim finger servo stiffness (N/m)")
    parser.add_argument("--open-margin", type=float, default=0.005)
    parser.add_argument("--bin-margin", type=float, default=0.10,
                        help="half size of the excluded bin footprint (m)")
    parser.add_argument("--camera", default="stack_cam")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    arm = MujocoArm(model_path=str(SCENE), render=not args.headless,
                    ee_site_name="grasp_center")
    # An exception anywhere below must still close the viewer, otherwise the
    # process stays alive with the window open after the traceback.
    atexit.register(arm.close)
    gripper = LiteGripGripper(arm, finger_kp=args.finger_kp)
    arm.start()
    gripper.open()
    arm.movej(OBSERVE, speed=0.4, settle_s=0.2)

    ids = {}
    for name in args.objects:
        bid = mujoco.mj_name2id(arm._model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise RuntimeError(f"body not found: {name!r}")
        ids[name] = bid

    client = AnyGraspClient(args.ip, timeout_s=30.0)
    client.wait_ready(30)

    placed = 0
    attempts = 0
    bin_center = np.zeros(3)
    rim_z = 0.0
    while placed < args.max_picks and attempts < args.max_attempts:
        attempts += 1
        # Back to the observe pose first: the arm must not shadow the bin or
        # appear in the frame we are about to analyse.
        arm.movej(OBSERVE, speed=0.4, settle_s=0.2)
        rgb, depth, K, R_cv, cam_p = render_rgbd(
            arm, width=args.width, height=args.height, camera_name=args.camera
        )
        bin_det = detect_bin(rgb, depth, K, R_cv, cam_p)
        if bin_det is None:
            print("bin not found in the camera image")
            break
        bin_center = bin_det["center_base"]
        rim_z = float(bin_det["rim_z"])
        print(f"[{attempts}] bin centre={np.round(bin_center, 4)} "
              f"rim={rim_z * 1000:.1f} mm floor={bin_det['floor_z'] * 1000:.1f} mm")

        # Remove the bin from the frame sent to AnyGrasp: zero depth makes the
        # points invalid, and a neutral colour stops the texture contributing.
        # The mask is dilated so antialiased rim pixels cannot leak through.
        mask = cv2.dilate(bin_det["mask"].astype(np.uint8),
                          np.ones((5, 5), np.uint8), iterations=1).astype(bool)
        rgb_for_ag = rgb.copy()
        depth_for_ag = depth.copy()
        rgb_for_ag[mask] = (190, 190, 190)
        depth_for_ag[mask] = 0.0
        depth_mm = np.clip(depth_for_ag * 1000.0, 0, 65535).astype(np.uint16)
        rgb_bgr = cv2.cvtColor(rgb_for_ag, cv2.COLOR_RGB2BGR)

        candidates = client.detect(rgb_bgr, depth_mm, K)
        print(f"[{attempts}] AnyGrasp candidates: {len(candidates)}")
        chosen, reasons = find_grasp(
            arm, candidates, bin_center, args.bin_margin,
            args.max_width, args.open_margin, R_cv, cam_p,
        )
        if chosen is None:
            print("no feasible candidate left")
            for i, reason in list(reasons.items())[:8]:
                print(f"  #{i}: {reason}")
            break

        (idx, pos, R_our, pre, q_pre, q_grasp, open_width) = chosen
        dx, dy = PLACE_OFFSETS[placed % len(PLACE_OFFSETS)]
        place_site = np.array([
            bin_center[0] + dx, bin_center[1] + dy,
            rim_z + FINGER_BELOW_SITE + PLACE_RIM_CLEARANCE,
        ])
        place_pre = place_site + np.array([0.0, 0.0, 0.10])

        q_place_pre, ok_pp = arm.ik(place_pre, R_our, q_grasp)
        q_place, ok_p = (arm.ik(place_site, R_our, q_place_pre)
                         if ok_pp else (None, False))
        if not (ok_pp and ok_p):
            print("place pose unreachable; skipping this object")
            continue
        place_path = arm.plan_movel(q_place_pre, (place_site, R_our))
        if path_hits_camera(arm, joint_line(q_grasp, q_place_pre) + place_path):
            print("place path hits the camera; skipping this object")
            continue

        # ---- pick -------------------------------------------------------
        arm.movej(q_pre, speed=0.4, settle_s=0.2)
        gripper.set_width(open_width)
        time.sleep(0.15)
        if not arm.movel((pos, R_our), speed=0.25, settle_s=0.2):
            print("descent failed")
            continue
        body_id = pick_body_id(arm, pos, R_our)
        result = gripper.grasp_force(args.force, body_id,
                                     open_width=open_width)
        print("force grasp:", {k: round(v, 4) for k, v in result.items()})
        time.sleep(0.2)

        held, force_after = probe_lift(arm, gripper, body_id, pos, R_our)
        if not held:
            print(f"object slipped on the 20 mm probe "
                  f"(force {force_after:.1f} N); re-grasping harder")
            arm.movel((pos, R_our), speed=0.10, settle_s=0.3)
            harder = min(20.0, args.force * 1.6)
            result = gripper.grasp_force(harder, body_id,
                                         open_width=open_width)
            print("force grasp (retry):",
                  {k: round(v, 4) for k, v in result.items()})
            time.sleep(0.2)
            held, force_after = probe_lift(arm, gripper, body_id, pos, R_our)
            if not held:
                print(f"still slipping at {force_after:.1f} N; skipping")
                continue

        if not arm.movel((pre, R_our), speed=0.18, settle_s=0.3):
            print("lift failed; releasing")
            gripper.open()
            time.sleep(0.4)
            continue

        # ---- move over the bin and release -------------------------------
        if not arm.movej(q_place_pre, speed=0.4, settle_s=0.2):
            print("move to place pre-pose failed; releasing")
            gripper.open()
            time.sleep(0.4)
            continue
        # The drop point only has to be above the 100 mm cavity, so a slightly
        # short descent is harmless; a strict 10 mm tolerance rejected it.
        # A longer settle here: at the higher speeds the arm is still ringing
        # when the settled-pose check runs, which is a false failure.
        if not arm.movel((place_site, R_our), speed=0.15, settle_s=0.5,
                         pos_tol=0.02):
            print("place descent failed; releasing above the bin")
            gripper.open()
            time.sleep(0.4)
            continue
        gripper.open()
        time.sleep(0.6)
        arm.movel((place_pre, R_our), speed=0.20, settle_s=0.2)
        time.sleep(0.2)

        placed += 1
        over, below = objects_in_bin(arm, ids, bin_center, rim_z)
        print(f"[{attempts}] placed {placed}; over the bin: {over}/{len(ids)}"
              f" (below the rim: {below})")

    over, below = objects_in_bin(arm, ids, bin_center, rim_z)
    with arm._lock:
        for name, bid in ids.items():
            print(f"  {name:14s} {np.round(arm._data.xpos[bid], 3)}")
    print(f"bin centre used: {np.round(bin_center, 3)}")
    print(f"over the bin: {over}/{len(ids)}, below the rim: {below}/{len(ids)}")
    print("入箱完成" if over == len(ids) else "未全部入箱")
    _finish(arm, args.hold)


def probe_lift(arm, gripper, body_id, pos, R_our, rise=0.02,
               min_force=2.0):
    """Lift *rise* metres and check the fingers still press on the object.

    Force only: the camera cannot see between the fingers, and the simulator's
    object pose is not something the real robot has.  ``contact_force`` is the
    simulation equivalent of the LiteGrip SDK's ``get_force()``; on hardware
    this becomes a threshold on the torque-derived force reading.
    """
    target = pos - R_our[:, 2] * rise
    arm.movel((target, R_our), speed=0.10, settle_s=0.3)
    force = gripper.contact_force(body_id)
    return force >= float(min_force), force


def pick_body_id(arm, pos, R_our):
    """Free-jointed body nearest to the grasp point.

    Only used to read the contact force in simulation; the real gripper
    measures force from motor torque and needs no body id.
    """
    model, data = arm._model, arm._data
    best, best_d = -1, 1e9
    with arm._lock:
        for bid in range(1, model.nbody):
            jnt = int(model.body_jntadr[bid])
            if model.body_jntnum[bid] < 1 or jnt < 0:
                continue
            if model.jnt_type[jnt] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            d = float(np.linalg.norm(data.xpos[bid][:2] - pos[:2]))
            if d < best_d:
                best, best_d = bid, d
    return best


def objects_in_bin(arm, ids, bin_center, rim_z):
    """Return (objects over the cavity, objects below the rim).

    Dropping every object at the same point stacks them, so the upper ones can
    sit above the rim while still being over the cavity.  Report both counts
    instead of hiding that behind one number.
    """
    over = below_rim = 0
    with arm._lock:
        for bid in ids.values():
            p = arm._data.xpos[bid]
            if abs(p[0] - bin_center[0]) < 0.06 and \
                    abs(p[1] - bin_center[1]) < 0.06:
                over += 1
                if p[2] < rim_z:
                    below_rim += 1
    return over, below_rim


if __name__ == "__main__":
    main()

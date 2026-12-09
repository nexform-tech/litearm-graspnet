"""AnyGrasp pick-and-place: put block_red on top of block_green in MuJoCo.

Pipeline:
    stack_cam RGB-D -> AI box (AnyGrasp)
    -> filter candidates on block_red -> validate pre-grasp, grasp, descent,
       place and place-descent IK before moving
    -> pick red, lift, joint-space move above green
    -> lower to the release height -> open -> retreat -> verify.

Both cubes are 2 cm, so the LiteGrip fingers cannot straddle the green block
while lowering onto it.  The red block is therefore released from a small
hover height ("drop") rather than placed in contact.

    python anygrasp_stack_litegrip.py --hold
"""
#source ~/.venvs/graspnet/bin/activate
#cd ~/litearm-mujoco
#python anygrasp_stack_litegrip.py


import argparse
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

from anygrasp_client import (AnyGraspClient, quat_wxyz_to_R,
                             topdown_tcp_pose)
from block_vision import detect_colored_block
from graspnet_infer import render_rgbd
from litearm_mujoco import MujocoArm
from litegrip_gripper import LiteGripGripper

SCENE = Path.home() / "litearm-mujoco/src/litearm_mujoco/assets/scene_litegrip.xml"
APPROACH_CLEARANCE = 0.12
SEED = [0.0, -0.5, 0.0, -1.0, 0.0, 0.3, 0.0]
OBSERVE = [0.0, -0.3, 0.0, -0.6, 0.0, 0.2, 0.0]
NUM_WAYPOINTS = 50


def _finish(arm: MujocoArm, hold: bool) -> None:
    if hold and arm._viewer is not None:
        print("Viewer stays open. Close the window (or Ctrl+C) to exit.")
        try:
            while arm._viewer.is_running():
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
    arm.close()


def object_dims(arm: MujocoArm, obj_id: int) -> tuple[float, float]:
    """Return (graspable width, half height) from the body's box/cylinder geom."""
    model = arm._model
    widths, half_heights = [], []
    for gi in range(model.ngeom):
        if model.geom_bodyid[gi] != obj_id:
            continue
        gtype = model.geom_type[gi]
        if gtype == mujoco.mjtGeom.mjGEOM_BOX:
            widths.append(2.0 * float(model.geom_size[gi][0]))
            half_heights.append(float(model.geom_size[gi][2]))
        elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
            widths.append(2.0 * float(model.geom_size[gi][0]))
            half_heights.append(float(model.geom_size[gi][1]))
    if not widths:
        return 0.06, 0.03
    return max(widths), max(half_heights)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", default="192.168.31.64")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--hold", action="store_true",
                        help="keep the viewer open after the run")
    parser.add_argument("--red", default="block_red")
    parser.add_argument("--green", default="block_green")
    parser.add_argument("--max-width", type=float, default=0.080,
                        help="candidate opening limit (LiteGrip work stroke)")
    parser.add_argument("--grasp-width", type=float, default=None,
                        help="fixed position command; disables force control")
    parser.add_argument("--force", type=float, default=6.0,
                        help="contact-force target for the sim grasp (N)")
    parser.add_argument("--finger-kp", type=float, default=1000.0,
                        help="sim finger servo stiffness (N/m) used by force control")
    parser.add_argument("--open-margin", type=float, default=0.005,
                        help="open this much wider than AnyGrasp's width (m)")
    parser.add_argument("--drop-height", type=float, default=0.010,
                        help="release height above the green top (m)")
    parser.add_argument("--camera", default="stack_cam")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    arm = MujocoArm(model_path=str(SCENE), render=not args.headless,
                    ee_site_name="grasp_center")
    gripper = LiteGripGripper(arm, finger_kp=args.finger_kp)
    arm.start()
    gripper.open()
    arm.movej(OBSERVE, speed=0.3, settle_s=0.5)

    red_id = mujoco.mj_name2id(arm._model, mujoco.mjtObj.mjOBJ_BODY, args.red)
    green_id = mujoco.mj_name2id(arm._model, mujoco.mjtObj.mjOBJ_BODY, args.green)
    if red_id < 0 or green_id < 0:
        raise RuntimeError(f"body not found: {args.red!r} / {args.green!r}")
    # Simulator ground truth is kept only for validation prints.  All control
    # values below come from the camera (colour + depth).
    with arm._lock:
        gt_red = arm._data.xpos[red_id].copy()
        gt_green = arm._data.xpos[green_id].copy()

    red_width, red_half_h = object_dims(arm, red_id)
    _, green_half_h = object_dims(arm, green_id)
    print(f"red {args.red}: width={red_width * 1000:.1f} mm, "
          f"half-height={red_half_h * 1000:.1f} mm")
    if args.grasp_width is not None:
        print(f"grasp: fixed position command "
              f"{args.grasp_width * 1000:.1f} mm")
    else:
        print(f"grasp: open = AnyGrasp width + "
              f"{args.open_margin * 1000:.0f} mm, force target "
              f"{args.force:.1f} N")

    rgb, depth, K, R_cv, cam_p = render_rgbd(
        arm, width=args.width, height=args.height, camera_name=args.camera
    )
    depth_mm = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    print(f"camera {args.camera}: {args.width}x{args.height}, "
          f"depth {depth_mm.min()}-{depth_mm.max()} mm")

    red_det = detect_colored_block(
        rgb, depth, K, R_cv, cam_p, "red", red_half_h
    )
    green_det = detect_colored_block(
        rgb, depth, K, R_cv, cam_p, "green", green_half_h
    )
    if red_det is None or green_det is None:
        print("camera detection failed: red or green block not found")
        _finish(arm, args.hold)
        return
    red_center = red_det["center_base"]
    green_center = green_det["center_base"]
    green_top = float(green_det["top_z"])
    print(f"vision red  : center={np.round(red_center, 4)} "
          f"top={red_det['top_z']:.4f}  "
          f"(gt xy err {np.linalg.norm(red_center[:2] - gt_red[:2]) * 1000:.1f} mm)")
    print(f"vision green: center={np.round(green_center, 4)} "
          f"top={green_top:.4f}  "
          f"(gt xy err {np.linalg.norm(green_center[:2] - gt_green[:2]) * 1000:.1f} mm)")
    print(f"green top (vision): {green_top * 1000:.1f} mm")

    client = AnyGraspClient(args.ip, timeout_s=30.0)
    client.wait_ready(30)
    candidates = client.detect(rgb_bgr, depth_mm, K)
    print(f"AnyGrasp candidates: {len(candidates)}")

    chosen = None
    reasons: dict[int, str] = {}
    for i, cand in enumerate(candidates):
        width = float(cand["width_m"])
        if not (0.012 <= width <= args.max_width):
            reasons[i] = f"width {width * 1000:.1f} mm out of range"
            continue

        p7 = np.asarray(cand["pose7_cam"], dtype=float)
        p_base = R_cv @ p7[:3] + cam_p
        if np.linalg.norm(p_base[:2] - red_center[:2]) > 0.040:
            reasons[i] = (f"xy offset "
                          f"{np.linalg.norm(p_base[:2] - red_center[:2]):.3f} m")
            continue
        if abs(p_base[2] - red_center[2]) > 0.050:
            reasons[i] = f"z offset {abs(p_base[2] - red_center[2]):.3f} m"
            continue

        # Keep the long fingers above the floor.
        pos = p_base.copy()
        pos[2] = float(np.clip(pos[2], 0.050, 0.065))
        # Use AnyGrasp's own closing direction; only the approach is forced
        # top-down.  The long fingers are kept off the table by the z clamp.
        R_base = R_cv @ quat_wxyz_to_R(p7[3:])
        _, R_our = topdown_tcp_pose(
            pos, R_base[:, 1], ee_offset=0.0, closing_axis="x"
        )
        open_width = float(min(gripper.MAX_WIDTH,
                               width + args.open_margin))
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

        # Release pose: red centre over the green centre, at drop_height above
        # the green top.  Keep the same site-to-object offset as during grasp.
        offset = pos - red_center
        desired_red = np.array([
            green_center[0], green_center[1],
            green_top + red_half_h + args.drop_height,
        ])
        place_site = desired_red + offset
        place_pre = place_site + np.array([0.0, 0.0, 0.10])

        q_place_pre, ok_pp = arm.ik(place_pre, R_our, q_grasp)
        if not ok_pp:
            reasons[i] = "place pre-grasp IK failed"
            continue
        q_place, ok_p = arm.ik(place_site, R_our, q_place_pre)
        if not ok_p:
            reasons[i] = "place IK failed"
            continue
        place_path = arm.plan_movel(q_place_pre, (place_site, R_our))
        if len(place_path) < NUM_WAYPOINTS + 1:
            reasons[i] = f"place path stops at {len(place_path) - 1}"
            continue

        chosen = (i, cand, pos, R_our, pre, q_pre, q_grasp,
                  place_site, place_pre, q_place_pre, open_width)
        print(f"chosen #{i}: AnyGrasp width={width * 1000:.1f} mm "
              f"grasp={np.round(pos, 3)} place={np.round(place_site, 3)}")
        break

    if chosen is None:
        print("no feasible candidate")
        for i, reason in list(reasons.items())[:10]:
            print(f"  #{i}: {reason}")
        _finish(arm, args.hold)
        return

    (idx, cand, pos, R_our, pre, q_pre, q_grasp,
     place_site, place_pre, q_place_pre, open_width) = chosen

    # ---- pick -----------------------------------------------------------
    arm.movej(q_pre, speed=0.3, settle_s=0.5)
    gripper.set_width(open_width)
    time.sleep(0.3)
    if not arm.movel((pos, R_our), speed=0.15, settle_s=0.5):
        print("descent failed")
        _finish(arm, args.hold)
        return
    if args.grasp_width is not None:
        gripper.grasp(args.grasp_width)
        time.sleep(0.8)
    else:
        result = gripper.grasp_force(args.force, red_id,
                                     open_width=open_width)
        print("force grasp:", result)
        time.sleep(0.3)
    with arm._lock:
        p_close = arm._data.xpos[red_id].copy()
    print("after close:", np.round(p_close, 3),
          "width:", round(gripper.width(), 3))
    if not arm.movel((pre, R_our), speed=0.12, settle_s=0.8):
        print("lift failed")
        _finish(arm, args.hold)
        return

    # ---- move above the green (joint space) -----------------------------
    if not arm.movej(q_place_pre, speed=0.3, settle_s=0.5):
        print("move to place pre-pose failed")
        _finish(arm, args.hold)
        return
    if not arm.movel((place_site, R_our), speed=0.10, settle_s=0.5):
        print("place descent failed")
        _finish(arm, args.hold)
        return

    # ---- release (hover drop) ------------------------------------------
    gripper.open()
    time.sleep(1.0)
    with arm._lock:
        p_red_end = arm._data.xpos[red_id].copy()
        p_green_end = arm._data.xpos[green_id].copy()
    if not arm.movel((place_pre, R_our), speed=0.10, settle_s=0.5):
        print("retreat failed")
    time.sleep(0.5)

    with arm._lock:
        p_red_end = arm._data.xpos[red_id].copy()
        p_green_end = arm._data.xpos[green_id].copy()
    xy_err = float(np.linalg.norm(p_red_end[:2] - p_green_end[:2]))
    z_expected = float(p_green_end[2] + green_half_h + red_half_h)
    z_err = float(p_red_end[2] - z_expected)
    print("red after release:", np.round(p_red_end, 3))
    print("green:", np.round(p_green_end, 3))
    print(f"xy error: {xy_err * 1000:.1f} mm, z error: {z_err * 1000:.1f} mm")
    ok = xy_err < 0.020 and abs(z_err) < 0.012
    print("堆叠成功" if ok else "堆叠失败：红色方块没有稳定落在绿色方块上")
    _finish(arm, args.hold)


if __name__ == "__main__":
    main()

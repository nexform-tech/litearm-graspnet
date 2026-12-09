"""AnyGrasp-driven pick with LiteGrip in the MuJoCo scene.

Pipeline:
    render RGB-D -> AI box (Noema Edge / GRASPNET, AnyGrasp)
    -> filter by LiteGrip opening -> camera to base frame
    -> top-down pose (approach down, jaw axis along the predicted closing)
    -> IK -> pre-grasp -> straight descent -> close -> lift -> verify.

The model runs on the AI box; this script only sends the rendered image.

    python anygrasp_pick_litegrip.py --ip 192.168.31.64 --object obj2 --headless
"""
import argparse
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

from anygrasp_client import AnyGraspClient, quat_wxyz_to_R, topdown_tcp_pose
from graspnet_infer import render_rgbd
from litearm_mujoco import MujocoArm
from litegrip_gripper import LiteGripGripper

SCENE = Path.home() / "litearm-mujoco/src/litearm_mujoco/assets/scene_litegrip.xml"
APPROACH_CLEARANCE = 0.12
SEED = [0.0, -0.5, 0.0, -1.0, 0.0, 0.3, 0.0]
OBSERVE = [0.0, -0.3, 0.0, -0.6, 0.0, 0.2, 0.0]


def _finish(arm: MujocoArm, hold: bool) -> None:
    """Close the arm, optionally keeping the viewer open until the user closes it."""
    if hold and arm._viewer is not None:
        print("Viewer stays open. Close the window (or Ctrl+C) to exit.")
        try:
            while arm._viewer.is_running():
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
    arm.close()


def object_width(arm: MujocoArm, obj_id: int, fallback: float = 0.06) -> float:
    """Approximate graspable width from the body's box/cylinder geom."""
    model = arm._model
    widths = []
    for gi in range(model.ngeom):
        if model.geom_bodyid[gi] != obj_id:
            continue
        gtype = model.geom_type[gi]
        if gtype == mujoco.mjtGeom.mjGEOM_BOX:
            widths.append(2.0 * float(model.geom_size[gi][0]))
        elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
            widths.append(2.0 * float(model.geom_size[gi][0]))
    return max(widths) if widths else fallback


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", default="192.168.31.64",
                        help="AI control box IP")
    parser.add_argument("--headless", action="store_true",
                        help="run without the MuJoCo viewer")
    parser.add_argument("--hold", action="store_true",
                        help="keep the viewer open after the run; close it "
                             "yourself (no effect with --headless)")
    parser.add_argument("--object", default="obj2",
                        help="body name to grasp (default: obj2)")
    parser.add_argument("--max-width", type=float, default=0.080,
                        help="LiteGrip work stroke; wider candidates rejected")
    parser.add_argument("--grasp-width", type=float, default=None,
                        help="override the closing width in metres")
    args = parser.parse_args()

    arm = MujocoArm(model_path=str(SCENE), render=not args.headless,
                    ee_site_name="grasp_center")
    arm.start()
    gripper = LiteGripGripper(arm)
    gripper.open()
    arm.movej(OBSERVE, speed=0.3, settle_s=0.5)

    rgb, depth, K, R_cv, cam_p = render_rgbd(arm)
    depth_mm = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    print(f"rendered {rgb.shape}, depth {depth_mm.min()}-{depth_mm.max()} mm")

    client = AnyGraspClient(args.ip, timeout_s=30.0)
    client.wait_ready(10)
    candidates = client.detect(rgb_bgr, depth_mm, K)
    print(f"AnyGrasp candidates: {len(candidates)}")

    obj_id = mujoco.mj_name2id(
        arm._model, mujoco.mjtObj.mjOBJ_BODY, args.object
    )
    if obj_id < 0:
        raise RuntimeError(f"object {args.object!r} not found")
    with arm._lock:
        p_obj = arm._data.xpos[obj_id].copy()
    ow = object_width(arm, obj_id)
    grasp_width = (
        args.grasp_width if args.grasp_width is not None
        else float(np.clip(ow - 0.01, 0.02, 0.08))
    )
    print(f"object={args.object} width≈{ow:.3f} m -> command "
          f"{grasp_width:.3f} m")

    chosen = None
    reasons: dict[int, str] = {}
    for i, cand in enumerate(candidates):
        width = float(cand["width_m"])
        if not (0.012 <= width <= args.max_width):
            reasons[i] = f"width {width * 1000:.1f} mm out of range"
            continue

        p7 = np.asarray(cand["pose7_cam"], dtype=float)
        p_base = R_cv @ p7[:3] + cam_p
        if np.linalg.norm(p_base[:2] - p_obj[:2]) > 0.06:
            reasons[i] = (f"xy offset "
                          f"{np.linalg.norm(p_base[:2] - p_obj[:2]):.3f} m")
            continue
        if abs(p_base[2] - p_obj[2]) > 0.08:
            reasons[i] = f"z offset {abs(p_base[2] - p_obj[2]):.3f} m"
            continue

        # LiteGrip fingers reach ~46 mm below the grasp-centre site; keep the
        # tips above the floor plane.
        pos = p_base.copy()
        pos[2] = float(np.clip(pos[2], 0.050, 0.065))
        R_base = R_cv @ quat_wxyz_to_R(p7[3:])
        _, R_our = topdown_tcp_pose(
            pos, R_base[:, 1], ee_offset=0.0, closing_axis="x"
        )
        approach = R_our[:, 2]
        pre = pos - approach * APPROACH_CLEARANCE
        q_pre, ok = arm.ik(pre, R_our, SEED)
        if not ok:
            reasons[i] = "pre-grasp IK failed"
            continue
        _, ok_grasp = arm.ik(pos, R_our, q_pre)
        if not ok_grasp:
            reasons[i] = "grasp IK failed"
            continue
        chosen = (i, cand, pos, R_our, approach, pre, q_pre)
        print(f"chosen #{i}: width={width * 1000:.1f} mm "
              f"pos={np.round(pos, 3)} closing={np.round(R_our[:, 0], 2)}")
        break

    if chosen is None:
        print("no feasible AnyGrasp candidate for this object")
        for i, reason in list(reasons.items())[:10]:
            print(f"  #{i}: {reason}")
        _finish(arm, args.hold)
        return

    idx, cand, pos, R_our, approach, pre, q_pre = chosen
    with arm._lock:
        p0 = arm._data.xpos[obj_id].copy()
    print("object before:", np.round(p0, 3))

    arm.movej(q_pre, speed=0.3, settle_s=0.5)
    print("pre-grasp TCP:", np.round(arm.get_tcp_pose()[0], 3))
    if not arm.movel((pos, R_our), speed=0.15, settle_s=0.5):
        print("Cartesian descent failed")
        _finish(arm, args.hold)
        return
    print("grasp TCP:", np.round(arm.get_tcp_pose()[0], 3))

    gripper.grasp(grasp_width)
    time.sleep(1.0)
    with arm._lock:
        p_close = arm._data.xpos[obj_id].copy()
    print("after close:", np.round(p_close, 3),
          "width:", round(gripper.width(), 3))

    if not arm.movel((pre, R_our), speed=0.12, settle_s=0.8):
        print("lift failed")
        _finish(arm, args.hold)
        return
    time.sleep(0.5)
    with arm._lock:
        p_lift = arm._data.xpos[obj_id].copy()
    dz = float(p_lift[2] - p0[2])
    print("after lift:", np.round(p_lift, 3), "dz:", round(dz, 3))
    print("抓取成功" if dz > 0.03 else "抓取失败：物体没有随夹爪抬起")
    _finish(arm, args.hold)


if __name__ == "__main__":
    main()

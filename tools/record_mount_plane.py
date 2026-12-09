"""Record the camera-mount FACE as a plane, then draw it on a photo.

The mount, seen from the side, is a triangle leaning away from the vertical, so
it cannot be described by the "wall" (a vertical plane along the sheet's far
edge) -- the arm can pass the wall's y and still be clear, or stay short of it
and still hit the mount.

HOW IT WORKS
    1. One clean frame is taken with the arm out of the way (it becomes the
       background the plane is drawn on).
    2. The arm goes into zero-gravity drag mode.  Drag the CLOSED gripper tip
       onto three points of the mount's face, spread as far apart as you can
       reach, and press Enter at each.  The arm's own TCP is the ground truth
       -- the camera plays no part in the measurement.
    3. Three points define the plane.  A fourth point is a check: if you drag a
       fourth one, the script reports how far it is from the plane (a bent
       probe or a mis-picked point shows up there).
    4. The plane is drawn back onto the photo through the current calibration,
       so you can see whether it lies on the real face, and saved to
       mount_plane.json for the motion guard.

WHAT IT DOES NOT DO: no motion is commanded, the arm is never disabled and
never emergency-stopped.  Zero-g is entered and left only.

    ~/.venvs/graspnet/bin/python record_mount_plane.py
    ~/.venvs/graspnet/bin/python record_mount_plane.py --no-zero-g

Disconnect LiteArm Studio first (it holds /dev/ttyACM0).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from litearm_paths import ROOT, add_root

add_root()

import real_pick_anygrasp_only as rp   # noqa: E402
import extrinsics as ex               # noqa: E402

OUT = ROOT / "mount_plane.json"


def _to_px(p_base, K):
    """Project a BASE point to a pixel through the current calibration."""
    p = np.asarray(p_base, float)
    if ex.CAM_XY_MATRIX is not None:      # the correction is optional since
        p = p.copy()                      # 2026-11-26: a re-run of the
        p[:2] = (np.linalg.inv(ex.CAM_XY_MATRIX)  # thirteen-point calibration
                 @ (p[:2] - ex.CAM_XY_SHIFT))     # writes a file without it
    pc = ex.R_BASE_CAM.T @ (p - ex.P_BASE_CAM - ex.OFFSET)
    if pc[2] <= 1e-6:
        return None
    return (int(round(K[0, 0] * pc[0] / pc[2] + K[0, 2])),
            int(round(K[1, 1] * pc[1] / pc[2] + K[1, 2])))


def fit_plane(p0, p1, p2):
    """(unit normal, point) of the plane through three points."""
    a, b = np.asarray(p1) - np.asarray(p0), np.asarray(p2) - np.asarray(p0)
    n = np.cross(a, b)
    ln = float(np.linalg.norm(n))
    if ln < 1e-6:
        raise ValueError("the three points are collinear -- no plane")
    return n / ln, np.asarray(p0, float)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--no-zero-g", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--photo", default="/tmp/mount_plane_photo.png")
    ap.add_argument("--drawn", default="/tmp/mount_plane_drawn.png")
    args = ap.parse_args()

    import litearm as pa
    import cv2

    print("record_mount_plane: the arm is dragged by hand; nothing is commanded.")
    arm = pa.Arm(port=args.port).connect()
    zg = not args.no_zero_g
    pts = []
    try:
        st = arm.get_state(refresh=True).value
        print(f"state: enabled={st.enabled} faulted={st.faulted} "
              f"fault={st.fault_detail!r}")
        if zg:
            if st.faulted or not st.enabled:
                for name, fn in (("reset", arm.reset),
                                 ("clear_faults", arm.clear_faults)):
                    try:
                        fn()
                    except Exception as exc:        # noqa: BLE001
                        print(f"  {name}: {type(exc).__name__}: {exc}")
                try:
                    arm.enable()
                except Exception as exc:            # noqa: BLE001
                    print(f"  enable: {type(exc).__name__}: {exc}")

        input("\n    drag the arm OUT of the way (home is fine), then press "
              "Enter to photograph the table ... ")
        bgr, depth, K = rp.capture()
        rp.camera_close()
        cv2.imwrite(args.photo, bgr)
        print(f"    photo: {args.photo}")

        if zg:
            arm.zero_g_start()
            print("\nzero-g on -- drag the arm; the gripper must be CLOSED.")
        arm.set_tcp_offset(xyz=(0.0, 0.0, rp.TOOL_LENGTH))

        for k in range(1, 4):
            input(f"\n    drag the CLOSED gripper TIP onto point {k} of the "
                  "mount's face -- press Enter when it touches ... ")
            tool = np.asarray(arm.get_tool_tcp().value[:6], float)
            pts.append(tool[:3].copy())
            print(f"      point {k}: ({tool[0]:+.4f},{tool[1]:+.4f},"
                  f"{tool[2]:+.4f})")
            if k > 2:                    # needs three points to say anything
                a, b = pts[-1] - pts[0], pts[-2] - pts[0]
                if float(np.linalg.norm(np.cross(a, b))) < 1e-4:
                    print("      (that one is almost on the line of the "
                          "others -- pick points that are spread out)")
        try:
            if input("\n    optional 4th point, on the same face but away "
                     "from the first three (Enter to skip) ... ").strip():
                input("    drag the CLOSED gripper TIP onto that 4th point, "
                      "then press Enter ... ")
                tool = np.asarray(arm.get_tool_tcp().value[:6], float)
                pts.append(tool[:3].copy())
                print(f"      point 4: ({tool[0]:+.4f},{tool[1]:+.4f},"
                      f"{tool[2]:+.4f})")
        except EOFError:
            pass
    except KeyboardInterrupt:
        print("\nCtrl+C -- stopping")
    finally:
        if zg:
            try:
                arm.zero_g_stop()
                print("zero-g off -- the arm holds its pose")
            except Exception as exc:                # noqa: BLE001
                print(f"zero_g_stop failed: {type(exc).__name__}: {exc}")
        try:
            arm.set_tcp_offset(xyz=(0.0, 0.0, rp.TCP_GRASP_CENTRE))
        except Exception:                           # noqa: BLE001
            pass
        arm.close()

    if len(pts) < 3:
        print("\nfewer than three points -- no plane")
        return 1
    n, p0 = fit_plane(*pts[:3])
    # Which side is the ROBOT on?  The plane is a surface the arm must stay
    # out of; the sign of the arm's own home point says which half-space is
    # the allowed one.
    home = np.array(json.loads(
        (ROOT / "robot_home.json").read_text())["q_rad"])
    try:
        import arm_fk
        home_xyz = arm_fk.frames(home)[-1]
    except Exception:                               # noqa: BLE001
        home_xyz = np.zeros(3)
    dist_home = float(np.dot(n, home_xyz - p0))
    if dist_home < 0:                               # keep the sign pointing home
        n, dist_home = -n, -dist_home
    print(f"\nplane normal (unit) {np.round(n, 4).tolist()}")
    print(f"a point on it      {np.round(p0, 4).tolist()}")
    print(f"distance from the base origin: {float(np.dot(n, -p0))*1000:+.0f} mm")
    print(f"the arm's home flange is {dist_home*1000:+.0f} mm on the normal "
          "side -> that is the ALLOWED side; anything reaching the other side "
          "is inside the mount")
    print(f"tilt from vertical: {np.degrees(np.arccos(abs(n[2]))):.1f} deg")
    if len(pts) >= 4:
        d4 = float(np.dot(n, pts[3] - p0))
        print(f"4th point lies {d4*1000:+.1f} mm from the plane "
              "(should be within a few mm)")
    out = Path(args.out)
    out.write_text(json.dumps({
        "note": "camera-mount face, base frame; n points to the ALLOWED side",
        "normal": n.tolist(), "point": p0.tolist(),
        "touched_points": [p.tolist() for p in pts],
        "home_distance_m": dist_home,
    }, indent=2))
    print(f"saved {out}")

    # ---- draw it back onto the photo -------------------------------------
    img = cv2.imread(args.photo)
    u = np.cross(n, [0.0, 0.0, 1.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(n, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    c = np.mean(pts[:3], axis=0)
    a = max(0.10, 1.6 * max(abs(np.dot(p - c, u)) for p in pts[:3]))
    b = max(0.10, 1.6 * max(abs(np.dot(p - c, v)) for p in pts[:3]))
    quad = [c - a * u - b * v, c + a * u - b * v, c + a * u + b * v, c - a * u + b * v]
    px = [_to_px(q, K) for q in quad]
    if all(p is not None for p in px):
        ov = img.copy()
        cv2.fillPoly(ov, [np.array(px, np.int32)], (0, 0, 255))
        img = cv2.addWeighted(ov, 0.25, img, 0.75, 0)
        cv2.polylines(img, [np.array(px, np.int32)], True, (0, 0, 255), 3)
        for t in (1 / 3.0, 2 / 3.0):        # a few lines so the tilt reads
            for a0, a1, b0, b1 in ((quad[0], quad[1], quad[3], quad[2]),
                                   (quad[0], quad[3], quad[1], quad[2])):
                s0 = _to_px(a0 + t * (a1 - a0), K)
                s1 = _to_px(b0 + t * (b1 - b0), K)
                if s0 and s1:
                    cv2.line(img, s0, s1, (0, 0, 255), 1)
    tri = [_to_px(p, K) for p in pts[:3]]
    for i, p in enumerate(tri):
        if p:
            cv2.circle(img, p, 8, (0, 255, 0), 3)
            cv2.putText(img, str(i + 1), (p[0] + 10, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    if all(p is not None for p in tri):
        cv2.polylines(img, [np.array(tri, np.int32)], True, (0, 255, 0), 2)
    cv2.putText(img, "red = fitted mount plane, green = touched points",
                (25, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(args.drawn, img)
    print(f"drawn: {args.drawn}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

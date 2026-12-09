"""Measure the camera-vs-arm error at the DRAWN BOX CORNERS (no ArUco sheet).

The camera -> base transform (``calib_extrinsics.json`` + CAM_POS_CORRECTION)
can drift, and the only ground truth is the arm.  This script compares the same
physical point seen twice:

    * by the CAMERA -- the corner of a box drawn on the paper, detected in one
      frame and unprojected through the current calibration;
    * by the ARM    -- the closed gripper tip, dragged by hand onto that corner.

The difference per corner says whether the error is a pure TRANSLATION (all
corners off by the same vector: fixable with CAM_POS_CORRECTION) or a
ROTATION/SCALE error (the difference grows across the paper: re-run
calibrate_9pt.py instead).

WHY THE DRAWN BOXES AND NOT THE ARUCO SHEET: the boxes are already on the
table, the corners are sharp, and the detector is stable -- measured
2026-11-25 twice, minutes apart, the same two quads to 1-2 px.  The price is
that the detector returns the OUTER edge of the ink, ~2 px (1.5 mm) outside the
line's centre, so every point carries that constant bias; a pure translation
absorbs it, a rotation fit does not.

WHAT IT DOES NOT DO: it never commands a motion, never disables the arm and
never emergency-stops it.  It enables and enters zero-gravity drag mode, exactly
like touch_check.py, so the operator moves the arm by hand.

    ~/.venvs/graspnet/bin/python measure_frame_offset.py
    ~/.venvs/graspnet/bin/python measure_frame_offset.py --no-zero-g

Disconnect LiteArm Studio first (it holds /dev/ttyACM0).  Keep the stop button
within reach while the arm is in zero-g.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import real_pick_anygrasp_only as rp


def capture_once():
    """One clean frame; the camera is closed again straight away."""
    bgr, depth, K = rp.capture()
    rp.camera_close()
    return bgr, depth.astype(float), np.asarray(K, float)


def drawn_quads(bgr, depth, K):
    """The two drawn boxes as 4x2 pixel arrays, image-left first."""
    import cv2
    work = rp.find_white_region(bgr, depth, K)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    dark = ((gray < 100) & (work > 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(dark, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for c in cnts:
        area = cv2.contourArea(c)
        if not (20000.0 < area < 120000.0):
            continue
        ap = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(ap) == 4:
            quads.append(ap.reshape(-1, 2))
    quads.sort(key=lambda q: float(q[:, 0].mean()))
    return quads


def base_at(depth, K, u, v, r=3):
    """Point (u,v) in base coordinates from the depth around it."""
    zs = depth[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1]
    zs = zs[zs > 0]
    if not zs.size:
        return None
    z = float(np.median(zs)) / 1000.0
    cam = np.array([(u - K[0, 2]) * z / K[0, 0],
                    (v - K[1, 2]) * z / K[1, 1], z])
    return np.asarray(rp.cam_to_base(cam), float)


def fit_translation(deltas):
    """(mean, max residual after removing it) in mm."""
    d = np.asarray(deltas, float)
    mean = d.mean(axis=0)
    res = np.linalg.norm(d - mean, axis=1)
    return mean, float(res.max())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--no-zero-g", action="store_true",
                    help="do not enable or enter zero-g; the arm must be "
                         "positioned some other way")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-point-gap", type=float, default=40.0,
                    help="skip a detected corner this many pixels from one "
                         "already chosen (the two boxes share a seam: facing "
                         "corners are 8-31 px apart, ~25 mm on the table, "
                         "which no hand can touch distinctly)")
    args = ap.parse_args()

    import litearm as pa

    print("measure_frame_offset: comparing the drawn box corners, camera vs arm.")
    arm = pa.Arm(port=args.port).connect()
    zg = not args.no_zero_g
    rows = []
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

        input("\n    drag the arm OUT of the boxes (home is fine), then press "
              "Enter to photograph the paper ... ")
        bgr, depth, K = capture_once()
        quads = drawn_quads(bgr, depth, K)
        print(f"    quads found: {len(quads)}")
        if len(quads) < 2:
            print("    need BOTH drawn boxes in view -- nothing measured")
            return 1
        pts = []
        for k, q in enumerate(quads):
            for i, (u, v) in enumerate(q):
                # The two boxes share a middle seam: their facing corners are
                # 8-21 px apart, which no hand can touch distinctly.  Keep the
                # first of any pair closer than --min-point-gap and drop the
                # other, so the operator only sees points they can actually
                # land on.
                if any(float(np.hypot(u - uu, v - vv)) < args.min_point_gap
                       for _, uu, vv in pts):
                    print(f"    ({u},{v}) is within {args.min_point_gap} px of "
                          "an earlier corner -- skipped")
                    continue
                pts.append((f"box{k + 1} corner{i + 1}", int(u), int(v)))
        print("    touch points (pixel -> base xy by the CAMERA):")
        cam_xy = []
        keep = []
        for name, u, v in pts:
            p = base_at(depth, K, u, v)
            if p is None:
                print(f"      {name:16s} px({u},{v})  no depth -- skipped")
                continue
            cam_xy.append(p[:2])
            keep.append((name, u, v))
            print(f"      {name:16s} px({u:4d},{v:4d})  ({p[0]:+.4f},{p[1]:+.4f})")
        import cv2
        vis = bgr.copy()
        for name, u, v in keep:
            cv2.circle(vis, (u, v), 9, (0, 0, 255), 2)
            cv2.putText(vis, name.split()[-1], (u + 10, v - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.imwrite("/tmp/frame_offset_points.png", vis)
        print("    annotated frame: /tmp/frame_offset_points.png")

        if zg:
            arm.zero_g_start()
            print("\nzero-g on -- drag the arm; the gripper should be CLOSED.")
        arm.set_tcp_offset(xyz=(0.0, 0.0, rp.TOOL_LENGTH))

        for name, u, v in keep:
            input(f"\n    drag the CLOSED gripper TIP onto {name} "
                  f"(red circle in the saved frame), then press Enter ... ")
            tool = np.asarray(arm.get_tool_tcp().value[:6], float)
            print(f"      arm tip ({tool[0]:+.4f},{tool[1]:+.4f})  z {tool[2]:+.4f}")
            rows.append((name, (u, v), np.asarray(cam_xy[len(rows)], float),
                         tool[:2].copy()))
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

    if not rows:
        print("\nno measurements")
        return 1
    deltas = [cam - arm_xy for _, _, cam, arm_xy in rows]
    mean, worst = fit_translation(deltas)
    out = Path(args.out or
               f"/tmp/frame_offset_{time.strftime('%Y%m%d_%H%M%S')}.json")
    out.write_text(json.dumps({
        "note": "per point: camera xy, arm tip xy, delta = camera - arm (m)",
        "rows": [{"point": n, "px": list(map(int, uv)),
                  "camera": list(map(float, c)), "arm": list(map(float, a)),
                  "delta_mm": list(map(float, (c - a) * 1000))}
                 for n, uv, c, a in rows],
        "mean_delta_mm": list(map(float, mean * 1000)),
        "max_residual_mm": worst,
    }, indent=2))

    print("\n=== per point (camera - arm, mm) ===")
    print(f"{'point':16s}{'cam x':>9}{'cam y':>9}{'arm x':>9}{'arm y':>9}"
          f"{'dx':>8}{'dy':>8}")
    for n, _, c, a in rows:
        print(f"{n:16s}{c[0]:+9.4f}{c[1]:+9.4f}{a[0]:+9.4f}{a[1]:+9.4f}"
              f"{(c[0]-a[0])*1000:+8.1f}{(c[1]-a[1])*1000:+8.1f}")
    print(f"\nmean delta (camera - arm) = ({mean[0]*1000:+.1f}, "
          f"{mean[1]*1000:+.1f}) mm")
    print(f"worst residual after removing it: {worst:.1f} mm")
    print(f"\nsaved {out}")
    bias = float(np.linalg.norm(mean)) * 1000.0
    if bias <= 5.0:
        print(f"\nNO SYSTEMATIC OFFSET LEFT: the mean is {bias:.1f} mm and the "
              f"spread ({worst:.1f} mm) is the hand's own touch precision.")
        print("Nothing to change -- the mapping is already centred on the arm.")
    elif worst <= 5.0:
        print("\nPURE TRANSLATION -- set this in extrinsics.py:")
        print(f"    CAM_POS_CORRECTION = np.array([{-mean[0]:+.5f}, "
              f"{-mean[1]:+.5f}, 0.0])")
        print("(the sign is flipped: the correction is added to p_base_cam, so "
              "it has to cancel the measured camera-minus-arm error)")
    else:
        print(f"\nThe error is NOT a translation: mean {bias:.1f} mm but the "
              f"spread around it is {worst:.1f} mm -- a constant cannot fix it.")
        print("Fit a similarity (scale + rotation + shift) through these points "
              "and put it in extrinsics.CAM_XY_MATRIX, or re-run "
              "calibrate_9pt.py, which estimates the camera pose itself.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

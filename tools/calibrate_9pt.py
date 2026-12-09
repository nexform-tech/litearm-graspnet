"""Nine-point camera-to-robot calibration (fixed camera, touch points).

Procedure:

    1. Print ``calib_aruco_9.png`` at 100 % and lay it flat on the table,
       inside the camera view.
    2. Run this script.  It captures one clean frame and locates the nine
       marker centres.
    3. It then enters zero-gravity mode.  Drag the arm by hand so the closed
       gripper tip touches the centre of marker 0, press Enter, and repeat for
       markers 1..8.
    4. It solves PnP from the nine (base 3D, pixel 2D) pairs and writes the
       camera-to-base transform.

The robot's own TCP supplies the 3D points, the camera supplies the pixels, so
the printer scale does not matter -- only that every marker is detected.

    python calibrate_9pt.py --port /dev/ttyACM0

Motion: the script enables the arm and enters zero-gravity drag mode.  It never
commands a motion itself.  Keep the workspace clear and the stop button within
reach.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

import cv2.aruco as aruco

from litearm_paths import ROOT

OUT = ROOT / "calib_extrinsics.json"


# --------------------------------------------------------------------------
# Camera
# --------------------------------------------------------------------------
def capture(width=1280, height=720, frames=15):
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, 30)
    profile = pipe.start(cfg)
    try:
        sensor = profile.get_device().first_depth_sensor()
        if sensor.supports(rs.option.emitter_enabled):
            sensor.set_option(rs.option.emitter_enabled, 1.0)
        scale = sensor.get_depth_scale()
        align = rs.align(rs.stream.color)
        for _ in range(frames):
            pipe.wait_for_frames()
        fs = align.process(pipe.wait_for_frames())
        rgb = np.asanyarray(fs.get_color_frame().get_data()).copy()
        depth = np.asanyarray(fs.get_depth_frame().get_data()).astype(
            np.float32) * scale
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
        return rgb, depth, K
    finally:
        pipe.stop()


#: ChArUco board: 7 x 5 squares, 30 mm squares, 22 mm markers, DICT_5X5_1000.
BOARD = (7, 5)
SQUARE_M = 0.030
MARKER_M = 0.022
DICT = aruco.DICT_5X5_1000
N_TOUCH = 9

#: The four corners of the WHITE SHEET, which is the real grasp area
#: (2026-11-26).  The nine board corners sit in the middle of the sheet and
#: span only ~180 x 130 mm, so a pose solved from them alone is extrapolated
#: at the edges it will actually be used at -- the previous run's nine points
#: covered 94 x 92 mm while objects were being picked 80 mm outside them.
#: Touching the sheet's own corners anchors the pose over the whole area.
REGION_KEYS = ("C0", "C1", "C2", "C3")     # in image order, see order_quad()
REGION_LABEL = {"C0": "top-left", "C1": "top-right",
                "C2": "bottom-right", "C3": "bottom-left"}


def _label(cid):
    """One-line name for a touch point: board corner or sheet corner."""
    return (f"ID {cid:2d}" if isinstance(cid, int)
            else f"corner {cid} ({REGION_LABEL.get(cid, '?')})")


def _key(k):
    """JSON key -> the id used everywhere else (int board, 'C0' sheet)."""
    s = str(k)
    return int(s) if s.lstrip("-").isdigit() else s


def detect_charuco(rgb):
    """Return {corner_id: (u, v)} for the inner chessboard corners."""
    board = aruco.CharucoBoard(BOARD, SQUARE_M, MARKER_M,
                               aruco.getPredefinedDictionary(DICT))
    detector = aruco.CharucoDetector(board)
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    corners, ids, _, _ = detector.detectBoard(gray)
    found = {}
    if ids is not None:
        for c, i in zip(corners, ids.reshape(-1)):
            found[int(i)] = tuple(map(float, c.reshape(2)))
    return found


def pick_spread_corners(found, n=N_TOUCH):
    """Choose *n* detected corners spread over the board (3x3 image grid)."""
    if len(found) <= n:
        return sorted(found)
    uv = np.array([found[i] for i in sorted(found)])
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    chosen, used = [], set()
    for gy in (0.15, 0.5, 0.85):
        for gx in (0.15, 0.5, 0.85):
            target = lo + (hi - lo) * np.array([gx, gy])
            best, bestd = None, 1e18
            for i in found:
                if i in used:
                    continue
                d = float(np.linalg.norm(np.array(found[i]) - target))
                if d < bestd:
                    best, bestd = i, d
            if best is not None:
                chosen.append(best)
                used.add(best)
    return chosen


def order_quad(quad):
    """Order four corners TL, TR, BR, BL as seen in the image."""
    q = np.asarray(quad, float)
    c = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    first = int(np.argmin(q.sum(axis=1)))       # smallest u+v = top-left
    return np.roll(q, -first, axis=0)


def detect_region_quad(rgb, depth, found, min_area_px=30000):
    """The white sheet's four corners, in image order TL, TR, BR, BL.

    This runs BEFORE any calibration exists, so it can only use brightness
    and depth: the sheet is far brighter than the table (measured 2026-11-26:
    V 192 against 125) and lies in one depth band.  The brightness cut is
    taken FROM THE BOARD -- the paper the markers are printed on IS the
    sheet, so the median V around the board says what "sheet" means in this
    room.  A fixed number would have to be re-guessed in every new room, and
    a global Otsu fails here: it splits the dark floor from the table (104 on
    the 2026-11-26 frame) and then merges the sheet with the grey skirting
    board beside it.

    Returns ``(quad, info)`` -- quad is a 4x2 array of (u, v), or None with
    a one-line reason in ``info`` when the sheet cannot be isolated.
    """
    if len(found) < 6:
        return None, "board not seen well enough to measure the sheet"
    uv = np.array([found[i] for i in found if isinstance(i, int)], float)
    x0, y0 = uv.min(axis=0)
    x1, y1 = uv.max(axis=0)
    pad = 40
    ring = np.zeros(rgb.shape[:2], bool)
    pad = 100
    ring[max(0, int(y0) - pad):int(y1) + pad,
         max(0, int(x0) - pad):int(x1) + pad] = True
    ring[int(y0):int(y1), int(x0):int(x1)] = False
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    z = np.asarray(depth, np.float32)          # capture() returns metres
    band = (z > 0.30) & (z < 1.00)
    sample = hsv[:, :, 2][ring & band]
    if sample.size < 500:
        return None, "no clean paper next to the board to measure"
    # A percentile, not the median: the ring's first ~40 px is the board's
    # outer row of BLACK squares (one 30 mm square is ~40 px at this range),
    # which drags the median down to the table's level (measured 92 against a
    # paper at 192).  The paper is the brightest thing around the board, so
    # the 85th percentile is what "sheet" means here.
    paper_v = float(np.percentile(sample, 85))
    thr = 0.85 * paper_v
    # The saturation cap is a loose "not a coloured object" check only.  It
    # cannot be tight: the camera's white balance follows the room, and the
    # same paper read S 63 under one light and S 121 under the next (measured
    # 2026-11-26, minutes apart) -- brightness against the paper's own level
    # is the quantity that stayed put (198 vs 192).
    white = (hsv[:, :, 2] > thr) & (hsv[:, :, 1] < 170) & band
    mask = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((25, 25), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        return None, "no white blob found"
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < min_area_px:
        return None, f"largest white blob is only {st[i, cv2.CC_STAT_AREA]} px"
    pts = np.argwhere(lab == i)[:, ::-1].astype(np.int32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    quad = order_quad(cv2.boxPoints(((cx, cy), (w, h), ang)))
    ih, iw = rgb.shape[:2]
    if (quad[:, 0].min() < 4 or quad[:, 1].min() < 4
            or quad[:, 0].max() > iw - 4 or quad[:, 1].max() > ih - 4):
        return None, "the sheet runs out of the frame"
    if cv2.contourArea(quad.astype(np.float32)) > 0.55 * iw * ih:
        return None, ("the white blob covers most of the frame -- the cut is "
                      "catching the table, not the sheet")
    info = (f"sheet {w:.0f} x {h:.0f} px, {ang:+.1f} deg, "
            f"{st[i, cv2.CC_STAT_AREA]} px  (cut V > {thr:.0f}, "
            f"paper reads {paper_v:.0f})")
    return quad, info


def annotate(rgb, found, chosen, path, region=None):
    """Draw every point to touch: red circle = board, blue square = corner."""
    vis = rgb.copy()
    region = region or {}
    for i, uv in found.items():
        if not isinstance(i, int):
            continue
        p = tuple(int(round(v)) for v in uv)
        if i in chosen:
            cv2.circle(vis, p, 8, (0, 0, 255), 2)
            cv2.putText(vis, str(i), (p[0] + 10, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            cv2.circle(vis, p, 3, (0, 200, 0), -1)
    for key, uv in region.items():
        p = tuple(int(round(v)) for v in uv)
        cv2.drawMarker(vis, p, (255, 0, 0), cv2.MARKER_SQUARE, 26, 3)
        num = list(chosen).index(key) + 1 if key in chosen else 0
        cv2.putText(vis, f"{num}: {key}", (p[0] + 12, p[1] + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
    cv2.imwrite(path, vis)



# --------------------------------------------------------------------------
# Math
# --------------------------------------------------------------------------
def solve_cam_to_base(base_pts, pixel_pts, K):
    """PnP: base-frame 3D points <-> image pixels.

    Returns T_base_cam (4x4) and the reprojection error in pixels.
    """
    obj = np.asarray(base_pts, dtype=np.float64).reshape(-1, 1, 3)
    img = np.asarray(pixel_pts, dtype=np.float64).reshape(-1, 1, 2)
    # A planar target has a mirror ambiguity: two camera poses fit the same
    # pixels.  Break it with the robot itself -- the base frame origin is
    # visible in the image, so the correct pose must project it in front of the
    # camera and inside the frame.
    h, w = 720, 1280
    cands = []
    for flag in (cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_ITERATIVE):
        try:
            ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=flag)
        except cv2.error:
            ok = False
        if not ok:
            continue
        R, _ = cv2.Rodrigues(rvec)
        origin_cam = tvec.reshape(3)          # base origin seen by the camera
        u, v = cv2.projectPoints(np.zeros((1, 1, 3)), rvec, tvec, K, None)[0].reshape(2)
        visible = origin_cam[2] > 0 and 0 <= u < w and 0 <= v < h
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
        err = float(np.mean(np.linalg.norm(
            proj.reshape(-1, 2) - img.reshape(-1, 2), axis=1)))
        cands.append((visible, err, flag, rvec, tvec))
    if not cands:
        raise RuntimeError("solvePnP failed with every solver")
    cands.sort(key=lambda c: (not c[0], c[1]))
    visible, err, flag, rvec, tvec = cands[0]
    print(f"      solver: {flag}  (base origin visible: {visible})")
    ok = True
    R_cam_base, _ = cv2.Rodrigues(rvec)
    T_cam_base = np.eye(4)
    T_cam_base[:3, :3] = R_cam_base
    T_cam_base[:3, 3] = tvec.reshape(3)
    T_base_cam = np.linalg.inv(T_cam_base)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    err = float(np.mean(np.linalg.norm(
        proj.reshape(-1, 2) - img.reshape(-1, 2), axis=1)))
    return T_base_cam, err


def snap_to_board_grid(base_pts, chosen, ncols):
    """Snap the touched points onto the board's ideal square grid.

    Why this exists (measured 2026-11-18): the operator touched with a CLOSED
    gripper, aiming its centre line at each corner, so the contact point is on
    the tool axis only while the tool is vertical.  Tilted by theta, the lowest
    point of the closed fingers sits ``d * sin(theta)`` off the axis (d = pad
    half-width, 12-17 mm), in the direction of the tilt -- and the tilt
    direction follows the wrist, which is different at every corner.  The
    touched grid therefore comes back STRETCHED along that one direction and
    sheared: 32.3 x 30.4 mm squares at 86.2 deg instead of 30 x 30 at 90, and
    PnP "explains" the 6% stretch by tilting the camera 24 deg, where the
    camera is physically within a few degrees of vertical.

    Fitting the touches to the board's own grid with a SIMILARITY transform
    (uniform scale, rotation/mirror, translation -- never a stretch or a shear,
    the board has neither) removes exactly that artefact while keeping the
    measured scale, so the absolute size does not become degenerate.

    Returns ``(snapped_points, square_mm, residuals_m)``.  The residuals are
    what says how good the touches were; after the snap the reprojection error
    is near zero by construction and no longer means anything.
    """
    P = np.asarray(base_pts, float)
    G = np.array([[(cid % ncols) + 1, (cid // ncols) + 1] for cid in chosen],
                 dtype=float)
    gc = G - G.mean(axis=0)
    pc = P[:, :2] - P[:, :2].mean(axis=0)
    U, S, Vt = np.linalg.svd(gc.T @ pc)
    R = Vt.T @ U.T                 # det may be -1: image (col,row) is mirrored
    scale = float((S[0] + S[1]) / (gc ** 2).sum())
    t = P[:, :2].mean(axis=0) - scale * (R @ G.mean(axis=0))
    XY = t + scale * (R @ G.T).T
    # z from the plane the operator's touches themselves define, sampled at the
    # snapped xy -- the board is flat, so this keeps the real height.
    A = np.column_stack([np.ones(len(P)), P[:, 0], P[:, 1]])
    coef, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    Z = np.column_stack([np.ones(len(XY)), XY[:, 0], XY[:, 1]]) @ coef
    resid = np.linalg.norm(P[:, :2] - XY, axis=1)
    return np.column_stack([XY, Z]), abs(scale) * 1000.0, resid


def touch_residuals(T_base_cam, base_pts, pixel_pts, K):
    """Per-point reprojection error in pixels, for a solved transform."""
    R = T_base_cam[:3, :3]
    t = T_base_cam[:3, 3]
    out = []
    for b, uv in zip(np.asarray(base_pts, float), np.asarray(pixel_pts, float)):
        pc = R.T @ (np.asarray(b, float) - t)
        uvw = K @ pc
        uvw = uvw / uvw[2]
        out.append(float(np.linalg.norm(uvw[:2] - uv)))
    return out


def verify_touches(grasped, chosen, found, K, limit_px=5.0):
    """Solve from the touches so far; return the indices that do not fit.

    Called while the arm is still floating, so the operator can put the hand
    back on a bad point and redo it instead of discovering it after the session
    is over.  Measured 2026-11-18: a run averaged 13.2 px and the cause was two
    touches landing a full row low -- exactly what this catches.
    """
    have = [c for c in chosen if c in grasped]
    base = [grasped[c][:3] for c in have]
    pix = [found[c] for c in have]
    try:
        T, err = solve_cam_to_base(base, pix, K)
    except Exception as exc:                # noqa: BLE001 - too few / degenerate
        print(f"      cannot check yet: {type(exc).__name__}: {exc}")
        return []
    res = touch_residuals(T, base, pix, K)
    print(f"      check with all {len(have)} points: mean {err:.1f} px "
          f"(a good run is < 3)")
    bad = []
    for c, r in zip(have, res):
        n = chosen.index(c)
        flag = "   <-- OFF, redo this one" if r > limit_px else ""
        print(f"        {n + 1}. {_label(c)}: {r:5.1f} px{flag}")
        if r > limit_px:
            bad.append(n)
    return bad


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--tcp-offset", type=float, default=0.176629,
                    help="flange -> gripper tip along the tool axis (m), so "
                         "get_tool_tcp() reports the touching point")
    ap.add_argument("--capture-only", action="store_true",
                    help="only detect the markers; never touch the arm")
    ap.add_argument("--reuse-pixels", action="store_true",
                    help="skip the camera; use calib_pixels.json instead")
    ap.add_argument("--no-solve", action="store_true",
                    help="record the touches and photos, then stop before "
                         "solving, so the per-touch snapshots can be checked")
    args = ap.parse_args()

    # Every run keeps its own folder: the reference frame, the annotated
    # corners, one photo AND the full arm pose per touch, the raw touch list
    # and the solved extrinsics.  The older single files (calib_touches.json,
    # calib_touch_N.png, ...) are still written for the code that reads them,
    # but they are overwritten every run -- these are not.
    RUN = (ROOT / "calib_runs"
           / time.strftime("%Y%m%d_%H%M%S"))
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "run.json").write_text(json.dumps(
        {"started": time.strftime("%Y-%m-%d %H:%M:%S"),
         "argv": sys.argv, "args": vars(args)}, indent=2))
    print(f"[run] everything from this run goes to {RUN}")

    print("[1/3] reference frame")
    region = {}
    if args.reuse_pixels:
        data = json.loads((ROOT / "calib_pixels.json").read_text())
        found = {_key(k): tuple(v) for k, v in data["corners"].items()}
        chosen = data["chosen"]
        K = np.array(data["K"], dtype=float)
        region = {k: tuple(v) for k, v in (data.get("region_corners") or {})
                  .items()}
        print(f"      reusing calib_pixels.json: {len(found)} corners, "
              f"{len(chosen)} to touch")
    else:
        print("      park the arm OUT of the camera view first -- anything over")
        print("      the board hides corners and spoils the calibration")
        input("      press Enter when the board is fully visible ...")
        rgb, depth, K = capture()
        found = detect_charuco(rgb)
        print(f"      detected {len(found)} charuco corners")
        if len(found) < N_TOUCH:
            cv2.imwrite("/tmp/calib_frame.png", rgb)
            print("      saved /tmp/calib_frame.png -- board not seen properly")
            return
        chosen_board = pick_spread_corners(found)
        quad, qinfo = detect_region_quad(rgb, depth, found)
        if quad is not None:
            print(f"      white sheet: {qinfo}")
            for key, uv in zip(REGION_KEYS, quad):
                region[key] = (float(uv[0]), float(uv[1]))
                print(f"        {_label(key)} -> ({uv[0]:.0f}, {uv[1]:.0f})")
            found.update(region)
            chosen = chosen_board + list(REGION_KEYS)
        else:
            chosen = chosen_board
            print(f"      ** white sheet not found ({qinfo}) -- falling back to "
                  f"the nine board corners only **")
        annotate(rgb, found, chosen, "/tmp/calib_corners.png", region)
        annotate(rgb, found, chosen, str(RUN / "corners.png"), region)
        cv2.imwrite("/tmp/calib_ref_frame.png", rgb)
        cv2.imwrite(str(ROOT / "calib_ref_frame.png"), rgb)
        cv2.imwrite(str(RUN / "board.png"), rgb)
        cv2.imwrite(str(RUN / "board_depth.png"),
                    cv2.convertScaleAbs(depth, alpha=1000.0))
        pix = {"corners": {str(k): [float(v[0]), float(v[1])] for k, v in found.items()},
               "chosen": chosen, "K": np.asarray(K).tolist()}
        if region:
            pix["region_corners"] = {k: [float(v[0]), float(v[1])]
                                     for k, v in region.items()}
        (ROOT / "calib_pixels.json").write_text(
            json.dumps(pix, indent=2))
        (RUN / "pixels.json").write_text(json.dumps(pix, indent=2))
    ncols = BOARD[0] - 1          # inner corners per row
    nrows = BOARD[1] - 1
    n_region = sum(1 for c in chosen if not isinstance(c, int))
    print(f"      touch these {len(chosen)} points, in this order "
          f"({nrows} rows x {ncols} cols of board corners, then "
          f"{n_region} sheet corners):")
    for k, cid in enumerate(chosen, start=1):
        if isinstance(cid, int):
            r, c = cid // ncols + 1, cid % ncols + 1
            print(f"        {k:2d}. board {_label(cid)} -> row {r}/{nrows} "
                  f"from the top, column {c}/{ncols} from the left")
        else:
            print(f"        {k:2d}. sheet {_label(cid)}  <- the white paper's "
                  f"own corner")
    print("      see /tmp/calib_corners.png -- red circles = board, "
          "blue squares = sheet corners")
    if args.capture_only:
        print("      capture-only mode, stopping here")
        return

    import litearm as pa

    arm = pa.Arm(port=args.port).connect()
    grasped = {}
    records = []              # one dict per touch, archived with its photo
    try:
        st = arm.get_state(refresh=True).value
        if st.faulted:
            print(f"      arm reports a fault: {st.fault_detail}")
            return
        arm.set_tcp_offset(xyz=(0.0, 0.0, args.tcp_offset))
        print(f"      tcp offset set: tip {args.tcp_offset * 1000:.1f} mm "
              "forward of the flange")

        print("[2/3] enabling and entering zero-gravity drag mode")
        print("      the arm will float: hold it, do not let go until told")
        arm.enable()
        # enable() returns before the firmware state reflects it (17-48 ms).
        deadline = time.time() + 3.0
        while not arm.get_state(refresh=True).value.enabled:
            if time.time() > deadline:
                raise RuntimeError("enable did not take effect within 3 s")
            time.sleep(0.02)
        print("      enabled")

        input("      hold the arm, then press Enter to enter zero-g ...")
        prev = None
        redo = False
        with arm.zero_g():
            k = 0
            while True:
                if k >= len(chosen):
                    # All of them are in: check them NOW, while the arm is
                    # still floating.  The camera cannot help during a touch --
                    # the gripper body hides the corner completely (measured
                    # 2026-11-18: the 4x zoom of the asked corner is solid
                    # black) -- so this solve is the only feedback there is.
                    bad = verify_touches(grasped, chosen, found, K)
                    if not bad:
                        print(f"      all {len(grasped)} points agree -- good")
                        break
                    ans = input(
                        "      redo which point? (number above, Enter to keep "
                        "as is, q to abort) : ").strip().lower()
                    if ans in ("", "q"):
                        break
                    if ans.isdigit() and 1 <= int(ans) <= len(chosen):
                        k = int(ans) - 1
                        redo = True
                        print(f"        re-touching point {k + 1} "
                              f"({_label(chosen[k])})")
                        continue
                    continue
                cid = chosen[k]
                # A point can be wrong (touched the wrong corner, arm still
                # drifting, pressed Enter too early).  Losing the other eight
                # because of it is a waste of a whole run, so the prompt takes
                # 'b' to go back one point and 'q' to stop.
                #
                # ZERO-G IS OFF WHILE THE POSE IS READ (operator's rule,
                # 2026-11-18).  Floating, the arm is held up only by the
                # gravity feed-forward, so with a payload compensation that
                # is even slightly off it drifts the moment the hand lets go
                # to press Enter -- and the pose recorded here would be the
                # drifted one.  Exiting zero-g puts the POSITION loop back in
                # charge (the arm keeps holding the pose it is in), so the
                # numbers below are the place the operator actually put it.
                arm.zero_g_start()         # float, so the arm can be moved
                try:
                    ans = input(
                        f"      {k + 1}/{len(chosen)}: touch {_label(cid)}  "
                        f"[Enter] record  [b] redo previous  "
                        f"[s] skip (out of reach)  [q] quit : ")
                except EOFError:
                    ans = ""
                arm.zero_g_stop()          # hold BEFORE reading the pose
                time.sleep(0.10)           # let the position loop settle
                ans = ans.strip().lower()
                if ans == "q":
                    print("      stopped by the operator")
                    break
                if ans == "b" and k > 0:
                    k -= 1
                    print(f"        going back to point {k + 1} "
                          f"({_label(chosen[k])}) -- re-touch it")
                    continue
                if ans == "s":
                    print(f"        skipped point {k + 1} ({_label(cid)}) -- "
                          f"it is left out of the solve")
                    k += 1
                    continue
                k += 1                     # 1-based number of this point
                # get_tool_tcp() applies the tcp offset from set_tcp_offset();
                # get_tcp() returns the raw flange pose and would silently
                # record the wrist position instead of the finger tip.
                tcp = arm.get_tool_tcp().value
                grasped[cid] = tuple(float(v) for v in tcp[:6])
                # Everything about the pose goes in the record, not just the
                # six numbers the solver needs: flange pose, all seven joint
                # angles and the drive state make a bad touch diagnosable
                # afterwards (a jump in q, a fault, a drift between two prints).
                flange = arm.get_tcp().value
                st_now = arm.get_state(refresh=True).value
                rec = {
                    "k": k,
                    "corner_id": cid,
                    "pixel": [float(v) for v in found[cid]],
                    "tcp": [float(v) for v in tcp[:6]],
                    "flange": [float(v) for v in flange[:6]],
                    "q": [float(v) for v in st_now.q],
                    "enabled": bool(st_now.enabled),
                    "faulted": bool(st_now.faulted),
                    "fault_detail": str(getattr(st_now, "fault_detail", "")),
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                msg = f"        recorded {cid}: {np.round(grasped[cid], 4)}"
                if prev is not None:
                    d = np.linalg.norm(
                        np.array(grasped[cid][:3]) - np.array(prev[:3])) * 1000
                    msg += f"   moved {d:.0f} mm from the previous point"
                prev = grasped[cid]
                print(msg)
                try:
                    shot, _, _ = capture(frames=4)
                    cv2.imwrite(f"/tmp/touch_{k}.png", shot)
                    cv2.imwrite(str(ROOT / f"calib_touch_{k}.png"), shot)
                    cv2.imwrite(str(RUN / f"touch_{k:02d}.png"), shot)
                    rec["photo"] = f"touch_{k:02d}.png"
                except Exception as exc:  # noqa: BLE001 - diagnostics only
                    print(f"        (snapshot failed: {exc})")
                    rec["photo"] = None
                # A redone point replaces its old record instead of adding a
                # second one for the same corner.
                records = [r for r in records if r["corner_id"] != cid]
                records.append(rec)
                (RUN / f"touch_{k:02d}.json").write_text(
                    json.dumps(rec, indent=2))
                if redo:
                    redo = False
                    k = len(chosen)        # straight back to the check
            print("      zero-g is off: the arm is holding its last pose")
        # Deliberately no disable(): the arm keeps holding the pose it is in.
    finally:
        arm.close()
        print("      arm released")

    (ROOT / "calib_touches.json").write_text(json.dumps(
        {str(k): list(v) for k, v in grasped.items()}, indent=2))
    # The archive: every touch with its photo, its flange pose, its joints and
    # its drive state, in one file per run.  Sorted by the touch order, so a
    # redone point appears where it belongs and not at the end.
    order = {c: i for i, c in enumerate(chosen)}
    records.sort(key=lambda r: order.get(r["corner_id"], 999))
    (RUN / "touches.json").write_text(json.dumps(
        {"touches": records,
         "corner_order": chosen,
         "base_points": [list(map(float, grasped[i]))
                         for i in chosen if i in grasped]},
        indent=2))
    print("      saved calib_pixels.json and calib_touches.json")
    print(f"      this run archived in {RUN} "
          f"({len(records)} photos + poses)")
    if args.no_solve:
        print("      --no-solve: stopping before solving")
        return

    # Skipped points ('s', a corner the arm cannot reach) stay out of the
    # solve; everything else is used.
    have = [c for c in chosen if c in grasped]
    board_have = [c for c in have if isinstance(c, int)]
    region_have = [c for c in have if not isinstance(c, int)]
    if len(board_have) < 4:
        print(f"      only {len(board_have)} board points touched -- "
              f"cannot solve")
        return
    if len(have) < len(chosen):
        gone = [c for c in chosen if c not in grasped]
        print(f"      left out of the solve: {', '.join(map(str, gone))}")
    base_pts = [grasped[i][:3] for i in have]
    pix_pts = [found[i] for i in have]
    xs = [p[0] for p in base_pts]
    ys = [p[1] for p in base_pts]
    print(f"      touch span: x {np.ptp(xs) * 1000:.0f} mm, "
          f"y {np.ptp(ys) * 1000:.0f} mm  "
          f"(board alone is ~180 x 130 mm; the sheet is what matters)")

    # ---- snap the BOARD touches onto the board's own grid, then solve ----
    # A tilted closed gripper puts its contact point a couple of millimetres
    # off the tool axis, and the direction follows the wrist -- so the raw
    # touches come back stretched and sheared, and PnP turns that into a large
    # false camera tilt (measured 24 deg where the camera was within 3).
    #
    # Only the board points can be snapped: they have known grid positions.
    # The four sheet corners have none, so they enter the solve as measured --
    # that is exactly the information they are there to add (the board's 180 x
    # 130 mm says nothing about the scale at the sheet's edges).
    board_pts = [grasped[c][:3] for c in board_have]
    snapped, square_mm, snap_err = snap_to_board_grid(board_pts, board_have,
                                                      ncols)
    snap_rms = float(np.sqrt((snap_err ** 2).mean()) * 1000)
    print(f"      board grid: {square_mm:.2f} mm/square (measured), "
          f"snap residual RMS {snap_rms:.2f} mm, worst "
          f"{snap_err.max()*1000:.1f} mm")
    for i, (cid, e) in enumerate(zip(board_have, snap_err)):
        flag = "   <-- worst" if e >= np.percentile(snap_err, 80) else ""
        print(f"        {i + 1}. {_label(cid)}: {e*1000:4.1f} mm{flag}")
    if snap_rms > 2.5:
        print("      ** touches are spread by more than 2.5 mm around the "
              "board's grid -- keep the gripper vertical while touching **")
    solve_base = ([list(p) for p in snapped]
                  + [list(grasped[c][:3]) for c in region_have])
    solve_pix = [found[c] for c in board_have] + [found[c] for c in region_have]
    T_base_cam, err = solve_cam_to_base(solve_base, solve_pix, K)
    if region_have:
        # What the four corners actually bought: the board-only pose is the
        # one this rig has always used, so the difference is the extrapolation
        # it was secretly carrying at the sheet's edges.
        T9, err9 = solve_cam_to_base([list(p) for p in snapped],
                                     [found[c] for c in board_have], K)
        dpos = float(np.linalg.norm(T9[:3, 3] - T_base_cam[:3, 3]) * 1000)
        dax = float(np.degrees(np.arccos(np.clip(
            float(np.dot(T9[:3, 2], T_base_cam[:3, 2])), -1.0, 1.0))))
        print(f"      board-only pose vs all {len(have)}: camera moves "
              f"{dpos:.1f} mm, optical axis turns {dax:.2f} deg "
              f"(reproj {err9:.2f} -> {err:.2f} px)")

    # Per-point residuals, and an overlay on the reference frame.  Measured
    # 2026-11-18: one run came back at 13.2 px average and the cause was two
    # touches landing one ROW low -- invisible in an average, obvious here
    # (their cross sits a full square away from the circle).
    B = np.asarray(base_pts, float)
    print("      per-point residual (green = corner seen by the camera, "
          "red cross = where your touch reprojects):")
    worst = 0.0
    vis = None
    try:
        vis = rgb.copy()
    except NameError:
        vis = None
    for i, (b, uv) in enumerate(zip(B, pix_pts)):
        pc = T_base_cam[:3, :3].T @ (b - T_base_cam[:3, 3])
        uvw = K @ pc
        uvw = uvw / uvw[2]
        du = float(np.linalg.norm(uvw[:2] - np.asarray(uv, float)))
        worst = max(worst, du)
        flag = "  <-- OFF" if du > 5.0 else ""
        print(f"        {_label(have[i])}: {du:5.1f} px{flag}")
        if vis is not None:
            cv2.circle(vis, tuple(int(round(v)) for v in uv), 7, (0, 200, 0), 2)
            cv2.drawMarker(vis, (int(round(uvw[0])), int(round(uvw[1]))),
                           (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
    if vis is not None:
        cv2.putText(vis, f"reproj mean {err:.1f} px, worst {worst:.1f} px",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
        cv2.putText(vis, f"reproj mean {err:.1f} px, worst {worst:.1f} px",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.imwrite(str(RUN / "reprojection.png"), vis)
        print(f"      overlay -> {RUN}/reprojection.png")
    if worst > 5.0:
        print("      ** at least one touch is off: re-run and use 'b' to redo "
              "the points whose cross does not sit on its circle **")

    z = np.array([p[2] for p in base_pts])
    print("[3/3] result")
    print(f"      reprojection error : {err:.2f} px")
    print(f"      touch-plane z      : {z.mean() * 1000:.1f} mm "
          f"(spread {np.ptp(z) * 1000:.1f} mm -- large spread means sloppy touches)")
    print(f"      camera position    : {np.round(T_base_cam[:3, 3], 4)}")
    print("      camera rotation    :")
    print(np.round(T_base_cam[:3, :3], 4))

    result = {
        "R_base_cam": T_base_cam[:3, :3].tolist(),
        "p_base_cam": T_base_cam[:3, 3].tolist(),
        "K": K.tolist(),
        "reproj_px": err,
        # The points the solve actually used: board corners snapped to the
        # board's own grid, sheet corners as measured.  The raw touches are
        # kept beside them for traceability.
        "base_points": [list(map(float, p)) for p in solve_base],
        "base_points_raw": [list(map(float, p)) for p in base_pts],
        "grid_square_mm": square_mm,
        "snap_rms_mm": snap_rms,
        "snap_worst_mm": float(snap_err.max() * 1000),
        "pixel_points": [list(map(float, p)) for p in solve_pix],
        "n_points": len(have),
        "n_board_points": len(board_have),
        "region_corners_px": {k: [float(v[0]), float(v[1])]
                              for k, v in region.items()} if region else None,
        "reproj_px_board_only": (None if not region_have else err9),
        "tcp_offset": args.tcp_offset,
        "offset_m": [0.0, 0.0, 0.0],
        "used_ids": have,
        "dropped_ids": [c for c in chosen if c not in grasped],
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    OUT.write_text(json.dumps(result, indent=2))
    (RUN / "extrinsics.json").write_text(json.dumps(result, indent=2))
    (RUN / "result.json").write_text(json.dumps(
        {"reproj_px": err,
         "grid_square_mm": square_mm,
         "snap_rms_mm": snap_rms,
         "snap_worst_mm": float(snap_err.max() * 1000),
         "touch_z_mean_mm": float(z.mean() * 1000),
         "touch_z_spread_mm": float(np.ptp(z) * 1000),
         "touch_span_mm": [float(np.ptp(xs) * 1000), float(np.ptp(ys) * 1000)],
         "camera_axis_tilt_deg": float(np.degrees(np.arccos(
             min(1.0, abs(float(T_base_cam[2, 2])))))),
         "camera_pos": T_base_cam[:3, 3].tolist()},
        indent=2))
    print(f"      saved {OUT}")
    print(f"      archived in {RUN}/extrinsics.json")


if __name__ == "__main__":
    main()

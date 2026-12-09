"""Re-derive GRASP_FRAMES from where the white sheet is now.

    ~/.venvs/graspnet/bin/python update_grasp_frame.py

The grasp frame is the sheet, inset by 25 mm (so the corner tape stays out).
When the sheet is moved or re-taped, the four corners move with it and the
constant in the pipeline has to follow.  This measures the new corners through
the CURRENT camera calibration -- no arm, no touching, nothing moves -- and
prints the tuple to paste into ``GRASP_FRAMES``.

It also prints, per corner, the clearance to the camera-mount face, because
that guard -- not the paper -- is what limits how far from the arm the usable
area reaches: a top-down grasp lifts the wrist to z ~ 0.35, where the leaning
face is already at y ~ 0.40.

Capture only: the camera is opened and closed, the arm and the gripper are not
touched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from litearm_paths import ROOT, add_root  # noqa: E402

add_root()
import real_pick_anygrasp_only as rp
from extrinsics import cam_to_base

HERE = ROOT                # the data files live in the project root
INSET_M = 0.025
#: Wrist height during a 100 mm lift above a grasp -- what the mount guard sees.
WRIST_Z = 0.35


def order_quad(q):
    q = np.asarray(q, float)
    c = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    return np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)


def inset(poly, d):
    """Shrink a convex polygon by *d* metres (parallel offset per edge)."""
    out = []
    n = len(poly)
    lines = []
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        e = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-e[1], e[0]])
        if np.dot(nrm, poly.mean(axis=0) - a) < 0:
            nrm = -nrm
        lines.append((a + nrm * d, e))
    for i in range(n):
        p1, e1 = lines[i - 1]
        p2, e2 = lines[i]
        A = np.array([[e1[0], -e2[0]], [e1[1], -e2[1]]])
        t = np.linalg.solve(A, p2 - p1)[0]
        out.append(p1 + t * e1)
    return np.array(out)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rgb", type=Path, help="use a saved frame instead")
    ap.add_argument("--depth", type=Path, help="its depth (.npy, millimetres)")
    args = ap.parse_args(argv)
    if args.rgb:
        bgr = cv2.imread(str(args.rgb))
        depth = np.load(args.depth) if args.depth else None
        K = np.array([[910.5291137695312, 0.0, 645.0626220703125],
                      [0.0, 909.6194458007812, 383.6948547363281],
                      [0.0, 0.0, 1.0]])
    else:
        bgr, depth, K = rp.capture()
        rp.camera_close()
    # The sheet is the brightest large thing on the table, and the frame is
    # aimed at it, so its brightness is measured from the middle of the image
    # and everything above 85 % of that is sheet.  (find_white_region() cannot
    # be used here: it also keeps bright table and returns the sheet in one or
    # more pieces depending on where the arm is standing.)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    V = hsv[:, :, 2]
    h, w = V.shape
    mid = V[h // 2 - 60:h // 2 + 60, w // 2 - 60:w // 2 + 60]
    paper_v = float(np.percentile(mid, 85))
    thr = 0.85 * paper_v
    on_table = (depth > 550) & (depth < 850)
    # The wood is saturated (S 97-123) and the sheet is not (39-52), so a
    # saturation cap keeps the bright strip of table below the sheet out
    # of the fit -- without it the rectangle came back 70 px too tall.
    S = hsv[:, :, 1]
    m = ((V > thr) & (S < 75) & on_table).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    # A bright sliver running off the sheet's edge (a strip of the desk, a
    # reflection) stretches the minimum-area rectangle by centimetres: measured
    # 2026-11-26, a 40 px tab on the left pushed two corners 30-39 mm out in
    # +x.  Eroding cuts thin protrusions before the fit, so the rectangle is
    # fitted to the sheet's body and then grown back by the same amount.
    erode = 12
    m = cv2.erode(m, np.ones((2 * erode + 1, 2 * erode + 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        print("no white sheet found -- check the view")
        return 1
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    pts = np.argwhere(lab == i)[:, ::-1].astype(np.int32)
    (cx, cy), (w_, h_), ang = cv2.minAreaRect(pts)
    w_, h_ = w_ + 2 * erode, h_ + 2 * erode
    quad = order_quad(cv2.boxPoints(((cx, cy), (w_, h_), ang)))
    print(f"sheet in the frame: {w_:.0f} x {h_:.0f} px, {ang:+.1f} deg, "
          f"{st[i, cv2.CC_STAT_AREA]} px  (cut V > {thr:.0f}, centre reads "
          f"{paper_v:.0f})")

    base = []
    for u, v in quad:
        u, v = int(round(u)), int(round(v))
        zs = depth[max(0, v - 4):v + 5, max(0, u - 4):u + 5]
        zs = zs[zs > 0].astype(float) / 1000.0
        if zs.size == 0:
            print(f"  no depth at ({u},{v}) -- is the corner on the sheet?")
            return 1
        z = float(np.median(zs))
        cam = np.array([(u - K[0, 2]) * z / K[0, 0],
                        (v - K[1, 2]) * z / K[1, 1], z])
        base.append(cam_to_base(cam))
    base = np.array(base)
    print("\ncorner        base (mm)          mount-face clearance")
    mp = json.loads((HERE / "mount_plane.json").read_text())
    nn = np.asarray(mp["normal"], float)
    p0 = np.asarray(mp["point"], float)
    for label, p in zip(("TL", "TR", "BR", "BL"), base):
        c = float(nn @ np.array([p[0], p[1], WRIST_Z]) - nn @ p0) * 1000
        print(f"  {label}  ({p[0]*1000:+7.0f},{p[1]*1000:+7.0f})   "
              f"at wrist height: {c:+6.0f} mm (need 30)")

    q = inset(base[:, :2], INSET_M)
    print(f"\nGRASP_FRAMES = (\n    (\n"
          + "".join(f"        ({x:+.3f}, {y:+.3f}),\n" for x, y in q)
          + "    ),\n)")
    print(f"  frame size {np.ptp(q[:, 0])*1000:.0f} x {np.ptp(q[:, 1])*1000:.0f} mm, "
          f"y {q[:, 1].min():.3f}..{q[:, 1].max():.3f}")

    # How close the frame's worst corner would come to the mount at wrist
    # height -- the MINIMUM clearance, that is the one the guard trips on.
    worst = min(float(nn @ np.array([x, y, WRIST_Z]) - nn @ p0)
                for x, y in q)
    print(f"\nfurthest corner at wrist height: {worst*1000:+.0f} mm "
          f"(need >= 30)")
    if worst < 0.030:
        need = (0.030 - worst) / 0.2966            # metres down the slope
        print(f"  -> that strip is not graspable.  Moving the sheet {need*1000:.0f}"
              f" mm toward the arm would put the whole frame inside")
    else:
        print("  -> the whole frame is inside the guard")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

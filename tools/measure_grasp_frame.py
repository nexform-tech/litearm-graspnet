"""Measure the four black-tape right-angle marks and print GRASP_FRAMES.

    ~/.venvs/graspnet/bin/python measure_grasp_frame.py
    ~/.venvs/graspnet/bin/python measure_grasp_frame.py --rgb f.png --depth d.npy

The grasp boundary is the operator's four tape L's on the white sheet, not the
paper's edge.  The corner of each mark is its INNER VERTEX -- the concave point
where the two strips meet, i.e. the point of the mark nearest the sheet's
centre.  Taking "the point closest to the centre" instead lands 40-60 px out on
marks whose horizontal arm points inward, which is why the concavity test is
used.

Camera only: nothing moves, no arm, no gripper.  The sheet must be visible with
the arm out of the frame; the corners are projected onto the sheet's plane
(z = -0.0165) rather than through the depth, because tape is black and its
depth is not trustworthy.

Output: the tuple to paste into GRASP_FRAMES, the quad's size, and each
corner's clearance to the camera-mount face at wrist height.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from litearm_paths import ROOT, add_root  # noqa: E402

add_root()
import real_pick_anygrasp_only as rp
from extrinsics import R_BASE_CAM, P_BASE_CAM, OFFSET

HERE = ROOT                # the data files live in the project root
PLANE_Z = -0.0165          # the sheet, from the thirteen-point calibration
WRIST_Z = 0.35             # wrist height during a 100 mm lift
K_DEFAULT = np.array([[910.5291137695312, 0.0, 645.0626220703125],
                      [0.0, 909.6194458007812, 383.6948547363281],
                      [0.0, 0.0, 1.0]])


def sheet_quad(bgr, depth):
    """The white sheet as a 4x2 pixel quad, ordered TL, TR, BR, BL."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    V, S = hsv[:, :, 2], hsv[:, :, 1]
    h, w = V.shape
    paper_v = float(np.percentile(
        V[h // 2 - 60:h // 2 + 60, w // 2 - 60:w // 2 + 60], 85))
    m = ((V > 0.85 * paper_v) & (S < 75) &
         (depth > 550) & (depth < 850)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    m = cv2.erode(m, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    pts = np.argwhere(lab == i)[:, ::-1].astype(np.int32)
    (cx, cy), (ww, hh), ang = cv2.minAreaRect(pts)
    box = cv2.boxPoints(((cx, cy), (ww + 24, hh + 24), ang))
    c = box.mean(axis=0)
    box = box[np.argsort(np.arctan2(box[:, 1] - c[1], box[:, 0] - c[0]))]
    return np.roll(box, -int(np.argmin(box.sum(axis=1))), axis=0)


def tape_vertex(comp, centre):
    """Inner vertex of an L-shaped mark: the concave corner nearest the centre."""
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    ap = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True),
                          True).reshape(-1, 2)
    best, best_d = None, 1e9
    for k in range(len(ap)):
        a, b, c = ap[k - 1], ap[k], ap[(k + 1) % len(ap)]
        cross = float((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) *
                      (c[0] - b[0]))
        if cross > 0:                        # concave for this orientation
            d = float(np.hypot(b[0] - centre[0], b[1] - centre[1]))
            if d < best_d:
                best, best_d = b, d
    if best is None:                         # not an L: fall back to nearest
        ys, xs = np.nonzero(comp)
        d = np.hypot(xs - centre[0], ys - centre[1])
        best = np.array([xs[int(np.argmin(d))], ys[int(np.argmin(d))]])
    return best


def to_base(u, v, K):
    d = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    ray = R_BASE_CAM @ d
    t = (PLANE_Z - (P_BASE_CAM + OFFSET)[2]) / ray[2]
    return P_BASE_CAM + OFFSET + t * ray


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rgb", type=Path, help="use a saved frame")
    ap.add_argument("--depth", type=Path, help="its depth (.npy, millimetres)")
    ap.add_argument("--out", type=Path, default=Path("/tmp/grasp_frame.png"))
    args = ap.parse_args(argv)
    if args.rgb:
        bgr = cv2.imread(str(args.rgb))
        depth = np.load(args.depth)
        K = K_DEFAULT
    else:
        bgr, depth, K = rp.capture()
        rp.camera_close()

    # Anchor on the frame the pipeline is using NOW, projected into this
    # image, not on a freshly detected sheet: the sheet detector moved its own
    # corners by up to 100 px between frames (a shadow on one edge, an object
    # near another), and every mark search then started from the wrong place.
    # The marks themselves have not moved, only their measurement is repeated.
    scene = {"K": K}
    sq = np.array([rp._pixel(scene, np.array([x, y, rp.TABLE_Z]))
                   for x, y in rp.GRASP_FRAMES[0]], float)
    if not np.all(np.isfinite(sq)):
        print("the current frame does not project into this view")
        return 1
    centre = sq.mean(axis=0)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    dark = ((hsv[:, :, 2] < 90) & (depth > 550) & (depth < 850)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(dark, 8)

    vis = bgr.copy()
    cv2.polylines(vis, [sq.astype(np.int32)], True, (255, 0, 0), 2)
    verts = []
    for corner in sq:
        best, bd = None, 1e9
        for j in range(1, n2):
            # 1500 px, not 200: a shadow splits a mark into fragments, and the
            # nearest fragment's "concave vertex" is then somewhere else
            # entirely -- measured 2026-11-26, TL jumped 50 mm between runs.
            if st2[j, cv2.CC_STAT_AREA] < 1500:
                continue
            ys, xs = np.nonzero(lab2 == j)
            d = float(np.min(np.hypot(xs - corner[0], ys - corner[1])))
            if d < bd:
                best, bd = j, d
        if best is None or bd > 120:
            print(f"no tape mark within 120 px of {corner.round(0)} "
                  f"(nearest {bd:.0f} px) -- has the marking moved a long way?")
            return 1
        v = tape_vertex((lab2 == best).astype(np.uint8), centre)
        print(f"  corner {corner.round(0)} -> mark {best} "
              f"({int(st2[best, cv2.CC_STAT_AREA])} px, {bd:.0f} px away), "
              f"vertex ({v[0]},{v[1]})")
        verts.append((int(v[0]), int(v[1])))
        cv2.circle(vis, tuple(map(int, v)), 9, (0, 255, 0), 3)
        cv2.putText(vis, f"{v[0]},{v[1]}", (int(v[0]) + 12, int(v[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imwrite(str(args.out), vis)

    base = np.array([to_base(u, v, K) for u, v in verts])
    print("tape vertices (base, mm):")
    for name, p in zip(("TL", "TR", "BR", "BL"), base):
        print(f"  {name} ({p[0]*1000:+7.0f},{p[1]*1000:+7.0f})")
    print("\nsides (mm):")
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        print(f"  {np.linalg.norm(base[a][:2]-base[b][:2])*1000:.0f}")
    print(f"size {np.ptp(base[:, 0])*1000:.0f} x {np.ptp(base[:, 1])*1000:.0f} mm, "
          f"y {base[:, 1].min():.3f}..{base[:, 1].max():.3f}")
    print("\nGRASP_FRAMES = (\n    (\n"
          + "".join(f"        ({x:+.3f}, {y:+.3f}),\n" for x, y in base[:, :2])
          + "    ),\n)")

    mp = json.loads((HERE / "mount_plane.json").read_text())
    nn = np.asarray(mp["normal"], float)
    p0 = np.asarray(mp["point"], float)
    print("\nmount-face clearance at wrist height (need >= 30 mm):")
    for name, p in zip(("TL", "TR", "BR", "BL"), base):
        c = float(nn @ np.array([p[0], p[1], WRIST_Z]) - nn @ p0) * 1000
        print(f"  {name} {c:+6.0f} mm")
    print(f"\nannotated frame -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

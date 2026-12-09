"""Is the object you just put down far enough from the marked boundary?

    ~/.venvs/graspnet/bin/python edge_clearance.py
    ~/.venvs/graspnet/bin/python edge_clearance.py --min-mm 30 --no-show
    ~/.venvs/graspnet/bin/python edge_clearance.py --rgb f.png --depth d.npy

Live window: put the object anywhere on the sheet, read the verdict.

    TOO CLOSE   <min> mm      the object's EDGE is nearer than --min-mm to the
                              boundary, or it crosses it
    OK          <min> mm      every edge is at least --min-mm inside

The boundary is GRASP_FRAMES -- the four black-tape right angles -- not the
paper's edge, and the distance is measured from the object's PIXELS, not from
its centre: a 100 mm block whose centre is 50 mm inside the line still hangs
over it.

Which pixels count as "the object": the same mask the pipeline uses (colour OR
height over the sheet), as connected components whose centroid lies inside the
boundary.  That keeps the tape (its centroid sits outside the frame) and the
arm (above the sheet, also outside) out, while an object placed on the line
still counts -- which is the case this tool exists to catch.

No arm, no gripper, nothing moves.  The camera is opened and closed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from litearm_paths import add_root  # noqa: E402

add_root()
import real_pick_anygrasp_only as rp
from extrinsics import cam_to_base_many

K_DEFAULT = np.array([[910.5291137695312, 0.0, 645.0626220703125],
                      [0.0, 909.6194458007812, 383.6948547363281],
                      [0.0, 0.0, 1.0]])
#: A blob smaller than this is not judged.  700 px is ~26 x 26 mm at this
#: camera height; the ceiling exists because the sheet's own FOLD CRESTS
#: read 10-30 mm high in the depth map and the height path then calls them
#: objects -- measured 2026-11-27, a 476 px crease near the bottom edge was
#: the closest "object" at 12.5 mm and drove the verdict while both real
#: boxes sat 55-65 mm inside.
MIN_AREA_PX = 700


def signed_distance(quad, pts):
    """Signed distance from (N, 2) points to a convex quad; inside is positive."""
    q = np.asarray(quad, float)
    c = q.mean(axis=0)
    out = np.full(len(pts), np.inf)
    for i in range(len(q)):
        a, b = q[i], q[(i + 1) % len(q)]
        e = b - a
        e = e / np.linalg.norm(e)
        n = np.array([-e[1], e[0]])
        if np.dot(n, c - a) < 0:            # point the normal inside
            n = -n
        out = np.minimum(out, (pts - a) @ n)
    return out


def analyse(bgr, depth, K, min_m, min_area=MIN_AREA_PX):
    """(worst signed clearance, kept components, quads) for one frame.

    "The object" is what the PIPELINE would grasp: ``pickable_blobs`` after its
    own filters (area bounds, the flat/tape rule, the centre inside the marked
    area).  A raw mask is not enough -- measured 2026-11-27, a 20 mm depth
    artefact on blank paper became a phantom "object" 13 mm from the boundary
    and drove the verdict, while the two real boxes sat 90 mm inside.
    """
    far = {"flange": np.array([5.0, 5.0, 5.0]), "tip": np.array([5.0, 5.0, 5.0])}
    scene = rp._look_from_frame(bgr, depth, K, far)
    blobs = [b for b in rp.pickable_blobs(scene, far)
             if b.get("area", 0) >= min_area]
    quads = [np.asarray(q, float) for q in rp.GRASP_FRAMES]
    quad = quads[0]
    mask = scene.get("objects")
    worst, keep = np.inf, []
    if mask is None or not blobs:
        return worst, keep, quads
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    seen = set()
    for b in blobs:
        uv = rp._pixel(scene, np.asarray(b["center"], float))
        if uv is None:
            continue
        u, v = int(round(uv[0])), int(round(uv[1]))
        if not (0 <= u < mask.shape[1] and 0 <= v < mask.shape[0]):
            continue
        k = int(lab[v, u])
        if k == 0 or k in seen:
            continue
        seen.add(k)
        ys, xs = np.nonzero(lab == k)
        z = depth[ys, xs].astype(float) / 1000.0
        ok = z > 0
        if ok.sum() < 50:
            continue
        pc = np.stack([(xs[ok] - K[0, 2]) * z[ok] / K[0, 0],
                       (ys[ok] - K[1, 2]) * z[ok] / K[1, 1], z[ok]], axis=1)
        base = cam_to_base_many(pc)[:, :2]
        d = signed_distance(quad, base)
        worst = min(worst, float(np.min(d)))
        keep.append((xs[ok], ys[ok], base, d))
    return worst, keep, quads


def draw(bgr, keep, quads, worst, min_m):
    vis = bgr.copy()
    for q in quads:
        uv = [rp._pixel({"K": K_DEFAULT}, np.array([x, y, rp.TABLE_Z])) for x, y in q]
        if all(u is not None for u in uv):
            cv2.polylines(vis, [np.array(uv, np.int32)], True, (0, 0, 255), 3)
    for xs, ys, base, d in keep:
        comp = np.zeros(bgr.shape[:2], np.uint8)
        comp[ys, xs] = 255
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)
        k = int(np.argmin(d))
        uv = rp._pixel({"K": K_DEFAULT}, np.array([base[k][0], base[k][1],
                                                  rp.TABLE_Z]))
        if uv is not None:
            cv2.circle(vis, tuple(map(int, uv)), 9, (0, 255, 255), 3)
    if not np.isfinite(worst):
        text, colour = "NO OBJECT ON THE SHEET", (200, 200, 200)
    elif worst < min_m:
        text, colour = f"TOO CLOSE  {worst*1000:.0f} mm", (0, 0, 255)
    else:
        text, colour = f"OK  {worst*1000:.0f} mm", (0, 200, 0)
    cv2.putText(vis, text, (25, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8)
    cv2.putText(vis, text, (25, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.6, colour, 3)
    cv2.putText(vis, f"need >= {min_m*1000:.0f} mm from the tape boundary",
                (25, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    return vis


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--min-mm", type=float, default=40.0,
                    help="required gap between the object's edge and the "
                         "boundary (operator's call, 2026-11-27: 40 mm)")
    ap.add_argument("--rgb", type=Path, help="use a saved frame instead")
    ap.add_argument("--depth", type=Path, help="its depth (.npy, millimetres)")
    ap.add_argument("--min-area", type=int, default=MIN_AREA_PX,
                    help="ignore blobs smaller than this many pixels "
                         "(the sheet's fold crests show up there)")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--out", type=Path, help="write the annotated frame here")
    args = ap.parse_args(argv)
    min_m = args.min_mm / 1000.0

    def one(bgr, depth, K):
        worst, keep, quads = analyse(bgr, depth, K, min_m, args.min_area)
        vis = draw(bgr, keep, quads, worst, min_m)
        if not np.isfinite(worst):
            verdict = "NO OBJECT"
        elif worst < min_m:
            verdict = "TOO CLOSE"
        else:
            verdict = "OK"
        return verdict, worst, vis

    if args.rgb:
        bgr = cv2.imread(str(args.rgb))
        depth = np.load(args.depth).astype(np.float32)
        verdict, worst, vis = one(bgr, depth, K_DEFAULT)
        print(f"{verdict}  {worst*1000:.0f} mm (need {args.min_mm:.0f})")
        if args.out:
            cv2.imwrite(str(args.out), vis)
            print(f"wrote {args.out}")
        return 0

    print("edge_clearance: put the object down and read the window; q quits")
    last = None
    while True:
        bgr, depth, K = rp.capture()
        verdict, worst, vis = one(bgr, depth, K)
        line = (f"  {verdict:9s} {worst*1000:6.1f} mm (need {args.min_mm:.0f})"
                if np.isfinite(worst) else f"  {verdict}")
        if line != last:
            print(line, flush=True)
            last = line
        if args.out:
            cv2.imwrite(str(args.out), vis)
        if not args.no_show:
            cv2.imshow("edge_clearance", vis)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
        elif args.out:
            break
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

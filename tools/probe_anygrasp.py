"""Capture a few frames, list AnyGrasp's ranking, and show and save the pictures.

Self-contained: it does not import preview_anygrasp.py.  It imports the
AnyGrasp-only pipeline (``real_pick_anygrasp_only``) for its pure vision
helpers and constants, and for the grasp rule the overlay is checked against.
No robot: no arm, no gripper, nothing moves.

Each captured frame pops up in its own window (``--no-show`` to suppress) and
is written next to it, so the printed list can be checked against what the
camera actually saw:

    /tmp/probe_frame{N}_raw.png     the frame as captured
    /tmp/probe_frame{N}_grasps.png  the same frame with every candidate drawn
    /tmp/probe_frame{N}_depth.npy   raw depth, for offline replay
    /tmp/probe_frame{N}_height.png  height over the fitted paper plane

Depth carries the same +DEPTH_OFFSET_MM as the pipeline's capture(), so the z
printed here is the z the arm would be commanded to -- without it every height
would read 38 mm low and the probe would disagree with the pipeline.

Grasps are coloured by the model's own ranking, the way GraspNet's demo does
it -- red = first choice, fading to blue -- and drawn as the gripper outline
(two fingers + base bar + tail), not an arrow.

    ~/.venvs/graspnet/bin/python probe_anygrasp.py               # 3 frames
    ~/.venvs/graspnet/bin/python probe_anygrasp.py --frames 5 --top 15
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from litearm_paths import add_root

HOME = add_root()

import real_pick_anygrasp_only as rp       # noqa: E402  (the pipeline in use)
from anygrasp_client import AnyGraspClient, quat_wxyz_to_R   # noqa: E402

GREY = (170, 170, 170)
ROI_BOX = (80, 80, 80)
EXECUTED = (255, 255, 0)          # cyan: the pose the arm would actually use
# GraspNet's own gripper model (graspnetAPI plot_gripper_pro_max): x is the
# approach, y the closing direction, z the plate thickness.  AnyGrasp returns
# the width but not the finger reach, so the depth is a constant here.
GRIPPER_DEPTH = 0.03
FINGER_W = 0.004
DEPTH_BASE = 0.02
TAIL = 0.04


# --------------------------------------------------------------------------
# Camera
# --------------------------------------------------------------------------
class Camera:
    def __init__(self):
        import pyrealsense2 as rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        prof = self.pipe.start(cfg)
        sensor = prof.get_device().first_depth_sensor()
        self.scale = sensor.get_depth_scale()
        if sensor.supports(rs.option.emitter_enabled):
            sensor.set_option(rs.option.emitter_enabled, 1.0)
        self.align = rs.align(rs.stream.color)
        intr = (prof.get_stream(rs.stream.color)
                .as_video_stream_profile().get_intrinsics())
        self.K = np.array([[intr.fx, 0, intr.ppx],
                           [0, intr.fy, intr.ppy], [0, 0, 1.0]])
        for _ in range(30):          # let exposure and the IR pattern settle
            self.pipe.wait_for_frames()
        time.sleep(0.5)

    def read(self, n=5):
        """One frame pair, depth medianed over *n* frames -- as capture() does.

        A single frame carries enough depth noise to move every candidate by a
        centimetre, and on a 16 mm cube that was the whole difference: measured
        on the red cube at (-0.018,+0.398), one frame gave no candidate nearer
        than 59 mm, while the median of five put seven candidates 11-14 mm from
        its centre.  The probe has to see what the pipeline sees.
        """
        rgbs, depths = [], []
        for _ in range(max(1, int(n))):
            fs = self.align.process(self.pipe.wait_for_frames())
            rgbs.append(np.asanyarray(fs.get_color_frame().get_data()).copy())
            depths.append(np.asanyarray(fs.get_depth_frame().get_data())
                          .astype(np.float32))
        bgr = rgbs[len(rgbs) // 2]
        depth = np.median(np.stack(depths), axis=0) * self.scale * 1000
        # Same correction as the pipeline's capture(): the depth chain reads
        # ~38 mm near at this distance, and without this every z printed below
        # would be 38 mm away from what the arm is actually told.
        depth = np.clip(depth + rp.DEPTH_OFFSET_MM, 0, 65535).astype(np.uint16)
        return bgr, depth

    def close(self):
        try:
            self.pipe.stop()
        except Exception:  # noqa: BLE001 - teardown must not mask real errors
            pass


# --------------------------------------------------------------------------
# Vision: the pick pipeline's gate, copied so both stay independent programs
# --------------------------------------------------------------------------
#: What counts as "standing on the table": this far above the fitted paper
#: plane.  Measured on the real rig the plane residual is ~3 mm, the paper has
#: a raised fold that peaks at 13 mm, and a white case reads 19-21 mm -- 15 mm
#: separates them.  Note the height map is only trustworthy on *bright*
#: surfaces: the black tape roll reads +1 mm and the red cube +9 mm although
#: they stand 50 mm and 20 mm proud, because dark surfaces return a long depth.
#: Dark objects are therefore left to the colour path; height exists to add the
#: white ones.
MIN_OBJ_HEIGHT = 0.015
MAX_OBJ_HEIGHT = 0.15
#: Height blobs smaller than this are paper noise, not objects.
MIN_OBJ_AREA = 300


def fit_paper_plane(bgr, depth_mm, K, iters=200, tol=0.006):
    """RANSAC plane through the white paper: ``z = a + b*x + c*y``.

    A single z cannot describe this table -- the sheet is draped over one edge
    and the reconstruction tilts, so the white pixels spread over a few
    centimetres.  A plane is needed to answer "how high is this above the
    table", and the near-horizontal constraint keeps walls and the draped flap
    out of the fit.
    """
    _, _, _, base = rp.white_pixels(bgr, depth_mm, K)
    if base.shape[0] < 500:
        return None
    x0, x1, y0, y1 = rp.XY_LIMITS
    on_table = ((base[:, 0] > x0) & (base[:, 0] < x1) &
                (base[:, 1] > y0) & (base[:, 1] < y1))
    pts = base[on_table] if on_table.sum() >= 2000 else base
    if pts.shape[0] < 200:
        return None
    rng = np.random.default_rng(0)
    sample = pts
    if sample.shape[0] > 20000:
        sample = sample[rng.choice(sample.shape[0], 20000, replace=False)]
    best, best_n = None, -1
    for _ in range(iters):
        s = sample[rng.choice(sample.shape[0], 3, replace=False)]
        normal = np.cross(s[1] - s[0], s[2] - s[0])
        ln = float(np.linalg.norm(normal))
        if ln < 1e-9:
            continue
        normal /= ln
        if abs(normal[2]) < 0.9:          # near-horizontal only
            continue
        d = -float(normal @ s[0])
        count = int((np.abs(sample @ normal + d) < tol).sum())
        if count > best_n:
            best_n, best = count, (normal, d)
    if best is None or best_n < 200:
        return None
    inl = pts[np.abs(pts @ best[0] + best[1]) < tol]
    A = np.c_[np.ones(inl.shape[0]), inl[:, 0], inl[:, 1]]
    coef, *_ = np.linalg.lstsq(A, inl[:, 2], rcond=None)
    resid = inl[:, 2] - A @ coef
    return {"a": float(coef[0]), "b": float(coef[1]), "c": float(coef[2]),
            "resid": float(np.std(resid)), "inliers": int(inl.shape[0]),
            "n": int(pts.shape[0])}


def height_above_plane(depth_mm, K, plane):
    """Height over the paper for every pixel, in metres (nan where no depth)."""
    z = depth_mm.astype(np.float32) / 1000.0
    valid = z > 0
    zz = np.where(valid, z, 1.0)
    h, w = depth_mm.shape
    u = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w))
    v = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], (h, w))
    cam = np.stack([(u - K[0, 2]) * zz / K[0, 0],
                    (v - K[1, 2]) * zz / K[1, 1], zz], axis=-1)
    base = cam @ rp.R_BASE_CAM.T + rp.P_BASE_CAM + rp.OFFSET
    plane_z = plane["a"] + plane["b"] * base[..., 0] + plane["c"] * base[..., 1]
    return np.where(valid, base[..., 2] - plane_z, np.nan)


def table_area(height, tol=0.006, min_area=20000):
    """The flat part of the paper: the plane's inliers, holes filled.

    Needed because "height above the plane" alone is not enough: the sheet is
    draped over one edge, and there the surface simply *is* 10-30 mm off the
    fitted plane, so every draped pixel would look like an object.  The drape
    is not an inlier, so it falls outside this area; the objects are holes
    inside it and get filled back in.
    """
    if height is None:
        return None
    flat = np.zeros(height.shape, np.uint8)
    flat[np.abs(np.nan_to_num(height, nan=1.0)) < tol] = 255
    flat = cv2.morphologyEx(flat, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(flat)
    best, best_a = -1, 0
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        if a > best_a:
            best, best_a = i, a
    if best < 0 or best_a < min_area:
        return None
    cnts, _ = cv2.findContours((lab == best).astype(np.uint8),
                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros(height.shape, np.uint8)
    cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
    return filled.astype(bool)


def blobs_from_height(height, area, depth_mm, K, mat_mask):
    """Objects found by height instead of colour -- white objects included.

    ``object_centroids`` keys the mask off colour, so the height mask is
    painted black into a throw-away image and reused: the geometry (centroid,
    ``minAreaRect``, short side) is then computed exactly as for any other
    object.
    """
    mask = np.zeros(depth_mm.shape, np.uint8)
    keep = (height > MIN_OBJ_HEIGHT) & (height < MAX_OBJ_HEIGHT)
    if area is not None:
        keep &= area                       # only on the flat paper
    mask[keep] = 255
    if mat_mask is not None:
        mask[mat_mask] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    fake = np.full(depth_mm.shape + (3,), 255, np.uint8)
    fake[mask > 0] = 0
    return [b for b in rp.object_centroids(fake, depth_mm, K, mat_mask,
                                            height=height)
            if b["area"] >= MIN_OBJ_AREA]


def merge_blobs(primary, extra, radius=0.035):
    """Keep the colour blobs, add the height ones that are not duplicates."""
    out = list(primary)
    for b in extra:
        if any(np.linalg.norm(b["center"][:2] - c["center"][:2]) < radius
               for c in out):
            continue
        out.append(b)
    return out


def build_scene(bgr, depth_mm, K):
    """Everything the gate needs, including a height map over the paper."""
    mat = rp.find_black_region(bgr, depth_mm, K)
    work = rp.find_white_region(bgr, depth_mm, K)
    if work is not None and mat is not None:
        work = work & ~mat["mask"]        # nothing on the cloth is fair game
    mat_mask = mat["mask"] if mat else None
    plane = fit_paper_plane(bgr, depth_mm, K)
    height = height_above_plane(depth_mm, K, plane) if plane is not None else None
    area = table_area(height)
    colour_blobs = rp.object_centroids(bgr, depth_mm, K, mat_mask,
                                        height=height)
    depth_blobs_ = (blobs_from_height(height, area, depth_mm, K, mat_mask)
                    if height is not None else [])

    # One "is there an object under this pixel" mask, from both sources: dark
    # and coloured things come from colour, white things from height.  The gate
    # tests membership here instead of asking "is this pixel white paper" --
    # that question cannot be answered for a white object.
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    objects = ((hsv[:, :, 1] > rp.OBJECT_MIN_S) | (hsv[:, :, 2] < 100)) & \
              (depth_mm > 450) & (depth_mm < 800)
    if height is not None:
        objects |= ((height > MIN_OBJ_HEIGHT) & (height < MAX_OBJ_HEIGHT)
                    & (area if area is not None else True))
    if mat_mask is not None:
        objects &= ~mat_mask
    objects = cv2.morphologyEx(objects.astype(np.uint8), cv2.MORPH_OPEN,
                               np.ones((3, 3), np.uint8)).astype(bool)

    return {"bgr": bgr, "depth_mm": depth_mm, "K": K, "mat": mat,
            "work": work, "plane": plane, "height": height, "table": area,
            "objects": objects,
            "blobs": merge_blobs(colour_blobs, depth_blobs_),
            "n_colour": len(colour_blobs), "n_depth": len(depth_blobs_),
            # No arm here, so the "on the robot" test in pickable_blobs() gets
            # a capsule far off the table -- it just needs the key.
            "geom": {"flange": np.array([5.0, 5.0, 5.0]),
                     "tip": np.array([5.0, 5.0, 4.0])}}


def on_object(scene, p_base, pad=2):
    """Is there an object under this point, by colour *or* by height?"""
    mask = scene.get("objects")
    uv = base_to_pixel(scene["K"], p_base)
    if mask is None or uv is None:
        return True                       # no mask to judge by: don't veto
    u, v = uv
    if not (pad <= u < mask.shape[1] - pad and pad <= v < mask.shape[0] - pad):
        return False
    return bool(mask[v - pad:v + pad + 1, u - pad:u + pad + 1].any())


def show_frame(index, total, image, scale=0.5):
    """Pop the frame up in its own window, tiled left to right.

    Returns the window name, or "" when there is no display to show it on.
    """
    try:
        small = cv2.resize(image, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
        name = f"frame {index}/{total} -- grasps"
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.imshow(name, small)
        cv2.moveWindow(name, (index - 1) * small.shape[1], 40)
        cv2.waitKey(1)                 # let the GUI pump its events
        return name
    except Exception as exc:  # noqa: BLE001 - headless run
        print(f"  (cannot open a window: {exc})")
        return ""


def save_height_visual(height, path, top=0.08):
    """Blue = on the paper, red = 80 mm up.  Black = no valid depth."""
    if height is None:
        return False
    h = np.clip(np.nan_to_num(height, nan=0.0), 0.0, top) / top
    vis = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)
    vis[np.isnan(height)] = 0
    cv2.imwrite(str(path), vis)
    return True


def height_at(scene, p_base, pad=2):
    """Median height over the paper under a base-frame point (metres)."""
    height = scene.get("height")
    if height is None:
        return None
    uv = base_to_pixel(scene["K"], p_base)
    if uv is None:
        return None
    u, v = uv
    if not (pad <= u < height.shape[1] - pad and pad <= v < height.shape[0] - pad):
        return None
    patch = height[v - pad:v + pad + 1, u - pad:u + pad + 1]
    patch = patch[~np.isnan(patch)]
    return float(np.median(patch)) if patch.size else None


def base_to_pixel(K, p):
    pc = rp.R_BASE_CAM.T @ (np.asarray(p, float) - rp.P_BASE_CAM - rp.OFFSET)
    if pc[2] <= 0.1:
        return None
    return (int(round(K[0, 0] * pc[0] / pc[2] + K[0, 2])),
            int(round(K[1, 1] * pc[1] / pc[2] + K[1, 2])))


def detect_all(client, scene, args):
    """The pipeline's own window policy, called rather than copied.

    ``--rois blobs`` (the pipeline's default) puts one window on each pickable
    object, ``fixed`` keeps the old grid; each window is then tried at the
    pipeline's ROI_SIZES ladder, SMALLEST FIRST, and a size only counts when at
    least one of its candidates lies within ROI_CENTRE_TOL of the object --
    otherwise the next size is tried.  ``--roi-size N`` forces that single size
    instead of the ladder, for comparing against an old run.

    Returns ``(candidates, [(u, v), ...])`` so the caller can draw the windows.
    """
    centres = rp.roi_centres_for(scene, [] if args.rois == "fixed"
                                 else scene["blobs"])
    sizes = (args.roi_size,) if args.roi_size else rp.ROI_SIZES
    cands, used = [], []
    for cu, cv_, base_c, start in centres:
        used.append((cu, cv_))
        chosen, fallback = None, None
        for size in (s for s in sizes if s >= start) or sizes:
            got = rp._detect_window(client, scene, cu, cv_, size)
            if base_c is None:
                near = got
            else:
                near = [c for c in got
                        if np.linalg.norm(
                            rp.cam_to_base(np.asarray(c["pose7_cam"])[:3])[:2]
                            - base_c[:2]) <= rp.ROI_CENTRE_TOL]
            print(f"       window ({cu},{cv_}) {size}px: {len(got)} candidates, "
                  f"{len(near)} on the object")
            if near:
                chosen = near
                break
            if got and fallback is None:
                fallback = got
        cands.extend(chosen if chosen is not None else (fallback or []))
    return cands, used


def verdict(scene, max_width, cand):
    """The pick pipeline's vision gate.  None = it would be graspable.

    Source of truth: ``real_pick_anygrasp_only.select_grasp()``.  Copied by
    design; if the two ever disagree, the pipeline is right.

    ``max_width`` is kept for the caller's use only: the pipeline's width gate
    is ``WIDTH_RANGE`` on the MODEL's predicted width (checked first, below),
    not the object's measured short side.
    """
    w = float(cand["width_m"])
    if not (rp.WIDTH_RANGE[0] <= w <= rp.WIDTH_RANGE[1]):
        return f"width {w*1000:.0f} mm"
    p7 = np.asarray(cand["pose7_cam"], dtype=float)
    pos = rp.cam_to_base(p7[:3])
    x0, x1, y0, y1 = rp.XY_LIMITS
    if not (x0 <= pos[0] <= x1 and y0 <= pos[1] <= y1):
        return f"xy ({pos[0]:+.2f},{pos[1]:+.2f})"
    if scene["work"] is None:
        return "no paper region in this frame"
    if not rp.in_region(scene, pos):
        return "outside the paper region"
    if not (rp.TABLE_Z + rp.GRASP_Z_RANGE[0] <= pos[2]
            <= rp.TABLE_Z + rp.GRASP_Z_RANGE[1]):
        return f"z {pos[2]:.3f}"
    if rp.on_mat(scene, pos):
        return "inside the dark-mat area"
    table = scene.get("table")
    uv = base_to_pixel(scene["K"], pos)
    if table is not None and uv is not None and not table[uv[1], uv[0]]:
        return "off the flat paper"          # drape, background, table edge
    # IS THERE AN OBJECT UNDER IT -- one question, answered by colour or by
    # height.  Asking "does this pixel look like white paper" cannot work for a
    # white object, and asking "is there a depth step in this window" fails in
    # the middle of a large flat one.
    if not on_object(scene, pos):
        h = height_at(scene, pos)
        extra = f", {h*1000:+.0f} mm above the paper" if h is not None else ""
        return f"bare table{extra}"
    # "on the robot" needs the arm's capsule -- skipped here on purpose.
    for b in scene["blobs"]:
        if np.linalg.norm(b["center"][:2] - pos[:2]) < 0.05:
            return None
    return "no object silhouette here"


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def rank_colour(rank, count):
    """Red for the best, fading to blue -- GraspNet's own colouring
    (``plot_gripper_pro_max``: r = score, b = 1 - score).  AnyGrasp returns no
    score, only the order, so the rank stands in for it."""
    t = 0.0 if count <= 1 else rank / (count - 1)
    return (int(255 * t), 0, int(255 * (1 - t)))       # BGR


def project(K, p):
    p = np.asarray(p, dtype=float)
    if p[2] <= 0.05:
        return None
    return (int(round(K[0, 0] * p[0] / p[2] + K[0, 2])),
            int(round(K[1, 1] * p[1] / p[2] + K[1, 2])))


def gripper_outline(p, approach, closing, width):
    """Two fingers, the base bar and the tail, around point *p*.

    ``approach`` points into the object, ``closing`` is the jaw axis.  Both are
    3-vectors in whatever frame the caller draws in.
    """
    approach = np.asarray(approach, float) / np.linalg.norm(approach)
    closing = np.asarray(closing, float)
    closing = closing / np.linalg.norm(closing)
    back = -(DEPTH_BASE + FINGER_W)
    reach = -(GRIPPER_DEPTH + DEPTH_BASE + FINGER_W)

    def at(x, y):
        return p + approach * x + closing * y

    return ((at(0.0, -width / 2), at(reach, -width / 2)),
            (at(0.0, width / 2), at(reach, width / 2)),
            (at(back, -width / 2), at(back, width / 2)),
            (at(back, 0.0), at(back - TAIL, 0.0)))


def executed_grasps(scene, cands, verdicts):
    """What the pick pipeline would command, one pose per object.

    Mirrors ``real_pick_anygrasp_only.select_grasp()`` step for step, calling
    the pipeline's own helpers rather than copying them, so this overlay cannot
    drift away from the arm:

    * the model decides both WHERE and HOW -- its point and its closing axis
      as given.  Nothing is measured on the object's silhouette and nothing is
      re-derived from it: no centroid override, no short side, no re-leveled
      jaw frame (operator's call, 2026-11-19: "只用 anygrasp 给的候选");
    * the only change applied to the pose is the arm's own reach limit:
      ``reachable_pose`` clamps the tilt to 20 deg, because a sideways approach
      puts the flange under the table;
    * AnyGrasp-only: no ring rule and no silhouette fallback -- an object the
      model proposed nothing usable for is drawn with nothing, because that is
      exactly what the pipeline does now;
    * the tool point is pushed back by ``FINGER_BELOW_GRASP`` along the tool
      axis (the pads straddle the FINGERTIP midpoint, not the tool point) and
      then lifted to the pipeline's height floor.

    No IK here: the joint-margin filter needs the arm, so a pose drawn here can
    still be rejected when the real pipeline runs.  If the two disagree, the
    pipeline is right.
    """
    out = []
    for b in scene["blobs"]:
        best = None
        for cand, why in zip(cands, verdicts):
            if why is not None:
                continue
            pos = rp.cam_to_base(np.asarray(cand["pose7_cam"])[:3])
            if np.linalg.norm(b["center"][:2] - pos[:2]) < 0.05:
                best = (cand, pos)
                break                       # first accepted = best rank
        if best is None:
            continue
        cand, pos = best
        p7 = np.asarray(cand["pose7_cam"], dtype=float)
        R_ag = quat_wxyz_to_R(p7[3:])
        R_cam = np.column_stack([np.cross(R_ag[:, 1], R_ag[:, 0]),
                                 R_ag[:, 1], R_ag[:, 0]])
        R = rp.reachable_pose(rp.R_BASE_CAM @ R_cam)
        pos = np.array(pos, float)

        # ---- the model's candidate, as given ----------------------------
        # No centroid override and no re-derived closing axis: the object's
        # silhouette is not measured for the plan any more (2026-11-19).
        kind = "model point"
        yaws = (0.0,)
        # The arm descends at PASS_OPEN_MM and closes on force; drawing the
        # object's own width here made the preview look tighter than the
        # execution.
        open_mm = float(rp.PASS_OPEN_MM)

        plane = scene.get("plane")
        # Same height rule as the pipeline, read from the pipeline's own code:
        # the LOWEST PAD CORNER, each against the paper MEASURED at its own
        # spot (the fitted plane is only the fallback).
        surf = lambda xx, yy: rp.surface_at(scene, plane, xx, yy)
        pos = np.asarray(pos, float).copy()
        pos[:2] = pos[:2] - rp.FINGER_BELOW_GRASP * np.asarray(R[:2, 2], float)
        pmin, _ = rp.pad_floor_z(R, yaws, open_mm, pos, surf)
        pos[2] = max(float(pos[2]),
                     rp.FLANGE_MIN_Z + rp.TCP_GRASP_CENTRE * float(R[2, 2]),
                     pmin)
        clear_m, corner = rp.pad_clearance(R, yaws, open_mm, pos, surf)
        out.append({"pos": pos, "approach": R[:, 2], "closing": R[:, 1],
                    "width": open_mm, "pad_clear": clear_m, "pad_corner": corner,
                    "kind": f"{kind}, corner {clear_m*1000:+.1f} mm"})
    return out


def draw_frame(bgr, K, scene, cands, verdicts, top, max_draw, labels=True,
               roi_centres=None, roi_size=None, label_limit=12):
    """The captured frame with the model's grasps and the executed pose.

    Thin coloured outlines are what AnyGrasp proposed.  Thick cyan outlines are
    what the pick pipeline would actually command for that object -- much
    fewer, because the pipeline replaces the orientation with the silhouette's.

    ``draw_top <= 0`` draws all accepted proposals (thin lines once there are
    many); only the first ``label_limit`` get a rank label.
    """
    view = bgr.copy()
    if roi_centres:
        for cu, cv_ in roi_centres:
            x0 = int(cu - roi_size / 2)
            y0 = int(cv_ - roi_size / 2)
            cv2.rectangle(view, (x0, y0), (x0 + roi_size, y0 + roi_size),
                          ROI_BOX, 1)
    accepted = sum(1 for v in verdicts if v is None)
    limit = accepted if top <= 0 else min(top, accepted)
    thickness = 2 if limit <= 15 else 1
    drawn = 0
    for i, (cand, why) in enumerate(zip(cands, verdicts)):
        p7 = np.asarray(cand["pose7_cam"], dtype=float)
        uv = project(K, p7[:3])
        if uv is None:
            continue
        if why is not None:
            if i < max_draw:
                cv2.circle(view, uv, 2, GREY, -1)
            continue
        colour = rank_colour(drawn, max(accepted - 1, 1))
        if drawn >= limit:
            cv2.circle(view, uv, 3, colour, -1)
            continue
        R = quat_wxyz_to_R(p7[3:])
        for a3, b3 in gripper_outline(p7[:3], R[:, 0], R[:, 1],
                                      float(cand["width_m"])):
            a, b = project(K, a3), project(K, b3)
            if a and b:
                cv2.line(view, a, b, colour, thickness)
        if labels and drawn < label_limit:
            cv2.putText(view, f"#{i}", (uv[0] + 5, uv[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
        drawn += 1

    # What the arm would actually do: one pose per object, in the base frame.
    # Drawn as the two pad contact lines plus the line between them, not as a
    # 3-D gripper outline: the executed approach is straight down, and a
    # vertical finger outline projects to a few pixels from this camera.
    if scene is not None:
        for g in executed_grasps(scene, cands, verdicts):
            p = np.asarray(g["pos"], float)
            c = np.asarray(g["closing"], float)
            c = c / np.linalg.norm(c)
            a = np.asarray(g["approach"], float)
            across = np.cross(a, c)
            n_across = np.linalg.norm(across)
            across = across / n_across if n_across > 1e-9 else None
            w = float(g["width"]) / 1000.0
            for s in (-1.0, 1.0):
                if across is None:
                    continue
                tip = p + c * s * w / 2.0
                u1 = base_to_pixel(K, tip - across * 0.012)
                u2 = base_to_pixel(K, tip + across * 0.012)
                if u1 and u2:
                    cv2.line(view, u1, u2, EXECUTED, 4)
            u1, u2 = base_to_pixel(K, p - c * w / 2.0), \
                base_to_pixel(K, p + c * w / 2.0)
            if u1 and u2:
                cv2.line(view, u1, u2, EXECUTED, 1)
            uv = base_to_pixel(K, p)
            if uv:
                cv2.putText(view, f"executed: {g['kind']}",
                            (uv[0] + 8, uv[1] + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, EXECUTED, 2)

    cv2.putText(view, f"accepted {accepted}, proposals drawn {drawn}   "
                      f"thin = model proposal (red first), thick cyan = what "
                      f"the arm would execute", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return view


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.31.64")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--gap", type=float, default=1.0,
                    help="seconds between frames")
    ap.add_argument("--top", type=int, default=10,
                    help="how many ranked candidates to print")
    ap.add_argument("--draw-top", type=int, default=0,
                    help="how many accepted grasps to draw as grippers; "
                         "0 = all of them")
    ap.add_argument("--max-width", type=float, default=0.080)
    ap.add_argument("--no-show", action="store_true",
                    help="do not pop the frames up in windows")
    ap.add_argument("--outdir", default="/tmp",
                    help="where the per-frame images go")
    ap.add_argument("--rois", choices=["fixed", "blobs"], default="blobs",
                    help="blobs (the pipeline's default): one window on each "
                         "pickable object.  fixed: the old three-window grid")
    ap.add_argument("--roi-size", type=int, default=0,
                    help="force ONE crop size instead of the pipeline's "
                         "smallest-first ladder (%s)"
                         % (rp.ROI_SIZES,))
    ap.add_argument("--max-rois", type=int, default=3,
                    help="unused with --rois blobs: the pipeline caps itself at "
                         "MAX_ROI_BLOBS=%d" % rp.MAX_ROI_BLOBS)
    args = ap.parse_args()

    try:
        cam = Camera()
    except Exception as exc:  # noqa: BLE001 - the usual cause is a busy device
        print(f"camera could not start: {type(exc).__name__}: {exc}\n"
              "another process may be holding the D435i")
        return
    client = AnyGraspClient(args.ip)
    try:
        client.wait_ready(10)
    except Exception as exc:  # noqa: BLE001
        print(f"AnyGrasp not ready: {type(exc).__name__}: {exc}")

    out = Path(args.outdir)
    shown = []
    try:
        for f in range(1, args.frames + 1):
            if f > 1:
                time.sleep(args.gap)
            bgr, depth = cam.read()
            scene = build_scene(bgr, depth, cam.K)
            plane = scene["plane"]
            if plane is None:
                print("       paper plane: NOT fitted -- colour tests only")
            else:
                tilt = np.degrees(np.arctan(np.hypot(plane["b"], plane["c"])))
                print(f"       paper plane: residual {plane['resid']*1000:.1f} mm,"
                      f" tilt {tilt:.1f} deg, inliers "
                      f"{plane['inliers']}/{plane['n']}")
            print(f"       blobs: {scene['n_colour']} from colour, "
                  f"{scene['n_depth']} from height -> "
                  f"{len(scene['blobs'])} after merge")
            t0 = time.time()
            try:
                cands, centres = detect_all(client, scene, args)
            except Exception as exc:  # noqa: BLE001
                print(f"\n=== frame {f}: detect failed: "
                      f"{type(exc).__name__}: {exc}")
                continue
            size = args.roi_size or rp.ROI_SIZES[-1]
            cost = time.time() - t0
            verdicts = [verdict(scene, args.max_width, c) for c in cands]
            n_ok = sum(v is None for v in verdicts)

            print(f"\n=== frame {f}: {len(cands)} candidates, {n_ok} graspable, "
                  f"detect {cost:.2f}s, {len(scene['blobs'])} object(s) seen")
            print(f"{'rank':>4} {'width':>9} {'x':>7} {'y':>7} {'z':>7}   verdict")
            printed = 0
            for i, (cand, why) in enumerate(zip(cands, verdicts)):
                if printed >= args.top:
                    break
                printed += 1
                p7 = np.asarray(cand["pose7_cam"], dtype=float)
                base = rp.cam_to_base(p7[:3])
                print(f"{i:>4} {cand['width_m']*1000:7.1f}mm "
                      f"{base[0]:+7.3f} {base[1]:+7.3f} {base[2]:+7.3f}   "
                      f"{why if why else 'GRASPABLE'}")

            first = next((i for i, v in enumerate(verdicts) if v is None), None)
            if first is None:
                print("       -> nothing in this frame passes the gate")
            else:
                p7 = np.asarray(cands[first]["pose7_cam"], dtype=float)
                base = rp.cam_to_base(p7[:3])
                print(f"       -> first graspable is rank #{first} at "
                      f"({base[0]:+.3f}, {base[1]:+.3f}, {base[2]:.3f})")

            # Per object: did the model propose anything here at all?  This is
            # the question the ranked list alone cannot answer -- a low rank
            # and "no candidates" look the same in the first ten rows.
            bases = [rp.cam_to_base(np.asarray(c["pose7_cam"])[:3])
                     for c in cands]
            print("   object (base xy)      size    cands  graspable")
            for b in sorted(scene["blobs"], key=lambda b: -b["area"])[:8]:
                c = b["center"]
                near = [i for i, p in enumerate(bases)
                        if np.linalg.norm(p[:2] - c[:2]) < 0.05]
                n_ok = sum(1 for i in near if verdicts[i] is None)
                print(f"  ({c[0]:+.3f},{c[1]:+.3f})  {b['area']:6d}px  "
                      f"{len(near):5d}  {n_ok:8d}")

            raw_p = out / f"probe_frame{f}_raw.png"
            vis_p = out / f"probe_frame{f}_grasps.png"
            txt_p = out / f"probe_frame{f}_grasps.txt"
            json_p = out / f"probe_frame{f}_grasps.json"
            cv2.imwrite(str(raw_p), bgr)
            vis = draw_frame(bgr, cam.K, scene, cands, verdicts,
                             args.draw_top, 40,
                             roi_centres=centres, roi_size=size)
            cv2.imwrite(str(vis_p), vis)
            with open(txt_p, "w") as fh:          # every candidate, not just top
                fh.write(f"frame {f}: {len(cands)} candidates, {n_ok} graspable,"
                         f" detect {cost:.2f}s\n")
                fh.write(f"{'rank':>4} {'width':>9} {'x':>7} {'y':>7} "
                         f"{'z':>7}   verdict\n")
                for i, (cand, why) in enumerate(zip(cands, verdicts)):
                    p = rp.cam_to_base(np.asarray(cand["pose7_cam"])[:3])
                    fh.write(f"{i:>4} {cand['width_m']*1000:7.1f}mm "
                             f"{p[0]:+7.3f} {p[1]:+7.3f} {p[2]:+7.3f}   "
                             f"{why if why else 'GRASPABLE'}\n")
            # Full poses, so an image can be re-rendered offline without the
            # camera or the box.
            with open(json_p, "w") as fh:
                json.dump({"frame": f, "graspable": n_ok, "cost_s": cost,
                           "roi_centres": centres, "roi_size": size,
                           "cands": [{"pose7_cam": list(map(float, c["pose7_cam"])),
                                      "width_m": float(c["width_m"]),
                                      "verdict": v}
                                     for c, v in zip(cands, verdicts)]},
                          fh, indent=1)
            depth_p = out / f"probe_frame{f}_depth.npy"
            np.save(str(depth_p), depth)
            hgt_p = out / f"probe_frame{f}_height.png"
            have_h = save_height_visual(scene["height"], hgt_p)
            print(f"       -> {raw_p}  |  {vis_p}  |  {txt_p}  |  {json_p}")
            print(f"       -> {depth_p}" + (f"  |  {hgt_p}" if have_h else ""))

            if not args.no_show:
                shown.append(show_frame(f, args.frames, vis))
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        if shown:
            print(f"\n{len(shown)} window(s) open -- press any key to close them")
            try:
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            except Exception as exc:  # noqa: BLE001 - no display, no harm
                print(f"  (could not close the windows: {exc})")


if __name__ == "__main__":
    main()

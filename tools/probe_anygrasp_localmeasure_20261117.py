"""Capture a few frames, list AnyGrasp's ranking, and show and save the pictures.

Self-contained: it does not import preview_anygrasp.py and does not touch
real_pick_anygrasp.py (only its pure vision helpers and constants).  No robot.

Each captured frame pops up in its own window (``--no-show`` to suppress) and
is written next to it, so the printed list can be checked against what the
camera actually saw:

    /tmp/probe_frame{N}_raw.png     the frame as captured
    /tmp/probe_frame{N}_grasps.png  the same frame with every candidate drawn
    /tmp/probe_frame{N}_depth.npy   raw depth, for offline replay
    /tmp/probe_frame{N}_height.png  height over the fitted paper plane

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

import real_pick_anygrasp as rp            # noqa: E402  (untouched helpers)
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

    def read(self):
        fs = self.align.process(self.pipe.wait_for_frames())
        bgr = np.asanyarray(fs.get_color_frame().get_data()).copy()
        raw = np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32)
        depth = (raw * self.scale * 1000).astype(np.uint16)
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
#: Low threshold for growing an object's footprint; the component must still
#: peak above MIN_OBJ_HEIGHT to count as an object at all.  One number cannot
#: do both jobs: with 15 mm used for the mask too, the pink block (S=102, so
#: the colour path cannot see it) is clipped down to the few millimetres that
#: stand above 15 mm -- measured 335 px against its real ~1150 px footprint.
#: That fragment under-measured its width to 9-11 mm against a real 24 mm and
#: put both pads inside the object.  This is the pipeline's own design
#: (``blobs_from_height``), which this copy had lost.
MIN_OBJ_FIND = 0.008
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

    Two thresholds, and the difference matters.  The *mask* uses the low one so
    an object contributes its whole footprint; the *component* is kept only if
    its peak clears the high one, which is what removes the raised paper fold.
    Thresholding the mask at 15 mm instead clipped the pink block down to 335
    px -- a fragment, not the object -- and the width measured on that fragment
    (9-11 mm against a real 24 mm) put both pads inside it.

    ``object_centroids`` keys the mask off colour, so the height mask is
    painted black into a throw-away image and reused: the geometry (centroid,
    ``minAreaRect``, short side) is then computed exactly as for any other
    object.
    """
    mask = np.zeros(depth_mm.shape, np.uint8)
    keep = (height > MIN_OBJ_FIND) & (height < MAX_OBJ_HEIGHT)
    if area is not None:
        keep &= area                       # only on the flat paper
    mask[keep] = 255
    if mat_mask is not None:
        mask[mat_mask] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    peaks = np.full(n, -np.inf)
    np.maximum.at(peaks, lab.ravel(),
                  np.nan_to_num(height, nan=-1.0).ravel())
    keep_ids = [i for i in range(1, n)
                if st[i, cv2.CC_STAT_AREA] >= MIN_OBJ_AREA
                and peaks[i] >= MIN_OBJ_HEIGHT]
    if not keep_ids:
        return []
    mask = np.where(np.isin(lab, keep_ids), 255, 0).astype(np.uint8)
    fake = np.full(depth_mm.shape + (3,), 255, np.uint8)
    fake[mask > 0] = 0
    return [b for b in rp.object_centroids(fake, depth_mm, K, mat_mask)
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
    colour_blobs = rp.object_centroids(bgr, depth_mm, K, mat_mask)
    depth_blobs_ = (blobs_from_height(height, area, depth_mm, K, mat_mask)
                    if height is not None else [])

    # One "is there an object under this pixel" mask, from both sources: dark
    # and coloured things come from colour, white things from height.  The gate
    # tests membership here instead of asking "is this pixel white paper" --
    # that question cannot be answered for a white object.
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    objects = ((hsv[:, :, 1] > 120) | (hsv[:, :, 2] < 100)) & \
              (depth_mm > 450) & (depth_mm < 800)
    if height is not None:
        # The low threshold, so an object's footprint is its whole footprint.
        # Whether something IS an object is still decided by a blob's peak
        # (blobs_from_height); a point with no blob has no material raster and
        # is refused there.
        objects |= ((height > MIN_OBJ_FIND) & (height < MAX_OBJ_HEIGHT)
                    & (area if area is not None else True))
    if mat_mask is not None:
        objects &= ~mat_mask
    objects = cv2.morphologyEx(objects.astype(np.uint8), cv2.MORPH_OPEN,
                               np.ones((3, 3), np.uint8)).astype(bool)

    scene = {"bgr": bgr, "depth_mm": depth_mm, "K": K, "mat": mat,
             "work": work, "plane": plane, "height": height, "table": area,
             "objects": objects,
             "blobs": merge_blobs(colour_blobs, depth_blobs_),
             "n_colour": len(colour_blobs), "n_depth": len(depth_blobs_)}
    scene["local"] = LocalMeasure(scene)
    return scene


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


# --------------------------------------------------------------------------
# Local material measurement (experiment: probe only, pipeline untouched)
# --------------------------------------------------------------------------
#: Raster resolution for a component's footprint, in the base frame.  1 mm is
#: the depth noise scale; the measurement itself is the distance transform and
#: the chords, so this is a resolution, not a window size.
LOCAL_RES = 0.001
#: Walk step and limit for a chord through the grasp point.
CHORD_STEP = 0.001
CHORD_MAX = 0.080
#: Directions covers half a turn, because each one is walked both ways (5 deg).
CHORD_DIRS = 36
#: Per-side clearance when the opening is derived from a measured width.
OPEN_CLEARANCE = 0.006
#: Above this thickness the point sits in a thick body, so a local axis does
#: not exist and the whole-blob measurement has to answer instead.
FAT_BODY = 0.015
#: Components smaller than this are specks, not objects (same as the pipeline).
LOCAL_MIN_AREA = 120
#: A grasp point that falls just outside the raster is snapped onto the nearest
#: material cell within this distance and measured there.  Measured on the
#: plier frame: the model's best point sat 0.5 mm outside the 1 mm raster, one
#: other 1.9 mm.  Anything further out is genuinely off the object.
SNAP_TO_MATERIAL = 0.004
#: Narrowest material the jaws will try to pinch.  Measured on the plier: the
#: handle's rounded end thins to a 2 mm chord in the colour mask, which is not
#: the object (the handle there is ~10 mm) -- gripping 2 mm of a sliver slips,
#: and the model ranked it first because it cannot see the mask.  4 mm is four
#: raster cells, i.e. above the measurement's own resolution, and the narrowest
#: band the 23 mm pad faces can pinch with any stability.  This VETOES only:
#: the order of the candidates stays the model's own.
MIN_GRIP_W = 0.004
#: How far the grasp point may slide ALONG the closing axis to become the
#: chord's midpoint.  This replaces the old "the chord must be symmetric" test.
#:
#: Symmetry is not a property of the chord, it is how the jaws work: both pads
#: close about the tool point, so material that reaches a and b from the point
#: makes the near pad arrive first and push the object by |a-b|.  Requiring the
#: chord to be symmetric also solved that -- but it rejected
#: every shape without a symmetry axis (a triangle has no symmetric chord
#: through its centroid at all).  Sliding the point to the chord's middle gives
#: the same protection and works on any shape, at the price of moving the grasp
#: point; these are the budgets for that move.
MODEL_SHIFT = 0.005        # the model said where to grab: keep it close
SILHOUETTE_SHIFT = 0.010   # nothing proposed here: the blob is all we have
#: How far the measurement point may move to reach the material's centreline.
#: The model says WHICH bar to grab; the pads must straddle its middle, so the
#: point is climbed up the distance transform before anything is measured.
MEDIAL_REACH = 6                    # cells, i.e. 6 mm at LOCAL_RES
#: Radius of the pad footprint that is tested for obstacles.
PAD_FOOTPRINT = 0.010
#: An obstacle has to stand this far above the fingertip to count: closer than
#: that is depth noise, or the shadow the object casts on the paper (measured
#: +1 mm against the paper's own 0.4 mm).
PAD_CLEARANCE = 0.004


class LocalMeasure:
    """Thickness and closing direction measured at a point, not over a blob.

    For every object component the raw mask is rasterised into the base frame
    at 1 mm/cell.  At a grasp point that gives

    * ``t = 2 * DT(p)`` -- the material's thickness there, straight from the
      distance transform, with no window to choose;
    * the shortest chord through the point whose two arms are symmetric --
      its direction is the closing axis and its length is the local width.

    A hole in the mask stays a hole (the pipeline's ``look()`` fills holes;
    this deliberately does not), so a ring's wall, a cup's rim and a handle all
    measure as the material they are.
    """

    def __init__(self, scene):
        self.grids = []
        obj = np.asarray(scene["objects"]).astype(np.uint8)
        depth = scene["depth_mm"]
        K = scene["K"]
        n, lab, st, cen = cv2.connectedComponentsWithStats(obj)
        if n <= 1:
            return
        zs = depth.astype(np.float32) / 1000.0
        vv, uu = np.nonzero(obj & (zs > 0))
        z = zs[vv, uu]
        cam = np.stack([(uu - K[0, 2]) * z / K[0, 0],
                        (vv - K[1, 2]) * z / K[1, 1], z], axis=1)
        base = cam @ rp.R_BASE_CAM.T + rp.P_BASE_CAM + rp.OFFSET
        lbl = lab[vv, uu]
        x0l, x1l, y0l, y1l = rp.XY_LIMITS
        # Measure only the components the pipeline calls objects.  The mask is
        # the union of colour and height, so a shadow line or a raised paper
        # fold can form its own component; it has no blob, and measuring it
        # would let a grasp be planned on the paper's crease (measured on a
        # real frame: 9 mm wide, 12-15 mm "high", accepted by the gate).
        blob_centres = [np.asarray(b["center"][:2], float)
                        for b in scene["blobs"]]
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < LOCAL_MIN_AREA:
                continue
            m = lbl == i
            if m.sum() < LOCAL_MIN_AREA:
                continue
            pxy = base[m, :2]
            cxy = pxy.mean(axis=0)
            if not any(float(np.linalg.norm(cxy - c0)) < 0.02
                       for c0 in blob_centres):
                continue
            # The table's own background is a huge black component; keeping it
            # would build a 400 x 700 grid that no grasp point ever lands on.
            if not (x0l - 0.05 <= cxy[0] <= x1l + 0.05
                    and y0l - 0.05 <= cxy[1] <= y1l + 0.05):
                continue
            x0 = float(pxy[:, 0].min()) - 5 * LOCAL_RES
            y0 = float(pxy[:, 1].min()) - 5 * LOCAL_RES
            nx = int((pxy[:, 0].max() - x0) / LOCAL_RES) + 6
            ny = int((pxy[:, 1].max() - y0) / LOCAL_RES) + 6
            if nx < 3 or ny < 3 or nx > 2000 or ny > 2000:
                continue
            grid = np.zeros((ny, nx), np.uint8)
            ix = ((pxy[:, 0] - x0) / LOCAL_RES).astype(int)
            iy = ((pxy[:, 1] - y0) / LOCAL_RES).astype(int)
            grid[iy, ix] = 1
            # Bridge the 1 mm sampling gaps without filling real holes.
            grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE,
                                    np.ones((2, 2), np.uint8))
            dt = cv2.distanceTransform(grid, cv2.DIST_L2, 5) * LOCAL_RES
            self.grids.append({"grid": grid, "dt": dt, "x0": x0, "y0": y0,
                               "nx": nx, "ny": ny,
                               "centre": np.r_[cxy, 0.0], "area": int(m.sum())})

    def _grid_at(self, pos):
        """The component whose raster contains *pos* and has material there."""
        hit = None
        for g in self.grids:
            i = int((pos[0] - g["x0"]) / LOCAL_RES)
            j = int((pos[1] - g["y0"]) / LOCAL_RES)
            if not (0 <= i < g["nx"] and 0 <= j < g["ny"]):
                continue
            if not g["grid"][j, i]:
                continue
            d = float(np.linalg.norm(np.asarray(pos)[:2] - g["centre"][:2]))
            if hit is None or d < hit[0]:
                hit = (d, g, i, j)
        return None if hit is None else hit[1:]

    def _nearest_cell(self, pos, max_dist):
        """(grid, i, j) of the closest material cell within *max_dist*."""
        best = None
        for g in self.grids:
            ys, xs = np.nonzero(g["grid"])
            if ys.size == 0:
                continue
            gx = g["x0"] + xs * LOCAL_RES
            gy = g["y0"] + ys * LOCAL_RES
            d = np.hypot(gx - pos[0], gy - pos[1])
            k = int(np.argmin(d))
            if best is None or float(d[k]) < best[0]:
                best = (float(d[k]), g, int(xs[k]), int(ys[k]))
        if best is None or best[0] > max_dist:
            return None
        return best[1:]

    def _climb(self, g, i, j):
        """Walk up the distance transform to the material's local centreline.

        The model's point says WHERE on the object to grab, but it is often a
        couple of millimetres off the bar's middle: measured on the plier, a
        point 1 mm from the handle's edge gives ``t = 2 mm`` and a 3 mm chord,
        while the same handle further in is 10 mm thick.  The pads close
        symmetrically about the point, so the point belongs on the ridge.
        """
        for _ in range(MEDIAL_REACH):
            here = float(g["dt"][j, i])
            best = None
            for dj in (-1, 0, 1):
                for di in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    a, b = i + di, j + dj
                    if not (0 <= a < g["nx"] and 0 <= b < g["ny"]):
                        continue
                    v = float(g["dt"][b, a])
                    if v > here + 1e-9 and (best is None or v > best[0]):
                        best = (v, a, b)
            if best is None:
                break
            _, i, j = best
        return i, j

    def at(self, pos, u_pref=None, max_shift=MODEL_SHIFT):
        """Measure at *pos*; ``None`` when there is no material near it.

        Returns ``{"t", "sym", "w", "u", "deg", "open", "shift", "pos"}``.

        ``sym`` is False when no direction gives a short chord whose middle the
        point can be slid onto within *max_shift* -- that means the point is
        not on a thin feature at all (the caller falls back to the whole blob).

        The chord through the point is measured in 36 directions; for each one
        the material reaches *lo* one way and *hi* the other, so the chord is
        ``lo + hi`` and its middle sits ``(hi - lo)/2`` away.  The point is
        then MOVED onto that middle, which makes the two arms equal -- the pads
        close about the tool point, so equal arms are what stops the near pad
        from shoving the object sideways.  Requiring a symmetric chord instead
        (the previous rule) refused every shape without a symmetry axis and
        could not be repaired by moving the point; this can.

        ``pos`` is where the measurement ended up: the model's point snapped
        onto the material, climbed to its local centreline, and slid to the
        chosen chord's middle.
        """
        pos = np.asarray(pos, float)
        got = self._grid_at(pos)
        if got is None:
            got = self._nearest_cell(pos, SNAP_TO_MATERIAL)
            if got is None:
                return None
        g, i, j = got
        i, j = self._climb(g, i, j)
        pos = np.r_[g["x0"] + i * LOCAL_RES, g["y0"] + j * LOCAL_RES, pos[2]]

        def occ(x, y):
            a = int((x - g["x0"]) / LOCAL_RES)
            b = int((y - g["y0"]) / LOCAL_RES)
            return 0 <= a < g["nx"] and 0 <= b < g["ny"] and bool(g["grid"][b, a])

        rows = []
        for k in range(CHORD_DIRS):
            ang = np.pi * k / CHORD_DIRS
            d = np.array([np.cos(ang), np.sin(ang)])
            lo = 0.0
            while lo < CHORD_MAX and occ(pos[0] - (lo + CHORD_STEP) * d[0],
                                         pos[1] - (lo + CHORD_STEP) * d[1]):
                lo += CHORD_STEP
            hi = 0.0
            while hi < CHORD_MAX and occ(pos[0] + (hi + CHORD_STEP) * d[0],
                                         pos[1] + (hi + CHORD_STEP) * d[1]):
                hi += CHORD_STEP
            rows.append((lo + hi, 0.5 * (hi - lo), ang, d))
        ok = [r for r in rows
              if r[0] >= max(MIN_GRIP_W, 2 * CHORD_STEP)
              and abs(r[1]) <= max_shift]
        if not ok:
            t = 2.0 * float(g["dt"][j, i])
            return {"t": t, "sym": False, "w": 0.0, "u": None, "deg": 0.0,
                    "open": 0.0, "shift": 0.0, "pos": pos}
        w_min = min(r[0] for r in ok)
        # Several directions tie on a near-round cross-section; there the
        # model's own closing axis is the better tie-breaker.
        tied = [r for r in ok if r[0] <= w_min + 0.003]
        best = tied[0]
        if u_pref is not None and len(tied) > 1:
            u_pref = np.asarray(u_pref, float)[:2]
            nu = float(np.linalg.norm(u_pref))
            if nu > 1e-9:
                u_pref = u_pref / nu
                best = max(tied, key=lambda r: abs(float(r[3] @ u_pref)))
        w = best[0]
        shift = best[1]
        # Slide the point onto the chord's middle; it stays inside the same
        # run of material, so the chord and the thickness there are unchanged.
        pos = np.r_[pos[0] + shift * best[3][0], pos[1] + shift * best[3][1],
                    pos[2]]
        i = int(round((pos[0] - g["x0"]) / LOCAL_RES))
        j = int(round((pos[1] - g["y0"]) / LOCAL_RES))
        if 0 <= i < g["nx"] and 0 <= j < g["ny"]:
            t = 2.0 * float(g["dt"][j, i])
        else:
            t = 0.0
        return {"t": t, "sym": True, "w": w, "u": np.r_[best[3], 0.0],
                "deg": float(np.degrees(best[2])), "shift": shift,
                "open": w + 2 * OPEN_CLEARANCE, "pos": pos}


def nearest_blob(scene, pos, radius=0.12):
    """The blob this point is trying to grasp, by nearest centre.

    The radius is wide on purpose: a plier is 122 x 140 mm, so a point on one
    handle can sit 60 mm from the blob's centre and still be aiming at it.
    """
    best, best_d = None, radius
    for b in scene["blobs"]:
        d = float(np.linalg.norm(b["center"][:2] - np.asarray(pos)[:2]))
        if d < best_d:
            best_d, best = d, b
    return best


def model_closing(cand):
    """The model's closing direction in the base frame, horizontal."""
    p7 = np.asarray(cand["pose7_cam"], dtype=float)
    R_ag = quat_wxyz_to_R(p7[3:])
    R_cam = np.column_stack([np.cross(R_ag[:, 1], R_ag[:, 0]),
                             R_ag[:, 1], R_ag[:, 0]])
    R = rp.reachable_pose(rp.R_BASE_CAM @ R_cam)
    u = np.asarray(R[:2, 1], float)
    n = float(np.linalg.norm(u))
    return u / n if n > 1e-9 else None


def pad_obstacle(scene, p, outward):
    """Tallest thing under a pad's own body, sampled OUTWARD from its face.

    The fingerprint sits at the contact face and its 23 mm body extends away
    from the object, so the space that matters is the half beyond the face --
    sampling symmetrically would reach into the very material being gripped and
    reject every tight grasp.

    Height, not the colour mask: the mask cannot tell an object from the shadow
    it casts.  Measured on the plier, the contact shadow reads +1 mm where the
    plier's own body reads +4..+6 mm, and the fingertip sits about +4 mm above
    the paper -- separable by height, not by mask at all.
    """
    height = scene.get("height")
    if height is None:
        return None
    out = np.asarray(outward, float)[:2]
    n = float(np.linalg.norm(out))
    if n < 1e-9:
        return None
    out = out / n
    side = np.array([-out[1], out[0]])
    best = None
    for d in (0.0, 0.004, 0.008, 0.012):
        for lat in (0.0, -0.004, 0.004):
            q = np.asarray(p, float)[:2] + d * out + lat * side
            uv = base_to_pixel(scene["K"], np.r_[q, p[2] if len(p) > 2 else 0.0])
            if uv is None:
                continue
            u, v = uv
            if not (0 <= u < height.shape[1] and 0 <= v < height.shape[0]):
                continue
            h = float(height[v, u])
            if np.isfinite(h) and (best is None or h > best):
                best = h
    return best


def pad_block_reason(scene, pos, opening, u):
    """Why a pad of this grasp would hit something, or None.

    The pads are placed just outside the measured width, so whatever is under
    one of them is the object's own other part, a neighbour, or a shadow.  The
    test is the height under the pad's footprint against the fingertip's
    height, which is what the finger physically meets.  The paper is NOT an
    obstacle: the sheet is draped over one edge and its fold reads 5-12 mm off
    the fitted plane, which would refuse every grasp next to it; a finger
    would simply press it down.  Only something tall enough to be an object
    (the detector's own MIN_OBJ_HEIGHT) and standing above the fingertip can
    really be in the way.
    """
    plane = scene.get("plane")
    table_here = (plane["a"] + plane["b"] * pos[0] + plane["c"] * pos[1]
                  if plane is not None else rp.TABLE_Z)
    pos_z = max(float(pos[2]), rp.FLANGE_MIN_Z - rp.TCP_GRASP_CENTRE,
                table_here + rp.FINGER_MARGIN + rp.FINGER_BELOW_GRASP)
    for s in (-1.0, 1.0):
        pad = np.asarray(pos, float) + s * (opening / 2.0) * u
        plane_pad = (plane["a"] + plane["b"] * pad[0] + plane["c"] * pad[1]
                     if plane is not None else rp.TABLE_Z)
        tip_above = pos_z - rp.FINGER_BELOW_GRASP - plane_pad
        h = pad_obstacle(scene, pad, s * u)
        if (h is not None and h >= MIN_OBJ_HEIGHT
                and h > tip_above + PAD_CLEARANCE):
            return (f"pad {s:+.0f} would hit material {h*1000:.0f} mm up "
                    f"(finger at {tip_above*1000:.0f})")
    return None


def pose_dict(scene, pos, R, width_mm, kind):
    """One executable pose: lift the tool point to the pipeline's floor."""
    plane = scene.get("plane")
    pos = np.asarray(pos, float).copy()
    table_here = (plane["a"] + plane["b"] * pos[0] + plane["c"] * pos[1]
                  if plane is not None else rp.TABLE_Z)
    pos[2] = max(float(pos[2]), rp.FLANGE_MIN_Z - rp.TCP_GRASP_CENTRE,
                 table_here + rp.FINGER_MARGIN + rp.FINGER_BELOW_GRASP)
    return {"pos": pos, "approach": np.asarray(R)[:, 2],
            "closing": np.asarray(R)[:, 1], "width": float(width_mm),
            "kind": kind}


def silhouette_poses(scene, covered):
    """The edge/silhouette fallback: objects the model gave nothing for.

    A model that proposes nothing on an object must not mean the object is
    skipped -- the geometry alone can place a grasp: the blob's own centre,
    climbed to the material's centreline, closed across the shortest symmetric
    chord through it.  Large objects first, exactly like the pipeline's
    ``select_silhouette_grasp``.  A ring is skipped automatically: its centre
    is the hole, where there is no material to measure.
    """
    out = []
    x0, x1, y0, y1 = rp.XY_LIMITS
    for b in sorted(scene["blobs"], key=lambda q: -q["area"]):
        if id(b) in covered or b["area"] < MIN_OBJ_AREA:
            continue
        c = np.asarray(b["center"], float)
        if not (x0 <= c[0] <= x1 and y0 <= c[1] <= y1):
            continue
        if rp.on_mat(scene, c) or not rp.in_region(scene, c):
            continue
        m = scene["local"].at(c, max_shift=SILHOUETTE_SHIFT)
        if m is None or not m["sym"]:
            continue
        if m["w"] < MIN_GRIP_W or m["open"] > 0.078:
            continue
        u = np.asarray(m["u"], float)
        n = float(np.linalg.norm(u[:2]))
        if n < 1e-9:
            continue
        u = np.r_[u[:2] / n, 0.0]
        if pad_block_reason(scene, m["pos"], m["open"], u) is not None:
            continue
        R = rp.vertical_frame(u[:2])
        if R is None:
            continue
        out.append(pose_dict(scene, m["pos"], R, m["open"] * 1000.0,
                             f"silhouette t {m['t']*1000:.1f} w "
                             f"{m['w']*1000:.1f} mm @ {m['deg']:.0f} deg, "
                             f"open {m['open']*1000:.0f}"))
        covered.add(id(b))
    return out


def plan_text(scene, cand):
    """One line: what the local measurement says about this candidate."""
    pos = rp.cam_to_base(np.asarray(cand["pose7_cam"], float)[:3])
    blob = nearest_blob(scene, pos)
    if blob is not None and rp.is_ring(blob):
        return "ring (wall pinch)"
    m = scene["local"].at(pos, model_closing(cand))
    if m is None:
        return "no material"
    if not m["sym"]:
        return f"t {m['t']*1000:4.1f}mm  no usable chord"
    return (f"t {m['t']*1000:4.1f}mm  w {m['w']*1000:4.1f}mm  "
            f"u {m['deg']:3.0f}deg  slide {m['shift']*1000:+4.1f}mm  "
            f"open {m['open']*1000:3.0f}mm")


def roi_centres(scene, args):
    """One search window PER OBJECT, which is the default (``--rois blobs``).

    A fixed band of three windows cost real objects their grasps: a red cube at
    uv y 224-259 sat above the band's y=240 edge, so only 555 of its 989 pixels
    were ever handed to the model and its candidates fell to rank 74+.  Walking
    the detected objects and centring a window on each one removes that class of
    failure, at about 0.8 s of inference per object.

    ``--rois fixed`` keeps the old band for comparison.
    """
    if args.rois == "fixed":
        return [(cx, rp.ROI_Y) for cx in rp.ROI_CENTRES], rp.ROI_SIZE
    x0, x1, y0, y1 = rp.XY_LIMITS
    blobs = [b for b in sorted(scene["blobs"], key=lambda b: -b["area"])
             if b["area"] >= MIN_OBJ_AREA
             and x0 <= b["center"][0] <= x1 and y0 <= b["center"][1] <= y1]
    centres = []
    for b in blobs:
        uv = base_to_pixel(scene["K"], b["center"])
        if uv is None:
            continue
        # A window already covers any object this close; one window per object,
        # not one per blob fragment.
        if any(abs(uv[0] - c[0]) < args.roi_size / 2
               and abs(uv[1] - c[1]) < args.roi_size / 2 for c in centres):
            continue
        centres.append(uv)
        if len(centres) >= args.max_rois:
            break
    return (centres or [(cx, rp.ROI_Y) for cx in rp.ROI_CENTRES],
            args.roi_size)


def detect_in_rois(client, bgr, depth_mm, K, centres, size):
    """Square windows upscaled 4x -- same construction as detect_candidates()."""
    cands = []
    for cu, cv_ in centres:
        x0 = int(cu - size / 2)
        y0 = int(cv_ - size / 2)
        x0 = max(0, min(x0, bgr.shape[1] - size))
        y0 = max(0, min(y0, bgr.shape[0] - size))
        crop = bgr[y0:y0 + size, x0:x0 + size]
        dcrop = depth_mm[y0:y0 + size, x0:x0 + size]
        big = cv2.resize(crop, None, fx=rp.ROI_SCALE, fy=rp.ROI_SCALE,
                         interpolation=cv2.INTER_CUBIC)
        dbig = cv2.resize(dcrop, None, fx=rp.ROI_SCALE, fy=rp.ROI_SCALE,
                          interpolation=cv2.INTER_NEAREST)
        K2 = K.copy()
        K2[0, 0] *= rp.ROI_SCALE
        K2[1, 1] *= rp.ROI_SCALE
        K2[0, 2] = (K[0, 2] - x0) * rp.ROI_SCALE
        K2[1, 2] = (K[1, 2] - y0) * rp.ROI_SCALE
        cands.extend(client.detect(big, dbig, K2))
    return cands


def verdict(scene, max_width, cand):
    """EXPERIMENTAL gate: ring first, then the local material measurement.

    None = graspable.  Differences from the pipeline's gate:

    * the ring is claimed BEFORE the material test, because a ring's hole is
      deliberately left unfilled and the model aims at its centre;
    * the closing axis and the opening come from the shortest chord through
      the model's own point, with the point slid to that chord's middle so the
      jaws close symmetrically -- not from the blob's bounding box;
    * both pads are checked against the raw mask, so a finger that would come
      down on the object's other part (or a neighbour) rejects the candidate;
    * the blob's ``short_m`` is only used when the point sits in a thick body,
      where no local axis exists.
    """
    w_model = float(cand["width_m"])
    if not (rp.WIDTH_RANGE[0] <= w_model <= rp.WIDTH_RANGE[1]):
        return f"width {w_model*1000:.0f} mm"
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

    # ---- ring claim, before the material test ----------------------------
    # The model puts a whole-roll grasp at the hole's centre, which is paper.
    # Ring detection is independent of the material mask, so claim it here.
    blob = nearest_blob(scene, pos)
    if blob is not None and rp.is_ring(blob):
        axis_xy = np.asarray(blob["ring_center"], float)[:2]
        d_axis = float(np.linalg.norm(pos[:2] - axis_xy))
        if d_axis > float(blob["r_out"]) + 0.01:
            return f"ring: point {d_axis*1000:.0f} mm off the axis"
        return None

    if not on_object(scene, pos):
        h = height_at(scene, pos)
        extra = f", {h*1000:+.0f} mm above the paper" if h is not None else ""
        return f"bare table{extra}"

    # ---- local material measurement -------------------------------------
    m = scene["local"].at(pos, model_closing(cand))
    if m is None:
        return "no material at the point"
    pos = np.asarray(m["pos"], float)     # snapped onto the material
    u = None
    if m["sym"]:
        raw_w = m["w"]
        opening = m["open"]
        u = np.asarray(m["u"], float)
    else:
        if m["t"] <= FAT_BODY:
            return (f"thin ({m['t']*1000:.0f} mm) but no chord whose middle "
                    f"is within {MODEL_SHIFT*1000:.0f} mm")
        # A thick body has no local axis; the whole blob answers, exactly as
        # the pipeline does today.
        if blob is None or not blob.get("yaw") or blob.get("short_m", 0.0) <= 0:
            return "thick body, no whole-blob measurement"
        raw_w = float(blob["short_m"])
        opening = raw_w + 2 * OPEN_CLEARANCE
        u = np.asarray(blob["yaw"], float)[:2]
    if raw_w < MIN_GRIP_W:
        return f"too thin to pinch ({raw_w*1000:.0f} mm)"
    if opening > max_width:
        return f"opening {opening*1000:.0f} mm > jaw {max_width*1000:.0f} mm"
    if opening <= 0.002:
        return "no width to open to"
    u = np.asarray(u, float)[:2]
    nrm = float(np.linalg.norm(u))
    if nrm < 1e-9:
        return "no closing direction"
    u = np.r_[u / nrm, 0.0]

    # ---- neither pad may come down on anything standing proud -------------
    return pad_block_reason(scene, pos, opening, u)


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

    Mirrors ``real_pick_anygrasp.select_grasp`` step for step, including the
    shared helpers and constants, so this overlay cannot drift away from the
    arm:

    * **ring** -- the pipeline's ring rule (``rp.ring_grasp_pose``): one finger
      through the hole, tool point on the wall's mid-line, jaws closing
      radially and descending narrow.
    * **anything else** -- the model decides WHERE (its point is kept as it
      is) and the object decides HOW: the shortest chord through that point
      gives the closing axis and the opening, and the point slides to the
      chord's middle so both pads meet the material at the same moment.  A
      point inside a
      thick body has no local axis, and there the whole blob's measurement
      answers instead.

    Every case is executed vertically with the closing axis in the tool frame's
    Y, and the tool point is lifted to the pipeline's height floor.
    """
    out = []
    seen = set()
    covered = set()
    # The pipeline takes the first surviving candidate in the model's order, so
    # the preview does too: walk the accepted ones by rank and keep one pose per
    # object (objects are told apart by which blob the point landed on).
    for cand, why in zip(cands, verdicts):
        if why is not None:
            continue
        pos = np.array(rp.cam_to_base(np.asarray(cand["pose7_cam"])[:3]), float)
        blob = nearest_blob(scene, pos)
        key = id(blob) if blob is not None else ("free", round(pos[0], 2),
                                                 round(pos[1], 2))
        if key in seen:
            continue
        seen.add(key)
        p7 = np.asarray(cand["pose7_cam"], dtype=float)
        R_ag = quat_wxyz_to_R(p7[3:])
        R_cam = np.column_stack([np.cross(R_ag[:, 1], R_ag[:, 0]),
                                 R_ag[:, 1], R_ag[:, 0]])
        R = rp.reachable_pose(rp.R_BASE_CAM @ R_cam)
        width = float(cand["width_m"])
        if blob is not None and rp.is_ring(blob):
            pos, R, ring, bad = rp.ring_grasp_pose(pos, R, blob)
            if bad:
                continue
            kind = "ring (wall pinch)"
            width = (ring["r_in"] + ring["r_out"] - rp.FINGER_THICKNESS) * 1000.0
        else:
            # The model decides WHERE, the object decides HOW.  Its point is
            # kept (snapped onto the material when it fell just outside the
            # raster) and slid to the middle of the shortest chord through it,
            # which gives the closing axis and the opening.  Only when the
            # point sits in a thick body does the whole blob answer.
            m = scene["local"].at(pos, model_closing(cand))
            if m is None:
                continue
            pos = np.asarray(m["pos"], float)
            short = float(blob.get("short_m", 0.0)) if blob is not None else 0.0
            if m["sym"]:
                u_loc = np.asarray(m["u"], float)[:2]
                width = (m["w"] + 2 * OPEN_CLEARANCE) * 1000.0
                kind = (f"local t {m['t']*1000:.1f} w {m['w']*1000:.1f} mm "
                        f"@ {m['deg']:.0f} deg, open {width:.0f}")
            elif blob is not None and blob.get("yaw") is not None and short > 0:
                u_loc = np.asarray(blob["yaw"], float)[:2]
                width = short * 1000.0 + 2 * OPEN_CLEARANCE * 1000.0
                kind = f"whole blob {width:.0f} mm"
            else:
                u_loc = np.asarray(R[:2, 1], float)
                kind = "model axis"
            n_loc = float(np.linalg.norm(u_loc))
            if n_loc > 1e-9:
                R_v = rp.vertical_frame(u_loc / n_loc, R[:, 2])
                if R_v is not None:
                    R = R_v
        out.append(pose_dict(scene, pos, R, width, kind))
        if blob is not None:
            covered.add(id(blob))
    # Anything the model gave nothing usable for still gets a grasp from its
    # own silhouette -- the pipeline's select_silhouette_grasp, same idea.
    out.extend(silhouette_poses(scene, covered))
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
                    help="fixed: the pick pipeline's three windows.  blobs: "
                         "one window centred on each detected object -- the "
                         "model misses objects that sit near a window edge")
    ap.add_argument("--roi-size", type=int, default=300)
    ap.add_argument("--max-rois", type=int, default=8,
                    help="how many object-centred windows to run (default 8: "
                         "one per object on the paper)")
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
            centres, size = roi_centres(scene, args)
            print(f"       ROI centres {centres}  size {size}")
            t0 = time.time()
            try:
                cands = detect_in_rois(client, bgr, depth, cam.K, centres, size)
            except Exception as exc:  # noqa: BLE001
                print(f"\n=== frame {f}: detect failed: "
                      f"{type(exc).__name__}: {exc}")
                continue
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
                      f"{(why if why else 'GRASPABLE'):46s} "
                      f"{plan_text(scene, cand)}")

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
                             f"{(why if why else 'GRASPABLE'):46s} "
                             f"{plan_text(scene, cand)}\n")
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

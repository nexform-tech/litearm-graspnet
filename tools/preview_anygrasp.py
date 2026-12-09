"""Live AnyGrasp preview: what the model proposes, on the live camera.

Standalone on purpose.  It imports real_pick_anygrasp only for the pure vision
helpers (region / mat / blob / pixel tests) and the shared constants; the
decision chain is copied below, and real_pick_anygrasp is not modified.

The camera is opened once and keeps streaming.  A background thread feeds the
newest frame through the same three ROI windows the pick pipeline uses and
asks AnyGrasp for grasps; the window keeps drawing at camera rate, so swapping
an object on the table changes the overlay within one detection cycle.

    green  the vision gate accepts this grasp
    grey   rejected, with the reason next to it
    "#N"   the model's own ranking (AnyGrasp returns no score, only order)

The robot is not touched -- no arm, no gripper, no motion.  The one gate that
cannot run here is "on the robot", which needs the arm's pose.

    ~/.venvs/graspnet/bin/python preview_anygrasp.py
    ~/.venvs/graspnet/bin/python preview_anygrasp.py --every 1.0 --labels

Keys: q / Esc quit, s save a snapshot to /tmp, space detect again immediately.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from litearm_paths import add_root

HOME = add_root()

import real_pick_anygrasp as rp          # noqa: E402  (needs HOME on the path)
from anygrasp_client import AnyGraspClient, quat_wxyz_to_R   # noqa: E402

WINDOW = "AnyGrasp preview"
GREEN = (0, 220, 0)
GREY = (170, 170, 170)
ROI_BOX = (80, 80, 80)

# GraspNet's own gripper model (graspnetAPI plot_gripper_pro_max): x is the
# approach, y the closing direction, z the plate thickness.  Projected, the
# fingers form a U opening toward the object with a tail behind it -- the
# familiar bracket symbol.  AnyGrasp returns the width but not the finger
# reach, so the depth is a constant here.
GRIPPER_DEPTH = 0.03
FINGER_W = 0.004
DEPTH_BASE = 0.02
TAIL = 0.04


# --------------------------------------------------------------------------
# Vision: a copy of the pick pipeline's gate
# --------------------------------------------------------------------------
def build_scene(bgr, depth_mm, K):
    """Same four steps real_pick_anygrasp.look() runs after capture()."""
    mat = rp.find_black_region(bgr, depth_mm, K)
    work = rp.find_white_region(bgr, depth_mm, K)
    if work is not None and mat is not None:
        work = work & ~mat["mask"]        # nothing on the cloth is fair game
    blobs = rp.object_centroids(bgr, depth_mm, K, mat["mask"] if mat else None)
    return {"bgr": bgr, "depth_mm": depth_mm, "K": K, "mat": mat,
            "work": work, "blobs": blobs}


def detect_in_rois(client, bgr, depth_mm, K):
    """Three 300 px windows, upscaled 4x -- same as detect_candidates()."""
    cands = []
    for cx in rp.ROI_CENTRES:
        x0 = int(cx - rp.ROI_SIZE / 2)
        y0 = int(rp.ROI_Y - rp.ROI_SIZE / 2)
        x0 = max(0, min(x0, bgr.shape[1] - rp.ROI_SIZE))
        y0 = max(0, min(y0, bgr.shape[0] - rp.ROI_SIZE))
        crop = bgr[y0:y0 + rp.ROI_SIZE, x0:x0 + rp.ROI_SIZE]
        dcrop = depth_mm[y0:y0 + rp.ROI_SIZE, x0:x0 + rp.ROI_SIZE]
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
    """The pick pipeline's vision gate.  None = it would be graspable.

    Source of truth: ``real_pick_anygrasp.select_grasp()``.  This is a copy by
    design -- the preview must not touch the script that drives the arm.  If
    the two ever disagree, the pipeline is right.
    """
    w = float(cand["width_m"])
    if not (rp.WIDTH_RANGE[0] <= w <= rp.WIDTH_RANGE[1]):
        return f"width {w*1000:.0f} mm"
    p7 = np.asarray(cand["pose7_cam"], dtype=float)
    pos = rp.cam_to_base(p7[:3])
    # WHERE: the paper region, with the mat already cut out of it.
    x0, x1, y0, y1 = rp.XY_LIMITS
    if not (x0 <= pos[0] <= x1 and y0 <= pos[1] <= y1):
        return f"xy ({pos[0]:+.2f},{pos[1]:+.2f})"
    if scene["work"] is None:
        return "no paper region in this frame"
    if not rp.in_region(scene, pos):
        return "outside the paper region"
    # HOW HIGH: the same wide band around the known table height.
    if not (rp.TABLE_Z + rp.GRASP_Z_RANGE[0] <= pos[2]
            <= rp.TABLE_Z + rp.GRASP_Z_RANGE[1]):
        return f"z {pos[2]:.3f}"
    if rp.is_white_background(scene, pos):
        return "white background"
    if not rp.has_depth_step(scene, pos):
        return "locally flat (no object edge)"
    if rp.on_mat(scene, pos):
        return "inside the dark-mat area"
    # "on the robot" needs the arm's capsule -- skipped here on purpose.
    for b in scene["blobs"]:
        if np.linalg.norm(b["center"][:2] - pos[:2]) < 0.05:
            if b.get("short_m", 0.0) > max_width:
                return f"object short side {b['short_m']*1000:.0f} mm > gripper"
            return None            # would also snap onto this blob
    return "no object silhouette here"


# --------------------------------------------------------------------------
# Camera: opened once, unlike the pick pipeline's per-shot capture()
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
        except Exception:  # noqa: BLE001 - teardown must not mask the real error
            pass


# --------------------------------------------------------------------------
# Shared state between the camera loop and the detection thread
# --------------------------------------------------------------------------
class Shared:
    def __init__(self, K):
        self.lock = threading.Lock()
        self.K = K
        self.frame = None            # (bgr, depth) of the newest frame
        self.seq = 0
        self.result = None           # last detection, see detect_loop()
        self.kick = False            # "detect now" from the keyboard


def detect_loop(client, shared, args, stop):
    """Detect on the newest frame, as fast as the box answers."""
    last_seq = -1
    last_start = 0.0
    while not stop.is_set():
        with shared.lock:
            frame, seq, kick = shared.frame, shared.seq, shared.kick
            shared.kick = False
        if frame is None or (seq == last_seq and not kick):
            stop.wait(0.02)
            continue
        if args.every > 0.0:
            wait = args.every - (time.time() - last_start)
            if wait > 0.0:
                stop.wait(wait)
        last_seq = seq
        last_start = time.time()
        bgr, depth = frame
        t0 = time.time()
        result = {"stamp": 0.0, "cost": 0.0, "cands": [], "verdicts": [],
                  "error": None}
        try:
            scene = build_scene(bgr, depth, shared.K)
            cands = detect_in_rois(client, bgr, depth, shared.K)
            result["cands"] = cands
            result["verdicts"] = [verdict(scene, args.max_width, c)
                                  for c in cands]
        except Exception as exc:  # noqa: BLE001 - the preview must stay alive
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["cost"] = time.time() - t0
        result["stamp"] = time.time()
        with shared.lock:
            shared.result = result
        if result["error"]:
            stop.wait(1.0)           # don't hammer a box that is restarting


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def project(K, p):
    p = np.asarray(p, dtype=float)
    if p[2] <= 0.05:
        return None
    return (int(round(K[0, 0] * p[0] / p[2] + K[0, 2])),
            int(round(K[1, 1] * p[1] / p[2] + K[1, 2])))


def gripper_outline(p, R, width):
    """The two fingers, the base bar and the tail, in camera coordinates."""
    x_ax, y_ax = R[:, 0], R[:, 1]        # approach, closing
    back = -(DEPTH_BASE + FINGER_W)
    reach = -(GRIPPER_DEPTH + DEPTH_BASE + FINGER_W)

    def at(x, y):
        return p + x_ax * x + y_ax * y

    return ((at(0.0, -width / 2), at(reach, -width / 2)),
            (at(0.0, width / 2), at(reach, width / 2)),
            (at(back, -width / 2), at(back, width / 2)),
            (at(back, 0.0), at(back - TAIL, 0.0)))


def draw_grasps(view, K, result, args):
    """Draw the gripper outline exactly where AnyGrasp put it."""
    for cx in rp.ROI_CENTRES:
        x0 = int(cx - rp.ROI_SIZE / 2)
        y0 = int(rp.ROI_Y - rp.ROI_SIZE / 2)
        cv2.rectangle(view, (x0, y0),
                      (x0 + rp.ROI_SIZE, y0 + rp.ROI_SIZE), ROI_BOX, 1)
    if result is None:
        return
    drawn = 0
    for i, (cand, why) in enumerate(zip(result["cands"], result["verdicts"])):
        p7 = np.asarray(cand["pose7_cam"], dtype=float)
        uv = project(K, p7[:3])
        if uv is None:
            continue
        if why is not None:                     # rejected: a grey dot only
            if i < args.max_draw:
                cv2.circle(view, uv, 2, GREY, -1)
            continue
        if drawn >= args.top:                   # beyond --top: a green dot
            cv2.circle(view, uv, 3, GREEN, -1)
            continue
        drawn += 1
        R = quat_wxyz_to_R(p7[3:])
        width = float(cand["width_m"])
        for a3, b3 in gripper_outline(p7[:3], R, width):
            a, b = project(K, a3), project(K, b3)
            if a and b:
                cv2.line(view, a, b, GREEN, 2)
        if args.labels:
            cv2.putText(view, f"#{i} {width*1000:.0f}mm",
                        (uv[0] + 6, uv[1] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, GREEN, 2)


def draw_status(view, result, fps):
    white = (255, 255, 255)
    lines = []
    if result is None:
        lines.append(("waiting for the first detection ...", white))
    else:
        age = time.time() - result["stamp"]
        ok = sum(v is None for v in result["verdicts"])
        lines.append((f"detect {result['cost']:4.1f}s   age {age:4.1f}s   "
                      f"candidates {len(result['cands']):3d}   "
                      f"graspable {ok:2d}", white))
        top = Counter(v for v in result["verdicts"] if v is not None)
        if top:
            summary = "   ".join(f"{n} x {why}"
                                 for why, n in top.most_common(3))
            lines.append((f"rejected: {summary}"[:120], (200, 200, 200)))
        if result["error"]:
            lines.append((result["error"][:110], (0, 0, 255)))
    lines.append((f"{fps:4.1f} fps   green=accepted, grey=rejected"
                  "   q quit   s snapshot   space detect now"
                  "   (no arm: 'on the robot' check off)", white))

    h = 22 * len(lines) + 6
    box = view.copy()
    cv2.rectangle(box, (0, 0), (view.shape[1], h), (0, 0, 0), -1)
    cv2.addWeighted(box, 0.55, view, 0.45, 0, view)
    for n, (text, colour) in enumerate(lines):
        cv2.putText(view, text, (10, 22 + 22 * n),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1)


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.31.64")
    ap.add_argument("--every", type=float, default=0.0,
                    help="minimum seconds between detections; 0 = back to "
                         "back (the box's own answer time is the limit)")
    ap.add_argument("--top", type=int, default=8,
                    help="draw the full gripper outline for this many "
                         "accepted candidates (the rest are dots)")
    ap.add_argument("--max-draw", type=int, default=40,
                    help="how many rejected candidates to draw as dots")
    ap.add_argument("--labels", action="store_true",
                    help="label every surviving grasp with rank and width")
    ap.add_argument("--max-width", type=float, default=0.080,
                    help="gripper span the pick pipeline uses (m)")
    args = ap.parse_args()

    try:
        cam = Camera()
    except Exception as exc:  # noqa: BLE001 - the usual cause is a busy device
        print(f"camera could not start: {type(exc).__name__}: {exc}\n"
              "another process may be holding the D435i -- stop the pick "
              "pipeline first (only one process can open it)")
        return
    shared = Shared(cam.K)
    stop = threading.Event()
    client = AnyGraspClient(args.ip)
    try:
        client.wait_ready(10)
    except Exception as exc:  # noqa: BLE001 - the window still shows the camera
        print(f"AnyGrasp not ready yet: {type(exc).__name__}: {exc}")
    worker = threading.Thread(target=detect_loop,
                              args=(client, shared, args, stop), daemon=True)
    worker.start()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)
    print("keys: q/esc quit, s snapshot, space detect now")
    fps_t, fps_n, fps = time.time(), 0, 0.0
    try:
        while True:
            bgr, depth = cam.read()
            with shared.lock:
                shared.frame = (bgr, depth)      # fresh arrays, no copy needed
                shared.seq += 1
                result = shared.result
            view = bgr.copy()
            draw_grasps(view, cam.K, result, args)
            draw_status(view, result, fps)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break                    # window closed with the X button
            if key == ord("s"):
                path = f"/tmp/preview_{time.strftime('%H%M%S')}.png"
                cv2.imwrite(path, view)
                print("saved", path)
            if key == ord(" "):
                with shared.lock:
                    shared.kick = True

            fps_n += 1
            now = time.time()
            if now - fps_t >= 0.5:
                fps = fps_n / (now - fps_t)
                fps_t, fps_n = now, 0
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        worker.join(timeout=2.0)
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

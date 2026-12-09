"""Draw the camera-mount keep-out plane, side view and top view.

    ~/.venvs/graspnet/bin/python plot_mount_plane.py
    ~/.venvs/graspnet/bin/python plot_mount_plane.py --out /tmp/mount --photo

Why not just the photo overlay: the mount sits BEHIND the camera.  Measured
2026-11-26, with the camera at y=+0.327 m, the frame only reaches
``y = 0.55 m at z = 0`` and ``y = 0.40 m at z = 0.40 m`` -- so the face (a
0.5 m tall board leaning away at y ~ 0.55-0.65) is almost entirely outside the
picture.  ``record_mount_plane.py`` draws it on the photo anyway, but the part
that lands in frame is the bottom centimetre.  These two orthographic views
are the ones that show the whole face and where the arm could reach it.

Everything comes from files, nothing is measured here:
    mount_plane.json      normal + point + the touched points
    calib_extrinsics.json camera pose (for the side view) and the four sheet
                          corner touches (the paper outline)
    robot_home.json       the arm's park pose
    place_pose.json       the drop pose
    GRASP_FRAMES          the two grasp quads, imported from the pipeline

Output: ``mount_plane_side.png`` and ``mount_plane_top.png`` next to --out.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from litearm_paths import ROOT, add_root  # noqa: E402

add_root()

HERE = ROOT
PLANE = HERE / "mount_plane.json"
CALIB = HERE / "calib_extrinsics.json"
HOME = HERE / "robot_home.json"
PLACE = HERE / "place_pose.json"

WALL_Y = 0.549            # arm_fk.WALL_Y
PAPER_Z = -0.016


def arm_outline(q, per_link=6):
    """Link points of the arm at joint vector q, base frame."""
    import arm_fk
    return arm_fk.link_points(np.asarray(q, float), per_link=per_link)


def plane_y_at_x0(plane, z):
    """y of the mount face at x = 0 for a given z (the side view's line)."""
    n, p0 = np.asarray(plane["normal"]), np.asarray(plane["point"])
    # n.(p - p0) = 0 with p = (0, y, z)
    if abs(n[1]) < 1e-9:
        return None
    return (n @ p0 - n[0] * 0.0 - n[2] * z) / n[1]


def plane_xy_at_z(plane, z):
    """Line of the face at height z: point + direction in the xy plane.

    Cutting ``n . (p - p0) = 0`` with ``p_z = z`` leaves
    ``n_x x + n_y y = n . p0 - n_z z`` -- a straight line in xy.
    """
    n, p0 = np.asarray(plane["normal"], float), np.asarray(plane["point"], float)
    rhs = float(n @ p0 - n[2] * z)
    if abs(n[1]) > abs(n[0]):              # put the point on the y axis
        if abs(n[1]) < 1e-9:
            return None, None
        p = np.array([0.0, rhs / n[1]])
    else:
        if abs(n[0]) < 1e-9:
            return None, None
        p = np.array([rhs / n[0], 0.0])
    d = np.array([n[1], -n[0]])
    d /= np.linalg.norm(d)
    return p, d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plane", type=Path, default=PLANE)
    ap.add_argument("--out", type=Path, default=HERE / "mount_plane")
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plane = json.loads(args.plane.read_text())
    calib = json.loads(CALIB.read_text())
    home_q = json.loads(HOME.read_text())["q_rad"]
    n = np.asarray(plane["normal"], float)
    p0 = np.asarray(plane["point"], float)
    touched = np.asarray(plane.get("touched_points", []), float)

    import real_pick_anygrasp_only as rp
    quads = [np.asarray(q, float) for q in rp.GRASP_FRAMES]

    # The sheet outline: only a 13-point calibration has the four corner
    # touches (the older nine-point file has board corners last, which would
    # draw a 180 mm "paper" in the middle of the sheet).
    sheet = (np.asarray(calib.get("base_points", [])[-4:], float)
             if calib.get("region_corners_px") else np.zeros((0, 3)))
    cam = np.asarray(calib["p_base_cam"], float)

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    # ---------------- side view: y (right) vs z (up) ----------------------
    fig, ax = plt.subplots(figsize=(10, 7))
    zs = np.linspace(0.0, 0.85, 50)
    ys = [plane_y_at_x0(plane, z) for z in zs]
    ok = [(z, y) for z, y in zip(zs, ys) if y is not None and -0.3 < y < 0.9]
    if ok:
        zz, yy = zip(*ok)
        ax.plot(yy, zz, color="tab:blue", lw=3, label="mount face (x = 0)")
    ax.axvline(WALL_Y, color="tab:red", lw=4)
    ax.text(WALL_Y + 0.005, 0.78, "WALL", color="tab:red", fontsize=12,
            fontweight="bold")
    if len(sheet) == 4:
        y0, y1 = sheet[:, 1].min(), sheet[:, 1].max()
        ax.plot([y0, y1], [PAPER_Z, PAPER_Z], color="tab:green", lw=6,
                solid_capstyle="butt")
        ax.text((y0 + y1) / 2, PAPER_Z + 0.02,
                f"paper  y {y0:.3f} .. {y1:.3f}", color="tab:green",
                ha="center")
    if touched.size:
        ax.scatter(touched[:, 1], touched[:, 2], s=90, facecolors="none",
                   edgecolors="tab:green", linewidths=2, zorder=5)
        for i, p in enumerate(touched[:4], start=1):
            ax.text(p[1], p[2], f" {i}", color="tab:green", fontsize=11)
    try:
        pts = arm_outline(home_q)
        ax.plot(pts[:, 1], pts[:, 2], color="0.55", lw=1.4)
        ax.text(np.mean(pts[:, 1]), np.max(pts[:, 2]) + 0.01, "home",
                color="0.35", ha="center")
    except Exception as exc:              # noqa: BLE001 - drawing only
        print(f"  (home outline skipped: {exc})")
    try:
        pq = json.loads(PLACE.read_text()).get("q_rad")
        if pq:
            pts = arm_outline(pq)
            ax.plot(pts[:, 1], pts[:, 2], color="0.75", lw=1.4)
            ax.text(np.mean(pts[:, 1]), np.max(pts[:, 2]) + 0.01, "drop",
                    color="0.55", ha="center")
    except Exception as exc:              # noqa: BLE001
        print(f"  (drop outline skipped: {exc})")
    ax.plot([cam[1]], [cam[2]], marker="s", color="k", ms=8)
    ax.text(cam[1], cam[2] + 0.02, "camera", ha="center", fontsize=10)
    ax.set_xlim(-0.3, 0.9)
    ax.set_ylim(-0.05, 0.85)
    ax.set_xlim(-0.35, 0.9)
    ax.set_xlabel("y (m, forward)")
    ax.set_ylabel("z (m, up)")
    ax.set_title(f"SIDE VIEW  (y right, z up)   mount tilt from vertical "
                 f"{np.degrees(np.arccos(abs(n[2]))):.1f} deg")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out.with_name(out.name + "_side.png"), dpi=110)
    plt.close(fig)

    # ---------------- top view: x (right) vs y (forward) ------------------
    fig, ax = plt.subplots(figsize=(10, 7))
    lines = []
    for z_cut in (0.00, 0.50):
        pxy, dxy = plane_xy_at_z(plane, z_cut)
        if pxy is None:
            continue
        t = np.linspace(-0.8, 0.8, 2)
        line = pxy[None, :] + t[:, None] * dxy[None, :]
        lines.append(line)
        ax.plot(line[:, 0], line[:, 1], color="tab:blue", lw=2,
                ls="-" if z_cut == 0.0 else "--",
                label=f"mount face at z = {z_cut:.2f} m")
    if len(lines) == 2:
        poly = np.vstack([lines[0], lines[1][::-1]])
        ax.fill(poly[:, 0], poly[:, 1], color="tab:blue", alpha=0.12,
                label="mount footprint, z 0 .. 0.5 m")
    ax.axhline(WALL_Y, color="tab:red", lw=3)
    ax.text(0.62, WALL_Y + 0.008, "WALL", color="tab:red", ha="right",
            fontweight="bold")
    for i, q in enumerate(quads):
        qq = np.vstack([q, q[:1]])
        ax.plot(qq[:, 0], qq[:, 1], color="tab:orange", lw=2,
                label="GRASP_FRAMES" if i == 0 else None)
    if len(sheet) == 4:
        ss = np.vstack([sheet, sheet[:1]])
        ax.plot(ss[:, 0], ss[:, 1], color="tab:green", lw=2, label="paper")
    if touched.size:
        ax.scatter(touched[:, 0], touched[:, 1], s=70, facecolors="none",
                   edgecolors="tab:green", linewidths=2, zorder=5)
    ax.plot([0], [0], marker="^", color="k", ms=10)
    ax.text(0.005, -0.01, "base", fontsize=10)
    ax.plot([cam[0]], [cam[1]], marker="s", color="k", ms=8)
    ax.text(cam[0], cam[1] + 0.012, "camera", ha="center", fontsize=10)
    ax.set_xlim(-0.45, 0.65)
    ax.set_ylim(0.0, 0.65)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m, forward)")
    ax.set_aspect("equal")
    ax.set_title("TOP VIEW  (x right, y up)   the mount face as two cut lines")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out.with_name(out.name + "_top.png"), dpi=110)
    plt.close(fig)

    print(f"wrote {out.with_name(out.name + '_side.png')}")
    print(f"wrote {out.with_name(out.name + '_top.png')}")
    print(f"plane: n={np.round(n, 4).tolist()} p0={np.round(p0, 4).tolist()}")
    print(f"tilt from vertical {np.degrees(np.arccos(abs(n[2]))):.1f} deg")
    if touched.size >= 3:
        d = np.linalg.norm(touched[:, :2], axis=1)
        print(f"touched points span x {np.ptp(touched[:, 0])*1000:.0f} mm, "
              f"y {np.ptp(touched[:, 1])*1000:.0f} mm, "
              f"z {np.ptp(touched[:, 2])*1000:.0f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

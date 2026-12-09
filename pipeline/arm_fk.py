"""Forward kinematics of the LiteArm SE, read from the robot's own URDF.

WHY NOT ``litearm_kin.py``: that file rebuilds the chain from a hand-typed DH
table and is 128 mm / 124 deg off at the home pose -- measured 2026-11-25
against ``robot_home.json`` -- so anything built on it is fiction.  The URDF at
``~/phb/ws/src/litearm_description/urdf/litearm_description.urdf`` gives the
same flange pose as the firmware to **0.4 mm and 0.0 deg** at home:

    URDF  ee_link          (+0.0035, -0.0584, +0.3517)
    recorded flange        (+0.0035, -0.0586, +0.3520)

The SDK has no ``fk(q)`` (its own docs say so: "没有 fk(q)：PC 侧不带运动学模型"),
so this module is the PC-side answer, and it is only as good as that URDF.

WHAT IT IS FOR: a pre-flight check of a PLANNED joint line against the camera
mount.  The firmware checks joint limits only; nothing on the path knows where
the arm's LINKS are, which is how a J1 swing walked into the mount twice
(2026-11-19, 2026-11-25).

LIMITS, stated because they matter:
  * it checks the planned straight line in joint space, not the firmware's
    tracking of it;
  * it knows the axis and the USER-NAMED keep-out volume, nothing else -- no
    table, no objects, no gripper geometry beyond the tool point;
  * joints are numbered q[0..6] = joint1..joint7, radians, as the SDK reports.

    python arm_fk.py            # print the joint origins at home and at drop
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from litearm_paths import ROOT, urdf as _urdf_path

#: The URDF lives in the litearm_description repository.  ``$LITEARM_URDF``
#: wins, then a copy next to this code, then the development checkout -- see
#: litearm_paths.urdf().  Ship the file with the code when handing this over.
URDF = _urdf_path()
#: Chain order for q[0..6]; the URDF names them joint1..joint7 and the flange
#: is a fixed joint on top.
CHAIN = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6",
         "joint7", "ee_link")


def _load(path=URDF):
    root = ET.parse(path).getroot()
    out = {}
    for j in root.findall("joint"):
        o, ax = j.find("origin"), j.find("axis")
        out[j.get("name")] = dict(
            type=j.get("type"),
            xyz=np.array([float(v) for v in (o.get("xyz", "0 0 0")).split()])
            if o is not None else np.zeros(3),
            rpy=[float(v) for v in (o.get("rpy", "0 0 0")).split()]
            if o is not None else [0.0, 0.0, 0.0],
            axis=np.array([float(v) for v in (ax.get("xyz", "0 0 1")).split()])
            if ax is not None else np.array([0.0, 0.0, 1.0]))
    return out


_JOINTS = _load()


def frames(q):
    """Joint origins (8 x 3, metres, base frame) for joint vector *q*.

    Index 0..6 are joint1..joint7, index 7 is the flange (``ee_link``).
    """
    q = np.asarray(q, float).reshape(7)
    T, out, qi = np.eye(4), [], 0
    for name in CHAIN:
        c = _JOINTS[name]
        T = T @ np.block([[Rot.from_euler("xyz", c["rpy"]).as_matrix(),
                           c["xyz"][:, None]], [np.zeros((1, 3)), 1.0]])
        if c["type"] in ("revolute", "continuous"):
            T = T @ np.block([[Rot.from_rotvec(c["axis"] * q[qi]).as_matrix(),
                               np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]])
            qi += 1
        out.append(T[:3, 3].copy())
    return np.asarray(out)


def flange(q):
    """(xyz, R) of the flange -- the pose the SDK reports with a zero TCP."""
    q = np.asarray(q, float).reshape(7)
    T, qi = np.eye(4), 0
    for name in CHAIN:
        c = _JOINTS[name]
        T = T @ np.block([[Rot.from_euler("xyz", c["rpy"]).as_matrix(),
                           c["xyz"][:, None]], [np.zeros((1, 3)), 1.0]])
        if c["type"] in ("revolute", "continuous"):
            T = T @ np.block([[Rot.from_rotvec(c["axis"] * q[qi]).as_matrix(),
                               np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]])
            qi += 1
    return T[:3, 3].copy(), T[:3, :3].copy()


def link_points(q, per_link=4, along_tool=(0.0, 0.160835, 0.176629)):
    """A conservative point cloud for the arm along *q*.

    Joint origins plus evenly spaced points on every segment between them, then
    the points on the tool axis: the flange (0), the grasp centre (160.8 mm)
    and the fingertip (176.6 mm).  The guard only needs "is any of this past
    the wall": if a straight link is past it, so is the sampled cloud.
    """
    f = frames(q)
    pts = [p for p in f]
    for i in range(1, len(f)):
        a, b = f[i - 1], f[i]
        for k in range(1, per_link + 1):
            pts.append(a + (b - a) * (k / (per_link + 1.0)))
    _, R = flange(q)
    for d in along_tool:
        pts.append(f[-1] + float(d) * R[:, 2])
    return np.asarray(pts, float)


def closest_to_axis(pts, xy=(0.0, 0.0), r_max=None, z_range=(0.0, 1.0)):
    """Signed clearance from the points to a vertical cylinder.

    Positive = outside the cylinder of *r_max* around *xy* within *z_range*.
    A point above/below the z range is measured to the nearest end instead, so
    a column with a finite height behaves like a box corner rather than an
    infinitely tall wall.  Returns ``(clearance, point)``.
    """
    pts = np.asarray(pts, float)
    c = np.asarray(xy, float)
    d = np.linalg.norm(pts[:, :2] - c, axis=1)
    z0, z1 = z_range
    dz = np.maximum(0.0, np.maximum(z0 - pts[:, 2], pts[:, 2] - z1))
    radial = np.maximum(0.0, d - (r_max if r_max is not None else 0.0))
    clear = np.hypot(radial, dz) if r_max is not None else np.hypot(d, dz)
    k = int(np.argmin(clear))
    return float(clear[k]), pts[k]


def closest_along_line(q0, q1, samples=41, **kw):
    """Worst (smallest) clearance along the joint line q0 -> q1."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    worst, wp = np.inf, None
    for s in np.linspace(0.0, 1.0, samples):
        d, p = closest_to_axis(link_points(q0 + s * (q1 - q0)), **kw)
        if d < worst:
            worst, wp = d, p
    return float(worst), wp


# --------------------------------------------------------------------------
# The wall -- the operator's own definition (given on 2026-11-23)
# --------------------------------------------------------------------------
#: A vertical wall along the sheet's FAR edge, one metre tall.  From the
#: 2026-11-23 measurement the sheet spans x -0.389..+0.187, y +0.153..+0.549,
#: so the far edge is the line y = +0.549 and the ALLOWED side is y < that.
#: Base frame, metres.  The camera mount is past it.
WALL_Y = 0.549
WALL_X = (-0.389, 0.187)
WALL_Z_MAX = 0.989          # one metre above the table (TABLE_Z = -0.011)
#: Nothing may come closer than this to the wall.
WALL_MARGIN = 0.02


class KeepOutViolation(RuntimeError):
    """A planned path would take part of the arm past the wall -- nothing sent."""


# --------------------------------------------------------------------------
# The camera mount's FACE -- a tilted plane, measured with the arm
# --------------------------------------------------------------------------
#: Written by record_mount_plane.py (three points touched with the closed
#: gripper tip, so the arm's own TCP is the ground truth).  ``normal`` points
#: to the ALLOWED side -- the side the arm's home pose is on.
MOUNT_PLANE_FILE = ROOT / "mount_plane.json"
#: Nothing may come closer than this to the mount's face.
MOUNT_MARGIN = 0.03


def mount_plane():
    """(normal, point) of the recorded mount face, or None if not recorded."""
    try:
        d = json.loads(MOUNT_PLANE_FILE.read_text())
        return np.asarray(d["normal"], float), np.asarray(d["point"], float)
    except Exception:                   # noqa: BLE001 - not recorded yet
        return None


def closest_to_mount_plane(pts, plane=None):
    """(smallest signed distance, point) to the mount's face.

    Signed: positive = the allowed (arm) side.  ``(inf, None)`` when no plane
    has been recorded -- the guard then simply has nothing to say about it.
    """
    if plane is None:
        plane = mount_plane()
    if plane is None:
        return float("inf"), None
    n, p0 = plane
    pts = np.asarray(pts, float)
    d = pts @ n - float(n @ p0)
    k = int(np.argmin(d))
    return float(d[k]), pts[k]


def closest_to_wall(pts, wall_y=WALL_Y, wall_x=WALL_X, wall_z_max=WALL_Z_MAX):
    """(smallest signed distance to the wall, the point that is closest).

    Signed: positive = the allowed side (y below the wall), negative = past it.
    Points outside the wall's x span or above its top are not constrained.
    """
    pts = np.asarray(pts, float)
    worst, wp = np.inf, None
    for p in pts:
        if not (wall_x[0] <= p[0] <= wall_x[1] and p[2] <= wall_z_max):
            continue
        d = wall_y - p[1]
        if d < worst:
            worst, wp = d, p
    return float(worst), (None if wp is None else np.asarray(wp, float))


def check_space_path(q0, q1, samples=41, margin=WALL_MARGIN):
    """Check the JOINT LINE q(s) against the wall before it is sent.

    Returns ``(ok, note, worst, point)``.  ``note`` is ready for the log.  Only
    the PLANNED straight line is checked, not the firmware's tracking of it --
    that is the documented limit of a pre-flight check.
    """
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    plane = mount_plane()
    worst_all, wp_all = np.inf, None
    worst_mp, mp_all = np.inf, None
    for s in np.linspace(0.0, 1.0, samples):
        q = q0 + s * (q1 - q0)
        pts = link_points(q)
        d, p = closest_to_wall(pts)
        if d < worst_all:
            worst_all, wp_all = d, p
        d2, p2 = closest_to_mount_plane(pts, plane)
        if d2 < worst_mp:
            worst_mp, mp_all = d2, p2
    ok_wall = worst_all >= margin
    ok_mount = worst_mp >= MOUNT_MARGIN
    ok = bool(ok_wall and ok_mount)
    if wp_all is None:
        note = "closest to the wall n/a (nothing inside its span)"
    else:
        note = (f"wall {worst_all*1000:+.0f} mm (need {margin*1000:.0f})")
    if mp_all is not None:
        note += (f", mount face {worst_mp*1000:+.0f} mm "
                 f"(need {MOUNT_MARGIN*1000:.0f}) at "
                 f"({mp_all[0]:+.3f},{mp_all[1]:+.3f},{mp_all[2]:+.3f})")
    return ok, note, float(min(worst_all, worst_mp)), (
        wp_all if worst_all <= worst_mp else mp_all)


def check_tool_line(p0, p1, samples=21, margin=WALL_MARGIN):
    """Wall check for a CARTESIAN move: the tool point's straight line only.

    ``move_cart`` has no joint samples (getting them would cost one firmware IK
    per sample), so the links are not checked there -- only the tool point,
    which is the part that goes lowest and farthest.
    """
    p0, p1 = np.asarray(p0, float)[:3], np.asarray(p1, float)[:3]
    plane = mount_plane()
    worst, wp = np.inf, None
    worst_mp, mp_all = np.inf, None
    for s in np.linspace(0.0, 1.0, samples):
        p = (p0 + s * (p1 - p0))[None, :]
        d, q = closest_to_wall(p)
        if d < worst:
            worst, wp = d, q
        d2, q2 = closest_to_mount_plane(p, plane)
        if d2 < worst_mp:
            worst_mp, mp_all = d2, q2
    if wp is None and mp_all is None:
        return True, "tool line clear (nothing inside the guard's span)", np.inf, None
    note = f"tool line: wall {worst*1000:+.0f} mm (need {margin*1000:.0f})"
    if mp_all is not None:
        note += f", mount face {worst_mp*1000:+.0f} mm (need {MOUNT_MARGIN*1000:.0f})"
    return (worst >= margin and worst_mp >= MOUNT_MARGIN), note, \
        float(min(worst, worst_mp)), (wp if worst <= worst_mp else mp_all)


def _main():
    home = np.array(json.loads(
        (ROOT / "robot_home.json").read_text())["q_rad"])
    drop = np.array(json.loads(
        (ROOT / "place_pose.json").read_text())["q_rad"])
    for tag, q in (("HOME", home), ("DROP", drop)):
        f = frames(q)
        print(f"\n{tag}: joint origins (mm)")
        for i, p in enumerate(f):
            print(f"   {'ee' if i == 7 else 'J' + str(i + 1)}"
                  f"  ({p[0]*1000:+7.1f},{p[1]*1000:+7.1f},{p[2]*1000:+7.1f})")
    print("\nWall (y = +0.549, the sheet's far edge), margin +20 mm:")
    for tag, a, b in (("HOME", home, home), ("DROP", drop, drop),
                      ("HOME -> DROP", home, drop),
                      ("DROP -> HOME", drop, home)):
        ok, note, worst, p = check_space_path(a, b)
        print(f"   {tag:14s} {'OK ' if ok else 'BLOCKED'}  {note}")


if __name__ == "__main__":
    _main()

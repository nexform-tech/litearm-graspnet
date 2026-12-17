"""Real-machine pick-and-place that uses ONLY AnyGrasp to choose the grasp.

This is ``real_pick_anygrasp.py`` with the other two selection methods removed
(2026-11-18, operator's request):

* the shortest-chord measurement at the object's centroid -- gone;
* the silhouette/outline rectangle -- gone;
* the silhouette fallback that used to add a pose for blobs the model gave
  nothing usable for -- gone too, so a cycle with no model candidate reports it
  and looks again instead of grasping an invented rectangle.

What remains is the model's own grasp, gated by geometry: width inside the jaw
stroke, standing on the paper, not on the robot, on the object itself, pad
corners clear of the paper, firmware IK solvable from home with joint margin,
and a pre-grasp that is solvable too.  A miss retries the SAME object with the
model's next candidate, descending 2 mm deeper each time (capped at +8 mm).

Order still matters: with ``--execute`` the arm goes home first, and only then
is the frame captured -- otherwise the gripper stands in the shot.

Hard rule from the operator: the FLANGE never goes below 0.29 m while grasping,
so the grasp centre never goes below FLANGE_MIN_Z - 0.160835.

The two black rectangles the operator drew on the paper (joined, sharing a
middle line) are the grasp areas, each inset by 10 mm: an object whose centre
is outside both is not looked at, and a candidate whose grasp point is outside
both is refused (see GRASP_FRAMES).

Run modes::

    python real_pick_anygrasp_only.py                     # dry run, one frame
    python real_pick_anygrasp_only.py --execute           # one object, stop above it
    python real_pick_anygrasp_only.py --execute --stage place   # one object, place it
    python real_pick_anygrasp_only.py --execute --loop    # run until Ctrl+C

``--loop`` re-captures after every cycle, so each pick is planned from a fresh
frame.  It never exits on its own: while the white area has objects it keeps
picking and placing, and while it is empty it looks again every ``--idle-s``
seconds (default 1).  Stop it with Ctrl+C.  The arm is never disabled and
never emergency-stopped from this script: an emergency stop latches a state
that only reset() + clear_faults() + enable() clears, and disable() lets the
arm drop.  A move already accepted by the firmware finishes on its own.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
import unicodedata
from pathlib import Path

import numpy as np

#: Repository root.  Resolved from this file (or $LITEARM_ROOT), never from the
#: user's home directory, so the tree runs from wherever it is checked out.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from litearm_paths import ROOT, litegrip_src  # noqa: E402

HOME = ROOT
sys.path.insert(0, str(HOME))

from extrinsics import (R_BASE_CAM, P_BASE_CAM, OFFSET, cam_to_base,  # noqa: E402
                        cam_to_base_many, CAM_XY_MATRIX, CAM_XY_SHIFT)


# --------------------------------------------------------------------------
# Timing (2026-11-26)
# --------------------------------------------------------------------------
#: Every step of a cycle prints one ``[TIMER]`` line, so the run log answers
#: "where did the 20 s go" without guessing.  Nothing here changes behaviour:
#: the marks only read the clock and print.
#:
#: `_mark(label)`        -- time since the previous mark, plus the cycle total.
#: `_mark(label, dt)`    -- a step that measured itself (motions, gripper).
#: `_timer(label)`       -- context manager for a block that is not a function.
#:
#: The IK counter exists because the firmware solve is a serial round trip and
#: the selection can call it dozens of times per cycle (2 seeds x 2 frames x
#: 6 candidates x 3 approach heights); the count says which it was.
_TM = {"cycle": None, "last": None}
_IK = {"calls": 0, "s": 0.0}
#: Last measured duration of "moving home", seconds.  The out-of-view probe
#: needs it BEFORE the move it is about to predict, so it uses the previous
#: cycle's number.
_HOME_DUR = {"s": None}


def _cycle_start():
    now = time.monotonic()
    if _TM["cycle"] is not None:
        # Reported here, not at the end of the body: the body has several
        # early `continue`s and a try/finally around it would be a behaviour
        # change waiting to happen.
        print(f"[TIMER] ---------- 上一轮合计 {now - _TM['cycle']:6.2f} s "
              "----------")
    _TM["cycle"] = now
    _TM["last"] = now
    print("[TIMER] ---------- cycle start ----------")


def _display_width(s):
    """Terminal columns for *s* -- a CJK glyph is two, not one."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def _pad(s, width):
    return s + " " * max(0, width - _display_width(s))


def _setup_logging(level: str = "INFO") -> None:
    """Send the SDKs' own logging into this run's log.

    LiteGrip reports each ramp's schedule, its stall decision, enable retries
    and the CAN transport's state through ``logging.getLogger("litegrip")``.
    With no handler configured, Python drops everything below WARNING -- which
    is why the 2026-11-27 slow/stalled opens left only a duration in the log and
    no reason.  The format keeps the logger name so the source is obvious, and
    ``run_pick.sh`` already tees stderr into ``logs/pick_*.log``.

    The INFO volume is low: connect, calibration, one line per move, plus any
    warning.  ``--log-level WARNING`` turns the per-move lines off.
    """
    level = str(level).upper()
    if level not in ("DEBUG", "INFO", "WARNING", "ERROR"):
        level = "INFO"
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )


def _mark(label, dt=None):
    now = time.monotonic()
    if dt is not None:
        own = float(dt)
    elif _TM["last"] is None:
        # First mark before any _cycle_start() -- the startup ones.  There is
        # no previous step to measure, so the "own" time is unknown.
        own = 0.0
        _TM["last"] = now
    else:
        own = now - _TM["last"]
        _TM["last"] = now
    total = "" if _TM["cycle"] is None else f"   | {now - _TM['cycle']:6.2f} s"
    print(f"[TIMER] {_pad(label, 34)} {own:6.2f} s{total}")


class _timer:
    """with _timer("名字"): ... -- marks the block on the way out."""

    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t = time.monotonic()
        return self

    def __exit__(self, *exc):
        _mark(self.label, time.monotonic() - self.t)
        return False


def _install_ik_timer(arm):
    """Count and time every firmware IK call.  Wraps the bound method once."""
    raw = arm.ik

    def ik(*a, **k):
        t = time.monotonic()
        try:
            return raw(*a, **k)
        finally:
            _IK["calls"] += 1
            _IK["s"] += time.monotonic() - t

    arm.ik = ik


def _ik_reset():
    _IK["calls"], _IK["s"] = 0, 0.0


def _ik_report(label):
    print(f"[TIMER] {_pad(label, 34)} {_IK['s']:6.2f} s   "
          f"(IK 调用 {_IK['calls']} 次)")


TCP_GRASP_CENTRE = 0.160835
TOOL_LENGTH = 0.176629
FINGER_BELOW_GRASP = TOOL_LENGTH - TCP_GRASP_CENTRE     # 15.8 mm

#: Paper height in the BASE frame, used only as the reference band for the z
#: gate (GRASP_Z_RANGE) and for the "is this about the table" prints.
#:
#: 2026-11-18: the setup was rebuilt (new table surface, camera moved and
#: re-calibrated).  Measured from the nine calibrated touch points, whose plane
#: fits to 0.5 mm: z(mm) = -26.7 - 0.014*x(mm) + 0.035*y(mm), i.e. -11 mm at
#: the middle of the workspace (-0.05, +0.425).  The old value was +106 mm.
TABLE_Z = -0.011

#: Paper plane in the BASE frame, measured with the ARM during the nine-point
#: calibration (plane fit residual 0.51 mm):  z = a + b*x + c*y.
#:
#: Why the arm and not the camera (measured 2026-11-18): on this rig the depth
#: chain and the arm disagree by ~40 mm in z -- the sheet reads +30 mm through
#: the depth (median over 435k paper pixels) and -11 mm through the touches
#: (spread 1.2 mm over nine points).  The floor is about where the PADS are
#: relative to the sheet, and the pads live in the ARM's frame, so the sheet is
#: taken from the arm's own measurement.  The depth keeps doing what it is good
#: at: RELATIVE heights (is there an object standing on the paper), where the
#: bias cancels.
#:
#: Re-measure these three numbers whenever the table is moved or re-shimmed --
#: they come straight out of a calibration run's `base_points_raw`.
#: RE-FITTED 2026-11-26 from the thirteen-point calibration's four SHEET-CORNER
#: touches (base_points[-4:]): fit residual +-0.6 mm, i.e. the sheet is flat to
#: better than a millimetre over 500 mm.  The old triple (-0.026666, -0.014234,
#: +0.034687) came from the 2026-11-18 nine-point run on the old rig and was up
#: to 6 mm out at the sheet's corners here.
PAPER_PLANE_A = -0.020726
PAPER_PLANE_B = -0.003188
PAPER_PLANE_C = +0.019187

#: The D435i's depth reads this much NEAR at the working distance, so every
#: depth-derived point lands that much HIGHER in the base frame than the arm's
#: own coordinates.  It is added to the raw depth in capture(), which puts the
#: model's poses, the object heights, the plane fit and the calibrated floor
#: into ONE frame -- without it pos.z = max(model z, floor) takes the model's
#: vote every time and the pads close above the object ("74 -> -0.1 mm, EMPTY").
#:
#: This is a property of the SENSOR AND ITS MOUNT, so it must be re-measured
#: whenever the camera is moved or the extrinsics are recalibrated.  Measured
#: values: 38 mm on 2026-11-18 (touch plane -14.0 mm vs depth +19.8 mm), and
#: 11 mm on 2026-11-19 14:53 after the camera was re-mounted and recalibrated
#: (five clean sheet samples read -34..-46 mm through the depth against a
#: touched plane of -11..-17 mm; the median gap was 27 mm, so 38 - 27 = 11).
DEPTH_OFFSET_MM = 11.0

#: How many frames to throw away before the capture, and how long to let the
#: sensor settle on top of that.  The D435i's first frames after start() carry
#: a different exposure and its depth can read ~20 mm off, so SOME settling is
#: required -- but ``capture()`` runs once per cycle and re-opens the stream
#: every time, so the settle time is paid on every cycle.
#:
#: 30 frames + 0.5 s is what the rig has always used and what the 2026-11-19
#: camera move was validated with.  They are only paid when the stream is
#: (re)opened now -- see CAMERA_KEEP_OPEN.
CAPTURE_WARMUP_FRAMES = 30
CAPTURE_SETTLE_S = 0.5
#: Capture geometry and how many frames the median is taken over.
CAPTURE_W = 1280
CAPTURE_H = 720
CAPTURE_FRAMES = 5
#: How hard capture() tries to bring a dead stream back.  The D435i sits on a
#: port with USB autosuspend on (``power/control = auto``, not changeable
#: without root), so a stream that was idle across the arm's motion can time
#: out -- "Frame didn't arrive within 5000" -- and the reopen right after it
#: answers "Device or resource busy" (errno 16) while the kernel is still
#: releasing the uvc device.  One retry after 0.5 s was not enough (measured
#: 2026-11-23: the run died on cycle 1); the wait below is deliberately longer
#: than the release takes.
CAPTURE_REOPEN_TRIES = 4
CAPTURE_REOPEN_WAIT_S = 2.5

#: Keep the RealSense stream OPEN between captures (operator's call,
#: 2026-11-19 17:0x).  Measured budget for one open/close capture:
#:
#:     pipe.start()        0.12 s      pipe.stop()        0.51 s
#:     30 warm-up frames   1.51 s      CAPTURE_SETTLE_S   0.50 s
#:     5 aligned frames    0.18 s      -----------------------------
#:                                     2.82 s per cycle
#:
#: With the stream kept open a capture is "discard CAPTURE_DISCARD_FRAMES,
#: take 5" = **0.30 s**, measured five times in a row, so this saves ~2.5 s per
#: cycle.  The cost is a stream that can die while idle: capture() handles that
#: by stopping it and opening a new one (one retry).  Set this to False to go
#: back to opening and closing the stream on every capture.
CAMERA_KEEP_OPEN = True
#: Frames thrown away before a capture while the stream is open.  The arm has
#: just left the view, and the auto-exposure is still coming back from the
#: darker frame it presented; 10 frames = 0.33 s of recovery.
CAPTURE_DISCARD_FRAMES = 10

#: The open stream, or Nones when it is closed.  Only capture() touches this.
_CAM = {"pipe": None, "align": None, "scale": None, "K": None}

#: Health-check offset for the per-frame paper print.  The depth is corrected
#: in capture() now, so the sheet should read TABLE_Z directly: 0.
DEPTH_Z_BIAS = 0.0
#: Hard floor for the FLANGE, measured along the tool axis.
#:
#: It was 0.260 when the table sat at +106 mm.  With the table rebuilt 11 cm
#: lower (paper at -11 mm) that number became a wall: the fingertip sits
#: 176.6 mm under the flange, so a 0.260 floor stops the tool point at +99 mm
#: and the pads 94 mm above the paper -- measured 2026-11-18 as
#: "lowest pad corner is +51.5 mm above the paper", followed by the guard
#: tripping at "grasp flange z 0.2580 < 0.260" once the 2 mm descent was added.
#:
#: 0.155 keeps 16 mm of headroom under the pose the PAD floor asks for
#: (flange ~0.172 for a vertical grasp on this table) -- enough even for the
#: deepest descent this pipeline can command (the old 38 + 8 mm retry put the
#: flange at 0.156; the descent is a flat 30 mm since 2026-11-19) -- while
#: still keeping the fingertip ~10 mm above the paper if anything ever
#: bypasses the pad floor.
#: CHANGE THIS whenever the table height changes.
FLANGE_MIN_Z = 0.155
GRASP_CENTRE_MIN_Z = FLANGE_MIN_Z - TCP_GRASP_CENTRE

# Sanity band around the known table height, nothing more.  Its only job is
# to reject candidates that are not standing on the table at all: black
# objects read far on the RealSense (a black cable measured +107 mm here), and
# a grasp in mid-air wastes a whole cycle.  It is NOT a table-height measurement.
#
# The LOWER bound used to be -60 mm, i.e. it let through grasp points six
# centimetres UNDER the table -- depth noise, never an object.  Those cannot be
# solved: measured 2026-11-23 on this rig, a firmware IK that fails costs
# 0.68 s while one that succeeds costs 3 ms, and every such candidate went
# through the whole IK ladder before being rejected (30 failures = 21.6 s of
# selection, seen the same day).  -5 mm still admits anything lying on the
# sheet (the paper itself reads +-2 mm and the model puts flat-object grasps on
# the surface) and rejects the under-table class outright.
GRASP_Z_RANGE = (-0.005, 0.080)
#: How far the model's own pose z may sit from the depth the camera measured
#: at that pose's pixel, in millimetres (see depth_agrees()).
#:
#: Both numbers are the SAME quantity -- ``depth_mm`` is z along the colour
#: camera's optical axis (RealSense aligned depth) and ``pose7_cam[2]`` is that
#: same axis in metres -- and the +11 mm capture offset is already inside both,
#: so the comparison needs no extrinsics and no calibration.
#:
#: 50 mm is the value the vendor's own demo uses on this box ("|pose_z -
#: 实测深度| <= 50mm").  It is deliberately loose: a top-down grasp on a tall
#: object sits up to half the object's height BELOW its top surface, and a
#: grasp point at an object's edge projects onto the table behind it.
#:
#: Measured 2026-11-23: a grasp 74 mm above the paper (an operator holding the
#: object, the shadowed sheet read as one blob) passed every other gate and was
#: executed in mid-air.  Its pose-vs-depth difference was 74 mm; this check
#: rejects it.
DEPTH_MATCH_MM = 50.0
#: Half-width, in pixels, of the window the measured depth is taken from --
#: 5x5.  A 20 mm object is only ~26 px at this camera height, so single-pixel
#: depth is noisy; the median over a small window is what the model itself saw.
DEPTH_MATCH_PATCH = 2
#: xmin xmax ymin ymax -- the outer sanity box in the base frame.
#: 2026-11-18: re-measured after the setup was rebuilt (the sheet now spans
#: x -0.389..+0.187, y +0.153..+0.549, measured from 259k white pixels through
#: the re-calibrated extrinsics).  The old box (-0.25..0.15, 0.30..0.55) cut
#: off the -x AND -y halves of the sheet -- the two blocks on it sat at y ~0.23
#: and every candidate aimed at them died as "xy (-0.00,0.27)".
#:
#: 2026-11-24: widened (x max 0.17 -> 0.19, y min 0.20 -> 0.16) so it fully
#: CONTAINS the two drawn boxes: the LEFT box reaches x +0.188 and both boxes
#: reach y ~0.173.  The BOXES, not this rectangle, decide what may be grasped
#: and placed -- in_grasp_frame() refuses anything outside them -- so this
#: only stops the outer sanity box from clipping their edges.  Points off the
#: paper are still refused by in_region (the white-paper hull).
#:
#: 2026-11-26: re-widened for the new sheet, which spans x -0.254..+0.279,
#: y +0.138..+0.510.  The old x max of 0.19 would have silently refused every
#: candidate on the sheet's +x half -- 45 mm of the new grasp frame sits past
#: it, and the reason in the log would have read "xy (+0.21,0.30)" with
#: nothing obviously wrong.  The box now contains the whole sheet; the frames
#: and the paper hull still decide what is actually graspable.
XY_LIMITS = (-0.36, 0.29, 0.13, 0.53)
#: Opening range the pipeline will execute.  The upper bound is NOT the jaw
#: stroke: the arm always descends with the jaws fully open (measured 80.7 mm)
#: and then closes on force, so the model's ``width`` is advisory and never
#: commanded.  What matters is that the model is not aiming at something the
#: jaws cannot straddle, and on this rig it overestimates that by 1.4-2.1x
#: (tape roll 60.6 mm -> 86-100 mm proposed; cube ~22 mm -> 46-51 mm).  1.7x
#: the real opening covers that band with room to spare: 80.7 * 1.7 = 137 mm.
#: Proposals above it are rejected, so a genuinely huge object still cannot be
#: walked into.
#: Lower bound dropped from 12 mm to 6 mm (2026-11-18): the model UNDER-reads
#: small objects -- the two 15 mm blocks on this table came back as 4-10 mm
#: and were rejected outright.  The width is only a gate (the jaws always
#: descend wide and close on force), so a permissive floor costs nothing.
#:
#: Upper bound 137 -> 95 -> 80 -> 100 -> 120 mm (operator's call, 2026-11-25).
#: 80 mm was chosen as the jaws' measured maximum opening (80.7 mm; the 74 mm
#: work stroke is what the pipeline actually commands), but that reads the
#: number as if it were a command: it never is -- the arm descends with the
#: jaws at PASS_OPEN_MM and the model's width only decides whether the model
#: is aiming at something absurd.  Measured 2026-11-25 on a ~60 mm woven ball:
#: every one of its four proposals came back at the model's own ceiling of
#: 100 mm, which the 80 mm gate threw away -- a 60 mm ball the 74 mm jaws can
#: straddle perfectly well.  The same day a 50 mm plush charm also came back at
#: 100 mm on every candidate, so the ceiling is where the model parks anything
#: it does not understand; the gate now sits above it.
#:
#: The cost of a permissive gate: the model OVER-reads width by 1.4-2.1x, so a
#: genuinely huge object can still slip through and the close will then stall
#: on it.  That failure is visible in the closing trace and costs one cycle.
WIDTH_RANGE = (0.006, 0.120)
APPROACH = 0.03
APPROACH_TRIES = (0.03, 0.02, 0.015)

#: How far past the planned grasp point the descent ends: ONE number, 30 mm,
#: everywhere.  The two-sheet split (32 mm on the circled sheet, 38 mm on the
#: other) and the +2 mm-per-retry ladder are gone.
#:
#: 30 mm stops exactly at the planned grasp point, where the lowest pad corner
#: sits on the FINGER_MARGIN floor (4 mm since 2026-11-23); 28 stops 2 mm
#: short of it, so the corner keeps 6 mm of paper clearance (measured that way
#: in the log of 2026-11-25).
#:
#: 28 was the operator's call on 2026-11-19, buying 2 mm of paper clearance.
#: Back to 30 on 2026-11-25 because of a 15 mm marker pen: the pads' GRIPPING
#: face starts ~4 mm above the pad's lowest corner (the bottom 4 mm of the
#: finger is the outward lip, see FINGER_THICKNESS), so at 28 mm of descent
#: the face's lower edge sat 10 mm above the paper -- above the pen's equator
#: (7.5 mm).  The jaws therefore stopped at 14.0 mm on the pen's narrowing
#: shoulder (the model said 15.8 mm) and the pen fell at the instant of the
#: lift.  At 30 mm the face reaches 8 mm, i.e. the equator, without moving any
#: closer to the paper than the floor already allows.
DESCENT_MM = 30.0

#: How far the object is lifted clear of the table before the transfer starts,
#: measured from the PRE-GRASP point (i.e. 30 + 100 mm above the grasp point).
LIFT_CLEAR_M = 0.10

#: Room a joint must keep anywhere along the straight lift line for a grasp to
#: be accepted.  Checked during SELECTION (_lift_line_ok): the older selection
#: only looked at the grasp pose and the 30 mm pre-grasp, so a point could be
#: perfectly graspable and impossible to raise -- on 2026-11-26 the firmware
#: refused such a lift with "路点或段中插值越关节限位", with the object already
#: in the jaws.
LIFT_LINE_MIN_MARGIN = np.radians(5.0)

#: Heights to try when the lift is refused, measured from the pre-grasp point
#: (0.10 = 130 mm above the grasp point).  The floor is 0.08, not lower: a
#: shorter rise leaves less room over the objects left on the sheet (the
#: tallest blob seen is ~42 mm), and none of that is checked by the guard --
#: it knows the arm and the gripper, not the object between the pads.
LIFT_FALLBACKS = (0.10, 0.09, 0.08)

#: The seam between the two sheets, still printed so the log says which sheet a
#: grasp is on.  A straight line in the BASE frame:
#:     x = SEAM_X0 + SEAM_DX_DY * y          (metres, base frame)
#: Image-left is the LARGER base x here (this camera looks down with +x to the
#: left of the frame): the circled sheet is x > seam, the other one is x < seam.
SEAM_X0 = -0.1313
SEAM_DX_DY = 0.0413

# Jaw speed for every gripper move: open, close and the grasp's closing ramp.
# 40 mm/s is slower than the 50 mm/s SDK default and well under the ~73 mm/s
# the torque budget is sized for (ServoConfig.max_fb_vel_rad_s = 1.0 rad/s).
#: The CLOSING ramp under force (grasp()).  Kept at 40: the close ends with the
#: pads hitting the object, and a faster approach hits it harder -- a light or
#: thin object is knocked away rather than caught.
GRIP_SPEED_MM_S = 40.0
#: The POSITIONAL open/close ramps (open_wide, set_opening).  Nothing is hit at
#: the end of an open, so this one can run at the top of the torque budget.
#: Measured 2026-11-20: 52 mm of opening at 40 mm/s is 1.3 s of a ~20 s cycle.
OPEN_SPEED_MM_S = 70.0

# Every "open" in this file is now a POSITIONAL ramp (set_opening), not the
# SDK's force-budgeted open().  Measured on the rig: open() is a constant push
# whose command is clamped 1.5 mm ahead of the jaws, and against the gearbox's
# dry friction that is stick-slip -- the release "opened, closed a little,
# opened again" all the way to the target.  ramp_to tracks evenly instead
# (43.7 mm in 1.65 s, every 20 ms step 0.76 mm median / 0.95 mm max).  The SDK's
# force budget is still what grasp() uses, where a fixed squeeze is the point.
# The cost: a ramp has no force cap (~66 N available), so it only stays safe
# because nothing is ever wedged in the jaws -- grasps are 10 N.
#
# The jaws are opened with the SDK's own open(), which in the current SDK is a
# position ramp to the work stroke -- no force budget to tune here any more.
# (The old 20 N constant went away with the SDK's force-budgeted open().)


#: Extra IK seeds beyond the caller's (home).  The firmware's IK is LOCAL: from
#: the home pose it can converge to a branch that parks a wrist joint on its
#: limit and then reports the pose as unreachable.  Measured on an object at
#: (-0.198,+0.407): home gives "joint 6 at +1.5535 (limit)", while the SAME arm
#: hand-posed over that object in Studio sits at J4 -1.496 / J5 -1.470 /
#: J6 -0.569 / J7 +1.118 -- every joint far from its limits, and the grasp is
#: vertical (the home branch needed a 20 deg tilt, which tilted the closing
#: axis and made the pads meet the object at different heights).  These are the
#: Studio joints; they only steer the solver, the answer is still checked
#: against the limits.
IK_EXTRA_SEEDS = (
    [0.4953, 0.3710, 0.1406, -1.4963, -1.4696, -0.5690, 1.1175],
)
MIN_JOINT_MARGIN = 0.15
#: Candidates whose grasp point is closer than this are treated as the SAME
#: grasp and only one of them is tried first.  Measured 2026-11-23: a tall
#: object produced 20-50 model candidates inside a 20 mm patch, widths 40-66 mm
#: -- near duplicates, and every one of them costs firmware IK round trips.
IK_SHORTLIST_XY_M = 0.010
#: How many DISTINCT candidates go through firmware IK before the pipeline
#: falls back to trying every one.  Measured the same day: 30 survivors took
#: 21.6 s of `select`; the shortlist is what keeps the common case at 2-3 s.
IK_SHORTLIST_MAX = 6
#: After this many empty looks in a row, park the arm back at home.  The drop
#: pose no longer blocks the camera, so a long idle can sit there -- but an
#: unattended arm hanging over the drop point with the jaws open is not where
#: it should be if someone walks up and puts an object down.
IDLE_RETURN_HOME_AFTER = 3
GRIPPER_R = 0.09
#: Half the widest aperture this rig can physically reach (the 85.45 mm stroke
#: the URDF quotes is not what the jaws do: measured "opening 80.7 mm (target
#: 85)").  open() is capped at WORK_STROKE_MM, which is lower.
OPEN_HALF_WIDTH = 0.0404
#: Aperture open() is told to stop at, in mm from the closed zero.
#:
#: LiteGrip has this knob (``GripperConfig.work_stroke_mm``) so that "open"
#: stops INSIDE the mechanical travel and never presses the open stop.  The
#: shipped calibration sets it to 80 mm -- the margin was sized for an 85 mm
#: stroke ("两爪行程 85 mm，工作只用到 80 mm") -- but this unit only travels
#: 79.5 mm, so the margin is zero and every open() ends ON the stop with the
#: 25 N budget pressing it.  Setting 74 buys back 5 mm of margin.  Costs 5 mm
#: of jaw stroke, which nothing here needs: the widest object measured on this
#: table is ~24 mm wide.
WORK_STROKE_MM = 74.0
#: Opening the pipeline asks for when it has no specific one.  Must stay below
#: WORK_STROKE_MM, or the request can never be satisfied (reach_tol is 0.02 rad
#: = 1.47 mm, so a target closer than ~1.5 mm to where the jaws already are is
#: reported as "not reached" without moving).
PASS_OPEN_MM = 72.0
#: A close that moves the jaws less than this is SUSPICIOUS and gets a warning
#: in the log -- it is no longer a verdict (2026-11-25, "only the opening"
#: decides empty).  Two things produce it: the second close of a session on
#: this unit travels exactly 0 mm (the re-arm below is what fixes that), and a
#: real grasp of an object nearly as wide as PASS_OPEN_MM -- the jaws start at
#: 72 mm, so a ~67 mm object moves 5 mm and used to be thrown away as "nothing
#: between the pads" while it was firmly held.
MIN_CLOSE_MM = 5.0
#: "The jaws are shut -- there is no opening left", in mm of jaw opening.
#:
#: The SDK already defines the zero: ``GripperState.position_mm`` is 0 mm AT
#: THE CALIBRATED CLOSED LIMIT (litegrip gripper.py, ``get_state``:
#: ``(pos_closed_rad - position_rad) * close_sign * rad_to_mm``), and the limit
#: is the number the pads press when the jaws are empty.  So "closed" is a
#: threshold on that number -- no other bookkeeping is needed.
#:
#: 1 mm, the operator's standing value (2026-11-19 evening; 2 mm before that,
#: and 3 mm for a few hours on 2026-11-25 before being set back to 1).
#: On this rig an empty close runs all the way to 0.2 mm (measured twice, and
#: again 2026-11-25 with the pipeline's own close path: 74.1 -> 0.4 mm over
#: 2.6 s with nothing between the pads), while a real grip stops far short of
#: it: a block at its own width (>= 12 mm).
#:
#: WHAT 1 mm MISSES, recorded so the next person does not have to rediscover
#: it: the number the pads report when they are SHUT is not a constant.  Under
#: the 10 N force hold it drifts, and on 2026-11-20 one close sat at 1.4 mm --
#: above the 1 mm line, so an EMPTY grasp was called "held", carried for 5.1 s,
#: and only reported when the reading finally crept to 1.0 mm ("LOST IN
#: TRANSIT ... 5.1 s into the carry", logs/pick_20261120_112726.log).  Every
#: pre-grasp watch in the logs, sorted by its lowest reading, splits into two
#: groups with nothing in between:
#:
#:     1.2 1.2 1.3 1.3 1.3 1.3 1.3 1.4 1.4 1.4 mm   <- the jaws were SHUT
#:     5.9                                       mm   <- the narrowest real grip
#:     12.3 12.5 12.5 12.5 12.6 12.7 12.9 12.9 ... mm  <- every other real grip
#:
#: 3 mm would sit inside that gap (~1.6 mm above the highest shut reading and
#: 2.9 mm below the narrowest real grip) and was tried on 2026-11-25; the
#: operator set it back to 1 mm the same day.  At 1 mm an empty grasp that
#: happens to stop at 1.2-1.4 mm is carried and reported late, by the carry
#: watch, instead of at the pre-grasp.
#:
#: It is used twice, and both are the same question:
#:   1. right after the close -- a close that ends this narrow found nothing;
#:   2. while the object is CARRIED -- grasp() leaves its last MIT frame in
#:      force (kp=kd=0, feed-forward torque), so a lost object lets the pads
#:      run to that closed stop and the next read says so.  An object that
#:      twists out sideways WITHOUT letting the pads close is the one case this
#:      cannot see -- there is no force sensing to fall back on.
CLOSED_MM = 1.0
#: The measured force a close must END at for the pads to have met anything.
#:
#: The 10 N grip is torque control, so the number ``GraspResult.state.force_n``
#: carries is the measured current, not a repeat of the command: ``grasp()``
#: ramps the torque up from whatever it was flying at when the close handed
#: over, so a close that met an object hands over at 8-10 N while one that ran
#: into the stop hands over near zero.  Measured over 431 closes in logs/
#: (2026-11-25): ends ON THE STOP -> median 4.91 N, max 5.30 N (n=107); ends
#: ON AN OBJECT -> median 9.74 N, p5 7.37 N, min 6.37 N (n=324).
#:
#: 6.0 N sits in the gap with ~0.7 N either side.  It is a SECOND empty test,
#: not a replacement for CLOSED_MM: a close that stops at 1.0-1.4 mm (just
#: above the 1 mm line) used to be carried as "held" for seconds; its force is
#: 2.5-5.3 N, so it is caught here.
MIN_GRIP_FORCE_N = 6.0
#: How long the arm holds still at the pre-grasp once the lift is done, and how
#: often the jaws are read inside it.  The arm does not move during this -- it
#: is a dwell, not a move -- so an object that came free during the lift lets
#: the pads run to the closed stop, and a read inside this window says so.
#: Each read costs a 0xCC round trip (~50 ms), so 0.3 s at 0.1 s spacing still
#: gives 3 real measurements (1 s until 2026-11-19, 0.5 s until 2026-11-23 --
#: operator's calls to speed the cycle up; back to 0.3 s on 2026-11-25).
HOLD_CHECK_S = 0.3
HOLD_CHECK_PERIOD_S = 0.1
#: There is deliberately NO trend/slip rule on top of CLOSED_MM.  A rate or
#: drop-from-first rule was tried (2026-11-24, 2.0 mm; 2026-11-25, 1.0 mm in a
#: 0.5 s window) and both declared a HELD object empty: the separator they used
#: ("it fell more than N mm") is the same reading a compressible object gives
#: as it settles into the pads, and a woven ball that was firmly in the jaws
#: was opened and dropped "already caught but told not caught" (operator,
#: 2026-11-25).  The empty test is the closed stop and nothing else; a loss
#: that never lets the pads shut is not visible to this gripper at all (no
#: force sensing), and is accepted as such.
#: How long the jaws stay closed on the object once the force is reached.  It
#: was 2.0 s until 2026-11-23 (operator's call to cut the cycle): the force
#: controller has settled long before that, and the 0.5 s hold check after the
#: lift is what actually decides whether the object is still there.
GRASP_HOLD_S = 0.5
#: How long the arm stands still AT THE DROP POINT with the object still in the
#: jaws, before carrying it back to the pre-grasp and releasing it (operator's
#: call, 2026-11-24).  The drop point is no longer a release point.
PLACE_HOLD_S = 0.5
#: Dwell after the release before the arm starts home.  Long enough for the
#: object to fall clear of the jaws, short enough not to be a stop of its own.
RELEASE_SETTLE_S = 0.2


def jaw_sample(grip, refresh=True):
    """(opening_mm, fresh, age_s) -- a read that says how current it is.

    ``refresh_status()`` first: the motor only answers frames it receives, and
    after ``grasp()``'s force hold there are none, so a bare ``get_state()``
    hands back the reading from the end of the close -- for ever (litegrip
    ``get_state``: "the readings stay cached however long the caller waits").
    0xCC is a request, not a command: it does not change the output.

    ``fresh`` is False when no frame arrived inside the call, and ``age_s`` is
    the age of the frame the numbers came from.  Anything that treats the
    opening as EVIDENCE of a held object has to look at them: on 2026-11-28 the
    carry watch reported 52.6 mm for the whole trip while the SDK's own next
    read, at the release, showed the jaws at -1.0 mm (shut) -- the object had
    dropped on the way and every "held" sample was stale.

    ``refresh=False`` is for sampling DURING grasp(): the close is already
    streaming control frames at 200 Hz, so every read is answered on its own
    and the extra request would only add traffic to a moving loop.
    """
    if refresh:
        grip.refresh_status()
    st = grip.get_state()
    return (float(st.position_mm), bool(getattr(st, "fresh", False)),
            getattr(st, "data_age_s", None))


def jaw_opening_mm(grip, refresh=True):
    """The jaw opening right now, in mm (0 = shut on the calibrated stop).

    No freshness check -- use :func:`jaw_sample` where the number is evidence.
    """
    return jaw_sample(grip, refresh)[0]


def hold_tau_nm(grip, force_n):
    """Feed-forward torque that keeps a grasp of *force_n* N latched.

    Measured on this unit: 0.886 Nm <-> 8.86 N, i.e. 10 N per Nm.  The sign is
    the clamping direction (``close_sign``), the same one ``grasp()`` uses.
    """
    return float(getattr(grip.config, "close_sign", 1)) * float(force_n) * 0.1


class JawWatch:
    """Sample the jaw opening WHILE the arm carries the object.

    The check after the lift is one moment in time.  Everything after it -- the
    100 mm lift clear, the joint-space swing, the lowering -- shakes the object
    just as hard, and a shallow grip (measured once: 0.3 mm of engagement on an
    object's top edge) comes free there.  A lost object lets the pads run to
    their closed limit, so the opening tells the story -- if the reading is
    CURRENT.

    TWO WAYS TO READ, and the difference was measured on 2026-11-28:

    * ``stream_tau_nm`` given -- THE HOST COMPUTER'S WAY.  Every tick
      (~200 Hz) send one MIT frame (``kp=kd=0``, the hold torque), then
      ``poll`` and ``get_state(wait=False)``.  The motor answers a control
      frame with a status frame, so the state is the state of this tick.  On
      the bench this is the ONLY way that saw the jaws close when an object was
      pulled out; the same test read a frozen 27.5 mm on the 0xCC path.
    * no stream -- one 0xCC request per sample (``refresh_status``).  Kept for
      the close, where :meth:`grasp` already streams control frames and a
      second writer would fight it.

    STALE SAMPLES ARE NOT EVIDENCE.  ``fresh`` only means "a frame arrived
    during this call"; a frame can also be current with ``fresh=False`` (the
    caller polled it out first), so the age decides: a sample older than
    ``stale_after_s`` is counted and called out, never used to claim the object
    is held.  A failed read is reported; after ``MAX_ERRORS`` in a row the
    watch says the state is UNKNOWN instead of ending silently.  :meth:`stop`
    records one final sample.
    """

    #: Consecutive failed reads before the watch gives up (and says so).
    MAX_ERRORS = 5

    def __init__(self, grip, period_s=0.1, refresh=True, stale_after_s=0.5,
                 stream_tau_nm=None, stream_hz=200.0):
        self._grip = grip
        self._period = float(period_s)
        self._refresh = bool(refresh)
        self._stale_after = float(stale_after_s)
        self._stream_tau = (None if stream_tau_nm is None
                            else float(stream_tau_nm))
        self._stream_hz = float(stream_hz)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._t0 = time.monotonic()
        self.low_mm = float("inf")
        self.lost_at_s = None
        self.samples: list[float] = []      # every reading, in mm
        self.stale_total = 0                # samples that were not current
        self.errors = 0                     # consecutive failed reads
        self.stopped_early = False          # gave up: state unknown
        self.final_mm = None                # the read taken by stop()
        self.final_fresh = None
        self.final_age = None

    def _record(self, mm, fresh, age):
        self.samples.append(mm)
        if mm < self.low_mm:
            self.low_mm = mm
        if mm <= CLOSED_MM and self.lost_at_s is None:
            self.lost_at_s = time.monotonic() - self._t0
        # The age is the evidence, not the ``fresh`` flag: with the stream the
        # caller has usually polled the frame out already, so fresh=False and
        # age=0 is the normal, current case.
        stale = (age > self._stale_after) if age is not None else (not fresh)
        if stale:
            self.stale_total += 1
            # First few, then sparse: a dead reply path would otherwise print
            # ten lines a second.
            if self.stale_total in (1, 10, 50) or self.stale_total % 100 == 0:
                print(f"      [JawWatch] sample {mm:.1f} mm is NOT current "
                      f"(fresh={fresh}, age="
                      f"{'never' if age is None else f'{age*1000:.0f} ms'}) "
                      "-- not evidence the object is held")
        return mm

    def _fail(self, exc):
        self.errors += 1
        if self.errors <= 3:
            print(f"      [JawWatch] read failed "
                  f"({type(exc).__name__}: {exc})")
        if self.errors >= self.MAX_ERRORS:
            self.stopped_early = True
            print("      [JawWatch] gave up after "
                  f"{self.MAX_ERRORS} failed reads -- whether the object is "
                  "still held is UNKNOWN")
            return False
        return True

    def _run(self):
        if self._stream_tau is None:
            self._run_poll()
        else:
            self._run_stream()

    def _run_poll(self):
        while not self._stop.is_set():
            try:
                mm, fresh, age = jaw_sample(self._grip, refresh=self._refresh)
            except Exception as exc:        # noqa: BLE001 - reported, then counted
                if not self._fail(exc):
                    break
            else:
                self.errors = 0
                self._record(mm, fresh, age)
            self._stop.wait(self._period)

    def _run_stream(self):
        """One MIT frame per tick -- the host computer's zero-gravity loop."""
        interval = 1.0 / max(1.0, self._stream_hz)
        next_t = time.monotonic()
        last_sample = next_t - self._period
        while not self._stop.is_set():
            try:
                st = self._grip.get_state(wait=False)
                self._grip.send_mit_frame(q=float(st.position_rad), kp=0.0,
                                          kd=0.0, dq=0.0, tau=self._stream_tau)
                self._grip.poll(timeout_s=0.0)
            except Exception as exc:        # noqa: BLE001
                if not self._fail(exc):
                    break
            else:
                self.errors = 0
                now = time.monotonic()
                if now - last_sample >= self._period:
                    last_sample = now
                    st = self._grip.get_state(wait=False)
                    self._record(float(st.position_mm),
                                 bool(getattr(st, "fresh", False)),
                                 getattr(st, "data_age_s", None))
            next_t += interval
            left = next_t - time.monotonic()
            if left > 0:
                time.sleep(left)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread.ident is not None:      # started: join it
            self._thread.join(timeout=1.0)
        # One final sample AFTER the thread is down: a loss in the last
        # fraction of a second used to fall between the last sample and here.
        try:
            if self._stream_tau is not None:
                # The stream just ended; the cached state is the last frame it
                # brought in.  0xCC here would be exactly the unreliable path.
                st = self._grip.get_state(wait=False)
                mm = float(st.position_mm)
                fresh = bool(getattr(st, "fresh", False))
                age = getattr(st, "data_age_s", None)
            else:
                # 0xCC for the final read: by now a closing stream has stopped,
                # so a cached number is what must not be trusted.
                mm, fresh, age = jaw_sample(self._grip, refresh=True)
            self.final_mm, self.final_fresh, self.final_age = mm, fresh, age
            self._record(mm, fresh, age)
        except Exception as exc:            # noqa: BLE001 - best effort
            print(f"      [JawWatch] final read failed "
                  f"({type(exc).__name__}: {exc})")
        return self.low_mm, self.lost_at_s
#: Depth of one finger along the closing axis, at the tip.
#:
#: Measured from litegrip-description/meshes/gripper_slider_link1.STL: the
#: bottom 4 mm of the finger spans x -1.0..22.0 mm, and the finger's footprint
#: there (the part that would meet an object lying on the table) is 23 x 35 mm
#: with a minimal enclosing circle of radius 19.0 mm.
FINGER_THICKNESS = 0.023
#: Where the pad's bottom face reaches, measured from
#: litegrip-description/meshes/gripper_slider_link1.STL.  The lowest 1 mm of
#: the finger spans x -1.0..22.0 mm and y -25.8..+8.6 mm in the finger frame,
#: i.e. 23 x 34.4 mm, and it sits OUTWARD of the gripping face (x = 0 is the
#: face the object touches).  Only the four extreme corners matter for the
#: table: the one farthest along the closing axis is (opening/2 + 22) mm from
#: the closing line, and the one farthest to the side is 17.2 mm off it.
PAD_BEYOND_FACE = 0.022
PAD_HALF_ACROSS = 0.0172
#: (No angle gate any more -- see select_grasp(): the model's closing axis gets
#: the first attempt, and an empty grasp switches the retry to the object's
#: measured short side.  Operator's call, 2026-11-18.)
#: No part of the gripper comes closer than this to the paper, in metres.
#:
#: It is a FLOOR under the grasp height, not the height itself: the model's own
#: z is used, clamped only from below by this and by the flange floor.  Since
#: 2026-11-18 it is measured at the LOWEST PAD CORNER (see pad_corners), not at
#: the fingertip -- a tilted pad's corner sits up to 6.4 mm below the tip, so
#: the old fingertip rule kept 2 mm on paper while the corner went 4 mm under.
#:
#: 4 mm (operator's call, 2026-11-24): half-way between the fold-safe 6-8 mm
#: and the grip-depth 2 mm.  The pad bottom ends ~6 mm above the paper, so a
#: 10 mm object keeps ~4 mm of engagement while a pad corner still clears the
#: paper-plane error (~2.3 mm).  --finger-margin overrides it per run.
#:
#: The cost is grip depth, and it is real: every millimetre of gap is a
#: millimetre the tips cannot go into the object.  Earlier the number was
#: pushed the other way for exactly that reason -- at 7 mm (measured at the
#: TIP, i.e. ~13 mm at the corner of a tilted pad) a 10 mm roll of tape left
#: only 2-3 mm of overlap and the jaws closed on air.  A tilted grasp on a
#: short object can therefore become impossible, which is why the tip's depth
#: against the object's own surface is printed next to it.
FINGER_MARGIN = 0.004
#: How far BELOW the model's grasp point every grasp is placed, metres.
#:
#: OPERATOR'S RULE (2026-11-25): the model's z is taken as it comes, minus this.
#: Measured the same day, two cycles asked for 39.3 and 28.6 mm above the table
#: and the pads closed 23.5 / 14.3 mm above the paper, which reads as "夹取的都
#: 有点高了" -- a shallow bite on a tall object and nothing at all on a short one.
#: Subtracting a constant is the blunt version, and the floor makes it safe:
#: FINGER_MARGIN (through pad_floor_z) is still a hard LOWER bound, so a low
#: object cannot be grasped under the paper -- the clamp simply lifts the point
#: back to 4 mm of corner clearance ("反正对于低物体来说还有高度保底").
GRASP_Z_DROP = 0.005
#: cos of the largest tilt from vertical this arm will execute.  1.0 = straight
#: down, no tilt at all.
#:
#: A tilted grasp puts its fingertips 15.8*sin(tilt) mm to the side of the
#: grasp point, so "where exactly the pads come down" stops being predictable
#: -- at 16 deg it is a 4.4 mm offset.  Straight down makes the
#: fingertips exactly 15.8 mm below the grasp point and the flange exactly
#: 160.8 mm above it, and every reachability number becomes exact.
#:
#: Relaxed from 1.0 to 0.94 (20 deg) on the operator's call after a measured
#: failure: every candidate near (-0.045,+0.411) died with
#: "margin -0.00 rad (joint 6 at +1.5535, limit -1.5535..+1.5535) at the
#: pre-grasp" -- the wrist axis parked on its +89 deg stop.  Flipping the yaw
#: only moves q6 to the other stop, so the whole vertical family is shut there;
#: a little tilt changes the wrist configuration instead.
#:
#: 20 deg is the ceiling, and it is set by the 0.26 m flange floor, not taste:
#: the flange sits 160.8*cos(tilt) mm above the tool point, so at 20 deg it is
#: 10 mm lower (tool at 0.12 -> flange 0.27, still clear) and at 30 deg it is
#: 22 mm lower (0.258, below the floor).
MIN_APPROACH_DOWN = 0.94
# A grasp point this close to the table plane is a crease in the
# paper, not an object.
# Only a sanity floor: the white-background and dark-mat filters do the real
# work.  At 8 mm the cube's own candidates (7-13 mm above the table) were
# being rejected whenever the depth frame was a little noisy.
OBJECT_MIN_HEIGHT = 0.003
# The paper and the table are bright and desaturated; an object must
# not look like that.
WHITE_MAX_S = 120
WHITE_MIN_V = 140
#: Saturation above which a bright pixel is an OBJECT rather than paper.
#:
#: Used to be 120, which quietly threw away pale objects.  Measured on a live
#: frame (everything at table depth with V > 140, boxes around the objects
#: excluded): paper reads S < 20 (median 9), and the whole rest of the frame
#: holds only 222 px with S in 40..120 -- 667 px are above 120.  So the band
#: from 40 to 120 is almost empty, while a pale pink block sits at S 96..146;
#: at 120 its colour mask kept 139 px of a ~25 mm block, its "short side"
#: measured 4.4 mm and the grasp was planned as a pinch on that sliver.  At 50
#: the block is masked whole and no measurable speck appears.
OBJECT_MIN_S = 50
#: How far above the SHEET's own saturation a pixel has to be to count as
#: coloured (2026-11-26).
#:
#: OBJECT_MIN_S was measured on the OLD rig, where the paper read S < 20
#: (median 9).  On the rebuilt rig the same sheet reads S 39 (p90 50, p99 84):
#: the camera's white balance follows the room, and a tenth of the paper was
#: entering the colour mask as "object".  Measured on 2026-11-26: those paper
#: pixels merged with the box's shadow into one 27138 px blob with V 182; that
#: blob outranked the real 9 k px box for the single AnyGrasp window (the box
#: was 75 px away, inside the de-dup radius, so it never got a window of its
#: own); the model answered 7 grasps, none on the object, and the cycle fell
#: back to a guess on bare paper.  So the floor is the sheet's own percentile:
#: whatever the light does, the paper stays out and a coloured object stays in.
S_PAPER_MARGIN = 8


def object_colour_mask(hsv, depth_mm):
    """Dark or coloured pixels, judged against the sheet's own saturation.

    One function for both users of the rule -- ``object_centroids`` (which
    picks blobs) and ``_look_from_frame`` (which builds the mask the bare-table
    gate tests).  Two copies of this condition drifted apart once already.
    """
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    bright = V > 150                       # the sheet is the brightest thing
    s_paper = (float(np.percentile(S[bright], 99)) if bright.sum() > 1000
               else float(OBJECT_MIN_S))
    s_min = max(float(OBJECT_MIN_S), s_paper + S_PAPER_MARGIN)
    return (((S > s_min) | (V < 100)) &
            (depth_mm > 450) & (depth_mm < 800))
#: The grasp area: the four black-tape RIGHT-ANGLE marks on the sheet
#: (operator, 2026-11-26: "四个黑色胶带贴的直角，让他们作为抓取的边界").
#:
#: The operator taped an L at each corner of the white sheet and those marks --
#: not the paper's edge -- are the boundary.  Each corner below is the INNER
#: VERTEX of one L, i.e. the point where its two strips meet, which is also
#: the point of the mark nearest the sheet's centre.  Measured from one frame
#: through the current calibration: the pixel vertex is intersected with the
#: sheet's plane (z = -0.0165) instead of trusting the depth there, because the
#: tape is black and its depth is not reliable.
#:
#:     450 x 294 mm; y +0.153 .. +0.447
#:
#: Placed by hand, so the quad is not a perfect rectangle: the near edge is
#: 450 mm and the far edge 412 mm.  That is the operator's marking and it is
#: kept as measured.
#:
#: THE FAR EDGE IS STILL PAST THE MOUNT GUARD.  At the wrist height of a lift
#: (z ~ 0.35) the face is at y ~ 0.40, so the two far vertices sit at -20 and
#: -3 mm clearance against the 30 mm margin: a grasp right on that edge can be
#: taken but its retreat may be refused.  retreat_home() below handles that by
#: lowering the tool first; if it ever becomes common, trim those two vertices.
#:
#: One quad, not two: the old left/right boxes were drawn on the old paper and
#: there is nothing to split now.  Everything downstream (in_grasp_frame, the
#: ROI windows, choose_drop_xy) already accepts any number of quads.
#:
#: Re-measure if the marks are moved (tools: /tmp is not permanent -- the
#: measurement is four vertices from one frame, see this comment).

GRASP_FRAMES = (
    (
        (+0.245, +0.153),
        (-0.204, +0.167),
        (-0.180, +0.430),
        (+0.224, +0.424),
    ),
)

#: Per-quad correction applied to a GRASP POINT after cam_to_base, metres.
#: Index matches GRASP_FRAMES (0 = red/left, 1 = blue/right).
#:
#: BOTH ZERO since 2026-11-25.  The blue box carried (+5.7, -8.6) mm, measured
#: with touch_check.py on 2026-11-24 (five spots: camera read the block at
#: (-5.7, +8.6) mm from where the arm was).  The camera has since been moved,
#: and the six-corner arm measurement of 2026-11-25 found a different error
#: entirely -- a 3.76 % xy SCALE with a +0.19 deg rotation, which is corrected
#: once for the whole view in extrinsics.CAM_XY_MATRIX.  Keeping a per-quad
#: translation on top of that would double-count: the 2026-11-25 fit predicts
#: (-13.0, +1.8) mm at the blue box, i.e. the old (+5.7, -8.6) is no longer
#: what the camera does.
#:
#: The hook is kept (rather than deleted) because it is the right place for a
#: residual a future touch_check.py run may find in ONE box after the global
#: correction is in place.  Since 2026-11-26 there is a single quad, so the
#: loop below reads exactly this one entry.
QUAD_XY_CORRECTION = (
    (0.0000, 0.0000),    # the single 2026-11-26 quad
)

# AnyGrasp input windows: 300 px square, 4x upscale, three across
# the workspace.  Full-frame input misses small objects entirely.
ROI_SIZE = 300
ROI_SCALE = 4.0

# Loop mode: a blob smaller than this is a shadow or a crease, not an object.
# A 20 mm cube at ~600 mm is 600-900 px, so 300 keeps the smallest target and
# drops the speckle; too high and the loop exits with an object still there.
LOOP_MIN_AREA = 300

LIMITS = [(-2.8095, 2.8095), (-1.7275, 1.7275), (-2.8095, 2.8095),
          (-3.0715, 0.0175), (-2.8095, 2.8095), (-1.5535, 1.5535),
          (-1.5535, 1.5535)]


# --------------------------------------------------------------------------
# Vision
# --------------------------------------------------------------------------
def camera_open():
    """Open the stream once and settle it; the pieces stay in ``_CAM``.

    The D435i needs a moment after start(): its first frames carry a different
    exposure and its depth can read ~20 mm off, which is enough to move the
    table reference out of tolerance.  That settle is paid HERE, and with
    CAMERA_KEEP_OPEN it is paid once per run instead of once per cycle.
    """
    import pyrealsense2 as rs
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, CAPTURE_W, CAPTURE_H, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, CAPTURE_W, CAPTURE_H, rs.format.z16, 30)
    prof = pipe.start(cfg)
    s = prof.get_device().first_depth_sensor()
    scale = s.get_depth_scale()
    if s.supports(rs.option.emitter_enabled):
        s.set_option(rs.option.emitter_enabled, 1.0)
    intr = (prof.get_stream(rs.stream.color)
            .as_video_stream_profile().get_intrinsics())
    K = np.array([[intr.fx, 0.0, intr.ppx],
                  [0.0, intr.fy, intr.ppy],
                  [0.0, 0.0, 1.0]])
    for _ in range(CAPTURE_WARMUP_FRAMES):
        pipe.wait_for_frames()
    if CAPTURE_SETTLE_S > 0:
        time.sleep(CAPTURE_SETTLE_S)
    _CAM.update(pipe=pipe, align=rs.align(rs.stream.color), scale=scale, K=K)


def camera_close():
    """Stop the stream if it is open.  Safe to call twice."""
    pipe = _CAM.get("pipe")
    _CAM.update(pipe=None, align=None, scale=None, K=None)
    if pipe is not None:
        try:
            pipe.stop()
        except Exception:           # noqa: BLE001 - teardown must not raise
            pass


def _grab():
    """Median of CAPTURE_FRAMES aligned frames, depth already in the arm frame."""
    rgbs, depths = [], []
    for _ in range(CAPTURE_FRAMES):
        fs = _CAM["align"].process(_CAM["pipe"].wait_for_frames())
        rgbs.append(np.asanyarray(fs.get_color_frame().get_data()).copy())
        depths.append(np.asanyarray(fs.get_depth_frame().get_data())
                      .astype(np.float32))
    bgr = rgbs[len(rgbs) // 2]
    depth = np.median(np.stack(depths), axis=0) * _CAM["scale"] * 1000.0
    # Put the depth into the ARM's frame (see DEPTH_OFFSET_MM): it reads the
    # sheet nearer than it is, which would lift every depth-derived height --
    # the model's grasp z included.
    return bgr, np.clip(depth + DEPTH_OFFSET_MM, 0, 65535).astype(np.uint16)


def capture():
    """One frame pair for the pipeline, reopening the stream if it has died."""
    last = None
    for attempt in range(1, CAPTURE_REOPEN_TRIES + 1):
        try:
            if _CAM["pipe"] is None:
                camera_open()
            if CAMERA_KEEP_OPEN:
                # The arm has just left the view; drop the frames it is still
                # in, plus the exposure recovery, before taking the median.
                _t = time.monotonic()
                for _ in range(CAPTURE_DISCARD_FRAMES):
                    _CAM["pipe"].wait_for_frames()
                _mark(f"  丢 {CAPTURE_DISCARD_FRAMES} 帧", time.monotonic() - _t)
            _t = time.monotonic()
            bgr, depth = _grab()
            _mark(f"  取 {CAPTURE_FRAMES} 帧中值", time.monotonic() - _t)
            K = _CAM["K"]
            if not CAMERA_KEEP_OPEN:
                camera_close()
            return bgr, depth, K
        except Exception as exc:    # noqa: BLE001 - a dead stream is a reopen
            last = exc
            camera_close()
            if attempt == CAPTURE_REOPEN_TRIES or not CAMERA_KEEP_OPEN:
                break
            busy = "busy" in str(exc).lower() or "errno=16" in str(exc)
            wait = CAPTURE_REOPEN_WAIT_S * (2.0 if busy else 1.0)
            print(f"      camera read failed ({type(exc).__name__}: {exc}) -- "
                  f"reopening the stream in {wait:.1f} s "
                  f"(attempt {attempt}/{CAPTURE_REOPEN_TRIES})")
            time.sleep(wait)
    raise RuntimeError(f"camera could not deliver a frame: {last}")


def white_pixels(bgr, depth_mm, K):
    """White-paper pixels: mask, indices and their base-frame points."""
    import cv2 as _cv2
    hsv = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 1] < WHITE_MAX_S) & (hsv[:, :, 2] > WHITE_MIN_V) &
             (depth_mm > 450) & (depth_mm < 800))
    ys, xs = np.nonzero(white)
    if ys.size == 0:
        return white, ys, xs, np.zeros((0, 3))
    z = depth_mm[ys, xs].astype(float) / 1000.0
    cam = np.stack([(xs - K[0, 2]) * z / K[0, 0],
                    (ys - K[1, 2]) * z / K[1, 1], z], axis=1)
    return white, ys, xs, cam_to_base_many(cam)


def find_white_region(bgr, depth_mm, K, min_area=15000):
    """The paper as an image region, objects and shadows included.

    This is the workspace: anything whose pixel falls inside it, and outside
    the mat, is fair game.  The region is the **convex hull** of each white
    component, not a contour fill:

    * an object on the paper is a *hole* in the white mask, and so is the
      shadow it casts.  A contour fill only covers holes that are fully
      enclosed -- one shadow corridor reaching the sheet edge and the object
      ends up outside the region, which is exactly how the loop declared
      "white area is clear" with a red cube still sitting there;
    * the paper is a convex sheet in this workspace, so its hull is the sheet:
      creases, shadows, wrinkles and objects all cost nothing.

    Returns a bool mask, or None when there is no usable paper.
    """
    import cv2 as _cv2
    _, ys, xs, base = white_pixels(bgr, depth_mm, K)
    if ys.size < 500:
        return None
    x0, x1, y0, y1 = XY_LIMITS
    keep = ((base[:, 0] > x0) & (base[:, 0] < x1) &
            (base[:, 1] > y0) & (base[:, 1] < y1))
    m = np.zeros(depth_mm.shape, np.uint8)
    m[ys[keep], xs[keep]] = 255
    # Close first: the sheet has a crease that splits it into two blobs.
    m = _cv2.morphologyEx(m, _cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = _cv2.morphologyEx(m, _cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = _cv2.connectedComponentsWithStats(m)
    area = np.zeros(depth_mm.shape, np.uint8)
    kept = 0
    for i in range(1, n):
        if st[i, _cv2.CC_STAT_AREA] < min_area:
            continue
        kept += 1
        pts = np.argwhere(lab == i)[:, ::-1].astype(np.int32)   # (x, y)
        _cv2.fillPoly(area, [_cv2.convexHull(pts)], 255)
    return area.astype(bool) if kept else None


def paper_height(bgr, depth_mm, K):
    """What the paper reads in this frame -- printed, never used to filter.

    The table does not move, so the stored TABLE_Z is the reference.  This
    measurement is a health check: if it lands far from TABLE_Z, the camera
    moved or the depth calibration drifted, and that is worth knowing before
    blaming the grasp logic.
    """
    _, _, _, base = white_pixels(bgr, depth_mm, K)
    if base.shape[0] < 500:
        return None
    x0, x1, y0, y1 = XY_LIMITS
    on_table = ((base[:, 0] > x0) & (base[:, 0] < x1) &
                (base[:, 1] > y0) & (base[:, 1] < y1))
    zs = base[on_table, 2] if on_table.sum() >= 2000 else base[:, 2]
    if zs.size < 200:
        return None
    lo, hi = np.percentile(zs, [5, 95])
    return float(np.median(zs)), float(lo), float(hi), int(zs.size)


#: A pixel this far above the fitted paper is material; anything lower is the
#: sheet itself, or the shadow an object casts on it.  A shadow matters: it is
#: dark, so `V < 100` puts it in the same colour component as a black object,
#: and the component's centroid then lands between the two.  Measured on a small
#: black box: the object is ~15 x 20 mm but its component was 1111 px over a
#: 22 x 27 mm box, all of it "dark" -- and the pads were sent to that inflated
#: centroid, beside the object, and closed on air three cycles in a row.
SHADOW_MAX_HEIGHT = 0.003

#: A colour blob whose pixels never rise this high is not an object: it is a
#: crease in the sheet, a shadow line, or the black TAPE holding the sheet
#: down.  Measured 2026-11-26 on the bare sheet, every one of those had a
#: 90th-percentile height of 0.2-4.7 mm and nothing above 9.5 mm, while the
#: things the pipeline grasps stand 15-45 mm up.  This is a COLOUR-path test
#: only -- the height path has its own MIN_OBJ_HEIGHT, and a flat white thing
#: was never visible to the colour mask anyway.
#:
#: Why it has to exist: tape is dark, so `V < 100` puts it in the colour mask
#: like a black cube, and a tape piece lying wholly on the sheet becomes its
#: own component -- 1000-2000 px, above LOOP_MIN_AREA, inside the grasp frame.
#: Without this rule it gets an AnyGrasp window and the pads close on 0.2 mm of
#: PVC.  The corner pieces merge with the table's own component and are caught
#: by MAX_ROI_BLOB_AREA, but the ones along the edges are not.
FLAT_BLOB_MAX_H = 0.008


def object_centroids(bgr, depth_mm, K, height=None):
    """Centroids of everything that is not paper or background.

    ``height`` (height over the fitted paper, metres) is optional: when it is
    given, the geometry -- centroid, footprint, short side -- is taken from the
    pixels that are actually raised, so a contact shadow cannot drag the centre
    off the object.  If too few pixels clear the threshold (a dark object whose
    depth is poor), the whole component is used as before.
    """
    import cv2 as _cv2
    hsv = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2HSV)
    # coloured or dark, and at table distance -- the "coloured" floor comes
    # from the sheet's own saturation, see object_colour_mask()
    obj = object_colour_mask(hsv, depth_mm)
    obj = obj.astype(np.uint8)
    obj = _cv2.morphologyEx(obj, _cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = _cv2.connectedComponentsWithStats(obj)
    out = []
    for i in range(1, n):
        a = st[i, _cv2.CC_STAT_AREA]
        if a < 120:
            continue
        ys, xs = np.nonzero(lab == i)
        z = depth_mm[ys, xs].astype(float) / 1000.0
        keep = z > 0
        if keep.sum() < 50:
            continue
        pts = np.stack([(xs[keep] - K[0, 2]) * z[keep] / K[0, 0],
                        (ys[keep] - K[1, 2]) * z[keep] / K[1, 1], z[keep]], axis=1)
        base = cam_to_base_many(pts)
        # Drop the sheet and the shadow it carries -- see SHADOW_MAX_HEIGHT.
        if height is not None:
            hh = height[ys[keep], xs[keep]]
            # ... and drop components that are FLAT in the first place: tape,
            # a crease, a shadow line.  The 90th percentile, not the maximum:
            # one depth speck on the component's rim must not pass it.
            good = np.isfinite(hh)
            if good.sum() >= 50 and (
                    float(np.percentile(hh[good], 90)) < FLAT_BLOB_MAX_H):
                continue
            raised = np.isfinite(hh) & (hh > SHADOW_MAX_HEIGHT)
            if raised.sum() >= max(50, int(0.4 * hh.size)):
                base = base[raised]
                z = z[keep][raised]
                ys, xs = ys[keep][raised], xs[keep][raised]
                keep = np.ones(z.shape, bool)
        centre = base.mean(axis=0)
        # A blob is now only a PLACE and a SIZE: centre and pixel area.  Its
        # orientation and short side used to be measured here (min-area
        # rectangle on the footprint, then the longest silhouette edge) and
        # fed into the grasp plan -- centroid override, closing-axis
        # re-derivation, narrow descents.  All of that is gone (operator's
        # call, 2026-11-19: "只用 anygrasp 给的候选"), so nothing measures the
        # object's axes any more.
        # The pixel FOOTPRINT as well: "is this candidate on the object" is
        # decided against it (see _on_the_blob).  A centre-radius rule alone
        # cannot tell a long object's end from the next object along.
        out.append({"center": centre, "area": int(a),
                    "bbox": (float(xs.min()), float(ys.min()),
                             float(np.ptp(xs) + 1), float(np.ptp(ys) + 1))})
    return out


def _object_outline(scene, objects, min_points=8):
    """Object outline points in the BASE frame (N x 2, metres).

    Used by choose_drop_xy to keep the release spot a real distance away from
    the objects themselves rather than from their centroids.  Only points that
    land inside a marked quad are kept: the tape drawn around the frame's
    border is a dark blob too, and letting it in would push every spot away
    from edges that hold nothing.

    Contour pixels are back-projected through the SAME cam_to_base_many() the
    rest of the file uses, so the distances come out in metres with no
    pixel->mm factor anywhere.
    """
    import cv2 as _cv2
    if objects is None:
        return None
    # CHAIN_APPROX_NONE, not SIMPLE (fixed 2026-11-27): SIMPLE drops every
    # point on a straight run, so a thin object's whole outline collapses to
    # its four corners -- a 30 x 6 px "pen" comes back as 4 points.  The
    # distance below is measured to POINTS, so a release spot 3 mm from the
    # middle of the pen's long side read as ~100 mm from the nearest corner
    # and passed the 30 mm rule.  With every boundary pixel the point distance
    # is the distance to the outline, good to one pixel (0.75 mm).
    cnts, _ = _cv2.findContours(objects.astype(np.uint8), _cv2.RETR_EXTERNAL,
                                _cv2.CHAIN_APPROX_NONE)
    pts = [c.reshape(-1, 2).astype(float) for c in cnts if len(c) >= min_points]
    if not pts:
        return None
    px = np.vstack(pts)
    if len(px) > 20000:                       # the table's own outline
        px = px[::int(np.ceil(len(px) / 20000.0))]
    h, w = objects.shape
    u = np.clip(px[:, 0].astype(int), 0, w - 1)
    v = np.clip(px[:, 1].astype(int), 0, h - 1)
    K = scene["K"]
    z = scene["depth_mm"][v, u].astype(float) / 1000.0
    ok = z > 0
    if not ok.any():
        return None
    pc = np.stack([(px[ok, 0] - K[0, 2]) * z[ok] / K[0, 0],
                   (px[ok, 1] - K[1, 2]) * z[ok] / K[1, 1],
                   z[ok]], axis=1)
    base = cam_to_base_many(pc)[:, :2]
    keep = np.array([in_grasp_frame(scene, b, None) for b in base])
    return base[keep] if keep.any() else None


def in_grasp_frame(scene, xy, which=None):
    """True when *xy* (base metres) is inside one of the marked quads.

    ``which`` picks ONE quad by index (0 = red/left, 1 = blue/right); None
    accepts either.  No quads in this frame of the video -> True, so a
    detector miss cannot stop the pipeline by itself.
    """
    frame = scene.get("frame")
    if frame is None:
        return True
    quads = list(frame.get("quads") or ())
    if which is not None:
        if not 0 <= int(which) < len(quads):
            return False
        quads = [quads[int(which)]]
    for quad in quads:
        q = np.asarray(quad, float)
        sign = 0
        inside = True
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            c = (b[0] - a[0]) * (xy[1] - a[1]) - (b[1] - a[1]) * (xy[0] - a[0])
            if c == 0:
                continue
            s = 1 if c > 0 else -1
            if sign == 0:
                sign = s
            elif s != sign:
                inside = False
                break
        if inside:
            return True
    return False


# --------------------------------------------------------------------------
# Depth segmentation: what is standing on the table, whatever its colour
# --------------------------------------------------------------------------
#: What counts as "standing on the table": this far above the fitted paper
#: plane.  Measured on the real rig the plane residual is ~3 mm, the paper has
#: a raised fold peaking at 13 mm, and a white case reads 19-21 mm -- 15 mm
#: separates them.  The height map is only trustworthy on *bright* surfaces:
#: the black tape roll reads +1 mm and the red cube +9 mm although they stand
#: 50 mm and 20 mm proud, because dark surfaces return a long depth.  So dark
#: and coloured objects are left to the colour path; height exists to add the
#: white ones.
MIN_OBJ_HEIGHT = 0.015
#: Low threshold for growing an object's footprint; the peak must still clear
#: MIN_OBJ_HEIGHT.  One number cannot do both jobs -- see blobs_from_height().
MIN_OBJ_FIND = 0.008
MAX_OBJ_HEIGHT = 0.15
#: Height blobs smaller than this are paper noise, not objects.
MIN_OBJ_AREA = 300
#: A pixel is "the flat paper" when it is within this of the fitted plane.
TABLE_FLAT_TOL = 0.006


def fit_paper_plane(bgr, depth_mm, K, iters=200, tol=TABLE_FLAT_TOL):
    """RANSAC plane through the paper: ``z = a + b*x + c*y``.

    A single z cannot describe this table -- the sheet is draped over one edge
    and the reconstruction tilts (9 deg on the real rig), so the white pixels
    spread over a few centimetres.  A plane, evaluated where the point is,
    absorbs both.  The near-horizontal constraint keeps walls out of the fit.
    """
    _, _, _, base = white_pixels(bgr, depth_mm, K)
    if base.shape[0] < 500:
        return None
    x0, x1, y0, y1 = XY_LIMITS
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
    base = cam_to_base_many(cam)
    plane_z = plane["a"] + plane["b"] * base[..., 0] + plane["c"] * base[..., 1]
    return np.where(valid, base[..., 2] - plane_z, np.nan)


def table_area(height, tol=TABLE_FLAT_TOL, min_area=20000):
    """The flat part of the paper: the plane's inliers, holes filled.

    "Height above the plane" alone is not enough: the sheet is draped over one
    edge, and there the surface simply *is* 10-30 mm off the fitted plane, so
    every draped pixel would look like an object.  The drape is not an inlier,
    so it falls outside this area; objects are holes in it and get filled back.
    """
    import cv2 as _cv2
    if height is None:
        return None
    flat = np.zeros(height.shape, np.uint8)
    flat[np.abs(np.nan_to_num(height, nan=1.0)) < tol] = 255
    flat = _cv2.morphologyEx(flat, _cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = _cv2.connectedComponentsWithStats(flat)
    best, best_a = -1, 0
    for i in range(1, n):
        a = int(st[i, _cv2.CC_STAT_AREA])
        if a > best_a:
            best, best_a = i, a
    if best < 0 or best_a < min_area:
        return None
    cnts, _ = _cv2.findContours((lab == best).astype(np.uint8),
                                _cv2.RETR_EXTERNAL, _cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros(height.shape, np.uint8)
    _cv2.drawContours(filled, cnts, -1, 255, thickness=_cv2.FILLED)
    return filled.astype(bool)


def blobs_from_height(height, area, depth_mm, K):
    """Objects found by height instead of colour -- white objects included.

    Two thresholds, and the difference matters.  The *mask* uses a low one so a
    real object contributes its whole footprint; thresholding at the high one
    would clip a 20 mm cube down to the few millimetres above it and shrink
    both the centroid and the short side (measured: 1098 px at 10 mm against
    453 px at 15 mm).  The *component* is then kept only if its peak clears the
    high one, which is what removes the raised paper fold (13 mm) without
    losing short objects.

    ``object_centroids`` keys its mask off colour, so the height mask is
    painted black into a throw-away image and reused: the geometry (centroid,
    ``minAreaRect``, short side) is then computed exactly as for any other
    object.
    """
    import cv2 as _cv2
    if height is None:
        return []
    mask = np.zeros(depth_mm.shape, np.uint8)
    keep = (height > MIN_OBJ_FIND) & (height < MAX_OBJ_HEIGHT)
    if area is not None:
        keep &= area                       # only on the flat paper
    mask[keep] = 255
    mask = _cv2.morphologyEx(mask, _cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = _cv2.morphologyEx(mask, _cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    # Keep only components whose peak clears the high threshold.
    n, lab, st, _ = _cv2.connectedComponentsWithStats(mask)
    peaks = np.full(n, -np.inf)
    np.maximum.at(peaks, lab.ravel(),
                  np.nan_to_num(height, nan=-1.0).ravel())
    keep_ids = [i for i in range(1, n)
                if st[i, _cv2.CC_STAT_AREA] >= MIN_OBJ_AREA
                and peaks[i] >= MIN_OBJ_HEIGHT]
    if not keep_ids:
        return []
    mask = np.where(np.isin(lab, keep_ids), 255, 0).astype(np.uint8)
    fake = np.full(depth_mm.shape + (3,), 255, np.uint8)
    fake[mask > 0] = 0
    return [b for b in object_centroids(fake, depth_mm, K,
                                        height=height)
            if b["area"] >= MIN_OBJ_AREA]


def merge_blobs(primary, extra, radius=0.035):
    """Merge the colour and height silhouettes, keeping the BETTER of the two.

    This used to keep the colour blob unconditionally and drop any height blob
    within ``radius``.  Measured 2026-11-26 on a white box: the height pass
    found the whole object (3074 px, centre (+0.040, +0.314)) while the colour
    pass found only its shaded edge (146 px at (+0.041, +0.342)) -- 28 mm away,
    inside the 35 mm radius -- so the good silhouette was thrown away and the
    fragment was kept.  146 px is under LOOP_MIN_AREA (300), the loop then
    reported "pickable objects: 0" and the white object became unpickable even
    though the frame showed it clearly.

    Keeping the larger area is the right tie-break: a white object has no
    colour silhouette worth keeping, and for a coloured one the colour blob is
    normally the larger, so that path does not change.
    """
    out = list(primary)
    for b in extra:
        for k, c in enumerate(out):
            if np.linalg.norm(b["center"][:2] - c["center"][:2]) < radius:
                if b["area"] > c["area"]:
                    out[k] = b
                break
        else:
            out.append(b)
    return out


def _pixel(scene, p_base):
    """Project a base-frame point into the captured image, or None.

    This is the INVERSE of ``cam_to_base`` and must stay that way: extrinsics
    applies CAM_XY_MATRIX / CAM_XY_SHIFT to the base xy (a measured 3.76 %
    scale, 2026-11-25), so the projection has to undo it first.  Without the
    undo every base-to-pixel conversion was off by ~25-30 px -- measured
    what it cost: the AnyGrasp window landed beside its object (0 candidates
    on a marker pen) and ``on_object`` looked at the paper next to the grasp
    point and rejected good candidates as "bare table" (a screwdriver, 12 of
    12).
    """
    K = scene["K"]
    p = np.asarray(p_base, float).copy()
    if CAM_XY_MATRIX is not None:
        p[:2] = np.linalg.inv(CAM_XY_MATRIX) @ (p[:2] - CAM_XY_SHIFT)
    pc = R_BASE_CAM.T @ (p - P_BASE_CAM - OFFSET)
    if pc[2] <= 0.1:
        return None
    u = int(K[0, 0] * pc[0] / pc[2] + K[0, 2])
    v = int(K[1, 1] * pc[1] / pc[2] + K[1, 2])
    return u, v


def is_white_background(scene, p_base):
    """True when the pixel under *p_base* looks like the white paper."""
    import cv2 as _cv2
    uv = _pixel(scene, p_base)
    if uv is None:
        return False
    u, v = uv
    bgr = scene["bgr"]
    if not (3 <= u < bgr.shape[1] - 3 and 3 <= v < bgr.shape[0] - 3):
        return False
    patch = _cv2.cvtColor(bgr[v - 3:v + 4, u - 3:u + 4],
                          _cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hsv = np.median(patch, axis=0)
    return hsv[1] < WHITE_MAX_S and hsv[2] > WHITE_MIN_V


def has_depth_step(scene, p_base, pad=10, min_range=0.006):
    """True when the depth under the point is not locally flat.

    A grasp point on an object sits near its edge, so a small window
    spans object-top and table: a 10-20 mm range.  Paper creases and
    bare table stay within a few millimetres.
    """
    uv = _pixel(scene, p_base)
    if uv is None:
        return False
    u, v = uv
    depth_mm = scene["depth_mm"]
    if not (pad <= u < depth_mm.shape[1] - pad and
            pad <= v < depth_mm.shape[0] - pad):
        return False
    patch = depth_mm[v - pad:v + pad, u - pad:u + pad].astype(float)
    patch = patch[patch > 0] / 1000.0
    if patch.size < 20:
        return False
    return float(np.quantile(patch, 0.95) - np.quantile(patch, 0.05)) >= min_range


def in_region(scene, p_base):
    """True when the point's pixel falls on the paper, off the mat.

    One pixel, not a patch: the region is a filled contour, so an object's own
    pixels are *inside* it by construction.  ``scene["work"]`` already has the
    mat cut out.
    """
    work = scene.get("work")
    if work is None:
        return False
    uv = _pixel(scene, p_base)
    if uv is None:
        return False
    u, v = uv
    if not (0 <= u < work.shape[1] and 0 <= v < work.shape[0]):
        return False
    return bool(work[v, u])


def depth_agrees(scene, pose7_cam, tol_mm=DEPTH_MATCH_MM,
                 patch=DEPTH_MATCH_PATCH):
    """Does the depth image support the model's own z for this pose?

    Projects the pose back to its pixel with the FULL-frame K, reads the
    aligned depth there (median of a small window: a 20 mm object is only
    ~26 px at this camera height) and compares it with the pose's z.  Both are
    z along the optical axis, both already carry the +11 mm capture offset, so
    no extrinsics are involved.

    Returns ``(ok, note)``.  ``note`` names the reason when it fails, for the
    reject-reason histogram in select_grasp().
    """
    x, y, z = (float(v) for v in np.asarray(pose7_cam, float)[:3])
    if z <= 0.05:
        return False, "pose behind the camera"
    K = scene["K"]
    u = int(round(K[0, 0] * x / z + K[0, 2]))
    v = int(round(K[1, 1] * y / z + K[1, 2]))
    d = scene["depth_mm"]
    h, w = d.shape[:2]
    if not (0 <= u < w and 0 <= v < h):
        return False, f"pixel ({u},{v}) off-frame"
    u0, u1 = max(0, u - patch), min(w, u + patch + 1)
    v0, v1 = max(0, v - patch), min(h, v + patch + 1)
    win = d[v0:v1, u0:u1].astype(float)
    win = win[win > 0]                  # 0 = the sensor had no reading there
    if win.size == 0:
        return False, "no depth at the pose"
    meas = float(np.median(win))
    pose_mm = z * 1000.0
    diff = abs(pose_mm - meas)
    if diff > tol_mm:
        return False, (f"pose z {pose_mm:.0f} mm vs depth {meas:.0f} mm "
                       f"({diff:.0f} > {tol_mm:.0f})")
    return True, ""


def on_object(scene, p_base, pad=2):
    """Is there an object under this point, by colour *or* by height?

    This replaces both "does the pixel look like white paper" (which cannot be
    answered for a white object) and "is there a depth step in this window"
    (which fails in the middle of a large flat object).
    """
    mask = scene.get("objects")
    uv = _pixel(scene, p_base)
    if mask is None or uv is None:
        return True                       # no mask to judge by: don't veto
    u, v = uv
    if not (pad <= u < mask.shape[1] - pad and pad <= v < mask.shape[0] - pad):
        return False
    return bool(mask[v - pad:v + pad + 1, u - pad:u + pad + 1].any())


def _on_a_blob(scene, p_base, margin_px=25):
    """True when *p_base* falls inside one of the detected object blobs.

    The flat-paper mask is the fitted plane's inliers with the holes filled, so
    an object's own footprint is a hole in it.  That hole is only filled when
    it closes -- on a noisy or edge-opening footprint it does not, and every
    grasp point standing on the object was rejected as "off the flat paper"
    (measured 2026-11-23: a tall roll lost 14-20 candidates a frame, while the
    same object passed in other frames).  A point standing on an object the
    pipeline has already found is on the paper by construction: the paper
    region test runs BEFORE this one.
    """
    uv = _pixel(scene, p_base)
    if uv is None:
        return False
    u, v = uv
    for b in scene.get("blobs") or ():
        buv = _pixel(scene, np.asarray(b["center"], float))
        if buv is None:
            continue
        r = float(np.sqrt(max(1.0, b.get("area", 0)) / np.pi)) * 1.6 + margin_px
        if (u - buv[0]) ** 2 + (v - buv[1]) ** 2 <= r * r:
            return True
    return False


def on_robot(geom, p):
    flange, tip = geom["flange"], geom["tip"]
    seg = tip - flange
    L2 = float(seg @ seg)
    t = 0.0 if L2 < 1e-9 else float(np.clip((p - flange) @ seg / L2, 0, 1))
    return float(np.linalg.norm(p - (flange + t * seg))) < GRIPPER_R


def _arm_screen_mask(scene, margin_px=25):
    """The paper region grown by *margin_px*, or None when there is no mask."""
    work = scene.get("work") if scene else None
    if work is None:
        return None
    import cv2 as _cv2
    k = np.ones((2 * margin_px + 1, 2 * margin_px + 1), np.uint8)
    return _cv2.dilate(work.astype(np.uint8), k).astype(bool)


def _tool_points(q, open_mm=WORK_STROKE_MM, per_link=8):
    """``arm_fk.link_points`` plus the gripper's WIDTH.

    The URDF stops at the flange (``ee_link``) -- it contains no gripper at all
    -- so ``link_points`` samples only the TOOL AXIS: flange, grasp centre and
    fingertip.  That is enough for the wall guard (which carries a 30 mm
    buffer) but not for asking "is the robot over the sheet": with the jaws
    open the fingers reach ``OPEN_HALF_WIDTH`` either side, which is ~40 px at
    working distance, and a frame taken while a finger still covers the paper
    would have that finger segmented as an OBJECT.

    The box below is deliberately generous (it also covers the pad thickness
    and the pad's overhang past the clamping face): over-estimating the
    gripper only makes the "arm is clear" test stricter, which is the safe
    direction -- the cost is a later start, not a dirtier frame.
    """
    import arm_fk
    q = np.asarray(q, float)
    pts = list(arm_fk.link_points(q, per_link=per_link))
    xyz, R = arm_fk.flange(q)
    tip = xyz + TOOL_LENGTH * R[:, 2]
    half = max(float(open_mm) / 2000.0, FINGER_THICKNESS / 2.0)
    for dy in (-half, -half / 2.0, 0.0, half / 2.0, half):
        for dx in (-PAD_HALF_ACROSS, 0.0, PAD_HALF_ACROSS):
            for dz in (-PAD_BEYOND_FACE, 0.0, PAD_BEYOND_FACE):
                pts.append(tip + R[:, 1] * dy + R[:, 0] * dx + R[:, 2] * dz)
    return np.asarray(pts, float)


def _arm_hit_fraction(scene, mask, q, per_link=8):
    """0..1 -- share of the arm's point cloud whose projection lands on paper.

    ``on_robot()`` only knows the GRIPPER segment, so it cannot answer this:
    at the drop pose the forearm can lie across the sheet while the gripper is
    nowhere near it.  The whole chain -- and the gripper's width, see
    ``_tool_points`` -- is projected here; a point that projects outside the
    image simply does not count as covering the paper.
    """
    pts = _tool_points(q, per_link=per_link)
    h, w = mask.shape
    hits = seen = 0
    for p in pts:
        uv = _pixel(scene, p)
        if uv is None:
            continue
        u, v = uv
        if not (0 <= u < w and 0 <= v < h):
            continue
        seen += 1
        if mask[v, u]:
            hits += 1
    return (hits / seen) if seen else 0.0


def arm_leave_fraction(scene, q0, q1, steps=40, margin_px=25):
    """How far along q(s) = q0 + s*(q1-q0) the arm stops covering the paper.

    Returns the first s with nothing over the sheet, or None when the arm
    covers it all the way (or the frame has no paper mask).  ``movej_sync``
    follows exactly this line, so s can be turned into a time by the move's
    own duration.
    """
    mask = _arm_screen_mask(scene, margin_px)
    if mask is None:
        return None
    q0 = np.asarray(q0, float)
    q1 = np.asarray(q1, float)
    for k in range(steps + 1):
        s = k / steps
        if _arm_hit_fraction(scene, mask, q0 + s * (q1 - q0)) == 0.0:
            return s
    return None


def probe_arm_leave(arm, scene, home_q, need_s=1.6):
    """Report when the arm leaves the paper on the way home (diagnostic only).

    This is the measurement behind "capture and run AnyGrasp while the arm
    returns": it needs ``need_s`` seconds of window AFTER the arm is out of
    the sheet for the frame to be usable.  Nothing here drives the arm.
    """
    if scene is None or home_q is None:
        return
    try:
        q0 = np.asarray(arm.get_state(refresh=True).value.q, float)
        s = arm_leave_fraction(scene, q0, np.asarray(home_q, float))
    except Exception as exc:            # noqa: BLE001 - a probe must not fail the cycle
        print(f"      [探针] 跳过（{type(exc).__name__}: {exc}）")
        return
    if s is None:
        print("      [探针] 整条回程上，机械臂始终压在纸面上 -- 回程无法用来拍照")
        return
    dur = _HOME_DUR.get("s")
    if dur is None:
        print(f"      [探针] 臂出画于 s={s:.2f}（回程时长还没测到，下一轮再报剩余窗口）")
        return
    left = dur * (1.0 - s)
    print(f"      [探针] 臂出画于 s={s:.2f} ≈ {dur*s:.2f} s；回程剩余 "
          f"{left:.2f} s，拍照+推理约需 {need_s:.1f} s → "
          f"{'装得下' if left >= need_s else '装不下'}")


def geom_from_q(q):
    """Flange / tip for the arm-masking functions, from FK only.

    ``gripper_line()`` reads the pose over the serial port and changes the TCP
    offset on the way; both are things not to do while a motion is in flight.
    This is the same two points, computed from the URDF instead.
    """
    import arm_fk
    xyz, R = arm_fk.flange(np.asarray(q, float))
    return {"flange": np.asarray(xyz, float),
            "tip": np.asarray(xyz, float) + TOOL_LENGTH * R[:, 2]}


def _start_drop_vision(frame, q_at_capture, client):
    """Solve the next cycle from the frame taken at the drop point.

    The photo is taken WHILE THE OBJECT IS STILL IN THE JAWS, so the object is
    not on the paper in that frame: the next pick cannot be the one just
    carried, and -- since the release spot is chosen from the SAME scene -- the
    spot is picked against the table as it stands now, not against the frame
    taken at the start of the cycle.

    That is why the segmentation runs HERE, in the caller's thread (~0.3 s) and
    returns the scene: the spot decision a few lines below needs it.  Only the
    AnyGrasp call (~0.7-1.2 s) is left to the worker, which runs while the arm
    releases and drives home.

    ONLY the camera and the network are touched here.  A firmware IK request
    during a motion collides with that motion's reply pairing
    ("应答比请求多"), so the joint solution is left to the next cycle, which
    starts with the arm stationary at home -- also where its seed (home_q)
    lives.  Returns (thread, box, scene); join with _finish_drop_vision().
    """
    import threading
    geom = geom_from_q(q_at_capture)
    bgr, depth_mm, K = frame
    scene = _look_from_frame(bgr, depth_mm, K, geom)
    box = {}

    def _work():
        try:
            blobs = pickable_blobs(scene, geom)
            cands = None
            if blobs:
                try:
                    client.wait_ready(5)
                except Exception:         # noqa: BLE001 - detect() reports too
                    pass
                cands = detect_candidates(client, scene, blobs)
            box["scene"], box["cands"] = scene, cands
        except BaseException as exc:      # noqa: BLE001 - reported after the join
            box["exc"] = exc

    th = threading.Thread(target=_work, name="drop-detect", daemon=False)
    th.start()
    return th, box, scene


def _finish_drop_vision(th, box, scene=None):
    """Join the drop-pose vision and hand the result to the next cycle."""
    _t = time.monotonic()
    th.join()
    if "exc" in box:
        print(f"      (drop-pose vision failed: "
              f"{type(box['exc']).__name__}: {box['exc']}) -- the next cycle "
              "captures as before")
        return
    scene = box.get("scene")
    if scene is None:
        return
    _NEXT_SCENE["scene"] = scene
    _NEXT_SCENE["cands"] = box.get("cands")
    print(f"      next cycle solved at the drop point "
          f"({len(box.get('cands') or [])} candidates, "
          f"{time.monotonic() - _t:.2f} s of it after arriving home)")


def table_z_at(scene, x, y):
    """The paper's height under (x, y) in the ARM's frame.

    ONE reference, and it is the arm's: PAPER_PLANE_* (the sheet as the arm's
    own touches measured it), falling back to TABLE_Z.  The depth chain is NOT
    used -- measured 2026-11-27 on the rebuilt rig, the per-frame depth plane
    reads 15-17 mm ABOVE the arm's at the same point, so mixing the two made
    the log say "tip clears by -15 mm" and "pad corner +4.0 mm" about the same
    pose, and let poses through that the arm's frame questions.
    """
    if PAPER_PLANE_A is not None:
        return float(PAPER_PLANE_A + PAPER_PLANE_B * float(x)
                     + PAPER_PLANE_C * float(y))
    return TABLE_Z


def in_workspace(scene, p):
    """Inside the paper region, in the robot's reach, and at a sane height.

    The region answers "where"; the height only has to catch points in mid-air
    (a depth artefact on a dark object reads 10 cm high) and points down in the
    table, so its band is deliberately wide.
    """
    x0, x1, y0, y1 = XY_LIMITS
    if not (x0 <= p[0] <= x1 and y0 <= p[1] <= y1):
        return False
    if not in_region(scene, p):
        return False
    tz = table_z_at(scene, p[0], p[1])
    return (tz + GRASP_Z_RANGE[0] <= p[2] <= tz + GRASP_Z_RANGE[1])


def pickable_blobs(scene, geom, min_area=LOOP_MIN_AREA, which=None):
    """Object silhouettes that are still waiting on the white paper.

    This is the loop's stop condition, and it also answers "is this object
    even in the area the operator marked" -- an object outside the black frame
    is not looked at at all, which is cheaper than letting it through and
    rejecting every candidate later.  ``which`` restricts the look to ONE
    quad (0 = red/left, 1 = blue/right); None accepts either.

    Both size bounds are applied here, and the UPPER one is load-bearing:
    ``roi_centres_for`` already refuses to build a model window for a blob
    above MAX_ROI_BLOB_AREA ("the table itself, not an object"), so a blob
    that only this function accepted would be reported as pickable and then
    never looked at -- the loop says "1 object" and spins for ever.  Measured
    2026-11-25: a 327160 px lighting patch over the right quad did exactly
    that for six cycles ("no object silhouette -- one window over the middle
    of the grasp frame", every candidate then outside the grasp frame).
    """
    out = []
    for b in scene["blobs"]:
        if b["area"] < min_area:
            continue
        if b["area"] > MAX_ROI_BLOB_AREA:
            continue          # the paper or a lighting patch, not an object
        if on_robot(geom, b["center"]):
            continue
        if not in_workspace(scene, b["center"]):
            continue
        if not in_grasp_frame(scene, b["center"], which):
            continue
        out.append(b)
    out.sort(key=lambda b: -b["area"])
    return out


def look(geom):
    """One frame plus everything derived from it.

    Objects come from two sources and are merged: the colour mask (dark and
    coloured things, which this camera measures badly by depth) and the height
    map over the fitted paper plane (white things, which the colour mask cannot
    see at all).  ``objects`` is the union, and it is what the gate tests.
    """
    bgr, depth_mm, K = capture()
    return _look_from_frame(bgr, depth_mm, K, geom)


def _look_from_frame(bgr, depth_mm, K, geom):
    """Everything ``look()`` does once the frame exists.

    Split out on 2026-11-26: the drop pose photographs the table while the
    object is still in the jaws, and that frame is processed later, during the
    release and the way home.
    """
    import cv2 as _cv2
    with _timer("  白纸区域"):
        work = find_white_region(bgr, depth_mm, K)
    frame = {"quads": [np.asarray(q, float) for q in GRASP_FRAMES]}

    with _timer("  平面拟合"):
        plane = fit_paper_plane(bgr, depth_mm, K)
    with _timer("  高度图"):
        height = height_above_plane(depth_mm, K, plane) if plane is not None else None
    with _timer("  桌面区域"):
        table = table_area(height)
    with _timer("  颜色分割"):
        colour_blobs = object_centroids(bgr, depth_mm, K, height=height)
    with _timer("  高度分割"):
        height_blobs = (blobs_from_height(height, table, depth_mm, K)
                        if height is not None else [])

    _tm = time.monotonic()
    hsv = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2HSV)
    objects = object_colour_mask(hsv, depth_mm)
    if height is not None:
        objects |= ((height > MIN_OBJ_HEIGHT) & (height < MAX_OBJ_HEIGHT) &
                    (table if table is not None else True))
    objects = _cv2.morphologyEx(objects.astype(np.uint8), _cv2.MORPH_OPEN,
                                np.ones((3, 3), np.uint8)).astype(bool)
    _mark("  物体掩膜", time.monotonic() - _tm)
    # NO hole filling here.  The ring rule used to need it (a roll of tape's
    # hole reads as bare table), and with it came a flood fill of every
    # enclosed region -- which, because the green table around the paper is
    # itself colour-"object", filled the WHOLE SHEET: measured 2026-11-19,
    # 272 680 px of real object became 717 154 px, so on_object() returned True
    # on empty paper and the "bare table" gate accepted grasps 48 mm away from
    # the only object on the table.  The ring rule is gone; so is the fill.

    scene = {"bgr": bgr, "depth_mm": depth_mm, "K": K, "frame": frame, "work": work,
            "paper": paper_height(bgr, depth_mm, K),
            "plane": plane, "height": height, "table": table, "objects": objects,
            "blobs": merge_blobs(colour_blobs, height_blobs),
            "n_colour": len(colour_blobs), "n_height": len(height_blobs),
            "geom": geom}
    scene["outline_xy"] = _object_outline(scene, objects)
    # How deep inside the object a point is, cached for the whole frame: the
    # grasp-point test in _on_the_blob needs it per candidate, and one
    # distanceTransform is ~5 ms.
    scene["object_dt"] = _cv2.distanceTransform(objects.astype(np.uint8),
                                                _cv2.DIST_L2, 5)
    # And the same for the RAISED material only.  The colour mask above has the
    # object's SHADOW in it -- same component, same outline -- so "how deep
    # inside the object" measured on it is measured to the shadow's edge.
    # Measured 2026-11-27: a grasp 31.6 mm from the carton's blob centre still
    # read 16 mm inside and closed on the corner, because the shadow carried
    # the far side outward.  Height over the paper does not have that problem:
    # the shadow is at 0 mm, the carton is at 17-25 mm.
    if height is not None:
        body = (height > SHADOW_MAX_HEIGHT) & (height < MAX_OBJ_HEIGHT)
        if table is not None:
            body &= table
        body = _cv2.morphologyEx(body.astype(np.uint8), _cv2.MORPH_OPEN,
                                 np.ones((3, 3), np.uint8))
        scene["body_dt"] = _cv2.distanceTransform(body, _cv2.DIST_L2, 5)
    else:
        scene["body_dt"] = None
    return scene


def dump_scene(scene, path):
    """Save the frame with the mat region and the object blobs drawn on it."""
    import cv2 as _cv2
    vis = scene["bgr"].copy()
    work = scene.get("work")
    if work is not None:
        cnts, _ = _cv2.findContours(work.astype(np.uint8), _cv2.RETR_EXTERNAL,
                                    _cv2.CHAIN_APPROX_SIMPLE)
        _cv2.drawContours(vis, cnts, -1, (255, 128, 0), 3)
    frame = scene.get("frame")
    for k, quad in enumerate((frame or {}).get("quads") or (), 1):
        pts = [_pixel(scene, np.array([x, y, TABLE_Z], float))
               for x, y in quad]
        if all(p is not None for p in pts):
            colour = (0, 0, 255) if k == 1 else (255, 0, 0)
            _cv2.polylines(vis, [np.array(pts, np.int32)], True, colour, 2)
    for b in scene["blobs"]:
        c = b["center"]
        uv = _pixel(scene, c)
        if uv is None:
            continue
        _cv2.circle(vis, uv, 5, (0, 255, 0), 2)
        _cv2.putText(vis, f"{b['area']}px z={c[2]:.3f}", (uv[0] + 8, uv[1] - 8),
                     _cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    _cv2.imwrite(str(path), vis)


def report_scene(scene, dump=True):
    work = scene["work"]
    if work is None:
        print("      paper region: NOT FOUND -- nothing will be graspable")
    else:
        print(f"      paper region: {int(work.sum())} px -- the workspace")
    paper = scene["paper"]
    if paper is None:
        print("      paper height this frame: not measurable")
    else:
        med, lo, hi = paper[0], paper[1], paper[2]
        print(f"      paper height this frame: median {med:.4f} "
              f"(5-95% {lo:.3f}..{hi:.3f})  -- depth chain, expected "
              f"{TABLE_Z + DEPTH_Z_BIAS:+.3f}; the FLOOR uses the calibrated "
              f"arm plane, not this")
        if abs(med - (TABLE_Z + DEPTH_Z_BIAS)) > 0.03:
            print(f"      WARNING: the paper reads "
                  f"{(med-TABLE_Z-DEPTH_Z_BIAS)*1000:+.0f} mm from where the "
                  f"depth chain normally sits -- camera or table moved?")
    for k, quad in enumerate(GRASP_FRAMES, 1):
        q = np.asarray(quad, float)
        print(f"      grasp frame {k} (fixed): "
              f"x {q[:,0].min():+.3f}..{q[:,0].max():+.3f} "
              f"y {q[:,1].min():+.3f}..{q[:,1].max():+.3f}")
    plane = scene.get("plane")
    if plane is None:
        print("      paper plane: NOT fitted -- colour mask only")
    else:
        tilt = np.degrees(np.arctan(np.hypot(plane["b"], plane["c"])))
        print(f"      paper plane: residual {plane['resid']*1000:.1f} mm, "
              f"tilt {tilt:.1f} deg, table {int(scene['table'].sum()) if scene.get('table') is not None else 0} px")
    print(f"      depth valid {(scene['depth_mm'] > 0).mean() * 100:.0f}%")
    print(f"      objects found: {len(scene['blobs'])} "
          f"({scene.get('n_colour', 0)} by colour + {scene.get('n_height', 0)} by height)")
    for b in scene["blobs"][:8]:
        c = b["center"]
        above = c[2] - TABLE_Z
        print(f"        object at ({c[0]:+.3f},{c[1]:+.3f}) z {c[2]:.3f} "
              f"({above*1000:+4.0f} mm)  {b['area']} px")
    if not dump:
        return
    try:
        import cv2 as _cv2
        # Fixed names, overwritten: a loop that runs for hours must not fill
        # /tmp with one frame per poll.
        _t = time.monotonic()
        dump_scene(scene, Path("/tmp") / "pick_last_capture.png")
        # Raw frame as well: replaying the masks needs the pixels the code
        # actually saw, not the annotated copy.
        _cv2.imwrite("/tmp/pick_last_raw.png", scene["bgr"])
        np.save("/tmp/pick_last_depth.npy", scene["depth_mm"])
        _mark("  存图到 /tmp", time.monotonic() - _t)
        print("      frame saved to /tmp/pick_last_{raw,capture}.png + _depth.npy")
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        print(f"      (could not save the frame: {exc})")


# --------------------------------------------------------------------------
# AnyGrasp
# --------------------------------------------------------------------------
#: How many object-centred windows one frame may run, and the largest blob
#: that is allowed to own one.  A 20 mm object is ~700 px at this distance;
#: the green table around the paper reads as a single 260k px blob, and a
#: window centred on it costs a model call that never returns a grasp.
MAX_ROI_BLOBS = 4
MAX_ROI_BLOB_AREA = 120_000

#: Crop sizes to try for one object, SMALLEST FIRST.  A fixed 300 px window
#: loses small objects: measured 2026-11-19 on a 16 mm pale cube (30 px in the
#: full frame, 938 px of mask), window centred on it --
#:     120 px -> 0 candidates
#:     150 px -> 1 candidate,  7 mm from the cube, w = 17.0 mm   <- the object
#:     200 px -> 0
#:     250 px -> 0
#:     300 px -> 1 candidate, 76 mm from the cube, w = 30.1 mm   <- empty paper
#: The model needs the object to fill a decent share of the crop, and the
#: 300 px answer (a grasp on blank paper 76 mm away) is worse than no answer:
#: it passes the geometry gate and only dies later on the joint margin.
ROI_SIZES = (150, 220, 300)
#: A candidate counts as "on the object" when its point is this close to the
#: window centre, in metres on the table plane.  A 16 mm object's grasp point
#: never strays 30 mm from its own blob.
#:
#: That was the ONLY rule until 2026-11-27, and it is wrong for a long object:
#: a 160 mm pen whose perfectly good grasp sits 60 mm from its blob centre was
#: rejected as "not on the object" -- which is why a pen never produced a
#: candidate even when the model answered.  The test is now "the point lands
#: on the object MASK, and not further than ROI_REACH_M from the blob centre";
#: the reach bound keeps a grasp on something else in the same crop (the tape
#: beside it) from passing as this object's answer.
ROI_CENTRE_TOL = 0.030
ROI_REACH_M = 0.120
#: How deep inside the object a grasp point must sit, in metres.  A grasp
#: on the RIM is the failure this exists for: measured 2026-11-27, every
#: empty grasp on the blue carton sat 1.5 mm from its outline (one pad off
#: the object, the other on it, so the pads closed on air), while the ones
#: that held sat 16-26 mm inside.  Scaled down for thin objects -- a
#: screwdriver's centre line is only 9.4 mm from its own outline -- so the
#: requirement is min(ON_BLOB_INSET_M, 0.5 x the depth at the blob centre).
ON_BLOB_INSET_M = 0.010
#: Metres per pixel at this camera height -- 30 mm of board is 40 px.
ROI_PIXEL_M = 0.00075
def _on_the_blob(scene, cand, base_c, blob=None, pad=3):
    """Is this candidate's grasp point sitting on the object it came with?

    Two conditions: the point projects onto the object MASK (7x7 pixels, so a
    one-pixel aim error does not veto it), and it is within the blob's OWN
    reach.  See ROI_CENTRE_TOL for why the old centre-only rule failed on long
    objects, and ROI_REACH_M for why the flat 120 mm that replaced it was too
    generous: it let a grasp 46 mm off a 40 x 90 mm carton's centre through,
    and the pads came down on the carton's corner and closed on air.

    The reach is half the blob's bounding-box diagonal + 10 mm -- the object's
    own size, so a pen's end is still reachable and a compact object is held
    to its footprint.
    """
    mask = (scene or {}).get("objects")
    pos = cam_to_base(np.asarray(cand["pose7_cam"])[:3])
    reach = ROI_REACH_M
    bbox = (blob or {}).get("bbox")
    if bbox is not None:
        _x, _y, bw, bh = bbox
        reach = min(ROI_REACH_M,
                    0.5 * float(np.hypot(bw, bh)) * ROI_PIXEL_M + 0.010)
    if mask is None:
        return float(np.linalg.norm(pos[:2] - base_c[:2])) <= reach
    uv = _pixel(scene, pos)
    if uv is None:
        return False
    u, v = int(round(uv[0])), int(round(uv[1]))
    h, w = mask.shape
    if not (0 <= u < w and 0 <= v < h):
        return False
    if not mask[max(0, v - pad):v + pad + 1, max(0, u - pad):u + pad + 1].any():
        return False
    if float(np.linalg.norm(pos[:2] - base_c[:2])) > reach:
        return False
    # ON THE BODY, NOT ON THE RIM: see ON_BLOB_INSET_M.  The threshold follows
    # the object's own thickness, so a thin one keeps its centre line.
    # Prefer the RAISED body (no shadow); fall back to the colour mask.
    dt = (scene or {}).get("body_dt")
    if dt is None:
        dt = (scene or {}).get("object_dt")
    uv_c = _pixel(scene, np.asarray(base_c, float))
    if dt is not None and uv_c is not None:
        uc, vc = int(round(uv_c[0])), int(round(uv_c[1]))
        d_c = 0.0
        if 0 <= uc < dt.shape[1] and 0 <= vc < dt.shape[0]:
            d_c = float(dt[vc, uc]) * ROI_PIXEL_M
        # Only when the object HAS a raised body: a dark, shiny object whose
        # depth is unreliable has none, and the rule must not veto it.
        if d_c >= 0.002:
            need = min(ON_BLOB_INSET_M, 0.5 * d_c)
            if float(dt[v, u]) * ROI_PIXEL_M < need:
                return False
    return True


def roi_centres_for(scene, blobs):
    """Window centres: one per pickable object, fixed grid only as a fallback.

    The fixed grid used to be the whole story.  Measured
    on 2026-11-19 with a single 16 mm cube on the paper: the cube sat at pixel
    (593,443), i.e. 53 px BELOW the grid's row and 73-113 px off each column,
    and all three windows returned **zero** candidates while a window centred
    on the cube returned 5-7.  A sweep around the same frame shows the model
    only proposes when the object sits in the middle or the upper half of the
    crop; the lower part of a 300 px window, or a 150 px horizontal offset, is
    a dead zone.  Which objects the grid happened to cover was therefore luck
    -- it worked while the table held several blocks and stopped working when
    one remained.
    """
    centres = []
    for b in sorted(blobs or [], key=lambda b: -b["area"]):
        if b["area"] > MAX_ROI_BLOB_AREA:
            continue                      # the table itself, not an object
        uv = _pixel(scene, b["center"])
        if uv is None:
            continue
        # One window per object: a second blob inside the same crop would
        # only repeat the same model call.
        if any(abs(uv[0] - c[0]) < ROI_SIZES[0] // 2
               and abs(uv[1] - c[1]) < ROI_SIZES[0] // 2 for c in centres):
            continue
        # Start the ladder at a size that suits THIS object.  Measured
        # 2026-11-23: a 1000 px blob (a small cube) answers at 150 px but not
        # at 200, while a 6448 px blob answers only from 220 px up -- so a
        # fixed size is wrong for one class or the other, and starting too
        # small costs a whole model call (~0.7 s) before the retry.
        diam_px = 2.0 * float(np.sqrt(max(1.0, b["area"]) / np.pi))
        start = 220 if diam_px >= 50.0 else 150
        start = min(max(start, ROI_SIZES[0]), ROI_SIZES[-1])
        centres.append((uv[0], uv[1], np.asarray(b["center"], float), start,
                        b))
        if len(centres) >= MAX_ROI_BLOBS:
            break
    if not centres:
        # ONE window over the middle of the marked grasp area, not the old
        # three-column grid: the frame is fixed and the three windows mostly
        # overlapped anyway, and each extra window is a ~0.7 s model call
        # (measured 2026-11-23) spent on a picture the other windows already
        # covered.
        c = np.mean([np.asarray(q, float).mean(axis=0)
                     for q in GRASP_FRAMES], axis=0)
        uv = _pixel(scene, np.array([c[0], c[1], TABLE_Z], float))
        if uv is None:
            print("      no object silhouette and the grasp frame is off-screen")
            return []
        print("      no object silhouette -- one window over the middle of the "
              "grasp frame")
        centres = [(uv[0], uv[1], None, ROI_SIZES[-1], None)]
    return centres


def _window_origin(scene, cu, cv_, size):
    """Top-left of the size x size crop centred on (cu, cv_), clamped in-frame."""
    h, w = scene["bgr"].shape[:2]
    x0 = max(0, min(int(cu - size / 2), w - size))
    y0 = max(0, min(int(cv_ - size / 2), h - size))
    return x0, y0


#: Rotation about the camera's optical axis that turns the crop image
#: clockwise by 90 degrees, and its quaternion, to put a candidate found in a
#: rotated crop back into the real camera frame.
_RZ_CW = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
_RZ_CW_Q = np.array([0.7071067811865476, 0.0, 0.0, -0.7071067811865476])


def _quat_mul(a, b):
    """Hamilton product of two [w, x, y, z] quaternions."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _detect_window(client, scene, cu, cv_, size, rotate_cw=False):
    """One upscaled crop of *size* px centred on (cu, cv_); candidates.

    ``rotate_cw`` sends the crop turned a quarter turn and maps every answer
    back.  WHY (measured 2026-11-27): this model proposes NOTHING when the
    object's long axis lies left-right in the crop -- the same pen, same
    lighting, same depth: as-is 0 candidates, turned 90 deg 5-8, and the
    projection of the turned answers lands on the pen.  Turning the image is
    equivalent to rolling the camera by -90 deg about its optical axis, so a
    candidate is carried back with the same rotation on its position and its
    orientation.
    """
    import cv2 as _cv2
    bgr, depth_mm, K = scene["bgr"], scene["depth_mm"], scene["K"]
    x0, y0 = _window_origin(scene, cu, cv_, size)
    crop = bgr[y0:y0 + size, x0:x0 + size]
    dcrop = depth_mm[y0:y0 + size, x0:x0 + size]
    K2 = K.copy()
    K2[0, 0] *= ROI_SCALE; K2[1, 1] *= ROI_SCALE
    K2[0, 2] = (K[0, 2] - x0) * ROI_SCALE
    K2[1, 2] = (K[1, 2] - y0) * ROI_SCALE
    if rotate_cw:
        crop = _cv2.rotate(crop, _cv2.ROTATE_90_CLOCKWISE)
        dcrop = _cv2.rotate(dcrop, _cv2.ROTATE_90_CLOCKWISE)
        # the principal point turns with the image: (u, v) -> (size-1-v, u)
        px, py = K2[0, 2] / ROI_SCALE, K2[1, 2] / ROI_SCALE
        K2[0, 2] = (size - 1 - py) * ROI_SCALE
        K2[1, 2] = px * ROI_SCALE
    big = _cv2.resize(crop, None, fx=ROI_SCALE, fy=ROI_SCALE,
                      interpolation=_cv2.INTER_CUBIC)
    dbig = _cv2.resize(dcrop, None, fx=ROI_SCALE, fy=ROI_SCALE,
                       interpolation=_cv2.INTER_NEAREST)
    got = client.detect(big, dbig, K2)
    if not rotate_cw:
        return got
    out = []
    for c in got:
        p = np.asarray(c["pose7_cam"], float).copy()
        p[:3] = _RZ_CW @ p[:3]
        p[3:7] = _quat_mul(_RZ_CW_Q, p[3:7])
        c = dict(c)
        c["pose7_cam"] = p.tolist()
        c["rotated_crop"] = True
        out.append(c)
    return out


def detect_candidates(client, scene, blobs=()):
    """Run AnyGrasp over one upscaled window per pickable object.

    A 20 mm object is ~30 px in the full 1280x720 frame and AnyGrasp usually
    returns nothing for it.  Cropping a window and upscaling 4x makes it
    detectable -- but the window has to match the object: too large and the
    model answers about the paper instead (see ROI_SIZES).  So, per object, the
    crops are tried smallest-first and the first one that puts a candidate on
    the object wins; a crop whose only answers are elsewhere is discarded,
    because those grasps are worse than none -- they pass the geometry gate and
    then die on the joint margin, which reads like a mysterious "no candidate
    survived".

    EVERY object gets its window (no early stop, no area ordering), and the
    per-object answers are interleaved by the model's own rank, so the order
    the pipeline tries grasps in is the model's, not the blobs' size.
    """
    # NO SIZE ORDER.  The objects only decide where the model's windows go (a
    # 20 mm object is ~30 px in the full frame and the model answers nothing for
    # it); once every window has answered, the candidates are interleaved by
    # the model's OWN rank -- first choice of every object, then second choice
    # of every object, ... -- so blob area cannot decide what is tried first.
    #
    # Until 2026-11-25 the loop took the LARGEST blob, stopped at the first
    # object that answered on itself, and never looked at the rest.  A box with
    # several objects therefore pinned every cycle on its largest member even
    # when that member was unusable: the woven ball of 2026-11-25 came back with
    # four proposals, every one at the model's 100 mm ceiling, and the two
    # smaller objects in the same box were never looked at while the loop said
    # "looking again in 0.1s" for ever.
    #
    # The cost is one model call per pickable object (~0.7 s each, measured
    # 2026-11-23) instead of stopping at the first.  That is the price of the
    # model's own ranking, and it is paid on every cycle.
    per_object = []          # one ranked candidate list per object that answered
    fallback = None          # first crop that answered, even off the object
    for cu, cv_, base_c, start, blob_here in roi_centres_for(scene, blobs):
        if base_c is not None:
            sizes = tuple(s for s in ROI_SIZES if s >= start) or (ROI_SIZES[-1],)
        else:
            sizes = (start,)

        def ask(cu_, cv_, size, note="", rotate=False):
            """One model call: (every candidate, the ones on the object).

            With no object silhouette (``base_c`` is None) there is nothing to
            measure a candidate against, so every candidate counts as "on".
            """
            _t = time.monotonic()
            got = _detect_window(client, scene, cu_, cv_, size,
                                 rotate_cw=rotate)
            _mark(f"  AnyGrasp 窗口 {size}px ({len(got)} 候选)",
                  time.monotonic() - _t)
            if base_c is None:
                print(f"      window ({cu_},{cv_}) {size}px{note}: "
                      f"{len(got)} candidates")
                return got, got
            near = [c for c in got
                    if _on_the_blob(scene, c, base_c, blob=blob_here)]
            print(f"      window ({cu_},{cv_}) {size}px{note}: {len(got)} "
                  f"candidates, {len(near)} on the object")
            return got, near

        got_any = None
        near_here = []
        for size in sizes:
            got, near = ask(cu, cv_, size)
            if got_any is None and got:
                got_any = got
            if near:
                near_here = near
                break
        if base_c is not None and not near_here:
            # The model answers nothing when the object lies left-right in the
            # crop (measured 2026-11-27: pen as-is 0, turned 90 deg 5-8, and
            # the turned answers project back onto the pen).  One more pass
            # with the crop turned; the "on the object" test below is what
            # decides, so a bad conversion cannot let anything through.
            for size in sizes:
                got, near = ask(cu, cv_, size, note=" turned 90 deg",
                                rotate=True)
                if got_any is None and got:
                    got_any = got
                if near:
                    near_here = near
                    print("      the crop had to be turned 90 deg for the "
                          "model to answer")
                    break
        if base_c is None:
            # The fixed grid: there is no silhouette to judge against, so this
            # one blind window IS the answer (the old loop broke here too).
            if got_any:
                per_object.append(got_any)
            break
        if near_here:
            per_object.append(near_here)
        elif got_any is not None and fallback is None:
            fallback = got_any
    # Interleave by rank: every object's #0, then every object's #1, ...
    merged = []
    for rank in range(max((len(c) for c in per_object), default=0)):
        for ranked in per_object:
            if rank < len(ranked):
                merged.append(ranked[rank])
    if not merged:
        # Nothing answered on its own object: use the crops that answered
        # somewhere else.  Those grasps pass the geometry gate and then die on
        # the joint margin or the grasp frame, which is why they are the last
        # resort rather than the answer.
        merged = fallback or []
    print(f"      candidates total: {len(merged)}"
          f"  ({len(per_object)} object(s) answered)")
    return merged


def reachable_pose(R, max_tilt_cos=MIN_APPROACH_DOWN):
    """The model's grasp, with its approach tilted to one this arm can make.

    The flange sits 160.8 mm behind the grasp point along the tool axis, so a
    sideways approach would put the flange at the object's height -- under the
    0.26 m floor.  AnyGrasp proposes sideways grasps for table-top objects all
    the time (the tape roll gets 55-90 deg), and rejecting those threw away the
    model's answer.  Instead the tool axis is rotated toward vertical by the
    smallest angle that clears the floor, keeping its azimuth, and the jaw axis
    is re-derived from the model's closing direction -- so "pinch this rim,
    closing this way" still means exactly that.

    Frame layout: column 2 is the approach (tool axis, pointing at the object),
    column 1 is the closing direction.  Column 1, not 0: the mounted gripper's
    jaws travel along the tool frame's **Y** axis.  Measured at a pre-grasp 30
    mm over the tape roll, with the tool point 25.2 mm off the roll's axis: the
    finger tip sits at tool - 40 mm * Y (a black prong exactly there in the
    frame), while tool +/- 40 mm * X are bare white paper.  With the closing
    direction put in column 0 the arm still executed, but the jaws came down 90
    deg out: the planned pinch across the object became a squeeze along it.
    """
    t = np.asarray(R[:, 2], dtype=float)
    if t[2] <= -max_tilt_cos:
        return R                          # already reachable: keep it as is
    tilt = float(np.arccos(np.clip(max_tilt_cos, -1.0, 1.0)))
    h = float(np.hypot(t[0], t[1]))
    if h < 1e-6:
        t_new = np.array([0.0, 0.0, -1.0])
    else:
        t_new = np.array([t[0] / h * np.sin(tilt),
                          t[1] / h * np.sin(tilt),
                          -np.cos(tilt)])
    c = np.asarray(R[:, 1], dtype=float)
    c = c - t_new * float(np.dot(t_new, c))
    n = float(np.linalg.norm(c))
    if n < 1e-6:                          # closing axis became the tool axis
        alt = np.array([1.0, 0.0, 0.0]) if abs(t_new[0]) < 0.9 \
            else np.array([0.0, 1.0, 0.0])
        c = np.cross(t_new, alt)
        n = float(np.linalg.norm(c))
        if n < 1e-6:
            return R
    c /= n
    return np.column_stack([np.cross(c, t_new), c, t_new])




def grasp_frames(R_model):
    """Tool frames worth trying for ONE model candidate: [(R, label), ...].

    VERTICAL ONLY (operator's call, 2026-11-19): the tool axis is forced to
    straight down and the model's ``approach`` is ignored -- the handoff doc is
    explicit that it "may point anywhere horizontally" and that the top-down
    mode does not use it at all.

    What IS kept is the grasp LINE: the position, the closing axis and the
    width.  A vertical gripper can put that closing line in only two tool
    frames -- the line itself and the same line with the fingers swapped by
    180 deg, which a symmetric two-finger gripper cannot tell apart.  A quarter
    turn is deliberately NOT offered: it would close across a different pair of
    faces, and the model's width was measured across its own line.

    Measured 2026-11-19 on one 22 mm object, with the model's closing line:
        vertical, closing as proposed           margin 0.12  (J5 = -2.69)
        vertical, closing swapped by 180 deg    margin 0.62   <- the winner
        tilted 20 deg at the model's azimuth    margin 0.05   <- what it used
    """
    R = np.asarray(R_model, float)
    c = R[:, 1]                       # the model's closing axis
    if abs(float(c[2])) > 0.9:        # degenerate: closing axis is vertical
        c = R[:, 0]
    yaw = float(np.arctan2(c[1], c[0]))
    frames = []
    for d, name in ((0.0, "vertical"),
                    (np.pi, "vertical, fingers swapped 180 deg")):
        y = np.array([np.cos(yaw + d), np.sin(yaw + d), 0.0])
        z = np.array([0.0, 0.0, -1.0])
        frames.append((np.column_stack([np.cross(y, z), y, z]), name))
    return frames


def select_grasp(arm, args, scene, cands, home_q, drop_q=None,
                 target_xy=None, which=None, attempt_group=0):
    """Vision gate, then the model's own grasp made reachable, then firmware IK."""
    from anygrasp_client import quat_wxyz_to_R
    from scipy.spatial.transform import Rotation as Rot

    reasons = {}
    survivors = []
    # Near-duplicate candidates (the model often proposes dozens inside a 20 mm
    # patch) are dropped BEFORE their frames are built and printed: measured
    # 2026-11-23, 37 candidates took 0.31 s of building plus 0.18 s of printing,
    # and only a handful of them are distinct grasps.  The first-ranked one of
    # each cluster is kept, so nothing that could win is lost.
    seen_xy = []
    for i, c in enumerate(cands):
        w = float(c["width_m"])
        if not (WIDTH_RANGE[0] <= w <= WIDTH_RANGE[1]):
            reasons[i] = f"width {w*1000:.0f} mm"; continue
        p7 = np.asarray(c["pose7_cam"], dtype=float)
        pos = cam_to_base(p7[:3])
        # Per-quad bias measured with the arm (see QUAD_XY_CORRECTION).  The
        # quadrant is decided on the RAW point, so the 5-8 mm shift cannot
        # flip a candidate across the quad's edge.
        for _k, (_dx, _dy) in enumerate(QUAD_XY_CORRECTION):
            if in_grasp_frame(scene, pos, _k):
                pos = np.asarray(pos, float).copy()
                pos[0] += _dx
                pos[1] += _dy
                break
        # WHERE: inside the current source quad, then on the paper.
        if not in_grasp_frame(scene, pos, which):
            reasons[i] = "outside the grasp frame"; continue
        x0, x1, y0, y1 = XY_LIMITS
        if not (x0 <= pos[0] <= x1 and y0 <= pos[1] <= y1):
            reasons[i] = f"xy ({pos[0]:.2f},{pos[1]:.2f})"; continue
        if scene["work"] is None:
            reasons[i] = "no paper region in this frame"; continue
        if not in_region(scene, pos):
            reasons[i] = "outside the paper region"; continue
        # HOW HIGH: a wide band around the known table height, only to kill
        # mid-air depth artefacts.
        _tz = table_z_at(scene, pos[0], pos[1])
        if not (_tz + GRASP_Z_RANGE[0] <= pos[2] <= _tz + GRASP_Z_RANGE[1]):
            reasons[i] = (f"z {pos[2]:.3f} outside "
                          f"{_tz + GRASP_Z_RANGE[0]:.3f}"
                          f"..{_tz + GRASP_Z_RANGE[1]:.3f}"); continue
        # DOES THE DEPTH IMAGE AGREE?  The model's pose z must be the surface
        # the camera actually saw at that pose's pixel (see DEPTH_MATCH_MM).
        # Measured 2026-11-23: a grasp 74 mm above the paper -- shadow/body
        # read as one blob -- passed every other gate here.
        ok_depth, depth_why = depth_agrees(scene, p7)
        if not ok_depth:
            reasons[i] = f"depth mismatch ({depth_why})"; continue
        table = scene.get("table")
        uv = _pixel(scene, pos)
        if (table is not None and uv is not None
                and not table[uv[1], uv[0]] and not _on_a_blob(scene, pos)):
            reasons[i] = "off the flat paper"; continue
        # IS THERE AN OBJECT UNDER IT -- colour or height, one question.  This
        # replaces "does it look like white paper" (cannot be answered for a
        # white object) and "is there a depth step here" (fails in the middle of
        # a large flat one).
        if not on_object(scene, pos):
            reasons[i] = "bare table"; continue
        if on_robot(scene["geom"], pos):
            reasons[i] = "on the robot"; continue
        # ---- the model's grasp, expressed in our TCP frame --------------
        # GraspNet defines the rotation as x = approach, y = closing, z = plate
        # thickness; our TCP is z = tool axis, y = jaw axis (see
        # reachable_pose).  What survives is everything the model actually
        # decided -- WHERE to grip, HOW WIDE, and WHICH WAY the jaws close (a
        # rim grip stays a rim grip, a diagonal stays a diagonal).  Only the
        # approach is bent, and only as far as this arm demands.
        R_ag = quat_wxyz_to_R(np.asarray(p7[3:]))
        R_cam = np.column_stack([np.cross(R_ag[:, 1], R_ag[:, 0]),  # TCP x
                                 R_ag[:, 1],      # TCP y = closing
                                 R_ag[:, 0]])     # TCP z = approach
        R_our = reachable_pose(R_BASE_CAM @ R_cam)

        # ---- what the object's own geometry says about the pose ------------
        # The nearest blob is the object the model is aiming at ("nearest", not
        # "first within 50 mm": a stray speck used to shadow the real object).
        blob = None
        best_d = 0.05
        for b in scene["blobs"]:
            d0 = float(np.linalg.norm(b["center"][:2] - pos[:2]))
            if d0 < best_d:
                best_d, blob = d0, b

        # NOT ABOVE THE OBJECT.  The tips hang FINGER_BELOW_GRASP along the
        # tool axis; if that point is above the blob's own surface the jaws
        # close over the object, not on it.  The log printed this ("ABOVE --
        # too high to grip") but only as a note: measured 2026-11-27, a 9.7 mm
        # candidate 1.5 mm above the surface was executed anyway, missed, and
        # left the arm in a pose from which the mount guard refused every way
        # home -- 300 cycles of "cycle abandoned".  It is a veto now.
        if blob is not None:
            _top = float(blob["center"][2])
            _tip = float(pos[2] + FINGER_BELOW_GRASP * float(R_our[2, 2]))
            if _tip > _top - 0.003:
                reasons[i] = (f"tips {1000*(_tip - _top):+.1f} mm above the "
                              "object surface"); continue

        # The model's candidate is used AS GIVEN: its point and its closing
        # axis.  Nothing is re-derived from the object's silhouette any more --
        # no centroid override, no measured short side, no short-side angle.
        # (Operator's call, 2026-11-19: "只用 anygrasp 给的候选".)
        #
        # What is still applied is the ARM's own limits, not the object's
        # geometry: reachable_pose() has already clamped the tilt to 20 deg
        # (a sideways approach puts the flange under the table), and build()
        # below lifts the point to the flange / pad-corner floor.
        plan_note = "model pose"

        raw_z = float(pos[2])
        # Each pad CORNER is held FINGER_MARGIN above the paper at ITS OWN xy
        # (operator's call, 2026-11-18), not above the paper under the grasp
        # point.  The difference is not academic: the fitted surface tilts
        # 8.5 deg and the far corner is 59 mm out, where the depth frame reads
        # 0.1029 against 0.0947 under the grasp point -- 8.2 mm higher, measured
        # locally, agreeing with the plane to 0.5 mm.  The old "paper under the
        # grasp point" rule therefore left that corner 2.9 mm inside the paper,
        # which is the contact the operator saw.
        table_here = table_z_at(scene, pos[0], pos[1])
        # The floor samples the SAME surface at every corner: the arm's plane
        # when it is calibrated, the depth frame's fit otherwise, and a flat
        # one at the grasp point as the last resort.
        plane_fit = scene.get("plane")
        flat = {"a": float(table_here), "b": 0.0, "c": 0.0}
        plane_or_flat = plane_fit if plane_fit is not None else flat
        floor_surface = lambda xx, yy: surface_at(scene, plane_or_flat, xx, yy)
        # No yaw variants: a quarter turn about the tool axis would change
        # which faces are gripped.  The two frames that ARE tried keep the
        # model's closing line exactly (see grasp_frames).
        yaws = (0.0,)
        open_mm = PASS_OPEN_MM
        chosen_xy = np.asarray(pos, float).copy()      # the model's point

        def build(Rf, note, mode="model", xy=None):
            """One survivor for tool frame *Rf*: own pos, own floor, own yaws.

            Height comes from the MODEL's z, clamped only from below:
              * the flange never goes below FLANGE_MIN_Z (along the tool axis);
              * no pad CORNER comes closer than FINGER_MARGIN to the paper.
            The pads straddle the FINGERTIP MIDPOINT, which is
            FINGER_BELOW_GRASP along the tool axis below the tool point -- not
            the tool point itself.  With the tool vertical they are on the same
            line and it never showed; tilted 20 deg the midpoint is
            15.8 * sin(20) = 5.4 mm to the side, so a grasp "centred" on the
            tool point is really off-centre by that much.  Measured on a 17 mm
            block: the tool point sat on the centroid, the pads straddled a
            point 5.4 mm away, and the close went to 0.5 mm on air three cycles
            running.  Shift the tool point back so the CLOSING LINE passes
            through the point that was chosen (model point or centroid).
            """
            p = chosen_xy.copy()
            if xy is not None:
                p[:2] = np.asarray(xy, float)[:2]
            p[:2] = p[:2] - FINGER_BELOW_GRASP * np.asarray(Rf[:2, 2], float)
            _fm = float(getattr(args, "finger_margin", FINGER_MARGIN * 1000)) / 1000.0
            axis_z = float(Rf[2, 2])
            pmin, _ = pad_floor_z(Rf, yaws, open_mm, p, floor_surface,
                                  margin=_fm)
            tool_min = max(FLANGE_MIN_Z + TCP_GRASP_CENTRE * axis_z, pmin)
            # The model's z, 5 mm lower (operator's call, 2026-11-25 -- see
            # GRASP_Z_DROP).  The floor computed above is the hard lower bound,
            # so this only ever bites where there is room to go deeper.
            p[2] -= GRASP_Z_DROP
            if p[2] < tool_min:
                p[2] = tool_min
            clear_m, corner = pad_clearance(Rf, yaws, open_mm, p,
                                            floor_surface)
            vv = [Rot.from_matrix(Rf @ Rot.from_euler("z", y).as_matrix())
                  .as_euler("xyz") for y in yaws]
            survivors.append({"idx": i, "width": w, "pos": p,
                              "raw_z": raw_z, "variants": vv,
                              "pad_clear": clear_m,
                              "pad_corner": corner,
                              "table_z": float(table_here),
                              "tool_axis_z": float(Rf[2, 2]),
                              "open_mm": open_mm,
                              "blob": blob, "fallback": False,
                              "mode": mode, "plan_note": note})

        if any(np.linalg.norm(pos[:2] - q) < IK_SHORTLIST_XY_M
               for q in seen_xy):
            reasons[i] = "same grasp as a better-ranked candidate"; continue
        seen_xy.append(np.asarray(pos, float)[:2])
        # Every frame is built, so each carries its own pad-corner floor and
        # its own tool-point shift; _first_feasible then keeps the one with the
        # most joint room.
        for _F, _label in grasp_frames(R_our):
            build(_F, plan_note + ", " + _label, mode="model")

    # In the model's own order (idx is its rank), exactly as the probe shows it.
    #
    # ANYGRASP-ONLY: the silhouette fallback that used to add a pose for every
    # blob the model gave nothing usable for is gone.  That is the whole point
    # of this script -- if the model proposes nothing, the cycle reports it and
    # looks again instead of quietly grasping a rectangle it inferred itself.
    survivors.sort(key=lambda s: s["idx"])
    _prefer_target(survivors, target_xy)
    # ---- retry ladder: every three failures move to the NEXT candidate -----
    # (operator's call, 2026-11-24).  The model hands its grasps in rank order
    # and the pipeline used to retry rank 0 for ever; a grasp that misses once
    # will miss again.  attempt_group = failures // 3 puts the group-th DISTINCT
    # candidate's frames first; the rest stay behind it, so an infeasible new
    # candidate does not waste the cycle.  Past the last candidate it stays on
    # the last one instead of wrapping round to a grasp already known to fail.
    distinct = list(dict.fromkeys(s["idx"] for s in survivors))
    if distinct and attempt_group > 0:
        _g = min(int(attempt_group), len(distinct) - 1)
        _idx = distinct[_g]
        survivors = ([s for s in survivors if s["idx"] == _idx]
                     + [s for s in survivors if s["idx"] != _idx])
        print(f"      retry ladder: attempt group {attempt_group} -- starting "
              f"from candidate #{_idx} (of {len(distinct)} distinct)")
    print(f"      passed geometry: {len(survivors)}")
    for s0 in survivors:
        print(f"        cand #{s0['idx']:3d}  w={s0['width']*1000:5.1f} mm  "
              f"xy=({s0['pos'][0]:+.3f},{s0['pos'][1]:+.3f})  "
              f"height above table "
              f"{(s0['raw_z'] - TABLE_Z)*1000:5.1f} mm  "
              f"[{s0['plan_note']}]")
    # Every survivor is printed, and so is why the rest fell: with two objects
    # on the paper the six-line view could not separate "the model proposed
    # nothing for that object" from "one filter ate all of its candidates".
    if reasons:
        from collections import Counter as _Counter
        for why, count in _Counter(reasons.values()).most_common(6):
            print(f"        ({count:3d} rejected) {why}")

    seed = list(home_q)
    short = _shortlist(survivors)
    if len(short) < len(survivors):
        print(f"      trying the {len(set(s['idx'] for s in short))} most "
              f"distinct candidates first ({len(short)} frames); the rest only "
              "if none of them works")
    chosen, best_why = _first_feasible(arm, args, short, seed, drop_q=drop_q)
    if chosen is None and len(short) < len(survivors):
        print("      none of the shortlist worked -- trying every candidate")
        chosen, best_why = _first_feasible(arm, args, survivors, seed,
                                           drop_q=drop_q)
    if chosen is None:
        for s in survivors:
            reasons[s["idx"]] = best_why
        print("      no candidate survived")
        # A histogram of the reasons says more than the first twelve: it
        # separates "the model proposed nothing useful" from "one filter ate
        # everything".
        from collections import Counter
        for why, count in Counter(reasons.values()).most_common(10):
            print(f"        {count:4d} x {why}")
        return None, reasons
    return chosen, reasons


def paper_at(plane, x, y):
    """Paper height at (x, y): the fitted plane, or the fixed table height."""
    if plane is None:
        return TABLE_Z
    return plane["a"] + plane["b"] * float(x) + plane["c"] * float(y)


#: The paper under a pad corner is taken as this percentile of a SMALL window,
#: not the median of a wide one.  The pad corner is a point and the sheet is not
#: smooth: at the black cube's corner the median of a +-30 mm window read 0.0968
#: (0.3 mm above the plane) while the 75th percentile of a +-9 mm window read
#: 0.0988 (2.3 mm above it) -- the corner lands on the high side of a buckle,
#: and a wide MEDIAN smooths exactly that away.
#:
#: 75th, not 90th: at 90 the window's outliers (the paper's overlapping seam,
#: the shadow rim) put the pink cube's corner 7.4 mm above the plane, which
#: lifts the grasp out of the object.  p75 costs ~2.4 mm of grasp depth and
#: covers what the corner physically lands on.
PAPER_PCTL = 75.0
PAPER_HALF_PX = 10


def paper_measured_near(scene, x, y, half_px=PAPER_HALF_PX, min_px=25):
    """Paper height measured from THIS frame's depth near (x, y), or ``None``.

    The fitted plane is one global least-squares fit (residual ~2.5 mm) and the
    floor samples it up to 60 mm away from the grasp point, where a fold in the
    sheet makes it wrong: measured on the black cube, the pad corner sat over
    paper at 0.0992 while the plane said 0.0963 -- 2.9 mm low, which is most of
    the 6 mm the corner is supposed to keep.  Where the depth frame has paper
    pixels near that spot, use them instead of the fit.
    """
    table = scene.get("table")
    depth_mm = scene.get("depth_mm")
    K = scene.get("K")
    if table is None or depth_mm is None or K is None:
        return None
    cache = scene.setdefault("_paper_near", {})
    key = (int(round(float(x) * 1000.0)), int(round(float(y) * 1000.0)))
    if key in cache:
        return cache[key]
    zs = depth_mm.astype(np.float32) / 1000.0
    h, w = zs.shape
    # The projection needs the point's HEIGHT: _pixel() unprojects in 3-D, and
    # feeding z = 0 put the window ~60 px (about 40 mm) away -- measured on the
    # frame where that lifted a grasp 18 mm and the pads closed on air.  Start
    # from the plane's height there and project twice so it converges.
    z_guess = paper_at(scene.get("plane"), x, y)
    val = None
    for _ in range(2):
        uv = _pixel(scene, np.array([float(x), float(y), z_guess]))
        if uv is None:
            cache[key] = None
            return None
        u0, v0 = int(uv[0]), int(uv[1])
        u1, u2 = max(0, u0 - half_px), min(w, u0 + half_px + 1)
        v1, v2 = max(0, v0 - half_px), min(h, v0 + half_px + 1)
        # .astype(bool): a uint8 mask here would turn the [m] below into
        # fancy INDEXING instead of a selection (shape m.shape + (21, 21)).
        m = (table[v1:v2, u1:u2] & (zs[v1:v2, u1:u2] > 0)).astype(bool)
        if int(m.sum()) < min_px:
            cache[key] = None
            return None
        vv, uu = np.nonzero(m)
        z = zs[v1:v2, u1:u2][m]
        cam = np.stack([(uu + u1 - K[0, 2]) * z / K[0, 0],
                        (vv + v1 - K[1, 2]) * z / K[1, 1], z], axis=1)
        base = cam_to_base_many(cam)
        val = float(np.percentile(base[:, 2], PAPER_PCTL))
        z_guess = val
    cache[key] = val
    return val


#: The STATIC paper map built by build_paper_map.py: a 2 mm grid of the sheet's
#: height in the base frame, averaged over many frames with the paper empty.
#: Sampling it instead of re-measuring per frame removes +-3 mm of depth noise
#: from the floor and cannot mistake a white object for the sheet.  It is a
#: snapshot -- rebuild it after the paper moves.
_PAPER_MAP = {"tried": False, "map": None}


def paper_map():
    """The loaded static map, or ``None`` when there is no usable file."""
    if not _PAPER_MAP["tried"]:
        _PAPER_MAP["tried"] = True
        path = HOME / "paper_map.npz"
        try:
            d = np.load(path)
            _PAPER_MAP["map"] = {"z": np.asarray(d["z"], float),
                                 "x0": float(d["x0"]), "y0": float(d["y0"]),
                                 "res": float(d["res"]),
                                 "n": int(d["n"]),
                                 "built_at": str(d["built_at"])}
        except FileNotFoundError:
            pass
        except Exception as exc:                   # noqa: BLE001
            print(f"      paper map unreadable ({type(exc).__name__}: {exc})")
    return _PAPER_MAP["map"]


def paper_map_height(x, y):
    """Paper height from the static map at (x, y), or ``None``.

    Bilinear over the four neighbouring cells; cells with no data are skipped
    rather than poisoning the corners that do have data.
    """
    m = paper_map()
    if m is None:
        return None
    fx = (float(x) - m["x0"]) / m["res"]
    fy = (float(y) - m["y0"]) / m["res"]
    i0, j0 = int(np.floor(fx)), int(np.floor(fy))
    tx, ty = fx - i0, fy - j0
    z = m["z"]
    ny, nx = z.shape
    acc = 0.0
    wsum = 0.0
    for di, dj, w in ((0, 0, (1 - tx) * (1 - ty)), (1, 0, tx * (1 - ty)),
                      (0, 1, (1 - tx) * ty), (1, 1, tx * ty)):
        i, j = i0 + di, j0 + dj
        if not (0 <= i < nx and 0 <= j < ny):
            continue
        v = z[j, i]
        if not np.isfinite(v) or w <= 0.0:
            continue
        acc += w * v
        wsum += w
    if wsum < 0.25:                     # less than a quarter of the cell square
        return None
    return float(acc / wsum)


#: How far THIS frame may raise the paper above the static map.  The map is
#: averaged over many frames and can still be a few millimetres low at one
#: corner (measured: 3.1 mm against the live depth on the frame that scraped
#: the paper), so the live sample may correct UPWARD.  It may not correct
#: downward -- under-estimating the table is what puts the pads through it --
#: and the rise is capped because a white object's top is also "in the paper
#: mask": that once read 18 mm high and lifted a whole grasp off the roll.
PAPER_RAISE_MAX = 0.006


def surface_at(scene, plane, x, y):
    """Paper height for the floor, in the ARM's frame.

    The calibrated plane first (see PAPER_PLANE_A): it is what the arm itself
    measured, it is flat to 0.5 mm, and it does not move.  The depth chain is
    deliberately NOT used here any more -- it sits ~40 mm above the arm's frame
    on this rig, and a 40 mm error in the floor means the pads stop 40 mm above
    the sheet (measured: "lowest pad corner +51.5 mm above the paper").

    Without a calibrated plane the old fallbacks apply: static map -> this
    frame's depth (bounded to map + PAPER_RAISE_MAX) -> fitted plane.
    """
    if PAPER_PLANE_A is not None:
        return PAPER_PLANE_A + PAPER_PLANE_B * float(x) + PAPER_PLANE_C * float(y)
    z_map = paper_map_height(x, y)
    z_live = paper_measured_near(scene, x, y) if scene is not None else None
    if z_map is None:
        if z_live is not None:
            return z_live
        return paper_at(plane, x, y)
    if z_live is None:
        return z_map
    return max(z_map, min(z_live, z_map + PAPER_RAISE_MAX))


def _paper(paper_arg, x, y):
    """``paper_arg`` is either a plane dict or a callable (x, y) -> height."""
    if callable(paper_arg):
        return float(paper_arg(x, y))
    return paper_at(paper_arg, x, y)


def pad_corners(R, yaws, open_mm, pos):
    """The four extreme bottom corners of the two pads, in base coordinates.

    The pads are rigid with the tool, so their flat bottoms tilt with it and
    the LOWEST CORNER is what meets the paper -- not the fingertip the pipeline
    used to protect, and not the pad centre the log used to print.  Each pad's
    bottom face reaches ``PAD_BEYOND_FACE`` past the gripping face and
    ``PAD_HALF_ACROSS`` to either side, so with the tool tilted by ``tilt`` the
    corner sits up to ``0.5*open*|c_z| + 22*|c_z| + 17.2*|a_z|`` below the
    fingertip.  At the 19.9 deg limit that is 6-9 mm -- four to seven
    millimetres more than the 2 mm FINGER_MARGIN the old rule kept.

    Every yaw in ``yaws`` is included, because which one executes is decided
    later by the IK, and all of them have to be safe.
    """
    from scipy.spatial.transform import Rotation as Rot
    t = np.asarray(R, float)[:, 2]
    half = 0.5 * open_mm / 1000.0
    corners = []
    for yaw in yaws:
        Rv = np.asarray(R, float) @ Rot.from_euler("z", yaw).as_matrix()
        c = Rv[:, 1]
        a = np.cross(t, c)
        tip = np.asarray(pos, float) + FINGER_BELOW_GRASP * t
        for s in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                corners.append(tip + s * (half + PAD_BEYOND_FACE) * c
                               + s2 * PAD_HALF_ACROSS * a)
    return np.asarray(corners, float)


def pad_floor_z(R, yaws, open_mm, pos, plane, margin=FINGER_MARGIN):
    """Lowest tool-point z at which no pad corner comes closer than *margin*.

    The paper is a plane, so each corner's requirement is linear in the tool
    point's z and the answer is the maximum over the corners.  The paper is
    sampled at the CORNER's own xy, not under the grasp point: on the measured
    8.5 deg paper that is worth a couple of millimetres either way.

    Returns ``(z_min, worst_corner)`` where ``worst_corner`` is the corner that
    binds, so the log can say where the clearance is smallest.
    """
    corners = pad_corners(R, yaws, open_mm, pos)
    dz = corners[:, 2] - float(pos[2])          # z offset from the tool point
    need = np.array([_paper(plane, c[0], c[1]) + margin - d
                     for c, d in zip(corners, dz)])
    k = int(np.argmax(need))
    z_min = float(need[k])
    worst = corners[k].copy()
    worst[2] = z_min + dz[k]                    # its z once the floor is applied
    return z_min, worst


def pad_clearance(R, yaws, open_mm, pos, plane):
    """(smallest corner clearance, that corner) for a tool point already set."""
    corners = pad_corners(R, yaws, open_mm, pos)
    clear = np.array([c[2] - _paper(plane, c[0], c[1]) for c in corners])
    k = int(np.argmin(clear))
    return float(clear[k]), corners[k]


def _joint_margin(q):
    """Smallest joint-limit margin (rad) and which joint it is.

    The value alone says "the pose is tight"; the joint says WHY, which is what
    decides the fix -- a wrist joint pressed against its limit is an
    orientation problem (tilting the approach would ease it), a shoulder or
    elbow is a reach problem (no orientation helps, move the object).
    """
    margins = [min(float(q[k]) - LIMITS[k][0], LIMITS[k][1] - float(q[k]))
               for k in range(7)]
    k = int(np.argmin(margins))
    return margins[k], k


def _margin_text(val, q, k):
    """``margin 0.02 rad (joint 4 at +0.0175, limit -3.0715..+0.0175)``."""
    return (f"margin {val:.2f} rad (joint {k + 1} at {float(q[k]):+.4f}, "
            f"limit {LIMITS[k][0]:+.4f}..{LIMITS[k][1]:+.4f})")


#: How far an object may have moved and still count as "the one we tried".
#: A failed close can nudge it a few millimetres; 30 mm keeps a nudge inside
#: the same target without swallowing a neighbour.
TARGET_RADIUS = 0.030


def _prefer_target(survivors, target_xy, where="      "):
    """Put the survivors aimed at *target_xy* first; True if any were found.

    The operator's rule (2026-11-18): a retry changes the METHOD, not the
    object.  Every stage re-selects over all objects on the paper, so without
    this the second attempt could walk off to a different object after the
    first failed -- and the log had no way to say which object a method aimed
    at.  Stable sort: within the two groups the stage's own order is kept, and
    when the object is no longer there nothing is lost (all survivors remain).
    """
    if target_xy is None or not survivors:
        return False
    tgt = np.asarray(target_xy, float)[:2]

    def near(s):
        b = s.get("blob")
        if not b:
            return False
        c = np.asarray(b.get("center", [np.nan] * 3), float)
        return bool(np.isfinite(c[0])
                    and float(np.linalg.norm(c[:2] - tgt)) <= TARGET_RADIUS)

    if not any(near(s) for s in survivors):
        print(f"{where}the object at ({tgt[0]:+.3f},{tgt[1]:+.3f}) is not on "
              "the paper any more -- choosing freely")
        return False
    survivors.sort(key=lambda s: not near(s))
    print(f"{where}sticking to the object at ({tgt[0]:+.3f},{tgt[1]:+.3f})")
    return True


#: How far, on its worst joint, a grasp solution may sit from the recorded drop
#: joints.  The transfer is a joint-space move, so this bounds how far any one
#: joint swings while the object is held.  Measured 2026-11-19: a grasp solved
#: with J5 = -155.6 deg (5.3 deg from its stop) needed 154 deg to reach the drop
#: pose, while the same grasp on the other finger-order frame needed ~2 deg.
DROP_MAX_JOINT_RAD = np.radians(90.0)


def _shortlist(survivors, min_xy_m=IK_SHORTLIST_XY_M,
               max_cands=IK_SHORTLIST_MAX):
    """The most distinct candidates in model order, each with ALL its frames.

    Model-ranked candidates are often near duplicates (see IK_SHORTLIST_XY_M),
    and firmware IK is the expensive part of a cycle.  A candidate is dropped
    when its grasp point is within ``min_xy_m`` of one already kept; the two
    FINGER FRAMES of a kept candidate stay together -- they are different
    grasps of the same object and both deserve a try.
    """
    kept_idx, kept_xy = [], []
    for s in survivors:
        if s["idx"] in kept_idx:
            continue
        if all(np.linalg.norm(s["pos"][:2] - p) >= min_xy_m for p in kept_xy):
            kept_idx.append(s["idx"])
            kept_xy.append(np.asarray(s["pos"], float)[:2])
            if len(kept_idx) >= max_cands:
                break
    keep = set(kept_idx)
    return [s for s in survivors if s["idx"] in keep]


def _lift_line_ok(arm, pos, rpy, approach, q_start,
                  clear_m=LIFT_CLEAR_M, samples=4,
                  min_margin=LIFT_LINE_MIN_MARGIN):
    """Is the straight lift from this grasp point solvable all the way up?

    Walks the same vertical line ``move_l`` will drive -- from the grasp point
    to ``approach + clear_m`` above it -- solving IK at a few heights and
    chaining each solution into the next seed, the way the firmware does.
    Returns ``(ok, worst_margin_deg, height_where_worst)``.

    A few extra firmware calls per accepted candidate (~20-40 ms): cheap next
    to losing a whole cycle with the object already between the pads.
    """
    top = float(approach) + float(clear_m)
    seed = list(np.asarray(q_start, float))
    worst, at = np.inf, 0.0
    for frac in np.linspace(1.0 / samples, 1.0, samples):
        dz = top * float(frac)
        try:
            q = np.asarray(arm.ik(tuple(np.r_[np.asarray(pos, float) + [0, 0, dz],
                                            rpy]), q_seed=seed), float)
        except Exception:                 # noqa: BLE001 - no solution is a no
            return False, -90.0, dz
        m, _ = _joint_margin(q)
        if m < worst:
            worst, at = float(m), dz
        seed = list(q)
    return bool(worst >= min_margin), float(np.degrees(worst)), at


def _first_feasible(arm, args, survivors, seed=None, drop_q=None):
    """First survivor whose grasp and 30 mm pre-grasp both solve, firm IK.

    WHICH solution wins when several pass (operator's call, 2026-11-19):

      1. it must clear ``min_margin`` (as before);
      2. no joint may sit more than ``DROP_MAX_JOINT_RAD`` (90 deg) from the
         recorded drop joints, or the transfer swings that joint across most of
         its range while the object is held;
      3. among what is left, the solution CLOSEST TO WHERE THE ARM STANDS NOW.

    Step 2 exists because the margin cannot see travel: the same tool pose can
    be solved with J5 at +0.4 deg or at -155 deg, both with room to spare in
    their own configuration.  Step 3 exists because the same pose can also be
    solved 142 deg apart in J1 depending on the seed, and the branch that
    "looked better" on margin sent the arm the long way round the base into the
    camera mount.

    Returns ``(chosen, why)``; ``why`` describes the best margin seen when
    nothing was good enough, so the caller can report it.
    """
    from scipy.spatial.transform import Rotation as Rot   # noqa: F401
    best_why = ""
    best_val = -1.0
    q_ref = None
    try:
        q_ref = np.asarray(arm.get_state(refresh=True).value.q, float)
    except Exception:  # noqa: BLE001 - fall back to the seed
        q_ref = None
    if q_ref is None and seed is not None:
        q_ref = np.asarray(seed, float)

    def evaluate(s, rpy):
        """(val, why, q, mp_q, approach) for one survivor frame, or None."""
        pose = tuple(np.r_[s["pos"], rpy])
        # The solver is local, so ask it from more than one configuration
        # and keep the branch with the most joint room (see IK_EXTRA_SEEDS).
        found = []
        for sd in ([seed] if seed else []) + [list(e) for e in IK_EXTRA_SEEDS]:
            try:
                qq = np.asarray(arm.ik(pose, q_seed=list(sd)))
            except Exception:  # noqa: BLE001 - IK failures expected
                continue
            mq, kq = _joint_margin(qq)
            ref_d = (float(np.linalg.norm(qq - q_ref))
                     if q_ref is not None else 0.0)
            found.append((mq, ref_d, qq, kq))
        if not found:
            return None
        # Solutions that clear the margin first; among them the one closest to
        # WHERE THE ARM IS NOW (see the docstring), not the one with the most
        # room -- and only when none clears it, the roomiest of all.
        ok = [f for f in found if f[0] >= args.min_margin]
        if ok:
            m, ref_d, q, k_m = min(ok, key=lambda f: (f[1], -f[0]))
        else:
            m, ref_d, q, k_m = max(found, key=lambda f: f[0])
        # A shorter approach costs nothing when the wrist is tight;
        # take the first height that solves.
        mp_best, approach_best = -1.0, APPROACH
        mp_q, mp_k = q, k_m
        for dz in APPROACH_TRIES:
            try:
                qp = np.asarray(arm.ik(tuple(np.r_[s["pos"] + [0, 0, dz], rpy]),
                                       q_seed=list(q)))
            except Exception:  # noqa: BLE001
                continue
            mp, k_p = _joint_margin(qp)
            if mp > mp_best:
                mp_best, approach_best, mp_q, mp_k = mp, dz, qp, k_p
            if mp >= args.min_margin:
                break
        mp = mp_best
        val = min(m, mp)
        if m <= mp:
            why = _margin_text(val, q, k_m)
        else:
            why = _margin_text(val, mp_q, mp_k) + " at the pre-grasp"
        # How far this solution would have to TRAVEL to the recorded drop
        # joints.  The margin cannot see this: the same tool pose can be solved
        # with J5 at +0.4 deg or at -155 deg, and both can have room to spare.
        d_drop = 0.0
        if drop_q is not None:
            d_drop = float(max(np.max(np.abs(q - drop_q)),
                               np.max(np.abs(mp_q - drop_q))))
        return val, why, q, mp_q, approach_best, d_drop

    # Survivors of one candidate are adjacent (model rank order, stable sort),
    # and each candidate owns two frames (see grasp_frames).  Candidates are
    # still taken in the model's own ranking; WITHIN a candidate:
    #   1. the solution must clear min_margin;
    #   2. it must not be further than DROP_MAX_JOINT_RAD from the recorded
    #      drop joints on ANY joint, or else the transfer swings that joint
    #      across most of its range (measured 2026-11-19: a J5 at -155.6 deg
    #      needed 154 deg to reach the drop pose);
    #   3. among what is left, the one closest to where the arm stands now.
    i = 0
    while i < len(survivors):
        idx = survivors[i]["idx"]
        group = []
        while i < len(survivors) and survivors[i]["idx"] == idx:
            group.append(survivors[i])
            i += 1
        passing = []
        for s in group:
            for rpy in s["variants"]:
                got = evaluate(s, rpy)
                if got is None:
                    continue
                val = got[0]
                if val > best_val:
                    best_val, best_why = val, got[1]
                if val >= args.min_margin:
                    passing.append((val, s, rpy, got))
        if passing:
            near = [r for r in passing if r[3][5] <= DROP_MAX_JOINT_RAD]
            if near:
                pick = min(near, key=lambda r: (
                    float(np.linalg.norm(r[3][2] - q_ref)) if q_ref is not None
                    else 0.0, r[3][5], -r[0]))
            else:
                pick = min(passing, key=lambda r: (r[3][5], -r[0]))
                print(f"      WARNING every solution for cand #{idx} needs "
                      f"{np.degrees(pick[3][5]):.0f} deg on one joint to reach "
                      f"the drop joints (cap {np.degrees(DROP_MAX_JOINT_RAD):.0f} "
                      "deg) -- taking the shortest of them")
            s, rpy, got = pick[1], pick[2], pick[3]
            _, _, q, mp_q, approach, _ = got
            # The grasp and the pre-grasp solve -- but can the object be
            # RAISED from here?  Nothing used to check that, and a point close
            # to the workspace edge was graspable and impossible to lift.
            lift_ok, lift_deg, lift_at = _lift_line_ok(arm, s["pos"], rpy,
                                                       approach, mp_q)
            if not lift_ok:
                print(f"      cand #{idx}: lift line has only {lift_deg:+.1f} deg "
                      f"of joint room at +{lift_at*1000:.0f} mm -- next candidate")
                continue
            s["rpy"] = [float(v) for v in rpy]
            s["margin"] = pick[0]
            s["approach"] = approach
            s["q_grasp"] = np.asarray(q, float)
            s["q_pre"] = np.asarray(mp_q, float)
            return s, best_why
    return None, best_why












# --------------------------------------------------------------------------
# Motion
# --------------------------------------------------------------------------
#: True while a motion command is in flight, so Ctrl+C can say whether a
#: motion was running when it arrived.  It is REPORTING ONLY: nothing here
#: disables or emergency-stops the arm (see main's KeyboardInterrupt handler).
#: It stays True when a call raises, which keeps the report honest.
_MOTION = {"active": False}

#: A frame already taken at the DROP pose by place_at_pose(), waiting for the
#: next cycle's capture.  The arm stands at the drop with the paper in clear
#: view (measured 2026-11-23), so the frame can be taken there instead of
#: after the cycle starts -- it takes the 0.5 s capture and the mask work off
#: the block between "the arm stopped" and "it starts again".
_NEXT_SCENE = {"scene": None}


def report_arm_state(arm, why):
    """Print enable/fault state after a rejected command.  REPORTING ONLY.

    ``ERR [01,3]`` is the one code the firmware sends for two different things
    -- "not enabled" and "EMERGENCY latched" -- and the state frame is the only
    way to tell them apart.  Read it at the moment of the rejection: by the
    time a run has ended and a person looks, the latch may have moved.
    """
    try:
        st = arm.get_state(refresh=True).value
        detail = getattr(st, "fault_detail", None)
        extra = f"  fault: {detail}" if detail else ""
        print(f"      ARM STATE after {why}: enabled={st.enabled} "
              f"faulted={st.faulted}{extra}")
    except Exception as exc:                       # noqa: BLE001
        print(f"      ARM STATE after {why}: unreadable "
              f"({type(exc).__name__}: {exc})")


#: How many points of q(s) the synchronous moves are checked at.  The path is
#: a straight line per joint, so 41 points is about 2.5% of the travel per
#: step -- more than enough to catch an endpoint that is already out.
PATH_SAMPLES = 41


def check_joint_path(arm, q_goal, label):
    """Check q(s) = q0 + s*(q1-q0) against LIMITS before a ``movej_sync``.

    ``movej_sync`` drives every joint along that straight line, so an interior
    point can never be outside a limit when both ends are inside.  What the
    sampling is really for is the two ends:

    * the START is the arm's MEASURED joints, which can already sit outside --
      zero-g hand-guiding skips the limit latch, and a previous fault can leave
      an axis past its stop;
    * the TARGET comes from a firmware IK that this file never range-checks
      (``place_at_pose``), and an out-of-range target is the one thing the
      firmware does NOT reject: it truncates it and drives the axis to the end
      of its travel (SDK: "movej 不校验关节限位").  On 2026-11-18 a movej to
      the drop point latched J6 this way mid-carry -- POS_VIOL, 断轴=J6.

    Prints the tightest joint on the path.  Raises when any sample is outside a
    limit, i.e. before anything is sent.
    """
    st = arm.get_state(refresh=True).value
    if st is None or len(st.q) != len(LIMITS):
        print(f"      {label}: path check skipped (no full joint state)")
        return
    q0 = np.asarray(st.q, float)
    q1 = np.asarray(q_goal, float)
    worst, worst_k, worst_s = float("inf"), -1, 0.0
    for s in np.linspace(0.0, 1.0, PATH_SAMPLES):
        q = q0 + s * (q1 - q0)
        for k in range(len(LIMITS)):
            m = min(q[k] - LIMITS[k][0], LIMITS[k][1] - q[k])
            if m < worst:
                worst, worst_k, worst_s = float(m), k, float(s)
    m, k, s = worst, worst_k, worst_s
    where = "at the target" if s >= 0.999 else (
        "at the start" if s <= 0.001 else f"at s={s:.2f}")
    print(f"      {label}: tightest joint on the path is J{k+1} "
          f"({np.degrees(m):+.1f} deg from its limit {where})")
    # ---- the WALL (arm_fk): joint limits say nothing about where the LINKS
    # are.  The wall is the operator's 2026-11-23 definition -- a vertical
    # plane along the sheet's far edge (y = +0.549), one metre tall -- and the
    # camera mount is past it.  The check runs along the same q(s) the firmware
    # will drive, using the URDF chain (0.4 mm against the firmware at home).
    try:
        import arm_fk
        _ok, _note, _worst, _ = arm_fk.check_space_path(q0, q1)
    except Exception as exc:            # noqa: BLE001 - never block on the check
        print(f"      {label}: wall check skipped "
              f"({type(exc).__name__}: {exc})")
    else:
        print(f"      {label}: {_note}")
        if not _ok:
            raise arm_fk.KeepOutViolation(
                f"{label}: the planned joint line brings part of the arm to "
                f"{_worst*1000:+.0f} mm of the wall / the camera mount's face "
                "(the margins are 20 / 30 mm) -- nothing sent")
    if m < 0.0:
        hint = ""
        if where == "at the start" or s <= 0.001:
            hint = (".  The arm is ALREADY outside -- zero-g hand-guiding can "
                    "park it there and then every move is refused.  Run "
                    "recover_joint_limits.py (read-only) and --fix to push it "
                    "back inside")
        raise RuntimeError(
            f"{label}: joint {k+1} would go {abs(np.degrees(m)):.1f} deg "
            f"OUTSIDE its limit ({LIMITS[k][0]:+.4f}..{LIMITS[k][1]:+.4f}) "
            f"{where} -- nothing sent.  The firmware would truncate the target "
            f"and drive the axis to its stop{hint}")
    if m < 0.10:
        print(f"      WARNING J{k+1} passes within {np.degrees(m):.1f} deg of "
              "its limit -- a stall or a tracking error there latches that axis")


def clamp_start_pose(arm, max_deg=2.0, speed=0.15):
    """Push a joint that is parked just outside its limit back inside.

    WHY (measured twice, 2026-11-26 and 11-27): zero-g hand-guiding -- the
    calibration touches, the mount-face measurement, then moving the sheet and
    the objects by hand -- skips the firmware's limit latch, so the operator can
    leave J2 resting a tenth of a degree PAST its stop.  ``check_joint_path``
    looks at the START pose, so from there EVERY move is refused ("joint 2
    would go 0.1 deg OUTSIDE its limit ... at the start") and the run dies
    before it does anything.

    The escape is the same one recover_joint_limits.py offers, applied
    automatically: move each offending joint 1.5 deg back inside its limit and
    leave the other six exactly where they are.  Deliberately narrow -- it only
    fires when the overshoot is at most *max_deg*; anything bigger is a fault,
    not a hand-parking, and is left for a human.

    Returns the list of joints it moved (empty when nothing was needed).
    """
    try:
        st = arm.get_state(refresh=True).value
    except Exception:                    # noqa: BLE001 - a read must not block
        return []
    if st is None or len(st.q) != len(LIMITS):
        return []
    q = np.asarray(st.q, float)
    over = [k for k in range(len(LIMITS))
            if q[k] < LIMITS[k][0] or q[k] > LIMITS[k][1]]
    if not over:
        return []
    worst = max(max(LIMITS[k][0] - q[k], q[k] - LIMITS[k][1]) for k in over)
    if np.degrees(worst) > max_deg:
        print(f"      a joint is {np.degrees(worst):.1f} deg outside its limit "
              f"-- too far to fix automatically; run recover_joint_limits.py")
        return []
    target = q.copy()
    margin = np.radians(1.5)
    for k in over:
        lo, hi = LIMITS[k]
        target[k] = float(np.clip(q[k], lo + margin, hi - margin))
    moved = np.degrees(np.abs(target - q)).max()
    print(f"      parked outside a limit ("
          + ", ".join(f"J{k + 1}" for k in over)
          + f") -- nudging it {moved:.2f} deg back inside before moving")
    try:
        arm.movej_sync([float(v) for v in target], speed=speed)
    except Exception as exc:             # noqa: BLE001 - the caller will see
        print(f"      the nudge failed ({type(exc).__name__}: {exc})")
        return []
    time.sleep(0.2)
    return over


def move_joint(arm, q_goal, speed, label):
    """``movej_sync`` with the path range-checked first, tracked for Ctrl+C.

    Synchronous, not the default per-axis ``movej``: all seven joints follow
    one path scalar, so the arm travels the joint-space line q(s), that line
    can be checked (check_joint_path) before anything is sent, and it is the
    SAME line every time.  Use this for the legs whose point is the
    reorientation itself -- home, the pre-grasp and the drop point all sit
    75-160 deg apart in tool orientation.
    """
    from litearm.errors import LiteArmError
    _t0 = time.monotonic()
    _MOTION["active"] = True
    try:
        clamp_start_pose(arm)            # a hand-parked joint stops every move
        check_joint_path(arm, q_goal, label)
        arm.movej_sync([float(v) for v in q_goal], speed=speed)
    except LiteArmError as exc:
        report_arm_state(arm, f"{label} rejected ({exc})")
        raise
    finally:
        _MOTION["active"] = False
        _mark(f"运动(movej):{label}", time.monotonic() - _t0)


#: How far from the home joints a "moving home" move may stop and still count
#: as home.  0.05 rad = 2.9 deg.
#:
#: Why this exists (measured 2026-11-26, read-only state dump): at the home
#: posture the tool is horizontal and the wrist carries it, so **J6 settles
#: ~1.85 deg short** of the commanded angle.  The SDK's default ``q_tol`` is
#: 0.03 rad (1.72 deg), so ``_arrive()`` never sees ``arrive_frames``
#: consecutive frames inside tolerance and raises ``MotionTimeoutError`` after
#: the whole budget -- with the arm already standing on the target (all other
#: joints were within 0.35 deg).  Observed both ways on the rig: one run
#: arrived in 0.80 s, the next burned 15.0 s and aborted the start-up.
#:
#: Scoped to home ON PURPOSE.  Every other move keeps the strict tolerance;
#: a 2 deg difference at home costs nothing because every later move is an
#: absolute joint target solved from the measured state.
HOME_ARRIVE_SLACK_RAD = 0.05


def move_home(arm, home_q, speed):
    """``movej_sync`` home -- see move_joint for why it is not ``movej``.

    The arrival tolerance is widened for this move only (HOME_ARRIVE_SLACK_RAD)
    and restored afterwards, so the settle error on J6 cannot burn the timeout.
    """
    old = float(getattr(arm, "q_tol", 0.03))
    _t = time.monotonic()
    try:
        arm.q_tol = max(old, HOME_ARRIVE_SLACK_RAD)
        move_joint(arm, home_q, speed, "moving home")
    finally:
        arm.q_tol = old
        _HOME_DUR["s"] = time.monotonic() - _t
    # Say so when home was taken on the slack rather than on the strict
    # tolerance -- otherwise the log would look like a perfect arrival.
    try:
        q = np.asarray(arm.get_state(refresh=True).value.q, float)
        off = float(np.max(np.abs(q - np.asarray(home_q, float))))
        if off > old:
            print(f"      回 Home: 最大偏差 {np.degrees(off):.2f}° "
                  f"(SDK 默认容差 {np.degrees(old):.2f}°) -- "
                  "已在容差内，按 home 处理")
    except Exception:  # noqa: BLE001 - a read must never fail the move
        pass


def retreat_home(arm, home_q, speed, label="moving home"):
    """Go home; when the mount guard refuses, lower the tool and try again.

    WHY (measured 2026-11-26): the LIFT is a Cartesian move and only its TOOL
    point is checked, while a joint move checks every link.  A grasp at
    y=+0.399 lifted 100 mm therefore parked the wrist at z=0.354, where it sat
    24 mm from the camera-mount face (margin 30).  From there the J1 swing to
    the drop AND the way home were both refused -- the arm was holding the
    object with no legal move at all, and the cycle had to be abandoned with
    the object still in the jaws.

    Lowering the tool is legal (the same tool-line check ignores the links) and
    every 10 mm down buys ~3 mm against that leaning face: 60 mm took the same
    pose from +24 to +42 mm.  So: try home; if refused, drop the tool 60 mm
    straight down and try again; then 120 mm.

    Returns True when the arm is home.  Never disables, never e-stops.
    """
    import arm_fk
    try:
        move_home(arm, home_q, speed)
        return True
    except (arm_fk.KeepOutViolation, RuntimeError) as exc:
        print(f"      {label} refused from here "
              f"({type(exc).__name__}: {exc})")
    tool = np.asarray(arm.get_tool_tcp().value[:6], float)
    # 180 mm as the last rung: measured 2026-11-27, a grasp at the frame's
    # corner (0.181, 0.413) left the wrist 8 mm from the face after the lift;
    # 60 mm down took that to 26 mm -- still short of the 30 -- and the 120 mm
    # rung was refused because the tool was already at z 0.139 and the floor
    # below was 0.10.  The tips hang 15.8 mm under the tool point, so a tool at
    # TABLE_Z + 0.05 still clears the paper.
    for drop in (0.06, 0.12, 0.18):
        target = tool.copy()
        target[2] = tool[2] - drop
        if target[2] < TABLE_Z + 0.05:
            print(f"      cannot lower {drop*1000:.0f} mm -- the tool is "
                  f"already at z {tool[2]:+.3f}")
            continue
        print(f"      lowering the tool {drop*1000:.0f} mm straight down to "
              f"get clear of the mount face, then trying home again")
        try:
            move_cart(arm, target, speed, f"lower {drop*1000:.0f} mm")
        except Exception as exc:        # noqa: BLE001 - try the next rung
            print(f"      lowering refused too ({type(exc).__name__}: {exc})")
            continue
        try:
            move_home(arm, home_q, speed)
            return True
        except (arm_fk.KeepOutViolation, RuntimeError) as exc:
            print(f"      still refused after lowering "
                  f"({type(exc).__name__}: {exc})")
    # Lowering cannot help when the tool is already near the paper.  Pull it
    # back over the MIDDLE of the sheet at its own height instead: the face is
    # behind the grasp area, so the further the tool is from it, the more room
    # the links have.  The tool-line check covers this move.
    centre = np.asarray(GRASP_FRAMES[0], float).mean(axis=0)
    back = tool.copy()
    back[0], back[1] = float(centre[0]), float(centre[1])
    if float(np.linalg.norm(back[:2] - tool[:2])) > 0.03:
        print(f"      retracting the tool to the middle of the sheet "
              f"({back[0]:+.3f},{back[1]:+.3f}) at z {back[2]:+.3f}, then "
              "trying home again")
        try:
            move_cart(arm, back, speed, "retract to the sheet centre")
        except Exception as exc:        # noqa: BLE001 - give up quietly
            print(f"      retract refused ({type(exc).__name__}: {exc})")
        else:
            try:
                move_home(arm, home_q, speed)
                return True
            except (arm_fk.KeepOutViolation, RuntimeError) as exc:
                print(f"      still refused after the retract "
                      f"({type(exc).__name__}: {exc})")
    return False


def move_cart(arm, pose, speed, label):
    """``move_l`` that survives the SDK's reply-queue desync.

    Symptom: ``收到 0x4E ... 但队列为空 —— 应答比请求多``.  The SDK's own
    contract calls this "the pairing model and the firmware are out of step"
    and says no caller can decide what it means, so the only supported reset
    is a new session.  ``reconnect()`` rebuilds the pairing state; the firmware
    keeps its pose and its enable state across it.  Re-sending the same
    ``move_l`` is safe -- a straight-line move is defined from wherever the arm
    actually is, and the SDK prints the pose it starts from.
    """
    from litearm.errors import CartReplyLostError, LiteArmError
    # The WALL, for the tool point only: a Cartesian move has no joint samples
    # (one firmware IK per sample would cost seconds), so the LINKS are not
    # checked here -- check_joint_path covers every joint move.  This catches
    # the obvious case, a straight line that drives the tool past the wall.
    try:
        import arm_fk
    except Exception as exc:            # noqa: BLE001 - the wall is a guard, not a gate
        print(f"      wall check unavailable ({type(exc).__name__}: {exc})")
        arm_fk = None
    if arm_fk is not None:
        try:
            cur = np.asarray(arm.get_tool_tcp().value[:6], float)
            _ok, _note, _w, _ = arm_fk.check_tool_line(cur, pose)
            print(f"      {label}: {_note}")
            if not _ok:
                raise arm_fk.KeepOutViolation(
                    f"{label}: the tool line goes {abs(_w)*1000:.0f} mm past "
                    "the wall -- nothing sent")
        except arm_fk.KeepOutViolation:
            raise
        except Exception as exc:        # noqa: BLE001 - a read is not vital
            print(f"      {label}: wall check skipped "
                  f"({type(exc).__name__}: {exc})")
    _MOTION["active"] = True
    for attempt in (1, 2):
        _mt = time.monotonic()
        try:
            plan = arm.move_l(tuple(pose), speed=speed)
            _MOTION["active"] = False
            _mark(f"运动(move_l):{label}", time.monotonic() - _mt)
            return plan
        except LiteArmError as exc:
            _mark(f"运动(move_l) 失败:{label}", time.monotonic() - _mt)
            desync = "应答比请求多" in str(exc)
            lost = isinstance(exc, CartReplyLostError)
            if attempt == 2 or not (desync or lost):
                report_arm_state(arm, f"{label} rejected (attempt {attempt})")
                raise
            why = "reply desync" if desync else "reply lost (outcome unknown)"
            print(f"      {label}: {why} -- reconnecting and re-sending")
            report_arm_state(arm, f"{label} failed ({exc})")
            arm.reconnect()
            try:
                arm.enable()
            except Exception as e2:  # noqa: BLE001 - already enabled is fine
                print(f"        enable after reconnect: {type(e2).__name__}: {e2}")
            arm.set_tcp_offset(xyz=(0.0, 0.0, TCP_GRASP_CENTRE))
            tcp = arm.get_tool_tcp().value
            print(f"        reconnected, tool at {np.round(np.asarray(tcp[:3]), 4)}")


def gripper_line(arm):
    """Flange and finger-tip positions in the base frame (arm at rest)."""
    arm.set_tcp_offset(xyz=(0.0, 0.0, 0.0))
    flange = np.asarray(arm.get_tcp().value[:3], dtype=float)
    arm.set_tcp_offset(xyz=(0.0, 0.0, TOOL_LENGTH))
    tip = np.asarray(arm.get_tool_tcp().value[:3], dtype=float)
    arm.set_tcp_offset(xyz=(0.0, 0.0, TCP_GRASP_CENTRE))
    return {"flange": flange, "tip": tip}


def setup_gripper(args):
    """Connect, calibrate, enable and open the LiteGrip once per session."""
    try:
        # The latest SDK first: its open()/close() are position ramps (the
        # 0.29+ API dropped force_n from them), which is what the release needs.
        # The older checkout stays as a fallback so this does not become a
        # single point of failure.
        # $LITEGRIP_SRC wins if set; otherwise the newest checkout found in
        # litearm_paths.litegrip_src().  Resolved there, not hardcoded here.
        _p = litegrip_src()
        if _p is not None and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
        from litegrip_compat import LiteGrip
        grip = LiteGrip(channel=args.can_channel, can_id=args.can_id)
        grip.connect()
        # Without a calibration the SDK cannot tell which way is "open":
        # pos_closed_rad / pos_open_rad stay at placeholder defaults and
        # open()/grasp() refuse.  The shipped factory file declares can0
        # and the normal (forward) mount, which is what Studio reports.
        grip.load_calibration()
        # open() must not press the mechanical stop: see WORK_STROKE_MM.  The
        # shipped file says 80 mm, which is the full travel on this unit.
        travel_mm = abs(float(grip.config.pos_open_rad)
                        - float(grip.config.pos_closed_rad)) \
            * float(grip.config.rad_to_mm)
        grip.config.work_stroke_mm = WORK_STROKE_MM
        # The calibration's travel is not the real one: it reads 86 mm while
        # the jaws physically stop at ~80.8 mm, so a target taken from it can
        # sit on the mechanical stop.  Report the clearance against the
        # MEASURED reach, which is what actually stops the jaws.
        measured_max = 2 * OPEN_HALF_WIDTH * 1000.0
        print(f"      open() stops at {WORK_STROKE_MM:.0f} mm "
              f"({measured_max - WORK_STROKE_MM:.1f} mm clear of the measured "
              f"{measured_max:.0f} mm reach; calibration claims "
              f"{travel_mm:.1f} mm)")
        grip.enable()          # open()/grasp() also refuse while disabled
        # Two jaw speeds, because the two ramps end differently: an OPEN ends
        # in free air and can run at the torque budget, a GRASP ends with the
        # pads on the object and must not arrive fast.  MotionConfig drives
        # open/close; grasp() has no speed argument, so grasp_speed_mm_s is its
        # only knob.
        grip.actions.config.speed_mm_s = OPEN_SPEED_MM_S
        grip.actions.config.grasp_speed_mm_s = GRIP_SPEED_MM_S
        print(f"      jaw speed {OPEN_SPEED_MM_S:.0f} mm/s open/close, "
              f"{GRIP_SPEED_MM_S:.0f} mm/s grasp")
        open_wide(grip)
        # open() is blocking, but confirm the jaws really reached the
        # stroke instead of trusting the return value.
        pos_mm = wait_open(grip, args.open_mm)
        print(f"      gripper calibrated+enabled, opening {pos_mm:.1f} mm "
              f"(target {args.open_mm:.0f})")
        if pos_mm < args.open_mm - 5:
            print("      WARNING: the jaws did not reach the requested opening")
        return grip
    except Exception as exc:  # noqa: BLE001
        print(f"      gripper unavailable: {type(exc).__name__}: {exc}")
        return None


def set_opening(grip, want_mm, speed=OPEN_SPEED_MM_S):
    """Drive the jaws to an arbitrary aperture (mm), without running to a stop.

    ``open()`` always ends on the mechanical limit; this lets the jaws park at
    any aperture between closed and open instead.  ``ramp_to`` is the SDK's
    positional move; the rad conversion is the gripper's own calibration,
    where ``pos_closed_rad`` reads 0 mm and ``rad_to_mm`` scales the joint.
    """
    cfg = grip.config
    lo, hi = sorted((float(cfg.pos_open_rad), float(cfg.pos_closed_rad)))
    rad = float(cfg.pos_closed_rad) - max(0.0, float(want_mm)) / float(cfg.rad_to_mm)
    _t = time.monotonic()
    res = grip.actions.ramp_to(float(np.clip(rad, lo, hi)), speed_mm_s=speed)
    _mark(f"夹爪 ramp_to {want_mm:.0f}mm", time.monotonic() - _t)
    got = float(grip.get_position())
    # The interesting number is the COMMAND's last position next to the
    # measured one: a command that reached 74 with the jaws at 21 means the
    # pads were mechanically blocked; a command that stopped short means the
    # ramp itself gave up.
    cmd_mm = (float(cfg.pos_closed_rad)
              - float(getattr(res, "final_cmd_rad", float("nan")))
              ) * float(cfg.rad_to_mm)
    print(f"      jaws set to {want_mm:.0f} mm -> {got:.1f} mm  "
          f"(command ended at {cmd_mm:.1f} mm, "
          f"ok={getattr(res, 'ok', '?')} "
          f"reached={getattr(res, 'reached', '?')} "
          f"stalled={getattr(res, 'stalled', '?')} "
          f"released={getattr(res, 'released', '?')} "
          f"steps={getattr(res, 'steps', '?')})")
    return got


def open_wide(grip, want_mm=WORK_STROKE_MM):
    """Open the jaws with the SDK's ``open()``.

    In the current SDK that is a POSITION RAMP (velocity feed-forward, one MIT
    frame per ``frame_interval``) toward the work stroke -- it no longer takes a
    force budget at all.  Every frame's command is capped at the calibrated
    travel and, within ``press_zone_mm`` of the limit, the lead is narrowed to
    ``stop_lead_mm``, so even a move that ends on the stop is bounded.  With
    ``work_stroke_mm`` set (74 mm here) it is a plain move to that position and
    ``ok`` is ``reached and not stalled``.

    The pipeline used to build this by hand (a local MIT-frame loop) because the
    older SDK's ``open()`` was a constant-force push that stick-slipped against
    the gearbox's friction.  The SDK now ships the ramp, so that scaffolding is
    gone.
    """
    # The start reading is taken AFTER the re-arm below, not here: on
    # 2026-11-28 this line printed "52.6 -> 74.0" while the SDK's own next read
    # showed the jaws at -1.0 mm (shut) -- the cache had not been updated since
    # the last carry sample, and the misleading number hid that the object had
    # already dropped.  enable() makes the motor speak, so the fresh value
    # exists only after it.
    # Clear what the previous grasp left on the drive before ramping open.
    #
    # The hold phase ends on a PURE TORQUE frame (kp=kd=0, ~1 N.m at a 10 N
    # grasp) and that frame stays latched; the ramp's first frames command only
    # a fraction of a millimetre of lead, i.e. less torque than the residue, so
    # the jaws do not move, the stall detector fires inside its 0.25 s window
    # and open() returns with the jaws still at the object's width -- measured:
    # "open(): 21.2 -> 21.0 mm".  One zero-torque frame (the motor stays
    # enabled) lets the very first ramp frame move them.
    # A zero-torque frame is NOT enough: measured after grasp(10 N) the jaws sat
    # at 0.5 mm and nothing moved them -- ramp_to stalled at -0.6 mm,
    # stop()+ramp_to at -0.9, open() at 0.2 -- while the same open() before any
    # grasp went 3.9 -> 74.0.  One disable()/enable() makes every following open
    # reach 74.0 (three cycles in a row, measured).  It also lets go of whatever
    # the jaws were holding, which is what a release at the drop point wants.
    _t_arm = time.monotonic()
    try:
        grip.disable()
        grip.enable()
    except Exception as exc:  # noqa: BLE001 - never block a release on this
        print(f"      (pre-open re-arm failed: {type(exc).__name__}: {exc})")
    _mark("夹爪 disable/enable", time.monotonic() - _t_arm)
    before, before_fresh, before_age = jaw_sample(grip)
    _t = time.monotonic()
    res = grip.open()
    _mark(f"夹爪 open() -> {want_mm:.0f}mm", time.monotonic() - _t)
    got, got_fresh, got_age = jaw_sample(grip)
    ok = getattr(res, "ok", None)
    print(f"      open(): {before:.1f} -> {got:.1f} mm "
          f"(work stroke {want_mm:.0f}, ok={ok}, "
          f"reached={getattr(res, 'reached', '?')}, "
          f"stalled={getattr(res, 'stalled', '?')})"
          + ("" if before_fresh else "  [start reading was stale]"))
    return got


def wait_open(grip, target_mm, timeout_s=3.0):
    t0 = time.time()
    pos = grip.get_position()
    while time.time() - t0 < timeout_s:
        pos = grip.get_position()
        if pos >= target_mm - 2.0:
            break
        time.sleep(0.05)
    _mark(f"夹爪等待到位 ({pos:.1f}mm)", time.time() - t0)
    return pos


def step_gate(args, msg):
    """``--step``: stop here and wait for Enter before the next phase.

    Testing aid for the placement: the operator watches each phase arrive
    before the next one starts.  Ctrl+C aborts; a closed stdin (run under a
    script) is treated as "go", so the flag cannot hang an unattended run.
    """
    if not getattr(args, "step", False):
        return
    try:
        input(f"      [step] {msg}\n      press Enter for the next step "
              "(Ctrl+C aborts) ...")
    except EOFError:
        print("      (no stdin -- continuing)")


#: Fraction of each quad kept away from the edges when sampling a drop point
#: (keeps away from the tape and the shared middle line).
DROP_EDGE_FRAC = 0.20
_RNG = np.random.default_rng()


#: Clearance ladder tried in order as the box fills: 70 mm is the ideal
#: (open jaws + object half-width), but a nearly full box can only offer
#: less.  Refusing outright is worse than a tighter gap, so each rung is
#: tried with fresh samples before moving on.
#: Clearance ladder for the random release spot, in metres, tried in order.
#:
#: Raised on 2026-11-26 (was 70/60/50/40/30 mm): the distance is measured to
#: the blob CENTRE, so a wide object keeps only part of it as a real gap.  The
#: floor stays at the old 30 mm so a crowded sheet still gets a spot.
DROP_CLEARANCES = (0.100, 0.080, 0.060, 0.040, 0.030)

#: Minimum distance from the release spot to the EDGE of any object, in
#: metres.  40 mm (operator's call, 2026-11-27; was 30): a 40 mm object then
#: blocks roughly a 120 x 120 mm square.  Everything below is a LADDER with a
#: fallback, so a crowded sheet degrades instead of failing.
DROP_EDGE_M = 0.040

#: How close the carried object's EDGE may come to the marked grasp
#: boundary, in metres.  40 mm (operator's call, 2026-11-27; was 15, and the
#: separate edge_clearance.py checker uses the same number).  Separate from
#: DROP_EDGE_M above on purpose: that one is object-to-object, this one is
#: object-to-frame.
DROP_BOUNDARY_M = 0.040

#: How far inside the marked area's x extremes the release spot must stay, in
#: metres (operator's call, 2026-11-26).  A release on the rim puts the object
#: where it rolls off the sheet.  Applied to BOTH x extremes: in this camera's
#: frame a larger base x is the image LEFT, so a one-sided rule would move the
#: spot the wrong way if the side were guessed wrong.
DROP_EDGE_X_M = 0.030


def _inset_quad(q, d):
    """Shrink a convex quad by *d* metres (parallel offset of each edge)."""
    q = np.asarray(q, float)
    c = q.mean(axis=0)
    n = len(q)
    lines = []
    for i in range(n):
        a, b = q[i], q[(i + 1) % n]
        e = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-e[1], e[0]])
        if np.dot(nrm, c - a) < 0:
            nrm = -nrm
        lines.append((a + nrm * d, e))
    out = []
    for i in range(n):
        p1, e1 = lines[i - 1]
        p2, e2 = lines[i]
        A = np.array([[e1[0], -e2[0]], [e1[1], -e2[1]]])
        t = np.linalg.solve(A, p2 - p1)[0]
        out.append(p1 + t * e1)
    return np.array(out)


def _inside_quad(q, p):
    """Point-in-convex-quad, same sign test as in_grasp_frame()."""
    sign = 0
    n = len(q)
    for i in range(n):
        a, b = q[i], q[(i + 1) % n]
        cr = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        s = 1 if cr > 0 else -1
        if sign == 0:
            sign = s
        elif s != sign:
            return False
    return True


def choose_drop_xy(scene, clearances=DROP_CLEARANCES, edge=DROP_EDGE_FRAC,
                   tries=200, which=None, edge_m=DROP_EDGE_M,
                   obj_radius=0.0, boundary_m=DROP_BOUNDARY_M):
    """A random free point inside one of the two grasp quads.

    TWO distance rules, both must pass:

      * ``edge_m`` -- the spot must be at least this far from the EDGE of every
        object, measured in the base frame against the object outlines
        (``scene["outline_xy"]``, see _object_outline), PLUS the carried
        object's own half-width: the spot is its centre at release, so the
        gap that matters is edge to edge, not centre to edge;
      * ``clearances`` -- the old ladder, distance to blob CENTRES, tried
        100 -> 30 mm.  Kept as a coarse filter.

    ONE MORE rule since 2026-11-26 (operator): the OBJECT'S EDGE, not its
    centre, has to stay ``edge_m`` from the marked boundary.  ``obj_radius``
    is half the carried object's footprint, so the spot is drawn from the quad
    inset by ``edge_m + obj_radius``; the centre-only margins that were here
    before (a 20 % bilinear inset and DROP_EDGE_X_M on x) let a 100 mm object
    hang over the tape.

    Returns ``(xy, nearest_centre_m, clearance_used, nearest_edge_m)`` or
    ``(None, best_centre, None, best_edge)`` when nothing free was found.
    """
    from scipy.spatial import cKDTree
    blobs = []
    if scene:
        for b in scene.get("blobs") or ():
            if b.get("area", 0) > MAX_ROI_BLOB_AREA:
                continue
            c = np.asarray(b["center"], float)
            if in_grasp_frame(scene, c, which):
                blobs.append(c)
    outline = (scene or {}).get("outline_xy")
    tree = (cKDTree(np.asarray(outline, float))
            if outline is not None and len(outline) else None)

    _quads = [np.asarray(q, float) for q in GRASP_FRAMES]
    # The boundary margin: the object's own half-width on top of
    # DROP_BOUNDARY_M (15 mm), NOT on top of the object-to-object edge_m.
    margin = float(boundary_m) + max(0.0, float(obj_radius))
    _inner = [_inset_quad(q, margin) for q in _quads]
    best, best_edge = -1.0, -1.0
    for clearance in clearances:
        for _ in range(int(tries)):
            idx = (int(which) if which is not None
                   else int(_RNG.integers(len(GRASP_FRAMES))))
            q = np.asarray(GRASP_FRAMES[idx], float)
            s_ = _RNG.uniform(0.0, 1.0)
            t_ = _RNG.uniform(0.0, 1.0)
            p = ((1 - s_) * (1 - t_) * q[0] + s_ * (1 - t_) * q[1]
                 + s_ * t_ * q[2] + (1 - s_) * t_ * q[3])
            if not _inside_quad(_inner[idx], p):
                continue
            d_edge = (float(tree.query(p[:2])[0]) if tree is not None
                      else float("inf"))
            best_edge = max(best_edge, d_edge)
            # The distance is measured from the RELEASE POINT, I.e. from the
            # centre of the object being put down -- so without adding the
            # object's own half-width here, two 60 mm objects end up 40 mm
            # apart centre-to-edge, i.e. about 10 mm edge to edge.  Operator's
            # report, 2026-11-27: "why are the randomly placed objects so
            # close together".  Same idea as the boundary rule below.
            if d_edge < edge_m + max(0.0, float(obj_radius)):
                continue
            d = (min(float(np.linalg.norm(p[:2] - c[:2])) for c in blobs)
                 if blobs else 1.0)
            if d >= clearance:
                return p[:2].copy(), d, clearance, d_edge
            best = max(best, d)
    return None, best, None, best_edge


class _SkipLift(Exception):
    """place_at_pose(): the object is already lifted clear of the table."""


def place_at_pose(arm, grip, args, drop_pose, drop_q=None,
                 pre_pose=None, pre_q=None, home_q=None, scene=None,
                 drop_quad=None, client=None, pre_lifted=False,
                 obj_radius=0.0):
    """Carry the held object to the drop point, HOLD, bring it back, release.

    OPERATOR'S CALL (2026-11-24): the jaws do NOT open at the drop any more.
    The object is carried there and held still for PLACE_HOLD_S with the jaws
    closed.  Then the arm goes STRAIGHT to a random free spot inside one of
    the two grasp quads -- at the PRE-GRASP HEIGHT and in the pre-grasp
    (vertical) orientation -- and releases there, so the object falls back
    onto the paper; finally the arm goes home.  The old "open at the drop and
    take the next frame beside it" logic is gone with it -- the next cycle
    captures a fresh frame at home.

    The drop is whatever pose the operator hand-parked in place_pose.json: its
    joints are used AS RECORDED (``drop_q``), never re-solved.  The drop point
    does not move, so neither does its joint vector -- and that is what makes
    the transfer repeatable instead of a lottery on the IK's branch.

    Operator's call (2026-11-19): **J1 moves first, on its own, and nothing
    else starts until it has stopped**.

        1. lift clear               (Cartesian, orientation unchanged)
        2. J1 ONLY                  (every other joint frozen: the arm turns
                                     like a turntable, tool on an arc of
                                     CONSTANT radius and CONSTANT height, so
                                     the object is not shaken at all)
        3. the other six joints     (movej_sync to the recorded drop joints,
                                     path-checked before it is sent)
        4. open, and return home in joint space.

    Nothing here goes through the Cartesian planner or through IK.  Measured
    on 2026-11-19: move_l refused two of these moves outright ("路点 IK 无解或
    解跳变") because the lift had left a wrist joint 4-21 deg from its stop,
    and the per-cycle IK solve once picked a J1=+100 deg branch whose swing
    went the long way round the base into the camera mount.  The parked pose
    itself has 0.64 rad of margin, every vertical solution at that point only
    0.01-0.21 (J7 within ~5 deg of its stop) -- so the release keeps the parked
    orientation, and "vertical" stays a rule for GRASPING only.
    """
    x, y, z = (float(v) for v in drop_pose[:3])
    print(f"      drop point (tool xy) ({x:+.3f},{y:+.3f})  height {z:+.3f}")
    # Everything below can shake the object out of a shallow grip, so the jaw
    # opening is sampled throughout the carry (JawWatch).
    # stream_tau: keeps the grasp torque alive AND makes the motor answer every
    # tick.  Without it the bus goes quiet after grasp() and the reading lags --
    # measured 2026-11-28 on the bench: the same pull-out read 27.5 mm (frozen)
    # on 0xCC and collapsed to -2.3 mm on this stream.
    watch = (JawWatch(grip, stream_tau_nm=hold_tau_nm(grip, args.force)).start()
             if grip is not None else None)
    vision, drop_scene = None, None

    def _abort_if_lost(where):
        """The object is gone: open, go home, retry -- do NOT finish the trip.

        Operator's rule (2026-11-28).  Before this, a loss detected mid-carry
        was only reported at the end: the arm kept going to the drop point,
        spent the hold and the move to the spot, and "placed" nothing.  Every
        leg now ends with this check, so the cycle stops where the loss
        happened and the next pick can start.
        """
        if watch is None or watch.lost_at_s is None:
            return False
        low_mm, lost_at = watch.stop()
        print(f"      LOST IN TRANSIT during {where}: the jaws closed to "
              f"{low_mm:.1f} mm ({lost_at:.1f} s into the carry)")
        print("      ABORTING the carry: opening the jaws where the arm stands "
              "and returning home for the next pick")
        open_wide(grip)
        if vision is not None:
            _finish_drop_vision(*vision)
        if home_q is not None:
            move_home(arm, home_q, args.speed_joint)
        return True

    try:
        if pre_lifted:
            # grasp_and_place() already did the whole rise in one move.
            print("      already lifted clear on the grasp side -- no second lift")
            raise _SkipLift
        now = np.asarray(arm.get_tool_tcp().value[:6], float)
        lift = now.copy()
        lift[2] += 0.10
        print("      lifting clear before turning")
        # Joint space first: over 100 mm the Cartesian S-curve spends most of
        # its time accelerating and stopping, while the joint travel is small.
        # The raised pose needs one firmware IK; if that refuses (the wrist
        # near its stop is the known case) the Cartesian lift is still there.
        q_lift = None
        try:
            q_seed_now = np.asarray(arm.get_state(refresh=True).value.q, float)
            q_lift = np.asarray(arm.ik(tuple(lift), q_seed=list(q_seed_now)),
                                float)
        except Exception as exc:        # noqa: BLE001 - fall back below
            print(f"      (lift IK refused: {type(exc).__name__}: {exc}) "
                  "-- Cartesian lift")
        if q_lift is not None:
            move_joint(arm, q_lift, args.speed_place, "lift")
        else:
            move_cart(arm, lift, args.speed_place, "lift")
    except _SkipLift:
        pass
    except Exception as exc:  # noqa: BLE001 - the move below will complain
        print(f"      lift skipped ({type(exc).__name__}: {exc})")
    # ---- 2. the drop joints are FIXED, not solved ------------------------
    # The drop point never moves, so its joint vector does not have to be
    # solved every cycle.  It comes straight from place_pose.json -- the
    # configuration the operator hand-parked the arm in -- and handing it to
    # the arm as a constant removes the whole IK branch lottery:
    #
    #   * measured 2026-11-19: the parked pose has 0.64 rad of joint margin,
    #     while EVERY vertical solution at the same point (eight yaws, release
    #     height 0.14 m) had 0.01-0.21 rad, all of them limited by J7 within
    #     ~5 deg of its stop.  A vertical RELEASE is the wrong pose; the
    #     vertical rule is about GRASPING, and it stays there.
    #   * the same day, solving it per cycle picked a J1=+100 deg branch whose
    #     swing went the long way round the base and put the arm into the
    #     camera mount, then faulted J7 (POS_VIOL).
    #
    # Execution keeps the operator's rule: J1 moves first, on its own, and
    # nothing else starts until it has stopped.
    if drop_q is None:
        print("      place_pose.json carries no q_rad -- the drop joints are "
              "unknown, so the object stays in the gripper")
        return False
    q_goal = np.asarray(drop_q, float)
    q_now = np.asarray(arm.get_state(refresh=True).value.q, float)
    tool_now = np.asarray(arm.get_tool_tcp().value[:6], float)
    m_goal, k_goal = _joint_margin(q_goal)
    swing = abs(np.arctan2(np.sin(q_goal[0] - q_now[0]),
                           np.cos(q_goal[0] - q_now[0])))
    print(f"      drop joints from place_pose.json: margin {m_goal:.2f} rad "
          f"(J{k_goal+1}), J1 {np.degrees(q_now[0]):+.1f} -> "
          f"{np.degrees(q_goal[0]):+.1f} deg (swing {np.degrees(swing):.1f} deg)")
    if np.degrees(swing) > 90.0:
        print(f"      WARNING the J1 swing is {np.degrees(swing):.0f} deg -- the "
              "arm sweeps a long way round the base; stand clear of the camera "
              "mount")
    # ---- 3. J1 only ------------------------------------------------------
    q_j1 = q_now.copy()
    q_j1[0] = q_goal[0]
    print(f"      J1 only: {np.degrees(q_goal[0] - q_now[0]):+.1f} deg at "
          f"radius {np.linalg.norm(tool_now[:2])*1000:.0f} mm")
    _j1_done = False
    try:
        move_joint(arm, q_j1, args.speed_place, "J1 swing")
        _j1_done = True
    except Exception as exc:            # noqa: BLE001 - keep-out, or a refusal
        # The J1-only line keeps the arm EXTENDED where the grasp was, so in
        # the far corner of a box it drags the forearm across the camera
        # mount's face: measured 2026-11-25, +20 mm of link-centreline
        # clearance at (-0.016,+0.422,+0.357), which the guard refused
        # (margin 30).  Tucking the arm home first and swinging from there is
        # the same move the pipeline makes at the start of every cycle, and
        # home -> the drop joints measures +201 mm against the same face.
        print(f"      J1 swing not sent ({type(exc).__name__}: {exc})")
        if home_q is None:
            raise
        # Operator's rule (2026-11-26): when the direct route to the drop is
        # refused, go HOME first, then to the drop pose, release at a random
        # spot, and home again for the next cycle -- instead of abandoning the
        # cycle with the object still in the jaws.  Home has to succeed for
        # that to be worth anything, so it gets the lowering escape.
        print("      tucking in first: HOME, then the drop joints from there")
        if not retreat_home(arm, home_q, args.speed_joint):
            raise
    if _j1_done:
        after_j1 = np.asarray(arm.get_tool_tcp().value[:6], float)
        az = np.degrees(np.arctan2(after_j1[1], after_j1[0]))
        print(f"      after the swing: tool ({after_j1[0]:+.3f},"
              f"{after_j1[1]:+.3f},{after_j1[2]:+.3f}) azimuth {az:+.1f} deg")
        step_gate(args, f"J1 done, azimuth {az:+.1f} deg; "
                        "next: the other six joints")
    if _abort_if_lost("the J1 swing"):
        return "retry"
    # ---- 4. the rest -----------------------------------------------------
    print(f"      movej_sync to the drop joints, speed {args.speed_place}")
    try:
        move_joint(arm, q_goal, args.speed_place, "to the drop point")
    except Exception as exc:                # noqa: BLE001 - keep-out, or a refusal
        # Operator's question, 2026-11-27: "wouldn't lowering and going home
        # work?"  It can.  The way to the drop joints is checked as a JOINT
        # line, and from the carried object's raised pose that line passes
        # within 28 mm of the camera mount (margin 30).  Lowering the tool
        # first changes the start of that line, and every 10 mm down buys ~3 mm
        # against the leaning face -- so: put the object 60 mm lower, then try
        # the same drop joints again.  The object is still ~40 mm above where
        # it was grasped, so nothing touches the paper.
        print(f"      to the drop point refused ({type(exc).__name__}: {exc}) "
              "-- lowering the tool 60 mm and trying once more")
        _tool = np.asarray(arm.get_tool_tcp().value[:6], float)
        _low = _tool.copy()
        _low[2] = _tool[2] - 0.06
        if _low[2] < TABLE_Z + 0.10:
            raise
        move_cart(arm, _low, args.speed_place, "lower 60 mm")
        move_joint(arm, q_goal, args.speed_place, "to the drop point")
    here = np.asarray(arm.get_tool_tcp().value[:6], float)
    print(f"      at the drop point: tool ({here[0]:+.3f},{here[1]:+.3f},"
          f"{here[2]:+.3f})  (recorded {x:+.3f},{y:+.3f},{z:+.3f})")
    if _abort_if_lost("the move to the drop point"):
        return "retry"
    step_gate(args, f"at the drop point, tool z {here[2]:+.3f}; "
                    "next: hold 0.5 s, then carry it back to the pre-grasp")
    # ---- the drop pose is where the NEXT cycle is planned -----------------
    # The object is still between the pads, so it is NOT on the paper in this
    # frame: whatever is picked next cannot be the object being carried, and
    # the landing spot of this one stops mattering.  The 0.5 s the arm spends
    # here anyway pays for the capture; the segmentation and the AnyGrasp call
    # continue in a worker thread while the arm releases and goes home.
    print(f"      at the drop: photographing the table with the object still "
          f"in the jaws (hold {PLACE_HOLD_S:.1f} s)")
    _t = time.monotonic()
    try:
        frame = capture()
        q_now = np.asarray(arm.get_state(refresh=True).value.q, float)
        if client is not None and getattr(args, "loop", False):
            vision = _start_drop_vision(frame, q_now, client)
            drop_scene = vision[2]
        _mark("投放位拍照 + 分割", time.monotonic() - _t)
    except Exception as exc:      # noqa: BLE001 - a photo must not fail the cycle
        print(f"      (drop-pose capture failed: {type(exc).__name__}: {exc})")
    left = PLACE_HOLD_S - (time.monotonic() - _t)
    if left > 0:
        time.sleep(left)
    if _abort_if_lost("the drop-point hold"):
        return "retry"
    # ---- choose a free spot and go STRAIGHT there ------------------------
    # No trip back to the pre-grasp any more (operator's call, 2026-11-24):
    # the target is the random spot at the PRE-GRASP HEIGHT and with the
    # pre-grasp (vertical) orientation, reached in one Cartesian move.  The
    # line from the drop only descends, and it ends at the pre-grasp height,
    # so nothing dips below it.  If the firmware refuses that move (the drop
    # pose's tilt has to be undone on the way), fall back to the old route:
    # back to the pre-grasp joints first, then over to the spot.
    cur = np.asarray(arm.get_tool_tcp().value[:6], float)
    _t = time.monotonic()
    # The spot is chosen from the frame taken AT THE DROP POINT: it is the
    # newest view of the table, and the object in the jaws is not in it.
    spot, dmin, used, d_edge = choose_drop_xy(
        drop_scene if drop_scene is not None else scene, which=drop_quad,
        obj_radius=obj_radius)
    _mark("选落点", time.monotonic() - _t)
    fallback = spot is None
    if fallback:
        print(f"      no free spot: nearest object edge {d_edge*1000:.0f} mm "
              f"(need {DROP_EDGE_M*1000:.0f}), centre {dmin*1000:.0f} mm "
              f"(floor {DROP_CLEARANCES[-1]*1000:.0f}), boundary margin "
              f"{(DROP_BOUNDARY_M + obj_radius)*1000:.0f} mm -- releasing AT "
              "THE DROP POINT, still off the table; the object leaves the "
              "paper")
        spot = cur[:2].copy()
    else:
        print(f"      drop spot ({spot[0]:+.3f},{spot[1]:+.3f}) -- nearest "
              f"object edge {d_edge*1000:.0f} mm (need "
              f"{DROP_EDGE_M*1000:.0f}), centre {dmin*1000:.0f} mm "
              f"(clearance {used*1000:.0f}); boundary margin "
              f"{(DROP_BOUNDARY_M + obj_radius)*1000:.0f} mm "
              f"({DROP_BOUNDARY_M*1000:.0f} + {obj_radius*1000:.0f} of the "
              "object's own half-width)")
    if fallback:
        # Where it stands, at its own height -- NOT the pre-grasp height: the
        # drop point is beyond the table edge, and lowering to the pre-grasp
        # height there would release the object into the void below.
        target = (float(spot[0]), float(spot[1]), float(cur[2]),
                  float(cur[3]), float(cur[4]), float(cur[5]))
        print("      staying at the drop point -- no move, opening here")
    elif pre_pose is not None:
        # The release keeps the pre-grasp HEIGHT and its roll/pitch, but the
        # YAW is where the firmware gives up: it came straight from the
        # model's grasp, and on 2026-11-25 a yaw of +1.17 rad made BOTH the
        # straight Cartesian move and the re-plan from home unsolvable
        # ("路点 IK 无解或解跳变"), which left the object in the jaws and the
        # loop stopped.  A quarter turn either way is the same vertical grasp
        # of the same spot, so the ladder below tries those before giving up.
        z_rel = float(pre_pose[2])
        roll, pitch = float(pre_pose[3]), float(pre_pose[4])
        yaw0 = float(pre_pose[5])
        yaws = (yaw0, yaw0 + np.pi / 2, yaw0 - np.pi / 2, yaw0 + np.pi, 0.0)
        target = None
        moved = False
        for _n, _yaw in enumerate(yaws):
            t = (float(spot[0]), float(spot[1]), z_rel, roll, pitch,
                 float(_yaw))
            _tag = "pre-grasp orientation" if _n == 0 else \
                f"yaw {_n} ({_yaw:+.2f} rad)"
            print(f"      move_l straight to z {z_rel:+.3f} (pre-grasp height), "
                  f"{_tag}")
            try:
                move_cart(arm, t, args.speed_place, "to the drop spot")
                target, moved = t, True
                break
            except Exception as exc:    # noqa: BLE001 - try the next yaw
                print(f"      refused ({type(exc).__name__}: {exc})")
        if not moved:
            # Do NOT fall back through the pre-grasp: a joint line from the
            # tilted drop pose to the vertical pre-grasp sweeps across the
            # table and hit the camera mount on 2026-11-24.  Going HOME is a
            # path the old pipeline ran every cycle, and home -> a vertical
            # pose at the release height is the same move as home -> the
            # grasp pre-grasp.  Re-plan the release from there.
            print("      every yaw refused -- going HOME to re-plan the release")
            if home_q is None:
                print("      (no home pose given) -- keeping the object; the "
                      "loop stops here, remove it by hand")
                return False
            move_home(arm, home_q, args.speed_joint)
            q_rel = None
            _t = time.monotonic()
            for _yaw in yaws:
                t = (float(spot[0]), float(spot[1]), z_rel, roll, pitch,
                     float(_yaw))
                for _sd in [list(home_q)] + [list(e) for e in IK_EXTRA_SEEDS]:
                    try:
                        _q = np.asarray(arm.ik(t, q_seed=_sd), float)
                    except Exception:   # noqa: BLE001 - try the next seed
                        continue
                    _m, _k = _joint_margin(_q)
                    if _m >= args.min_margin:
                        q_rel, _relm, _relk, target = _q, _m, _k, t
                        break
                if q_rel is not None:
                    break
            _mark("从 Home 解释放位姿 (IK)", time.monotonic() - _t)
            if q_rel is None:
                # OPERATOR'S RULE (2026-11-25): never carry the object around
                # when the loop gives up.  If no release pose exists at all,
                # OPEN THE JAWS where the arm stands (home) and say where the
                # object went -- it lands beside the base, not on the paper.
                print("      no release pose at all -- opening the jaws HERE "
                      "(at home) instead of carrying the object")
                open_wide(grip)
                time.sleep(RELEASE_SETTLE_S)
                open_wide(grip)
                print(f"      released at home, jaws at "
                      f"{wait_open(grip, args.open_mm):.1f} mm -- the object "
                      "is NOT on the paper; pick it up by hand")
                if vision is not None:
                    _finish_drop_vision(*vision)   # never leave the thread running
                return "retry"
            print(f"      release pose solved from home: margin {_relm:.2f} rad "
                  f"(J{_relk+1}), yaw {target[5]:+.2f} rad")
            move_joint(arm, q_rel, args.speed_place, "to the drop spot")
    else:
        target = (float(spot[0]), float(spot[1]), float(cur[2]),
                  float(cur[3]), float(cur[4]), float(cur[5]))
        print("      no pre-grasp pose -- releasing at the drop point height")
    # The carry is over: what did the watch see along the whole trip?
    lost_mm = None
    if watch is not None:
        low_mm, lost_at = watch.stop()
        if lost_at is not None:
            print(f"      LOST IN TRANSIT: the jaws closed to {low_mm:.1f} mm "
                  f"({lost_at:.1f} s into the carry)")
            lost_mm = low_mm
        elif watch.stopped_early:
            print("      during the carry the jaw watch gave up (reads kept "
                  "failing) -- whether the object is still held is UNKNOWN")
        else:
            print(f"      during the carry the jaws stayed at "
                  f"{low_mm:.1f} mm or more -- the object held")
            if watch.final_fresh is False:
                print("      (but the final read was NOT current -- 'held' is "
                      "not confirmed by a fresh frame)")
            if watch.stale_total:
                print(f"      ({watch.stale_total} of {len(watch.samples)} "
                      "samples were not current)")
    if _abort_if_lost("the move to the drop spot"):
        return "retry"
    # ---- release above the pick -----------------------------------------
    print("      opening the gripper -- the object falls back onto the paper")
    _opened = open_wide(grip)
    time.sleep(RELEASE_SETTLE_S)
    # The SECOND open is there for one failure: after a grasp the drive keeps
    # the torque frame it latched, and the first ramp can return with the jaws
    # still at the object's width ("open(): 21.2 -> 21.0 mm" -- see open_wide).
    # When the first one DID reach the work stroke there is nothing left to
    # recover, and repeating the whole disable/enable + open ritual cost 0.43 s
    # of every cycle (measured 2026-11-27: 0.12 s re-arm + 0.31 s ramp from
    # 74.0 to 74.0).  So it now runs only when the first open fell short.
    if _opened < float(args.open_mm) - 2.0:
        print(f"      the jaws are at {_opened:.1f} mm, not the work stroke -- "
              "opening once more")
        open_wide(grip)
    else:
        print("      (the first open reached the work stroke -- second open "
              "skipped)")
    print(f"      released, jaws at {wait_open(grip, args.open_mm):.1f} mm")
    # ---- home, ready for the next cycle ---------------------------------
    if home_q is not None:
        # Diagnostic only: when does the arm stop covering the sheet on this
        # leg?  Computed BEFORE the move, from the current joints and the home
        # joints -- nothing is sent.
        probe_arm_leave(arm, scene, home_q)
        print("      moving home to start the next cycle")
        move_home(arm, home_q, args.speed_joint)
    if vision is not None:
        _finish_drop_vision(*vision)
    if lost_mm is not None:
        print(f"      WARNING the object was lost on the way "
              f"(the jaws shut to {lost_mm:.1f} mm <= {CLOSED_MM:.0f} mm)")
        return "retry"
    return True


def flange_point(tool_pose):
    """Flange position for a tool pose: 160.835 mm back along the TOOL axis.

    Adding TCP_GRASP_CENTRE to world z is only right for a vertical tool.  A
    grasp that keeps AnyGrasp's own orientation can be tilted 20-25 deg, and
    then the flange sits up to 25 mm lower than that shortcut says -- enough
    for the 0.29 m floor to be violated while the check reports "ok" (measured:
    commanded tool z 0.1292, real flange 0.279).
    """
    from scipy.spatial.transform import Rotation as Rot
    R = Rot.from_euler("xyz", [float(v) for v in tool_pose[3:6]]).as_matrix()
    # The tool point is TCP_GRASP_CENTRE along the tool axis *in front of* the
    # flange, so the flange is back along -axis.
    return np.asarray(tool_pose[:3], dtype=float) - TCP_GRASP_CENTRE * R[:, 2]


def describe_candidate(chosen):
    """Print the plan for the chosen candidate (used by dry runs too)."""
    pos, rpy = chosen["pos"], chosen["rpy"]
    approach = float(chosen.get("approach", APPROACH))
    flange_pose = np.r_[flange_point(np.r_[pos, rpy]), rpy]
    pre_pose = np.r_[flange_point(np.r_[pos + [0, 0, approach], rpy]), rpy]
    if chosen["idx"] >= 0:
        what = f"candidate #{chosen['idx']}"
    else:
        what = ("shortest-chord pose" if chosen.get("mode") == "shortest"
                else "silhouette fallback")
    print(f"      {what}  width {chosen['width']*1000:.0f} mm"
          f"  joint margin {chosen['margin']:.2f} rad")
    print(f"      grasp centre (tool point) {np.round(np.r_[pos, rpy],4)}")
    print(f"      flange (Studio shows this) {np.round(flange_pose,4)}")
    axis_z = float(chosen.get("tool_axis_z", -1.0))
    table_here = float(chosen.get("table_z", TABLE_Z))
    print(f"      finger tip z {pos[2] + FINGER_BELOW_GRASP*axis_z:.4f}  "
          f"(paper under it {table_here:.4f}, "
          f"clears it by {(pos[2] + FINGER_BELOW_GRASP*axis_z - table_here)*1000:.0f} mm)")
    # Where the two pads will actually be: +/- the half opening along the tool
    # frame's Y -- the axis the mounted gripper travels on.  Worth printing:
    # it is the one number a dry run cannot check by eye on the arm.
    from scipy.spatial.transform import Rotation as _R
    R = _R.from_euler("xyz", rpy).as_matrix()
    open_mm = float(chosen.get("open_mm", PASS_OPEN_MM))
    half = open_mm / 2000.0
    tip = np.asarray(pos, float) + FINGER_BELOW_GRASP * R[:, 2]
    f1 = tip - half * R[:, 1]
    f2 = tip + half * R[:, 1]
    print(f"      finger tips  {np.round(f1, 4)}  and  {np.round(f2, 4)}"
          f"  ({open_mm:.0f} mm apart along tool Y)")
    # The number that decides whether the table is hit: the LOWEST CORNER of the
    # two pads, against the paper under that corner.  Printing the pad centre
    # against the paper under the grasp point is what made the dry run read
    # "clears it by 4 mm" while the corner sat 3-4 mm under the plane.
    clear_m = chosen.get("pad_clear")
    if clear_m is not None:
        c = np.asarray(chosen.get("pad_corner"), float)
        print(f"      lowest pad corner {np.round(c, 4)}  "
              f"(paper there {c[2] - clear_m:.4f}; "
              f"clearance {clear_m*1000:+.1f} mm)")
    # How deep the tips go into the object: the floor can lift them clear of the
    # paper only by pushing them up the object, and on a short object at the
    # 19.9 deg tilt limit the two constraints can leave nothing in between.
    blob = chosen.get("blob") or {}
    top = np.asarray(blob.get("center", [np.nan] * 3), float)
    if top.size >= 3 and np.isfinite(top[2]):
        tip_z = pos[2] + FINGER_BELOW_GRASP * axis_z
        print(f"      object surface z {top[2]:.4f}  "
              f"-> tips {1000*(top[2] - tip_z):+.1f} mm below it "
              f"({'inside' if tip_z < top[2] else 'ABOVE -- too high to grip'})")
    note = chosen.get("plan_note")
    if note:
        print(f"      plan: {note}")
    print(f"      pre-grasp flange          {np.round(pre_pose,4)}")
    print(f"      pre-grasp {approach*1000:.0f} mm above the grasp point "
          f"(the descent distance is --descent-mm)")


def grasp_and_place(arm, grip, args, chosen, drop_pose, home_q, drop_q=None,
                    descent_mm=None, client=None, scene=None,
                    drop_quad=None):
    """One full cycle: pre-grasp, descend, grasp, lift, place, home."""
    pos, rpy = chosen["pos"], chosen["rpy"]
    approach = float(chosen.get("approach", APPROACH))

    if args.confirm:
        input("      check the candidate above, then press Enter to move "
              "(Ctrl+C aborts) ...")

    # ---- hard rule: the flange never goes below FLANGE_MIN_Z ----------
    # Measured along the TOOL axis: a tilted grasp drops the flange further
    # than the vertical shortcut predicts.
    pre_tool = np.r_[pos + np.array([0, 0, approach]), rpy]
    # Operator's call (2026-11-18): descend a FIXED distance from the pre-grasp,
    # whatever the planner computed.  The pre-grasp pose does not change; only
    # the bottom of the descent does, so a value larger than `approach` drives
    # the pads below the floor.  Measure that: the paper is a fixed surface, so
    # a vertical move of dz changes every corner's clearance by exactly dt.
    # The descent follows the PRE-GRASP so that it always ends the SAME
    # distance past the planned grasp point.  The pre-grasp is not always 30 mm:
    # _first_feasible() shortens it to 20 or 15 mm when the wrist is tight, and
    # a fixed 35 mm dive from a 15 mm pre-grasp once put the pad corner 14 mm
    # under the paper.  --descent-mm is expressed at the full 30 mm pre-grasp,
    # and everything shorter keeps its overshoot:
    #   --descent-mm 30 = stop at the plan: the pad corner keeps the whole
    #   4 mm floor, which is the only margin left once the paper-height error
    #   (+-2 mm) and the arm's vertical repeatability (+-2..4 mm) are counted.
    #   The pipeline asks for 30 since 2026-11-25 (it asked for 28, i.e. 2 mm
    #   short of the plan, until a marker pen was clamped on its shoulder).
    #   32/35 spend 2/5 of those 4 mm and were measured pressing the paper.
    # The caller hands DESCENT_MM (30 mm, the same everywhere, no ladder on a
    # retry); --descent-mm is only the fallback for callers that do not, and it
    # defaults to the same "stop at the plan".
    want_mm = (float(descent_mm) if descent_mm is not None
               else float(getattr(args, "descent_mm", 30.0)))
    descend_m = approach + (want_mm / 1000.0 - APPROACH)
    print(f"      pre-grasp {approach*1000:.0f} mm -> descent "
          f"{descend_m*1000:.0f} mm "
          f"({1000*(descend_m - approach):+.0f} mm past the planned point)")
    grasp_tool = np.r_[pos + np.array([0, 0, approach - descend_m]), rpy]
    clear_base = chosen.get("pad_clear")
    if clear_base is not None:
        past = descend_m - approach
        _fm_mm = float(getattr(args, "finger_margin", FINGER_MARGIN * 1000))
        print(f"      after the descent the lowest pad corner is "
              f"{1000*(float(clear_base) - past):+.1f} mm above the paper"
              f" (floor is {_fm_mm:.0f} mm)")
    for label, tool in (("pre-grasp", pre_tool), ("grasp", grasp_tool)):
        flange_z = float(flange_point(tool)[2])
        if flange_z < FLANGE_MIN_Z - 1e-6:
            raise RuntimeError(
                f"{label} flange z {flange_z:.4f} < {FLANGE_MIN_Z:.3f} "
                f"(measured along the tool axis; tool z {tool[2]:.4f})")
        print(f"      {label:9s} flange z {flange_z:.4f}  ok (>= {FLANGE_MIN_Z})")

    # How to GET to the pre-grasp.  Home has the tool horizontal and the grasp
    # has it pointing down: 150-160 deg of tool rotation.  Through move_l that
    # rotation has to happen WHILE the arm translates -- all seven joints are
    # interpolated by the firmware at every waypoint and the wrist visibly
    # spins -- and nothing about that path is predictable.  The pre-grasp's
    # own joint solution is already known (``q_pre`` from _first_feasible), so
    # go there in joint space: one checked line q(s), the same every cycle, and
    # the tool arrives already in the grasp orientation.  The last 30-38 mm is
    # still a Cartesian descent (move_l), where the orientation does not change
    # at all.
    q_pre = chosen.get("q_pre")
    if q_pre is not None and not getattr(args, "pre_grasp_cart", False):
        print(f"      movej_sync to the pre-grasp, speed {args.speed_joint}")
        move_joint(arm, q_pre, args.speed_joint, "to the pre-grasp")
    else:
        # --pre-grasp-cart lands here on purpose: TEST ONLY.  The Cartesian
        # straight line is the way this leg used to be driven (and the way it
        # still is when no joint solution exists); the flag exists so the two
        # can be compared by ear on the same target.  Watch for the firmware
        # refusing the whole plan ("路点 IK 无解或解跳变" / "...越关节限位") --
        # nothing moves in that case, and the cycle ends.
        why = "no joint solution" if q_pre is None else "--pre-grasp-cart"
        print(f"      move_l to the pre-grasp, speed {args.speed_cart}  ({why})")
        move_cart(arm, pre_tool, args.speed_cart, "pre-grasp")
    t = arm.get_tool_tcp().value
    f = arm.get_tcp().value
    print(f"      arrived: tool {np.round(t[:3],4)}  flange {np.round(f[:3],4)}")
    # Park the jaws at want_mm BEFORE descending.
    #
    # The jaws only have to be wide enough, and open() now stops at
    # WORK_STROKE_MM -- inside the travel, never on the stop -- so a normal
    # cycle needs no adjustment here at all.
    want_mm = float(chosen.get("open_mm", PASS_OPEN_MM))
    if grip is not None:
        cur_mm = float(grip.get_position())
        if cur_mm < want_mm - 1.0:
            set_opening(grip, want_mm)
        cur_mm = float(grip.get_position())
        # Still narrower than wanted after the ramp: something is between the
        # pads.  Descending would drive into it, and the close would then stall
        # on it instead of on the object.
        if cur_mm < want_mm - 1.5:
            print(f"      jaws at {cur_mm:.1f} mm, wanted {want_mm:.0f} -- "
                  "something is holding them shut; stopping")
            return False
    if args.stage == "pre":
        print("      holding above the object -- script ends here")
        return False

    open_before_mm, open_before_fresh, _ = (
        jaw_sample(grip) if grip is not None else (0.0, True, None))
    print(f"      move_l down {descend_m*1000:.0f} mm, "
          f"speed {args.speed_contact}")
    move_cart(arm, grasp_tool, args.speed_contact, "descend")
    f = arm.get_tcp().value
    print(f"      at the grasp point: flange {np.round(f[:3],4)}")
    if float(f[2]) < FLANGE_MIN_Z - 0.002:
        print(f"      WARNING flange z {f[2]:.4f} below {FLANGE_MIN_Z}")
    if args.stage == "down":
        print("      stopped at the grasp point -- close the gripper manually")
        return False

    if grip is None:
        raise RuntimeError("gripper not available; cannot grasp")
    # Re-arm the drive before every close.
    #
    # Measured on this unit, frame by frame: after one grasp() has run its
    # approach and force hold, the NEXT close is judged "stalled" before it
    # sends a single frame -- grasp() then skips straight to the hold and
    # reports stalled with the jaws still at their opening (73.4 mm measured
    # three times).  refresh_status() does not clear it; disable()+enable()
    # does (traced: grasp #1 and #3 closed 73 -> 0.2 mm, grasp #2 with only a
    # refresh moved 0 mm).  The jaws are open and empty here, so dropping the
    # drive for a moment costs nothing.
    _t_arm = time.monotonic()
    try:
        grip.disable()
        grip.enable()
    except Exception as exc:  # noqa: BLE001 - never block a grasp on this
        print(f"      (gripper re-arm failed: {type(exc).__name__}: {exc})")
    _mark("夹爪 disable/enable", time.monotonic() - _t_arm)
    print(f"      grasping at {args.force} N")
    # Trace the whole close, not just where it ended.  The number that says
    # "caught it" is a plateau: the pads stop at the object's own width.  A
    # close that runs straight to the stop never
    # had anything, and one that plateaus and then falls had it and lost it.
    close_watch = JawWatch(grip, period_s=0.1, refresh=False).start()
    _t = time.monotonic()
    result = grip.grasp(force_n=args.force, hold_s=GRASP_HOLD_S)
    close_watch.stop()
    _mark(f"夹爪 grasp (含保压 {GRASP_HOLD_S:.1f}s)", time.monotonic() - _t)
    print(f"      closing trace (~0.1 s apart): "
          f"{' '.join(f'{v:.1f}' for v in close_watch.samples)} mm")
    print(f"      grasp result: {result}")
    # ---- one lift, straight up, Cartesian --------------------------------
    # One 130 mm rise instead of the old 30 mm pull + 100 mm joint lift: the
    # joint version's tool path is a curve (measured 7.2 mm sideways and 0.4 deg
    # of tilt over 130 mm) and its single endpoint solution can land on a joint
    # stop.  move_l has the firmware plan the straight line and chain the IK
    # from waypoint to waypoint, so it can walk to a valid branch.
    #
    # Selection already rejected points whose lift line has < 5 deg of joint
    # room (_lift_line_ok), but that samples four heights while the firmware
    # plans every waypoint -- so a refusal is still possible.  Try a shorter
    # rise rather than leaving the object between the pads; the floor is 110 mm
    # total, which still clears the tallest thing left on the sheet.
    # Sample the jaws THROUGH the lift instead of standing still for 0.3 s
    # afterwards: the rise is where a shallow grip comes free, and the samples
    # cost nothing while the move runs.
    # refresh=True here, unlike the close: grasp() has handed back and the
    # drive is no longer streaming, so a cached read would freeze at the
    # closing width and the lift could not see the object come free.
    # Streamed the host computer's way (see JawWatch): grasp() has returned, so
    # nothing else is sending, and without a frame per tick the pads closing on
    # a lost object would not be visible.
    lift_watch = (JawWatch(grip, period_s=HOLD_CHECK_PERIOD_S,
                           stream_tau_nm=hold_tau_nm(grip, args.force)).start()
                  if grip is not None else None)
    from litearm.errors import LiteArmError
    lifted_m, last_exc = None, None
    for clear_m in LIFT_FALLBACKS:
        lift_try = np.asarray(pre_tool, float).copy()
        lift_try[2] += float(clear_m)
        print(f"      lifting {clear_m*1000:.0f} mm clear, straight up (Cartesian)")
        try:
            move_cart(arm, lift_try, args.speed_place, "lift")
            lifted_m = float(clear_m)
            break
        except LiteArmError as exc:
            last_exc = exc
            print(f"      lift to +{clear_m*1000:.0f} mm refused "
                  f"({type(exc).__name__}) -- trying a lower rise")
    if lifted_m is None:
        raise last_exc
    if lifted_m < LIFT_CLEAR_M:
        print(f"      WARNING lifted only {lifted_m*1000:.0f} mm -- the transfer "
              "has less clearance than planned")
    if lift_watch is not None:
        lift_low, lift_lost = lift_watch.stop()
        print(f"      jaws during the lift: "
              f"{' '.join(f'{v:.1f}' for v in lift_watch.samples)} mm")
    else:
        lift_low, lift_lost = float("nan"), None
    # ---- one fresh read right after the lift ------------------------------
    # The number above is the grasp() result, i.e. the reading at the END of
    # the force hold.  This one is a live read AFTER the arm has lifted: an
    # object that came free on the way up lets the pads run to their stop, so
    # a shut reading here is an empty grasp even when the close looked held.
    lift_mm = float(lift_low)
    print(f"      after the lift the jaws read {lift_mm:.1f} mm "
          f"(empty if <= {CLOSED_MM:.0f} mm)")
    if grip is not None and lift_mm <= CLOSED_MM:
        print("      EMPTY GRASP: the jaws are shut right after the lift -- "
              "nothing was caught")
        open_wide(grip)
        move_home(arm, home_q, args.speed_joint)
        return "retry"
    # An empty close stops on the closed stop (~0 mm); an object stops the jaws
    # at its own width.  Carrying nothing to the drop pose, and pressing the
    # closed stop for the whole 2 s hold, is both pointless and the condition
    # that damaged a gripper before -- so lift, re-open and go home instead,
    # and let the next cycle look again.
    state = getattr(result, "state", None)
    closed_mm = float(getattr(state, "position_mm", grip.get_position()))
    moved_mm = open_before_mm - closed_mm
    print(f"      jaws went {open_before_mm:.1f} -> {closed_mm:.1f} mm "
          f"({moved_mm:+.1f} mm of travel)"
          + ("" if open_before_fresh else "  [start reading was stale]"))
    # EMPTY is TWO questions now, both answered by the close itself:
    #   1. did the pads reach the closed stop?  (the opening, as before)
    #   2. did the motor have to PUSH to get there?  (the measured force)
    # The second one is the operator's point (2026-11-25): the 10 N grip is
    # torque control, and the torque at the end of the close is the measured
    # current -- it is not a blind command.  Measured over 431 closes in the
    # logs: every close that ended on the stop reported <= 5.30 N, every close
    # that stopped on an object reported >= 6.37 N (p5 7.37).  Three of the
    # closes that ended at 1.0-1.4 mm -- just above the 1 mm line, which is how
    # an empty grasp used to be carried for 5 s -- were 2.5-5.3 N and are now
    # caught here instead.
    force_n = float(getattr(state, "force_n", float("nan")))
    if closed_mm <= CLOSED_MM or (
            np.isfinite(force_n) and force_n < MIN_GRIP_FORCE_N):
        if closed_mm <= CLOSED_MM:
            why = (f"closed to {closed_mm:.1f} mm (no opening above "
                   f"{CLOSED_MM:.1f} mm)")
        else:
            why = (f"stopped at {closed_mm:.1f} mm but barely pushed -- the "
                   f"close ended at {force_n:.1f} N, under the "
                   f"{MIN_GRIP_FORCE_N:.1f} N a real grip needs")
        print(f"      EMPTY GRASP: {why} -- nothing between the pads")
        print(f"      opening the jaws ({OPEN_SPEED_MM_S:.0f} mm/s ramp, the "
              "same as every other open) and returning home")
        open_wide(grip)
        move_home(arm, home_q, args.speed_joint)
        return "retry"
    if moved_mm < MIN_CLOSE_MM:
        print(f"      WARNING the close only travelled {moved_mm:.1f} mm "
              f"({open_before_mm:.1f} -> {closed_mm:.1f}) -- that is normal "
              f"for an object nearly as wide as the {open_before_mm:.0f} mm "
              "opening, and it is also what a close that did not take looks "
              "like (the second close of a session on this unit).  Carrying "
              "it; the closed-stop watch will say if there is nothing there.")
    # ---- back at the pre-grasp: HOLD_CHECK_S of watching, then decide -----
    # The arm holds still here (nothing moves towards the drop pose until this
    # is over) and the jaws are read every HOLD_CHECK_PERIOD_S.  The drive
    # still pushes with the 10 N feed-forward torque (measured on this rig:
    # +0.999 Nm for as long as it is watched), so an object that came free
    # during the lift lets the pads run to their closed limit, where
    # position_mm reads 0 mm; a held one pins them at its own width.  Watching
    # instead of reading once is the whole point: a full escape that starts
    # half a second after the lift is in this window too.
    #
    # The verdict is the closed stop and nothing else (see CLOSED_MM): any
    # "it moved N mm" rule also fired on compressible objects that were
    # firmly held.
    if grip is not None and lift_lost is not None:
        print(f"      EMPTY GRASP: nothing between the pads -- the jaws closed "
              f"to {lift_low:.1f} mm ({lift_lost:.2f} s into the lift)")
        print("      opening the jaws and returning home; the drop pose "
              "is not visited")
        open_wide(grip)
        move_home(arm, home_q, args.speed_joint)
        return "retry"
    if grip is not None:
        print(f"      not empty: the jaws never went below {lift_low:.1f} mm "
              "-- the object is still between the pads")
        if lift_watch is not None and lift_watch.stopped_early:
            print("      (but the jaw watch gave up during the lift -- whether "
                  "the object is held is UNKNOWN)")
    print("      lifted -- object should be held")
    if args.stage != "place":
        if grip is not None:
            print(f"      leaving the gripper closed on the object "
                  f"({grip.get_position():.1f} mm)")
        return False

    # Half the carried object's footprint, for the release-spot margin: the
    # model's width (it over-estimates 1.4-2.1x, which errs on the safe side
    # here) and the jaws' own opening around it.  Capped so a model answer of
    # 120 mm cannot eat the whole sheet.
    _obj_r = max(0.5 * float(chosen.get("width") or 0.0),
                 0.5 * float(lift_low) / 1000.0
                 if lift_low is not None and np.isfinite(lift_low) else 0.0,
                 0.020)
    _obj_r = min(_obj_r, 0.060)
    return place_at_pose(arm, grip, args, drop_pose, drop_q,
                         pre_pose=pre_tool, pre_q=chosen.get("q_pre"),
                         home_q=home_q, scene=scene, drop_quad=drop_quad,
                         client=client, pre_lifted=True,
                         obj_radius=_obj_r)


def abandon_cycle(arm, grip, home_q, args, exc):
    """Give up ONE cycle after an arm error; keep the arm enabled and the loop alive.

    Measured 2026-11-25: a ``move_l`` raised ``收到 0x4E (笛卡尔规划应答) 但队列
    为空 —— 应答比请求多`` -- the SDK's request/reply pairing is out of step with
    the firmware.  ``move_cart`` already retries once through ``reconnect()``;
    when the retry hits the same condition the exception used to reach the top
    of the script and kill the whole run with a traceback.

    What this does, in order:
      * prints what happened (the SDK says no caller can interpret this error,
        so the log is the only place it can be recorded honestly);
      * rebuilds the session (``reconnect`` + ``enable`` + the TCP offset) so
        the NEXT cycle can move again.  The arm is never disabled and never
        emergency-stopped -- that is a rule of this script, not a preference;
      * goes home so the camera has a clear view, but ONLY if the jaws read
        open.  A shut pair may still hold an object, and walking home with it
        would drag it across the paper.

    Returns True when the loop may continue, False when it should stop (the
    session could not be rebuilt, or something is still in the jaws -- both
    need a person, and the arm is left enabled and holding either way).
    """
    print(f"      CYCLE ABANDONED: {type(exc).__name__}: {exc}")
    print("      the arm stays ENABLED and is not emergency-stopped; only this "
          "cycle is given up")
    report_arm_state(arm, "after the failure")
    try:
        arm.reconnect()
        try:
            arm.enable()
        except Exception as e2:             # noqa: BLE001 - already enabled is fine
            print(f"      enable after reconnect: {type(e2).__name__}: {e2}")
        arm.set_tcp_offset(xyz=(0.0, 0.0, TCP_GRASP_CENTRE))
        tcp = np.asarray(arm.get_tool_tcp().value[:3], float)
        print(f"      session rebuilt, tool at {np.round(tcp, 4)}")
    except Exception as e2:                 # noqa: BLE001 - report, do not crash
        print(f"      reconnect failed too ({type(e2).__name__}: {e2}) -- "
              "stopping the loop; the arm is wherever it stands, still enabled")
        return False
    try:
        open_mm = float(grip.get_position()) if grip is not None \
            else PASS_OPEN_MM
    except Exception:                       # noqa: BLE001 - unreadable = assume shut
        open_mm = 0.0
    if open_mm < PASS_OPEN_MM - 10.0:
        # Something is still between the pads.  Walking home with it would drag
        # it across the sheet -- but if the tool is OVER the sheet, letting go
        # here is exactly what the cycle would have done at the release spot,
        # and it gets the arm out of a pose it may not be able to leave.
        _tool = np.asarray(arm.get_tool_tcp().value[:3], float)
        _over = (_inside_quad(np.asarray(GRASP_FRAMES[0], float), _tool[:2])
                 and _tool[2] < 0.30)
        if _over and grip is not None:
            print(f"      the jaws hold something ({open_mm:.1f} mm) and the "
                  f"tool is over the paper at z {_tool[2]:+.3f} -- opening "
                  "here, then going home")
            try:
                open_wide(grip)
                open_mm = float(grip.get_position())
            except Exception as e2:         # noqa: BLE001 - the stop below decides
                print(f"      opening failed ({type(e2).__name__}: {e2})")
        if open_mm < PASS_OPEN_MM - 10.0:
            print(f"      jaws are at {open_mm:.1f} mm -- something may still be "
                  "in them.  NOT moving home: check the arm in Studio, then "
                  "restart the loop")
            return False
    try:
        if not retreat_home(arm, home_q, args.speed_joint):
            raise RuntimeError("home is blocked by the mount guard")

        print("      back at home -- the next cycle starts from a clear view")
    except Exception as e3:                 # noqa: BLE001 - home is not vital
        print(f"      could not go home ({type(e3).__name__}: {e3}) -- the next "
              "cycle captures the frame wherever the arm stands")
    return True


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.31.64")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--loop", action="store_true",
                    help="run until you press Ctrl+C: pick and place while "
                         "there are objects, poll every --idle-s while there "
                         "are none (implies --stage place)")
    ap.add_argument("--idle-s", type=float, default=0.1,
                    help="seconds between captures while the white area is "
                         "empty (--loop only); 0.1 s since 2026-11-23 (was "
                         "1 s, 3 s before that) -- the capture itself "
                         "(~0.5 s) is already the pause, so a longer sleep is "
                         "dead time")
    ap.add_argument("--max-cycles", type=int, default=0,
                    help="stop after this many picks; 0 = never stop")
    ap.add_argument("--confirm", action="store_true",
                    help="ask before the first motion of every cycle")
    ap.add_argument("--step", action="store_true",
                    help="placement only: stop after the J1 swing, after the "
                         "radial extension and before the jaws open, and wait "
                         "for Enter each time")
    ap.add_argument("--stage", choices=["pre", "down", "grasp", "place"],
                    default="pre",
                    help="pre: stop above the object; down: also descend; "
                         "grasp: descend, close, lift; place: full cycle "
                         "(--loop forces this)")
    ap.add_argument("--pre-grasp-cart", action="store_true",
                    help="TEST ONLY: reach the pre-grasp with a Cartesian "
                         "move_l instead of movej_sync, so the two can be "
                         "compared by ear on the same target.  The firmware "
                         "plans the whole line and runs it, or refuses it "
                         "whole; a refused plan means the arm does not move.")
    #: All three are fractions of the firmware's own limit (0..1); the SDK
    #: rejects anything else.  They are NOT m/s or rad/s -- the manual gives no
    #: number for the firmware ceiling, so these are relative only.
    # 40% everywhere EXCEPT the descent (operator's call, 2026-11-26).
    # HISTORY: 35% latched J6 (POS_VIOL) on 2026-11-18, and reset() does not
    # clear that -- the joint has to be pushed back into range by hand.  Watch
    # the "WARNING Jx passes within N deg of its limit" lines at 40%; if one
    # appears, slow that leg back down.
    ap.add_argument("--speed-cart", type=float, default=0.70,
                    help="grasp side, travel moves: the approach to the "
                         "pre-grasp when it falls back to move_l "
                         "(fraction of the firmware limit)")
    ap.add_argument("--speed-contact", type=float, default=0.25,
                    help="grasp side, the last 28 mm next to the object: "
                         "descend and lift back out.  25% since 2026-11-24: "
                         "a gentler arrival shakes the object less before the "
                         "jaws close.  NOT raised with the others (2026-11-26)")
    ap.add_argument("--speed-joint", type=float, default=0.70,
                    help="grasp side, movej_sync: home and the pre-grasp")
    ap.add_argument("--speed-place", type=float, default=0.70,
                    help="PLACEMENT leg, every move of it: the 100 mm lift, "
                         "the J1 swing, the movej_sync to the drop joints and "
                         "the return home")
    ap.add_argument("--max-width", type=float, default=0.137,
                    help="unused; WIDTH_RANGE is the source of truth "
                         "(1.7x the jaws' real 80.7 mm opening)")
    ap.add_argument("--open-mm", type=float, default=WORK_STROKE_MM,
                    help="aperture to wait for after the open ramp; must be at "
                         "or below WORK_STROKE_MM or it can never be met")
    ap.add_argument("--force", type=float, default=10.0,
                    help="LiteGrip closing force (N).  The release does NOT "
                         "scale with it -- opens are position ramps with no "
                         "force budget, and the latched hold torque is cleared "
                         "by a disable/enable before every open")
    ap.add_argument("--can-channel", default="can0")
    ap.add_argument("--can-id", type=lambda v: int(v, 0), default=0x08)
    ap.add_argument("--log-level", default="INFO",
                    choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                    help="level of the SDKs' own logging in the run log "
                         "(default INFO: connect, calibration, one line per "
                         "gripper move, enable retries, stalls).  WARNING "
                         "turns the per-move lines off but keeps failures")
    ap.add_argument("--finger-margin", type=float, default=FINGER_MARGIN * 1000,
                    help="how close the LOWEST PAD CORNER may come to the "
                         "paper, in mm (default 4).  The pad floor lifts the "
                         "grasp point until this holds, so a low object (a pen "
                         "lying flat) needs a smaller value -- 2 mm gives a "
                         "10 mm object ~6 mm of pad engagement instead of ~2.  "
                         "Below ~2 mm the 2-3 mm paper-plane error can let the "
                         "pads graze the sheet")
    ap.add_argument("--descent-mm", type=float, default=DESCENT_MM,
                    help="descent from the pre-grasp, in mm.  The main loop "
                         "uses DESCENT_MM (30 mm, the same everywhere, no "
                         "deeper retry).  On this scale 30 = stop exactly at "
                         "the planner's grasp point (pad corner on the full "
                         "4 mm floor); each extra mm spends one of those four")
    ap.add_argument("--min-margin", type=float, default=0.15,
                    help="required joint margin (rad) at grasp and pre-grasp")
    args = ap.parse_args()
    _setup_logging(args.log_level)
    if args.loop:
        args.stage = "place"

    from anygrasp_client import AnyGraspClient
    import litearm as pa
    from litearm.errors import LiteArmError
    from arm_fk import KeepOutViolation

    home_q = json.loads((HOME / "robot_home.json").read_text())["q_rad"]

    print("[1/5] arm")
    _t_start = time.monotonic()
    arm = pa.Arm(port=args.port).connect()
    _install_ik_timer(arm)
    _mark("启动: 连接机械臂", time.monotonic() - _t_start)
    try:
        st = arm.get_state(refresh=True).value
        print(f"      connected  enabled={st.enabled} faulted={st.faulted}")
        m = paper_map()
        if m is None:
            print("      paper height: measured per frame (no paper_map.npz; "
                  "run build_paper_map.py to make one)")
        else:
            print(f"      paper height: STATIC map, {m['n']} frames, built "
                  f"{m['built_at']}, {m['res']*1000:.0f} mm cells "
                  f"(rebuild after the paper moves)")

        # Where the object is dropped: a fixed pose recorded from the arm when
        # it was parked by hand (record_place_pose.py).  There is no bin or
        # cloth any more, so every cycle returns to this point and opens.
        place_json = json.loads((HOME / "place_pose.json").read_text())
        drop_pose = np.asarray(place_json["tool_pose"], dtype=float)
        # The joint angles that were recorded with it: a joint-space move to
        # them is how the arm re-orients for the drop without asking the
        # firmware to solve a straight Cartesian path through a half turn.
        drop_q = [float(v) for v in place_json.get("q_rad", [])] or None
        print(f"      drop pose (fixed, tool): {np.round(drop_pose, 4)}")
        print(f"      drop flange            : "
              f"{np.round(np.r_[flange_point(drop_pose), drop_pose[3:]], 4)}")
        if args.execute:
            # Whatever the last run left behind has to be cleared first.  An
            # emergency stop latches a state that enable() alone does not
            # clear: the joint moves still work, but every Cartesian move is
            # rejected with "未使能 (笛卡尔门禁 cart_gate_ok)".  The documented
            # order is reset() -> clear_faults() -> enable().
            _t = time.monotonic()
            if st.faulted or not st.enabled:
                print(f"      arm not ready (enabled={st.enabled} "
                      f"faulted={st.faulted}) -- reset + clear_faults")
                for name, fn in (("reset", arm.reset),
                                 ("clear_faults", arm.clear_faults)):
                    try:
                        fn()
                    except Exception as exc:  # noqa: BLE001
                        print(f"        {name}: {type(exc).__name__}: {exc}")
                time.sleep(0.2)
                st = arm.get_state(refresh=True).value
            if st.faulted:
                print("      fault:", st.fault_detail); return
            arm.enable()
            deadline = time.time() + 3.0
            while not arm.get_state(refresh=True).value.enabled:
                if time.time() > deadline:
                    raise RuntimeError("enable did not take effect")
                time.sleep(0.02)
            _mark("启动: enable 等待生效", time.monotonic() - _t)
            print("      movej_sync home first -- the camera needs a clear view")
            move_home(arm, home_q, args.speed_joint)
            print("      at home")

        geom = gripper_line(arm)
        print(f"      gripper {np.round(geom['flange'],3)} -> "
              f"{np.round(geom['tip'],3)}")

        grip = None
        if args.execute:
            print("      gripper")
            _t = time.monotonic()
            grip = setup_gripper(args)
            _mark("启动: 夹爪使能 + 张到 74mm", time.monotonic() - _t)
            if args.stage in ("grasp", "place") and grip is None:
                print("      aborting before moving: this stage needs the gripper")
                return

        # move_p silently does nothing on this firmware when the target needs a
        # large wrist reorientation; move_l plans the straight Cartesian path
        # point by point and reports failures instead.
        arm.move_timeout = 60.0
        _t = time.monotonic()
        client = AnyGraspClient(args.ip)
        _mark("启动: AnyGrasp 客户端", time.monotonic() - _t)

        cycle = 0
        picks = 0
        idle = 0
        misses = 0
        # ANYGRASP ONLY: there is no second or third method any more.  A miss
        # is retried with the model's own next candidate for the SAME object
        # (target_xy keeps it from drifting to a neighbour); the descent is the
        # same 30 mm on every attempt (operator's call, 2026-11-19).
        target_xy = None
        # ONE WORKSPACE, NO BOX PHASES (operator's call, 2026-11-25): the two
        # quads marked on the paper are a single grasp area.  Every object
        # inside either of them is a candidate, the model decides which one is
        # grasped, and the release spot is drawn from the union of both.  The
        # earlier blue->red / red->blue alternation picked a box first and let
        # AnyGrasp see only that box's objects, which also meant an empty box
        # made the loop idle while the other box was still full.
        while True:
            cycle += 1
            print(f"[cycle {cycle}] capture")
            _cycle_start()
            # The arm is wherever the last cycle left it: at home after
            # start-up or after a FAILED grasp, at the DROP pose after a good
            # one (place_at_pose no longer goes home).  The geometry that
            # masks the arm out of the frame has to describe it where it
            # stands NOW, so it is re-read here instead of once at start-up.
            _t0 = time.monotonic()
            scene = _NEXT_SCENE["scene"]
            if scene is not None:
                _NEXT_SCENE["scene"] = None
                geom = scene["geom"]
                # Candidates are only valid for the frame they were found in.
                _pre = _NEXT_SCENE.pop("cands", None)
                print("      (frame + candidates taken at the drop point "
                      "last cycle, with the object still in the jaws)")
            else:
                _NEXT_SCENE.pop("cands", None)     # stale: another frame
                _pre = None
                geom = gripper_line(arm)
                scene = look(geom)
            _t_look = time.monotonic() - _t0
            _mark("look 合计", _t_look)
            remaining = pickable_blobs(scene, geom)
            # Idle polls would otherwise write three files every few seconds.
            report_scene(scene, dump=bool(remaining) or idle == 0)
            print(f"      pickable objects in the marked area: {len(remaining)}")
            for b in remaining[:6]:
                print(f"        ({b['center'][0]:+.3f},{b['center'][1]:+.3f})"
                      f"  {b['area']} px")

            if not remaining:
                if not args.loop:
                    print("      white area is clear -- done")
                    return
                idle += 1
                print(f"      nothing to pick -- looking again in "
                      f"{args.idle_s:g}s (Ctrl+C to stop)")
                if idle == IDLE_RETURN_HOME_AFTER and args.execute:
                    print(f"      {idle} empty looks in a row -- returning home")
                    try:
                        move_home(arm, home_q, args.speed_joint)
                    except Exception as exc:    # noqa: BLE001 - never stop the loop
                        print(f"      (return home failed: "
                              f"{type(exc).__name__}: {exc})")
                    idle = 0
                time.sleep(args.idle_s)
                continue
            idle = 0

            # The model's own grasp, every time.  No fallback method exists in
            # this script on purpose: if the model proposes nothing usable, the
            # cycle says so and looks again rather than inventing a grasp.
            print("[3/5] AnyGrasp")
            _t = time.monotonic()
            client.wait_ready(10)
            _mark("AnyGrasp 就绪检查", time.monotonic() - _t)
            # Windows are centred on the objects `remaining` already lists, so
            # the model sees each one in the middle of its crop rather than
            # wherever a fixed grid happens to put it.
            if _pre is not None:
                print("      candidates: already solved at the drop pose")
                cands = _pre
                _t_det = 0.0
            else:
                _t1 = time.monotonic()
                cands = detect_candidates(client, scene, remaining)
                _t_det = time.monotonic() - _t1
                _mark("AnyGrasp 合计", _t_det)
            print("[4/5] filter")
            _t2 = time.monotonic()
            _ik_reset()
            chosen, _ = select_grasp(arm, args, scene, cands, home_q,
                                     drop_q=drop_q, target_xy=target_xy,
                                     which=None,
                                     attempt_group=misses // 3)
            print(f"      timing: look {_t_look:.2f} s   detect {_t_det:.2f} s   "
                  f"select {time.monotonic() - _t2:.2f} s")
            _mark("选解 select (含 IK)", time.monotonic() - _t2)
            _ik_report("  其中 IK 合计")
            if chosen is None:
                print("      AnyGrasp proposed nothing usable -- looking again "
                      f"in {args.idle_s:g}s (Ctrl+C to stop)")
                if not args.loop or not args.execute:
                    return
                time.sleep(args.idle_s)
                continue
            describe_candidate(chosen)
            # Remember what this attempt aims at: if the grasp fails, the next
            # METHOD is applied to this same object (TARGET_RADIUS), and the
            # log says so instead of silently moving to a neighbour.
            _blob = chosen.get("blob")
            if _blob is not None:
                _new_t = np.asarray(_blob["center"], float)[:2]
                if (target_xy is not None and
                        float(np.linalg.norm(_new_t - target_xy)) > TARGET_RADIUS):
                    print("      a different object is the target now -- the "
                          "retry ladder restarts at candidate #1")
                    misses = 0
                target_xy = _new_t
            _gx, _gy = (float(v) for v in np.asarray(chosen["pos"], float)[:2])
            _descent = DESCENT_MM
            # The left/right label died with the two drawn boxes (2026-11-26:
            # one sheet); the seam constant is kept only for the two-sheet
            # camera correction, not for naming where the grasp is.
            print(f"      grasp target ({_gx:+.3f},{_gy:+.3f}), "
                  f"descent {_descent:.0f} mm")

            if not args.execute:
                print("      dry run -- nothing moved.  Add --execute to run it.")
                return

            print("[5/5] move")
            try:
                placed = grasp_and_place(arm, grip, args, chosen,
                                         drop_pose, home_q, drop_q,
                                         descent_mm=_descent, client=client,
                                         scene=scene, drop_quad=None)
            except (LiteArmError, KeepOutViolation) as exc:
                # A reply-pairing desync (see abandon_cycle), or a planned path
                # that would take the arm past the wall, used to end the whole
                # run with a traceback.  One cycle is worth less than the run:
                # report it, rebuild the session, keep going.
                if not abandon_cycle(arm, grip, home_q, args, exc):
                    return
                continue
            if placed == "retry":
                misses += 1
                print(f"      empty grasp #{misses} -- retrying the same "
                      f"object with AnyGrasp, same {DESCENT_MM:.0f} mm descent")
                continue
            if not placed:
                return
            misses = 0
            target_xy = None
            picks += 1
            if not args.loop:
                return
            if args.max_cycles and picks >= args.max_cycles:
                print(f"      reached --max-cycles {args.max_cycles} -- stopping")
                return
    except KeyboardInterrupt:
        # The arm is NEVER disabled and NEVER emergency-stopped from here.
        #   * disable() cuts the position loop -- the arm drops under gravity
        #     (manual);
        #   * an emergency stop latches a state that a bare enable() cannot
        #     clear, and the firmware then refuses every Cartesian move with
        #     "未使能 (笛卡尔门禁 cart_gate_ok)" -- measured, that is what broke
        #     the run after one Ctrl+C.
        # A move the firmware has already accepted runs to its own end; Ctrl+C
        # only stops the NEXT one.
        print("\n      Ctrl+C -- loop stopped.")
        if _MOTION["active"]:
            print("      a motion was in flight: the firmware finishes it on "
                  "its own.  The arm stays ENABLED and holding -- if it must "
                  "be stopped now, that is a decision for Studio, not for this "
                  "script.")
        else:
            print("      The arm is still enabled and holding its pose; "
                  "disable it from Studio if needed.")
    finally:
        camera_close()          # the stream is kept open between captures
        arm.close()


if __name__ == "__main__":
    main()

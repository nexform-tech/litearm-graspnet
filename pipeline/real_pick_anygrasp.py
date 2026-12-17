"""Real-machine AnyGrasp pick-and-place, one object or a whole table.

Order matters: with ``--execute`` the arm first goes to its home pose, and only
then is the frame captured.  Capturing first would often see the gripper parked
right over the object, which both hides it and fills AnyGrasp with candidates
on the robot itself.

Everything after the capture is object-agnostic filtering: width 12-85.4 mm
(the jaw stroke), on the table, not on the robot, fingers clear of the table,
firmware IK solvable from home with joint margin, pre-grasp solvable.  The
model's own order breaks ties, and the first survivor wins.

Hard rule from the operator: the FLANGE never goes below 0.29 m while grasping,
so the grasp centre never goes below FLANGE_MIN_Z - 0.160835.

The whole black cloth -- not just its black pixels -- is excluded: the mat is
found as a filled outer contour, so an object lying *on* the cloth is excluded
too (see :func:`find_black_region`).

Run modes::

    python real_pick_anygrasp.py                     # dry run, one frame
    python real_pick_anygrasp.py --execute           # one object, stop above it
    python real_pick_anygrasp.py --execute --stage place   # one object, place it
    python real_pick_anygrasp.py --execute --loop    # run until Ctrl+C

``--loop`` re-captures after every cycle, so each pick is planned from a fresh
frame.  It never exits on its own: while the white area has objects it keeps
picking and placing, and while it is empty it looks again every ``--idle-s``
seconds (default 3).  Stop it with Ctrl+C.  The arm is never disabled and
never emergency-stopped from this script: an emergency stop latches a state
that only reset() + clear_faults() + enable() clears, and disable() lets the
arm drop.  A move already accepted by the firmware finishes on its own.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

from litearm_paths import ROOT

HOME = ROOT
sys.path.insert(0, str(HOME))

from extrinsics import R_BASE_CAM, P_BASE_CAM, OFFSET, cam_to_base  # noqa: E402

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
PAPER_PLANE_A = -0.026666
PAPER_PLANE_B = -0.014234
PAPER_PLANE_C = +0.034687

#: The D435i's depth reads this much NEAR at the working distance, so every
#: depth-derived point lands that much HIGHER in the base frame than the arm's
#: own coordinates.  Measured twice on 2026-11-18: nine touch points put the
#: sheet at -14.0 mm while the depth through the same pixels said +19.8 mm
#: (spread 1.2 mm), and the whole sheet reads +25 mm against the calibrated
#: -13 mm.  It is added to the raw depth in capture(), which puts the model's
#: poses, the object heights, the plane fit and the calibrated floor into ONE
#: frame -- without it pos.z = max(model z, floor) takes the model's vote every
#: time and the pads close 38 mm above the object ("74 -> -0.1 mm, EMPTY").
DEPTH_OFFSET_MM = 38.0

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
#: (flange ~0.172 for a vertical grasp on this table) -- enough for the
#: deepest retry (38 + 8 mm descent -> flange 0.156) -- while still keeping
#: the fingertip ~10 mm above the paper if anything ever bypasses the pad floor.
#: CHANGE THIS whenever the table height changes.
FLANGE_MIN_Z = 0.155
GRASP_CENTRE_MIN_Z = FLANGE_MIN_Z - TCP_GRASP_CENTRE

# Sanity band around the known table height, nothing more.  Its only job is
# to reject candidates that are not standing on the table at all: black
# objects read far on the RealSense (a black cable measured +107 mm here), and
# a grasp in mid-air wastes a whole cycle.  The band is wide on purpose -- the
# white-paper estimate has moved by 2-3 cm between frames, so a tight band
# would reject real objects.  It is NOT a table-height measurement.
GRASP_Z_RANGE = (-0.060, 0.080)
#: xmin xmax ymin ymax -- the paper's footprint in the base frame.
#: 2026-11-18: re-measured after the setup was rebuilt (the sheet now spans
#: x -0.389..+0.187, y +0.153..+0.549, measured from 259k white pixels through
#: the re-calibrated extrinsics).  The old box (-0.25..0.15, 0.30..0.55) cut
#: off the -x AND -y halves of the sheet -- the two blocks on it sat at y ~0.23
#: and every candidate aimed at them died as "xy (-0.00,0.27)".  A margin of
#: ~3 cm is kept inside the measured footprint.
XY_LIMITS = (-0.36, 0.17, 0.20, 0.53)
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
#: descend wide and close on force), so a permissive floor costs nothing;
#: the ring/sliver protections live in their own checks.
WIDTH_RANGE = (0.006, 0.137)
APPROACH = 0.03
APPROACH_TRIES = (0.03, 0.02, 0.015)

#: How far past the planned grasp point the descent ends, by WHICH OF THE TWO
#: PAPER SHEETS the grasp point is on (operator's rule, 2026-11-18).
#:
#: The paper is two sheets and they do not read the same height, so one number
#: for the whole table was always wrong on one half.  The split is the seam
#: between them, which is a straight line in the BASE frame: a vertical line in
#: the image is a plane in space, and a plane cuts the paper in a line.  Fitted
#: by unprojecting the seam column of the operator's photo (u = 624 of 1200,
#: the dark slot between the sheets) at seven rows onto the paper plane from
#: paper_map.npz -- the fit has no residual:
#:
#:     x = SEAM_X0 + SEAM_DX_DY * y          (metres, base frame)
#:
#: Image-left is the LARGER base x here (this camera looks down with +x to the
#: left of the frame): the circled sheet is x > seam, the other one is x < seam.
#:
#: Both numbers use the same scale as --descent-mm: 30 mm stops exactly at the
#: planned grasp point, where the lowest pad corner sits on the 6 mm floor, and
#: every extra millimetre spends one of those six.  So 32 leaves 4 mm and 38
#: presses the pads 2 mm INTO the sheet -- before the arm's own vertical error
#: (+-2..4 mm measured).  That is the operator's call for these two sheets, not
#: a recommendation.
SEAM_X0 = -0.1313
SEAM_DX_DY = 0.0413
DESCENT_LEFT_MM = 32.0                # circled sheet, image left
DESCENT_RIGHT_MM = 38.0               # the other sheet, image right


def descent_mm_at(x, y):
    """Descent for a grasp point: image-left sheet 32 mm, image-right 38 mm."""
    return (DESCENT_LEFT_MM if float(x) > SEAM_X0 + SEAM_DX_DY * float(y)
            else DESCENT_RIGHT_MM)


#: Retrying the SAME object goes deeper by this much each time, and by no more
#: than DESCENT_EXTRA_MAX_MM in total (operator's rule, 2026-11-18: +2 mm per
#: attempt, at most +8).  It is an offset on top of the sheet's base descent,
#: so the ladder is 32 -> 34 -> 36 -> 38 -> 40 on the circled sheet and
#: 38 -> 40 -> 42 -> 44 -> 46 on the other one.
#:
#: The budget matters: every extra millimetre past the base spends the pad
#: corner's floor (base 32 leaves 4 mm, base 38 is already 2 mm INTO the
#: sheet).  At +8 the corner is 6 mm under the paper on the circled sheet and
#: 10 mm under it on the other one -- before the arm's own +-2..4 mm vertical
#: error.  A deep miss presses the table, so this is a ladder to climb only on
#: an object that kept escaping, and it resets as soon as the target changes.
DESCENT_STEP_MM = 2.0
DESCENT_EXTRA_MAX_MM = 8.0


def descent_extra_mm(step):
    """Extra descent for retry number *step* on one object: +2 mm each, cap +8."""
    return min(DESCENT_STEP_MM * max(0, int(step)), DESCENT_EXTRA_MAX_MM)
# Jaw speed for every gripper move: open, close and the grasp's closing ramp.
# 40 mm/s is slower than the 50 mm/s SDK default and well under the ~73 mm/s
# the torque budget is sized for (ServoConfig.max_fb_vel_rad_s = 1.0 rad/s).
GRIP_SPEED_MM_S = 40.0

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
GRIPPER_R = 0.09
#: Half the widest aperture this rig can physically reach (the 85.45 mm stroke
#: the URDF quotes is not what the jaws do: measured "opening 80.7 mm (target
#: 85)").  Used only to clip a ring's descent opening; open() itself is capped
#: at WORK_STROKE_MM, which is lower.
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
#: table is ~24 mm wide and a ring descends at ~29 mm.
WORK_STROKE_MM = 74.0
#: Opening the pipeline asks for when it has no specific one.  Must stay below
#: WORK_STROKE_MM, or the request can never be satisfied (reach_tol is 0.02 rad
#: = 1.47 mm, so a target closer than ~1.5 mm to where the jaws already are is
#: reported as "not reached" without moving).
PASS_OPEN_MM = 72.0
#: A close that moves the jaws less than this did not close at all.  The jaws
#: never travel 0 mm on a real object, and on this unit the second close of a
#: session travels exactly 0.
MIN_CLOSE_MM = 5.0
#: "The jaws are shut -- there is no opening left", in mm of jaw opening.
#:
#: The SDK already defines the zero: ``GripperState.position_mm`` is 0 mm AT
#: THE CALIBRATED CLOSED LIMIT (litegrip gripper.py, ``get_state``:
#: ``(pos_closed_rad - position_rad) * close_sign * rad_to_mm``), and the limit
#: is the number the pads press when the jaws are empty.  So "closed" is a
#: threshold on that number -- no other bookkeeping is needed.
#:
#: 2 mm is the operator's call (2026-11-18), and it is where the measurements
#: leave room.  On this rig an empty close runs all the way to 0.2 mm (measured
#: twice), while a real grip stops far short of it: a ring wall pinches at
#: 4.8 / 6.2 / 8.2 mm (three measured grasps), a block at its own width
#: (>= 12 mm).  So "shut" has to be below ~4 mm, and 2 mm keeps a margin on
#: both sides.  The earlier 5 mm sat INSIDE the ring range and declared a held
#: ring empty -- the pipeline then opened the jaws and dropped it ("it grabbed
#: and let go", 2026-11-18).
#:
#: It is used twice, and both are the same question:
#:   1. right after the close -- a close that ends this narrow found nothing;
#:   2. while the object is CARRIED -- grasp() leaves its last MIT frame in
#:      force (kp=kd=0, feed-forward torque), so a lost object lets the pads
#:      run to that closed stop and the next read says so.  An object that
#:      twists out sideways WITHOUT letting the pads close is the one case this
#:      cannot see -- there is no force sensing to fall back on.
CLOSED_MM = 2.0
#: How long the arm holds still at the pre-grasp once the lift is done, and how
#: often the jaws are read inside it.  The arm does not move during this -- it
#: is a dwell, not a move -- so a slip that is going to happen has to show up
#: in the opening here.  Each read costs a 0xCC round trip (~50 ms), so 1 s at
#: 0.1 s spacing gives 7-10 real measurements.
HOLD_CHECK_S = 1.0
HOLD_CHECK_PERIOD_S = 0.1


def jaw_opening_mm(grip, refresh=True):
    """The jaw opening right now, in mm (0 = shut on the calibrated stop).

    ``refresh_status()`` first: the motor only answers frames it receives, and
    after ``grasp()``'s force hold there are none, so a bare ``get_state()``
    hands back the reading from the end of the close -- for ever (litegrip
    ``get_state``: "the readings stay cached however long the caller waits").
    0xCC is a request, not a command: it does not change the output.

    ``refresh=False`` is for sampling DURING grasp(): the close is already
    streaming control frames at 200 Hz, so every read is answered on its own
    and the extra request would only add traffic to a moving loop.
    """
    if refresh:
        grip.refresh_status()
    return float(grip.get_state().position_mm)


class JawWatch:
    """Sample the jaw opening WHILE the arm carries the object.

    The check after the lift is one moment in time.  Everything after it -- the
    100 mm lift clear, the joint-space swing, the lowering -- shakes the object
    just as hard, and a shallow grip (measured once: 0.3 mm of engagement on an
    object's top edge) comes free there.  With the 10 N feed-forward torque
    latched, a lost object lets the pads run to their closed limit, so reading
    the opening a few times a second is enough to place the loss in time.

    It reads only (refresh_status + get_state); the main thread does not touch
    the gripper during the carry, so nothing is contended and nothing moves.
    """

    def __init__(self, grip, period_s=0.3, refresh=True):
        self._grip = grip
        self._period = float(period_s)
        self._refresh = bool(refresh)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._t0 = time.monotonic()
        self.low_mm = float("inf")
        self.lost_at_s = None
        self.samples: list[float] = []      # every reading, in mm

    def _run(self):
        while not self._stop.is_set():
            try:
                mm = jaw_opening_mm(self._grip, refresh=self._refresh)
            except Exception:               # noqa: BLE001 - a read is not vital
                break
            self.samples.append(mm)
            if mm < self.low_mm:
                self.low_mm = mm
            if mm <= CLOSED_MM and self.lost_at_s is None:
                self.lost_at_s = time.monotonic() - self._t0
            self._stop.wait(self._period)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        return self.low_mm, self.lost_at_s
#: Depth of one finger along the closing axis, at the tip.
#:
#: Measured from litegrip-description/meshes/gripper_slider_link1.STL: the
#: bottom 4 mm of the finger spans x -1.0..22.0 mm, and the finger's footprint
#: there (the part that would meet an object lying on the table) is 23 x 35 mm
#: with a minimal enclosing circle of radius 19.0 mm.  It matters for rings:
#: the finger that goes inside the hole has to fit through it, which is why a
#: ring is grasped with the jaws only part-open.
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
#: Narrowest opening the pipeline will command for a ring descent.  Below this
#: the two pads are effectively touching and the pose is not worth executing.
MIN_DESCEND_MM = 6.0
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
#: Raised from 2 to 6 mm on the operator's call: the fitted paper plane has a
#: 2.3 mm residual and the paper itself tilts 8.5 deg, which over a 34 mm pad
#: face is another couple of millimetres, so a 2 mm gap is inside the
#: measurement error.  6 mm is the gap that survives it.
#:
#: The cost is grip depth, and it is real: every millimetre of gap is a
#: millimetre the tips cannot go into the object.  Earlier the number was
#: pushed the other way for exactly that reason -- at 7 mm (measured at the
#: TIP, i.e. ~13 mm at the corner of a tilted pad) a 10 mm roll of tape left
#: only 2-3 mm of overlap and the jaws closed on air.  A tilted grasp on a
#: short object can therefore become impossible, which is why the tip's depth
#: against the object's own surface is printed next to it.
FINGER_MARGIN = 0.006
#: cos of the largest tilt from vertical this arm will execute.  1.0 = straight
#: down, no tilt at all.
#:
#: A tilted grasp puts its fingertips 15.8*sin(tilt) mm to the side of the
#: grasp point, so "which side of the ring wall is the finger on" stops being
#: predictable -- at 16 deg it is a 4.4 mm offset.  Straight down makes the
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
# The dark mat is far darker than anything else on the paper.
BLACK_MAX_V = 70
BLACK_MIN_AREA = 3000
BLACK_DEPTH_MM = (450, 800)
# AnyGrasp input windows: 300 px square, 4x upscale, three across
# the workspace.  Full-frame input misses small objects entirely.
ROI_SIZE = 300
ROI_SCALE = 4.0
ROI_Y = 390
ROI_CENTRES = (480, 666, 850)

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
def capture():
    import pyrealsense2 as rs
    W, H = 1280, 720
    pipe = rs.pipeline(); cfg = rs.config()
    cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, 30)
    prof = pipe.start(cfg)
    try:
        s = prof.get_device().first_depth_sensor(); sc = s.get_depth_scale()
        if s.supports(rs.option.emitter_enabled):
            s.set_option(rs.option.emitter_enabled, 1.0)
        align = rs.align(rs.stream.color)
        # The D435i needs a moment after start(): the first frames carry a
        # different exposure and its depth can read ~20 mm off, which is
        # enough to move the table reference out of tolerance.
        for _ in range(30):
            pipe.wait_for_frames()
        time.sleep(0.5)
        # Median of several aligned frames: a single frame carries enough
        # depth noise to shift every AnyGrasp candidate by a centimetre.
        rgbs, depths = [], []
        for _ in range(5):
            fs = align.process(pipe.wait_for_frames())
            rgbs.append(np.asanyarray(fs.get_color_frame().get_data()).copy())
            depths.append(np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32))
        bgr = rgbs[len(rgbs) // 2]
        depth = (np.median(np.stack(depths), axis=0) * sc * 1000)
        # Put the depth into the ARM's frame (see DEPTH_OFFSET_MM): it reads
        # 38 mm near at this distance, which would otherwise lift every
        # depth-derived height -- the model's grasp z included.
        depth = np.clip(depth + DEPTH_OFFSET_MM, 0, 65535).astype(np.uint16)
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
        return bgr, depth, K
    finally:
        pipe.stop()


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
    return white, ys, xs, cam @ R_BASE_CAM.T + P_BASE_CAM + OFFSET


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


def object_centroids(bgr, depth_mm, K, mat_mask, height=None):
    """Centroids of everything that is not paper, mat or background.

    ``height`` (height over the fitted paper, metres) is optional: when it is
    given, the geometry -- centroid, footprint, short side -- is taken from the
    pixels that are actually raised, so a contact shadow cannot drag the centre
    off the object.  If too few pixels clear the threshold (a dark object whose
    depth is poor), the whole component is used as before.
    """
    import cv2 as _cv2
    hsv = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2HSV)
    # coloured or dark, and at table distance
    obj = (((hsv[:, :, 1] > OBJECT_MIN_S) | (hsv[:, :, 2] < 100)) &
           (depth_mm > 450) & (depth_mm < 800))
    if mat_mask is not None:
        obj &= ~mat_mask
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
        base = pts @ R_BASE_CAM.T + P_BASE_CAM + OFFSET
        # Drop the sheet and the shadow it carries -- see SHADOW_MAX_HEIGHT.
        if height is not None:
            hh = height[ys[keep], xs[keep]]
            raised = np.isfinite(hh) & (hh > SHADOW_MAX_HEIGHT)
            if raised.sum() >= max(50, int(0.4 * hh.size)):
                base = base[raised]
                z = z[keep][raised]
                ys, xs = ys[keep][raised], xs[keep][raised]
                keep = np.ones(z.shape, bool)
        centre = base.mean(axis=0)
        zc = float(np.median(z[keep]))
        # Orientation and size from the footprint in the BASE frame, not from
        # the pixel silhouette.  The camera looks at the table ~25 deg off
        # vertical, so a pixel-space min-area rectangle describes the oblique
        # projection of a 3-D object, not any of its faces: measured on a
        # standing 20 x 11 x 16 mm block, the pixel rectangle's short side was
        # 49.6 deg while the block's real long edges (from its base-frame
        # footprint) run at 126.8 deg, whose normal is 36.8 -- 12.8 deg of
        # misalignment the pads would feel.  The same rectangle taken on the
        # footprint lands on the real edge and its short side is the face
        # normal, which is what "close perpendicular to the grasped face" means.
        xy_mm = (base[:, :2] * 1000.0).astype(np.float32).reshape(-1, 1, 2)
        rect = _cv2.minAreaRect(xy_mm)
        box = _cv2.boxPoints(rect)
        e1 = box[1] - box[0]
        e2 = box[2] - box[1]
        # Close across the SHORTER side: the jaws travel along the object's
        # small horizontal dimension, so the pads meet its large faces flush.
        d = e1 if np.linalg.norm(e1) <= np.linalg.norm(e2) else e2
        nrm = float(np.linalg.norm(d))
        yaw = (np.r_[d / nrm, 0.0] if nrm > 1e-6 else None)

        # A cube breaks that: its footprint is a square, and the min-area
        # rectangle of a square fits 0, 45 and 90 deg equally well, so a bit of
        # corner rounding is enough for "the short side" to come out on the
        # DIAGONAL -- the classic corner grab.  The silhouette's own straight
        # edges are not ambiguous: the longest one runs along the object's large
        # face, and the jaws close ACROSS it.  Use that when the outline really
        # has such an edge; otherwise keep the rectangle.
        edge_axis = None
        try:
            hull = _cv2.convexHull(xy_mm)
            long_extent = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
            for eps in (2.0, 3.5):
                poly = _cv2.approxPolyDP(hull, eps, True).reshape(-1, 2)
                if len(poly) < 3:
                    continue
                best_seg = None
                for k in range(len(poly)):
                    seg = poly[(k + 1) % len(poly)] - poly[k]
                    L = float(np.linalg.norm(seg))
                    if best_seg is None or L > best_seg[0]:
                        best_seg = (L, seg)
                if best_seg is None or best_seg[0] < 0.55 * max(long_extent):
                    continue                    # no clean long edge here
                seg = best_seg[1] / best_seg[0]
                edge_axis = np.array([-seg[1], seg[0], 0.0])   # across it
                break
        except Exception:  # noqa: BLE001 - geometry can only be made worse
            edge_axis = None
        if edge_axis is not None:
            yaw = edge_axis
        # Size from percentiles along those two axes: a rectangle built from
        # the footprint is inflated by depth outliers (39 x 22.7 mm for that
        # same 20 x 11 mm block), and the width that matters is where the bulk
        # of the points are.
        if yaw is not None:
            u2 = yaw[:2]
            v2 = np.array([-u2[1], u2[0]])
            s2 = base[:, :2] * 1000.0
            across = s2 @ v2
            short_mm = float(np.percentile(across, 95) - np.percentile(across, 5))
            along = s2 @ u2
            long_mm = float(np.percentile(along, 95) - np.percentile(along, 5))
        else:
            short_mm = long_mm = 0.0

        def _back(px, py):
            return np.array([(px - K[0, 2]) * zc / K[0, 0],
                             (py - K[1, 2]) * zc / K[1, 1], zc]) @ R_BASE_CAM.T

        side1 = short_mm / 1000.0
        side2 = long_mm / 1000.0

        # The GEOMETRIC centre of the footprint -- what the jaws should close
        # around -- as opposed to `centre`, the mean of the visible 3-D points.
        # The camera looks at the table 25 deg off vertical, so the figure also
        # contains the object's near side face, and averaging every pixel drags
        # the mean toward the camera: measured 2-6 mm on real objects, always in
        # that direction.  The min-area rectangle's centre is the centre of the
        # projected silhouette and carries no such bias.  Refuse it when it
        # disagrees wildly (a blob with outlier points produced a rect centre
        # 2 m away), and fall back to the mean there.
        centre_geo = np.asarray(rect[0], float) / 1000.0      # rect is in mm
        if (not np.all(np.isfinite(centre_geo))
                or float(np.linalg.norm(centre_geo - centre[:2])) > 0.03):
            centre_geo = np.asarray(centre[:2], float).copy()

        # A ring (a roll of tape) has a hole, and the hole centre -- not the
        # blob centroid -- is the true centre: the centroid is biased by
        # whatever part of the ring the colour mask missed (measured 7.7 mm on
        # the tape).  Reported for inspection only: select_grasp() does not
        # gate on it any more, so a ring is grasped wherever the model says.
        ring_center = r_in = r_out = None
        bx, by = int(st[i, _cv2.CC_STAT_LEFT]), int(st[i, _cv2.CC_STAT_TOP])
        bw, bh = int(st[i, _cv2.CC_STAT_WIDTH]), int(st[i, _cv2.CC_STAT_HEIGHT])
        comp = (lab[by:by + bh, bx:bx + bw] == i).astype(np.uint8)
        cc, _ = _cv2.findContours(comp, _cv2.RETR_EXTERNAL,
                                  _cv2.CHAIN_APPROX_SIMPLE)
        filled_c = np.zeros_like(comp)
        _cv2.drawContours(filled_c, cc, -1, 255, thickness=_cv2.FILLED)
        hole = ((filled_c > 0) & (comp == 0)).astype(np.uint8)
        if hole.any():
            hn, _hl, hst, hcen = _cv2.connectedComponentsWithStats(hole)
            if hn > 1:
                j = 1 + int(np.argmax(hst[1:, _cv2.CC_STAT_AREA]))
                hole_area = int(hst[j, _cv2.CC_STAT_AREA])
                if hole_area >= 300:
                    mm_per_px = zc * 1000.0 / K[0, 0]
                    # _back() is rotation-only (it exists for side lengths,
                    # where the translation cancels); add it back here.
                    ring_center = _back(bx + float(hcen[j][0]),
                                        by + float(hcen[j][1])) \
                        + P_BASE_CAM + OFFSET
                    r_in = float(np.sqrt(hole_area / np.pi)
                                 * mm_per_px / 1000)
                    r_out = float(np.sqrt(int((filled_c > 0).sum()) / np.pi)
                                  * mm_per_px / 1000)

        out.append({"center": centre, "centre_xy": centre_geo,
                    "area": int(a), "yaw": yaw,
                    "short_m": min(side1, side2),
                    "ring_center": ring_center, "r_in": r_in, "r_out": r_out})
    return out


def find_black_region(bgr, depth_mm, K):
    """Centre and surface height of the dark mat, in the robot base frame."""
    import cv2 as _cv2
    hsv = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2HSV)
    # The gripper is black too and often sits on the mat, so darkness alone
    # merges them.  Keep only pixels at table distance (the arm is closer).
    near = (depth_mm > BLACK_DEPTH_MM[0]) & (depth_mm < BLACK_DEPTH_MM[1])
    mask = ((hsv[:, :, 2] < BLACK_MAX_V) & near).astype(np.uint8) * 255
    mask = _cv2.morphologyEx(mask, _cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, cen = _cv2.connectedComponentsWithStats(mask)
    x0, x1, y0, y1 = XY_LIMITS
    best = None
    for i in range(1, n):
        a = int(st[i, _cv2.CC_STAT_AREA])
        if a < BLACK_MIN_AREA:
            continue
        # Only a cloth lying inside the workspace counts.  With the mat removed
        # the largest black thing in the frame is the background past the
        # table's far edge, and taking that as "the mat" would cut a hole out
        # of the paper region.
        ys_i, xs_i = np.nonzero(lab == i)
        z_i = depth_mm[ys_i, xs_i].astype(float) / 1000.0
        ok = z_i > 0
        if ok.sum() < 50:
            continue
        pts_i = np.stack([(xs_i[ok] - K[0, 2]) * z_i[ok] / K[0, 0],
                          (ys_i[ok] - K[1, 2]) * z_i[ok] / K[1, 1],
                          z_i[ok]], axis=1)
        c_i = (pts_i @ R_BASE_CAM.T + P_BASE_CAM + OFFSET).mean(axis=0)
        if not (x0 <= c_i[0] <= x1 and y0 <= c_i[1] <= y1):
            continue
        if best is None or a > best[0]:
            best = (a, i)
    if best is None:
        return None
    _, i = best
    ys, xs = np.nonzero(lab == i)
    z = depth_mm[ys, xs].astype(float) / 1000.0
    keep = z > 0
    if keep.sum() < 50:
        return None
    ys, xs, z = ys[keep], xs[keep], z[keep]
    pts = np.stack([(xs - K[0, 2]) * z / K[0, 0],
                    (ys - K[1, 2]) * z / K[1, 1], z], axis=1)
    base = pts @ R_BASE_CAM.T + P_BASE_CAM + OFFSET
    centre = base.mean(axis=0)
    # The whole mat footprint, holes filled: anything lying on the cloth --
    # including objects that are not black -- counts as "on the mat".
    area = np.zeros(depth_mm.shape, np.uint8)
    contour_mask = (lab == i).astype(np.uint8)
    cnts, _ = _cv2.findContours(contour_mask, _cv2.RETR_EXTERNAL,
                                _cv2.CHAIN_APPROX_SIMPLE)
    _cv2.drawContours(area, cnts, -1, 255, thickness=_cv2.FILLED)
    mask_bool = area.astype(bool)
    return {"center": centre, "pixels": int(best[0]), "mask": mask_bool,
            "bounds": (float(base[:, 0].min()), float(base[:, 0].max()),
                       float(base[:, 1].min()), float(base[:, 1].max()))}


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
    base = cam @ R_BASE_CAM.T + P_BASE_CAM + OFFSET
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


def blobs_from_height(height, area, depth_mm, K, mat_mask):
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
    if mat_mask is not None:
        mask[mat_mask] = 0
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
    return [b for b in object_centroids(fake, depth_mm, K, mat_mask,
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


def _pixel(scene, p_base):
    """Project a base-frame point into the captured image, or None."""
    K = scene["K"]
    pc = R_BASE_CAM.T @ (np.asarray(p_base, float) - P_BASE_CAM - OFFSET)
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


def on_mat(scene, p_base, pad=6):
    mat = scene["mat"]
    if mat is None:
        return False
    uv = _pixel(scene, p_base)
    if uv is None:
        return False
    u, v = uv
    mask = mat["mask"]
    if not (pad <= u < mask.shape[1] - pad and pad <= v < mask.shape[0] - pad):
        return False
    return bool(mask[v - pad:v + pad, u - pad:u + pad].any())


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


def on_robot(geom, p):
    flange, tip = geom["flange"], geom["tip"]
    seg = tip - flange
    L2 = float(seg @ seg)
    t = 0.0 if L2 < 1e-9 else float(np.clip((p - flange) @ seg / L2, 0, 1))
    return float(np.linalg.norm(p - (flange + t * seg))) < GRIPPER_R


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
    return (TABLE_Z + GRASP_Z_RANGE[0] <= p[2]
            <= TABLE_Z + GRASP_Z_RANGE[1])


def pickable_blobs(scene, geom, min_area=LOOP_MIN_AREA):
    """Object silhouettes that are still waiting on the white paper.

    This is the loop's stop condition: the mat is excluded as a filled area,
    so an item already placed on the cloth stops counting the moment it lands.
    """
    out = []
    for b in scene["blobs"]:
        if b["area"] < min_area:
            continue
        if on_mat(scene, b["center"]):
            continue
        if on_robot(geom, b["center"]):
            continue
        if not in_workspace(scene, b["center"]):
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
    import cv2 as _cv2
    bgr, depth_mm, K = capture()
    mat = find_black_region(bgr, depth_mm, K)
    mat_mask = mat["mask"] if mat else None
    work = find_white_region(bgr, depth_mm, K)
    if work is not None and mat is not None:
        work = work & ~mat["mask"]        # nothing on the cloth is fair game

    plane = fit_paper_plane(bgr, depth_mm, K)
    height = height_above_plane(depth_mm, K, plane) if plane is not None else None
    table = table_area(height)
    colour_blobs = object_centroids(bgr, depth_mm, K, mat_mask, height=height)
    height_blobs = (blobs_from_height(height, table, depth_mm, K, mat_mask)
                    if height is not None else [])

    hsv = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2HSV)
    objects = (((hsv[:, :, 1] > OBJECT_MIN_S) | (hsv[:, :, 2] < 100)) &
               (depth_mm > 450) & (depth_mm < 800))
    if height is not None:
        objects |= ((height > MIN_OBJ_HEIGHT) & (height < MAX_OBJ_HEIGHT) &
                    (table if table is not None else True))
    if mat_mask is not None:
        objects &= ~mat_mask
    objects = _cv2.morphologyEx(objects.astype(np.uint8), _cv2.MORPH_OPEN,
                                np.ones((3, 3), np.uint8)).astype(bool)
    # Fill every enclosed hole with object.  The mask is a silhouette test, and
    # a ring's hole is inside the object: AnyGrasp puts the point of a
    # whole-roll grasp at the centre of the jaw opening, which for a roll of
    # tape is the hole -- white paper to the colour mask, so on_object() called
    # it "bare table" and threw the grasp away.  Measured on the tape: all
    # three candidates near it landed 20 mm (in the hole), 32 mm and 34 mm from
    # the axis, against a black annulus of 22-30 mm, so none of them had a
    # single object pixel under its point.
    hull = _cv2.copyMakeBorder(objects.astype(np.uint8), 1, 1, 1, 1,
                               _cv2.BORDER_CONSTANT, value=0)
    flood = hull.copy()
    ff_mask = np.zeros((hull.shape[0] + 2, hull.shape[1] + 2), np.uint8)
    _cv2.floodFill(flood, ff_mask, (0, 0), 1)      # everything reachable
    objects = (hull | (1 - flood))[1:-1, 1:-1].astype(bool)

    scene = {"bgr": bgr, "depth_mm": depth_mm, "K": K, "mat": mat, "work": work,
            "paper": paper_height(bgr, depth_mm, K),
            "plane": plane, "height": height, "table": table, "objects": objects,
            "blobs": merge_blobs(colour_blobs, height_blobs),
            "n_colour": len(colour_blobs), "n_height": len(height_blobs),
            "geom": geom}
    # The 1 mm rasters the second attempt measures in.  Built lazily per frame;
    # a failure here must never cost a cycle, so it is guarded.
    try:
        scene["local"] = LocalMeasure(scene)
    except Exception as exc:                     # noqa: BLE001
        print(f"      local measurement unavailable: {type(exc).__name__}: {exc}")
        scene["local"] = None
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
    mat = scene["mat"]
    if mat is not None:
        vis[mat["mask"]] = (0.55 * vis[mat["mask"]]
                            + 0.45 * np.array([0, 0, 255])).astype(np.uint8)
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
        mat_px = scene["mat"]["pixels"] if scene["mat"] is not None else 0
        print(f"      paper region: {int(work.sum())} px "
              f"(white paper minus the {mat_px} px mat) -- the workspace")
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
    mat = scene["mat"]
    if mat is None:
        print("      dark mat: not found (only used to exclude grasps now)")
    else:
        above = mat["center"][2] - TABLE_Z
        print(f"      dark mat: centre {np.round(mat['center'],4)} "
              f"({mat['pixels']} px, {above*1000:+.0f} mm above the stored table)")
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
              f"({above*1000:+4.0f} mm)  {b['area']} px  "
              f"short side {b['short_m']*1000:.0f} mm")
    if not dump:
        return
    try:
        import cv2 as _cv2
        # Fixed names, overwritten: a loop that runs for hours must not fill
        # /tmp with one frame per poll.
        dump_scene(scene, Path("/tmp") / "pick_last_capture.png")
        # Raw frame as well: replaying the masks needs the pixels the code
        # actually saw, not the annotated copy.
        _cv2.imwrite("/tmp/pick_last_raw.png", scene["bgr"])
        np.save("/tmp/pick_last_depth.npy", scene["depth_mm"])
        print("      frame saved to /tmp/pick_last_{raw,capture}.png + _depth.npy")
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        print(f"      (could not save the frame: {exc})")


# --------------------------------------------------------------------------
# AnyGrasp
# --------------------------------------------------------------------------
def detect_candidates(client, scene):
    """Run AnyGrasp over the three upscaled windows."""
    import cv2 as _cv2
    bgr, depth_mm, K = scene["bgr"], scene["depth_mm"], scene["K"]
    # A 20 mm object is ~30 px in the full 1280x720 frame and AnyGrasp
    # usually returns nothing for it.  Cropping a 300 px window and
    # upscaling 4x makes it ~120 px, which the model does detect, so the
    # workspace is covered with a few overlapping windows.
    cands = []
    for cx in ROI_CENTRES:
        x0 = int(cx - ROI_SIZE / 2); y0 = int(ROI_Y - ROI_SIZE / 2)
        x0 = max(0, min(x0, bgr.shape[1] - ROI_SIZE))
        y0 = max(0, min(y0, bgr.shape[0] - ROI_SIZE))
        crop = bgr[y0:y0 + ROI_SIZE, x0:x0 + ROI_SIZE]
        dcrop = depth_mm[y0:y0 + ROI_SIZE, x0:x0 + ROI_SIZE]
        big = _cv2.resize(crop, None, fx=ROI_SCALE, fy=ROI_SCALE,
                          interpolation=_cv2.INTER_CUBIC)
        dbig = _cv2.resize(dcrop, None, fx=ROI_SCALE, fy=ROI_SCALE,
                           interpolation=_cv2.INTER_NEAREST)
        K2 = K.copy()
        K2[0, 0] *= ROI_SCALE; K2[1, 1] *= ROI_SCALE
        K2[0, 2] = (K[0, 2] - x0) * ROI_SCALE
        K2[1, 2] = (K[1, 2] - y0) * ROI_SCALE
        got = client.detect(big, dbig, K2)
        print(f"      ROI x={cx}: {len(got)} candidates")
        cands.extend(got)
    print(f"      candidates total: {len(cands)}")
    return cands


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
    deg out: for the ring that turned the planned radial wall pinch into a chord
    squeeze 25 mm past the roll's centre, so no finger ever entered the hole.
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


def vertical_frame(axis_xy, t_ax=(0.0, 0.0, -1.0)):
    """Tool frame whose closing axis (tool Y) is the horizontal *axis_xy*.

    The approach is straight down -- the only orientation this arm can execute
    at table height (see MIN_APPROACH_DOWN) -- so the frame is fully determined
    by which horizontal line the jaws close along.
    """
    t = np.asarray(t_ax, float)
    n_t = float(np.linalg.norm(t))
    if n_t < 1e-9:
        return None
    t = t / n_t
    # Project the closing direction PERPENDICULAR TO THE TOOL AXIS, in 3-D.
    # This used to subtract only the xy part of t ("u - t_xy * (u . t_xy)"),
    # which is a no-op while the tool is vertical (t_xy = 0) but wrong the
    # moment it is tilted: the three columns then stop being orthogonal, the
    # returned "rotation" is not a rotation, and every number derived from it
    # -- the closing axis' vertical component, the pad heights, the Euler
    # angles -- is silently off.  Measured: |R[2,:]| = 0.94 instead of 1.0.
    u = np.r_[np.asarray(axis_xy, float)[:2], 0.0]
    u = u - t * float(u @ t)
    n = float(np.linalg.norm(u))
    if n < 1e-6:
        return None
    u3 = u / n
    return np.column_stack([np.cross(u3, t), u3, t])


def level_jaws_frame(axis_xy, t_model):
    """Tool frame whose CLOSING axis is horizontal -- the two jaws level.

    "抓取轴平行于桌面" (operator's rule, 2026-11-18): the jaws travel in a
    horizontal line, so both pads meet the object at the same height.  The
    approach keeps the model's tilt as far as the frame allows -- ``t`` is the
    model's approach with its part along the closing line removed, which can
    only ever REDUCE the tilt (and with it the pad corner's dip).

    What it does NOT fix: a pad's bottom face is 34.4 mm wide ACROSS this axis,
    and that face is still level only if the tool axis is vertical.  At 20 deg
    the corner stays 17.2 * sin(20) = 5.9 mm below the fingertips.  Levelling
    the jaws removes the other term, (opening/2 + 22) * |closing_z|, which was
    0.9 mm here.
    """
    c = np.array([np.asarray(axis_xy, float)[0],
                  np.asarray(axis_xy, float)[1], 0.0])
    n_c = float(np.linalg.norm(c))
    if n_c < 1e-9:
        return None
    c /= n_c
    t = np.asarray(t_model, float).copy()
    t = t - c * float(c @ t)
    n_t = float(np.linalg.norm(t))
    if n_t < 1e-9:                      # approach lies along the closing line
        return None
    t = t / n_t
    return np.column_stack([np.cross(c, t), c, t])


# --------------------------------------------------------------------------
# Local material measurement: the short axis of the material AT a point
# --------------------------------------------------------------------------
# Ported from probe_anygrasp_localmeasure_20261117.py (operator's request,
# 2026-11-18): this is the SECOND attempt's method.  The object's own mask is
# rasterised at 1 mm/cell and, at the point, the shortest symmetric chord over
# 36 directions (5 deg apart) is the closing axis; the distance transform gives
# the material's thickness there.  Holes stay holes, so a ring's wall, a cup's
# rim and a handle all measure as the material they are -- which the outline
# rectangle of the third (silhouette) method cannot see.
# --------------------------------------------------------------------------
#: Raster resolution for a component's footprint, in the base frame.  1 mm is
#: the depth noise scale; the measurement itself is the distance transform and
#: the chords, so this is a resolution, not a window size.
LOCAL_RES = 0.001
#: Walk step and limit for a chord through the grasp point.
#:
#: 1 mm, as ported.  A finer step was measured and rejected: the occupancy test
#: is per 1 mm cell, so 0.25 mm steps only inflated every chord by 0.5 mm
#: without resolving the ANGLE (a 40 x 12 mm bar still reported 12.5 mm at
#: 70 deg instead of 12 mm at 90).  The raster, not the step, sets the angular
#: resolution -- about 20 deg on a narrow bar, meaningless on a square or a
#: round handle.  The WIDTH it reports is right to half a millimetre, and that
#: is what the opening uses.
CHORD_STEP = 0.001
CHORD_MAX = 0.080
#: Directions covers half a turn, because each one is walked both ways (5 deg).
CHORD_DIRS = 36
#: Chords this close to the shortest one count as tied (see LocalMeasure.at).
CHORD_TIE = 0.001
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
        import cv2 as _cv2
        self.grids = []
        obj = np.asarray(scene["objects"]).astype(np.uint8)
        depth = scene["depth_mm"]
        K = scene["K"]
        n, lab, st, cen = _cv2.connectedComponentsWithStats(obj)
        if n <= 1:
            return
        zs = depth.astype(np.float32) / 1000.0
        vv, uu = np.nonzero(obj & (zs > 0))
        z = zs[vv, uu]
        cam = np.stack([(uu - K[0, 2]) * z / K[0, 0],
                        (vv - K[1, 2]) * z / K[1, 1], z], axis=1)
        base = cam @ R_BASE_CAM.T + P_BASE_CAM + OFFSET
        lbl = lab[vv, uu]
        x0l, x1l, y0l, y1l = XY_LIMITS
        # Measure only the components the pipeline calls objects.  The mask is
        # the union of colour and height, so a shadow line or a raised paper
        # fold can form its own component; it has no blob, and measuring it
        # would let a grasp be planned on the paper's crease (measured on a
        # real frame: 9 mm wide, 12-15 mm "high", accepted by the gate).
        blob_centres = [np.asarray(b["center"][:2], float)
                        for b in scene["blobs"]]
        for i in range(1, n):
            if st[i, _cv2.CC_STAT_AREA] < LOCAL_MIN_AREA:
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
            grid = _cv2.morphologyEx(grid, _cv2.MORPH_CLOSE,
                                    np.ones((2, 2), np.uint8))
            dt = _cv2.distanceTransform(grid, _cv2.DIST_L2, 5) * LOCAL_RES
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
        #
        # The window is 1 mm, not the 3 mm of the probe this was ported from:
        # that probe always passed the model's closing axis as ``u_pref``, and
        # with it the wide window did no harm.  The second attempt here has no
        # model, so the window alone decides -- at 3 mm a 40 x 12 mm bar took
        # its chord 30 deg off the true short side (measured: 13.0 mm at 60 deg
        # instead of 12 mm at 90 deg).
        tied = [r for r in ok if r[0] <= w_min + CHORD_TIE]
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




def is_ring(blob):
    """A blob that is really a ring: it has a hole of a plausible roll size."""
    if blob is None or blob.get("ring_center") is None:
        return False
    return 0.004 < float(blob.get("r_out") or 0.0) < 0.060


#: Extra opening on a ring descent, on top of (r_in + r_out - finger).  The
#: narrow geometric opening (29 mm for a 22/30 mm roll) put the OUTER finger
#: only 10 mm clear of the rim while the inner one sat deep in the hole; on the
#: operator's call the jaws now descend a little wider, which moves the outer
#: finger further from the rim and the inner one nearer the axis, and leaves a
#: longer closing stroke to bite with.
RING_OPEN_EXTRA = 0.008


def ring_open_mm(ring):
    """The opening a ring descends at, in mm: geometric + extra, clamped.

    The upper clamp is the point where the INNER finger's body, 23 mm deep,
    would reach the far wall of the hole: its face sits (r_mid - open/2) from
    the axis and its body runs FINGER_THICKNESS further in.
    """
    r_in, r_out = float(ring["r_in"]), float(ring["r_out"])
    r_mid = 0.5 * (r_in + r_out)
    safe_max = 2.0 * (r_in + r_mid - FINGER_THICKNESS) * 1000.0
    want = (r_in + r_out - FINGER_THICKNESS + RING_OPEN_EXTRA) * 1000.0
    return float(np.clip(min(want, safe_max), MIN_DESCEND_MM,
                         2 * OPEN_HALF_WIDTH * 1000.0))


def ring_grasp_pose(pos, R_our, blob):
    """Convert a ring candidate into the wall pinch the arm can actually make.

    Returns ``(pos, R_our, ring, reason)``.  ``ring`` is None and ``reason`` is
    empty when the blob is not a ring; ``reason`` is non-empty when the ring is
    there but cannot be grasped (the hole is too small for the finger).

    Shared by the pipeline and the probe so the two cannot drift apart.
    """
    if not is_ring(blob):
        return pos, R_our, None, ""
    rc = np.asarray(blob["ring_center"][:2], float)
    r_in, r_out = float(blob["r_in"]), float(blob["r_out"])
    r_mid = 0.5 * (r_in + r_out)
    if r_in <= FINGER_THICKNESS / 2.0 + 0.002:
        return pos, R_our, None, (f"ring: inner radius {r_in*1000:.0f} mm is "
                                  f"too small for a "
                                  f"{FINGER_THICKNESS*1000:.0f} mm finger")
    d = float(np.linalg.norm(pos[:2] - rc))
    u = (pos[:2] - rc) if d >= r_in - 0.005 else np.asarray(R_our[:2, 1])
    n = float(np.linalg.norm(u))
    if n < 1e-6:
        return pos, R_our, None, "ring: no azimuth to place the fingers on"
    u = np.asarray(u, float) / n
    R_new = level_jaws_frame(u, R_our[:, 2])
    if R_new is None:
        return pos, R_our, None, "ring: degenerate closing direction"
    pos = np.asarray(pos, float).copy()
    pos[:2] = rc + u * r_mid
    return pos, R_new, {"r_in": r_in, "r_out": r_out}, ""


def select_grasp(arm, args, scene, cands, home_q, drop_q=None,
                 target_xy=None):
    """Vision gate, then the model's own grasp made reachable, then firmware IK."""
    from anygrasp_client import quat_wxyz_to_R
    from scipy.spatial.transform import Rotation as Rot

    reasons = {}
    survivors = []
    for i, c in enumerate(cands):
        w = float(c["width_m"])
        if not (WIDTH_RANGE[0] <= w <= WIDTH_RANGE[1]):
            reasons[i] = f"width {w*1000:.0f} mm"; continue
        p7 = np.asarray(c["pose7_cam"], dtype=float)
        pos = cam_to_base(p7[:3])
        # WHERE: the paper region, with the mat already cut out of it.
        x0, x1, y0, y1 = XY_LIMITS
        if not (x0 <= pos[0] <= x1 and y0 <= pos[1] <= y1):
            reasons[i] = f"xy ({pos[0]:.2f},{pos[1]:.2f})"; continue
        if scene["work"] is None:
            reasons[i] = "no paper region in this frame"; continue
        if not in_region(scene, pos):
            reasons[i] = "outside the paper region"; continue
        # HOW HIGH: a wide band around the known table height, only to kill
        # mid-air depth artefacts.
        if not (TABLE_Z + GRASP_Z_RANGE[0] <= pos[2]
                <= TABLE_Z + GRASP_Z_RANGE[1]):
            reasons[i] = (f"z {pos[2]:.3f} outside "
                          f"{TABLE_Z + GRASP_Z_RANGE[0]:.3f}"
                          f"..{TABLE_Z + GRASP_Z_RANGE[1]:.3f}"); continue
        if on_mat(scene, pos):
            reasons[i] = "inside the dark-mat area"; continue
        table = scene.get("table")
        uv = _pixel(scene, pos)
        if table is not None and uv is not None and not table[uv[1], uv[0]]:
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

        ring = None
        axis_fixed = False
        plan_note = "model pose"
        if is_ring(blob):
            # ---- rings: one finger THROUGH the hole, pinch the wall -------
            # A whole-roll grip is off by construction unless it is exactly on a
            # diameter (the roll squirts out), so a ring is always converted
            # into a wall pinch -- see ring_grasp_pose().  The jaws then also
            # descend NARROW (the survivor's open_mm): the mounted finger is
            # FINGER_THICKNESS deep and the hole is only 2*r_in across, so at
            # 80.7 mm the inner finger sweeps 37 mm across the hole and comes
            # down on the far wall -- the physical explanation for every
            # "pressed on the roll" failure so far.
            pos, R_our, ring, why = ring_grasp_pose(pos, R_our, blob)
            if why:
                reasons[i] = why
                continue
            axis_fixed = True
            plan_note = "ring"
        elif blob is not None:
            # ---- the model decides WHERE, the object decides HOW -----------
            # The point is the model's: where on an object to grip is the one
            # thing a vertical two-finger gripper cannot derive from a
            # silhouette (a handle, a rim, the clear half of a cluttered
            # thing).  It is overruled only when it is measurably wrong -- off
            # the silhouette, or more than half a short side from the blob's
            # centre, which is the scatter it shows across repeated frames.
            # The closing axis is the model's only while it agrees with the
            # measured short side: a square grabbed 34 deg off its edge is the
            # classic diagonal grasp that squirts the object out, and the
            # measurement is not noisy about which way the edges run.
            short = float(blob.get("short_m") or 0.0)
            centre_xy = np.asarray(blob.get("centre_xy", blob["center"][:2]),
                                   float)
            off_mm = 1000.0 * float(np.linalg.norm(pos[:2] - centre_xy))
            # 0.25, not 0.5: the closing line passes through whichever point
            # survives here, and a 5 mm offset on a 17-22 mm object is a very
            # asymmetric pinch -- measured on a small dark block, the model's
            # point sat 5.1 mm from the centroid, inside the old 0.5 x short
            # (8.6 mm) band, and the grasp kept missing.  A quarter of the short
            # side is still enough to keep the model's point when it is on a
            # handle or a rim, and it forces the centroid when it drifts.
            if (short <= 0.0 or off_mm > 0.25 * short * 1000.0
                    or not on_object(scene, pos)):
                pos[:2] = centre_xy
                plan_note = (f"blob centre (model point {off_mm:.0f} mm off)")
            else:
                plan_note = "model point"
            # The model's own closing axis is used AS PROPOSED (operator's
            # call, 2026-11-18): there is no angle gate any more.  Whether it
            # was the right axis is settled by trying it -- if the first grasp
            # closes on air, the retry re-aims with the object's measured
            # short side (the second survivor built below).  The angle to the
            # measured short side is still reported, because it is the one
            # number that explains a diagonal grab.
            if short > 0.0 and blob.get("yaw") is not None:
                u_geo = np.asarray(blob["yaw"], float)[:2]
                u_geo /= float(np.linalg.norm(u_geo))
                u_mod = np.asarray(R_our[:2, 1], float)
                n_mod = float(np.linalg.norm(u_mod))
                dev_deg = 90.0
                if n_mod > 1e-6:
                    u_mod /= n_mod
                    dev_deg = float(np.degrees(np.arccos(
                        min(1.0, abs(float(u_geo @ u_mod))))))
                R_v = level_jaws_frame(u_mod, R_our[:, 2])
                if R_v is not None:
                    R_our = R_v
                    axis_fixed = True
                    plan_note += (f", model axis ({dev_deg:.0f} deg off the "
                                  "short side)")

        raw_z = float(pos[2])
        # Each pad CORNER is held FINGER_MARGIN above the paper at ITS OWN xy
        # (operator's call, 2026-11-18), not above the paper under the grasp
        # point.  The difference is not academic: the fitted surface tilts
        # 8.5 deg and the far corner is 59 mm out, where the depth frame reads
        # 0.1029 against 0.0947 under the grasp point -- 8.2 mm higher, measured
        # locally, agreeing with the plane to 0.5 mm.  The old "paper under the
        # grasp point" rule therefore left that corner 2.9 mm inside the paper,
        # which is the contact the operator saw.
        plane_fit = scene.get("plane")
        if plane_fit is not None:
            table_here = (plane_fit["a"] + plane_fit["b"] * pos[0]
                          + plane_fit["c"] * pos[1])
        else:
            table_here = TABLE_Z
        # The floor samples THIS surface at every corner; fall back to a flat
        # one at the grasp point only if the frame has no plane at all.
        flat = {"a": float(table_here), "b": 0.0, "c": 0.0}
        plane_or_flat = plane_fit if plane_fit is not None else flat
        floor_surface = lambda xx, yy: surface_at(scene, plane_or_flat, xx, yy)
        if ring is not None:
            # The jaws close RADIALLY on a ring, so only the two yaws that keep
            # the closing line are allowed -- a 90 deg variant would put them
            # tangentially and close on nothing.
            yaws = (0.0, np.pi)
            # Half opening = r_mid - t/2, so the inner finger's face sits t/2
            # from the ring's axis and its body straddles the centre, while the
            # outer finger stands (r_mid + h) from the axis, clear of the rim.
            open_mm = ring_open_mm(ring)
        elif axis_fixed:
            # The closing line was chosen from the object or the model on
            # purpose, so only the two yaws that keep it are allowed -- a 90
            # deg variant would close across the long side instead.
            yaws = (0.0, np.pi)
            open_mm = PASS_OPEN_MM
        else:
            yaws = (0.0, np.pi / 2, np.pi, 3 * np.pi / 2)
            open_mm = PASS_OPEN_MM
        chosen_xy = np.asarray(pos, float).copy()      # model point or centroid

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
            axis_z = float(Rf[2, 2])
            pmin, _ = pad_floor_z(Rf, yaws, open_mm, p, floor_surface)
            tool_min = max(FLANGE_MIN_Z + TCP_GRASP_CENTRE * axis_z, pmin)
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
                              "ring": ring, "axis_fixed": axis_fixed,
                              "blob": blob, "fallback": False,
                              "mode": mode, "plan_note": note})

        # The model's own approach tilt is kept (removed the forced-vertical
        # variant on the operator's call, 2026-11-18).  With the tool tilted the
        # pad corner sits 6-10 mm below the fingertip, so the corner floor in
        # build() -- not the orientation -- is what keeps the pads off the paper.
        build(R_our, plan_note + ", tilted %.0f deg"
              % np.degrees(np.arccos(min(1.0, abs(float(R_our[2, 2]))))),
              mode="model")

    # In the model's own order (idx is its rank), exactly as the probe shows it.
    # This used to sort by "height above the table" to keep paper creases from
    # winning -- but the gate now rejects anything that is not standing on an
    # object, so that rationale is gone, and the sort only re-ordered on depth
    # noise (the black tape's candidates all read *below* the table plane, so
    # their "height" is noise and the ranking was accidental).
    # Every object gets at least one option.  A blob the model gave nothing
    # usable for still gets its own silhouette pose, and it is sorted AFTER the
    # model's candidates so the model keeps its priority.  Without this an
    # object is starved for as long as anything else is graspable -- measured
    # on a small black block the model kept proposing grasps 30 mm to its side,
    # so every one of its candidates was "bare table" while other blocks were
    # picked cycle after cycle.
    covered = {id(s["blob"]) for s in survivors if s.get("blob") is not None}
    added = 0
    for k, b in enumerate(pickable_blobs(scene, scene["geom"])):
        if id(b) in covered:
            continue
        survivor = silhouette_survivor(scene, b, k)
        if survivor is not None:
            survivors.append(survivor)
            covered.add(id(b))
            added += 1
    if added:
        print(f"      {added} object(s) had no usable model candidate -- a "
              "silhouette pose was added for each")
    survivors.sort(key=lambda s: (bool(s.get("fallback")), s["idx"]))
    _prefer_target(survivors, target_xy)
    print(f"      passed geometry: {len(survivors)}")
    for s0 in survivors:
        print(f"        cand #{s0['idx']:3d}  w={s0['width']*1000:5.1f} mm  "
              f"xy=({s0['pos'][0]:+.3f},{s0['pos'][1]:+.3f})  "
              f"height above table "
              f"{(s0['raw_z'] - TABLE_Z)*1000:5.1f} mm")
    # Every survivor is printed, and so is why the rest fell: with two objects
    # on the paper the six-line view could not separate "the model proposed
    # nothing for that object" from "one filter ate all of its candidates".
    if reasons:
        from collections import Counter as _Counter
        for why, count in _Counter(reasons.values()).most_common(6):
            print(f"        ({count:3d} rejected) {why}")

    seed = list(home_q)
    chosen, best_why = _first_feasible(arm, args, survivors, seed,
                                       reference=drop_q)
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
        base = cam @ R_BASE_CAM.T + P_BASE_CAM + OFFSET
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
    frame's depth (bounded to map + PAPER_RAISE_MAX) -> fitted plane.  Taking
    the max there is deliberate: the map is smooth and fixed but can sit a few
    millimetres low, the live sample is noisy but current, and the floor must
    never under-estimate where the sheet is.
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


def _first_feasible(arm, args, survivors, seed=None, reference=None):
    """First survivor whose grasp and 30 mm pre-grasp both solve, firm IK.

    ``reference`` (joint angles, normally the pose the arm is moving to next)
    changes WHICH solution wins when several pass: the closest one in joint
    space, not the one with the most room.  Measured: the grasp pose was solved
    with J5 = +2.26 (131 deg from the drop pose's -0.03) and the movej between
    them had to swing through the wrist singularity -- J7 backed off 0.42 rad
    and then travelled 1.08 rad the other way, which is the shake the operator
    sees.  A branch near the drop pose has no such crossing.

    Returns ``(chosen, why)``; ``why`` describes the best margin seen when
    nothing was good enough, so the caller can report it.
    """
    from scipy.spatial.transform import Rotation as Rot   # noqa: F401
    best_why = ""
    best_val = -1.0
    for s in survivors:
        for rpy in s["variants"]:
            pose = tuple(np.r_[s["pos"], rpy])
            # The solver is local, so ask it from more than one configuration
            # and keep the branch with the most joint room (see IK_EXTRA_SEEDS).
            found = []
            for sd in ([seed] if seed else []) + [list(e) for e in IK_EXTRA_SEEDS]:
                try:
                    qq = np.asarray(arm.ik(pose, q_seed=list(sd)))
                except Exception as exc:  # noqa: BLE001 - IK failures expected
                    best_why = f"IK {type(exc).__name__}"
                    continue
                mq, kq = _joint_margin(qq)
                ref_d = (float(np.linalg.norm(qq - np.asarray(reference, float)))
                         if reference is not None else 0.0)
                found.append((mq, ref_d, qq, kq))
            if not found:
                continue
            # Solutions that clear the margin first; among them the one closest
            # to where the arm is going next (see `reference`).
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
            s["approach"] = approach_best
            val = min(m, mp)
            if val > best_val:
                best_val = val
                if m <= mp:
                    best_why = _margin_text(val, q, k_m)
                else:
                    best_why = _margin_text(val, mp_q, mp_k) + " at the pre-grasp"
            if val >= args.min_margin:
                s["rpy"] = [float(x) for x in rpy]
                s["margin"] = val
                return s, best_why
    return None, best_why


#: Small tilts the vertical-only stages may fall back to, in degrees, tried in
#: this order.  Measured: at (+0.015,+0.385) the straight-down pose sat with J6
#: at -1.4894 against a -1.5535 limit -- 0.06 rad of margin, under the 0.15
#: gate -- so both the shortest-chord and the outline stage had nothing to offer
#: and the cycle burned three attempts on an object it could have reached.  A
#: tilt changes the wrist configuration instead of the grip, exactly as
#: reachable_pose() does for the model's grasps.  The floor follows: the pad
#: corner's dip (17.2 mm x sin(tilt)) is measured, so a 10 deg tilt costs about
#: 3 mm of grasp height, not contact.
TILT_LADDER = (0.0, 5.0, -5.0, 10.0, -10.0)


def tilt_frame(R, deg):
    """Rotate a tool frame about its CLOSING axis by *deg* (0 = unchanged)."""
    if abs(deg) < 1e-9:
        return R
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_rotvec(np.radians(deg) * np.asarray(R, float)[:, 1]) \
        .as_matrix() @ np.asarray(R, float)


def silhouette_survivor(scene, b, k, tilt_deg=0.0):
    """One blob's own pose: centre, jaws across its short side, straight down.

    Built from the measured blob alone -- it never consults the model.  ``k``
    only numbers the pose for display (negative, so ``describe_candidate`` can
    say "silhouette fallback").
    """
    from scipy.spatial.transform import Rotation as Rot
    short = float(b.get("short_m") or 0.0)
    if not (0.008 < short <= 2.0 * OPEN_HALF_WIDTH):
        return None
    if b.get("yaw") is None:
        return None
    R = vertical_frame(np.asarray(b["yaw"], float)[:2])
    if R is None:
        return None
    R = tilt_frame(R, tilt_deg)
    pos = np.asarray(b["center"], float).copy()
    pos[:2] = np.asarray(b.get("centre_xy", b["center"][:2]), float)
    raw_z = float(pos[2])
    plane = scene.get("plane")
    table_here = (plane["a"] + plane["b"] * pos[0] + plane["c"] * pos[1]
                  if plane is not None else TABLE_Z)
    # Floor only, same rule as select_grasp: the pads' lowest corner against
    # the paper under that corner.  This pose is vertical, so the corners are
    # level -- but the paper is not, and the tile is 34 mm wide.
    sil_yaws = (0.0, np.pi)
    surf = lambda xx, yy: surface_at(scene, plane, xx, yy)
    axis_z = float(R[2, 2])
    pos[2] = max(pos[2],
                 FLANGE_MIN_Z + TCP_GRASP_CENTRE * axis_z,
                 pad_floor_z(R, sil_yaws, PASS_OPEN_MM, pos, surf)[0])
    pad_clear_m, pad_corner = pad_clearance(R, sil_yaws, PASS_OPEN_MM, pos,
                                            surf)
    variants = [Rot.from_matrix(R @ Rot.from_euler("z", yaw).as_matrix())
                .as_euler("xyz") for yaw in (0.0, np.pi)]
    return {"idx": -1 - k, "width": short, "pos": pos,
            "raw_z": raw_z, "variants": variants,
            "pad_clear": pad_clear_m, "pad_corner": pad_corner,
            "table_z": float(table_here),
            "tool_axis_z": float(R[2, 2]),
            "open_mm": PASS_OPEN_MM,
            "ring": None, "axis_fixed": True, "blob": b, "fallback": True,
            "mode": "silhouette",
            "plan_note": ("silhouette, outline short side"
                          if abs(tilt_deg) < 1e-9 else
                          f"silhouette, outline short side, tilted "
                          f"{tilt_deg:+.0f} deg")}


def select_silhouette_grasp(arm, args, scene, home_q, drop_q=None,
                            target_xy=None):
    """Fallback when AnyGrasp offers nothing usable for the WHOLE frame.

    Every object still on the paper gets its own silhouette pose; objects are
    tried largest first and one the arm cannot reach is skipped.
    """
    blobs = [(k, b) for k, b in enumerate(pickable_blobs(scene, scene["geom"]))
             if silhouette_survivor(scene, b, k) is not None]
    if not blobs:
        print("      silhouette fallback: nothing on the paper to grasp")
        return None
    survivors = [silhouette_survivor(scene, b, k, tilt_deg=deg)
                 for deg in TILT_LADDER for k, b in blobs]
    survivors = [x for x in survivors if x is not None]
    print(f"      silhouette fallback: {len(blobs)} object(s) x "
          f"{len(TILT_LADDER)} tilt(s), vertical first")
    for s in survivors:
        print(f"        blob ({s['pos'][0]:+.3f},{s['pos'][1]:+.3f})  "
              f"short side {s['width']*1000:.0f} mm  "
              f"tip z {s['pos'][2] + FINGER_BELOW_GRASP*float(s['tool_axis_z']):.4f}"
              f"  {s['plan_note']}")
    _prefer_target(survivors, target_xy)
    chosen, why = _first_feasible(arm, args, survivors, list(home_q),
                                  reference=drop_q)
    if chosen is None:
        print(f"      silhouette fallback: no reachable pose ({why})")
    return chosen


def select_shortest_axis_grasp(arm, args, scene, home_q, drop_q=None,
                               target_xy=None):
    """SECOND attempt: the material at the object's centroid, measured locally.

    Nothing from AnyGrasp is consulted here -- if the model's grasp closed on
    air, the model gets no further say.  For every object still on the paper the
    1 mm raster of its own mask answers three questions at its centroid:

    * closing axis -- the direction of the SHORTEST symmetric chord over 36
      directions (5 deg apart), with holes left as holes;
    * opening -- that chord plus 2 x OPEN_CLEARANCE;
    * tool point -- the chord's middle, so the pads close symmetrically.

    The approach is straight down, which also leaves the two pads' bottom faces
    level with each other.  The height is the object's own surface, clamped by
    the flange floor and by the pad-corner floor.

    Returns the first pose that solves, or ``None``.
    """
    from scipy.spatial.transform import Rotation as Rot
    local = scene.get("local")
    if local is None:
        print("      shortest axis: no local raster this frame")
        return None
    plane = scene.get("plane")
    yaws = (0.0, np.pi)
    # Measure every object FIRST, then build one pose per (tilt, object) so the
    # ladder is vertical-for-everything first: a tilted pose on a big object
    # must not win over a straight-down pose on another one.
    chord_ents, ring_ents = [], []
    for k, b in enumerate(pickable_blobs(scene, scene["geom"])):
        c = np.asarray(b["center"], float)
        # A ring's centroid is the HOLE, where there is no material to measure,
        # so it is handled the same way the model's stage does it: a radial
        # wall pinch.  Without a model the azimuth comes from the blob's own
        # measured short axis.
        if is_ring(b) and b.get("yaw") is not None:
            R0 = vertical_frame(np.asarray(b["yaw"], float)[:2])
            if R0 is None:
                print(f"        blob ({c[0]:+.3f},{c[1]:+.3f}): ring, no frame")
                continue
            pos_r, R_r, ring, why = ring_grasp_pose(c.copy(), R0, b)
            if why or R_r is None:
                print(f"        blob ({c[0]:+.3f},{c[1]:+.3f}): ring: {why}")
                continue
            open_r = ring_open_mm(ring)
            ring_ents.append((k, b, pos_r, R_r, open_r, ring))
            print(f"        blob ({c[0]:+.3f},{c[1]:+.3f}): ring r_in "
                  f"{ring['r_in']*1000:.0f} r_out {ring['r_out']*1000:.0f} mm"
                  f" -> radial wall pinch, open {open_r:.0f} mm")
            continue
        m = local.at(c, max_shift=SILHOUETTE_SHIFT)
        if m is None or not m["sym"]:
            print(f"        blob ({c[0]:+.3f},{c[1]:+.3f}): no material at "
                  "its centre to measure")
            continue
        open_mm = float(m["open"] * 1000.0)
        if m["w"] < MIN_GRIP_W or open_mm > 2 * OPEN_HALF_WIDTH * 1000.0:
            print(f"        blob ({c[0]:+.3f},{c[1]:+.3f}): chord "
                  f"{m['w']*1000:.0f} mm -> opening {open_mm:.0f} mm, skipped")
            continue
        u = np.asarray(m["u"], float)[:2]
        n = float(np.linalg.norm(u))
        if n < 1e-9:
            continue
        chord_ents.append((k, b, m, u / n,
                           float(np.clip(open_mm, MIN_DESCEND_MM,
                                         2 * OPEN_HALF_WIDTH * 1000.0))))
        print(f"        blob ({c[0]:+.3f},{c[1]:+.3f}): chord "
              f"{m['w']*1000:.1f} mm at {m['deg']:.0f} deg, t "
              f"{m['t']*1000:.1f} mm, slid {m['shift']*1000:+.1f} mm")
    if not chord_ents and not ring_ents:
        print("      shortest axis: nothing measurable on the paper")
        return None

    surf = lambda xx, yy: surface_at(scene, plane, xx, yy)

    def add(k, b, R, pos, open_mm, width_m, note, ring):
        R = np.asarray(R, float)
        p = np.asarray(pos, float).copy()
        axis_z = float(R[2, 2])
        p[2] = max(float(p[2]),
                   FLANGE_MIN_Z + TCP_GRASP_CENTRE * axis_z,
                   pad_floor_z(R, yaws, open_mm, p, surf)[0])
        clear_m, corner = pad_clearance(R, yaws, open_mm, p, surf)
        variants = [Rot.from_matrix(R @ Rot.from_euler("z", y).as_matrix())
                    .as_euler("xyz") for y in yaws]
        survivors.append({"idx": -1 - k, "width": float(width_m),
                          "pos": p, "raw_z": float(b["center"][2]),
                          "variants": variants,
                          "pad_clear": clear_m, "pad_corner": corner,
                          "table_z": float(paper_at(plane, p[0], p[1])),
                          "tool_axis_z": float(R[2, 2]),
                          "open_mm": open_mm,
                          "ring": ring, "axis_fixed": True, "blob": b,
                          "fallback": False, "mode": "shortest",
                          "plan_note": note})

    # Vertical for everything first, then the small tilts -- a tilted pose on
    # one object must not win over a straight-down pose on another.
    survivors = []
    for deg in TILT_LADDER:
        tag = "" if abs(deg) < 1e-9 else f", tilted {deg:+.0f} deg"
        for k, b, m, u, open_mm in chord_ents:
            R = vertical_frame(u)
            if R is None:
                continue
            add(k, b, tilt_frame(R, deg), m["pos"], open_mm, m["w"],
                (f"shortest chord: t {m['t']*1000:.1f} mm, w "
                 f"{m['w']*1000:.1f} mm @ {m['deg']:.0f} deg, open "
                 f"{open_mm:.0f} mm{tag}"), None)
        for k, b, pos_r, R_r, open_mm, ring in ring_ents:
            add(k, b, tilt_frame(R_r, deg), pos_r, open_mm, ring["r_out"],
                (f"ring wall pinch: r_in {ring['r_in']*1000:.0f} r_out "
                 f"{ring['r_out']*1000:.0f} mm, open {open_mm:.0f} mm{tag}"),
                ring)
    _prefer_target(survivors, target_xy)
    chosen, why = _first_feasible(arm, args, survivors, list(home_q),
                                  reference=drop_q)
    if chosen is None:
        print(f"      shortest axis: no reachable pose ({why})")
    return chosen


# --------------------------------------------------------------------------
# Motion
# --------------------------------------------------------------------------
#: True while a motion command is in flight, so Ctrl+C can say whether a
#: motion was running when it arrived.  It is REPORTING ONLY: nothing here
#: disables or emergency-stops the arm (see main's KeyboardInterrupt handler).
#: It stays True when a call raises, which keeps the report honest.
_MOTION = {"active": False}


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


def move_home(arm, home_q, speed):
    """``movej`` home, tracked so Ctrl+C knows a motion is in flight."""
    from litearm.errors import LiteArmError
    _MOTION["active"] = True
    try:
        arm.movej(list(home_q), speed=speed)
    except LiteArmError as exc:
        report_arm_state(arm, f"movej home rejected ({exc})")
        raise
    finally:
        _MOTION["active"] = False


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
    _MOTION["active"] = True
    for attempt in (1, 2):
        try:
            plan = arm.move_l(tuple(pose), speed=speed)
            _MOTION["active"] = False
            return plan
        except LiteArmError as exc:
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
        from litearm_paths import litegrip_src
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
        # One place for the jaw speed: MotionConfig drives open/close and the
        # grasp's closing ramp.  grasp() has no speed argument of its own, so
        # this is the only way to slow it down.
        grip.actions.config.speed_mm_s = GRIP_SPEED_MM_S
        grip.actions.config.grasp_speed_mm_s = GRIP_SPEED_MM_S
        print(f"      jaw speed {GRIP_SPEED_MM_S:.0f} mm/s for open/close/grasp")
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


def set_opening(grip, want_mm, speed=GRIP_SPEED_MM_S):
    """Drive the jaws to an arbitrary aperture (mm), without running to a stop.

    ``open()`` always ends on the mechanical limit; a ring has to be approached
    with the jaws only part-open so the finger that goes inside the hole fits
    through it (see FINGER_THICKNESS).  ``ramp_to`` is the SDK's positional
    move; the rad conversion is the gripper's own calibration, where
    ``pos_closed_rad`` reads 0 mm and ``rad_to_mm`` scales the joint.
    """
    cfg = grip.config
    lo, hi = sorted((float(cfg.pos_open_rad), float(cfg.pos_closed_rad)))
    rad = float(cfg.pos_closed_rad) - max(0.0, float(want_mm)) / float(cfg.rad_to_mm)
    res = grip.actions.ramp_to(float(np.clip(rad, lo, hi)), speed_mm_s=speed)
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
    before = float(grip.get_position())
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
    try:
        grip.disable()
        grip.enable()
    except Exception as exc:  # noqa: BLE001 - never block a release on this
        print(f"      (pre-open re-arm failed: {type(exc).__name__}: {exc})")
    res = grip.open()
    got = float(grip.get_position())
    ok = getattr(res, "ok", None)
    print(f"      open(): {before:.1f} -> {got:.1f} mm "
          f"(work stroke {want_mm:.0f}, ok={ok}, "
          f"reached={getattr(res, 'reached', '?')}, "
          f"stalled={getattr(res, 'stalled', '?')})")
    return got


def wait_open(grip, target_mm, timeout_s=3.0):
    t0 = time.time()
    pos = grip.get_position()
    while time.time() - t0 < timeout_s:
        pos = grip.get_position()
        if pos >= target_mm - 2.0:
            break
        time.sleep(0.05)
    return pos


def place_at_pose(arm, grip, args, drop_pose, home_q, drop_q=None):
    """Carry the held object to the pose the arm was parked at, and open.

    There is no bin or cloth any more: the drop point is wherever the arm was
    standing when the script started.  Park the arm where the object should go,
    then run -- the pose is read once, before the first motion, and every cycle
    returns there.

    ``drop_pose`` is a TOOL pose (x, y, z, rx, ry, rz), the grasp-face centre.
    """
    x, y, z = (float(v) for v in drop_pose[:3])
    rpy = [float(v) for v in drop_pose[3:6]]
    # Same hard rule as everywhere else: the flange never goes below 0.29 m,
    # measured along the tool axis -- the parked orientation is tilted too.
    place_tool = np.r_[x, y, z, rpy]
    deficit = FLANGE_MIN_Z - float(flange_point(place_tool)[2])
    if deficit > 0.0:
        print(f"      WARNING: parked drop pose puts the flange "
              f"{-deficit*1000:.0f} mm below {FLANGE_MIN_Z:.3f} -- raised")
        place_tool[2] += deficit
    place_pre = place_tool.copy()
    place_pre[2] += APPROACH
    print(f"      drop point (tool) {np.round(place_tool, 4)}")
    print(f"      drop flange       {np.round(np.r_[flange_point(place_tool), rpy], 4)}")
    # Getting there is NOT one straight Cartesian line.  Measured on a real
    # cycle: 641 mm of travel plus 165 deg of reorientation (192 deg of yaw,
    # because the grasp's yaw is the object's measured axis) -- nearly a half
    # turn, and the firmware failed to solve IK at one of the waypoints
    # ("路点 IK 无解或解跳变, err=1").  Whether it works is then a lottery on
    # the object's orientation.  Joint interpolation cannot fail that way:
    # lift clear, spin the wrist in joint space, and keep only the last 30 mm
    # Cartesian, where the orientation does not change at all.
    #
    # Everything below can shake the object out of a shallow grip, so the jaw
    # opening is sampled throughout the carry (JawWatch) -- the check after the
    # lift is a moment, this covers what happens after it.
    watch = JawWatch(grip).start() if grip is not None else None
    try:
        now = np.asarray(arm.get_tool_tcp().value[:6], float)
        lift = now.copy()
        lift[2] += 0.10
        print("      lifting clear before re-orienting")
        move_cart(arm, lift, args.speed_cart, "lift")
    except Exception as exc:  # noqa: BLE001 - the move below will complain
        print(f"      lift skipped ({type(exc).__name__}: {exc})")
    q_go = None
    if drop_q is not None:
        try:
            q_go = np.asarray(arm.ik(tuple(place_pre), q_seed=list(drop_q)))
        except Exception as exc:  # noqa: BLE001 - fall back to the recorded joints
            print(f"      IK above the drop point failed "
                  f"({type(exc).__name__}: {exc}); "
                  "moving to the recorded drop joints instead")
            report_arm_state(arm, "IK above the drop point")
            q_go = np.asarray(drop_q, float)
    if q_go is not None:
        print(f"      movej above the drop point, speed {args.speed_joint}")
        from litearm.errors import LiteArmError
        _MOTION["active"] = True
        try:
            arm.movej([float(v) for v in q_go], speed=args.speed_joint)
        except LiteArmError as exc:
            report_arm_state(arm, f"movej above the drop point rejected ({exc})")
            raise
        finally:
            _MOTION["active"] = False
    else:
        print(f"      moving above the drop point, speed {args.speed_cart}")
        move_cart(arm, place_pre, args.speed_cart, "above the drop point")
    print(f"      lowering to the drop point, speed {args.speed_contact}")
    move_cart(arm, place_tool, args.speed_contact, "drop point")
    # The carry is over: what did the watch see while the arm was moving?
    lost_mm = None
    if watch is not None:
        low_mm, lost_at = watch.stop()
        if lost_at is None:
            print(f"      during the carry the jaws stayed at "
                  f"{low_mm:.1f} mm or more -- the object held")
        else:
            print(f"      LOST IN TRANSIT: the jaws closed to {low_mm:.1f} mm "
                  f"({lost_at:.1f} s into the carry)")
            lost_mm = low_mm
    print("      opening the gripper")
    open_wide(grip)
    print(f"      open() returned, jaws at {grip.get_position():.1f} mm")
    time.sleep(0.8)
    print(f"      retreating, speed {args.speed_contact}")
    move_cart(arm, place_pre, args.speed_contact, "retreat")
    print("      returning home")
    move_home(arm, home_q, args.speed_joint)
    # Nothing is between the pads now, so this opening cannot be held by
    # friction -- it is the check that the jaws really open.
    open_wide(grip)
    print(f"      placed -- at home, jaws at {wait_open(grip, args.open_mm):.1f} mm")
    if lost_mm is not None:
        print(f"      WARNING the object was lost ON THE WAY to the drop pose "
              f"(the jaws shut to {lost_mm:.1f} mm <= {CLOSED_MM:.0f} mm) -- "
              f"nothing was released there")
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
    ring = chosen.get("ring")
    note = chosen.get("plan_note")
    if ring is not None:
        print(f"      ring grasp: descends at {open_mm:.0f} mm (not the full "
              f"{2*OPEN_HALF_WIDTH*1000:.0f}), r_in {ring['r_in']*1000:.1f} "
              f"r_out {ring['r_out']*1000:.1f} mm")
    if note:
        print(f"      plan: {note}")
    print(f"      pre-grasp flange          {np.round(pre_pose,4)}")
    print(f"      pre-grasp {approach*1000:.0f} mm above the grasp point "
          f"(the descent distance is --descent-mm)")


def grasp_and_place(arm, grip, args, chosen, drop_pose, home_q, drop_q=None,
                    descent_mm=None):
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
    #   6 mm floor, which is the only margin left once the paper-height error
    #   (+-2 mm) and the arm's vertical repeatability (+-2..4 mm) are counted.
    #   32/35 spend 2/5 of those 6 mm and were measured pressing the paper.
    # The caller normally hands the descent for the sheet the grasp point is on
    # (descent_mm_at: 32 mm left, 38 mm right) plus 2 mm per retry on that same
    # object, at most +8 (descent_extra_mm); --descent-mm is only the fallback
    # for callers that do not, which defaults to "stop at the plan".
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
        print(f"      after the descent the lowest pad corner is "
              f"{1000*(float(clear_base) - past):+.1f} mm above the paper"
              f" (floor is {FINGER_MARGIN*1000:.0f} mm)")
    for label, tool in (("pre-grasp", pre_tool), ("grasp", grasp_tool)):
        flange_z = float(flange_point(tool)[2])
        if flange_z < FLANGE_MIN_Z - 1e-6:
            raise RuntimeError(
                f"{label} flange z {flange_z:.4f} < {FLANGE_MIN_Z:.3f} "
                f"(measured along the tool axis; tool z {tool[2]:.4f})")
        print(f"      {label:9s} flange z {flange_z:.4f}  ok (>= {FLANGE_MIN_Z})")

    print(f"      move_l to the pre-grasp, speed {args.speed_cart}")
    move_cart(arm, pre_tool, args.speed_cart, "pre-grasp")
    t = arm.get_tool_tcp().value
    f = arm.get_tcp().value
    print(f"      arrived: tool {np.round(t[:3],4)}  flange {np.round(f[:3],4)}")
    # Park the jaws at want_mm BEFORE descending -- every object, ring or not.
    #
    # A ring must descend at its computed narrow opening (~29 mm): wider and the
    # finger that has to go through the hole cannot enter it.
    #
    # Everything else only has to be wide enough, and open() now stops at
    # WORK_STROKE_MM -- inside the travel, never on the stop -- so a normal
    # cycle needs no adjustment here at all.
    want_mm = float(chosen.get("open_mm", PASS_OPEN_MM))
    if grip is not None:
        cur_mm = float(grip.get_position())
        if chosen.get("ring") is not None:
            if abs(cur_mm - want_mm) > 1.0:
                set_opening(grip, want_mm)
        elif cur_mm < want_mm - 1.0:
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

    open_before_mm = (float(grip.get_position()) if grip is not None else 0.0)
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
    try:
        grip.disable()
        grip.enable()
    except Exception as exc:  # noqa: BLE001 - never block a grasp on this
        print(f"      (gripper re-arm failed: {type(exc).__name__}: {exc})")
    print(f"      grasping at {args.force} N")
    # Trace the whole close, not just where it ended.  The number that says
    # "caught it" is a plateau: a ring's wall pinches at ~9 mm (r_out - r_in),
    # an object at its own width.  A close that runs straight to the stop never
    # had anything, and one that plateaus and then falls had it and lost it.
    close_watch = JawWatch(grip, period_s=0.1, refresh=False).start()
    result = grip.grasp(force_n=args.force, hold_s=2.0)
    close_watch.stop()
    print(f"      closing trace (~0.1 s apart): "
          f"{' '.join(f'{v:.1f}' for v in close_watch.samples)} mm")
    print(f"      grasp result: {result}")
    print(f"      lifting back to the pre-grasp, speed {args.speed_contact}")
    move_cart(arm, pre_tool, args.speed_contact, "lift")
    # An empty close stops on the closed stop (~0 mm); an object stops the jaws
    # at its own width.  Carrying nothing to the drop pose, and pressing the
    # closed stop for the whole 2 s hold, is both pointless and the condition
    # that damaged a gripper before -- so lift, re-open and go home instead,
    # and let the next cycle look again.
    state = getattr(result, "state", None)
    closed_mm = float(getattr(state, "position_mm", grip.get_position()))
    moved_mm = open_before_mm - closed_mm
    print(f"      jaws went {open_before_mm:.1f} -> {closed_mm:.1f} mm "
          f"({moved_mm:+.1f} mm of travel)")
    # Two ways for a grasp to be worthless, and both have been seen on this rig:
    #   1. it closes all the way to the closed stop -- nothing was between the
    #      pads (that is the 20 N press the SDK warns about);
    #   2. it does not move at all -- the jaws stayed at their opening while
    #      grasp() reported stalled, which is what the second close of a session
    #      does on this unit (reproduced with the gripper alone, no arm).
    if closed_mm <= CLOSED_MM or moved_mm < MIN_CLOSE_MM:
        if closed_mm <= CLOSED_MM:
            why = (f"closed to {closed_mm:.1f} mm (no opening above "
                   f"{CLOSED_MM:.1f} mm) -- nothing between the pads")
        else:
            why = (f"jaws never moved ({open_before_mm:.1f} -> "
                   f"{closed_mm:.1f} mm) -- the close did not take")
        print(f"      EMPTY GRASP: {why}")
        print(f"      opening the jaws ({GRIP_SPEED_MM_S:.0f} mm/s ramp, the "
              "same as every other open) and returning home")
        open_wide(grip)
        move_home(arm, home_q, args.speed_joint)
        return "retry"
    # ---- back at the pre-grasp: 1 s of watching, then decide --------------
    # The arm holds still here (nothing moves towards the drop pose until this
    # is over) and the jaws are read ~10 times.  The drive still pushes with
    # the 10 N feed-forward torque (measured on this rig: +0.999 Nm for as long
    # as it is watched), so an object that came free during the lift lets the
    # pads run to their closed limit, where position_mm reads 0 mm; a held one
    # pins them at its own width.  Watching instead of reading once is the
    # whole point: a slip that starts half a second after the lift is in this
    # window too.
    if grip is not None:
        print(f"      watching the jaws for {HOLD_CHECK_S:.1f} s at the "
              f"pre-grasp (empty if they close to <= {CLOSED_MM:.0f} mm)")
        watch = JawWatch(grip, period_s=HOLD_CHECK_PERIOD_S).start()
        time.sleep(HOLD_CHECK_S)
        low_mm, lost_at = watch.stop()
        print(f"      jaw openings: "
              f"{' '.join(f'{v:.1f}' for v in watch.samples)} mm")
        if lost_at is not None:
            print(f"      EMPTY GRASP: nothing between the pads -- the jaws "
                  f"closed to {low_mm:.1f} mm "
                  f"({lost_at:.2f} s into the watch)")
            print(f"      opening the jaws and returning home; the drop pose "
                  f"is not visited")
            open_wide(grip)
            move_home(arm, home_q, args.speed_joint)
            return "retry"
        print(f"      not empty: the jaws never went below {low_mm:.1f} mm -- "
              f"the object is still between the pads")
    print("      lifted -- object should be held")
    if args.stage != "place":
        if grip is not None:
            print(f"      leaving the gripper closed on the object "
                  f"({grip.get_position():.1f} mm)")
        return False

    return place_at_pose(arm, grip, args, drop_pose, home_q, drop_q)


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
    ap.add_argument("--idle-s", type=float, default=3.0,
                    help="seconds between captures while the white area is "
                         "empty (--loop only)")
    ap.add_argument("--max-cycles", type=int, default=0,
                    help="stop after this many picks; 0 = never stop")
    ap.add_argument("--confirm", action="store_true",
                    help="ask before the first motion of every cycle")
    ap.add_argument("--stage", choices=["pre", "down", "grasp", "place"],
                    default="pre",
                    help="pre: stop above the object; down: also descend; "
                         "grasp: descend, close, lift; place: full cycle "
                         "(--loop forces this)")
    #: All three are fractions of the firmware's own limit (0..1); the SDK
    #: rejects anything else.  They are NOT m/s or rad/s -- the manual gives no
    #: number for the firmware ceiling, so these are relative only.
    ap.add_argument("--speed-cart", type=float, default=0.35,
                    help="travel moves: approach, the 100 mm lift before "
                         "re-orienting (fraction of the firmware limit)")
    ap.add_argument("--speed-contact", type=float, default=0.35,
                    help="the last 30 mm next to the object: descend, lift "
                         "back out, lower onto the drop pose, retreat")
    ap.add_argument("--speed-joint", type=float, default=0.35,
                    help="movej: home and the re-orientation above the drop "
                         "pose (fraction of the firmware limit)")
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
    ap.add_argument("--descent-mm", type=float, default=30.0,
                    help="fallback descent from the pre-grasp, in mm, for "
                         "callers that do not pick by region.  The main loop "
                         "does: 32 mm on the circled (image-left) sheet, 38 mm "
                         "on the other one -- see descent_mm_at.  On this scale "
                         "30 = stop exactly at the planner's grasp point (pad "
                         "corner on the full 6 mm floor); each extra mm spends "
                         "one of those six")
    ap.add_argument("--min-margin", type=float, default=0.15,
                    help="required joint margin (rad) at grasp and pre-grasp")
    args = ap.parse_args()
    if args.loop:
        args.stage = "place"

    from anygrasp_client import AnyGraspClient
    import litearm as pa

    home_q = json.loads((HOME / "robot_home.json").read_text())["q_rad"]

    print("[1/5] arm")
    arm = pa.Arm(port=args.port).connect()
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
            print("      movej home first -- the camera needs a clear view")
            move_home(arm, home_q, args.speed_joint)
            print("      at home")

        geom = gripper_line(arm)
        print(f"      gripper {np.round(geom['flange'],3)} -> "
              f"{np.round(geom['tip'],3)}")

        grip = None
        if args.execute:
            print("      gripper")
            grip = setup_gripper(args)
            if args.stage in ("grasp", "place") and grip is None:
                print("      aborting before moving: this stage needs the gripper")
                return

        # move_p silently does nothing on this firmware when the target needs a
        # large wrist reorientation; move_l plans the straight Cartesian path
        # point by point and reports failures instead.
        arm.move_timeout = 60.0
        client = AnyGraspClient(args.ip)

        cycle = 0
        picks = 0
        idle = 0
        misses = 0
        # 0 = AnyGrasp, 1 = shortest chord at the centroid, 2 = outline.
        # An empty grasp advances it; a placed object puts it back to 0.
        # target_xy is the object the failed attempt was aiming at: the next
        # method is applied to THAT object, not to whichever is convenient.
        # The descent starts at the sheet's base (descent_mm_at) and grows by
        # 2 mm per retry on the same object, at most +8 (descent_extra_mm).
        stage = 0
        target_xy = None
        extra_step = 0
        while True:
            cycle += 1
            print(f"[cycle {cycle}] capture")
            # Every cycle starts from home: place_at_pose() ends there, and the
            # camera needs the arm out of the view to see the paper.
            scene = look(geom)
            remaining = pickable_blobs(scene, geom)
            # Idle polls would otherwise write three files every few seconds.
            report_scene(scene, dump=bool(remaining) or idle == 0)
            print(f"      pickable objects on the white area: {len(remaining)}")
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
                time.sleep(args.idle_s)
                continue
            idle = 0

            # THREE attempts, then round again (operator's rule, 2026-11-18):
            #   1. AnyGrasp's own grasp;
            #   2. the material measured at the object's centroid -- the
            #      shortest symmetric chord over 36 directions, no model input;
            #   3. the object's outline rectangle (silhouette).
            # Each stage is independent, so 2 and 3 still work when the model
            # proposes nothing at all.
            chosen = None
            if stage == 0:
                print("[3/5] AnyGrasp")
                client.wait_ready(10)
                cands = detect_candidates(client, scene)
                print("[4/5] filter")
                chosen, _ = select_grasp(arm, args, scene, cands, home_q,
                                         drop_q=drop_q, target_xy=target_xy)
            elif stage == 1:
                print("[3/5] shortest chord at the centroid (no model)")
                print("[4/5] filter")
                chosen = select_shortest_axis_grasp(arm, args, scene, home_q,
                                                    drop_q=drop_q,
                                                    target_xy=target_xy)
            else:
                print("[3/5] silhouette -- the object's outline rectangle")
                print("[4/5] filter")
                chosen = select_silhouette_grasp(arm, args, scene, home_q,
                                                 drop_q=drop_q,
                                                 target_xy=target_xy)
            if chosen is None:
                nxt = (stage + 1) % 3
                print(f"      attempt {stage + 1}/3 found nothing -- "
                      f"switching to attempt {nxt + 1}/3")
                stage = nxt
                if not args.loop or not args.execute:
                    return
                print(f"      looking again in {args.idle_s:g}s "
                      "(Ctrl+C to stop)")
                time.sleep(args.idle_s)
                continue
            describe_candidate(chosen)
            # Remember what this attempt aims at: if the grasp fails, the next
            # METHOD is applied to this same object (TARGET_RADIUS), and the
            # log says so instead of silently moving to a neighbour.
            _blob = chosen.get("blob")
            if _blob is not None:
                _new = np.asarray(_blob["center"], float)[:2]
                if (target_xy is None
                        or float(np.linalg.norm(_new - target_xy)) > TARGET_RADIUS):
                    extra_step = 0        # a different object: back to the base
                target_xy = _new
            _gx, _gy = (float(v) for v in np.asarray(chosen["pos"], float)[:2])
            _side = "left/circled" if _gx > SEAM_X0 + SEAM_DX_DY * _gy else "right"
            _extra = descent_extra_mm(extra_step)
            _descent = descent_mm_at(_gx, _gy) + _extra
            print(f"      attempt {stage + 1}/3 targets the object at "
                  f"({_gx:+.3f},{_gy:+.3f}) on the {_side} sheet, "
                  f"descent {_descent:.0f} mm"
                  + (f" (base {descent_mm_at(_gx, _gy):.0f} +{_extra:.0f} mm, "
                     f"retry {extra_step} on this object)" if _extra else ""))

            if not args.execute:
                print("      dry run -- nothing moved.  Add --execute to run it.")
                return

            print("[5/5] move")
            placed = grasp_and_place(arm, grip, args, chosen,
                                     drop_pose, home_q, drop_q,
                                     descent_mm=_descent)
            if placed == "retry":
                misses += 1
                stage = (stage + 1) % 3
                extra_step += 1
                _next_extra = descent_extra_mm(extra_step)
                print(f"      empty grasp #{misses} -- next attempt uses "
                      f"method {stage + 1}/3 "
                      f"({('AnyGrasp', 'shortest chord', 'outline')[stage]})")
                if _next_extra > _extra:
                    print(f"      next try on this object descends "
                          f"{descent_mm_at(_gx, _gy) + _next_extra:.0f} mm "
                          f"(base +{_next_extra:.0f})")
                else:
                    print(f"      this object is at the +{DESCENT_EXTRA_MAX_MM:.0f} "
                          f"mm limit -- staying at "
                          f"{descent_mm_at(_gx, _gy) + _next_extra:.0f} mm")
                continue
            if not placed:
                return
            misses = 0
            stage = 0
            target_xy = None
            extra_step = 0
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
        arm.close()


if __name__ == "__main__":
    main()

"""Camera -> base transform with the one-point correction applied.

    from extrinsics import cam_to_base
    p_base = cam_to_base(p_cam)      # p_cam in metres, optical frame
"""
import json

import numpy as np

from litearm_paths import ROOT

_CFG = json.loads((ROOT / "calib_extrinsics.json").read_text())
R_BASE_CAM = np.array(_CFG["R_base_cam"])

#: TEMPORARY lateral correction on the camera position, in the base frame and
#: in metres.  Two measurements, both taken with the operator holding the arm
#: at what they judge to be the centre of the white sheet:
#:
#:   2026-11-19 ~10:20  arm tool (-0.0889, +0.3441) vs the same pixel
#:                      unprojected by the calibration (-0.0878, +0.3669)
#:                      -> x 1.1 mm, y 22.8 mm           -> correction -22.8 mm
#:   2026-11-19 ~14:23  after the arm touched the camera: arm tool
#:                      (-0.0879, +0.3452) vs (-0.0875, +0.3645)
#:                      -> x 0.4 mm, y 19.3 mm out AGAIN, i.e. the -22.8 was
#:                      carried but the gap came back
#:                      -> a further -19.3 mm, total -42.1 mm
#:
#: Both are GUESSES AT A PURE TRANSLATION from a soft reference (the operator's
#: "centre of the sheet", and a sheet that may itself have slid -- the paper
#: outline moved 16-26 px in the image while the table-top clamp did not move a
#: pixel).  x agrees to under 2 mm every time, so only y is touched.  A rotation
#: cannot be corrected this way, and stacking two guesses is exactly what the
#: nine-point calibration exists to replace.
#:
#: Set this to zeros to go back to calib_extrinsics.json as calibrated; re-run
#: calibrate_9pt.py for a real fix, then zero this.
CAM_POS_CORRECTION = np.array([0.0, 0.0, 0.0])

P_BASE_CAM = np.array(_CFG["p_base_cam"]) + CAM_POS_CORRECTION
OFFSET = np.array(_CFG.get("offset_m", [0.0, 0.0, 0.0]))
TOOL_LENGTH = float(_CFG.get("tool_length_m", 0.176629))

if np.any(CAM_POS_CORRECTION):
    print(f"[extrinsics] TEMPORARY camera correction "
          f"{np.round(CAM_POS_CORRECTION*1000, 1)} mm applied on top of the "
          f"calibration (set CAM_POS_CORRECTION to zeros to disable)")


#: MEASURED xy CORRECTION, 2026-11-25 -- applied to the BASE xy after the
#: camera transform, not to the camera point.
#:
#: How it was measured: the six corners of the two boxes drawn on the paper were
#: used as the reference (measure_frame_offset.py).  Each corner was seen twice
#: -- once by the camera, unprojected through the calibration, and once by the
#: arm, with the closed gripper tip dragged onto it by hand.  Six (camera, arm)
#: pairs, spread over the whole sheet:
#:
#:     corner        camera xy            arm xy             camera - arm (mm)
#:     box1 c1  (-0.0317,+0.2121)  (-0.0132,+0.2113)   (-18.6,  +0.8)
#:     box1 c2  (-0.0266,+0.3913)  (-0.0108,+0.3955)   (-15.7,  -4.2)
#:     box1 c3  (+0.1786,+0.3863)  (+0.2026,+0.3842)   (-24.0,  +2.1)
#:     box1 c4  (+0.1739,+0.2053)  (+0.2015,+0.1995)   (-27.5,  +5.8)
#:     box2 c1  (-0.2787,+0.2435)  (-0.2735,+0.2388)   ( -5.2,  +4.8)
#:     box2 c2  (-0.2737,+0.3962)  (-0.2649,+0.3933)   ( -8.8,  +2.8)
#:
#: What the numbers say:
#:   * a CONSTANT would leave 11.8 mm (the error runs from -5 mm at -x to
#:     -27 mm at +x -- it is not a translation);
#:   * a similarity fits to 4.8 mm: scale +3.76 %, rotation +0.19 deg.
#: A uniform xy scale about the optical axis is what a camera-height error
#: looks like (3.76 % of 0.70 m = 26 mm), and it matches the standing log line
#: "depth chain reads 0.000, expected -0.011".  So the matrix below is a
#: SIMILARITY, not a free affine -- two fewer parameters to fit noise with.
#:
#: Residual after the fit: 4.8 / 3.1 / 4.0 / 2.5 / 2.9 / 3.6 mm -- the same as
#: the hand's own touch precision, so this is as good as these six points can
#: get.  It is a MEASURED correction, not a guess, but it is still a patch:
#: calibrate_9pt.py (printed ArUco sheet, PnP) estimates the camera pose itself
#: and would not need it.  Re-run that when the sheet is available, then zero
#: this to confirm the two agree.
#:
#: The NUMBERS are not here -- they live in ``calib_extrinsics.json`` under
#: ``xy_correction`` ({"matrix": 2x2, "shift": [x, y]}, moved there on
#: 2026-11-25 so the whole calibration travels as one file).  They are
#: deliberately NOT repeated in this comment: two copies of the same numbers
#: is one copy too many, and the JSON is the one the programme reads.
#:
#: Missing or null -> no correction (the behaviour of CAM_XY_MATRIX = None).
_XY = _CFG.get("xy_correction") or {}
CAM_XY_MATRIX = (np.array(_XY["matrix"], dtype=float)
                 if _XY.get("matrix") is not None else None)
CAM_XY_SHIFT = (np.array(_XY.get("shift", [0.0, 0.0]), dtype=float))


def cam_to_base(p_cam):
    """Camera optical frame -> robot base, corrected by the measured offset."""
    p = R_BASE_CAM @ np.asarray(p_cam, dtype=float) + P_BASE_CAM + OFFSET
    if CAM_XY_MATRIX is not None:
        p = np.array(p, dtype=float)
        p[:2] = CAM_XY_MATRIX @ p[:2] + CAM_XY_SHIFT
    return p


def cam_to_base_many(pts_cam):
    """``cam_to_base`` for an (N, 3) or (..., 3) array of camera points.

    Same transform, same correction -- it exists so the pixel-cloud code
    (white region, object centroids, height map) cannot silently forget the
    xy correction: before 2026-11-25 those four call sites did their own
    ``pts @ R.T + P + OFFSET`` and produced base coordinates ~25 mm away from
    the ones ``cam_to_base`` gives for the SAME pixel.
    """
    p = np.asarray(pts_cam, dtype=float) @ R_BASE_CAM.T + P_BASE_CAM + OFFSET
    if CAM_XY_MATRIX is not None:
        p = np.array(p, dtype=float)
        p[..., :2] = p[..., :2] @ CAM_XY_MATRIX.T + CAM_XY_SHIFT
    return p

"""One photo of whatever is under the camera right now.  Moves nothing.

Used to look at the gripper while it is parked at a grasp point (``--stage
down`` leaves it there): the fingers are black, the paper is white, so where
they actually are can be measured against what the planner predicted.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from litearm_paths import add_root  # noqa: E402

add_root()

import numpy as np
import cv2

import real_pick_anygrasp as rp

bgr, depth, K = rp.capture()
cv2.imwrite("/tmp/at_grasp.png", bgr)
np.save("/tmp/at_grasp_depth.npy", depth)
np.save("/tmp/at_grasp_K.npy", K)
print(f"captured {bgr.shape}, depth valid {(depth > 0).mean() * 100:.0f}%")
print("saved /tmp/at_grasp.png  /tmp/at_grasp_depth.npy  /tmp/at_grasp_K.npy")

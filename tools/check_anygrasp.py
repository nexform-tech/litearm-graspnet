#!/usr/bin/env python3
"""Check that the Noema Edge AnyGrasp service is reachable and loaded.

Read-only: it does not send images and does not move anything.

    python check_anygrasp.py --ip <AI-box-ip>

Exit codes: 0 ready, 1 wrong application, 2 unreachable/not ready.
"""
from __future__ import annotations

import argparse
import sys
import time

# Portable bundle: tools/litearm_paths.py finds config/ and adds ../pipeline,
# where anygrasp_client.py lives.
from litearm_paths import add_root
add_root()

from anygrasp_client import AnyGraspError, load_aidk


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", required=True, help="AI control box IP")
    ap.add_argument("--aidk-lib", default=None,
                    help="directory containing flexivaidk*.so")
    ap.add_argument("--wait", type=float, default=5.0)
    ap.add_argument("--detect", action="store_true",
                    help="also send a blank 640x480 frame through "
                         "detect_with_image (no MuJoCo, no robot)")
    args = ap.parse_args()

    try:
        aidk = load_aidk(args.aidk_lib)
    except AnyGraspError as exc:
        print(f"[FAIL] {exc}")
        return 2

    print(f"flexivaidk keys: {aidk.SUPPORTED_KEYS}")
    client = aidk.AIDKClient(args.ip, 10)

    deadline = time.time() + args.wait
    while not client.is_ready():
        if time.time() > deadline:
            print(f"[FAIL] {args.ip} not ready (port 18203 / InferApp / network)")
            return 2
        time.sleep(0.5)

    state = client.get_current_state()
    print(f"state    : {state.status_code} {state.status_name} "
          f"{state.status_message}")
    commands = list(client.all_direct_command())
    print(f"commands : {commands}")
    try:
        print(f"runtime  : {client.get_runtime_info()}")
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        print(f"runtime  : <{exc}>")

    if args.detect:
        import cv2
        import numpy as np

        h, w = 480, 640
        rgb = np.full((h, w, 3), 60, np.uint8)
        cv2.rectangle(rgb, (280, 200), (360, 280), (0, 0, 200), -1)
        depth = np.full((h, w), 500, np.uint16)
        t0 = time.time()
        ok = client.detect_with_image(
            obj_name="GRASPNET_graspnet_test_local", camera_id="",
            coordinate_id=0, camera_pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            camera_intrinsic=[w, h, w / 2, h / 2, 600.0, 600.0],
            rgb_input=cv2.imencode(".png", rgb)[1],
            depth_input=cv2.imencode(".png", depth)[1], custom="POSE6D",
        )
        print(f"detect   : ok={ok} in {time.time() - t0:.1f}s")
        if not ok:
            print("[FAIL] detect_with_image refused this client")
            return 2

    expected = {"test_0", "test_local"}
    found = expected & set(commands)
    if found:
        print(f"[OK] GRASPNET is loaded; workflow commands: {sorted(found)}")
        return 0
    if {"GENERATE_PATH", "NEXT", "SOLVE"} & set(commands):
        print("[FAIL] CALIB application is loaded, not GRASPNET. "
              "Switch the project in Noema Edge.")
        return 1
    print("[FAIL] GRASPNET workflow command not found in the command list.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

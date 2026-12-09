"""Measure the camera -> base calibration error with the ARM as the truth.

Put the red block at a spot, drag the arm (zero-g) until the OPEN jaws are
exactly where they would grasp it, press Enter.  The script then reads

    * the ARM's grasp centre  (get_tool_tcp with the grasp-centre TCP offset),
    * the CAMERA's position of the same block (red blob -> depth -> base),

and prints the difference.  Repeat at four spots in the blue box: a constant
difference means a translation error (fixable with CAM_POS_CORRECTION); a
difference that grows across the box means a rotation/scale error (redo the
nine-point calibration with the points spread over the whole paper).

READ-ONLY apart from enabling + zero-gravity so the arm can be dragged.  It
never moves the arm on its own and never disables or emergency-stops it.
The jaws must already be OPEN -- open them in Studio before running.

    ~/.venvs/graspnet/bin/python touch_check.py
    ~/.venvs/graspnet/bin/python touch_check.py --no-zero-g   # arm moved otherwise

Disconnect LiteArm Studio first (it holds /dev/ttyACM0).
"""
from __future__ import annotations

import argparse

import numpy as np

import real_pick_anygrasp_only as rp


def _find_red(bgr, depth, K, tool_xy):
    """Base xy of the red blob nearest the arm's tool point, or None."""
    import cv2
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = (((hsv[:, :, 0] < 8) | (hsv[:, :, 0] > 172)) &
            (hsv[:, :, 1] > 130) & (hsv[:, :, 2] > 80))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 120:
            continue
        u, v = cen[i]
        zs = depth[max(0, int(v) - 2):int(v) + 3,
                   max(0, int(u) - 2):int(u) + 3].astype(float)
        zs = zs[zs > 0]
        if not zs.size:
            continue
        z = float(np.median(zs)) / 1000.0
        cam = np.array([(u - K[0, 2]) * z / K[0, 0],
                        (v - K[1, 2]) * z / K[1, 1], z])
        p = rp.R_BASE_CAM @ cam + rp.P_BASE_CAM + rp.OFFSET
        d = float(np.linalg.norm(p[:2] - tool_xy))
        if best is None or d < best[0]:
            best = (d, p, int(st[i, cv2.CC_STAT_AREA]), (int(u), int(v)))
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--spots", type=int, default=4)
    ap.add_argument("--no-zero-g", action="store_true",
                    help="do not enable or enter zero-g; the arm must be "
                         "positioned some other way")
    args = ap.parse_args()

    import litearm as pa
    import cv2

    arm = pa.Arm(port=args.port).connect()
    zg = not args.no_zero_g
    rows = []
    try:
        st = arm.get_state(refresh=True).value
        print(f"state: enabled={st.enabled} faulted={st.faulted} "
              f"fault={st.fault_detail!r}")
        if zg:
            if st.faulted or not st.enabled:
                for name, fn in (("reset", arm.reset),
                                 ("clear_faults", arm.clear_faults)):
                    try:
                        fn()
                    except Exception as exc:    # noqa: BLE001
                        print(f"  {name}: {type(exc).__name__}: {exc}")
                try:
                    arm.enable()
                except Exception as exc:        # noqa: BLE001
                    print(f"  enable: {type(exc).__name__}: {exc}")
            arm.zero_g_start()
            print("zero-g on -- drag the arm by hand; the jaws must be OPEN")
        arm.set_tcp_offset(xyz=(0.0, 0.0, rp.TCP_GRASP_CENTRE))
        for i in range(1, args.spots + 1):
            print(f"\n--- spot {i}/{args.spots}")
            # STEP 1: the block goes down and the arm moves OUT OF THE WAY,
            # so the frame is taken with a clear view -- the camera position
            # is recorded BEFORE the arm comes near the block.
            input("    place the red block in the BLUE box and drag the arm "
                  "OUT of the boxes (up, like home),\n"
                  "    then press Enter to photograph the block ... ")
            bgr, depth, K = rp.capture()
            cv2.imwrite(f"/tmp/touch_{i}.png", bgr)
            got = _find_red(bgr, depth, K, np.array([-0.14, 0.31]))
            if got is None:
                print("    no red blob in the blue box -- spot skipped")
                continue
            d, p, area, uv = got
            scene = {"frame": {"quads": [np.asarray(qq, float)
                                         for qq in rp.GRASP_FRAMES]}}
            inside = rp.in_grasp_frame(scene, p[:2], 1)
            print(f"    camera sees the block at ({p[0]:+.4f},{p[1]:+.4f})  "
                  f"blob {area} px at px{uv}  "
                  f"{'inside' if inside else 'OUTSIDE'} the blue quad")
            # STEP 2: now the arm is dragged to the grasp position.
            input("    drag the arm so the OPEN jaws could grasp that block, "
                  "then press Enter ... ")
            st = arm.get_state(refresh=True).value
            q = np.asarray(st.q, float)
            tool = np.asarray(arm.get_tool_tcp().value[:6], float)
            delta = p[:2] - tool[:2]
            m, k = rp._joint_margin(q)
            print(f"    arm    ({tool[0]:+.4f},{tool[1]:+.4f})  tool z "
                  f"{tool[2]:+.4f}")
            print(f"    DELTA (camera - arm) = ({delta[0]*1000:+.1f}, "
                  f"{delta[1]*1000:+.1f}) mm   |{np.linalg.norm(delta)*1000:.1f}| mm")
            print(f"    tightest joint J{k+1} at {np.degrees(m):+.1f} deg from "
                  "its limit")
            rows.append((i, tool[:2].copy(), p[:2].copy(), delta))
    except KeyboardInterrupt:
        print("\nCtrl+C -- stopping")
    finally:
        if zg:
            try:
                arm.zero_g_stop()
                print("zero-g off -- the arm holds its pose")
            except Exception as exc:            # noqa: BLE001
                print(f"zero_g_stop failed: {type(exc).__name__}: {exc}")
        rp.camera_close()
        arm.close()

    if not rows:
        print("\nno measurements")
        return
    import json, time as _time
    from pathlib import Path as _Path
    _out = _Path("/tmp") / f"touch_check_{_time.strftime('%Y%m%d_%H%M%S')}.json"
    _out.write_text(json.dumps({
        "note": "camera - arm at each spot, metres; saved by touch_check.py",
        "rows": [{"spot": i, "arm": list(map(float, t)),
                  "camera": list(map(float, p)),
                  "delta_m": list(map(float, d))}
                 for i, t, p, d in rows],
    }, indent=2))
    print(f"\nsaved {_out}")
    print("\n=== summary (camera - arm, mm) ===")
    print(f"{'spot':>4}  {'arm x':>8} {'arm y':>8}  {'cam x':>8} {'cam y':>8}"
          f"  {'dx':>7} {'dy':>7}")
    for i, t, p, d in rows:
        print(f"{i:>4}  {t[0]:+8.3f} {t[1]:+8.3f}  {p[0]:+8.3f} {p[1]:+8.3f}"
              f"  {d[0]*1000:+7.1f} {d[1]*1000:+7.1f}")
    dx = np.array([d[0] for _, _, _, d in rows]) * 1000
    dy = np.array([d[1] for _, _, _, d in rows]) * 1000
    print(f"\nmean delta ({dx.mean():+.1f}, {dy.mean():+.1f}) mm; "
          f"spread x {dx.max()-dx.min():.1f} mm, y {dy.max()-dy.min():.1f} mm")
    print("A small spread around one mean = translation error (fix with a "
          "constant).  A spread comparable to the mean = rotation/scale error "
          "(redo the nine-point calibration over the whole paper).")


if __name__ == "__main__":
    main()

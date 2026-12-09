"""How fast does the gripper actually REPORT its opening?  (gripper only)

The ARM IS NOT CONNECTED.  Nothing moves on its own: the jaws are opened once
and then only read.

WHY THIS EXISTS (2026-11-25): the pipeline read 14.0 -> 13.2 mm during a carry
and could not tell whether that was the object creeping out or the status link
only answering every few seconds.  A DM motor answers the CONTROL FRAMES it
receives -- a gripper holding a pose sends nothing by itself, and the LiteGrip
SDK says so in two places (``refresh_status``: "a gripper that is being driven
reports on its own, one that is idle sends nothing"; ``servo``: "the motor
self-locks into a communication-loss state about 100 ms after the frames stop").
So after ``grasp()`` returns there is no stream, and every reading is either a
0xCC-elicited frame or a cached one.  ``GripperState`` says which:

    fresh       -- a frame answered THIS call
    data_age_s  -- age of the frame the numbers came from

WHAT TO DO
    1. Run it.  The jaws open wide, then nothing moves.
    2. SQUEEZE THE JAWS SHUT BY HAND (or pull a held object out) and watch the
       ``open`` column.  There is no arm, so the jaws are free to move.
    3. Read the summary: if ``fresh`` is mostly False and ``data_age`` grows to
       seconds, the SDK is not the problem -- the STATUS LINK is quiet and the
       pipeline has been reading stale numbers between the rare answers.

    ~/.venvs/graspnet/bin/python grip_status_rate_test.py --seconds 15
"""
from __future__ import annotations

import argparse
import time
from types import SimpleNamespace

import numpy as np

import real_pick_anygrasp_only as rp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--can-channel", default="can0")
    ap.add_argument("--can-id", type=lambda v: int(v, 0), default=0x08)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--period", type=float, default=0.05)
    ap.add_argument("--no-refresh", action="store_true",
                    help="omit the 0xCC request (shows what a bare "
                         "get_state() returns on an idle bus)")
    ap.add_argument("--no-free", action="store_true",
                    help="keep the drive ENABLED (the jaws then hold their "
                         "pose and cannot be moved by hand).  Default is to "
                         "disable the GRIPPER so the jaws are limp -- this is "
                         "the gripper's drive, not the arm.")
    args = ap.parse_args()

    print("grip_status_rate_test: the ARM IS NOT CONNECTED and NOT MOVED.")
    grip = rp.setup_gripper(SimpleNamespace(
        can_channel=args.can_channel, can_id=args.can_id,
        open_mm=rp.WORK_STROKE_MM))
    if grip is None:
        print("no gripper -- nothing tested")
        return 1

    free = not args.no_free
    try:
        rp.open_wide(grip)
        if free:
            # An ENABLED drive holds the jaws where they are; nothing can move
            # them by hand.  Disabling the GRIPPER drive leaves them limp (the
            # arm is not involved at all -- this script never opens it).
            grip.disable()
            print("gripper drive DISABLED -- the jaws are limp, move them by "
                  "hand")
        time.sleep(0.3)
        print(f"\nreading for {args.seconds:.0f} s at {args.period*1000:.0f} ms "
              f"({'0xCC + read' if not args.no_refresh else 'read only'}).")
        print("SQUEEZE / PULL THE JAWS BY HAND NOW -- watch the open column.\n")
        print(f"{'t (s)':>7}{'open':>8}{'fresh':>7}{'age (ms)':>10}"
              f"{'torque':>9}")
        t0 = time.monotonic()
        rows = []
        while True:
            t = time.monotonic() - t0
            if t >= args.seconds:
                break
            if not args.no_refresh:
                grip.refresh_status()
            st = grip.get_state()
            age = float("nan") if st.data_age_s is None else st.data_age_s * 1e3
            rows.append((t, float(st.position_mm), bool(st.fresh), age,
                         float(st.torque_nm)))
            if len(rows) % 4 == 0:          # ~5 Hz of lines, not 20
                print(f"{t:7.2f}{st.position_mm:7.1f}mm{str(st.fresh):>7s}"
                      f"{age:10.0f}{st.torque_nm:+9.3f}")
            time.sleep(args.period)
    except KeyboardInterrupt:
        print("\nCtrl+C -- stopping")
    finally:
        if free:
            try:
                grip.enable()
                print("\ngripper drive re-enabled")
            except Exception as exc:        # noqa: BLE001
                print(f"\nre-enable failed: {type(exc).__name__}: {exc}")
        try:
            rp.open_wide(grip)
            print(f"jaws left OPEN at {grip.get_position():.1f} mm")
        except Exception as exc:            # noqa: BLE001
            print(f"could not open: {type(exc).__name__}: {exc}")

    if not rows:
        return 1
    fresh = np.array([r[2] for r in rows])
    ages = np.array([r[3] for r in rows])
    pos = np.array([r[1] for r in rows])
    ok_age = ages[np.isfinite(ages)]
    print("\n=== summary ===")
    print(f"reads: {len(rows)}   fresh: {int(fresh.sum())} "
          f"({100.0*fresh.mean():.0f} %)")
    if ok_age.size:
        print(f"data age: median {np.median(ok_age):.0f} ms, "
              f"max {ok_age.max():.0f} ms")
    # longest run of consecutive stale reads, in seconds
    worst = run = 0.0
    for (t, _p, f, _a, _q) in rows:
        run = run + args.period if not f else 0.0
        worst = max(worst, run)
    print(f"longest stale stretch: {worst:.2f} s")
    print(f"opening seen: {pos.min():.1f} .. {pos.max():.1f} mm")
    if fresh.mean() > 0.9:
        print("\n-> the status link answers every read; the SDK is NOT the "
              "limitation, and the pipeline's readings are live.")
    else:
        print("\n-> the status link is answering only part of the time.  The "
              "pipeline reads a CACHED number between answers, which is what a "
              "'6 s delay' looks like.  The fix is to keep a control stream "
              "running (the servo loop / grasp()'s hold) instead of polling an "
              "idle bus.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

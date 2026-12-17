"""Read the LiteGrip's opening the same way the pipeline does -- gripper only.

No arm is opened, imported or moved by this script.

    ~/.venvs/graspnet/bin/python grip_probe.py status
    ~/.venvs/graspnet/bin/python grip_probe.py sample --seconds 5 --refresh both
    ~/.venvs/graspnet/bin/python grip_probe.py zerog  --seconds 15
    ~/.venvs/graspnet/bin/python grip_probe.py hold   --force 10 --seconds 15
    ~/.venvs/graspnet/bin/python grip_probe.py open   --mm 74
    ~/.venvs/graspnet/bin/python grip_probe.py release

`zerog` and `hold` read the way LiteGrip Studio's zero-gravity mode does:

    every tick (default 200 Hz):  send_mit_frame(kp=0, kd=0, tau=...)
                                  -> poll(timeout_s=0.0)
                                  -> get_state(wait=False)

A control frame every tick makes the motor answer every tick, so the state
is the state of THIS tick.  That is the host computer's method; `sample`
still shows the other one (one 0xCC request per read) for comparison.

(The venv, not `python`/`python3`: that is where litegrip and its CAN stack
are installed; the system interpreter does not have them.)

WHAT IT PRINTS FOR EVERY READING

    value      the jaw opening in mm
    fresh      did a status frame arrive DURING this call?
    frame_age  how old the frame behind the numbers is
    tau/force  what the motor reports it is DELIVERING (not the command)
    vel        the motor's reported velocity

The pipeline's carry monitor reads exactly these three, and the 2026-11-28
drop was hidden because a value can be "fresh" (a frame arrived) and still be
hundreds of milliseconds old.  This script exists to show that on the bench:

  * `sample --refresh both` reads without a refresh and then with one, one
    after the other.  On an idle bus the no-refresh read usually repeats the
    previous frame (frame_age grows), and the refresh read jumps to the truth.
  * `hold` closes on whatever is between the pads and then samples with a
    refresh.  Pull the object out by hand and watch when the opening collapses
    -- and what frame_age the last "still holding" reading had.
  * `release` copies the pipeline's pre-release sequence (read, disable/enable,
    read, open).  It is where the 24.3 mm -> -1.0 mm contradiction showed up.

SAFETY: the jaws move in `open`, `hold` and `release`.  Nothing else moves.
Keep fingers out of the jaws.  Ctrl+C does NOT disable the gripper: after a
`hold` it keeps pushing with the grasp torque until you run `open` or release
it in Studio.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from litearm_paths import add_root, add_sdk_paths  # noqa: E402

add_root()
add_sdk_paths(litegrip=True)


# --------------------------------------------------------------------------
# The reading logic, copied from real_pick_anygrasp_only.jaw_sample
# --------------------------------------------------------------------------
def jaw_sample(grip, refresh=True):
    """(mm, fresh, age_s, torque_Nm, force_N, velocity_rad_s).

    ``refresh_status()`` sends a 0xCC request: "report your state now".  It is
    a query, not a command.  ``get_state()`` waits up to 50 ms for a frame and
    falls back to the cached readings, which is why ``fresh``/``age`` matter.

    The torque/force are what the motor reports it is delivering, NOT what was
    commanded: they come from the same status frame as the position.
    """
    if refresh:
        grip.refresh_status()
    st = grip.get_state()
    return (float(st.position_mm), bool(getattr(st, "fresh", False)),
            getattr(st, "data_age_s", None),
            float(getattr(st, "torque_nm", float("nan"))),
            float(getattr(st, "force_n", float("nan"))),
            float(getattr(st, "velocity_rad_s", float("nan"))))


def show(tag, mm, fresh, age, tau, force, vel):
    if age is None:
        age_s = "never"
    else:
        age_s = f"{age * 1000:7.0f} ms"
    print(f"  {tag:12s} {mm:7.2f} mm   fresh={str(fresh):5s}   frame_age={age_s}"
          f"   tau={tau:+.3f} Nm  {force:+5.2f} N  v={vel:+.3f} rad/s",
          flush=True)


# --------------------------------------------------------------------------
# Connection
# --------------------------------------------------------------------------
def connect(args, enable=False):
    from litegrip_compat import LiteGrip
    grip = LiteGrip(channel=args.can_channel, can_id=args.can_id)
    grip.connect()
    try:
        grip.load_calibration()
    except Exception as exc:            # noqa: BLE001 - report, keep going
        print(f"  (calibration: {type(exc).__name__}: {exc})")
    if enable:
        grip.enable()
        grip.actions.config.speed_mm_s = args.speed
        grip.actions.config.grasp_speed_mm_s = args.grasp_speed
    return grip


def summary(grip):
    cfg = grip.config
    mm_per_rad = float(getattr(cfg, "rad_to_mm", 0.0))
    print(f"  calibrated : {getattr(cfg, 'calibrated', '?')}")
    print(f"  closed/open: {cfg.pos_closed_rad:+.4f} / {cfg.pos_open_rad:+.4f} rad"
          f"   rad_to_mm {mm_per_rad:.2f}")
    print(f"  work stroke: {getattr(cfg, 'work_stroke_mm', '?')} mm")


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------
def cmd_status(args, grip):
    summary(grip)
    mm, fresh, age, tau, force, vel = jaw_sample(grip, refresh=True)
    show("now", mm, fresh, age, tau, force, vel)


def cmd_sample(args, grip):
    print("  t(s)   mode        value             (Ctrl+C stops)")
    t0 = time.monotonic()
    while args.seconds <= 0 or time.monotonic() - t0 < args.seconds:
        t = time.monotonic() - t0
        if args.refresh in ("no", "both"):
            mm, fresh, age, tau, force, vel = jaw_sample(grip, refresh=False)
            print(f"  {t:5.2f}", end="")
            show("no-refresh", mm, fresh, age, tau, force, vel)
        if args.refresh == "yes":
            mm, fresh, age, tau, force, vel = jaw_sample(grip, refresh=True)
            print(f"  {t:5.2f}", end="")
            show("refresh", mm, fresh, age, tau, force, vel)
        elif args.refresh == "both":
            mm, fresh, age, tau, force, vel = jaw_sample(grip, refresh=True)
            print(f"  {t:5.2f}", end="")
            show("refresh", mm, fresh, age, tau, force, vel)
            print()
        time.sleep(args.period)


def _stream(grip, args, tau_nm, note=""):
    """Read the way LiteGrip Studio's zero-gravity mode does.

    One MIT frame per tick (``kp=kd=0``), then a non-blocking ``poll`` and
    ``get_state(wait=False)``.  The motor answers a control frame with a status
    frame, so every tick brings a current reading -- no 0xCC request involved.
    The jaws are free to be pushed by hand when ``tau_nm`` is 0.
    """
    interval = 1.0 / max(1.0, args.stream_hz)
    print(f"  streaming {args.stream_hz:.0f} Hz (MIT kp=kd=0, "
          f"tau={tau_nm:+.3f} Nm){note}; printing every {args.period:.2f} s")
    print(f"  {'t(s)':>6} {'value':>10} {'fresh':>7} {'age':>7} "
          f"{'tau':>8} {'force':>8} {'vel':>8}   note")
    t0 = time.monotonic()
    next_t = t0
    last_print = t0 - 1.0
    low, stale, n = float("inf"), 0, 0
    try:
        while args.seconds <= 0 or time.monotonic() - t0 < args.seconds:
            st = grip.get_state(wait=False)
            q = float(st.position_rad)
            grip.send_mit_frame(q=q, kp=0.0, kd=0.0, dq=0.0, tau=tau_nm)
            grip.poll(timeout_s=0.0)
            now = time.monotonic()
            if now - last_print >= args.period:
                last_print = now
                st = grip.get_state(wait=False)
                mm = float(st.position_mm)
                fresh = bool(getattr(st, "fresh", False))
                age = getattr(st, "data_age_s", None)
                tau = float(getattr(st, "torque_nm", float("nan")))
                force = float(getattr(st, "force_n", float("nan")))
                vel = float(getattr(st, "velocity_rad_s", float("nan")))
                n += 1
                # Age decides, not `fresh`: after our own poll() the frame is
                # already consumed, so fresh=False with age=0 is the normal,
                # current case.
                is_stale = ((age > args.stale_ms / 1000.0) if age is not None
                            else (not fresh))
                if is_stale:
                    stale += 1
                low = min(low, mm)
                tag = ("NOT CURRENT" if is_stale
                       else ("CLOSED" if mm <= args.closed_mm else ""))
                print(f"  {now - t0:6.2f} {mm:9.2f}mm {str(fresh):>7} "
                      f"{(age * 1000 if age is not None else -1):7.0f}ms "
                      f"{tau:+8.3f} {force:+7.2f}N {vel:+8.3f}   {tag}",
                      flush=True)
            next_t += interval
            left = next_t - time.monotonic()
            if left > 0:
                time.sleep(left)
    finally:
        # Never leave the jaws pressing after the probe ends.
        try:
            st = grip.get_state(wait=False)
            grip.send_mit_frame(q=float(st.position_rad), kp=0.0, kd=0.0,
                                dq=0.0, tau=0.0)
            print("  zero-torque frame sent on exit: the jaws are free",
                  flush=True)
        except Exception as exc:        # noqa: BLE001
            print(f"  (zero-torque frame failed: {type(exc).__name__}: {exc})")
    print(f"  -- {n} prints, lowest {low:.2f} mm, {stale} not current "
          f"(threshold {args.stale_ms:.0f} ms)")


def cmd_zerog(args, grip):
    """Studio's zero-gravity mode: free jaws, one control frame per tick."""
    grip.enable()
    _stream(grip, args, 0.0,
            note=" (zero gravity: push the jaws by hand and watch the value)")


def cmd_hold(args, grip):
    grip.enable()
    grip.actions.config.grasp_speed_mm_s = args.grasp_speed
    print(f"  grasping at {args.force} N ...")
    res = grip.grasp(force_n=args.force, hold_s=0.5)
    print(f"  result: ok={getattr(res, 'ok', '?')} "
          f"reached={getattr(res, 'reached', '?')} "
          f"stalled={getattr(res, 'stalled', '?')}")
    # 10 N per Nm on this unit (measured: 0.886 Nm -> 8.86 N).
    tau = float(getattr(grip.config, "close_sign", 1)) * args.force * 0.1
    _stream(grip, args, tau, note=" -- PULL THE OBJECT OUT NOW")


def cmd_open(args, grip):
    grip.enable()
    grip.actions.config.speed_mm_s = args.speed
    before, fresh, age, tau, force, vel = jaw_sample(grip, refresh=True)
    show("before", before, fresh, age, tau, force, vel)
    res = grip.open()
    print(f"  open(): ok={getattr(res, 'ok', '?')} "
          f"reached={getattr(res, 'reached', '?')} "
          f"stalled={getattr(res, 'stalled', '?')}")
    mm, fresh, age, tau, force, vel = jaw_sample(grip, refresh=True)
    show("after", mm, fresh, age, tau, force, vel)


def cmd_release(args, grip):
    """Copy the pipeline's pre-release sequence and show every read."""
    grip.enable()
    grip.actions.config.speed_mm_s = args.speed
    print("  step 1: read while the last hold torque is still latched")
    mm, fresh, age, tau, force, vel = jaw_sample(grip, refresh=True)
    show("before", mm, fresh, age, tau, force, vel)
    print("  step 2: disable + enable (the pipeline does this before every open)")
    t = time.monotonic()
    grip.disable()
    grip.enable()
    print(f"  re-arm took {time.monotonic() - t:.2f} s")
    print("  step 3: read again, the way open_wide() does")
    mm, fresh, age, tau, force, vel = jaw_sample(grip, refresh=True)
    show("after re-arm", mm, fresh, age, tau, force, vel)
    print("  step 4: open and read the result")
    res = grip.open()
    print(f"  open(): ok={getattr(res, 'ok', '?')} "
          f"reached={getattr(res, 'reached', '?')} "
          f"stalled={getattr(res, 'stalled', '?')}")
    mm, fresh, age, tau, force, vel = jaw_sample(grip, refresh=True)
    show("after open", mm, fresh, age, tau, force, vel)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["status", "sample", "zerog", "hold",
                                        "open", "release"])
    ap.add_argument("--can-channel", default="can0")
    ap.add_argument("--can-id", type=lambda v: int(v, 0), default=0x08)
    ap.add_argument("--seconds", type=float, default=5.0,
                    help="how long to sample (0 = until Ctrl+C)")
    ap.add_argument("--period", type=float, default=0.1)
    ap.add_argument("--refresh", choices=["yes", "no", "both"], default="yes",
                    help="sample: read with a 0xCC request, without one, or both")
    ap.add_argument("--stale-ms", type=float, default=150.0,
                    help="a frame older than this is 'not current'")
    ap.add_argument("--closed-mm", type=float, default=1.0,
                    help="opening at or below this counts as shut")
    ap.add_argument("--force", type=float, default=10.0)
    ap.add_argument("--mm", type=float, default=74.0)
    ap.add_argument("--speed", type=float, default=70.0)
    ap.add_argument("--grasp-speed", type=float, default=40.0)
    ap.add_argument("--stream-hz", type=float, default=200.0,
                    help="zerog/hold: control frames per second (Studio uses "
                         "the same loop; 200 Hz is the MIT rate)")
    args = ap.parse_args(argv)

    print("grip_probe: LiteGrip only -- the arm is never opened or moved.")
    grip = connect(args, enable=args.command in ("zerog", "hold", "open",
                                                 "release"))
    try:
        cmd = {"status": cmd_status, "sample": cmd_sample, "zerog": cmd_zerog,
               "hold": cmd_hold, "open": cmd_open,
               "release": cmd_release}[args.command]
        cmd(args, grip)
    except KeyboardInterrupt:
        print("\n  Ctrl+C -- the gripper is left as it is (never disabled here).")
    finally:
        try:
            grip.disconnect()
        except Exception as exc:        # noqa: BLE001
            print(f"  (disconnect: {type(exc).__name__}: {exc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

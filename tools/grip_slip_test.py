"""Measure whether the post-lift emptiness check can actually see a slip.

    ~/.venvs/graspnet/bin/python grip_slip_test.py --attempts 3

The ARM IS NOT TOUCHED: only the gripper opens and closes, and it lets go of
its closed stop the moment a close is detected.

What it establishes, in order:

1. ``get_state()`` alone returns a CACHED reading on an idle bus, and
   ``refresh_status()`` is what makes the drive answer -- the premise of
   ``jaw_samples``.
2. ``grasp()`` leaves its 10 N feed-forward torque in force after its hold
   ends, so a released object really does let the pads close.
3. When the object IS pulled out, the opening reading runs down to the closed
   stop.  That is the whole premise of the ``CLOSED_MM = 10 mm`` test.

Each attempt: place an object between the jaws, grasp, then pull it out while
the numbers scroll.  An attempt only answers (3) if the object actually came
free -- the script says so explicitly, and a run where the opening never moves
is reported as INCONCLUSIVE rather than as a failed check.

How to make the object leave: 10 N is a firm grip (about 1 kg of friction
depending on the surface).  Use something small and smooth, and give it one
quick firm tug -- straight out along the jaws' opening, not a twist.  A heavy
object held by a thin edge slips out by itself.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from litearm_paths import add_root  # noqa: E402

add_root()

import numpy as np

import real_pick_anygrasp as rp

SAMPLE_S = 0.25


def read(grip):
    """One FRESH state read: 0xCC request, then a 50 ms wait for the answer."""
    grip.refresh_status()
    return grip.get_state()


def staleness(grip):
    """(1) Show that an idle bus answers nothing on its own."""
    print("\n[idle bus] does get_state() alone return a cache?")
    time.sleep(0.5)                          # let the open ramp finish
    for tag, refresh in (("without", False), ("with   ", True)):
        out = []
        for _ in range(3):
            if refresh:
                grip.refresh_status()
            st = grip.get_state()
            age = "never" if st.data_age_s is None \
                else f"{st.data_age_s*1000:.0f} ms"
            out.append(f"{st.position_mm:6.1f} mm fresh={st.fresh!s:5s} "
                       f"age={age}")
            time.sleep(0.1)
        print(f"      {tag} refresh: " + " | ".join(out))


def attempt(grip, args):
    """One grasp-and-pull.  Returns the sample rows, or None if skipped."""
    print(f"\n=== attempt ===")
    print("      put a SMALL, SMOOTH object between the jaws (they are open).")
    try:
        if input("      Enter to grasp, q to stop ... ").strip().lower() == "q":
            return None
    except EOFError:
        pass
    res = grip.grasp(force_n=args.force, hold_s=args.hold)
    print(f"      grasp(): ok={getattr(res, 'ok', '?')} "
          f"stalled={getattr(res, 'stalled', '?')} "
          f"force={getattr(res, 'force_n', args.force):.0f} N")
    print(f"      sampling {args.watch:.0f} s -- PULL THE OBJECT OUT NOW "
          f"(one quick, firm tug)")
    print(f"      {'t (s)':>7}{'opening':>10}{'torque':>10}{'force':>9}"
          f"{'err':>5}{'fresh':>7}")
    rows = []
    shut = 0
    t0 = time.time()
    while time.time() - t0 < args.watch:
        st = read(grip)
        rows.append((time.time() - t0, float(st.position_mm),
                     float(st.torque_nm), float(st.force_n),
                     int(st.error_code), bool(st.fresh)))
        print(f"      {rows[-1][0]:7.2f}{st.position_mm:9.1f}mm"
              f"{st.torque_nm:+9.3f}Nm{st.force_n:+8.1f}N"
              f"{st.error_code:5d}{str(st.fresh):>7s}")
        shut = shut + 1 if st.position_mm <= rp.CLOSED_MM else 0
        if shut >= 2:                        # closed and stayed closed: done
            print("      the pads are shut -- stop pressing the stop")
            break
        time.sleep(SAMPLE_S)
    return rows


def judge(rows, out):
    pos = np.array([r[1] for r in rows])
    tau = np.array([r[2] for r in rows])
    frc = np.array([r[3] for r in rows])
    frsh = np.array([r[5] for r in rows])
    np.savez(out, t=np.array([r[0] for r in rows]), opening_mm=pos,
             torque_nm=tau, force_n=frc, fresh=frsh)
    after = np.array([r[0] for r in rows]) > 0.3
    tau_hold = float(np.median(tau[after])) if after.any() else float(tau[-1])
    print(f"\n      opening {pos[0]:.1f} -> {pos[-1]:.1f} mm "
          f"(min {pos.min():.1f})   torque median {tau_hold:+.3f} Nm "
          f"(= {tau_hold/0.1:.1f} N)   fresh {int(frsh.sum())}/{len(frsh)}")
    latched = tau_hold > 0.5 * 0.1 * max(frc.max(), 1.0)
    slipped = pos.min() <= rp.CLOSED_MM
    if not latched:
        print("      -> torque NOT latched: a released object could never "
              "close the pads, so no opening test can see a slip")
    if slipped:
        print(f"      -> SLIP SEEN: the opening ran down to {pos.min():.1f} mm "
              f"(<= {rp.CLOSED_MM:.0f} mm) -- the check WOULD fire")
    else:
        print(f"      -> INCONCLUSIVE: the opening never went below "
              f"{pos.min():.1f} mm, i.e. the object did not come free.  "
              f"The check was not exercised.")
    return latched, slipped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--can-channel", default="can0")
    ap.add_argument("--can-id", type=lambda v: int(v, 0), default=0x08)
    ap.add_argument("--force", type=float, default=10.0)
    ap.add_argument("--hold", type=float, default=2.0)
    ap.add_argument("--watch", type=float, default=8.0,
                    help="seconds of sampling per attempt")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--open-mm", type=float, default=rp.WORK_STROKE_MM)
    ap.add_argument("--out", default="/tmp/grip_slip_test.npz")
    args = ap.parse_args()

    print("grip_slip_test: the arm is NOT connected and NOT moved.")
    grip = rp.setup_gripper(args)
    if grip is None:
        print("no gripper -- nothing tested")
        return 1

    latched = slipped = False
    tried = 0
    try:
        staleness(grip)
        for k in range(args.attempts):
            try:
                rows = attempt(grip, args)
            except KeyboardInterrupt:
                print("\n      Ctrl+C -- stopping")
                rows = None
            finally:
                try:
                    rp.open_wide(grip)
                except Exception as exc:    # noqa: BLE001
                    print(f"      could not open: {type(exc).__name__}: {exc}")
            if rows is None:
                break
            tried += 1
            l, s = judge(rows, args.out if k == 0 else f"{args.out}.{k+1}")
            latched = latched or l
            slipped = slipped or s
            if s:
                break
    finally:
        try:
            rp.open_wide(grip)
        except Exception:                   # noqa: BLE001
            pass

    print("\n=== overall ===")
    print(f"      attempts with samples: {tried}")
    print(f"      hold torque latched after grasp(): {'YES' if latched else 'NO'}")
    if slipped:
        print("      slip detected by the opening reading: YES -- the "
              "post-lift check can see a full escape")
    else:
        print("      slip detected: NO -- every attempt kept the object "
              "between the pads; nothing was concluded about the check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

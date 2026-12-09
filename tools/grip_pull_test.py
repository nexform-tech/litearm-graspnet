"""Can the pipeline's jaw-opening check SEE an object pulled out of the jaws?

THE ARM IS NOT TOUCHED -- only the LiteGrip opens and closes.  Each attempt
reproduces the pipeline's grasp exactly, using the pipeline's own constants:

    open_wide()                       # 70 mm/s ramp to WORK_STROKE_MM
    disable() + enable()              # the pipeline's re-arm before a close
    grasp(force_n=10 N, hold_s=GRASP_HOLD_S)   # 40 mm/s close
    -> check 1: the reading at the end of the close   (<= CLOSED_MM -> EMPTY)
    -> check 2: a live read right after the lift      (<= CLOSED_MM -> EMPTY)
    -> check 3: the 0.3 s watch at the pre-grasp      (<= CLOSED_MM -> EMPTY)
    -> check 4: the carry watch during the transfer   (<= CLOSED_MM -> LOST)

Here the "lift" and the "carry" do not happen (no arm), but the sampling the
checks would do is replayed at 0.1 s so the moment of the slip is visible.

    ~/.venvs/graspnet/bin/python grip_pull_test.py --attempts 3

Put an object between the open jaws, press Enter, and PULL IT OUT while the
numbers scroll.  At the end of each attempt the script says which pipeline
check would have fired and at what second -- or that NONE would, i.e. the
pipeline would have carried nothing and never noticed.

The grip is 10 N (about 1 kg of friction depending on the surface).  Small,
smooth objects come out with one quick firm tug straight along the opening.
"""
from __future__ import annotations

import argparse
import threading
import time
from types import SimpleNamespace

import numpy as np

import real_pick_anygrasp_only as rp


class Sampler:
    """Read the gripper every ``period`` s and keep (t, mm, Nm, N)."""

    def __init__(self, grip, period=0.1, refresh=True):
        self._grip = grip
        self._period = float(period)
        self._refresh = bool(refresh)
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)
        self.rows: list[tuple[float, float, float, float]] = []
        self._t0 = time.monotonic()

    def _run(self):
        while not self._stop.is_set():
            try:
                if self._refresh:
                    self._grip.refresh_status()
                st = self._grip.get_state()
                self.rows.append((time.monotonic() - self._t0,
                                  float(st.position_mm),
                                  float(st.torque_nm),
                                  float(st.force_n)))
            except Exception:               # noqa: BLE001 - a read is not vital
                break
            self._stop.wait(self._period)

    def start(self):
        self._th.start()
        return self

    def stop(self):
        self._stop.set()
        self._th.join(timeout=1.0)
        return self.rows


def attempt(grip, args, k):
    print(f"\n=== attempt {k} ===")
    rp.open_wide(grip)
    print("      put the object between the OPEN jaws")
    try:
        if input("      Enter to close (q to stop) ... ").strip().lower() == "q":
            return None
    except EOFError:
        pass
    # The pipeline re-arms the drive before every close (the second close of
    # a session otherwise reports stalled without moving).
    try:
        grip.disable()
        grip.enable()
    except Exception as exc:                # noqa: BLE001
        print(f"      re-arm failed: {type(exc).__name__}: {exc}")
    close = Sampler(grip, period=0.1, refresh=False).start()
    res = grip.grasp(force_n=args.force, hold_s=args.hold)
    close.stop()
    state = getattr(res, "state", None)
    closed = float(getattr(state, "position_mm", grip.get_position()))
    print(f"      close trace: "
          f"{' '.join(f'{r[1]:.1f}' for r in close.rows)} mm")
    print(f"      close ended at {closed:.1f} mm  "
          f"stalled={getattr(res, 'stalled', '?')}  "
          f"force={getattr(state, 'force_n', float('nan')):.1f} N")
    print(f"      CHECK 1 (close ended <= {rp.CLOSED_MM:.0f} mm): "
          f"{'EMPTY' if closed <= rp.CLOSED_MM else 'held'}")
    print(f"\n      PULL THE OBJECT OUT NOW -- sampling {args.watch:.0f} s at "
          f"0.1 s (the pipeline's checks 2-4)")
    print(f"      {'t (s)':>7}{'opening':>10}{'torque':>10}{'force':>9}")
    watch = Sampler(grip, period=0.1, refresh=True).start()
    t_end = time.monotonic() + args.watch
    seen = 0
    while time.monotonic() < t_end:
        time.sleep(0.5)
        for t, mm, tau, frc in watch.rows[seen:]:
            print(f"      {t:7.1f}{mm:9.1f}mm{tau:+9.3f}Nm{frc:+8.1f}N")
        seen = len(watch.rows)
    watch.stop()

    mm = np.array([r[1] for r in watch.rows])
    tt = np.array([r[0] for r in watch.rows])
    lo = float(mm.min()) if mm.size else closed
    first_shut = next((float(t) for t, v in zip(tt, mm)
                       if v <= rp.CLOSED_MM), None)
    drop = closed - lo
    print(f"\n      opening during the watch: start {closed:.1f} -> min "
          f"{lo:.1f} mm (drop {drop:+.1f})")
    if closed <= rp.CLOSED_MM:
        verdict = "the pipeline reported EMPTY at check 1 -- nothing to detect"
    elif first_shut is not None:
        verdict = (f"CHECK 2/3/4 WOULD FIRE: the opening reached "
                   f"{lo:.1f} mm <= {rp.CLOSED_MM:.0f} at {first_shut:.1f} s")
    elif drop > 2.0:
        verdict = (f"PARTIAL: the opening fell {drop:.1f} mm but never "
                   f"reached {rp.CLOSED_MM:.0f} -- the pipeline would still "
                   f"say HELD; only a 'drop > 2 mm' rule would catch it")
    else:
        verdict = ("MISSED: the opening never moved -- the pipeline would "
                   "carry nothing and report HELD the whole way")
    print(f"      -> {verdict}")
    return closed, lo, drop, first_shut


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--can-channel", default="can0")
    ap.add_argument("--can-id", type=lambda v: int(v, 0), default=0x08)
    ap.add_argument("--force", type=float, default=10.0)
    ap.add_argument("--hold", type=float, default=rp.GRASP_HOLD_S)
    ap.add_argument("--watch", type=float, default=10.0,
                    help="seconds of sampling after the close")
    ap.add_argument("--attempts", type=int, default=3)
    args = ap.parse_args()

    print("grip_pull_test: the ARM IS NOT CONNECTED and NOT MOVED.")
    grip = rp.setup_gripper(SimpleNamespace(
        can_channel=args.can_channel, can_id=args.can_id,
        open_mm=rp.WORK_STROKE_MM))
    if grip is None:
        print("no gripper -- nothing tested")
        return 1
    results = []
    try:
        for k in range(1, args.attempts + 1):
            try:
                got = attempt(grip, args, k)
            except KeyboardInterrupt:
                print("\n      Ctrl+C -- stopping")
                break
            if got is None:
                break
            results.append(got)
    finally:
        try:
            rp.open_wide(grip)
            print(f"      jaws left OPEN at {grip.get_position():.1f} mm")
        except Exception as exc:            # noqa: BLE001
            print(f"      could not open: {type(exc).__name__}: {exc}")

    if results:
        print("\n=== overall ===")
        for i, (c, lo, drop, tshut) in enumerate(results, 1):
            state = ("EMPTY at check 1" if c <= rp.CLOSED_MM else
                     f"detected at {tshut:.1f} s" if tshut is not None else
                     f"partial ({drop:+.1f} mm)" if drop > 2.0 else "MISSED")
            print(f"      attempt {i}: close {c:5.1f} mm -> min {lo:5.1f} "
                  f"({state})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

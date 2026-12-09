"""Is the gripper's position feedback frozen?

Everything the pipeline decides comes from ``position_mm``, and that number is
just the motor's reported ``position_rad`` scaled by the calibration.  If the
jaws visibly move while the number stands still, the feedback is frozen -- and
a frozen feedback is also what makes the motion violent: the servo sees no
error being corrected, keeps advancing the command, and the torque saturates.

This moves the jaws slowly between 73 mm and 30 mm (a plain positional ramp,
neither stop involved) and prints the commanded position against the measured
one, every 50 ms.  Watch the jaws at the same time:

    * measured tracks commanded      -> feedback is fine, the fault is elsewhere
    * commanded walks, measured flat -> feedback is frozen

    ~/.venvs/graspnet/bin/python grip_feedback_check.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from litearm_paths import add_root

HOME = add_root()

import real_pick_anygrasp as rp  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-mm", type=float, default=rp.WORK_STROKE_MM)
    ap.add_argument("--to-mm", type=float, default=30.0)
    ap.add_argument("--can-channel", default="can0")
    ap.add_argument("--can-id", type=lambda v: int(v, 0), default=0x08)
    args = ap.parse_args()

    setup = argparse.Namespace(can_channel=args.can_channel,
                               can_id=args.can_id, open_mm=rp.WORK_STROKE_MM)
    grip = rp.setup_gripper(setup)
    if grip is None:
        raise SystemExit("gripper unavailable")
    cfg = grip.config

    def mm(rad: float) -> float:
        return (float(cfg.pos_closed_rad) - float(rad)) * float(cfg.rad_to_mm)

    def rad(want_mm: float) -> float:
        return float(cfg.pos_closed_rad) - want_mm / float(cfg.rad_to_mm)

    def show(tag: str) -> None:
        st = grip.get_state(wait=True)
        age = "" if st.data_age_s is None else f"{st.data_age_s*1000:6.2f} ms"
        print(f"{tag:<26} pos={st.position_mm:6.2f} mm  "
              f"v={st.velocity_rad_s:+7.3f} rad/s  tau={st.torque_nm:+6.3f} Nm  "
              f"fresh={st.fresh!s:<5} age={age}")

    show("start")

    for label, target_mm in (("down to 30 mm", args.to_mm),
                             ("back up", args.from_mm)):
        print(f"\nmoving {label} at {rp.GRIP_SPEED_MM_S:.0f} mm/s -- "
              "watch the jaws while this prints")
        n = [0]

        def cb(p) -> None:
            n[0] += 1
            if n[0] % 10:                       # every 10 frames = 50 ms
                return
            cmd, pos = mm(p.cmd_rad), mm(p.pos_rad)
            flag = "  <-- MEASURED STUCK" if abs(pos - last[0]) < 0.05 else ""
            last[0] = pos
            print(f"   frame {n[0]:5d}   cmd {cmd:6.1f} mm   "
                  f"measured {pos:6.1f} mm   tau {p.torque_nm:+6.3f}{flag}")

        last = [1e9]
        res = grip.actions.ramp_to(rad(target_mm),
                                   speed_mm_s=rp.GRIP_SPEED_MM_S, progress=cb)
        print(f"   -> ok={res.ok} reached={res.reached} "
              f"stalled={getattr(res, 'stalled', None)}")
        show("after")

    grip.stop()
    print("\nIf 'MEASURED STUCK' appeared while the jaws were clearly moving, "
          "the encoder feedback is frozen -- that is a motor/driver fault, not "
          "a pipeline one.")


if __name__ == "__main__":
    main()

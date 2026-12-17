"""Read-only health check of the arm, the gripper and the links between them.

    ~/.venvs/graspnet/bin/python health_check.py

It never enables, disables, moves or writes anything: every number below is a
query.  Nothing is corrected either -- this prints what the hardware says.

Checks, in order:

* **Arm**  -- firmware version, enabled/faulted flags, per-joint error bits,
  temperatures (MOS and coil), torque, joint-limit margins, and a burst of
  status reads so a flaky serial link shows up as missed frames instead of as
  a mysterious "it disabled itself" later.
* **Gripper** -- calibration loaded, error code, temperature, opening, torque,
  and the same burst of reads.
* **Links** -- how many USB disconnects the kernel recorded today (the STM32
  controller carries BOTH the arm's serial port and the gripper's CAN), and
  whether the camera and can0 are present.

Exit code 0 when everything answered, 1 when a subsystem could not be read.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from litearm_paths import add_root, add_sdk_paths  # noqa: E402

add_root()
add_sdk_paths(litearm=True, litegrip=True)

ARM_PORT = "/dev/ttyACM0"
CAN_CHANNEL = "can0"
BURST = 20          # status reads per device


def line(title):
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def check_arm(port: str) -> bool:
    line(f"ARM ({port})")
    import litearm as pa
    try:
        arm = pa.Arm(port=port).connect()
    except Exception as exc:            # noqa: BLE001
        print(f"  CANNOT OPEN: {type(exc).__name__}: {exc}")
        if "lock" in str(exc).lower() or "resource" in str(exc).lower():
            print("  -> the port is held by something else; on this machine "
                  "that is usually litearm-studio-daemon:")
            print("     pkill -f litearm-studio-daemon")
        return False
    ok = True
    try:
        st = arm.get_state(refresh=True).value
        fw = getattr(arm, "fw_version", None)
        print(f"  firmware      : {fw}")
        print(f"  mode          : {st.mode_name}  flags={st.flag_names}")
        print(f"  enabled       : {st.enabled}")
        print(f"  faulted       : {st.faulted}   detail={st.fault_detail!r}")
        print(f"  joint_fault   : 0x{int(st.joint_fault):04x}")
        print(f"\n  {'joint':>5}{'q (rad)':>11}{'dq':>9}{'tau (Nm)':>10}"
              f"{'T mos':>7}{'T coil':>8}{'err':>5}{'margin':>9}")
        worst = 99.0
        try:
            import real_pick_anygrasp_only as _rp      # the arm's own limits
            _L = _rp.LIMITS
        except Exception:                              # noqa: BLE001
            _L = None
        for k, j in enumerate(st.joints):
            margin = ""
            if _L is not None and k < len(_L):
                m = min(j.q - _L[k][0], _L[k][1] - j.q)
                worst = min(worst, m)
                margin = f"{m:8.3f}"
            print(f"  {k + 1:>5}{j.q:>11.4f}{j.dq:>9.3f}{j.tau:>10.3f}"
                  f"{j.t_mos:>7.0f}{j.t_coil:>8.0f}{j.err:>5}{margin:>9}")
            # Per-joint err follows the DM motor code: 1 = enabled (normal),
            # 0 = disabled, anything else is a fault.  All seven reading 1 on
            # an enabled arm is the healthy case, not seven faults.
            if j.err not in (0, 1):
                ok = False
                print(f"        !! joint {k + 1} reports error 0x{j.err:02x}")
            if _L is not None and k < len(_L):
                m = min(j.q - _L[k][0], _L[k][1] - j.q)
                if m < 0.05:
                    ok = False
                    print(f"        !! joint {k + 1} is {m:.3f} rad from its "
                          f"limit ({_L[k][0]:+.4f}..{_L[k][1]:+.4f})")
            if j.t_coil >= 65:
                print(f"        !! joint {k + 1} coil {j.t_coil:.0f} C")
        if st.joint_fault:
            ok = False
            print(f"  !! joint_fault bitmap set: 0x{int(st.joint_fault):04x}")

        # Link quality: how many of BURST reads came back without waiting.
        t0 = time.monotonic()
        answered = 0
        for _ in range(BURST):
            t = time.monotonic()
            try:
                arm.get_state(refresh=True)
                if time.monotonic() - t < 0.06:
                    answered += 1
            except Exception:           # noqa: BLE001
                pass
        print(f"\n  link: {answered}/{BURST} status reads answered promptly "
              f"({(time.monotonic()-t0)/BURST*1000:.0f} ms/read)")
        if answered < BURST * 0.9:
            ok = False
            print("  !! the serial link is dropping frames")
        return ok
    finally:
        arm.close()


def check_gripper(channel: str) -> bool:
    line(f"GRIPPER ({channel})")
    try:
        from litegrip_compat import LiteGrip
    except Exception as exc:            # noqa: BLE001
        print(f"  SDK not importable: {exc}")
        return False
    try:
        grip = LiteGrip(channel=channel, can_id=0x08)
        grip.connect()
    except Exception as exc:            # noqa: BLE001
        print(f"  CANNOT CONNECT: {type(exc).__name__}: {exc}")
        print("  -> is can0 up?  ip -br link show can0")
        return False
    ok = True
    try:
        try:
            grip.load_calibration()
        except Exception as exc:        # noqa: BLE001
            print(f"  calibration: {type(exc).__name__}: {exc}")
        cfg = grip.config
        print(f"  calibrated    : {cfg.calibrated}")
        print(f"  closed/open   : {cfg.pos_closed_rad:+.4f} / "
              f"{cfg.pos_open_rad:+.4f} rad   (rad_to_mm {cfg.rad_to_mm:.2f})")
        grip.refresh_status()
        st = grip.get_state()
        print(f"  error code    : {st.error_code}  (1 = enabled)")
        print(f"  opening       : {st.position_mm:.1f} mm")
        print(f"  torque        : {st.torque_nm:+.3f} Nm  ({st.force_n:+.1f} N)")
        print(f"  temperature   : MOS {st.temperature_mos} C, coil "
              f"{st.temperature_coil} C")
        print(f"  fresh         : {st.fresh}, data age "
              f"{'never' if st.data_age_s is None else f'{st.data_age_s*1000:.0f} ms'}")
        if st.error_code not in (0, 1):
            ok = False
            print(f"  !! drive reports error code {st.error_code}")
        if st.temperature_coil >= 60:
            print(f"  !! coil at {st.temperature_coil} C")

        answered = 0
        t0 = time.monotonic()
        for _ in range(BURST):
            grip.refresh_status()
            s = grip.get_state()
            if s.fresh:
                answered += 1
        print(f"\n  link: {answered}/{BURST} status frames answered "
              f"({(time.monotonic()-t0)/BURST*1000:.0f} ms/read)")
        if answered < BURST * 0.9:
            ok = False
            print("  !! the CAN link is dropping frames")
        return ok
    finally:
        try:
            grip.disconnect()
        except Exception:               # noqa: BLE001
            pass


def check_links() -> None:
    line("LINKS")
    try:
        n = subprocess.run(["journalctl", "-k", "--since", "today", "--no-pager"],
                           capture_output=True, text=True).stdout.count("USB disconnect")
        print(f"  USB disconnects today : {n}")
        if n:
            print("  (the STM32 controller carries BOTH the arm's serial port "
                  "and the gripper's CAN -- each drop takes both down)")
    except Exception as exc:            # noqa: BLE001
        print(f"  USB log unreadable: {exc}")
    for cmd, what in ((["ip", "-br", "link", "show", "can0"], "can0"),
                      (["lsusb"], "lsusb")):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True).stdout
            if what == "can0":
                print(f"  can0 : {out.strip() or 'not present'}")
            else:
                print(f"  camera present: {'RealSense' in out}")
        except Exception:               # noqa: BLE001
            pass


def main() -> int:
    arm_ok = check_arm(ARM_PORT)
    grip_ok = check_gripper(CAN_CHANNEL)
    check_links()
    line("SUMMARY")
    print(f"  arm     : {'OK' if arm_ok else 'PROBLEM (see above)'}")
    print(f"  gripper : {'OK' if grip_ok else 'PROBLEM (see above)'}")
    return 0 if (arm_ok and grip_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())

English | [简体中文](README.zh-CN.md)

# Anygrasp — LiteArm SE AnyGrasp pick-and-place

This is the portable AnyGrasp bundle as it stood on **2026-11-28** (the
`Downloads/anygrasp` folder). It is deliberately **not** the later
`litearm-antigravity` pipeline: no RGB-vision detector, no SAM, no GraspGen,
no drop-pose planner. The code and parameters are the 2026-11-28 handover
values; only two structural additions were made for this standalone folder:

- `tools/check_anygrasp.py` has a two-line `litearm_paths.add_root()` bootstrap
  so it can find `pipeline/anygrasp_client.py` from the portable layout.
- This README and `README.zh-CN.md` are the main entry-point documentation for
  this standalone folder; the evaluation report
  ([`docs/evaluation-2026-11-28.md`](docs/evaluation-2026-11-28.md)), sample
  logs, process diagrams, and arm parameters are in `docs/`.

> **Evaluation summary (2026-11-28 snapshot)**: single-attempt execution success **782 / 834 (93.8%)**, object-level (≤ 3 attempts) **757 / 801 (94.5%)**, continuous 20-attempt single-object run **20 / 20 (100%)**. Sample logs and reproduction command are in [`docs/evaluation-2026-11-28.md`](docs/evaluation-2026-11-28.md).

---

## 1. What is in here

```text
Anygrasp/
  run_pick.sh                 entry point; forwards to pipeline/run_pick.sh
  requirements.txt
  pipeline/                   runnable code + URDF
    real_pick_anygrasp_only.py
    real_pick_anygrasp.py      older pipeline used by a few tools
    run_pick.sh
    anygrasp_client.py
    extrinsics.py
    arm_fk.py
    litearm_paths.py
    litegrip_compat.py        compatibility shim for the pinned litegrip SDK
    litearm_description.urdf
    test_place.py
    test_drop_to_grasp.py
    logs/                     created by pipeline/run_pick.sh at run time
  tools/                      calibration, probes, health checks, grip tests
  config/                     calibration and pose data (portable data root)
    calib_extrinsics.json
    calib_pixels.json
    calib_touches.json
    mount_plane.json
    place_pose.json
    robot_home.json
    calib_aruco_9.png
    README.md
    README.zh-CN.md
  docs/                       handover docs, evaluation report, sample logs, flow diagrams, arm data
```

`litearm_paths.py` finds `config/` from `pipeline/` or `tools/` and puts
`pipeline/` on `sys.path`. That is why the three directories can stay separate
and the whole folder can be copied anywhere.

## 2. Hardware and software

| Item | Value | Note |
| --- | --- | --- |
| Arm | LiteArm SE, 7-DOF | `/dev/ttyACM0`, exclusive; disconnect LiteArm Studio first |
| Gripper | LiteGrip | `can1` on the current rig (CLI default `can0`), CAN ID `0x08`; work stroke 74 mm |
| Camera | **RealSense D435i** | 1280×720 @30; depth aligned to colour; USB3 |
| AI box | Noema Edge | `192.168.31.64:18203`; must have **GRASPNET** loaded |
| Host | Linux x86_64 | Python **3.10** (the vendor `.so` is cp310) |

This snapshot's calibration is **D435i** (fx 910.5, fy 909.6, cx 645.1,
cy 383.7; reprojection 3.16 px). If you use a D405, do not reuse these values:
redo the calibration with the D405 and re-fit the paper plane.

### Install

```bash
python3.10 -m venv ~/.venvs/graspnet
~/.venvs/graspnet/bin/pip install -r requirements.txt

# The robot SDKs are not on PyPI:
~/.venvs/graspnet/bin/pip install -e /path/to/litearm-python
export LITEGRIP_SRC=/path/to/litegrip-python/src

# Vendor AnyGrasp binding (cp310 .so):
export FLEXIV_AIDK_LIB="/path/to/flexiv_aidk/lib_py"
```

`litearm_paths.py` also accepts `LITEARM_SDK`, `LITEARM_ROOT` and
`LITEARM_URDF` if the defaults do not match your machine.

### Gripper SDK (litegrip-python)

`LITEGRIP_SRC` is pinned to litegrip-python branch
`test/device-validation-20261125` (commit `e206ea6`). Check that branch out
and point `LITEGRIP_SRC` at its `src/` directory; do not edit the SDK itself.

That SDK line keeps the single-frame MIT entry private and drops `poll`,
`actions` and `get_position` from the public `LiteGrip` surface, and drops the
legacy `progress=` / `force_n=` keywords. The pipeline and gripper tools
therefore import `LiteGrip` from `pipeline/litegrip_compat.py`, which restores
`send_mit_frame`, `poll`, `actions` (`config`, `ramp_to`), `get_position`
(mapped to `get_state().position_mm`), and accepts the legacy keywords while
forwarding everything else to the SDK unchanged.

**`can1` calibration on the current rig:** the gripper is on `can1`, and
`~/.litegrip/can1_calibration.json` dated 2026-09-30 does not match this unit
(`open()` ends short and `grasp()` overruns the closed limit until the SDK
travel guard aborts). Before running on the rig, either replace that file with
the unit's known-good `can0` calibration with `"channel"` set to `"can1"`, or
re-run `examples/calibrate.py --channel can1` from the SDK checkout. Pass
`--can-channel can1` to the pipeline and the `tools/grip_*.py` tools;
`tools/health_check.py` and `pipeline/test_place.py --grip` still use `can0`.

### Hardware interface setup (new host)

- **Arm serial port**: make sure your user is in the `dialout` group (e.g. `sudo usermod -aG dialout $USER`, re-login required) and **LiteArm Studio is disconnected**.
- **Gripper CAN bus**: verify `can0` (or `can1` on the current rig) is up (`ip -br link show can0`); if down, bring it up per your CAN adapter / LiteGrip documentation (e.g. `sudo ip link set can0 up type can bitrate <baudrate>`).

---

## Quick parameter adaptation guide for a new environment

When deploying this repository to **your own table, camera, arm, or AI box**, update the following items in order:

| Category | What to change | Where to edit / how to generate | When required |
| --- | --- | --- | --- |
| Connection | AI box IP, arm serial port | Pass `--ip <IP> --port <PORT>` at runtime (or change CLI defaults) | Different host, AI box IP, or serial port |
| Camera & extrinsics | Intrinsics `K` & hand-eye `R/p` | Run `tools/calibrate_9pt.py` to write `config/calib_extrinsics.json` | **Required**: different camera (e.g. D435i→D405) or camera/table moved |
| Depth offset | `DEPTH_OFFSET_MM` | Edit `pipeline/real_pick_anygrasp_only.py` | Different camera model or depth bias |
| Work-surface plane | `PAPER_PLANE_A/B/C` | Fit with §3.2 script and paste into `pipeline/real_pick_anygrasp_only.py` | **Required**: first setup, table/paper moved, or sheet thickness changed |
| Grasp region | `GRASP_FRAMES` | Run `tools/measure_grasp_frame.py` (or `update_grasp_frame.py`) and paste into `pipeline/real_pick_anygrasp_only.py` | **Required**: grasp zone or tape corner positions changed |
| Mount guard | Mount collision plane | Run `tools/record_mount_plane.py` to write `config/mount_plane.json` | **Required**: camera mount position/geometry changed |
| Home & drop poses | `q_rad`, `tool_pose`, etc. | Update `config/robot_home.json` (`q_rad`); run `tools/record_place_pose.py` for `config/place_pose.json` | **Required**: camera FOV, mount, or drop bin position changed |
| Gripper / object limits | `TCP_GRASP_CENTRE`, `TOOL_LENGTH`, `FINGER_MARGIN`, `GRASP_Z_RANGE`, `MAX_OBJ_HEIGHT` | Edit `pipeline/real_pick_anygrasp_only.py` | Different gripper tips, or objects taller than 8–15 cm |

## 3. Calibration — the complete workflow

Everything below is a **physical** procedure. The scripts only enter zero-g
and read the arm's TCP; they never command a motion. Disconnect LiteArm
Studio first. Keep the stop button within reach.

### 3.1 Camera → robot: the 13-point calibration

1. Print `config/calib_aruco_9.png` at **100 %**, lay it flat on the white
   paper, fully inside the camera view. Printer scale does not matter — the
   3-D points come from the arm — but every marker must be detected.
2. Park the arm **out of the camera view**; it must not hide the board.
3. Run:

   ```bash
   ~/.venvs/graspnet/bin/python tools/calibrate_9pt.py --port /dev/ttyACM0
   ```

4. The script captures one frame and detects **9 ChArUco board corners**
   (7×5 board, 30 mm squares) plus the **4 corners of the white paper**
   (auto-detected from the sheet contour): **13 points**.
5. It enters zero-gravity. Drag the arm by hand so the **closed gripper tip**
   touches each point in the numbered order; press Enter after each.
6. It solves the camera-to-base transform and writes:

   | File | Content |
   | --- | --- |
   | `config/calib_extrinsics.json` | `R_base_cam`, `p_base_cam`, `K`, 13 `base_points`, 4 `region_corners_px`, `reproj_px` |
   | `config/calib_pixels.json` | corner pixels in the reference frame |
   | `config/calib_touches.json` | the 13 arm poses |
   | `config/calib_runs/<time>/` | reference frame, annotated corners, per-touch photo and joints |

   Check `reproj_px`. This snapshot is 3.16 px; a run much above ~5 px means a
   touch or a corner is wrong — redo the bad point.

### 3.2 Paper plane — `PAPER_PLANE_A/B/C`

The last four `base_points` are the **white paper's four corners**. They give
the plane the whole pipeline uses for object height and grasp/place height:

```bash
cd ~/Anygrasp
~/.venvs/graspnet/bin/python - <<'PY'
import json, numpy as np
d = json.load(open("config/calib_extrinsics.json"))
p = np.array(d["base_points"])[-4:]          # last 4 = paper corners
A = np.c_[np.ones(len(p)), p[:, 0], p[:, 1]]
c, *_ = np.linalg.lstsq(A, p[:, 2], rcond=None)
print("PAPER_PLANE_A/B/C =", c)
PY
```

Paste the three numbers into `pipeline/real_pick_anygrasp_only.py`:

```python
PAPER_PLANE_A = -0.020726
PAPER_PLANE_B = -0.003188
PAPER_PLANE_C = +0.019187
```

The current values are the 2026-11-26 calibration (fit residual ±0.6 mm).
**The paper is the work surface ("the pad"):** see §4 for what it controls and
what must be redone when it moves.

### 3.3 Camera-mount face — the motion guard

The mount is a leaning plate, not the vertical "wall". Measure it with the
arm's TCP:

```bash
~/.venvs/graspnet/bin/python tools/record_mount_plane.py
```

Take one clean background photo, enter zero-g, touch **3 spread-out points**
on the mount's face with the closed tip, Enter after each. It writes
`config/mount_plane.json` (normal pointing to the arm side, one point, raw
touches) and draws the plane back onto the photo. Guard margin is **30 mm**.
A fourth point can be used as a check.

> This snapshot has the **plane** guard only. If your mount is a bent rod,
> use the newer live-tree rod guard (`mount_rod.json`) instead.

### 3.4 Grasp frame — `GRASP_FRAMES`

The grasp area is the quadrilateral bounded by the **black tape L marks** on
the white paper, not the paper edge:

```bash
~/.venvs/graspnet/bin/python tools/measure_grasp_frame.py
```

It projects the current `GRASP_FRAMES` into the image, finds the tape
component near each corner, takes the **inner concave vertex**, projects it
onto the paper plane (default `PLANE_Z = -0.0165` in the script), and prints the new tuple plus each
corner's clearance to the mount. Paste the tuple into
`pipeline/real_pick_anygrasp_only.py`.
> **New environment note**: if your table height differs from this snapshot, update `PLANE_Z` at the top of `tools/measure_grasp_frame.py` to your own paper height (roughly `PAPER_PLANE_A` from §3.2) before running, or use `tools/update_grasp_frame.py`.

The current value is:

```python
GRASP_FRAMES = (
    (
        (+0.245, +0.153),
        (-0.204, +0.167),
        (-0.180, +0.430),
        (+0.224, +0.424),
    ),
)   # 449 x 277 mm
```

Without tape marks, `update_grasp_frame.py` can derive the frame from the white
sheet inset by 25 mm. Check that objects are not too close to the edge:

```bash
~/.venvs/graspnet/bin/python tools/edge_clearance.py --min-mm 40
```

### 3.5 Home and drop poses

- `config/robot_home.json` — the folded pose that keeps the whole gripper above
  the camera view. If your camera placement changes, put the arm in zero-g, fold it out of the camera FOV without touching the mount, read the 7 joint angles (rad) into `q_rad` in `config/robot_home.json`, and re-run `python pipeline/arm_fk.py` guard checks (the pipeline also checks them at run time).
- `config/place_pose.json` — the drop configuration. Park the arm by hand in
  zero-g, then:

  ```bash
  ~/.venvs/graspnet/bin/python tools/record_place_pose.py
  ```

  It writes `tool_pose`, `flange_pose` and **`q_rad`**. The place leg moves
  directly to `q_rad`; it does not re-solve IK.

### 3.6 Optional: static paper height map

```bash
~/.venvs/graspnet/bin/python tools/build_paper_map.py
```

With `paper_map.npz` present the pipeline uses the stored paper height;
without it, the paper is measured every frame. Rebuild it if the paper or the
table moves.

### 3.7 Deployment checklist

```bash
~/.venvs/graspnet/bin/python tools/check_anygrasp.py --ip 192.168.31.64  # AI box & GRASPNET service check
~/.venvs/graspnet/bin/python tools/health_check.py                      # arm, gripper, camera, can0
./run_pick.sh real_pick_anygrasp_only.py                                # dry run: prints, no motion
./run_pick.sh real_pick_anygrasp_only.py --execute --stage pre          # low speed to pre-grasp
```

Run `--execute --loop` only after these four pass, with someone beside the
stop button the first time.

## 4. The paper pad (垫纸) — what it is and what it controls

The **white paper under the objects is the work surface**. The pipeline does
not assume a fixed table height; it uses the paper plane:

- `white_pixels()` / `find_white_region()` find the bright sheet in the frame.
- `fit_paper_plane()` fits `z = A + B*x + C*y` when no calibrated plane is
  available; `PAPER_PLANE_A/B/C` is the arm-measured plane from §3.2.
- `height_above_plane()` turns the depth map into object height above that
  plane; `blobs_from_height()` uses it to propose objects.
- `paper_z()` uses `PAPER_PLANE` for the grasp point's height and the release
  height, so a wrong plane shifts every grasp in z.
- `FINGER_MARGIN = 4 mm` keeps the fingertips off the paper; `GRASP_Z_DROP =
  5 mm` is the model's z drop before closing.
- `build_paper_map.py` can freeze a static paper height map (`paper_map.npz`)
  instead of measuring it every frame.

**When to redo it:** every time the paper is replaced, moved, lifted, or a
different pad/thickness is put under the objects. Re-run the 13-point
calibration (the four paper corners are part of it), re-fit `PAPER_PLANE`, and
rebuild `paper_map.npz` if used. Also redo it if the table or camera moves.

Black tape is treated specially: its depth is unreliable, so the grasp-frame
measurement projects the tape corners onto the paper plane (`z = -0.0165`)
instead of trusting the depth at those pixels.

## 5. Run

```bash
./run_pick.sh real_pick_anygrasp_only.py --execute --loop
./run_pick.sh real_pick_anygrasp_only.py --execute
./run_pick.sh real_pick_anygrasp_only.py --execute --stage pre
./run_pick.sh real_pick_anygrasp_only.py                  # dry run
```

The wrapper uses `$PYTHON` (default `~/.venvs/graspnet/bin/python`) and tees
everything to `pipeline/logs/pick_<time>.log`.

Common parameters: `--execute` (actually move), `--loop`, `--stage
pre/down/grasp/place`, `--speed-joint/-cart/-contact/-place`, `--force`,
`--open-mm`, `--finger-margin`, `--ip 192.168.31.64`, `--port /dev/ttyACM0`.

## 6. Tools

| Tool | Purpose |
| --- | --- |
| `tools/calibrate_9pt.py` | 13-point camera/robot calibration |
| `tools/measure_grasp_frame.py` | re-measure `GRASP_FRAMES` from the tape L's |
| `tools/update_grasp_frame.py` | fallback: white-sheet outline inset 25 mm |
| `tools/record_mount_plane.py` | 3-point mount-face guard |
| `tools/record_place_pose.py` | record the drop configuration |
| `tools/build_paper_map.py` | optional static paper height map |
| `tools/edge_clearance.py` | check objects are not too close to the frame edge |
| `tools/health_check.py` | read-only arm/gripper/camera/can0 check |
| `tools/check_anygrasp.py` | read-only AI-box readiness check |
| `tools/probe_anygrasp.py` | one frame through the model, print candidates |
| `tools/preview_anygrasp.py` | draw the model's candidates |
| `pipeline/test_place.py` / `pipeline/test_drop_to_grasp.py` | single-leg motion tests |
| `tools/grip_*.py` | gripper cycle, force, slip, signal-rate tests |

## 7. Parameters in this snapshot

| Constant | Value |
| --- | --- |
| Camera K (D435i) | fx 910.529, fy 909.619, cx 645.063, cy 383.695 |
| Reprojection | 3.16 px (13 points) |
| `PAPER_PLANE_A/B/C` | −0.020726 / −0.003188 / +0.019187 |
| `DEPTH_OFFSET_MM` | 11.0 |
| `ROI_PIXEL_M` | 0.00075 |
| `CAPTURE_FRAMES` | 5 |
| `FINGER_MARGIN` | 0.004 m |
| `GRASP_Z_DROP` | 0.005 m |
| `GRASP_FRAMES` | 449 × 277 mm (four vertices above) |
| `TCP_GRASP_CENTRE` | 0.160835 m |
| `TOOL_LENGTH` | 0.176629 m |

## 8. Notes and scope

- This is the **D435i** snapshot. A D405 needs a fresh calibration; the live
  tree has the D405 values and should not be mixed with this folder.
- No GraspGen, SAM, RGB-vision detector or drop-pose planner is included.
- The motion guard is the **mount plane** in this snapshot; the bent-rod guard
  is newer.
- The AI box must have GRASPNET loaded and listening on 18203.
- The camera must be on USB3; USB2 cannot carry 1280×720@30 colour + depth.
- `tools/anygrasp_pick_litegrip.py`, `tools/anygrasp_bin_litegrip.py` and
  `tools/anygrasp_stack_litegrip.py` import `litegrip_gripper`, which is not
  part of this repository; they need the `litearm-mujoco` tree (where
  `litegrip_gripper.py` lives) on `sys.path`.
- Arm parameters and end-effector dimensions are in [`docs/机械臂参数.md`](docs/机械臂参数.md), and the full execution flow diagram is in [`docs/流程全图-2026-11-26.md`](docs/流程全图-2026-11-26.md).

## 9. Troubleshooting and recovery

| Symptom | Cause | Handling |
| --- | --- | --- |
| `Could not exclusively lock port /dev/ttyACM0` | LiteArm Studio is still connected | Disconnect LiteArm Studio first |
| Detection returns 0 candidates (`status_code -1`) | AI box GRASPNET service stopped or unloaded | Reload GRASPNET in Noema Edge, or run `tools/check_anygrasp.py` |
| `Frame didn't arrive within 5000` / `Device or resource busy` | USB autosuspend or UVC release delay | The pipeline retries automatically (up to 4 times); use a USB3 port and disable USB autosuspend if persistent |
| `POS_VIOL` latch (common on J6) | Joint exceeded its limit | Push the joint back into range by hand, then run `reset()` + `clear_faults()` (or `tools/recover_joint_limits.py`) |
| `CYCLE ABANDONED: KeepOutViolation` | Planned path approaches wall (< 20 mm) or mount face (< 30 mm) | Guard blocked it by design; check `at (x,y,z)` in the log and adjust drop pose or mount guard if frequent |
| `IKError` on Cartesian segment | Waypoint IK unsolvable or jumps | Release leg automatically tries alternate yaw; grasp leg advances to next candidate |
| `received 0x4E ... queue is empty` | Firmware/host request-reply mismatch | Pipeline auto-retries with `reconnect()` once and skips only that cycle if needed |
| `LOST IN TRANSIT` | `JawWatch` detected object slip during carry | Pipeline aborts the cycle, opens jaws safely, and returns Home |

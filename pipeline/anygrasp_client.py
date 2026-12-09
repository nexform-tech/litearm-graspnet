"""Client for the Noema Edge GRASPNET (AnyGrasp) service.

The model runs on the Flexiv/Noema AI control box (aarch64).  This module only
talks to that box through the vendor `flexivaidk` binding; it does not run
AnyGrasp locally.

Verified contract (from the previous deployment):

    input : RGB BGR PNG bytes, depth uint16 millimetres aligned to RGB,
            K as [w, h, cx, cy, fx, fy] (pixels, note the order)
            obj_name = GRASPNET_graspnet_test_local (no robot attached)
            custom   = POSE6D
    output: obj_pose  = [x, y, z, qw, qx, qy, qz] in the colour camera optical
                        frame (x right, y down, z forward), metres
            double_value = gripper opening width, metres

The binding is a compiled .so and only supports CPython 3.10 (x86_64).  Point
FLEXIV_AIDK_LIB at the directory containing it.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

DEFAULT_OBJ = "GRASPNET_graspnet_test_local"
ROBOT_OBJ = "GRASPNET_graspnet_0"
DEFAULT_CUSTOM = "POSE6D"

try:                                    # project root, wherever it is checked out
    from litearm_paths import ROOT as _ROOT
except Exception:                       # noqa: BLE001 - standalone import
    _ROOT = Path.home() / "litearm-mujoco"

# Candidate locations for flexivaidk.cpython-310-x86_64-linux-gnu.so.
# $FLEXIV_AIDK_LIB wins; a tree shipped with the code comes next.
_AIDK_CANDIDATES = (
    os.environ.get("FLEXIV_AIDK_LIB", ""),
    str(_ROOT / "anygrasp_sdk/lib_py"),
    str(Path.home() / "anygrasp_aidk/lib_py"),
    str(Path.home() / "any grasp/flexiv_aidk/lib_py"),
    "/tmp/anygrasp_extract/any grasp/flexiv_aidk/lib_py",
)


class AnyGraspError(RuntimeError):
    """Raised when the remote service or the local binding is unavailable."""


def load_aidk(lib_path: str | None = None):
    """Import the vendor binding from *lib_path* (or a known location)."""
    candidates = [lib_path] if lib_path else list(_AIDK_CANDIDATES)
    for candidate in candidates:
        if candidate and Path(candidate).is_dir():
            sys.path.insert(0, str(candidate))
            try:
                import flexivaidk  # type: ignore
            finally:
                sys.path.pop(0)
            return flexivaidk
    raise AnyGraspError(
        "flexivaidk not found. Set FLEXIV_AIDK_LIB to the directory containing "
        "flexivaidk.cpython-310-x86_64-linux-gnu.so (Python 3.10 only)."
    )


# --------------------------------------------------------------------------
# Pose helpers (the format is easy to get wrong; keep them in one place)
# --------------------------------------------------------------------------
def quat_wxyz_to_R(q: Sequence[float]) -> np.ndarray:
    """Convert a [qw, qx, qy, qz] quaternion to a rotation matrix."""
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        raise ValueError("zero quaternion")
    w, x, y, z = q / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pose7_to_T(pose7: Sequence[float]) -> np.ndarray:
    """[x, y, z, qw, qx, qy, qz] -> homogeneous transform."""
    pose7 = np.asarray(pose7, dtype=float).reshape(7)
    T = np.eye(4)
    T[:3, :3] = quat_wxyz_to_R(pose7[3:])
    T[:3, 3] = pose7[:3]
    return T


def topdown_tcp_pose(
    pos_base: Sequence[float],
    closing_base: Sequence[float],
    ee_offset: float,
    closing_axis: str = "y",
) -> tuple[np.ndarray, np.ndarray]:
    """Build a tool-down TCP pose whose jaw axis follows *closing_base*.

    Args:
        pos_base: grasp centre (contact midpoint) in the robot base frame.
        closing_base: jaw closing direction in the robot base frame.
        ee_offset: distance from the TCP to the grasp centre along the tool axis.
        closing_axis: which tool axis the jaws close along ("x" or "y").

    Returns:
        (tcp_position, R_base_tcp) with the tool +Z pointing down.
    """
    closing = np.asarray(closing_base, dtype=float)
    horizontal = np.array([closing[0], closing[1], 0.0])
    norm = np.linalg.norm(horizontal)
    if norm < 1e-6:
        horizontal = np.array([1.0, 0.0, 0.0])
    else:
        horizontal /= norm

    z_tool = np.array([0.0, 0.0, -1.0])
    if closing_axis == "y":
        y_tool, x_tool = horizontal, None
        x_tool = np.cross(y_tool, z_tool)
        x_tool /= np.linalg.norm(x_tool)
        R = np.column_stack([x_tool, y_tool, z_tool])
    elif closing_axis == "x":
        x_tool = horizontal
        y_tool = np.cross(z_tool, x_tool)
        y_tool /= np.linalg.norm(y_tool)
        R = np.column_stack([x_tool, y_tool, z_tool])
    else:
        raise ValueError("closing_axis must be 'x' or 'y'")

    tcp = np.asarray(pos_base, dtype=float) - R @ np.array([0.0, 0.0, ee_offset])
    return tcp, R


# --------------------------------------------------------------------------
# Remote client
# --------------------------------------------------------------------------
class AnyGraspClient:
    """Thin wrapper around the AIDK detect call."""

    def __init__(
        self,
        ip: str,
        aidk_lib: str | None = None,
        timeout_s: float = 30.0,
        obj_name: str = DEFAULT_OBJ,
        custom: str = DEFAULT_CUSTOM,
    ) -> None:
        self.ip = ip
        self.obj_name = obj_name
        self.custom = custom
        self._timeout_s = float(timeout_s)
        self._aidk = load_aidk(aidk_lib)
        self._client = self._aidk.AIDKClient(ip, self._timeout_s)

    def _reconnect(self) -> None:
        """Rebuild the AIDK client, and with it the gRPC channel.

        After the box restarts or reloads the model, the existing channel stays
        dead and every call fails with "failed to connect to all addresses"
        while ``is_ready()`` keeps reporting the stale status file as ready.
        Rebuilding the client is the only way back without restarting Python.
        """
        try:
            self._client = self._aidk.AIDKClient(self.ip, self._timeout_s)
        except Exception:  # noqa: BLE001 - the retry loop handles it
            pass

    def wait_ready(self, wait_s: float = 20.0) -> None:
        """Block until the box reports ready, tolerating transient errors.

        The box drops to "not ready" on its own -- InferApp keeps answering RPC
        but stops advertising the app (``all_direct_command()`` shows only
        ``test_0``/``test_local``), and no amount of waiting brings it back.
        AIDK's ``warmup()`` does: it reloads the app on the box.  So the wait
        ends with one warmup and a short grace period before giving up.
        """
        deadline = time.time() + wait_s
        while True:
            try:
                if self._client.is_ready():
                    return
            except Exception:  # noqa: BLE001 - the socket can drop mid-reload
                pass
            if time.time() > deadline:
                break
            time.sleep(0.5)
        try:
            print(f"[AnyGrasp] {self.ip} not ready -- asking the box to warm up")
            self._client.warmup()
        except Exception as exc:  # noqa: BLE001 - report, then fail below
            raise AnyGraspError(
                f"{self.ip}:18203 not ready after {wait_s:.0f}s and warmup "
                f"failed ({type(exc).__name__}: {exc}) -- InferApp is down"
            ) from exc
        grace = time.time() + 30.0
        while time.time() < grace:
            try:
                if self._client.is_ready():
                    return
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1.0)
        raise AnyGraspError(
            f"{self.ip}:18203 still not ready 30 s after warmup -- check the "
            "GRASPNET app on the box"
        )

    def commands(self) -> list[str]:
        return list(self._client.all_direct_command())

    def detect(
        self,
        rgb_bgr: np.ndarray,
        depth_mm: np.ndarray,
        K: np.ndarray,
        retries: int = 12,
        retry_wait_s: float = 2.0,
        ready_timeout_s: float = 20.0,
    ) -> list[dict[str, Any]]:
        """Send one RGB-D frame and return candidates in the camera optical frame.

        Args:
            rgb_bgr: HxWx3 uint8, BGR (OpenCV default).
            depth_mm: HxW uint16, millimetres, aligned to the colour image.
            K: 3x3 colour-camera intrinsics.

        Returns:
            [{"pose7_cam": [...7 floats...], "width_m": float}, ...] in the
            remote ranking order.
        """
        rgb_bgr = np.asarray(rgb_bgr)
        depth_mm = np.asarray(depth_mm)
        if rgb_bgr.ndim != 3 or rgb_bgr.shape[2] != 3:
            raise ValueError(f"rgb_bgr must be HxWx3, got {rgb_bgr.shape}")
        if depth_mm.dtype != np.uint16:
            raise ValueError(f"depth must be uint16 millimetres, got {depth_mm.dtype}")
        if rgb_bgr.shape[:2] != depth_mm.shape[:2]:
            raise ValueError(
                f"RGB/depth size mismatch: {rgb_bgr.shape[:2]} vs {depth_mm.shape[:2]}"
            )
        K = np.asarray(K, dtype=float).reshape(3, 3)
        h, w = depth_mm.shape[:2]
        # The service expects [w, h, cx, cy, fx, fy], not [fx, fy, cx, cy].
        camera_intrinsic = [w, h, K[0, 2], K[1, 2], K[0, 0], K[1, 1]]

        # InferApp can briefly refuse connections right after boot or while it
        # reloads the model ("failed to connect to all addresses" from the
        # binding).  Wait for is_ready() to come back instead of sleeping a
        # fixed amount, then resend the same frame.
        ok = False
        last_error = ""
        for attempt in range(max(1, int(retries))):
            try:
                ok = self._client.detect_with_image(
                    obj_name=self.obj_name,
                    camera_id="",
                    coordinate_id=0,
                    camera_pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                    camera_intrinsic=camera_intrinsic,
                    rgb_input=cv2.imencode(".png", rgb_bgr)[1],
                    depth_input=cv2.imencode(".png", depth_mm)[1],
                    custom=self.custom,
                )
            except Exception as exc:  # noqa: BLE001 - retry any transport error
                ok = False
                last_error = f"{type(exc).__name__}: {exc}"
            if ok:
                break
            if attempt + 1 < retries:
                # The box refuses connections for a while after a session is
                # killed without closing (observed: 90 s was not enough after a
                # Ctrl+C during a grasp), and it also drops its worker on its
                # own now and then.  Keep trying for ~3.5 minutes in total.
                wait = min(retry_wait_s * (2 ** attempt), 20.0)
                try:
                    st = self._client.get_current_state()
                    state_txt = (f"{st.status_code} {st.status_name!r} "
                                 f"{st.status_message!r}")
                except Exception as exc:  # noqa: BLE001 - diagnostics only
                    state_txt = f"<{type(exc).__name__}>"
                try:
                    cmds = list(self._client.all_direct_command())
                    state_txt += f" cmds={cmds}"
                except Exception as exc:  # noqa: BLE001 - diagnostics only
                    cmds = None
                    state_txt += f" cmds=<{type(exc).__name__}>"
                try:
                    ready_now = bool(self._client.is_ready())
                    state_txt += f" ready={ready_now}"
                except Exception:  # noqa: BLE001 - diagnostics only
                    ready_now = False
                print(f"[AnyGrasp] detect failed (box state={state_txt}), "
                      f"reconnecting in {wait:.0f}s (retry {attempt + 1}/{retries})")
                time.sleep(wait)
                self._reconnect()
                if ready_now is False or cmds == []:
                    # Two observed bad states on the box, and warmup() clears
                    # both: the app is unloaded (cmds == []) while is_ready()
                    # still says OK, or the box falls to state -1 / ready=False
                    # while the commands are still listed.  Measured: warmup
                    # took state -1 -> 1 'OK' and made the next detect work.
                    try:
                        print("[AnyGrasp] box not ready -- warming up")
                        self._client.warmup()
                        time.sleep(2.0)
                    except Exception as exc:  # noqa: BLE001 - diagnostics only
                        print(f"[AnyGrasp] warmup failed: "
                              f"{type(exc).__name__}: {exc}")
                try:
                    self.wait_ready(ready_timeout_s)
                except AnyGraspError as exc:
                    last_error = str(exc)
        if not ok:
            try:
                cmds = list(self._client.all_direct_command())
            except Exception:  # noqa: BLE001 - diagnostics only
                cmds = None
            hint = (
                "the box reports OK but advertises no workflow commands -- "
                "InferApp is restarting or its GRASPNET app is not registered; "
                "restart InferApp in Noema Edge"
                if cmds == []
                else "check the AI box / InferApp"
            )
            raise AnyGraspError(
                f"detect_with_image returned False after {retries} attempts "
                f"(obj_name={self.obj_name}, custom={self.custom}); "
                f"last error: {last_error or 'none'}; box commands: {cmds}; {hint}"
            )

        ok_pose, pose_results = self._client.parse_result(
            self.obj_name, "obj_pose", -1
        )
        if not ok_pose:
            raise AnyGraspError("parse_result(obj_pose) failed")
        ok_width, width_results = self._client.parse_result(
            self.obj_name, "double_value", -1
        )

        poses = [
            [float(x) for x in np.asarray(vec).reshape(-1)]
            for result in (pose_results or [])
            for vec in (result.vect or [])
        ]
        widths = (
            [float(result.double_value) for result in (width_results or [])]
            if ok_width
            else []
        )
        if len(widths) < len(poses):
            widths += [float("nan")] * (len(poses) - len(widths))
        return [
            {"pose7_cam": pose, "width_m": width}
            for pose, width in zip(poses, widths)
        ]

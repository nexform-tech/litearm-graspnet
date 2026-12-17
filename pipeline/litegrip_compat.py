"""Compatibility layer between the pick pipeline and litegrip-python.

The pick pipeline and the gripper tools were written against the 0.29-era
litegrip API.  The pinned SDK line ``test/device-validation-20261125``
(commit ``e206ea6``) keeps the single-frame MIT entry private
(``LiteGrip._send_mit_frame``), drops ``poll`` / ``actions`` / ``get_position``
from the public ``LiteGrip`` surface, and drops the legacy ``progress=`` /
``force_n=`` keywords.

This module restores the entry-point shapes the pipeline uses without editing
the SDK, so the SDK checkout named by ``LITEGRIP_SRC`` can be replaced as a
whole.  Everything not wrapped here is forwarded to the underlying ``LiteGrip``
instance unchanged.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import litegrip as _sdk

__all__ = ["LiteGrip", "LiteGripError", "sdk_module"]

LiteGripError = _sdk.LiteGripError


def sdk_module() -> Any:
    """The underlying ``litegrip`` module, for diagnostics and tests."""
    return _sdk


class LiteGrip:
    """``litegrip.LiteGrip`` with the 0.29-era entry points restored.

    Args:
        channel: SocketCAN interface (``can0`` / ``can1``).
        can_id: Gripper motor CAN ID.
        mst_id: Master ID.  ``None`` means "use the SDK default"; the pinned
            SDK rejects ``None``, so the keyword is only passed when set.
        **kwargs: Forwarded verbatim to ``litegrip.LiteGrip``.
    """

    def __init__(self, channel: str = "can0", can_id: int = 0x08,
                 mst_id: Optional[int] = None, **kwargs: Any) -> None:
        sdk_kwargs = dict(kwargs)
        sdk_kwargs["channel"] = channel
        sdk_kwargs["can_id"] = can_id
        if mst_id is not None:
            sdk_kwargs["mst_id"] = mst_id
        object.__setattr__(self, "_sdk", _sdk.LiteGrip(**sdk_kwargs))

    # ---- restored 0.29-era entry points ----
    def send_mit_frame(self, q: float, kp: float, kd: float,
                       dq: float = 0.0, tau: float = 0.0) -> bool:
        """Send one MIT control frame using the public 0.29 name.

        The pinned SDK keeps this as the private ``_send_mit_frame``; older
        SDKs expose ``send_mit_frame`` publicly.

        Returns:
            True if the frame was sent.  A ``False`` leaves the reason in
            :attr:`last_send_error`, forwarded from the SDK.
        """
        send = getattr(self._sdk, "_send_mit_frame", None)
        if send is None:
            send = getattr(self._sdk, "send_mit_frame", None)
        if send is None:
            raise LiteGripError(
                "the litegrip SDK has no single-frame MIT entry point")
        return bool(send(q, kp, kd, dq, tau))

    def poll(self, timeout_s: float = 0.0) -> bool:
        """Poll for one status frame and update the cached motor state.

        Returns:
            True if a status frame for this gripper was received.
        """
        poll = getattr(self._sdk, "poll", None)
        if callable(poll):
            return bool(poll(timeout_s=timeout_s))
        can = getattr(self._sdk, "_can", None)
        if can is None:
            return False
        # The pinned SDK moved poll to the CAN layer.  Its own reads and writes
        # take ``_io_lock``; legacy poll() took the lock too, so mirror that.
        lock = getattr(self._sdk, "_io_lock", None)
        if lock is None:
            return bool(can.poll(timeout_s=timeout_s))
        with lock:
            return bool(can.poll(timeout_s=timeout_s))

    @property
    def actions(self) -> Any:
        """The motion engine (``config``, ``ramp_to``, ``open``, ...)."""
        actions = getattr(self._sdk, "actions", None)
        if actions is not None:
            return actions
        actions = getattr(self._sdk, "_actions", None)
        if actions is None:
            raise AttributeError("the litegrip SDK exposes no actions layer")
        return actions

    def get_position(self) -> float:
        """Current jaw opening in millimetres."""
        get_position = getattr(self._sdk, "get_position", None)
        if callable(get_position):
            return float(get_position())
        return float(self._sdk.get_state().position_mm)

    def open(self, speed_mm_s: Optional[float] = None, *,
             force_n: Optional[float] = None,
             progress: Optional[Callable[..., None]] = None):
        """Open the gripper; accepts the legacy ``force_n=`` keyword.

        The pinned SDK's open() is a position ramp with no force budget, so
        ``force_n`` is accepted for old callers and ignored.
        """
        if progress is not None:
            return self.actions.open(speed_mm_s, progress=progress)
        if speed_mm_s is None:
            return self._sdk.open()
        return self._sdk.open(speed_mm_s)

    def close(self, speed_mm_s: Optional[float] = None, *,
              progress: Optional[Callable[..., None]] = None):
        """Close the gripper; forwards the optional progress callback."""
        if progress is not None:
            return self.actions.close(speed_mm_s, progress=progress)
        if speed_mm_s is None:
            return self._sdk.close()
        return self._sdk.close(speed_mm_s)

    def grasp(self, force_n: Optional[float] = None, hold_s: float = 0.0, *,
              progress: Optional[Callable[..., None]] = None):
        """Grasp with a set force; accepts the legacy ``progress=`` keyword.

        The pinned SDK's top-level grasp() dropped ``progress``; its action
        engine still accepts it, so route the traced call there.
        """
        if progress is not None:
            return self.actions.grasp(force_n, hold_s, progress=progress)
        return self._sdk.grasp(force_n=force_n, hold_s=hold_s)

    # ---- transparent forwarding ----
    def __getattr__(self, name: str) -> Any:
        return getattr(self._sdk, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_sdk":
            object.__setattr__(self, name, value)
        else:
            setattr(self._sdk, name, value)

    def __enter__(self) -> "LiteGrip":
        self._sdk.__enter__()
        return self

    def __exit__(self, *exc_info: Any) -> Any:
        return self._sdk.__exit__(*exc_info)

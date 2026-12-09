"""Where this project, its data files and its SDKs live.

Every script used to hardcode ``/home/yudao/...``.  That works on the machine
this was developed on and nowhere else, so the locations are resolved here
instead, once, and each one can be overridden from the environment.

    LITEARM_ROOT    project root: calib_*.json, robot_home.json,
                    place_pose.json, mount_plane.json, logs/.
                    Default: walk up from this file to the directory holding
                    calib_extrinsics.json (this file's own directory when that
                    file is absent).  The scripts live at the root, so the
                    default is simply "where the code is".
    LITEARM_SDK     litearm-python source tree (the directory containing the
                    ``litearm`` package).  Also installed with pip on this
                    machine; this is the fallback when it is not.
    LITEGRIP_SRC    litegrip-python source tree (the directory containing the
                    ``litegrip`` package).
    LITEARM_URDF    litearm_description.urdf used by arm_fk.py.
    FLEXIV_AIDK_LIB directory holding the vendor ``flexivaidk*.so`` binding;
                    read by anygrasp_client.py, not here.

The defaults reproduce the rig this pipeline was developed on.  Everything is
resolved lazily, so importing this module never fails because a path is
missing -- the caller decides what to do about it.
"""
from __future__ import annotations

import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _env(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else None


def project_root() -> Path:
    """The directory that holds the data files.

    Two layouts are supported, and the order matters:

    * the live tree -- the directory holding ``calib_extrinsics.json`` itself
      (walking up from this module);
    * the portable bundle -- a directory whose ``config/`` holds it
      (``anygrasp/pipeline`` and ``anygrasp/tools`` find it that way).

    ``LITEARM_ROOT`` overrides both.  When no calibration has been produced
    yet, this module's own directory is the answer.
    """
    env = _env("LITEARM_ROOT")
    if env is not None:
        return env
    for d in (_HERE, *_HERE.parents):
        if (d / "calib_extrinsics.json").is_file():
            return d
        if (d / "config/calib_extrinsics.json").is_file():
            return d / "config"
    return _HERE


ROOT = project_root()


def _first_dir(env_name: str, *defaults: Path) -> Path | None:
    """``$env_name`` if set, else the first existing default, else the first."""
    env = _env(env_name)
    if env is not None:
        return env
    for d in defaults:
        if d.is_dir():
            return d
    return defaults[0] if defaults else None


def litearm_src() -> Path | None:
    """Source tree of ``litearm`` (the arm SDK)."""
    return _first_dir(
        "LITEARM_SDK",
        Path.home() / "phb/sdk/litearm-python/src",
        ROOT / "litearm-python/src",
    )


def litegrip_src() -> Path | None:
    """Source tree of ``litegrip`` (the gripper SDK)."""
    return _first_dir(
        "LITEGRIP_SRC",
        Path.home() / "litegrip-python-latest/src",
        Path.home() / "phb/litegrip/litegrip-python/src",
        ROOT / "litegrip-python/src",
    )


def urdf() -> Path:
    """The robot description ``arm_fk.py`` reads its kinematics from."""
    env = _env("LITEARM_URDF")
    if env is not None:
        return env
    for p in (ROOT / "litearm_description.urdf",
              _HERE / "litearm_description.urdf",
              ROOT.parent / "litearm_description.urdf",
              Path.home() / "phb/ws/src/litearm_description/urdf/"
                           "litearm_description.urdf"):
        if p.is_file():
            return p
    return ROOT / "litearm_description.urdf"


def add_root() -> Path:
    """Put the code directory on ``sys.path`` and return the data root.

    In the live tree the modules live in ``ROOT`` itself.  In the portable
    bundle they live one level over, in ``ROOT.parent/pipeline``, so that is
    added too when it exists.  Idempotent.
    """
    import sys

    for d in (ROOT, ROOT.parent / "pipeline"):
        # The sibling is only taken when it really is the bundle's code dir,
        # not any directory that happens to be called "pipeline" next door.
        if (d / "real_pick_anygrasp_only.py").is_file() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    return ROOT


def add_sdk_paths(*, litearm: bool = False, litegrip: bool = False) -> None:
    """Put the requested SDK source trees on ``sys.path`` (idempotent)."""
    import sys

    for wanted, path in ((litearm, litearm_src()), (litegrip, litegrip_src())):
        if wanted and path is not None and path.is_dir():
            entry = str(path)
            if entry not in sys.path:
                sys.path.insert(0, entry)

"""Record the arm's current pose as the drop point.

Park the arm by hand where the object should be released, run this, and every
later placement will move there and open.  Read-only: it connects, reads the
pose, and writes ``place_pose.json``.  It does not enable the motors or move
anything.

    ~/.venvs/graspnet/bin/python record_place_pose.py
    ~/.venvs/graspnet/bin/python record_place_pose.py --port /dev/ttyACM0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from litearm_paths import ROOT

HOME = ROOT
OUT = HOME / "place_pose.json"
TCP_GRASP_CENTRE = 0.160835


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyACM0")
    args = ap.parse_args()

    import litearm as pa

    arm = pa.Arm(port=args.port).connect()
    try:
        st = arm.get_state(refresh=True).value
        print(f"enabled={st.enabled} faulted={st.faulted} "
              f"fault={st.fault_detail!r}")
        arm.set_tcp_offset(xyz=(0.0, 0.0, 0.0))
        flange = np.asarray(arm.get_tcp().value[:6], dtype=float)
        arm.set_tcp_offset(xyz=(0.0, 0.0, TCP_GRASP_CENTRE))
        tool = np.asarray(arm.get_tool_tcp().value[:6], dtype=float)
        q = [float(v) for v in np.asarray(st.q).reshape(-1)]
    finally:
        arm.close()

    print(f"flange : {np.round(flange, 6).tolist()}")
    print(f"tool   : {np.round(tool, 6).tolist()}")
    if tool[2] < 0.290 - TCP_GRASP_CENTRE:
        print(f"WARNING: tool z {tool[2]:.4f} is below the flange floor "
              f"(tool z must be >= {0.290 - TCP_GRASP_CENTRE:.4f}); "
              "placements will be raised to it")

    OUT.write_text(json.dumps({
        "note": "Drop point: the arm's tool pose (grasp-face centre) when it "
                "was parked by hand. Every placement moves here and opens. "
                "Re-record with: python record_place_pose.py",
        "tool_pose": [float(v) for v in tool],
        "flange_pose": [float(v) for v in flange],
        "tcp_offset_m": TCP_GRASP_CENTRE,
        "q_rad": q,
    }, indent=2))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()

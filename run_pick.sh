#!/usr/bin/env bash
# Run the pick pipeline from the PORTABLE BUNDLE.
#
#   ./run_pick.sh real_pick_anygrasp_only.py --execute --loop
#   PYTHON=/opt/venv/bin/python ./run_pick.sh real_pick_anygrasp_only.py
#
# This folder can be copied anywhere (a USB stick, /opt, another machine) and
# run from there: pipeline/ holds the code, config/ holds the calibration and
# pose files, tools/ holds the probes.  litearm_paths.py finds config/ on its
# own, so no environment variable is required.
#
# The forwarding is deliberate: pipeline/run_pick.sh is the same file as the
# live tree's, so all of its behaviour (tee to logs/, $PYTHON, pipefail) is
# kept in one place.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$HERE/pipeline/run_pick.sh" "$@"

#!/usr/bin/env bash
# Run the pick pipeline and keep EVERY line of its output on disk.
#
#   ./run_pick.sh real_pick_anygrasp_only.py --execute --loop
#   PYTHON=/opt/venv/bin/python ./run_pick.sh real_pick_anygrasp_only.py
#
# The pipeline only prints to the terminal; nothing it says survives a crash or
# a closed window.  That has already cost us two unexplained failures (a crash
# at 11:44 and one at 15:39), so every run now writes to logs/pick_<time>.log.
#
# -u on python: without it stdout is BLOCK-buffered when it is a pipe, so a
# killed run would leave the last few hundred lines only in memory.
# set -o pipefail: the exit status must be python's, not tee's.
#
# Portability: the working directory is the one this script sits in, so the
# tree can be checked out anywhere.  $PYTHON overrides the interpreter; the
# default is ~/.venvs/graspnet (this rig), then python3.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE" || exit 1

if [ -z "${PYTHON:-}" ]; then
    if [ -x "$HOME/.venvs/graspnet/bin/python" ]; then
        PYTHON="$HOME/.venvs/graspnet/bin/python"
    else
        PYTHON="python3"
    fi
fi

mkdir -p logs
LOG="logs/pick_$(date +%Y%m%d_%H%M%S).log"
echo "run_pick: every line goes to $LOG"
echo "run_pick: command: $PYTHON -u $*"

"$PYTHON" -u "$@" 2>&1 | tee "$LOG"
status=${PIPESTATUS[0]}

echo
echo "run_pick: finished (exit $status)"
echo "run_pick: log saved to $(pwd)/$LOG  ($(wc -l < "$LOG") lines)"
exit "$status"

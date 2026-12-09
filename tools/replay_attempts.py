"""Turn the pick_*.log run logs into one structured record per cycle.

Read this if you are building a candidate scorer, or if you want to know why
cycles fail without re-reading 70 000 lines of log text.

    # everything in logs/, summary to stdout, records to logs/attempts.jsonl
    ~/.venvs/graspnet/bin/python replay_attempts.py

    # only print the summary
    --summary-only

    # pick specific files
    replay_attempts.py logs/pick_20261124_*.log --out /tmp/attempts.jsonl

It reads text only -- no camera, no arm, no network, no SDK. It never writes
anything except the --out file.

What one record is: a `[cycle N]` block, i.e. one capture and, if a candidate
survived the filter, the one grasp attempt made from it. The log generations
from 20261118 to 20261124 differ (older ones use `ROI x=`, newer ones use
`window (px,py)`), so every field is optional and a missing field is `null`
rather than a parse failure.

Field notes:

* ``verdict`` -- the most informative outcome in the block, one of `placed` /
  `empty_grasp` / `lost_in_transit` / `slipping` / `aborted` / `paused` /
  `no_candidate` / `no_object` / `empty_block` / `unknown`. The two-box
  wrapper can log several attempts inside one `[cycle N]`, so this is a
  summary, not an attempt count: ``events`` lists every outcome line in
  order, and that is what to count attempts with.
* ``unknown`` is not a bug: the cycle ended without any known marker line.
  It was 59 % of cycles on the first pass and is 0.4 % now; when it grows,
  a new wording was introduced and belongs in VERDICT_RULES.
* ``empty_block`` -- the `[cycle N]` banner with nothing under it: the run
  died between the banner and the first output line.
* ``close.travel_mm`` -- how far the jaws moved between the open and the
  closed reading. This is the number `EMPTY GRASP` used to be judged on.
* ``close.force_n`` -- the force the gripper itself measures at the end of the
  close, which is what ``MIN_GRIP_FORCE_N`` compares against.
* ``selected`` -- the candidate that actually drove the motion, with the
  features the selector had in hand at the time.

Recorded once per file, on every record: `log`, `run_start`, `dry_run`.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from litearm_paths import ROOT  # noqa: E402


def default_logs_dir():
    """Where ``run_pick.sh`` writes its logs, in either layout.

    Live tree: ``<root>/logs``.  Portable bundle: the run script sits in
    ``pipeline/``, so its logs land in ``pipeline/logs`` -- tried after the
    root.  The first existing directory wins.
    """
    for d in (ROOT / "logs", ROOT.parent / "logs", ROOT.parent / "pipeline" / "logs"):
        if d.is_dir():
            return d
    return ROOT / "logs"

CYCLE_RE = re.compile(r"^\[cycle (\d+)\]")
WINDOW_RE = re.compile(
    r"^\s+window \((\d+),(\d+)\) (\d+)px: (\d+) candidates, (\d+) on the object")
ROI_RE = re.compile(r"^\s+ROI x=(\d+): (\d+) candidates")
TOTAL_RE = re.compile(r"^\s+candidates total: (\d+)")
PASSED_RE = re.compile(r"^\s+passed geometry: (\d+)")
REJ_RE = re.compile(r"^\s+\(\s*(\d+) rejected\) (.*)")
CAND_RE = re.compile(
    r"^\s+cand #\s*(\d+)\s+w=\s*([\d.]+) mm\s+xy=\(([-+\d.]+),([-+\d.]+)\)"
    r"\s+height above table\s+([-+\d.]+) mm\s+\[(.*)\]")
CHOSEN_RE = re.compile(
    r"^\s+candidate #(\d+)\s+width (\d+) mm\s+joint margin ([\d.-]+) rad")
TARGET_RE = re.compile(
    r"^\s+grasp target \(([-+\d.]+),([-+\d.]+)\) on the .*?descent (\d+) mm")
TRACE_RE = re.compile(r"^\s+closing trace.*?:\s*(.*)$")
WENT_RE = re.compile(
    r"^\s+jaws went ([\d.-]+) -> ([\d.-]+) mm \(([+-]?[\d.]+) mm of travel\)")
TIMING_RE = re.compile(
    r"^\s+timing: look ([\d.]+) s\s+detect ([\d.]+) s\s+select ([\d.]+) s")
PAPER_PX_RE = re.compile(r"^\s+paper region: (\d+) px")
DEPTH_RE = re.compile(r"^\s+depth valid (\d+)%")
OBJECTS_RE = re.compile(r"^\s+objects found: (\d+)")
OPEN_RE = re.compile(
    r"^\s+open\(\): ([\d.-]+) -> ([\d.-]+) mm .*ok=(\w+)")
ARRIVE_RE = re.compile(r"^\s+arrived: tool \[([^\]]+)\]")

#: Marker lines that end a cycle, in the order they are looked for.  The first
#: match wins, so "EMPTY GRASP" must come before the "retrying" line that
#: follows it, and the fatal-error rules last (a traceback can follow a
#: verdict line that already explained the cycle).
VERDICT_RULES = (
    ("placed", re.compile(r"^\s+placed -- at (home|the drop)")),
    ("placed", re.compile(r"^\s+released, jaws at [\d.]+ mm")),
    ("placed", re.compile(r"^\s+released above the pick, jaws at [\d.]+ mm")),
    ("empty_grasp", re.compile(r"^\s+EMPTY GRASP: (.*)")),
    ("lost_in_transit", re.compile(r"^\s+LOST IN TRANSIT: (.*)")),
    ("slipping", re.compile(r"^\s+SLIPPING(.*)")),
    ("no_object", re.compile(r"^\s+nothing to pick")),
    ("no_object", re.compile(r"^\s+next-pick detection done in [\d.]+ s \(0 objects")),
    ("aborted", re.compile(r"^\s+leaving the gripper closed on the object")),
    ("aborted", re.compile(r"^\s+NO IK SOLUTION for the drop pose")),
    ("paused", re.compile(r"^\s+holding above the object -- script ends here")),
    ("paused", re.compile(r"^\s+check the candidate above, then press Enter")),
    ("no_candidate", re.compile(r"^\s+no candidate survived")),
    ("no_candidate", re.compile(r"^\s+AnyGrasp proposed nothing usable")),
    ("task_done", re.compile(r"^\s+the (right|left) box is empty")),
    ("paused", re.compile(r"^\s+stopped at the grasp point")),
    ("aborted", re.compile(r"^\s+RuntimeError: (.*)")),
    ("aborted", re.compile(r"litearm\.errors\.\w+: (.*)")),
    ("aborted", re.compile(r"^\s+Error: (.*)")),
    ("aborted", re.compile(r"^Traceback \(most recent call last\)")),
)

#: How much a verdict says about the attempt.  A cycle that picked something
#: and then failed keeps `placed`; a line that merely says "this box was empty"
#: loses to any real outcome later in the same block.
VERDICT_PRIORITY = {
    "placed": 5,
    "empty_grasp": 4,
    "lost_in_transit": 4,
    "slipping": 4,
    "aborted": 3,
    "paused": 3,
    "no_candidate": 2,
    "task_done": 2,
    "no_object": 1,
}

GRASP_STATE_FIELDS = (
    "position_mm", "force_n", "torque_nm", "velocity_rad_s",
    "temperature_mos", "temperature_coil", "error_code",
)


def _parse_grasp_result(line):
    """Pull the fields we care about out of the one-line GraspResult dump."""
    out = {}
    for key in ("ok", "reached", "stalled", "travel_guard", "released"):
        m = re.search(rf"{key}=(\w+)", line)
        out[key] = (m.group(1) == "True") if m else None
    state = {}
    for key in GRASP_STATE_FIELDS:
        m = re.search(rf"\b{key}=([-+\d.eE]+)", line)
        if m:
            try:
                state[key] = float(m.group(1))
            except ValueError:
                state[key] = None
    m = re.search(r"\btarget_rad=([-+\d.eE]+)", line)
    out["target_rad"] = float(m.group(1)) if m else None
    m = re.search(r", force_n=([-+\d.eE]+), cycles=(\d+)", line)
    out["commanded_force_n"] = float(m.group(1)) if m else None
    out["cycles"] = int(m.group(2)) if m else None
    out["state"] = state
    return out


def _new_cycle(index, line_no):
    return {
        "cycle": index,
        "line": line_no,
        "paper_px": None,
        "depth_valid_pct": None,
        "objects_found": None,
        "windows": [],
        "candidates_total": None,
        "passed_geometry": None,
        "rejected": {},
        "candidate_rows": [],
        "selected": None,
        "grasp_target": None,
        "timing_s": None,
        "arrived_tool": None,
        "close": None,
        "grasp_result": None,
        "open_after": None,
        "verdict": None,
        "verdict_detail": None,
        "verdict_line": None,
        "events": [],
        "notes": [],
    }


def parse_log(path):
    """Return (records, meta). One record per `[cycle N]` block."""
    text = path.read_text(errors="replace")
    lines = text.splitlines()
    meta = {
        "log": path.name,
        "run_start": _run_start(path.name),
        "dry_run": "dry run -- nothing moved" in text,
        "has_cycles": any(CYCLE_RE.match(l) for l in lines),
    }

    cycles = []
    cur = None
    for i, line in enumerate(lines, start=1):
        m = CYCLE_RE.match(line)
        if m:
            if cur is not None:
                cycles.append(cur)
            cur = _new_cycle(int(m.group(1)), i)
            continue
        if cur is None:
            continue
        _scan_line(cur, line)

    if cur is not None:
        cycles.append(cur)

    for rec in cycles:
        _finish(rec)
        rec.update({"log": path.name, "run_start": meta["run_start"],
                    "dry_run": meta["dry_run"]})
    return cycles, meta


def _run_start(name):
    m = re.match(r"pick_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", name)
    if not m:
        return None
    y, mo, d, h, mi, s = m.groups()
    return f"{y}-{mo}-{d}T{h}:{mi}:{s}"


def _scan_line(rec, line):
    if m := PAPER_PX_RE.match(line):
        rec["paper_px"] = int(m.group(1))
    elif m := DEPTH_RE.match(line):
        rec["depth_valid_pct"] = int(m.group(1))
    elif m := OBJECTS_RE.match(line):
        rec["objects_found"] = int(m.group(1))
    elif m := WINDOW_RE.match(line):
        rec["windows"].append({
            "px": [int(m.group(1)), int(m.group(2))],
            "size": int(m.group(3)),
            "candidates": int(m.group(4)),
            "on_object": int(m.group(5)),
        })
    elif m := ROI_RE.match(line):
        rec["windows"].append({
            "px": [int(m.group(1)), None], "size": None,
            "candidates": int(m.group(2)), "on_object": None,
        })
    elif m := TOTAL_RE.match(line):
        rec["candidates_total"] = int(m.group(1))
    elif m := PASSED_RE.match(line):
        rec["passed_geometry"] = int(m.group(1))
    elif m := REJ_RE.match(line):
        rec["rejected"][m.group(2).strip()] = int(m.group(1))
    elif m := CAND_RE.match(line):
        rec["candidate_rows"].append({
            "rank": int(m.group(1)),
            "width_mm": float(m.group(2)),
            "xy": [float(m.group(3)), float(m.group(4))],
            "height_above_table_mm": float(m.group(5)),
            "plan": m.group(6),
        })
    elif m := CHOSEN_RE.match(line):
        rec["selected"] = {
            "rank": int(m.group(1)),
            "width_mm": float(m.group(2)),
            "joint_margin_rad": float(m.group(3)),
        }
    elif m := TARGET_RE.match(line):
        rec["grasp_target"] = {
            "xy": [float(m.group(1)), float(m.group(2))],
            "descent_mm": int(m.group(3)),
        }
    elif m := TIMING_RE.match(line):
        rec["timing_s"] = {"look": float(m.group(1)),
                           "detect": float(m.group(2)),
                           "select": float(m.group(3))}
    elif m := ARRIVE_RE.match(line):
        try:
            rec["arrived_tool"] = [float(v) for v in m.group(1).split()]
        except ValueError:
            pass
    elif m := TRACE_RE.match(line):
        vals = []
        for tok in m.group(1).replace("mm", " ").split():
            try:
                vals.append(float(tok))
            except ValueError:
                pass
        if vals:
            rec["close"] = rec["close"] or {}
            rec["close"].update({
                "trace_mm": vals,
                "trace_start_mm": vals[0],
                "trace_min_mm": min(vals),
            })
    elif m := WENT_RE.match(line):
        rec["close"] = rec["close"] or {}
        rec["close"].update({
            "start_mm": float(m.group(1)),
            "end_mm": float(m.group(2)),
            "travel_mm": float(m.group(3)),
        })
    elif line.lstrip().startswith("grasp result:"):
        gr = _parse_grasp_result(line)
        rec["grasp_result"] = gr
        st = gr.get("state") or {}
        if st:
            rec["close"] = rec["close"] or {}
            rec["close"]["force_n"] = st.get("force_n")
            rec["close"]["torque_nm"] = st.get("torque_nm")
            rec["close"]["position_mm"] = st.get("position_mm")
    elif m := OPEN_RE.match(line):
        if rec["close"] is not None:
            rec["open_after"] = {"from_mm": float(m.group(1)),
                                 "to_mm": float(m.group(2)),
                                 "ok": m.group(3) == "True"}
    elif "frame taken at the drop cell" in line:
        rec["notes"].append("frame taken at the drop cell or pose last cycle")

    # A cycle usually holds one attempt, but the two-box wrapper can log two
    # picks in one block -- so a real outcome beats an intermediate "nothing
    # in this box" line even when the latter came first.  Within one priority
    # the first line wins.
    for name, rx in VERDICT_RULES:
        if mm := rx.match(line):
            rec["events"].append({
                "verdict": name,
                "detail": mm.group(1).strip() if mm.groups() else None,
                "line": line.strip(),
            })
            if VERDICT_PRIORITY[name] > VERDICT_PRIORITY.get(rec["verdict"], -1):
                rec["verdict"] = name
                rec["verdict_detail"] = (mm.group(1).strip()
                                         if mm.groups() else None)
                rec["verdict_line"] = line.strip()
            return


def _finish(rec):
    if rec["candidates_total"] is None and rec["windows"]:
        rec["candidates_total"] = sum(w["candidates"] for w in rec["windows"])
    if rec["close"]:
        close = rec["close"]
        trace = close.get("trace_mm") or []
        close["trace_n"] = len(trace)
    if rec["verdict"] is None:
        # A header with nothing under it: the run died between the capture
        # banner and the first line of output.  Kept as its own verdict so it
        # does not dilute the real "we do not know what happened" bucket.
        if not rec["windows"] and rec["candidates_total"] is None \
                and rec["close"] is None and not rec["notes"]:
            rec["verdict"] = "empty_block"
        else:
            rec["verdict"] = "unknown"
        rec["verdict_line"] = None


def load(paths):
    records, skipped = [], []
    for p in paths:
        cycles, meta = parse_log(p)
        if not meta["has_cycles"]:
            skipped.append({"log": meta["log"],
                            "reason": "no [cycle N] lines (startup failure?)"})
            continue
        records.extend(cycles)
    return records, skipped


def summarise(records, skipped):
    live = [r for r in records if not r["dry_run"]]
    by_verdict = Counter(r["verdict"] for r in live)
    by_date = defaultdict(Counter)
    for r in live:
        by_date[(r["run_start"] or "?")[:10]][r["verdict"]] += 1

    print(f"files parsed : {len({r['log'] for r in records})}")
    print(f"cycles       : {len(records)}  ({len(live)} real, "
          f"{len(records) - len(live)} dry run)")
    if skipped:
        print(f"skipped files: {len(skipped)}  "
              f"({', '.join(s['log'] for s in skipped[:3])}"
              f"{', ...' if len(skipped) > 3 else ''})")

    print("\nverdicts (real runs)")
    total = sum(by_verdict.values()) or 1
    for name, n in by_verdict.most_common():
        print(f"  {name:16s} {n:5d}  {100 * n / total:5.1f}%")

    print("\nby date")
    dates = sorted(by_date)
    names = [n for n, _ in by_verdict.most_common()]
    print("  date        " + "".join(f"{n[:12]:>14s}" for n in names))
    for d in dates:
        row = "".join(f"{by_date[d].get(n, 0):>14d}" for n in names)
        print(f"  {d:11s} {row}")

    events = Counter(e["verdict"] for r in live for e in r["events"])
    multi = sum(1 for r in live if len(r["events"]) > 1)
    if multi:
        print(f"\nevents (a cycle can hold more than one attempt; "
              f"{multi} cycles do)")
        for name, n in events.most_common():
            print(f"  {name:16s} {n:5d}")

    cand = [r["candidates_total"] for r in live
            if r["candidates_total"] is not None]
    if cand:
        zero = sum(1 for c in cand if c == 0)
        print(f"\ncandidates per cycle: n={len(cand)}  "
              f"zero={zero} ({100 * zero / len(cand):.0f}%)  "
              f"median={statistics.median(cand):g}  max={max(cand)}")

    forces = [r["close"]["force_n"] for r in live
              if r.get("close") and r["close"].get("force_n") is not None]
    empty_f = [r["close"]["force_n"] for r in live
               if r["verdict"] == "empty_grasp" and r.get("close")
               and r["close"].get("force_n") is not None]
    held_f = [r["close"]["force_n"] for r in live
              if r["verdict"] in ("placed", "lost_in_transit")
              and r.get("close") and r["close"].get("force_n") is not None]
    if forces:
        print(f"\nclose force (N): n={len(forces)}  "
              f"min={min(forces):.2f}  median={statistics.median(forces):.2f}  "
              f"max={max(forces):.2f}")
    for label, vals in (("empty_grasp", empty_f), ("held", held_f)):
        if vals:
            print(f"  {label:12s} n={len(vals):4d}  min={min(vals):5.2f}  "
                  f"median={statistics.median(vals):5.2f}  max={max(vals):5.2f}")

    unknown = [r for r in live if r["verdict"] == "unknown"]
    if unknown:
        print(f"\nunknown verdicts: {len(unknown)}")
        for line, n in Counter(r["verdict_line"] or "<cycle ended>"
                               for r in unknown).most_common(8):
            print(f"  {n:4d}  {line[:90]}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Parse pick_*.log into one JSON record per cycle.")
    ap.add_argument("logs", nargs="*", type=Path,
                    help="log files (default: logs/pick_*.log)")
    ap.add_argument("--out", type=Path, default=default_logs_dir() / "attempts.jsonl",
                    help="where to write the records "
                         "(default <logs>/attempts.jsonl)")
    ap.add_argument("--summary-only", action="store_true",
                    help="print the summary and do not write --out")
    ap.add_argument("--include-dry-run", action="store_true",
                    help="also write cycles from dry runs (excluded by default)")
    args = ap.parse_args(argv)

    logs_dir = default_logs_dir()
    paths = args.logs or sorted(logs_dir.glob("pick_*.log"))
    if not paths:
        print(f"no logs found in {logs_dir}", file=sys.stderr)
        return 1
    missing = [p for p in paths if not p.exists()]
    if missing:
        print(f"missing: {', '.join(str(p) for p in missing)}", file=sys.stderr)
        return 1

    records, skipped = load(paths)
    summarise(records, skipped)

    if not args.summary_only:
        out = [r for r in records if args.include_dry_run or not r["dry_run"]]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\nwrote {len(out)} records to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

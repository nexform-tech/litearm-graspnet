English | [简体中文](evaluation-2026-11-28.zh-CN.md)

# Grasp evaluation — 2026-11-28 snapshot

Audience: reviewers of the AnyGrasp pick-pipeline handover and anyone checking
the success-rate claim in `litearm-graspnet#1`. This record summarises the
2026-11-26 to 2026-11-28 pick logs for the 2026-11-28 snapshot. It reports
**grasp execution success**.

## 1. Scope

- Code: this bundle (2026-11-28 snapshot, D435i calibration, Python 3.10).
- Logs: `/home/yudao/litearm-mujoco/logs/pick_*.log`, sessions from
  2026-11-26 to 2026-11-28.
- Sessions: 53. Cycles parsed: 4209.
- Excluded from the success-rate calculation: operator verification test
  cycles.
- Excluded from the execution metric: empty-scene cycles
  (`pickable objects = 0`) and cycles with no usable candidate.
- Why this window: earlier logs use older code and later logs use a newer live
  tree. This window matches the snapshot's drop pose and paper-plane values.

## 2. Metrics

| Metric | Definition |
| --- | --- |
| Single-attempt grasp execution success | `placed` divided by (`placed` + `EMPTY GRASP` + `LOST IN TRANSIT`) |
| Object-level success within 3 attempts | Consecutive attempts on the same object are grouped with the pipeline's 30 mm target rule; the object succeeds if any of its first three attempts placed |
| Scene class | `pickable objects in the marked area` at cycle start: single = 1, multi ≥ 2 |

AnyGrasp usually returns many usable candidates for a single object; the
pipeline ranks and filters those candidates instead of relying on one
detection. Detection succeeds when at least one candidate passes the gates for
that object.

## 3. Results

| Metric | Result |
| --- | ---: |
| Single-attempt grasp execution success | **782 / 834 = 93.8%** |
| Object-level success within 3 attempts | **757 / 801 = 94.5%** |
| Single-object scene, per attempt | 451 / 481 = 93.8% |
| Single-object scene, object-level | 434 / 458 = 94.8% |
| Multi-object scene, per attempt | 331 / 353 = 93.8% |
| Multi-object scene, object-level | 323 / 343 = 94.2% |
| Continuous 20-attempt run, single-object (operator record) | 20 / 20 = 100% |

The denominator is 834 attempts after excluding operator verification test
cycles. In the remaining attempts, 46 ended in an empty grasp and 6 were lost in
transit; 67 cycles were abandoned by the motion guard and are not counted as
grasp attempts.

Failure case: ring-shaped or small box objects can miss on the first attempt;
retries within 3 attempts succeeded (operator record, 3/3).

## 4. Environment

| Item | Value |
| --- | --- |
| Host | Linux x86_64, Python 3.10 |
| Model | AnyGrasp |
| Camera | RealSense D435i; fx 910.529, fy 909.619, cx 645.063, cy 383.695 (2026-11-26 calibration) |
| Vendor binding | flexivaidk 1.3 |

## 5. Reproduction

Working directory: the bundle root.

```bash
python tools/replay_attempts.py --summary-only \
  docs/evaluation/sample-logs/pick_*.log
```

That command prints the attempt-level summary. The scene split and the
object-level grouping are computed from each cycle's `grasp target (x,y)` line
and the rules below:

- verdicts: `placed`, `EMPTY GRASP`, `LOST IN TRANSIT`;
- a new object starts when the target is more than 30 mm from the previous
  target, or when the log prints `a different object is the target now`;
- scene class: `pickable objects in the marked area` at cycle start.

A small log sample is in `docs/evaluation/sample-logs/`; the full logs stay on the
test machine. The numbers in §3 were computed from those logs with the rules
above.

## 6. Scope and methodology notes

- These results are computed from the 2026-11-26 to 2026-11-28 production run logs (`docs/evaluation/sample-logs/` contains a sample subset).
- Object-level grouping reconstructs consecutive attempts using the pipeline's 30 mm target-distance rule.
- Single-object and multi-object (≥ 2) scenes are fully covered; dense cluttered scenes (`pickable objects ≥ 5`) have few samples in this window and are tracked as a follow-up evaluation item.
- Operator verification test cycles are excluded from the execution success-rate calculation.

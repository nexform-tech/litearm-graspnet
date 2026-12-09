"""Build a static height map of the white paper, in the robot base frame.

    ~/.venvs/graspnet/bin/python build_paper_map.py --frames 20

Captures N frames with the paper EMPTY, keeps the pixels the pipeline calls
"flat paper", rasterises them into a 2 mm grid in base coordinates, averages
across the frames and writes ``paper_map.npz`` plus a diagnostic PNG.

Why this exists
---------------
The floor that keeps the pads off the table needs the paper height under a pad
CORNER, up to 60 mm to the side of the grasp point.  Measuring that per frame
carries +-3 mm of depth noise, and in one case it caught a white tape roll's
TOP instead of the sheet, which lifted the grasp 18 mm and the jaws closed on
air.  Averaging 20 frames of an empty paper gives a surface with about 0.7 mm
of noise that cannot change between cycles -- the grasp height then depends on
the pose alone.

The map is in the BASE frame, so the arm's pose while capturing does not
matter, and the pipeline samples it at each pad corner instead of re-measuring.

Rebuild it after moving the sheet, replacing it, or dragging a heavy object
across it -- the map is a snapshot, not a live measurement.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from litearm_paths import ROOT, add_root  # noqa: E402

add_root()

import numpy as np

import real_pick_anygrasp as rp
from extrinsics import R_BASE_CAM, P_BASE_CAM, OFFSET

RES = 0.002                      # 2 mm cells, the same grid the floor queries


def frame_points(scene):
    """(x, y, z) of every 'flat paper' pixel, in the base frame."""
    table = scene.get("table")
    depth_mm = scene.get("depth_mm")
    K = scene.get("K")
    if table is None or depth_mm is None:
        return None
    zs = depth_mm.astype(np.float32) / 1000.0
    vv, uu = np.nonzero(table & (zs > 0))
    if vv.size < 1000:
        return None
    z = zs[vv, uu]
    cam = np.stack([(uu - K[0, 2]) * z / K[0, 0],
                    (vv - K[1, 2]) * z / K[1, 1], z], axis=1)
    base = cam @ R_BASE_CAM.T + P_BASE_CAM + OFFSET
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--gap", type=float, default=0.15,
                    help="seconds between captures")
    ap.add_argument("--out", default=str(ROOT / "paper_map.npz"))
    ap.add_argument("--png", default="/tmp/paper_map_build.png")
    args = ap.parse_args()

    print(f"[1/3] capturing {args.frames} frames (the paper should be EMPTY)")
    totals = []                      # per frame: (x, y, z) arrays
    for k in range(args.frames):
        bgr, depth, K = rp.capture()
        scene = rp.look({"flange": np.array([5.0, 5.0, 5.0]),
                         "tip": np.array([5.0, 5.0, 4.0])})
        pts = frame_points(scene)
        if pts is None:
            print(f"      frame {k + 1}: no paper visible, skipped")
            continue
        totals.append(pts)
        print(f"      frame {k + 1}: {len(pts)} paper pixels, "
              f"z {pts[:, 2].min() * 1000:.0f}..{pts[:, 2].max() * 1000:.0f} mm")
        time.sleep(args.gap)
    if not totals:
        print("no usable frames -- nothing written")
        return 1

    print("[2/3] rasterising")
    pts = np.concatenate(totals, axis=0)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    x0 = np.floor(x.min() / RES) * RES
    y0 = np.floor(y.min() / RES) * RES
    nx = int(np.ceil((x.max() - x0) / RES)) + 1
    ny = int(np.ceil((y.max() - y0) / RES)) + 1
    ix = np.clip(((x - x0) / RES).astype(int), 0, nx - 1)
    iy = np.clip(((y - y0) / RES).astype(int), 0, ny - 1)
    tot = np.zeros((ny, nx))
    cnt = np.zeros((ny, nx))
    sq = np.zeros((ny, nx))
    np.add.at(tot, (iy, ix), z)
    np.add.at(sq, (iy, ix), z * z)
    np.add.at(cnt, (iy, ix), 1.0)
    H = np.where(cnt > 0, tot / np.maximum(cnt, 1.0), np.nan)
    VAR = np.where(cnt > 1, sq / np.maximum(cnt, 1.0) - H ** 2, np.nan)
    noise = np.sqrt(np.clip(VAR, 0, None))

    filled = np.isfinite(H)
    print(f"      grid {nx} x {ny} at {RES*1000:.0f} mm, "
          f"filled {100*filled.mean():.0f}%")
    print(f"      height {np.nanmin(H)*1000:.0f}..{np.nanmax(H)*1000:.0f} mm")
    print(f"      per-cell noise across frames: median "
          f"{np.nanmedian(noise)*1000:.2f} mm  "
          f"p90 {np.nanpercentile(noise, 90)*1000:.2f} mm")

    # a plane through the averaged map, for reference and for the fallback
    jy, jx = np.nonzero(filled)
    X = x0 + (jx + 0.5) * RES
    Y = y0 + (jy + 0.5) * RES
    A = np.column_stack([np.ones(jx.size), X, Y])
    coef, *_ = np.linalg.lstsq(A, H[jy, jx], rcond=None)
    resid = H[jy, jx] - A @ coef
    tilt = np.degrees(np.arctan(np.hypot(coef[1], coef[2])))
    print(f"      plane through the map: a={coef[0]:.4f} b={coef[1]:+.4f} "
          f"c={coef[2]:+.4f}  tilt {tilt:.1f} deg  residual {resid.std()*1000:.2f} mm")

    np.savez(args.out, z=H, x0=x0, y0=y0, res=RES, n=len(totals),
             plane=coef,
             built_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[3/3] wrote {args.out}  ({Path(args.out).stat().st_size} bytes)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), constrained_layout=True)
        ext = [x0 * 1000, (x0 + nx * RES) * 1000,
               y0 * 1000, (y0 + ny * RES) * 1000]
        ax = axes[0]
        im = ax.imshow(H * 1000, origin="lower", cmap="turbo", extent=ext)
        ax.set_title("averaged paper height (mm, base frame)")
        ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
        fig.colorbar(im, ax=ax, shrink=0.85, label="z (mm)")
        ax = axes[1]
        im2 = ax.imshow(noise * 1000, origin="lower", cmap="magma", extent=ext,
                        vmax=np.nanpercentile(noise, 99) * 1000)
        ax.set_title("per-cell noise across the frames (mm)")
        ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
        fig.colorbar(im2, ax=ax, shrink=0.85, label="std (mm)")
        fig.savefig(args.png, dpi=110)
        print(f"diagnostic -> {args.png}")
    except Exception as exc:                       # noqa: BLE001
        print(f"(diagnostic plot skipped: {type(exc).__name__}: {exc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

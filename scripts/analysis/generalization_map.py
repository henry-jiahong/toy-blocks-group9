"""Where on the table a policy still collects a block that starts outside its recorded range.

Input: rollouts of the diag_eval/toy_blocks_*_wide_* variants, in which one block starts anywhere within
a few centimetres of its recorded range and the other blocks keep theirs.

    --dataset   the dataset the policy was trained on; the recorded range of a block is the bounding box
                of its start positions in the demonstrations
    --run       <block>=<diag dir>: the rollout in which <block> was widened (rollout.py --diag_dir)
    --reference <diag dir> of a rollout without widening (the public evaluation), as the rate inside

Per block it reports, for the episodes in which the block was reached (every block the demonstrations
move before it ended in the box):
- the share in which it ended in the box, by distance from its start to the recorded range (0 = inside),
  with Wilson 95% intervals;
- a logistic fit of that share against the distance, and the distance at which it is 50%
  (percentile interval from --bootstrap resamples);
- the same share by direction, for starts more than --far_cm outside;
- what happened when it was not collected: the block was left where it was, or moved without ending in
  the box; and whether the arm had stopped.

Usage:
    uv run --with matplotlib python scripts/analysis/generalization_map.py \
        --dataset ~/physai-local/datasets/physai/toy-henry-evalrange \
        --run green_block=outputs/rollout_diag/<run>__eval_wide_green ... \
        --reference results/<record>/rollouts/eval --json out.json --figure out.png [--panels <folder>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rollout_report import ORDER, rate, wilson

BINS_CM = ((0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 9.0), (9.0, 99.0))
NAME = {"green_block": "bridge", "blue_block": "cylinder", "red_block": "triangle"}
COLOR = {"green_block": "#008a17", "blue_block": "#257de0", "red_block": "#ec4647"}
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"


def recorded_ranges(dataset: Path) -> dict[str, dict]:
    """Per block: the demonstration start positions and their bounding box (x0, y0, x1, y1)."""
    columns = ["frame_index"] + [f"object_position.{b}" for b in ORDER]
    files = sorted((dataset.expanduser() / "data").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=columns, filters=[("frame_index", "==", 0)]) for f in files])
    out = {}
    for block in ORDER:
        starts = np.stack(df[f"object_position.{block}"].to_numpy())[:, :2].astype(float)
        out[block] = {"starts": starts, "box": (*starts.min(axis=0), *starts.max(axis=0))}
    return out


def load(diag: Path, block: str, box: tuple[float, float, float, float]) -> dict[str, np.ndarray]:
    episodes = [json.loads(line) for line in Path(diag, "episodes.jsonl").read_text().splitlines() if line.strip()]
    earlier = ORDER[: ORDER.index(block)]
    xy = np.array([e["objects"][block]["start"][:2] for e in episodes])
    gap = np.maximum(np.maximum(box[:2] - xy, xy - box[2:]), 0.0)  # per axis, how far outside the box
    side = np.where(xy < box[:2], -1, np.where(xy > box[2:], 1, 0))
    return {
        "xy": xy,
        "outside_cm": np.hypot(gap[:, 0], gap[:, 1]) * 100,
        "gap_cm": gap * side * 100,
        "reached": np.array([all(e["objects"][b]["in_box"] for b in earlier) for e in episodes]),
        "placed": np.array([e["objects"][block]["in_box"] for e in episodes]),
        "moved_m": np.array([e["objects"][block]["moved_xy"] for e in episodes]),
        "arm_range": np.array([e["arm_joint_range_last_window"] for e in episodes]),
    }


def logistic_fit(d: np.ndarray, y: np.ndarray, ridge: float = 1e-3) -> tuple[float, float]:
    """Intercept a and slope b of P(y) = 1 / (1 + exp(-(a + b d))), by Newton steps with a small ridge."""
    X = np.stack([np.ones_like(d), d], axis=1)
    w = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(2), X.T @ (y - p) - ridge * w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return float(w[0]), float(w[1])


def half_distance(d: np.ndarray, y: np.ndarray, resamples: int, rng: np.random.Generator) -> dict:
    a, b = logistic_fit(d, y.astype(float))
    out = {"intercept": a, "slope_per_cm": b, "d50_cm": -a / b if b < 0 else None, "d50_ci95": None}
    if b < 0 and resamples:
        values = []
        for _ in range(resamples):
            pick = rng.integers(0, len(d), len(d))
            ai, bi = logistic_fit(d[pick], y[pick].astype(float))
            if bi < 0:
                values.append(-ai / bi)
        out["d50_ci95"] = [float(v) for v in np.percentile(values, [2.5, 97.5])] if values else None
        out["resamples_with_a_falling_fit"] = len(values)
    return out


def analyse(run: dict, far_cm: float, moved_m: float, still_rad: float, resamples: int, rng) -> dict:
    reached, placed, d = run["reached"], run["placed"], run["outside_cm"]
    out = {"episodes": len(d), "reached": int(reached.sum()), "by_distance": {}, "by_direction": {}}
    inside = reached & (d == 0)
    out["by_distance"]["inside"] = [int(placed[inside].sum()), int(inside.sum())]
    for low, high in BINS_CM:
        mask = reached & (d > low) & (d <= high)
        label = f"{low:g}-{high:g} cm" if high < 99 else f">{low:g} cm"
        out["by_distance"][label] = [int(placed[mask].sum()), int(mask.sum())]
    if (d[reached] > 0).any():
        out["fit"] = half_distance(d[reached], placed[reached], resamples, rng)
    far = reached & (d > far_cm)
    gx, gy = run["gap_cm"][:, 0], run["gap_cm"][:, 1]
    for label, mask in (("+x", gx > np.abs(gy)), ("-x", -gx > np.abs(gy)), ("+y", gy >= np.abs(gx)), ("-y", -gy >= np.abs(gx))):
        mask = far & mask & ((gx != 0) | (gy != 0))
        out["by_direction"][label] = [int(placed[mask].sum()), int(mask.sum())]
    missed = reached & ~placed & (d > 0)
    out["not_collected_outside"] = {
        "episodes": int(missed.sum()),
        "block left in place": int((run["moved_m"][missed] <= moved_m).sum()),
        "block moved, not in the box": int((run["moved_m"][missed] > moved_m).sum()),
        "arm stopped at the end": int((run["arm_range"][missed] < still_rad).sum()),
    }
    return out


def draw_map(ax, block: str, run: dict, result: dict, ranges: dict, limits) -> None:
    """Where the block started, and whether it was collected."""
    from matplotlib.patches import Rectangle

    color, reached, placed, xy = COLOR[block], run["reached"], run["placed"], run["xy"]
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=0.7)
    for other in ORDER:  # grey for the blocks that keep their range, colour for the widened one
        x0, y0, x1, y1 = ranges[other]["box"]
        mine = other == block
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=color if mine else "#9a9a9a", alpha=0.22 if mine else 0.18, ec="none"))
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=color if mine else "#8a8a8a", lw=1.4 if mine else 0.9))
        if not mine:
            ax.annotate(NAME[other], ((x0 + x1) / 2, y1), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8.5, color=INK2)
    ax.scatter([], [], s=90, marker="s", color=color, alpha=0.35, label="its recorded range")
    ax.scatter([], [], s=90, marker="s", color="#9a9a9a", alpha=0.35, label="ranges of the other two")
    ax.scatter(*xy[reached & placed].T, s=26, color=color, edgecolors="white", linewidths=0.6, label="collected", zorder=4)
    ax.scatter(*xy[reached & ~placed].T, s=28, color=INK, linewidths=1.0, marker="x", label="not collected", zorder=3)
    ax.scatter(*xy[~reached].T, s=16, color="#b5b5b5", marker=".", label="not reached (earlier block failed)", zorder=2)
    (x_min, y_min), (x_max, y_max) = limits
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")
    ax.set_xlabel("start position, world x (m)", color=INK2)
    ax.set_ylabel("world y (m)", color=INK2)
    k_in, n_in = result["by_distance"]["inside"]
    far = [v for label, v in result["by_distance"].items() if label in ("4-6 cm", "6-9 cm", ">9 cm")]
    k_far, n_far = sum(v[0] for v in far), sum(v[1] for v in far)
    ax.set_title(f"{NAME[block].capitalize()}: {k_in}/{n_in} collected inside its range,\n{k_far}/{n_far} more than 4 cm outside", loc="left", color=INK, fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=9, columnspacing=1.0, handletextpad=0.4)


def draw_curve(ax, block: str, run: dict, result: dict, d_max: float) -> None:
    """The share collected against the distance from the start to the recorded range."""
    color, reached, d = COLOR[block], run["reached"], run["outside_cm"]
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=0.7)
    centres = {"inside": 0.0}
    for (low, high), label in zip(BINS_CM, list(result["by_distance"])[1:]):
        mask = reached & (d > low) & (d <= high)
        centres[label] = float(d[mask].mean()) if mask.any() else None
    first = True
    for label, (k, n) in result["by_distance"].items():
        if not n or centres[label] is None:
            continue
        low, high = wilson(k, n)
        ax.errorbar(centres[label], k / n, yerr=[[max(k / n - low, 0.0)], [max(high - k / n, 0.0)]], fmt="o", color=color, ecolor=color, capsize=3, ms=7, zorder=3,
                    label="share collected, 95% interval" if first else None)
        ax.annotate(f"{k}/{n}", (centres[label], k / n), textcoords="offset points", xytext=(7, 7), fontsize=9, color=INK)
        first = False
    fit = result.get("fit")
    title = f"{NAME[block].capitalize()}: the share collected\ndoes not fall with distance"
    if fit:
        grid = np.linspace(0, d_max, 200)
        ax.plot(grid, 1 / (1 + np.exp(-(fit["intercept"] + fit["slope_per_cm"] * grid))), color=color, lw=2, alpha=0.75, zorder=2, label="logistic fit")
        if fit["d50_cm"] is not None and 0 < fit["d50_cm"] < d_max:
            ax.axvline(fit["d50_cm"], color=INK2, lw=1.0, ls=(0, (3, 3)))
            ci = fit["d50_ci95"]
            ax.annotate(f"50% at {fit['d50_cm']:.1f} cm" + (f" (95%: {ci[0]:.1f}–{ci[1]:.1f})" if ci else ""), (fit["d50_cm"], 0.99),
                        textcoords="offset points", xytext=(8, 0), va="top", fontsize=10, color=INK)
            title = f"{NAME[block].capitalize()}: half are missed {fit['d50_cm']:.1f} cm\noutside the recorded range"
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(-0.5, d_max)
    ax.set_xlabel("distance outside the recorded range (cm; 0 = inside)", color=INK2)
    ax.set_ylabel(f"share collected, of the {result['reached']} that reached it", color=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=9, columnspacing=1.0, handletextpad=0.4)


def figure(runs: dict, ranges: dict, results: dict, path: Path | None, panels: Path | None) -> None:
    """One figure with a row per block, and with `panels` every panel as its own image (same scales)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    every = np.concatenate([run["xy"] for run in runs.values()])
    limits = (every.min(axis=0) - 0.012, every.max(axis=0) + 0.012)
    d_max = max(run["outside_cm"][run["reached"]].max() for run in runs.values()) + 0.6
    if path:
        fig, axes = plt.subplots(len(runs), 2, figsize=(13.5, 5.3 * len(runs)), squeeze=False, gridspec_kw={"width_ratios": [1.15, 1]})
        for row, (block, run) in enumerate(runs.items()):
            draw_map(axes[row, 0], block, run, results[block], ranges, limits)
            draw_curve(axes[row, 1], block, run, results[block], d_max)
        fig.tight_layout(h_pad=2.0)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
        plt.close(fig)
    if panels:
        panels.mkdir(parents=True, exist_ok=True)
        for block, run in runs.items():
            for kind in ("map", "curve"):
                fig, ax = plt.subplots(figsize=(4.5, 4.1))
                if kind == "map":
                    draw_map(ax, block, run, results[block], ranges, limits)
                else:
                    draw_curve(ax, block, run, results[block], d_max)
                fig.savefig(panels / f"{block}_{kind}.png", dpi=130, bbox_inches="tight", pad_inches=0.08)
                plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--run", action="append", required=True, metavar="BLOCK=DIAG_DIR")
    ap.add_argument("--reference", type=Path, default=None)
    ap.add_argument("--far_cm", type=float, default=2.0, help="by direction: only starts further outside than this")
    ap.add_argument("--moved_m", type=float, default=0.02, help="a block moved less than this was left in place")
    ap.add_argument("--still_rad", type=float, default=0.2, help="as in rollout_report.py")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--figure", type=Path, default=None)
    ap.add_argument("--panels", type=Path, default=None, help="folder for one image per panel: <block>_map.png, <block>_curve.png")
    args = ap.parse_args()

    ranges = recorded_ranges(args.dataset)
    rng = np.random.default_rng(0)
    runs, results = {}, {}
    for spec in args.run:
        block, diag = spec.split("=", 1)
        runs[block] = load(Path(diag), block, np.array(ranges[block]["box"]))
        results[block] = analyse(runs[block], args.far_cm, args.moved_m, args.still_rad, args.bootstrap, rng)
        results[block]["diag_dir"] = diag
        results[block]["recorded_range"] = [float(v) for v in ranges[block]["box"]]

    for block, result in results.items():
        print(f"\n{NAME[block]} ({block}) widened: {result['diag_dir']}")
        x0, y0, x1, y1 = result["recorded_range"]
        print(f"  recorded range (bounding box of the demonstration starts): x {x0:.3f}-{x1:.3f}, y {y0:.3f}-{y1:.3f}")
        print(f"  episodes {result['episodes']}, reached {result['reached']}")
        if args.reference:
            ref = load(args.reference, block, np.array(ranges[block]["box"]))
            mask = ref["reached"]
            result["reference"] = [int(ref["placed"][mask].sum()), int(mask.sum())]
            print(f"  {'reference rollout':>14}: {rate(*result['reference'])}")
        for label, (k, n) in result["by_distance"].items():
            print(f"  {label:>14}: {rate(k, n)}")
        fit = result.get("fit")
        if fit and fit["d50_cm"] is not None:
            ci = fit["d50_ci95"]
            print(f"  logistic fit: 50% at {fit['d50_cm']:.1f} cm outside" + (f" (95% interval {ci[0]:.1f} to {ci[1]:.1f})" if ci else "") + f", slope {fit['slope_per_cm']:.2f} per cm")
        elif fit:
            print("  logistic fit: the share does not fall with distance")
        print(f"  by direction, more than {args.far_cm:g} cm outside: " + ", ".join(f"{k} {rate(*v)}" for k, v in result["by_direction"].items()))
        print("  not collected, start outside: " + ", ".join(f"{k} {v}" for k, v in result["not_collected_outside"].items()))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2))
    if args.figure or args.panels:
        figure(runs, ranges, results, args.figure, args.panels)


if __name__ == "__main__":
    main()

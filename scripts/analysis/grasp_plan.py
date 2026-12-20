"""Plan a training set: whole demonstrations plus only the bridge grasp of other demonstrations.

Every demonstration collects the bridge first. Its grasp part runs from the start of the descent onto the
bridge to the release above the box. In the recorded gripper command the first close is the grasp and the
next open is the release; the descent is the --descent_frames frames before the close (the state machine's
approach phase: 100 steps, one frame each).

Writes the plan that scripts/train_tb.py --episode_frames reads, and prints the stretch of each episode.

Usage:
    uv run python scripts/analysis/grasp_plan.py --dataset ~/physai-local/datasets/physai/toy-henry-fsmfix \
        --whole 3,20,37,41,45,53,66,75,86 --grasp 18,0,17 --out outputs/logs/<training run>.episode_frames.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--whole", required=True, help="comma-separated episodes used whole")
    ap.add_argument("--grasp", required=True, help="comma-separated episodes of which only the bridge grasp is used")
    ap.add_argument("--descent_frames", type=int, default=100)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    whole = [int(e) for e in args.whole.split(",")]
    grasp = [int(e) for e in args.grasp.split(",")]
    if set(whole) & set(grasp):
        raise ValueError(f"Episodes both whole and grasp only: {sorted(set(whole) & set(grasp))}")
    columns = ["episode_index", "frame_index", "action", "object_position.green_block"]
    files = sorted((args.dataset.expanduser() / "data").rglob("*.parquet"))
    data = pd.concat([pd.read_parquet(f, columns=columns, filters=[("episode_index", "in", grasp)]) for f in files])
    frames = {}
    print("grasp parts (episode, bridge start x y in m, frames, bridge lifted by in cm):")
    for episode in grasp:
        rows = data[data["episode_index"] == episode].sort_values("frame_index")
        gripper = np.stack(rows["action"].to_numpy())[:, 7]
        bridge = np.stack(rows["object_position.green_block"].to_numpy())
        closes = np.flatnonzero((gripper[1:] < 0) & (gripper[:-1] > 0)) + 1
        opens = np.flatnonzero((gripper[1:] > 0) & (gripper[:-1] < 0)) + 1
        if not len(closes) or not len(opens[opens > closes[0]]):
            raise ValueError(f"Episode {episode}: no grasp followed by a release in the gripper command.")
        close, release = int(closes[0]), int(opens[opens > closes[0]][0])
        first = close - args.descent_frames
        lifted = float(bridge[first:release + 1, 2].max() - bridge[first, 2])
        if first < 0 or lifted < 0.05:
            raise ValueError(f"Episode {episode}: frames {first}-{release} do not hold a lifted bridge.")
        frames[str(episode)] = [first, release]
        print(f"  {episode:3d}  {bridge[0, 0]:.3f} {bridge[0, 1]:.3f}  {first}-{release} ({(release - first + 1) / 60:.1f} s)  {100 * lifted:.0f}")
    plan = {"episodes": sorted(whole + grasp), "frames": frames, "dataset": str(args.dataset),
            "whole": whole, "descent_frames": args.descent_frames}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

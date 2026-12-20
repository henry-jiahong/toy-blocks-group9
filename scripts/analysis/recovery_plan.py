"""Plan a training set: whole demonstrations plus the recovery part of recovery demonstrations.

The recovery demonstrations (TOY_BLOCKS_CORRECTION=recover in the toy-blocks state machine) start with the
hand down beside the bridge, which a policy must not learn. Their notes (generate.py --episode_notes) give
the state-machine step at which the recovery starts and the step at which the bridge is released above the
box. A recording starts --frame_lag steps after the state machine, so frame = step - frame_lag; the script
checks this against the recorded gripper command, which opens at the release.

The dataset must hold the whole demonstrations first (--whole of them) and then the saved episodes of the
notes files in the order given, as `lerobot-edit-dataset --operation.type merge` builds it. --use keeps only
some of the recovery episodes (dataset indices); the others are left out of the training.

Usage:
    uv run python scripts/analysis/recovery_plan.py --dataset ~/physai-local/datasets/physai/<merged dataset> \
        --whole 9 --notes outputs/logs/<part 1>.notes.jsonl outputs/logs/<part 2>.notes.jsonl ... \
        --out outputs/logs/<training run>.episode_frames.json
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
    ap.add_argument("--whole", required=True, type=int, help="number of whole demonstrations at the start of the dataset")
    ap.add_argument("--notes", required=True, nargs="+", type=Path)
    ap.add_argument("--use", type=str, default=None, help="comma-separated recovery episodes to train on (default: all)")
    ap.add_argument("--frame_lag", type=int, default=5)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    saved = []
    for path in args.notes:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        saved += sorted((r for r in rows if r["result"] == "success"), key=lambda r: r["saved_index"])
    files = sorted((args.dataset.expanduser() / "data").rglob("*.parquet"))
    data = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "action"]) for f in files])
    count = data["episode_index"].nunique()
    if count != args.whole + len(saved):
        raise ValueError(f"The dataset holds {count} episodes, the plan needs {args.whole} + {len(saved)}.")

    frames, rows = {}, []
    for i, note in enumerate(saved):
        episode = args.whole + i
        first, release = note["recover_step"] - args.frame_lag, note["release_step"] - args.frame_lag
        gripper = np.stack(data[data["episode_index"] == episode].sort_values("frame_index")["action"].to_numpy())[:, 7]
        opens = np.flatnonzero((gripper[1:] > 0) & (gripper[:-1] < 0)) + 1
        if release not in opens.tolist():
            raise ValueError(f"Episode {episode}: the gripper does not open at frame {release} but at {opens.tolist()}.")
        frames[str(episode)] = [first, release]
        rows.append((episode, note["kind"], note["distance_cm"], note.get("hand_above_grasp_point_cm"), first, release))
    if args.use:
        use = [int(e) for e in args.use.split(",")]
        unknown = sorted(set(use) - {int(e) for e in frames})
        if unknown:
            raise ValueError(f"--use names episodes that are not recovery episodes: {unknown}")
        frames = {e: f for e, f in frames.items() if int(e) in use}
        rows = [r for r in rows if r[0] in use]
    plan = {"episodes": list(range(args.whole)) + sorted(int(e) for e in frames), "frames": frames, "dataset": str(args.dataset), "whole": args.whole,
            "notes": [str(p) for p in args.notes], "frame_lag": args.frame_lag}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2) + "\n")

    print(f"whole demonstrations: episodes 0-{args.whole - 1}")
    print("recovery parts (episode, kind, hand from the grasp point in cm, hand above it in cm, frames):")
    for episode, kind, distance, height, first, release in rows:
        print(f"  {episode:3d}  {kind:4s}  {distance:5.1f}  {height:5.1f}  {first}-{release} ({(release - first + 1) / 60:.1f} s)")
    seconds = sum(r[5] - r[4] + 1 for r in rows) / 60
    print(f"{len(rows)} recovery parts, {seconds:.0f} s in all; near {sum(r[1] == 'near' for r in rows)}, far {sum(r[1] == 'far' for r in rows)}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

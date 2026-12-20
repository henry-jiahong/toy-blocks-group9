"""Checks of a recorded Toy Blocks Collection dataset that need no simulator and no video decoding.

Reads the Parquet frames only and reports:
- episodes, frames and duration;
- how many episodes pass the evaluation's success check on their last frame (the state machine saves
  an episode by its own, slightly different check). The box pose and the ranges are read from the
  evaluation file; the box is fixed and not recorded;
- pauses: frames in which the arm command does not move and the gripper command does not change, the
  longest pause, and the share of frames whose whole action chunk is a pause although the arm moves
  again later. For such a frame a policy that sees one image cannot tell how long to wait. Reported
  for a chunk of --horizon actions at stride 1 and at --stride, and at --stride for the first 4 and 8
  targets of a chunk (what a rollout executes with --policy_action_horizon 4 or 8);
- the error of sampling every --stride-th action and interpolating linearly (scripts/action_rate.py),
  against the recorded 60 Hz actions;
- repeated initial conditions, and with --rollout-log the distance from each rollout episode's start
  to the nearest dataset episode (a zero would mean the evaluation episode is in the training data).

Usage:
    uv run python scripts/analysis/dataset_checks.py --dataset datasets/physai/<name> \
        [--stride 6] [--rollout-log outputs/rollout/<timestamp>.jsonl] [--json out.json]
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from action_rate import interpolate_chunk, strided_action_indices  # noqa: E402

EVAL_FILE = ROOT / "eval" / "toy_blocks_collection_eval.py"
BLOCKS = ("green_block", "blue_block", "red_block")


def eval_success_check():
    """Box position, yaw and the (x, y, z) ranges of the evaluation's success term, parsed from the eval file."""
    text = EVAL_FILE.read_text()
    box = text[text.index("storage_box: RigidObjectCfg") :]
    pos = ast.literal_eval(re.search(r"pos=(\([^)]*\))", box).group(1))
    w, x, y, z = ast.literal_eval(re.search(r"rot=(\([^)]*\))", box).group(1))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    ranges = [ast.literal_eval(re.search(rf'"{axis}_range": (\([^)]*\))', text).group(1)) for axis in "xyz"]
    return np.array(pos), yaw, ranges


def in_box(position: np.ndarray, box_pos: np.ndarray, yaw: float, ranges) -> bool:
    off = position - box_pos
    c, s = math.cos(yaw), math.sin(yaw)
    local = (c * off[0] + s * off[1], -s * off[0] + c * off[1], off[2])
    return all(low < v < high for v, (low, high) in zip(local, ranges))


def runs(mask: np.ndarray) -> list[int]:
    """Lengths of the stretches of True in a boolean array."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).tolist()


def static_chunk_share(action: np.ndarray, horizon: int, stride: int, tol: float) -> float:
    """Share of frames whose `horizon` targets all equal the current command, among frames followed by motion."""
    frames = len(action)
    moving = np.abs(np.diff(action, axis=0)).max(axis=1) > tol
    if not moving.any():
        return 0.0
    last_motion = np.flatnonzero(moving)[-1]
    offsets = np.array(strided_action_indices(horizon, stride))
    count = total = 0
    for t in range(1, last_motion + 1):
        targets = action[np.minimum(t + offsets, frames - 1)]
        total += 1
        count += bool(np.abs(targets - action[t - 1]).max() <= tol)
    return count / max(total, 1)


def interpolation_error(action: np.ndarray, stride: int) -> tuple[np.ndarray, float]:
    """Absolute arm error (frames, 7) and gripper sign mismatch share of stride sampling + interpolation."""
    errors, mismatches, total = [], 0, 0
    for phase in range(1, stride + 1):
        knots = np.arange(phase + stride - 1, len(action), stride)
        if len(knots) == 0:
            continue
        anchor = torch.from_numpy(action[phase - 1]).unsqueeze(0)
        chunk = torch.from_numpy(action[knots]).unsqueeze(0)
        rebuilt = interpolate_chunk(anchor, chunk, stride)[0].numpy()
        truth = action[phase : phase + len(rebuilt)]
        errors.append(np.abs(rebuilt[:, :7] - truth[:, :7]))
        mismatches += int(((rebuilt[:, 7] >= 0) != (truth[:, 7] >= 0)).sum())
        total += len(truth)
    return np.concatenate(errors), mismatches / max(total, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--horizon", type=int, default=16, help="actions per chunk (GR00T: 16)")
    ap.add_argument("--tol", type=float, default=1e-4, help="rad per step below which a command counts as unchanged")
    ap.add_argument("--rollout-log", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    info = json.loads((args.dataset / "meta" / "info.json").read_text())
    fps = info["fps"]
    columns = ["episode_index", "frame_index", "action"] + [f"object_position.{b}" for b in BLOCKS]
    files = sorted((args.dataset / "data").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)
    df = df.sort_values(["episode_index", "frame_index"])
    box_pos, yaw, ranges = eval_success_check()

    frames, eval_ok, pause_frames, longest, starts = [], [], [], [], []
    static = {1: [], args.stride: []}
    prefix = {k: [] for k in (4, 8)}
    arm_errors, grip_mismatch = [], []
    for _, g in df.groupby("episode_index"):
        action = np.stack(g["action"].to_numpy()).astype(np.float64)
        frames.append(len(action))
        last = [np.asarray(g[f"object_position.{b}"].iloc[-1], dtype=np.float64) for b in BLOCKS]
        eval_ok.append(all(in_box(p, box_pos, yaw, ranges) for p in last))
        starts.append(np.concatenate([np.asarray(g[f"object_position.{b}"].iloc[0], dtype=np.float64)[:2] for b in BLOCKS]))
        pause = np.abs(np.diff(action, axis=0)).max(axis=1) <= args.tol
        pause_frames.append(int(pause.sum()))
        longest.append(max(runs(pause), default=0))
        for stride in static:
            static[stride].append(static_chunk_share(action, args.horizon, stride, args.tol))
        for k in prefix:
            prefix[k].append(static_chunk_share(action, k, args.stride, args.tol))
        error, mismatch = interpolation_error(action, args.stride)
        arm_errors.append(error)
        grip_mismatch.append(mismatch)

    starts = np.stack(starts)
    arm_errors = np.concatenate(arm_errors)
    rounded = {tuple(np.round(s, 4)) for s in starts}
    report = {
        "dataset": str(args.dataset),
        "fps": fps,
        "episodes": len(frames),
        "frames": int(sum(frames)),
        "mean_seconds": float(np.mean(frames) / fps),
        "eval_check_success": int(sum(eval_ok)),
        "pause_frame_share": float(sum(pause_frames) / sum(frames)),
        "longest_pause_s": float(max(longest) / fps),
        "mean_longest_pause_s": float(np.mean(longest) / fps),
        "static_chunk_share": {
            f"stride {s} ({args.horizon * s / fps:.2f} s)": float(np.mean(v)) for s, v in static.items()
        },
        "static_prefix_share": {
            f"first {k} targets at stride {args.stride} ({k * args.stride / fps:.1f} s)": float(np.mean(v)) for k, v in prefix.items()
        },
        "interpolation": {
            "stride": args.stride,
            "arm_error_rad_mean": float(arm_errors.mean()),
            "arm_error_rad_p99": float(np.percentile(arm_errors.max(axis=1), 99)),
            "arm_error_rad_max": float(arm_errors.max()),
            "gripper_sign_mismatch_share": float(np.mean(grip_mismatch)),
        },
        "repeated_initial_conditions": len(starts) - len(rounded),
    }
    if args.rollout_log:
        lines = [json.loads(line) for line in args.rollout_log.read_text().splitlines() if line.strip()]
        runs_xy = np.stack(
            [
                np.concatenate([np.asarray(line["factors"]["object_position"][b][:2]) for b in BLOCKS])
                for line in lines
                if line.get("type") == "episode"
            ]
        )
        nearest = np.linalg.norm(runs_xy[:, None, :] - starts[None, :, :], axis=2).min(axis=1)
        report["rollout"] = {
            "log": str(args.rollout_log),
            "runs": len(runs_xy),
            "nearest_demo_distance_m_min": float(nearest.min()),
            "nearest_demo_distance_m_median": float(np.median(nearest)),
            "runs_identical_to_a_demo": int((nearest < 1e-4).sum()),
        }

    print(json.dumps(report, indent=2))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Replay recorded demonstrations open loop, as recorded or after resampling to a slower action rate.

It answers one question about scripts/action_rate.py: does a demonstration still solve the task when
only every N-th recorded action is kept and the rollout's linear interpolation fills the gaps? Run it
twice on the same episodes, with --action_stride 1 (the recorded 60 Hz actions) and with the training
stride, and compare the successes.

Each environment replays one episode. After the reset the blocks are moved to the episode's recorded
start positions; the robot starts from its default pose. The environment's own success term decides,
as in scripts/rollout.py.

Usage (simulator environment):
    python scripts/replay_demos.py --task eval/toy_blocks_collection_eval.py \
        --dataset datasets/physai/<name> --num_envs 16 --action_stride 6 \
        --device cuda --enable_cameras --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Replay recorded demonstrations in the simulator.")
parser.add_argument("--task", type=str, required=True, help="Task Gym id, evaluation .py file, or module:Class reference.")
parser.add_argument("--dataset", type=str, required=True, help="LeRobot dataset folder.")
parser.add_argument("--num_envs", type=int, default=16, help="Number of episodes to replay (one per environment).")
parser.add_argument("--first_episode", type=int, default=0, help="Index of the first episode to replay.")
parser.add_argument("--action_stride", type=int, default=1, help="Keep every N-th action and interpolate (1: as recorded).")
parser.add_argument("--settle_steps", type=int, default=120, help="Steps to hold the last action before giving up.")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

simulation_app = AppLauncher(vars(args_cli)).app

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from isaaclab_tasks.utils import parse_env_cfg

import leisaac  # noqa: F401
import simulator.tasks  # noqa: F401
from simulator.tasks.external import resolve_task

from action_rate import interpolate_chunk


def load_episodes(dataset: Path, first: int, count: int, object_names: list[str]):
    columns = ["episode_index", "frame_index", "action"] + [f"object_position.{name}" for name in object_names]
    frames = pd.concat([pd.read_parquet(f, columns=columns) for f in sorted((dataset / "data").rglob("*.parquet"))])
    frames = frames[(frames.episode_index >= first) & (frames.episode_index < first + count)]
    frames = frames.sort_values(["episode_index", "frame_index"])
    episodes = []
    for index, group in frames.groupby("episode_index"):
        actions = torch.from_numpy(np.stack(group["action"].to_numpy()).astype(np.float32))
        starts = {name: np.asarray(group[f"object_position.{name}"].iloc[0], dtype=np.float32) for name in object_names}
        episodes.append((int(index), actions, starts))
    if len(episodes) != count:
        raise ValueError(f"Dataset has {len(episodes)} of the {count} episodes from index {first}.")
    return episodes


def resample(actions: torch.Tensor, stride: int, arm_start: torch.Tensor) -> torch.Tensor:
    """What the rollout would execute if a policy predicted this episode's strided targets exactly."""
    if stride == 1:
        return actions
    targets = actions[stride - 1 :: stride]
    anchor = targets[0].clone()
    anchor[:7] = arm_start
    steps = interpolate_chunk(anchor.unsqueeze(0), targets.unsqueeze(0), stride)[0]
    tail = actions[-1:].repeat(len(actions) - len(steps), 1)
    return torch.cat([steps, tail])


def main():
    task_id = resolve_task(args_cli.task)
    env_cfg = parse_env_cfg(task_id, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.use_joint_position_actions()
    env_cfg.seed = args_cli.seed
    env_cfg.recorders = None
    object_names = list(env_cfg.tracked_object_names)
    episodes = load_episodes(Path(args_cli.dataset), args_cli.first_episode, args_cli.num_envs, object_names)
    env = gym.make(task_id, cfg=env_cfg).unwrapped

    with torch.inference_mode():
        obs, _ = env.reset()
        origins = env.scene.env_origins
        for name in object_names:
            asset = env.scene[name]
            pose = asset.data.default_root_state[:, :7].clone()
            pose[:, :3] += origins
            for e, (_, _, starts) in enumerate(episodes):
                pose[e, 0] = origins[e, 0] + float(starts[name][0])
                pose[e, 1] = origins[e, 1] + float(starts[name][1])
            asset.write_root_pose_to_sim(pose)
            asset.write_root_velocity_to_sim(torch.zeros(env.num_envs, 6, device=env.device))

        arm_start = obs["policy"]["joint_pos"][:, :7].float().cpu()
        sequences = [resample(actions, args_cli.action_stride, arm_start[e]) for e, (_, actions, _) in enumerate(episodes)]
        length = max(len(s) for s in sequences)
        done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        success = torch.zeros_like(done)
        steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        for t in range(length + args_cli.settle_steps):
            action = torch.stack([s[min(t, len(s) - 1)] for s in sequences]).to(env.device)
            _, _, terminated, truncated, _ = env.step(action)
            newly_done = (terminated | truncated) & ~done
            success |= terminated & newly_done
            steps[newly_done] = t + 1
            done |= terminated | truncated
            if bool(done.all()):
                break

    results = [
        {"episode": index, "succeeded": bool(success[e]), "steps": int(steps[e]) if bool(done[e]) else None}
        for e, (index, _, _) in enumerate(episodes)
    ]
    for line in results:
        print(f"[replay] {json.dumps(line)}", flush=True)
    print(
        f"[replay] action_stride={args_cli.action_stride}: {int(success.sum())}/{env.num_envs} episodes succeeded"
        f" ({args_cli.dataset}, episodes {args_cli.first_episode}-{args_cli.first_episode + env.num_envs - 1})",
        flush=True,
    )
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()

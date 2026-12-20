"""Simulator check (not a pytest test): recording and rollout run the same joint gains.

Run from the repo root inside the simulator env:

    python tests/sim/check_control_alignment.py --headless --enable_cameras

Checks, with the real Isaac Lab configs and a real PhysX articulation:
  1. ``use_joint_position_actions()`` does not modify the shared ``FRANKA_PANDA_CFG`` (nor a fresh task cfg);
  2. the damping in PhysX is ``FRANKA_JOINT_DAMPING`` on all 9 joints after reset, after stepping,
     and after an auto-reset (episode timeout);
  3. ``num_rerenders_on_reset`` is set.
Exit code 0 = all passed.
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="eval/toy_blocks_collection_eval.py")
parser.add_argument("--num_envs", type=int, default=2)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(vars(args)).app

import gymnasium as gym
import torch
from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG
from isaaclab_tasks.utils import parse_env_cfg

import simulator.tasks  # noqa: F401
from simulator.tasks.external import resolve_task
from simulator.utils.control import FRANKA_JOINT_DAMPING

failures = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        failures.append(what)


def default_damping():
    return {k: v.damping for k, v in FRANKA_PANDA_CFG.actuators.items()}


before = default_damping()
task = resolve_task(args.task)
cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
cfg.use_joint_position_actions()
check(default_damping() == before, f"shared FRANKA_PANDA_CFG untouched {before}")
check(all(a.damping == FRANKA_JOINT_DAMPING for a in cfg.scene.robot.actuators.values()), "task cfg actuators damping")
check(cfg.num_rerenders_on_reset > 0, f"num_rerenders_on_reset = {cfg.num_rerenders_on_reset}")

cfg.recorders = None
cfg.episode_length_s = 0.25  # forces an auto-reset within a few steps
env = gym.make(task, cfg=cfg).unwrapped
robot = env.scene["robot"]


def damping_ok(where: str) -> None:
    d = robot.root_physx_view.get_dof_dampings()
    check(bool((d == FRANKA_JOINT_DAMPING).all()), f"PhysX damping == {FRANKA_JOINT_DAMPING} on {d.shape[1]} joints, all envs ({where})")


with torch.inference_mode():
    env.reset()
    damping_ok("after reset")
    resets = 0
    for _ in range(40):
        act = torch.zeros(env.num_envs, 8, device=env.device)
        act[:, :7] = robot.data.joint_pos[:, :7]
        act[:, 7] = 1.0
        _, _, term, trunc, _ = env.step(act)
        resets += int((term | trunc).any())
    check(resets > 0, f"auto-reset happened ({resets}x)")
    damping_ok("after steps and auto-reset")

print("ALL PASSED" if not failures else f"FAILED: {failures}", flush=True)
os._exit(1 if failures else 0)

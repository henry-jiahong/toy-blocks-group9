"""Train on whole episodes plus only a stretch of frames of others.

Used to add demonstrations of one part of the task without the rest, for example a recovery of the
bridge (scripts/analysis/recovery_plan.py writes such a plan) without what comes before it and without the
cylinder and the triangle.

A plan file is JSON with
    "episodes": every episode the training reads,
    "frames": {"<episode>": [<first>, <last>]} for the episodes of which only frames <first>..<last> are
              sampled as observations; episodes not listed are used whole.
Action targets of a sampled frame still come from the recording, also beyond the last sampled frame.

`enable` sets --dataset.episodes from the plan and makes lerobot's training dataloader sample only the
allowed frames. The plan is copied into each checkpoint's pretrained_model folder as frame_subset.json.

Used by scripts/train_tb.py (--episode_frames).
"""

import json
from pathlib import Path

import numpy as np
import torch

PLAN_FILE = "frame_subset.json"


def load_plan(path: str | Path) -> tuple[list[int], dict[int, tuple[int, int]]]:
    plan = json.loads(Path(path).read_text())
    episodes = [int(e) for e in plan["episodes"]]
    frames = {int(e): (int(f[0]), int(f[1])) for e, f in plan.get("frames", {}).items()}
    unknown = sorted(set(frames) - set(episodes))
    if unknown:
        raise ValueError(f"frames names episodes that are not in episodes: {unknown}")
    empty = sorted(e for e, (first, last) in frames.items() if last < first)
    if empty:
        raise ValueError(f"frames gives an empty stretch for episodes {empty}")
    return episodes, frames


def allowed_positions(
    episode_index: np.ndarray, frame_index: np.ndarray, frames: dict[int, tuple[int, int]]
) -> np.ndarray:
    """Positions in the dataset whose frame may be sampled as an observation."""
    everything = (0, np.iinfo(np.int64).max)
    first, last = np.array([frames.get(int(e), everything) for e in episode_index], dtype=np.int64).T
    frame_index = np.asarray(frame_index)
    return np.flatnonzero((frame_index >= first) & (frame_index <= last))


def enable(plan_path: str, argv: list[str]) -> None:
    """Apply a plan to lerobot-train. Call before `lerobot_train.main()`; `argv` is sys.argv."""
    import lerobot.scripts.lerobot_train as lerobot_train
    from lerobot.utils.constants import PRETRAINED_MODEL_DIR

    episodes, frames = load_plan(plan_path)
    if any(arg.startswith("--dataset.episodes") for arg in argv):
        raise ValueError("--episode_frames sets --dataset.episodes itself; do not pass both.")
    argv.append(f"--dataset.episodes=[{','.join(map(str, episodes))}]")
    plan = {"episodes": episodes, "frames": {str(e): list(f) for e, f in frames.items()}, "plan_file": str(plan_path)}
    loader_class = torch.utils.data.DataLoader
    save = lerobot_train.save_checkpoint

    class FrameSubsetLoader(loader_class):
        def __init__(self, dataset, *args, **kwargs):
            if hasattr(dataset, "hf_dataset") and kwargs.get("sampler") is None:
                columns = dataset.hf_dataset.select_columns(["episode_index", "frame_index"]).with_format("numpy")[:]
                if len(columns["episode_index"]) != len(dataset):
                    raise ValueError("The dataset's frame table does not match its length.")
                positions = allowed_positions(columns["episode_index"], columns["frame_index"], frames)
                kwargs["sampler"] = torch.utils.data.SubsetRandomSampler(positions.tolist())
                kwargs["shuffle"] = False
                plan.update(frames_sampled=int(len(positions)), frames_in_episodes=int(len(dataset)))
                print(
                    f"[frame_subset] {len(episodes)} episodes, {len(frames)} of them only a stretch of frames:"
                    f" sampling {len(positions)} of {len(dataset)} frames",
                    flush=True,
                )
            super().__init__(dataset, *args, **kwargs)

    def save_checkpoint(*args, **kwargs):
        save(*args, **kwargs)
        checkpoint_dir = Path(kwargs["checkpoint_dir"] if "checkpoint_dir" in kwargs else args[0])
        (checkpoint_dir / PRETRAINED_MODEL_DIR / PLAN_FILE).write_text(json.dumps(plan, indent=2) + "\n")

    torch.utils.data.DataLoader = FrameSubsetLoader
    lerobot_train.save_checkpoint = save_checkpoint

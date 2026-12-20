"""lerobot-train with TensorBoard logging instead of W&B, an optional slower action rate and optional FLARE.

Usage (same arguments as lerobot-train, plus --action_stride, --episode_frames and the --flare_* options):
    uv run --with tensorboard python scripts/train_tb.py --output_dir=outputs/train/<run> ...
Curves go to <output_dir>/tb/.

--action_stride=N (default 1) trains on every N-th recorded action instead of every action
(scripts/action_rate.py): with N=6 a 60 Hz dataset gives 10 Hz action targets, so a 16-action chunk
covers 1.6 s. Every frame is still used as an observation. N is written to action_stride.json in each
checkpoint's pretrained_model folder, where scripts/rollout.py reads it.

--flare_weight=W (default 0, off) adds W times the FLARE future-alignment loss to GR00T's training loss
(scripts/flare.py); the paper uses 0.2. --flare_layer=L (default 12) is the DiT block, counted from 1, after
which the future tokens are read. --flare_center=true subtracts the mean target before the comparison.
TensorBoard then also shows flow_loss and flare_loss.

--episode_frames=<plan.json> trains on the episodes of a plan and, for some of them, only on their first
frames (scripts/frame_subset.py). It replaces --dataset.episodes.
"""
import json
import sys
from pathlib import Path

import lerobot.datasets.factory as dataset_factory
import lerobot.scripts.lerobot_train as lerobot_train
from lerobot.utils.constants import ACTION, PRETRAINED_MODEL_DIR
from torch.utils.tensorboard import SummaryWriter

import flare
import frame_subset
from action_rate import strided_action_indices

STRIDE_FILE = "action_stride.json"


class TensorBoardLogger:
    """Drop-in for lerobot.rl.wandb_utils.WandBLogger that writes TensorBoard events."""

    def __init__(self, cfg):
        self._writer = SummaryWriter(log_dir=str(Path(cfg.output_dir) / "tb"))
        config = json.dumps(cfg.to_dict(), indent=2, default=str)
        self._writer.add_text("config", f"```\n{config}\n```")

    def log_dict(self, d, step=None, mode="train", custom_step_key=None):
        for key, value in d.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self._writer.add_scalar(f"{mode}/{key}", value, step)
        self._writer.flush()

    def log_policy(self, checkpoint_dir):
        pass  # checkpoints already live in output_dir

    def log_video(self, video_path, step, mode="train"):
        pass  # no eval env during training


def pop_option(argv: list[str], name: str, cast, default):
    """Remove --<name> from argv (lerobot's parser does not know it) and return its value."""
    for i, arg in enumerate(argv):
        if arg == f"--{name}":
            value = cast(argv[i + 1])
            del argv[i : i + 2]
            return value
        if arg.startswith(f"--{name}="):
            del argv[i]
            return cast(arg.split("=", 1)[1])
    return default


def use_action_stride(stride: int) -> None:
    """Make lerobot sample strided action targets, and record the stride in every checkpoint."""
    info = {"action_stride": stride}
    resolve = dataset_factory.resolve_delta_timestamps
    save = lerobot_train.save_checkpoint

    def resolve_delta_timestamps(cfg, ds_meta):
        deltas = resolve(cfg, ds_meta)
        if not deltas or ACTION not in deltas:
            raise ValueError("--action_stride needs a policy that predicts a chunk of actions.")
        offsets = [round(t * ds_meta.fps) for t in deltas[ACTION]]
        if offsets != list(range(len(offsets))):
            raise ValueError(f"--action_stride needs action targets that start at the current frame, got {offsets}.")
        offsets = strided_action_indices(len(offsets), stride)
        deltas[ACTION] = [i / ds_meta.fps for i in offsets]
        info.update(dataset_fps=ds_meta.fps, policy_hz=ds_meta.fps / stride, action_offsets=offsets)
        print(
            f"[train_tb] action_stride={stride}: {len(offsets)} action targets at frame offsets {offsets[:3]}..{offsets[-1]}"
            f" ({ds_meta.fps / stride:g} Hz, {len(offsets) * stride / ds_meta.fps:g} s)",
            flush=True,
        )
        return deltas

    def save_checkpoint(*args, **kwargs):
        save(*args, **kwargs)
        checkpoint_dir = Path(kwargs["checkpoint_dir"] if "checkpoint_dir" in kwargs else args[0])
        (checkpoint_dir / PRETRAINED_MODEL_DIR / STRIDE_FILE).write_text(json.dumps(info, indent=2) + "\n")

    dataset_factory.resolve_delta_timestamps = resolve_delta_timestamps
    lerobot_train.save_checkpoint = save_checkpoint


lerobot_train.WandBLogger = TensorBoardLogger
# lerobot only builds the logger when wandb.enable is true.
if not any(arg.startswith("--wandb.enable") for arg in sys.argv[1:]):
    sys.argv.append("--wandb.enable=true")

if __name__ == "__main__":
    action_stride = pop_option(sys.argv, "action_stride", int, 1)
    flare_weight = pop_option(sys.argv, "flare_weight", float, 0.0)
    flare_layer = pop_option(sys.argv, "flare_layer", int, 12)
    flare_center = pop_option(sys.argv, "flare_center", lambda text: text.lower() in ("1", "true", "yes"), False)
    episode_frames = pop_option(sys.argv, "episode_frames", str, None)
    if episode_frames:
        frame_subset.enable(episode_frames, sys.argv)
    if action_stride < 1:
        raise ValueError(f"--action_stride must be positive, got {action_stride}.")
    if action_stride > 1:
        use_action_stride(action_stride)
    if flare_weight:
        flare.enable(flare_weight, flare_layer, action_stride, flare_center)
    lerobot_train.main()

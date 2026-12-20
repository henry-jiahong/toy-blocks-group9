"""FLARE for lerobot's GR00T N1.5: an extra training loss that makes the policy predict what it will see.

FLARE (Zheng et al., 2025, arXiv:2505.15659) adds learnable "future tokens" to the input of the action
denoising transformer (DiT) and trains their activations at a middle layer to match the vision-language
embedding of the observation at the end of the action chunk:

    loss = flow-matching loss + weight * mean(-cosine(projection(future tokens at layer L), target))

lerobot's GR00T N1.5 already feeds 32 future tokens through its DiT but trains without this loss
(`action_head/flow_matching_action_head.py`: "not using flare now"). `enable` adds it without changing
lerobot's files:

- the dataset also returns every camera frame `horizon * action_stride` frames ahead (1.6 s for 16
  targets at stride 6);
- the target is the output of the frozen vision-language backbone on those frames, with each camera's
  8 x 8 image tokens averaged to 4 x 4, which gives 32 target tokens for two cameras;
- a forward hook reads the future tokens after DiT block `layer`, and a small MLP maps them to the
  backbone's width;
- samples whose future frame lies after the end of the episode are left out of the alignment loss;
- with `center`, the mean target seen so far in training (one vector per token) is subtracted from the
  target first. With GR00T's backbone a constant already reaches a cosine of 0.97 with the raw target,
  so most of the raw loss is met without looking ahead; the centred loss is zero for a constant.

Inference does not change. The MLP is not saved, so a checkpoint has the same keys as one trained without
FLARE and scripts/rollout.py loads it as is; this also means a FLARE run cannot be resumed. The settings
are written to flare.json in each checkpoint's pretrained_model folder.

Used by scripts/train_tb.py (--flare_weight, --flare_layer, --flare_center).
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

FLARE_FILE = "flare.json"
BATCH_PREFIX = "flare_"
PROJECTOR_NAME = "flare_projector"


def future_frame_offset(horizon: int, stride: int) -> int:
    """Frames from the observation to the first frame after the action chunk."""
    if horizon < 1 or stride < 1:
        raise ValueError(f"horizon and stride must be positive, got {horizon} and {stride}.")
    return horizon * stride


def pool_image_tokens(features: torch.Tensor, is_image: torch.Tensor, views: int, tokens: int) -> torch.Tensor:
    """Average the image tokens of each camera view down to `tokens / views` tokens.

    Args:
        features: `(B, S, D)`, the backbone output for the whole vision-language sequence.
        is_image: `(B, S)` bool, true where the sequence holds an image token. Every sample holds the
            tokens of `views` images, view after view, each a square grid in row order.
        views: camera views per sample.
        tokens: target tokens per sample.

    Returns:
        `(B, tokens, D)`: for each view, its grid averaged to `sqrt(tokens / views)` cells a side.
    """
    batch, _, dim = features.shape
    counts = is_image.sum(dim=1)
    per_sample = int(counts[0])
    if not bool((counts == per_sample).all()):
        raise ValueError(f"Every sample needs the same number of image tokens, got {counts.tolist()}.")
    side = math.isqrt(per_sample // views)
    out_side = math.isqrt(tokens // views)
    if views * side * side != per_sample or views * out_side * out_side != tokens or side % out_side:
        raise ValueError(
            f"Cannot pool {per_sample} image tokens of {views} views to {tokens} tokens: each view must be a"
            " square grid whose side is a multiple of the pooled side."
        )
    grid = features[is_image].reshape(batch * views, side, side, dim).permute(0, 3, 1, 2)
    pooled = F.avg_pool2d(grid, side // out_side)
    return pooled.permute(0, 2, 3, 1).reshape(batch, tokens, dim)


def alignment_loss(predicted: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean negative cosine similarity between `(B, M, D)` tokens, over the samples where `valid` is true."""
    cosine = F.cosine_similarity(predicted.float(), target.float(), dim=-1).mean(dim=1)
    weight = valid.to(cosine.dtype)
    return -(cosine * weight).sum() / weight.sum().clamp(min=1)


class RunningMean:
    """Mean over every `(M, D)` token set seen so far."""

    def __init__(self):
        self.count = 0
        self.mean = None

    def update(self, tokens: torch.Tensor) -> torch.Tensor:
        """Add `(N, M, D)` token sets and return the mean; before the first one it is zero."""
        if self.mean is None:
            self.mean = tokens.new_zeros(tokens.shape[1:])
        if len(tokens):
            self.count += len(tokens)
            self.mean = self.mean + (tokens.sum(dim=0) - len(tokens) * self.mean) / self.count
        return self.mean


class FutureProjector(nn.Module):
    """Maps future-token activations of the DiT to the width of the backbone's embeddings."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FuturePreprocessor:
    """Runs a GR00T preprocessor on the current frames and once more on the future frames.

    The dataset returns each camera as `(B, 2, C, H, W)`: the current frame and the future one. The policy
    gets the usual batch from the current frames, plus the backbone inputs of the future frames under
    `flare_eagle_*` and `flare_valid`, which is false where the future frame is after the episode's end.
    """

    def __init__(self, preprocessor, camera_keys: list[str]):
        self._preprocessor = preprocessor
        self._camera_keys = camera_keys

    def __getattr__(self, name):
        return getattr(self._preprocessor, name)

    def __call__(self, batch: dict) -> dict:
        future = {"task": batch["task"]}
        valid = None
        for key in self._camera_keys:
            frames = batch[key]
            if frames.dim() != 5 or frames.shape[1] != 2:
                raise ValueError(f"FLARE expects {key} as (B, 2, C, H, W), got {tuple(frames.shape)}.")
            batch[key], future[key] = frames[:, 0], frames[:, 1]
            in_episode = ~batch.pop(f"{key}_is_pad")[:, 1]
            valid = in_episode if valid is None else valid & in_episode
        out = self._preprocessor(batch)
        future_out = self._preprocessor(future)
        for key, value in future_out.items():
            if key.startswith("eagle_"):
                out[BATCH_PREFIX + key] = value
        out[BATCH_PREFIX + "valid"] = valid.to(out["state"].device)
        return out


def add_flare(policy, weight: float, layer: int, center: bool = False) -> None:
    """Add the alignment loss to a lerobot GrootPolicy in place."""
    model = policy._groot_model
    head = model.action_head
    blocks = head.model.transformer_blocks
    if not 1 <= layer <= len(blocks):
        raise ValueError(f"--flare_layer must be between 1 and {len(blocks)}, got {layer}.")
    tokens = head.future_tokens.num_embeddings
    views = len(policy.config.image_features)
    image_token = model.backbone.eagle_model.config.image_token_index
    device = next(policy.parameters()).device
    projector = FutureProjector(head.model.inner_dim, head.config.backbone_embedding_dim).to(device)
    policy.add_module(PROJECTOR_NAME, projector)
    target_mean = RunningMean()

    flow_forward = policy.forward
    full_state_dict = policy.state_dict

    def forward(batch: dict):
        captured = {}
        hook = blocks[layer - 1].register_forward_hook(lambda _module, _args, output: captured.update(hidden=output))
        try:
            flow_loss, _ = flow_forward(batch)
        finally:
            hook.remove()
        hidden = captured["hidden"]  # (B, state token + future tokens + action tokens, D)
        if hidden.shape[1] != 1 + tokens + head.action_horizon:
            raise ValueError(f"Unexpected DiT sequence length {hidden.shape[1]}: cannot locate the future tokens.")

        future_inputs = {
            key.removeprefix(BATCH_PREFIX): value
            for key, value in batch.items()
            if key.startswith(BATCH_PREFIX + "eagle_")
        }
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=policy.config.use_bf16):
            backbone_inputs, _ = model.prepare_input(future_inputs)
            features = model.backbone(backbone_inputs)["backbone_features"]
        is_image = future_inputs["eagle_input_ids"] == image_token
        target = pool_image_tokens(features.float(), is_image.to(features.device), views, tokens)
        valid = batch[BATCH_PREFIX + "valid"]
        if center:
            target = target - target_mean.update(target[valid])

        predicted = projector(hidden[:, 1 : 1 + tokens].float())
        flare_loss = alignment_loss(predicted, target, valid)
        loss = flow_loss + weight * flare_loss
        return loss, {"loss": loss.item(), "flow_loss": flow_loss.item(), "flare_loss": flare_loss.item()}

    def state_dict(*args, **kwargs):
        state = full_state_dict(*args, **kwargs)
        return type(state)((k, v) for k, v in state.items() if not k.startswith(PROJECTOR_NAME + "."))

    policy.forward = forward
    policy.state_dict = state_dict


def enable(weight: float, layer: int, stride: int, center: bool = False) -> None:
    """Make lerobot-train use FLARE. Call after the action stride is set up and before `lerobot_train.main()`."""
    import lerobot.datasets.factory as dataset_factory
    import lerobot.scripts.lerobot_train as lerobot_train
    from lerobot.utils.constants import ACTION, PRETRAINED_MODEL_DIR

    if weight <= 0:
        raise ValueError(f"--flare_weight must be positive, got {weight}.")
    info = {"flare_weight": weight, "flare_layer": layer, "flare_center": center}
    resolve = dataset_factory.resolve_delta_timestamps
    make_policy = lerobot_train.make_policy
    make_processors = lerobot_train.make_pre_post_processors
    save = lerobot_train.save_checkpoint

    def resolve_delta_timestamps(cfg, ds_meta):
        deltas = resolve(cfg, ds_meta)
        if cfg.type != "groot" or not deltas or ACTION not in deltas:
            raise ValueError("--flare_weight needs --policy.type=groot.")
        offset = future_frame_offset(len(deltas[ACTION]), stride)
        for key in ds_meta.camera_keys:
            deltas[key] = [0.0, offset / ds_meta.fps]
        info.update(future_frame_offset=offset, future_s=offset / ds_meta.fps, camera_keys=list(ds_meta.camera_keys))
        print(
            f"[flare] weight={weight}, DiT layer {layer}, {'centred' if center else 'raw'} target:"
            f" {', '.join(ds_meta.camera_keys)} {offset} frames ({offset / ds_meta.fps:g} s) ahead",
            flush=True,
        )
        return deltas

    def make_policy_with_flare(*args, **kwargs):
        policy = make_policy(*args, **kwargs)
        add_flare(policy, weight, layer, center)
        return policy

    def make_processors_with_future(*args, **kwargs):
        preprocessor, postprocessor = make_processors(*args, **kwargs)
        return FuturePreprocessor(preprocessor, info["camera_keys"]), postprocessor

    def save_checkpoint(*args, **kwargs):
        save(*args, **kwargs)
        checkpoint_dir = Path(kwargs["checkpoint_dir"] if "checkpoint_dir" in kwargs else args[0])
        (checkpoint_dir / PRETRAINED_MODEL_DIR / FLARE_FILE).write_text(json.dumps(info, indent=2) + "\n")

    dataset_factory.resolve_delta_timestamps = resolve_delta_timestamps
    lerobot_train.make_policy = make_policy_with_flare
    lerobot_train.make_pre_post_processors = make_processors_with_future
    lerobot_train.save_checkpoint = save_checkpoint

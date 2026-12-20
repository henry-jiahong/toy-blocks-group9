"""Train a policy at a slower action rate than the recording, and run it at the control rate.

The dataset stays at the control rate (60 Hz). With stride ``s``, action target ``i`` of a sample taken
at frame ``t`` is the recorded action at frame ``t + s * (i + 1) - 1``: the last command of the ``i``-th
window of ``s`` control steps after the observation. With ``s = 6`` a 16-action chunk covers 1.6 s
instead of 0.27 s.

At rollout, ``interpolate_chunk`` turns predicted targets back into one action per control step by
linear interpolation, starting from the last command that was sent.

Used by scripts/train_tb.py (training targets) and scripts/rollout.py (execution).
"""

import torch


def strided_action_indices(horizon: int, stride: int) -> list[int]:
    """Frame offsets of the ``horizon`` action targets for one sample."""
    if horizon < 1 or stride < 1:
        raise ValueError(f"horizon and stride must be positive, got {horizon} and {stride}.")
    return [stride * (i + 1) - 1 for i in range(horizon)]


def interpolate_chunk(anchor: torch.Tensor, chunk: torch.Tensor, stride: int) -> torch.Tensor:
    """Expand ``K`` action targets into ``K * stride`` control-rate actions.

    Args:
        anchor: ``(B, D)``, the last command sent before this chunk.
        chunk: ``(B, K, D)``, the next ``K`` targets, ``stride`` control steps apart.
        stride: control steps per target.

    Returns:
        ``(B, K * stride, D)``. Step ``stride * (i + 1) - 1`` equals ``chunk[:, i]``; the steps before it
        lie on the line from the previous target (or the anchor).
    """
    if stride < 1:
        raise ValueError(f"stride must be positive, got {stride}.")
    if chunk.dim() != 3 or anchor.shape != (chunk.shape[0], chunk.shape[2]):
        raise ValueError(f"Expected anchor (B, D) and chunk (B, K, D), got {tuple(anchor.shape)} and {tuple(chunk.shape)}.")
    knots = torch.cat([anchor.unsqueeze(1).to(chunk.dtype), chunk], dim=1)
    start, end = knots[:, :-1], knots[:, 1:]
    weight = torch.arange(1, stride + 1, dtype=chunk.dtype, device=chunk.device) / stride
    # torch.lerp returns `end` exactly at weight 1, so every target is reached without rounding error.
    steps = torch.lerp(start.unsqueeze(2), end.unsqueeze(2), weight.view(1, 1, stride, 1))
    return steps.reshape(chunk.shape[0], -1, chunk.shape[2])

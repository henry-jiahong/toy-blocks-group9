"""Unit tests for the model-free parts of scripts/flare.py (future frame, token pooling, alignment loss)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from flare import (  # noqa: E402
    FuturePreprocessor,
    RunningMean,
    alignment_loss,
    future_frame_offset,
    pool_image_tokens,
)


def test_future_frame_is_the_first_one_after_the_chunk():
    assert future_frame_offset(16, 6) == 96
    assert future_frame_offset(16, 1) == 16
    with pytest.raises(ValueError):
        future_frame_offset(16, 0)


def _sequence(batch: int, views: int, side: int, dim: int, text: int):
    """A sequence of `text` text tokens, then `views` grids of `side * side` image tokens, then text again."""
    length = text + views * side * side + text
    features = torch.randn(batch, length, dim)
    is_image = torch.zeros(batch, length, dtype=torch.bool)
    is_image[:, text : text + views * side * side] = True
    return features, is_image


def test_pooling_averages_each_block_of_each_view():
    features, is_image = _sequence(batch=3, views=2, side=8, dim=5, text=4)
    pooled = pool_image_tokens(features, is_image, views=2, tokens=32)
    assert pooled.shape == (3, 32, 5)
    grids = features[:, 4:-4].reshape(3, 2, 8, 8, 5)
    # Token 0 is the top-left 2 x 2 block of view 0; token 16 + 5 is row 1, column 1 of view 1.
    assert torch.allclose(pooled[:, 0], grids[:, 0, :2, :2].mean(dim=(1, 2)), atol=1e-6)
    assert torch.allclose(pooled[:, 16 + 5], grids[:, 1, 2:4, 2:4].mean(dim=(1, 2)), atol=1e-6)


def test_pooling_ignores_text_tokens():
    features, is_image = _sequence(batch=2, views=2, side=8, dim=3, text=6)
    changed = features.clone()
    changed[~is_image] += 100.0
    assert torch.equal(pool_image_tokens(features, is_image, 2, 32), pool_image_tokens(changed, is_image, 2, 32))


def test_pooling_rejects_grids_that_do_not_fit():
    features, is_image = _sequence(batch=1, views=2, side=6, dim=3, text=2)
    with pytest.raises(ValueError):
        pool_image_tokens(features, is_image, views=2, tokens=32)  # 6 is not a multiple of 4
    features, is_image = _sequence(batch=2, views=2, side=8, dim=3, text=2)
    is_image[1, 0] = True
    with pytest.raises(ValueError):
        pool_image_tokens(features, is_image, views=2, tokens=32)


def test_alignment_loss_is_minus_one_for_parallel_tokens_and_skips_invalid_samples():
    target = torch.randn(4, 32, 7)
    valid = torch.tensor([True, True, False, True])
    assert alignment_loss(3.0 * target, target, valid).item() == pytest.approx(-1.0, abs=1e-5)
    predicted = target.clone()
    predicted[2] = -target[2]  # the invalid sample points the other way and must not count
    assert alignment_loss(predicted, target, valid).item() == pytest.approx(-1.0, abs=1e-5)
    predicted[0] = -target[0]
    assert alignment_loss(predicted, target, valid).item() == pytest.approx(-1.0 / 3.0, abs=1e-5)


def test_alignment_loss_without_valid_samples_is_zero_and_has_a_gradient():
    predicted = torch.randn(2, 32, 7, requires_grad=True)
    loss = alignment_loss(predicted, torch.randn(2, 32, 7), torch.zeros(2, dtype=torch.bool))
    loss.backward()
    assert loss.item() == 0.0
    assert torch.count_nonzero(predicted.grad) == 0


def test_running_mean_equals_the_mean_of_everything_seen():
    batches = [torch.randn(n, 32, 7) for n in (5, 0, 3, 8)]
    running = RunningMean()
    for tokens in batches:
        mean = running.update(tokens)
    assert torch.allclose(mean, torch.cat(batches).mean(dim=0), atol=1e-5)
    assert torch.count_nonzero(RunningMean().update(torch.zeros(0, 32, 7))) == 0


def test_preprocessor_splits_current_and_future_frames():
    calls = []

    def inner(batch):
        calls.append(batch)
        out = {"eagle_pixel_values": batch["observation.images.front"], "eagle_input_ids": torch.zeros(1)}
        if "observation.state" in batch:
            out["state"] = batch["observation.state"]
        return out

    frames = torch.rand(3, 2, 3, 4, 4)
    batch = {
        "observation.images.front": frames.clone(),
        "observation.images.front_is_pad": torch.tensor([[False, False], [False, True], [False, False]]),
        "observation.state": torch.zeros(3, 9),
        "task": ["a", "b", "c"],
    }
    out = FuturePreprocessor(inner, ["observation.images.front"])(batch)
    assert torch.equal(out["eagle_pixel_values"], frames[:, 0])
    assert torch.equal(out["flare_eagle_pixel_values"], frames[:, 1])
    assert out["flare_valid"].tolist() == [True, False, True]
    assert calls[1]["task"] == ["a", "b", "c"] and "observation.state" not in calls[1]

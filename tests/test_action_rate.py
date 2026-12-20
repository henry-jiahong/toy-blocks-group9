"""Unit tests for scripts/action_rate.py (strided action targets and their interpolation)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from action_rate import interpolate_chunk, strided_action_indices  # noqa: E402


def test_indices_are_the_last_frame_of_each_window():
    assert strided_action_indices(16, 6) == [5 + 6 * i for i in range(16)]
    assert strided_action_indices(16, 6)[-1] == 95


def test_stride_one_keeps_every_frame():
    assert strided_action_indices(4, 1) == [0, 1, 2, 3]
    anchor = torch.zeros(2, 8)
    chunk = torch.randn(2, 5, 8)
    assert torch.equal(interpolate_chunk(anchor, chunk, 1), chunk)


@pytest.mark.parametrize("bad", [(0, 6), (16, 0)])
def test_indices_reject_non_positive_values(bad):
    with pytest.raises(ValueError):
        strided_action_indices(*bad)


def test_shape_and_targets_are_reached():
    anchor = torch.randn(3, 8)
    chunk = torch.randn(3, 8, 8)
    out = interpolate_chunk(anchor, chunk, 6)
    assert out.shape == (3, 48, 8)
    assert torch.equal(out[:, 5::6], chunk)


def test_linear_recording_is_reproduced_exactly():
    """Sampling a straight-line recording with the training rule and interpolating gives it back."""
    stride, horizon, first = 6, 16, 7
    velocity = torch.tensor([0.01, -0.02, 0.005])
    recording = torch.arange(200, dtype=torch.float64).unsqueeze(1) * velocity.double()
    offsets = strided_action_indices(horizon, stride)
    chunk = recording[[first + o for o in offsets]].unsqueeze(0)
    anchor = recording[first - 1].unsqueeze(0)
    out = interpolate_chunk(anchor, chunk, stride)
    assert torch.allclose(out[0], recording[first : first + horizon * stride])


def test_consecutive_chunks_join_without_a_jump():
    """Executing K targets and anchoring the next chunk on the last command keeps the line continuous."""
    stride, executed = 6, 8
    recording = torch.linspace(0.0, 1.0, 300, dtype=torch.float64).unsqueeze(1)
    out, anchor, frame = [], recording[0].unsqueeze(0), 1
    for _ in range(3):
        targets = recording[[frame + o for o in strided_action_indices(16, stride)]].unsqueeze(0)
        steps = interpolate_chunk(anchor, targets[:, :executed], stride)
        out.append(steps[0])
        anchor, frame = steps[:, -1], frame + executed * stride
    assert torch.allclose(torch.cat(out), recording[1 : 1 + 3 * executed * stride])


def test_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        interpolate_chunk(torch.zeros(2, 7), torch.zeros(2, 4, 8), 6)

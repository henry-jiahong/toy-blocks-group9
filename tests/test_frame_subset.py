"""Unit tests for scripts/frame_subset.py (which frames a plan lets the training sample)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from frame_subset import allowed_positions, load_plan  # noqa: E402


def test_whole_episodes_keep_every_frame_and_limited_ones_keep_their_stretch():
    episode = np.array([3, 3, 3, 3, 7, 7, 7, 7, 9, 9])
    frame = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1])
    assert allowed_positions(episode, frame, {7: (0, 1)}).tolist() == [0, 1, 2, 3, 4, 5, 8, 9]
    assert allowed_positions(episode, frame, {7: (1, 2)}).tolist() == [0, 1, 2, 3, 5, 6, 8, 9]
    assert allowed_positions(episode, frame, {}).tolist() == list(range(10))
    assert allowed_positions(episode, frame, {3: (0, 0), 9: (1, 1)}).tolist() == [0, 4, 5, 6, 7, 9]


def test_plan_is_read_with_integer_keys(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"episodes": [3, 7, 9], "frames": {"7": [300, 775]}}))
    assert load_plan(path) == ([3, 7, 9], {7: (300, 775)})


def test_plan_rejects_a_limit_for_an_episode_it_does_not_read(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"episodes": [3], "frames": {"7": [0, 775]}}))
    with pytest.raises(ValueError):
        load_plan(path)
    path.write_text(json.dumps({"episodes": [7], "frames": {"7": [800, 775]}}))
    with pytest.raises(ValueError):
        load_plan(path)

"""The randomized factors of an evaluation episode, and how to replace them in a variant.

A diagnostic variant is the public evaluation (eval/toy_blocks_collection_eval.py) with one or more of
its three randomized factors replaced:

    positions   where each block starts: its centre, the range around it, the minimum distance between
                blocks and how often a start that is too close is drawn again
    light       the intensity and color-temperature ranges of the scene light
    wording     how often the task text refers to the blocks by name or by color

Factor values are not typed in here. They are read from a shipped configuration: `evaluation()` returns
the factors of the public evaluation and `default_recording()` those of the default recording
configuration, so a change in either file is picked up.

`replace(cfg, positions=..., light=..., wording=...)` writes the given factors into a variant's
configuration and then checks that nothing else differs from the public evaluation. A variant therefore
cannot change the scene, the success term, the cameras or the episode length by accident.
`differences(cfg)` lists every field that differs (used by diag_eval/show.py).
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

from simulator.utils.domain_randomization import choose_object_references, randomize_light, reset_objects_apart

EVAL_FILE = Path(__file__).resolve().parents[1] / "eval" / "toy_blocks_collection_eval.py"
# The toy_blocks_*_wide_* variants (README.md): how far outside its recorded range a block may start, and
# how often a start closer than the minimum distance is drawn again. A wide range overlaps the places of
# the other blocks, and the 5 redraws of the shipped configurations then leave some blocks too close.
WIDE_MARGIN = 0.09
WIDE_MAX_RETRIES = 50
_EVAL_MODULE = "_physai_toy_blocks_collection_eval"


@dataclass(frozen=True)
class Positions:
    centres: dict[str, tuple[float, float]]  # block -> (x, y) of its start centre
    pose_ranges: dict[str, dict[str, tuple[float, float]]]  # block -> offset range per axis
    min_distance: float  # blocks closer than this are drawn again
    max_retries: int  # at most this often; after that the last draw is used


@dataclass(frozen=True)
class Light:
    intensity_range: tuple[float, float]
    color_temperature_range: tuple[float, float]


@dataclass(frozen=True)
class Wording:
    weights: dict[str, float]  # reference form ("name", "color") -> how often it is used


@dataclass(frozen=True)
class Factors:
    positions: Positions
    light: Light
    wording: Wording


def eval_cfg_class():
    """The configuration class of the public evaluation (the file is not in a package, so it is loaded by path)."""
    if _EVAL_MODULE not in sys.modules:
        spec = importlib.util.spec_from_file_location(_EVAL_MODULE, EVAL_FILE)
        module = importlib.util.module_from_spec(spec)
        sys.modules[_EVAL_MODULE] = module
        spec.loader.exec_module(module)
    return sys.modules[_EVAL_MODULE].ToyBlocksCollectionEvalEnvCfg


def _event(cfg, func) -> tuple[str, object]:
    """The name and term of the reset event that runs `func`."""
    found = [(name, term) for name, term in vars(cfg.events).items() if getattr(term, "func", None) is func]
    if len(found) != 1:
        raise ValueError(f"Expected one {func.__name__} event in {type(cfg).__name__}, found {len(found)}.")
    return found[0]


def read(cfg) -> Factors:
    """The factors of a configuration."""
    _, apart = _event(cfg, reset_objects_apart)
    _, light = _event(cfg, randomize_light)
    blocks = list(cfg.tracked_object_names)
    return Factors(
        positions=Positions(
            centres={name: tuple(getattr(cfg.scene, name).init_state.pos[:2]) for name in blocks},
            pose_ranges={name: dict(apart.params["pose_ranges"][name]) for name in blocks},
            min_distance=apart.params["min_distance"],
            max_retries=apart.params["max_retries"],
        ),
        light=Light(
            intensity_range=tuple(light.params["intensity_range"]),
            color_temperature_range=tuple(light.params["color_temperature_range"]),
        ),
        wording=Wording(weights=dict(cfg.reference_weights)),
    )


@functools.cache
def evaluation() -> Factors:
    """The factors of the public evaluation."""
    return read(eval_cfg_class()())


@functools.cache
def default_recording() -> Factors:
    """The factors of the default recording configuration."""
    from simulator.tasks.toy_blocks_collection.toy_blocks_collection_env_cfg import ToyBlocksCollectionEnvCfg

    return read(ToyBlocksCollectionEnvCfg())


def shift(positions: Positions, dx: float, dy: float) -> Positions:
    """The same positions with every block centre moved by (dx, dy) metres."""
    centres = {name: (x + dx, y + dy) for name, (x, y) in positions.centres.items()}
    return dataclasses.replace(positions, centres=centres)


def recorded_area() -> tuple[float, float, float, float]:
    """(x_min, y_min, x_max, y_max) of the table area in which a block starts in either shipped configuration."""
    xs, ys = [], []
    for positions in (evaluation().positions, default_recording().positions):
        for block, (x, y) in positions.centres.items():
            xs += [x + offset for offset in positions.pose_ranges[block]["x"]]
            ys += [y + offset for offset in positions.pose_ranges[block]["y"]]
    return min(xs), min(ys), max(xs), max(ys)


def widen(
    positions: Positions, block: str, margin: float, within: tuple[float, float, float, float] | None = None
) -> Positions:
    """The same positions with the start range of one block grown by `margin` metres on every side.

    `within` = (x_min, y_min, x_max, y_max) cuts the grown range off, so the block never starts outside that area.
    """
    x, y = positions.centres[block]
    grown = dict(positions.pose_ranges[block])
    for axis, centre, (low, high) in (("x", x, (0, 2)), ("y", y, (1, 3))):
        start, end = (offset + sign * margin for offset, sign in zip(grown[axis], (-1, 1)))
        if within is not None:
            start, end = max(start, within[low] - centre), min(end, within[high] - centre)
        grown[axis] = (round(start, 6), round(end, 6))
    return dataclasses.replace(positions, pose_ranges={**positions.pose_ranges, block: grown})


def wide(positions: Positions, *blocks: str) -> Positions:
    """The positions of a toy_blocks_*_wide_* variant: the listed blocks start anywhere within WIDE_MARGIN of
    their range, inside the recorded area; the other blocks keep their range."""
    for block in blocks:
        positions = widen(positions, block, WIDE_MARGIN, within=recorded_area())
    return dataclasses.replace(positions, max_retries=WIDE_MAX_RETRIES)


def _changed_paths(cfg, positions: bool, light: bool, wording: bool) -> list[str]:
    paths = []
    if positions:
        name, _ = _event(cfg, reset_objects_apart)
        paths += [f"scene.{block}.init_state.pos" for block in cfg.tracked_object_names]
        paths += [f"events.{name}.params.{key}" for key in ("pose_ranges", "min_distance", "max_retries")]
    if light:
        name, _ = _event(cfg, randomize_light)
        paths += [f"events.{name}.params.intensity_range", f"events.{name}.params.color_temperature_range"]
    if wording:
        name, _ = _event(cfg, choose_object_references)
        paths += ["reference_weights", f"events.{name}.params.weights"]
    return paths


def _flatten(value, prefix: str = "") -> dict[str, object]:
    if isinstance(value, dict):
        flat = {}
        for key, item in value.items():
            flat.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return flat
    return {prefix: value}


def differences(cfg) -> dict[str, tuple[object, object]]:
    """Every field in which `cfg` differs from the public evaluation: path -> (evaluation value, cfg value)."""
    ours, reference = _flatten(cfg.to_dict()), _flatten(eval_cfg_class()().to_dict())
    return {
        path: (reference.get(path), ours.get(path))
        for path in sorted(ours.keys() | reference.keys())
        if ours.get(path) != reference.get(path)
    }


def replace(cfg, *, positions: Positions | None = None, light: Light | None = None, wording: Wording | None = None) -> None:
    """Write the given factors into `cfg`, then check that nothing else differs from the public evaluation.

    Call it at the end of a variant's ``__post_init__``, after ``super().__post_init__()``.
    """
    if positions is not None:
        _, apart = _event(cfg, reset_objects_apart)
        for block, (x, y) in positions.centres.items():
            state = getattr(cfg.scene, block).init_state
            state.pos = (x, y, state.pos[2])
        apart.params["pose_ranges"] = {block: dict(ranges) for block, ranges in positions.pose_ranges.items()}
        apart.params["min_distance"] = positions.min_distance
        apart.params["max_retries"] = positions.max_retries
    if light is not None:
        _, term = _event(cfg, randomize_light)
        term.params["intensity_range"] = light.intensity_range
        term.params["color_temperature_range"] = light.color_temperature_range
    if wording is not None:
        _, term = _event(cfg, choose_object_references)
        cfg.reference_weights = dict(wording.weights)
        term.params["weights"] = cfg.reference_weights

    allowed = tuple(_changed_paths(cfg, positions is not None, light is not None, wording is not None))
    unexpected = [path for path in differences(cfg) if not path.startswith(allowed)]
    if unexpected:
        raise ValueError(
            f"{type(cfg).__name__} differs from the public evaluation outside its declared factors: {unexpected}"
        )

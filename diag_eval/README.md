# Diagnostic evaluation variants

Reported success rates always come from `eval/toy_blocks_collection_eval.py`. The files here are that
evaluation with one or more of its three randomized factors replaced, to find out which factor a failure
comes from. Run one with `scripts/rollout.py --task=diag_eval/<variant>.py`.

| Factor | What it is | Read from |
|---|---|---|
| positions | each block's start centre, the range around it, the minimum distance between blocks and how often a start that is too close is drawn again | block `init_state.pos` and the `reset_objects_apart` event |
| light | intensity and color-temperature ranges of the scene light | the `randomize_light` event |
| wording | how often the task text names the blocks by name or by color | `reference_weights` |

## Variants

| File | positions | light | wording |
|---|---|---|---|
| `toy_blocks_default_pos_eval_light.py` | default recording | evaluation | evaluation |
| `toy_blocks_eval_pos_wide_{green,blue,red}.py` | evaluation; one block starts anywhere within 9 cm of its range | evaluation | evaluation |

The default layout needs no file: `--task=HCIS-ToyBlocksCollection-SingleArm-v0` is the default
recording configuration (default recording for all three factors).

## The generalization-map set

The `wide` variants measure where on the table a policy still collects a block that starts outside the
range it was recorded in. `my_specs/object_pose.ttl` sets an area and a cell size per block; this is the
measurement those values should rest on.

- **One block at a time.** In `wide_green`, `wide_blue` and `wide_red` one block starts anywhere in its
  recorded range grown by `factors.WIDE_MARGIN` (9 cm) on every side, and the other two keep their recorded
  range. A failure then belongs to that block. The policy collects the blocks in a fixed order (bridge,
  cylinder, triangle), so when several blocks are moved, a failure at one hides what the later ones would do.
- **Every episode is one position.** One rollout samples all directions and distances at once. The result
  is the share of episodes in which the block ends in the box, against the distance from its start to the
  recorded range, and a map of the starts on the table.
- **Limit of the range.** The grown range is cut off at `factors.recorded_area()`, the part of the table in
  which a block starts in the default recording or the public evaluation (x 3.20–3.55 m, y 0.69–1.00 m).
  Outside it we have no demonstration that the arm can collect a block.
- **Blocks stay 8 cm apart**, as in the public evaluation: a start closer than that is drawn again. A wide
  range overlaps the places of the other blocks, so these variants allow 50 redraws instead of 5
  (`factors.WIDE_MAX_RETRIES`); with 5, some episodes would start with two blocks too close. In the
  evaluation layout the other two blocks leave the triangle almost only sideways positions.
- Light and wording are those of the public evaluation, keyed by episode index and seed.
- Reference without widening: the public evaluation. The variants are for a policy trained on the
  evaluation layout; `factors.wide(factors.default_recording().positions, ...)` gives the same for one
  trained on the default recording.

## How a variant is defined

`factors.py` reads the factor values from the two shipped configurations (`evaluation()`,
`default_recording()`), so no number is copied into this folder. A variant is a configuration class that
extends the public evaluation and calls `factors.replace(...)` with the factors it changes:

```python
@configclass
class MyVariantEnvCfg(factors.eval_cfg_class()):
    def __post_init__(self) -> None:
        super().__post_init__()
        factors.replace(self, positions=factors.shift(factors.evaluation().positions, 0.04, 0.0))
```

`replace` then compares the result with the public evaluation and raises an error if anything outside the
replaced factors differs (scene, success term, cameras, episode length, ...).

`python diag_eval/show.py` (simulator environment, about 10 s, no scene is built) lists for every variant
the fields that differ from the public evaluation.

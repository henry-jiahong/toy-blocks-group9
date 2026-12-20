# Our coverage requirements

These files are the input of the data-verification tool: `scripts/store.py verify` checks a dataset
against them, and `scripts/store.py compare` uses them to say which rollout episodes start inside the
data's coverage. They are not submitted on their own; the report describes their values and the reasons
(spec §6.4, item 4). The course ships the same files with `"TODO"` values in `specs/toy_blocks_collection/`,
which must stay unchanged, so the filled-in copies live here.

| File | Axis | Requirement |
|---|---|---|
| `object_pose.ttl` | object position | each block's start area in the public evaluation (centre ±3 cm), 3×3 cells, at least 3 episodes per cell |
| `image_augmentation.ttl` | lighting | the evaluation's intensity and color-temperature ranges, 3×3 cells, at least 3 per cell |
| `object_property.ttl` | reference by color | at least 30 episodes for each way of naming a block |
| `diag/object_pose_default_area.ttl` | object position | not a requirement: the default recording area, used with `compare` on rollouts in the default layout |

The reason for each value is written at the top of its file. In short: the areas are those of the public
evaluation because that is our measure of success, and 3×3 cells with a minimum of 3 is the finest grid
that a uniform 100-episode dataset meets reliably.

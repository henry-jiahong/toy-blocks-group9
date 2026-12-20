"""Diagnostic variant: the red block (the triangle) starts anywhere in a widened range around its
positions in the public evaluation; the other two blocks, the light and the wording as in the public evaluation.

Part of the generalization-map set (README.md): factors.wide() grows the recorded range by
factors.WIDE_MARGIN on every side and cuts it off at the table area in which blocks start in our recordings.
"""

import gymnasium as gym
from isaaclab.utils import configclass

import factors


@configclass
class ToyBlocksEvalPosWideRedEnvCfg(factors.eval_cfg_class()):
    def __post_init__(self) -> None:
        super().__post_init__()
        factors.replace(self, positions=factors.wide(factors.evaluation().positions, "red_block"))


TASK_ID = "Diag-ToyBlocksCollection-EvalPos-WideRed-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksEvalPosWideRedEnvCfg"},
)

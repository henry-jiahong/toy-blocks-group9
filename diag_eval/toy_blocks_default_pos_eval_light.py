"""Diagnostic variant: block positions of the default recording, everything else as in the public evaluation.

For a policy trained on the default recording, the positions are inside its data and only the light
range and the color wording are new. Comparing it with the default layout (rollout with
--task=HCIS-ToyBlocksCollection-SingleArm-v0) and with the public evaluation separates the effect of
the light and wording from the effect of the positions. Light and wording are keyed by episode index
and seed, so each episode has the light and wording of the same episode of the public evaluation.
"""

import gymnasium as gym
from isaaclab.utils import configclass

import factors


@configclass
class ToyBlocksDefaultPosEvalLightEnvCfg(factors.eval_cfg_class()):
    def __post_init__(self) -> None:
        super().__post_init__()
        factors.replace(self, positions=factors.default_recording().positions)


TASK_ID = "Diag-ToyBlocksCollection-DefaultPos-EvalLight-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksDefaultPosEvalLightEnvCfg"},
)

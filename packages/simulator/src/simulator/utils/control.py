"""Shared control settings for the Franka task family.

The joint damping is part of the *environment configuration*, not something a
control loop has to remember to write each step.  Every script that builds an
env through ``SingleArmFrankaTaskEnvCfg.use_joint_position_actions()`` (state
machine data generation, teleoperation, ``scripts/rollout.py``, and any
evaluation harness that reuses it) therefore runs with the same joint gains.
"""

# The Franka asset defaults to damping 4 (arm) / 100 (gripper).  All demonstrations
# were collected with damping 10 on every joint (the state machines used to write
# it at runtime), so that is the value policies are trained and evaluated under.
FRANKA_JOINT_DAMPING = 10.0


def set_franka_joint_damping(robot_cfg, damping: float = FRANKA_JOINT_DAMPING) -> None:
    """Set the damping of every actuator group (arm and gripper) of ``robot_cfg``.

    Replaces each actuator config by a copy instead of mutating it, so the shared
    ``FRANKA_PANDA_CFG`` module-level object is never modified.
    """
    for name, actuator in list(robot_cfg.actuators.items()):
        robot_cfg.actuators[name] = actuator.replace(damping=damping)

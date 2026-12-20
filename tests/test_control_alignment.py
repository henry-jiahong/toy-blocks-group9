"""Recording and rollout must run the same control settings.

The joint gains and the re-render on reset live in
``SingleArmFrankaTaskEnvCfg.use_joint_position_actions()``, which every script
(state-machine generation, teleoperation, rollout) calls.  A script or state
machine that writes gains at runtime again would make recording and evaluation
diverge silently, so these checks are static (the simulator is too heavy for a
unit test).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "packages" / "simulator" / "src" / "simulator"
TEMPLATE = SRC / "tasks" / "template" / "single_arm_franka_cfg.py"


def _load_control():
    import importlib.util

    spec = importlib.util.spec_from_file_location("control_under_test", SRC / "utils" / "control.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class _Actuator:
    damping: float
    stiffness: float

    def replace(self, **kwargs):
        return replace(self, **kwargs)


@dataclass
class _Robot:
    actuators: dict


def test_set_franka_joint_damping_covers_every_actuator_and_does_not_mutate_the_source() -> None:
    control = _load_control()
    shared = {"arm": _Actuator(4.0, 80.0), "hand": _Actuator(100.0, 2000.0)}
    robot = _Robot(actuators=dict(shared))

    control.set_franka_joint_damping(robot)

    assert {a.damping for a in robot.actuators.values()} == {control.FRANKA_JOINT_DAMPING} == {10.0}
    assert robot.actuators["arm"].stiffness == 80.0 and robot.actuators["hand"].stiffness == 2000.0
    assert shared["arm"].damping == 4.0 and shared["hand"].damping == 100.0


def test_template_applies_damping_and_rerender_in_use_joint_position_actions() -> None:
    tree = ast.parse(TEMPLATE.read_text())
    func = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "use_joint_position_actions"
    )
    body = ast.unparse(func)
    assert "set_franka_joint_damping(self.scene.robot" in body
    assert "self.num_rerenders_on_reset" in body


def test_no_runtime_gain_writes_outside_the_config() -> None:
    offenders = []
    for folder in (SRC, ROOT / "scripts", ROOT / "eval"):
        for path in folder.rglob("*.py"):
            if "write_joint_damping_to_sim" in path.read_text() or "write_joint_stiffness_to_sim" in path.read_text():
                offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"set gains in the actuator config (utils/control.py), not at runtime: {offenders}"


def test_every_script_builds_its_env_through_use_joint_position_actions() -> None:
    for script in ("scripts/rollout.py", "scripts/teleop.py", "scripts/datagen/generate.py"):
        text = (ROOT / script).read_text()
        assert "use_joint_position_actions()" in text or "use_teleop_device(" in text, script

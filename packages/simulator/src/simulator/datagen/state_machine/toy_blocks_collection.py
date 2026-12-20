"""State machine for the Franka toy-blocks-collection task."""

from __future__ import annotations

import math
import os

import torch
from isaaclab.utils.math import (
    axis_angle_from_quat,
    matrix_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
)

from leisaac.datagen.state_machine.base import StateMachineBase

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
_OBJECT_NAMES = ("green_block", "blue_block", "red_block")
_STORAGE_BOX_NAME = "storage_box"
_EE_BODY_NAME = "panda_hand"
_FRANKA_ARM_JOINT_NAMES = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)

_GRIPPER_OPEN = 1.0
_GRIPPER_CLOSE = -1.0

_MAX_CARTESIAN_DELTA = 0.018
_MAX_ROT_DELTA = 0.08
_IK_DLS_LAMBDA = 0.01

_HOVER_Z_OFFSET = 0.3
_GRASP_Z_OFFSET = 0.02
_LIFT_Z_OFFSET = 0.4
_RELEASE_Z_OFFSET = 0.15
_GRIPPER_DOWN_ROLL_W = math.pi
_GRIPPER_DOWN_PITCH_W = 0.0
_GRIPPER_DOWN_YAW_OFFSET_RANGE = (-0.15, 0.15)
# Grasp yaw bias (rad) on top of the object's world yaw, before the random
# jitter. π/2 because the gripper's fingers open along the EE local Y axis,
# 90° from the detected object +x heading. Per-USD orientation correction
# lives in env_cfg's ``per_object_yaw_offset``.
#_GRASP_YAW_OFFSET: float = math.pi / 2.0
_GRASP_YAW_OFFSET_PER_OBJECT: dict[str, float] = {
    "green_block": 0.378,
    "blue_block": math.pi / 2.0,
    "red_block": 0.0,
}
# Horizontal retreat (m) toward the robot base applied to approach + grasp
# targets. Stops the EE from overshooting the object when the IK budget is tight
# at the edge of the workspace. Per-object because thin / hollow USDs (Bridge,
# Triangle) can miss the grip if the fingers land off-centre.
_GRASP_RETREAT_PER_OBJECT: dict[str, float] = {
    "green_block": 0.0,
    "blue_block": 0.025,
    "red_block": 0.0,
}
# Per-object z target during the grasp (close) phase, relative to obj_pos_w.
# Setting it below ``_GRASP_Z_OFFSET`` lets the EE descend further while the
# fingers close (helps short / hollow shapes like Bridge); equal to it keeps
# the EE still while fingers close (helps wide cylinders like the Cylinder USD).
_GRASP_Z_AT_CLOSE_PER_OBJECT: dict[str, float] = {
    "green_block": 0.0,
    "blue_block": _GRASP_Z_OFFSET,
    "red_block": 0.0,
}
# Per-object world-frame xy nudge added to the grasp anchor. Use this when a
# specific USD's centre-of-mesh is offset from the tag-detected pose.
_GRASP_XY_OFFSET_PER_OBJECT: dict[str, tuple[float, float]] = {
    # Centre of the bridge's footprint at its start rotation (the task does not randomize block yaw).
    "green_block": (-0.005, 0.015),
    "blue_block": (-0.04, 0.015),
    "red_block": (0.0, 0.0),
}
# Per-object world-frame xy offset added to the storage box position when
# placing each object. Triangle layout so the three blocks land in clearly
# separated quadrants of the box rather than along the same line.
_DROP_XY_OFFSET_PER_OBJECT: dict[str, tuple[float, float]] = {
    "green_block": (-0.05, 0.04),
    "blue_block": (0.02, 0.0),
    "red_block": (0.03, 0.04),
}

_SUCCESS_X_RANGE = (-0.12, 0.12)
_SUCCESS_Y_RANGE = (-0.12, 0.12)
_SUCCESS_Z_RANGE = (-0.08, 0.08)

_FRANKA_REST_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -math.pi / 4.0,
    "panda_joint3": 0.0,
    "panda_joint4": -3.0 * math.pi / 4.0,
    "panda_joint5": 0.0,
    "panda_joint6": math.pi / 2.0,
    "panda_joint7": math.pi / 4.0,
    "panda_finger_joint1": 0.04,
    "panda_finger_joint2": 0.04,
}

# Per-object phase durations: hover, approach, grasp, lift, move_above_box, lower, release/retreat
_PHASE_DURATIONS_PER_OBJECT = (250, 100, 30, 100, 250, 50, 30)
_PHASES_PER_OBJECT = len(_PHASE_DURATIONS_PER_OBJECT)

# Phases that end as soon as the arm has arrived instead of running their full duration: moving above
# the object (0) and moving above the box (4). With fixed durations the arm reached these two targets
# early and stood still until the phase ended: for the second and third block it arrived after about
# 165 to 210 of the 250 steps. A policy that sees one image cannot tell how long it has already
# waited. The durations above stay as time limits. The other phases are still moving when they end.
_ARRIVAL_PHASES = (0, 4)
_ARRIVAL_POS_TOL = 0.01  # m, end effector to the phase target
_ARRIVAL_ROT_TOL = 0.1  # rad
_ARRIVAL_HOLD_STEPS = 3  # consecutive steps within both tolerances, in every environment

# Optional demonstrations of recovering from a bad first approach to the bridge, chosen with the
# environment variable TOY_BLOCKS_CORRECTION=recover (unset: the task as above; one environment per process).
# The arm first goes where a policy that missed the bridge ends up: down beside the bridge instead of over
# it. Episodes alternate between two such places:
#   near  1 to 4 cm from the grasp point, with the hand just above the bridge's top and the gripper open
#         (about to grasp, not aligned);
#   far   4 to 10 cm from it, with the fingers just above the table and the gripper closed (a grasp that
#         missed).
# The hand is also turned by 0.3 to 0.5 rad, either way. Then the recovery, which is what a training uses:
# straight up to above the bridge's top, over the grasp point while opening the gripper and turning back,
# and on with the unchanged phases (down, grasp, carry to the box). `episode_note` gives the steps at which
# the recovery starts and at which the bridge is released above the box.
_CORRECTION = os.environ.get("TOY_BLOCKS_CORRECTION", "")
_NEAR_M, _FAR_M = (0.01, 0.04), (0.04, 0.10)
_YAW_OFF_RAD = (0.3, 0.5)
# Heights of the hand above the grasp point. It is about 0.107 when the fingers close on the bridge and
# 0.31 when it hovers; from about 0.18 up the open fingers pass over the bridge.
_FAR_HAND_Z = 0.12
_NEAR_HAND_Z = (0.18, 0.21)
_CLEAR_HAND_Z = 0.20
_CORRECTION_DURATIONS = {"hover_off": 250, "descend_off": 120, "close_off": 30, "rise": 80, "realign": 100}
_CORRECTION_ARRIVAL_PHASES = ("hover_off", "descend_off", "rise", "realign")
# The approach phase (1) aims below what the arm can reach and relies on its 100 steps ending while the hand
# is about 0.13 above the grasp point, after a descent of 0.175 from the hover height. After a realign it
# starts lower, so it gets fewer steps; with all 100 it would press down and slide sideways.
_APPROACH_END_Z = 0.131
_APPROACH_M_PER_STEP = 0.00175


def _constant_gripper(num_envs: int, device: torch.device, value: float) -> torch.Tensor:
    return torch.full((num_envs, 1), value, device=device)


def _clamp_delta(delta: torch.Tensor, max_norm: float = _MAX_CARTESIAN_DELTA) -> torch.Tensor:
    norm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return delta * scale


def _shortest_quat(quat: torch.Tensor) -> torch.Tensor:
    return torch.where(quat[:, 0:1] < 0.0, -quat, quat)


def _retreat_xy_toward(
    target_pos_w: torch.Tensor,
    anchor_pos_w: torch.Tensor,
    distance: float,
) -> torch.Tensor:
    """Pull ``target_pos_w`` xy toward ``anchor_pos_w`` by ``distance`` metres."""
    out = target_pos_w.clone()
    delta_xy = out[:, :2] - anchor_pos_w[:, :2]
    norm = torch.linalg.norm(delta_xy, dim=-1, keepdim=True).clamp_min(1e-6)
    out[:, :2] -= distance * (delta_xy / norm)
    return out


def _yaw_from_quat_wxyz(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Yaw (rotation about world z) from a (w, x, y, z) quaternion."""
    w, x, y, z = quat_wxyz[:, 0], quat_wxyz[:, 1], quat_wxyz[:, 2], quat_wxyz[:, 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def _find_body_index(robot, body_name: str) -> int:
    if hasattr(robot, "find_bodies"):
        body_ids, _ = robot.find_bodies(body_name)
        if len(body_ids) > 0:
            return int(body_ids[0])

    body_names = getattr(robot.data, "body_names", None)
    if body_names is not None and body_name in body_names:
        return body_names.index(body_name)

    return -1


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class ToyBlocksCollectionStateMachine(StateMachineBase):
    """Scripted Franka policy for collecting toy blocks into a storage box.

    Picks up green_block, blue_block, and red_block sequentially and places
    each into the storage_box.  Each object goes through 7 phases:

    0. Move above object
    1. Approach down to object
    2. Close gripper to grasp
    3. Lift object upward
    4. Move above storage box
    5. Lower and release
    6. Retreat upward

    The action vector is ``[panda_joint1, ..., panda_joint7, gripper]``.
    """

    MAX_STEPS: int = len(_OBJECT_NAMES) * sum(_PHASE_DURATIONS_PER_OBJECT) + 100 + (
        sum(_CORRECTION_DURATIONS.values()) if _CORRECTION else 0
    )

    def __init__(self) -> None:
        self._step_count: int = 0
        self._episode_done: bool = False
        self._ee_body_idx: int = -1
        self._jacobi_body_idx: int = -1
        self._arm_joint_ids: list[int] = []
        self._jacobi_joint_ids: list[int] = []
        self._rest_joint_pos: torch.Tensor | None = None
        self._rest_ee_pos_w: torch.Tensor | None = None
        self._initial_ee_pos_w: torch.Tensor | None = None
        self._gripper_down_yaw_w: torch.Tensor | None = None
        self._gripper_down_yaw_offset_w: torch.Tensor | None = None
        self._current_object_idx: int = 0
        self._event: int = 0
        self._events_dt: list[int] = list(_PHASE_DURATIONS_PER_OBJECT) * len(_OBJECT_NAMES)
        self._arrived_steps: int = 0
        if _CORRECTION not in ("", "recover"):
            raise ValueError(f"TOY_BLOCKS_CORRECTION must be recover or unset, got {_CORRECTION!r}.")
        self._episodes: int = 0
        self._plan_events()

    # ------------------------------------------------------------------
    # StateMachineBase interface
    # ------------------------------------------------------------------

    def setup(self, env) -> None:
        robot = env.scene["robot"]
        self._ee_body_idx = _find_body_index(robot, _EE_BODY_NAME)
        joint_names = list(robot.data.joint_names)
        missing = [j for j in _FRANKA_ARM_JOINT_NAMES if j not in joint_names]
        if missing:
            raise ValueError(f"Missing Franka joints {missing} in {joint_names}")
        self._arm_joint_ids = [joint_names.index(j) for j in _FRANKA_ARM_JOINT_NAMES]

        if self._ee_body_idx < 0:
            raise ValueError(f"Could not find body '{_EE_BODY_NAME}' in Franka.")
        if robot.is_fixed_base:
            self._jacobi_body_idx = self._ee_body_idx - 1
            self._jacobi_joint_ids = self._arm_joint_ids
        else:
            self._jacobi_body_idx = self._ee_body_idx
            self._jacobi_joint_ids = [jid + 6 for jid in self._arm_joint_ids]

        self._rest_joint_pos = torch.zeros(env.num_envs, len(joint_names), device=env.device)
        for idx, name in enumerate(joint_names):
            if name in _FRANKA_REST_JOINT_POS:
                self._rest_joint_pos[:, idx] = _FRANKA_REST_JOINT_POS[name]

        robot.write_joint_state_to_sim(
            position=self._rest_joint_pos,
            velocity=torch.zeros_like(self._rest_joint_pos),
        )
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
        self._rest_ee_pos_w = self._ee_pos_w(robot).clone()

    def success_mask(self, env) -> torch.Tensor:
        """(num_envs,) bool: which envs completed the task."""
        storage_pos = env.scene[_STORAGE_BOX_NAME].data.root_pos_w - env.scene.env_origins
        done = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        for obj_name in _OBJECT_NAMES:
            obj_pos = env.scene[obj_name].data.root_pos_w - env.scene.env_origins
            done = torch.logical_and(done, obj_pos[:, 0] < storage_pos[:, 0] + _SUCCESS_X_RANGE[1])
            done = torch.logical_and(done, obj_pos[:, 0] > storage_pos[:, 0] + _SUCCESS_X_RANGE[0])
            done = torch.logical_and(done, obj_pos[:, 1] < storage_pos[:, 1] + _SUCCESS_Y_RANGE[1])
            done = torch.logical_and(done, obj_pos[:, 1] > storage_pos[:, 1] + _SUCCESS_Y_RANGE[0])
            done = torch.logical_and(done, obj_pos[:, 2] < storage_pos[:, 2] + _SUCCESS_Z_RANGE[1])
            done = torch.logical_and(done, obj_pos[:, 2] > storage_pos[:, 2] + _SUCCESS_Z_RANGE[0])
        return done

    def check_success(self, env) -> bool:
        """True when every env completed the task."""
        return bool(self.success_mask(env).all().item())

    def check_early_failure(self, env) -> bool:
        """True if any already-placed block is outside the box → episode must fail.

        Only objects the arm has fully finished (index < current) are tested, so
        a block still mid-air/settling is never falsely flagged. The last block
        is left to ``check_success`` at episode end.
        """
        n_placed = self._current_object_idx
        if n_placed == 0:
            return False
        storage = env.scene[_STORAGE_BOX_NAME].data.root_pos_w - env.scene.env_origins
        for obj_name in _OBJECT_NAMES[:n_placed]:
            p = env.scene[obj_name].data.root_pos_w - env.scene.env_origins
            inside = (
                (p[:, 0] < storage[:, 0] + _SUCCESS_X_RANGE[1])
                & (p[:, 0] > storage[:, 0] + _SUCCESS_X_RANGE[0])
                & (p[:, 1] < storage[:, 1] + _SUCCESS_Y_RANGE[1])
                & (p[:, 1] > storage[:, 1] + _SUCCESS_Y_RANGE[0])
                & (p[:, 2] < storage[:, 2] + _SUCCESS_Z_RANGE[1])
                & (p[:, 2] > storage[:, 2] + _SUCCESS_Z_RANGE[0])
            )
            if not bool(inside.all().item()):
                return True
        return False

    def pre_step(self, env) -> None:
        pass

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]

        device = env.device
        num_envs = env.num_envs

        obj_name = _OBJECT_NAMES[self._current_object_idx]
        obj_pos_w = env.scene[obj_name].data.root_pos_w.clone()
        obj_quat_w = env.scene[obj_name].data.root_quat_w.clone()
        box_pos_w = env.scene[_STORAGE_BOX_NAME].data.root_pos_w.clone()
        robot_root_pos_w = robot.data.root_pos_w.clone()

        if self._step_count == 0 and self._event == 0:
            self._initial_ee_pos_w = self._ee_pos_w(robot).clone()

        phase_in_cycle = self._events[self._event][1]

        target_quat_w = self._gripper_down_quat_w(
            obj_quat_w,
            num_envs,
            device,
            obj_quat_w.dtype,
            #yaw_offset=_GRASP_YAW_OFFSET,
            yaw_offset=_GRASP_YAW_OFFSET_PER_OBJECT.get(obj_name, 0.0)
        )

        grasp_anchor_w = _retreat_xy_toward(
            obj_pos_w,
            robot_root_pos_w,
            _GRASP_RETREAT_PER_OBJECT.get(obj_name, 0.0),
        )
        grasp_dx, grasp_dy = _GRASP_XY_OFFSET_PER_OBJECT.get(obj_name, (0.0, 0.0))
        grasp_anchor_w[:, 0] += grasp_dx
        grasp_anchor_w[:, 1] += grasp_dy

        if self._recover and self._current_object_idx == 0:
            if num_envs != 1:
                raise ValueError("TOY_BLOCKS_CORRECTION needs --num_envs 1.")
            self._track(obj_pos_w, grasp_anchor_w)

        drop_dx, drop_dy = _DROP_XY_OFFSET_PER_OBJECT.get(obj_name, (0.0, 0.0))
        drop_pos_w = box_pos_w.clone()
        drop_pos_w[:, 0] += drop_dx
        drop_pos_w[:, 1] += drop_dy

        if isinstance(phase_in_cycle, str):
            target_pos_w, gripper_cmd, arrival_pos_w = self._phase_recover(phase_in_cycle, obj_pos_w, grasp_anchor_w, device)
            if phase_in_cycle != "realign":  # the hand stays turned until it is over the grasp point
                turn = quat_from_euler_xyz(*(torch.full((1,), v, device=device) for v in (0.0, 0.0, self._yaw_off)))
                target_quat_w = quat_mul(turn, target_quat_w)
            self._note_arrival(robot, arrival_pos_w, target_quat_w)
        elif phase_in_cycle == 0:
            target_pos_w, gripper_cmd = self._phase_move_above_object(obj_pos_w, num_envs, device)
            # Arrival is measured against the hover point itself: for the first object the commanded
            # target is interpolated towards it and the end effector follows that closely.
            hover_pos_w = obj_pos_w.clone()
            hover_pos_w[:, 2] += _HOVER_Z_OFFSET
            self._note_arrival(robot, hover_pos_w, target_quat_w)
        elif phase_in_cycle == 1:
            target_pos_w, gripper_cmd = self._phase_approach_object(grasp_anchor_w, num_envs, device)
        elif phase_in_cycle == 2:
            target_pos_w, gripper_cmd = self._phase_grasp(
                grasp_anchor_w,
                num_envs,
                device,
                z_offset=_GRASP_Z_AT_CLOSE_PER_OBJECT.get(obj_name, 0.0),
            )
        elif phase_in_cycle == 3:
            target_pos_w, gripper_cmd = self._phase_lift(obj_pos_w, num_envs, device)
        elif phase_in_cycle == 4:
            target_pos_w, gripper_cmd = self._phase_move_above_box(drop_pos_w, num_envs, device)
            self._note_arrival(robot, target_pos_w, target_quat_w)
        elif phase_in_cycle == 5:
            target_pos_w, gripper_cmd = self._phase_lower_to_release(drop_pos_w, num_envs, device)
        else:
            target_pos_w, gripper_cmd = self._phase_retreat(drop_pos_w, num_envs, device)

        self._hand_w = self._ee_pos_w(robot).clone()
        return self._joint_position_franka_action(env, target_pos_w, target_quat_w, gripper_cmd)

    # ------------------------------------------------------------------
    # Phase helpers
    # ------------------------------------------------------------------

    def _phase_move_above_object(self, obj_pos_w, num_envs, device):
        target = obj_pos_w.clone()
        target[:, 2] += _HOVER_Z_OFFSET
        if self._initial_ee_pos_w is not None:
            denom = max(self._events_dt[self._event] - 1, 1)
            alpha = min(self._step_count / denom, 1.0)
            target = (1.0 - alpha) * self._initial_ee_pos_w + alpha * target
        return target, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    # ------------------------------------------------------------------
    # Recovery demonstrations (TOY_BLOCKS_CORRECTION=recover)
    # ------------------------------------------------------------------

    def _plan_events(self) -> None:
        """One episode's phases as (object, phase): 0..6 are the task's, names are the added ones."""
        self._events: list[tuple[int, int | str]] = [
            (obj, phase) for obj in range(len(_OBJECT_NAMES)) for phase in range(_PHASES_PER_OBJECT)
        ]
        self._recover = _CORRECTION == "recover"
        self._kind = ("near", "far")[self._episodes % 2]
        if self._recover:  # only a far episode closes the gripper down there, as a missed grasp does
            self._events[0:1] = [(0, name) for name in _CORRECTION_DURATIONS if name != "close_off" or self._kind == "far"]
        self._events_dt = [
            _CORRECTION_DURATIONS[phase] if isinstance(phase, str) else _PHASE_DURATIONS_PER_OBJECT[phase]
            for _, phase in self._events
        ]
        self._episode_steps = 0
        self._recover_step: int | None = None
        self._release_step: int | None = None
        self._offset_w: torch.Tensor | None = None
        self._low_z = 0.0
        self._yaw_off = 0.0
        self._bridge_start_w: torch.Tensor | None = None
        self._bridge_now_w: torch.Tensor | None = None
        self._bridge_at_recover_w: torch.Tensor | None = None
        self._anchor_w: torch.Tensor | None = None
        self._hand_w: torch.Tensor | None = None
        self._hand_at_recover_w: torch.Tensor | None = None
        self._anchor_at_recover_w: torch.Tensor | None = None

    def _track(self, obj_pos_w: torch.Tensor, grasp_anchor_w: torch.Tensor) -> None:
        """Draw this episode's place beside the bridge once, and follow the bridge and the grasp point."""
        if self._offset_w is None:
            low, high = _NEAR_M if self._kind == "near" else _FAR_M
            size = float(torch.empty(1).uniform_(low, high))
            angle = float(torch.empty(1).uniform_(0.0, 2.0 * math.pi))
            self._offset_w = torch.zeros_like(obj_pos_w)
            self._offset_w[0, 0], self._offset_w[0, 1] = size * math.cos(angle), size * math.sin(angle)
            self._low_z = float(torch.empty(1).uniform_(*_NEAR_HAND_Z)) if self._kind == "near" else _FAR_HAND_Z
            self._yaw_off = float(torch.empty(1).uniform_(*_YAW_OFF_RAD)) * (1.0 if torch.rand(1).item() < 0.5 else -1.0)
            self._bridge_start_w = obj_pos_w.clone()
        self._bridge_now_w = obj_pos_w.clone()
        self._anchor_w = grasp_anchor_w.clone()

    def _phase_recover(self, phase: str, obj_pos_w, grasp_anchor_w, device):
        """Target, gripper command and the point arrival is measured at, for the added phases."""
        if phase == "hover_off":
            target, gripper = self._phase_move_above_object(obj_pos_w + self._offset_w, 1, device)
            arrival = obj_pos_w + self._offset_w  # as in phase 0: the commanded target is interpolated
            arrival[:, 2] += _HOVER_Z_OFFSET
            return target, gripper, arrival
        if phase == "descend_off":
            target = grasp_anchor_w + self._offset_w
            target[:, 2] += self._low_z
            return target, _constant_gripper(1, device, _GRIPPER_OPEN), target
        if phase == "close_off":
            target = grasp_anchor_w + self._offset_w
            target[:, 2] += self._low_z
            return target, _constant_gripper(1, device, _GRIPPER_CLOSE), target
        if phase == "rise":
            target = grasp_anchor_w + self._offset_w
            target[:, 2] += max(_CLEAR_HAND_Z, self._low_z)
            return target, _constant_gripper(1, device, _GRIPPER_CLOSE if self._kind == "far" else _GRIPPER_OPEN), target
        target = grasp_anchor_w.clone()  # realign
        target[:, 2] += max(_CLEAR_HAND_Z, self._low_z)
        return target, _constant_gripper(1, device, _GRIPPER_OPEN), target

    @property
    def episode_note(self) -> dict | None:
        """This episode's recovery; None when TOY_BLOCKS_CORRECTION is unset."""
        if not self._recover:
            return None
        note = {"kind": self._kind, "recover_step": self._recover_step, "release_step": self._release_step}
        if self._offset_w is not None:
            note.update(
                offset_cm=[round(100 * v, 2) for v in self._offset_w[0, :2].tolist()],
                distance_cm=round(100 * float(torch.linalg.norm(self._offset_w[0, :2])), 2),
                hand_turn_rad=round(self._yaw_off, 3),
            )
        if self._hand_at_recover_w is not None and self._anchor_at_recover_w is not None:
            hand = self._hand_at_recover_w - self._anchor_at_recover_w  # where the recovery starts
            note["hand_above_grasp_point_cm"] = round(100 * float(hand[0, 2]), 1)
            note["hand_from_grasp_point_cm"] = round(100 * float(torch.linalg.norm(hand[0, :2])), 1)
        if self._bridge_at_recover_w is not None:
            note["bridge_moved_before_recovery_cm"] = round(
                100 * float(torch.linalg.norm((self._bridge_at_recover_w - self._bridge_start_w)[0, :2])), 2
            )
        return note

    def _phase_approach_object(self, obj_pos_w, num_envs, device):
        target = obj_pos_w.clone()
        target[:, 2] += _GRASP_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_grasp(self, obj_pos_w, num_envs, device, z_offset: float):
        target = obj_pos_w.clone()
        target[:, 2] += z_offset
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lift(self, obj_pos_w, num_envs, device):
        target = obj_pos_w.clone()
        target[:, 2] += _LIFT_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_move_above_box(self, box_pos_w, num_envs, device):
        target = box_pos_w.clone()
        target[:, 2] += _LIFT_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lower_to_release(self, box_pos_w, num_envs, device):
        target = box_pos_w.clone()
        target[:, 2] += _RELEASE_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_retreat(self, box_pos_w, num_envs, device):
        target = box_pos_w.clone()
        target[:, 2] += _LIFT_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    # ------------------------------------------------------------------
    # Timeline
    # ------------------------------------------------------------------

    def advance(self) -> None:
        if self._episode_done:
            return

        self._step_count += 1
        self._episode_steps += 1
        phase = self._events[self._event][1]
        arrived = (
            phase in _ARRIVAL_PHASES or phase in _CORRECTION_ARRIVAL_PHASES
        ) and self._arrived_steps >= _ARRIVAL_HOLD_STEPS
        if self._step_count < self._events_dt[self._event] and not arrived:
            return

        following = self._events[self._event + 1][1] if self._event + 1 < len(self._events) else None
        if self._recover and following == "rise":  # the recovery starts here
            self._recover_step = self._episode_steps
            self._bridge_at_recover_w = self._bridge_now_w
            self._hand_at_recover_w = self._hand_w
            self._anchor_at_recover_w = self._anchor_w
        if phase == "realign" and self._hand_w is not None:
            height = float((self._hand_w - self._anchor_w)[0, 2])
            self._events_dt[self._event + 1] = min(max(round((height - _APPROACH_END_Z) / _APPROACH_M_PER_STEP), 15), 100)
        if self._recover and self._events[self._event] == (0, 5):  # the bridge's release above the box follows
            self._release_step = self._episode_steps

        self._event += 1
        self._step_count = 0
        self._arrived_steps = 0

        if self._event >= len(self._events_dt):
            self._episode_done = True
            return

        new_obj_idx = self._events[self._event][0]
        if new_obj_idx != self._current_object_idx:
            self._current_object_idx = new_obj_idx
            self._initial_ee_pos_w = None
            self._gripper_down_yaw_w = None
            self._gripper_down_yaw_offset_w = None

    def reset(self) -> None:
        self._step_count = 0
        self._episode_done = False
        self._event = 0
        self._current_object_idx = 0
        self._arrived_steps = 0
        self._initial_ee_pos_w = None
        self._gripper_down_yaw_w = None
        self._gripper_down_yaw_offset_w = None
        self._episodes += 1
        self._plan_events()

    def _note_arrival(self, robot, target_pos_w: torch.Tensor, target_quat_w: torch.Tensor) -> None:
        """Count the consecutive steps in which every environment's end effector is at the phase target."""
        pos_error = torch.linalg.norm(target_pos_w - self._ee_pos_w(robot), dim=-1)
        rot_error = torch.linalg.norm(
            axis_angle_from_quat(_shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))), dim=-1
        )
        arrived = bool(((pos_error < _ARRIVAL_POS_TOL) & (rot_error < _ARRIVAL_ROT_TOL)).all().item())
        self._arrived_steps = self._arrived_steps + 1 if arrived else 0

    # ------------------------------------------------------------------
    # IK / control helpers (same as CupStackingStateMachine)
    # ------------------------------------------------------------------

    def _ee_pos_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_pos_w[:, body_idx, :]

    def _ee_quat_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_quat_w[:, body_idx, :]

    def _joint_position_franka_action(
        self,
        env,
        target_pos_w: torch.Tensor,
        target_quat_w: torch.Tensor,
        gripper_cmd: torch.Tensor,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        root_pos_w = robot.data.root_pos_w
        root_quat_w = robot.data.root_quat_w
        root_quat_inv = quat_inv(root_quat_w)

        target_pos_root = quat_apply(root_quat_inv, target_pos_w - root_pos_w)
        ee_pos_root = quat_apply(root_quat_inv, self._ee_pos_w(robot) - root_pos_w)
        delta_pos_root = _clamp_delta(target_pos_root - ee_pos_root)

        delta_quat_w = _shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))
        delta_rot_w = axis_angle_from_quat(delta_quat_w)
        delta_rot_root = _clamp_delta(quat_apply(root_quat_inv, delta_rot_w), _MAX_ROT_DELTA)

        pose_delta_root = torch.cat([delta_pos_root, delta_rot_root], dim=-1)
        joint_pos_target = self._arm_joint_pos(robot) + self._compute_delta_joint_pos(
            pose_delta_root, self._ee_jacobian_root(robot)
        )
        joint_pos_target = self._clamp_arm_joint_pos(robot, joint_pos_target)
        return torch.cat([joint_pos_target, gripper_cmd], dim=-1)

    def _arm_joint_pos(self, robot) -> torch.Tensor:
        if not self._arm_joint_ids:
            raise RuntimeError("setup() must run before requesting actions.")
        return robot.data.joint_pos[:, self._arm_joint_ids]

    def _ee_jacobian_root(self, robot) -> torch.Tensor:
        if self._jacobi_body_idx < 0 or not self._jacobi_joint_ids:
            raise RuntimeError("setup() must run before requesting actions.")

        jacobian = robot.root_physx_view.get_jacobians()[
            :, self._jacobi_body_idx, :, self._jacobi_joint_ids
        ].clone()
        root_rot_matrix = matrix_from_quat(quat_inv(robot.data.root_quat_w))
        jacobian[:, :3, :] = torch.bmm(root_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(root_rot_matrix, jacobian[:, 3:, :])
        return jacobian

    def _compute_delta_joint_pos(self, pose_delta: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
        jacobian_t = torch.transpose(jacobian, dim0=1, dim1=2)
        lambda_matrix = (_IK_DLS_LAMBDA**2) * torch.eye(
            jacobian.shape[1], device=jacobian.device, dtype=jacobian.dtype
        )
        delta_joint_pos = (
            jacobian_t @ torch.inverse(jacobian @ jacobian_t + lambda_matrix) @ pose_delta.unsqueeze(-1)
        )
        return delta_joint_pos.squeeze(-1)

    def _clamp_arm_joint_pos(self, robot, joint_pos: torch.Tensor) -> torch.Tensor:
        joint_pos_limits = getattr(robot.data, "soft_joint_pos_limits", None)
        if joint_pos_limits is None:
            joint_pos_limits = getattr(robot.data, "joint_pos_limits", None)
        if joint_pos_limits is None:
            return joint_pos
        arm_joint_pos_limits = joint_pos_limits[:, self._arm_joint_ids, :]
        return torch.clamp(joint_pos, arm_joint_pos_limits[..., 0], arm_joint_pos_limits[..., 1])

    def _gripper_down_quat_w(
        self,
        obj_quat_w: torch.Tensor,
        num_envs: int,
        device: torch.device,
        dtype: torch.dtype,
        yaw_offset: float = 0.0,
    ) -> torch.Tensor:
        if self._gripper_down_yaw_w is None or self._gripper_down_yaw_w.shape[0] != num_envs:
            base_yaw = _yaw_from_quat_wxyz(obj_quat_w).to(device=device, dtype=dtype)
            self._gripper_down_yaw_offset_w = torch.empty(num_envs, device=device, dtype=dtype).uniform_(
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[0],
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[1],
            )
            self._gripper_down_yaw_w = (
                base_yaw + yaw_offset + self._gripper_down_yaw_offset_w
            ).clone()

        roll = torch.full((num_envs,), _GRIPPER_DOWN_ROLL_W, device=device, dtype=dtype)
        pitch = torch.full((num_envs,), _GRIPPER_DOWN_PITCH_W, device=device, dtype=dtype)
        yaw = self._gripper_down_yaw_w.to(device=device, dtype=dtype)
        return quat_from_euler_xyz(roll, pitch, yaw)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_episode_done(self) -> bool:
        return self._episode_done

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def task_object_names(self) -> tuple[str, ...]:
        return _OBJECT_NAMES + (_STORAGE_BOX_NAME,)

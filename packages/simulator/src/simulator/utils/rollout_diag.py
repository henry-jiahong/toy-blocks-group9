"""Optional per-episode diagnostics of a rollout (``scripts/rollout.py --diag_dir <dir>``).

The rollout log records only whether an episode succeeded. This writer adds what is needed to see how
an episode failed, without changing the log or the evaluation:

- ``<dir>/meta.json``: the rollout log this belongs to and the settings used.
- ``<dir>/episodes.jsonl``: one line per episode with the number of control steps, each tracked
  object's start and end position, whether it ended inside the storage box and when it first got there,
  and how much the arm joints moved in the last seconds (close to zero means the arm stood still).
- ``<dir>/frames/``: the last front-camera image of every episode, and for the first episodes one image
  every few seconds (``strip_episodes`` and ``strip_period_s``; 0.2 s gives enough frames for a video).
  ``extra_cameras`` saves the same moments of other cameras as ``ep<i>_<time>_<camera>.jpg``.

Isaac Lab resets an environment in the same step in which it terminates, so the state is read before
every step and an episode's end state is the one seen before its last step.
"""

from __future__ import annotations

import json
import os

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse
from PIL import Image


class RolloutDiagnostics:
    def __init__(
        self,
        directory: str,
        env,
        env_cfg,
        meta: dict,
        camera: str = "front",
        strip_episodes: int = 8,
        strip_period_s: float = 5.0,
        still_window_s: float = 5.0,
        extra_cameras: tuple[str, ...] = (),
    ):
        self.directory = directory
        self.frames_dir = os.path.join(directory, "frames")
        os.makedirs(self.frames_dir, exist_ok=True)
        self.env = env
        self.camera = camera
        self.extra_cameras = tuple(extra_cameras)
        self.objects = list(getattr(env_cfg, "tracked_object_names", []))
        self.strip_episodes = strip_episodes
        step_hz = round(1.0 / env.step_dt)
        self.step_hz = step_hz
        self.strip_period = max(round(strip_period_s * step_hz), 1)
        self.window = max(int(still_window_s * step_hz), 1)
        self.still_window_s = still_window_s
        self.box = self._storage_box(env)
        meta = dict(meta, objects=self.objects, camera=camera, step_hz=step_hz, still_window_s=still_window_s,
                    in_box_check=self.box is not None)
        with open(os.path.join(directory, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        self._file = open(os.path.join(directory, "episodes.jsonl"), "w")

    @staticmethod
    def _storage_box(env):
        """(box name, x/y/z ranges) of a success term that checks objects against a storage box, else None."""
        success = getattr(env.cfg.terminations, "success", None)
        params = getattr(success, "params", None) or {}
        box_cfg = params.get("storage_box_cfg")
        ranges = [params.get(key) for key in ("x_range", "y_range", "z_range")]
        if not isinstance(box_cfg, SceneEntityCfg) or any(r is None for r in ranges):
            return None
        return box_cfg.name, ranges

    def _object_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions (num_envs, objects, 3) relative to each env origin, and in-box flags (num_envs, objects)."""
        scene = self.env.scene
        world = torch.stack([scene[name].data.root_pos_w for name in self.objects], dim=1)
        positions = world - scene.env_origins.unsqueeze(1)
        in_box = torch.zeros(world.shape[:2], dtype=torch.bool, device=world.device)
        if self.box is not None:
            name, ranges = self.box
            box = scene[name]
            inside = torch.ones_like(in_box)
            for i in range(len(self.objects)):
                offset = quat_apply_inverse(box.data.root_quat_w, world[:, i] - box.data.root_pos_w)
                for axis, (low, high) in enumerate(ranges):
                    inside[:, i] &= (offset[:, axis] > low) & (offset[:, axis] < high)
            in_box = inside
        return positions, in_box

    def start_round(self, episode_start: int, batch: int) -> None:
        self.episode_start, self.batch = episode_start, batch
        self.step = 0
        self.steps = None  # set on the first observe(), when tensor shapes are known

    def observe(self, obs: dict, done_mask: torch.Tensor) -> None:
        """Record the state before a step. ``done_mask`` marks envs whose episode has already ended."""
        positions, in_box = self._object_state()
        joints = obs["joint_pos"][:, :7]
        if self.steps is None:
            num_envs = positions.shape[0]
            self.steps = torch.zeros(num_envs, dtype=torch.long, device=positions.device)
            self.start = positions.clone()
            self.end = positions.clone()
            self.in_box = in_box.clone()
            self.first_in_box = torch.full(in_box.shape, -1, dtype=torch.long, device=positions.device)
            self.joint_history = joints.unsqueeze(0).repeat(self.window, 1, 1)
            self.last_frame = obs[self.camera].clone() if self.camera in obs else None
        active = ~done_mask
        self.steps[active] = self.step + 1
        self.end[active] = positions[active]
        self.in_box[active] = in_box[active]
        newly_in = active.unsqueeze(1) & in_box & (self.first_in_box < 0)
        self.first_in_box[newly_in] = self.step
        self.joint_history[self.step % self.window, active] = joints[active]
        if self.last_frame is not None:
            self.last_frame[active] = obs[self.camera][active]
            if self.step % self.strip_period == 0:
                for e in range(self.batch):
                    episode = self.episode_start + e
                    if episode < self.strip_episodes and bool(active[e]):
                        self._save_frame(obs[self.camera][e], f"ep{episode:03d}_{self._stamp()}.jpg")
                        for camera in self.extra_cameras:
                            if camera in obs:
                                self._save_frame(obs[camera][e], f"ep{episode:03d}_{self._stamp()}_{camera}.jpg")
        self.step += 1

    def _stamp(self) -> str:
        """Frame name part: the second (t05s) when frames are whole seconds apart, else the step (step0300)."""
        if self.strip_period % self.step_hz == 0:
            return f"t{self.step // self.step_hz:02d}s"
        return f"step{self.step:04d}"

    def _save_frame(self, image: torch.Tensor, name: str) -> None:
        array = image.detach().to(torch.uint8).cpu().numpy()
        Image.fromarray(array[..., :3]).save(os.path.join(self.frames_dir, name), quality=85)

    def finish_round(self, statuses: list[str]) -> None:
        if self.steps is None:
            return
        joint_range = (self.joint_history.max(dim=0).values - self.joint_history.min(dim=0).values).max(dim=1).values
        for e, status in enumerate(statuses[: self.batch]):
            episode = self.episode_start + e
            steps = int(self.steps[e])
            objects = {}
            for i, name in enumerate(self.objects):
                # A succeeded episode ended in the step after the last observed state, with every object in the box.
                inside = True if status == "succeeded" and self.box is not None else bool(self.in_box[e, i])
                first = int(self.first_in_box[e, i])
                if inside and first < 0:
                    first = steps
                moved = float(torch.linalg.norm(self.end[e, i, :2] - self.start[e, i, :2]))
                objects[name] = {
                    "in_box": inside,
                    "first_in_box_step": first if first >= 0 else None,
                    "start": [round(v, 4) for v in self.start[e, i].tolist()],
                    "end": [round(v, 4) for v in self.end[e, i].tolist()],
                    "moved_xy": round(moved, 4),
                }
            line = {
                "episode": episode,
                "status": status,
                "steps": steps,
                "objects_in_box": sum(o["in_box"] for o in objects.values()) if self.box is not None else None,
                "objects": objects,
                "arm_joint_range_last_window": round(float(joint_range[e]), 5),
            }
            self._file.write(json.dumps(line) + "\n")
            if self.last_frame is not None:
                self._save_frame(self.last_frame[e], f"ep{episode:03d}_final.jpg")
        self._file.flush()

    def close(self) -> None:
        self._file.close()

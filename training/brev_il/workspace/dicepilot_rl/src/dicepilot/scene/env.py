"""30 Hz task wrapper around DicePilotScene: reset with a sampled Level 1 / Level 2 task, observations in the
dataset's format, LeRobot-unit actions, physical success check. Used by the demo collector and meant for closed-loop
policy evaluation (import after Kit has started).

    env = DicePilotEnv(scene, seed=0)
    tasks = env.reset(level=1)                 # one task per env; env.instructions[e]["text"] is the prompt
    obs = env.observe()                        # {"state": (N, 6) LeRobot units, "images": {cam: (N, H, W, 3) uint8}}
    env.step(action)                           # (N, 6) LeRobot units -> one control period (1/30 s)
    report = env.check(e)                      # {"success": bool, ...}
"""
from __future__ import annotations

import collections

import numpy as np
import torch

from ..data.units import lerobot_to_rad, rad_to_lerobot
from ..prompts import InstructionSampler
from ..tasks import Task, check_success, park_z, sample_pose_task, sample_task
from .faces import quat_for_top, slot_faces
from .lab_scene import DicePilotScene

SIDE_CAM_DZ_MAX = 0.006   # m: highest upward mount offset of the side camera (see reset)


class DicePilotEnv:
    def __init__(self, scene: DicePilotScene, seed=0, lang="en", prompt_split="train", randomize=True, settle_s=0.4):
        self.S, self.spec, self.n, self.m = scene, scene.spec, scene.n, scene.m
        self.rng = np.random.default_rng(seed)
        self.prompts = InstructionSampler()
        self.lang, self.prompt_split, self.randomize = lang, prompt_split, randomize
        self.settle_ticks = max(1, int(round(settle_s * self.spec.physics.control_hz)))
        self.tasks: list[Task | None] = [None] * self.n
        self.layouts = [None] * self.n
        self.instructions = [None] * self.n
        self.dr = [dict() for _ in range(self.n)]
        self.pos0 = np.zeros((self.n, self.m, 3))
        self.quat0 = np.zeros((self.n, self.m, 4))
        w = int(round(0.5 * self.spec.physics.control_hz))
        self._speed = collections.deque(maxlen=w)       # last 0.5 s of per-env max die speeds

    # ------------------------------------------------------------------ reset
    def _lang(self):
        return self.lang if self.lang != "mix" else ("en" if self.rng.random() < 0.5 else "zh")

    def sample(self, level, target=None, scenario=None, n_present=None):
        if level == 3:
            task, layout = sample_pose_task(self.spec, self.rng, scenario, self.m, n_present=n_present)
        else:
            task, layout = sample_task(self.spec, self.rng, level, self.m, target=target)
        return task, layout, self.prompts.sample(task, self.rng, self._lang(), self.prompt_split)

    def present(self, e):
        """indices of the dice on the mat in env e (the others are parked off the mat)."""
        t = self.tasks[e]
        return list(range(self.m)) if t is None or t.present is None else list(t.present)

    def set_goal_face(self, e, face):
        """change env e's Level 2 goal (before the episode starts) and draw a new instruction for it."""
        self.tasks[e].goal_face = int(face)
        self.instructions[e] = self.prompts.sample(self.tasks[e], self.rng, self._lang(), self.prompt_split)

    def reset(self, level=1, env_ids=None, samples=None, home_noise_rad=0.03, dr_values=None, scenario=None,
              n_present=None):
        """New task + layout for the listed envs (all by default): robot to home (+ small joint noise), dice to the
        sampled poses, per-episode randomisation (light exposure, side / top camera mount tolerance, die mass and
        friction), then a short settle. samples: optional {env: (task, layout, instruction)} to replay.
        dr_values: optional {env: randomisation record} (the "randomisation" dict of episodes.jsonl / attempts.jsonl);
        its values are applied instead of new draws, keys that are missing keep the scene's current setting.
        level 3: scenario (S0 S1 S2 S4 S5 S6) and n_present (dice on the mat) for the new tasks."""
        ids = list(range(self.n)) if env_ids is None else [int(e) for e in env_ids]
        S, spec = self.S, self.spec
        home = np.asarray(spec.robot.home_q, float)
        for e in ids:
            task, layout, ins = samples[e] if samples and e in samples else \
                self.sample(level, scenario=scenario, n_present=n_present)
            self.tasks[e], self.layouts[e], self.instructions[e] = task, layout, ins
            on = self.present(e)
            pos = np.array([[x, y, (spec.die_rest_z if k in on else park_z(spec)) + 0.0005]
                            for k, (x, y, _, _) in enumerate(layout)])
            quat = np.array([quat_for_top(top, yaw) for _, _, yaw, top in layout])
            S.set_dice(pos[None], quat[None], env_ids=[e])
            q0 = home.copy()
            dr = {"home_noise_rad": [0.0] * 5}
            fixed = dr_values.get(e) if dr_values else None
            if fixed is not None:
                dq = np.asarray(fixed.get("home_noise_rad", [0.0] * 5), float)
                q0[:5] += dq
                dr["home_noise_rad"] = [round(float(v), 4) for v in dq]
                if S.lightbox and "light_exposure" in fixed:
                    S.set_light_exposure([e], float(fixed["light_exposure"]))
                    dr["light_exposure"] = fixed["light_exposure"]
                for cam in ("side", "top"):
                    if cam in S.cam_names and f"{cam}_cam_dpos_m" in fixed:
                        S.set_camera_offset(cam, e, fixed[f"{cam}_cam_dpos_m"], fixed[f"{cam}_cam_drpy_deg"])
                        dr[f"{cam}_cam_dpos_m"] = fixed[f"{cam}_cam_dpos_m"]
                        dr[f"{cam}_cam_drpy_deg"] = fixed[f"{cam}_cam_drpy_deg"]
                if "die_physics" in fixed:
                    p = fixed["die_physics"]
                    dr["die_physics"] = S.set_die_physics(e, mass=p["mass"], mu_s=p["mu_s"], mu_k=p["mu_k"])
            elif self.randomize:
                dq = self.rng.uniform(-home_noise_rad, home_noise_rad, 5)
                q0[:5] += dq
                dr["home_noise_rad"] = [round(float(v), 4) for v in dq]
                if S.lightbox:
                    ex = float(self.rng.uniform(*spec.lightbox.light_exposure_range))
                    S.set_light_exposure([e], ex)
                    dr["light_exposure"] = round(ex, 3)
                for cam, (dp, da) in (("side", (0.015, 2.0)), ("top", (0.010, 1.5))):
                    if cam in S.cam_names:
                        dpos = self.rng.uniform(-dp, dp, 3)
                        if cam == "side":
                            # about 1 cm up puts the side camera inside the D455 housing of the lightbox mount and
                            # its own lens ring covers half the image (9 of 252 v1 / smoke episodes, all with
                            # dz >= +0.0099; none of 213 below that). Map dz onto (-dp, SIDE_CAM_DZ_MAX) without an
                            # extra draw, so the random stream stays as it was.
                            dpos[2] = -dp + (dpos[2] + dp) * (dp + SIDE_CAM_DZ_MAX) / (2 * dp)
                        drpy = self.rng.uniform(-da, da, 3)
                        S.set_camera_offset(cam, e, dpos, drpy)
                        dr[f"{cam}_cam_dpos_m"] = [round(float(v), 4) for v in dpos]
                        dr[f"{cam}_cam_drpy_deg"] = [round(float(v), 3) for v in drpy]
                base = spec.dice.materials[S.materials[e]]
                dr["die_physics"] = S.set_die_physics(
                    e, mass=base.mass * float(self.rng.uniform(1 - spec.dice.mass_jitter, 1 + spec.dice.mass_jitter)),
                    mu_s=base.mu_s * float(self.rng.uniform(0.8, 1.2)), mu_k=base.mu_k * float(self.rng.uniform(0.8, 1.2)))
            dr["material"] = S.materials[e]
            self.dr[e] = dr
            S.teleport_robot(q0, env_ids=[e])
        for _ in range(self.settle_ticks):
            S.tick(render=False)
        S.tick(render=bool(S.cam_names))
        if S.cam_names:
            S.render(30)            # let the renderer's temporal history settle after the teleports / light change
        p, q = S.die_pos().cpu().numpy(), S.die_quat().cpu().numpy()
        for e in ids:
            self.pos0[e], self.quat0[e] = p[e], q[e]
        self._speed.clear()
        return [self.tasks[e] for e in ids]

    # ------------------------------------------------------------------ observe / act
    def observe(self, images=True):
        S = self.S
        q = S.q().cpu().numpy()
        p, dq = S.die_pos().cpu().numpy(), S.die_quat().cpu().numpy()
        faces = np.array([[slot_faces(dq[e, k]) for k in range(self.m)] for e in range(self.n)], np.int64)
        p, dq = p.astype(np.float32), dq.astype(np.float32)
        for e in range(self.n):         # parked dice are absent: zeros, as for die slots the scene does not have
            off = [k for k in range(self.m) if k not in self.present(e)]
            p[e, off], dq[e, off], faces[e, off] = 0.0, 0.0, 0
        obs = {"state": rad_to_lerobot(q), "state_rad": q.astype(np.float32), "dice_pos": p, "dice_quat": dq,
               "ee_pos": S.grip_point().cpu().numpy().astype(np.float32), "dice_faces": faces}
        if images and S.cam_names:
            obs["images"] = {c: S.grab(c) for c in S.cam_names}
        return obs

    def step_rad(self, q6):
        """one control period with joint targets in radians (N, 6)."""
        self.S.tick(torch.as_tensor(np.asarray(q6), dtype=torch.float32), render=bool(self.S.cam_names))
        v = self.S.die_vel().norm(dim=-1).cpu().numpy()
        w = self.S.die_ang_vel().norm(dim=-1).cpu().numpy()
        self._speed.append((v, w))

    def step(self, action):
        """one control period with an action in LeRobot units (N, 6)."""
        self.step_rad(lerobot_to_rad(action))

    # ------------------------------------------------------------------ success
    def check(self, e):
        """physical acceptance of env e's task from the current state (speeds: worst over the last 0.5 s)."""
        S, task = self.S, self.tasks[e]
        p, q = S.die_pos().cpu().numpy()[e], S.die_quat().cpu().numpy()[e]
        if self._speed:
            v = max(float(s[0][e].max()) for s in self._speed)
            w = max(float(s[1][e].max()) for s in self._speed)
        else:
            v = w = float("inf")
        grip = S.grip_point().cpu().numpy()[e]
        jaw = float(S.q()[e, 5])
        grip_dist = float(np.linalg.norm(grip - p[task.target])) if task.target >= 0 else float("inf")
        return check_success(self.spec, task, p, q, self.pos0[e], self.quat0[e], v, w, grip_dist, jaw)

"""The Isaac scene behind the loop's backend interface (dicepilot.runtime.loop_runner). Import only after Isaac Lab's
AppLauncher has started (it imports dicepilot.scene.lab_scene). One env, side + wrist cameras, wooden dice, no domain
randomisation beyond each frozen task's own values (as scripts/archive/run_loop_sim_v1.py)."""
from __future__ import annotations

import numpy as np

from ..data.units import rad_to_lerobot
from ..planning import loop as L
from ..scene.env import DicePilotEnv
from ..scene.faces import top_face, yaw_of_die
from ..scene.lab_scene import DicePilotScene


def wrap90(a):
    return (a + 45.0) % 90.0 - 45.0


class SimBackend:
    name = "sim"

    def __init__(self, spec, device="cpu"):
        self.spec = spec
        self.scene = DicePilotScene(spec, num_envs=1, n_dice=5, cams=["side", "wrist"], device=device, materials=["wood"])
        self.env = DicePilotEnv(self.scene, seed=0, randomize=False)
        self.colours = [spec.dice.colours[k % len(spec.dice.colours)] for k in range(self.scene.m)]
        self.hz = spec.physics.control_hz

    # ---------------------------------------------------------------------------------------------- motion
    def q_cmd(self):
        return self.scene.q_target.cpu().numpy().astype(np.float64).reshape(6)

    def joints(self):
        return rad_to_lerobot(self.env.S.q().cpu().numpy())[0]

    def observe(self, images=True):
        o = self.env.observe()                  # always with images: keeps the renderer in step, as before
        out = {"state": o["state"][0]}
        if "images" in o:
            out["images"] = {c: v[0] for c, v in o["images"].items()}
        return out

    def step_rad(self, q6):
        self.env.step_rad(np.asarray(q6, np.float64).reshape(1, 6))

    def step(self, a):
        self.env.step(np.asarray(a, np.float32).reshape(1, 6))

    def settle(self, q6):
        return None

    def side_camera(self):
        ci = self.scene.camera_info("side")
        return np.asarray(ci["K"]), np.asarray(ci["T_env_cam_opengl"])

    # ---------------------------------------------------------------------------------------------- task
    def reset_task(self, tk):
        from .loop_runner import task_from
        task = task_from(tk["task"])
        self.env.reset(task.level, samples={0: (task, tk["layout"], {"text": tk["instruction"]})},
                       dr_values={0: tk["randomisation"]})

    def truth(self):
        """the dice on the mat; "k" = the simulated die's index"""
        P, Q = self.scene.die_pos().cpu().numpy()[0], self.scene.die_quat().cpu().numpy()[0]
        mat = self.spec.mat
        return [{"colour": self.colours[k], "top": int(top_face(Q[k])[0]), "x": float(P[k, 0]), "y": float(P[k, 1]),
                 "z": float(P[k, 2]), "yaw": float(wrap90(yaw_of_die(Q[k]))), "quat": Q[k].astype(float).tolist(), "k": k}
                for k in range(self.scene.m)
                if mat.x_range[0] < P[k, 0] < mat.x_range[1] and mat.y_range[0] < P[k, 1] < mat.y_range[1]]

    def check(self, tk, ctx):
        return self.env.check(0)

    def ask(self, question, tk):
        return L.canonical(tk["task"])                  # the simulated user's plain restatement

    def close(self):
        return None

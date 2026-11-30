"""LeRobot dataset writer for DicePilot demonstrations (needs `lerobot`; runs inside the sim container).

One dataset serves both phases of the proposal:
  Phase 1 (text-conditioned Diffusion Policy / ACT): observation.images.*, observation.state, action, task
  Phase 2 (spatial-reasoning VLA): the same plus privileged.* (true die poses, the six face numbers of every
          die) and annotation.* (level, target, goal face, phase, skill, subtask) as per-frame supervision

Per frame (30 Hz; frame t = what the robot saw before action t was applied):
  observation.state        (6,)  measured joints, LeRobot SO-101 units (arm -100..100, gripper 0..100)
  action                   (6,)  commanded joint targets for the next 1/30 s, same units
  observation.images.<cam> (H, W, 3) video
  privileged.dice_pos      (15,) xyz of 5 die slots, env-local metres (zeros for an absent die)
  privileged.dice_quat     (20,) wxyz
  privileged.dice_faces    (30,) numbers on (top, bottom, front, back, left, right) of each die, 0 = absent
  privileged.ee_pos        (3,)  grip point between the fingers
  annotation.level / target_index / goal_face / phase / skill / subtask   (1,) int64 each
  annotation.goal_front    (1,)  Level 3: number that must face the robot (0 otherwise)
  annotation.scenario      (1,)  Level 3: index into vocab "scenarios" (S0..S6), -1 for Level 1 / 2
  annotation.status        (1,)  index into vocab "status": working / done (goal met, arm resting or nothing to
                                 do) / target_absent
  annotation.injected      (1,)  1 on the frames of a deliberately wrong op (scenario S6); leave these actions out
                                 of a behaviour-cloning loss
  task                     the sampled instruction (LeRobot task string)
Episode-level records (instruction variants, layout, randomisation, success report, subtask segments) go to
<root>/dicepilot/episodes.jsonl; vocabularies and the scene spec to <root>/dicepilot/{vocab,scene}.json.
"""
from __future__ import annotations

import json
import os

import numpy as np

from ..pose import HANDEDNESS, SCENARIO_NAMES, SCENARIOS, STATUS
from ..scene.faces import SLOTS
from ..scene.spec import DIE_NUMBERINGS, LEROBOT_JOINTS

MAX_DICE = 5


def features(cams: dict):
    f = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": list(LEROBOT_JOINTS)},
        "action": {"dtype": "float32", "shape": (6,), "names": list(LEROBOT_JOINTS)},
        "privileged.dice_pos": {"dtype": "float32", "shape": (MAX_DICE * 3,), "names": None},
        "privileged.dice_quat": {"dtype": "float32", "shape": (MAX_DICE * 4,), "names": None},
        "privileged.dice_faces": {"dtype": "int64", "shape": (MAX_DICE * 6,), "names": None},
        "privileged.ee_pos": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    }
    for k in ("level", "target_index", "goal_face", "phase", "skill", "subtask", "goal_front", "scenario", "status",
              "injected"):
        f[f"annotation.{k}"] = {"dtype": "int64", "shape": (1,), "names": None}
    for name, (h, w) in cams.items():
        f[f"observation.images.{name}"] = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    return f


class EpisodeBuffer:
    """frames of one env, kept in RAM until the episode is accepted or dropped."""

    def __init__(self, cams):
        self.cams = list(cams)
        self.images = {c: [] for c in self.cams}
        self.state, self.action, self.dice_pos, self.dice_quat, self.dice_faces, self.ee = [], [], [], [], [], []
        self.phase, self.subtask, self.status, self.injected = [], [], [], []

    def add(self, obs, e, action_lerobot, phase, subtask, status=0, injected=0):
        for c in self.cams:
            self.images[c].append(obs["images"][c][e].copy())
        self.state.append(obs["state"][e].copy())
        self.action.append(np.asarray(action_lerobot, np.float32).copy())
        self.dice_pos.append(obs["dice_pos"][e].copy())
        self.dice_quat.append(obs["dice_quat"][e].copy())
        self.dice_faces.append(obs["dice_faces"][e].copy())
        self.ee.append(obs["ee_pos"][e].copy())
        self.phase.append(phase)
        self.subtask.append(subtask)
        self.status.append(int(status))
        self.injected.append(int(injected))

    def __len__(self):
        return len(self.state)


def _pad(a, n, width, dtype):
    out = np.zeros((MAX_DICE, width), dtype)
    out[:n] = np.asarray(a).reshape(n, width)
    return out.reshape(-1)


class DemoWriter:
    def __init__(self, root, repo_id, fps, cams: dict, vocab: dict, scene: dict, image_threads=12):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        self.root, self.repo_id, self.fps, self.cams, self.vocab = root, repo_id, fps, cams, vocab
        self._cls, self._threads = LeRobotDataset, image_threads
        self.side = os.path.join(root, "dicepilot")
        if os.path.exists(os.path.join(root, "meta", "info.json")):
            self._open()
        else:
            self.ds = LeRobotDataset.create(repo_id, fps=fps, features=features(cams), root=root,
                                            robot_type="so101_follower", use_videos=True,
                                            image_writer_threads=image_threads)
        os.makedirs(self.side, exist_ok=True)
        with open(os.path.join(self.side, "vocab.json"), "w") as f:
            json.dump(vocab, f, indent=1)
        with open(os.path.join(self.side, "scene.json"), "w") as f:
            json.dump(scene, f, indent=1)

    def _open(self):
        self.ds = self._cls(self.repo_id, root=self.root)
        self.ds.start_image_writer(num_processes=0, num_threads=self._threads)

    @property
    def num_episodes(self):
        return self.ds.meta.total_episodes

    def add_episode(self, buf: EpisodeBuffer, task, instruction: dict, record: dict):
        """write one accepted episode; returns its episode index."""
        n = len(buf.dice_pos[0])
        ph, sk = self.vocab["phases"], self.vocab["skills"]
        p2s = self.vocab["phase_to_skill"]
        subtasks, sub_idx, segments = [], [], []
        for i, s in enumerate(buf.subtask):          # run-length encode the subtask strings of this episode
            if not subtasks or s != subtasks[-1]:
                subtasks.append(s)
                segments.append({"text": s, "start": i, "skill": p2s[buf.phase[i]]})
            segments[-1]["end"] = i + 1
            sub_idx.append(len(subtasks) - 1)
        for i in range(len(buf)):
            frame = {
                "observation.state": buf.state[i].astype(np.float32), "action": buf.action[i].astype(np.float32),
                "privileged.dice_pos": _pad(buf.dice_pos[i], n, 3, np.float32),
                "privileged.dice_quat": _pad(buf.dice_quat[i], n, 4, np.float32),
                "privileged.dice_faces": _pad(buf.dice_faces[i], n, 6, np.int64),
                "privileged.ee_pos": buf.ee[i].astype(np.float32),
                "annotation.level": np.array([task.level], np.int64),
                "annotation.target_index": np.array([task.target], np.int64),
                "annotation.goal_face": np.array([task.goal_face or 0], np.int64),
                "annotation.phase": np.array([ph.index(buf.phase[i])], np.int64),
                "annotation.skill": np.array([sk.index(p2s[buf.phase[i]])], np.int64),
                "annotation.subtask": np.array([sub_idx[i]], np.int64),
                "annotation.goal_front": np.array([getattr(task, "goal_front", None) or 0], np.int64),
                "annotation.scenario": np.array([SCENARIOS.index(task.scenario) if getattr(task, "scenario", None)
                                                 else -1], np.int64),
                "annotation.status": np.array([buf.status[i]], np.int64),
                "annotation.injected": np.array([buf.injected[i]], np.int64),
                "task": instruction["text"],
            }
            for c in buf.cams:
                frame[f"observation.images.{c}"] = buf.images[c][i]
            self.ds.add_frame(frame)
        ep = self.ds.meta.total_episodes
        self.ds.save_episode()
        rec = {"episode_index": ep, "length": len(buf), "task": task.to_dict(), "instruction": instruction,
               "subtasks": segments, **record}
        with open(os.path.join(self.side, "episodes.jsonl"), "a") as f:
            f.write(json.dumps(rec, default=_json) + "\n")
        return ep

    def checkpoint(self):
        """close the parquet writers (so a crash later cannot corrupt what is already saved) and reopen."""
        self._finalize()
        self._open()

    def _finalize(self):
        self.ds.finalize()
        if getattr(self.ds, "image_writer", None) is not None:
            self.ds.stop_image_writer()         # otherwise every reopen leaves its writer threads behind

    def close(self):
        self._finalize()


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def vocab(phases, skills, phase_to_skill, numbering="cw"):
    """numbering: the dice's DIE_NUMBERINGS key (scene v1 datasets were "ccw"; their vocab.json says so)."""
    axes = {(1, 0, 0): "+x", (0, 1, 0): "+y", (0, 0, 1): "+z", (-1, 0, 0): "-x", (0, -1, 0): "-y", (0, 0, -1): "-z"}
    return {"phases": list(phases), "skills": list(skills), "phase_to_skill": dict(phase_to_skill),
            "face_slots": list(SLOTS),
            "face_slot_axes": {"top": "+z", "bottom": "-z", "front": "-x (towards the robot)", "back": "+x",
                               "left": "+y (towards the side camera)", "right": "-y"},
            "numbering": numbering, "handedness": HANDEDNESS[numbering],
            "die_numbering": {axes[tuple(n)]: f for f, n in DIE_NUMBERINGS[numbering].items()},
            "scenarios": list(SCENARIOS), "scenario_names": dict(SCENARIO_NAMES), "status": list(STATUS),
            "units": {"observation.state / action": "LeRobot SO-101 units: arm joints -100..100, gripper 0..100 "
                                                    "(dicepilot.data.units.lerobot_to_rad converts to radians)",
                      "privileged.dice_pos / ee_pos": "metres, env-local frame (robot base at (-0.05, 0, 0), +x away "
                                                      "from the robot, z up)", "privileged.dice_quat": "(w, x, y, z)"},
            "frame_convention": "frame t = observation before action t; action t = joint target held for the next 1/fps s"}

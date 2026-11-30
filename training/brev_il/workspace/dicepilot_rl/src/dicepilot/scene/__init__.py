"""Canonical DicePilot scene v1.

  spec       every number of the scene (pure python)
  faces      die face convention and labels (pure numpy)
  lab_scene  Isaac Lab builder + runtime wrapper (import after Kit has started)
  env        30 Hz task wrapper: reset / observe / step / success check (import after Kit has started)
"""
from .spec import SCENE_VERSION, SceneSpec  # noqa: F401

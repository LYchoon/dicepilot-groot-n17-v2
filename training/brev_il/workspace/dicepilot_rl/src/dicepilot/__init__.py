"""DicePilot: SO-ARM101 dice manipulation for the 2026 Taiwan Robotics Challenge (TRC).

Layout (see README.md for the map from proposal sections to code):
  dicepilot.scene       canonical simulation scene v1 (spec, Isaac Lab builder, 30 Hz env wrapper)
  dicepilot.tasks       Level 1 / Level 2 task definitions, layout sampling, success checks (pure numpy)
  dicepilot.prompts     instruction templates and sampler (pure python)
  dicepilot.expert      scripted IK expert that produces the demonstrations (needs src/dice_twin)
  dicepilot.data        LeRobot dataset writer and unit conversion
  dicepilot.perception  SAM 3 + Qwen3-VL dice reading and its evaluation

Importing this package never starts Isaac; modules that need Kit say so in their docstring.
"""

__version__ = "0.1.0"

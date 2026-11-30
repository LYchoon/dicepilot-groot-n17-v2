"""Joint units (pure numpy). The simulator works in radians; LeRobot's SO-101 follower reports and takes
normalised values: arm joints -100..100, gripper 0..100. The mapping is the Workshop's SO101_USD_MAPPING
(sim_to_real_so101/utils/lerobot_interface.py), so sim episodes line up with real LeRobot recordings.
Joint order: Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw = shoulder_pan, shoulder_lift, elbow_flex,
wrist_flex, wrist_roll, gripper."""
from __future__ import annotations

import numpy as np

from ..scene.spec import JOINTS, RobotSpec

_R = RobotSpec().lerobot_range_deg
LO = np.array([_R[j][0] for j in JOINTS], dtype=np.float64)
HI = np.array([_R[j][1] for j in JOINTS], dtype=np.float64)


def rad_to_lerobot(q):
    """(..., 6) rad -> LeRobot units."""
    n = (np.degrees(np.asarray(q, dtype=np.float64)) - LO) / (HI - LO)
    out = n * 200.0 - 100.0
    out[..., 5] = n[..., 5] * 100.0
    return out.astype(np.float32)


def lerobot_to_rad(a):
    """(..., 6) LeRobot units -> rad."""
    a = np.asarray(a, dtype=np.float64)
    n = (a + 100.0) / 200.0
    n[..., 5] = a[..., 5] / 100.0
    return np.radians(LO + n * (HI - LO))

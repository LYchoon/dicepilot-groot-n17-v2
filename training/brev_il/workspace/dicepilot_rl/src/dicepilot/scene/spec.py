"""DicePilot canonical scene, version 1: every number that defines the simulated workspace (pure python, no Isaac).

The scene is the NVIDIA "Sim-to-Real SO-101 Workshop" standard workspace (white lightbox, black EVA mat, SO-ARM101,
RealSense D455 on the lightbox mount, wrist camera) plus the proposal's task props: five 30 mm numbered dice and a
taped target zone. It replaces the first physics-test scene (white table + wooden tray, src/dice_twin) for all new
data collection and evaluation.

Frame: env-local metres, z up. The robot base link sits at (-0.05, 0, 0) yawed +90 deg, so +x points away from the
robot over the mat and +y is to the robot's left. Quaternions are (w, x, y, z).

Change a value here only together with SCENE_VERSION; configs/scene/<version>.json is the dumped copy that the
exported scene package ships (scripts/scene/export_scene.py), and tests/test_dicepilot_pure.py compares the two.

Version 2 (in progress since 2026-11-20, not exported yet) matches the dice that were bought:
  - numbering "cw" (DIE_NUMBERINGS), the mirror image of v1, as on the wooden numeral dice;
  - cube-intersect-sphere shape, 29 mm edge, 25.5 mm flat disc per face (DiceSpec, die_mesh.py);
  - atlas textures from the photos (scripts/scene/make_die_textures.py), a fifth colour "natural", 13-17 g;
  - orange printed parts on the arm (RobotSpec.body_rgb) instead of the Workshop USD's yellow;
  - slot P (SlotSpec, a 40 mm square on the camera side of the mat, the zone mirrored across the robot's axis) and
    parking places for unused dice, for the pose scenarios S0-S6 (docs/Pose_Scenarios_Data_Plan_v0.1.md).
configs/scene/dicepilot_scene_v2.json is regenerated at each of these steps until v2 is exported; v1 stays frozen in
configs/scene/dicepilot_scene_v1.json.
"""
from __future__ import annotations

import dataclasses as dc
import json
import math
import os

SCENE_VERSION = "dicepilot_scene_v2"

# Number on each local face normal. Opposite faces sum to 7 in both. "ccw": 1, 2 and 3 go counter-clockwise round
# their shared corner (Western pip dice; scene v1). "cw": the mirror image, 3 and 4 swapped (the wooden numeral dice,
# painted and natural; checked on photos 2026-11-20: with 1 on top and 2 facing you, 4 is on the right).
DIE_NUMBERINGS = {
    "ccw": {1: (1, 0, 0), 6: (-1, 0, 0), 2: (0, 1, 0), 5: (0, -1, 0), 3: (0, 0, 1), 4: (0, 0, -1)},
    "cw": {1: (1, 0, 0), 6: (-1, 0, 0), 2: (0, 1, 0), 5: (0, -1, 0), 3: (0, 0, -1), 4: (0, 0, 1)},
}

JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")
LEROBOT_JOINTS = ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos",
                  "gripper.pos")
COLOURS = ("red", "yellow", "green", "blue", "natural")


@dc.dataclass
class RobotSpec:
    """SO-ARM101 follower, Workshop USD and SO101_CFG values (Sim-to-Real-SO-101-Workshop @ ce807d9)."""
    usd: str = "SO-ARM101-USD.usd"
    base_pos: tuple = (-0.05, 0.0, 0.0)
    base_quat: tuple = (0.70710678, 0.0, 0.0, 0.70710678)      # yaw +90 deg
    home_q: tuple = (-0.2736, -0.6109, -0.0745, 1.5148, -1.6034, -0.1465)   # rad, JOINTS order
    # joint -> (stiffness N m/rad, damping N m s/rad, effort limit N m): implicit PD actuators
    actuators: dict = dc.field(default_factory=lambda: {
        "Rotation": (55.0, 0.7, 30.0), "Pitch": (30.0, 0.8, 30.0), "Elbow": (25.0, 0.7, 30.0),
        "Wrist_Pitch": (12.0, 0.5, 30.0), "Wrist_Roll": (7.0, 0.5, 30.0), "Jaw": (4.0, 0.3, 30.0)})
    # joint range in degrees that LeRobot's -100..100 (gripper 0..100) maps onto (Workshop SO101_USD_MAPPING)
    lerobot_range_deg: dict = dc.field(default_factory=lambda: {
        "Rotation": (-110.0, 110.0), "Pitch": (-100.0, 100.0), "Elbow": (-100.0, 90.0),
        "Wrist_Pitch": (-95.0, 95.0), "Wrist_Roll": (-160.0, 160.0), "Jaw": (-10.0, 100.0)})
    solver_position_iterations: int = 32
    solver_velocity_iterations: int = 1
    max_depenetration_velocity: float = 5.0
    # finger pads: printed PLA is about 0.4, rubber tape about 1.0 (not measured on the real gripper yet)
    finger_mu_s: float = 0.8
    finger_mu_k: float = 0.7
    # feed-forward gravity compensation each physics step; without it the soft Workshop gains sag 1-3 mm
    gravity_comp: bool = True
    # die centre in the gripper link frame once a 30 mm die is clamped against the fixed finger
    grip_point: tuple = (0.0071, 0.0, -0.0930)
    # linear RGB painted over the Workshop USD's yellow printed parts (lab_scene.recolor_robot); the real arm is
    # orange (user, 2026-11-20). Same orange as the proposal concept renders. None keeps the USD's yellow.
    body_rgb: tuple | None = (1.0, 0.12, 0.0)


@dc.dataclass
class LightboxSpec:
    usd: str = "lightbox-simple.usd"
    pos: tuple = (-0.1, 0.0, 0.0257)
    floor_top_z: float = 0.0281            # top of the lightbox base panel (measured from the USD)
    inner_x: tuple = (-0.102, 0.402)       # open at the robot end (-x), closed at +x, both sides and the top
    inner_y: tuple = (-0.378, 0.381)
    ceiling_z: float = 0.5303
    light_prim: str = "LightBox/RectLight"  # 1 cm x 30 cm strip, intensity 500, exposure 0 in the USD
    light_exposure: float = 0.0
    light_exposure_range: tuple = (-1.0, 1.0)   # per-episode randomisation (Workshop uses -3..1)


@dc.dataclass
class MatSpec:
    """Black EVA mat, 304.8 x 457.2 x 6 mm. Its mesh collider is switched off and replaced by a box of the same
    size, so the dice rest on an analytic plane like in the validated twin."""
    usd: str = "mat.usda"
    pos: tuple = (0.22, 0.0, 0.032)
    quat: tuple = (0.70710678, 0.0, 0.0, 0.70710678)
    size: tuple = (0.3048, 0.4572, 0.006)  # x, y, z after the 90 deg yaw
    top_z: float = 0.035
    # EVA foam against wood / plastic: assumed, to be measured on the real mat
    mu_s: float = 0.9
    mu_k: float = 0.8
    restitution: float = 0.0

    @property
    def x_range(self):
        return (self.pos[0] - self.size[0] / 2, self.pos[0] + self.size[0] / 2)

    @property
    def y_range(self):
        return (self.pos[1] - self.size[1] / 2, self.pos[1] + self.size[1] / 2)


@dc.dataclass
class ZoneSpec:
    """Level 1 target zone: a square of white tape on the mat (visual only)."""
    centre: tuple = (0.130, -0.145)
    inner: float = 0.085                   # inner edge length
    tape: float = 0.010                    # tape width
    colour: tuple = (0.80, 0.80, 0.78)

    def inside(self, x, y, margin=0.0):
        h = self.inner / 2 - margin
        return abs(x - self.centre[0]) <= h and abs(y - self.centre[1]) <= h

    def footprint(self, margin=0.0):
        h = self.inner / 2 + self.tape + margin
        return (self.centre[0] - h, self.centre[0] + h, self.centre[1] - h, self.centre[1] + h)


@dc.dataclass
class SlotSpec:
    """Slot P of the pose tasks (scenarios S0-S6, docs/Pose_Scenarios_Data_Plan_v0.1.md): a small square of tape
    on the camera side of the mat, the Level 1 zone mirrored across the robot's axis. It was first centred in the
    zone, but with the arm at home the gripper hides the zone from the side camera; P has to be seen there for S0
    ("already done") and for the final state (side-view scan of the rendered smoke, 2026-11-20).
    A die is in P when its centre is within `centre_tol` of the slot centre on both axes (an unturned die then sits
    fully inside the inner tape edge) and its side faces are within `yaw_tol_deg` of the slot axes, so that "front"
    (the face towards the robot, -x) is unambiguous."""
    centre: tuple = (0.130, 0.145)
    inner: float = 0.040                   # inner edge length (29 mm die + 5.5 mm each side)
    tape: float = 0.005
    colour: tuple = (0.80, 0.80, 0.78)
    yaw_tol_deg: float = 15.0
    place_jitter: float = 0.002            # the expert's release point: centre + uniform(-j, j) on both axes

    def centre_tol(self, die_size):
        return (self.inner - die_size) / 2

    def footprint(self, margin=0.0):
        h = self.inner / 2 + self.tape + margin
        return (self.centre[0] - h, self.centre[0] + h, self.centre[1] - h, self.centre[1] + h)


@dc.dataclass
class DieMaterial:
    name: str
    mass: float                # kg
    mu_s: float
    mu_k: float
    restitution: float
    roughness: float           # render look


@dc.dataclass
class DiceSpec:
    """The purchased wooden numeral dice (measured on photos 2026-11-20): a cube of edge `size` intersected with a
    concentric sphere of radius `sphere_radius`, so every face keeps a flat disc 25.5 mm across and the rest is sphere
    (die_mesh.py). sphere_radius None = a sharp cube with decal quads (scene v1). Every simulated die has the
    numbering DIE_NUMBERINGS[numbering]; the pip dice are real-only."""
    size: float = 0.029
    sphere_radius: float | None = 0.0193
    numbering: str = "cw"
    colours: tuple = ("red", "yellow", "green", "blue", "natural")
    # dice owned (stage 1 uses five, stage 3 up to ten plus pip dice); "natural" = unpainted wood
    inventory: dict = dc.field(default_factory=lambda: {"red": 2, "yellow": 2, "green": 2, "blue": 2, "natural": 3})
    body_rgb: dict = dc.field(default_factory=lambda: {       # linear RGB, only for the v1 cuboid body
        "red": (0.56, 0.02, 0.02), "yellow": (0.84, 0.44, 0.01), "green": (0.02, 0.24, 0.04),
        "blue": (0.01, 0.05, 0.33), "natural": (0.66, 0.45, 0.26)})
    materials: dict = dc.field(default_factory=lambda: {
        # wood: 22.4 cm3 x about 0.65 g/cm3 (not weighed: no scale); plastic: the v1 glossy look, kept for comparison
        "wood": DieMaterial("wood", 0.015, 0.5, 0.4, 0.1, 0.65),
        "plastic": DieMaterial("plastic", 0.032, 0.3, 0.25, 0.3, 0.25)})
    mass_jitter: float = 0.13              # per-episode mass factor uniform(1 - j, 1 + j): 13-17 g for wood
    texture_set: str = "v2"                # assets/dice/<texture_set>/<look>/<colour>.png (+ _mr.png) atlases
    decal_scale: float = 0.98              # v1 cuboid decals only
    decal_gap: float = 0.0002


@dc.dataclass
class CameraSpec:
    """Pinhole RGB camera. parent "world": pos / quat are env-local; parent "gripper": in the gripper link frame.
    convention (Isaac Lab): "world" = +x forward, +z up; "opengl" = -z forward, +y up (USD camera axes)."""
    name: str
    parent: str
    pos: tuple
    quat: tuple
    convention: str
    focal_mm: float
    h_aperture_mm: float
    width: int = 640
    height: int = 480
    clip: tuple = (0.01, 10.0)
    note: str = ""

    @property
    def hfov_deg(self):
        return math.degrees(2 * math.atan(self.h_aperture_mm / (2 * self.focal_mm)))

    def intrinsics(self):
        """fx, fy, cx, cy in pixels (square pixels, principal point at the image centre)."""
        f = self.focal_mm / self.h_aperture_mm * self.width
        return f, f, self.width / 2.0, self.height / 2.0


def _cameras():
    return {
        # Workshop D455 on the lightbox mount (left wall, 49 cm up), colour stream; pose and lens read from
        # lightbox-simple.usd (.../rsd455/RSD455/Camera_OmniVision_OV9782_Right) by scripts/scene/preview_scene.py --probe
        "side": CameraSpec("side", "world", (0.137553, 0.329727, 0.488577), (-0.059932, -0.027775, 0.305552, 0.949881),
                           "opengl", 1.93, 2.4, note="external RGB, primary third-person view"),
        # Workshop gripper camera (task_env_cfg.py camera_ego)
        "wrist": CameraSpec("wrist", "gripper", (-0.005, 0.06, -0.062), (0.92387953, -0.38268343, 0.0, 0.0), "opengl",
                            13.5, 20.955, clip=(0.005, 10.0), note="wrist RGB on the gripper bracket"),
        # optional third view: straight down from under the lightbox ceiling, image top = +x (away from the robot)
        "top": CameraSpec("top", "world", (0.20, 0.0, 0.50), (0.70710678, 0.0, 0.70710678, 0.0), "world", 16.0, 20.955,
                          note="optional overhead RGB (best view for reading top faces)"),
    }


@dc.dataclass
class PhysicsSpec:
    hz: int = 240                  # physics rate (PhysX CPU, TGS)
    control_hz: int = 30           # policy / dataset rate: one action per 8 physics steps, zero-order hold
    solver: str = "tgs"
    die_position_iterations: int = 32
    die_velocity_iterations: int = 1
    contact_offset: float = 0.002
    rest_offset: float = 0.0
    max_depenetration_velocity: float = 0.5
    friction_correlation_distance: float = 0.006
    friction_offset_threshold: float = 0.02
    bounce_threshold_velocity: float = 0.2


@dc.dataclass
class WorkspaceSpec:
    """Where dice may start and where the arm works. Reach numbers come from docs/reports (CAD kinematics)."""
    # dice start inside this box AND inside the top-down grasp annulus around the pan axis (tasks.in_reach)
    dice_x: tuple = (0.10, 0.26)
    dice_y: tuple = (-0.16, 0.18)
    min_gap: float = 0.012         # edge-to-edge gap between any two dice at reset
    target_gap: float = 0.028      # free space around the die that will be grasped (finger clearance)
    flip_station: tuple = (0.20, 0.0)   # Level 2: the die is tilted and released here
    # other dice keep this centre distance from the station: the jaw swings about 50 mm to the -n side when it
    # lets go (0.35 rad), 66 mm at the full 0.6 rad opening
    station_clear: float = 0.075
    zone_margin: float = 0.010     # dice start at least this far outside the tape
    # dice that an episode does not use (fewer dice on the mat, scenarios S3 / S5) wait on the floor outside the
    # lightbox's +y wall, out of every camera's view: x of the first one and the step between them, y
    park_x: tuple = (0.05, 0.05)
    park_y: float = 0.60
    # with the arm at home the gripper hides the -y part of the reachable mat from the side camera (a whole die is
    # visible from y = -0.08 at x = 0.08 and from y = -0.025 at x = 0.18, camera mount noise included; scan of the
    # rendered smoke, 2026-11-20). Level 3 puts every die on the mat at y >= this, so the side camera sees them all
    # at frame 0 (S1 / S2 visibility labels, S5 "no such die").
    side_view_min_y: float = -0.02


@dc.dataclass
class SceneSpec:
    version: str = SCENE_VERSION
    robot: RobotSpec = dc.field(default_factory=RobotSpec)
    lightbox: LightboxSpec = dc.field(default_factory=LightboxSpec)
    mat: MatSpec = dc.field(default_factory=MatSpec)
    zone: ZoneSpec = dc.field(default_factory=ZoneSpec)
    slot: SlotSpec = dc.field(default_factory=SlotSpec)
    dice: DiceSpec = dc.field(default_factory=DiceSpec)
    cameras: dict = dc.field(default_factory=_cameras)
    physics: PhysicsSpec = dc.field(default_factory=PhysicsSpec)
    workspace: WorkspaceSpec = dc.field(default_factory=WorkspaceSpec)
    floor_size: tuple = (1.6, 1.6)         # collider under the lightbox so a die that leaves the mat stops
    default_cameras: tuple = ("side", "wrist")      # real set-up, confirmed 2026-11-21: wrist + side (robot's left, +y)
    optional_cameras: tuple = ("top",)

    @property
    def surface_z(self):
        return self.mat.top_z

    @property
    def die_rest_z(self):
        return self.mat.top_z + self.dice.size / 2

    def to_dict(self):
        d = dc.asdict(self)
        d["frame"] = "env-local metres, z up; robot base at robot.base_pos; quaternions (w, x, y, z)"
        d["joints"] = list(JOINTS)
        d["lerobot_joints"] = list(LEROBOT_JOINTS)
        axes = {(1, 0, 0): "+x", (0, 1, 0): "+y", (0, 0, 1): "+z", (-1, 0, 0): "-x", (0, -1, 0): "-y", (0, 0, -1): "-z"}
        d["die_numbering"] = {axes[n]: f for f, n in sorted(DIE_NUMBERINGS[self.dice.numbering].items(),
                                                             key=lambda kv: list(axes).index(kv[1]))}
        for name, c in self.cameras.items():
            fx, fy, cx, cy = c.intrinsics()
            d["cameras"][name].update(hfov_deg=round(c.hfov_deg, 3), fx=round(fx, 3), fy=round(fy, 3), cx=cx, cy=cy)
        return d

    def dump(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)
            f.write("\n")


def default_asset_root():
    """Folder that holds SO-ARM101-USD.usd, lightbox-simple.usd and mat.usda: $DICEPILOT_ASSET_ROOT, else an
    `assets/usd` folder next to this package (exported scene package), else the installed Workshop package."""
    env = os.environ.get("DICEPILOT_ASSET_ROOT")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.path.join(here, "..", "assets", "usd"), os.path.join(here, "assets", "usd")):
        if os.path.exists(os.path.join(cand, "SO-ARM101-USD.usd")):
            return os.path.normpath(cand)
    try:
        from sim_to_real_so101 import assets as ws
        return os.path.join(os.path.dirname(os.path.abspath(ws.__file__)), "usd")
    except Exception as e:   # noqa: BLE001
        raise FileNotFoundError("set DICEPILOT_ASSET_ROOT to the folder with SO-ARM101-USD.usd") from e


def default_texture_root(texture_set=None):
    """Folder with the die textures: <material>/<colour>_<n>.png face decals (v1, texture_set None) or
    <texture_set>/<look>/<colour>.png + <colour>_mr.png atlases (v2)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.path.join(here, "..", "assets", "dice"), os.path.join(here, "assets", "dice")):
        if os.path.isdir(cand):
            return os.path.normpath(os.path.join(cand, texture_set) if texture_set else cand)
    raise FileNotFoundError("die textures not found (src/dicepilot/assets/dice)")

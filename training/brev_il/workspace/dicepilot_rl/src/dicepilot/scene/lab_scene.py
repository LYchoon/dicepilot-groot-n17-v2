"""Isaac Lab builder and runtime wrapper for the DicePilot canonical scene (see spec.py for every number).
Import only after AppLauncher has started Kit.

Self-contained: needs isaaclab, pxr, spec.py / faces.py and the asset files (three Workshop USDs + die textures).
It does not import the Workshop python package or src/dice_twin, so the exported scene package runs on any
machine with Isaac Lab.

One DicePilotScene = one InteractiveScene with num_envs copies of: lightbox + mat + SO-101 + target-zone tape +
n_dice rigid dice + cameras. Physics runs at spec.physics.hz; step() advances one physics step, tick() advances one
control period (zero-order hold) and renders once.

Dice: with spec.dice.sphere_radius set (scene v2) each die is the cube-intersect-sphere of die_mesh.py, a convex-hull
collider plus one textured visual mesh (3 x 2 atlas: <look>/<colour>.png albedo, <colour>_mr.png metallic in R and
roughness in G, under the v2 texture folder). With sphere_radius None (scene v1) it is a sharp cuboid with six number
decal quads.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg
from isaaclab.sim.utils import bind_physics_material, clone, create_prim, get_current_stage
from isaaclab.utils import configclass

from . import die_mesh
from .faces import FACE_NORMALS, FACE_UP, quat_for_top
from .spec import JOINTS, SceneSpec, default_asset_root, default_texture_root

ENV = "/World/envs/env_{e}"


@configclass
class _SceneCfg(InteractiveSceneCfg):
    pass


# ------------------------------------------------------------------------------------------------ v2 die spawner
@clone
def spawn_die_mesh(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """rigid die: Xform (rigid body + mass) with geometry/mesh (convex-hull collider of die_mesh.collision_points,
    invisible) and visual (textured mesh, material bound later by add_die_looks). Mirrors Isaac Lab's
    _spawn_mesh_geom_from_mesh, which only takes trimesh primitives."""
    from pxr import PhysxSchema, UsdGeom, UsdPhysics, Vt, Gf, Sdf
    from isaaclab.sim import schemas
    stage = get_current_stage()
    if stage.GetPrimAtPath(prim_path).IsValid():
        raise ValueError(f"A prim already exists at path: '{prim_path}'.")
    create_prim(prim_path, prim_type="Xform", translation=translation, orientation=orientation, stage=stage)
    # collider
    pts = die_mesh.collision_points(cfg.size, cfg.radius)
    tri = die_mesh.hull_triangles(pts)
    mpath = f"{prim_path}/geometry/mesh"
    mesh = create_prim(mpath, prim_type="Mesh", stage=stage, attributes={
        "points": pts, "faceVertexIndices": tri.flatten(), "faceVertexCounts": np.full(len(tri), 3),
        "subdivisionScheme": "none"})
    UsdPhysics.MeshCollisionAPI.Apply(mesh).GetApproximationAttr().Set("convexHull")
    PhysxSchema.PhysxConvexHullCollisionAPI.Apply(mesh).CreateHullVertexLimitAttr().Set(255)
    schemas.define_collision_properties(mpath, cfg.collision_props, stage=stage)
    UsdGeom.Imageable(mesh).MakeInvisible()
    if cfg.physics_material is not None:
        mat_path = f"{prim_path}/geometry/{cfg.physics_material_path}"
        cfg.physics_material.func(mat_path, cfg.physics_material)
        bind_physics_material(mpath, mat_path, stage=stage)
    # visual
    P, N, UV, T = die_mesh.visual_mesh(cfg.size, cfg.radius, FACE_NORMALS, FACE_UP)
    vis = UsdGeom.Mesh.Define(stage, f"{prim_path}/visual")
    vis.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    vis.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(T), 3, np.int32)))
    vis.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(T.astype(np.int32).flatten()))
    vis.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(N.astype(np.float32)))
    vis.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    vis.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    vis.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, P.min(0))), Gf.Vec3f(*map(float, P.max(0)))]))
    st = UsdGeom.PrimvarsAPI(vis).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy(UV.astype(np.float32)))
    # rigid body + mass on the parent
    if cfg.rigid_props is not None:
        if cfg.mass_props is not None:
            schemas.define_mass_properties(prim_path, cfg.mass_props, stage=stage)
        schemas.define_rigid_body_properties(prim_path, cfg.rigid_props, stage=stage)
    return stage.GetPrimAtPath(prim_path)


@configclass
class DieMeshCfg(sim_utils.MeshCfg):
    func: object = spawn_die_mesh
    size: float = 0.029
    radius: float = 0.0193


def robot_cfg(spec: SceneSpec, asset_root: str, contact_sensors: bool) -> ArticulationCfg:
    r = spec.robot
    acts = {j.lower(): ImplicitActuatorCfg(joint_names_expr=[j], stiffness=k, damping=d, effort_limit_sim=eff)
            for j, (k, d, eff) in r.actuators.items()}
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=os.path.join(asset_root, r.usd), activate_contact_sensors=contact_sensors,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,
                                                         max_depenetration_velocity=r.max_depenetration_velocity),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=r.solver_position_iterations,
                solver_velocity_iteration_count=r.solver_velocity_iterations, fix_root_link=True)),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=dict(zip(JOINTS, r.home_q)), pos=r.base_pos, rot=r.base_quat),
        actuators=acts)


def make_scene_cfg(spec: SceneSpec, num_envs, n_dice, cams, asset_root, env_spacing=2.5, lightbox=True,
                   contact_sensors=False, die_init=None, res=None):
    ph = spec.physics
    sc = _SceneCfg(num_envs=num_envs, env_spacing=env_spacing, replicate_physics=False)
    coll = sim_utils.CollisionPropertiesCfg(contact_offset=ph.contact_offset, rest_offset=ph.rest_offset)
    m = spec.mat
    mat_pm = sim_utils.RigidBodyMaterialCfg(static_friction=m.mu_s, dynamic_friction=m.mu_k, restitution=m.restitution,
                                            friction_combine_mode="average", restitution_combine_mode="min")
    if lightbox:
        sc.lightstudio = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/LightStudio",
                                      spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(asset_root, spec.lightbox.usd)),
                                      init_state=AssetBaseCfg.InitialStateCfg(pos=spec.lightbox.pos))
    else:   # open bench: sky + sun instead of the lightbox strip light
        sc.dome = AssetBaseCfg(prim_path="/World/dome", spawn=sim_utils.DomeLightCfg(intensity=800.0))
        sc.sun = AssetBaseCfg(prim_path="/World/sun", spawn=sim_utils.DistantLightCfg(intensity=1500.0, angle=2.0),
                              init_state=AssetBaseCfg.InitialStateCfg(rot=(0.82, 0.22, -0.36, 0.38)))
    sc.mat = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Mat", spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(asset_root, m.usd)),
                          init_state=AssetBaseCfg.InitialStateCfg(pos=m.pos, rot=m.quat))
    # analytic colliders: the mat surface and the floor around it (the Workshop mat mesh collider is disabled below)
    sc.mat_collider = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/MatCollider",
        spawn=sim_utils.CuboidCfg(size=m.size, collision_props=coll, physics_material=mat_pm, visible=False),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(m.pos[0], m.pos[1], m.top_z - m.size[2] / 2)))
    fz = spec.lightbox.floor_top_z
    sc.floor = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Floor",
        spawn=sim_utils.CuboidCfg(size=(spec.floor_size[0], spec.floor_size[1], 0.02), collision_props=coll,
                                  physics_material=mat_pm, visible=not lightbox,
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.58, 0.52, 0.44), roughness=0.7)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.15, 0.0, fz - 0.01)))
    sc.robot = robot_cfg(spec, asset_root, contact_sensors)
    d = spec.dice
    wood = d.materials["wood"]
    die_pm = sim_utils.RigidBodyMaterialCfg(static_friction=wood.mu_s, dynamic_friction=wood.mu_k,
                                            restitution=wood.restitution, friction_combine_mode="average",
                                            restitution_combine_mode="average")
    rigid = sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=ph.die_position_iterations,
                                             solver_velocity_iteration_count=ph.die_velocity_iterations,
                                             max_depenetration_velocity=ph.max_depenetration_velocity,
                                             linear_damping=0.0, angular_damping=0.0, enable_gyroscopic_forces=True)
    objs = {}
    for k in range(n_dice):
        col = d.colours[k % len(d.colours)]
        x, y, yaw, top = die_init[k] if die_init is not None else (0.16 + 0.035 * k, 0.10, 0.0, 3)
        if d.sphere_radius is not None:
            spawn = DieMeshCfg(size=d.size, radius=d.sphere_radius, rigid_props=rigid, collision_props=coll,
                               physics_material=die_pm, mass_props=sim_utils.MassPropertiesCfg(mass=wood.mass))
        else:
            spawn = sim_utils.CuboidCfg(size=(d.size,) * 3, rigid_props=rigid, collision_props=coll, physics_material=die_pm,
                                        mass_props=sim_utils.MassPropertiesCfg(mass=wood.mass),
                                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=d.body_rgb[col], roughness=0.6))
        objs[f"Die_{k}"] = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Die_{k}",
            spawn=spawn,
            init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, spec.die_rest_z + 0.0005),
                                                      rot=tuple(float(v) for v in quat_for_top(top, yaw))))
    sc.dice = RigidObjectCollectionCfg(rigid_objects=objs)
    if contact_sensors:
        flt = [f"{{ENV_REGEX_NS}}/Die_{k}" for k in range(n_dice)]
        sc.jaw_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/jaw", update_period=0.0, history_length=0,
                                          filter_prim_paths_expr=flt)
        sc.finger_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/gripper", update_period=0.0,
                                             history_length=0, filter_prim_paths_expr=flt)
    for name in cams:
        c = spec.cameras[name]
        w, h = (c.width, c.height) if res is None else res
        path = "{ENV_REGEX_NS}/Robot/gripper/wrist_cam" if c.parent == "gripper" else f"{{ENV_REGEX_NS}}/cam_{name}"
        setattr(sc, f"cam_{name}", TiledCameraCfg(
            prim_path=path, update_period=0.0, data_types=["rgb"], width=w, height=h,
            offset=TiledCameraCfg.OffsetCfg(pos=c.pos, rot=c.quat, convention=c.convention),
            spawn=sim_utils.PinholeCameraCfg(focal_length=c.focal_mm, horizontal_aperture=c.h_aperture_mm,
                                             clipping_range=c.clip)))
    return sc


# ------------------------------------------------------------------------------------------------ USD edits
def _preview_material(stage, path, rgb=None, png=None, roughness=0.6):
    from pxr import Gf, Sdf, UsdShade
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/PBR")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    if png is None:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    else:
        rd = UsdShade.Shader.Define(stage, f"{path}/st")
        rd.CreateIdAttr("UsdPrimvarReader_float2")
        rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tx = UsdShade.Shader.Define(stage, f"{path}/tex")
        tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(png)
        tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _quad(stage, path, c, nrm, up, size, mat):
    """square of edge `size` centred at c facing nrm; texture top edge along `up`."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
    c, nrm, up = (np.asarray(v, float) for v in (c, nrm, up))
    right = np.cross(-nrm, up)
    h = size / 2
    pts = [c - right * h - up * h, c + right * h - up * h, c + right * h + up * h, c - right * h + up * h]
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
    m.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, nrm))] * 4))
    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateDoubleSidedAttr(False)
    st = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants)


def _box(stage, path, centre, size, mat):
    from pxr import Gf, UsdGeom, UsdShade
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, centre)))
    xf.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants)


def add_zone(stage, spec: SceneSpec, num_envs):
    """four strips of tape around the Level 1 target zone and four around slot P (Level 3, camera side of the mat),
    0.4 mm proud of the mat (visual only)."""
    from pxr import Gf, UsdGeom
    h = 0.0004
    for name, z in (("Zone", spec.zone), ("SlotP", spec.slot)):
        tape = _preview_material(stage, f"/World/Looks/{name}Tape", rgb=z.colour, roughness=0.7)
        s, t = z.inner, z.tape
        strips = [((0, (s + t) / 2, h), (s + 2 * t, t, 2 * h)), ((0, -(s + t) / 2, h), (s + 2 * t, t, 2 * h)),
                  (((s + t) / 2, 0, h), (t, s, 2 * h)), ((-(s + t) / 2, 0, h), (t, s, 2 * h))]
        for e in range(num_envs):
            root = f"{ENV.format(e=e)}/{name}"
            UsdGeom.Xform.Define(stage, root).AddTranslateOp().Set(Gf.Vec3d(z.centre[0], z.centre[1], spec.mat.top_z))
            for i, (c, sz) in enumerate(strips):
                _box(stage, f"{root}/Tape{i}", c, sz, tape)


def _atlas_material(stage, path, albedo_png, mr_png):
    """UsdPreviewSurface: diffuse from the albedo atlas, metallic = R and roughness = G of the mr atlas."""
    from pxr import Sdf, UsdShade
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/PBR")
    sh.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, f"{path}/st")
    rd.CreateIdAttr("UsdPrimvarReader_float2")
    rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    for name, png, space in (("albedo", albedo_png, "sRGB"), ("mr", mr_png, "raw")):
        tx = UsdShade.Shader.Define(stage, f"{path}/{name}")
        tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(png)
        tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
        tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        if name == "albedo":
            tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
        else:
            tx.CreateOutput("r", Sdf.ValueTypeNames.Float)
            tx.CreateOutput("g", Sdf.ValueTypeNames.Float)
            sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(tx.ConnectableAPI(), "r")
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(tx.ConnectableAPI(), "g")
    sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def add_die_looks(stage, spec: SceneSpec, num_envs, n_dice, env_materials, tex_root):
    """scene v2: bind the <look>/<colour> atlas material to each die's visual mesh."""
    from pxr import UsdShade
    d = spec.dice
    mats = {}
    for e in range(num_envs):
        look = env_materials[e]
        for k in range(n_dice):
            col = d.colours[k % len(d.colours)]
            if (look, col) not in mats:
                mats[(look, col)] = _atlas_material(stage, f"/World/Looks/DieV2_{look}_{col}",
                                                    os.path.join(tex_root, look, f"{col}.png"),
                                                    os.path.join(tex_root, look, f"{col}_mr.png"))
            prim = stage.GetPrimAtPath(f"{ENV.format(e=e)}/Die_{k}/visual")
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mats[(look, col)], UsdShade.Tokens.strongerThanDescendants)


def add_decals(stage, spec: SceneSpec, num_envs, n_dice, env_materials, tex_root):
    """visual-only numbered faces just outside each die face, children of the die rigid body."""
    d = spec.dice
    mats = {}
    for e in range(num_envs):
        look = env_materials[e]
        for k in range(n_dice):
            col = d.colours[k % len(d.colours)]
            for f, nrm in FACE_NORMALS.items():
                key = (look, col, f)
                if key not in mats:
                    mats[key] = _preview_material(stage, f"/World/Looks/Die_{look}_{col}_{f}",
                                                  png=os.path.join(tex_root, look, f"{col}_{f}.png"),
                                                  roughness=d.materials[look].roughness)
                _quad(stage, f"{ENV.format(e=e)}/Die_{k}/face{f}", np.array(nrm) * (d.size / 2 + d.decal_gap), nrm,
                      FACE_UP[f], d.size * d.decal_scale, mats[key])


def bind_finger_material(stage, spec: SceneSpec, num_envs):
    """friction of the finger pads: one physics material bound on the gripper and jaw links (the colliders are
    instance proxies, so the binding sits on the link prim and wins over descendants)."""
    from pxr import UsdShade
    mpath = "/World/Materials/FingerPad"
    sim_utils.spawn_rigid_body_material(mpath, sim_utils.RigidBodyMaterialCfg(
        static_friction=spec.robot.finger_mu_s, dynamic_friction=spec.robot.finger_mu_k, restitution=0.0,
        friction_combine_mode="average"))
    mat = UsdShade.Material(stage.GetPrimAtPath(mpath))
    for e in range(num_envs):
        for link in ("gripper", "jaw"):
            prim = stage.GetPrimAtPath(f"{ENV.format(e=e)}/Robot/{link}")
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")


def disable_mat_mesh_collision(stage, num_envs):
    from pxr import Usd, UsdPhysics
    n = 0
    for e in range(num_envs):
        for p in Usd.PrimRange(stage.GetPrimAtPath(f"{ENV.format(e=e)}/Mat")):
            if p.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Set(False)
                n += 1
    return n


def recolor_robot(stage, num_envs, rgb):
    """repaint the printed (yellow) parts of the Workshop robot USD."""
    from pxr import Gf, Usd, UsdShade
    n = 0
    for e in range(num_envs):
        for p in Usd.PrimRange(stage.GetPrimAtPath(f"{ENV.format(e=e)}/Robot"), Usd.TraverseInstanceProxies()):
            if not p.IsA(UsdShade.Shader) or p.IsInstanceProxy():
                continue
            for i in UsdShade.Shader(p).GetInputs():
                v = i.Get()
                if v is None or not hasattr(v, "__len__") or len(v) != 3:
                    continue
                r, g, b = (float(x) for x in v)
                if "color" in i.GetBaseName().lower() and r > 0.5 and g > 0.4 and b < 0.35 and r - b > 0.4:
                    i.Set(Gf.Vec3f(*rgb))
                    n += 1
    return n


# ------------------------------------------------------------------------------------------------ runtime wrapper
class DicePilotScene:
    """cams: names from spec.cameras. materials: one of spec.dice.materials per env (look + default mass and
    friction). device: "cpu" runs PhysX on the CPU (rendering always uses the GPU).
    Rendering: Isaac Lab's "quality" preset with RTX ambient occlusion switched off. With ambient occlusion on
    (Isaac Sim 5.1), every tiled camera after the first returns black frames as soon as num_envs > 1
    (scripts/scene/check_scene.py reproduces it with --ambient_occlusion)."""

    def __init__(self, spec: SceneSpec | None = None, num_envs=1, n_dice=None, cams=("side", "wrist"), device="cpu",
                 materials="wood", asset_root=None, texture_root=None, env_spacing=2.5, lightbox=True,
                 contact_sensors=False, die_init=None, res=None, aa="Off", hide_panels=(), fill_light=0.0,
                 robot_rgb=None, render_mode="quality", ambient_occlusion=False, render_carb=None, warmup_renders=150):
        self.spec = spec = spec or SceneSpec()
        ph = spec.physics
        self.dt = 1.0 / ph.hz
        self.substeps = ph.hz // ph.control_hz
        self.n = num_envs
        self.m = len(spec.dice.colours) if n_dice is None else n_dice
        self.cam_names = tuple(cams)
        self.materials = [materials] * num_envs if isinstance(materials, str) else list(materials)
        assert len(self.materials) == num_envs
        asset_root = asset_root or default_asset_root()
        physx = sim_utils.PhysxCfg(solver_type=1 if ph.solver == "tgs" else 0, enable_stabilization=False,
                                   bounce_threshold_velocity=ph.bounce_threshold_velocity,
                                   friction_correlation_distance=ph.friction_correlation_distance,
                                   friction_offset_threshold=ph.friction_offset_threshold)
        render = sim_utils.RenderCfg(antialiasing_mode=aa, rendering_mode=render_mode, enable_shadows=True,
                                     enable_ambient_occlusion=ambient_occlusion, carb_settings=render_carb) if cams \
            else sim_utils.RenderCfg()
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            dt=self.dt, render_interval=self.substeps, physx=physx, render=render, device=device))
        self.scene = InteractiveScene(make_scene_cfg(spec, num_envs, self.m, self.cam_names, asset_root, env_spacing,
                                                     lightbox, contact_sensors, die_init, res))
        st = self.sim.stage
        self.lightbox = lightbox
        self.n_mat_colliders_off = disable_mat_mesh_collision(st, num_envs)
        add_zone(st, spec, num_envs)
        if spec.dice.sphere_radius is not None:
            add_die_looks(st, spec, num_envs, self.m, self.materials,
                          texture_root or default_texture_root(spec.dice.texture_set))
        else:
            add_decals(st, spec, num_envs, self.m, self.materials, texture_root or default_texture_root())
        bind_finger_material(st, spec, num_envs)
        rgb = spec.robot.body_rgb if robot_rgb is None else robot_rgb     # robot_rgb=False: keep the USD's yellow
        self.n_robot_recoloured = recolor_robot(st, num_envs, rgb) if rgb else 0
        if lightbox:
            for part in hide_panels:        # cut-away for outside views, e.g. ("Right",)
                self._set_visible(f"LightStudio/LightBox/{part}", False)
        if fill_light > 0:
            sim_utils.spawn_light("/World/fill", sim_utils.DomeLightCfg(intensity=fill_light, color=(0.93, 0.94, 0.96)))
        self.sim.reset()
        self.robot = self.scene["robot"]
        self.dice = self.scene["dice"]
        self.cams = {c: self.scene[f"cam_{c}"] for c in self.cam_names}
        self.jaw_contact = self.scene["jaw_contact"] if contact_sensors else None
        self.finger_contact = self.scene["finger_contact"] if contact_sensors else None
        self.origins = self.scene.env_origins
        self.dev = self.sim.device
        self.jidx = [self.robot.joint_names.index(j) for j in JOINTS]
        self.gi = self.robot.body_names.index("gripper")
        self.t = 0.0
        self.q_target = self.robot.data.default_joint_pos[:, self.jidx].clone()
        self.gravity_comp = spec.robot.gravity_comp
        self._cam_default = {}
        for e in range(num_envs):
            self.set_die_physics(e, self.materials[e])
        if lightbox:
            self.set_light_exposure(range(num_envs), spec.lightbox.light_exposure)
        if self.cam_names and warmup_renders:
            # the denoiser needs about 130 frames after start-up: until then the strip light's reflection on the mat
            # shows as a sharp white streak that later settles into a soft glow (check_scene.py --warmup_test)
            for _ in range(5):
                self.tick(render=False)
            self.render(warmup_renders)

    # ---- stepping
    def step(self, render=False):
        """one physics step."""
        if self.gravity_comp:
            g = self.robot.root_physx_view.get_gravity_compensation_forces()
            self.robot.set_joint_effort_target(torch.as_tensor(g, device=self.dev)[:, : self.robot.num_joints])
        self.scene.write_data_to_sim()
        self.sim.step(render=render)
        self.scene.update(self.dt)
        self.t += self.dt

    def tick(self, q6=None, render=True):
        """one control period: hold the joint target q6 (N, 6) rad for `substeps` physics steps, render on the last."""
        if q6 is not None:
            self.set_q_target(q6)
        for i in range(self.substeps):
            self.step(render=render and i == self.substeps - 1)

    def render(self, n=1):
        for _ in range(n):
            self.sim.render()
        self.scene.update(0.0)

    def set_q_target(self, q6):
        q6 = torch.as_tensor(q6, device=self.dev, dtype=torch.float32)
        self.q_target = q6.clone()
        full = self.robot.data.joint_pos_target.clone()
        full[:, self.jidx] = q6
        self.robot.set_joint_position_target(full)

    def teleport_robot(self, q6, env_ids=None):
        ids = torch.arange(self.n, device=self.dev) if env_ids is None else torch.as_tensor(env_ids, device=self.dev)
        q6 = torch.as_tensor(q6, device=self.dev, dtype=torch.float32).reshape(-1, 6).expand(len(ids), 6)
        full = self.robot.data.default_joint_pos[ids].clone()
        full[:, self.jidx] = q6
        self.robot.write_joint_state_to_sim(full, torch.zeros_like(full), env_ids=ids)
        tgt = self.q_target.clone()
        tgt[ids] = q6
        self.set_q_target(tgt)

    # ---- state (env-local)
    def q(self):
        return self.robot.data.joint_pos[:, self.jidx]

    def die_pos(self):
        return self.dice.data.object_pos_w - self.origins[:, None, :]

    def die_quat(self):
        return self.dice.data.object_quat_w

    def die_vel(self):
        return self.dice.data.object_lin_vel_w

    def die_ang_vel(self):
        return self.dice.data.object_ang_vel_w

    def gripper_pose(self):
        p = self.robot.data.body_link_pos_w[:, self.gi] - self.origins
        return p, self.robot.data.body_link_quat_w[:, self.gi]

    def grip_point(self, grip=None):
        from isaaclab.utils.math import quat_apply
        p, q = self.gripper_pose()
        g = torch.tensor(self.spec.robot.grip_point if grip is None else grip, device=self.dev, dtype=torch.float32)
        return p + quat_apply(q, g.expand(self.n, 3))

    def set_dice(self, pos, quat, env_ids=None):
        """pos (n, M, 3) env-local, quat (n, M, 4)."""
        ids = torch.arange(self.n, device=self.dev) if env_ids is None else torch.as_tensor(env_ids, device=self.dev)
        pose = torch.cat([torch.as_tensor(pos, device=self.dev, dtype=torch.float32) + self.origins[ids, None, :],
                          torch.as_tensor(quat, device=self.dev, dtype=torch.float32)], -1)
        self.dice.write_object_pose_to_sim(pose, env_ids=ids)
        self.dice.write_object_velocity_to_sim(torch.zeros(len(ids), self.m, 6, device=self.dev), env_ids=ids)

    def finger_forces(self):
        fj = self.jaw_contact.data.force_matrix_w[:, 0].norm(dim=-1)
        fg = self.finger_contact.data.force_matrix_w[:, 0].norm(dim=-1)
        return fj, fg

    # ---- images
    def grab(self, name):
        """(N, H, W, 3) uint8 of the last rendered frame."""
        return self.cams[name].data.output["rgb"].cpu().numpy()[..., :3].astype(np.uint8)

    # ---- randomisation hooks
    def _prim(self, e, rel):
        return self.sim.stage.GetPrimAtPath(f"{ENV.format(e=e)}/{rel}")

    def _set_visible(self, rel, on, envs=None):
        from pxr import UsdGeom
        for e in (range(self.n) if envs is None else envs):
            im = UsdGeom.Imageable(self._prim(e, rel))
            im.MakeVisible() if on else im.MakeInvisible()

    def set_light_exposure(self, envs, exposure):
        """lightbox strip-light exposure in stops (0 = Workshop default), per env."""
        vals = np.broadcast_to(np.asarray(exposure, float), (len(list(envs)),))
        for e, v in zip(envs, vals):
            self._prim(e, f"LightStudio/{self.spec.lightbox.light_prim}").GetAttribute("inputs:exposure").Set(float(v))

    def set_camera_offset(self, name, e, dpos=(0, 0, 0), drpy_deg=(0, 0, 0)):
        """move a world-mounted camera away from its spec pose (mount tolerance): dpos metres env-local, drpy deg
        about the camera's own axes. Returns the new (pos, quat) of the USD prim."""
        from pxr import Gf
        from isaaclab.utils.math import quat_from_euler_xyz, quat_mul
        prim = self._prim(e, f"cam_{name}")
        key = (name, e)
        if key not in self._cam_default:
            p, o = prim.GetAttribute("xformOp:translate").Get(), prim.GetAttribute("xformOp:orient").Get()
            self._cam_default[key] = ((p[0], p[1], p[2]), (o.GetReal(), *o.GetImaginary()))
        p0, q0 = self._cam_default[key]
        r = [math.radians(v) for v in drpy_deg]
        dq = quat_from_euler_xyz(torch.tensor([r[0]]), torch.tensor([r[1]]), torch.tensor([r[2]]))
        q = quat_mul(torch.tensor([q0], dtype=torch.float32), dq)[0].tolist()
        p = [p0[i] + float(dpos[i]) for i in range(3)]
        prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*p))
        orient = prim.GetAttribute("xformOp:orient")
        orient.Set(type(orient.Get())(q[0], q[1], q[2], q[3]))
        return p, q

    def set_die_physics(self, e, material=None, mass=None, mu_s=None, mu_k=None, restitution=None):
        """mass and contact material of every die in env e (defaults from the named material)."""
        base = self.spec.dice.materials[material or self.materials[e]]
        mass = base.mass if mass is None else mass
        mu_s = base.mu_s if mu_s is None else mu_s
        mu_k = base.mu_k if mu_k is None else mu_k
        rest = base.restitution if restitution is None else restitution
        view = self.dice.root_physx_view
        ids = torch.tensor([k * self.n + e for k in range(self.m)], dtype=torch.int32)   # view is object-major
        masses = view.get_masses().clone()
        masses[ids.long()] = mass
        view.set_masses(masses, ids)
        inert = view.get_inertias().clone()
        d = self.spec.dice
        k = 1.0 / 6.0 if d.sphere_radius is None else die_mesh.mass_factors(d.size, d.sphere_radius)[1]
        i = mass * d.size ** 2 * k
        inert[ids.long()] = torch.tensor([i, 0, 0, 0, i, 0, 0, 0, i], dtype=inert.dtype)
        view.set_inertias(inert, ids)
        mats = view.get_material_properties().clone()
        mats[ids.long()] = torch.tensor([mu_s, mu_k, rest], dtype=mats.dtype)
        view.set_material_properties(mats, ids)
        return {"mass": mass, "mu_s": mu_s, "mu_k": mu_k, "restitution": rest}

    # ---- camera calibration (for dataset metadata)
    def camera_info(self, name, e=0):
        """intrinsics K (3x3, pixels) and the USD camera's world pose in env-local coordinates:
        T (4x4) maps camera coordinates (USD / OpenGL: -z forward, +y up) to env-local."""
        from pxr import Usd, UsdGeom
        c = self.spec.cameras[name]
        rel = "Robot/gripper/wrist_cam" if c.parent == "gripper" else f"cam_{name}"
        prim = self._prim(e, rel)
        T = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        T[:3, 3] -= self.origins[e].cpu().numpy()
        cam = self.cams[name]
        w, h = cam.cfg.width, cam.cfg.height
        f = c.focal_mm / c.h_aperture_mm * w
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        return {"K": K.tolist(), "T_env_cam_opengl": T.tolist(), "width": w, "height": h}

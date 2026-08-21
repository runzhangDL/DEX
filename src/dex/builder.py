import tempfile
from pathlib import Path

import newton
import numpy as np
import trimesh
import warp as wp

ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
FRANKA_URDF_PATH = ASSETS_DIR / "franka_emika_panda" / "urdf" / "fr3_franka_hand.urdf"

FRANKA_FINGER_CLOSED = 0.0
FRANKA_FINGER_OPEN = 0.04

# Franka initial joint positions (7 arm joints [rad] + 2 gripper fingers [m])
FRANKA_HOME_Q = [
    0.0,
    0.02,
    0.0,
    -2.37,
    0.0,
    2.39,
    np.pi / 4,
    FRANKA_FINGER_OPEN,
    FRANKA_FINGER_OPEN,
]

FRANKA_DOF_COUNT = 9
FRANKA_ARM_DOF_COUNT = 7

# These values set controller limits and solver regularization for the first 9 Franka DOFs.
FRANKA_EFFORT_LIMITS = [87, 87, 87, 87, 12, 12, 12, 100, 100]
FRANKA_MUJOCO_ARMATURE = [0.195] * 4 + [0.074] * 3 + [0.1] * 2

# Position-actuator PD gains for the first 9 Franka DOFs. The URDF importer only
# ever sets joint_target_kd (from <dynamics damping=...>); it never sets
# joint_target_ke (stiffness defaults to 0.0), so without these, control.joint_target_q
# has no real holding authority -- writing a target does effectively nothing. These
# values (650 stiffness / 100 damping, uniform across all 9 DOFs) are copied directly
# from newton's own official Panda tutorial (example_robot_panda_hydro.py) as a
# reasonable starting point; retune per-joint if the arm feels too soft/stiff.
FRANKA_TARGET_KE = [650.0] * FRANKA_DOF_COUNT
FRANKA_TARGET_KD = [100.0] * FRANKA_DOF_COUNT

# Real threaded nut/bolt meshes, loaded from your local copy of Newton's factory
# nut/bolt assets (assets/factory_nut_bolt/), using the same load-mesh-then-cook-SDF
# pipeline and hydroelastic ShapeConfig as `python -m newton.examples nut_bolt_hydro`.
# The thread geometry lives in the mesh itself, so a nut screws onto the bolt as an
# emergent result of hydroelastic SDF contacts -- no explicit screw joint is needed.
NUT_BOLT_ASSEMBLY = "m20_loose"
NUT_BOLT_ASSETS_DIR = ASSETS_DIR / "factory_nut_bolt"

NUT_BOLT_SDF_MAX_RESOLUTION = 128
NUT_BOLT_SDF_NARROW_BAND_RANGE = (-0.005, 0.005)
# Persist cooked SDFs across runs so the (slow) cook only happens once, same as
# the upstream examples -- entries are content-addressed so this is safe to share.
NUT_BOLT_SDF_CACHE_DIR = Path(tempfile.gettempdir()) / "newton_sdf_cache"

NUT_BOLT_SHAPE_CFG = newton.ModelBuilder.ShapeConfig(
    margin=0.0,
    mu=0.01,
    # Hydroelastic supplies the per-contact stiffness for the nut/bolt pair; see
    # newton's example_nut_bolt_hydro.py for the full discussion of this value.
    kh=1e11,
    ke=1e7,
    kd=1e4,
    gap=0.005,
    density=8000.0,
    mu_torsional=0.0,
    mu_rolling=0.0,
    is_hydroelastic=True,
)

# Random placement is kept within this margin of the table's half-extent (0.4m)
# so the bolt/nut never spawn at the very edge of the table.
TABLE_PLACEMENT_HALF_RANGE = 0.3

# Small clearance so the nut doesn't spawn touching the table surface exactly.
NUT_SPAWN_CLEARANCE = 0.002


def _load_mesh_with_sdf(mesh_file: str) -> tuple[newton.Mesh, wp.vec3, float]:
    """Load an OBJ mesh and cook an SDF for it, centered on its own bounding box.

    Mirrors ``load_mesh_with_sdf`` in newton's example_nut_bolt_hydro.py. Also
    returns the mesh's lowest point along Z *before* recentering (i.e. relative
    to the file's own origin), which callers use to sit the object flush on a
    surface regardless of how that origin happens to be authored.
    """
    mesh_data = trimesh.load(mesh_file, force="mesh")
    vertices = np.array(mesh_data.vertices, dtype=np.float32)
    indices = np.array(mesh_data.faces.flatten(), dtype=np.int32)

    min_extent = vertices.min(axis=0)
    max_extent = vertices.max(axis=0)
    center = (min_extent + max_extent) / 2
    vertices = vertices - center

    mesh = newton.Mesh(vertices, indices)
    mesh.build_sdf(
        max_resolution=NUT_BOLT_SDF_MAX_RESOLUTION,
        narrow_band_range=NUT_BOLT_SDF_NARROW_BAND_RANGE,
        margin=NUT_BOLT_SHAPE_CFG.gap,
        scale=(1.0, 1.0, 1.0),
        cache_dir=NUT_BOLT_SDF_CACHE_DIR,
    )
    return mesh, wp.vec3(center), float(min_extent[2])


def _add_mesh_object(
    builder: newton.ModelBuilder,
    mesh: newton.Mesh,
    transform: wp.transform,
    shape_cfg: newton.ModelBuilder.ShapeConfig,
    *,
    body: int | None = None,
    label: str | None = None,
    center_vec: wp.vec3 | None = None,
) -> int:
    """Add a mesh shape, re-locating for the mesh's own recenter offset.

    Mirrors ``add_mesh_object`` in newton's example_nut_bolt_hydro.py, with one
    addition: pass ``body=-1`` to fasten the object in world space (a static
    shape, like the table) instead of creating a new free rigid body for it.
    """
    if center_vec is not None:
        transform = wp.transform(transform.p + wp.quat_rotate(transform.q, center_vec), transform.q)

    if body is None:
        body = builder.add_body(label=label, xform=transform)
        builder.add_shape_mesh(body, mesh=mesh, cfg=shape_cfg)
    else:
        builder.add_shape_mesh(body, mesh=mesh, xform=transform, cfg=shape_cfg)
    return body


def create_tabletop_manipulation_scene(seed: int | None = None) -> newton.Model:
    rng = np.random.default_rng(seed)

    newton.use_coord_layout_targets = True
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.gap = 0.0
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)

    table_height = 0.1
    table_pos = wp.vec3(0.0, -0.5, 0.5 * table_height)
    table_top_center = table_pos + wp.vec3(0.0, 0.0, 0.5 * table_height)
    builder.add_shape_box(
        body=-1,
        hx=0.4,
        hy=0.4,
        hz=0.5 * table_height,
        xform=wp.transform(table_pos),
    )

    robot_base_pos = table_top_center + wp.vec3(-0.5, 0.0, 0.0)
    builder.add_urdf(
        str(FRANKA_URDF_PATH),
        xform=wp.transform(robot_base_pos, wp.quat_identity()),
        floating=False,
        enable_self_collisions=False,
        parse_visuals_as_colliders=False,
    )

    builder.joint_q[:FRANKA_DOF_COUNT] = FRANKA_HOME_Q
    builder.joint_effort_limit[:FRANKA_DOF_COUNT] = FRANKA_EFFORT_LIMITS
    builder.joint_armature[:FRANKA_DOF_COUNT] = FRANKA_MUJOCO_ARMATURE
    # joint_target_q is what Control.joint_target_q gets cloned from at model.control()
    # time -- it's a separate array from joint_q (the starting pose), so it needs its
    # own seed or the first control target defaults to 0 instead of the home pose.
    builder.joint_target_q[:FRANKA_DOF_COUNT] = FRANKA_HOME_Q
    builder.joint_target_ke[:FRANKA_DOF_COUNT] = FRANKA_TARGET_KE
    builder.joint_target_kd[:FRANKA_DOF_COUNT] = FRANKA_TARGET_KD

    def random_table_xy() -> tuple[float, float]:
        dx = rng.uniform(-TABLE_PLACEMENT_HALF_RANGE, TABLE_PLACEMENT_HALF_RANGE)
        dy = rng.uniform(-TABLE_PLACEMENT_HALF_RANGE, TABLE_PLACEMENT_HALF_RANGE)
        return dx, dy

    bolt_file = NUT_BOLT_ASSETS_DIR / f"factory_bolt_{NUT_BOLT_ASSEMBLY}.obj"
    nut_file = NUT_BOLT_ASSETS_DIR / f"factory_nut_{NUT_BOLT_ASSEMBLY}_subdiv_3x.obj"
    bolt_mesh, bolt_center, bolt_min_z = _load_mesh_with_sdf(str(bolt_file))
    nut_mesh, nut_center, nut_min_z = _load_mesh_with_sdf(str(nut_file))

    # Bolt: fastened to the table -- a static shape (body=-1, same as the table
    # itself) so it can never be knocked loose. Its own mesh threads are what let
    # a nut screw down onto it. ``-bolt_min_z`` sits the mesh's own lowest point
    # (its base) flush on the table surface, whatever assembly size is chosen.
    bolt_dx, bolt_dy = random_table_xy()
    bolt_xform = wp.transform(
        table_top_center + wp.vec3(bolt_dx, bolt_dy, -bolt_min_z),
        wp.quat_identity(),
    )
    _add_mesh_object(
        builder, bolt_mesh, bolt_xform, NUT_BOLT_SHAPE_CFG, body=-1, center_vec=bolt_center
    )

    # Nut: a free rigid body, randomly placed elsewhere on the table with a random
    # yaw so it starts unthreaded -- the robot has to pick it up and thread it on.
    nut_dx, nut_dy = random_table_xy()
    nut_xform = wp.transform(
        table_top_center + wp.vec3(nut_dx, nut_dy, -nut_min_z + NUT_SPAWN_CLEARANCE),
        wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), rng.uniform(0.0, 2.0 * np.pi)),
    )
    _add_mesh_object(builder, nut_mesh, nut_xform, NUT_BOLT_SHAPE_CFG, center_vec=nut_center)

    return builder

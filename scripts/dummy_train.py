"""Dummy rollout script for smoke-testing the low-level control pipeline.

This is NOT a real training loop -- there's no policy, no reward, no learning.
It exists to answer one question before any of that gets built: does writing
joint-space position targets into ``control.joint_target_q`` every control
step actually move the Franka arm the way we expect, without the sim blowing
up? Two trajectory modes are provided:

    --mode sine     A small, deterministic joint-space wiggle around the home
                     pose plus a gripper open/close cycle. Reproducible given
                     a fixed seed -- good as a repeatable regression check.
    --mode random    A new random target (small bounded offset from the home
                     pose) resampled every few control steps. Good for a
                     quick "does this survive noisy/unexpected targets"
                     stress test.

Usage:
    python scripts/dummy_train.py --mode sine --steps 300
    python scripts/dummy_train.py --mode random --steps 300 --seed 1
    python scripts/dummy_train.py --mode sine --viewer --viewer-replay
    python scripts/dummy_train.py --mode sine --camera

CUDA graph capture (see newton's own tutorials, e.g. example_robot_panda_hydro.py)
is used automatically on a CUDA device: the physics sub-stepping loop is captured
once and replayed via wp.capture_launch on every subsequent control step, which is
where most of the wall-clock time gets saved once you're stepping thousands of
times in a training loop. Graph capture requires that we write new joint targets
INTO the existing control.joint_target_q buffer (via wp.copy, in-place) rather
than rebinding that attribute to a new array -- the graph only captures kernel
launches, not the Python object identity of `control`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import newton
import numpy as np
import warp as wp

from dex.builder import (
    FRANKA_ARM_DOF_COUNT,
    FRANKA_DOF_COUNT,
    FRANKA_FINGER_CLOSED,
    FRANKA_FINGER_OPEN,
    FRANKA_HOME_Q,
    create_tabletop_manipulation_scene,
)

FPS = 60
SIM_SUBSTEPS = 4

# How far (rad) the sine/random trajectories are allowed to wander from the
# home pose on the arm's 7 joints. Deliberately small and NOT joint-limit-aware
# -- this is a smoke test, not a task -- but small enough to stay well inside
# the Franka's real joint ranges from any home-pose configuration.
ARM_WIGGLE_AMPLITUDE = 0.15

# For --mode random: resample a new target every N control steps rather than
# every single step, so the PD controller has time to actually chase a target
# instead of getting a brand-new one before it can respond.
RANDOM_RESAMPLE_EVERY = 30

# Where .viser recordings get written when --viewer is passed. Kept next to the
# notebook's own recordings/ folder convention (see vis_scene.ipynb's
# make_viewer()), just outside notebooks/ since this is a standalone script.
VIEWER_RECORDING_DIR = Path(__file__).resolve().parents[1] / "recordings"

# Where camera-sensor GIF/video captures get written when --camera is passed.
# Kept separate from VIEWER_RECORDING_DIR since it's a different artifact type
# (rendered RGB frames vs. a scrubbable viser scene recording). Both are
# generated output, not source -- see .gitignore.
CAMERA_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "renders"

# Fixed workspace camera eye/look-at, copied from notebooks/vis_scene.ipynb's
# already-tuned view of this exact scene's table/robot layout (see builder.py).
CAMERA_EYE = wp.vec3(1.1, -0.8, 0.58)
CAMERA_TARGET = wp.vec3(-0.25, -0.45, 0.25)


def build_sim(seed: int | None):
    """Build, finalize, and initialize everything needed to step the scene."""
    builder = create_tabletop_manipulation_scene(seed=seed)
    model = builder.finalize()

    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()

    # Forward kinematics: populate state_0.body_q from the home-pose joint_q set
    # in builder.py. Without this, bodies sit at whatever the URDF's zero-joint
    # rest configuration was, not FRANKA_HOME_Q -- see the camera-render bug from
    # earlier in this project for what that looks like.
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    solver = newton.solvers.SolverMuJoCo(model)

    # control.joint_target_q is NOT just the Franka's 9 actuated URDF joints --
    # ModelBuilder.add_body() (used for the nut, since it's a free-floating
    # rigid body) implicitly calls add_joint_free() to attach it to the world,
    # which appends 7 more joint_q coordinates (3 translation + 4 quaternion).
    # The bolt doesn't add any (it's a static body=-1 shape, not a body at
    # all), but the nut does -- so this array is 9 + 7 = 16 long, laid out as
    # [Franka x9][nut free-joint x7] because builder.py adds the URDF before
    # the nut. That's why the target-write below still needs to slice to the
    # first FRANKA_DOF_COUNT entries rather than assign the whole array --
    # unlike the 04_franka_joint_targets tutorial's scene, which has no extra
    # bodies and so is a plain 9-vector. This assert documents that ordering
    # assumption so it fails loudly instead of silently writing into the
    # wrong slice if builder.py ever changes what gets added, or in what order.
    assert control.joint_target_q.shape[0] >= FRANKA_DOF_COUNT, (
        f"expected at least {FRANKA_DOF_COUNT} joint coords (the Franka's own DOFs come "
        f"first), got shape {control.joint_target_q.shape} -- builder.py may have changed."
    )

    return model, state_0, state_1, control, collision_pipeline, contacts, solver


def build_viewer(model: newton.Model, name: str, port: int):
    """Create a ViewerViser for live viewing plus a replayable .viser recording.

    Mirrors notebooks/vis_scene.ipynb's make_viewer(), minus the Jupyter-iframe
    DPR patching (that's only relevant for embedding in a notebook cell).
    ``verbose=True`` prints the live server URL to the terminal instead, so it
    can be opened in any browser while this script runs.
    """
    from newton.viewer import ViewerViser

    VIEWER_RECORDING_DIR.mkdir(parents=True, exist_ok=True)
    recording_path = VIEWER_RECORDING_DIR / f"{name}.viser"

    viewer = ViewerViser(record_to_viser=str(recording_path), verbose=True, port=port)
    viewer.set_model(model)
    # A view from in front of the robot, looking back across the table --
    # tune to taste. See builder.py for the table/robot layout this frames.
    viewer.set_camera(wp.vec3(0.0, -1.6, 1.1), -20.0, 90.0)
    return viewer, recording_path


def replay_recording(recording_path: Path) -> None:
    """Serve a saved .viser recording locally for scrubbable playback.

    This is the same mechanism ViewerViser.show_notebook() uses internally to
    embed a recording in a Jupyter cell -- outside a notebook there's nothing
    to embed it in, so this just prints the URL and blocks until you're done.
    """
    from newton.viewer import ViewerViser

    url = ViewerViser._serve_viser_recording(str(recording_path))
    print(f"\nReplay server running at: {url}")
    print("Open that URL in a browser to scrub through the recorded rollout.")
    input("Press Enter to stop the replay server and exit... ")


def _compute_look_at_transform(
    eye: wp.vec3, target: wp.vec3, up: wp.vec3 | None = None
) -> wp.transform:
    """Camera transform pointing at ``target``, camera convention -Z forward / +Y up.

    Ported directly from notebooks/vis_scene.ipynb's compute_look_at_transform().
    """
    if up is None:
        up = wp.vec3(0.0, 0.0, 1.0)
    forward = wp.normalize(target - eye)
    right = wp.normalize(wp.cross(forward, up))
    true_up = wp.cross(right, forward)

    rot = np.array(
        [
            [right[0], true_up[0], -forward[0]],
            [right[1], true_up[1], -forward[1]],
            [right[2], true_up[2], -forward[2]],
        ]
    )

    trace = np.trace(rot)
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (rot[2, 1] - rot[1, 2]) * s
        qy = (rot[0, 2] - rot[2, 0]) * s
        qz = (rot[1, 0] - rot[0, 1]) * s
    elif (rot[0, 0] > rot[1, 1]) and (rot[0, 0] > rot[2, 2]):
        s = 2.0 * np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])
        qw = (rot[2, 1] - rot[1, 2]) / s
        qx = 0.25 * s
        qy = (rot[0, 1] + rot[1, 0]) / s
        qz = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])
        qw = (rot[0, 2] - rot[2, 0]) / s
        qx = (rot[0, 1] + rot[1, 0]) / s
        qy = 0.25 * s
        qz = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])
        qw = (rot[1, 0] - rot[0, 1]) / s
        qx = (rot[0, 2] + rot[2, 0]) / s
        qy = (rot[1, 2] + rot[2, 1]) / s
        qz = 0.25 * s

    return wp.transform(eye, wp.quat(qx, qy, qz, qw))


def build_camera_sensor(model: newton.Model, width: int, height: int, fov_deg: float):
    """Set up a SensorTiledCamera exactly like notebooks/vis_scene.ipynb does.

    Returns (sensor, rays, color_image, camera_xform); pass all four straight
    into capture_camera_frame() each time you want a rendered RGB frame. The
    camera is fixed (CAMERA_EYE/CAMERA_TARGET) for the whole rollout -- it
    doesn't track the arm or nut, matching the notebook's static workspace view.
    """
    from newton.sensors import SensorTiledCamera

    sensor = SensorTiledCamera(model)
    sensor.default_render_config.enable_shadows = True
    sensor.default_render_config.enable_ambient_lighting = True
    sensor.utils.create_default_light(
        enable_shadows=True,
        direction=wp.normalize(wp.vec3(-1.0, 1.0, -1.0)),
    )

    rays = sensor.utils.compute_camera_rays_pinhole(width, height, camera_fovs=np.deg2rad(fov_deg))
    color_image = sensor.utils.create_color_image_output(width, height)
    camera_xform = wp.array(
        [[_compute_look_at_transform(CAMERA_EYE, CAMERA_TARGET)]], dtype=wp.transform
    )

    return sensor, rays, color_image, camera_xform


def capture_camera_frame(
    model, state, sensor, rays, color_image, camera_xform, width, height
) -> np.ndarray:
    """Render one RGB frame from the fixed workspace camera.

    The BVH refit is required every call -- unlike the physics solver, the
    camera sensor doesn't automatically pick up where bodies moved to since
    the last render, so this has to happen before every sensor.update() (same
    order as the notebook: refit, then update, then read pixels back).
    """
    model.bvh_refit_shapes(state)
    model.bvh_refit_particles(state)
    sensor.update(state, camera_xform, rays, color_image=color_image)

    raw_pixels = color_image.numpy()[0, 0]
    rgba = raw_pixels.view(np.uint8).reshape(height, width, 4)
    return rgba[
        ..., :3
    ].copy()  # drop alpha; copy so it survives the buffer being reused next frame


def save_camera_capture(frames: list[np.ndarray], output_path: Path, fps: float) -> None:
    """Write captured RGB frames to a GIF (or video, if a suitable imageio plugin
    is installed) via imageio -- already a transitive dependency through viser.
    """
    import imageio.v3 as iio

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".gif":
        iio.imwrite(output_path, frames, duration=1000.0 / fps, loop=0)
    else:
        # e.g. .mp4 -- requires the imageio-ffmpeg plugin: `uv add imageio-ffmpeg`.
        iio.imwrite(output_path, frames, fps=fps)


def sine_target(step: int, frame_dt: float) -> np.ndarray:
    """A small, deterministic, reproducible joint-space wiggle around home."""
    t = step * frame_dt
    target = np.array(FRANKA_HOME_Q, dtype=np.float32)

    # Wiggle the shoulder-lift and elbow joints out of phase with each other;
    # leave the rest of the arm at its home value.
    target[1] += ARM_WIGGLE_AMPLITUDE * np.sin(2.0 * np.pi * 0.2 * t)
    target[3] += ARM_WIGGLE_AMPLITUDE * np.sin(2.0 * np.pi * 0.2 * t + np.pi / 2)

    # Slow open/close cycle on both fingers together.
    grip_alpha = 0.5 * (1.0 + np.sin(2.0 * np.pi * 0.1 * t))
    grip = FRANKA_FINGER_CLOSED + grip_alpha * (FRANKA_FINGER_OPEN - FRANKA_FINGER_CLOSED)
    target[FRANKA_ARM_DOF_COUNT:FRANKA_DOF_COUNT] = grip

    return target


def random_target(rng: np.random.Generator) -> np.ndarray:
    """A new random-but-bounded target, offset from the home pose."""
    target = np.array(FRANKA_HOME_Q, dtype=np.float32)
    offsets = rng.uniform(-ARM_WIGGLE_AMPLITUDE, ARM_WIGGLE_AMPLITUDE, size=FRANKA_ARM_DOF_COUNT)
    target[:FRANKA_ARM_DOF_COUNT] += offsets
    grip = rng.choice([FRANKA_FINGER_CLOSED, FRANKA_FINGER_OPEN])
    target[FRANKA_ARM_DOF_COUNT:FRANKA_DOF_COUNT] = grip
    return target


def run(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)

    model, state_0, state_1, control, collision_pipeline, contacts, solver = build_sim(args.seed)

    frame_dt = 1.0 / args.fps
    sim_dt = frame_dt / args.substeps

    current_target = np.array(FRANKA_HOME_Q, dtype=np.float32)

    viewer = None
    recording_path = None
    if args.viewer:
        viewer, recording_path = build_viewer(model, args.viewer_name, args.viewer_port)

    camera_sensor = None
    camera_frames: list[np.ndarray] = []
    if args.camera:
        camera_sensor = build_camera_sensor(
            model, args.camera_width, args.camera_height, args.camera_fov
        )

    # Graph capture is CUDA-only; fall back to calling run_substeps() directly on CPU
    # (e.g. for local debugging) rather than erroring out.
    use_graph = wp.get_device().is_cuda and not args.no_graph
    graph = None

    # With an ODD substep count under graph capture, a plain state_0/state_1 swap
    # would leave the latest data in whatever Python calls `state_1` after the
    # captured graph replays -- but code outside this closure (the logging below)
    # keeps reading the name `state_0`, which after capture no longer moves. Newton's
    # own examples (e.g. example_nut_bolt_sdf.py) handle this by copying into state_0
    # on the last substep instead of swapping, whenever (graph capture AND odd substeps)
    # -- so the name `state_0` always ends up holding the latest result either way.
    # (The official tutorials don't need this because they hardcode an even substep
    # count; --substeps is a CLI arg here, so it's handled defensively instead.)
    need_state_copy = use_graph and args.substeps % 2 == 1

    def run_substeps():
        nonlocal state_0, state_1
        for i in range(args.substeps):
            state_0.clear_forces()
            collision_pipeline.collide(state_0, contacts)
            solver.step(
                state_in=state_0, state_out=state_1, control=control, contacts=contacts, dt=sim_dt
            )
            if need_state_copy and i == args.substeps - 1:
                state_0.assign(state_1)
            else:
                state_0, state_1 = state_1, state_0

    print(
        f"Device: {wp.get_device()} | graph capture: {use_graph} | "
        f"mode: {args.mode} | steps: {args.steps}"
    )

    sim_time = 0.0

    for step in range(args.steps):
        if args.mode == "sine":
            current_target = sine_target(step, frame_dt)
        elif args.mode == "random":
            if step % RANDOM_RESAMPLE_EVERY == 0:
                current_target = random_target(rng)
        else:
            raise ValueError(f"Unknown mode: {args.mode}")

        # Write the new target INTO the existing control.joint_target_q buffer --
        # required for graph capture/replay to see the update (see module docstring).
        # Only the leading FRANKA_DOF_COUNT entries belong to the Franka; the rest
        # belong to the nut's auto-added free joint (see the comment in build_sim),
        # so this has to be a slice-copy rather than a whole-array .assign() --
        # unlike the 04_franka_joint_targets tutorial, whose scene has no extra
        # bodies and so can assign the whole array directly.
        wp.copy(
            dest=control.joint_target_q[:FRANKA_DOF_COUNT],
            src=wp.array(current_target, dtype=wp.float32),
        )

        if use_graph:
            if graph is None:
                with wp.ScopedCapture() as capture:
                    run_substeps()
                graph = capture.graph
            else:
                wp.capture_launch(graph)
        else:
            run_substeps()

        sim_time += frame_dt

        if viewer is not None:
            # Always logged OUTSIDE the captured graph -- log_state() reads state_0
            # back to the host (.numpy()) each frame, which the graph itself never
            # does, matching how the official examples split step()/render() into
            # two separate calls (render() runs every frame regardless of capture).
            viewer.begin_frame(sim_time)
            viewer.log_state(state_0)
            viewer.end_frame()

        if camera_sensor is not None and step % args.camera_every == 0:
            sensor, rays, color_image, camera_xform = camera_sensor
            frame = capture_camera_frame(
                model,
                state_0,
                sensor,
                rays,
                color_image,
                camera_xform,
                args.camera_width,
                args.camera_height,
            )
            camera_frames.append(frame)

        if step % args.log_every == 0:
            joint_q = state_0.joint_q.numpy()[:FRANKA_DOF_COUNT]
            tracking_error = np.linalg.norm(joint_q - current_target)
            print(
                f"step {step:5d} | t={step * frame_dt:6.2f}s | "
                f"target-tracking error = {tracking_error:.4f}"
            )

    # Lightweight pass/fail check: nothing should have gone non-finite (NaN/inf),
    # which is the usual symptom of a badly-tuned gain or an interpenetration
    # explosion in the initial mesh contact (see the SDF-mesh nut/bolt discussion).
    body_q = state_0.body_q.numpy()
    finite = np.all(np.isfinite(body_q))
    print(f"\nFinal state finite: {finite} ({'PASS' if finite else 'FAIL -- sim likely diverged'})")

    if viewer is not None:
        viewer.close()  # flushes and writes the .viser recording to disk
        print(f"Visualization recording saved to: {recording_path}")
        if args.viewer_replay:
            replay_recording(recording_path)

    if camera_sensor is not None:
        if camera_frames:
            output_path = CAMERA_OUTPUT_DIR / args.camera_out
            save_camera_capture(camera_frames, output_path, fps=args.camera_fps)
            print(f"Camera capture saved to: {output_path} ({len(camera_frames)} frames)")
        else:
            print("--camera was set but no frames were captured (check --camera-every vs --steps).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=["sine", "random"], default="sine")
    parser.add_argument(
        "--steps", type=int, default=300, help="Number of control steps (frames) to run."
    )
    parser.add_argument("--fps", type=float, default=FPS, help="Control frequency [Hz].")
    parser.add_argument(
        "--substeps", type=int, default=SIM_SUBSTEPS, help="Physics substeps per control step."
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for scene randomization and --mode random."
    )
    parser.add_argument(
        "--log-every", type=int, default=30, help="Print tracking diagnostics every N steps."
    )
    parser.add_argument(
        "--no-graph", action="store_true", help="Disable CUDA graph capture even if available."
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Launch a ViewerViser visualization and save a .viser recording.",
    )
    parser.add_argument(
        "--viewer-name", default="dummy_train", help="Base filename for the saved .viser recording."
    )
    parser.add_argument(
        "--viewer-port", type=int, default=8080, help="Port for the live ViewerViser web server."
    )
    parser.add_argument(
        "--viewer-replay",
        action="store_true",
        help=(
            "After the rollout finishes, serve the saved recording locally for scrubbable playback."
        ),
    )
    parser.add_argument(
        "--camera",
        action="store_true",
        help="Render SensorTiledCamera RGB frames and save them as a GIF.",
    )
    parser.add_argument(
        "--camera-every", type=int, default=2, help="Capture a camera frame every N control steps."
    )
    parser.add_argument(
        "--camera-out",
        default="dummy_train.gif",
        help="Output filename (written under renders/) for the capture.",
    )
    parser.add_argument("--camera-width", type=int, default=640, help="Camera image width [px].")
    parser.add_argument("--camera-height", type=int, default=480, help="Camera image height [px].")
    parser.add_argument(
        "--camera-fov", type=float, default=58.0, help="Camera field of view [deg]."
    )
    parser.add_argument(
        "--camera-fps", type=float, default=15.0, help="Playback frame rate for the saved GIF."
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())

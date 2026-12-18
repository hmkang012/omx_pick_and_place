"""Run ROBOTIS OMX Pick & Place in MuJoCo (interactive viewer or headless verification).

macOS interactive viewer usage:
    .venv/bin/mjpython main.py

Headless verification & GIF export:
    .venv/bin/python main.py --headless --record outputs/pick_and_place.gif
"""

import argparse
from pathlib import Path
import sys
import time
import mujoco
import mujoco.viewer
import numpy as np

# Allow running directly without editable install
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from omx_pnp.config import DEFAULT_TASKS, PickPlaceConfig
from omx_pnp.fsm import FSMState, PickAndPlaceFSM
from omx_pnp.kinematics import OMXKinematics
from omx_pnp.robot_interface import MuJoCoOMXInterface


def print_verification_report(
    robot: MuJoCoOMXInterface,
    max_lift_z: dict,
    tasks=DEFAULT_TASKS,
    pos_threshold: float = 0.015,
) -> bool:
    """Check whether each object was lifted and placed accurately inside its target zone."""
    print("\n=== Pick & Place Verification Report ===")
    all_passed = True
    for task in tasks:
        final_pos = robot.get_body_position(task.object_name)
        target_pos = np.array(task.place_pos, dtype=np.float64)
        xy_err = float(np.linalg.norm(final_pos[:2] - target_pos[:2]))
        z_err = abs(float(final_pos[2] - target_pos[2]))
        lifted_z = max_lift_z.get(task.object_name, 0.0)
        passed = (lifted_z > 0.06) and (xy_err < pos_threshold) and (z_err < 0.005)
        all_passed = all_passed and passed
        status = "PASS" if passed else "FAIL"
        print(
            f"  [{status}] {task.object_name}: "
            f"max_lift_z={lifted_z*1000:.1f} mm, "
            f"final={np.round(final_pos, 4)}, target={np.round(target_pos, 4)}, "
            f"xy_err={xy_err*1000:.2f} mm, z_err={z_err*1000:.2f} mm"
        )
    print(f"Overall result: {'ALL PASSED' if all_passed else 'FAILED'}")
    return all_passed


def run_headless(
    robot: MuJoCoOMXInterface,
    fsm: PickAndPlaceFSM,
    record_path: str = "",
    save_frames_dir: str = "",
    camera: str = "overview",
) -> bool:
    """Run Pick & Place without GUI, optionally recording a GIF and keyframe PNGs."""
    renderer = None
    frames = []
    if record_path or save_frames_dir:
        renderer = mujoco.Renderer(robot.model, height=480, width=640)
    if save_frames_dir:
        Path(save_frames_dir).mkdir(parents=True, exist_ok=True)

    max_lift_z = {t.object_name: 0.0 for t in fsm.tasks}
    last_state = None
    last_frame_time = -1.0
    frame_interval = 1.0 / 20.0  # 20 FPS for GIF

    max_sim_time = 30.0
    while not fsm.is_done and robot.sim_time < max_sim_time:
        if fsm.state != last_state:
            print(f"[t={robot.sim_time:5.2f}s] Task {fsm.task_idx + 1}/{len(fsm.tasks)} -> {fsm.state.name}")
            if save_frames_dir and renderer is not None and fsm.state in (
                FSMState.INIT_HOME,
                FSMState.DESCEND_GRASP,
                FSMState.SETTLE_GRASP,
                FSMState.MOVE_PRE_PLACE,
                FSMState.DESCEND_PLACE,
                FSMState.RETREAT_UP,
            ):
                import imageio.v2 as imageio

                renderer.update_scene(robot.data, camera=camera)
                img = renderer.render()
                out = Path(save_frames_dir) / f"t{fsm.task_idx + 1}_{fsm.state.name.lower()}.png"
                imageio.imwrite(out, img)
            last_state = fsm.state

        fsm.update()
        robot.step()

        for task in fsm.tasks:
            z = float(robot.get_body_position(task.object_name)[2])
            if z > max_lift_z[task.object_name]:
                max_lift_z[task.object_name] = z

        if record_path and renderer is not None and (robot.sim_time - last_frame_time) >= frame_interval:
            renderer.update_scene(robot.data, camera=camera)
            frames.append(renderer.render().copy())
            last_frame_time = robot.sim_time

    # Let final state settle for 0.3 s
    settle_end = robot.sim_time + 0.3
    while robot.sim_time < settle_end:
        fsm.update()
        robot.step()

    if save_frames_dir and renderer is not None:
        import imageio.v2 as imageio

        renderer.update_scene(robot.data, camera=camera)
        imageio.imwrite(Path(save_frames_dir) / "final_done.png", renderer.render())

    if record_path and frames:
        import imageio.v2 as imageio

        Path(record_path).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(record_path, frames, fps=20, loop=0)
        print(f"Saved animation ({len(frames)} frames) to {record_path}")

    if renderer is not None:
        renderer.close()

    return print_verification_report(robot, max_lift_z, tasks=fsm.tasks)


def run_viewer(robot: MuJoCoOMXInterface, fsm: PickAndPlaceFSM, hold_at_end: bool = True) -> bool:
    """Run Pick & Place with MuJoCo interactive viewer (use `mjpython` on macOS)."""
    max_lift_z = {t.object_name: 0.0 for t in fsm.tasks}
    last_state = None

    with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -28
        viewer.cam.distance = 0.65
        viewer.cam.lookat[:] = [0.14, 0.02, 0.08]

        while viewer.is_running():
            step_start = time.perf_counter()

            if fsm.state != last_state:
                print(f"[t={robot.sim_time:5.2f}s] Task {fsm.task_idx + 1}/{len(fsm.tasks)} -> {fsm.state.name}")
                last_state = fsm.state

            fsm.update()
            robot.step()

            for task in fsm.tasks:
                z = float(robot.get_body_position(task.object_name)[2])
                if z > max_lift_z[task.object_name]:
                    max_lift_z[task.object_name] = z

            viewer.sync()

            if fsm.is_done and not hold_at_end:
                break

            elapsed = time.perf_counter() - step_start
            sleep_dt = robot.dt - elapsed
            if sleep_dt > 0:
                time.sleep(sleep_dt)

    return print_verification_report(robot, max_lift_z, tasks=fsm.tasks)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ROBOTIS OMX Pick & Place in MuJoCo")
    parser.add_argument("--headless", action="store_true", help="Run without interactive viewer")
    parser.add_argument("--record", type=str, default="", help="Save GIF animation path (headless mode)")
    parser.add_argument("--save-frames", type=str, default="", help="Save keyframe PNGs to directory (headless mode)")
    parser.add_argument("--camera", type=str, default="overview", choices=["overview", "top_down"], help="Render camera")
    parser.add_argument("--single", action="store_true", help="Run only the first cube Pick & Place task")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tasks = DEFAULT_TASKS[:1] if args.single else DEFAULT_TASKS

    robot = MuJoCoOMXInterface()
    robot.reset()
    kinematics = OMXKinematics()
    fsm = PickAndPlaceFSM(robot=robot, kinematics=kinematics, tasks=tasks, config=PickPlaceConfig())

    if args.headless:
        ok = run_headless(
            robot=robot,
            fsm=fsm,
            record_path=args.record,
            save_frames_dir=args.save_frames,
            camera=args.camera,
        )
    else:
        ok = run_viewer(robot=robot, fsm=fsm)

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

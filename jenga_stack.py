"""ROBOTIS OMX Eye-in-Hand RGB Vision + Vertical Jenga Stacking in MuJoCo.

macOS interactive 3D viewer:
    .venv/bin/mjpython jenga_stack.py

Headless verification + GIF + wrist camera debug image:
    .venv/bin/python jenga_stack.py --headless --record outputs/jenga_stack.gif --save-frames outputs/jenga_frames
"""

import argparse
from pathlib import Path
import sys
import time
import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from omx_pnp.config import (
    GRIPPER_OPEN_RAD,
    JENGA_HEIGHT,
    JENGA_HOME_Q_ARM,
    SCENE_JENGA_XML,
)
from omx_pnp.jenga_fsm import JengaFSMState, JengaStackConfig, VerticalJengaStackFSM
from omx_pnp.kinematics import OMXKinematics
from omx_pnp.robot_interface import MuJoCoOMXInterface
from omx_pnp.vision import JengaRGBDetector, MuJoCoWristCamera


def verify_vertical_stack(
    robot: MuJoCoOMXInterface,
    stack_xy: tuple,
    expected_blocks: int = 2,
    block_names=("jenga_1", "jenga_2"),
    xy_tol: float = 0.012,
    z_tol: float = 0.006,
    tilt_tol_deg: float = 8.0,
) -> bool:
    """Verify `expected_blocks` standing Jenga blocks are stacked vertically upright at stack_xy."""
    print(f"\n=== Vertical Jenga Stack Verification Report (target: {expected_blocks} block(s)) ===")
    target_xy = np.array(stack_xy, dtype=np.float64)

    # Collect blocks that are near the target stack zone (or top `expected_blocks` closest to stack_xy)
    candidates = []
    for name in block_names:
        bid = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, name)
        pos = robot.data.xpos[bid].copy()
        rot = robot.data.xmat[bid].reshape(3, 3)
        cos_tilt = float(np.clip(abs(rot[2, 2]), -1.0, 1.0))
        tilt_deg = float(np.rad2deg(np.arccos(cos_tilt)))
        xy_err = float(np.linalg.norm(pos[:2] - target_xy))
        candidates.append((xy_err, pos[2], name, pos, tilt_deg))

    # Pick the `expected_blocks` blocks closest to stack_xy, then sort by z height (level 0, 1, ...)
    candidates.sort(key=lambda x: x[0])
    stacked = sorted(candidates[:expected_blocks], key=lambda x: x[1])

    all_passed = True
    for level, (xy_err, _, name, pos, tilt_deg) in enumerate(stacked):
        expected_z = (level + 0.5) * JENGA_HEIGHT
        z_err = abs(float(pos[2] - expected_z))
        passed = (xy_err < xy_tol) and (z_err < z_tol) and (tilt_deg < tilt_tol_deg)
        all_passed = all_passed and passed
        status = "PASS" if passed else "FAIL"
        print(
            f"  [{status}] Level {level + 1} ({name}): "
            f"pos={np.round(pos, 4)}, exp_z={expected_z:.4f}, "
            f"xy_err={xy_err*1000:.2f} mm, z_err={z_err*1000:.2f} mm, tilt={tilt_deg:.2f} deg"
        )

    tower_top_mm = max(s[3][2] for s in stacked) * 1000.0 + (JENGA_HEIGHT * 500.0) if stacked else 0.0
    print(f"Final vertical tower height: {tower_top_mm:.1f} mm (expected {expected_blocks*JENGA_HEIGHT*1000:.1f} mm)")
    print(f"Overall result: {'ALL PASSED' if all_passed else 'FAILED'}")
    return all_passed


def run_headless(
    robot: MuJoCoOMXInterface,
    fsm: VerticalJengaStackFSM,
    record_path: str = "",
    save_frames_dir: str = "",
    camera: str = "overview",
) -> bool:
    renderer = None
    frames = []
    if record_path or save_frames_dir:
        renderer = mujoco.Renderer(robot.model, height=480, width=640)
    if save_frames_dir:
        Path(save_frames_dir).mkdir(parents=True, exist_ok=True)

    last_state = None
    last_frame_time = -1.0
    frame_interval = 1.0 / 20.0
    max_sim_time = 60.0

    while not fsm.is_done and robot.sim_time < max_sim_time:
        if fsm.state != last_state:
            print(
                f"[t={robot.sim_time:5.2f}s] Block {fsm.block_idx + 1}/{max(1, len(fsm.detected_blocks))} -> {fsm.state.name}"
            )
            if save_frames_dir and renderer is not None and fsm.state in (
                JengaFSMState.SETTLE_SCAN,
                JengaFSMState.SETTLE_GRASP,
                JengaFSMState.MOVE_ABOVE_PLACE,
                JengaFSMState.OPEN_RELEASE,
                JengaFSMState.RETREAT_BACK,
            ):
                import imageio.v2 as imageio

                renderer.update_scene(robot.data, camera=camera)
                out = Path(save_frames_dir) / f"b{fsm.block_idx + 1}_{fsm.state.name.lower()}.png"
                imageio.imwrite(out, renderer.render())
            last_state = fsm.state

        fsm.update()
        robot.step()

        if record_path and renderer is not None and (robot.sim_time - last_frame_time) >= frame_interval:
            renderer.update_scene(robot.data, camera=camera)
            frames.append(renderer.render().copy())
            last_frame_time = robot.sim_time

    # Settle for 0.8 s to confirm the tall vertical tower stands stably on its own!
    settle_end = robot.sim_time + 0.8
    while robot.sim_time < settle_end:
        fsm.update()
        robot.step()
        if record_path and renderer is not None and (robot.sim_time - last_frame_time) >= frame_interval:
            renderer.update_scene(robot.data, camera=camera)
            frames.append(renderer.render().copy())
            last_frame_time = robot.sim_time

    if save_frames_dir and renderer is not None:
        import imageio.v2 as imageio

        renderer.update_scene(robot.data, camera=camera)
        imageio.imwrite(Path(save_frames_dir) / "final_tower.png", renderer.render())
        renderer.update_scene(robot.data, camera="tower_side")
        imageio.imwrite(Path(save_frames_dir) / "final_tower_side.png", renderer.render())

    if record_path and frames:
        import imageio.v2 as imageio

        Path(record_path).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(record_path, frames, fps=20, loop=0)
        print(f"Saved animation ({len(frames)} frames) to {record_path}")

    if renderer is not None:
        renderer.close()

    return verify_vertical_stack(robot, stack_xy=fsm.cfg.stack_xy, expected_blocks=fsm.cfg.max_blocks)


def run_viewer(robot: MuJoCoOMXInterface, fsm: VerticalJengaStackFSM) -> bool:
    last_state = None
    with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
        viewer.cam.azimuth = 130
        viewer.cam.elevation = -22
        viewer.cam.distance = 0.72
        viewer.cam.lookat[:] = [0.16, 0.02, 0.12]

        while viewer.is_running():
            step_start = time.perf_counter()

            if fsm.state != last_state:
                print(
                    f"[t={robot.sim_time:5.2f}s] Block {fsm.block_idx + 1}/{max(1, len(fsm.detected_blocks))} -> {fsm.state.name}"
                )
                last_state = fsm.state

            fsm.update()
            robot.step()
            viewer.sync()

            elapsed = time.perf_counter() - step_start
            sleep_dt = robot.dt - elapsed
            if sleep_dt > 0:
                time.sleep(sleep_dt)

    return verify_vertical_stack(robot, stack_xy=fsm.cfg.stack_xy, expected_blocks=fsm.cfg.max_blocks)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ROBOTIS OMX Eye-in-Hand Vertical Jenga Stacking")
    parser.add_argument("--headless", action="store_true", help="Run without interactive viewer")
    parser.add_argument("--record", type=str, default="", help="Save GIF animation path (headless mode)")
    parser.add_argument("--save-frames", type=str, default="", help="Save keyframe PNGs to directory (headless mode)")
    parser.add_argument("--camera", type=str, default="overview", choices=["overview", "tower_side", "wrist_cam"])
    parser.add_argument("--vision-dir", type=str, default="outputs/vision", help="Directory for wrist_cam debug PNG")
    parser.add_argument("--blocks", type=int, default=2, help="Number of standing Jenga blocks to stack (1-2)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    robot = MuJoCoOMXInterface(scene_xml=SCENE_JENGA_XML)
    robot.reset(q_arm=JENGA_HOME_Q_ARM, q_gripper=GRIPPER_OPEN_RAD)
    kinematics = OMXKinematics()
    wrist_cam = MuJoCoWristCamera(robot.model, robot.data)
    detector = JengaRGBDetector(kinematics=kinematics)

    cfg = JengaStackConfig(max_blocks=args.blocks)
    fsm = VerticalJengaStackFSM(
        robot=robot,
        kinematics=kinematics,
        camera=wrist_cam,
        detector=detector,
        config=cfg,
        vision_debug_dir=Path(args.vision_dir) if args.vision_dir else None,
    )

    try:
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
    finally:
        wrist_cam.close()

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

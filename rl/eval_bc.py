"""Watch a trained Pure BC (Imitation Learning) policy live in the MuJoCo interactive 3D viewer.

macOS usage:
    .venv/bin/mjpython rl/eval_bc.py --task place --model pretrained/place/bc_model.pt
Windows / Linux usage:
    python rl/eval_bc.py --task place --model pretrained/place/bc_model.pt
"""

import argparse
from pathlib import Path
import sys
import time
import mujoco.viewer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "rl"))

from omx_pnp.rl_env import OMXJengaEnv
from train_bc import load_bc_policy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize trained Pure BC policy in MuJoCo viewer")
    parser.add_argument("--task", type=str, default="place", choices=["place", "stack2"])
    parser.add_argument("--model", type=str, required=True, help="Path to trained BC .pt checkpoint")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = OMXJengaEnv(task=args.task)
    policy = load_bc_policy(Path(args.model))

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.azimuth = 130
        viewer.cam.elevation = -22
        viewer.cam.distance = 0.72
        viewer.cam.lookat[:] = [0.16, 0.02, 0.10]

        for ep in range(args.episodes):
            if not viewer.is_running():
                break
            obs, info = env.reset(seed=args.seed + ep)
            print(f"\n[BC Episode {ep + 1}/{args.episodes}] spawn_xy={info['spawn_xy'].round(4)}")
            done = False
            while not done and viewer.is_running():
                t0 = time.perf_counter()
                action = policy.predict(obs)
                obs, _, terminated, truncated, info = env.step(action)
                viewer.sync()
                done = terminated or truncated
                sleep_dt = (env.n_substeps * env.model.opt.timestep) - (time.perf_counter() - t0)
                if sleep_dt > 0:
                    time.sleep(sleep_dt)
            print(
                f"  Result: {'SUCCESS' if info['is_success'] else 'FAIL'} | "
                f"xy_err={info['xy_err_mm']:.2f} mm, tilt={info['tilt_deg']:.2f} deg, t={info['sim_time']:.2f}s"
            )
            time.sleep(0.8)

    env.close()


if __name__ == "__main__":
    main()

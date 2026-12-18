"""Fair apples-to-apples benchmark: IK+FSM Baseline vs Trained SAC Policy.

Evaluates both controllers on the EXACT same randomized standing Jenga spawn
positions (and optional observation noise), outputs a quantitative table,
CSV report, comparison bar chart, and optional comparison GIFs.

Usage:
    .venv/bin/python rl/compare_ik_vs_sac.py \
        --task place \
        --sac-model outputs/rl/sac_place/best_model.zip \
        --episodes 20
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import List
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import SAC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from omx_pnp.rl_env import OMXJengaEnv


@dataclass
class EpisodeMetrics:
    success: bool
    xy_err_mm: float
    z_err_mm: float
    tilt_deg: float
    sim_time: float
    steps: int


def run_ik_fsm_episode(
    env: OMXJengaEnv,
    spawn_xy: np.ndarray,
    seed: int,
    obs_noise_std: float = 0.0,
    record_frames: bool = False,
):
    """Run our deterministic IK+FSM waypoint controller inside the exact same OMXJengaEnv."""
    obs, _ = env.reset(seed=seed, options={"spawn_xy": spawn_xy})
    rng = np.random.default_rng(seed + 7777)

    # Simulate vision estimate (with optional noise matching RL's obs_noise_std)
    est_xy = spawn_xy + rng.normal(0.0, obs_noise_std, size=2)
    goal_pos = env.goal_pos.copy()

    v_pick = est_xy - np.array([-0.01125, 0.0])
    u_pick = v_pick / max(1e-6, np.linalg.norm(v_pick))
    v_goal = goal_pos[:2] - np.array([-0.01125, 0.0])
    u_goal = v_goal / max(1e-6, np.linalg.norm(v_goal))

    grasp_z = 0.040
    place_z = goal_pos[2] + 0.0035
    lift_z = max(0.115, place_z + 0.025)

    pre_grasp = np.array([est_xy[0] - 0.045 * u_pick[0], est_xy[1] - 0.045 * u_pick[1], grasp_z])
    grasp_pt = np.array([est_xy[0], est_xy[1], grasp_z])
    lift_pt = np.array([est_xy[0], est_xy[1], lift_z])
    above_goal = np.array([goal_pos[0], goal_pos[1], lift_z])
    place_pt = np.array([goal_pos[0], goal_pos[1], place_z])
    retreat_pt = np.array([goal_pos[0] - 0.055 * u_goal[0], goal_pos[1] - 0.055 * u_goal[1], place_z + 0.005])

    waypoints = [
        (pre_grasp, +1.0, 2),
        (grasp_pt, +1.0, 2),
        (grasp_pt, -1.0, 6),
        (lift_pt, -1.0, 2),
        (above_goal, -1.0, 2),
        (place_pt, -1.0, 3),
        (place_pt, +1.0, 6),
        (retreat_pt, +1.0, 8),
    ]

    frames = []
    wp_idx = 0
    hold = 0
    done = False
    info = {}
    steps = 0

    while not done:
        if wp_idx < len(waypoints):
            tgt_tcp, grip_act, hold_req = waypoints[wp_idx]
            diff = tgt_tcp - env._tcp_target
            dist = float(np.linalg.norm(diff))
            step_vec = np.clip(diff / env.max_delta_pos, -1.0, 1.0)
            action = np.array([step_vec[0], step_vec[1], step_vec[2], grip_act], dtype=np.float32)
            if dist < 0.003:
                hold += 1
                if hold >= hold_req:
                    wp_idx += 1
                    hold = 0
        else:
            action = np.array([0.0, 0.0, 0.0, +1.0], dtype=np.float32)

        obs, _, terminated, truncated, info = env.step(action)
        steps += 1
        if record_frames:
            frame = env.render()
            if frame is not None:
                frames.append(frame)
        done = terminated or truncated

    metrics = EpisodeMetrics(
        success=bool(info["is_success"]),
        xy_err_mm=float(info["xy_err_mm"]),
        z_err_mm=float(info["z_err_mm"]),
        tilt_deg=float(info["tilt_deg"]),
        sim_time=float(info["sim_time"]),
        steps=steps,
    )
    return metrics, frames


def run_sac_episode(
    env: OMXJengaEnv,
    model: SAC,
    spawn_xy: np.ndarray,
    seed: int,
    record_frames: bool = False,
):
    obs, _ = env.reset(seed=seed, options={"spawn_xy": spawn_xy})
    frames = []
    done = False
    info = {}
    steps = 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        steps += 1
        if record_frames:
            frame = env.render()
            if frame is not None:
                frames.append(frame)
        done = terminated or truncated

    metrics = EpisodeMetrics(
        success=bool(info["is_success"]),
        xy_err_mm=float(info["xy_err_mm"]),
        z_err_mm=float(info["z_err_mm"]),
        tilt_deg=float(info["tilt_deg"]),
        sim_time=float(info["sim_time"]),
        steps=steps,
    )
    return metrics, frames


def summarize(name: str, items: List[EpisodeMetrics]) -> dict:
    succ_rate = 100.0 * np.mean([m.success for m in items])
    succ_only = [m for m in items if m.success]
    ref = succ_only if succ_only else items
    return {
        "method": name,
        "episodes": len(items),
        "success_rate_pct": float(succ_rate),
        "xy_err_mm_mean": float(np.mean([m.xy_err_mm for m in ref])),
        "z_err_mm_mean": float(np.mean([m.z_err_mm for m in ref])),
        "tilt_deg_mean": float(np.mean([m.tilt_deg for m in ref])),
        "sim_time_s_mean": float(np.mean([m.sim_time for m in ref])),
    }


def save_comparison_chart(ik_sum: dict, sac_sum: dict, out_png: Path, task: str) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    methods = ["IK + FSM", "SAC (RL)"]
    colors = ["#2563eb", "#ea580c"]

    specs = [
        ("Success Rate (%)", "success_rate_pct", (0, 110)),
        ("XY Error (mm, lower=better)", "xy_err_mm_mean", None),
        ("Tilt Angle (deg, lower=better)", "tilt_deg_mean", None),
        ("Episode Time (s, lower=better)", "sim_time_s_mean", None),
    ]
    for ax, (title, key, ylim) in zip(axes, specs):
        vals = [ik_sum[key], sac_sum[key]]
        bars = ax.bar(methods, vals, color=colors, width=0.55)
        ax.set_title(title, fontsize=10)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.3)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(0.02 * (max(vals) + 1e-3), 0.1),
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle(f"ROBOTIS OMX Jenga ({task}) — IK+FSM Baseline vs SAC RL", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved comparison chart to {out_png}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark IK+FSM vs Trained SAC on identical random spawns")
    parser.add_argument("--task", type=str, default="place", choices=["place", "stack2"])
    parser.add_argument("--sac-model", type=str, required=True, help="Path to trained SAC .zip model")
    parser.add_argument("--episodes", type=int, default=20, help="Number of shared randomized test episodes")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--obs-noise-mm", type=float, default=0.0, help="Optional Gaussian position noise (mm)")
    parser.add_argument("--record", action="store_true", help="Save GIF of episode 0 for both IK+FSM and SAC")
    parser.add_argument("--out-dir", type=str, default="outputs/rl", help="Output directory for charts/CSV/GIFs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_noise_m = args.obs_noise_mm / 1000.0

    render_mode = "rgb_array" if args.record else None
    env_ik = OMXJengaEnv(task=args.task, render_mode=render_mode, obs_noise_std=0.0)
    env_sac = OMXJengaEnv(task=args.task, render_mode=render_mode, obs_noise_std=obs_noise_m)
    model = SAC.load(args.sac_model, device="cpu")

    # Generate identical randomized standing Jenga spawn positions for both methods
    rng = np.random.default_rng(args.seed)
    spawns = [
        np.array(
            [
                rng.uniform(env_ik.x_range[0], env_ik.x_range[1]),
                rng.uniform(env_ik.y_range[0], env_ik.y_range[1]),
            ],
            dtype=np.float64,
        )
        for _ in range(args.episodes)
    ]

    ik_results: List[EpisodeMetrics] = []
    sac_results: List[EpisodeMetrics] = []

    for i, spawn_xy in enumerate(spawns):
        rec = args.record and (i == 0)
        m_ik, f_ik = run_ik_fsm_episode(env_ik, spawn_xy, seed=args.seed + i, obs_noise_std=obs_noise_m, record_frames=rec)
        m_sac, f_sac = run_sac_episode(env_sac, model, spawn_xy, seed=args.seed + i, record_frames=rec)
        ik_results.append(m_ik)
        sac_results.append(m_sac)

        if rec:
            import imageio.v2 as imageio

            if f_ik:
                imageio.mimsave(out_dir / f"ik_fsm_{args.task}_ep0.gif", f_ik, fps=20, loop=0)
            if f_sac:
                imageio.mimsave(out_dir / f"sac_{args.task}_ep0.gif", f_sac, fps=20, loop=0)
            print(f"Saved episode-0 GIFs to {out_dir}")

    ik_sum = summarize("IK+FSM", ik_results)
    sac_sum = summarize("SAC (RL)", sac_results)

    print(f"\n=== Benchmark Results: task='{args.task}', episodes={args.episodes}, noise={args.obs_noise_mm:.1f} mm ===")
    header = f"{'Method':<12} | {'Success (%)':>11} | {'XY Err (mm)':>11} | {'Z Err (mm)':>10} | {'Tilt (deg)':>10} | {'Time (s)':>8}"
    print(header)
    print("-" * len(header))
    for s in (ik_sum, sac_sum):
        print(
            f"{s['method']:<12} | {s['success_rate_pct']:11.1f} | {s['xy_err_mm_mean']:11.2f} | "
            f"{s['z_err_mm_mean']:10.2f} | {s['tilt_deg_mean']:10.2f} | {s['sim_time_s_mean']:8.2f}"
        )

    csv_path = out_dir / f"comparison_{args.task}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ik_sum.keys()))
        writer.writeheader()
        writer.writerow(ik_sum)
        writer.writerow(sac_sum)
    print(f"Saved CSV summary to {csv_path}")

    save_comparison_chart(ik_sum, sac_sum, out_dir / f"comparison_{args.task}.png", task=args.task)

    env_ik.close()
    env_sac.close()


if __name__ == "__main__":
    main()

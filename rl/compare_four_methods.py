"""4-Way Apples-to-Apples Benchmark:
  1) Classical Control:   IK + FSM
  2) Imitation Learning:  Pure Behavior Cloning (BC)
  3) Pure RL:             Pure Soft Actor-Critic (SAC, zero demos)
  4) Hybrid RL:           BC + SAC (Imitation Init + Critic Warm-up + Online SAC)

Evaluates all 4 methods on the EXACT same randomized standing Jenga spawn positions.

Usage:
    .venv/bin/python rl/compare_four_methods.py \
        --task place \
        --bc-model outputs/rl/bc_place/bc_model.pt \
        --sac-model outputs/rl/sac_place_pbrs/best_model.zip \
        --bcsac-model outputs/rl/bc_sac_place/best_model.zip \
        --episodes 20 --record
"""

import argparse
import csv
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
sys.path.insert(0, str(PROJECT_ROOT / "rl"))

from omx_pnp.rl_env import OMXJengaEnv
from compare_ik_vs_sac import run_ik_fsm_episode, run_sac_episode, summarize
from compare_three_methods import run_bc_episode
from train_bc import load_bc_policy


def save_4way_chart(summaries: List[dict], out_png: Path, task: str) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(17.0, 4.2))
    methods = [s["method"] for s in summaries]
    colors = ["#2563eb", "#7c3aed", "#ea580c", "#16a34a"]

    specs = [
        ("Success Rate (%)", "success_rate_pct", (0, 114)),
        ("XY Error (mm, lower=better)", "xy_err_mm_mean", None),
        ("Tilt Angle (deg, lower=better)", "tilt_deg_mean", None),
        ("Episode Time (s, lower=better)", "sim_time_s_mean", None),
    ]
    for ax, (title, key, ylim) in zip(axes, specs):
        vals = [s[key] for s in summaries]
        bars = ax.bar(methods, vals, color=colors, width=0.58)
        ax.set_title(title, fontsize=10.5)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=8.5)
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

    fig.suptitle(
        f"ROBOTIS OMX Jenga ({task}) — 4-Way Comparison: Classical vs BC vs Pure SAC vs BC+SAC",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved 4-way comparison chart to {out_png}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="4-Way Benchmark: IK+FSM vs BC vs Pure SAC vs BC+SAC")
    parser.add_argument("--task", type=str, default="place", choices=["place", "stack2"])
    parser.add_argument("--bc-model", type=str, required=True)
    parser.add_argument("--sac-model", type=str, required=True)
    parser.add_argument("--bcsac-model", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--obs-noise-mm", type=float, default=0.0)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--out-dir", type=str, default="outputs/rl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_noise_m = args.obs_noise_mm / 1000.0
    render_mode = "rgb_array" if args.record else None

    env_ik = OMXJengaEnv(task=args.task, render_mode=render_mode, obs_noise_std=0.0)
    env_bc = OMXJengaEnv(task=args.task, render_mode=render_mode, obs_noise_std=obs_noise_m)
    env_sac = OMXJengaEnv(task=args.task, render_mode=render_mode, obs_noise_std=obs_noise_m)
    env_bcsac = OMXJengaEnv(task=args.task, render_mode=render_mode, obs_noise_std=obs_noise_m)

    bc_policy = load_bc_policy(Path(args.bc_model))
    sac_model = SAC.load(args.sac_model, device="cpu")
    bcsac_model = SAC.load(args.bcsac_model, device="cpu")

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

    ik_res, bc_res, sac_res, bcsac_res = [], [], [], []
    for i, sxy in enumerate(spawns):
        rec = args.record and (i == 0)
        m_ik, f_ik = run_ik_fsm_episode(env_ik, sxy, seed=args.seed + i, obs_noise_std=obs_noise_m, record_frames=rec)
        m_bc, f_bc = run_bc_episode(env_bc, bc_policy, sxy, seed=args.seed + i, record_frames=rec)
        m_sac, f_sac = run_sac_episode(env_sac, sac_model, sxy, seed=args.seed + i, record_frames=rec)
        m_bcsac, f_bcsac = run_sac_episode(env_bcsac, bcsac_model, sxy, seed=args.seed + i, record_frames=rec)
        ik_res.append(m_ik)
        bc_res.append(m_bc)
        sac_res.append(m_sac)
        bcsac_res.append(m_bcsac)

        if rec:
            import imageio.v2 as imageio

            if f_ik:
                imageio.mimsave(out_dir / f"4way_ik_{args.task}_ep0.gif", f_ik, fps=20, loop=0)
            if f_bc:
                imageio.mimsave(out_dir / f"4way_bc_{args.task}_ep0.gif", f_bc, fps=20, loop=0)
            if f_sac:
                imageio.mimsave(out_dir / f"4way_sac_{args.task}_ep0.gif", f_sac, fps=20, loop=0)
            if f_bcsac:
                imageio.mimsave(out_dir / f"4way_bcsac_{args.task}_ep0.gif", f_bcsac, fps=20, loop=0)
            print(f"Saved episode-0 GIFs (all 4 methods) to {out_dir}")

    summaries = [
        summarize("IK+FSM\n(Classical)", ik_res),
        summarize("Pure BC\n(Imitation)", bc_res),
        summarize("Pure SAC\n(Pure RL)", sac_res),
        summarize("BC+SAC\n(Hybrid RL)", bcsac_res),
    ]

    print(f"\n=== 4-Way Benchmark: task='{args.task}', episodes={args.episodes}, noise={args.obs_noise_mm:.1f} mm ===")
    header = f"{'Method':<22} | {'Success (%)':>11} | {'XY Err (mm)':>11} | {'Z Err (mm)':>10} | {'Tilt (deg)':>10} | {'Time (s)':>8}"
    print(header)
    print("-" * len(header))
    for s in summaries:
        label = s["method"].replace("\n", " ")
        print(
            f"{label:<22} | {s['success_rate_pct']:11.1f} | {s['xy_err_mm_mean']:11.2f} | "
            f"{s['z_err_mm_mean']:10.2f} | {s['tilt_deg_mean']:10.2f} | {s['sim_time_s_mean']:8.2f}"
        )

    csv_path = out_dir / f"comparison_4way_{args.task}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        for s in summaries:
            row = dict(s)
            row["method"] = row["method"].replace("\n", " ")
            writer.writerow(row)
    print(f"Saved 4-way CSV to {csv_path}")

    save_4way_chart(summaries, out_dir / f"comparison_4way_{args.task}.png", task=args.task)

    env_ik.close()
    env_bc.close()
    env_sac.close()
    env_bcsac.close()


if __name__ == "__main__":
    main()

"""Train Soft Actor-Critic (SAC) on ROBOTIS OMX Jenga Pick & Place / 2-Tier Stacking.

Usage examples:
    # Stage 1: Single standing Jenga Pick & Place (pure SAC from scratch)
    .venv/bin/python rl/train_sac.py --task place --timesteps 80000

    # Stage 1 with IK demonstration replay seeding (RLPD-style fast convergence)
    .venv/bin/python rl/train_sac.py --task place --timesteps 40000 --demo-episodes 25

    # Stage 2: 2-tier vertical stacking (curriculum transfer from Stage 1)
    .venv/bin/python rl/train_sac.py --task stack2 --timesteps 80000 \
        --pretrained outputs/rl/sac_place/best_model.zip --demo-episodes 25
"""

import argparse
from pathlib import Path
import sys
import time
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from omx_pnp.rl_env import OMXJengaEnv


def collect_ik_demo_transitions(env: OMXJengaEnv, n_episodes: int, seed: int = 1000):
    """Collect smooth expert waypoint actions in OMXJengaEnv's exact 4D OSC action space.

    Used only when --demo-episodes > 0 (RLPD-style replay buffer seeding).
    """
    transitions = []
    rng = np.random.default_rng(seed)

    for ep in range(n_episodes):
        obs, info = env.reset(seed=int(rng.integers(0, 100000)))
        spawn_xy = info["spawn_xy"]
        goal_pos = env.goal_pos.copy()

        # Radial unit vectors from Joint1 pivot (-0.01125, 0)
        v_pick = spawn_xy - np.array([-0.01125, 0.0])
        u_pick = v_pick / max(1e-6, np.linalg.norm(v_pick))
        v_goal = goal_pos[:2] - np.array([-0.01125, 0.0])
        u_goal = v_goal / max(1e-6, np.linalg.norm(v_goal))

        grasp_z = 0.040
        place_z = goal_pos[2] + 0.0035
        lift_z = max(0.115, place_z + 0.025)

        pre_grasp = np.array([spawn_xy[0] - 0.045 * u_pick[0], spawn_xy[1] - 0.045 * u_pick[1], grasp_z])
        grasp_pt = np.array([spawn_xy[0], spawn_xy[1], grasp_z])
        lift_pt = np.array([spawn_xy[0], spawn_xy[1], lift_z])
        above_goal = np.array([goal_pos[0], goal_pos[1], lift_z])
        place_pt = np.array([goal_pos[0], goal_pos[1], place_z])
        retreat_pt = np.array([goal_pos[0] - 0.055 * u_goal[0], goal_pos[1] - 0.055 * u_goal[1], place_z + 0.005])

        # (target_tcp, target_grip_action_in_[-1,1], hold_steps)
        waypoints = [
            (pre_grasp, +1.0, 2),
            (grasp_pt, +1.0, 2),
            (grasp_pt, -1.0, 6),
            (lift_pt, -1.0, 2),
            (above_goal, -1.0, 2),
            (place_pt, -1.0, 3),
            (place_pt, +1.0, 6),
            (retreat_pt, +1.0, 5),
        ]

        wp_idx = 0
        hold = 0
        done = False
        while not done and wp_idx < len(waypoints):
            tgt_tcp, grip_act, hold_req = waypoints[wp_idx]
            cur_tcp = env._tcp_target.copy()
            diff = tgt_tcp - cur_tcp
            dist = float(np.linalg.norm(diff))
            step_vec = np.clip(diff / env.max_delta_pos, -1.0, 1.0)
            action = np.array([step_vec[0], step_vec[1], step_vec[2], grip_act], dtype=np.float32)

            next_obs, reward, terminated, truncated, step_info = env.step(action)
            done = terminated or truncated
            transitions.append((obs, next_obs, action, reward, float(terminated), step_info))
            obs = next_obs

            if dist < 0.003:
                hold += 1
                if hold >= hold_req:
                    wp_idx += 1
                    hold = 0

    return transitions


class SuccessRateLoggerCallback(BaseCallback):
    """Logs rolling episode reward & success rate cleanly to stdout."""

    def __init__(self, log_interval_steps: int = 5000, verbose: int = 1):
        super().__init__(verbose)
        self.log_interval_steps = log_interval_steps
        self._last_log = 0
        self._ep_successes = []
        self._ep_rewards = []
        self._cur_reward = 0.0

    def _on_step(self) -> bool:
        self._cur_reward += float(self.locals["rewards"][0])
        done = bool(self.locals["dones"][0])
        if done:
            info = self.locals["infos"][0]
            self._ep_successes.append(1.0 if info.get("is_success", False) else 0.0)
            self._ep_rewards.append(self._cur_reward)
            self._cur_reward = 0.0

        if self.num_timesteps - self._last_log >= self.log_interval_steps:
            self._last_log = self.num_timesteps
            recent_r = np.mean(self._ep_rewards[-20:]) if self._ep_rewards else 0.0
            recent_s = np.mean(self._ep_successes[-20:]) * 100.0 if self._ep_successes else 0.0
            print(
                f"[SAC step {self.num_timesteps:7d}] "
                f"episodes={len(self._ep_rewards):4d}, "
                f"mean_reward(20)={recent_r:7.2f}, "
                f"success_rate(20)={recent_s:5.1f}%"
            )
        return True


def plot_learning_curve(eval_npz_path: Path, out_png: Path, title: str) -> None:
    if not eval_npz_path.exists():
        return
    data = np.load(eval_npz_path)
    timesteps = data["timesteps"]
    results = data["results"]  # (n_evals, n_eval_episodes)
    mean_r = results.mean(axis=1)
    std_r = results.std(axis=1)

    has_success = "successes" in data
    fig, axes = plt.subplots(1, 2 if has_success else 1, figsize=(11 if has_success else 6, 4.2))
    if not has_success:
        axes = [axes]

    ax0 = axes[0]
    ax0.plot(timesteps, mean_r, marker="o", linewidth=2, color="#2563eb", label="Eval Mean Reward")
    ax0.fill_between(timesteps, mean_r - std_r, mean_r + std_r, alpha=0.2, color="#2563eb")
    ax0.set_title(f"{title} — Eval Reward")
    ax0.set_xlabel("Timesteps")
    ax0.set_ylabel("Episode Reward")
    ax0.grid(True, alpha=0.3)
    ax0.legend()

    if has_success:
        succ = data["successes"].mean(axis=1) * 100.0
        ax1 = axes[1]
        ax1.plot(timesteps, succ, marker="s", linewidth=2, color="#16a34a", label="Eval Success Rate")
        ax1.set_title(f"{title} — Eval Success Rate")
        ax1.set_xlabel("Timesteps")
        ax1.set_ylabel("Success Rate (%)")
        ax1.set_ylim(-5, 105)
        ax1.grid(True, alpha=0.3)
        ax1.legend()

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved learning curve plot to {out_png}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SAC on ROBOTIS OMX Jenga Env")
    parser.add_argument("--task", type=str, default="place", choices=["place", "stack2"])
    parser.add_argument("--timesteps", type=int, default=60000, help="Total training RL timesteps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps", "auto"])
    parser.add_argument("--eval-freq", type=int, default=5000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--demo-episodes", type=int, default=0, help="Optional IK demo episodes to seed SAC replay buffer")
    parser.add_argument("--pretrained", type=str, default="", help="Path to pretrained SAC .zip for curriculum transfer")
    parser.add_argument("--out-dir", type=str, default="", help="Output directory (default: outputs/rl/sac_<task>)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else (PROJECT_ROOT / "outputs" / "rl" / f"sac_{args.task}")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_env = Monitor(OMXJengaEnv(task=args.task))
    eval_env = Monitor(OMXJengaEnv(task=args.task), info_keywords=("is_success",))

    if args.pretrained:
        print(f"Loading pretrained SAC model from {args.pretrained} for curriculum transfer...")
        model = SAC.load(args.pretrained, env=train_env, device=args.device)
    else:
        model = SAC(
            "MlpPolicy",
            train_env,
            learning_rate=3e-4,
            buffer_size=100_000,
            learning_starts=1000 if args.demo_episodes == 0 else 200,
            batch_size=256,
            tau=0.005,
            gamma=0.98,
            train_freq=1,
            gradient_steps=1,
            ent_coef="auto",
            policy_kwargs=dict(net_arch=[256, 256]),
            seed=args.seed,
            device=args.device,
            verbose=0,
        )

    if args.demo_episodes > 0:
        demo_env = OMXJengaEnv(task=args.task)
        transitions = collect_ik_demo_transitions(demo_env, n_episodes=args.demo_episodes, seed=args.seed + 999)
        demo_env.close()
        n_succ = sum(1 for t in transitions if t[5].get("is_success", False))
        for obs, next_obs, act, rew, done, info in transitions:
            model.replay_buffer.add(
                obs.reshape(1, -1),
                next_obs.reshape(1, -1),
                act.reshape(1, -1),
                np.array([rew], dtype=np.float32),
                np.array([done], dtype=np.float32),
                [info],
            )
        print(
            f"[Demo Seed] Added {len(transitions)} transitions from {args.demo_episodes} IK demos "
            f"({n_succ}/{args.demo_episodes} demo successes) into SAC replay buffer."
        )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(out_dir),
        log_path=str(out_dir),
        eval_freq=args.eval_freq,
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
        verbose=1,
    )
    log_cb = SuccessRateLoggerCallback(log_interval_steps=args.eval_freq)

    print(
        f"Starting SAC training: task='{args.task}', timesteps={args.timesteps}, "
        f"device='{args.device}', out_dir='{out_dir}'"
    )
    t0 = time.perf_counter()
    model.learn(total_timesteps=args.timesteps, callback=[eval_cb, log_cb], progress_bar=False)
    elapsed = time.perf_counter() - t0

    final_path = out_dir / "final_model.zip"
    model.save(final_path)
    print(f"Training completed in {elapsed:.1f}s ({args.timesteps / elapsed:.0f} steps/s). Saved to {final_path}")

    plot_learning_curve(
        eval_npz_path=out_dir / "evaluations.npz",
        out_png=out_dir / "learning_curve.png",
        title=f"SAC ({args.task})",
    )

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()

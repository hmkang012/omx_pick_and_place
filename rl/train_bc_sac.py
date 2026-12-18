"""Method 4: BC + SAC (Normalized Actor BC Init + Critic Warm-up + BC-Anchored Online SAC).

Combines three key offline-to-online RL techniques:
  1. FixedNormExtractor saved directly inside the SB3 policy (eliminates 150x obs scale mismatch).
  2. Supervised Actor BC pretraining + Critic-only warm-up before online RL starts.
  3. SACWithBC (TD3+BC / RLPD style): adds a gentle BC anchor loss on expert demo mini-batches
     during online SAC updates so the actor never suffers catastrophic forgetting while improving
     via online MuJoCo interaction to overcome pure-BC covariate shift.

Usage:
    .venv/bin/python rl/train_bc_sac.py --task place --demos 200 --timesteps 35000
"""

import argparse
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.utils import polyak_update

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "rl"))

from omx_pnp.rl_env import OMXJengaEnv
from train_sac import (
    SuccessRateLoggerCallback,
    collect_ik_demo_transitions,
    plot_learning_curve,
)


class FixedNormExtractor(BaseFeaturesExtractor):
    """Fixed observation standardization stored right inside the SB3 checkpoint."""

    def __init__(self, observation_space: spaces.Box, obs_mean: np.ndarray, obs_std: np.ndarray) -> None:
        super().__init__(observation_space, features_dim=int(observation_space.shape[0]))
        self.register_buffer("obs_mean", torch.as_tensor(obs_mean, dtype=torch.float32))
        self.register_buffer("obs_std", torch.as_tensor(obs_std, dtype=torch.float32))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return (observations - self.obs_mean) / self.obs_std


class SACWithBC(SAC):
    """SAC with an online BC anchor loss on expert demo mini-batches (prevents forgetting)."""

    def __init__(self, *args, bc_weight: float = 2.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.bc_weight = bc_weight
        self._demo_obs_t: torch.Tensor = torch.empty(0)
        self._demo_act_t: torch.Tensor = torch.empty(0)

    def set_demo_dataset(self, obs_arr: np.ndarray, act_arr: np.ndarray) -> None:
        self._demo_obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
        self._demo_act_t = torch.as_tensor(act_arr, dtype=torch.float32, device=self.device)

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        # Standard SAC update + BC anchor regularization on demo mini-batch
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses = [], []

        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = torch.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())

            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with torch.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = torch.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = torch.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(cq, target_q_values) for cq in current_q_values)
            critic_losses.append(critic_loss.item())

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            # Compute Q-normalized SAC actor loss + BC anchor on demo batch (TD3+BC / SAC+BC)
            q_values_pi = torch.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = torch.min(q_values_pi, dim=1, keepdim=True)
            q_scale = min_qf_pi.abs().mean().detach().clamp(min=1.0)
            sac_actor_loss = (ent_coef * log_prob - min_qf_pi).mean() / q_scale

            bc_loss = torch.tensor(0.0, device=self.device)
            if self.bc_weight > 0.0 and len(self._demo_obs_t) > 0:
                idx = torch.randint(0, len(self._demo_obs_t), (batch_size,), device=self.device)
                d_obs = self._demo_obs_t[idx]
                d_act = self._demo_act_t[idx]
                mu_d, _, _ = self.actor.get_action_dist_params(d_obs)
                bc_loss = F.mse_loss(torch.tanh(mu_d), d_act)

            actor_loss = sac_actor_loss + self.bc_weight * bc_loss
            actor_losses.append(actor_loss.item())

            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            if self._n_updates % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

            self._n_updates += 1


def pretrain_sac_actor_bc(
    model: SAC,
    obs_arr: np.ndarray,
    act_arr: np.ndarray,
    epochs: int = 160,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> float:
    """Train SB3 SAC's normalized actor mean (tanh(mu)) via supervised Behavior Cloning."""
    actor = model.policy.actor
    actor.train()
    optimizer = torch.optim.Adam(actor.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(obs_arr), torch.from_numpy(act_arr)),
        batch_size=batch_size,
        shuffle=True,
    )

    last_loss = 0.0
    for epoch in range(1, epochs + 1):
        ep_loss = 0.0
        for bx, by in loader:
            bx = bx.to(model.device)
            by = by.to(model.device)
            mean_actions, log_std, _ = actor.get_action_dist_params(bx)
            pred_actions = torch.tanh(mean_actions)
            mse_loss = F.mse_loss(pred_actions, by)
            std_reg = 0.01 * F.mse_loss(log_std, torch.full_like(log_std, -2.8))
            loss = mse_loss + std_reg

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ep_loss += float(mse_loss.item()) * len(bx)
        scheduler.step()
        last_loss = ep_loss / len(obs_arr)
        if epoch % 40 == 0 or epoch == 1:
            print(f"[BC-Init epoch {epoch:3d}/{epochs}] actor_mse={last_loss:.5f}")
    return last_loss


def warmup_sac_critic(model: SAC, gradient_steps: int = 1500, batch_size: int = 256) -> float:
    critic = model.policy.critic
    critic_target = model.policy.critic_target
    actor = model.policy.actor

    critic.train()
    actor.eval()
    last_q_loss = 0.0

    for step in range(1, gradient_steps + 1):
        replay_data = model.replay_buffer.sample(batch_size)
        with torch.no_grad():
            next_actions, next_log_prob = actor.action_log_prob(replay_data.next_observations)
            next_q_values = torch.cat(critic_target(replay_data.next_observations, next_actions), dim=1)
            next_q_values, _ = torch.min(next_q_values, dim=1, keepdim=True)
            next_q_values = next_q_values - 0.01 * next_log_prob.reshape(-1, 1)
            target_q = replay_data.rewards + (1.0 - replay_data.dones) * model.gamma * next_q_values

        current_q_values = critic(replay_data.observations, replay_data.actions)
        critic_loss = 0.5 * sum(F.mse_loss(cq, target_q) for cq in current_q_values)

        critic.optimizer.zero_grad()
        critic_loss.backward()
        critic.optimizer.step()
        polyak_update(critic.parameters(), critic_target.parameters(), model.tau)

        last_q_loss = float(critic_loss.item())
        if step % 500 == 0 or step == 1:
            print(f"[Critic Warmup {step:4d}/{gradient_steps}] critic_loss={last_q_loss:.4f}")
    return last_q_loss


def quick_eval(model: SAC, task: str, n_episodes: int = 20, seed: int = 8000) -> float:
    env = OMXJengaEnv(task=task)
    succ = 0
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done = False
        info = {}
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        if info.get("is_success", False):
            succ += 1
    env.close()
    return 100.0 * succ / n_episodes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BC+SAC (Normalized BC Init + Critic Warmup + Anchored SAC)")
    parser.add_argument("--task", type=str, default="place", choices=["place", "stack2"])
    parser.add_argument("--demos", type=int, default=200)
    parser.add_argument("--bc-epochs", type=int, default=160)
    parser.add_argument("--critic-warmup", type=int, default=1500)
    parser.add_argument("--timesteps", type=int, default=35000)
    parser.add_argument("--bc-weight", type=float, default=3.0)
    parser.add_argument("--eval-freq", type=int, default=5000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps", "auto"])
    parser.add_argument("--out-dir", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir) if args.out_dir else (PROJECT_ROOT / "outputs" / "rl" / f"bc_sac_{args.task}")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()

    # 1) Collect demonstrations first to compute exact fixed observation normalization stats
    demo_env = OMXJengaEnv(task=args.task)
    transitions = collect_ik_demo_transitions(demo_env, n_episodes=args.demos, seed=args.seed + 500)
    demo_env.close()
    obs_arr = np.stack([t[0] for t in transitions], axis=0).astype(np.float32)
    act_arr = np.stack([t[2] for t in transitions], axis=0).astype(np.float32)
    n_succ = sum(1 for t in transitions if t[5].get("is_success", False))
    print(f"[BC+SAC] Collected {len(transitions)} demo transitions ({n_succ}/{args.demos} successes).")

    obs_mean = obs_arr.mean(axis=0)
    raw_std = obs_arr.std(axis=0)
    obs_std = np.where(raw_std < 1e-3, 1.0, raw_std).astype(np.float32)

    train_env = Monitor(OMXJengaEnv(task=args.task))
    eval_env = Monitor(OMXJengaEnv(task=args.task), info_keywords=("is_success",))

    model = SACWithBC(
        "MlpPolicy",
        train_env,
        bc_weight=args.bc_weight,
        learning_rate=1e-4,
        buffer_size=100_000,
        learning_starts=0,
        batch_size=256,
        tau=0.005,
        gamma=0.98,
        train_freq=1,
        gradient_steps=1,
        ent_coef=0.01,
        policy_kwargs=dict(
            net_arch=[256, 256],
            features_extractor_class=FixedNormExtractor,
            features_extractor_kwargs=dict(obs_mean=obs_mean, obs_std=obs_std),
        ),
        seed=args.seed,
        device=args.device,
        verbose=0,
    )
    model.set_demo_dataset(obs_arr, act_arr)

    for obs, next_obs, act, rew, done, info in transitions:
        model.replay_buffer.add(
            obs.reshape(1, -1),
            next_obs.reshape(1, -1),
            act.reshape(1, -1),
            np.array([rew], dtype=np.float32),
            np.array([done], dtype=np.float32),
            [info],
        )

    # 2) Pretrain normalized SAC actor via BC
    pretrain_sac_actor_bc(model, obs_arr, act_arr, epochs=args.bc_epochs)
    bc_init_succ = quick_eval(model, task=args.task, n_episodes=20)
    print(f"[BC+SAC] After Normalized Actor BC-Init (before RL): 20-ep success = {bc_init_succ:.1f}%")

    # Add 20 on-policy rollouts before Critic warmup so Critic learns off-demo recovery values
    onpol_env = OMXJengaEnv(task=args.task)
    onpol_count = 0
    for ep in range(20):
        obs, _ = onpol_env.reset(seed=args.seed + 3000 + ep)
        done = False
        while not done:
            act, _ = model.predict(obs, deterministic=False)
            next_obs, rew, term, trunc, info = onpol_env.step(act)
            model.replay_buffer.add(
                obs.reshape(1, -1),
                next_obs.reshape(1, -1),
                act.reshape(1, -1),
                np.array([rew], dtype=np.float32),
                np.array([float(term)], dtype=np.float32),
                [info],
            )
            obs = next_obs
            onpol_count += 1
            done = term or trunc
    onpol_env.close()
    print(f"[BC+SAC] Added {onpol_count} on-policy transitions before Critic warmup.")

    # 3) Critic-only warm-up
    warmup_sac_critic(model, gradient_steps=args.critic_warmup)
    model.save(out_dir / "bc_init_model.zip")

    # 4) BC-Anchored Online SAC Fine-Tuning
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

    print(f"[BC+SAC] Starting BC-anchored online SAC fine-tuning for {args.timesteps} steps...")
    model.learn(total_timesteps=args.timesteps, callback=[eval_cb, log_cb], progress_bar=False)
    elapsed = time.perf_counter() - t0

    final_path = out_dir / "final_model.zip"
    model.save(final_path)
    print(f"[BC+SAC] Completed total pipeline in {elapsed:.1f}s. Saved to {final_path}")

    plot_learning_curve(
        eval_npz_path=out_dir / "evaluations.npz",
        out_png=out_dir / "learning_curve.png",
        title=f"BC+SAC ({args.task})",
    )

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()

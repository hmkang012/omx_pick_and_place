"""Pure Imitation Learning (Behavior Cloning) for ROBOTIS OMX Jenga Pick & Place / Stack.

Trains a PyTorch MLP policy strictly via supervised learning (MSE loss) on
(observation -> action) pairs collected from expert demonstrations — NO reward
function and NO reinforcement learning.

Usage:
    .venv/bin/python rl/train_bc.py --task place --demos 60 --epochs 100
"""

import argparse
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "rl"))

from omx_pnp.rl_env import OMXJengaEnv
from train_sac import collect_ik_demo_transitions


class BCPolicy(nn.Module):
    """Normalized-input MLP policy outputting continuous 4D OSC actions in [-1, 1]."""

    def __init__(self, obs_dim: int, act_dim: int, obs_mean: np.ndarray, obs_std: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("obs_mean", torch.as_tensor(obs_mean, dtype=torch.float32))
        self.register_buffer("obs_std", torch.as_tensor(np.maximum(obs_std, 1e-6), dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, act_dim),
            nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor, noise_std: float = 0.0) -> torch.Tensor:
        x = (obs - self.obs_mean) / self.obs_std
        if noise_std > 0.0:
            x = x + noise_std * torch.randn_like(x)
        return self.net(x)

    @torch.no_grad()
    def predict(self, obs_np: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        act = self.forward(x).squeeze(0).cpu().numpy()
        return np.clip(act, -1.0, 1.0).astype(np.float32)


def load_bc_policy(checkpoint_path: Path) -> BCPolicy:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    policy = BCPolicy(
        obs_dim=ckpt["obs_dim"],
        act_dim=ckpt["act_dim"],
        obs_mean=ckpt["obs_mean"],
        obs_std=ckpt["obs_std"],
    )
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()
    return policy


def evaluate_bc(policy: BCPolicy, task: str, n_episodes: int = 10, seed: int = 5000) -> float:
    env = OMXJengaEnv(task=task)
    succ = 0
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done = False
        info = {}
        while not done:
            act = policy.predict(obs)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        if info.get("is_success", False):
            succ += 1
    env.close()
    return 100.0 * succ / n_episodes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Pure Imitation Learning (BC) on OMX Jenga")
    parser.add_argument("--task", type=str, default="place", choices=["place", "stack2"])
    parser.add_argument("--demos", type=int, default=60, help="Number of expert demo episodes to collect")
    parser.add_argument("--epochs", type=int, default=100, help="Supervised training epochs")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir) if args.out_dir else (PROJECT_ROOT / "outputs" / "rl" / f"bc_{args.task}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Collect pure expert demonstrations
    t0 = time.perf_counter()
    env = OMXJengaEnv(task=args.task)
    transitions = collect_ik_demo_transitions(env, n_episodes=args.demos, seed=args.seed + 100)
    env.close()

    obs_arr = np.stack([t[0] for t in transitions], axis=0).astype(np.float32)
    act_arr = np.stack([t[2] for t in transitions], axis=0).astype(np.float32)
    n_succ = sum(1 for t in transitions if t[5].get("is_success", False))
    print(f"[BC] Collected {len(obs_arr)} (obs, act) pairs from {args.demos} demos ({n_succ}/{args.demos} successes).")

    # Train/val split (90/10)
    perm = np.random.permutation(len(obs_arr))
    split = int(0.9 * len(obs_arr))
    tr_idx, va_idx = perm[:split], perm[split:]

    obs_mean = obs_arr[tr_idx].mean(axis=0)
    raw_std = obs_arr[tr_idx].std(axis=0)
    obs_std = np.where(raw_std < 1e-3, 1.0, raw_std).astype(np.float32)

    policy = BCPolicy(obs_arr.shape[1], act_arr.shape[1], obs_mean, obs_std)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    criterion = nn.MSELoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(obs_arr[tr_idx]), torch.from_numpy(act_arr[tr_idx])),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_obs = torch.from_numpy(obs_arr[va_idx])
    val_act = torch.from_numpy(act_arr[va_idx])

    train_losses, val_losses = [], []
    best_val = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        policy.train()
        ep_loss = 0.0
        for bx, by in train_loader:
            pred = policy(bx, noise_std=0.003)
            loss = criterion(pred, by)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item()) * len(bx)
        scheduler.step()
        ep_loss /= len(tr_idx)

        policy.eval()
        with torch.no_grad():
            v_loss = float(criterion(policy(val_obs), val_act).item())

        train_losses.append(ep_loss)
        val_losses.append(v_loss)
        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.cpu().clone() for k, v in policy.state_dict().items()}

        if epoch % 20 == 0 or epoch == 1:
            print(f"[BC epoch {epoch:3d}/{args.epochs}] train_mse={ep_loss:.5f}, val_mse={v_loss:.5f}")

    assert best_state is not None
    policy.load_state_dict(best_state)
    policy.eval()

    ckpt_path = out_dir / "bc_model.pt"
    torch.save(
        {
            "obs_dim": obs_arr.shape[1],
            "act_dim": act_arr.shape[1],
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "state_dict": best_state,
            "task": args.task,
            "demos": args.demos,
        },
        ckpt_path,
    )

    elapsed = time.perf_counter() - t0
    eval_succ = evaluate_bc(policy, task=args.task, n_episodes=20)
    print(f"[BC] Done in {elapsed:.1f}s! Best val_mse={best_val:.5f} | 20-ep eval success={eval_succ:.1f}%")
    print(f"Saved BC model to {ckpt_path}")

    # Plot training/validation MSE curve
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(range(1, args.epochs + 1), train_losses, label="Train MSE", linewidth=2, color="#7c3aed")
    ax.plot(range(1, args.epochs + 1), val_losses, label="Val MSE", linewidth=2, color="#10b981")
    ax.set_yscale("log")
    ax.set_title(f"Behavior Cloning ({args.task}, {args.demos} demos) — MSE Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Action MSE Loss (log)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    loss_png = out_dir / "bc_loss_curve.png"
    plt.savefig(loss_png, dpi=150)
    plt.close(fig)
    print(f"Saved BC loss curve to {loss_png}")


if __name__ == "__main__":
    main()

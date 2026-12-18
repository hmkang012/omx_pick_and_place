"""Train & Evaluate 4-DOF OpenMANIPULATOR-X Imitation Learning Policy (BC + DAgger) for REAL 75 mm Jenga Stacking.

Follows the exact architecture of teammate's stand_bc.py / bc_model.npz:
  - 18-dim real-robot observation (measured FK ee_pos, tracking error, gripper state/cmd,
    relative A/B targets from C270, 3-stage flag, grasp-time height & XY offset)
  - 4-dim action: normalized Cartesian delta (dx, dy, dz) in [-1, 1] + binary gripper close/open
  - 256 x 256 x 256 ReLU MLP trained via BC + 4 DAgger rounds
  - Exported to pure-NumPy `real/models/bc_model_75mm.npz` (identical key schema to teammate's bc_model.npz!)

Adapted to match REAL physical hardware:
  - 75 x 25 x 15 mm standing Jenga blocks (H = 7.5 cm, GRASP_Z = 5.5 cm, TRAVEL_Z = 16.5 cm)
  - Constant 30-deg approach pitch (covers r = 15..29 cm on 30x30 cm white board)
  - Realistic servo lag, reach-dependent gravity sag, and gripper pinch dynamics during DAgger rollouts

Usage:
    cd /Users/motebook/omx_pick_and_place
    .venv/bin/python real/train_bc_75mm.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "real"))

from omx4_kinematics import OpenManipulatorXKinematics

# --- Real 75 mm Jenga + 4-DOF OpenMANIPULATOR-X Constants ---
JENGA_H = 0.075          # 75 mm standing Jenga height
BOARD_Z = 0.005          # 5 mm white board elevation above link1 base
GRASP_Z = BOARD_Z + 0.050  # 5.5 cm (upper-middle of 7.5 cm standing Jenga)
TRAVEL_Z = GRASP_Z + JENGA_H + 0.035  # 16.5 cm high transit clearance above 1st-tier Jenga
MAX_DELTA = 0.012        # 12 mm max Cartesian step per policy tick (smooth & precise)
DEFAULT_PITCH_RAD = float(np.deg2rad(30.0))

WS_LOW = np.array([0.075, -0.15, 0.040], dtype=np.float64)
WS_HIGH = np.array([0.320, +0.15, 0.215], dtype=np.float64)

MODEL_OUT_PATH = PROJECT_ROOT / "real" / "models" / "bc_model_75mm.npz"


class NumpyBCPolicy:
    """Pure-NumPy inference class matching teammate's bc_model.npz format exactly."""

    def __init__(self, npz_path: Path | str) -> None:
        z = np.load(str(npz_path))
        self.n = int(z["n"])
        self.W = [z[f"W{i}"].astype(np.float64) for i in range(self.n)]
        self.b = [z[f"b{i}"].astype(np.float64) for i in range(self.n)]
        self.mu = z["mu"].astype(np.float64)
        self.sd = z["sd"].astype(np.float64)
        self.ymu = z["ymu"].astype(np.float64)
        self.ysd = z["ysd"].astype(np.float64)

    def __call__(self, obs: np.ndarray) -> Tuple[np.ndarray, float]:
        h = (obs.astype(np.float64) - self.mu) / self.sd
        for i in range(self.n):
            h = np.dot(h, self.W[i]) + self.b[i]
            if i < self.n - 1:
                h = np.maximum(h, 0.0)
        y = h * self.ysd + self.ymu
        delta_norm = np.clip(y[:3], -1.0, 1.0)
        grip_cmd = 0.0 if float(y[3]) > 0.5 else 1.0  # 0.0 = CLOSE, 1.0 = OPEN
        return delta_norm, grip_cmd


@dataclass
class BCCtx:
    """Bookkeeping shared identically between training and real USB Dynamixel deployment."""

    A: np.ndarray  # Base Jenga (#1) robot XY [m]
    B: np.ndarray  # Pick Jenga (#2) robot XY [m]
    stage: int = 0  # 0 = approach & grasp B, 1 = lift/carry/place on A, 2 = release & retreat
    z_grasp_rec: float = GRASP_Z
    off: np.ndarray = None  # type: ignore[assignment]
    g_prev: float = 1.0
    close_ticks: int = 0
    open_ticks: int = 0

    def __post_init__(self) -> None:
        self.A = np.asarray(self.A, dtype=np.float64)
        self.B = np.asarray(self.B, dtype=np.float64)
        if self.off is None:
            self.off = np.zeros(2, dtype=np.float64)

    def update(self, g_meas: float, g_cmd: float, ee_pos: np.ndarray) -> None:
        if self.stage == 0:
            if g_cmd < 0.2:
                self.close_ticks += 1
                # Gripper pinched Jenga & stopped moving (or waited 5 ticks)
                if (g_meas < 0.72 and abs(g_meas - self.g_prev) < 0.03 and self.close_ticks >= 3) or self.close_ticks >= 6:
                    self.stage = 1
                    self.z_grasp_rec = float(np.clip(ee_pos[2], GRASP_Z - 0.015, GRASP_Z + 0.015))
                    self.off = np.clip(ee_pos[:2] - self.B, -0.012, 0.012)
            else:
                self.close_ticks = 0
        elif self.stage == 1:
            if g_cmd > 0.8:
                self.open_ticks += 1
                if (g_meas > 0.82 and self.open_ticks >= 2) or self.open_ticks >= 5:
                    self.stage = 2
            else:
                self.open_ticks = 0
        self.g_prev = float(g_meas)


def build_obs_18(
    ee_pos: np.ndarray,
    ee_target: np.ndarray,
    g_meas: float,
    g_cmd: float,
    ctx: BCCtx,
) -> np.ndarray:
    """18-dim real-robot observation vector (same design as teammate's stand_bc.py)."""
    stage_oh = np.zeros(3, dtype=np.float64)
    stage_oh[ctx.stage] = 1.0
    return np.concatenate(
        [
            ee_pos * 10.0,                           # (3) measured TCP xyz
            (ee_target - ee_pos) * 50.0,             # (3) tracking / gravity-sag error
            [g_meas, g_cmd],                         # (2) normalized gripper meas & cmd [0..1]
            (ctx.B - ee_pos[:2]) * 10.0,             # (2) relative pick target XY
            (ctx.A - ee_pos[:2]) * 10.0,             # (2) relative place base XY
            stage_oh,                                # (3) stage one-hot
            [(ctx.z_grasp_rec - GRASP_Z) * 50.0],    # (1) grasp-time height deviation
            ctx.off * 100.0,                         # (2) grasp-time XY offset
        ]
    ).astype(np.float32)


def radial_unit(xy: np.ndarray) -> np.ndarray:
    v = np.asarray(xy, dtype=np.float64) - np.array([0.012, 0.0])
    return v / max(1e-6, float(np.linalg.norm(v)))


def expert_act_75mm(
    ee_pos: np.ndarray,
    ee_target: np.ndarray,
    ctx: BCCtx,
    pitch: float = DEFAULT_PITCH_RAD,
) -> Tuple[np.ndarray, float]:
    """Collision-free closed-loop expert for 75 mm vertical Jenga stacking (pitch=30 deg)."""
    z0 = np.zeros(3, dtype=np.float64)

    def go(goal: np.ndarray, speed: float) -> np.ndarray:
        goal = np.asarray(goal, dtype=np.float64)
        # Integral-damped step toward goal (matches teammate's exact closed-loop sag-canceling law!)
        a = ((goal - ee_target) + 0.35 * (goal - ee_pos)) / MAX_DELTA
        n = float(np.max(np.abs(a)))
        return a * (speed / n) if n > speed else a

    if ctx.stage == 0:
        d_xy = float(np.linalg.norm(ctx.B - ee_pos[:2]))
        if d_xy < 0.0035 and ee_pos[2] <= GRASP_Z + 0.004:
            return z0, 0.0  # CLOSE gripper!
        # Stay high at TRAVEL_Z until aligned above B, then descend strictly vertically!
        if d_xy > 0.012:
            return go(np.array([ctx.B[0], ctx.B[1], TRAVEL_Z]), 0.85), 1.0
        z_goal = GRASP_Z + float(np.clip((d_xy - 0.003) * 8.0, 0.0, TRAVEL_Z - GRASP_Z))
        sp = 0.45 if ee_pos[2] < GRASP_Z + 0.035 else 0.65
        return go(np.array([ctx.B[0], ctx.B[1], z_goal]), sp), 1.0

    if ctx.stage == 1:
        t_xy = ctx.A + ctx.off
        d_xy = float(np.linalg.norm(t_xy - ee_pos[:2]))
        z_place = ctx.z_grasp_rec + JENGA_H
        # 1) Lift strictly vertically first before translating laterally!
        if d_xy > 0.015 and ee_pos[2] < TRAVEL_Z - 0.006:
            return go(np.array([ee_pos[0], ee_pos[1], TRAVEL_Z]), 0.55), 0.0
        # 2) At place target -> OPEN gripper!
        if d_xy < 0.0022 and ee_pos[2] <= z_place + 0.0020:
            return z0, 1.0
        # 3) Translate high until aligned above A, then descend strictly vertically!
        if d_xy > 0.008:
            return go(np.array([t_xy[0], t_xy[1], TRAVEL_Z]), 0.55), 0.0
        z_goal = z_place + float(np.clip((d_xy - 0.0025) * 6.0, 0.0, TRAVEL_Z - z_place))
        sp = 0.30 if ee_pos[2] < z_place + 0.025 else 0.45
        return go(np.array([t_xy[0], t_xy[1], z_goal]), sp), 0.0

    # Stage 2: Retreat cleanly back-and-up along the 30-deg wrist axis so open jaws clear the 2-tier tower!
    u_base = radial_unit(ctx.A)
    retreat = np.array(
        [
            ctx.A[0] - 0.055 * np.cos(pitch) * u_base[0],
            ctx.A[1] - 0.055 * np.cos(pitch) * u_base[1],
            (ctx.z_grasp_rec + JENGA_H) + 0.055 * np.sin(pitch),
        ],
        dtype=np.float64,
    )
    if float(np.linalg.norm(retreat - ee_pos)) < 0.006:
        return z0, 1.0
    return go(retreat, 0.65), 1.0


class SimRollout4DOF:
    """Fast, realistic closed-loop 4-DOF OpenMANIPULATOR-X rollout simulator for DAgger training."""

    def __init__(self, kin: OpenManipulatorXKinematics, rng: np.random.Generator) -> None:
        self.kin = kin
        self.rng = rng

    def sample_ab(self) -> Tuple[np.ndarray, np.ndarray]:
        for _ in range(100):
            ax = float(self.rng.uniform(0.15, 0.25))
            ay = float(self.rng.uniform(+0.02, +0.09))
            bx = float(self.rng.uniform(0.15, 0.25))
            by = float(self.rng.uniform(-0.09, -0.02))
            if np.hypot(ax - bx, ay - by) >= 0.075:
                return np.array([ax, ay]), np.array([bx, by])
        return np.array([0.18, 0.05]), np.array([0.18, -0.05])

    def run_episode(
        self,
        policy: Optional[NumpyBCPolicy],
        beta: float = 0.0,
        dart_noise: float = 0.0,
        max_steps: int = 180,
    ) -> Tuple[List[Tuple[np.ndarray, np.ndarray, float]], dict]:
        A, B = self.sample_ab()
        ctx = BCCtx(A=A, B=B)

        # Start from randomized upright ready pose near HOME
        ee_pos = np.array(
            [
                float(self.rng.uniform(0.16, 0.21)),
                float(self.rng.uniform(-0.04, 0.04)),
                float(self.rng.uniform(0.15, 0.19)),
            ],
            dtype=np.float64,
        )
        ee_target = ee_pos.copy()
        g_meas = 1.0
        g_cmd = 1.0

        # Episode-specific realistic hardware disturbances (from zero-sag ideal to 6 mm real gravity sag!)
        sag_gain = float(self.rng.uniform(0.0, 0.025))
        lag_alpha = float(self.rng.uniform(0.50, 1.00))
        pinch_g = float(self.rng.uniform(0.30, 0.50))

        data: List[Tuple[np.ndarray, np.ndarray, float]] = []
        grasp_err_mm = 999.0
        place_err_mm = 999.0
        place_z_err_mm = 999.0
        released = False
        retreated = False

        for _ in range(max_steps):
            obs = build_obs_18(ee_pos, ee_target, g_meas, g_cmd, ctx)
            a_exp, g_exp = expert_act_75mm(ee_pos, ee_target, ctx)
            data.append((obs, a_exp.copy(), float(g_exp)))

            if policy is None or self.rng.random() < beta:
                a_use = a_exp.copy()
                if dart_noise > 0.0:
                    # Add mild exploration noise away from final 2 mm precision zones
                    near_prec = (ctx.stage == 0 and np.linalg.norm(B - ee_pos[:2]) < 0.015) or (
                        ctx.stage == 1 and np.linalg.norm((A + ctx.off) - ee_pos[:2]) < 0.015
                    )
                    if not near_prec:
                        a_use = np.clip(a_use + self.rng.normal(0.0, dart_noise, 3), -1.0, 1.0)
                g_use = g_exp
            else:
                a_use, g_use = policy(obs)

            g_cmd = float(g_use)
            ee_target = np.clip(ee_target + np.clip(a_use, -1.0, 1.0) * MAX_DELTA, WS_LOW, WS_HIGH)

            # Simulate real 4-DOF servo tracking + reach-dependent gravity sag + sensor noise
            reach = float(np.hypot(ee_target[0], ee_target[1]))
            z_sag = sag_gain * reach * (1.25 if ctx.stage == 1 else 1.0)
            ee_phys_goal = ee_target - np.array([0.0, 0.0, z_sag])
            ee_pos = ee_pos + lag_alpha * (ee_phys_goal - ee_pos) + self.rng.normal(0.0, 0.00025, 3)

            # Gripper response: once grasped (stage==1), the 15 mm Jenga stays between the jaws so g_meas stays at pinch_g!
            holding_jenga = (ctx.stage == 1) or (ctx.stage == 0 and np.linalg.norm(B - ee_pos[:2]) < 0.018)
            g_target_phys = pinch_g if (g_cmd < 0.5 and holding_jenga) else g_cmd
            g_meas = float(np.clip(g_meas + 0.45 * (g_target_phys - g_meas), 0.0, 1.0))

            prev_stage = ctx.stage
            ctx.update(g_meas, g_cmd, ee_pos)
            if prev_stage == 0 and ctx.stage == 1:
                grasp_err_mm = float(np.linalg.norm(ee_pos[:2] - B) * 1000.0)
                # Occasionally simulate visual-servo ctx.off refinement (+/-15 mm) so BC generalizes to it!
                if policy is None and self.rng.random() < 0.25:
                    ctx.off = np.clip(ctx.off + self.rng.normal(0.0, 0.008, 2), -0.020, 0.020)
            if prev_stage == 1 and ctx.stage == 2:
                released = True
                held_xy = ee_pos[:2] - ctx.off
                place_err_mm = float(np.linalg.norm(held_xy - A) * 1000.0)
                place_z_err_mm = float(abs((ee_pos[2] - ctx.z_grasp_rec) - JENGA_H) * 1000.0)

            if ctx.stage == 2:
                u_base = radial_unit(A)
                retreat = np.array(
                    [
                        A[0] - 0.055 * np.cos(DEFAULT_PITCH_RAD) * u_base[0],
                        A[1] - 0.055 * np.cos(DEFAULT_PITCH_RAD) * u_base[1],
                        (ctx.z_grasp_rec + JENGA_H) + 0.055 * np.sin(DEFAULT_PITCH_RAD),
                    ]
                )
                if np.linalg.norm(retreat - ee_pos) < 0.010:
                    retreated = True
                    break

        success = bool(
            released
            and retreated
            and grasp_err_mm < 5.0
            and place_err_mm < 4.0
            and place_z_err_mm < 4.0
        )
        return data, {
            "success": success,
            "stage": ctx.stage,
            "grasp_err_mm": grasp_err_mm,
            "place_err_mm": place_err_mm,
            "place_z_err_mm": place_z_err_mm,
            "steps": len(data),
        }


class BCMLPNet(nn.Module):
    """Exact 256 x 256 x 256 ReLU MLP architecture matching teammate's bc_model.npz."""

    def __init__(self, in_dim: int = 18, out_dim: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_and_export_npz(
    dataset: List[Tuple[np.ndarray, np.ndarray, float]],
    out_path: Path,
    epochs: int = 45,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> NumpyBCPolicy:
    torch.manual_seed(seed)
    np.random.seed(seed)

    X = np.array([d[0] for d in dataset], dtype=np.float32)
    Y = np.array([[d[1][0], d[1][1], d[1][2], 1.0 if d[2] < 0.5 else 0.0] for d in dataset], dtype=np.float32)

    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) < 1e-4, 1.0, X.std(axis=0)).astype(np.float32)
    ymu = Y.mean(axis=0)
    ysd = np.where(Y.std(axis=0) < 1e-4, 1.0, Y.std(axis=0)).astype(np.float32)

    Xn = (X - mu) / sd
    Yn = (Y - ymu) / ysd

    loader = DataLoader(TensorDataset(torch.from_numpy(Xn), torch.from_numpy(Yn)), batch_size=batch_size, shuffle=True)
    model = BCMLPNet(in_dim=X.shape[1], out_dim=Y.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()
        sched.step()

    # Export to exact teammate pure-NumPy format (W_i stored as (in, out) matching sklearn coefs_)
    model.eval()
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    payload = dict(n=len(linears), mu=mu, sd=sd, ymu=ymu, ysd=ysd)
    for i, lin in enumerate(linears):
        payload[f"W{i}"] = lin.weight.detach().cpu().numpy().T.astype(np.float32)
        payload[f"b{i}"] = lin.bias.detach().cpu().numpy().astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_path), **payload)
    return NumpyBCPolicy(out_path)


def evaluate_policy(sim: SimRollout4DOF, policy: Optional[NumpyBCPolicy], n_episodes: int = 50) -> dict:
    stats = [sim.run_episode(policy, beta=0.0, dart_noise=0.0)[1] for _ in range(n_episodes)]
    succ = sum(s["success"] for s in stats)
    ok_stats = [s for s in stats if s["stage"] == 2]
    mean_xy = float(np.mean([s["place_err_mm"] for s in ok_stats])) if ok_stats else 999.0
    mean_z = float(np.mean([s["place_z_err_mm"] for s in ok_stats])) if ok_stats else 999.0
    mean_steps = float(np.mean([s["steps"] for s in stats]))
    return {
        "success_rate": succ / n_episodes,
        "succ": succ,
        "total": n_episodes,
        "mean_place_xy_mm": mean_xy,
        "mean_place_z_mm": mean_z,
        "mean_steps": mean_steps,
    }


def main() -> None:
    t0 = time.perf_counter()
    kin = OpenManipulatorXKinematics()
    train_sim = SimRollout4DOF(kin, np.random.default_rng(100))
    eval_sim = SimRollout4DOF(kin, np.random.default_rng(999))

    print("=== [4-DOF OpenMANIPULATOR-X | 75 mm Jenga] BC + DAgger Training ===")
    exp_eval = evaluate_policy(eval_sim, None, n_episodes=40)
    print(
        f"[{time.perf_counter()-t0:5.1f}s] Expert baseline: {exp_eval['succ']}/{exp_eval['total']} "
        f"({exp_eval['success_rate']*100:.0f}%) | xy={exp_eval['mean_place_xy_mm']:.2f} mm, "
        f"z={exp_eval['mean_place_z_mm']:.2f} mm, steps={exp_eval['mean_steps']:.0f}"
    )

    # Initial expert demonstrations (220 episodes across full 30x30 cm workspace)
    dataset: List[Tuple[np.ndarray, np.ndarray, float]] = []
    for _ in range(220):
        ep_data, _ = train_sim.run_episode(None, beta=1.0, dart_noise=0.12)
        dataset.extend(ep_data)
    print(f"[{time.perf_counter()-t0:5.1f}s] Collected 220 expert demos ({len(dataset):,} samples)")

    pol = fit_and_export_npz(dataset, MODEL_OUT_PATH, epochs=55, seed=42)
    ev = evaluate_policy(eval_sim, pol, n_episodes=50)
    print(
        f"[{time.perf_counter()-t0:5.1f}s] Round 0 (Pure BC) : {ev['succ']}/{ev['total']} "
        f"({ev['success_rate']*100:.0f}%) | xy={ev['mean_place_xy_mm']:.2f} mm, "
        f"z={ev['mean_place_z_mm']:.2f} mm, steps={ev['mean_steps']:.0f}"
    )

    best_rate = ev["success_rate"]
    best_xy = ev["mean_place_xy_mm"]

    # 4 DAgger rounds (aggregate closed-loop policy trajectories labeled by expert!)
    for rnd in range(1, 5):
        for _ in range(60):
            ep_data, _ = train_sim.run_episode(pol, beta=0.20 if rnd <= 2 else 0.05, dart_noise=0.05)
            dataset.extend(ep_data)
        cand_path = MODEL_OUT_PATH.with_name(f"bc_model_75mm_r{rnd}.npz")
        pol = fit_and_export_npz(dataset, cand_path, epochs=55, seed=42 + rnd)
        ev = evaluate_policy(eval_sim, pol, n_episodes=50)
        print(
            f"[{time.perf_counter()-t0:5.1f}s] DAgger Round {rnd}    : {ev['succ']}/{ev['total']} "
            f"({ev['success_rate']*100:.0f}%) | xy={ev['mean_place_xy_mm']:.2f} mm, "
            f"z={ev['mean_place_z_mm']:.2f} mm, steps={ev['mean_steps']:.0f} (total {len(dataset):,} samples)"
        )
        if ev["success_rate"] > best_rate or (ev["success_rate"] == best_rate and ev["mean_place_xy_mm"] < best_xy):
            best_rate = ev["success_rate"]
            best_xy = ev["mean_place_xy_mm"]
            cand_path.replace(MODEL_OUT_PATH)
        else:
            cand_path.unlink(missing_ok=True)

    # Final verification on best saved pure-NumPy .npz policy
    final_pol = NumpyBCPolicy(MODEL_OUT_PATH)
    final_ev = evaluate_policy(SimRollout4DOF(kin, np.random.default_rng(2026)), final_pol, n_episodes=100)
    print(
        f"\n[DONE] Saved best BC+DAgger policy -> {MODEL_OUT_PATH} ({MODEL_OUT_PATH.stat().st_size/1024:.1f} KB)\n"
        f"       Final 100-episode unseen eval: {final_ev['succ']}/{final_ev['total']} "
        f"({final_ev['success_rate']*100:.1f}%) | mean place xy={final_ev['mean_place_xy_mm']:.2f} mm, "
        f"z={final_ev['mean_place_z_mm']:.2f} mm"
    )


if __name__ == "__main__":
    main()

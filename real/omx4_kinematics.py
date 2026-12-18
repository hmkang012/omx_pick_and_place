"""4-DOF Forward & Inverse Kinematics for ROBOTIS OpenMANIPULATOR-X (XM430-W350, IDs 11-14).

Uses the official ROBOTIS `models/robotis_open_manipulator_x/open_manipulator_x.xml`
model strictly as a kinematics engine (no physics stepping).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OMX4_XML = PROJECT_ROOT / "models" / "robotis_open_manipulator_x" / "open_manipulator_x.xml"

JOINT_NAMES = ("Joint1", "Joint2", "Joint3", "Joint4")
# Official OpenMANIPULATOR-X joint limits (rad)
JOINT_LOWER = np.array([-3.10, -1.48, -1.48, -1.68], dtype=np.float64)
JOINT_UPPER = np.array([+3.10, +1.48, +1.38, +1.92], dtype=np.float64)

# TCP offset in link5 frame (center between parallel gripper palms)
TCP_LOCAL_POS = np.array([0.126, 0.0, 0.0], dtype=np.float64)


@dataclass
class IK4Result:
    q: np.ndarray
    success: bool
    pos_error: float
    pitch_error: float
    iterations: int


class OpenManipulatorXKinematics:
    """FK and Damped-Least-Squares IK for 4-DOF OpenMANIPULATOR-X (x, y, z, pitch)."""

    def __init__(self, xml_path: Path = OMX4_XML) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.link5_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link5"))
        self.qpos_ids = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES],
            dtype=int,
        )
        self.dof_ids = np.array(
            [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES],
            dtype=int,
        )
        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)

    def forward_kinematics(self, q: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return (tcp_world_pos, pitch_rad) for 4-DOF joint angles q = [q1, q2, q3, q4]."""
        self.data.qpos[:] = 0.0
        self.data.qpos[self.qpos_ids] = q
        mujoco.mj_kinematics(self.model, self.data)
        p5 = self.data.xpos[self.link5_id]
        R5 = self.data.xmat[self.link5_id].reshape(3, 3)
        tcp = p5 + R5 @ TCP_LOCAL_POS
        pitch = float(q[1] + q[2] + q[3])
        return tcp.copy(), pitch

    def jacobian_4d(self, q: np.ndarray) -> np.ndarray:
        """Compute 4x4 Jacobian of [tcp_x, tcp_y, tcp_z, pitch] w.r.t. [q1, q2, q3, q4]."""
        tcp, _ = self.forward_kinematics(q)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jac(self.model, self.data, self._jacp, self._jacr, tcp, self.link5_id)
        J_pos = self._jacp[:, self.dof_ids]  # 3x4
        J_pitch = np.array([[0.0, 1.0, 1.0, 1.0]], dtype=np.float64)
        return np.vstack([J_pos, J_pitch])

    def _run_dls(
        self,
        target_pos: np.ndarray,
        target_pitch: float,
        q_seed: np.ndarray,
        pos_tol: float,
        pitch_tol: float,
        max_iters: int,
        damping: float,
    ) -> IK4Result:
        q = np.clip(q_seed.astype(np.float64).copy(), JOINT_LOWER, JOINT_UPPER)
        I4 = np.eye(4, dtype=np.float64)
        W = np.diag([1.0, 1.0, 1.0, 0.35])

        pos_err = float("inf")
        pitch_err = float("inf")
        for it in range(1, max_iters + 1):
            cur_pos, cur_pitch = self.forward_kinematics(q)
            e_pos = target_pos - cur_pos
            e_pitch = target_pitch - cur_pitch
            pos_err = float(np.linalg.norm(e_pos))
            pitch_err = abs(float(e_pitch))
            if pos_err <= pos_tol and pitch_err <= pitch_tol:
                return IK4Result(q=q, success=True, pos_error=pos_err, pitch_error=pitch_err, iterations=it)

            J = self.jacobian_4d(q)
            err = np.array([e_pos[0], e_pos[1], e_pos[2], e_pitch], dtype=np.float64)
            Jw = W @ J
            ew = W @ err
            dq = np.linalg.solve(Jw.T @ Jw + (damping ** 2) * I4, Jw.T @ ew)
            dq_norm = float(np.linalg.norm(dq))
            if dq_norm > 0.25:
                dq *= 0.25 / dq_norm
            q = np.clip(q + dq, JOINT_LOWER, JOINT_UPPER)

        return IK4Result(q=q, success=False, pos_error=pos_err, pitch_error=pitch_err, iterations=max_iters)

    def solve_ik(
        self,
        target_pos: np.ndarray,
        pitch: float = 0.0,
        q_init: Optional[np.ndarray] = None,
        pos_tol: float = 5e-4,
        pitch_tol: float = 5e-3,
        max_iters: int = 120,
        damping: float = 1e-2,
    ) -> IK4Result:
        """Solve 4-DOF IK for target TCP position (x, y, z) and approach pitch (rad)."""
        target_pos = np.asarray(target_pos, dtype=np.float64)
        # Joint1 Z-axis pivot is at x = +0.012 m in open_manipulator_x.xml
        phi = float(np.arctan2(target_pos[1], target_pos[0] - 0.012))

        seeds = []
        if q_init is not None:
            seeds.append(np.asarray(q_init, dtype=np.float64))
        # Elbow-up seeds (keeps link3/link4 high above the board)
        seeds.extend(
            [
                np.array([phi, -0.35, +0.45, pitch - 0.10], dtype=np.float64),
                np.array([phi, +0.15, +0.15, pitch - 0.30], dtype=np.float64),
                np.array([phi, -0.80, +0.90, pitch - 0.10], dtype=np.float64),
            ]
        )

        best: Optional[IK4Result] = None
        for seed in seeds:
            res = self._run_dls(target_pos, pitch, seed, pos_tol, pitch_tol, max_iters, damping)
            if res.success:
                return res
            if best is None or (res.pos_error + 0.1 * res.pitch_error) < (best.pos_error + 0.1 * best.pitch_error):
                best = res
        assert best is not None
        return best

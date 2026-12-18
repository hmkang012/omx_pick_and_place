"""Forward and Inverse Kinematics for the 5-DOF ROBOTIS OMX arm.

Uses a standalone robot-only MuJoCo model strictly as a kinematics engine
(no physics stepping), so the exact same FK/IK module runs identically in
simulation and in a ROS 2 real-robot node.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import mujoco
import numpy as np

from .config import (
    ARM_JOINT_LOWER,
    ARM_JOINT_NAMES,
    ARM_JOINT_UPPER,
    EE_SITE_NAME,
    ROBOT_MODEL_XML,
)


def _rot_x(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def orientation_error_axis_angle(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """Compute 3D angular velocity error vector in world frame taking R_cur -> R_des."""
    R_err = R_des @ R_cur.T
    # Skew-symmetric extraction for small/moderate errors, exact via Rodrigues for larger angles
    trace = np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arccos(trace)
    if theta < 1e-6:
        return 0.5 * np.array(
            [
                R_err[2, 1] - R_err[1, 2],
                R_err[0, 2] - R_err[2, 0],
                R_err[1, 0] - R_err[0, 1],
            ],
            dtype=np.float64,
        )
    denom = 2.0 * np.sin(theta)
    if abs(denom) < 1e-8:
        # Near pi: fallback to cross product of axes
        return 0.5 * (
            np.cross(R_cur[:, 0], R_des[:, 0])
            + np.cross(R_cur[:, 1], R_des[:, 1])
            + np.cross(R_cur[:, 2], R_des[:, 2])
        )
    axis = np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ],
        dtype=np.float64,
    ) / denom
    return theta * axis


def build_desired_rotation(
    target_pos: np.ndarray,
    pitch: float = float(np.pi / 2.0),
    yaw: float = 0.0,
) -> np.ndarray:
    """Build a 5-DOF-feasible target orientation matrix for OMX ee_tcp.

    In the OMX model, Joint1 rotates about Z at (-0.01125, 0), ee_tcp sits at
    y_local = -0.00165 in link5, ee_tcp +X is the approach axis, and Joint5
    rotates around +X (wrist roll).
    - When pitch = pi/2 (top-down), R_des = R_z(yaw) @ R_y(pi/2) points +X straight
      down [0, 0, -1] and aligns gripper jaws to world yaw `yaw`.
    - For general pitch, the exact feasible Joint1 azimuth from (-0.01125, 0)
      accounting for y_tcp = -0.00165 keeps the 6D target strictly inside the
      5-DOF reachable manifold.
    """
    if abs(pitch - np.pi / 2.0) < 1e-3:
        return _rot_z(yaw) @ _rot_y(pitch)
    dx = float(target_pos[0]) - (-0.01125)
    dy = float(target_pos[1])
    r = float(np.hypot(dx, dy))
    y_tcp = -0.00165
    phi = float(np.arctan2(dy, dx))
    if r > abs(y_tcp) + 1e-6:
        phi -= float(np.arcsin(np.clip(y_tcp / r, -1.0, 1.0)))
    return _rot_z(phi) @ _rot_y(pitch) @ _rot_x(yaw)


@dataclass
class IKResult:
    q_arm: np.ndarray
    success: bool
    pos_error: float
    rot_error: float
    iterations: int


class OMXKinematics:
    """FK and Damped-Least-Squares IK solver for the 5-DOF ROBOTIS OMX."""

    def __init__(self, robot_xml: Path = ROBOT_MODEL_XML) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(robot_xml))
        self.data = mujoco.MjData(self.model)

        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)
        if self.site_id < 0:
            raise ValueError(f"Site '{EE_SITE_NAME}' not found in {robot_xml}")

        self.arm_qpos_ids = np.array(
            [
                self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)]
                for name in ARM_JOINT_NAMES
            ],
            dtype=int,
        )
        self.arm_dof_ids = np.array(
            [
                self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)]
                for name in ARM_JOINT_NAMES
            ],
            dtype=int,
        )
        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)

    def forward_kinematics(self, q_arm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute world-frame (pos, rot_mat) of ee_tcp for 5-DOF arm angles."""
        self.data.qpos[:] = 0.0
        self.data.qpos[self.arm_qpos_ids] = q_arm
        mujoco.mj_kinematics(self.model, self.data)
        pos = self.data.site_xpos[self.site_id].copy()
        rot = self.data.site_xmat[self.site_id].reshape(3, 3).copy()
        return pos, rot

    def camera_pose(self, q_arm: np.ndarray, camera_name: str = "wrist_cam") -> Tuple[np.ndarray, np.ndarray]:
        """Compute world-frame (cam_pos, cam_rot) for an Eye-in-Hand wrist camera via FK.

        Returns MuJoCo camera convention: columns are [+X right, +Y up, +Z backward (-look)].
        Works identically in MuJoCo and on a physical ROBOTIS OMX using /joint_states.
        """
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            raise ValueError(f"Camera '{camera_name}' not found in kinematics model")
        self.data.qpos[:] = 0.0
        self.data.qpos[self.arm_qpos_ids] = q_arm
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        return self.data.cam_xpos[cam_id].copy(), self.data.cam_xmat[cam_id].reshape(3, 3).copy()

    def jacobian(self, q_arm: np.ndarray) -> np.ndarray:
        """Compute 6x5 geometric Jacobian [J_pos; J_rot] of ee_tcp w.r.t. the 5 arm joints."""
        self.data.qpos[:] = 0.0
        self.data.qpos[self.arm_qpos_ids] = q_arm
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
        J_pos = self._jacp[:, self.arm_dof_ids]
        J_rot = self._jacr[:, self.arm_dof_ids]
        return np.vstack([J_pos, J_rot])

    def _run_dls(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_seed: np.ndarray,
        pos_tol: float,
        rot_tol: float,
        max_iters: int,
        damping: float,
        pos_weight: float,
        rot_weight: float,
        step_scale: float,
    ) -> IKResult:
        q = np.clip(q_seed.astype(np.float64).copy(), ARM_JOINT_LOWER, ARM_JOINT_UPPER)
        W = np.diag([pos_weight, pos_weight, pos_weight, rot_weight, rot_weight, rot_weight])
        I5 = np.eye(5, dtype=np.float64)

        pos_err_norm = float("inf")
        rot_err_norm = float("inf")

        for it in range(1, max_iters + 1):
            cur_pos, cur_rot = self.forward_kinematics(q)
            e_pos = target_pos - cur_pos
            e_rot = orientation_error_axis_angle(cur_rot, target_rot)
            pos_err_norm = float(np.linalg.norm(e_pos))
            rot_err_norm = float(np.linalg.norm(e_rot))

            if pos_err_norm <= pos_tol and rot_err_norm <= rot_tol:
                return IKResult(q_arm=q, success=True, pos_error=pos_err_norm, rot_error=rot_err_norm, iterations=it)

            J = self.jacobian(q)
            err = np.concatenate([e_pos, e_rot])
            Jw = W @ J
            ew = W @ err

            # Damped Least Squares: dq = (J^T W^2 J + lambda^2 I)^-1 J^T W^2 e
            H = Jw.T @ Jw + (damping ** 2) * I5
            dq = np.linalg.solve(H, Jw.T @ ew)

            # Clamp single-iteration step for stability
            max_step = 0.25
            dq_norm = float(np.linalg.norm(dq))
            if dq_norm > max_step:
                dq *= max_step / dq_norm

            q = np.clip(q + step_scale * dq, ARM_JOINT_LOWER, ARM_JOINT_UPPER)

        return IKResult(q_arm=q, success=False, pos_error=pos_err_norm, rot_error=rot_err_norm, iterations=max_iters)

    def solve_ik(
        self,
        target_pos: np.ndarray,
        pitch: float = float(np.pi / 2.0),
        yaw: float = 0.0,
        q_init: Optional[np.ndarray] = None,
        pos_tol: float = 5e-4,
        rot_tol: float = 5e-3,
        max_iters: int = 120,
        damping: float = 1e-2,
    ) -> IKResult:
        """Solve 5-DOF IK for target TCP position, approach pitch, and gripper yaw.

        Uses q_init first for smooth trajectory continuity; falls back to elbow-up
        heuristic seeds if needed.
        """
        target_pos = np.asarray(target_pos, dtype=np.float64)
        target_rot = build_desired_rotation(target_pos, pitch=pitch, yaw=yaw)

        phi = float(np.arctan2(target_pos[1], target_pos[0]))
        q5_seed = float(phi - yaw) if abs(pitch - np.pi / 2.0) < 1e-3 else float(yaw)
        # Keep q5 within [-pi, pi] near current branch
        q5_seed = float((q5_seed + np.pi) % (2.0 * np.pi) - np.pi)

        seeds = []
        if q_init is not None:
            seeds.append(np.asarray(q_init, dtype=np.float64))
        # Elbow-up heuristic seeds (keep elbow high above the table)
        seeds.extend(
            [
                np.array([phi, -0.25, 0.85, pitch - 0.60, q5_seed], dtype=np.float64),
                np.array([phi, 0.20, 0.50, pitch - 0.70, q5_seed], dtype=np.float64),
                np.array([phi, -0.60, 1.15, pitch - 0.55, q5_seed], dtype=np.float64),
            ]
        )

        best: Optional[IKResult] = None
        for seed in seeds:
            res = self._run_dls(
                target_pos=target_pos,
                target_rot=target_rot,
                q_seed=seed,
                pos_tol=pos_tol,
                rot_tol=rot_tol,
                max_iters=max_iters,
                damping=damping,
                pos_weight=1.0,
                rot_weight=0.25,
                step_scale=1.0,
            )
            if res.success:
                return res
            if best is None or (res.pos_error + 0.1 * res.rot_error) < (best.pos_error + 0.1 * best.rot_error):
                best = res

        assert best is not None
        return best

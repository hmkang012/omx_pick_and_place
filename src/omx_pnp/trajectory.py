"""Smooth trajectory generation (minimum-jerk) in joint and Cartesian space.

Outputs smooth position/velocity profiles with zero start/end velocity and
acceleration, avoiding shock loads on physical Dynamixel servos during Sim-to-Real.
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np

from .kinematics import OMXKinematics


def min_jerk_scalar(t: float, duration: float) -> Tuple[float, float, float]:
    """Evaluate 5th-order minimum-jerk profile s(t), ds/dt, d2s/dt2 in [0, 1]."""
    if duration <= 0.0 or t >= duration:
        return 1.0, 0.0, 0.0
    if t <= 0.0:
        return 0.0, 0.0, 0.0
    tau = t / duration
    tau2 = tau * tau
    tau3 = tau2 * tau
    tau4 = tau3 * tau
    tau5 = tau4 * tau
    s = 10.0 * tau3 - 15.0 * tau4 + 6.0 * tau5
    ds = (30.0 * tau2 - 60.0 * tau3 + 30.0 * tau4) / duration
    d2s = (60.0 * tau - 180.0 * tau2 + 120.0 * tau3) / (duration * duration)
    return float(s), float(ds), float(d2s)


@dataclass
class JointTrajectorySegment:
    """Joint-space minimum-jerk segment from q_start to q_goal."""

    q_start: np.ndarray
    q_goal: np.ndarray
    duration: float

    def evaluate(self, elapsed: float) -> Tuple[np.ndarray, np.ndarray]:
        s, ds, _ = min_jerk_scalar(elapsed, self.duration)
        delta = self.q_goal - self.q_start
        return self.q_start + s * delta, ds * delta

    def sample_for_ros2(self, dt: float = 0.02) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Export (times, positions, velocities) ready for ROS 2 JointTrajectory messages."""
        steps = max(2, int(np.ceil(self.duration / dt)) + 1)
        times = np.linspace(0.0, self.duration, steps)
        positions = np.zeros((steps, len(self.q_start)), dtype=np.float64)
        velocities = np.zeros((steps, len(self.q_start)), dtype=np.float64)
        for i, t in enumerate(times):
            positions[i], velocities[i] = self.evaluate(float(t))
        return times, positions, velocities


class CartesianLinearSegment:
    """Pre-solved Cartesian straight-line minimum-jerk trajectory mapped to joint waypoints.

    Used for vertical grasp descent, lifting, placing, and retreat so the gripper
    moves strictly linearly without brushing neighboring objects or the table.
    """

    def __init__(
        self,
        kinematics: OMXKinematics,
        p_start: np.ndarray,
        p_goal: np.ndarray,
        pitch: float,
        yaw_start: float,
        yaw_goal: float,
        q_start: np.ndarray,
        duration: float,
        num_knots: int = 40,
    ) -> None:
        self.duration = duration
        self.p_start = np.asarray(p_start, dtype=np.float64)
        self.p_goal = np.asarray(p_goal, dtype=np.float64)

        self._s_knots = np.linspace(0.0, 1.0, num_knots)
        self._q_knots = np.zeros((num_knots, 5), dtype=np.float64)

        q_prev = np.asarray(q_start, dtype=np.float64).copy()
        for i, u in enumerate(self._s_knots):
            p_u = (1.0 - u) * self.p_start + u * self.p_goal
            yaw_u = (1.0 - u) * yaw_start + u * yaw_goal
            res = kinematics.solve_ik(p_u, pitch=pitch, yaw=yaw_u, q_init=q_prev)
            if not res.success:
                raise RuntimeError(
                    f"Cartesian IK failed at u={u:.2f}, pos={p_u.round(4)} "
                    f"(pos_err={res.pos_error:.4f}, rot_err={res.rot_error:.4f})"
                )
            self._q_knots[i] = res.q_arm
            q_prev = res.q_arm

    @property
    def q_goal(self) -> np.ndarray:
        return self._q_knots[-1].copy()

    def evaluate(self, elapsed: float) -> np.ndarray:
        """Evaluate joint angles at time `elapsed` using minimum-jerk time scaling."""
        s, _, _ = min_jerk_scalar(elapsed, self.duration)
        idx_f = s * (len(self._s_knots) - 1)
        idx0 = int(np.floor(idx_f))
        idx1 = min(idx0 + 1, len(self._s_knots) - 1)
        alpha = idx_f - idx0
        return (1.0 - alpha) * self._q_knots[idx0] + alpha * self._q_knots[idx1]


@dataclass
class ScalarRampSegment:
    """Smooth minimum-jerk scalar ramp (e.g., gripper open/close)."""

    start_val: float
    goal_val: float
    duration: float

    def evaluate(self, elapsed: float) -> float:
        s, _, _ = min_jerk_scalar(elapsed, self.duration)
        return self.start_val + s * (self.goal_val - self.start_val)

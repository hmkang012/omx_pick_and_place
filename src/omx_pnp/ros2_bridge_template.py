"""ROS 2 Sim-to-Real adapter template implementing OMXRobotInterface.

This file is a ready-to-adapt skeleton for running the exact same kinematics,
minimum-jerk trajectory generator, and PickAndPlaceFSM on a physical ROBOTIS OMX
via ROS 2 (`open_manipulator` / `ros2_control`).

Typical ROS 2 topics on ROBOTIS OMX (`open_manipulator` package):
  - Subscribe: /joint_states                      (sensor_msgs/msg/JointState)
  - Publish:   /arm_controller/joint_trajectory   (trajectory_msgs/msg/JointTrajectory)
  - Action:    /gripper_controller/gripper_cmd    (control_msgs/action/GripperCommand)
"""

from typing import Optional
import numpy as np

from .config import ARM_JOINT_NAMES, GRIPPER_JOINT_NAME, HOME_Q_ARM
from .robot_interface import OMXRobotInterface


class ROS2OMXInterfaceTemplate(OMXRobotInterface):
    """Drop-in template replacing MuJoCoOMXInterface when deploying on ROS 2."""

    def __init__(self, control_rate_hz: float = 50.0) -> None:
        try:
            import rclpy  # type: ignore
            from sensor_msgs.msg import JointState  # type: ignore
            from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "ROS 2 Python packages (rclpy, sensor_msgs, trajectory_msgs) are not installed "
                "in this environment. Run this adapter inside your ROS 2 workspace."
            ) from exc

        self._rclpy = rclpy
        self._JointTrajectory = JointTrajectory
        self._JointTrajectoryPoint = JointTrajectoryPoint

        if not rclpy.ok():
            rclpy.init()

        self._node = rclpy.create_node("omx_pick_and_place_controller")
        self._dt = 1.0 / control_rate_hz
        self._t0 = self._node.get_clock().now().nanoseconds * 1e-9

        self._q_arm = HOME_Q_ARM.copy()
        self._dq_arm = np.zeros(5, dtype=np.float64)
        self._q_gripper = 0.0

        self._sub = self._node.create_subscription(JointState, "/joint_states", self._on_joint_state, 10)
        self._arm_pub = self._node.create_publisher(JointTrajectory, "/arm_controller/joint_trajectory", 10)
        self._last_cmd_gripper: Optional[float] = None

    def _on_joint_state(self, msg) -> None:
        name_to_idx = {name: i for i, name in enumerate(msg.name)}
        for k, jname in enumerate(ARM_JOINT_NAMES):
            # ROBOTIS ROS 2 URDF may use lowercase 'joint1'..'joint5' or 'Joint1'..'Joint5'
            idx = name_to_idx.get(jname, name_to_idx.get(jname.lower()))
            if idx is not None:
                self._q_arm[k] = msg.position[idx]
                if len(msg.velocity) > idx:
                    self._dq_arm[k] = msg.velocity[idx]
        g_idx = name_to_idx.get(GRIPPER_JOINT_NAME, name_to_idx.get("gripper_left_joint"))
        if g_idx is not None:
            self._q_gripper = msg.position[g_idx]

    @property
    def sim_time(self) -> float:
        now = self._node.get_clock().now().nanoseconds * 1e-9
        return float(now - self._t0)

    @property
    def dt(self) -> float:
        return self._dt

    def get_joint_positions(self) -> np.ndarray:
        return self._q_arm.copy()

    def get_joint_velocities(self) -> np.ndarray:
        return self._dq_arm.copy()

    def get_gripper_position(self) -> float:
        return float(self._q_gripper)

    def set_command(self, q_arm: np.ndarray, q_gripper: float) -> None:
        traj = self._JointTrajectory()
        traj.joint_names = [n.lower() for n in ARM_JOINT_NAMES]
        pt = self._JointTrajectoryPoint()
        pt.positions = [float(x) for x in q_arm]
        pt.time_from_start.sec = 0
        pt.time_from_start.nanosec = int(self._dt * 1e9)
        traj.points.append(pt)
        self._arm_pub.publish(traj)
        self._last_cmd_gripper = float(q_gripper)
        # Send q_gripper via your GripperCommand action client / controller topic here.

    def step(self) -> None:
        self._rclpy.spin_once(self._node, timeout_sec=self._dt)

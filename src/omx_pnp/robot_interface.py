"""Robot hardware/simulation abstraction layer for ROBOTIS OMX.

Decouples high-level Pick & Place control (IK, trajectory, FSM) from MuJoCo so a
ROS 2 rclpy interface can be swapped in for Sim-to-Real deployment with minimal changes.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Optional
import mujoco
import numpy as np

from .config import (
    ARM_JOINT_NAMES,
    EE_SITE_NAME,
    GRIPPER_JOINT_NAME,
    HOME_Q_ARM,
    GRIPPER_OPEN_RAD,
    SCENE_MODEL_XML,
)


class OMXRobotInterface(ABC):
    """Abstract robot interface shared by MuJoCo sim and future ROS 2 hardware bridge."""

    @property
    @abstractmethod
    def sim_time(self) -> float:
        """Current time in seconds."""

    @property
    @abstractmethod
    def dt(self) -> float:
        """Control step period in seconds."""

    @abstractmethod
    def get_joint_positions(self) -> np.ndarray:
        """Current 5-DOF arm joint positions [rad]."""

    @abstractmethod
    def get_joint_velocities(self) -> np.ndarray:
        """Current 5-DOF arm joint velocities [rad/s]."""

    @abstractmethod
    def get_gripper_position(self) -> float:
        """Current gripper joint angle [rad] (0 = closed, >0 = open)."""

    @abstractmethod
    def set_command(self, q_arm: np.ndarray, q_gripper: float) -> None:
        """Send target joint positions [rad] for the 5 arm joints and gripper."""

    @abstractmethod
    def step(self) -> None:
        """Advance simulation by one timestep (or spin once in ROS 2)."""


class MuJoCoOMXInterface(OMXRobotInterface):
    """MuJoCo implementation of OMXRobotInterface."""

    def __init__(self, scene_xml: Path = SCENE_MODEL_XML) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)

        self.arm_qpos_ids = np.array(
            [
                self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                for n in ARM_JOINT_NAMES
            ],
            dtype=int,
        )
        self.arm_dof_ids = np.array(
            [
                self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                for n in ARM_JOINT_NAMES
            ],
            dtype=int,
        )
        self.arm_act_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_JOINT_NAMES],
            dtype=int,
        )

        g_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, GRIPPER_JOINT_NAME)
        g_mimic = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "Gripper_mimic")
        self.gripper_qpos_id = int(self.model.jnt_qposadr[g_jnt])
        self.gripper_mimic_qpos_id = int(self.model.jnt_qposadr[g_mimic])
        self.gripper_act_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_JOINT_NAME)
        )
        self.ee_site_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)
        )

    def reset(
        self,
        q_arm: np.ndarray = HOME_Q_ARM,
        q_gripper: float = GRIPPER_OPEN_RAD,
    ) -> None:
        """Reset MuJoCo simulation and initialize arm cleanly at home pose."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qpos_ids] = q_arm
        self.data.qpos[self.gripper_qpos_id] = q_gripper
        self.data.qpos[self.gripper_mimic_qpos_id] = -q_gripper
        self.data.ctrl[self.arm_act_ids] = q_arm
        self.data.ctrl[self.gripper_act_id] = q_gripper
        mujoco.mj_forward(self.model, self.data)

    @property
    def sim_time(self) -> float:
        return float(self.data.time)

    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep)

    def get_joint_positions(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_ids].copy()

    def get_joint_velocities(self) -> np.ndarray:
        return self.data.qvel[self.arm_dof_ids].copy()

    def get_gripper_position(self) -> float:
        return float(self.data.qpos[self.gripper_qpos_id])

    def get_ee_position(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site_id].copy()

    def get_body_position(self, body_name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise ValueError(f"Body '{body_name}' not found in scene")
        return self.data.xpos[bid].copy()

    def get_all_object_positions(self, names: tuple) -> Dict[str, np.ndarray]:
        return {name: self.get_body_position(name) for name in names}

    def set_command(self, q_arm: np.ndarray, q_gripper: float) -> None:
        self.data.ctrl[self.arm_act_ids] = q_arm
        self.data.ctrl[self.gripper_act_id] = q_gripper

    def step(self) -> None:
        mujoco.mj_step(self.model, self.data)

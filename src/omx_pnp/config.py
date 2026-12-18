"""Configuration constants for ROBOTIS OMX Pick & Place (MuJoCo & ROS 2 compatible)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROBOT_MODEL_XML = PROJECT_ROOT / "models" / "omx_pick_and_place.xml"
SCENE_MODEL_XML = PROJECT_ROOT / "models" / "scene_pick_and_place.xml"
SCENE_JENGA_XML = PROJECT_ROOT / "models" / "scene_jenga_stack.xml"
WRIST_CAM_NAME: str = "wrist_cam"

# Standard standing Jenga block dimensions (meters): 25 mm x 15 mm x 75 mm
JENGA_WIDTH: float = 0.025
JENGA_THICKNESS: float = 0.015
JENGA_HEIGHT: float = 0.075

# Eye-in-Hand overhead scan configuration (centers workspace blocks in wrist_cam 640x480 FOV)
SCAN_Q_ARM = np.array([-0.16, -0.85, 0.20, 1.70, 0.0], dtype=np.float64)
# Safe side-grasp ready home pose
JENGA_HOME_Q_ARM = np.array([0.0, -0.55, 0.45, 0.10, 0.0], dtype=np.float64)

# Official ROBOTIS OMX joint & actuator names (aligned with robotis_mujoco_menagerie & ROS 2)
ARM_JOINT_NAMES: Tuple[str, ...] = (
    "Joint1",
    "Joint2",
    "Joint3",
    "Joint4",
    "Joint5",
)
GRIPPER_JOINT_NAME: str = "Gripper"
EE_SITE_NAME: str = "ee_tcp"

# Joint limits in radians (from official ROBOTIS OMX MJCF)
ARM_JOINT_LOWER = np.array([-4.712389, -2.094395, -2.094395, -1.745329, -4.712389], dtype=np.float64)
ARM_JOINT_UPPER = np.array([6.283185, 1.570796, 1.570796, 1.745329, 4.712389], dtype=np.float64)

# Safe upright-ready home configuration (top-down ready pose well above table)
HOME_Q_ARM = np.array([0.0, -0.35, 0.95, 0.97, 0.0], dtype=np.float64)

# Gripper angles in radians: 0.0 = fully closed, 1.745 = fully open (~100 deg)
GRIPPER_OPEN_RAD: float = 0.60   # ~64 mm jaw gap (plenty of clearance for 25 mm cube)
GRIPPER_CLOSE_RAD: float = 0.05  # firm pinch target for 25 mm cube (contacts around ~0.18 rad)


@dataclass(frozen=True)
class PickPlaceTask:
    """Single Pick & Place task specification in world coordinates."""

    object_name: str
    pick_pos: Tuple[float, float, float]
    place_pos: Tuple[float, float, float]
    pick_yaw: float = 0.0
    place_yaw: float = 0.0


@dataclass(frozen=True)
class PickPlaceConfig:
    """Timing and height parameters for the Pick & Place FSM."""

    control_dt: float = 0.002  # Matches MuJoCo timestep (500 Hz); ROS 2 can downsample
    approach_pitch: float = float(np.pi / 2.0)  # Vertical top-down approach
    hover_offset_z: float = 0.075  # Clearance height above object for pre-grasp / lift / pre-place
    grasp_z_offset: float = 0.001  # Slight upward bias from cube center to avoid table scrape
    place_z_offset: float = 0.004  # Gentle release height slightly above cube center

    # Phase durations (seconds) — conservative speeds suitable for real XL330 servos
    home_duration: float = 1.0
    gripper_duration: float = 0.6
    gripper_settle_duration: float = 0.35
    transit_duration: float = 1.4
    vertical_duration: float = 0.9


DEFAULT_TASKS: Tuple[PickPlaceTask, ...] = (
    PickPlaceTask(
        object_name="cube_red",
        pick_pos=(0.17, -0.08, 0.0125),
        place_pos=(0.17, 0.08, 0.0125),
        pick_yaw=0.0,
        place_yaw=0.0,
    ),
    PickPlaceTask(
        object_name="cube_blue",
        pick_pos=(0.19, 0.00, 0.0125),
        place_pos=(0.12, 0.13, 0.0125),
        pick_yaw=0.0,
        place_yaw=0.0,
    ),
)

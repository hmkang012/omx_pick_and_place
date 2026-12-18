"""Eye-in-Hand vision-guided Finite State Machine for vertical Jenga stacking.

Workflow:
  1. Move wrist camera to high overhead scan pose.
  2. Capture monocular RGB image and detect standing Jenga blocks (no ground truth).
  3. For each detected block (levels 0, 1, 2 -> up to 225 mm tall vertical tower):
     - Side-approach horizontally (pitch = 0 deg) with open gripper
     - Pinch standing Jenga block around center of mass (z = 40 mm)
     - Lift cleanly to tower clearance height
     - Move radially in front of the stack tower, slide over target, descend vertically
     - Gently open gripper and retreat radially backward to avoid bumping the tower
"""

from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np

from .config import (
    GRIPPER_OPEN_RAD,
    JENGA_HEIGHT,
    JENGA_HOME_Q_ARM,
    SCAN_Q_ARM,
)
from .kinematics import OMXKinematics
from .robot_interface import OMXRobotInterface
from .trajectory import CartesianLinearSegment, JointTrajectorySegment, ScalarRampSegment
from .vision import CameraInterface, DetectedJenga, JengaRGBDetector


class JengaFSMState(Enum):
    MOVE_SCAN = auto()
    SETTLE_SCAN = auto()
    OPEN_GRIPPER = auto()
    MOVE_HIGH_PRE_GRASP = auto()
    DESCEND_PRE_GRASP = auto()
    APPROACH_GRASP = auto()
    CLOSE_GRIPPER = auto()
    SETTLE_GRASP = auto()
    LIFT_BLOCK = auto()
    MOVE_ABOVE_PLACE = auto()
    DESCEND_PLACE = auto()
    OPEN_RELEASE = auto()
    SETTLE_RELEASE = auto()
    RETREAT_BACK = auto()
    RETREAT_LIFT = auto()
    RETURN_HOME = auto()
    DONE = auto()


@dataclass(frozen=True)
class JengaStackConfig:
    """Parameters tuned for smooth, tip-free vertical stacking of 75 mm Jenga blocks."""

    stack_xy: Tuple[float, float] = (0.22, 0.10)
    max_blocks: int = 2
    jenga_height: float = JENGA_HEIGHT
    grasp_z: float = 0.040          # Grasp near CoM (37.5 mm) of 75 mm standing block
    transit_clear_z: float = 0.145  # Held block bottom = 105 mm (> 75 mm standing blocks!)
    approach_pitch: float = 0.0     # Horizontal side-grasp (reaches up to z=0.28 m!)
    approach_backoff: float = 0.052 # Radial pull-back distance for approach
    retreat_backoff: float = 0.062  # Radial pull-back distance after releasing on tower
    place_hover_dz: float = 0.018   # Vertical clearance above lower block before setting down
    place_cushion_dz: float = 0.001 # Gentle 1 mm touchdown cushion to prevent tower impact

    gripper_open_rad: float = 0.45  # ~50 mm gap — ample clearance around 15-25 mm Jenga without clipping neighbors
    gripper_close_rad: float = 0.03 # Firm pinch across 15 mm / 25 mm Jenga block

    scan_move_duration: float = 1.2
    scan_settle_duration: float = 0.30
    transit_duration: float = 1.4
    approach_duration: float = 0.9
    vertical_duration: float = 1.0
    gripper_close_duration: float = 0.75
    gripper_open_duration: float = 0.80
    settle_duration: float = 0.35
    home_duration: float = 1.1


class VerticalJengaStackFSM:
    """Vision-guided FSM that locates standing Jenga blocks via wrist RGB camera and stacks them."""

    def __init__(
        self,
        robot: OMXRobotInterface,
        kinematics: OMXKinematics,
        camera: CameraInterface,
        detector: JengaRGBDetector,
        config: Optional[JengaStackConfig] = None,
        vision_debug_dir: Optional[Path] = None,
        vision_mode: str = "wood_top_black",
    ) -> None:
        self.robot = robot
        self.kin = kinematics
        self.camera = camera
        self.detector = detector
        self.cfg = config or JengaStackConfig()
        self.vision_debug_dir = vision_debug_dir
        self.vision_mode = vision_mode

        self.detected_blocks: List[DetectedJenga] = []
        self.block_idx: int = 0
        self.state: JengaFSMState = JengaFSMState.MOVE_SCAN
        self.state_start_time: float = 0.0

        self._q_cmd: np.ndarray = robot.get_joint_positions()
        self._g_cmd: float = robot.get_gripper_position()

        self._joint_traj: Optional[JointTrajectorySegment] = None
        self._cart_traj: Optional[CartesianLinearSegment] = None
        self._grip_traj: Optional[ScalarRampSegment] = None

        self._enter_state(JengaFSMState.MOVE_SCAN)

    @property
    def is_done(self) -> bool:
        return self.state == JengaFSMState.DONE

    def _radial_unit(self, xy: np.ndarray) -> np.ndarray:
        # Radial direction from Joint1 Z-axis pivot at (-0.01125, 0)
        v = xy - np.array([-0.01125, 0.0], dtype=np.float64)
        norm = float(np.linalg.norm(v))
        if norm < 1e-6:
            return np.array([1.0, 0.0], dtype=np.float64)
        return v / norm

    def _current_pick_and_place_poses(self) -> Tuple[np.ndarray, ...]:
        det = self.detected_blocks[self.block_idx]
        pick_xy = det.world_center_pos[:2]
        u_pick = self._radial_unit(pick_xy)

        stack_xy = np.array(self.cfg.stack_xy, dtype=np.float64)
        u_stack = self._radial_unit(stack_xy)

        grasp_z = self.cfg.grasp_z
        # Level 0 -> bottom at 0, Level 1 -> bottom at 75 mm, Level 2 -> bottom at 150 mm
        place_z = self.block_idx * self.cfg.jenga_height + grasp_z + self.cfg.place_cushion_dz
        # Always lift high enough that held block bottom clears all 75 mm standing blocks!
        lift_z = max(self.cfg.transit_clear_z, place_z + self.cfg.place_hover_dz)
        retreat_high_z = max(self.cfg.transit_clear_z, place_z + 0.010)

        pre_grasp_xy = pick_xy - self.cfg.approach_backoff * u_pick
        p_high_pre_grasp = np.array([pre_grasp_xy[0], pre_grasp_xy[1], self.cfg.transit_clear_z])
        p_pre_grasp = np.array([pre_grasp_xy[0], pre_grasp_xy[1], grasp_z])
        p_grasp = np.array([pick_xy[0], pick_xy[1], grasp_z])
        p_lift = np.array([pick_xy[0], pick_xy[1], lift_z])

        p_above_place = np.array([stack_xy[0], stack_xy[1], lift_z])
        p_place = np.array([stack_xy[0], stack_xy[1], place_z])

        retreat_xy = stack_xy - self.cfg.retreat_backoff * u_stack
        p_retreat = np.array([retreat_xy[0], retreat_xy[1], place_z + 0.004])
        p_retreat_high = np.array([retreat_xy[0], retreat_xy[1], retreat_high_z])

        return (
            p_high_pre_grasp,
            p_pre_grasp,
            p_grasp,
            p_lift,
            p_above_place,
            p_place,
            p_retreat,
            p_retreat_high,
        )

    def _run_vision_scan(self) -> None:
        """Capture RGB frame from wrist camera and estimate 3D poses of standing Jenga blocks."""
        rgb = self.camera.get_rgb_frame()
        intrinsics = self.camera.get_intrinsics()
        q_actual = self.robot.get_joint_positions()
        dets, annotated = self.detector.detect_from_rgb(
            rgb=rgb,
            intrinsics=intrinsics,
            q_arm=q_actual,
            mode=self.vision_mode,
        )
        if self.vision_debug_dir is not None:
            self.detector.save_annotated(annotated, self.vision_debug_dir / "wrist_cam_scan.png")

        # Filter out any detection already inside the target stack zone
        stack_xy = np.array(self.cfg.stack_xy, dtype=np.float64)
        filtered = [d for d in dets if float(np.linalg.norm(d.world_center_pos[:2] - stack_xy)) > 0.045]
        self.detected_blocks = filtered[: self.cfg.max_blocks]

        print(f"[Vision] Detected {len(self.detected_blocks)} standing Jenga block(s) from wrist_cam RGB:")
        for i, d in enumerate(self.detected_blocks, start=1):
            print(
                f"  Block #{i}: pixel=({d.pixel_uv[0]:.1f}, {d.pixel_uv[1]:.1f}) "
                f"-> est_center=({d.world_center_pos[0]:.4f}, {d.world_center_pos[1]:.4f}, {d.world_center_pos[2]:.4f}) m"
            )

    def _enter_state(self, new_state: JengaFSMState) -> None:
        self.state = new_state
        self.state_start_time = self.robot.sim_time
        self._joint_traj = None
        self._cart_traj = None
        self._grip_traj = None

        q_cur = self._q_cmd.copy()
        g_cur = self._g_cmd

        if new_state == JengaFSMState.MOVE_SCAN:
            self._joint_traj = JointTrajectorySegment(q_cur, SCAN_Q_ARM, self.cfg.scan_move_duration)
            self._grip_traj = ScalarRampSegment(g_cur, self.cfg.gripper_open_rad, self.cfg.scan_move_duration)
            return

        if new_state == JengaFSMState.SETTLE_SCAN:
            return

        if new_state == JengaFSMState.RETURN_HOME:
            self._joint_traj = JointTrajectorySegment(q_cur, JENGA_HOME_Q_ARM, self.cfg.home_duration)
            return

        if new_state == JengaFSMState.DONE:
            return

        (
            p_high_pre_grasp,
            p_pre_grasp,
            p_grasp,
            p_lift,
            p_above_place,
            p_place,
            p_retreat,
            p_retreat_high,
        ) = self._current_pick_and_place_poses()
        pitch = self.cfg.approach_pitch

        if new_state == JengaFSMState.OPEN_GRIPPER:
            self._grip_traj = ScalarRampSegment(g_cur, self.cfg.gripper_open_rad, 0.45)

        elif new_state == JengaFSMState.MOVE_HIGH_PRE_GRASP:
            ik = self.kin.solve_ik(p_high_pre_grasp, pitch=pitch, yaw=0.0, q_init=q_cur)
            if not ik.success:
                raise RuntimeError(
                    f"IK failed for MOVE_HIGH_PRE_GRASP at {p_high_pre_grasp.round(4)}: err={ik.pos_error:.4f}"
                )
            self._joint_traj = JointTrajectorySegment(q_cur, ik.q_arm, self.cfg.transit_duration)

        elif new_state == JengaFSMState.DESCEND_PRE_GRASP:
            self._cart_traj = CartesianLinearSegment(
                kinematics=self.kin,
                p_start=p_high_pre_grasp,
                p_goal=p_pre_grasp,
                pitch=pitch,
                yaw_start=0.0,
                yaw_goal=0.0,
                q_start=q_cur,
                duration=self.cfg.vertical_duration,
            )

        elif new_state == JengaFSMState.APPROACH_GRASP:
            self._cart_traj = CartesianLinearSegment(
                kinematics=self.kin,
                p_start=p_pre_grasp,
                p_goal=p_grasp,
                pitch=pitch,
                yaw_start=0.0,
                yaw_goal=0.0,
                q_start=q_cur,
                duration=self.cfg.approach_duration,
            )

        elif new_state == JengaFSMState.CLOSE_GRIPPER:
            self._grip_traj = ScalarRampSegment(g_cur, self.cfg.gripper_close_rad, self.cfg.gripper_close_duration)

        elif new_state == JengaFSMState.SETTLE_GRASP:
            pass

        elif new_state == JengaFSMState.LIFT_BLOCK:
            self._cart_traj = CartesianLinearSegment(
                kinematics=self.kin,
                p_start=p_grasp,
                p_goal=p_lift,
                pitch=pitch,
                yaw_start=0.0,
                yaw_goal=0.0,
                q_start=q_cur,
                duration=self.cfg.vertical_duration,
            )

        elif new_state == JengaFSMState.MOVE_ABOVE_PLACE:
            ik = self.kin.solve_ik(p_above_place, pitch=pitch, yaw=0.0, q_init=q_cur)
            if not ik.success:
                raise RuntimeError(
                    f"IK failed for MOVE_ABOVE_PLACE at {p_above_place.round(4)}: err={ik.pos_error:.4f}"
                )
            self._joint_traj = JointTrajectorySegment(q_cur, ik.q_arm, self.cfg.transit_duration)

        elif new_state == JengaFSMState.DESCEND_PLACE:
            self._cart_traj = CartesianLinearSegment(
                kinematics=self.kin,
                p_start=p_above_place,
                p_goal=p_place,
                pitch=pitch,
                yaw_start=0.0,
                yaw_goal=0.0,
                q_start=q_cur,
                duration=1.1,
            )

        elif new_state == JengaFSMState.OPEN_RELEASE:
            self._grip_traj = ScalarRampSegment(g_cur, self.cfg.gripper_open_rad, self.cfg.gripper_open_duration)

        elif new_state == JengaFSMState.SETTLE_RELEASE:
            pass

        elif new_state == JengaFSMState.RETREAT_BACK:
            self._cart_traj = CartesianLinearSegment(
                kinematics=self.kin,
                p_start=p_place,
                p_goal=p_retreat,
                pitch=pitch,
                yaw_start=0.0,
                yaw_goal=0.0,
                q_start=q_cur,
                duration=self.cfg.approach_duration,
            )

        elif new_state == JengaFSMState.RETREAT_LIFT:
            self._cart_traj = CartesianLinearSegment(
                kinematics=self.kin,
                p_start=p_retreat,
                p_goal=p_retreat_high,
                pitch=pitch,
                yaw_start=0.0,
                yaw_goal=0.0,
                q_start=q_cur,
                duration=0.7,
            )

    def _next_state(self) -> JengaFSMState:
        if self.state == JengaFSMState.MOVE_SCAN:
            return JengaFSMState.SETTLE_SCAN

        if self.state == JengaFSMState.SETTLE_SCAN:
            self._run_vision_scan()
            if not self.detected_blocks:
                print("[Vision] No Jenga blocks detected; returning home.")
                return JengaFSMState.RETURN_HOME
            return JengaFSMState.OPEN_GRIPPER

        if self.state == JengaFSMState.RETREAT_LIFT:
            if self.block_idx + 1 < len(self.detected_blocks):
                self.block_idx += 1
                return JengaFSMState.MOVE_HIGH_PRE_GRASP
            return JengaFSMState.RETURN_HOME

        transitions = {
            JengaFSMState.OPEN_GRIPPER: JengaFSMState.MOVE_HIGH_PRE_GRASP,
            JengaFSMState.MOVE_HIGH_PRE_GRASP: JengaFSMState.DESCEND_PRE_GRASP,
            JengaFSMState.DESCEND_PRE_GRASP: JengaFSMState.APPROACH_GRASP,
            JengaFSMState.APPROACH_GRASP: JengaFSMState.CLOSE_GRIPPER,
            JengaFSMState.CLOSE_GRIPPER: JengaFSMState.SETTLE_GRASP,
            JengaFSMState.SETTLE_GRASP: JengaFSMState.LIFT_BLOCK,
            JengaFSMState.LIFT_BLOCK: JengaFSMState.MOVE_ABOVE_PLACE,
            JengaFSMState.MOVE_ABOVE_PLACE: JengaFSMState.DESCEND_PLACE,
            JengaFSMState.DESCEND_PLACE: JengaFSMState.OPEN_RELEASE,
            JengaFSMState.OPEN_RELEASE: JengaFSMState.SETTLE_RELEASE,
            JengaFSMState.SETTLE_RELEASE: JengaFSMState.RETREAT_BACK,
            JengaFSMState.RETREAT_BACK: JengaFSMState.RETREAT_LIFT,
            JengaFSMState.RETURN_HOME: JengaFSMState.DONE,
            JengaFSMState.DONE: JengaFSMState.DONE,
        }
        return transitions[self.state]

    def update(self) -> Tuple[np.ndarray, float]:
        elapsed = self.robot.sim_time - self.state_start_time
        phase_done = False

        if self._joint_traj is not None:
            self._q_cmd, _ = self._joint_traj.evaluate(elapsed)
            phase_done = elapsed >= self._joint_traj.duration
            if self._grip_traj is not None:
                self._g_cmd = self._grip_traj.evaluate(elapsed)
        elif self._cart_traj is not None:
            self._q_cmd = self._cart_traj.evaluate(elapsed)
            phase_done = elapsed >= self._cart_traj.duration
        elif self._grip_traj is not None:
            self._g_cmd = self._grip_traj.evaluate(elapsed)
            phase_done = elapsed >= self._grip_traj.duration
        elif self.state == JengaFSMState.SETTLE_SCAN:
            phase_done = elapsed >= self.cfg.scan_settle_duration
        elif self.state in (JengaFSMState.SETTLE_GRASP, JengaFSMState.SETTLE_RELEASE):
            phase_done = elapsed >= self.cfg.settle_duration

        self.robot.set_command(self._q_cmd, self._g_cmd)

        if phase_done and self.state != JengaFSMState.DONE:
            self._enter_state(self._next_state())

        return self._q_cmd, self._g_cmd

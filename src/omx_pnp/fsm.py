"""Finite State Machine (FSM) for ROBOTIS OMX Pick & Place."""

from enum import Enum, auto
from typing import List, Optional, Sequence, Tuple
import numpy as np

from .config import (
    GRIPPER_CLOSE_RAD,
    GRIPPER_OPEN_RAD,
    HOME_Q_ARM,
    PickPlaceConfig,
    PickPlaceTask,
)
from .kinematics import OMXKinematics
from .robot_interface import OMXRobotInterface
from .trajectory import CartesianLinearSegment, JointTrajectorySegment, ScalarRampSegment


class FSMState(Enum):
    INIT_HOME = auto()
    OPEN_GRIPPER = auto()
    MOVE_PRE_GRASP = auto()
    DESCEND_GRASP = auto()
    CLOSE_GRIPPER = auto()
    SETTLE_GRASP = auto()
    LIFT_OBJECT = auto()
    MOVE_PRE_PLACE = auto()
    DESCEND_PLACE = auto()
    OPEN_RELEASE = auto()
    SETTLE_RELEASE = auto()
    RETREAT_UP = auto()
    RETURN_HOME = auto()
    DONE = auto()


class PickAndPlaceFSM:
    """Executes one or more Pick & Place tasks using IK + minimum-jerk trajectories."""

    def __init__(
        self,
        robot: OMXRobotInterface,
        kinematics: OMXKinematics,
        tasks: Sequence[PickPlaceTask],
        config: Optional[PickPlaceConfig] = None,
    ) -> None:
        if not tasks:
            raise ValueError("At least one PickPlaceTask must be provided.")
        self.robot = robot
        self.kin = kinematics
        self.tasks: List[PickPlaceTask] = list(tasks)
        self.cfg = config or PickPlaceConfig()

        self.task_idx: int = 0
        self.state: FSMState = FSMState.INIT_HOME
        self.state_start_time: float = 0.0

        self._q_cmd: np.ndarray = robot.get_joint_positions()
        self._g_cmd: float = robot.get_gripper_position()

        self._joint_traj: Optional[JointTrajectorySegment] = None
        self._cart_traj: Optional[CartesianLinearSegment] = None
        self._grip_traj: Optional[ScalarRampSegment] = None

        self.state_history: List[Tuple[float, int, str]] = []
        self._enter_state(FSMState.INIT_HOME)

    @property
    def current_task(self) -> PickPlaceTask:
        return self.tasks[min(self.task_idx, len(self.tasks) - 1)]

    @property
    def is_done(self) -> bool:
        return self.state == FSMState.DONE

    def _task_waypoints(self, task: PickPlaceTask) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pick = np.array(task.pick_pos, dtype=np.float64)
        place = np.array(task.place_pos, dtype=np.float64)

        grasp_pos = pick + np.array([0.0, 0.0, self.cfg.grasp_z_offset])
        pre_grasp_pos = grasp_pos + np.array([0.0, 0.0, self.cfg.hover_offset_z])

        place_pos = place + np.array([0.0, 0.0, self.cfg.place_z_offset])
        pre_place_pos = place_pos + np.array([0.0, 0.0, self.cfg.hover_offset_z])
        return pre_grasp_pos, grasp_pos, pre_place_pos, place_pos

    def _enter_state(self, new_state: FSMState) -> None:
        self.state = new_state
        self.state_start_time = self.robot.sim_time
        self._joint_traj = None
        self._cart_traj = None
        self._grip_traj = None
        self.state_history.append((self.state_start_time, self.task_idx, new_state.name))

        q_cur = self._q_cmd.copy()
        g_cur = self._g_cmd
        task = self.current_task
        pre_grasp, grasp, pre_place, place = self._task_waypoints(task)

        if new_state == FSMState.INIT_HOME:
            self._joint_traj = JointTrajectorySegment(q_cur, HOME_Q_ARM, self.cfg.home_duration)

        elif new_state == FSMState.OPEN_GRIPPER:
            self._grip_traj = ScalarRampSegment(g_cur, GRIPPER_OPEN_RAD, self.cfg.gripper_duration)

        elif new_state == FSMState.MOVE_PRE_GRASP:
            ik = self.kin.solve_ik(pre_grasp, pitch=self.cfg.approach_pitch, yaw=task.pick_yaw, q_init=q_cur)
            if not ik.success:
                raise RuntimeError(f"IK failed for MOVE_PRE_GRASP at {pre_grasp}: err={ik.pos_error:.4f}")
            self._joint_traj = JointTrajectorySegment(q_cur, ik.q_arm, self.cfg.transit_duration)

        elif new_state == FSMState.DESCEND_GRASP:
            self._cart_traj = CartesianLinearSegment(
                kinematics=self.kin,
                p_start=pre_grasp,
                p_goal=grasp,
                pitch=self.cfg.approach_pitch,
                yaw_start=task.pick_yaw,
                yaw_goal=task.pick_yaw,
                q_start=q_cur,
                duration=self.cfg.vertical_duration,
            )

        elif new_state == FSMState.CLOSE_GRIPPER:
            self._grip_traj = ScalarRampSegment(g_cur, GRIPPER_CLOSE_RAD, self.cfg.gripper_duration)

        elif new_state == FSMState.SETTLE_GRASP:
            pass  # Hold commands steady while contact stabilizes

        elif new_state == FSMState.LIFT_OBJECT:
            self._cart_traj = CartesianLinearSegment(
                kinematics=self.kin,
                p_start=grasp,
                p_goal=pre_grasp,
                pitch=self.cfg.approach_pitch,
                yaw_start=task.pick_yaw,
                yaw_goal=task.pick_yaw,
                q_start=q_cur,
                duration=self.cfg.vertical_duration,
            )

        elif new_state == FSMState.MOVE_PRE_PLACE:
            ik = self.kin.solve_ik(pre_place, pitch=self.cfg.approach_pitch, yaw=task.place_yaw, q_init=q_cur)
            if not ik.success:
                raise RuntimeError(f"IK failed for MOVE_PRE_PLACE at {pre_place}: err={ik.pos_error:.4f}")
            self._joint_traj = JointTrajectorySegment(q_cur, ik.q_arm, self.cfg.transit_duration)

        elif new_state == FSMState.DESCEND_PLACE:
            self._cart_traj = CartesianLinearSegment(
                kinematics=self.kin,
                p_start=pre_place,
                p_goal=place,
                pitch=self.cfg.approach_pitch,
                yaw_start=task.place_yaw,
                yaw_goal=task.place_yaw,
                q_start=q_cur,
                duration=self.cfg.vertical_duration,
            )

        elif new_state == FSMState.OPEN_RELEASE:
            self._grip_traj = ScalarRampSegment(g_cur, GRIPPER_OPEN_RAD, self.cfg.gripper_duration)

        elif new_state == FSMState.SETTLE_RELEASE:
            pass

        elif new_state == FSMState.RETREAT_UP:
            self._cart_traj = CartesianLinearSegment(
                kinematics=self.kin,
                p_start=place,
                p_goal=pre_place,
                pitch=self.cfg.approach_pitch,
                yaw_start=task.place_yaw,
                yaw_goal=task.place_yaw,
                q_start=q_cur,
                duration=self.cfg.vertical_duration,
            )

        elif new_state == FSMState.RETURN_HOME:
            self._joint_traj = JointTrajectorySegment(q_cur, HOME_Q_ARM, self.cfg.home_duration)

        elif new_state == FSMState.DONE:
            pass

    def _next_state(self) -> FSMState:
        transitions = {
            FSMState.INIT_HOME: FSMState.OPEN_GRIPPER,
            FSMState.OPEN_GRIPPER: FSMState.MOVE_PRE_GRASP,
            FSMState.MOVE_PRE_GRASP: FSMState.DESCEND_GRASP,
            FSMState.DESCEND_GRASP: FSMState.CLOSE_GRIPPER,
            FSMState.CLOSE_GRIPPER: FSMState.SETTLE_GRASP,
            FSMState.SETTLE_GRASP: FSMState.LIFT_OBJECT,
            FSMState.LIFT_OBJECT: FSMState.MOVE_PRE_PLACE,
            FSMState.MOVE_PRE_PLACE: FSMState.DESCEND_PLACE,
            FSMState.DESCEND_PLACE: FSMState.OPEN_RELEASE,
            FSMState.OPEN_RELEASE: FSMState.SETTLE_RELEASE,
            FSMState.SETTLE_RELEASE: FSMState.RETREAT_UP,
            FSMState.RETURN_HOME: FSMState.DONE,
            FSMState.DONE: FSMState.DONE,
        }
        if self.state == FSMState.RETREAT_UP:
            if self.task_idx + 1 < len(self.tasks):
                self.task_idx += 1
                return FSMState.MOVE_PRE_GRASP
            return FSMState.RETURN_HOME
        return transitions[self.state]

    def update(self) -> Tuple[np.ndarray, float]:
        """Compute and send the next control command, advancing FSM state as phases finish."""
        elapsed = self.robot.sim_time - self.state_start_time
        phase_done = False

        if self._joint_traj is not None:
            self._q_cmd, _ = self._joint_traj.evaluate(elapsed)
            phase_done = elapsed >= self._joint_traj.duration
        elif self._cart_traj is not None:
            self._q_cmd = self._cart_traj.evaluate(elapsed)
            phase_done = elapsed >= self._cart_traj.duration
        elif self._grip_traj is not None:
            self._g_cmd = self._grip_traj.evaluate(elapsed)
            phase_done = elapsed >= self._grip_traj.duration
        elif self.state in (FSMState.SETTLE_GRASP, FSMState.SETTLE_RELEASE):
            phase_done = elapsed >= self.cfg.gripper_settle_duration
        elif self.state == FSMState.DONE:
            phase_done = False

        self.robot.set_command(self._q_cmd, self._g_cmd)

        if phase_done and self.state != FSMState.DONE:
            self._enter_state(self._next_state())

        return self._q_cmd, self._g_cmd

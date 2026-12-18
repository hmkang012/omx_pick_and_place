"""Gymnasium RL environment for ROBOTIS OMX Vertical Jenga Pick & Place / 2-Tier Stacking.

Action space (Operational Space Control, 4D continuous in [-1, 1]):
    [dx, dy, dz, gripper_cmd]
    - (dx, dy, dz) updates desired horizontal (pitch=0) ee_tcp target via fast warm-started IK.
    - gripper_cmd maps [-1, +1] -> [GRIPPER_CLOSE, GRIPPER_OPEN].

Tasks:
    - "place":  Pick a standing Jenga block from a randomized XY position and place it upright
                on the target pad (1-tier, z_center = 37.5 mm).
    - "stack2": Pick a standing Jenga block from a randomized XY position and stack it vertically
                on top of an already-standing base Jenga block (2-tier, z_center = 112.5 mm, 150 mm tall).
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from .config import ARM_JOINT_NAMES, EE_SITE_NAME, GRIPPER_JOINT_NAME, JENGA_HEIGHT, PROJECT_ROOT
from .kinematics import OMXKinematics

SCENE_JENGA_RL_XML = PROJECT_ROOT / "models" / "scene_jenga_rl.xml"


class OMXJengaEnv(gym.Env):
    """MuJoCo Gymnasium environment for ROBOTIS OMX Jenga manipulation RL."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        task: str = "place",
        render_mode: Optional[str] = None,
        max_steps: int = 120,
        n_substeps: int = 25,  # 25 * 0.002 s = 0.05 s (20 Hz policy rate)
        max_delta_pos: float = 0.015,
        randomize_range: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.20, 0.25), (-0.10, -0.02)),
        stack_xy: Tuple[float, float] = (0.22, 0.10),
        obs_noise_std: float = 0.0,
        scene_xml: Path = SCENE_JENGA_RL_XML,
    ) -> None:
        super().__init__()
        if task not in ("place", "stack2"):
            raise ValueError(f"Unsupported task '{task}'. Choose 'place' or 'stack2'.")

        self.task = task
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.n_substeps = n_substeps
        self.max_delta_pos = max_delta_pos
        self.x_range, self.y_range = randomize_range
        self.stack_xy = np.array(stack_xy, dtype=np.float64)
        self.obs_noise_std = obs_noise_std

        self.gripper_close = 0.03
        self.gripper_open = 0.45

        # Safe horizontal workspace bounds (pitch=0)
        self.ws_low = np.array([0.145, -0.14, 0.036], dtype=np.float64)
        self.ws_high = np.array([0.295, 0.14, 0.175], dtype=np.float64)

        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        self.kin = OMXKinematics()
        self._renderer: Optional[mujoco.Renderer] = None

        # Index lookups
        self.arm_qpos_ids = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINT_NAMES],
            dtype=int,
        )
        self.arm_act_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_JOINT_NAMES],
            dtype=int,
        )
        self.g_qpos_id = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, GRIPPER_JOINT_NAME)]
        )
        self.g_mimic_qpos_id = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "Gripper_mimic")]
        )
        self.g_act_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_JOINT_NAME))
        self.ee_site_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME))
        self.goal_site_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_marker"))

        self.target_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "jenga_target"))
        self.base_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "jenga_base"))
        self.target_jnt_qpos = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "jenga_target_joint")]
        )
        self.base_jnt_qpos = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "jenga_base_joint")]
        )

        # Contact geom IDs for reliable grasp detection
        self.target_geom_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "jenga_target_geom"))
        self.left_pad_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_pad"))
        self.right_pad_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_finger_pad"))

        # Goal center depends on task
        goal_z = 0.5 * JENGA_HEIGHT if self.task == "place" else 1.5 * JENGA_HEIGHT
        self.goal_pos = np.array([self.stack_xy[0], self.stack_xy[1], goal_z], dtype=np.float64)

        # Spaces
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(23,), dtype=np.float32)

        # Episode state
        self._step_count = 0
        self._tcp_target = np.array([0.19, -0.05, 0.08], dtype=np.float64)
        self._q_target = np.zeros(5, dtype=np.float64)
        self._g_target = self.gripper_open
        self._ever_grasped = False
        self._max_block_z = 0.0375
        self._success_hold_steps = 0

    def _get_block_tilt_deg(self, body_id: int) -> float:
        rot = self.data.xmat[body_id].reshape(3, 3)
        cos_tilt = float(np.clip(abs(rot[2, 2]), -1.0, 1.0))
        return float(np.rad2deg(np.arccos(cos_tilt)))

    def _is_grasped(self) -> bool:
        left_touch = False
        right_touch = False
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 == self.target_geom_id and g2 == self.left_pad_id) or (
                g2 == self.target_geom_id and g1 == self.left_pad_id
            ):
                left_touch = True
            elif (g1 == self.target_geom_id and g2 == self.right_pad_id) or (
                g2 == self.target_geom_id and g1 == self.right_pad_id
            ):
                right_touch = True
        return left_touch and right_touch

    def _get_obs(self) -> np.ndarray:
        tcp_pos = self.data.site_xpos[self.ee_site_id].copy()
        q_arm = self.data.qpos[self.arm_qpos_ids].copy()
        g_pos = float(self.data.qpos[self.g_qpos_id])
        block_pos = self.data.xpos[self.target_body_id].copy()
        if self.obs_noise_std > 0.0:
            block_pos = block_pos + self.np_random.normal(0.0, self.obs_noise_std, size=3)

        rot = self.data.xmat[self.target_body_id].reshape(3, 3)
        up_z = float(abs(rot[2, 2]))
        grasped = 1.0 if self._is_grasped() else 0.0

        obs = np.concatenate(
            [
                tcp_pos,
                [g_pos],
                q_arm,
                block_pos,
                [up_z],
                block_pos - tcp_pos,
                self.goal_pos - block_pos,
                self.goal_pos,
                [grasped],
            ]
        ).astype(np.float32)
        return obs

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # Sample or accept explicit standing Jenga spawn XY
        if options is not None and "spawn_xy" in options:
            sx, sy = float(options["spawn_xy"][0]), float(options["spawn_xy"][1])
        else:
            sx = float(self.np_random.uniform(self.x_range[0], self.x_range[1]))
            sy = float(self.np_random.uniform(self.y_range[0], self.y_range[1]))

        # Set target standing Jenga pose
        self.data.qpos[self.target_jnt_qpos : self.target_jnt_qpos + 3] = [sx, sy, 0.5 * JENGA_HEIGHT]
        self.data.qpos[self.target_jnt_qpos + 3 : self.target_jnt_qpos + 7] = [1.0, 0.0, 0.0, 0.0]

        # Set base Jenga pose ('stack2' stands at target pad; 'place' parks far away out of scene)
        if self.task == "stack2":
            self.data.qpos[self.base_jnt_qpos : self.base_jnt_qpos + 3] = [
                self.stack_xy[0],
                self.stack_xy[1],
                0.5 * JENGA_HEIGHT,
            ]
        else:
            self.data.qpos[self.base_jnt_qpos : self.base_jnt_qpos + 3] = [-1.5, -1.5, 0.5 * JENGA_HEIGHT]
        self.data.qpos[self.base_jnt_qpos + 3 : self.base_jnt_qpos + 7] = [1.0, 0.0, 0.0, 0.0]

        # Update visual goal marker
        self.model.site_pos[self.goal_site_id] = self.goal_pos

        # Initialize arm cleanly in a ready horizontal pose safely behind the spawn region
        self._tcp_target = np.array([0.165, -0.05, 0.075], dtype=np.float64)
        ik = self.kin.solve_ik(self._tcp_target, pitch=0.0, yaw=0.0)
        self._q_target = ik.q_arm.copy()
        self._g_target = self.gripper_open

        self.data.qpos[self.arm_qpos_ids] = self._q_target
        self.data.qpos[self.g_qpos_id] = self._g_target
        self.data.qpos[self.g_mimic_qpos_id] = -self._g_target
        self.data.ctrl[self.arm_act_ids] = self._q_target
        self.data.ctrl[self.g_act_id] = self._g_target
        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        self._ever_grasped = False
        self._ever_lifted = False
        self._max_block_z = 0.5 * JENGA_HEIGHT
        self._success_hold_steps = 0
        self._prev_dist_tcp_block = float(
            np.linalg.norm(self.data.site_xpos[self.ee_site_id] - self.data.xpos[self.target_body_id])
        )
        self._prev_dist_block_goal = float(
            np.linalg.norm(self.data.xpos[self.target_body_id] - self.goal_pos)
        )
        self._prev_block_z = float(self.data.xpos[self.target_body_id][2])

        info = {
            "spawn_xy": np.array([sx, sy], dtype=np.float64),
            "is_success": False,
        }
        return self._get_obs(), info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._step_count += 1

        # Operational space delta update
        delta_pos = action[:3] * self.max_delta_pos
        candidate_tcp = np.clip(self._tcp_target + delta_pos, self.ws_low, self.ws_high)
        ik = self.kin.solve_ik(
            candidate_tcp,
            pitch=0.0,
            yaw=0.0,
            q_init=self._q_target,
            max_iters=20,
            pos_tol=1e-3,
            rot_tol=1e-2,
        )
        if ik.success or ik.pos_error < 0.008:
            self._tcp_target = candidate_tcp
            self._q_target = ik.q_arm

        # Continuous gripper command
        self._g_target = float(
            self.gripper_close + 0.5 * (action[3] + 1.0) * (self.gripper_open - self.gripper_close)
        )

        self.data.ctrl[self.arm_act_ids] = self._q_target
        self.data.ctrl[self.g_act_id] = self._g_target
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        # Compute state & metrics
        tcp_pos = self.data.site_xpos[self.ee_site_id].copy()
        block_pos = self.data.xpos[self.target_body_id].copy()
        g_pos = float(self.data.qpos[self.g_qpos_id])
        tilt_deg = self._get_block_tilt_deg(self.target_body_id)
        base_tilt_deg = self._get_block_tilt_deg(self.base_body_id) if self.task == "stack2" else 0.0

        grasped = self._is_grasped()
        first_grasp = grasped and (not self._ever_grasped)
        if grasped:
            self._ever_grasped = True
        if block_pos[2] > self._max_block_z:
            self._max_block_z = float(block_pos[2])

        dist_tcp_block = float(np.linalg.norm(tcp_pos - block_pos))
        dist_block_goal = float(np.linalg.norm(block_pos - self.goal_pos))
        xy_err = float(np.linalg.norm(block_pos[:2] - self.goal_pos[:2]))
        z_err = abs(float(block_pos[2] - self.goal_pos[2]))

        # --- Potential-Based Progress Reward (eliminates hovering local optimum!) ---
        # Standing still earns 0 progress and pays -0.05/step time cost, forcing active grasping.
        near_goal = (xy_err < 0.022) and (z_err < 0.012)
        reward = -0.05  # Per-step time cost prevents idling/hovering

        # 1) Progress reaching the standing block (delta distance only!)
        if not self._ever_grasped:
            reward += 25.0 * (self._prev_dist_tcp_block - dist_tcp_block)
            if dist_tcp_block < 0.022 and g_pos < 0.25:
                # Encourage pinching once jaws surround the block
                reward += 0.20

        # 2) One-time grasp milestone + gentle holding bonus before arrival
        if first_grasp:
            reward += 3.0
        if grasped and not near_goal:
            reward += 0.25

        # 3) Lift & transport progress toward goal (delta progress only!)
        if grasped or self._ever_grasped:
            if not near_goal:
                reward += 25.0 * max(-0.02, min(0.02, float(block_pos[2] - self._prev_block_z)))
            if (not self._ever_lifted) and block_pos[2] > 0.065:
                self._ever_lifted = True
                reward += 3.0
            reward += 35.0 * (self._prev_dist_block_goal - dist_block_goal)

        # 4) Upright placement & clean release at goal
        if near_goal and tilt_deg < 10.0 and base_tilt_deg < 10.0:
            open_frac = float(np.clip((g_pos - 0.22) / (self.gripper_open - 0.22), 0.0, 1.0))
            retreat_frac = float(np.clip((dist_tcp_block - 0.025) / 0.035, 0.0, 1.0))
            reward += 0.5 + 1.0 * open_frac + 1.0 * retreat_frac

        # Action smoothness regularization
        reward -= 0.01 * float(np.sum(action ** 2))

        self._prev_dist_tcp_block = dist_tcp_block
        self._prev_dist_block_goal = dist_block_goal
        self._prev_block_z = float(block_pos[2])

        # Success criterion: upright at goal, released & finger cleared for 3 consecutive steps
        is_placed_now = (
            xy_err < 0.015
            and z_err < 0.006
            and tilt_deg < 8.0
            and base_tilt_deg < 8.0
            and not grasped
            and g_pos > 0.28
            and dist_tcp_block > 0.030
        )
        if is_placed_now:
            self._success_hold_steps += 1
        else:
            self._success_hold_steps = 0

        is_success = self._success_hold_steps >= 3
        terminated = False
        if is_success:
            reward += 30.0
            terminated = True
        elif tilt_deg > 35.0:
            # Moderate tip penalty (avoids fear-of-contact local optimum while discouraging knocking over)
            reward -= 1.5
            terminated = True
        elif self.task == "stack2" and base_tilt_deg > 20.0:
            reward -= 2.0
            terminated = True

        truncated = (self._step_count >= self.max_steps) and not terminated

        info = {
            "is_success": bool(is_success),
            "xy_err_mm": xy_err * 1000.0,
            "z_err_mm": z_err * 1000.0,
            "tilt_deg": tilt_deg,
            "base_tilt_deg": base_tilt_deg,
            "ever_grasped": self._ever_grasped,
            "max_block_z_mm": self._max_block_z * 1000.0,
            "sim_time": float(self.data.time),
        }
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(self.data, camera="overview")
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

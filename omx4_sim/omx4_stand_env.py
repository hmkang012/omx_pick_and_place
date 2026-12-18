"""OpenMANIPULATOR-X (4 joints + gripper): STANDING dominoes, stack #2 on top of #1 (small face on small face).

Model: robotis_mujoco_menagerie/robotis_open_manipulator_x (not modified).
- 4 arm joints (Joint1 yaw, Joint2-4 pitch) -> gripper pointing straight down, x/y/z controllable.
- There is NO wrist roll, so the finger-closing axis is always tangential to the arm direction.
  Domino yaw therefore cannot be matched freely: see `grasp_misalignment`.
- The measured finger gap range in this model is ~22 mm (closed) .. ~80 mm (open). A 24 mm wide,
  10 mm thick domino is hard to pinch across its width, so the domino is grasped across its LENGTH
  (the two small end faces, 48 mm apart).
- Domino size is an assumption (48 x 24 x 10 mm) - change DOMINO_SIZE to your real pieces.
"""
from __future__ import annotations

import numpy as np
import mujoco

ARM_DOF = 4
GRIP_OPEN, GRIP_CLOSE = 0.013, -0.010          # finger slide position [m]; gap ~ 0.042 + 2*q
DOMINO_SIZE = np.array([0.024, 0.010, 0.048])   # STANDING domino: width(x), thickness(y), height(z) [m]
TIP_X = 0.147                                   # fingertip along link5 x-axis [m]
HOME_EE = np.array([0.10, 0.0, 0.085])
WS_LOW = np.array([-0.25, -0.25, 0.002])   # loose box; reachability is limited by the IK itself
WS_HIGH = np.array([0.25, 0.25, 0.20])


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def size_z(env):
    return float(env.size[2] / 2)


class Omx4DominoEnv:
    def __init__(self, scene_xml, n_dominoes=2, seed=0, n_substeps=25, size=DOMINO_SIZE, grip_kp=500.0, arm_kp=200.0):
        self.size = np.asarray(size, float)
        self.n = n_dominoes
        spec = mujoco.MjSpec.from_file(scene_xml)
        spec.body("link5").add_site(name="tip", pos=[TIP_X, 0, 0], size=[0.003, 0, 0],
                                    rgba=[1, 0, 0, 1], group=1)
        cols = [[0.08, 0.08, 0.09, 1]] * 4      # black dominoes (like real ones), vision must not rely on colour
        for i in range(self.n):
            b = spec.worldbody.add_body(name=f"domino{i}", pos=[0.2, 0.0, 0.1 + 0.03 * i])
            b.add_freejoint()
            b.add_geom(name=f"domino{i}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=(self.size / 2).tolist(),
                       mass=0.012, rgba=cols[i % 4], friction=[1.2, 0.01, 0.001], condim=4)
        tg = spec.worldbody.add_body(name="tower", pos=[0.2, 0.1, 0.0004], mocap=True)
        tg.add_geom(name="tower_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.026, 0.014, 0.0004],
                    rgba=[0.1, 0.8, 0.2, 0.6], contype=0, conaffinity=0)
        spec.worldbody.add_camera(name="front", pos=[0.45, -0.40, 0.30], xyaxes=[0.66, 0.75, 0, -0.30, 0.26, 0.92])
        spec.worldbody.add_camera(name="top", pos=[0.17, 0.0, 0.55], xyaxes=[0, -1, 0, 1, 0, 0])
        for a in spec.actuators:   # stock menagerie servos are soft (kp=50): emulate the stiffer real Dynamixel position control
            if a.name == "Gripper" and grip_kp is not None:      # kp=50 gives ~0.05 N when pinching 24 mm -> raise (force still capped by forcerange)
                a.gainprm[0] = grip_kp; a.biasprm[1] = -grip_kp
            elif a.name.startswith("Joint") and arm_kp is not None:
                a.gainprm[0] = arm_kp; a.biasprm[1] = -arm_kp; a.biasprm[2] = -2.0 * np.sqrt(arm_kp * 0.12)
        fl = spec.geom('floor'); fl.material = ''; fl.rgba = [0.86, 0.83, 0.72, 1]   # plain light table
        spec.visual.global_.offwidth = 1280
        spec.visual.global_.offheight = 960
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._ik = mujoco.MjData(self.model)
        m = self.model
        self.site_id = m.site("tip").id
        self.dom_ids = [m.body(f"domino{i}").id for i in range(self.n)]
        self.dom_qadr = [m.joint(m.body_jntadr[b]).qposadr[0] for b in self.dom_ids]
        self.tower_mocap = m.body_mocapid[m.body("tower").id]
        self.q_lo, self.q_hi = m.jnt_range[:ARM_DOF, 0].copy(), m.jnt_range[:ARM_DOF, 1].copy()
        self.n_substeps = n_substeps
        self.max_delta = 0.015
        self.rng = np.random.default_rng(seed)
        self._renderer = None

    # ---------------------------------------------------------------- kinematics
    def ik(self, pos, q_init, iters=80, lam=0.02):
        """Tip at `pos`, link5 x-axis pointing straight down. 4 joints <-> 3 pos + 1 pitch."""
        m, d = self.model, self._ik
        d.qpos[:] = self.data.qpos
        d.qpos[:ARM_DOF] = q_init
        x_des = np.array([0, 0, -1.0])
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            p = d.site_xpos[self.site_id]; R = d.site_xmat[self.site_id].reshape(3, 3)
            e_pos = pos - p
            e_rot = np.cross(R[:, 0], x_des)
            if np.linalg.norm(e_pos) < 3e-4 and np.linalg.norm(e_rot) < 2e-3:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.site_id)
            J = np.vstack([jp[:, :ARM_DOF], 0.3 * jr[:, :ARM_DOF]])
            err = np.concatenate([e_pos, 0.3 * e_rot])
            dq = np.linalg.solve(J.T @ J + lam ** 2 * np.eye(ARM_DOF), J.T @ err)
            d.qpos[:ARM_DOF] = np.clip(d.qpos[:ARM_DOF] + dq, self.q_lo, self.q_hi)
        mujoco.mj_kinematics(m, d)
        p = d.site_xpos[self.site_id]; R = d.site_xmat[self.site_id].reshape(3, 3)
        return d.qpos[:ARM_DOF].copy(), bool(np.linalg.norm(pos - p) < 2e-3 and R[2, 0] < -0.98)

    def reachable(self, pos):
        return self.ik(np.asarray(pos, float), self.data.qpos[:ARM_DOF])[1]

    @staticmethod
    def ideal_domino_yaw(xy):
        """Domino long axis must be tangential to the arm direction to be pinched by its small faces."""
        return wrap_pi(np.arctan2(xy[1], xy[0]) + np.pi / 2)

    @staticmethod
    def grasp_misalignment(xy, yaw):
        """Angle (rad, in [-pi/2, pi/2]) between the domino long axis and the finger-closing axis."""
        a = wrap_pi(yaw - Omx4DominoEnv.ideal_domino_yaw(xy))
        return (a + np.pi / 2) % np.pi - np.pi / 2

    # ---------------------------------------------------------------- episode
    def reset(self, a_xy=None, b_xy=None, yaw_mode="world", yaw_world=np.pi / 2, az_range=35.0, noise_deg=0.0, min_sep=0.07):
        """Domino 0 = base (A), domino 1 = the one to pick and stack on A. Both STANDING on their small face.
        yaw_mode 'world': every domino has the same yaw (width axis along world y when yaw_world=90deg).
        yaw_mode 'radial': width axis tangential to the arm direction (what the gripper can pinch)."""
        m, d = self.model, self.data
        rng = self.rng
        for attempt in range(8):
            mujoco.mj_resetData(m, d)
            pts = [a_xy, b_xy]
            for k in range(2):
                tries = 0
                while pts[k] is None:
                    r, az = rng.uniform(0.12, 0.19), np.deg2rad(rng.uniform(-az_range, az_range))
                    p = np.array([r * np.cos(az), r * np.sin(az)])
                    tries += 1
                    if k == 0 or np.linalg.norm(p - pts[0]) > min_sep * (0.9 ** (tries // 100)):   # relax if the region is too small
                        pts[k] = p
            self.xy0 = [np.asarray(p, float) for p in pts]
            d.mocap_pos[self.tower_mocap] = [0, 0, -1.0]          # unused marker, hide it
            for i in range(self.n):                                # park dominoes far away while the arm settles
                qa = self.dom_qadr[i]; d.qpos[qa:qa + 3] = [3 + i, 3, size_z(self)]
            self.ee_target = HOME_EE.copy()
            self.grip_cmd = GRIP_OPEN
            q, _ = self.ik(self.ee_target, np.zeros(ARM_DOF))
            d.qpos[:ARM_DOF] = q; d.ctrl[:ARM_DOF] = q
            d.qpos[ARM_DOF] = d.qpos[ARM_DOF + 1] = GRIP_OPEN
            d.ctrl[ARM_DOF] = GRIP_OPEN
            mujoco.mj_forward(m, d)
            for _ in range(100):
                mujoco.mj_step(m, d)
            for i in range(self.n):                                # now stand the dominoes up
                az = np.arctan2(pts[i][1], pts[i][0])
                yaw = (az + np.pi / 2) if yaw_mode == "radial" else yaw_world
                yaw += np.deg2rad(rng.uniform(-noise_deg, noise_deg))
                qa = self.dom_qadr[i]; da = m.jnt_dofadr[m.body_jntadr[self.dom_ids[i]]]
                d.qpos[qa:qa + 3] = [pts[i][0], pts[i][1], self.size[2] / 2]
                d.qpos[qa + 3:qa + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
                d.qvel[da:da + 6] = 0
            mujoco.mj_forward(m, d)
            for _ in range(80):
                mujoco.mj_step(m, d)
            if all(self.tilt_deg(i) < 1.0 for i in range(self.n)):
                break                                              # nothing was knocked over by the arm
            a_xy = b_xy = None
        self.t = 0
        return self.state()

    def step(self, delta_xyz, grip):
        """delta_xyz in [-1,1]^3 (x max_delta metres), grip: finger position command in metres."""
        m, d = self.model, self.data
        self.ee_target = np.clip(self.ee_target + np.clip(delta_xyz, -1, 1) * self.max_delta, WS_LOW, WS_HIGH)
        self.grip_cmd = float(np.clip(grip, GRIP_CLOSE, GRIP_OPEN))
        q, ok = self.ik(self.ee_target, d.ctrl[:ARM_DOF])
        d.ctrl[:ARM_DOF] = q
        d.ctrl[ARM_DOF] = self.grip_cmd
        for _ in range(self.n_substeps):
            mujoco.mj_step(m, d)
        self.t += 1
        return self.state()

    # ---------------------------------------------------------------- helpers
    @property
    def ee_pos(self):
        return self.data.site_xpos[self.site_id].copy()

    def domino_pose(self, i):
        qa = self.dom_qadr[i]
        pos = self.data.qpos[qa:qa + 3].copy()
        w, z = self.data.qpos[qa + 3], self.data.qpos[qa + 6]
        return pos, 2 * np.arctan2(z, w)

    def state(self):
        return dict(ee=self.ee_pos, grip=float(self.data.qpos[ARM_DOF]),
                    dominoes=[self.domino_pose(i) for i in range(self.n)])

    def tilt_deg(self, i):
        qa = self.dom_qadr[i]
        w, x, y, z = self.data.qpos[qa + 3:qa + 7]
        return float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))

    def stack_report(self, base=0, top=1):
        """B (domino 1) should sit on A (domino 0): same xy, centre z = A + height, both upright and same yaw."""
        a, ya = self.domino_pose(base); b, yb = self.domino_pose(top)
        exy = float(np.linalg.norm(b[:2] - a[:2]))
        ez = float(b[2] - (a[2] + self.size[2]))
        dyaw = abs((yb - ya + np.pi / 2) % np.pi - np.pi / 2)
        tilt = max(self.tilt_deg(0), self.tilt_deg(1))
        ok = exy < 0.004 and abs(ez) < 0.003 and np.degrees(dyaw) < 10 and tilt < 8
        return ok, dict(xy_mm=exy * 1000, z_mm=ez * 1000, yaw_deg=float(np.degrees(dyaw)), tilt_deg=tilt)

    def render(self, camera="front", width=480, height=360):
        if self._renderer is None or self._renderer.width != width or self._renderer.height != height:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

#!/usr/bin/env python3
"""Run the LEARNED policy (bc_model.npz) on the real OM-X, or on a simulated stand-in robot to check this very code.
** Real-robot part (--run) has NOT been tested on hardware by the author. **
  python3 ros_policy.py --sim 20                                   # same control loop, simulated robot (no ROS)
  python3 ros_policy.py --check                                    # inside the container: print /joint_states names/values
  python3 ros_policy.py --b 0.17 -0.05 --a 0.14 0.07 --dry-run    # compute first ticks, send nothing
  python3 ros_policy.py --b 0.17 -0.05 --a 0.14 0.07 --run --slow 4
B = domino to pick (the one farther from the robot), A = domino to stack onto (x y in metres, robot base frame)."""
import sys, time, argparse
import numpy as np, mujoco
from omx4_stand_env import Omx4DominoEnv, GRIP_OPEN, GRIP_CLOSE, WS_LOW, WS_HIGH
import omx4_stand_expert as ex
ARM_DOF = 4; RAMP = 0.0013; DT_SIM = 0.05
PARK_XYZ = np.array([0.06, 0.0, 0.085])      # the pose every training episode started from (tool vertical, gripper open)
FOLDED_Q = np.array([0.0, -1.0, 1.0, 0.0])    # OM-X start pose as seen in /joint_states
SCENE = "robotis_open_manipulator_x/scene.xml"

class NumpyPolicy:
    def __init__(s, path):
        z = np.load(path); s.n = int(z["n"]); s.W = [z[f"W{i}"] for i in range(s.n)]; s.b = [z[f"b{i}"] for i in range(s.n)]
        s.mu, s.sd, s.ymu, s.ysd = z["mu"], z["sd"], z["ymu"], z["ysd"]
    def __call__(s, o):
        h = (o - s.mu) / s.sd
        for i in range(s.n):
            h = h @ s.W[i] + s.b[i]
            if i < s.n - 1: h = np.maximum(h, 0)
        y = h * s.ysd + s.ymu
        return np.clip(y[:3], -1, 1), (GRIP_CLOSE if y[3] > 0.5 else GRIP_OPEN)

class Ctx:                      # same bookkeeping as in training, but thresholds relative to the open gripper value
    def __init__(s, A, B): s.A = np.array(A, float); s.B = np.array(B, float); s.stage = 0; s.held = 0.0; s.off = np.zeros(2); s.qp = 1.0
    def update(s, q, gcmd, ee):
        if s.stage == 0 and gcmd < 0.0 and q < GRIP_OPEN - 0.006 and abs(q - s.qp) < 4e-4:
            s.stage = 1; s.held = float(np.clip(ee[2], 0, 0.03)); s.off = ee[:2] - s.B
        elif s.stage == 1 and q > GRIP_OPEN - 0.005: s.stage = 2
        s.qp = q

def build_obs(ee, ee_target, q, gcmd, c):
    return np.concatenate([ee * 20, (ee_target - ee) * 100, [q * 50, gcmd * 50], (c.B - ee[:2]) * 20, (c.A - ee[:2]) * 20,
                           np.eye(3)[c.stage], [c.held * 50], c.off * 300]).astype(np.float32)

class Core:
    """measured joints -> policy -> joint targets. Uses the MuJoCo model only for forward/inverse kinematics."""
    def __init__(s, policy, A, B, dt_tick=DT_SIM, max_joint_speed=0.8):
        s.env = Omx4DominoEnv(SCENE, seed=0); s.env.reset(yaw_mode="radial"); s.pol = policy; s.c = Ctx(A, B)
        s.first = True; s.gcmd = GRIP_OPEN; s.lim = max_joint_speed * dt_tick; s.ticks = 0
    def fk(s, q4, gq):
        d = s.env.data; d.qpos[:ARM_DOF] = q4; d.qpos[ARM_DOF] = d.qpos[ARM_DOF + 1] = gq
        mujoco.mj_kinematics(s.env.model, d); return s.env.ee_pos
    def park_q(s, q4, gq):
        s.fk(q4, gq); return s.env.ik(PARK_XYZ, np.asarray(q4, float))
    def tick(s, q4, gq):
        q4 = np.asarray(q4, float); ee = s.fk(q4, gq)
        if s.first: s.env.ee_target = ee.copy(); s.ctrl_q = q4.copy(); s.first = False
        else: s.c.update(gq, s.gcmd, ee)
        done = s.c.stage == 2 and ee[2] >= ex.TRAVEL_Z - 0.004
        o = build_obs(ee, s.env.ee_target, gq, s.gcmd, s.c); a, g = s.pol(o)
        s.gcmd = GRIP_CLOSE if g < 0 else min(GRIP_OPEN, s.gcmd + RAMP)
        s.env.ee_target = np.clip(s.env.ee_target + np.clip(a, -1, 1) * s.env.max_delta, WS_LOW, WS_HIGH)
        s.ctrl_q, ok = s.env.ik(s.env.ee_target, s.ctrl_q)
        q_cmd = q4 + np.clip(s.ctrl_q - q4, -s.lim, s.lim)          # joint speed limit
        s.ticks += 1
        return q_cmd, s.gcmd, done, dict(ee=ee, a=a, stage=s.c.stage, ik_ok=ok)

def run_sim(n, npz, start="park"):
    env = Omx4DominoEnv(SCENE, seed=123); rng = np.random.default_rng(1); pol = NumpyPolicy(npz); good = loose = 0
    for ep in range(n):
        env.reset(yaw_mode="radial", az_range=35.0); d = env.data
        if start == "park": ex.goto(env, np.array([0.06, 0, 0.085]), GRIP_OPEN, tol=0.004, max_steps=150)
        else:                                       # folded start pose, gripper fully open, then the same 'go to park pose' step as on the robot
            d.qpos[:ARM_DOF] = FOLDED_Q; d.ctrl[:ARM_DOF] = FOLDED_Q; d.qpos[ARM_DOF] = d.qpos[ARM_DOF + 1] = 0.0189; d.ctrl[ARM_DOF] = GRIP_OPEN
            mujoco.mj_forward(env.model, d)
            for _ in range(60 * env.n_substeps): mujoco.mj_step(env.model, d)
            qp, okp = Core(NumpyPolicy(npz), [0, 0], [0, 0]).park_q(d.qpos[:ARM_DOF].copy(), float(d.qpos[ARM_DOF])); d.ctrl[:ARM_DOF] = qp
            for _ in range(100 * env.n_substeps): mujoco.mj_step(env.model, d)
        gt = [env.domino_pose(i)[0][:2] for i in range(2)]; pts = [g + rng.normal(0, 0.001, 2) for g in gt]   # 'camera' noise 1 mm
        far = int(np.argmax([np.hypot(*p) for p in gt])); core = Core(pol, pts[1 - far], pts[far], DT_SIM, 5.0)
        for t in range(300):
            q_cmd, gcmd, done, _ = core.tick(d.qpos[:ARM_DOF].copy(), float(d.qpos[ARM_DOF]))
            d.ctrl[:ARM_DOF] = q_cmd; d.ctrl[ARM_DOF] = gcmd
            for _ in range(env.n_substeps): mujoco.mj_step(env.model, d)
            if done: break
        for _ in range(40):
            for _ in range(env.n_substeps): mujoco.mj_step(env.model, d)
        ok, rep = env.stack_report(base=1 - far, top=far); ok = ok and core.c.stage == 2
        good += ok; loose += (core.c.stage == 2 and rep["tilt_deg"] < 10 and abs(rep["z_mm"]) < 3 and rep["xy_mm"] < 8)
        print(f"ep{ep} {'OK' if ok else 'fail'} ticks {core.ticks} stage {core.c.stage} {({k: round(v, 1) for k, v in rep.items()})}", flush=True)
    print(f"SIM start={start} (this ROS control code, fake robot): strict {good}/{n} | standing-on-A {loose}/{n}")

def run_ros(a, core):
    import rclpy, threading
    from rclpy.node import Node
    from rclpy.action import ActionClient
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from builtin_interfaces.msg import Duration
    from control_msgs.action import GripperCommand
    rclpy.init(); node = Node("bc_policy_runner"); js = {}
    node.create_subscription(JointState, "/joint_states", lambda m: js.update(dict(zip(m.name, m.position)), t=time.time()), 10)
    pub = node.create_publisher(JointTrajectory, "/arm_controller/joint_trajectory", 10)
    grip = ActionClient(node, GripperCommand, a.gripper_action)
    names = ["joint1", "joint2", "joint3", "joint4"]
    t0 = time.time()
    while "t" not in js and time.time() - t0 < 5: rclpy.spin_once(node, timeout_sec=0.1)
    if "t" not in js: sys.exit("no /joint_states (is the driver running? is rmw_zenohd running?)")
    print("joint_states:", {k: round(v, 4) for k, v in js.items() if k != "t"})
    if a.check: return
    missing = [n for n in names + [a.grip_joint] if n not in js]
    if missing: sys.exit(f"missing joints {missing}; use --grip-joint / see names above")
    state = lambda: (np.array([js[n] for n in names]), float(js[a.grip_joint]))
    def send_arm(q, secs):
        m = JointTrajectory(); m.joint_names = names; p = JointTrajectoryPoint(); p.positions = [float(x) for x in q]
        p.time_from_start = Duration(sec=int(secs), nanosec=int((secs % 1) * 1e9)); m.points = [p]; pub.publish(m)
    def send_grip(pos):
        if not grip.server_is_ready(): return
        g = GripperCommand.Goal(); g.command.position = float(np.clip(pos, GRIP_CLOSE, 0.019)); g.command.max_effort = a.effort; grip.send_goal_async(g)
    q0, gq0 = state(); ee0 = core.fk(q0, gq0)
    print(f"start: tool xyz {ee0.round(3)} m, gripper q {gq0:.4f}; B {core.c.B}, A {core.c.A}")
    q_park, ok_park = core.park_q(q0, gq0)
    print(f"park pose (tool vertical at {PARK_XYZ}): q {q_park.round(3)}, ik_ok {ok_park}; largest joint move {np.abs(q_park - q0).max():.2f} rad")
    zmin, near = 9.0, 9.0                                   # linear joint path to the park pose: lowest tool tip, and closest approach to a domino while the tip is below 7 cm
    for s_ in np.linspace(0, 1, 60):
        p_ = core.fk(q0 + s_ * (q_park - q0), gq0); zmin = min(zmin, p_[2])
        if p_[2] < 0.07: near = min(near, min(float(np.hypot(p_[0] - d_[0], p_[1] - d_[1])) for d_ in (core.c.A, core.c.B)))
    print(f"path to park pose: tool tip z min {zmin:.3f} m; closest xy distance to a domino while the tip is below 7 cm: {near*1000:.0f} mm" if near < 9 else f"path to park pose: tool tip z min {zmin:.3f} m (stays above 7 cm)")
    if near < 0.05: sys.exit("the tool tip would sweep through a domino on the way to the park pose; choose a higher/farther observation pose")
    if a.dry_run:
        c2 = Core(core.pol, core.c.A, core.c.B, core.dt, a.max_joint_speed)
        for k in range(3):
            q_cmd, g, done, info = c2.tick(q0, gq0); print(f"tick {k}: action {info['a'].round(2)} stage {info['stage']} q_cmd {q_cmd.round(3)} (measured {q0.round(3)}) gcmd {g:.4f} ik_ok {info['ik_ok']}")
        return
    if not grip.wait_for_server(timeout_sec=5): sys.exit(f"gripper action {a.gripper_action} not found (ros2 action list)")
    input("Workspace clear, hand on the power switch? Enter = open gripper and start (Ctrl+C = stop) ... ")
    send_grip(GRIP_OPEN); t0 = time.time()
    while time.time() - t0 < 5 and abs(state()[1] - GRIP_OPEN) > 0.002: rclpy.spin_once(node, timeout_sec=0.1)
    print("gripper q after open:", round(state()[1], 4), "(expected ~0.013)")
    if not ok_park: sys.exit("IK cannot reach the park pose from here; move the arm with teleop first")
    secs = max(5.0, float(np.abs(q_park - state()[0]).max()) / 0.25)           # slow joint-space move to the training start pose
    print(f"moving to the park pose in {secs:.0f} s ..."); send_arm(q_park, secs); t0 = time.time()
    while time.time() - t0 < secs + 1.5: rclpy.spin_once(node, timeout_sec=0.05)
    print("tool xyz now:", core.fk(*state()).round(3), "(expected ~[0.06 0 0.085])")
    last = None
    try:
        for k in range(a.max_ticks):
            tk = time.time(); 
            while time.time() - tk < core.dt: rclpy.spin_once(node, timeout_sec=0.01)
            if time.time() - js["t"] > 0.5: print("joint_states stale -> stop"); break
            q, gq = state(); q_cmd, g, done, info = core.tick(q, gq)
            send_arm(q_cmd, core.dt * 1.2)
            if last is None or abs(g - last) > 5e-4: send_grip(g); last = g
            if k % 5 == 0: print(f"t{k:3d} stage {info['stage']} tool {info['ee'].round(3)} gripper q {gq:.4f} cmd {g:.4f} ik_ok {info['ik_ok']}", flush=True)
            if done: print("done: released and retreated"); break
    except KeyboardInterrupt: print("stopped")
    q, gq = state(); send_arm(q, 0.5)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=int, default=0); ap.add_argument("--start", default="park", choices=["park", "folded"]); ap.add_argument("--npz", default="bc_model.npz")
    ap.add_argument("--b", type=float, nargs=2); ap.add_argument("--a", type=float, nargs=2)
    ap.add_argument("--check", action="store_true"); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--run", action="store_true")
    ap.add_argument("--slow", type=float, default=4.0, help="control tick = 0.05 s x slow"); ap.add_argument("--max-joint-speed", type=float, default=0.8)
    ap.add_argument("--max-ticks", type=int, default=400); ap.add_argument("--effort", type=float, default=5.0)
    ap.add_argument("--grip-joint", default="gripper_left_joint"); ap.add_argument("--gripper-action", default="/gripper_controller/gripper_cmd")
    a = ap.parse_args()
    if a.sim: run_sim(a.sim, a.npz, a.start); sys.exit()
    if a.check: run_ros(a, None); sys.exit()
    if not (a.b and a.a): sys.exit("need --b x y and --a x y (B = farther domino, picked; A = nearer domino, stacked onto)")
    if np.hypot(*a.b) < np.hypot(*a.a): print("WARNING: B is closer to the robot than A; the policy was trained with B farther than A")
    core = Core(NumpyPolicy(a.npz), a.a, a.b, DT_SIM * a.slow, a.max_joint_speed); core.dt = DT_SIM * a.slow
    if not (a.run or a.dry_run): sys.exit("add --dry-run (print only) or --run (move the robot)")
    run_ros(a, core)

#!/usr/bin/env python3
"""Observation pose for the wrist camera.   Run INSIDE the container (needs only rclpy).
  python3 arm_pose.py show           # print current joint angles
  python3 arm_pose.py save           # store the current joint angles as the observation pose (/root/obs_q.json)
  python3 arm_pose.py goto [--yes]   # open the gripper, then move slowly (<=0.25 rad/s, >=5 s) to the stored pose
** Not tested on the real robot by the author. **"""
import sys, json, time, argparse
import numpy as np
FILE = "/root/obs_q.json"; NAMES = ["joint1", "joint2", "joint3", "joint4"]; GRIP_OPEN = 0.013

ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["show", "save", "goto"]); ap.add_argument("--yes", action="store_true")
ap.add_argument("--grip-joint", default="gripper_left_joint"); ap.add_argument("--gripper-action", default="/gripper_controller/gripper_cmd"); ap.add_argument("--max-speed", type=float, default=0.25)
a = ap.parse_args()
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from control_msgs.action import GripperCommand
rclpy.init(); node = Node("arm_pose"); js = {}
node.create_subscription(JointState, "/joint_states", lambda m: js.update(dict(zip(m.name, m.position)), t=time.time()), 10)
pub = node.create_publisher(JointTrajectory, "/arm_controller/joint_trajectory", 10); grip = ActionClient(node, GripperCommand, a.gripper_action)
def spin(s):
    t0 = time.time()
    while time.time() - t0 < s: rclpy.spin_once(node, timeout_sec=0.05)
t0 = time.time()
while "t" not in js and time.time() - t0 < 6: rclpy.spin_once(node, timeout_sec=0.1)
if "t" not in js: sys.exit("no /joint_states (is the driver running? is rmw_zenohd running?)")
spin(0.5)
state = lambda: (np.array([js[n] for n in NAMES]), float(js[a.grip_joint]))
q, gq = state(); print("now: joints", q.round(3), "gripper", round(gq, 4))
if a.mode == "show": sys.exit()
if a.mode == "save":
    json.dump({"q": [round(float(x), 4) for x in q], "gripper": round(gq, 4)}, open(FILE, "w")); print("saved", FILE); sys.exit()
try: tgt = np.array(json.load(open(FILE))["q"])
except Exception: sys.exit(f"{FILE} missing: jog the arm to the observation pose with teleop, then run: python3 arm_pose.py save")
secs = max(5.0, float(np.abs(tgt - q).max()) / a.max_speed)
print("target:", tgt.round(3), f"largest joint move {np.abs(tgt - q).max():.2f} rad -> {secs:.0f} s")
if not a.yes: input("Workspace clear, hand on the power switch? Enter = open gripper and move (Ctrl+C = abort) ... ")
if grip.wait_for_server(timeout_sec=5):
    g = GripperCommand.Goal(); g.command.position = GRIP_OPEN; g.command.max_effort = 5.0; grip.send_goal_async(g)
    t0 = time.time()
    while time.time() - t0 < 5 and abs(state()[1] - GRIP_OPEN) > 0.002: rclpy.spin_once(node, timeout_sec=0.1)
else: print("WARNING: gripper action not found; gripper not opened")
t0 = time.time()
while pub.get_subscription_count() == 0 and time.time() - t0 < 5: rclpy.spin_once(node, timeout_sec=0.1)
spin(0.5)
m = JointTrajectory(); m.joint_names = NAMES; p = JointTrajectoryPoint(); p.positions = [float(x) for x in tgt]
p.time_from_start = Duration(sec=int(secs), nanosec=int((secs % 1) * 1e9)); m.points = [p]; pub.publish(m)
spin(secs + 1.5); q, gq = state()
print("reached: joints", q.round(3), "gripper", round(gq, 4), "| max error", f"{np.abs(q - tgt).max():.3f} rad")

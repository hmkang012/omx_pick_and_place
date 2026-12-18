"""Plan one 'stack B on A' in the MuJoCo sim from two domino positions (robot-base frame, metres) and save the
joint targets + gripper commands to trajectory.json, so ros_replay.py can play them on the real OM-X.
usage: python export_trajectory.py --b 0.17 -0.05 --a 0.14 0.07 [--out trajectory.json]"""
import argparse, json, numpy as np
from omx4_stand_env import Omx4DominoEnv
import omx4_stand_expert as ex

ap = argparse.ArgumentParser()
ap.add_argument("--b", type=float, nargs=2, required=True, help="x y of the domino to pick (m)")
ap.add_argument("--a", type=float, nargs=2, required=True, help="x y of the domino to stack onto (m)")
ap.add_argument("--out", default="trajectory.json")
args = ap.parse_args()

env = Omx4DominoEnv("robotis_open_manipulator_x/scene.xml", seed=0)
env.reset(a_xy=args.a, b_xy=args.b, yaw_mode="radial")
log = []
orig = env.step
def logged(delta, grip):
    r = orig(delta, grip)
    log.append((env.data.ctrl[:4].tolist(), float(grip)))
    return r
env.step = logged
ok = ex.stack_b_on_a(env)
for _ in range(40): orig(np.zeros(3), env.grip_cmd)
good, rep = env.stack_report()
json.dump(dict(dt_sim=env.n_substeps * env.model.opt.timestep, joint_names=["joint1", "joint2", "joint3", "joint4"],
               q=[l[0] for l in log], grip_m=[l[1] for l in log], sim_result=dict(stacked=bool(good), **rep)),
          open(args.out, "w"))
print(f"planned {len(log)} steps ({len(log)*env.n_substeps*env.model.opt.timestep:.1f} s at sim speed); sim stack ok={good} {rep}")

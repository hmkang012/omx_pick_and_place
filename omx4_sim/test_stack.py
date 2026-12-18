import sys, numpy as np, time
from omx4_stand_env import Omx4DominoEnv
import omx4_stand_expert as ex
mode=sys.argv[1]; azr=float(sys.argv[2]); N=int(sys.argv[3]); kp=float(sys.argv[4]) if len(sys.argv)>4 else 500.0; akp=float(sys.argv[5]) if len(sys.argv)>5 else 200.0
env=Omx4DominoEnv("robotis_open_manipulator_x/scene.xml", seed=7, grip_kp=kp, arm_kp=akp)
strict=loose=0; rows=[]; t0=time.time()
for ep in range(N):
    env.reset(yaw_mode=mode, az_range=azr, min_sep=float(sys.argv[6]) if len(sys.argv)>6 else 0.07)
    ex.stack_b_on_a(env)
    for _ in range(40): env.step(np.zeros(3), env.grip_cmd)
    good,rep=env.stack_report(); strict+=good
    lo = rep['tilt_deg']<10 and abs(rep['z_mm'])<3 and rep['xy_mm']<8      # B stands on A, overlapping it
    loose+=lo; rows.append((ep,good,lo,rep))
print(f"yaw={mode} az±{azr:.0f} grip_kp={kp:.0f} arm_kp={akp:.0f}: strict {strict}/{N} | standing-on-A {loose}/{N} ({time.time()-t0:.0f}s)")
for ep,g,l,r in rows:
    if not l: print("  fail ep",ep,{k:round(v,1) for k,v in r.items()})
print("  median xy err %.1f mm, median yaw diff %.1f deg"%(np.median([r['xy_mm'] for *_,r in rows]), np.median([r['yaw_deg'] for *_,r in rows])))

import sys, numpy as np, time
from omx4_stand_env import Omx4DominoEnv
import omx4_stand_expert as ex
azr=float(sys.argv[1]); N=int(sys.argv[2]); yaw_world=np.deg2rad(float(sys.argv[3])) if len(sys.argv)>3 else np.pi/2
env=Omx4DominoEnv("robotis_open_manipulator_x/scene.xml", seed=7)
strict=loose=0; yd=[]; t0=time.time()
for ep in range(N):
    env.reset(yaw_mode="world", yaw_world=yaw_world, az_range=azr, min_sep=0.055)
    ex.stack_b_on_a(env)
    for _ in range(40): env.step(np.zeros(3), env.grip_cmd)
    good,rep=env.stack_report(); strict+=good
    lo = rep['tilt_deg']<10 and abs(rep['z_mm'])<3 and rep['xy_mm']<8
    loose+=lo; yd.append(rep['yaw_deg'])
    print(f"  ep{ep} {'OK ' if good else ('on-A' if lo else 'FAIL')} xy {rep['xy_mm']:.1f} yaw diff {rep['yaw_deg']:.0f} tilt {rep['tilt_deg']:.0f}  t={time.time()-t0:.0f}s", flush=True)
print(f"world yaw {np.degrees(yaw_world):.0f}° az±{azr:.0f}: strict(yaw<10°) {strict}/{N} | standing-on-A (any yaw) {loose}/{N}")

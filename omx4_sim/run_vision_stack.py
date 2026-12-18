"""End-to-end in simulation: park arm -> camera photo -> detect 2 dominoes -> pick the one farther from the robot
and stack it on the other (small face on small face). Positions come ONLY from the image (plus optional noise)."""
import sys, numpy as np
from omx4_stand_env import Omx4DominoEnv
import domino_vision as dv
import omx4_stand_expert as ex
from test_vision import photo, calibrate, park

def run(mode="radial", azr=35.0, N=20, noise_mm=0.0, seed=5, zplane=0.024):
    env = Omx4DominoEnv("robotis_open_manipulator_x/scene.xml", seed=seed)
    rng = np.random.default_rng(seed + 1)
    ok = loose = det_ok = 0; xyerr = []
    for ep in range(N):
        env.reset(yaw_mode=mode, az_range=azr)
        park(env)
        ref = photo(env, hide=True); img = photo(env)
        H = calibrate(env, zplane)
        det = dv.detect(img, ref, H)
        if len(det) != 2:
            continue
        det_ok += 1
        pts = [d["xy"] + rng.normal(0, noise_mm / 1000, 2) for d in det]
        gt = [env.domino_pose(i)[0][:2] for i in range(2)]
        idx = [int(np.argmin([np.linalg.norm(p - g) for g in gt])) for p in pts]      # only for scoring
        xyerr += [np.linalg.norm(p - gt[i]) * 1000 for p, i in zip(pts, idx)]
        far = int(np.argmax([np.hypot(*p) for p in pts]))                             # rule: move the farther one ...
        B, A = pts[far], pts[1 - far]                                                  # ... onto the nearer one
        ex.stack_b_on_a(env, b_xy_est=B, a_xy_est=A)
        for _ in range(40): env.step(np.zeros(3), env.grip_cmd)
        good, rep = env.stack_report(base=idx[1 - far], top=idx[far])
        ok += good
        if not good: print('  fail ep',ep,{k:round(v,1) for k,v in rep.items()},'A',[round(x,3) for x in A],'B',[round(x,3) for x in B],'gt',[[round(x,3) for x in g] for g in gt])
        loose += (rep["tilt_deg"] < 10 and abs(rep["z_mm"]) < 3 and rep["xy_mm"] < 8)
    print(f"vision-in-loop yaw={mode} az±{azr:.0f} extra noise σ={noise_mm}mm: detected {det_ok}/{N} | strict {ok}/{N} | standing-on-A {loose}/{N} | "
          f"vision xy err mean {np.mean(xyerr):.1f} mm")

if __name__ == "__main__":
    run(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]))

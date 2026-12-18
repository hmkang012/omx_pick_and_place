"""Offline check of camera_run.py calibrate/find_two using the simulated overhead camera as a stand-in for the wrist camera at its fixed observation pose
(brightness of every photo is randomly scaled to mimic auto-exposure)."""
import numpy as np, mujoco
from omx4_stand_env import Omx4DominoEnv
import camera_run as cr
from test_vision import photo
env = Omx4DominoEnv("robotis_open_manipulator_x/scene.xml", seed=3); rng = np.random.default_rng(1)
env.reset(yaw_mode="radial"); ref = photo(env, hide=True)
pts = [(0.12, -0.08), (0.12, 0.08), (0.20, -0.08), (0.20, 0.08), (0.16, 0.0), (0.15, 0.04)]; seq = iter(pts); cur = {"img": None}
def dim(im): return np.clip(im.astype(np.float32) * rng.uniform(0.85, 1.12), 0, 255).astype(np.uint8)
def ask(msg):
    if "type 'x y'" in msg:
        m = next(seq, None)
        if m is None: return ""
        env.reset(a_xy=m, b_xy=(0.0, 0.31), yaw_mode="radial"); cur["img"] = dim(photo(env)); return f"{m[0]*100:.1f} {m[1]*100:.1f}"
    return ""
n = {"k": 0}
def grab():
    n["k"] += 1; return dim(ref) if n["k"] == 1 else cur["img"]
H, ref_c, px, xy = cr.calibrate(grab, ask)
errs = []
for k in range(12):
    env.reset(yaw_mode="radial", az_range=35.0, min_sep=0.07); img = dim(photo(env))
    gt = [env.domino_pose(i)[0][:2] for i in range(2)]
    try: B, A = cr.find_two(img, ref_c, H)
    except SystemExit as e:
        print("scene", k, "FAILED:", e, "gt", np.round(gt, 3).tolist(), "gain", round(float(np.median(img))/float(np.median(ref_c)), 2)); continue
    for r in (B, A): errs.append(min(np.linalg.norm(r["xy"] - g) for g in gt) * 1000)
print(f"find_two over 12 random scenes: error mean {np.mean(errs):.1f} mm, max {np.max(errs):.1f} mm")

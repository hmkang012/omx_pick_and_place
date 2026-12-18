import numpy as np, cv2, mujoco, sys
from omx4_stand_env import Omx4DominoEnv
import domino_vision as dv
import omx4_stand_expert as ex
W, Hh = 960, 720

def project(env, cam, pts_world):
    m, d = env.model, env.data
    cid = m.camera(cam).id
    pos, R = d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3)
    f = (Hh / 2) / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)
    pc = (np.asarray(pts_world) - pos) @ R             # camera frame: x right, y up, looks along -z
    return np.stack([W / 2 + f * pc[:, 0] / -pc[:, 2], Hh / 2 - f * pc[:, 1] / -pc[:, 2]], 1)

def park(env, ee=(0.06, 0.0, 0.085)):
    ex.goto(env, np.array(ee), env.grip_cmd, tol=0.004, max_steps=150)

def photo(env, hide=False):
    saved = []
    if hide:
        for i in range(env.n):
            qa = env.dom_qadr[i]; saved.append(env.data.qpos[qa:qa + 7].copy())
            env.data.qpos[qa:qa + 3] = [3 + i, 3, 0.03]
        mujoco.mj_forward(env.model, env.data)
    img = env.render("top", W, Hh)
    if hide:
        for i in range(env.n):
            qa = env.dom_qadr[i]; env.data.qpos[qa:qa + 7] = saved[i]
        mujoco.mj_forward(env.model, env.data)
    return img

def calibrate(env, zplane):
    """Emulate 'touch 6 known points on the table plane with the tip / ArUco markers': world xy -> pixel."""
    gx, gy = np.meshgrid([0.12, 0.20, 0.28], [-0.12, 0.0, 0.12])
    wxy = np.stack([gx.ravel(), gy.ravel()], 1)
    uv = project(env, "top", np.c_[wxy, np.full(len(wxy), zplane)])
    return dv.fit_homography(uv, wxy)

if __name__ == "__main__":
    N = int(sys.argv[1]); zplane = float(sys.argv[2])
    env = Omx4DominoEnv("robotis_open_manipulator_x/scene.xml", seed=11)
    errs = []; miss = 0
    for ep in range(N):
        env.reset(yaw_mode="world")
        park(env)
        ref = photo(env, hide=True); img = photo(env)
        if ep == 0:
            cv2.imwrite("/tmp/vis_img.png", img[:, :, ::-1]); cv2.imwrite("/tmp/vis_ref.png", ref[:, :, ::-1])
        H = calibrate(env, zplane)
        det = dv.detect(img, ref, H)
        gt = [env.domino_pose(i)[0][:2] for i in range(env.n)]
        if len(det) != 2: miss += 1; print("ep", ep, "detections:", len(det)); continue
        for g in gt:
            e = min(np.linalg.norm(r["xy"] - g) for r in det); errs.append(e * 1000)
    errs = np.array(errs)
    print(f"zplane={zplane}: detected-all {N-miss}/{N}; xy error mm: mean {errs.mean():.1f} median {np.median(errs):.1f} max {errs.max():.1f}")

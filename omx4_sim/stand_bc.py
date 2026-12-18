"""Imitation learning (behaviour cloning + DAgger) for 'stack standing domino B on A' with the OM-X sim.
Policy input = what the real robot also has: measured tool xyz, commanded-minus-measured tool, gripper opening/command,
domino xy from ONE camera photo, a 3-state stage flag (before grasp / carrying / released) and 3 numbers recorded at grasp time.
python stand_bc.py expert 12      # stateless scripted expert with camera positions (upper bound)
python stand_bc.py train          # expert demos -> BC -> DAgger rounds -> eval, saves bc_model.pkl"""
import sys, pickle, time, numpy as np
from multiprocessing import Pool
from sklearn.neural_network import MLPRegressor
from omx4_stand_env import Omx4DominoEnv, GRIP_OPEN, GRIP_CLOSE
import omx4_stand_expert as ex
import domino_vision as dv
from test_vision import photo, calibrate, park

SCENE = "robotis_open_manipulator_x/scene.xml"; RAMP = 0.0013; GR = GRIP_OPEN - GRIP_CLOSE

class Ctx:                                   # bookkeeping the real controller can also do from joint states
    def __init__(s, A, B): s.A = np.array(A); s.B = np.array(B); s.stage = 0; s.held = 0.0; s.off = np.zeros(2); s.qp = 1.0
    def update(s, env, gcmd):
        q = env.state()["grip"]; ee = env.ee_pos
        if s.stage == 0 and gcmd < 0.0 and q < 0.0 and abs(q - s.qp) < 3e-4:
            s.stage = 1; s.held = float(np.clip(ee[2], 0, 0.03)); s.off = ee[:2] - s.B
        elif s.stage == 1 and q > 0.008: s.stage = 2
        s.qp = q

def build_obs(env, c, gcmd):
    ee = env.ee_pos; q = env.state()["grip"]
    return np.concatenate([ee * 20, (env.ee_target - ee) * 100, [q * 50, gcmd * 50], (c.B - ee[:2]) * 20, (c.A - ee[:2]) * 20,
                           np.eye(3)[c.stage], [c.held * 50], c.off * 300]).astype(np.float32)

def expert_act(env, c, gcmd):
    ee = env.ee_pos; H = env.size[2]; z0 = np.zeros(3)
    def go(t, sp):
        t = np.asarray(t, float); a = ((t - env.ee_target) + 0.25 * (t - ee)) / env.max_delta; n = np.abs(a).max()
        return a * (sp / n) if n > sp else a
    fun = lambda d, zlo: zlo + np.clip((d - 0.002) * 10, 0, ex.TRAVEL_Z - zlo)      # funnel: lower the tool smoothly as xy gets aligned
    if c.stage == 0:
        d = np.linalg.norm(c.B - ee[:2])
        if d < 0.003 and ee[2] < ex.GRASP_TIP_Z + 0.003: return z0, GRIP_CLOSE
        return go((*c.B, fun(d, ex.GRASP_TIP_Z)), 0.35 + 0.65 * np.clip(d / 0.03, 0, 1)), GRIP_OPEN
    if c.stage == 1:
        t = c.A + c.off; d = np.linalg.norm(t - ee[:2]); pz = H + ex.PLACE_GAP + c.held
        if d > 0.02 and ee[2] < ex.TRAVEL_Z - 0.008: return go((*ee[:2], ex.TRAVEL_Z), ex.CARRY_SPEED), GRIP_CLOSE   # lift straight up first
        if d < 0.003 and ee[2] <= pz + 0.0015: return z0, GRIP_OPEN
        return go((*t, fun(d, pz)), ex.CARRY_SPEED if d > 0.02 else 0.3), GRIP_CLOSE
    if ee[2] < ex.TRAVEL_Z - 0.004: return go((*ee[:2], ex.TRAVEL_Z), 1.0), GRIP_OPEN
    return z0, GRIP_OPEN

def make_policy(m):
    def pol(o):
        y = m["net"].predict(((o - m["mu"]) / m["sd"])[None])[0] * m["ysd"] + m["ymu"]
        return np.clip(y[:3], -1, 1), (GRIP_CLOSE if y[3] > 0.5 else GRIP_OPEN)
    return pol

def run_episode(env, pol, beta, dart, rng, mode="radial", azr=35.0):
    env.reset(yaw_mode=mode, az_range=azr)
    park(env); ref = photo(env, hide=True); img = photo(env); H = calibrate(env, 0.024)
    det = dv.detect(img, ref, H)
    if len(det) != 2: return None
    pts = [d["xy"] for d in det]; gt = [env.domino_pose(i)[0][:2] for i in range(2)]
    idx = [int(np.argmin([np.linalg.norm(p - g) for g in gt])) for p in pts]
    far = int(np.argmax([np.hypot(*p) for p in pts])); c = Ctx(pts[1 - far], pts[far]); gcmd = env.grip_cmd; data = []
    for t in range(300):
        o = build_obs(env, c, gcmd); ae, ge = expert_act(env, c, gcmd); data.append((o, ae.copy(), ge))
        if pol is None or rng.random() < beta:
            noisy = dart and ((c.stage == 0 and env.ee_pos[2] > 0.06) or (c.stage == 1 and np.linalg.norm(c.A + c.off - env.ee_pos[:2]) > 0.012))
            a, g = ae + (rng.normal(0, dart, 3) if noisy else 0), ge
        else: a, g = pol(o)
        gcmd = GRIP_CLOSE if g < 0 else min(GRIP_OPEN, gcmd + RAMP)       # binary gripper target; closing is instant, opening is rate-limited
        env.step(np.clip(a, -1, 1), gcmd); c.update(env, gcmd)
        if c.stage == 2 and env.ee_pos[2] >= ex.TRAVEL_Z - 0.004: break
    for _ in range(40): env.step(np.zeros(3), env.grip_cmd)
    good, rep = env.stack_report(base=idx[1 - far], top=idx[far]); good = good and c.stage == 2       # must also have let go
    loose = c.stage == 2 and rep["tilt_deg"] < 10 and abs(rep["z_mm"]) < 3 and rep["xy_mm"] < 8
    return dict(stage=c.stage, data=data, good=bool(good), loose=bool(loose), steps=len(data), rep=rep)

def worker(a):
    seed, n, model, beta, dart = a
    env = Omx4DominoEnv(SCENE, seed=seed); rng = np.random.default_rng(seed); pol = make_policy(model) if model else None
    return [r for r in (run_episode(env, pol, beta, dart, rng) for _ in range(n)) if r]

def batch(pool, seed0, n, model, beta=0.0, dart=0.0):
    h = n // 2; res = pool.map(worker, [(seed0, h, model, beta, dart), (seed0 + 1, n - h, model, beta, dart)])
    return res[0] + res[1]

def score(rs): return f"strict {sum(r['good'] for r in rs)}/{len(rs)} | standing-on-A {sum(r['loose'] for r in rs)}/{len(rs)} | mean steps {np.mean([r['steps'] for r in rs]):.0f} | end stage {np.bincount([r['stage'] for r in rs], minlength=3).tolist()}"

def fit(D):
    X = np.array([d[0] for d in D]); Y = np.array([[*d[1], float(d[2] < 0)] for d in D])
    mu, sd = X.mean(0), X.std(0) + 1e-6; ymu, ysd = Y.mean(0), Y.std(0) + 1e-6
    net = MLPRegressor(hidden_layer_sizes=(256, 256, 256), batch_size=256, max_iter=400, early_stopping=True, n_iter_no_change=25, tol=1e-5, random_state=0)
    net.fit((X - mu) / sd, (Y - ymu) / ysd)
    return dict(net=net, mu=mu, sd=sd, ymu=ymu, ysd=ysd)

if __name__ == "__main__":
    t0 = time.time(); log = lambda s: print(f"[{time.time()-t0:4.0f}s] {s}", flush=True)
    with Pool(2) as pool:
        if sys.argv[1] == "eval":
            log("BC policy (released + stacked): " + score(batch(pool, 9000, int(sys.argv[2]), pickle.load(open("bc_model.pkl", "rb")))))
        elif sys.argv[1] == "expert":
            log("expert (camera positions): " + score(batch(pool, 100, int(sys.argv[2]), None)))
        else:
            n0, rounds, nd = 80, 6, 30
            rs = batch(pool, 1000, n0, None, dart=0.15); D = [x for r in rs for x in r["data"]]
            log(f"expert demos {score(rs)} | samples {len(D)}")
            m = fit(D); log("BC trained"); log("BC eval: " + score(batch(pool, 5000, 20, m)))
            for k in range(rounds):
                rs = batch(pool, 2000 + 100 * k, nd, m, beta=0.3); D += [x for r in rs for x in r["data"]]
                m = fit(D); log(f"DAgger round {k+1}: collected {score(rs)} | samples {len(D)}")
                log("  eval: " + score(batch(pool, 5000 + 100 * (k + 1), 20, m)))
                pickle.dump(m, open("bc_model.pkl", "wb"))

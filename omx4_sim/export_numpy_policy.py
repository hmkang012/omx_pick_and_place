"""bc_model.pkl (sklearn) -> bc_model.npz (plain numpy, so the ROS container needs no scikit-learn)."""
import pickle, numpy as np
m = pickle.load(open("bc_model.pkl", "rb")); n = m["net"]
d = dict(n=len(n.coefs_), mu=m["mu"], sd=m["sd"], ymu=m["ymu"], ysd=m["ysd"])
for i, (W, b) in enumerate(zip(n.coefs_, n.intercepts_)): d[f"W{i}"] = W; d[f"b{i}"] = b
np.savez("bc_model.npz", **d)
x = np.random.default_rng(0).normal(size=(5, len(m["mu"]))).astype(np.float32)
ref = n.predict((x - m["mu"]) / m["sd"]) * m["ysd"] + m["ymu"]
z = np.load("bc_model.npz"); h = (x - z["mu"]) / z["sd"]
for i in range(int(z["n"])):
    h = h @ z[f"W{i}"] + z[f"b{i}"]
    if i < int(z["n"]) - 1: h = np.maximum(h, 0)
print("max |sklearn - numpy| =", float(np.abs(h * z["ysd"] + z["ymu"] - ref).max()))

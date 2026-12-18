"""Posterior-predictive TRUE fibre diameters (before imaging/measurement) per real field, for the manual-diameter check."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from multiprocessing import Pool
import jetsim
from common import RES
FR = {"control": 0, "r1": 1, "r10": 10, "r100": 100, "r1000": 1000}
S = np.load(os.path.join(RES, "real_posterior_v2.npz"))["samples"]
m = pd.read_csv(os.path.join(RES, "real_fields.csv"))


def one(args):
    i, k = args
    rng = np.random.default_rng(1000 * i + k)
    fib = jetsim.simulate_fibers(S[i][rng.integers(len(S[i]))], FR[m.condition[i]], rng)
    d = np.concatenate([f["d"] for f in fib]); w = np.concatenate([np.r_[0, np.hypot(*np.diff(f["xy"], axis=0).T)] for f in fib])
    o = np.argsort(d); cw = np.cumsum(w[o]) / w.sum()
    q = [d[o][min(np.searchsorted(cw, p), len(d) - 1)] for p in (0.25, 0.5, 0.75, 0.9)]
    # 100 random fibre "picks" length-weighted, like a manual ImageJ survey
    pick = d[o][np.minimum(np.searchsorted(cw, rng.random(100)), len(d) - 1)]
    return i, q, pick.mean(), pick.std()


if __name__ == "__main__":
    idx = list(m.index[m.variant == 0]); jobs = [(i, k) for i in idx for k in range(60)]
    with Pool(8) as p:
        res = p.map(one, jobs)
    rows = [dict(row=i, condition=m.condition[i], field=m.field[i], q25=q[0], q50=q[1], q75=q[2], q90=q[3], pick_mean=a, pick_sd=b)
            for i, q, a, b in res]
    pd.DataFrame(rows).to_csv(os.path.join(RES, "true_diameter_ppc.csv"), index=False)
    print(pd.DataFrame(rows).groupby(["condition", "field"])[["q50", "q75", "pick_mean", "pick_sd"]].median().round(2))

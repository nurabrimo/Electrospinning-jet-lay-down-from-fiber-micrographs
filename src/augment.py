"""Loading of simulation files and tier-masking augmentation.
Each simulation appears once intact and K times with a random subset of the 500x/1000x/2500x tiers
removed (zeros and presence flag 0), so one network can be used with any imaging protocol."""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

TIER = 39


def load_sims(simdir):
    th, x, c = [], [], []
    for f in sorted(glob.glob(os.path.join(simdir, "sim_*.npz"))):
        d = np.load(f)
        if len(d["x"]):
            th.append(d["theta"]); x.append(d["x"]); c.append(d["cond"])
    th, x, c = np.vstack(th), np.vstack(x), np.concatenate(c)
    ok = np.isfinite(x).all(1)
    return th[ok], x[ok], c[ok]


def mask(x, keep):
    """keep: bool array (n, 4); tier 0 always kept."""
    x = x.copy()
    for k in range(1, 4):
        x[~keep[:, k], k * TIER:(k + 1) * TIER] = 0.0
    return x


def augment(th, x, rng, K=2):
    T, X = [th], [x]
    for _ in range(K):
        keep = rng.random((len(x), 4)) < 0.5
        keep[:, 0] = True
        T.append(th); X.append(mask(x, keep))
    return np.vstack(T), np.vstack(X)

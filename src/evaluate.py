"""Calibration (SBC ranks, coverage), contraction, and imaging design for each condition's ensemble.
usage: evaluate.py MODELDIR [n_per_cond=400]"""
import os, sys, itertools, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jetsim
from ensemble import Ensemble, mask
from summary import CONDS

mdir = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
NS = 500
levels = np.linspace(0.05, 0.95, 19)
subsets = list(itertools.product([0, 1], repeat=3))
res = {}
for cond in (sys.argv[3].split(",") if len(sys.argv) > 3 else CONDS):
    E = Ensemble(mdir, cond)
    d = np.load(os.path.join(mdir, f"{cond}_test.npz"))
    th, x = d["theta"][:n], d["x"][:n]
    pv = ((E.hi - E.lo).numpy() ** 2) / 12
    ranks = np.zeros_like(th); cov = np.zeros((len(th), len(levels), th.shape[1]))
    contr = {s: np.zeros_like(th) for s in subsets}
    err = np.zeros_like(th)
    for i in range(len(th)):
        for s in subsets:
            smp = E.sample(mask(x[i], (1, *s)), NS)
            contr[s][i] = 1 - smp.var(0) / pv
            if s == (1, 1, 1):
                ranks[i] = (smp < th[i]).mean(0)
                lo = np.quantile(smp, 0.5 - levels / 2, axis=0); hi = np.quantile(smp, 0.5 + levels / 2, axis=0)
                cov[i] = (th[i] >= lo) & (th[i] <= hi)
                err[i] = np.median(smp, 0) - th[i]
    np.savez_compressed(os.path.join(mdir, f"eval_{cond}.npz"), ranks=ranks, cov=cov, levels=levels, theta=th, err=err,
                        names=np.array(E.names), **{"contr_" + "".join(map(str, s)): v for s, v in contr.items()})
    c = contr[(1, 1, 1)].mean(0)
    print(cond, "coverage 50/90:", cov[:, 9].mean().round(3), cov[:, 17].mean().round(3))
    print("   ", " ".join(f"{nm}:{v:+.2f}" for nm, v in zip(E.names, c)), flush=True)

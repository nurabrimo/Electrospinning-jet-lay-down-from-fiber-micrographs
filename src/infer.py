"""Real fields: ensemble posteriors (all variants), posterior predictive checks, and a held-out-magnification test.
usage: infer.py MODELDIR [n_ppc=40]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from multiprocessing import Pool
import jetsim, render
from width import measure
from summary import image_summary, field_vector, FRATIO
from ensemble import Ensemble, mask, TIER
from common import RES


def ppc_one(args):
    th, cond, pxs, present, seed = args
    rng = np.random.default_rng(seed)
    fib = jetsim.simulate_fibers(th, FRATIO[cond], rng)
    nz = render.imaging_nuisance(rng)
    sums = []
    for k in range(4):
        if not present[k]:
            sums.append(None); continue
        ctr = (0.0, 0.0) if k == 0 else tuple(rng.uniform(-250, 250, 2))
        sums.append(image_summary(measure(render.render(fib, pxs[k], center=ctr, nz=nz, rng=rng)), pxs[k]))
    return field_vector(sums, pxs, cond)[:156]


if __name__ == "__main__":
    mdir = sys.argv[1]; n_ppc = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    X = np.load(os.path.join(RES, "real_fields.npz"))["x"][:, :156]
    meta = pd.read_csv(os.path.join(RES, "real_fields.csv"))
    ens = {c: Ensemble(mdir, c) for c in meta.condition.unique()}
    S = np.array([ens[meta.condition[i]].full(ens[meta.condition[i]].sample(X[i], 4000)) for i in range(len(X))])
    # held-out 2500x: infer without tier 4 (only where the field has it)
    S_ho = np.full_like(S, np.nan)
    for i in range(len(X)):
        if X[i, 3 * TIER + 38] > 0.5:
            E = ens[meta.condition[i]]
            S_ho[i] = E.full(E.sample(mask(X[i], (1, 1, 1, 0)), 4000))
    np.savez_compressed(os.path.join(RES, "real_posterior_v2.npz"), samples=S, samples_no2500=S_ho)
    rng = np.random.default_rng(7)
    jobs, owner, kind = [], [], []
    for i in meta.index[meta.variant == 0]:
        x = X[i]; cond = meta.condition[i]
        present = [True] + [bool(x[k * TIER + 38] > 0.5) for k in range(1, 4)]
        pxs = [10 ** x[k * TIER + 37] if present[k] else 1.0 for k in range(4)]
        for j in rng.choice(4000, n_ppc, replace=False):
            jobs.append((S[i, j], cond, pxs, present, int(rng.integers(1e9)))); owner.append(i); kind.append("post")
        if present[3]:
            for j in rng.choice(4000, n_ppc, replace=False):
                jobs.append((S_ho[i, j], cond, pxs, present, int(rng.integers(1e9)))); owner.append(i); kind.append("heldout")
            prior = jetsim.sample_prior(n_ppc, rng)
            for th in prior:
                jobs.append((th, cond, pxs, present, int(rng.integers(1e9)))); owner.append(i); kind.append("prior")
    with Pool(8) as p:
        XP = np.array(p.map(ppc_one, jobs, chunksize=2))
    np.savez_compressed(os.path.join(RES, "real_ppc_v2.npz"), xp=XP, owner=np.array(owner), kind=np.array(kind))
    print("done", S.shape, XP.shape)

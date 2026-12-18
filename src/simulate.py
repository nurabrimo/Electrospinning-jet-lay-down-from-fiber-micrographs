"""Draw (theta, condition) from the prior, simulate the mat, render 4 tiers, measure, summarise.
usage: simulate.py OUT.npz N SEED"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jetsim, render
from width import measure
from summary import image_summary, field_vector, TIER_PX, CONDS, FRATIO

out, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(seed)
TH, X, C, PX = [], [], [], []
t0 = time.time()
for i in range(N):
    th = jetsim.sample_prior(1, rng)[0]
    cond = CONDS[rng.integers(5)]
    fib = jetsim.simulate_fibers(th, FRATIO[cond], rng)
    pscale = rng.uniform(0.95, 1.22)                  # covers the 15 kV session's lower magnifications
    nz = render.imaging_nuisance(rng)
    sums, pxs = [], []
    for k, p0 in enumerate(TIER_PX):
        px = p0 * pscale * rng.uniform(0.97, 1.03)
        ctr = (0.0, 0.0) if k == 0 else tuple(rng.uniform(-250, 250, 2))
        img = render.render(fib, px, center=ctr, nz=nz, rng=rng)
        sums.append(image_summary(measure(img), px)); pxs.append(px)
    TH.append(th); X.append(field_vector(sums, pxs, cond)); C.append(CONDS.index(cond)); PX.append(pxs)
    if (i + 1) % 20 == 0:
        print(i + 1, f"{(time.time() - t0) / (i + 1):.2f}s/sim", flush=True)
        np.savez_compressed(out, theta=np.array(TH), x=np.array(X), cond=np.array(C), px=np.array(PX))
np.savez_compressed(out, theta=np.array(TH), x=np.array(X), cond=np.array(C), px=np.array(PX))

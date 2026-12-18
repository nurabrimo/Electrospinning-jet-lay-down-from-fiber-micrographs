"""Quick check of the installation (a few minutes on a laptop, no simulations needed).

1. Simulates one mat, renders it at the four magnifications, measures the images and builds the summary vector.
2. If the estimators have been trained (results/models), draws the posterior of one real field
   (control, field 1) and checks that its median fiber diameter is close to the 3.9 um reported in the article.

Run from the repository root:  python tests/quick_check.py
"""
import os, sys, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, pandas as pd, torch
import jetsim, render
from width import measure
from summary import image_summary, field_vector, TIER_PX, FRATIO
from ensemble import Ensemble

ok = True

# ---- 1. one simulated field
t0 = time.time()
rng = np.random.default_rng(1)
theta = jetsim.sample_prior(1, rng)[0]
cond = "r10"
fibers = jetsim.simulate_fibers(theta, FRATIO[cond], rng)
nz = render.imaging_nuisance(rng)
sums = []
for k, px in enumerate(TIER_PX):
    center = (0.0, 0.0) if k == 0 else tuple(rng.uniform(-250, 250, 2))
    img = render.render(fibers, px, center=center, nz=nz, rng=rng)
    sums.append(image_summary(measure(img), px))
x = field_vector(sums, TIER_PX, cond)
good = x.shape == (161,) and np.isfinite(x).all() and img.shape == (render.H_IMG, render.W_IMG)
ok &= bool(good)
print(f"1. simulate, render, measure: {len(fibers)} passes, summary vector of length {len(x)}, "
      f"{time.time() - t0:.0f} s -> {'ok' if good else 'FAILED'}")

# ---- 2. posterior of a real field, if the estimators have been trained
RES = os.path.join(ROOT, "results")
if not os.path.exists(os.path.join(RES, "models", "control_m0.pt")):
    print("2. posterior of a real field: skipped (train the estimators first, see README)")
else:
    t0 = time.time()
    torch.manual_seed(0)
    meta = pd.read_csv(os.path.join(RES, "real_fields.csv"))
    X = np.load(os.path.join(RES, "real_fields.npz"))["x"][:, :156]
    i = meta.index[(meta.condition == "control") & (meta.field == 1) & (meta.variant == 0)][0]
    E = Ensemble(os.path.join(RES, "models"), "control")
    s = E.full(E.sample(X[i], 4000))
    d0 = 10 ** np.median(s[:, jetsim.NAMES.index("logd0")])
    good = len(E.members) == 5 and abs(np.log10(d0 / 3.9)) < 0.05
    ok &= bool(good)
    print(f"2. posterior of control field 1 from {len(E.members)} estimators: median d0 = {d0:.2f} um "
          f"(article: 3.9 um), {time.time() - t0:.0f} s -> {'ok' if good else 'FAILED'}")

print("PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)

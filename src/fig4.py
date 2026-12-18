"""Figure 4: does the fitted model reproduce the mats? Real vs posterior-predictive micrographs, posterior predictive
p-values by statistic block and magnification, and prediction of the withheld 2500x images."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import figstyle as fs, jetsim, render, summary
from width import measure
from common import RES, FIG, load, manifest

fs.setup()
S = np.load(os.path.join(RES, "real_posterior_v2.npz"))["samples"]
m = pd.read_csv(os.path.join(RES, "real_fields.csv"))
pp = pd.read_csv(os.path.join(RES, "ppc_summary.csv"))
man = manifest()
FR = {"control": 0, "r1": 1, "r10": 10, "r100": 100, "r1000": 1000}
SHOW = [("control", 1), ("r1", 1), ("r10", 1), ("r100", 1), ("r1000", 1)]

fig = plt.figure(figsize=(fs.W2, 5.6))
top = fig.add_gridspec(2, 5, left=0.06, right=0.995, top=0.945, bottom=0.515, wspace=0.035, hspace=0.045)
bot = fig.add_gridspec(1, 2, left=0.1, right=0.98, top=0.385, bottom=0.085, width_ratios=[1.55, 1], wspace=0.35)

# a: observed 250x micrograph (top row) and a typical posterior-predictive image (bottom row), same field size
CH, CW = 760, 1004
for j, (c, f) in enumerate(SHOW):
    i = m.index[(m.condition == c) & (m.field == f) & (m.variant == 0)][0]
    fn = m.files[i].split(";")[0]
    real = load(c, fn); px = float(man[(man.condition == c) & (man.file == fn)].px_um.iloc[0])
    # typical posterior draw: of 9 draws, the one at the MEDIAN summary distance to the observed field (not the best)
    obs = summary.image_summary(measure(real), px); cands = []
    for k in range(9):
        rng = np.random.default_rng(100 * j + k)
        th = S[i][rng.integers(len(S[i]))]
        img = render.render(jetsim.simulate_fibers(th, FR[c], rng), px, center=(0.0, 0.0), nz=render.imaging_nuisance(rng), rng=rng)
        cands.append((np.linalg.norm(summary.image_summary(measure(img), px) - obs), img))
    cands.sort(key=lambda t: t[0]); sim = cands[4][1]
    for r, im in enumerate([real, sim]):
        ax = fig.add_subplot(top[r, j]); im = im[:CH, :CW]; Hh, Ww = im.shape
        ax.imshow(im, cmap="gray", vmin=np.percentile(im, 0.5), vmax=np.percentile(im, 99.7), interpolation="lanczos")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        L = 200 / px; x1 = Ww * 0.955; yb = Hh * 0.925; bw = max(L, Ww * 0.30) + Ww * 0.04
        ax.add_patch(Rectangle((x1 + Ww * 0.02 - bw, yb - Hh * 0.155), bw, Hh * 0.195, fc="black", ec="none", alpha=0.55, zorder=3))
        ax.plot([x1 - L, x1], [yb, yb], color="white", lw=1.4, solid_capstyle="butt", zorder=4)
        ax.text(x1 - L / 2, yb - Hh * 0.03, "200 µm", color="white", fontsize=6, ha="center", va="bottom", zorder=4)
        if r == 0:
            ax.plot([0.0, 0.07], [1.085, 1.085], color=fs.COND_COLOR[c], lw=3.0, transform=ax.transAxes, clip_on=False, solid_capstyle="butt")
            ax.text(0.10, 1.085, ("Control" if c == "control" else "$f_\\mathrm{ratio}$ = " + c[1:]) + f", field {f}",
                    transform=ax.transAxes, ha="left", va="center", fontsize=7.5)
        if j == 0:
            ax.text(-0.06, 0.5, "Micrograph" if r == 0 else "Posterior draw", transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=7.5)
fig.text(0.005, 0.965, "a", fontsize=10, fontweight="bold")

# b: PPC p-value heat map
ax = fig.add_subplot(bot[0, 0])
blocks = ["width", "density", "orientation", "coherence", "heterogeneity"]
tiers = ["250×", "500×", "1000×", "2500×"]
M = np.array([[pp[f"p_{b}_t{t}"][k] for b in blocks for t in range(4)] for k in range(len(pp))])
cmap = LinearSegmentedColormap.from_list("pp", ["#B8462F", "#F9CBC5", "#F7F7F7", "#F4F8FB"], N=256)
cmap.set_bad("white")
im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=0.5, aspect="auto")
for k in range(M.shape[0]):
    for q in range(M.shape[1]):
        v = M[k, q]
        if np.isnan(v):
            ax.text(q, k, "·", ha="center", va="center", fontsize=6, color="#BBBBBB")
        elif v < 0.05:
            ax.text(q, k, "×", ha="center", va="center", fontsize=7, color="white", fontweight="bold")
for q in range(1, len(blocks)):
    ax.axvline(4 * q - 0.5, color="white", lw=2)
ax.set_xticks(range(20), [t for _ in blocks for t in tiers], rotation=90, fontsize=5.8)
for q, b in enumerate(blocks):
    ax.text(4 * q + 1.5, -0.9, b.capitalize(), ha="center", va="bottom", fontsize=6.8)
ax.set_yticks(range(len(pp)), [("Ctrl" if c == "control" else c[1:]) + f" · {f}" for c, f in zip(pp.condition, pp.field)], fontsize=6.3)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, ticks=[0, 0.05, 0.25, 0.5]); cb.outline.set_visible(False)
cb.set_label("Posterior predictive $p$", fontsize=6.8, labelpad=2); cb.ax.tick_params(labelsize=6)
ax.text(0, -0.2, "×  $p$ < 0.05        ·  magnification not imaged", transform=ax.transAxes, fontsize=6, color="#555555", va="top")
ax.set_ylabel("$f_\\mathrm{ratio}$ · field", fontsize=7)
fs.panel(ax, "b", x=-0.16, y=1.12)

# c: held-out 2500x
ax = fig.add_subplot(bot[0, 1])
q = pp.dropna(subset=["js_heldout"]).reset_index(drop=True)
yy = np.arange(len(q))[::-1]
for k, r in q.iterrows():
    col = fs.COND_COLOR[r.condition]; y = yy[k]
    ax.plot([r.js_prior, r.js_heldout], [y, y], color="#CCCCCC", lw=1.2, zorder=1)
    ax.plot(r.js_prior, y, "o", ms=4.5, mfc="white", mec="#888888", mew=0.9, zorder=2)
    ax.plot(r.js_heldout, y, "o", ms=4.5, color=col, zorder=3)
    if not np.isnan(r.js_1000x_obs):
        ax.plot(r.js_1000x_obs, y, "|", ms=6, color="#555555", mew=1.0, zorder=2)
ax.set_yticks(yy, [("Ctrl" if c == "control" else c[1:]) + f" · {f}" for c, f in zip(q.condition, q.field)], fontsize=6.3)
ax.set_xlabel("Jensen–Shannon distance to\nobserved 2500× width histogram")
ax.set_xlim(0.25, 0.75); ax.set_ylim(-3.2, len(q) - 0.5)
ax.plot([], [], "o", ms=4.5, mfc="white", mec="#888888", label="prior predictive")
ax.plot([], [], "o", ms=4.5, color=fs.NAVY, label="posterior, 2500× withheld")
ax.plot([], [], "|", ms=6, color="#555555", mew=1.0, label="observed 1000× histogram")
ax.legend(loc="lower right", fontsize=5.8, handletextpad=0.3, borderaxespad=0.1)
fs.panel(ax, "c", x=-0.3, y=1.12)

fs.save(fig, "Fig4_model_checks", FIG)
print("saved")

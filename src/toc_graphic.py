"""Table-of-contents graphic for the RSC version: 8 cm x 4 cm, 600 dpi.
A real 250x micrograph (ratio 10, field 3; not shown in any figure of the paper) and the posterior inferred from that field."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from scipy.stats import gaussian_kde
import jetsim, figstyle as fs
from common import load, manifest, RES, ROOT

fs.setup()
NAVY = fs.NAVY
W, H = 80.0, 40.0                                   # mm
fig = plt.figure(figsize=(W / 25.4, H / 25.4))

# ---- micrograph
m = manifest(); r = m[(m.condition == "r10") & (m.file == "1_017.tif")].iloc[0]
im = load("r10", "1_017.tif"); px = float(r.px_um)
rows, cols = 860, 860
im = im[:rows, 80:80 + cols]
a = fig.add_axes([2.0 / W, 3.0 / H, 34.0 / W, 34.0 / H])
a.imshow(im, cmap="gray", vmin=np.percentile(im, 0.5), vmax=np.percentile(im, 99.7), interpolation="lanczos")
a.set_xticks([]); a.set_yticks([])
for s in a.spines.values():
    s.set_visible(True); s.set_linewidth(0.6); s.set_color(NAVY)
L = 200 / px; x1 = cols * 0.95; yb = rows * 0.93
a.add_patch(Rectangle((x1 - L - cols * 0.03, yb - rows * 0.135), L + cols * 0.06, rows * 0.17, fc="black", ec="none", alpha=0.55, zorder=3))
a.plot([x1 - L, x1], [yb, yb], color="white", lw=1.4, solid_capstyle="butt", zorder=4)
a.text(x1 - L / 2, yb - rows * 0.03, "200 µm", color="white", fontsize=6, ha="center", va="bottom", zorder=4)
a.set_xlim(0, cols); a.set_ylim(rows, 0)

# ---- arrow
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
ax.add_patch(FancyArrowPatch((38.0, 20.0), (46.5, 20.0), arrowstyle="-|>", mutation_scale=9, lw=1.3, color=NAVY, shrinkA=0, shrinkB=0))
ax.text(42.2, 23.0, "inference", ha="center", va="bottom", fontsize=6.5, color=NAVY)

# ---- posterior of the same field
S = np.load(os.path.join(RES, "real_posterior_v2.npz"))["samples"]; meta = pd.read_csv(os.path.join(RES, "real_fields.csv"))
i = meta.index[(meta.condition == "r10") & (meta.field == 3) & (meta.variant == 0)][0]
i0, i1 = jetsim.NAMES.index("logd0"), jetsim.NAMES.index("logV")
xx, yy = S[i][:, i0], S[i][:, i1]
p = fig.add_axes([56.5 / W, 10.0 / H, 21.0 / W, 25.0 / H])
gx, gy = np.meshgrid(np.linspace(jetsim.LO[i0], jetsim.HI[i0], 90), np.linspace(jetsim.LO[i1], jetsim.HI[i1], 90))
Z = gaussian_kde(np.vstack([xx, yy]), bw_method=0.22)(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
zs = np.sort(Z.ravel())[::-1]; cs = np.cumsum(zs) / zs.sum()
lv = [zs[np.searchsorted(cs, q)] for q in (0.9, 0.5, 0.2)]
p.contourf(gx, gy, Z, levels=lv + [Z.max() * 1.01], colors=["#C9DDEF", "#7FAFD6", "#2D5F96"])
p.contour(gx, gy, Z, levels=lv, colors=NAVY, linewidths=0.4)
p.set_xticks(np.log10([3, 10, 30]), ["3", "10", "30"]); p.set_yticks([-1, 0], ["0.1", "1"])
p.tick_params(labelsize=6, length=2, width=0.5, colors=NAVY, pad=1.5)
p.set_xlabel("fiber diameter (µm)", fontsize=6.5, labelpad=1.5, color=NAVY)
p.set_ylabel("jet speed (m s$^{-1}$)", fontsize=6.5, labelpad=1.5, color=NAVY)
for s in p.spines.values():
    s.set_visible(True); s.set_linewidth(0.5); s.set_color(NAVY)

out = os.path.join(ROOT, "figures")
fig.savefig(os.path.join(out, "TOC_graphic.tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
fig.savefig(os.path.join(out, "TOC_graphic.png"), dpi=600)
print("ok", px, i)

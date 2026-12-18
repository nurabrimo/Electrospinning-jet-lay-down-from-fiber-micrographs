"""Fig. S1: micrographs of the f_ratio = 1 mat (field 1 at 250x, 1000x and 2500x; field 2 at 2500x)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import figstyle as fs
from matplotlib.patches import Rectangle
from common import load, manifest, FIG

fs.setup()
m = manifest()
PANELS = [("a", "1_004.tif", "field 1, 250×", 200), ("b", "1_002.tif", "field 1, 1000×", 50),
          ("c", "1_001.tif", "field 1, 2500×", 20), ("d", "1_010.tif", "field 2, 2500×", 20)]
fig, axes = plt.subplots(2, 2, figsize=(fs.W2, fs.W2 * 0.9))
for ax, (letter, f, label, bar) in zip(axes.ravel(), PANELS):
    px = float(m[(m.condition == "r1") & (m.file == f)].px_um.iloc[0])
    im = load("r1", f)
    H, W = im.shape
    ax.imshow(im, cmap="gray", vmin=np.percentile(im, 0.5), vmax=np.percentile(im, 99.8), interpolation="lanczos")
    L = bar / px; x1 = W * 0.96; yb = H * 0.95
    ax.add_patch(Rectangle((x1 - L - W * 0.015, yb - H * 0.085), L + W * 0.03, H * 0.11, fc="black", ec="none", alpha=0.55, zorder=3))
    ax.plot([x1 - L, x1], [yb, yb], color="white", lw=2.2, solid_capstyle="butt", zorder=4)
    ax.text(x1 - L / 2, yb - H * 0.02, f"{bar} µm", color="white", fontsize=7, ha="center", va="bottom", zorder=4)
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    ax.text(0.0, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    ax.text(0.07, 1.03, label, transform=ax.transAxes, fontsize=7.5, va="bottom", ha="left")
fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.02, wspace=0.09, hspace=0.1)
fs.save(fig, "FigS1_ratio1_micrographs", FIG)
print("ok")

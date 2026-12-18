"""Figure 2: the inference is calibrated, which parameters the images identify, and what each magnification adds."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import figstyle as fs
from common import RES, FIG

fs.setup()
CONDS = ["control", "r1", "r10", "r100", "r1000"]
FR = {"r1": 1, "r10": 10, "r100": 100, "r1000": 1000}
PRETTY = {"logV": "Jet speed $V$", "logUw": "Whipping speed $U_w$", "logRw": "Whipping radius $R_w$",
          "logS": "Plate stroke $S$", "logg": "Fast-pair gain $g$", "dl": "Pair phase $\\delta$",
          "phi": "Plate axis $\\varphi$", "logv0": "Drift speed $v_0$", "psi": "Drift axis $\\psi$",
          "logrc": "Coil radius $r_c$", "logd0": "Diameter $d_0$", "sigb": "Between-fiber spread $\\sigma_b$", "sigd": "Along-fiber spread $\\sigma_d$",
          "pthin": "Thin-branch fraction", "logrho": "Thin/thick ratio $\\rho$", "logcov": "Coverage"}
ROWS = ["logd0", "sigb", "sigd", "logV", "logUw", "logg", "logS", "logrho", "pthin", "logrc", "logcov", "logRw",
        "logv0", "phi", "psi", "dl"]
MDIR = os.path.join(RES, "models")
E = {c: np.load(os.path.join(MDIR, f"eval_{c}.npz"), allow_pickle=True) for c in CONDS}


def contraction(e, key="contr_111"):
    """Median contraction per pretty-row; angle pairs (a, b) are averaged; dropped params -> nan."""
    names = list(e["names"]); c = np.median(e[key], 0); out = {}
    for r in ROWS:
        if r in names:
            out[r] = c[names.index(r)]
        else:
            ab = [names.index(f"{r}_{s}") for s in "ab" if f"{r}_{s}" in names]
            out[r] = np.mean(c[ab]) if ab else np.nan
    return out


fig = plt.figure(figsize=(fs.W2, 3.9))
gs = fig.add_gridspec(2, 3, width_ratios=[0.9, 1.1, 1.1], height_ratios=[1, 1], wspace=1.05, hspace=0.7)

# a: coverage curves
ax = fig.add_subplot(gs[0, 0])
ax.plot([0, 1], [0, 1], color="#999999", lw=0.8, ls="--", zorder=0)
for c in CONDS:
    e = E[c]; cv = e["cov"].mean(axis=(0, 2))
    ax.plot(e["levels"], cv, color=fs.COND_COLOR[c], lw=1.2, label=fs.COND_LABEL[c])
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Nominal credible level", ylabel="Empirical coverage", xticks=[0, .5, 1], yticks=[0, .5, 1])
leg_handles = ax.get_legend_handles_labels()
fs.panel(ax, "a")

# b: SBC rank histograms pooled over parameters (each condition)
ax = fig.add_subplot(gs[1, 0])
bins = np.linspace(0, 1, 11)
for k, c in enumerate(CONDS):
    r = E[c]["ranks"].ravel(); h, _ = np.histogram(r, bins); h = h / h.sum() * 10
    ax.step(np.r_[bins[:-1], 1], np.r_[h, h[-1]], where="post", color=fs.COND_COLOR[c], lw=1.0)
ax.axhline(1, color="#999999", lw=0.8, ls="--")
n = E["control"]["ranks"].size; band = 1.96 * np.sqrt(10 * 0.1 * 0.9 / n * 10)
ax.axhspan(1 - band, 1 + band, color="#DDDDDD", lw=0, zorder=0)
ax.set(xlim=(0, 1), ylim=(0.6, 1.4), xlabel="Normalized rank of true value", ylabel="Density", xticks=[0, .5, 1])
fig.legend(*leg_handles, loc="center left", bbox_to_anchor=(0.598, 0.5), ncol=1, fontsize=6, handlelength=1.0, labelspacing=0.2, title="a, b:", title_fontsize=6, alignment="left")
fs.panel(ax, "b")

# c: contraction heat map
ax = fig.add_subplot(gs[:, 1])
M = np.array([[contraction(E[c])[r] for c in CONDS] for r in ROWS])
cmap = LinearSegmentedColormap.from_list("blue", ["#F4F8FB", "#B9E3F9", "#4B8DBF", "#2D3F66"])
cmap.set_bad("#FFFFFF")
im = ax.imshow(np.clip(M, 0, 1), cmap=cmap, vmin=0, vmax=0.8, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if np.isnan(M[i, j]):
            ax.text(j, i, "n/a", ha="center", va="center", fontsize=6, color="#999999")
        else:
            v = max(M[i, j], 0)
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if v > 0.45 else fs.INK)
ax.set_yticks(range(len(ROWS)), [PRETTY[r] for r in ROWS])
ax.set_xticks(range(5), ["Ctrl", "1", "10", "100", "1000"]); ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
ax.set_xlabel("$f_\\mathrm{ratio}$")
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.035, pad=0.09, ticks=[0, .4, .8]); cb.outline.set_visible(False)
cb.set_label("Posterior contraction", fontsize=7)
fs.panel(ax, "c", x=-0.75, y=1.08)

# d: g contraction vs f_ratio, with expected inertial attenuation
ax = fig.add_subplot(gs[0, 2])
x = np.array([1, 10, 100, 1000]); y = np.array([contraction(E[c])["logg"] for c in ["r1", "r10", "r100", "r1000"]])
lo, hi = [], []
for c in ["r1", "r10", "r100", "r1000"]:
    names = list(E[c]["names"]); v = E[c]["contr_111"][:, names.index("logg")]
    b = [np.median(np.random.default_rng(i).choice(v, len(v))) for i in range(500)]
    lo.append(np.percentile(b, 2.5)); hi.append(np.percentile(b, 97.5))
ax.errorbar(x, y, yerr=[y - np.array(lo), np.array(hi) - y], fmt="o", color=fs.NAVY, ms=4.5, lw=0.9, capsize=2)
ax.plot(x, y, color=fs.NAVY, lw=0.8, alpha=0.6)
ax.set_xscale("log"); ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"]); ax.minorticks_off(); ax.set(xlim=(0.6, 1700), ylim=(0, 0.8), xlabel="$f_\\mathrm{ratio}$", ylabel="Contraction of\nfast-pair gain $g$")
fs.panel(ax, "d")

# e: imaging design: gain over 250x alone, averaged across conditions
ax = fig.add_subplot(gs[1, 2])
subsets = [("contr_100", "+500×"), ("contr_010", "+1000×"), ("contr_001", "+2500×"), ("contr_101", "+500×,2500×"), ("contr_111", "All four")]
params = [("logd0", "$d_0$"), ("sigb", "$\\sigma_b$"), ("logrho", "$\\rho$"), ("pthin", "thin frac.")]
pcol = ["#2D3F66", "#4B8DBF", "#B8462F", "#E0A93B"]
w = 0.19
for k, (p, lab) in enumerate(params):
    gains = []
    for key, _ in subsets:
        gains.append(np.mean([contraction(E[c], key)[p] - contraction(E[c], "contr_000")[p] for c in CONDS]))
    ax.bar(np.arange(len(subsets)) + (k - 1.5) * w, gains, w * 0.9, color=pcol[k], label=lab)
ax.set_xticks(range(len(subsets)), [s for _, s in subsets], rotation=30, ha="right")
ax.set_ylabel("Gain in contraction\nover 250× alone"); ax.axhline(0, color="#999999", lw=0.6)
ax.legend(ncol=2, fontsize=6.2, loc="upper left", handlelength=0.9, columnspacing=0.8)
ax.set_ylim(0, 0.2); ax.set_yticks([0, 0.1, 0.2])
fs.panel(ax, "e")

fs.save(fig, "Fig2_calibration_identifiability", FIG)
print("saved")

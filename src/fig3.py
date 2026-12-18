"""Figure 3: what the real mats say about the jet. Diameters vs manual survey, magnification dependence of
measured width, fast-pair gain vs f_ratio, and the axis of the dominant plate pair vs the fiber axis."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import figstyle as fs, jetsim, summary
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from common import RES, FIG, load, manifest

fs.setup()
ix = jetsim.NAMES.index
S = np.load(os.path.join(RES, "real_posterior_v2.npz"))["samples"]
m = pd.read_csv(os.path.join(RES, "real_fields.csv"))
X = np.load(os.path.join(RES, "real_fields.npz"))["x"]
P = np.load(os.path.join(RES, "real_ppc_v2.npz"), allow_pickle=True)
OM = pd.read_csv(os.path.join(RES, "orientation_mechanism.csv"))
CONDS = ["control", "r1", "r10", "r100", "r1000"]
FR = {"r1": 1, "r10": 10, "r100": 100, "r1000": 1000}
KUBRA = {"control": (5.64, 1.05, "n = 100"), "r1": (8.85, 2.65, ""), "r10": (25.81, 9.58, "thick fibers")}
rows = [i for c in CONDS for i in m.index[(m.variant == 0) & (m.condition == c)]]
xpos, x, prev = [], 0.0, None
for i in rows:
    x += 1.6 if (prev is not None and m.condition[i] != prev) else 1.0
    xpos.append(x); prev = m.condition[i]
xpos = np.array(xpos)

fig = plt.figure(figsize=(fs.W2, 5.75))
top = fig.add_gridspec(1, 5, left=0.035, right=0.995, top=0.955, bottom=0.735, wspace=0.035)
gs = fig.add_gridspec(2, 2, left=0.1, right=0.985, top=0.655, bottom=0.085, width_ratios=[1.35, 1], wspace=0.38, hspace=0.6)

# a: one 250x micrograph per condition (field 2; field 1 is shown in Figure 4), as acquired
man = manifest()
for j, c in enumerate(CONDS):
    i = m.index[(m.condition == c) & (m.field == 2) & (m.variant == 0)][0]
    fn = m.files[i].split(";")[0]
    im = load(c, fn); px = float(man[(man.condition == c) & (man.file == fn)].px_um.iloc[0])
    im = im[:860, :1004]; Hh, Ww = im.shape
    ax = fig.add_subplot(top[0, j]); ax.imshow(im, cmap="gray", vmin=np.percentile(im, 0.5), vmax=np.percentile(im, 99.7), interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    L = 200 / px; x1 = Ww * 0.955; yb = Hh * 0.925; bw = max(L, Ww * 0.30) + Ww * 0.04
    ax.add_patch(Rectangle((x1 + Ww * 0.02 - bw, yb - Hh * 0.15), bw, Hh * 0.19, fc="black", ec="none", alpha=0.55, zorder=3))
    ax.plot([x1 - L, x1], [yb, yb], color="white", lw=1.4, solid_capstyle="butt", zorder=4)
    ax.text(x1 - L / 2, yb - Hh * 0.03, "200 µm", color="white", fontsize=6, ha="center", va="bottom", zorder=4)
    ax.plot([0.0, 0.07], [1.075, 1.075], color=fs.COND_COLOR[c], lw=3.0, transform=ax.transAxes, clip_on=False, solid_capstyle="butt")
    ax.text(0.10, 1.075, "Control" if c == "control" else "$f_\\mathrm{ratio}$ = " + c[1:], transform=ax.transAxes, ha="left", va="center", fontsize=7.5)
    if j == 0:
        ax.text(-0.02, 1.2, "a", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")


def interval(ax, xx, v, col, lw_out=0.9, lw_in=2.6):
    q = np.percentile(v, [5, 25, 50, 75, 95])
    ax.plot([xx, xx], [q[0], q[4]], color=col, lw=lw_out, solid_capstyle="round")
    ax.plot([xx, xx], [q[1], q[3]], color=col, lw=lw_in, solid_capstyle="round")
    ax.plot(xx, q[2], "o", ms=3.8, mfc="white", mec=col, mew=1.0, zorder=3)


def cond_axis(ax, conds=CONDS):
    centers = [xpos[[k for k, i in enumerate(rows) if m.condition[i] == c]].mean() for c in conds]
    ax.set_xticks(xpos, [f"{m.field[i]}" for i in rows], fontsize=6)
    for c, cx in zip(conds, centers):
        ax.text(cx, -0.17, "Control" if c == "control" else c[1:], transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7, color=fs.COND_COLOR[c], fontweight="bold")
    ax.text(1.01, -0.17, "$f_\\mathrm{ratio}$", transform=ax.transAxes, ha="left", va="top", fontsize=7)
    ax.set_xlim(xpos[0] - 0.8, xpos[-1] + 0.8)


# b: thick-fiber base diameter d0 vs manual survey
ax = fig.add_subplot(gs[0, 0])
for k, i in enumerate(rows):
    interval(ax, xpos[k], 10 ** S[i][:, ix("logd0")], fs.COND_COLOR[m.condition[i]])
for c, (mu, sd, note) in KUBRA.items():
    xs = xpos[[k for k, i in enumerate(rows) if m.condition[i] == c]]
    ax.fill_between([xs.min() - 0.45, xs.max() + 0.45], mu - sd, mu + sd, color=fs.PINK, lw=0, zorder=0)
    ax.plot([xs.min() - 0.45, xs.max() + 0.45], [mu, mu], color="#B8462F", lw=0.9, zorder=1)
for b in (10 ** jetsim.LO[ix("logd0")], 10 ** jetsim.HI[ix("logd0")]):
    ax.axhline(b, color="#999999", lw=0.6, ls=":", zorder=0)
ax.text(xpos[-1] + 0.7, 10 ** jetsim.HI[ix("logd0")] * 1.06, "prior limits (dotted)", ha="right", va="bottom", fontsize=6, color="#555555")
ax.set_yscale("log"); ax.set_yticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"]); ax.minorticks_off()
ax.set_ylim(1.6, 260); ax.set_ylabel("Median thick-fiber\ndiameter $d_0$ (µm)")
cond_axis(ax)
ax.legend(handles=[Patch(color=fs.PINK, label="manual survey, mean ± s.d."), Line2D([], [], color="#555555", lw=2.4, label="posterior, 50% and 90% intervals")],
          loc="upper center", ncol=2, fontsize=6, handlelength=1.2, borderaxespad=0.1)
fs.panel(ax, "b", x=-0.11)

# c: measured width depends on magnification; the forward model reproduces it
ax = fig.add_subplot(gs[0, 1])
W = summary.WBINS; ctr = 10 ** ((W[:-1] + W[1:]) / 2)


def wmed(h):
    h = np.clip(h, 0, None)
    if h.sum() <= 0: return np.nan
    cs = np.cumsum(h) / h.sum(); return ctr[min(np.searchsorted(cs, 0.5), 23)]


mags = np.array([250, 500, 1000, 2500])
for (c, f), dx in zip([("control", 1), ("r10", 1), ("r1000", 1)], [-0.03, 0, 0.03]):
    i = m.index[(m.condition == c) & (m.field == f) & (m.variant == 0)][0]
    sel = (P["owner"] == i) & (P["kind"] == "post")
    obs, lo, hi, med = [], [], [], []
    for t in range(4):
        b = t * 39
        pp = np.array([wmed(xx[b:b + 24]) for xx in P["xp"][sel]])
        lo.append(np.nanpercentile(pp, 10)); hi.append(np.nanpercentile(pp, 90)); med.append(np.nanmedian(pp))
        obs.append(wmed(X[i, b:b + 24]) if X[i, b + 38] > 0 else np.nan)
    mx = mags * 10 ** dx; col = fs.COND_COLOR[c]
    ax.fill_between(mx, lo, hi, color=col, alpha=0.18, lw=0)
    ax.plot(mx, med, color=col, lw=1.0)
    ax.plot(mx, obs, "D", ms=3.6, color=col, mec="white", mew=0.5, zorder=3)
    ax.plot([], [], color=col, lw=2.2, label=("Control" if c == "control" else c.replace("r", "$f_\\mathrm{ratio}$ = ")) + f", field {f}")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(mags, ["250×", "500×", "1000×", "2500×"]); ax.minorticks_off(); ax.set_ylim(0.18, 45)
ax.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"]); ax.set_xlim(190, 3300)
ax.set_ylabel("Median measured width (µm)"); ax.set_xlabel("Magnification")
leg1 = ax.legend(loc="upper right", fontsize=6, handlelength=1.6, borderaxespad=0.1)
ax.add_artist(leg1)
ax.legend(handles=[Line2D([], [], color="#555555", lw=0, marker="D", ms=3.4, label="observed"),
                   Line2D([], [], color="#555555", lw=1.0, label="predicted, median"),
                   Patch(color="#555555", alpha=0.18, lw=0, label="predicted, 80% band")],
          loc="lower left", fontsize=6, handlelength=1.4, borderaxespad=0.1, labelspacing=0.25)
fs.panel(ax, "c", x=-0.2)

# d: fast-pair gain g per field vs prior
ax = fig.add_subplot(gs[1, 0])
dr = [k for k, i in enumerate(rows) if m.condition[i] != "control"]
ax.axhspan(jetsim.LO[ix("logg")], jetsim.HI[ix("logg")], color="#EEEEEE", lw=0, zorder=0)
for k in dr:
    i = rows[k]; interval(ax, xpos[k], S[i][:, ix("logg")], fs.COND_COLOR[m.condition[i]])
ax.axhline(0, color="#999999", lw=0.6, ls="--")
ax.set_ylabel("log$_{10}$ fast-pair gain $g$"); ax.set_ylim(-2.3, 5.0); ax.set_yticks([-2, 0, 2, 4])
cond_axis(ax, CONDS[1:]); ax.set_xlim(xpos[dr[0]] - 0.8, xpos[-1] + 0.8)
ax.legend(handles=[Patch(color="#EEEEEE", label="prior range"), Line2D([], [], color="#555555", lw=2.4, label="posterior, 50% and 90% intervals")],
          loc="upper right", ncol=2, fontsize=6, handlelength=1.2, borderaxespad=0.1)
fs.panel(ax, "d", x=-0.11)

# e: dominant drive axis vs fiber axis
ax = fig.add_subplot(gs[1, 1])
ax.plot([0, 180], [0, 180], color="#999999", lw=0.7, ls="--", zorder=0)
for _, r in OM.iterrows():
    fa, da = r.fiber_axis, r.dominant_drive_axis
    if da - fa > 90: da -= 180
    if fa - da > 90: da += 180
    ax.scatter(fa, da, s=12 + 120 * r.R_dominant, color=fs.COND_COLOR[r.condition], edgecolor="white", lw=0.6, zorder=3)
    pa = r.dominant_drive_axis  # label
ax.set(xlim=(0, 180), ylim=(-20, 200), xticks=[0, 45, 90, 135, 180], yticks=[0, 90, 180],
       xlabel="Observed fiber axis (°)", ylabel="Posterior axis of\nfaster plate pair (°)")
for rr, lab in [(0.2, "$R$ = 0.2"), (0.7, "$R$ = 0.7")]:
    ax.scatter([], [], s=12 + 120 * rr, color="#BBBBBB", label=lab)
ax.legend(loc="upper left", fontsize=6, handletextpad=0.2, borderaxespad=0.2)
fs.panel(ax, "e", x=-0.2)

fs.save(fig, "Fig3_real_mats", FIG)
print("saved")

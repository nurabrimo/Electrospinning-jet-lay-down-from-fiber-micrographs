"""Figure 1. Overview: from the driven wet-electrospinning jet to a calibrated posterior over its parameters."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib.pyplot as plt, cv2
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon, FancyArrowPatch, Ellipse
import figstyle as fs, jetsim, render
from width import measure
from common import manifest, load, FIG

fs.setup()
NAVY, LB, PK, GR = fs.NAVY, fs.LBLUE, fs.PINK, "#8A8A8A"
fig = plt.figure(figsize=(fs.W2, 4.35))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 178); ax.set_ylim(0, 110.5); ax.axis("off")


def box(x, y, w, h, c, z=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.2", fc=c, ec="none", zorder=z))


def arrow(p, q, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=NAVY, connectionstyle=f"arc3,rad={rad}", zorder=5))


def title(x, y, letter, text):
    ax.text(x, y, letter, fontsize=10, fontweight="bold", va="top")
    ax.text(x + 4.2, y - 0.4, text, fontsize=7.5, fontweight="bold", va="top")


def img_ax(rect_mm, im, cmap="gray"):
    a = fig.add_axes([rect_mm[0] / 178, rect_mm[1] / 110.5, rect_mm[2] / 178, rect_mm[3] / 110.5])
    a.imshow(im, cmap=cmap, vmin=np.percentile(im, 1), vmax=np.percentile(im, 99.5)); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    return a


# ---- drawing helpers for the realistic schematics --------------------------------------------------
from matplotlib.colors import to_rgb
from matplotlib.collections import LineCollection


def grad(x, y, w, h, cols, horizontal=True, z=2, alpha=1.0, clip=None):
    """rectangle filled with a multi-stop linear gradient"""
    stops = np.array([to_rgb(c) for c in cols]); s = np.linspace(0, len(cols) - 1, 96)
    g = np.stack([np.interp(s, np.arange(len(cols)), stops[:, k]) for k in range(3)], 1)
    arr = g[None, :, :] if horizontal else g[:, None, :]
    im = ax.imshow(arr, extent=(x, x + w, y, y + h), aspect="auto", zorder=z, interpolation="bicubic", alpha=alpha, origin="lower")
    if clip is not None:
        clip.set_transform(ax.transData); im.set_clip_path(clip)
    return im


def wire(pts, c, z=3, lw=0.6):
    p = np.array(pts, float); ax.plot(p[:, 0], p[:, 1], color=c, lw=lw, zorder=z, solid_joinstyle="round", solid_capstyle="round")


def generator(x, y, w, h, n_saw, trace, label, label_x):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.7", fc="#E9EEF4", ec=NAVY, lw=0.5, zorder=4))
    sx, sy, sw, sh = x + 0.7, y + 0.8, w - 2.9, h - 1.6
    ax.add_patch(Rectangle((sx, sy), sw, sh, fc="#16263F", ec="none", zorder=5))
    s = np.linspace(0, 1, 600)
    ax.plot(sx + 0.4 + (sw - 0.8) * s, sy + 0.7 + (sh - 1.4) * ((n_saw * s) % 1), color=trace, lw=0.6, zorder=6)
    for k in range(2):
        ax.add_patch(Circle((x + w - 1.1, y + h * (0.32 + 0.36 * k)), 0.55, fc="#9AA7B8", ec=NAVY, lw=0.3, zorder=5))
    ax.text(label_x, y - 1.9, label, ha="center", va="center", fontsize=6.3, color=NAVY, zorder=6)


FIB = "#B8462F"
# ---- a: experiment ---------------------------------------------------------------------------------
title(2, 109, "a", "Driven wet electrospinning")
box(2, 56, 54, 47, LB)
cx = 27.0
# syringe with PVP solution
ax.add_patch(Rectangle((cx - 0.55, 100.6), 1.1, 2.0, fc="#C9D3DF", ec=NAVY, lw=0.4, zorder=4))                 # plunger rod
ax.add_patch(Rectangle((cx - 2.6, 95.8), 5.2, 5.2, fc="white", ec="none", alpha=0.75, zorder=3))                # barrel glass
ax.add_patch(Rectangle((cx - 2.6, 95.8), 5.2, 3.9, fc="#F4E2AE", ec="none", zorder=4))                          # solution
ax.add_patch(Rectangle((cx - 2.6, 99.7), 5.2, 0.9, fc="#3B3B3B", ec="none", zorder=5))                          # stopper
ax.add_patch(Rectangle((cx - 2.6, 95.8), 5.2, 5.2, fc="none", ec=NAVY, lw=0.5, zorder=6))
ax.plot([cx - 3.7, cx + 3.7], [101.0, 101.0], color=NAVY, lw=0.9, zorder=6)                                     # flange
ax.plot([cx - 1.9, cx - 1.9], [96.2, 99.3], color="white", lw=0.8, alpha=0.8, zorder=5)                         # glass highlight
for yy_ in np.arange(96.4, 99.5, 0.75):
    ax.plot([cx + 1.5, cx + 2.6], [yy_, yy_], color=NAVY, lw=0.3, zorder=6)
ax.add_patch(Polygon([[cx - 2.6, 95.8], [cx + 2.6, 95.8], [cx + 0.9, 94.7], [cx - 0.9, 94.7]], fc="#C9D3DF", ec=NAVY, lw=0.4, zorder=5))
grad(cx - 0.45, 91.3, 0.9, 3.4, ["#6B7A8F", "#E6ECF2", "#6B7A8F"], z=5)                                         # needle
ax.add_patch(Polygon([[cx - 0.45, 91.3], [cx + 0.45, 91.3], [cx, 90.3]], fc="#F4E2AE", ec=FIB, lw=0.3, zorder=6))  # Taylor cone
ax.text(cx + 4.4, 98.6, "PVP\nsolution", fontsize=6.3, va="center", ha="left", color=NAVY, linespacing=1.05)
# high voltage
ax.add_patch(FancyBboxPatch((15.3, 91.4), 7.4, 3.6, boxstyle="round,pad=0,rounding_size=0.6", fc="white", ec=NAVY, lw=0.5, zorder=4))
ax.text(19.0, 93.2, "10 kV", ha="center", va="center", fontsize=6.3, color=NAVY, zorder=5)
wire([(22.7, 93.2), (cx - 0.45, 93.2)], "#C0392B", z=4)
# focusing electrode (cut-away cylinder)
ax.add_patch(Rectangle((cx - 5.5, 85.3), 11, 3.5, fc="#9AA7B8", ec="none", alpha=0.28, zorder=2))
for sx_ in (cx - 5.5, cx + 4.4):
    grad(sx_, 85.3, 1.1, 3.5, ["#5F6E83", "#DDE4EC", "#5F6E83"], z=6)
for yy_ in (88.8, 85.3):
    ax.add_patch(Ellipse((cx, yy_), 11, 1.7, fc="none", ec="#5F6E83", lw=0.6, zorder=6))
ax.text(cx + 7.2, 87.3, "focusing\nelectrode", fontsize=6.3, va="center", ha="left", color=NAVY, linespacing=1.05)
# plate pair 2 (fast, behind and in front of the jet)
ax.add_patch(Rectangle((cx - 6.2, 69.4), 14.0, 12.8, fc="#E0A93B", ec="#B5821A", lw=0.5, alpha=0.55, zorder=2))
ax.add_patch(Rectangle((cx - 7.8, 67.8), 14.0, 12.8, fc="#E0A93B", ec="#B5821A", lw=0.6, alpha=0.16, zorder=7))
ax.add_patch(Rectangle((cx - 7.8, 67.8), 14.0, 12.8, fc="none", ec="#B5821A", lw=0.6, ls=(0, (3, 2)), zorder=7))
# plate pair 1 (slow, left and right of the jet)
for sx_ in (cx - 14.2, cx + 12.6):
    grad(sx_, 68.0, 1.6, 14.0, ["#28516E", "#7FAFCD", "#28516E"], z=6)
ax.text(cx + 15.6, 75.0, "plate\npairs", fontsize=6.3, va="center", ha="left", color=NAVY, linespacing=1.05)
# jet: straight segment, then a whipping spiral of growing radius (back half drawn faint)
ax.plot([cx, cx], [90.3, 85.0], color=FIB, lw=0.7, zorder=5)
tw = np.linspace(0, 1, 900); thw = 2 * np.pi * 5.2 * tw ** 0.85; Aw = 5.6 * tw ** 1.15
xw, yw, zw = cx + Aw * np.cos(thw), 85.0 - 20.2 * tw, np.sin(thw)
seg = np.stack([np.c_[xw[:-1], yw[:-1]], np.c_[xw[1:], yw[1:]]], 1); front = zw[:-1] > 0
ax.add_collection(LineCollection(seg[~front], colors=FIB, linewidths=0.55, alpha=0.38, zorder=4))
ax.add_collection(LineCollection(seg[front], colors=FIB, linewidths=0.8, zorder=5, capstyle="round"))
# hexane bath in a glass dish, with the collected mat
grad(7.6, 58.7, 38.8, 6.0, ["#9CCFEA", "#DDF0FA"], horizontal=False, z=3)
ax.plot([7.2, 7.2, 46.8, 46.8], [66.6, 58.4, 58.4, 66.6], color="#7FA6BF", lw=1.3, zorder=6, solid_joinstyle="round", solid_capstyle="round")
ax.plot([7.9, 46.1], [64.7, 64.7], color="#5E9CBF", lw=0.5, zorder=6)
ax.plot([8.6, 8.6], [59.4, 63.8], color="white", lw=0.7, alpha=0.9, zorder=6)
rm = np.random.default_rng(3)
for k in range(26):
    n_ = 60; ang = np.cumsum(rm.normal(0, 0.55, n_)) + rm.uniform(0, 2 * np.pi)
    px_ = cx + rm.uniform(-5.5, 5.5) + np.cumsum(np.cos(ang)) * 0.16; py_ = 64.3 + rm.uniform(-0.55, 0.5) + np.cumsum(np.sin(ang)) * 0.035
    py_ = 64.3 + 0.55 * np.tanh((py_ - 64.3) / 0.55); px_ = cx + 8.0 * np.tanh((px_ - cx) / 8.0)
    ax.plot(px_, py_, color=FIB, lw=0.4, alpha=0.9, zorder=7)
ax.text(9.6, 60.7, "hexane bath", fontsize=6.3, va="center", ha="left", color=NAVY, zorder=7)
ax.text(45.2, 60.7, "fiber mat", fontsize=6.3, va="center", ha="right", color=NAVY, zorder=7)
wire([(35.6, 61.5), (cx + 4.6, 63.5)], NAVY, z=7, lw=0.4)
wire([(46.8, 60.0), (51.0, 60.0), (51.0, 58.9)], NAVY, z=4, lw=0.5)                                              # ground
for k, hw in enumerate((1.5, 1.0, 0.5)):
    ax.plot([51.0 - hw, 51.0 + hw], [58.9 - 0.55 * k] * 2, color=NAVY, lw=0.5, zorder=4)
# signal generators and their leads
generator(3.4, 96.4, 10.4, 5.6, 2, "#7FC4EE", "100 Hz", 9.6)
generator(43.6, 96.4, 10.9, 5.6, 9, "#F2C55C", r"$f_\mathrm{ratio}\times$100 Hz", 46.6)
wire([(4.3, 96.4), (4.3, 75.0), (cx - 14.2, 75.0)], "#3A6B8C", z=4)
wire([(54.0, 96.4), (54.9, 95.4), (54.9, 83.4), (cx + 6.6, 83.4), (cx + 6.6, 82.2)], "#C08A1C", z=4)

# ---- b: physics of lay-down ---------------------------------------------------------------------------
title(60, 109, "b", "Lay-down physics")
box(60, 56, 56, 47, LB)


def top_view(ratio, Hh=400, Ww=920, rc=147.0, d0=26.0, seed=0):
    """SEM-like top view of one fiber laid at lay-down/jet speed ratio u/V (simulator kinematics, drawn so that later
    parts of the fiber lie over earlier parts)."""
    r = np.random.default_rng(seed)
    ds = 0.5; s = np.arange(-900, 2600, ds) / max(ratio, 0.2)            # time, with V = 1
    a = rc * max(0.0, 1 - ratio)
    c = np.c_[ratio * s + a * np.cos(s / rc), Hh / 2 + a * np.sin(s / rc)]
    c[:, 0] += 60 - c[np.argmin(np.abs(s)), 0] * 0
    w = d0 * min(1.0, 1 / ratio) ** 0.5
    img = np.full((Hh, Ww), 16, np.float32)
    pts = np.round(c * 16).astype(np.int32); step = 40; ov = int(2.2 * w / ds)
    tex = cv2.GaussianBlur(r.normal(0, 1, (Hh, Ww)).astype(np.float32), (0, 0), 2.2); tex /= tex.std()
    def mask(i0, i1):
        m_ = np.zeros((Hh, Ww), np.uint8); i0, i1 = max(i0, 0), min(i1, len(pts))
        if i1 - i0 > 1:
            cv2.polylines(m_, [np.ascontiguousarray(pts[i0:i1:4]).reshape(-1, 1, 2)], False, 1, thickness=int(round(w)), lineType=cv2.LINE_AA, shift=4)
        return m_
    for i0 in range(0, len(pts), step * 8):
        i1 = i0 + step * 8
        core = mask(i0 - ov, i1 + 1)
        if core.sum() == 0: continue
        ext = mask(i0 - 3 * ov, i1 + 2 * ov)
        sh = cv2.GaussianBlur(mask(i0, i1 + 1).astype(np.float32), (0, 0), 0.45 * w)
        img *= (1 - 0.55 * np.clip(sh, 0, 1))
        dt = cv2.distanceTransform(ext, cv2.DIST_L2, 3)
        prof = 105 * (1 + 0.85 * np.exp(-dt / (0.16 * w))) * (1 + 0.05 * tex)
        mb = core.astype(bool); img[mb] = prof[mb]
    img = cv2.GaussianBlur(img, (0, 0), 1.1)
    img += r.normal(0, 1, img.shape).astype(np.float32) * 4.0 * np.sqrt(np.clip(img, 5, None) / 120)
    return np.clip(img, 0, 255)


ax.text(68.6, 100.9, "side view", ha="center", va="center", fontsize=6.2, color=GR)
ax.text(87.9, 100.9, "top view", ha="center", va="center", fontsize=6.2, color=GR)
regimes = [(0.25, "coiling"), (0.8, "meandering"), (1.6, "drawn straight")]
for k, (ratio, lab) in enumerate(regimes):
    yc = 94.0 - 11.7 * k; ys = yc - 3.6; xs = 66.4
    # moving surface and speed arrows
    grad(62.3, ys - 0.8, 12.7, 0.8, ["#DDE4EC", "#8794A6"], horizontal=False, z=3)
    Lu = {0.25: 2.6, 0.8: 5.6, 1.6: 9.4}[ratio]
    ax.add_patch(FancyArrowPatch((63.0, ys - 2.0), (63.0 + Lu, ys - 2.0), arrowstyle="-|>", mutation_scale=4.5, lw=0.6, color=NAVY, zorder=5, shrinkA=0, shrinkB=0))
    ax.text(63.0 + Lu + 0.7, ys - 2.0, "$u$", fontsize=6.3, va="center", ha="left", color=NAVY)
    ax.add_patch(FancyArrowPatch((64.5, yc + 4.8), (64.5, yc + 1.0), arrowstyle="-|>", mutation_scale=4.5, lw=0.6, color=NAVY, zorder=5, shrinkA=0, shrinkB=0))
    ax.text(63.9, yc + 3.1, "$V$", fontsize=6.3, va="center", ha="right", color=NAVY)
    # the thread meeting the surface
    if ratio < 0.5:      # coil stack
        ph = np.linspace(0, 2 * np.pi * 3.2, 400); hy = ys + 0.25 + 2.5 * (1 - ph / ph[-1])
        ax.plot([xs, xs], [yc + 5.0, ys + 2.75], color=FIB, lw=0.9, zorder=5, solid_capstyle="round")
        hx = xs + 1.25 * np.sin(ph) * np.minimum(1, ph / 1.5); zz_ = np.cos(ph)
        sg = np.stack([np.c_[hx[:-1], hy[:-1]], np.c_[hx[1:], hy[1:]]], 1)
        ax.add_collection(LineCollection(sg[zz_[:-1] < 0], colors=FIB, linewidths=0.6, alpha=0.45, zorder=4))
        ax.add_collection(LineCollection(sg[zz_[:-1] >= 0], colors=FIB, linewidths=0.9, zorder=5, capstyle="round"))
        tx = np.linspace(xs + 0.6, 74.7, 200); ax.plot(tx, ys + 0.3 + 0.22 * np.abs(np.sin((tx - xs) * 4.2)), color=FIB, lw=0.9, zorder=5)
    elif ratio < 1:      # heel that swings: meander
        q = np.linspace(0, 1, 200)
        hx = xs + 2.6 * q ** 2.2 - 0.9 * np.sin(np.pi * q) * (1 - q); hy = (yc + 5.0) + (ys + 0.3 - yc - 5.0) * (1 - (1 - q) ** 1.6)
        ax.plot(hx, hy, color=FIB, lw=0.9, zorder=5, solid_capstyle="round")
        tx = np.linspace(hx[-1], 74.7, 200); ax.plot(tx, ys + 0.3 + 0.12 * (1 - np.cos((tx - hx[-1]) * 3.2)), color=FIB, lw=0.9, zorder=5)
    else:                # dragged catenary: drawn straight
        q = np.linspace(0, 1, 200)
        hx = xs + 6.2 * q ** 2.6; hy = (yc + 5.0) + (ys + 0.22 - yc - 5.0) * (1 - (1 - q) ** 1.25)
        ax.plot(hx, hy, color=FIB, lw=0.75, zorder=5, solid_capstyle="round")
        ax.plot([hx[-1], 74.7], [ys + 0.22] * 2, color=FIB, lw=0.7, zorder=5)
    img_ax((76.6, yc - 4.8, 22.6, 9.6), top_view(ratio, seed=k))
    ax.text(100.4, yc + 1.5, lab, fontsize=6.5, va="center", color=NAVY)
    ax.text(100.4, yc - 2.1, rf"$u/V$ = {ratio}", fontsize=6.3, va="center", color=GR)
ax.text(62.3, 57.3, r"$u$: lay-down speed   $V$: jet speed" "\n" r"plate drive adds $\dot D \propto f^{-1}$ along its axis", fontsize=6.3, color=NAVY, va="bottom")
ax.set_xlim(0, 178); ax.set_ylim(0, 110.5)

# ---- c: simulator + renderer ------------------------------------------------------------------------
title(120, 109, "c", "Simulate and render")
box(120, 56, 56, 47, LB)
th = jetsim.sample_prior(1, np.random.default_rng(11))[0]
th[jetsim.NAMES.index("logd0")] = 0.9; th[jetsim.NAMES.index("logcov")] = 0.1; th[jetsim.NAMES.index("pthin")] = 0.4
fib = jetsim.simulate_fibers(th, 10, np.random.default_rng(2))
NZ = dict(rim=0.75, rim_frac=0.16, blur=0.9, deep_blur=1.6, deep_dim=0.6, gamma=1.0, pore=0.0, pore_um=1.0, noise=6.0,
          texture=0.08, background=14.0, shadow=0.4, illum=0.1, depth_gain=100.0)
syn = render.render(fib, 1.0, nz=NZ, rng=np.random.default_rng(1))
syn4 = render.render(fib, 0.25, nz=NZ, rng=np.random.default_rng(1))
# lay-down paths (before rendering)
ta = fig.add_axes([123 / 178, 86.2 / 110.5, 16.6 / 178, 14.3 / 110.5])
for f in fib[::2]:
    ta.plot(f["xy"][:, 0], f["xy"][:, 1], color=FIB if not f.get("thin", False) else "#D99A8A", lw=0.25)
ta.set_xlim(-512, 512); ta.set_ylim(442, -442); ta.set_xticks([]); ta.set_yticks([]); ta.set_facecolor("white")
for s in ta.spines.values():
    s.set_visible(True); s.set_linewidth(0.5); s.set_color(NAVY)
ax.text(142, 97.6, r"$\theta$ ~ prior", fontsize=6.5, color=NAVY, va="center")
ax.text(142, 94.2, "19 parameters", fontsize=6.5, color=NAVY, va="center")
ax.text(142, 89.0, "lay-down paths", fontsize=6.3, color=GR, va="center")
arrow((131.3, 85.6), (131.3, 83.0))
ax.text(133.2, 84.3, "render", fontsize=6.3, color=GR, va="center")


def sem_tile(rect, im, label=None, bar_um=None, px=None):
    a = img_ax(rect, im)
    Hh, Ww = im.shape[:2]
    if label:
        a.text(0.035, 0.955, label, transform=a.transAxes, fontsize=6.3, color="white", va="top", ha="left",
               bbox=dict(boxstyle="square,pad=0.18", fc="black", ec="none", alpha=0.55))
    if bar_um:
        L = bar_um / px; x1 = Ww * 0.955; yb = Hh * 0.93
        bw = max(L, Ww * 0.30) + Ww * 0.04
        a.add_patch(Rectangle((x1 + Ww * 0.02 - bw, yb - Hh * 0.185), bw, Hh * 0.225, fc="black", ec="none", alpha=0.55, zorder=3))
        a.plot([x1 - L, x1], [yb, yb], color="white", lw=1.4, solid_capstyle="butt", zorder=4)
        a.text(x1 - L / 2, yb - Hh * 0.035, f"{bar_um} µm", color="white", fontsize=6, ha="center", va="bottom", zorder=4)
    a.set_xlim(0, Ww); a.set_ylim(Hh, 0)
    return a


CR = (600, 700)                                   # rows, columns shown in every tile
sem_tile((122.3, 60.0, 25.6, 21.9), syn[:CR[0], :CR[1]], "250×", 200, 1.0)
sem_tile((148.6, 60.0, 25.6, 21.9), syn4[:CR[0], :CR[1]], "1000×", 50, 0.25)

# ---- d: real micrographs: one field at the four magnifications ----------------------------------------
title(2, 52, "d", "73 calibrated micrographs")
box(2, 2, 54, 44, "#FCE4E0")
m = manifest()
zoom = [("1_019.tif", 1.0, "250×", 200), ("1_020.tif", 0.5, "500×", 100), ("1_021.tif", 0.25, "1000×", 50), ("1_022.tif", 0.1, "2500×", 20)]  # control, field 3
for k, (f_, px_, lab_, bar_) in enumerate(zoom):
    im = load("control", f_)[:CR[0], :CR[1]]
    sem_tile((4.0 + 25.3 * (k % 2), 26.0 - 17.6 * (k // 2), 24.7, 21.2 * 0.8), im[:int(CR[0] * 0.8)], lab_, bar_, px_)
ax.text(29, 5.0, "12 fields, each imaged at up to four magnifications", ha="center", va="center", fontsize=6.3, color=NAVY)

# ---- e: measurement operator, applied to a micrograph and to a simulation -------------------------------
title(60, 52, "e", "Same measurement on both")
box(60, 2, 56, 44, LB)


def overlay(a, M, pxs, seed=0):
    k = (M[:, 0] >= 5) & (M[:, 2] < CR[1]) & (M[:, 3] < CR[0])
    sel = np.random.default_rng(seed).choice(np.nonzero(k)[0], min(1500, int(k.sum())), replace=False)
    for j in sel:
        w, thh, x, y = M[j, :4]; nx, ny = -np.sin(thh), np.cos(thh)
        a.plot([x - nx * w / 2, x + nx * w / 2], [y - ny * w / 2, y + ny * w / 2], lw=0.3, color="#3A9BD9" if w * pxs < 5 else "#E0743B")
    a.set_xlim(0, CR[1]); a.set_ylim(CR[0], 0)


# control field 2 at 1000x (r10/1_003.tif carries the measurement overlay in Figure 2a of the image-analysis paper, so it is not reused)
im = load("control", "1_009.tif")
a1 = sem_tile((62.2, 14.2, 25.6, 21.9), im[:CR[0], :CR[1]]); overlay(a1, measure(im), 0.25)
a2 = sem_tile((88.4, 14.2, 25.6, 21.9), syn4[:CR[0], :CR[1]]); overlay(a2, measure(syn4), 0.25)
ax.text(75.0, 38.3, "micrograph", ha="center", va="center", fontsize=6.5, color=NAVY)
ax.text(101.2, 38.3, "simulation", ha="center", va="center", fontsize=6.5, color=NAVY)
ax.plot([63.0, 66.0], [10.4, 10.4], color="#3A9BD9", lw=1.2); ax.text(67.0, 10.4, "widths < 5 µm", fontsize=6.3, va="center", color=NAVY)
ax.plot([88.4, 91.4], [10.4, 10.4], color="#E0743B", lw=1.2); ax.text(92.4, 10.4, "widths ≥ 5 µm", fontsize=6.3, va="center", color=NAVY)
ax.text(88.0, 5.6, "width, orientation, coherence, density", ha="center", va="center", fontsize=6.3, color=GR)

# ---- f: posterior and checks ----------------------------------------------------------------------------
title(120, 52, "f", r"Posterior $p(\theta\,|\,x)$ and checks")
box(120, 2, 56, 44, PK)
import pandas as pd
from scipy.stats import gaussian_kde
from common import RES
_S = np.load(os.path.join(RES, "real_posterior_v2.npz"))["samples"]; _m = pd.read_csv(os.path.join(RES, "real_fields.csv"))
_i = _m.index[(_m.condition == "r10") & (_m.field == 1) & (_m.variant == 0)][0]
i0_, i1_ = jetsim.NAMES.index("logd0"), jetsim.NAMES.index("logV")
xx = _S[_i][:, i0_]; yy = _S[_i][:, i1_]
pa = fig.add_axes([130.5 / 178, 13.5 / 110.5, 19.5 / 178, 25.5 / 110.5])
gx, gy = np.meshgrid(np.linspace(jetsim.LO[i0_], jetsim.HI[i0_], 90), np.linspace(jetsim.LO[i1_], jetsim.HI[i1_], 90))
kd = gaussian_kde(np.vstack([xx, yy]), bw_method=0.22)
Z = kd(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
zs = np.sort(Z.ravel())[::-1]; cs = np.cumsum(zs) / zs.sum()
lv = [zs[np.searchsorted(cs, q)] for q in (0.9, 0.5, 0.2)]
pa.contourf(gx, gy, Z, levels=lv + [Z.max() * 1.01], colors=["#C9DDEF", "#7FAFD6", "#2D5F96"])
pa.contour(gx, gy, Z, levels=lv, colors=NAVY, linewidths=0.4)
pa.set_facecolor("white")
pa.set_xticks(np.log10([3, 10, 30]), ["3", "10", "30"]); pa.set_yticks([-1, 0], ["0.1", "1"])
pa.tick_params(labelsize=6, length=2, width=0.5, colors=NAVY, pad=1.5)
pa.set_xlabel("$d_0$ (µm)", fontsize=6.3, labelpad=1, color=NAVY); pa.set_ylabel("$V$ (m s$^{-1}$)", fontsize=6.3, labelpad=1, color=NAVY)
for s in pa.spines.values():
    s.set_visible(True); s.set_linewidth(0.5); s.set_color(NAVY)
ax.text(140.2, 41.3, "one real field ($f_\\mathrm{ratio}$ = 10)", ha="center", va="center", fontsize=6.3, color=NAVY)
for k, lab in enumerate(["calibration", "identifiability", "predictive checks", "imaging design"]):
    yk = 34.5 - 6.6 * k
    ax.plot([153.6, 154.5, 156.2], [yk, yk - 0.9, yk + 1.1], color=NAVY, lw=0.9, solid_capstyle="round", solid_joinstyle="round")
    ax.text(157.6, yk, lab, fontsize=6.4, va="center", color=NAVY)

# ---- arrows ------------------------------------------------------------------------------------------
arrow((56.5, 79), (59.5, 79)); arrow((116.5, 79), (119.5, 79))
arrow((56.5, 24), (59.5, 24)); arrow((116.5, 24), (119.5, 24))
ax.plot([148, 148, 108], [55.5, 54.2, 54.2], color=NAVY, lw=0.9, zorder=5)
arrow((108, 54.2), (108, 46.6))
ax.text(150, 53.6, "same operator", fontsize=6.3, color=NAVY, va="center", ha="left")
fs.save(fig, "Fig1_overview", FIG)
print("ok")

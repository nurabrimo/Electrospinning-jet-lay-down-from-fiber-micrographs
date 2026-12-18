"""Measurement-based summary statistics of one micrograph (from guarded edge-pair output)."""
import numpy as np

WBINS = np.linspace(np.log10(0.15), np.log10(150.0), 25)     # 24 log10-width bins (um)
NTIER = 4
TIER_PX = [1.0, 0.5, 0.25, 0.1]                               # nominal 250x, 500x, 1000x, 2500x
CONDS = ["control", "r1", "r10", "r100", "r1000"]
FRATIO = {"control": 0, "r1": 1, "r10": 10, "r100": 100, "r1000": 1000}


def _wmean(w, v):
    return float(np.sum(w * v) / np.sum(w)) if np.sum(w) > 0 else 0.0


def image_summary(M, px, shape=(884, 1024)):
    """M: measure() output. Returns 37 numbers."""
    H, W = shape
    out = np.zeros(37, np.float32)
    if len(M) == 0:
        out[24] = -6
        return out
    k = (M[:, 0] >= 5) & (M[:, 0] <= 160)
    M = M[k]
    if len(M) < 10:
        out[24] = -6
        return out
    wum, th, x, y, wt = M[:, 0] * px, M[:, 1], M[:, 2], M[:, 3], M[:, 5] * px
    lw = np.log10(wum)
    h, _ = np.histogram(lw, WBINS, weights=wt)
    out[:24] = h / h.sum()
    out[24] = np.log10(wt.sum() / (H * W * px * px))                 # accepted length per area (1/um)
    c2, s2, c4, s4 = np.cos(2 * th), np.sin(2 * th), np.cos(4 * th), np.sin(4 * th)
    out[25:29] = [_wmean(wt, c2), _wmean(wt, s2), _wmean(wt, c4), _wmean(wt, s4)]
    o = np.argsort(lw); cw = np.cumsum(wt[o]) / wt.sum()
    med = lw[o][np.searchsorted(cw, 0.5)]
    lo, hi = lw <= med, lw > med
    out[29:33] = [_wmean(wt[lo], c2[lo]), _wmean(wt[lo], s2[lo]), _wmean(wt[hi], c2[hi]), _wmean(wt[hi], s2[hi])]
    # orientational coherence at three window sizes: mean local order parameter
    for j, nw in enumerate([8, 4, 2]):
        gx = np.clip((x / W * nw).astype(int), 0, nw - 1); gy = np.clip((y / H * nw).astype(int), 0, nw - 1)
        g = gx * nw + gy
        sw = np.bincount(g, wt, nw * nw)
        cc = np.bincount(g, wt * c2, nw * nw); ss = np.bincount(g, wt * s2, nw * nw)
        ok = sw > 0
        out[33 + j] = _wmean(sw[ok], np.hypot(cc[ok], ss[ok]) / sw[ok])
    gx = np.clip((x / W * 4).astype(int), 0, 3); gy = np.clip((y / H * 4).astype(int), 0, 3)
    meds = [np.median(lw[(gx * 4 + gy) == i]) for i in range(16) if np.sum((gx * 4 + gy) == i) > 20]
    out[36] = float(np.std(meds)) if len(meds) > 2 else 0.0
    return out


def field_vector(tier_summaries, tier_px, condition):
    """tier_summaries: list of 4 arrays or None (missing tier). Returns flat x: 4*(37+1+1) + 5 one-hot."""
    parts = []
    for s, p in zip(tier_summaries, tier_px):
        if s is None:
            parts.append(np.zeros(39, np.float32))
        else:
            parts.append(np.r_[s, np.log10(p), 1.0].astype(np.float32))
    oh = np.zeros(5, np.float32); oh[CONDS.index(condition)] = 1
    return np.concatenate(parts + [oh])

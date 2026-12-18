"""Guarded edge-pair (stroke-width) fiber width / orientation measurement on an image pyramid.

Implements Methods 4.2 of the companion image-analysis paper: Canny edges with noise-tied
thresholds; a ray from each edge pixel along the gradient until an antiparallel edge (within 30 deg);
5-10 level-pixel band per pyramid level (3-10 at level 0; <5 px excluded downstream);
guards: (i) stroke midpoint >= 8% brighter than both outside regions, (ii) outside regions similar
(< 0.4 x stroke contrast), (iii) continuity: >= 4 of 6 segments spanning 3 widths along the axis
hold another pair within 0.75 w of the axis agreeing within 20% in width and 15 deg in orientation.
Widths corrected by -0.4 level px. Each measurement carries a length weight of half a level pixel.
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.feature import canny

BAND_LO, BAND_HI, FINE_LO = 5.0, 10.0, 3.0
COLS = ["width_px", "theta", "x", "y", "level", "len_px"]


def noise_sigma(img):
    lap = cv2.Laplacian(img, cv2.CV_32F, ksize=1)
    return 1.4826 * np.median(np.abs(lap - np.median(lap))) / np.sqrt(20.0)


def _sample(a, x, y):
    H, W = a.shape
    return a[np.clip(np.rint(y).astype(int), 0, H - 1), np.clip(np.rint(x).astype(int), 0, W - 1)]


def _continuity(w, th, x, y, need=4, nseg=6):
    if len(w) == 0:
        return np.zeros(0, bool)
    t = cKDTree(np.c_[x, y])
    M = t.sparse_distance_matrix(t, 1.6 * BAND_HI, output_type="coo_matrix")
    i, j = M.row, M.col
    k = i != j
    i, j = i[k], j[k]
    ax, ay = np.cos(th[i]), np.sin(th[i])
    dx, dy = x[j] - x[i], y[j] - y[i]
    along = dx * ax + dy * ay
    perp = np.abs(-dx * ay + dy * ax)
    dth = np.abs(((th[j] - th[i]) + np.pi / 2) % np.pi - np.pi / 2)
    ok = (np.abs(along) <= 1.5 * w[i]) & (perp <= 0.75 * w[i]) & (np.abs(w[j] / w[i] - 1) <= 0.2) & (dth <= np.deg2rad(15))
    seg = np.clip(((along + 1.5 * w[i]) / (3 * w[i]) * nseg).astype(int), 0, nseg - 1)
    bits = np.zeros(len(w), np.int64)
    np.bitwise_or.at(bits, i[ok], (1 << seg[ok]).astype(np.int64))
    cnt = np.zeros(len(w), int)
    for b in range(nseg):
        cnt += (bits >> b) & 1
    return cnt >= need


def _level(img, sigma, band, max_len, k_noise=4.0, frac_hi=0.35, sym=0.4, min_contrast=0.08, continuity=True):
    g = cv2.GaussianBlur(img, (0, 0), sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    mag = np.hypot(gx, gy) + 1e-6
    sg = noise_sigma(img) / (np.sqrt(8 * np.pi) * sigma ** 2)
    hi = max(frac_hi * np.percentile(mag, 99.0), k_noise * sg)
    e = canny(img, sigma=sigma, low_threshold=0.5 * hi * 8.0, high_threshold=hi * 8.0)
    ys, xs = np.nonzero(e)
    empty = np.zeros((0, 4), np.float32)
    if len(ys) == 0:
        return empty
    ux, uy = gx[ys, xs] / mag[ys, xs], gy[ys, xs] / mag[ys, xs]
    H, W = img.shape
    alive = np.ones(len(ys), bool)
    width = np.full(len(ys), np.nan, np.float32)
    for k in range(2, int(max_len) + 1):
        idx = np.nonzero(alive)[0]
        if len(idx) == 0:
            break
        px = np.rint(xs[idx] + k * ux[idx]).astype(int)
        py = np.rint(ys[idx] + k * uy[idx]).astype(int)
        inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        alive[idx[~inside]] = False
        idx, px, py = idx[inside], px[inside], py[inside]
        hit = e[py, px]
        if hit.any():
            h_i, hx, hy = idx[hit], px[hit], py[hit]
            dot = ux[h_i] * gx[hy, hx] / mag[hy, hx] + uy[h_i] * gy[hy, hx] / mag[hy, hx]
            okk = dot < -0.866
            width[h_i[okk]] = np.hypot(hx[okk] - xs[h_i[okk]], hy[okk] - ys[h_i[okk]])
            alive[h_i] = False
    keep = np.isfinite(width) & (width >= band[0]) & (width < band[1])
    if not keep.any():
        return empty
    w, x0, y0, vx, vy = width[keep], xs[keep], ys[keep], ux[keep], uy[keep]
    off = np.maximum(2.0, 0.35 * w)
    mid = _sample(g, x0 + 0.5 * w * vx, y0 + 0.5 * w * vy)
    o1 = _sample(g, x0 - off * vx, y0 - off * vy)
    o2 = _sample(g, x0 + (w + off) * vx, y0 + (w + off) * vy)
    contrast = mid - np.maximum(o1, o2)
    good = (contrast > min_contrast * mid) & (np.abs(o1 - o2) < sym * (mid - np.minimum(o1, o2)))
    theta = (np.arctan2(vy, vx) + np.pi / 2) % np.pi
    out = np.stack([w - 0.4, theta, x0 + 0.5 * w * vx, y0 + 0.5 * w * vy], 1)[good]
    if continuity and len(out):
        out = out[_continuity(out[:, 0], out[:, 1], out[:, 2], out[:, 3])]
    return out.astype(np.float32)


def measure(img, n_levels=5, sigma=1.0, **kw):
    """img: float32 2-D array. Returns (n, 6) array with columns COLS (widths in original pixels)."""
    rows = []
    for L in range(n_levels):
        s = 2 ** L
        if img.shape[0] / s < 40:
            break
        im = img if s == 1 else cv2.resize(img, (img.shape[1] // s, img.shape[0] // s), interpolation=cv2.INTER_AREA)
        band = (FINE_LO if L == 0 else BAND_LO, BAND_HI)
        r = _level(im, sigma, band, max_len=BAND_HI + 2, **kw)
        if len(r):
            rows.append(np.column_stack([r[:, 0] * s, r[:, 1], r[:, 2] * s, r[:, 3] * s,
                                         np.full(len(r), L, np.float32), np.full(len(r), 0.5 * s, np.float32)]))
    return np.vstack(rows) if rows else np.zeros((0, 6), np.float32)

"""Render a simulated mat (list of fibers in um) as a secondary-electron-like SEM image at a given
pixel size and field centre. Fibers are drawn deepest first; each has depth-dependent brightness, a bright
edge rim, optional surface texture, and casts a soft shadow on what lies below. Imaging nuisance
(rim strength, texture, blur, noise, illumination) is randomized per call (domain randomization)."""
import cv2
import numpy as np

H_IMG, W_IMG = 884, 1024


def imaging_nuisance(rng):
    return dict(rim=rng.uniform(0.1, 1.2), rim_frac=rng.uniform(0.08, 0.25), blur=rng.uniform(0.5, 2.0),
                deep_blur=rng.uniform(0.0, 3.0), deep_dim=rng.uniform(0.3, 0.9), gamma=rng.uniform(0.75, 1.35),
                pore=rng.uniform(0.03, 0.25) if rng.random() < 0.6 else 0.0, pore_um=rng.uniform(0.3, 1.5),
                noise=rng.uniform(3, 14), texture=rng.uniform(0, 0.2) if rng.random() < 0.6 else 0.0,
                background=rng.uniform(5, 40), shadow=rng.uniform(0.15, 0.5), illum=rng.uniform(0, 0.25),
                depth_gain=rng.uniform(60, 120))


def render(fibers, px, center=(0.0, 0.0), nz=None, rng=None, shape=(H_IMG, W_IMG)):
    rng = rng or np.random.default_rng()
    nz = nz or imaging_nuisance(rng)
    H, W = shape
    img = np.full(shape, nz["background"], np.float32)
    x0 = center[0] - W * px / 2
    y0 = center[1] - H * px / 2
    n = len(fibers)
    half_done = False
    for i, f in enumerate(fibers):
        if not half_done and i >= n // 2 and n > 3:
            # depth of field: everything laid so far is out of focus and darker
            if nz["deep_blur"] > 0.3:
                img = cv2.GaussianBlur(img, (0, 0), nz["deep_blur"])
            img = nz["background"] + (img - nz["background"]) * nz["deep_dim"]
            half_done = True
        X = (f["xy"][:, 0] - x0) / px
        Y = (f["xy"][:, 1] - y0) / px
        dpx = f["d"] / px
        pad = dpx.max() + 4
        inb = (X > -pad) & (X < W + pad) & (Y > -pad) & (Y < H + pad)
        if inb.sum() < 2:
            continue
        idx = np.nonzero(inb)[0]
        i0, i1 = idx[0], idx[-1] + 1
        X, Y, dpx = X[i0:i1], Y[i0:i1], dpx[i0:i1]
        if dpx.max() < 0.6:
            continue
        bx0 = int(max(np.floor(X.min() - pad), 0)); bx1 = int(min(np.ceil(X.max() + pad), W))
        by0 = int(max(np.floor(Y.min() - pad), 0)); by1 = int(min(np.ceil(Y.max() + pad), H))
        if bx1 - bx0 < 2 or by1 - by0 < 2:
            continue
        m = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
        pts = np.round(np.c_[X - bx0, Y - by0] * 16).astype(np.int32)
        # decimate so that consecutive vertices are >= ~1 px apart, then draw in chunks of similar width
        step = max(1, int(len(pts) / max(np.hypot(*(np.c_[X[-1] - X[0], Y[-1] - Y[0]][0])) * 2, 1)))
        keep = np.r_[np.arange(0, len(pts), max(1, min(step, 8))), len(pts) - 1]
        pts, dk = pts[keep], dpx[keep]
        K = 6
        for s0 in range(0, len(pts) - 1, K):
            seg = pts[s0:s0 + K + 1]
            th = int(max(round(float(dk[s0:s0 + K + 1].mean())), 1))
            cv2.polylines(m, [seg.reshape(-1, 1, 2)], False, 1, thickness=th, lineType=cv2.LINE_8, shift=4)
        if m.sum() == 0:
            continue
        depth = (i + 1) / n
        base = 50 + nz["depth_gain"] * depth + rng.normal(0, 8)
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        wloc = max(float(np.median(dk)), 1.0)
        prof = base * (1 + nz["rim"] * np.exp(-dt / max(nz["rim_frac"] * wloc, 0.8)))
        if nz["texture"] > 0 and wloc > 6:
            t = cv2.GaussianBlur(rng.normal(0, 1, m.shape).astype(np.float32), (0, 0), max(wloc / 12, 1.0))
            prof = prof * (1 + nz["texture"] * t / (t.std() + 1e-6))
        if nz["pore"] > 0 and wloc > 12 and px < 0.6:
            pz = cv2.GaussianBlur(rng.normal(0, 1, m.shape).astype(np.float32), (0, 0), max(nz["pore_um"] / px / 2, 0.8))
            prof = np.where(pz > np.quantile(pz, 1 - nz["pore"]), prof * 0.4, prof)
        sub = img[by0:by1, bx0:bx1]
        sh = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(0.5 * wloc, 2.0))
        sub *= (1 - nz["shadow"] * sh)
        mb = m.astype(bool)
        sub[mb] = prof[mb]
    if nz["illum"] > 0:
        yy, xx = np.mgrid[0:H, 0:W] / max(H, W)
        a = rng.uniform(0, 2 * np.pi)
        img *= (1 + nz["illum"] * (np.cos(a) * (xx - 0.5) + np.sin(a) * (yy - 0.5)))
    img = cv2.GaussianBlur(img, (0, 0), nz["blur"])
    img = img + rng.normal(0, 1, shape).astype(np.float32) * nz["noise"] * np.sqrt(np.clip(img, 5, None) / 120.0)
    img = 255.0 * (np.clip(img, 0, 255) / 255.0) ** nz["gamma"]
    return img.astype(np.float32)

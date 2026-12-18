"""Posterior predictive p-values per summary block, orientation reproduction, held-out 2500x test."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.spatial.distance import jensenshannon
from common import RES

TIER = 39
X = np.load(os.path.join(RES, "real_fields.npz"))["x"][:, :156]
meta = pd.read_csv(os.path.join(RES, "real_fields.csv"))
P = np.load(os.path.join(RES, "real_ppc_v2.npz"))
XP, own, kind = P["xp"], P["owner"], P["kind"]
BL = {"width": range(0, 24), "density": [24], "orientation": range(25, 33), "coherence": [33, 34, 35], "heterogeneity": [36]}


def cols(blk, present):
    return [k * TIER + j for k in range(4) if present[k] for j in BL[blk]]


def axis_S(x, k):
    c, s = x[k * TIER + 25], x[k * TIER + 26]
    return (np.degrees(0.5 * np.arctan2(s, c)) % 180, np.hypot(c, s))


rows = []
for i in meta.index[meta.variant == 0]:
    x = X[i]; present = [True] + [x[k * TIER + 38] > 0.5 for k in range(1, 4)]
    xp = XP[(own == i) & (kind == "post")]
    r = dict(condition=meta.condition[i], field=meta.field[i])
    for b in BL:
        for k in [None, 0, 1, 2, 3]:
            if k is not None and not present[k]:
                continue
            cc = cols(b, present) if k is None else [k * TIER + j for j in BL[b]]
            A = xp[:, cc]; sd = A.std(0) + 0.02 * (np.abs(A).mean() + 1e-3)
            n = len(A); tot = A.sum(0)
            dobs = np.sqrt((((x[cc] - A.mean(0)) / sd) ** 2).sum())
            dsim = np.array([np.sqrt((((A[j] - (tot - A[j]) / (n - 1)) / sd) ** 2).sum()) for j in range(n)])
            r[f"p_{b}" + ("" if k is None else f"_t{k}")] = float(np.mean(dsim >= dobs))
    # orientation at 250x and 1000x: observed vs predictive median axis and S
    for k, nm in [(0, "250"), (2, "1000")]:
        if present[k]:
            ao, so = axis_S(x, k)
            ap = np.array([axis_S(a, k) for a in xp])
            dax = np.abs(((ap[:, 0] - ao) + 90) % 180 - 90)
            r[f"axis_obs_{nm}"], r[f"S_obs_{nm}"] = ao, so
            r[f"S_pred_{nm}"] = float(np.median(ap[:, 1])); r[f"axis_err_{nm}"] = float(np.median(dax))
    # held-out 2500x width distribution
    if present[3]:
        h_obs = x[3 * TIER:3 * TIER + 24] + 1e-9
        js = lambda H: np.array([jensenshannon(h_obs, h + 1e-9) for h in H])
        r["js_heldout"] = float(np.median(js(XP[(own == i) & (kind == "heldout")][:, 3 * TIER:3 * TIER + 24])))
        r["js_prior"] = float(np.median(js(XP[(own == i) & (kind == "prior")][:, 3 * TIER:3 * TIER + 24])))
        r["js_full"] = float(np.median(js(xp[:, 3 * TIER:3 * TIER + 24])))
        r["js_1000x_obs"] = float(jensenshannon(h_obs, x[2 * TIER:2 * TIER + 24] + 1e-9)) if present[2] else np.nan
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "ppc_summary.csv"), index=False)
pd.set_option("display.width", 250)
print(df.round(2).to_string(index=False))

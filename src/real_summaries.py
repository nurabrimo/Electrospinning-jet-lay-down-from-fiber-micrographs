"""Summaries of the 12 real fields, with the identical measurement + summary operator used on simulations.
For a tier with two images in one field, both variants are kept (variant 0 = earliest acquisition)."""
import os, sys, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import manifest, load, RES
from width import measure
from summary import image_summary, field_vector, TIER_PX

m = manifest()
cache = {}
rows, X = [], []
for (c, f), d in m.groupby(["condition", "field"]):
    cands = []
    for p in TIER_PX:
        r = np.abs(np.log(d.px_um / p))
        cands.append(list(d[r < np.log(1.35)].sort_values("time").itertuples()) or [None])
    for v, combo in enumerate(itertools.product(*cands)):
        sums, pxs, files = [], [], []
        for k, im in enumerate(combo):
            if im is None:
                sums.append(None); pxs.append(TIER_PX[k]); files.append("")
                continue
            key = (c, im.file)
            if key not in cache:
                cache[key] = image_summary(measure(load(c, im.file)), im.px_um)
            sums.append(cache[key]); pxs.append(im.px_um); files.append(im.file)
        X.append(field_vector(sums, pxs, c))
        rows.append(dict(condition=c, field=f, variant=v, files=";".join(files)))
os.makedirs(RES, exist_ok=True)
np.savez_compressed(os.path.join(RES, "real_fields.npz"), x=np.array(X))
pd.DataFrame(rows).to_csv(os.path.join(RES, "real_fields.csv"), index=False)
print(pd.DataFrame(rows).groupby(["condition", "field"]).size())

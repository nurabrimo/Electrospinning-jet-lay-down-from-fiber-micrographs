"""Audit all TIFFs: FEI metadata, duplicates (same time stamp + field width), zoom-series fields."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from common import RAW, DATA, CONDS, fei_meta, load

rows = []
for c in CONDS:
    for f in sorted(os.listdir(os.path.join(RAW, c))):
        p = os.path.join(RAW, c, f); r = dict(condition=c, file=f, bytes=os.path.getsize(p), ok=False)
        try:
            md, shp = fei_meta(p)
            if md:
                sc, be, us, st = md.get("Scan", {}), md.get("Beam", {}), md.get("User", {}), md.get("Stage", {})
                r.update(ok=True, px_um=float(sc["PixelWidth"]) * 1e6, hfw_um=float(sc["HorFieldsize"]) * 1e6,
                         kv=float(be.get("HV", np.nan)) / 1e3, wd_mm=float(st.get("WorkingDistance", np.nan)) * 1e3,
                         x_mm=float(st.get("StageX", np.nan)) * 1e3, y_mm=float(st.get("StageY", np.nan)) * 1e3,
                         rot=float(st.get("StageR", np.nan)), time=f"{us.get('Date')} {us.get('Time')}", W=shp[1], H=shp[0])
        except Exception as e:
            r["err"] = str(e)[:80]
        rows.append(r)
df = pd.DataFrame(rows)
import re
df.loc[~df.file.str.match(r"^1(_\d{3})?\.tif$"), "ok"] = False
df["mag"] = 127000.0 / df.hfw_um       # nominal magnification for a 127 mm display width
df["dup"] = False
ok = df.ok
df.loc[ok, "dup"] = df[ok].duplicated(["condition", "time", "hfw_um"], keep="first")
# fields: consecutive files (in name order) within a condition; a new field starts when field width increases
df["field"] = -1
for c in CONDS:
    idx = sorted(df.index[(df.condition == c) & ok & ~df.dup], key=lambda i: -df.hfw_um[i])
    roots = {}
    for k, i in enumerate(idx):
        parent = None
        for j in idx[:k]:                                   # wider images, widest first
            hw = df.hfw_um[j] / 2e3; hh = hw * 884 / 1024
            if df.hfw_um[j] > df.hfw_um[i] * 1.01 and abs(df.x_mm[i] - df.x_mm[j]) <= hw and abs(df.y_mm[i] - df.y_mm[j]) <= hh:
                parent = roots[j]; break
        roots[i] = parent if parent is not None else i
    order = {r: n + 1 for n, r in enumerate(sorted(set(roots.values()), key=lambda r: df.time[r]))}
    for i in idx:
        df.loc[i, "field"] = order[roots[i]]
df.to_csv(os.path.join(DATA, "manifest.csv"), index=False)
u = df[ok & ~df.dup]
print(df.groupby("condition").agg(files=("file", "size"), ok=("ok", "sum"), dup=("dup", "sum")))
print(u.groupby("condition").agg(unique=("file", "size"), fields=("field", "nunique"), kv=("kv", "median"), date=("time", "first")))
print("unique total", len(u), "px range um", u.px_um.min(), u.px_um.max())
print(df[~ok][["condition", "file", "bytes"]])

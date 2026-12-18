"""Shared paths, condition labels, and image loading (FEI data bar removed)."""
import os, warnings
import numpy as np, pandas as pd, tifffile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RAW = os.path.join(ROOT, "data", "raw")
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
CONDS = ["control", "r1", "r10", "r100", "r1000"]
FRATIO = {"control": 0, "r1": 1, "r10": 10, "r100": 100, "r1000": 1000}
LABEL = {"control": "Control", "r1": "1", "r10": "10", "r100": "100", "r1000": "1000"}
IMG_ROWS = 884

def fei_meta(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tifffile.TiffFile(path) as t:
            md = t.fei_metadata
            shp = t.pages[0].shape
    return md, shp

def manifest(dedup=True):
    df = pd.read_csv(os.path.join(DATA, "manifest.csv"))
    df = df[df.ok].copy()
    if dedup:
        df = df[~df.dup]
    df["image_id"] = df.condition + "/" + df.file
    return df.reset_index(drop=True)

def load(condition, file):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = tifffile.imread(os.path.join(RAW, condition, file))
    if a.ndim == 3:
        a = a[..., 0]
    return a[:IMG_ROWS].astype(np.float32)

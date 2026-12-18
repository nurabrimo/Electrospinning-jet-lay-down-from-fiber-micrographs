"""Axis of the plate pair with the larger velocity amplitude (g/f_ratio > 1: fast pair) vs observed fibre axis."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import jetsim
from common import RES
S = np.load(os.path.join(RES, "real_posterior_v2.npz"))["samples"]; m = pd.read_csv(os.path.join(RES, "real_fields.csv"))
X = np.load(os.path.join(RES, "real_fields.npz"))["x"]; ix = jetsim.NAMES.index; FR = {"r1": 1, "r10": 10, "r100": 100, "r1000": 1000}
rows = []
for i in m.index[(m.variant == 0) & (m.condition != "control")]:
    c = m.condition[i]; s = S[i]
    vr = 10 ** s[:, ix("logg")] / FR[c]
    phi = np.degrees(0.5 * np.arctan2(s[:, ix("phi_b")], s[:, ix("phi_a")])) % 180
    dom = np.where(vr > 1, (phi + 90) % 180, phi)
    z = np.exp(2j * np.radians(dom)); R = abs(z.mean()); ang = np.degrees(np.angle(z.mean()) / 2) % 180
    fib = np.degrees(0.5 * np.arctan2(X[i, 26], X[i, 25])) % 180
    rows.append((c, m.field[i], round(fib), round(ang), round(R, 2), round(abs(np.exp(2j * np.radians(phi)).mean()), 2),
                 round(abs(((ang - fib) + 90) % 180 - 90)), round((vr > 1).mean(), 2)))
df = pd.DataFrame(rows, columns=["condition", "field", "fiber_axis", "dominant_drive_axis", "R_dominant", "R_phi", "diff_deg", "P_fast_dominant"])
df.to_csv(os.path.join(RES, "orientation_mechanism.csv"), index=False); print(df.to_string())

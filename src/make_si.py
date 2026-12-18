"""Write results/supplementary_tables.md: Tables S1-S10 of the Supplementary Information, from the result files."""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
import jetsim
from common import RES
ROOT = os.path.dirname(RES)
ix = jetsim.NAMES.index
L = lambda c: "control" if c == "control" else c[1:]
out = ["---", 'title: "Supporting Information"', "---", "",
       "**Reading the Jet from the Mat: Calibrated Simulation-Based Inference of Electrospinning Lay-Down from Scanning Electron Micrographs**", "",
       "Nura Brimo, Kübra Kırali Öner, and Dilek Çökeliler Serdaroğlu", "",
       "Contents: Table S1 (fields and images), Table S2 (renderer nuisance parameters), Table S3 (training of the estimators), Table S4 (coverage), Table S5 (contraction by magnification subset), Table S6 (posterior summaries of the real fields), Table S7 (fiber axis and plate axes), Table S8 (posterior predictive p-values), Table S9 (withheld-magnification test), Table S10 (what the width measurement returns at 2500×), Figure S1 (micrographs of the ratio 1 mat).", ""]


def table(df, title, note=None):
    out.append(f"**{title}**"); out.append("")
    out.append("| " + " | ".join(map(str, df.columns)) + " |"); out.append("|" + "---|" * len(df.columns))
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + " |")
    out.append("")
    if note: out.append(note); out.append("")


m = pd.read_csv(os.path.join(RES, "real_fields.csv"))
t = m.groupby(["condition", "field"], sort=False).agg(variants=("variant", "count"), files=("files", "first")).reset_index()
t["condition"] = t.condition.map(L); t = t.rename(columns={"condition": "f_ratio", "files": "files of variant 0 (250×; 500×; 1000×; 2500×)"})
table(t, "Table S1. Fields, Number of Image Variants, and Files", "A variant is one choice of image per magnification where a field holds more than one image at a tier. Missing tiers are absent from the list.")

nz = pd.DataFrame([("rim brightness", "0.1–1.2"), ("rim width (fraction of fiber width)", "0.08–0.25"), ("Gaussian blur (pixels)", "0.5–2.0"), ("depth-of-field blur of the lower half of the fibers (pixels)", "0–3"), ("dimming of the lower half toward background (factor)", "0.3–0.9"), ("gamma of the final image", "0.75–1.35"), ("surface pores: dark fraction of fibers wider than 12 pixels", "0.03–0.25 (present in 60% of simulations)"), ("surface pore size (µm)", "0.3–1.5"),
                   ("noise amplitude (gray levels)", "3–14"), ("surface texture amplitude", "0–0.2 (present in 60% of simulations)"),
                   ("background level (gray levels)", "5–40"), ("shadow strength on lower fibers", "0.15–0.5"),
                   ("illumination gradient", "0–0.25"), ("depth brightness gain (gray levels)", "60–120"), ("regular fraction m of the coil turning rate (simulator)", "0–1"), ("correlation time of the turning rate (coil periods; simulator)", "0.5–3")], columns=["nuisance", "uniform range"])
table(nz, "Table S2. Renderer Nuisance Parameters", "All nuisance parameters are drawn independently for each simulation and are shared by the four magnifications of that simulation. The last two rows are nuisance variables of the lay-down simulator, not of the renderer.")

rows = []
for f in sorted(glob.glob(os.path.join(RES, "models", "*_m*.pt"))):
    d = torch.load(f, weights_only=False)
    rows.append((L(d["cond"]), d["member"], d["n_train"], d["n_val"], d["epochs"], round(float(d["best_val"]), 3)))
table(pd.DataFrame(rows, columns=["f_ratio", "member", "training simulations", "validation simulations", "epochs", "best validation loss"]),
      "Table S3. Training of the 25 Estimators", "Losses are negative log posterior densities and are not comparable between conditions with different numbers of parameters.")

C = ["control", "r1", "r10", "r100", "r1000"]; E = {c: np.load(os.path.join(RES, "models", f"eval_{c}.npz"), allow_pickle=True) for c in C}
rows = []
for c in C:
    cv = E[c]["cov"].mean(0)
    rows.append((L(c), len(E[c]["theta"]), round(cv[9].mean(), 3), round(cv[17].mean(), 3), round(cv[17].min(), 2), round(cv[17].max(), 2)))
table(pd.DataFrame(rows, columns=["f_ratio", "held-out simulations", "coverage of 50% intervals", "coverage of 90% intervals", "lowest 90% coverage of one parameter", "highest"]),
      "Table S4. Empirical Coverage on Held-Out Simulations")

keys = ["000", "100", "010", "001", "110", "101", "011", "111"]
lab = {"000": "250× only", "100": "+500×", "010": "+1000×", "001": "+2500×", "110": "+500×, 1000×", "101": "+500×, 2500×", "011": "+1000×, 2500×", "111": "all four"}
rows = []
for c in C:
    n = list(E[c]["names"])
    for p in ["logd0", "sigb", "sigd", "logrho", "pthin", "logV", "logUw", "logS", "logg"]:
        if p in n:
            rows.append((L(c), p) + tuple(round(float(np.median(E[c]["contr_" + k][:, n.index(p)])), 2) for k in keys))
table(pd.DataFrame(rows, columns=["f_ratio", "parameter"] + [lab[k] for k in keys]), "Table S5. Median Posterior Contraction for Every Subset of Magnifications")

S = np.load(os.path.join(RES, "real_posterior_v2.npz"))["samples"]
rows = []
f3 = lambda v: "{:.2f} [{:.2f}, {:.2f}]".format(*np.percentile(v, [50, 5, 95]))
for i in m.index[m.variant == 0]:
    s = S[i]; c = m.condition[i]
    rows.append((L(c), m.field[i], f3(10 ** s[:, ix("logd0")]), f3(s[:, ix("sigb")]), f3(s[:, ix("sigd")]), f3(s[:, ix("logV")]), f3(s[:, ix("logUw")] - s[:, ix("logV")]),
                 "n/a" if c == "control" else f3(s[:, ix("logS")]), "n/a" if c == "control" else f3(s[:, ix("logg")]), f3(s[:, ix("pthin")]), f3(s[:, ix("logrho")])))
table(pd.DataFrame(rows, columns=["f_ratio", "field", "d0 (µm)", "σ_b", "σ_d", "log10 V (m/s)", "log10 Uw/V", "log10 S (µm)", "log10 g", "p_thin", "log10 ρ"]),
      "Table S6. Posterior Summaries of the Real Fields (Variant 0): Median [5th, 95th Percentile]")

om = pd.read_csv(os.path.join(RES, "orientation_mechanism.csv")); om["condition"] = om.condition.map(L)
om.columns = ["f_ratio", "field", "observed fiber axis (°)", "posterior axis of faster pair (°)", "concentration R of that axis", "concentration R of slow-pair axis φ", "difference (°)", "P(fast pair is the faster one)"]
table(om, "Table S7. Fiber Axis and Posterior Plate Axes of the Field-On Fields")

pp = pd.read_csv(os.path.join(RES, "ppc_summary.csv")); pp["condition"] = pp.condition.map(L)
b = pp[["condition", "field", "p_width", "p_density", "p_orientation", "p_coherence", "p_heterogeneity"]].round(2)
b.columns = ["f_ratio", "field", "width", "density", "orientation", "coherence", "heterogeneity"]
table(b, "Table S8. Posterior Predictive p-Values Pooled over Magnifications")
h = pp.dropna(subset=["js_heldout"])[["condition", "field", "js_heldout", "js_prior", "js_full", "js_1000x_obs"]].round(2)
h.columns = ["f_ratio", "field", "posterior without 2500×", "prior predictive", "posterior with 2500×", "observed 1000× histogram"]
table(h, "Table S9. Jensen–Shannon Distance to the Observed 2500× Width Distribution", "Values are medians over 40 predictive draws. A draw with no accepted width at 2500× is compared as an empty histogram, which sets the value for field 1 at f_ratio = 100 and field 2 at f_ratio = 1. Two fields have no 2500× image and are omitted.")
import summary
X = np.load(os.path.join(RES, "real_fields.npz"))["x"][:, :156]
PP = np.load(os.path.join(RES, "real_ppc_v2.npz")); XP, own, kind = PP["xp"], PP["owner"], PP["kind"]
Wb = summary.WBINS; ctr = 10 ** ((Wb[:-1] + Wb[1:]) / 2)
def wmed(h):
    h = np.clip(h, 0, None); cs = np.cumsum(h) / h.sum(); return ctr[min(np.searchsorted(cs, 0.5), 23)]
rows = []
for i in m.index[m.variant == 0]:
    if X[i, 3 * 39 + 38] < 0.5: continue
    h = np.clip(X[i, 117:141], 0, None); h = h / h.sum()
    A = XP[(own == i) & (kind == "heldout")]
    rows.append((L(m.condition[i]), m.field[i], round(float(np.median(10 ** S[i][:, ix("logd0")])), 1), round(float(wmed(X[i, 0:24])), 1), round(float(wmed(h)), 1),
                 round(float(h[ctr < 2].sum()), 2), round(float(ctr[h >= 0.01].max()), 1), round(float(10 ** X[i, 3 * 39 + 37] * 1024), 0),
                 round(float((A[:, 117:141].sum(1) < 1e-6).mean()), 2)))
table(pd.DataFrame(rows, columns=["f_ratio", "field", "posterior median d0 (µm)", "median measured width at 250× (µm)", "median measured width at 2500× (µm)",
                                  "fraction of 2500× width weight below 2 µm", "largest width with at least 1% of the weight at 2500× (µm)", "width of the 2500× image (µm)",
                                  "fraction of predictive 2500× images with no accepted width"]),
      "Table S10. What the Width Measurement Returns at 2500×",
      "Predictive images are simulated from the posterior inferred without the 2500× tier. Where fibers are tens of micrometers wide, the 2500× image holds only a few fibers, and the measured widths are mostly features on their surfaces (Figure S1).")
out += ["![](../figures/FigS1_ratio1_micrographs.png){width=6.5in}", "",
        "**Figure S1.** Micrographs of the *f*~ratio~ = 1 mat. (a) Field 1 at 250×. (b) Field 1 at 1000×. (c) Field 1 at 2500×. (d) Field 2 at 2500×. Scale bars: 200, 50, 20, and 20 µm. At 2500× each image holds three to five fibers that are about 12–40 µm wide, with wrinkled and pitted surfaces; panel d also shows a fractured, porous cross-section. The width measurement at this magnification returns surface features of about 1 µm (Table S10).", ""]
open(os.path.join(RES, "supplementary_tables.md"), "w", encoding="utf-8").write("\n".join(out))
print("ok", len(out))

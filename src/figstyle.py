"""Figure style: ACS/Nature double column (7.0 in = 178 mm), Arial, text >= 7 pt, flat colors."""
import matplotlib as mpl
import matplotlib.pyplot as plt

MM = 1 / 25.4
W2 = 178 * MM          # double column
W1 = 85 * MM           # single column
COND_COLOR = {"control": "#4A4A4A", "r1": "#3A6B8C", "r10": "#B8462F", "r100": "#6FA287", "r1000": "#E0A93B"}
COND_LABEL = {"control": "Control", "r1": r"$f_\mathrm{ratio}$ = 1", "r10": r"$f_\mathrm{ratio}$ = 10",
              "r100": r"$f_\mathrm{ratio}$ = 100", "r1000": r"$f_\mathrm{ratio}$ = 1000"}
NAVY, LBLUE, PINK, INK = "#2D3F66", "#B9E3F9", "#F9CBC5", "#222222"


def setup():
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600, "figure.dpi": 150,
        "pdf.fonttype": 42, "svg.fonttype": "none", "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "mathtext.default": "regular"})


def panel(ax, letter, x=-0.18, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def save(fig, name, folder):
    import os
    os.makedirs(folder, exist_ok=True)
    for ext in ("png", "pdf", "tiff"):
        kw = dict(pil_kwargs={"compression": "tiff_lzw"}) if ext == "tiff" else {}
        fig.savefig(os.path.join(folder, f"{name}.{ext}"), bbox_inches="tight", **kw)

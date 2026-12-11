"""Shared paths, plotting style (dataviz skill reference palette) and clinical helpers."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CKD_PARQUET = DATA / "MED_Record" / "ckd_data_20261226.parquet.gzip"
IMG_DIR = DATA / "MED_Image"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Reference palette from the dataviz skill (validated categorical order, light mode)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": ["Tahoma", "DejaVu Sans"],   # Tahoma renders Thai on Windows
    "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "legend.frameon": False,
})


def save(fig, name):
    p = FIG / name
    fig.savefig(p)
    plt.close(fig)
    return p


def ckd_epi_2021(scr, age, female):
    """CKD-EPI 2021 race-free creatinine equation (mL/min/1.73m2). scr in mg/dL."""
    scr = np.asarray(scr, float); age = np.asarray(age, float); female = np.asarray(female, bool)
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    return (142 * np.minimum(scr / k, 1) ** a * np.maximum(scr / k, 1) ** -1.200
            * 0.9938 ** age * np.where(female, 1.012, 1.0))


def ckd_epi_2009(scr, age, female):
    """Older CKD-EPI 2009 equation without the race term, used only to check what the hospital reports."""
    scr = np.asarray(scr, float); age = np.asarray(age, float); female = np.asarray(female, bool)
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.329, -0.411)
    return (141 * np.minimum(scr / k, 1) ** a * np.maximum(scr / k, 1) ** -1.209
            * 0.993 ** age * np.where(female, 1.018, 1.0))


def g_stage(egfr):
    """KDIGO GFR category from eGFR."""
    bins = [-np.inf, 15, 30, 45, 60, 90, np.inf]
    labels = ["G5", "G4", "G3b", "G3a", "G2", "G1"]
    import pandas as pd
    return pd.cut(egfr, bins=bins, labels=labels, right=False)

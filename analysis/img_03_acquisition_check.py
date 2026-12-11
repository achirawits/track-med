"""ICU blood smear: acquisition-shortcut check.
The most 'death-like' tiles showed visibly LARGER red cells, i.e. possibly a different magnification/scan.
If image scale tracks the outcome, a model could learn the scanner setting instead of the blood.
We measure the median apparent RBC blob area per image, test it against death, and re-score the
DINOv2 out-of-fold predictions after removing the 10% largest-scale images.
Run after img_02_model.py.
"""
import json
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from sklearn.metrics import roc_auc_score
from common import OUT

lab = pd.read_csv(OUT / "img_labels.csv")
oof = pd.read_csv(OUT / "img_oof_predictions.csv")
rows = []
for rid in lab.record_id:
    a = np.asarray(Image.open(OUT / "img_crops" / f"{rid}.png").convert("RGB")).astype(float)
    fg = ndimage.binary_opening(~((a[..., 0] > 225) & (a[..., 1] > 205)), iterations=1)
    l, n = ndimage.label(fg)
    s = ndimage.sum(fg, l, range(1, n + 1)) if n else np.array([0.0])
    rows.append((rid, float(np.median(s[s > 20]))))
d = pd.DataFrame(rows, columns=["record_id", "rbc_median_area_px"]).merge(lab[["record_id", "h_mort", "src_w"]]).merge(oof)
big = d.rbc_median_area_px > d.rbc_median_area_px.quantile(0.9)
R = {"auroc_rbc_scale_alone": round(roc_auc_score(d.h_mort, d.rbc_median_area_px), 3),
     "mortality_top10pct_scale": round(float(d[big].h_mort.mean()), 2), "n_top10pct": int(big.sum()),
     "mortality_rest": round(float(d[~big].h_mort.mean()), 2),
     "dinov2_auroc_all": round(roc_auc_score(d.h_mort, d.oof_dinov2), 3),
     "dinov2_auroc_without_top10pct_scale": round(roc_auc_score(d[~big].h_mort, d[~big].oof_dinov2), 3),
     "spearman_dinov2_vs_scale": round(float(d[["oof_dinov2", "rbc_median_area_px"]].corr("spearman").iloc[0, 1]), 3)}
d.to_csv(OUT / "img_rbc_size_check.csv", index=False)
(OUT / "img_acquisition_check.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
print(json.dumps(R, indent=1))

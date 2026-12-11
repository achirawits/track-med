"""ICU blood smear: crop the wide-field (zoomed-out) part of every image.

Each JPG = top panel (cell crops + black anonymisation blocks) + bottom wide-field smear + footer text.
We find where the top panel ends (last row that still contains a wide black block or the
cell-crop grid) and keep everything below it, dropping black side strips and the footer.
Labels come ONLY from the folder name; file names are never fed to the model.

Output: outputs/img_crops/<record_id>.png, outputs/img_labels.csv, QC contact sheets in outputs/figures/
"""
import re
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from common import IMG_DIR, OUT, FIG

CROP_DIR = OUT / "img_crops"; CROP_DIR.mkdir(exist_ok=True)
rows = []
for folder, label in [("Picbox alive", 0), ("Picbox death", 1)]:
    for f in sorted((IMG_DIR / folder).glob("*.jpg")):
        rid = int(re.match(r"(\d+)", f.name).group(1))
        a = np.asarray(Image.open(f).convert("RGB")).astype(np.int16)
        H, W, _ = a.shape
        dark = a.max(axis=2) < 40                                   # anonymisation black
        col_dark = dark.mean(axis=0)
        x_keep = np.flatnonzero(col_dark < 0.5)                     # drop fully black side strips
        x0, x1 = x_keep.min(), x_keep.max() + 1
        row_dark = dark[:, x0:x1].mean(axis=1)
        # top panel = cell-crop tiles; every tile carries a small RED text label (e.g. "GT_1") and
        # unused tiles are blacked out. Any row with a black block or red label text belongs to the top panel.
        red = (a[..., 0] > 150) & (a[..., 0] - a[..., 1] > 80) & (a[..., 0] - a[..., 2] > 80)
        row_red = red[:, x0:x1].sum(axis=1)
        footer = int(H * 0.975)
        flag = (row_dark > 0.03) | (row_red >= 3)
        cand = np.flatnonzero(flag[: int(H * 0.8)])
        y0 = (cand.max() + 8) if len(cand) else int(H * 0.45)
        layout = "standard"
        if footer - y0 < 150 or dark[y0:footer, x0:x1].mean() > 0.5:
            # different layout (one image): smear on top, black below -> keep the largest non-black band
            ok = np.flatnonzero(row_dark[:footer] < 0.5)
            y0, footer = ok.min(), ok.max() + 1
            footer -= 12                                            # drop the small "RBC" label row
            layout = "smear_on_top"
        crop = Image.fromarray(a[y0:footer, x0:x1].astype(np.uint8))
        crop.save(CROP_DIR / f"{rid}.png")
        rows.append(dict(record_id=rid, h_mort=label, src_h=H, src_w=W, y0=y0, x0=x0, x1=x1,
                         crop_h=footer - y0, crop_w=x1 - x0, frac_kept=(footer - y0) / H, layout=layout))

lab = pd.DataFrame(rows).sort_values("record_id")
lab.to_csv(OUT / "img_labels.csv", index=False)
print(lab.describe().round(2).to_string())
print("label counts", lab.h_mort.value_counts().to_dict())

# QC contact sheets: every crop, small, with record id (for visual check)
thumbs = []
for r in lab.itertuples():
    im = Image.open(CROP_DIR / f"{r.record_id}.png"); im.thumbnail((180, 180))
    t = Image.new("RGB", (184, 200), "white"); t.paste(im, (2, 18))
    ImageDraw.Draw(t).text((3, 2), f"{r.record_id} h={r.crop_h}", fill=(0, 0, 0))
    thumbs.append(t)
per = 50
for p in range(0, len(thumbs), per):
    sheet = Image.new("RGB", (184 * 10, 200 * 5), "white")
    for i, t in enumerate(thumbs[p:p + per]):
        sheet.paste(t, (184 * (i % 10), 200 * (i // 10)))
    sheet.save(FIG / f"img_qc_sheet_{p // per + 1}.jpg", quality=85)

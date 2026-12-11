"""ICU blood smear: can the wide-field smear image predict in-hospital death?

n = 195 (95 alive / 100 dead) is far too small to train a CNN from scratch, so we use
FROZEN pretrained networks as feature extractors and fit a small regularised logistic regression:
  1. handcrafted, interpretable features (RBC density, WBC-like blobs, colour)
  2. ResNet-50 (ImageNet) embeddings
  3. DINOv2 ViT-S/14 (self-supervised) embeddings
Each crop is cut into 224x224 tiles at native resolution; tile embeddings are averaged per patient.
Evaluation: repeated stratified 5-fold CV (20 repeats), regularisation strength chosen by an INNER CV
(nested) so the reported AUROC is not tuned on the test fold; permutation test for the p-value.
Shortcut checks: does image size / record_id alone predict death?
"""
import json
import numpy as np
import pandas as pd
import torch
import timm
from PIL import Image
from scipy import ndimage
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
from common import OUT, save, BLUE, ORANGE, AQUA, TEXT, TEXT2

RNG = 42
torch.manual_seed(RNG)
lab = pd.read_csv(OUT / "img_labels.csv").sort_values("record_id").reset_index(drop=True)
y = lab.h_mort.values
CROPS = OUT / "img_crops"
dev = "cuda" if torch.cuda.is_available() else "cpu"
R = {"n": int(len(y)), "dead": int(y.sum()), "alive": int((1 - y).sum()), "device": dev}


def tiles(img, size=224, stride=112):
    a = np.asarray(img)
    H, W = a.shape[:2]
    ys = list(range(0, max(H - size, 0) + 1, stride)) or [0]
    xs = list(range(0, max(W - size, 0) + 1, stride)) or [0]
    return [(y0, x0, a[y0:y0 + size, x0:x0 + size]) for y0 in ys for x0 in xs]


# ---------------- 1) handcrafted features ----------------
def handcrafted(a):
    a = a.astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    bg = (r > 225) & (g > 205)                                   # pale background
    purple = (b - g > 40) & (r < 180)                            # WBC nuclei / platelets (blue-purple)
    lab_, n = ndimage.label(ndimage.binary_opening(purple, iterations=1))
    sizes = ndimage.sum(purple, lab_, range(1, n + 1)) if n else np.array([])
    big = sizes[sizes >= 25]                                     # WBC-sized blobs
    small = sizes[(sizes >= 3) & (sizes < 25)]                   # platelet-sized blobs
    area = a.shape[0] * a.shape[1] / 1e5
    return {"cell_cover_frac": 1 - bg.mean(),                    # ~ how packed the RBCs are (Hct-like)
            "wbc_blobs_per_1e5px": len(big) / area, "small_blobs_per_1e5px": len(small) / area,
            "purple_frac": purple.mean(), "wbc_mean_size": big.mean() if len(big) else 0.0,
            "mean_r": r.mean(), "mean_g": g.mean(), "mean_b": b.mean(),
            "std_r": r.std(), "std_g": g.std(), "std_b": b.std()}


hc = pd.DataFrame([handcrafted(np.asarray(Image.open(CROPS / f"{i}.png").convert("RGB"))) for i in lab.record_id])

# ---------------- 2/3) frozen deep embeddings ----------------
def embed(name, **kw):
    m = timm.create_model(name, pretrained=True, num_classes=0, **kw).eval().to(dev)
    cfg = timm.data.resolve_data_config({}, model=m)
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1).to(dev); std = torch.tensor(cfg["std"]).view(1, 3, 1, 1).to(dev)
    pat, tile_store = [], []
    with torch.no_grad():
        for rid in lab.record_id:
            ts = tiles(Image.open(CROPS / f"{rid}.png").convert("RGB"))
            x = torch.from_numpy(np.stack([t[2] for t in ts])).permute(0, 3, 1, 2).float().div(255).to(dev)
            x = (x - mean) / std
            f = (m(x) + m(torch.flip(x, dims=[3]))) / 2               # flip test-time augmentation
            f = f.cpu().numpy()
            pat.append(f.mean(0)); tile_store.append((rid, ts, f))
    return np.stack(pat), tile_store


E_res, T_res = embed("resnet50.a1_in1k")
E_dino, T_dino = embed("vit_small_patch14_dinov2.lvd142m", img_size=224)
R["embedding_dims"] = {"resnet50": int(E_res.shape[1]), "dinov2_vits14": int(E_dino.shape[1])}
R["tiles_per_image_median"] = int(np.median([len(t[1]) for t in T_dino]))


# ---------------- evaluation ----------------
def make_clf(n_feat):
    steps = [StandardScaler()]
    if n_feat > 50:
        steps.append(PCA(n_components=32, random_state=RNG))  # 195 samples: compress embeddings first
    steps.append(LogisticRegressionCV(Cs=np.logspace(-4, 1, 12), cv=StratifiedKFold(5, shuffle=True, random_state=RNG),
                                      scoring="roc_auc", max_iter=5000))
    return make_pipeline(*steps)


def cv_auc(X, yv, repeats=20, seed=RNG):
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)
    aucs, oof = [], np.zeros((repeats, len(yv)))
    for k, (tr, te) in enumerate(rskf.split(X, yv)):
        p = make_clf(X.shape[1]).fit(X[tr], yv[tr]).predict_proba(X[te])[:, 1]
        oof[k // 5, te] = p
        aucs.append(roc_auc_score(yv[te], p))
    rep = [roc_auc_score(yv, oof[r]) for r in range(repeats)]
    return float(np.mean(rep)), float(np.std(rep)), oof.mean(0)


feats = {"handcrafted": hc.values, "resnet50": E_res, "dinov2": E_dino,
         "dinov2+handcrafted": np.hstack([E_dino, hc.values])}
res, oofs = {}, {}
for k, X in feats.items():
    m_, s_, o_ = cv_auc(X, y)
    res[k] = {"AUROC_mean": round(m_, 3), "AUROC_sd_over_repeats": round(s_, 3)}
    oofs[k] = o_
    print(k, res[k], flush=True)
R["cv_results"] = res

# permutation test for the best model: how often does a model trained on SHUFFLED labels do as well?
best = max(res, key=lambda k: res[k]["AUROC_mean"])
rng = np.random.default_rng(RNG)
null = [cv_auc(feats[best], rng.permutation(y), repeats=2, seed=i)[0] for i in range(100)]
R["permutation_test"] = {"model": best, "observed": res[best]["AUROC_mean"],
                         "null_mean": round(float(np.mean(null)), 3), "null_95pct": round(float(np.percentile(null, 95)), 3),
                         "p_value": round(float((1 + np.sum(np.array(null) >= res[best]["AUROC_mean"])) / (1 + len(null))), 3)}
print(R["permutation_test"], flush=True)

# shortcut checks: non-image information that might leak the label
short = {}
for k, X in {"image_size_only": lab[["src_w", "src_h", "crop_w", "crop_h"]].values,
             "record_id_only": lab[["record_id"]].values}.items():
    short[k] = round(cv_auc(X.astype(float), y, repeats=10)[0], 3)
R["shortcut_checks"] = short

# univariate view of the interpretable features
uni = {}
for c in hc.columns:
    a = roc_auc_score(y, hc[c]); uni[c] = {"AUROC": round(a, 3), "alive_median": round(float(hc[c][y == 0].median()), 4),
                                         "dead_median": round(float(hc[c][y == 1].median()), 4)}
R["handcrafted_univariate"] = uni

# ---------------- figures ----------------
names = {"handcrafted": ("ฟีเจอร์ที่อธิบายได้ (สี, ความหนาแน่น, เม็ดเลือดขาว)", TEXT2),
         "resnet50": ("ResNet-50 (ImageNet)", BLUE), "dinov2": ("DINOv2 ViT-S/14", ORANGE),
         "dinov2+handcrafted": ("DINOv2 + ฟีเจอร์อธิบายได้", AQUA)}
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
for k, o in oofs.items():
    fpr, tpr, _ = roc_curve(y, o)
    axs[0].plot(fpr, tpr, lw=2, color=names[k][1], label=f"{names[k][0]}  AUC {res[k]['AUROC_mean']:.2f}")
axs[0].plot([0, 1], [0, 1], ls="--", color=TEXT2, lw=1)
axs[0].set(xlabel="False positive rate", ylabel="True positive rate")
axs[0].set_title("ROC (cross-validation 5-fold × 20 รอบ)", fontsize=10)
axs[0].legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.18), ncol=1)
axs[1].hist(null, bins=20, color=BLUE, alpha=0.85)
axs[1].axvline(res[best]["AUROC_mean"], color=ORANGE, lw=2.5)
axs[1].text(res[best]["AUROC_mean"], axs[1].get_ylim()[1] * 0.9, f"  ผลจริง {res[best]['AUROC_mean']:.2f}\n  p = {R['permutation_test']['p_value']}",
            color=TEXT, fontsize=9, va="top")
axs[1].set(xlabel="AUROC เมื่อสลับ label แบบสุ่ม (100 ครั้ง)", ylabel="จำนวนครั้ง")
axs[1].set_title("Permutation test: ผลจริงต่างจากการเดาสุ่มไหม", fontsize=10); axs[1].grid(axis="x", visible=False)
save(fig, "img_model_1_roc_permutation.png")

# interpretable features: alive vs dead boxplots for the 4 most separating
top = sorted(uni, key=lambda c: abs(uni[c]["AUROC"] - 0.5), reverse=True)[:4]
th = {"cell_cover_frac": "สัดส่วนพื้นที่ที่มีเซลล์ (ความหนาแน่น RBC)", "wbc_blobs_per_1e5px": "จำนวนจุดขนาดเม็ดเลือดขาว / พื้นที่",
      "small_blobs_per_1e5px": "จำนวนจุดเล็ก (เกล็ดเลือด?) / พื้นที่", "purple_frac": "สัดส่วนพิกเซลสีม่วง",
      "wbc_mean_size": "ขนาดเฉลี่ยของจุดม่วงใหญ่", "mean_r": "ค่าสีแดงเฉลี่ย", "mean_g": "ค่าสีเขียวเฉลี่ย",
      "mean_b": "ค่าสีน้ำเงินเฉลี่ย", "std_r": "ความแปรปรวนสีแดง", "std_g": "ความแปรปรวนสีเขียว", "std_b": "ความแปรปรวนสีน้ำเงิน"}
fig, axs = plt.subplots(1, 4, figsize=(12, 3.4))
for ax, c in zip(axs, top):
    bp = ax.boxplot([hc[c][y == 0], hc[c][y == 1]], tick_labels=["รอด", "เสียชีวิต"], widths=0.5, patch_artist=True,
                    medianprops=dict(color=TEXT, lw=1.5), flierprops=dict(markersize=3, markeredgecolor=TEXT2))
    for patch, col in zip(bp["boxes"], [BLUE, ORANGE]):
        patch.set_facecolor(col); patch.set_alpha(0.75); patch.set_edgecolor(col)
    ax.set_title(f"{th[c]}\nAUROC {uni[c]['AUROC']:.2f}", fontsize=8.5, fontweight="normal"); ax.grid(axis="x", visible=False)
fig.suptitle("ฟีเจอร์ที่อธิบายได้: เทียบผู้ป่วยรอด vs เสียชีวิต (AUROC ใกล้ 0.5 = แยกไม่ได้)", x=0.01, y=1.1, ha="left",
             fontweight="bold", color=TEXT)
save(fig, "img_model_2_handcrafted.png")

# tile-level explanation: fit DINOv2 model on all data, score every tile, show the most "death-like"/"alive-like"
clf = make_clf(E_dino.shape[1]).fit(E_dino, y)
scored = []
for (rid, ts, f), lbl in zip(T_dino, y):
    p = clf.predict_proba(f)[:, 1]
    for (yy0, xx0, t), pp in zip(ts, p):
        scored.append((pp, rid, lbl, t))
scored.sort(key=lambda z: z[0])
fig, axs = plt.subplots(2, 6, figsize=(12, 4.8))
for ax, (pp, rid, lbl, t) in zip(axs[0], scored[::-1][:6]):
    ax.imshow(t); ax.set_title(f"risk {pp:.2f} | {'ตาย' if lbl else 'รอด'}", fontsize=8, fontweight="normal"); ax.axis("off")
for ax, (pp, rid, lbl, t) in zip(axs[1], scored[:6]):
    ax.imshow(t); ax.set_title(f"risk {pp:.2f} | {'ตาย' if lbl else 'รอด'}", fontsize=8, fontweight="normal"); ax.axis("off")
axs[0, 0].text(-40, 112, "ดูเหมือน\n'เสียชีวิต'\nมากที่สุด", fontsize=9, ha="right", va="center", color=TEXT)
axs[1, 0].text(-40, 112, "ดูเหมือน\n'รอด'\nมากที่สุด", fontsize=9, ha="right", va="center", color=TEXT)
fig.suptitle("ภาพย่อย (tile) ที่โมเดล DINOv2 ให้คะแนนสุดขั้ว — ให้แพทย์ช่วยดูว่าเห็นลักษณะอะไร", x=0.01, ha="left",
             fontweight="bold", color=TEXT)
save(fig, "img_model_3_tiles.png")

pd.Series(null).to_csv(OUT / "img_permutation_null.csv", index=False)
pd.DataFrame({"record_id": lab.record_id, "h_mort": y, **{f"oof_{k}": v for k, v in oofs.items()}}) \
    .to_csv(OUT / "img_oof_predictions.csv", index=False)
(OUT / "img_model_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(R, ensure_ascii=False, indent=1))

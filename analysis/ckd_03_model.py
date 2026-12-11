"""CKD: predict stage progression within 2 years of diagnosis + survival analysis.
Models: (A) simple logistic regression (eGFR, age, sex, UACR) as a doctor-style baseline
        (B) logistic regression with all features
        (C) LightGBM with all features
Validation: patient-level random 80/20 split (main) + temporal split (train <=2020, test 2021+)
Run after ckd_02_cohort.py
"""
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
import shap
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve
from sklearn.calibration import calibration_curve
from lifelines import KaplanMeierFitter, CoxPHFitter
from common import OUT, save, BLUE, ORANGE, AQUA, TEXT, TEXT2, SEQ

warnings.filterwarnings("ignore")
RNG = 42
H = 730  # 2-year horizon (days)
c = pd.read_parquet(OUT / "ckd_cohort.parquet")

NON_FEATURES = {"ckd_date", "birthdate", "gender", "identify_by", "CKD_stage_code", "Insurance_Scheme_Major",
                "age_index", "t_last", "index_year"} | {f"{p}_{s}" for p in ("prim", "sec", "kf") for s in ("event", "time")}
FEATS = [x for x in c.columns if x not in NON_FEATURES]
SIMPLE = ["egfr_base", "age", "female", "log_uacr"]

# ---- 2-year label: event within 2y, or followed >= 2y without event (others excluded) ----
c["y"] = ((c.prim_event == 1) & (c.prim_time <= H)).astype(int)
elig = (c.y == 1) | (c.t_last >= H)
d = c[elig].copy()
R = {"n_eligible_2y": int(len(d)), "events_2y": int(d.y.sum()), "event_rate_2y": round(float(d.y.mean()), 3),
     "n_features": len(FEATS)}


def lr_model():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(max_iter=2000, C=0.5))


def boot_auc(y, p, n=1000):
    rng = np.random.default_rng(RNG); y = np.asarray(y); p = np.asarray(p); a = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            a.append(roc_auc_score(y[i], p[i]))
    return [round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3)]


def fit_lgb(Xtr, ytr):
    """Pick the number of trees by 5-fold CV on the training set, then refit."""
    params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, seed=RNG)
    cv = lgb.cv(params, lgb.Dataset(Xtr, ytr), num_boost_round=2000, nfold=5, stratified=True, seed=RNG,
                metrics="auc", callbacks=[lgb.early_stopping(100, verbose=False)])
    best = len(cv["valid auc-mean"])
    return lgb.train(params, lgb.Dataset(Xtr, ytr), num_boost_round=best), best, max(cv["valid auc-mean"])


def evaluate(tr, te, tag):
    out, preds = {}, {}
    m = lr_model().fit(tr[SIMPLE], tr.y); preds["A_simple_LR"] = m.predict_proba(te[SIMPLE])[:, 1]
    m = lr_model().fit(tr[FEATS], tr.y); preds["B_full_LR"] = m.predict_proba(te[FEATS])[:, 1]
    gbm, best, cvauc = fit_lgb(tr[FEATS], tr.y); preds["C_LightGBM"] = gbm.predict(te[FEATS])
    out["lgb_trees"], out["lgb_cv_auc_train"] = best, round(cvauc, 3)
    for k, p in preds.items():
        out[k] = {"AUROC": round(roc_auc_score(te.y, p), 3), "AUROC_95CI": boot_auc(te.y, p),
                  "AUPRC": round(average_precision_score(te.y, p), 3), "Brier": round(brier_score_loss(te.y, p), 4)}
    out["n_train"], out["n_test"], out["test_event_rate"] = len(tr), len(te), round(float(te.y.mean()), 3)
    R[tag] = out
    return preds, gbm


# ---------------- main: random patient-level split ----------------
tr, te = train_test_split(d, test_size=0.2, stratify=d.y, random_state=RNG)
preds, gbm = evaluate(tr, te, "random_split")

# ---------------- robustness: temporal split ----------------
evaluate(d[d.index_year <= 2020], d[d.index_year >= 2021], "temporal_split")

# ---------------- sensitivity: patients with a STABLE baseline ----------------
# Low albumin / high BUN / low recent minimum eGFR dominate the model, which hints that part of the
# "progression" is acute illness (AKI) around diagnosis. Re-test among patients whose baseline was stable:
# >= 2 eGFR values in the prior year and none below 80% of the baseline median.
st = d[(d.egfr_n_prev1y >= 2) & (d.egfr_min_prev1y >= 0.8 * d.egfr_base)]
tr2, te2 = train_test_split(st, test_size=0.2, stratify=st.y, random_state=RNG)
evaluate(tr2, te2, "stable_baseline_subgroup")

# ---------------- figures ----------------
cols = {"A_simple_LR": (TEXT2, "A: สมการง่าย (eGFR+อายุ+เพศ+UACR)"),
        "B_full_LR": (BLUE, "B: Logistic regression ทุกตัวแปร"),
        "C_LightGBM": (ORANGE, "C: LightGBM ทุกตัวแปร")}
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for k, p in preds.items():
    fpr, tpr, _ = roc_curve(te.y, p)
    axs[0].plot(fpr, tpr, color=cols[k][0], lw=2, label=f"{cols[k][1]}  AUC {R['random_split'][k]['AUROC']:.2f}")
    fr, mp = calibration_curve(te.y, p, n_bins=10, strategy="quantile")
    axs[1].plot(mp, fr, "-o", ms=4, color=cols[k][0], lw=2)
axs[0].plot([0, 1], [0, 1], ls="--", color=TEXT2, lw=1)
axs[0].set(xlabel="False positive rate (ทายว่าแย่ลง แต่ไม่แย่ลง)", ylabel="True positive rate (จับคนที่แย่ลงได้)")
axs[0].set_title("ROC: แยกคนที่จะแย่ลงออกจากคนที่ไม่แย่ลงได้ดีแค่ไหน", fontsize=10)
axs[0].legend(fontsize=7.5, loc="lower right")
mx = max(float(np.max(p)) for p in preds.values())
axs[1].plot([0, mx], [0, mx], ls="--", color=TEXT2, lw=1)
axs[1].set(xlabel="ความเสี่ยงที่โมเดลทำนาย", ylabel="สัดส่วนที่แย่ลงจริง")
axs[1].set_title("Calibration: ความเสี่ยงที่ทายตรงกับความจริงไหม", fontsize=10)
save(fig, "ckd_model_1_roc_calibration.png")

# SHAP for LightGBM
sv = shap.TreeExplainer(gbm).shap_values(te[FEATS])
sv = sv[1] if isinstance(sv, list) else sv
imp = pd.Series(np.abs(sv).mean(0), index=FEATS).sort_values(ascending=False).head(15)
direction = {}
for f in imp.index:
    x = te[f].values; s = sv[:, FEATS.index(f)]; ok = ~np.isnan(x)
    direction[f] = float(np.corrcoef(x[ok], s[ok])[0, 1]) if ok.sum() > 10 and np.std(x[ok]) > 0 else 0.0
fig, ax = plt.subplots(figsize=(7.5, 5))
y = np.arange(len(imp))[::-1]
ax.barh(y, imp.values, color=BLUE, height=0.6)
for yi, f, v in zip(y, imp.index, imp.values):
    arrow = "ค่าสูง → เสี่ยงขึ้น" if direction[f] > 0.1 else ("ค่าสูง → เสี่ยงลดลง" if direction[f] < -0.1 else "ไม่เป็นเส้นตรง")
    ax.text(v, yi, f"  {arrow}", va="center", fontsize=7.5, color=TEXT2)
ax.set_yticks(y, imp.index); ax.set_xlabel("ความสำคัญเฉลี่ย (mean |SHAP|)")
ax.set_xlim(0, imp.max() * 1.6); ax.grid(axis="y", visible=False)
ax.set_title("ตัวแปรที่ LightGBM ใช้ทำนายมากที่สุด 15 อันดับ")
save(fig, "ckd_model_2_shap.png")
R["shap_top15"] = {f: {"mean_abs_shap": round(float(v), 4), "direction_corr": round(direction[f], 2)} for f, v in imp.items()}

# Kaplan-Meier by baseline GFR category (full cohort, full follow-up)
c["base_stage"] = pd.cut(c.egfr_base, [15, 30, 45, 60, 90, 999], right=False, labels=["G4", "G3b", "G3a", "G2", "G1"])
fig, ax = plt.subplots(figsize=(7.5, 4))
kmc = {"G1": SEQ[1], "G2": SEQ[2], "G3a": SEQ[3], "G3b": SEQ[5], "G4": SEQ[6]}
km_tab = {}
for s in ["G1", "G2", "G3a", "G3b", "G4"]:
    g = c[c.base_stage == s]
    km = KaplanMeierFitter().fit(g.prim_time / 365.25, g.prim_event)
    sf = km.survival_function_.iloc[:, 0]
    ax.step(sf.index, 1 - sf.values, where="post", color=kmc[s], lw=2)
    yv = 1 - float(km.predict(5))
    km_tab[s] = {"n": int(len(g)), "cum_2y": round(1 - float(km.predict(2)), 3), "cum_5y": round(yv, 3)}
# right-side labels, nudged apart so they never collide (min gap 0.025)
lab = sorted(((v["cum_5y"], k) for k, v in km_tab.items()))
pos = []
for v, k in lab:
    pos.append(max(v, pos[-1] + 0.025) if pos else v)
for (v, k), yy_ in zip(lab, pos):
    ax.text(5.05, yy_, f"{k} (n={km_tab[k]['n']:,})  {100*v:.0f}% ที่ 5 ปี", fontsize=8, va="center", color=TEXT)
ax.set_xlim(0, 7.4); ax.axvline(5, color=TEXT2, lw=0.7, ls=":"); ax.set_xlabel("ปีหลังวินิจฉัย CKD"); ax.set_ylabel("สัดส่วนสะสมที่โรคแย่ลง")
ax.set_title("โอกาสที่โรคไตจะแย่ลงตามเวลา แยกตามระดับ eGFR ตอนเริ่มต้น")
save(fig, "ckd_model_3_km.png")
R["km_by_baseline_stage"] = km_tab

# Cox model (interpretable hazard ratios) on main clinical variables, train set, C-index on test set
cox_vars = ["age", "female", "egfr_base", "egfr_slope_prev2y", "log_uacr", "albumin", "hemoglobin",
            "hx_t2d", "hx_ht", "hx_hf", "hx_cvd", "rx_rasi", "rx_sglt2i", "rx_nsaid", "n_antihtn_classes"]
def cox_frame(x, ref):
    z = x[cox_vars].copy()
    for v in ["egfr_slope_prev2y", "log_uacr", "albumin", "hemoglobin"]:
        z[v + "_missing"] = z[v].isna().astype(int); z[v] = z[v].fillna(ref[v].median())
    z["age"] = z.age / 10; z["egfr_base"] = z.egfr_base / 10; z["egfr_slope_prev2y"] = z.egfr_slope_prev2y.clip(-30, 30) / 5
    z["T"] = x.prim_time.clip(lower=1) / 365.25; z["E"] = x.prim_event
    return z
ctr = c.loc[c.index.isin(tr.index) | ~c.index.isin(te.index)]
ctr = ctr[~ctr.index.isin(te.index)]
cph = CoxPHFitter(penalizer=0.01).fit(cox_frame(ctr, ctr), "T", "E")
R["cox_test_cindex"] = round(float(cph.score(cox_frame(c.loc[te.index], ctr), scoring_method="concordance_index")), 3)
hr = cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].round(3)
R["cox_hr"] = hr.to_dict(orient="index")
nice = {"age": "อายุ (ต่อ 10 ปี)", "female": "เพศหญิง", "egfr_base": "eGFR เริ่มต้น (ต่อ 10 หน่วย)",
        "egfr_slope_prev2y": "eGFR ลดลง/เพิ่มขึ้นก่อนวินิจฉัย (ต่อ 5 หน่วย/ปี)", "log_uacr": "log UACR (โปรตีนรั่ว)",
        "albumin": "Albumin", "hemoglobin": "Hemoglobin", "hx_t2d": "เป็นเบาหวาน", "hx_ht": "เป็นความดันสูง",
        "hx_hf": "หัวใจล้มเหลว", "hx_cvd": "โรคหลอดเลือดหัวใจ", "rx_rasi": "ได้ยา ACEi/ARB", "rx_sglt2i": "ได้ยา SGLT2i",
        "rx_nsaid": "ได้ยา NSAIDs", "n_antihtn_classes": "จำนวนกลุ่มยาลดความดัน"}
h = hr.loc[[v for v in cox_vars]].iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 5.2))
yy = np.arange(len(h))
ax.hlines(yy, h["exp(coef) lower 95%"], h["exp(coef) upper 95%"], color=BLUE, lw=2)
ax.plot(h["exp(coef)"], yy, "o", color=BLUE, ms=6)
ax.axvline(1, color=TEXT2, ls="--", lw=1)
ax.set_yticks(yy, [nice[v] for v in h.index]); ax.set_xscale("log")
from matplotlib.ticker import FixedLocator, NullLocator
ax.xaxis.set_major_locator(FixedLocator([0.5, 0.7, 1, 1.5, 2])); ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels(["0.5", "0.7", "1", "1.5", "2"])
ax.set_xlabel("Hazard ratio (มากกว่า 1 = เสี่ยงแย่ลงเร็วขึ้น, น้อยกว่า 1 = ช้าลง)")
ax.set_title("Cox model: แต่ละปัจจัยสัมพันธ์กับการแย่ลงอย่างไร"); ax.grid(axis="y", visible=False)
save(fig, "ckd_model_4_cox_forest.png")

(OUT / "ckd_model_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps(R, ensure_ascii=False, indent=1, default=str))

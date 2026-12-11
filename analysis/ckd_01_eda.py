"""CKD dataset: exploratory data analysis (EDA).
Output: outputs/figures/ckd_eda_*.png and outputs/ckd_eda_stats.json
Run: .venv/Scripts/python analysis/ckd_01_eda.py
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (CKD_PARQUET, OUT, save, ckd_epi_2021, ckd_epi_2009,
                    BLUE, ORANGE, AQUA, TEXT, TEXT2)

df = pd.read_parquet(CKD_PARQUET)
S = {}
S["rows"] = len(df)
S["patients"] = int(df.patientuid.nunique())
S["date_min"], S["date_max"] = str(df.date.min().date()), str(df.date.max().date())
per = df.groupby("patientuid").size()
S["rows_per_patient"] = per.describe().round(1).to_dict()

pt = df.groupby("patientuid").first()
age_idx = (pt.ckd_date - pt.birthdate).dt.days / 365.25
S["age_at_ckd"] = age_idx.describe().round(1).to_dict()
S["female_pct"] = round(100 * (pt.gender == "FEMALE").mean(), 1)
S["identify_by"] = pt.identify_by.value_counts().to_dict()
S["stage_code"] = pt.CKD_stage_code.value_counts().to_dict()
S["insurance_top"] = pt.Insurance_Scheme_Major.value_counts().head(6).to_dict()

last = df.groupby("patientuid").date.max()
S["followup_after_ckd_years"] = ((last - pt.ckd_date).dt.days / 365.25).describe().round(2).to_dict()
first = df.groupby("patientuid").date.min()
S["history_before_ckd_years"] = ((pt.ckd_date - first).dt.days / 365.25).describe().round(2).to_dict()

# ---------- eGFR: hospital value vs recalculated ----------
female = df.gender.eq("FEMALE").values
age_v = ((df.date - df.birthdate).dt.days / 365.25).values
e21 = ckd_epi_2021(df.creatinine, age_v, female)
e09 = ckd_epi_2009(df.creatinine, age_v, female)
m = df.creatinine.notna() & df.egfr.notna()
S["egfr_rows"] = int(df.creatinine.notna().sum())
S["hospital_vs_2009_median_absdiff"] = round(float(np.nanmedian(np.abs(e09[m] - df.egfr[m]))), 2)
S["hospital_vs_2021_median_diff"] = round(float(np.nanmedian(e21[m] - df.egfr[m])), 2)

# ---------- data quality ----------
w, h = df.weight, df.height
S["weight_implausible_rows"] = int(((w < 25) | (w > 250)).sum())
S["height_implausible_rows"] = int(((h < 120) | (h > 210)).sum())
S["weight_height_swapped_like"] = int(((w > 120) & (h < 100)).sum())
S["bmi_implausible_rows"] = int(((df.bmi < 12) | (df.bmi > 70)).sum())
S["creatinine_extreme_rows"] = int(((df.creatinine <= 0) | (df.creatinine > 25)).sum())

# ---------- Figure 1: how patients were labeled at diagnosis ----------
order = ["1", "2", "3.1", "3.2", "4", "5", "5D"]
names = {"1": "1 (ไม่ระบุ?)", "2": "2", "3.1": "3a", "3.2": "3b", "4": "4", "5": "5", "5D": "5D (ฟอกไต?)"}
vc = pt.CKD_stage_code.value_counts().reindex(order)
fig, ax = plt.subplots(figsize=(7, 3.4))
bars = ax.bar([names[k] for k in order], vc.values, color=BLUE, width=0.6)
for b, v in zip(bars, vc.values):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", color=TEXT, fontsize=9)
ax.set_title("จำนวนผู้ป่วยแยกตาม CKD_stage_code (ค่าจากโรงพยาบาล ณ วันวินิจฉัย)")
ax.set_ylabel("จำนวนผู้ป่วย"); ax.grid(axis="x", visible=False)
save(fig, "ckd_eda_1_stage_code.png")

# ---------- Figure 2: what share of patients ever have each lab ----------
labs = ["creatinine", "egfr", "bun", "potassium", "sodium", "chol", "ldl", "hdl", "triglyceride",
        "hemoglobin", "hct", "albumin", "calcium", "phosphorus", "hco3", "chloride", "uacr", "upcr"]
have = df.groupby("patientuid")[labs].count().gt(0).mean().sort_values() * 100
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(have.index, have.values, color=BLUE, height=0.6)
for i, v in enumerate(have.values):
    ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=8, color=TEXT)
ax.set_xlim(0, 110); ax.set_xlabel("% ผู้ป่วยที่มีค่านี้อย่างน้อย 1 ครั้ง")
ax.set_title("ค่าแล็บแต่ละตัวมีข้อมูลในผู้ป่วยกี่เปอร์เซ็นต์"); ax.grid(axis="y", visible=False)
save(fig, "ckd_eda_2_lab_availability.png")
S["lab_availability_pct"] = have.round(1).to_dict()

# ---------- Figure 3: comorbidity prevalence (ever) and timing vs CKD ----------
com = {"t2d": "เบาหวาน", "ht": "ความดันสูง", "dlp": "ไขมันสูง", "cvd": "หลอดเลือดหัวใจ",
       "stroke": "Stroke", "hf": "หัวใจล้มเหลว", "af": "AF", "ami": "AMI", "malignancy": "มะเร็ง"}
fd = df.groupby("patientuid")[list(com)].min()  # first diagnosis date
before = fd.le(pt.ckd_date, axis=0).mean() * 100
after = (fd.gt(pt.ckd_date, axis=0)).mean() * 100
o = (before + after).sort_values().index
fig, ax = plt.subplots(figsize=(7, 4))
y = np.arange(len(o))
ax.barh(y, before[o], color=BLUE, height=0.6, label="วินิจฉัยครั้งแรกก่อน/วันเดียวกับ CKD")
ax.barh(y, after[o], left=before[o] + 0.4, color=ORANGE, height=0.6, label="วินิจฉัยครั้งแรกหลัง CKD")
ax.set_yticks(y, [com[c] for c in o]); ax.set_xlabel("% ผู้ป่วย")
for i, c in enumerate(o):
    ax.text(before[c] + after[c] + 1, i, f"{before[c] + after[c]:.0f}%", va="center", fontsize=8, color=TEXT)
ax.set_title("โรคร่วม: เกิดก่อนหรือหลังวันวินิจฉัย CKD"); ax.legend(loc="lower right", fontsize=8)
ax.grid(axis="y", visible=False)
save(fig, "ckd_eda_3_comorbidity.png")
S["comorbidity_before_pct"] = before.round(1).to_dict(); S["comorbidity_after_pct"] = after.round(1).to_dict()

# ---------- Figure 4: drug classes ----------
drugs = {"anti_ht": "ยาลดความดัน", "anti_lipid": "ยาลดไขมัน", "phos_binder": "ยาจับฟอสเฟต",
         "anti_dm": "ยาเบาหวาน", "ppi": "ยาลดกรด (PPI)", "anti_pl": "ยาต้านเกล็ดเลือด",
         "nsaids": "NSAIDs", "osteo_drug": "ยากระดูกพรุน", "anti_coag": "ยาต้านการแข็งตัวของเลือด"}
dp = df.groupby("patientuid")[list(drugs)].count().gt(0).mean().sort_values() * 100
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh([drugs[c] for c in dp.index], dp.values, color=BLUE, height=0.6)
for i, v in enumerate(dp.values):
    ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=8, color=TEXT)
ax.set_xlim(0, 100); ax.set_xlabel("% ผู้ป่วยที่เคยได้รับ"); ax.grid(axis="y", visible=False)
ax.set_title("กลุ่มยาที่ผู้ป่วยเคยได้รับ")
save(fig, "ckd_eda_4_drugs.png")
S["drug_ever_pct"] = dp.round(1).to_dict()
top = {}
for c in drugs:
    top[c] = df[c].dropna().str.extract(r"^([A-Za-z\-]+)")[0].str.lower().value_counts().head(8).to_dict()
S["drug_top_generic"] = top

# ---------- Figure 5: hospital eGFR vs recalculated ----------
idx = np.flatnonzero(m.values)
rng = np.random.default_rng(0); idx = rng.choice(idx, 20000, replace=False)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, est, ttl, col in [(axs[0], e09, "สูตร CKD-EPI 2009", BLUE), (axs[1], e21, "สูตร CKD-EPI 2021 (ที่จะใช้)", ORANGE)]:
    ax.scatter(est[idx], df.egfr.values[idx], s=3, alpha=0.25, color=col, linewidths=0)
    ax.plot([0, 150], [0, 150], color=TEXT2, lw=1, ls="--")
    ax.set_xlim(0, 150); ax.set_ylim(0, 150); ax.set_title(ttl, fontsize=10)
    ax.set_xlabel("eGFR ที่คำนวณเอง")
axs[0].set_ylabel("eGFR ในข้อมูลโรงพยาบาล")
fig.suptitle("eGFR ของโรงพยาบาลตรงกับสูตรเก่า 2009 (จุดอยู่บนเส้นทแยง)", x=0.02, ha="left",
             fontweight="bold", color=TEXT)
save(fig, "ckd_eda_5_egfr_formula.png")

# ---------- Figure 6: example trajectories (the 2 patients in ckd_sample.csv) ----------
fig, ax = plt.subplots(figsize=(8, 3.6))
sample_ids = pd.read_csv(CKD_PARQUET.parent / "ckd_sample.csv", usecols=["patientuid"]).patientuid.unique()[:2]
for k, (pid, col) in enumerate(zip(sample_ids, [BLUE, ORANGE]), 1):
    d = df[(df.patientuid == pid) & df.creatinine.notna()]
    f_ = d.gender.eq("FEMALE").values; a_ = ((d.date - d.birthdate).dt.days / 365.25).values
    yrs = (d.date - d.ckd_date).dt.days / 365.25
    ax.plot(yrs, ckd_epi_2021(d.creatinine, a_, f_), "-o", ms=3, lw=1.5, color=col, label=f"ผู้ป่วยตัวอย่าง {k}")
for v, lab in [(60, "G3a"), (45, "G3b"), (30, "G4"), (15, "G5")]:
    ax.axhline(v, color=TEXT2, lw=0.7, ls=":"); ax.text(ax.get_xlim()[0], v + 1, lab, fontsize=7, color=TEXT2)
ax.axvline(0, color=TEXT, lw=1); ax.text(0.05, ax.get_ylim()[1] * 0.95, "วันวินิจฉัย CKD", fontsize=8, color=TEXT)
ax.set_xlabel("ปี นับจากวันวินิจฉัย CKD (ติดลบ = ก่อนวินิจฉัย)"); ax.set_ylabel("eGFR")
ax.set_title("ตัวอย่างเส้นทาง eGFR ของผู้ป่วย 2 คนในไฟล์ตัวอย่าง"); ax.legend(fontsize=8)
save(fig, "ckd_eda_6_example_trajectory.png")

(OUT / "ckd_eda_stats.json").write_text(json.dumps(S, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps(S, ensure_ascii=False, indent=1, default=str)[:6000])

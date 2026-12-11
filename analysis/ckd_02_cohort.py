"""CKD: build the cohort, outcome and features for the progression model.

Design (one row per patient):
  index date  = ckd_date (CKD diagnosis date given in the data)
  baseline    = median eGFR (CKD-EPI 2021, recalculated) in the 365 days up to index
  features    = only data dated on/before the index date (no peeking into the future)
  outcome     = PRIMARY "stage progression" (KDIGO "certain drop"):
                  a worse GFR category than baseline AND eGFR <= 75% of baseline,
                  confirmed by the next measurement >= 90 days later.
                SECONDARY "40% decline or kidney failure":
                  eGFR <= 60% of baseline or eGFR < 15, confirmed the same way.
  follow-up   = until the last eGFR measurement (censoring)

Output: outputs/ckd_cohort.parquet (stays local; contains patient-level data)
"""
import json
import numpy as np
import pandas as pd
from common import CKD_PARQUET, OUT, ckd_epi_2021

CONFIRM_DAYS = 90
df = pd.read_parquet(CKD_PARQUET)
df = df.sort_values(["patientuid", "date"]).reset_index(drop=True)
flow = {"0_all_patients": int(df.patientuid.nunique())}

pt = df.groupby("patientuid").first()[["ckd_date", "birthdate", "gender", "identify_by",
                                        "CKD_stage_code", "Insurance_Scheme_Major"]]

# ---------------- eGFR series (one value per patient-day) ----------------
e = df.loc[df.creatinine.notna() & (df.creatinine > 0), ["patientuid", "date", "creatinine", "gender", "birthdate"]]
e = e.assign(egfr=ckd_epi_2021(e.creatinine, (e.date - e.birthdate).dt.days / 365.25, e.gender.eq("FEMALE")))
e = e.groupby(["patientuid", "date"], as_index=False).egfr.median()
e = e.merge(pt[["ckd_date"]], left_on="patientuid", right_index=True)
e["t"] = (e.date - e.ckd_date).dt.days

# baseline: median eGFR within [-365, 0] days
b = e[(e.t >= -365) & (e.t <= 0)].groupby("patientuid").egfr.agg(egfr_base="median", egfr_n_prev1y="size")
pt = pt.join(b)

# ---------------- exclusions ----------------
pt["age_index"] = (pt.ckd_date - pt.birthdate).dt.days / 365.25
keep = pt.copy()
keep = keep[keep.CKD_stage_code != "5D"];            flow["1_excl_dialysis_code_5D"] = int(len(keep))
keep = keep[keep.age_index >= 18];                    flow["2_age_ge_18"] = int(len(keep))
keep = keep[keep.egfr_base.notna()];                  flow["3_has_baseline_egfr"] = int(len(keep))
keep = keep[keep.egfr_base >= 15];                    flow["4_baseline_egfr_ge_15"] = int(len(keep))
post = e[e.t > 0].groupby("patientuid").t.max()
keep = keep[keep.index.isin(post[post >= CONFIRM_DAYS].index)]
flow["5_followup_egfr_ge_90d"] = int(len(keep))

# ---------------- outcomes ----------------
def stage_rank(x):
    return np.select([x >= 90, x >= 60, x >= 45, x >= 30, x >= 15], [0, 1, 2, 3, 4], 5)

ef = e[(e.t > 0) & e.patientuid.isin(keep.index)].merge(keep[["egfr_base"]], left_on="patientuid", right_index=True)
ef["prim"] = (stage_rank(ef.egfr.values) > stage_rank(ef.egfr_base.values)) & (ef.egfr <= 0.75 * ef.egfr_base)
ef["sec"] = (ef.egfr <= 0.60 * ef.egfr_base) | (ef.egfr < 15)
ef["kf"] = ef.egfr < 15

res = {}
for pid, g in ef.groupby("patientuid", sort=False):
    t = g.t.values
    nxt = np.searchsorted(t, t + CONFIRM_DAYS)          # index of first measurement >= 90 days later
    has = nxt < len(t)
    out = {"t_last": int(t[-1])}
    for name in ("prim", "sec", "kf"):
        c = g[name].values
        ok = c & has
        ok[has] &= c[nxt[has]]
        i = np.flatnonzero(ok)
        out[f"{name}_event"] = int(len(i) > 0)
        out[f"{name}_time"] = int(t[i[0]]) if len(i) else int(t[-1])
    res[pid] = out
cohort = keep.join(pd.DataFrame.from_dict(res, orient="index"))

# ---------------- features (data on/before index only) ----------------
pre = df[df.patientuid.isin(cohort.index)].copy()  # ckd_date is already a column of df
pre["t"] = (pre.date - pre.ckd_date).dt.days
pre = pre[pre.t <= 0]
p1 = pre[pre.t >= -365]

F = pd.DataFrame(index=cohort.index)
F["age"] = cohort.age_index
F["female"] = cohort.gender.eq("FEMALE").astype(int)
ins = cohort.Insurance_Scheme_Major.fillna("")
F["ins_csmbs"] = ins.str.contains("กรมบัญชีกลาง|ต้นสังกัด").astype(int)
F["ins_uc"] = ins.str.contains("สปสช").astype(int)
F["ins_selfpay"] = ins.str.contains("ชำระเงินเอง").astype(int)
F["diag_by_lab"] = cohort.identify_by.eq("lab").astype(int)
F["egfr_base"] = cohort.egfr_base
F["egfr_n_prev1y"] = cohort.egfr_n_prev1y

# eGFR slope over the 2 years before index (mL/min/1.73m2 per year)
w = e[(e.t >= -730) & (e.t <= 0) & e.patientuid.isin(cohort.index)].copy()
w["x"] = w.t / 365.25
g = w.groupby("patientuid")
n, sx, sy = g.size(), g.x.sum(), g.egfr.sum()
sxx, sxy = g.x.apply(lambda s: (s ** 2).sum()), (w.x * w.egfr).groupby(w.patientuid).sum()
span = g.x.max() - g.x.min()
slope = (n * sxy - sx * sy) / (n * sxx - sx ** 2)
F["egfr_slope_prev2y"] = slope.where((n >= 2) & (span >= 0.5))
F["egfr_min_prev1y"] = e[(e.t >= -365) & (e.t <= 0)].groupby("patientuid").egfr.min()

# last lab value in the year before index
labs = ["bun", "hemoglobin", "albumin", "potassium", "sodium", "hco3", "chloride", "calcium",
        "phosphorus", "chol", "ldl", "hdl", "triglyceride", "uacr", "upcr"]
last = p1.groupby("patientuid")[labs].last()
for c in labs:
    F[c] = last[c]
for c in ("uacr", "upcr", "triglyceride"):
    F[c] = np.log1p(F[c].clip(lower=0))
F = F.rename(columns={"uacr": "log_uacr", "upcr": "log_upcr", "triglyceride": "log_tg"})

# BMI: last plausible value within 2 years
bm = pre[(pre.t >= -730) & pre.bmi.between(12, 70)].groupby("patientuid").bmi.last()
F["bmi"] = bm

# comorbidities diagnosed on/before index
for c in ["t2d", "ht", "dlp", "cvd", "stroke", "hf", "af", "ami", "malignancy"]:
    F[f"hx_{c}"] = pre.groupby("patientuid")[c].count().gt(0).reindex(F.index, fill_value=False).astype(int)

# drug classes from drug NAMES (the source columns mix classes, e.g. amlodipine sits in anti_lipid)
DRUG_COLS = ["anti_coag", "anti_dm", "anti_ht", "anti_lipid", "anti_pl", "nsaids", "osteo_drug", "phos_binder", "ppi"]
CLASSES = {
    "rasi": r"sartan|cozaar|loranta|diovan|aprovel|micardis|blopress|olmetec|pril\b|pril |enaril|แอนนาพริล|entresto|coversyl|tritace",
    "ccb": r"amlodipine|madiplot|nifedip|lercadip|dilizem|diltiazem|norvasc|caduet|felodipine|plendil|manidipine|adalat",
    "betablocker": r"caraten|carvedilol|metoprolol|propranolol|atenolol|prenolol|bisoprolol|concor|nebivolol",
    "diuretic": r"furosemide|lasix|spironolactone|aldactone|hctz|hydrochlorothiazide|amilozide|indapamide|dichlotride",
    "statin": r"statin|livalo|vivacor|mevalotin|crestor|caduet|lipitor|zocor",
    "sglt2i": r"jardiance|empagliflozin|forxiga|dapagliflozin|xigduo|canagliflozin|invokana|glyxambi",
    "metformin": r"metformin|siamformet|glucophage|janumet|xigduo|galvusmet|jardiance duo",
    "insulin": r"insulin|lantus|novomix|mixtard|actrapid|novorapid|toujeo|insulatard|semglee|humulin|levemir|tresiba|humalog|ryzodeg",
    "sulfonylurea": r"glipizide|diamicron|gliclazide|amaryl|glimepiride|glibenclamide|daonil|minidiab",
    "dpp4i": r"trajenta|linagliptin|januvia|sitagliptin|janumet|galvus|vildagliptin|zemiglo|gemigliptin|onglyza",
}
drug_long = p1.melt(id_vars="patientuid", value_vars=DRUG_COLS).dropna()
drug_long["value"] = drug_long.value.str.lower()
for k, pat in CLASSES.items():
    F[f"rx_{k}"] = drug_long[drug_long.value.str.contains(pat, regex=True)].groupby("patientuid").size().gt(0) \
        .reindex(F.index, fill_value=False).astype(int)
for col, k in [("nsaids", "nsaid"), ("ppi", "ppi"), ("anti_pl", "antiplatelet"),
               ("anti_coag", "anticoag"), ("phos_binder", "phos_binder")]:
    F[f"rx_{k}"] = p1.groupby("patientuid")[col].count().gt(0).reindex(F.index, fill_value=False).astype(int)
F["n_antihtn_classes"] = F[["rx_rasi", "rx_ccb", "rx_betablocker", "rx_diuretic"]].sum(axis=1)
F["visits_prev1y"] = p1.groupby("patientuid").date.nunique().reindex(F.index, fill_value=0)

cohort = cohort.join(F.drop(columns=["egfr_base", "egfr_n_prev1y"]))
cohort["index_year"] = cohort.ckd_date.dt.year
cohort.to_parquet(OUT / "ckd_cohort.parquet")

summ = {"flow": flow,
        "n": int(len(cohort)),
        "primary_events": int(cohort.prim_event.sum()),
        "secondary_events": int(cohort.sec_event.sum()),
        "kidney_failure_events": int(cohort.kf_event.sum()),
        "followup_years_median": round(float(cohort.t_last.median() / 365.25), 2),
        "baseline_egfr": cohort.egfr_base.describe().round(1).to_dict(),
        "drug_class_pct": {c: round(100 * cohort[c].mean(), 1) for c in cohort if c.startswith("rx_")},
        "missing_pct": {c: round(100 * cohort[c].isna().mean(), 1) for c in F.columns if cohort[c].isna().any()}}
(OUT / "ckd_cohort_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(summ, ensure_ascii=False, indent=1))

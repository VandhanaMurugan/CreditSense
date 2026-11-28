"""N17: domain-expert rule audit and manual expert review pack (no AI judge anywhere).

Why: the guide's Review 3 comment - an evaluation framework alone is not enough; show manual (human) expertise as well, and
do not rely on an LLM judge. CreditSense's labels are recorded loan outcomes, so its ground truth already needs no AI. This step
adds the expert's view in two non-AI forms:

  Part A - an expert rule audit. Rules a credit-risk practitioner would write down, checked by deterministic code on the
           released v2.0.0 model. The model, the bundle and every earlier result are unchanged: this step only reads them.
  Part B - a manual review pack: 40 test applicants (stratified by decision) for a credit analyst to label by hand, blind to the
           model's decision and to the outcome, plus a scoring script (expert_review/score_review.py) that reports agreement
           (Cohen's kappa) once the labels are filled in. No labels are invented here.

PASS MARKS - written before the first run (main policy r 5, c 0.2, budget 20%, cap 10%; 2,000 test applicants, seed 42):
  E1  Direction rules ("risk must not fall when delinquency or utilisation rises"). Adding one late payment of each kind, or
      +0.30 utilisation, must not lower the PD for at least 95% of applicants, for each of the four changes separately.
  E2  Age is never given as an adverse-action reason: 100% of 500 referred or declined applicants.
  E3  A declined applicant with any late payment has a delinquency reason as the top adverse-action reason in at least 80% of cases.
  E4  Knock-out rule: at most 2% of auto-approved applicants have one or more payments 90+ days late.
Results are reported as met or not met, whatever they are.
"""
import os, sys, json, time
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from p2_common import ROOT, OUT, SEED, save_json
from creditsense.serve import CreditSense, _CANDIDATES
from creditsense.features import RAW_INPUTS, to_model_frame
from creditsense.policy import decide_triage, APPROVE, REFER, DECLINE, LABELS

t0 = time.time(); TARGET = "SeriousDlqin2yrs"
MARKS = {"E1_min_share": 0.95, "E2_share": 1.0, "E3_min_share": 0.80, "E4_max_share": 0.02}
cs = CreditSense(_CANDIDATES[-1]); b = cs.b; pol = cs.policy()

raw = pd.read_csv(os.path.join(ROOT, "data", "GiveMeSomeCredit_dataset.csv"), index_col=0); raw = raw[raw["age"] > 0]
_, test = train_test_split(raw, test_size=0.25, random_state=42, stratify=raw[TARGET])
assert np.array_equal(test[TARGET].values, b["y_test"]), "test split differs from the released bundle"
p_all = b["p_test"]; dec_all = decide_triage(p_all, pol["r"], pol["c"], pol["cap"], pol["cut"])
rng = np.random.default_rng(SEED)

# ---------------- Part A, E1: direction rules
idx = rng.choice(len(test), 2000, replace=False); base = test.iloc[idx][RAW_INPUTS].reset_index(drop=True)
p0 = cs.pd(base); e1 = {}
changes = {"one more 30-59 day late payment": ("NumberOfTime30-59DaysPastDueNotWorse", 1),
           "one more 60-89 day late payment": ("NumberOfTime60-89DaysPastDueNotWorse", 1),
           "one more 90+ day late payment": ("NumberOfTimes90DaysLate", 1),
           "utilisation +0.30": ("RevolvingUtilizationOfUnsecuredLines", 0.30)}
for name, (col, step) in changes.items():
    x = base.copy(); x[col] = x[col] + step; p1 = cs.pd(x)
    share = float(np.mean(p1 >= p0 - 1e-12))
    e1[name] = {"share_pd_not_lower": round(share, 4), "median_pd_change_pp": round(float(np.median(p1 - p0)) * 100, 3),
                "met": share >= MARKS["E1_min_share"]}

# ---------------- Part A, E2 and E3: reason codes on 500 adverse cases
adv = np.where(dec_all != APPROVE)[0]; adv_s = rng.choice(adv, 500, replace=False)
X_adv = to_model_frame(test.iloc[adv_s][RAW_INPUTS], b["cleaning"], b["features"])
phi = cs.explainer.shap_logodds(X_adv)
reasons = [cs.explainer.reasons(row, top=4, raises_only=True) for row in phi]
age_cited = sum(any(r["code"] == "age" for r in rs) for rs in reasons)
DELINQ = {"serious_delinquency", "late_30_59", "late_60_89", "delinquency_history"}
late_any = (test.iloc[adv_s][["NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse",
                              "NumberOfTimes90DaysLate"]].sum(axis=1) > 0).values
declined = dec_all[adv_s] == DECLINE
sel = np.where(late_any & declined)[0]
top_delinq = [bool(reasons[i]) and reasons[i][0]["code"] in DELINQ for i in sel]
e2 = {"n_adverse_checked": 500, "age_cited": int(age_cited), "share_never_cited": round(1 - age_cited / 500, 4),
      "met": age_cited == 0}
e3 = {"n_declined_with_late_payment": int(len(sel)), "share_top_reason_delinquency": round(float(np.mean(top_delinq)), 4),
      "met": float(np.mean(top_delinq)) >= MARKS["E3_min_share"]}

# ---------------- Part A, E4: knock-out rule on the full test set
appr = dec_all == APPROVE
ko = float(np.mean(test["NumberOfTimes90DaysLate"].values[appr] >= 1))
e4 = {"n_auto_approved": int(appr.sum()), "share_with_90plus_late": round(ko, 4), "met": ko <= MARKS["E4_max_share"]}

# ---------------- Part B: manual review pack (blind)
pack_dir = os.path.join(ROOT, "phase2", "expert_review"); os.makedirs(pack_dir, exist_ok=True)
picks = np.concatenate([rng.choice(np.where(dec_all == k)[0], n, replace=False) for k, n in ((APPROVE, 14), (REFER, 13), (DECLINE, 13))])
rng.shuffle(picks)
cases = test.iloc[picks][RAW_INPUTS + ["DebtRatio", "MonthlyIncome", "NumberOfDependents"]].reset_index(drop=True)
cases.insert(0, "case_id", [f"R{i + 1:02d}" for i in range(len(picks))])
blank = cases.copy(); blank["expert_decision (approve/refer/decline)"] = ""; blank["expert_main_reason"] = ""; blank["expert_notes"] = ""
blank.to_csv(os.path.join(pack_dir, "review_cases_blind.csv"), index=False)
X_pk = to_model_frame(test.iloc[picks][RAW_INPUTS], b["cleaning"], b["features"]); phi_pk = cs.explainer.shap_logodds(X_pk)
key = pd.DataFrame({"case_id": cases["case_id"], "model_pd": np.round(p_all[picks], 4),
                    "model_decision": [LABELS[d] for d in dec_all[picks]],
                    "model_top_reason": [(cs.explainer.reasons(r, top=1, raises_only=True) or [{"text": ""}])[0]["text"] for r in phi_pk],
                    "observed_default": b["y_test"][picks].astype(int)})
key.to_csv(os.path.join(pack_dir, "review_key_do_not_share.csv"), index=False)

res = {"step": "p2_step20_expert_rule_audit", "pass_marks": MARKS, "policy": {k: pol[k] for k in ("r", "c", "rho", "alpha")},
       "E1_direction_rules": e1, "E2_age_not_a_reason": e2, "E3_delinquent_declines_explained": e3, "E4_knockout_90plus": e4,
       "verdict": {"E1": all(v["met"] for v in e1.values()), "E2": e2["met"], "E3": e3["met"], "E4": e4["met"]},
       "review_pack": {"cases": int(len(picks)), "by_model_decision": {"approve": 14, "refer": 13, "decline": 13},
                       "blind_file": "phase2/expert_review/review_cases_blind.csv",
                       "key_file": "phase2/expert_review/review_key_do_not_share.csv",
                       "labels_collected": 0, "note": "No expert labels exist yet; none are invented. Score with score_review.py once filled."},
       "model_changed": False, "seconds": round(time.time() - t0, 1)}
save_json(res, "p2_step20_expert_rule_audit.json")
print(json.dumps(res["verdict"], indent=1)); print(json.dumps({k: res[k] for k in ("E1_direction_rules", "E2_age_not_a_reason", "E3_delinquent_declines_explained", "E4_knockout_90plus")}, indent=1))

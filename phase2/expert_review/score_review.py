"""Score the manual expert review (Part B of p2_step20). No AI is involved.

1. Give review_cases_blind.csv to a credit analyst. They fill `expert_decision (approve/refer/decline)` for every case,
   without seeing the model's decision or the outcome, and save it as review_cases_labelled.csv in this folder.
2. Run:  python phase2/expert_review/score_review.py
It reports agreement between the expert and the model (raw agreement and Cohen's kappa), and, for each of them,
the share of later defaulters they would have auto-approved. Results go to phase2/outputs/p2_expert_review_scores.json.
"""
import os, json
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.dirname(HERE), "outputs")
COL = "expert_decision (approve/refer/decline)"
lab = pd.read_csv(os.path.join(HERE, "review_cases_labelled.csv")); key = pd.read_csv(os.path.join(HERE, "review_key_do_not_share.csv"))
df = key.merge(lab[["case_id", COL]], on="case_id"); df[COL] = df[COL].str.strip().str.lower()
bad = df[~df[COL].isin(["approve", "refer", "decline"])]
if len(bad): raise SystemExit(f"Unlabelled or invalid cases: {', '.join(bad.case_id)}")
order = ["approve", "refer", "decline"]
d = df[df.observed_default == 1]
res = {"n_cases": int(len(df)), "raw_agreement": round(float((df[COL] == df.model_decision).mean()), 3),
       "cohen_kappa": round(float(cohen_kappa_score(df[COL], df.model_decision, labels=order)), 3),
       "confusion_expert_rows_model_cols": confusion_matrix(df[COL], df.model_decision, labels=order).tolist(),
       "defaulters_auto_approved": {"expert": round(float((d[COL] == "approve").mean()), 3) if len(d) else None,
                                    "model": round(float((d.model_decision == "approve").mean()), 3) if len(d) else None,
                                    "n_defaulters": int(len(d))},
       "note": "40 cases: a small sample. Report it as a qualitative check, with the kappa, not as a test of the guarantee."}
json.dump(res, open(os.path.join(OUT, "p2_expert_review_scores.json"), "w"), indent=2); print(json.dumps(res, indent=2))

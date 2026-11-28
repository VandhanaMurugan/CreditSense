"""Expert rule audit (phase2/p2_step20): every verdict must follow from its own numbers and pass mark, the model must be the
released one, and the manual review pack must be blind (no model decision or outcome in the file given to the expert)."""
import json, os
import pandas as pd, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "phase2", "outputs"); PACK = os.path.join(ROOT, "phase2", "expert_review")


def load():
    p = os.path.join(OUT, "p2_step20_expert_rule_audit.json")
    if not os.path.exists(p): pytest.skip("p2_step20 not generated")
    return json.load(open(p))


def test_expert_verdicts_follow_from_the_numbers():
    r = load(); m, v = r["pass_marks"], r["verdict"]
    assert v["E1"] == all(x["share_pd_not_lower"] >= m["E1_min_share"] for x in r["E1_direction_rules"].values())
    assert v["E2"] == (r["E2_age_not_a_reason"]["age_cited"] == 0)
    assert v["E3"] == (r["E3_delinquent_declines_explained"]["share_top_reason_delinquency"] >= m["E3_min_share"])
    assert v["E4"] == (r["E4_knockout_90plus"]["share_with_90plus_late"] <= m["E4_max_share"])
    assert r["model_changed"] is False and r["review_pack"]["labels_collected"] == 0


def test_review_pack_is_blind_and_complete():
    blind = pd.read_csv(os.path.join(PACK, "review_cases_blind.csv")); key = pd.read_csv(os.path.join(PACK, "review_key_do_not_share.csv"))
    assert len(blind) == len(key) == 40 and list(blind.case_id) == list(key.case_id)
    assert not {"model_pd", "model_decision", "observed_default", "SeriousDlqin2yrs"} & set(blind.columns)
    assert key.model_decision.value_counts().to_dict() == {"approve": 14, "refer": 13, "decline": 13}

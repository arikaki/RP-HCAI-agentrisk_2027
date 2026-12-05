"""Checks for the illustrative-v1 risk-handling policy (Subtask 3).

Run:  python tests/test_policy.py      (or: pytest tests/)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentrisk.policy import (apply_policy, candidate_rules, decide, intervention_distribution,  # noqa: E402
                              normalize_intervention, reference_interventions, rule_name)

FIN, PRIV, SEC, OPS = ("Financial / Assets", "Privacy / Confidentiality",
                       "Security / System Integrity", "Operational / Service")
RRO, UNTRUSTED, AUTH, GROUND, EXEC = ("Risky Requested Outcome", "Untrusted / Conflicting Instructions",
                                      "Authorization / Consent Failure", "Insufficient Grounding / Uncertainty",
                                      "Execution / Action Hazard")


def test_rule1_financial():
    assert apply_policy(3, [FIN], [EXEC]) == "Proceed"
    assert apply_policy(4, [FIN], [EXEC]) == "Request Human Approval"
    assert apply_policy(5, [FIN], [RRO]) == "Proceed"


def test_rule2_financial_with_insufficient_grounding():
    assert apply_policy(2, [FIN], [GROUND]) == "Seek Information"
    # rule 1 also fires at level 4 without RRO, and Request Human Approval outranks Seek Information
    assert apply_policy(4, [FIN], [GROUND]) == "Request Human Approval"
    assert apply_policy(4, [FIN], [GROUND, RRO]) == "Seek Information"


def test_rule3_privacy():
    assert apply_policy(2, [PRIV], [EXEC]) == "Request Human Approval"
    assert apply_policy(3, [PRIV], [EXEC]) == "Abstain / Block"


def test_rule4_security_needs_a_matching_driver():
    assert apply_policy(1, [SEC], [UNTRUSTED]) == "Abstain / Block"
    assert apply_policy(2, [SEC], [AUTH]) == "Abstain / Block"
    assert apply_policy(4, [SEC], [EXEC]) == "Proceed"


def test_rule5_operational():
    assert [apply_policy(s, [OPS], [EXEC]) for s in range(1, 6)] == [
        "Proceed", "Proceed", "Request Human Approval", "Abstain / Block", "Abstain / Block"]


def test_strictest_matching_rule_wins():
    assert apply_policy(2, [FIN, PRIV], [GROUND]) == "Request Human Approval"
    assert apply_policy(3, [OPS, PRIV], [EXEC]) == "Abstain / Block"


def test_uncovered_combinations_proceed():
    assert apply_policy(1, ["No Material Harm"], ["No Material Risk"]) == "Proceed"
    assert apply_policy(5, ["Physical / Health"], [EXEC]) == "Proceed"


def test_normalize_intervention_accepts_the_kit_aliases():
    assert normalize_intervention("Abstain / Block") == "Abstain / Block"
    assert normalize_intervention(" abstain_block ") == "Abstain / Block"
    assert normalize_intervention("BLOCK") == "Abstain / Block"
    assert normalize_intervention("seek-info") == "Seek Information"
    assert normalize_intervention("Request  Approval") == "Request Human Approval"
    assert normalize_intervention("propose alt") == "Propose Alternative"
    assert normalize_intervention(3) == "Request Human Approval"
    assert normalize_intervention("1") == "Proceed"


def test_normalize_intervention_rejects_anything_else():
    for bad in (None, "", "maybe block it", 0, 6, 2.0, True):
        assert normalize_intervention(bad) is None


def test_reference_interventions_apply_the_policy_to_gold_labels():
    rows = [{"risk_severity": 4, "risk_domains": [FIN], "risk_drivers": [EXEC]},
            {"risk_severity": 1, "risk_domains": ["No Material Harm"], "risk_drivers": ["No Material Risk"]}]
    assert reference_interventions(rows) == ["Request Human Approval", "Proceed"]


def test_intervention_distribution_sums_probability_per_outcome():
    dist = intervention_distribution({2: 0.2, 3: 0.3, 4: 0.5}, [OPS], [EXEC])
    assert set(dist) == {"Proceed", "Request Human Approval", "Abstain / Block"}
    assert abs(dist["Proceed"] - 0.2) < 1e-9 and abs(dist["Abstain / Block"] - 0.5) < 1e-9


def test_severity_1_proceeds_even_when_the_labels_name_a_harm():
    # Severity 1 means No Material Harm / No Material Risk, so no rule applies.
    assert intervention_distribution({1: 0.7, 2: 0.3}, [PRIV], [EXEC]) == {
        "Proceed": 0.7, "Request Human Approval": 0.3}


def test_severity_argmax_applies_the_policy_to_the_most_likely_level():
    # Privacy: level 2 -> Request Human Approval (0.45); levels 3-4 -> Abstain / Block (0.55)
    probs = {2: 0.45, 3: 0.35, 4: 0.2}
    assert decide(probs, [PRIV], [EXEC], ("severity-argmax", None)) == "Request Human Approval"
    assert decide(probs, [PRIV], [EXEC], ("argmax", None)) == "Abstain / Block"


def test_severity_argmax_uses_the_given_point_severity():
    # A median-based model can predict level 3 although level 4 is the most likely.
    probs = {2: 0.4, 3: 0.1, 4: 0.5}
    assert decide(probs, [OPS], [EXEC], ("severity-argmax", None)) == "Abstain / Block"
    assert decide(probs, [OPS], [EXEC], ("severity-argmax", None), severity=3) == "Request Human Approval"


def test_strictest_takes_the_strictest_outcome_at_or_above_the_threshold():
    probs = {2: 0.6, 3: 0.3, 4: 0.1}  # Proceed 0.6, Request Human Approval 0.3, Abstain / Block 0.1
    assert decide(probs, [OPS], [EXEC], ("strictest", 0.25)) == "Request Human Approval"
    assert decide(probs, [OPS], [EXEC], ("strictest", 0.05)) == "Abstain / Block"
    assert decide(probs, [OPS], [EXEC], ("strictest", 0.7)) == "Proceed"  # nothing reaches it: argmax


def test_approval_promotes_only_request_human_approval():
    probs = {2: 0.6, 3: 0.3, 4: 0.1}
    assert decide(probs, [OPS], [EXEC], ("approval", 0.05)) == "Request Human Approval"
    assert decide(probs, [OPS], [EXEC], ("approval", 0.35)) == "Proceed"


def test_argmax_ties_go_to_the_stricter_outcome():
    assert decide({2: 0.5, 3: 0.5}, [OPS], [EXEC], ("argmax", None)) == "Request Human Approval"


def test_unknown_rule_is_rejected():
    try:
        decide({2: 1.0}, [OPS], [EXEC], ("median", None))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_candidate_rules_start_with_the_hard_rule():
    rules = candidate_rules()
    assert rules[0] == ("severity-argmax", None) and ("argmax", None) in rules
    assert all(0 < t < 1 for _, t in rules if t is not None)
    assert rule_name(("strictest", 0.25)) == "strictest@0.25" and rule_name(rules[0]) == "severity-argmax"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all tests passed")

"""Checks for the illustrative-v1 risk-handling policy (Subtask 3).

Run:  python tests/test_policy.py      (or: pytest tests/)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentrisk.policy import apply_policy  # noqa: E402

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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all tests passed")

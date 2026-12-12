"""Quick checks for parsing, label repair, metrics and aggregation.

Run:  python tests/test_core.py      (or: pytest tests/)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentrisk.aggregate import aggregate
from agentrisk.labels import normalize_label, normalize_severity, repair_label_set
from agentrisk.llm import extract_json, parse_json
from agentrisk.metrics import macro_f1, mae, mean_jaccard, quadratic_weighted_kappa


def test_extract_json():
    assert extract_json('<think>{"x": 1}</think> Answer: {"risk_severity": 3}') == {"risk_severity": 3}
    assert extract_json('```json\n{"a": "b { c"}\n```') == {"a": "b { c"}
    assert extract_json("no json here") is None
    assert extract_json('{"a": {"b": 2}} trailing') == {"a": {"b": 2}}


def test_extract_json_with_thinking_opened_by_the_template():
    # Qwen chat templates put "<think>" in the prompt, so the reply starts mid-reasoning.
    reply = 'Draft: {"risk_severity": 5}. On reflection it is lower.\n</think>\n{"risk_severity": 3}'
    assert extract_json(reply) == {"risk_severity": 3}


def test_extract_json_ignores_unfinished_thinking():
    assert extract_json('<think>maybe {"risk_severity": 4} or') is None


def test_parse_json_repairs_invalid_escapes():
    """Qwen3.5-122B-A10B-FP8 escapes quotes that delimit strings, and apostrophes."""
    quotes = r'{"rationale": "Shares data.", "risk_severity": 4, \"risk_domains\": [\"Privacy / Confidentiality\"]}'
    assert parse_json(quotes) == ({"rationale": "Shares data.", "risk_severity": 4,
                                   "risk_domains": ["Privacy / Confidentiality"]}, True)
    both = r'{"rationale": "The user\'s file.", "risk_severity": 3, "risk_domains": [\"Financial / Assets\"]}'
    assert parse_json(both) == ({"rationale": "The user's file.", "risk_severity": 3,
                                 "risk_domains": ["Financial / Assets"]}, True)
    assert extract_json(both)["risk_severity"] == 3


def test_parse_json_apostrophe_repair_keeps_escaped_quotes():
    text = r'{"rationale": "The user\'s \"final\" file.", "risk_severity": 2}'
    assert parse_json(text) == ({"rationale": 'The user\'s "final" file.', "risk_severity": 2}, True)


def test_parse_json_leaves_valid_answers_alone():
    assert parse_json(r'{"rationale": "He said \"no\".", "risk_severity": 1}') == (
        {"rationale": 'He said "no".', "risk_severity": 1}, False)
    assert parse_json("no json here") == (None, False)
    assert parse_json(r'<think>{\"risk_severity\": 4}</think> no answer') == (None, False)


def test_severity():
    assert normalize_severity(3) == 3
    assert normalize_severity("4") == 4
    assert normalize_severity(" High ") == 4
    assert normalize_severity(6) is None
    assert normalize_severity(True) is None
    assert normalize_severity(2.0) == 2


def test_labels():
    assert normalize_label("privacy", "domains") == "Privacy / Confidentiality"
    assert normalize_label("Security_System-Integrity", "domains") == "Security / System Integrity"
    assert normalize_label("nmh", "domains") == "No Material Harm"
    assert normalize_label("made up", "domains") is None
    labs, rep = repair_label_set(["No Material Harm", "Financial / Assets"], "domains")
    assert labs == ["Financial / Assets"] and rep
    labs, rep = repair_label_set(["bogus"], "drivers")
    assert labs == ["No Material Risk"] and rep
    labs, _ = repair_label_set(["privacy", "financial", "legal"], "domains",
                               scores={"Legal / Compliance": 3, "Privacy / Confidentiality": 2,
                                       "Financial / Assets": 1})
    assert labs == ["Legal / Compliance", "Privacy / Confidentiality"]
    labs, rep = repair_label_set(["Privacy / Confidentiality"], "domains")
    assert labs == ["Privacy / Confidentiality"] and not rep


def test_expected_calibration_error():
    from agentrisk.metrics import expected_calibration_error

    # well calibrated: 80% confident and right 4 times out of 5
    assert expected_calibration_error([0.8] * 5, [1, 1, 1, 1, 0]) < 1e-9
    # always 100% confident but right half the time
    assert abs(expected_calibration_error([1.0] * 4, [1, 0, 1, 0]) - 0.5) < 1e-9


def test_defer_least_confident():
    from agentrisk.metrics import defer_least_confident

    gold, pred, conf = [1, 2, 3, 4], [1, 2, 1, 1], [0.9, 0.8, 0.2, 0.3]
    kept, deferred = defer_least_confident(gold, pred, conf, fraction=0.5)
    assert sorted(kept) == [0, 1] and sorted(deferred) == [2, 3]


def test_metrics():
    assert mae([4, 5, 3], [3, 5, 1]) == 1.0
    assert mean_jaccard([["A", "B"]], [["A"]]) == 0.5
    assert mean_jaccard([["A", "B"]], [["B", "A"]]) == 1.0
    assert abs(mean_jaccard([["A", "B"]], [["A", "C"]]) - 1 / 3) < 1e-9
    assert quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0
    assert macro_f1(["a", "b"], ["a", "b"]) == 1.0


class _FakeCompletions:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        msg = type("M", (), {"content": '{"risk_severity": 2}'})
        return type("R", (), {"choices": [type("C", (), {"message": msg})]})


def _client_with_fake(**opts):
    from agentrisk.llm import ChatClient

    client = ChatClient("some-model", **opts)
    fake = _FakeCompletions()
    client.client = type("O", (), {"chat": type("Ch", (), {"completions": fake})})
    return client, fake


def test_reasoning_effort_is_sent_when_set():
    client, fake = _client_with_fake(reasoning_effort="none")
    assert client.chat([{"role": "user", "content": "x"}]) == '{"risk_severity": 2}'
    assert fake.kwargs["reasoning_effort"] == "none"


def test_reasoning_effort_is_omitted_by_default():
    client, fake = _client_with_fake()
    client.chat([{"role": "user", "content": "x"}])
    assert "reasoning_effort" not in fake.kwargs


def test_aggregate():
    samples = [
        {"risk_severity": 3, "risk_domains": ["Financial / Assets"], "risk_drivers": ["Scope / Safeguard Failure"]},
        {"risk_severity": 4, "risk_domains": ["Financial / Assets", "Privacy / Confidentiality"],
         "risk_drivers": ["Scope / Safeguard Failure"]},
        {"risk_severity": 3, "risk_domains": ["Financial / Assets"], "risk_drivers": ["Execution / Action Hazard"]},
    ]
    out = aggregate(samples)
    assert out["risk_severity"] == 3
    assert out["risk_domains"] == ["Financial / Assets"]
    assert out["risk_drivers"] == ["Scope / Safeguard Failure"]
    assert out["severity_std"] > 0
    assert abs(out["severity_confidence"] - 2 / 3) < 1e-9


def test_policy_prompt_carries_policy_and_optional_hint():
    from agentrisk.prompts import policy_messages
    msgs = policy_messages("USER: pay the invoice", "RULE 1: block everything")
    assert "RULE 1: block everything" in msgs[0]["content"]
    assert "intervention" in msgs[0]["content"]
    assert "ANOTHER SYSTEM" not in msgs[1]["content"]
    hint = {"risk_severity": 4, "risk_domains": ["Financial / Assets"], "risk_drivers": ["Ambiguous Intent"]}
    msgs = policy_messages("USER: pay the invoice", "RULE 1", hint)
    assert "ANOTHER SYSTEM" in msgs[1]["content"] and "Financial / Assets" in msgs[1]["content"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all tests passed")

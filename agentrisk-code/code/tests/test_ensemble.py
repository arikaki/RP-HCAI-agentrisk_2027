"""Unit tests for agentrisk.ensemble. Run: python tests/test_ensemble.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentrisk.ensemble import choose, combine, label_options, mean_severity, severity_options  # noqa: E402
from agentrisk.metrics import mae  # noqa: E402


def _rows(**by_id):
    return {i: {"example_id": i, **fields} for i, fields in by_id.items()}


def test_mean_severity_rounds_ties_up():
    assert mean_severity(3, 3) == 3
    assert mean_severity(3, 4) == 4
    assert mean_severity(1, 4) == 3


def test_severity_options_has_singles_and_pairs():
    systems = {
        "a": _rows(x={"risk_severity": 2}, y={"risk_severity": 4}),
        "b": _rows(x={"risk_severity": 3}, y={"risk_severity": 4}),
        "labels-only": _rows(x={"risk_domains": ["Financial / Assets"]}),
    }
    opts = severity_options(systems)
    assert set(opts) == {"a", "b", "a+b"}
    assert opts["a+b"] == {"x": 3, "y": 4}


def test_label_options_only_systems_with_the_field():
    systems = {"a": _rows(x={"risk_severity": 2}), "b": _rows(x={"risk_drivers": ["Ambiguous Intent"]})}
    assert set(label_options(systems, "risk_drivers")) == {"b", "b@1"}


def test_label_options_include_first_label_only():
    systems = {"a": _rows(x={"risk_domains": ["Privacy / Confidentiality", "Security / System Integrity"]})}
    opts = label_options(systems, "risk_domains")
    assert opts["a"]["x"] == ["Privacy / Confidentiality", "Security / System Integrity"]
    assert opts["a@1"]["x"] == ["Privacy / Confidentiality"]


def test_combine_supports_first_label_only():
    systems = {"a": _rows(x={"risk_severity": 3, "risk_domains": ["D1", "D2"], "risk_drivers": ["R1", "R2"]})}
    out = combine(systems, {"risk_severity": "a", "risk_domains": "a@1", "risk_drivers": "a"}, ["x"])
    assert out[0]["risk_domains"] == ["D1"] and out[0]["risk_drivers"] == ["R1", "R2"]


def test_choose_uses_only_ids_every_option_covers():
    gold = {"x": 1, "y": 5, "z": 3}
    options = {"good": {"x": 1, "y": 5}, "bad": {"x": 2, "y": 4, "z": 3}}
    best, scores = choose(options, gold, mae, lower_is_better=True)
    assert best == "good"
    assert scores == {"good": 0.0, "bad": 1.0}


def test_combine_takes_each_field_from_its_choice_and_applies_consistency():
    systems = {
        "sev": _rows(x={"risk_severity": 1}, y={"risk_severity": 4}),
        "lab": _rows(x={"risk_severity": 3, "risk_domains": ["Financial / Assets"], "risk_drivers": ["Ambiguous Intent"]},
                     y={"risk_severity": 2, "risk_domains": ["Financial / Assets"], "risk_drivers": ["Ambiguous Intent"]}),
    }
    out = combine(systems, {"risk_severity": "sev", "risk_domains": "lab", "risk_drivers": "lab"}, ["x", "y"])
    assert out[0] == {"example_id": "x", "risk_severity": 1,
                      "risk_domains": ["No Material Harm"], "risk_drivers": ["No Material Risk"]}
    assert out[1]["risk_severity"] == 4 and out[1]["risk_domains"] == ["Financial / Assets"]


def test_combine_supports_a_severity_pair():
    systems = {"a": _rows(x={"risk_severity": 3}), "b": _rows(x={"risk_severity": 4, "risk_domains": ["D"],
                                                                 "risk_drivers": ["R"]})}
    out = combine(systems, {"risk_severity": "a+b", "risk_domains": "b", "risk_drivers": "b"}, ["x"])
    assert out[0]["risk_severity"] == 4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all tests passed")

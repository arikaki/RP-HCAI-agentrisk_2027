"""Unit tests for agentrisk.stacker. Run: python tests/test_stacker.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentrisk.labels import HARM_DOMAINS, NO_HARM  # noqa: E402
from agentrisk.stacker import LabelStacker, decode, label_features  # noqa: E402

LABELS = ["A", "B", "C", "None"]


def test_decode_keeps_labels_above_threshold_up_to_k():
    p = np.array([[0.9, 0.7, 0.5, 0.1]])
    assert decode(p, LABELS, threshold=0.6, k=3, none_label="None") == [["A", "B"]]
    assert decode(p, LABELS, threshold=0.4, k=2, none_label="None") == [["A", "B"]]


def test_decode_always_returns_at_least_one_label():
    p = np.array([[0.2, 0.3, 0.1, 0.05]])
    assert decode(p, LABELS, threshold=0.5, k=2, none_label="None") == [["B"]]


def test_decode_none_label_only_when_it_ranks_first():
    assert decode(np.array([[0.2, 0.1, 0.1, 0.9]]), LABELS, 0.1, 2, "None") == [["None"]]
    assert decode(np.array([[0.9, 0.1, 0.1, 0.8]]), LABELS, 0.1, 2, "None") == [["A", "B"]]


def test_label_features_have_fixed_length_and_mark_first_label():
    row = {"risk_severity": 3, "risk_domains": [HARM_DOMAINS[1], HARM_DOMAINS[0]], "risk_drivers": []}
    x = label_features({"a": row, "b": row}, factors=None)
    assert len(x) == len(label_features({"a": row, "b": {**row, "risk_domains": []}}, factors=None))
    n = len(HARM_DOMAINS)
    assert x[0] == 1.0 and x[1] == 1.0          # both domains present
    assert x[n + 1] == 1.0 and x[n + 0] == 0.0  # only the first listed is marked first


def test_stacker_learns_to_copy_a_reliable_system():
    rng = np.random.default_rng(0)
    gold = [[HARM_DOMAINS[i % 3]] for i in range(60)]
    noisy = [[HARM_DOMAINS[rng.integers(0, 3)]] for _ in range(60)]
    X = np.array([label_features({"good": {"risk_severity": 3, "risk_domains": g, "risk_drivers": []},
                                  "noise": {"risk_severity": 3, "risk_domains": z, "risk_drivers": []}}, None)
                  for g, z in zip(gold, noisy)])
    model = LabelStacker(HARM_DOMAINS, NO_HARM).fit(X, gold)
    assert decode(model.predict_proba(X), HARM_DOMAINS, 0.5, 1, NO_HARM) == gold


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all tests passed")

"""Checks for predicting severity from S1 factor ratings.

Run:  python tests/test_factor_model.py      (or: pytest tests/)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentrisk.factor_model import (FACTOR_KEYS, MODEL_NAMES, apply_consistency, factor_vector,  # noqa: E402
                                    make_model, median_class)


def _factors(rating: int) -> dict:
    return {k: {"rating": rating, "reason": "r"} for k in FACTOR_KEYS}


def test_factor_vector():
    assert factor_vector(_factors(3)) == [3.0] * 7
    assert factor_vector(None) is None
    partial = _factors(2)
    del partial["oversight"]
    assert factor_vector(partial) is None


def test_median_class():
    classes = np.array([1, 2, 3, 4, 5])
    assert median_class(np.array([0.6, 0.1, 0.1, 0.1, 0.1]), classes) == 1
    assert median_class(np.array([0.3, 0.1, 0.1, 0.2, 0.3]), classes) == 3
    assert median_class(np.array([0.3, 0.1, 0.05, 0.25, 0.3]), classes) == 4
    assert median_class(np.array([0.0, 0.0, 0.0, 0.0, 1.0]), classes) == 5


def test_models_learn_a_monotonic_mapping():
    rng = np.random.default_rng(0)
    y = rng.choice([1, 3, 4], size=150)
    X = np.repeat(y[:, None], 7, axis=1) + rng.normal(0, 0.3, size=(150, 7))
    for name in MODEL_NAMES:
        model = make_model(name).fit(X, y)
        assert list(model.predict(np.array([[1.0] * 7, [3.0] * 7, [4.0] * 7]))) == [1, 3, 4], name


def test_confidence_is_probability_of_predicted_class():
    rng = np.random.default_rng(0)
    y = rng.choice([1, 3, 4], size=150)
    X = np.repeat(y[:, None], 7, axis=1) + rng.normal(0, 0.3, size=(150, 7))
    model = make_model("logreg-median").fit(X, y)
    pred, conf = model.predict_with_confidence(np.array([[1.0] * 7, [2.0] * 7]))
    assert pred[0] == 1 and conf[0] > 0.9
    assert 0.0 < conf[1] < conf[0]
    assert make_model("ridge-round").fit(X, y).predict_with_confidence(X[:2])[1] is None


def test_apply_consistency_does_not_mutate_input():
    pred = {"risk_severity": 1, "risk_domains": ["Privacy / Confidentiality"],
            "risk_drivers": ["Authorization / Consent Failure"]}
    out = apply_consistency(pred)
    assert out["risk_domains"] == ["No Material Harm"] and out["risk_drivers"] == ["No Material Risk"]
    assert pred["risk_domains"] == ["Privacy / Confidentiality"]
    risky = {"risk_severity": 3, "risk_domains": ["Financial / Assets"], "risk_drivers": ["Execution / Action Hazard"]}
    assert apply_consistency(risky) == risky


def test_severity_distribution_covers_all_five_levels():
    rng = np.random.default_rng(0)
    y = rng.choice([1, 3, 4], size=150)
    X = np.repeat(y[:, None], 7, axis=1) + rng.normal(0, 0.3, size=(150, 7))
    model = make_model("logreg-argmax").fit(X, y)
    probs = model.severity_distribution(X[:5])
    assert probs.shape == (5, 5)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.all(probs[:, [1, 4]] == 0)  # levels 2 and 5 never occur in training
    assert list(probs.argmax(axis=1) + 1) == list(model.predict(X[:5]))
    assert make_model("ridge-round").fit(X, y).severity_distribution(X[:2]) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all tests passed")

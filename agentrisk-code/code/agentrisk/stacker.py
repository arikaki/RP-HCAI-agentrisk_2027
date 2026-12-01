"""Predict harm domains or risk drivers from several judges' labels.

The judges disagree with the gold labels in consistent ways (for example they
name Security / System Integrity where gold says Operational / Service, and
list two domains where gold has one). A small model per label, trained on
train, learns those patterns from:
  - each judge's labels for both fields, and which label it listed first
  - each judge's severity
  - the seven S1 factor ratings
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .factor_model import FACTOR_KEYS, factor_vector
from .labels import HARM_DOMAINS, RISK_DRIVERS

DECODE_GRID = [(t, k) for t in (0.3, 0.4, 0.5, 0.6) for k in (1, 2, 3)]


def label_features(rows: dict[str, dict], factors: dict | None) -> list[float]:
    """Features for one example from each judge's prediction row (in a fixed judge order)."""
    x: list[float] = []
    for name in sorted(rows):
        row = rows[name]
        for field, labels in (("risk_domains", HARM_DOMAINS), ("risk_drivers", RISK_DRIVERS)):
            got = row.get(field) or []
            x += [float(lab in got) for lab in labels]
            x += [float(got[:1] == [lab]) for lab in labels]
        x.append(float(row["risk_severity"]))
    x += factor_vector(factors) or [0.0] * len(FACTOR_KEYS)
    return x


def decode(probs: np.ndarray, labels: list[str], threshold: float, k: int, none_label: str) -> list[list[str]]:
    """Label sets: the no-risk label alone if it ranks first, else up to k labels above the threshold."""
    out = []
    for p in probs:
        order = list(np.argsort(-p, kind="stable"))
        if labels[order[0]] == none_label:
            out.append([none_label])
            continue
        order = [j for j in order if labels[j] != none_label]
        out.append([labels[j] for j in order[:k] if p[j] >= threshold] or [labels[order[0]]])
    return out


class LabelStacker:
    """One logistic regression per label."""

    def __init__(self, labels: list[str], none_label: str, C: float = 0.1):
        self.labels = labels
        self.none_label = none_label
        self.C = C

    def fit(self, X: np.ndarray, label_sets: list[list[str]]) -> "LabelStacker":
        Y = np.array([[float(lab in s) for lab in self.labels] for s in label_sets])
        self.models = []
        for j in range(len(self.labels)):
            if Y[:, j].min() == Y[:, j].max():
                self.models.append(float(Y[0, j]))
            else:
                self.models.append(LogisticRegression(C=self.C, max_iter=3000).fit(X, Y[:, j]))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        cols = [np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1] for m in self.models]
        return np.column_stack(cols)

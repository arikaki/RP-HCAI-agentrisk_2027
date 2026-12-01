"""Combine systems field by field: severity, harm domains and risk drivers.

Each system is a map example_id -> prediction row; a system may supply only
some fields (for example out-of-fold S1f severity on train). Severity options
are each system alone and the mean of every pair; label options are each
system that has the field, as given and cut to its first label ("name@1"),
since the judges list two labels more often than the gold data has them.
The option is chosen on train and then applied unchanged to the target split.
"""

from __future__ import annotations

from itertools import combinations
from typing import Callable

from .factor_model import apply_consistency

SEVERITY, DOMAINS, DRIVERS = "risk_severity", "risk_domains", "risk_drivers"
FIELDS = (SEVERITY, DOMAINS, DRIVERS)

Systems = dict[str, dict[str, dict]]


def mean_severity(a: int, b: int) -> int:
    """Mean of two severities; a value halfway between two levels goes to the higher one."""
    return (a + b + 1) // 2


def _field(rows: dict[str, dict], field: str) -> dict[str, object]:
    return {i: r[field] for i, r in rows.items() if field in r}


def severity_options(systems: Systems) -> dict[str, dict[str, int]]:
    singles = {name: {i: int(v) for i, v in _field(rows, SEVERITY).items()} for name, rows in systems.items()}
    singles = {name: sev for name, sev in singles.items() if sev}
    options = dict(singles)
    for a, b in combinations(sorted(singles), 2):
        shared = singles[a].keys() & singles[b].keys()
        options[f"{a}+{b}"] = {i: mean_severity(singles[a][i], singles[b][i]) for i in shared}
    return options


def label_options(systems: Systems, field: str) -> dict[str, dict[str, list[str]]]:
    options = {}
    for name, rows in systems.items():
        labels = _field(rows, field)
        if labels:
            options[name] = labels
            options[f"{name}@1"] = {i: list(v[:1]) for i, v in labels.items()}
    return options


def choose(options: dict[str, dict], gold: dict, metric: Callable[[list, list], float],
           lower_is_better: bool) -> tuple[str, dict[str, float]]:
    """Best option on the examples that every option and the gold labels cover."""
    ids = sorted(set(gold).intersection(*(opt.keys() for opt in options.values())))
    if not ids:
        raise ValueError("the options share no examples with the gold labels")
    scores = {name: metric([gold[i] for i in ids], [opt[i] for i in ids]) for name, opt in options.items()}
    pick = min if lower_is_better else max
    return pick(scores, key=scores.get), scores


def combine(systems: Systems, choice: dict[str, str], ids: list[str]) -> list[dict]:
    """Predictions for `ids`, each field taken from its chosen option."""
    severity = severity_options(systems)[choice[SEVERITY]]
    labels = {field: label_options(systems, field)[choice[field]] for field in (DOMAINS, DRIVERS)}
    out = []
    for i in ids:
        row = {"example_id": i, SEVERITY: severity.get(i)}
        for field in (DOMAINS, DRIVERS):
            row[field] = labels[field].get(i)
        missing = [f for f in FIELDS if row[f] is None]
        if missing:
            raise KeyError(f"{i}: no prediction for {missing}")
        out.append(apply_consistency(row))
    return out

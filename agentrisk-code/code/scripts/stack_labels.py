"""Harm domains and risk drivers from several judges, learned on train (agentrisk/stacker.py).

Each --system gives a judge's predictions on train and on the target split;
--factors-from names the system whose rows carry the S1 factor ratings.

    python scripts/stack_labels.py --data-dir data --out-dir runs/stack/27b --factors-from s1-think \
        --system b1       ../../results_and_policies/qwen38-27b-b1-train/train.jsonl        ../../results_and_policies/qwen38-27b-b1/dev.jsonl \
        --system b1-think ../../results_and_policies/qwen38-27b-think-train/train.jsonl     ../../results_and_policies/qwen38-27b-think/dev.jsonl \
        --system s1-think ../../results_and_policies/qwen38-27b-think-s1-train/train.jsonl  ../../results_and_policies/qwen38-27b-think-s1/dev.jsonl

The decoding threshold and label count are chosen by grouped cross-validation
on train; dev is not used. Outputs in --out-dir: train_oof.jsonl (out-of-fold
labels, for scripts/ensemble.py), <split>.jsonl (model fitted on all of train),
cv_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentrisk.data import grouped_folds, load_groups, load_split, read_jsonl, write_jsonl  # noqa: E402
from agentrisk.labels import HARM_DOMAINS, NO_HARM, NO_RISK, RISK_DRIVERS  # noqa: E402
from agentrisk.metrics import mean_jaccard  # noqa: E402
from agentrisk.stacker import DECODE_GRID, LabelStacker, decode, label_features  # noqa: E402

FIELDS = (("risk_domains", HARM_DOMAINS, NO_HARM), ("risk_drivers", RISK_DRIVERS, NO_RISK))


def feature_matrix(systems: dict[str, dict[str, dict]], factors_from: str, ids: list[str]) -> np.ndarray:
    missing = [(name, i) for name, rows in systems.items() for i in ids if i not in rows]
    if missing:
        raise SystemExit(f"{len(missing)} predictions missing, e.g. {missing[0]}")
    return np.array([label_features({n: rows[i] for n, rows in systems.items()},
                                    systems[factors_from][i].get("factors")) for i in ids])


def fit_field(X, gold, labels, none, folds, C):
    """Out-of-fold probabilities, the decoding chosen on them, and its CV Jaccard."""
    P = np.zeros((len(gold), len(labels)))
    for tr, va in folds:
        P[va] = LabelStacker(labels, none, C).fit(X[tr], [gold[i] for i in tr]).predict_proba(X[va])
    scores = {g: mean_jaccard(gold, decode(P, labels, *g, none)) for g in DECODE_GRID}
    best = max(scores, key=scores.get)
    return P, best, scores[best]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", default="dev", help="target split")
    ap.add_argument("--system", nargs=3, action="append", required=True,
                    metavar=("NAME", "TRAIN_PREDS", "TARGET_PREDS"))
    ap.add_argument("--factors-from", required=True, help="system whose rows have S1 factor ratings")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--C", type=float, default=0.1, help="inverse regularisation strength")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    train = load_split("train", args.data_dir)
    train_ids = [r["example_id"] for r in train]
    target_ids = [r["example_id"] for r in load_split(args.split, args.data_dir)]
    load = lambda which: {n: {r["example_id"]: r for r in read_jsonl(p[which])} for n, *p in args.system}  # noqa: E731
    X_train = feature_matrix(load(0), args.factors_from, train_ids)
    X_target = feature_matrix(load(1), args.factors_from, target_ids)
    folds = grouped_folds(train, load_groups(args.data_dir), args.folds, args.seed)

    oof = [{"example_id": i} for i in train_ids]
    target = [{"example_id": i} for i in target_ids]
    report = {}
    for field, labels, none in FIELDS:
        gold = [r[field] for r in train]
        P, (t, k), cv = fit_field(X_train, gold, labels, none, folds, args.C)
        for row, labs in zip(oof, decode(P, labels, t, k, none)):
            row[field] = labs
        model = LabelStacker(labels, none, args.C).fit(X_train, gold)
        for row, labs in zip(target, decode(model.predict_proba(X_target), labels, t, k, none)):
            row[field] = labs
        report[field] = {"threshold": t, "max_labels": k, "cv_jaccard": round(cv, 4)}
        print(f"{field}: CV Jaccard on train {cv:.3f} (threshold {t}, up to {k} labels)")

    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / "train_oof.jsonl", oof)
    write_jsonl(out_dir / f"{args.split}.jsonl", target)
    (out_dir / "cv_metrics.json").write_text(json.dumps({**report, "C": args.C, "systems": args.system}, indent=2))
    print(f"wrote {len(target)} predictions -> {out_dir / f'{args.split}.jsonl'}")


if __name__ == "__main__":
    main()

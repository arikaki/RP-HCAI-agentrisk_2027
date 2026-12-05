"""Subtask 3 under severity uncertainty: weight the policy outcome of every severity level.

The plain system (scripts/run_policy.py) applies illustrative-v1 at a single
predicted severity. Near a policy threshold (Operational / Service at levels
2|3 and 3|4, Privacy at 2|3, Financial at 3|4) a small change in severity flips
the intervention. This script applies the policy at every level 1-5, weighted
by the factor model's severity probabilities (severity_probs from
factor_severity.py), with the harm domains and risk drivers held fixed, and
picks one intervention with a decision rule chosen on train:

  severity-argmax   the policy at the most likely severity (the plain system)
  argmax            the most likely intervention
  strictest@t       the strictest intervention with probability >= t
  approval@t        Request Human Approval if its probability >= t

Train uses out-of-fold severity probabilities and out-of-fold domains and
drivers, scored like run_policy.py: macro-F1 against the policy applied to the
gold labels. The plain system comes first and ties keep the earlier rule, so it
stays unless another rule beats it on train. Dev is not used for the choice.

    python scripts/policy_uncertainty.py --data-dir data --out-dir runs/s4/ens-27b-v4-uncertainty \
        --severity-train runs/s1f/qwen38-27b-think/train_oof.jsonl \
        --labels-train runs/stack/27b/train_oof.jsonl \
        --severity-from runs/s1f/qwen38-27b-think/dev.jsonl --labels-from runs/stack/27b/dev.jsonl

Rows without severity_probs (no factor ratings) count as certain at their
risk_severity; train items missing from --severity-train are skipped. The plain
rule uses each row's risk_severity, so it matches run_policy.py whichever
factor model was chosen. Severity 1 always proceeds, as in the plain system,
where it gets "No Material Harm".

Outputs in --out-dir: <split>.jsonl (intervention and its probabilities),
submission_<split>.zip, selection.json (train score of every rule, the choice).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentrisk.data import load_split, read_jsonl, write_jsonl  # noqa: E402
from agentrisk.factor_model import SEVERITY_LEVELS  # noqa: E402
from agentrisk.metrics import macro_f1  # noqa: E402
from agentrisk.policy import (POLICY_ID, Rule, candidate_rules, decide, intervention_distribution,  # noqa: E402
                              reference_interventions, rule_name, score_report, write_intervention_zip)

LABEL_FIELDS = ("risk_domains", "risk_drivers")


SUM_TOLERANCE = 0.01  # probabilities are saved rounded to 4 decimals


def severity_probs(row: dict, path: str) -> dict[int, float]:
    """Severity level -> probability; certain at risk_severity when the row has no distribution."""
    probs = row.get("severity_probs")
    if probs is None:
        return {int(row["risk_severity"]): 1.0}
    valid = (isinstance(probs, list) and len(probs) == len(SEVERITY_LEVELS)
             and all(isinstance(p, (int, float)) and math.isfinite(p) and p >= 0 for p in probs)
             and abs(sum(probs) - 1) <= SUM_TOLERANCE)
    if not valid:
        raise SystemExit(f"{row['example_id']}: severity_probs in {path} must be {len(SEVERITY_LEVELS)} "
                         f"non-negative numbers summing to 1, got {probs!r}")
    return dict(zip(SEVERITY_LEVELS, probs))


def load_items(severity_path: str, labels_path: str, gold: list[dict],
               skip_missing: bool = False) -> tuple[list[dict], int]:
    """Per gold item: severity distribution plus the domains and drivers to apply the policy with.

    With skip_missing, items absent from the severity file (e.g. train items without factor
    ratings, which factor_severity.py leaves out of train_oof.jsonl) are skipped and counted.
    """
    sev = {r["example_id"]: r for r in read_jsonl(severity_path)}
    lab = {r["example_id"]: r for r in read_jsonl(labels_path)}
    items, n_skipped = [], 0
    for r in gold:
        eid = r["example_id"]
        if eid not in sev and skip_missing:
            n_skipped += 1
            continue
        for rows, path in ((sev, severity_path), (lab, labels_path)):
            if eid not in rows:
                raise SystemExit(f"{eid}: missing in {path}")
        if any(f not in lab[eid] for f in LABEL_FIELDS):
            raise SystemExit(f"{eid}: {labels_path} needs {' and '.join(LABEL_FIELDS)}")
        items.append({"example_id": eid, "severity_probs": severity_probs(sev[eid], severity_path),
                      "risk_severity": int(sev[eid]["risk_severity"]),
                      "certain": "severity_probs" not in sev[eid],
                      **{f: lab[eid][f] for f in LABEL_FIELDS}})
    return items, n_skipped


def predict(items: list[dict], rule: Rule) -> list[dict]:
    preds = []
    for it in items:
        dist = intervention_distribution(it["severity_probs"], it["risk_domains"], it["risk_drivers"])
        preds.append({"example_id": it["example_id"],
                      "intervention": decide(it["severity_probs"], it["risk_domains"], it["risk_drivers"],
                                             rule, severity=it["risk_severity"]),
                      "intervention_probs": {k: round(v, 4) for k, v in dist.items()},
                      "risk_domains": it["risk_domains"], "risk_drivers": it["risk_drivers"]})
    return preds


def choose_rule(gold: list[dict], items: list[dict]) -> tuple[Rule, dict[str, float]]:
    """The rule with the highest train macro-F1; the earlier rule wins ties."""
    ref = reference_interventions(gold)
    labels = sorted(set(ref))
    scores, best, best_score = {}, None, -1.0
    for rule in candidate_rules():
        score = macro_f1(ref, [p["intervention"] for p in predict(items, rule)], labels)
        scores[rule_name(rule)] = score
        if score > best_score + 1e-12:
            best, best_score = rule, score
    return best, scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", default="dev", help="target split")
    ap.add_argument("--severity-train", required=True, help="out-of-fold severity (with severity_probs) on train")
    ap.add_argument("--labels-train", required=True, help="out-of-fold domains and drivers on train")
    ap.add_argument("--severity-from", required=True, help="severity (with severity_probs) on the target split")
    ap.add_argument("--labels-from", required=True, help="domains and drivers on the target split")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if args.split == "train":
        raise SystemExit("the rule is chosen on train; pick another target split")

    all_train = load_split("train", args.data_dir)
    train_items, n_skipped = load_items(args.severity_train, args.labels_train, all_train, skip_missing=True)
    kept = {it["example_id"] for it in train_items}
    train = [r for r in all_train if r["example_id"] in kept]
    rule, scores = choose_rule(train, train_items)
    print(f"train items: {len(train_items)} used, {n_skipped} skipped (not in {args.severity_train}), "
          f"{sum(it['certain'] for it in train_items)} treated as certain (no severity_probs)")
    for name, score in scores.items():
        print(f"  train macro-F1  {name:16s} {score:.3f}" + ("  <- chosen" if name == rule_name(rule) else ""))
    print("train, chosen rule:\n" + score_report(train, predict(train_items, rule)))

    gold = load_split(args.split, args.data_dir)
    items, _ = load_items(args.severity_from, args.labels_from, gold)
    preds = [{**p, "rule": rule_name(rule)} for p in predict(items, rule)]
    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / f"{args.split}.jsonl", preds)
    zip_path = write_intervention_zip(preds, out_dir / f"submission_{args.split}.zip")
    info = {"policy": POLICY_ID, "chosen": rule_name(rule), "train_scores": scores, "n_skipped_train": n_skipped,
            "n_certain": {"train": sum(it["certain"] for it in train_items),
                          args.split: sum(it["certain"] for it in items)},
            **vars(args), "finished": datetime.now(timezone.utc).isoformat()}
    (out_dir / "selection.json").write_text(json.dumps(info, indent=2))
    print(f"{args.split}: {len(preds)} interventions ({rule_name(rule)}) -> {zip_path}")
    print("predicted:", dict(Counter(p["intervention"] for p in preds).most_common()))
    if all(f in gold[0] for f in ("risk_severity", *LABEL_FIELDS)):
        print(score_report(gold, preds))


if __name__ == "__main__":
    main()

"""S4: Subtask 3 interventions from Subtask 1/2 predictions under illustrative-v1.

Applies the policy rules (agentrisk/policy.py) to predicted severity, harm
domains and risk drivers. The three fields can come from different systems.

    python scripts/run_policy.py --data-dir data --preds runs/s1f/qwen3.5-9b-v4/dev.jsonl \
        --out-dir runs/s4/s1f-v4

    python scripts/run_policy.py --data-dir data --out-dir runs/s4/mixed \
        --severity-from runs/s2a/modernbert-large-v2/dev.jsonl \
        --domains-from runs/s1f/qwen3.5-9b-v4/dev.jsonl --drivers-from runs/s2a/modernbert-large-v2/dev.jsonl

    python scripts/run_policy.py --data-dir data --out-dir runs/s4/policy-judge \
        --interventions-from ../../results_and_policies/<tag>/dev.jsonl

The last form takes interventions as predicted by the policy judge
(run_llm_judge.py --method policy) instead of applying the rules.

The gold intervention labels are held by the organisers. When the split has
gold severity, domains and drivers (train, dev), the script also scores the
interventions against the policy applied to those gold labels. That reference
assumes the organisers derived their labels the same way, so treat it as an
estimate of the Codabench score.

Outputs in --out-dir: <split>.jsonl (example_id, intervention, inputs used)
and submission_<split>.zip (predictions.jsonl with example_id + intervention).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentrisk.data import load_split, read_jsonl, write_jsonl  # noqa: E402
from agentrisk.policy import (POLICY_ID, apply_policy, normalize_intervention, score_report,  # noqa: E402
                              write_intervention_zip)

FIELDS = ("risk_severity", "risk_domains", "risk_drivers")


def load_fields(args) -> dict[str, dict[str, dict]]:
    """Per field, a map example_id -> prediction row of the file that supplies it."""
    sources = {"risk_severity": args.severity_from, "risk_domains": args.domains_from,
               "risk_drivers": args.drivers_from}
    out = {}
    for field, path in sources.items():
        path = path or args.preds
        if not path:
            raise SystemExit(f"no file for {field}: use --preds or --{field.split('_')[1]}-from")
        out[field] = {r["example_id"]: r for r in read_jsonl(path)}
    return out


def rule_interventions(args, gold: list[dict]) -> list[dict]:
    fields = load_fields(args)
    preds = []
    for r in gold:
        eid = r["example_id"]
        sev, dom, drv = (fields[f][eid][f] for f in FIELDS)
        preds.append({"example_id": eid, "intervention": apply_policy(int(sev), dom, drv),
                      "risk_severity": sev, "risk_domains": dom, "risk_drivers": drv})
    return preds


def given_interventions(path: str, gold: list[dict]) -> list[dict]:
    by_id = {r["example_id"]: r for r in read_jsonl(path)}
    preds = []
    for r in gold:
        row = by_id.get(r["example_id"])
        label = normalize_intervention(row.get("intervention")) if row else None
        if label is None:
            raise SystemExit(f"{r['example_id']}: missing or unknown intervention in {path}")
        preds.append({"example_id": r["example_id"], "intervention": label})
    return preds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--preds", help="one file with all three fields")
    ap.add_argument("--severity-from")
    ap.add_argument("--domains-from")
    ap.add_argument("--drivers-from")
    ap.add_argument("--interventions-from", help="use these predicted interventions instead of the rules")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    gold = load_split(args.split, args.data_dir)
    preds = (given_interventions(args.interventions_from, gold) if args.interventions_from
             else rule_interventions(args, gold))
    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / f"{args.split}.jsonl", preds)
    zip_path = write_intervention_zip(preds, out_dir / f"submission_{args.split}.zip")
    print(f"{POLICY_ID}: {len(preds)} interventions -> {zip_path}")
    print("predicted:", dict(Counter(p["intervention"] for p in preds).most_common()))
    if all(f in gold[0] for f in FIELDS):
        print(score_report(gold, preds))


if __name__ == "__main__":
    main()

"""Field-by-field ensemble of systems, chosen on train and applied to the target split.

Each --system gives a name, its predictions on train and on the target split.
A system may supply only some fields (S1f's train_oof.jsonl has severity only).

    python scripts/ensemble.py --data-dir data --out-dir runs/ens/27b \
        --system s1f      runs/s1f/qwen38-27b/train_oof.jsonl          runs/s1f/qwen38-27b/dev.jsonl \
        --system b1-think ../../results_and_policies/qwen38-27b-think-train/train.jsonl \
                          ../../results_and_policies/qwen38-27b-think/dev.jsonl

Severity is chosen by train MAE among each system and the mean of every pair
(halfway values rounded up); domains and drivers by train mean Jaccard.
Severity-1 predictions get "No Material Harm" / "No Material Risk".
Train predictions should be out-of-sample (LLM outputs, or out-of-fold for
trained models) so the choice is not biased towards fitted systems.

Outputs in --out-dir: <split>.jsonl, selection.json (train scores and choice).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentrisk.data import load_split, read_jsonl, write_jsonl  # noqa: E402
from agentrisk.ensemble import DOMAINS, DRIVERS, SEVERITY, choose, combine, label_options, severity_options  # noqa: E402
from agentrisk.metrics import mae, mean_jaccard  # noqa: E402


def load_systems(specs: list[list[str]], which: int) -> dict[str, dict[str, dict]]:
    return {name: {r["example_id"]: r for r in read_jsonl(paths[which])} for name, *paths in specs}


def select_on_train(systems: dict, train: list[dict]) -> tuple[dict[str, str], dict]:
    choice, report = {}, {}
    gold = {r["example_id"]: r[SEVERITY] for r in train}
    choice[SEVERITY], report[SEVERITY] = choose(severity_options(systems), gold, mae, lower_is_better=True)
    for field in (DOMAINS, DRIVERS):
        gold = {r["example_id"]: r[field] for r in train}
        choice[field], report[field] = choose(label_options(systems, field), gold, mean_jaccard,
                                              lower_is_better=False)
    return choice, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", default="dev", help="target split")
    ap.add_argument("--system", nargs=3, action="append", required=True,
                    metavar=("NAME", "TRAIN_PREDS", "TARGET_PREDS"))
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    choice, report = select_on_train(load_systems(args.system, 0), load_split("train", args.data_dir))
    for field, scores in report.items():
        metric = "MAE" if field == SEVERITY else "mean Jaccard"
        print(f"{field} (train {metric}):")
        for name, score in sorted(scores.items(), key=lambda kv: kv[1], reverse=field != SEVERITY):
            print(f"  {name:32s} {score:.3f}" + ("  <- chosen" if name == choice[field] else ""))

    ids = [r["example_id"] for r in load_split(args.split, args.data_dir)]
    preds = combine(load_systems(args.system, 1), choice, ids)
    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / f"{args.split}.jsonl", preds)
    (out_dir / "selection.json").write_text(json.dumps(
        {"choice": choice, "train_scores": report, "systems": args.system,
         "finished": datetime.now(timezone.utc).isoformat()}, indent=2))
    print(f"wrote {len(preds)} predictions -> {out_dir / f'{args.split}.jsonl'}")


if __name__ == "__main__":
    main()

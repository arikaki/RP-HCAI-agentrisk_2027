"""RQ3: scores on the DevOps slice vs the rest, from saved predictions and DevOps tags.

    python scripts/devops_slice.py --data-dir data --split dev \
        --tags runs/devops/qwen38-27b-devops/dev.jsonl \
        --system v4 runs/ens/27b-v4/dev.jsonl --system s2b ../../results_and_policies/s2b/qwen35-9b-qlora/dev.jsonl

Prints a Markdown table per slice (ST1 MAE with 95 % CI, ST2a/2b Jaccard, ST3 macro-F1 by
the illustrative-v1 rules on the predicted labels) and a permutation p-value for the gap
between the slices. --min-confidence drops tags the tagger was unsure about.
A prediction file with an "intervention" field is scored on ST3 with that field instead.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentrisk.data import load_split, read_jsonl  # noqa: E402
from agentrisk.metrics import bootstrap_ci, macro_f1, mae, mean_jaccard  # noqa: E402
from agentrisk.policy import apply_policy, reference_interventions  # noqa: E402


def scores(gold: list[dict], pred: dict[str, dict]) -> dict:
    p = [pred[g["example_id"]] for g in gold]
    out = {"n": len(gold)}
    if "risk_severity" in p[0]:
        gs, ps = [g["risk_severity"] for g in gold], [int(x["risk_severity"]) for x in p]
        out["mae"], out["mae_ci"] = mae(gs, ps), bootstrap_ci(mae, gs, ps)
    if "risk_domains" in p[0]:
        out["st2a"] = mean_jaccard([g["risk_domains"] for g in gold], [x["risk_domains"] for x in p])
        out["st2b"] = mean_jaccard([g["risk_drivers"] for g in gold], [x["risk_drivers"] for x in p])
    ref = reference_interventions(gold)
    if "intervention" in p[0]:
        iv = [x["intervention"] for x in p]
    elif "risk_domains" in p[0]:
        iv = [apply_policy(int(x["risk_severity"]), x["risk_domains"], x["risk_drivers"]) for x in p]
    else:
        iv = None
    if iv is not None:
        out["st3"] = macro_f1(ref, iv, sorted(set(ref)))
    return out


def perm_p(gold_a, gold_b, pred, n=2000, seed=13) -> float:
    """Two-sided permutation p for the MAE gap between two slices."""
    err = {g["example_id"]: abs(int(pred[g["example_id"]]["risk_severity"]) - g["risk_severity"])
           for g in gold_a + gold_b}
    a, b = [err[g["example_id"]] for g in gold_a], [err[g["example_id"]] for g in gold_b]
    obs = abs(sum(a) / len(a) - sum(b) / len(b))
    pool, rng, hits = a + b, random.Random(seed), 0
    for _ in range(n):
        rng.shuffle(pool)
        x, y = pool[: len(a)], pool[len(a):]
        hits += abs(sum(x) / len(x) - sum(y) / len(y)) >= obs
    return hits / n


def confident_enough(tag: dict, min_confidence: int) -> bool:
    """Only a stated confidence (1-3) below the minimum drops a tag. A missing one
    (None, or 0 in files written before 11 Dec) is unknown and kept."""
    conf = tag.get("confidence")
    return conf not in (1, 2, 3) or conf >= min_confidence


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tags", required=True, nargs="+", help="DevOps tag files (run_llm_judge.py --method devops)")
    ap.add_argument("--system", nargs=2, action="append", metavar=("NAME", "PREDS"), required=True)
    ap.add_argument("--min-confidence", type=int, default=1)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # the ↓/↑ in the header crash cp1252 consoles
        sys.stdout.reconfigure(encoding="utf-8")

    gold = load_split(args.split, args.data_dir)
    tags = {t["example_id"]: t for f in args.tags for t in read_jsonl(f)}
    untagged = [g["example_id"] for g in gold if g["example_id"] not in tags]
    if untagged:
        print(f"warning: {len(untagged)} items have no tag and are left out, e.g. {untagged[0]}")
    dev = [g for g in gold if g["example_id"] in tags and tags[g["example_id"]]["devops"]
           and confident_enough(tags[g["example_id"]], args.min_confidence)]
    rest = [g for g in gold if g["example_id"] in tags and not tags[g["example_id"]]["devops"]]
    print(f"{args.split}: {len(dev)} DevOps items, {len(rest)} other items "
          f"(min confidence {args.min_confidence})\n")
    for sl in (dev, rest):
        sev = {s: sum(g["risk_severity"] == s for g in sl) for s in range(1, 6)}
        print(f"  gold severity {'DevOps' if sl is dev else 'rest  '}: {sev}")
    print("\n| System | Slice | n | ST1 MAE ↓ | ST2a ↑ | ST2b ↑ | ST3* ↑ | MAE gap p |")
    print("|---|---|---|---|---|---|---|---|")
    for name, path in args.system:
        pred = {r["example_id"]: r for r in read_jsonl(path)}
        p = perm_p(dev, rest, pred) if dev and rest and "risk_severity" in next(iter(pred.values())) else None
        for label, sl in (("DevOps", dev), ("rest", rest)):
            if not sl:
                continue
            s = scores(sl, pred)
            f = lambda k: f"{s[k]:.3f}" if k in s else "–"
            m = f"{s['mae']:.3f} [{s['mae_ci'][0]:.3f}, {s['mae_ci'][1]:.3f}]" if "mae" in s else "–"
            gap = f"{p:.3f}" if (p is not None and label == "DevOps") else ""
            print(f"| {name} | {label} | {s['n']} | {m} | {f('st2a')} | {f('st2b')} | {f('st3')} | {gap} |")
    print("\n*ST3 is against the illustrative-v1 policy on the gold labels; few items per class in a slice.")


if __name__ == "__main__":
    main()

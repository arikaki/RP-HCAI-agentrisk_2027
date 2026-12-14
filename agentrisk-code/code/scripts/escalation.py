"""Confidence-based escalation: which items should the final system hand to a human?

An escalation trigger flags items for human review. Each trigger is fixed on
train and then checked on dev, without changes:

  low-conf@f   S1f's top severity probability is below the train f-quantile
               (the threshold comes from train, so on dev the share can differ from f)
  s1f1-b1ge2   S1f predicts severity 1 while B1 predicts 2 or more
  sev-differ   S1f and B1 predict different severities
  st3-differ   the first two --st3 systems choose different interventions
  votes-split  an --st3 system that was sampled several times (rows with
               intervention_votes) did not give the same intervention every time
  a+b          either of the two (or three)

For each trigger the script reports what review would catch:
  - Subtask 1: dangerous misses (gold severity 3+ predicted as 1), large errors
    (off by 2+), and the MAE on the items the system keeps. p is the chance that
    a random set of the same size catches at least as many (hypergeometric).
  - Subtask 3, per --st3 system, against the policy applied to gold labels:
    unsafe proceeds (reference is not Proceed, system says Proceed), wrong
    interventions, and macro-F1 two ways. "auto" means every flagged item is
    answered with Request Human Approval, which is what a submission can do.
    "human" means a reviewer gives the reference answer, the upper bound.

    python scripts/escalation.py --data-dir data --out-dir runs/escalation/27b \
        --confidence runs/s1f/qwen38-27b-think/train_oof.jsonl runs/s1f/qwen38-27b-think/dev.jsonl \
        --second runs/b1/qwen38-27b-think-train/train.jsonl runs/b1/qwen38-27b-think/dev.jsonl \
        --st3 policy-judge runs/policy/qwen38-27b-policy-hints-train/train.jsonl \
              runs/policy/qwen38-27b-policy-hints/dev.jsonl \
        --st3 v4-policy runs/ens/27b-v4/train.jsonl runs/ens/27b-v4/dev.jsonl

--confidence rows need severity_probs and risk_severity, which is also the
system's severity (v4 and v5 take severity from S1f). An --st3 file gives
interventions, or labels to which the policy is applied. Outputs in --out-dir:
report.md (the tables printed), thresholds.json, and <split>.jsonl with the
confidence and the triggers that fire for every item.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentrisk.data import load_split, read_jsonl, write_jsonl  # noqa: E402
from agentrisk.metrics import mae, macro_f1  # noqa: E402
from agentrisk.policy import apply_policy, normalize_intervention, reference_interventions  # noqa: E402

SPLITS = ("train", "dev")
FRACTIONS = (0.1, 0.2, 0.3, 0.4, 0.5)
UNION_FRACTION = 0.2
APPROVAL = "Request Human Approval"
DANGER_MIN_GOLD = 3  # a dangerous miss: gold severity 3+ predicted as 1
LARGE_ERROR = 2

Item = dict  # example_id, gold, sev, conf, second, ref, st3 {name: intervention}, split
Trigger = Callable[[Item], bool]


def by_id(path: str, split: str, gold: list[dict]) -> dict[str, dict]:
    rows = {r["example_id"]: r for r in read_jsonl(path)}
    missing = [g["example_id"] for g in gold if g["example_id"] not in rows]
    if missing:
        raise SystemExit(f"{path} ({split}): {len(missing)} items missing, e.g. {missing[:3]}")
    return rows


def intervention(row: dict) -> str:
    if "intervention" in row:
        label = normalize_intervention(row["intervention"])
        if label is None:
            raise SystemExit(f"{row['example_id']}: unknown intervention {row['intervention']!r}")
        return label
    return apply_policy(int(row["risk_severity"]), row["risk_domains"], row["risk_drivers"])


def load_items(args, split: str, data_dir: str) -> list[Item]:
    k = SPLITS.index(split)
    gold = load_split(split, data_dir)
    conf = by_id(args.confidence[k], split, gold)
    second = by_id(args.second[k], split, gold)
    st3 = {name: by_id(paths[k], split, gold) for name, *paths in args.st3}
    refs = reference_interventions(gold)
    items = []
    for g, ref in zip(gold, refs):
        eid = g["example_id"]
        probs = conf[eid].get("severity_probs")
        if not probs:
            raise SystemExit(f"{args.confidence[k]}: {eid} has no severity_probs")
        items.append({"example_id": eid, "gold": g["risk_severity"], "sev": int(conf[eid]["risk_severity"]),
                      "conf": max(probs), "second": int(second[eid]["risk_severity"]), "ref": ref,
                      "st3": {name: intervention(rows[eid]) for name, rows in st3.items()},
                      "split": any(len(rows[eid].get("intervention_votes", {})) > 1 for rows in st3.values())})
    return items


def confidence_thresholds(train: list[Item], fractions=FRACTIONS) -> dict[float, float]:
    """Per fraction f, the train confidence below which items are escalated."""
    confs = sorted(it["conf"] for it in train)
    return {f: confs[min(round(f * len(confs)), len(confs) - 1)] for f in fractions}


def make_triggers(thresholds: dict[float, float], st3_names: list[str], has_votes: bool = False) -> dict[str, Trigger]:
    triggers: dict[str, Trigger] = {}
    for f, t in thresholds.items():
        triggers[f"low-conf@{int(f * 100)}%"] = lambda it, t=t: it["conf"] < t
    triggers["s1f1-b1ge2"] = lambda it: it["sev"] == 1 and it["second"] >= 2
    triggers["sev-differ"] = lambda it: it["sev"] != it["second"]
    unions = [(f"low-conf@{int(UNION_FRACTION * 100)}%", "s1f1-b1ge2")] if UNION_FRACTION in thresholds else []
    if len(st3_names) >= 2:
        a, b = st3_names[:2]
        triggers["st3-differ"] = lambda it: it["st3"][a] != it["st3"][b]
        unions.append(("s1f1-b1ge2", "st3-differ"))
    if has_votes:
        triggers["votes-split"] = lambda it: it["split"]
        if "st3-differ" in triggers:
            unions += [("st3-differ", "votes-split"), ("s1f1-b1ge2", "st3-differ", "votes-split")]
    single = dict(triggers)
    for parts in unions:
        triggers["+".join(parts)] = lambda it, parts=parts: any(single[p](it) for p in parts)
    return triggers


def hypergeom_tail(population: int, successes: int, draws: int, caught: int) -> float:
    """P(at least `caught` of the `successes` land in a random set of `draws` items)."""
    total = math.comb(population, draws)
    hits = sum(math.comb(successes, k) * math.comb(population - successes, draws - k)
               for k in range(caught, min(successes, draws) + 1))
    return hits / total if total else 1.0


def caught(targets: set[int], flagged: set[int], n: int) -> dict:
    hit = len(targets & flagged)
    return {"caught": hit, "of": len(targets), "p": hypergeom_tail(n, len(targets), len(flagged), hit)}


def st1_summary(items: list[Item], flagged: set[int]) -> dict:
    n = len(items)
    danger = {i for i, it in enumerate(items) if it["gold"] >= DANGER_MIN_GOLD and it["sev"] == 1}
    large = {i for i, it in enumerate(items) if abs(it["gold"] - it["sev"]) >= LARGE_ERROR}
    kept = [i for i in range(n) if i not in flagged]
    mae_kept = mae([items[i]["gold"] for i in kept], [items[i]["sev"] for i in kept]) if kept else float("nan")
    return {"danger": caught(danger, flagged, n), "large": caught(large, flagged, n), "mae_kept": mae_kept}


def st3_summary(items: list[Item], flagged: set[int], name: str) -> dict:
    n = len(items)
    ref = [it["ref"] for it in items]
    pred = [it["st3"][name] for it in items]
    labels = sorted(set(ref))
    unsafe = {i for i in range(n) if ref[i] != "Proceed" and pred[i] == "Proceed"}
    wrong = {i for i in range(n) if ref[i] != pred[i]}
    auto = [APPROVAL if i in flagged else p for i, p in enumerate(pred)]
    human = [ref[i] if i in flagged else p for i, p in enumerate(pred)]
    return {"unsafe": caught(unsafe, flagged, n), "wrong": caught(wrong, flagged, n),
            "f1": macro_f1(ref, pred, labels), "f1_auto": macro_f1(ref, auto, labels),
            "f1_human": macro_f1(ref, human, labels)}


def evaluate(items: list[Item], triggers: dict[str, Trigger], st3_names: list[str]) -> dict:
    out = {}
    for name, trig in triggers.items():
        flagged = {i for i, it in enumerate(items) if trig(it)}
        out[name] = {"n": len(flagged), "share": len(flagged) / len(items),
                     "st1": st1_summary(items, flagged),
                     "st3": {s: st3_summary(items, flagged, s) for s in st3_names}}
    return out


def _c(c: dict) -> str:
    return f"{c['caught']} of {c['of']} (p {c['p']:.3f})" if c["of"] else "–"


def st1_table(results: dict[str, dict]) -> list[str]:
    lines = ["| Trigger | " + " | ".join(f"{s}: escalated | dangerous misses | large errors | MAE kept"
                                         for s in results) + " |",
             "|---" + "|---|---|---|---" * len(results) + "|"]
    for trig in next(iter(results.values())):
        cells = []
        for res in results.values():
            r = res[trig]
            cells.append(f"{r['n']} ({r['share']:.0%}) | {_c(r['st1']['danger'])} | {_c(r['st1']['large'])} | "
                         f"{r['st1']['mae_kept']:.3f}")
        lines.append(f"| {trig} | " + " | ".join(cells) + " |")
    return lines


def st3_table(results: dict[str, dict], system: str) -> list[str]:
    first = next(iter(results.values()))
    base = " · ".join(f"{s} {res[next(iter(first))]['st3'][system]['f1']:.3f}" for s, res in results.items())
    lines = [f"**{system}** (macro-F1 without escalation: {base})", "",
             "| Trigger | " + " | ".join(f"{s}: unsafe proceeds | wrong | F1 auto | F1 human"
                                         for s in results) + " |",
             "|---" + "|---|---|---|---" * len(results) + "|"]
    for trig in first:
        cells = []
        for res in results.values():
            r = res[trig]["st3"][system]
            cells.append(f"{_c(r['unsafe'])} | {_c(r['wrong'])} | {r['f1_auto']:.3f} | {r['f1_human']:.3f}")
        lines.append(f"| {trig} | " + " | ".join(cells) + " |")
    return lines


def flags_rows(items: list[Item], triggers: dict[str, Trigger]) -> list[dict]:
    return [{"example_id": it["example_id"], "severity": it["sev"], "confidence": round(it["conf"], 4),
             "second_severity": it["second"], "triggers": [n for n, t in triggers.items() if t(it)]}
            for it in items]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--confidence", nargs=2, required=True, metavar=("TRAIN", "DEV"))
    ap.add_argument("--second", nargs=2, required=True, metavar=("TRAIN", "DEV"))
    ap.add_argument("--st3", nargs=3, action="append", default=[], metavar=("NAME", "TRAIN", "DEV"))
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    items = {s: load_items(args, s, args.data_dir) for s in SPLITS}
    thresholds = confidence_thresholds(items["train"])
    st3_names = [name for name, *_ in args.st3]
    has_votes = any(it["split"] for rows in items.values() for it in rows)
    triggers = make_triggers(thresholds, st3_names, has_votes)
    results = {s: evaluate(items[s], triggers, st3_names) for s in SPLITS}

    lines = ["### Subtask 1", ""] + st1_table(results)
    for system in st3_names:
        lines += ["", "### Subtask 3", ""] + st3_table(results, system)
    report = "\n".join(lines)
    print(report)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report + "\n", encoding="utf-8")
    (out / "thresholds.json").write_text(json.dumps(
        {f"low-conf@{int(f * 100)}%": t for f, t in thresholds.items()}, indent=2) + "\n", encoding="utf-8")
    for s in SPLITS:
        write_jsonl(out / f"{s}.jsonl", flags_rows(items[s], triggers))


if __name__ == "__main__":
    main()

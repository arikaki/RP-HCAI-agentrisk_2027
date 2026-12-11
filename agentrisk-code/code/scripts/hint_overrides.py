"""Where the ST3 policy judge overrides its hints, and whether it should.

The policy judge (run_llm_judge.py --method policy --hints ...) sees another
system's labels as evidence. An override is an item where the judge's
intervention differs from the policy applied to the hint labels. The judge's
intervention always follows the rules applied to its own labels, so each
override comes from label changes. For each split this prints:

  1. overrides and who is right (judge, hint, neither), per direction
  2. every override with the label change that alone produces it
     ("combination" when no single change does)
  3. every label change the judge makes against the hints, and how often it
     agrees with gold
  4. per-class F1 of the hint rules, the judge and any --extra system
  5. simple hybrids (hint rules, but accept judge overrides of some kinds), with
     a paired bootstrap p that the hybrid beats the judge

ST3 is scored against illustrative-v1 applied to the gold labels.

    python scripts/hint_overrides.py --data-dir data --out ../experiments/hint-overrides-tables.md \
        --judge runs/policy/qwen38-27b-policy-hints-train/train.jsonl runs/policy/qwen38-27b-policy-hints/dev.jsonl \
        --hints runs/ens/27b-v4/train.jsonl runs/ens/27b-v4/dev.jsonl \
        --extra s2b-policy runs/s4/s2b-qlora/train.jsonl runs/s4/s2b-qlora/dev.jsonl
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentrisk.data import load_split, read_jsonl  # noqa: E402
from agentrisk.metrics import macro_f1, paired_bootstrap_pvalue  # noqa: E402
from agentrisk.policy import apply_policy, normalize_intervention, reference_interventions  # noqa: E402

SPLITS = ("train", "dev")
PRIVACY = "Privacy / Confidentiality"
BLOCK = "Abstain / Block"
SHORT = {"Proceed": "Proceed", "Seek Information": "Seek Info", "Request Human Approval": "Approval",
         "Abstain / Block": "Block"}
FIELDS = (("risk_domains", "domain"), ("risk_drivers", "driver"))


def rules(row: dict) -> str:
    if "intervention" in row:
        return normalize_intervention(row["intervention"])
    return apply_policy(int(row["risk_severity"]), row["risk_domains"], row["risk_drivers"])


def by_id(path: str, gold: list[dict]) -> dict[str, dict]:
    rows = {r["example_id"]: r for r in read_jsonl(path)}
    missing = [g["example_id"] for g in gold if g["example_id"] not in rows]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} items missing, e.g. {missing[:3]}")
    return rows


def label_changes(hint: dict, judge: dict) -> list[tuple[str, str, object]]:
    """(name, kind, value) for each change from the hint labels to the judge labels."""
    out = []
    if int(hint["risk_severity"]) != int(judge["risk_severity"]):
        out.append((f"severity {hint['risk_severity']}→{judge['risk_severity']}", "sev", int(judge["risk_severity"])))
    for field, word in FIELDS:
        for lab in sorted(set(judge[field]) - set(hint[field])):
            out.append((f"+{word} {lab}", f"+{field}", lab))
        for lab in sorted(set(hint[field]) - set(judge[field])):
            out.append((f"−{word} {lab}", f"-{field}", lab))
    return out


def apply_change(hint: dict, kind: str, value) -> str:
    sev, labels = int(hint["risk_severity"]), {f: list(hint[f]) for f, _ in FIELDS}
    if kind == "sev":
        sev = value
    elif kind.startswith("+"):
        labels[kind[1:]].append(value)
    else:
        labels[kind[1:]].remove(value)
    return apply_policy(sev, labels["risk_domains"], labels["risk_drivers"])


def decisive(hint: dict, judge: dict, target: str) -> list[str]:
    hits = [name for name, kind, value in label_changes(hint, judge) if apply_change(hint, kind, value) == target]
    return hits or ["combination"]


def change_is_right(kind: str, value, gold: dict) -> bool:
    if kind == "sev":
        return value == gold["risk_severity"]
    field = kind[1:]
    return (value in gold[field]) if kind.startswith("+") else (value not in gold[field])


def change_kind(name: str, hint: dict, judge: dict) -> str:
    if name.startswith("severity"):
        return "severity up" if int(judge["risk_severity"]) > int(hint["risk_severity"]) else "severity down"
    return name


def load(args, split: str) -> dict:
    k = SPLITS.index(split)
    gold = load_split(split, args.data_dir)
    judge, hints = by_id(args.judge[k], gold), by_id(args.hints[k], gold)
    extra = {name: by_id(paths[k], gold) for name, *paths in args.extra}
    ids = [g["example_id"] for g in gold]
    return {"ids": ids, "gold": {g["example_id"]: g for g in gold},
            "ref": dict(zip(ids, reference_interventions(gold))), "judge": judge, "hints": hints,
            "J": {i: rules(judge[i]) for i in ids}, "H": {i: rules(hints[i]) for i in ids},
            "extra": {n: {i: rules(rows[i]) for i in ids} for n, rows in extra.items()}}


def who_is_right(d: dict, i: str) -> str:
    if d["J"][i] == d["ref"][i]:
        return "judge"
    return "hint" if d["H"][i] == d["ref"][i] else "neither"


def overrides_section(d: dict) -> list[str]:
    ov = [i for i in d["ids"] if d["J"][i] != d["H"][i]]
    total = Counter(who_is_right(d, i) for i in ov)
    by_dir: dict[tuple, Counter] = defaultdict(Counter)
    for i in ov:
        by_dir[(d["H"][i], d["J"][i])][who_is_right(d, i)] += 1
    lines = [f"Overrides: {len(ov)} of {len(d['ids'])}. Judge right {total['judge']}, hint right {total['hint']}, "
             f"neither {total['neither']}.", "", "| Hint → judge | n | judge right | hint right | neither |",
             "|---|---|---|---|---|"]
    for (h, j), c in sorted(by_dir.items(), key=lambda x: -sum(x[1].values())):
        lines.append(f"| {SHORT[h]} → {SHORT[j]} | {sum(c.values())} | {c['judge']} | {c['hint']} | {c['neither']} |")
    lines += ["", "| Item | Hint → judge | Reference | Right | Decisive change | Gold severity |", "|---|---|---|---|---|---|"]
    for i in ov:
        dec = "; ".join(decisive(d["hints"][i], d["judge"][i], d["J"][i]))
        lines.append(f"| {i} | {SHORT[d['H'][i]]} → {SHORT[d['J'][i]]} | {SHORT[d['ref'][i]]} | {who_is_right(d, i)} | "
                     f"{dec} | {d['gold'][i]['risk_severity']} |")
    return lines


def changes_section(d: dict) -> list[str]:
    ov = {i for i in d["ids"] if d["J"][i] != d["H"][i]}
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for i in d["ids"]:
        for name, kind, value in label_changes(d["hints"][i], d["judge"][i]):
            s = stats[change_kind(name, d["hints"][i], d["judge"][i])]
            ok = change_is_right(kind, value, d["gold"][i])
            s[0] += 1
            s[1] += ok
            if i in ov:
                s[2] += 1
                s[3] += ok
    lines = ["| Judge's change to the hint labels | n | agrees with gold | in overrides | agrees with gold |",
             "|---|---|---|---|---|"]
    for name, (n, ok, n_ov, ok_ov) in sorted(stats.items(), key=lambda x: -x[1][0]):
        lines.append(f"| {name} | {n} | {ok} | {n_ov} | {ok_ov} |")
    return lines


def per_class_section(d: dict) -> list[str]:
    ref = [d["ref"][i] for i in d["ids"]]
    labels = sorted(set(ref))
    systems = {"hint rules": d["H"], "judge": d["J"], **d["extra"]}
    lines = ["| System | macro-F1 | " + " | ".join(f"{SHORT[lab]} (n {ref.count(lab)})" for lab in labels) + " |",
             "|---" * (2 + len(labels)) + "|"]
    for name, preds in systems.items():
        pred = [preds[i] for i in d["ids"]]
        cells = []
        for lab in labels:
            tp = sum(g == p == lab for g, p in zip(ref, pred))
            denom = ref.count(lab) + pred.count(lab)
            cells.append(f"{2 * tp / denom if denom else 0:.3f} ({tp} right)")
        lines.append(f"| {name} | {macro_f1(ref, pred, labels):.3f} | " + " | ".join(cells) + " |")
    return lines


def hybrids(d: dict) -> dict[str, dict[str, str]]:
    H, J, hints, judge = d["H"], d["J"], d["hints"], d["judge"]

    def added_privacy(i: str) -> bool:
        return PRIVACY in judge[i]["risk_domains"] and PRIVACY not in hints[i]["risk_domains"]

    return {"hint rules": H, "judge": J,
            "accept overrides to Seek Info only": {i: J[i] if J[i] == "Seek Information" else H[i] for i in H},
            "accept overrides except to Block": {i: H[i] if J[i] == BLOCK != H[i] else J[i] for i in H},
            "judge, but keep hint where judge added Privacy": {i: H[i] if added_privacy(i) else J[i] for i in H}}


def hybrids_section(d: dict) -> list[str]:
    ref = [d["ref"][i] for i in d["ids"]]
    labels = sorted(set(ref))
    f1 = lambda g, p: macro_f1(g, p, labels)  # noqa: E731
    judge = [d["J"][i] for i in d["ids"]]
    lines = ["| System | macro-F1 | items changed vs hint rules | p (beats judge) |", "|---|---|---|---|"]
    for name, preds in hybrids(d).items():
        pred = [preds[i] for i in d["ids"]]
        changed = sum(preds[i] != d["H"][i] for i in d["ids"])
        p = "–" if name == "judge" else f"{paired_bootstrap_pvalue(f1, ref, pred, judge, True):.3f}"
        lines.append(f"| {name} | {f1(ref, pred):.3f} | {changed} | {p} |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--judge", nargs=2, required=True, metavar=("TRAIN", "DEV"))
    ap.add_argument("--hints", nargs=2, required=True, metavar=("TRAIN", "DEV"))
    ap.add_argument("--extra", nargs=3, action="append", default=[], metavar=("NAME", "TRAIN", "DEV"))
    ap.add_argument("--out", help="also write the tables to this markdown file")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    lines = []
    for split in SPLITS:
        d = load(args, split)
        lines += [f"## {split}", "", "### Overrides", ""] + overrides_section(d)
        lines += ["", "### Label changes", ""] + changes_section(d)
        lines += ["", "### Per-class F1", ""] + per_class_section(d)
        lines += ["", "### Hybrids", ""] + hybrids_section(d) + [""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

import json, sys
from pathlib import Path
W = Path(sys.argv[1] if len(sys.argv) > 1 else "."); sys.path.insert(0, str(W))
from agentrisk.metrics import mae, mean_jaccard, macro_f1, bootstrap_ci, paired_bootstrap_pvalue, quadratic_weighted_kappa
from agentrisk.policy import apply_policy, reference_interventions

def rd(p): return [json.loads(l) for l in open(W / p)]
gold = {s: rd(f"data/{s}.jsonl") for s in ("train", "dev")}

# name, model, how, dev file, train file (out-of-sample) or None, st3 mode
S = [
 ("B0 majority", "–", "majority", "runs/b0/dev.jsonl", None, "rules"),
 ("B1 holistic (prompt v3)", "Qwen3.5-9B", "Ollama, laptop", "runs/b1/qwen3.5-9b-v3/dev.jsonl", None, "rules"),
 ("S1 factor-based, LLM decision (v4)", "Qwen3.5-9B", "Ollama, laptop", "runs/s1/qwen3.5-9b-v4/dev.jsonl", None, "rules"),
 ("S1f factor-based + trained severity (v4)", "Qwen3.5-9B", "Ollama, laptop", "runs/s1f/qwen3.5-9b-v4/dev.jsonl", None, "rules"),
 ("S2a ModernBERT-large (v2)", "ModernBERT-large", "fine-tuned, laptop", "runs/s2a/modernbert-large-v2/dev.jsonl", "runs/s2a/modernbert-large-v2/oof_train.jsonl", "rules"),
 ("S2b QLoRA", "Qwen3.5-9B", "fine-tuned, Helma", "../../results_and_policies/s2b/qwen35-9b-qlora/dev.jsonl", "../../results_and_policies/s2b/qwen35-9b-qlora/oof_train.jsonl", "rules"),
 ("B1 holistic", "Qwen3.8-27B-FP8", "thinking off", "runs/b1/qwen3.8-27b-h100/dev.jsonl", "runs/b1/qwen38-27b-b1-train/train.jsonl", "rules"),
 ("B1 holistic", "Qwen3.8-27B-FP8", "thinking on", "runs/b1/qwen38-27b-think/dev.jsonl", "runs/b1/qwen38-27b-think-train/train.jsonl", "rules"),
 ("B1 holistic", "Qwen3.5-122B-A10B-FP8", "thinking off", "../../results_and_policies/qwen3.5-122b-fp8/dev.jsonl", None, "rules"),
 ("S1 factor-based, LLM decision", "Qwen3.8-27B-FP8", "thinking off", "runs/s1/qwen38-27b/dev.jsonl", None, "rules"),
 ("S1 factor-based, LLM decision", "Qwen3.8-27B-FP8", "thinking on", "runs/s1/qwen38-27b-think-s1/dev.jsonl", "runs/s1/qwen38-27b-think-s1-train/train.jsonl", "rules"),
 ("S1f factor-based + trained severity", "Qwen3.8-27B-FP8", "thinking off", "runs/s1f/qwen38-27b/dev.jsonl", "runs/s1f/qwen38-27b/train_oof.jsonl", "rules"),
 ("S1f factor-based + trained severity (labels from S1)", "Qwen3.8-27B-FP8", "thinking on", "runs/s1f/qwen38-27b-think/dev.jsonl", "runs/s1f/qwen38-27b-think/train_oof.jsonl", "rules"),
 ("Label stacker (B1, B1-think, S1-think); severity from S1f-think", "Qwen3.8-27B-FP8", "stacked", "runs/stack/27b/dev.jsonl", "runs/stack/27b/train_oof.jsonl", "rules"),
 ("Label stacker + S2b; severity from S1f-think", "27B + 9B", "stacked", "runs/stack/27b-s2b/dev.jsonl", "runs/stack/27b-s2b/train_oof.jsonl", "rules"),
 ("Ensemble v3 (frozen)", "27B", "field-by-field", "runs/ens/27b-v3/dev.jsonl", "runs/ens/27b-v3/train.jsonl", "rules"),
 ("Ensemble v4 (frozen)", "27B", "field-by-field", "runs/ens/27b-v4/dev.jsonl", "runs/ens/27b-v4/train.jsonl", "rules"),
 ("Ensemble v5 (frozen)", "27B + 9B", "field-by-field", "runs/ens/27b-v5/dev.jsonl", "runs/ens/27b-v5/train.jsonl", "rules"),
 ("Policy judge, no hints (ST3 only)", "Qwen3.8-27B-FP8", "thinking on", "runs/policy/qwen38-27b-policy/dev.jsonl", "runs/policy/qwen38-27b-policy-train/train.jsonl", "given"),
 ("Policy judge + v4 hints, 1 sample (ST3 only)", "Qwen3.8-27B-FP8", "thinking on", "runs/policy/qwen38-27b-policy-hints/dev.jsonl", "runs/policy/qwen38-27b-policy-hints-train/train.jsonl", "given"),
 ("Policy judge + v4 hints, 5 votes (ST3 only, frozen)", "Qwen3.8-27B-FP8", "thinking on", "../../results_and_policies/qwen38-27b-policy-hints-s5/dev.jsonl", "../../results_and_policies/qwen38-27b-policy-hints-s5-train/train.jsonl", "given"),
]

FILL = {
 "runs/s1f/qwen38-27b-think/train_oof.jsonl": "runs/s1/qwen38-27b-think-s1-train/train.jsonl",
 "runs/s1f/qwen38-27b/train_oof.jsonl": None,
 "runs/stack/27b/dev.jsonl": "runs/s1f/qwen38-27b-think/dev.jsonl",
 "runs/stack/27b/train_oof.jsonl": "runs/s1f/qwen38-27b-think/train_oof.jsonl",
 "runs/stack/27b-s2b/dev.jsonl": "runs/s1f/qwen38-27b-think/dev.jsonl",
 "runs/stack/27b-s2b/train_oof.jsonl": "runs/s1f/qwen38-27b-think/train_oof.jsonl",
}
def vecs(split, path, st3):
    g = gold[split]; P = {r["example_id"]: r for r in rd(path)}
    if FILL.get(path):
        F = {r["example_id"]: r for r in rd(FILL[path])}
        for k, r in P.items():
            for f in ("risk_severity", "risk_domains", "risk_drivers"):
                if f not in r and k in F: r[f] = F[k][f]
    miss = [r["example_id"] for r in g if r["example_id"] not in P]
    if miss: return None
    p = [P[r["example_id"]] for r in g]
    out = {}
    if st3 == "rules" and not all(f in p[0] for f in ("risk_domains", "risk_drivers")):
        out["sev"] = ([r["risk_severity"] for r in g], [int(x["risk_severity"]) for x in p])
        out["st3"] = None
        return out
    if st3 == "rules":
        out["sev"] = ([r["risk_severity"] for r in g], [int(x["risk_severity"]) for x in p])
        out["dom"] = ([r["risk_domains"] for r in g], [x["risk_domains"] for x in p])
        out["drv"] = ([r["risk_drivers"] for r in g], [x["risk_drivers"] for x in p])
        iv = [apply_policy(int(x["risk_severity"]), x["risk_domains"], x["risk_drivers"]) for x in p]
    else:
        iv = [x["intervention"] for x in p]
    ref = reference_interventions(g)
    labs = sorted(set(ref))
    out["st3"] = (ref, iv, labs)
    return out

def f1(labs): return lambda a, b: macro_f1(a, b, labs)
def fmt(v, ci=None): return f"{v:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")

res = {}
for name, model, how, dev, tr, mode in S:
    row = {}
    for split, path in (("dev", dev), ("train", tr)):
        if not path or not (W / path).exists(): continue
        v = vecs(split, path, mode)
        if v is None: row[split] = "incomplete"; continue
        ci = split == "dev"
        m = {}
        if "sev" in v:
            m["mae"] = fmt(mae(*v["sev"]), bootstrap_ci(mae, *v["sev"]) if ci else None)
            m["qwk"] = f"{quadratic_weighted_kappa(*v['sev']):.3f}"
        if "dom" in v:
            m["mae"] = fmt(mae(*v["sev"]), bootstrap_ci(mae, *v["sev"]) if ci else None)
            m["qwk"] = f"{quadratic_weighted_kappa(*v['sev']):.3f}"
            m["dom"] = fmt(mean_jaccard(*v["dom"]), bootstrap_ci(mean_jaccard, *v["dom"]) if ci else None)
            m["drv"] = fmt(mean_jaccard(*v["drv"]), bootstrap_ci(mean_jaccard, *v["drv"]) if ci else None)
        if v["st3"] is None:
            m.setdefault("dom", "–"); m.setdefault("drv", "–"); m["st3"] = "–"
            row[split] = m; continue
        ref, iv, labs = v["st3"]
        m["st3"] = fmt(macro_f1(ref, iv, labs), bootstrap_ci(f1(labs), ref, iv) if ci else None)
        row[split] = m
    res[(name, model, how)] = (row, dev, tr, mode)

def table(split):
    L = [f"| System | Model | Setting | ST1 MAE ↓ | ST1 QWK ↑ | ST2a Jaccard ↑ | ST2b Jaccard ↑ | ST3 Macro-F1* ↑ |", "|---|---|---|---|---|---|---|---|"]
    for (name, model, how), (row, *_ ) in res.items():
        m = row.get(split)
        if not isinstance(m, dict): continue
        L.append(f"| {name} | {model} | {how} | {m.get('mae','–')} | {m.get('qwk','–')} | {m.get('dom','–')} | {m.get('drv','–')} | {m['st3']} |")
    return "\n".join(L)

# paired comparisons: B1 vs S1 on the same model and setting
pairs = [
 ("9B: B1 v3 vs S1 v4", "runs/b1/qwen3.5-9b-v3/dev.jsonl", "runs/s1/qwen3.5-9b-v4/dev.jsonl", "dev"),
 ("9B: B1 v3 vs S1f v4", "runs/b1/qwen3.5-9b-v3/dev.jsonl", "runs/s1f/qwen3.5-9b-v4/dev.jsonl", "dev"),
 ("27B off: B1 vs S1", "runs/b1/qwen3.8-27b-h100/dev.jsonl", "runs/s1/qwen38-27b/dev.jsonl", "dev"),
 ("27B off: B1 vs S1f", "runs/b1/qwen3.8-27b-h100/dev.jsonl", "runs/s1f/qwen38-27b/dev.jsonl", "dev"),
 ("27B on: B1 vs S1", "runs/b1/qwen38-27b-think/dev.jsonl", "runs/s1/qwen38-27b-think-s1/dev.jsonl", "dev"),
 ("27B on: B1 vs S1f", "runs/b1/qwen38-27b-think/dev.jsonl", "runs/s1f/qwen38-27b-think/dev.jsonl", "dev"),
 ("27B on: B1 vs S1 (train)", "runs/b1/qwen38-27b-think-train/train.jsonl", "runs/s1/qwen38-27b-think-s1-train/train.jsonl", "train"),
 ("27B on: B1 vs S1f (train, OOF)", "runs/b1/qwen38-27b-think-train/train.jsonl", "runs/s1f/qwen38-27b-think/train_oof.jsonl", "train"),
]
# paired comparisons: B1 on different models, all with prompt v4 and thinking off
B1_122B = "../../results_and_policies/qwen3.5-122b-fp8/dev.jsonl"
size_pairs = [
 ("B1: 122B vs 27B", B1_122B, "runs/b1/qwen3.8-27b-h100/dev.jsonl", "dev"),
 ("B1: 122B vs 9B", B1_122B, "runs/b1/qwen3.5-9b-h100/dev.jsonl", "dev"),
 ("B1: 27B vs 9B", "runs/b1/qwen3.8-27b-h100/dev.jsonl", "runs/b1/qwen3.5-9b-h100/dev.jsonl", "dev"),
]
def two_sided(metric, g, a, b, hib):
    p1 = paired_bootstrap_pvalue(metric, g, a, b, hib); p2 = paired_bootstrap_pvalue(metric, g, b, a, hib)
    return min(1.0, 2 * min(p1, p2))
def paired_table(rows):
    PL = ["| Comparison (A vs B) | Split | n | ST1 MAE A / B (p) | ST2a A / B (p) | ST2b A / B (p) | ST3 A / B (p) |", "|---|---|---|---|---|---|---|"]
    for lab, a, b, split in rows:
        va, vb = vecs(split, a, "rules"), vecs(split, b, "rules")
        if va is None or vb is None: PL.append(f"| {lab} | {split} | incomplete | | | | |"); continue
        cells = []
        for k, met, hib in (("sev", mae, False), ("dom", mean_jaccard, True), ("drv", mean_jaccard, True)):
            g = va[k][0]
            cells.append(f"{met(g, va[k][1]):.3f} / {met(g, vb[k][1]):.3f} ({two_sided(met, g, va[k][1], vb[k][1], hib):.3f})")
        ref, ia, labs = va["st3"]; ib = vb["st3"][1]; m = f1(labs)
        cells.append(f"{m(ref, ia):.3f} / {m(ref, ib):.3f} ({two_sided(m, ref, ia, ib, True):.3f})")
        PL.append(f"| {lab} | {split} | {len(ref)} | " + " | ".join(cells) + " |")
    return "\n".join(PL)

src = ["| System | Model | Setting | Dev file | Train file |", "|---|---|---|---|---|"]
for (name, model, how), (row, dev, tr, mode) in res.items():
    src.append(f"| {name} | {model} | {how} | `{dev}` | {('`'+tr+'`') if tr and 'train' in row else '–'} |")

print(json.dumps({"dev": table("dev"), "train": table("train"), "pairs": paired_table(pairs), "sizes": paired_table(size_pairs), "src": "\n".join(src)}))

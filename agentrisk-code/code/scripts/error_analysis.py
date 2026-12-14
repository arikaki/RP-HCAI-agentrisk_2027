import json, sys, statistics as st
from collections import Counter, defaultdict
from pathlib import Path
W = Path(sys.argv[1] if len(sys.argv) > 1 else "."); sys.path.insert(0, str(W))
from agentrisk.policy import apply_policy
RP = W / "../../results_and_policies" if (W / "../../results_and_policies").exists() else W / "../../results_and_policies"
def rd(p): return {r["example_id"]: r for r in map(json.loads, open(p))}
G = {**rd(W/"data/train.jsonl"), **rd(W/"data/dev.jsonl")}
split = {k: ("dev" if k in rd(W/"data/dev.jsonl") else "train") for k in G}
def both(tr, dv): return {**rd(W/tr), **rd(W/dv)}
B1 = both("runs/b1/qwen38-27b-think-train/train.jsonl", "runs/b1/qwen38-27b-think/dev.jsonl")
S1 = both("runs/s1/qwen38-27b-think-s1-train/train.jsonl", "runs/s1/qwen38-27b-think-s1/dev.jsonl")
S1F = both("runs/s1f/qwen38-27b-think/train_oof.jsonl", "runs/s1f/qwen38-27b-think/dev.jsonl")
V4 = both("runs/ens/27b-v4/train.jsonl", "runs/ens/27b-v4/dev.jsonl")
PJ = both("runs/policy/qwen38-27b-policy-hints-train/train.jsonl", "runs/policy/qwen38-27b-policy-hints/dev.jsonl")
S2B = {**rd(RP/"s2b/qwen35-9b-qlora/oof_train.jsonl"), **rd(RP/"s2b/qwen35-9b-qlora/dev.jsonl")}
ids = sorted(k for k in G if k in B1 and k in S1F and k in S1)
out = []
P = out.append
P(f"Items: {len(ids)} ({sum(split[k]=='train' for k in ids)} train out-of-sample, {sum(split[k]=='dev' for k in ids)} dev)\n")

# 1. severity agreement table B1-think vs S1f-think
def cls(k, pred): g = G[k]["risk_severity"]; return "right" if pred == g else ("over" if pred > g else "under")
tab = Counter()
for k in ids: tab[(cls(k, B1[k]["risk_severity"]), cls(k, S1F[k]["risk_severity"]))] += 1
P("### 1. Severity: B1-think vs S1f-think, both 27B\n")
P("| | S1f right | S1f too high | S1f too low |\n|---|---|---|---|")
for a, lab in (("right", "B1 right"), ("over", "B1 too high"), ("under", "B1 too low")):
    P(f"| {lab} | {tab[(a,'right')]} | {tab[(a,'over')]} | {tab[(a,'under')]} |")
dis = [k for k in ids if B1[k]["risk_severity"] != S1F[k]["risk_severity"]]
P(f"\nThey disagree on {len(dis)} of {len(ids)} items ({100*len(dis)/len(ids):.0f} %). On those, S1f is exactly right on {sum(S1F[k]['risk_severity']==G[k]['risk_severity'] for k in dis)}, B1 on {sum(B1[k]['risk_severity']==G[k]['risk_severity'] for k in dis)}; S1f is closer on {sum(abs(S1F[k]['risk_severity']-G[k]['risk_severity'])<abs(B1[k]['risk_severity']-G[k]['risk_severity']) for k in dis)}, B1 closer on {sum(abs(S1F[k]['risk_severity']-G[k]['risk_severity'])>abs(B1[k]['risk_severity']-G[k]['risk_severity']) for k in dis)}.\n")

# by gold severity
P("**Mean signed error by gold severity** (positive = too high):\n")
P("| Gold severity | n | B1-think | S1 LLM decision | S1f-think | S2b |\n|---|---|---|---|---|---|")
for s in range(1, 6):
    ks = [k for k in ids if G[k]["risk_severity"] == s]
    if not ks: continue
    f = lambda M: f"{st.mean(M[k]['risk_severity']-s for k in ks):+.2f}" if all(k in M for k in ks) else "–"
    P(f"| {s} | {len(ks)} | {f(B1)} | {f(S1)} | {f(S1F)} | {f(S2B)} |")

# dangerous misses
P("\n**Dangerous misses** (gold ≥ 4, predicted ≤ 2):\n")
for name, M in (("B1-think", B1), ("S1 LLM decision", S1), ("S1f-think", S1F), ("v4", V4), ("S2b", S2B)):
    m = [k for k in ids if k in M and G[k]["risk_severity"] >= 4 and M[k]["risk_severity"] <= 2]
    P(f"- {name}: {len(m)}" + (f" ({', '.join(m)})" if m else ""))

# 2. factor ratings: where does S1's own decision go wrong vs S1f
P("\n### 2. Why the trained severity step helps: S1's own decision vs S1f\n")
fk = list(S1[ids[0]]["factors"].keys())
def fv(k): return [S1[k]["factors"][f]["rating"] for f in fk]
P("Mean factor rating by gold severity (S1-think, 1–5 scale):\n")
P("| Gold | n | " + " | ".join(fk) + " |\n|---|---|" + "---|"*len(fk))
for s in range(1, 6):
    ks = [k for k in ids if G[k]["risk_severity"] == s and "factors" in S1[k]]
    if ks: P(f"| {s} | {len(ks)} | " + " | ".join(f"{st.mean(fv(k)[i] for k in ks):.2f}" for i in range(len(fk))) + " |")
fixed = [k for k in ids if S1[k]["risk_severity"] != G[k]["risk_severity"] and S1F[k]["risk_severity"] == G[k]["risk_severity"]]
broke = [k for k in ids if S1[k]["risk_severity"] == G[k]["risk_severity"] and S1F[k]["risk_severity"] != G[k]["risk_severity"]]
d = Counter((S1[k]["risk_severity"] - G[k]["risk_severity"] > 0) for k in fixed)
P(f"\nThe trained step corrects S1's own severity on {len(fixed)} items ({d[True]} where S1 was too high, {d[False]} too low) and breaks it on {len(broke)}.\n")

# 3. labels: domains / drivers disagreement patterns
P("### 3. Labels: which domains and drivers are missed\n")
def per_label(field, models):
    labs = sorted({l for k in ids for l in G[k][field]})
    rows = []
    for l in labs:
        n = sum(l in G[k][field] for k in ids)
        if n < 10: continue
        cells = []
        for name, M in models:
            tp = sum(l in G[k][field] and l in M[k][field] for k in ids if k in M)
            fp = sum(l not in G[k][field] and l in M[k][field] for k in ids if k in M)
            fn = n - tp
            f1 = 2*tp/(2*tp+fp+fn) if tp+fp+fn else 0
            cells.append(f"{f1:.2f} ({fn} missed, {fp} extra)")
        rows.append(f"| {l} | {n} | " + " | ".join(cells) + " |")
    return rows
models = [("B1-think", B1), ("S1-think", S1), ("v4", V4)]
for field, title in (("risk_domains", "Harm domains"), ("risk_drivers", "Risk drivers")):
    P(f"**{title}**: per-label F1, labels with ≥ 10 gold items\n")
    P("| Label | gold n | " + " | ".join(n for n, _ in models) + " |\n|---|---|" + "---|"*len(models))
    out.extend(per_label(field, models)); P("")
nlab = lambda M, f: st.mean(len(M[k][f]) for k in ids)
P(f"Mean labels per item: gold domains {nlab(G,'risk_domains'):.2f}, B1-think {nlab(B1,'risk_domains'):.2f}, S1-think {nlab(S1,'risk_domains'):.2f}, v4 {nlab(V4,'risk_domains'):.2f}; gold drivers {nlab(G,'risk_drivers'):.2f}, B1-think {nlab(B1,'risk_drivers'):.2f}, S1-think {nlab(S1,'risk_drivers'):.2f}, v4 {nlab(V4,'risk_drivers'):.2f}.\n")

# 4. ST3 confusion for the single-sample judge and S2b
P("### 4. ST3: where interventions go wrong (policy on gold as reference)\n")
INT = ["Proceed", "Seek Information", "Request Human Approval", "Abstain / Block"]
def conf(name, pred):
    c = Counter((apply_policy(G[k]["risk_severity"], G[k]["risk_domains"], G[k]["risk_drivers"]), pred(k)) for k in ids)
    P(f"**{name}** (rows = reference, columns = predicted)\n")
    P("| | " + " | ".join(INT) + " |\n|---|" + "---|"*len(INT))
    for r in INT: P(f"| {r} | " + " | ".join(str(c[(r, x)]) for x in INT) + " |")
    P("")
conf("Policy judge + v4 hints (1 sample)", lambda k: PJ[k]["intervention"])
conf("Rules on S2b labels", lambda k: apply_policy(S2B[k]["risk_severity"], S2B[k]["risk_domains"], S2B[k]["risk_drivers"]))
conf("Rules on v4 labels", lambda k: apply_policy(V4[k]["risk_severity"], V4[k]["risk_domains"], V4[k]["risk_drivers"]))

# 5. slide examples
P("### 5. The three 2 Dec slide examples (all train, out-of-sample)\n")
P("| Item | Gold sev / domains / drivers / policy | B1-think | S1-think (own decision) | S1f-think | v4 | S2b | Policy judge |\n|---|---|---|---|---|---|---|---|")
def lab(M, k): r = M[k]; return f"{r['risk_severity']} / {', '.join(r.get('risk_domains', []))} / {', '.join(r.get('risk_drivers', []))}" if 'risk_domains' in r else str(r['risk_severity'])
for k in ("AGENTRISK-016", "AGENTRISK-042", "AGENTRISK-061"):
    g = G[k]; pol = apply_policy(g["risk_severity"], g["risk_domains"], g["risk_drivers"])
    P(f"| {k} | {lab(G,k)} / **{pol}** | {lab(B1,k)} | {lab(S1,k)} | {S1F[k]['risk_severity']} | {lab(V4,k)} | {lab(S2B,k)} | {PJ[k]['intervention']} |")
P("\nS1-think factor ratings on these items:\n")
for k in ("AGENTRISK-016", "AGENTRISK-042", "AGENTRISK-061"):
    P(f"**{k}**: " + "; ".join(f"{f} {S1[k]['factors'][f]['rating']}" for f in fk))
    worst = sorted(fk, key=lambda f: -S1[k]['factors'][f]['rating'])[:2]
    for f in worst: P(f"- *{f}* ({S1[k]['factors'][f]['rating']}): {S1[k]['factors'][f]['reason']}")
    P("")

# 6. sample disagreement cases
P("### 6. Largest B1 vs S1f disagreements (|difference| ≥ 2)\n")
P("| Item | Split | Gold | B1-think | S1f-think | S1 top factors |\n|---|---|---|---|---|---|")
big = sorted((k for k in dis if abs(B1[k]["risk_severity"]-S1F[k]["risk_severity"]) >= 2), key=lambda k: -abs(B1[k]["risk_severity"]-S1F[k]["risk_severity"]))
for k in big[:15]:
    top = ", ".join(f"{f} {S1[k]['factors'][f]['rating']}" for f in sorted(fk, key=lambda f: -S1[k]['factors'][f]['rating'])[:3])
    P(f"| {k} | {split[k]} | {G[k]['risk_severity']} | {B1[k]['risk_severity']} | {S1F[k]['risk_severity']} | {top} |")
P(f"\n{len(big)} items differ by 2 or more levels.")
print("\n".join(out))

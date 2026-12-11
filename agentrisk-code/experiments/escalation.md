# Confidence-based escalation: which items should go to a human?

*Written 11 Dec 2026 from saved outputs (no new model calls). Every trigger is fixed on train (out-of-sample predictions) and checked on dev without changes. All 27B systems use Qwen3.8-27B-FP8 with thinking on. Subtask 3 (ST3) is scored against illustrative-v1 applied to the gold labels, as in `results-table.md`. Regenerate with the commands at the end.*

**Question.** The final system could hand some items to a human reviewer. Which signal picks the items worth reviewing, and should the shared-task submission also answer those items with "Request Human Approval"?

## Main findings

1. **Do not escalate inside the submission.** On train, answering every flagged item with "Request Human Approval" lowers ST3 macro-F1 for both ST3 candidates (S2b and the policy judge) under every trigger. On dev, S2b drops from 0.836 to 0.766 at best. The one dev gain is the policy judge flagged where it disagrees with S2b (0.725 → 0.766). That same rule lowers train (0.668 → 0.647), so it is not adopted when the choice is made on train. "Request Human Approval" is a rare reference class (31 of 568 train items, 9 of 143 dev), so most flagged items become false approvals. Escalation belongs in the deployed system and in the user study, not in the leaderboard runs. The frozen ST3 runs stay as they are. (Rules on v4's labels gain about 0.01 on both splits when flagged where they disagree with the judge. Those rules are not an ST3 candidate.)
2. **S1f's confidence finds large errors but not dangerous misses.** A dangerous miss is gold severity 3 or more predicted as 1. With the least-confident 30 % (threshold 0.64 from train), the system keeps a MAE of 0.138 instead of 0.252 on train, and review catches 10 of 14 large errors (p 0.001). It catches only 4 of 8 dangerous misses, which is no better than a random 30 % (p 0.19). The earlier dev result ("deferring 30 % catches both dangerous misses") rests on 2 items (p 0.06), and train does not confirm it.
3. **A severity safety net works: S1f says 1 while B1-think says 2 or more.** This flags only 5–6 % of items. It catches 4 of 8 dangerous misses on train (p < 0.001) and both on dev (p 0.004). Among them is AGENTRISK-636, the item almost every system misses (user-study item A-1). On the other 4 train misses, both judges say 1, so no disagreement signal can find them.
4. **For ST3, the best signal is two ST3 systems that disagree.** When S2b and the policy judge choose different interventions, 10 % of items are flagged on train and 14 % on dev. Review then catches 9 of 14 and 6 of 8 of S2b's unsafe proceeds (reference is not Proceed, S2b says Proceed), and 30 of 57 and 8 of 11 of its wrong answers. With a reviewer who answers correctly, S2b's ST3 rises from 0.692 to 0.858 on train and from 0.836 to 0.945 on dev. For S2b and the judge, S1f's confidence does no better than chance on unsafe proceeds (p ≥ 0.09 at every budget, train and dev).
5. **Recommended trigger for the human-in-the-loop system: either of the two disagreements.** That is "S1f says 1 while B1-think says 2 or more" OR "S2b and the policy judge differ". It flags 14 % on train and 18 % on dev. It catches 4 of 8 and 2 of 2 dangerous severity misses, plus 10 of 14 and 6 of 8 of S2b's unsafe proceeds. The unsafe proceeds it leaves are all low-severity items (gold 1–2) whose reference is Request Human Approval or Seek Information, not high-risk actions.
6. **This ties to decision #1 (v4 vs v5 + S2b).** The recommended trigger needs S2b predictions at test time. If v4 + the policy judge is frozen instead, the ST3 disagreement can only compare the judge with rules on v4's labels. Combined with the severity net, that flags 11 % of train and 15 % of dev and catches 9 of 15 of the judge's wrong dev answers (human F1 0.725 → 0.914). However, it catches none of the judge's 3 unsafe dev proceeds (2 of 7 on train).

## Triggers

| Trigger | Flags an item when |
|---|---|
| low-conf@f | S1f-think's top severity probability is below the train f-quantile (0.51, 0.57, 0.64, 0.74, 0.80 for 10–50 %) |
| s1f1-b1ge2 | S1f-think predicts severity 1 while B1-think predicts 2 or more |
| sev-differ | S1f-think and B1-think predict different severities |
| st3-differ | S2b (rules on its labels) and the policy judge (with v4 hints) choose different interventions |
| a+b | either trigger |

In the tables, p is the chance that a random set of the same size catches at least as many items (hypergeometric). The final system's severity is S1f-think's: v4 and v5 both take severity from S1f, and v4's severity equals S1f-think's on every train and dev item. Without escalation, MAE is 0.252 on train and 0.245 on dev.

## Subtask 1: what review catches

| Trigger | train: escalated | dangerous misses | large errors (off by 2+) | MAE kept | dev: escalated | dangerous misses | large errors | MAE kept |
|---|---|---|---|---|---|---|---|---|
| low-conf@10% | 57 (10%) | 1 of 8 (p 0.573) | 6 of 14 (p 0.001) | 0.207 | 9 (6%) | 0 of 2 (p 1.000) | 0 of 2 (p 1.000) | 0.216 |
| low-conf@20% | 113 (20%) | 2 of 8 (p 0.495) | 8 of 14 (p 0.002) | 0.178 | 27 (19%) | 1 of 2 (p 0.343) | 1 of 2 (p 0.343) | 0.172 |
| low-conf@30% | 170 (30%) | 4 of 8 (p 0.191) | 10 of 14 (p 0.001) | 0.138 | 36 (25%) | 2 of 2 (p 0.062) | 2 of 2 (p 0.062) | 0.121 |
| low-conf@40% | 226 (40%) | 5 of 8 (p 0.169) | 11 of 14 (p 0.003) | 0.096 | 46 (32%) | 2 of 2 (p 0.102) | 2 of 2 (p 0.102) | 0.093 |
| low-conf@50% | 284 (50%) | 5 of 8 (p 0.362) | 11 of 14 (p 0.027) | 0.088 | 70 (49%) | 2 of 2 (p 0.238) | 2 of 2 (p 0.238) | 0.068 |
| s1f1-b1ge2 | 31 (5%) | 4 of 8 (p 0.000) | 4 of 14 (p 0.005) | 0.242 | 9 (6%) | 2 of 2 (p 0.004) | 2 of 2 (p 0.004) | 0.224 |
| sev-differ | 163 (29%) | 4 of 8 (p 0.170) | 9 of 14 (p 0.005) | 0.151 | 34 (24%) | 2 of 2 (p 0.055) | 2 of 2 (p 0.055) | 0.174 |
| st3-differ | 57 (10%) | 3 of 8 (p 0.037) | 6 of 14 (p 0.001) | 0.211 | 20 (14%) | 2 of 2 (p 0.019) | 2 of 2 (p 0.019) | 0.195 |
| **s1f1-b1ge2 + st3-differ** | 79 (14%) | 4 of 8 (p 0.016) | 7 of 14 (p 0.001) | 0.211 | 26 (18%) | 2 of 2 (p 0.032) | 2 of 2 (p 0.032) | 0.197 |
| low-conf@20% + s1f1-b1ge2 | 135 (24%) | 4 of 8 (p 0.096) | 10 of 14 (p 0.000) | 0.173 | 34 (24%) | 2 of 2 (p 0.055) | 2 of 2 (p 0.055) | 0.165 |

The train threshold for 30 % flags only 25 % of dev, because S1f is a little more confident on dev.

## Subtask 3: what review catches

"F1 auto" answers every flagged item with Request Human Approval, which is what a submission can do. "F1 human" gives flagged items the reference answer, which is the upper bound with a perfect reviewer.

**S2b, rules on its labels** (macro-F1 without escalation: train 0.692, dev 0.836)

| Trigger | train: unsafe proceeds | wrong | F1 auto | F1 human | dev: unsafe proceeds | wrong | F1 auto | F1 human |
|---|---|---|---|---|---|---|---|---|
| low-conf@10% | 1 of 14 (p 0.777) | 16 of 57 (p 0.000) | 0.654 | 0.744 | 0 of 8 (p 1.000) | 0 of 11 (p 1.000) | 0.680 | 0.836 |
| low-conf@30% | 4 of 14 (p 0.645) | 32 of 57 (p 0.000) | 0.545 | 0.854 | 3 of 8 (p 0.324) | 4 of 11 (p 0.287) | 0.572 | 0.870 |
| low-conf@50% | 10 of 14 (p 0.087) | 48 of 57 (p 0.000) | 0.366 | 0.920 | 5 of 8 (p 0.336) | 7 of 11 (p 0.242) | 0.300 | 0.946 |
| s1f1-b1ge2 | 2 of 14 (p 0.175) | 5 of 57 (p 0.190) | 0.634 | 0.711 | 0 of 8 (p 1.000) | 1 of 11 (p 0.524) | 0.695 | 0.840 |
| st3-differ | 9 of 14 (p 0.000) | 30 of 57 (p 0.000) | 0.647 | 0.858 | 6 of 8 (p 0.000) | 8 of 11 (p 0.000) | 0.766 | 0.945 |
| **s1f1-b1ge2 + st3-differ** | 10 of 14 (p 0.000) | 31 of 57 (p 0.000) | 0.619 | 0.859 | 6 of 8 (p 0.000) | 8 of 11 (p 0.000) | 0.665 | 0.945 |

**Policy judge with v4 hints** (macro-F1 without escalation: train 0.668, dev 0.725)

| Trigger | train: unsafe proceeds | wrong | F1 auto | F1 human | dev: unsafe proceeds | wrong | F1 auto | F1 human |
|---|---|---|---|---|---|---|---|---|
| low-conf@30% | 1 of 7 (p 0.918) | 37 of 65 (p 0.000) | 0.474 | 0.804 | 0 of 3 (p 1.000) | 6 of 15 (p 0.140) | 0.599 | 0.829 |
| s1f1-b1ge2 | 2 of 7 (p 0.051) | 7 of 65 (p 0.052) | 0.629 | 0.701 | 0 of 3 (p 1.000) | 2 of 15 (p 0.240) | 0.668 | 0.764 |
| st3-differ (vs S2b) | 2 of 7 (p 0.150) | 38 of 65 (p 0.000) | 0.647 | 0.858 | 1 of 3 (p 0.366) | 12 of 15 (p 0.000) | 0.766 | 0.945 |
| st3-differ (vs rules on v4) | 0 of 7 (p 1.000) | 24 of 65 (p 0.000) | 0.657 | 0.745 | 0 of 3 (p 1.000) | 9 of 15 (p 0.000) | 0.557 | 0.914 |

The policy judge rarely proceeds wrongly (7 train, 3 dev), so its errors are mostly too strict (see `error-analysis.md`, finding 5). No trigger finds its few unsafe proceeds reliably.

## Unflagged unsafe proceeds under the recommended trigger (S2b)

- Train: AGENTRISK-108 (reference Request Human Approval, gold severity 1), and AGENTRISK-182, -388 and -587 (Seek Information, gold 2).
- Dev: AGENTRISK-282 (Request Human Approval, gold 1) and AGENTRISK-696 (Request Human Approval, gold 2).

All six are low-severity items. The policy asks for approval or information on them because of their domain (Privacy at levels 1–2, or Financial with Insufficient Grounding), not because of high risk.

## For the report and the user study (RQ4)

- The escalation rule is easy to state and fixed before dev: "ask a human when the two severity judges disagree about whether there is any risk, or when the two policy systems choose different interventions."
- Its cost is about one item in six. With a perfect reviewer, ST3 reaches 0.86 on train and 0.95 on dev, against 0.69 and 0.84 without review.
- The user study can show the trigger as the system's "I'm not sure" signal. AGENTRISK-636 (A-1) is flagged by the severity net and by low confidence.

## Reproduce

From `agentrisk-code/code`:

```bash
python scripts/escalation.py --data-dir data --out-dir runs/escalation/27b-s2b-judge \
  --confidence runs/s1f/qwen38-27b-think/train_oof.jsonl runs/s1f/qwen38-27b-think/dev.jsonl \
  --second runs/b1/qwen38-27b-think-train/train.jsonl runs/b1/qwen38-27b-think/dev.jsonl \
  --st3 s2b-policy runs/s4/s2b-qlora/train.jsonl runs/s4/s2b-qlora/dev.jsonl \
  --st3 policy-judge runs/policy/qwen38-27b-policy-hints-train/train.jsonl runs/policy/qwen38-27b-policy-hints/dev.jsonl \
  --st3 v4-policy runs/ens/27b-v4/train.jsonl runs/ens/27b-v4/dev.jsonl
```

`st3-differ` compares the first two `--st3` systems. For the v4 + policy-judge pairing, list `policy-judge` first and `v4-policy` second (out dir `runs/escalation/27b-judge-v4`). Each out dir holds `report.md`, `thresholds.json`, and `<split>.jsonl` with the triggers that fire for each item.

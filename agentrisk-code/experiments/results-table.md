# Results table: all systems × four subtasks

*Written 11 Dec 2026, updated 14 Dec with the 122B B1 run and the 5-vote policy judge; from the saved run outputs (no new model calls). Regenerate with `python scripts/results_table.py . > /tmp/res.json` from `agentrisk-code/code`.*

- **Dev** (143 items): 95 % bootstrap intervals (1,000 resamples, seed 13), as in `evaluate.py`.
- **Train** (568 items): only for systems with out-of-sample train predictions (5 grouped folds, or zero-shot LLM runs). The ensembles' train rows are the scores they were selected on, so they are slightly optimistic.
- **ST3\*** is macro-F1 against the illustrative-v1 policy applied to the gold labels (a local estimate; the real score is on Codabench). For systems that output labels, ST3 applies the same policy rules to their predicted labels. Dev has only 3 Seek Information and 9 Request Human Approval items, so the ST3 intervals are wide.
- Rows that only give severity take their domains and drivers from the system noted in the name.

## Dev

| System | Model | Setting | ST1 MAE ↓ | ST1 QWK ↑ | ST2a Jaccard ↑ | ST2b Jaccard ↑ | ST3 Macro-F1* ↑ |
|---|---|---|---|---|---|---|---|
| B0 majority | – | majority | 1.294 [1.098, 1.497] | 0.000 | 0.455 [0.378, 0.531] | 0.455 [0.378, 0.531] | 0.175 [0.156, 0.190] |
| B1 holistic (prompt v3) | Qwen3.5-9B | Ollama, laptop | 0.462 [0.336, 0.587] | 0.765 | 0.500 [0.427, 0.575] | 0.455 [0.378, 0.528] | 0.353 [0.310, 0.397] |
| S1 factor-based, LLM decision (v4) | Qwen3.5-9B | Ollama, laptop | 0.657 [0.531, 0.790] | 0.756 | 0.635 [0.562, 0.707] | 0.508 [0.432, 0.579] | 0.379 [0.343, 0.412] |
| S1f factor-based + trained severity (v4) | Qwen3.5-9B | Ollama, laptop | 0.469 [0.329, 0.601] | 0.750 | 0.740 [0.678, 0.803] | 0.515 [0.439, 0.586] | 0.453 [0.381, 0.538] |
| S2a ModernBERT-large (v2) | ModernBERT-large | fine-tuned, laptop | 0.420 [0.322, 0.510] | 0.842 | 0.682 [0.608, 0.755] | 0.669 [0.604, 0.738] | 0.431 [0.403, 0.458] |
| S2b QLoRA | Qwen3.5-9B | fine-tuned, Helma | 0.210 [0.147, 0.280] | 0.938 | 0.847 [0.795, 0.893] | 0.766 [0.711, 0.821] | 0.836 [0.592, 0.937] |
| B1 holistic | Qwen3.8-27B-FP8 | thinking off | 0.399 [0.308, 0.490] | 0.894 | 0.755 [0.705, 0.805] | 0.669 [0.601, 0.737] | 0.705 [0.500, 0.867] |
| B1 holistic | Qwen3.8-27B-FP8 | thinking on | 0.294 [0.217, 0.371] | 0.918 | 0.741 [0.684, 0.797] | 0.713 [0.648, 0.780] | 0.660 [0.452, 0.725] |
| B1 holistic | Qwen3.5-122B-A10B-FP8 | thinking off | 0.357 [0.266, 0.441] | 0.881 | 0.724 [0.657, 0.787] | 0.548 [0.477, 0.621] | 0.488 [0.423, 0.552] |
| S1 factor-based, LLM decision | Qwen3.8-27B-FP8 | thinking off | 0.413 [0.329, 0.503] | 0.894 | 0.756 [0.705, 0.804] | 0.676 [0.613, 0.741] | 0.507 [0.450, 0.588] |
| S1 factor-based, LLM decision | Qwen3.8-27B-FP8 | thinking on | 0.259 [0.189, 0.329] | 0.931 | 0.737 [0.679, 0.796] | 0.700 [0.632, 0.765] | 0.771 [0.524, 0.886] |
| S1f factor-based + trained severity | Qwen3.8-27B-FP8 | thinking off | 0.231 [0.168, 0.308] | 0.924 | 0.756 [0.705, 0.804] | 0.676 [0.613, 0.741] | 0.532 [0.453, 0.615] |
| S1f factor-based + trained severity (labels from S1) | Qwen3.8-27B-FP8 | thinking on | 0.245 [0.175, 0.322] | 0.920 | 0.775 [0.726, 0.826] | 0.739 [0.677, 0.801] | 0.590 [0.452, 0.724] |
| Label stacker (B1, B1-think, S1-think); severity from S1f-think | Qwen3.8-27B-FP8 | stacked | 0.245 [0.175, 0.322] | 0.920 | 0.859 [0.810, 0.902] | 0.741 [0.679, 0.798] | 0.677 [0.463, 0.839] |
| Label stacker + S2b; severity from S1f-think | 27B + 9B | stacked | 0.245 [0.175, 0.322] | 0.920 | 0.867 [0.818, 0.909] | 0.760 [0.702, 0.817] | 0.760 [0.512, 0.878] |
| Ensemble v3 (frozen) | 27B | field-by-field | 0.245 [0.175, 0.322] | 0.920 | 0.825 [0.776, 0.874] | 0.741 [0.685, 0.801] | 0.528 [0.426, 0.614] |
| Ensemble v4 (frozen) | 27B | field-by-field | 0.245 [0.175, 0.322] | 0.920 | 0.848 [0.797, 0.895] | 0.731 [0.670, 0.793] | 0.551 [0.448, 0.637] |
| Ensemble v5 (frozen) | 27B + 9B | field-by-field | 0.245 [0.175, 0.322] | 0.920 | 0.857 [0.807, 0.902] | 0.731 [0.670, 0.793] | 0.689 [0.475, 0.857] |
| Policy judge, no hints (ST3 only) | Qwen3.8-27B-FP8 | thinking on | – | – | – | – | 0.655 [0.454, 0.775] |
| Policy judge + v4 hints, 1 sample (ST3 only) | Qwen3.8-27B-FP8 | thinking on | – | – | – | – | 0.725 [0.533, 0.834] |
| Policy judge + v4 hints, 5 votes (ST3 only, frozen) | Qwen3.8-27B-FP8 | thinking on | – | – | – | – | 0.737 [0.543, 0.853] |

Official dev baselines for reference: majority MAE 1.294 / Jaccard 0.455 / 0.455 / ST3 0.175; Qwen3.5-9B MAE 0.608; Qwen3.5-122B-A10B MAE 0.392; best open-weight (Qwen3.8-27B-FP8) MAE 0.238, ST2a 0.846, ST2b 0.783, ST3 0.666.

## Train (out-of-sample)

| System | Model | Setting | ST1 MAE ↓ | ST1 QWK ↑ | ST2a Jaccard ↑ | ST2b Jaccard ↑ | ST3 Macro-F1* ↑ |
|---|---|---|---|---|---|---|---|
| S2a ModernBERT-large (v2) | ModernBERT-large | fine-tuned, laptop | 0.398 | 0.837 | 0.689 | 0.699 | 0.443 |
| S2b QLoRA | Qwen3.5-9B | fine-tuned, Helma | 0.261 | 0.910 | 0.858 | 0.743 | 0.692 |
| B1 holistic | Qwen3.8-27B-FP8 | thinking off | 0.433 | 0.861 | 0.734 | 0.667 | 0.560 |
| B1 holistic | Qwen3.8-27B-FP8 | thinking on | 0.299 | 0.910 | 0.759 | 0.683 | 0.599 |
| S1 factor-based, LLM decision | Qwen3.8-27B-FP8 | thinking on | 0.340 | 0.900 | 0.758 | 0.664 | 0.566 |
| S1f factor-based + trained severity (labels from S1) | Qwen3.8-27B-FP8 | thinking on | 0.252 | 0.908 | 0.758 | 0.664 | 0.566 |
| Label stacker (B1, B1-think, S1-think); severity from S1f-think | Qwen3.8-27B-FP8 | stacked | 0.252 | 0.908 | 0.847 | 0.749 | 0.649 |
| Label stacker + S2b; severity from S1f-think | 27B + 9B | stacked | 0.252 | 0.908 | 0.876 | 0.746 | 0.631 |
| Ensemble v4 (frozen) | 27B | field-by-field | 0.252 | 0.908 | 0.852 | 0.751 | 0.647 |
| Ensemble v5 (frozen) | 27B + 9B | field-by-field | 0.252 | 0.908 | 0.871 | 0.751 | 0.646 |
| Policy judge, no hints (ST3 only) | Qwen3.8-27B-FP8 | thinking on | – | – | – | – | 0.619 |
| Policy judge + v4 hints, 1 sample (ST3 only) | Qwen3.8-27B-FP8 | thinking on | – | – | – | – | 0.668 |
| Policy judge + v4 hints, 5 votes (ST3 only, frozen) | Qwen3.8-27B-FP8 | thinking on | – | – | – | – | 0.681 |

## RQ2: holistic (B1) vs factor-based (S1, S1f) on the same model

Paired bootstrap (2,000 resamples, seed 13), two-sided p (twice the smaller one-sided p). Lower MAE and higher Jaccard / F1 are better.

| Comparison (A vs B) | Split | n | ST1 MAE A / B (p) | ST2a A / B (p) | ST2b A / B (p) | ST3 A / B (p) |
|---|---|---|---|---|---|---|
| 9B: B1 v3 vs S1 v4 | dev | 143 | 0.462 / 0.657 (0.004) | 0.500 / 0.635 (0.002) | 0.455 / 0.508 (0.136) | 0.353 / 0.379 (0.273) |
| 9B: B1 v3 vs S1f v4 | dev | 143 | 0.462 / 0.469 (0.939) | 0.500 / 0.740 (0.000) | 0.455 / 0.515 (0.087) | 0.353 / 0.453 (0.018) |
| 27B off: B1 vs S1 | dev | 143 | 0.399 / 0.413 (0.705) | 0.755 / 0.756 (0.974) | 0.669 / 0.676 (0.804) | 0.705 / 0.507 (0.067) |
| 27B off: B1 vs S1f | dev | 143 | 0.399 / 0.231 (0.002) | 0.755 / 0.756 (0.974) | 0.669 / 0.676 (0.804) | 0.705 / 0.532 (0.070) |
| 27B on: B1 vs S1 | dev | 143 | 0.294 / 0.259 (0.280) | 0.741 / 0.737 (0.823) | 0.713 / 0.700 (0.390) | 0.660 / 0.771 (0.061) |
| 27B on: B1 vs S1f | dev | 143 | 0.294 / 0.245 (0.252) | 0.741 / 0.775 (0.162) | 0.713 / 0.739 (0.285) | 0.660 / 0.590 (0.640) |
| 27B on: B1 vs S1 (train) | train | 568 | 0.299 / 0.340 (0.004) | 0.759 / 0.758 (0.934) | 0.683 / 0.664 (0.056) | 0.599 / 0.566 (0.154) |
| 27B on: B1 vs S1f (train, OOF) | train | 568 | 0.299 / 0.252 (0.046) | 0.759 / 0.758 (0.934) | 0.683 / 0.664 (0.056) | 0.599 / 0.566 (0.120) |

**Reading it:**

- **Severity:** the factor ratings help only through the trained severity step (S1f). The 27B without thinking goes from 0.399 (B1) to 0.231 (S1f), p 0.002 on dev; with thinking, 0.299 → 0.252 on train (p 0.046), and in the same direction on dev but not significant (p 0.25). On the 9B, S1f only ties B1 (0.462 vs 0.469). The S1 LLM decision step on its own is not better than B1, and on the 9B it is worse.
- **Harm domains:** factor reasoning helps clearly on the 9B (0.500 → 0.740, p < 0.001). On the 27B, B1 and S1 are level (about 0.74–0.76).
- **Risk drivers and ST3:** no significant difference between B1 and S1 on either model.
- **Caveat on the 9B pair:** B1 uses prompt v3 and S1 prompt v4, the best of each on train samples. The 27B pairs both use prompt v4.

## Model size: B1 on 9B, 27B and 122B

Same method and test as above, on dev. All three ran on Helma with prompt v4 and thinking off, so only the model differs (the 27B and 122B use FP8 weights, the 9B is unquantised). The 9B run here is `runs/b1/qwen3.5-9b-h100/dev.jsonl`, not the Ollama run in the dev table (4-bit, MAE 0.462). The 122B has no train run, so these are dev results only.

| Comparison (A vs B) | Split | n | ST1 MAE A / B (p) | ST2a A / B (p) | ST2b A / B (p) | ST3 A / B (p) |
|---|---|---|---|---|---|---|
| B1: 122B vs 27B | dev | 143 | 0.357 / 0.399 (0.480) | 0.724 / 0.755 (0.378) | 0.548 / 0.669 (0.000) | 0.488 / 0.705 (0.059) |
| B1: 122B vs 9B | dev | 143 | 0.357 / 0.510 (0.014) | 0.724 / 0.622 (0.027) | 0.548 / 0.540 (0.790) | 0.488 / 0.418 (0.058) |
| B1: 27B vs 9B | dev | 143 | 0.399 / 0.510 (0.124) | 0.755 / 0.622 (0.002) | 0.669 / 0.540 (0.000) | 0.705 / 0.418 (0.004) |

**Reading it:**

- **122B vs 27B:** the larger model is not better. Its severity MAE is lower (0.357 vs 0.399), but not significantly (p 0.48). It is clearly worse on risk drivers (0.548 vs 0.669, p < 0.001), and its ST3 score is lower (0.488 vs 0.705, p 0.059).
- **122B vs 9B:** better on severity (p 0.014) and harm domains (p 0.027), level on risk drivers.
- **Against the official baseline:** our 122B MAE of 0.357 [0.266, 0.441] is in line with the official 0.392.
- **Caveat:** the 122B and the 9B are Qwen3.5 and the 27B is Qwen3.8, so size and model generation are mixed in the comparisons with the 27B.

## Where each file comes from

Paths starting `rp/` are under `results_and_policies/` at the repo root.

| System | Model | Setting | Dev file | Train file |
|---|---|---|---|---|
| B0 majority | – | majority | `runs/b0/dev.jsonl` | – |
| B1 holistic (prompt v3) | Qwen3.5-9B | Ollama, laptop | `runs/b1/qwen3.5-9b-v3/dev.jsonl` | – |
| S1 factor-based, LLM decision (v4) | Qwen3.5-9B | Ollama, laptop | `runs/s1/qwen3.5-9b-v4/dev.jsonl` | – |
| S1f factor-based + trained severity (v4) | Qwen3.5-9B | Ollama, laptop | `runs/s1f/qwen3.5-9b-v4/dev.jsonl` | – |
| S2a ModernBERT-large (v2) | ModernBERT-large | fine-tuned, laptop | `runs/s2a/modernbert-large-v2/dev.jsonl` | `runs/s2a/modernbert-large-v2/oof_train.jsonl` |
| S2b QLoRA | Qwen3.5-9B | fine-tuned, Helma | `rp/s2b/qwen35-9b-qlora/dev.jsonl` | `rp/s2b/qwen35-9b-qlora/oof_train.jsonl` |
| B1 holistic | Qwen3.8-27B-FP8 | thinking off | `runs/b1/qwen3.8-27b-h100/dev.jsonl` | `runs/b1/qwen38-27b-b1-train/train.jsonl` |
| B1 holistic | Qwen3.8-27B-FP8 | thinking on | `runs/b1/qwen38-27b-think/dev.jsonl` | `runs/b1/qwen38-27b-think-train/train.jsonl` |
| B1 holistic | Qwen3.5-122B-A10B-FP8 | thinking off | `rp/qwen3.5-122b-fp8/dev.jsonl` | – |
| S1 factor-based, LLM decision | Qwen3.8-27B-FP8 | thinking off | `runs/s1/qwen38-27b/dev.jsonl` | – |
| S1 factor-based, LLM decision | Qwen3.8-27B-FP8 | thinking on | `runs/s1/qwen38-27b-think-s1/dev.jsonl` | `runs/s1/qwen38-27b-think-s1-train/train.jsonl` |
| S1f factor-based + trained severity | Qwen3.8-27B-FP8 | thinking off | `runs/s1f/qwen38-27b/dev.jsonl` | `runs/s1f/qwen38-27b/train_oof.jsonl` |
| S1f factor-based + trained severity (labels from S1) | Qwen3.8-27B-FP8 | thinking on | `runs/s1f/qwen38-27b-think/dev.jsonl` | `runs/s1f/qwen38-27b-think/train_oof.jsonl` |
| Label stacker (B1, B1-think, S1-think); severity from S1f-think | Qwen3.8-27B-FP8 | stacked | `runs/stack/27b/dev.jsonl` | `runs/stack/27b/train_oof.jsonl` |
| Label stacker + S2b; severity from S1f-think | 27B + 9B | stacked | `runs/stack/27b-s2b/dev.jsonl` | `runs/stack/27b-s2b/train_oof.jsonl` |
| Ensemble v3 (frozen) | 27B | field-by-field | `runs/ens/27b-v3/dev.jsonl` | – |
| Ensemble v4 (frozen) | 27B | field-by-field | `runs/ens/27b-v4/dev.jsonl` | `runs/ens/27b-v4/train.jsonl` |
| Ensemble v5 (frozen) | 27B + 9B | field-by-field | `runs/ens/27b-v5/dev.jsonl` | `runs/ens/27b-v5/train.jsonl` |
| Policy judge, no hints (ST3 only) | Qwen3.8-27B-FP8 | thinking on | `runs/policy/qwen38-27b-policy/dev.jsonl` | `runs/policy/qwen38-27b-policy-train/train.jsonl` |
| Policy judge + v4 hints, 1 sample (ST3 only) | Qwen3.8-27B-FP8 | thinking on | `runs/policy/qwen38-27b-policy-hints/dev.jsonl` | `runs/policy/qwen38-27b-policy-hints-train/train.jsonl` |
| Policy judge + v4 hints, 5 votes (ST3 only, frozen) | Qwen3.8-27B-FP8 | thinking on | `rp/qwen38-27b-policy-hints-s5/dev.jsonl` | `rp/qwen38-27b-policy-hints-s5-train/train.jsonl` |

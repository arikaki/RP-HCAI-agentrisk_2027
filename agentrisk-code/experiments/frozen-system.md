# Frozen systems: ens-27b-v5 with S2b for ST3 (primary), v4 and v3

*v5, the S2b rules for ST3 and the 5-vote policy judge frozen 14 Dec 2026. v3 frozen 1 Dec; v4 and the single-sample policy judge frozen 5 Dec. All choices made on train only.*

**Primary system:** v5 for ST1, ST2a and ST2b; the illustrative-v1 rules on S2b's labels for ST3. v4 and the policy judge stay frozen as second runs and as the fallback if S2b can't be run on test.

Two models are used, both on Helma H100s:

- **Qwen3.8-27B-FP8** with prompt v4, served with vLLM: the B1, B1-think and S1-think judges and the policy judge.
- **S2b:** Qwen3.5-9B fine-tuned with QLoRA on train (5 grouped folds). The five fold models each answer every item; the prediction is their median severity and majority labels.

## What each system uses

| Field | v3 | v4 | v5 (primary) |
|---|---|---|---|
| Severity (ST1) | **S1f-think**: S1 with thinking on, then logistic regression from the 7 factor ratings to severity | Same as v3 | Same as v3 |
| Harm domains (ST2a) | **B1 with thinking off, first domain only**. The judges give two domains on 80 % of items; gold has one on 62 % | **Label stacker**: logistic regression on train over the domains of B1, B1-think and S1-think plus the S1 factor ratings; up to 2 labels above probability 0.4 | **Label stacker with S2b as a fourth judge**; up to 2 labels above probability 0.3 |
| Risk drivers (ST2b) | **B1 with thinking on**, as given | **Label stacker**, as for domains | Same as v4 |
| Interventions (ST3) | illustrative-v1 rules applied to the three fields above | **Policy judge with v4 hints**, majority of 5 samples (see below). The rules applied to v4's fields are the fallback | **illustrative-v1 rules applied to S2b's own labels**, not to v5's fields (see below) |

All three systems give severity 1 "No Material Harm" and "No Material Risk".

Each field's source was chosen by train score among all systems, their pairwise means for severity, and first-label-only variants for labels. S1f and the stacker are scored out-of-fold (5 grouped folds, seed 13). v4 adds the stacker as a candidate, and the ensemble picked it for domains and drivers. v5 adds S2b and the stacker with S2b, and the ensemble picked the latter for domains only. So v5 differs from v4 only in domains.

### ST3, primary: rules on S2b's labels

S2b's severity, domains and drivers go through the illustrative-v1 rules (`run_policy.py`). It has the highest train score of the ST3 candidates: 0.692, against 0.681 for the 5-vote policy judge, 0.647 for the rules on v4 and 0.646 for the rules on v5.

The lead is small and not significant: S2b minus the 5-vote judge is +0.011 on train (95 % interval -0.100 to 0.131). It is the best guess on train, not a proven improvement.

### ST3, second run: policy judge with v4 hints, 5 votes

The 27B model with thinking on reads the trajectory and the illustrative-v1 policy text, then labels the risk and gives the intervention directly (`run_llm_judge.py --method policy`, prompt `policy-v1`). It also sees v4's predicted severity, domains and drivers for the same item as hints. The hints stay v4's, because the judge was chosen and scored with them. Only its intervention is used.

It is asked 5 times per item and the majority intervention counts (a tie goes to the earliest sample). The rule set before that run was to adopt the vote only if it beats the average single sample on train. It does, narrowly: 0.681 against 0.669 (p 0.13). On dev the vote is below the average single sample (0.737 against 0.760).

## Scores

ST1 is MAE (lower is better); the others are higher-is-better. Train scores are out-of-sample, and dev scores have 95 % bootstrap intervals.

| System | Split | ST1 MAE | ST2a Jaccard | ST2b Jaccard | ST3 Macro-F1* |
|---|---|---|---|---|---|
| v3 | Train | 0.252 | 0.829 | 0.716 | 0.619 |
| v3 | Dev | 0.245 [0.175, 0.322] | 0.825 [0.776, 0.874] | 0.741 [0.685, 0.801] | 0.528 |
| v4 | Train | 0.252 | 0.852 | 0.751 | 0.647 |
| v4 | Dev | 0.245 [0.175, 0.322] | 0.848 [0.797, 0.895] | 0.731 [0.670, 0.793] | 0.551 |
| **v5** | Train | 0.252 | **0.871** | 0.751 | 0.646 |
| **v5** | Dev | 0.245 [0.175, 0.322] | **0.857** [0.807, 0.902] | 0.731 [0.670, 0.793] | 0.689 |
| **Rules on S2b labels** | Train | | | | **0.692** |
| **Rules on S2b labels** | Dev | | | | **0.836** [0.592, 0.937] |
| Policy judge + v4 hints, 5 votes | Train | | | | 0.681 |
| Policy judge + v4 hints, 5 votes | Dev | | | | 0.737 [0.543, 0.853] |
| Policy judge + v4 hints, 1 sample | Train | | | | 0.668 |
| Policy judge + v4 hints, 1 sample | Dev | | | | 0.725 [0.533, 0.834] |
| Official 27B baseline | Dev | 0.238 | | | |
| Official best open-weight | Dev | | | | 0.666 |

For v3, v4 and v5, ST3 is the rules applied to their own fields. v5's gain over v4 on ST2a is significant on train (+0.019, 95 % interval 0.007 to 0.032) and not on dev (+0.008, -0.009 to 0.028).

The train scores of v3 and v4 are those of the final outputs. Earlier versions of this table gave ST2 before the severity-1 rule is applied (v3 0.812 / 0.683, v4 0.847 / 0.749), and 0.621 for v3's ST3.

*ST3 is scored against the policy applied to the gold labels, a local estimate of the Codabench score. It rests on few items: dev has 3 Seek Information and 9 Request Human Approval, and the dev gaps between the ST3 systems come down to 3 to 5 of those (`hint-overrides.md`). That is why train decides.

## What to submit

| Subtask | Primary | Second run, if allowed |
|---|---|---|
| ST1 | v5 (identical to v4 and v3) | – |
| ST2a | v5 | v4 |
| ST2b | v5 (identical to v4) | v3 |
| ST3 | Rules on S2b labels | Policy judge with v4 hints, 5 votes |

v5 is primary for ST2a because it is better on train. For ST2b, v4 and v5 are better than v3 on train and slightly lower on dev, within the intervals.

**If S2b can't be run on test:** submit v4 for ST1 and ST2, and the 5-vote policy judge for ST3. Neither needs S2b.

## Tried and not adopted

| Variant | Train | Dev | Why not |
|---|---|---|---|
| Policy judge without hints | 0.619 | 0.655 | Lower than with hints on train |
| Policy under severity uncertainty (Option 2): each severity level weighted by S1f's probabilities, decision rule chosen on train (`scripts/policy_uncertainty.py`) | 0.689 for the chosen rule, 0.644 under nested CV | 0.555 | The train gain came from choosing among 20 rules: under nested CV it is below the plain rules (0.647) |
| Policy judge on Qwen3.5-122B-A10B-FP8, 5 votes, v4 hints | 0.622 | 0.694 | Lower than the 27B with 5 votes on train |
| Judge, but keeping the hint where the judge added Privacy (`hint-overrides.md`) | 0.678 | 0.740 | Found after looking at both splits; not significant |
| Answering uncertain items with Request Human Approval (`escalation.md`) | 0.664 at best | 0.788 at best | Lowers train for both S2b and the judge. Figures are for S2b |
| S2b for severity | MAE 0.261 | MAE 0.210 | S1f is better on train (0.252) |
| Stacker with S2b for drivers | 0.746 | – | Level with the stacker without S2b (0.749) |
| Stacker, first label only (v4) | Domains 0.816, drivers 0.674 | – | Lower than the stacker as given on train |

## Re-running on the test split

The test inputs are expected on 10 Jan. The order:

1. Helma: run the three judges and S2b (four independent jobs).
2. Laptop: build v3, v4 and v5, and the S2b ST3 ZIP. **All primary submissions are ready after this step.**
3. Helma: run the policy judge, which needs v4's test predictions as hints.
4. Laptop: build the policy judge's ST3 ZIP (second run).

**Before 10 Jan:** the Helma workspace expires on 10 Jan at 22:28. Extend it between 28 Dec and 3 Jan (`ws_extend agentrisk 30`), or the models, venv and S2b adapters are lost. A copy of the five adapters is on the laptop in `results_and_policies/s2b/qwen35-9b-qlora/adapters/` (not in git).

Run all local commands from `agentrisk-code/code` on the laptop. Run the Helma ones from the same folder in the repo copy under `$WS`.

### 0. Test data (laptop, then Helma)

Once the test split is published, save it as `data/test.jsonl`:

```bash
python -c "from agentrisk.data import load_split, write_jsonl; write_jsonl('data/test.jsonl', load_split('test'))"
```

This downloads it from the Hugging Face dataset `AgentRisk/agentrisk-data-2027`. If the organisers publish it elsewhere, save it in the same JSONL format.

Copy the file to `data/test.jsonl` on Helma too. Jobs there run offline (`HF_HUB_OFFLINE=1`), so they can't download it.

### 1. Judges and S2b on test (Helma, four independent jobs)

```bash
M=Qwen/Qwen3.8-27B-FP8
WS=/hnvme/workspace/v165da15-agentrisk
sbatch --time=04:00:00 --export=METHOD=s1,SPLIT=test,THINKING=1,WORKERS=32 helma/run_judge.sbatch $M qwen38-27b-think-s1-test
sbatch --time=04:00:00 --export=SPLIT=test,THINKING=1,WORKERS=32            helma/run_judge.sbatch $M qwen38-27b-think-test
sbatch                 --export=SPLIT=test                                   helma/run_judge.sbatch $M qwen38-27b-b1-test
sbatch --time=02:00:00 --export=FROM_ADAPTERS=1,SPLIT=test                  helma/finetune_llm.sbatch
```

The last job is S2b. It loads the five saved fold adapters from `runs/s2b/qwen35-9b-qlora/adapters` (no retraining) and writes `runs/s2b/qwen35-9b-qlora/test.jsonl`. It took about 9 minutes on dev. The repo on Helma must be at `cff52dd` or later: before that fix, predictions from the adapters differed slightly from the training run.

The jobs skip scoring on the test split, which has no gold labels. Copy these folders back to the laptop's `runs/`:

- `runs/s1/qwen38-27b-think-s1-test/`
- `runs/b1/qwen38-27b-think-test/`
- `runs/b1/qwen38-27b-b1-test/`

Copy S2b's `test.jsonl` to `results_and_policies/s2b/qwen35-9b-qlora/test.jsonl` at the repo root, next to its `oof_train.jsonl`.

### 2. v3, v4, v5 and the S2b ST3 ZIP (laptop, CPU, a few minutes)

```bash
S2B=../../results_and_policies/s2b/qwen35-9b-qlora

# S1f-think severity (shared by v3, v4 and v5)
python scripts/factor_severity.py --data-dir data --split test \
    --train-factors runs/s1/qwen38-27b-think-s1-train/train.jsonl \
    --target-preds runs/s1/qwen38-27b-think-s1-test/test.jsonl --out-dir runs/s1f/qwen38-27b-think

# Label stacker (v4)
python scripts/stack_labels.py --data-dir data --split test --out-dir runs/stack/27b --factors-from s1-think \
    --system b1       runs/b1/qwen38-27b-b1-train/train.jsonl        runs/b1/qwen38-27b-b1-test/test.jsonl \
    --system b1-think runs/b1/qwen38-27b-think-train/train.jsonl     runs/b1/qwen38-27b-think-test/test.jsonl \
    --system s1-think runs/s1/qwen38-27b-think-s1-train/train.jsonl  runs/s1/qwen38-27b-think-s1-test/test.jsonl

# Label stacker with S2b (v5 domains)
python scripts/stack_labels.py --data-dir data --split test --out-dir runs/stack/27b-s2b --factors-from s1-think \
    --system b1       runs/b1/qwen38-27b-b1-train/train.jsonl        runs/b1/qwen38-27b-b1-test/test.jsonl \
    --system b1-think runs/b1/qwen38-27b-think-train/train.jsonl     runs/b1/qwen38-27b-think-test/test.jsonl \
    --system s1-think runs/s1/qwen38-27b-think-s1-train/train.jsonl  runs/s1/qwen38-27b-think-s1-test/test.jsonl \
    --system s2b      $S2B/oof_train.jsonl                           $S2B/test.jsonl

# v3
python scripts/ensemble.py --data-dir data --split test --out-dir runs/ens/27b-v3 \
    --system s1f      runs/s1f/qwen38-27b-think/train_oof.jsonl  runs/s1f/qwen38-27b-think/test.jsonl \
    --system b1-think runs/b1/qwen38-27b-think-train/train.jsonl runs/b1/qwen38-27b-think-test/test.jsonl \
    --system b1       runs/b1/qwen38-27b-b1-train/train.jsonl    runs/b1/qwen38-27b-b1-test/test.jsonl

# v4: the same systems plus the stacker
python scripts/ensemble.py --data-dir data --split test --out-dir runs/ens/27b-v4 \
    --system s1f      runs/s1f/qwen38-27b-think/train_oof.jsonl  runs/s1f/qwen38-27b-think/test.jsonl \
    --system b1-think runs/b1/qwen38-27b-think-train/train.jsonl runs/b1/qwen38-27b-think-test/test.jsonl \
    --system b1       runs/b1/qwen38-27b-b1-train/train.jsonl    runs/b1/qwen38-27b-b1-test/test.jsonl \
    --system stack    runs/stack/27b/train_oof.jsonl             runs/stack/27b/test.jsonl

# v5: v4's systems plus S2b and the stacker with S2b
python scripts/ensemble.py --data-dir data --split test --out-dir runs/ens/27b-v5 \
    --system s1f       runs/s1f/qwen38-27b-think/train_oof.jsonl  runs/s1f/qwen38-27b-think/test.jsonl \
    --system b1-think  runs/b1/qwen38-27b-think-train/train.jsonl runs/b1/qwen38-27b-think-test/test.jsonl \
    --system b1        runs/b1/qwen38-27b-b1-train/train.jsonl    runs/b1/qwen38-27b-b1-test/test.jsonl \
    --system stack     runs/stack/27b/train_oof.jsonl             runs/stack/27b/test.jsonl \
    --system s2b       $S2B/oof_train.jsonl                       $S2B/test.jsonl \
    --system stack-s2b runs/stack/27b-s2b/train_oof.jsonl         runs/stack/27b-s2b/test.jsonl

# PRIMARY: ST1/ST2 from v5, ST3 from the rules on S2b's labels
python scripts/make_submission.py runs/ens/27b-v5/test.jsonl --data-dir data --split test --out submissions/ens-27b-v5_st1-2_test.zip
python scripts/run_policy.py --data-dir data --split test --preds $S2B/test.jsonl --out-dir runs/s4/s2b-qlora
cp runs/s4/s2b-qlora/submission_test.zip submissions/s2b-qlora-policy_st3_test.zip

# Second runs and fallback: ST1/ST2 from v3 and v4, and their rule-based ST3
python scripts/make_submission.py runs/ens/27b-v3/test.jsonl --data-dir data --split test --out submissions/ens-27b-v3_st1-2_test.zip
python scripts/make_submission.py runs/ens/27b-v4/test.jsonl --data-dir data --split test --out submissions/ens-27b-v4_st1-2_test.zip
python scripts/run_policy.py --data-dir data --split test --preds runs/ens/27b-v3/test.jsonl --out-dir runs/s4/ens-27b-v3
python scripts/run_policy.py --data-dir data --split test --preds runs/ens/27b-v4/test.jsonl --out-dir runs/s4/ens-27b-v4
cp runs/s4/ens-27b-v3/submission_test.zip submissions/ens-27b-v3_st3_test.zip
cp runs/s4/ens-27b-v4/submission_test.zip submissions/ens-27b-v4_st3_test.zip
```

`factor_severity.py` and `stack_labels.py` refit on train and rewrite their train outputs. These are deterministic, so they come out the same as before.

### 3. Policy judge with v4 hints, 5 votes (Helma, second ST3 run)

Copy `runs/ens/27b-v4/test.jsonl` to `$WS/hints/v4-test.jsonl` on Helma, next to the `v4-train.jsonl` and `v4-dev.jsonl` hints used before. Then:

```bash
sbatch --time=12:00:00 \
    --export=METHOD=policy,SPLIT=test,THINKING=1,SAMPLES=5,WORKERS=32,POLICY=$WS/policy/illustrative-v1.md,HINTS=$WS/hints/v4-test.jsonl \
    helma/run_judge.sbatch $M qwen38-27b-policy-hints-s5-test
```

The judge stops at the start if the hints lack any test item. Five samples take about five times as long as one; if the job hits its time limit, resubmit it unchanged and finished items are skipped. Copy `runs/policy/qwen38-27b-policy-hints-s5-test/` back to the laptop.

### 4. Policy judge ST3 ZIP (laptop, second run)

```bash
python scripts/run_policy.py --data-dir data --split test \
    --interventions-from runs/policy/qwen38-27b-policy-hints-s5-test/test.jsonl --out-dir runs/s4/policy-judge-hints-s5
cp runs/s4/policy-judge-hints-s5/submission_test.zip submissions/policy-judge-hints-s5_st3_test.zip
```

### Checks before uploading

- **factor_severity.py** again chooses `logreg-argmax`, with train CV MAE 0.252.
- **stack_labels.py** for `runs/stack/27b` again reports CV Jaccard 0.847 for domains and 0.749 for drivers, each with threshold 0.4 and up to 2 labels.
- **stack_labels.py** for `runs/stack/27b-s2b` again reports 0.876 and 0.746, each with threshold 0.3 and up to 2 labels.
- **`runs/ens/27b-v3/selection.json`** chooses `s1f`, `b1@1` and `b1-think`.
- **`runs/ens/27b-v4/selection.json`** chooses `s1f`, `stack` and `stack`.
- **`runs/ens/27b-v5/selection.json`** chooses `s1f`, `stack-s2b` and `stack`.

These are all decided on train, so they should not change.

S2b's `test.jsonl` must have one row per test item, each with `n_samples` 5. `finetune_llm.py` counts parse failures only for its cross-validation on train (0), not for test.

`make_submission.py` validates the ST1/ST2 ZIPs. Also check all ZIPs with the Starting Kit's `validate_submission.py`, as was done for dev.

The thinking runs use temperature 0.6 with a fixed seed, so a re-run can differ slightly. S2b uses greedy decoding.

### Dry runs

Both used dev standing in for test, with its labels removed and each model's saved dev outputs in place of its test outputs.

- **14 Dec 2026, laptop:** steps 2 and 4 as above. v3, v4, v5, both stackers and S1f matched their saved dev predictions on all 143 items. The v5 and S2b ST3 ZIPs matched the ones in `submissions/`, and both ST3 ZIPs passed the Starting Kit's validator.
- **12 Dec 2026, Helma:** S2b on dev from the saved adapters gave the same file as the training run.
- **5 Dec 2026:** the judge methods ran on the unlabelled split against the mock backend. The 5-vote judge has run on train and dev on Helma.
- **15 Dec 2026, laptop (mock backend):** the 5-vote policy judge (`--n-samples 5 --temperature 0.6`, v4 dev hints) on dev with labels removed and saved as `test`: 715 answers, 0 parse failures, `run_policy.py --interventions-from` built the ST3 ZIP, and the Starting Kit's `validate_submission.py` reported it valid (143 IDs, each once).

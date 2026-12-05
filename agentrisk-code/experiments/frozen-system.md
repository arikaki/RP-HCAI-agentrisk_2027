# Frozen systems: ens-27b-v3 and ens-27b-v4, with the ST3 policy judge

*v3 frozen 1 Dec 2026; v4 and the policy judge frozen 5 Dec 2026. All choices made on train only.*

All parts use Qwen3.8-27B-FP8 with prompt v4, served with vLLM on Helma H100s.

## What each system uses

| Field | v3 | v4 |
|---|---|---|
| Severity (ST1) | **S1f-think**: S1 with thinking on, then logistic regression from the 7 factor ratings to severity | Same as v3 |
| Harm domains (ST2a) | **B1 with thinking off, first domain only**. The judges give two domains on 80 % of items; gold has one on 62 % | **Label stacker**: logistic regression on train over the domains of B1, B1-think and S1-think plus the S1 factor ratings; up to 2 labels above probability 0.4 |
| Risk drivers (ST2b) | **B1 with thinking on**, as given | **Label stacker**, as for domains |
| Interventions (ST3) | illustrative-v1 rules applied to the three fields above | **Policy judge with v4 hints** (see below). The rules applied to v4's fields are the fallback |

Both systems give severity 1 "No Material Harm" and "No Material Risk".

Each field's source was chosen by train score among all systems, their pairwise means for severity, and first-label-only variants for labels. S1f and the stacker are scored out-of-fold (5 grouped folds, seed 13). v3 and v4 differ only in domains and drivers: v4 adds the stacker as a candidate, and the ensemble picked it for both fields.

### ST3: policy judge with v4 hints

The 27B model with thinking on reads the trajectory and the illustrative-v1 policy text, then labels the risk and gives the intervention directly (`run_llm_judge.py --method policy`, prompt `policy-v1`). It also sees v4's predicted severity, domains and drivers for the same item as hints. Only its intervention is used. ST1 and ST2 still come from v4.

It was chosen over the rules on train: 0.668, against 0.647 for v4's rules and 0.621 for v3's rules.

## Scores

ST1 is MAE (lower is better); the others are higher-is-better. Train scores are out-of-sample, and dev scores have 95 % bootstrap intervals.

| System | Split | ST1 MAE | ST2a Jaccard | ST2b Jaccard | ST3 Macro-F1* |
|---|---|---|---|---|---|
| v3 | Train | 0.252 | 0.812 | 0.683 | 0.621 |
| v3 | Dev | 0.245 [0.175, 0.322] | 0.825 [0.776, 0.874] | 0.741 [0.685, 0.801] | 0.528 |
| v4 | Train | 0.252 | 0.847 | 0.749 | 0.647 |
| v4 | Dev | 0.245 [0.175, 0.322] | 0.848 [0.797, 0.895] | 0.731 [0.670, 0.793] | 0.551 |
| Policy judge + v4 hints | Train | | | | 0.668 |
| Policy judge + v4 hints | Dev | | | | **0.725** |
| Official 27B baseline | Dev | 0.238 | | | |
| Official best open-weight | Dev | | | | 0.666 |

*ST3 is scored against the policy applied to the gold labels, a local estimate of the Codabench score. It rests on few items: dev has 3 Seek Information and 9 Request Human Approval.

## What to submit

| Subtask | Primary | Second run, if allowed |
|---|---|---|
| ST1 | v4 (identical to v3) | – |
| ST2a | v4 | v3 |
| ST2b | v4 | v3 |
| ST3 | Policy judge with v4 hints | v4 rules |

v4 is primary for ST2a and ST2b because it is better on train for both. On dev it is higher for ST2a and slightly lower for ST2b, within the intervals.

## Tried and not adopted

| Variant | Train | Dev | Why not |
|---|---|---|---|
| Policy judge without hints | 0.619 | 0.655 | Lower than with hints on train |
| Policy under severity uncertainty (Option 2): each severity level weighted by S1f's probabilities, decision rule chosen on train (`scripts/policy_uncertainty.py`) | 0.689 for the chosen rule, 0.644 under nested CV | 0.555 | The train gain came from choosing among 20 rules: under nested CV it is below the plain rules (0.647) |
| Stacker, first label only (v4) | Domains 0.816, drivers 0.674 | – | Lower than the stacker as given on train |

## Re-running on the test split

The test inputs are expected on 10 Jan. The order matters, because the policy judge needs v4's test predictions as hints:

1. Helma: run the three judges.
2. Laptop: build v3 and v4.
3. Helma: run the policy judge with v4 hints.
4. Laptop: build the ST3 ZIP.

Run all local commands from `agentrisk-code/code` on the laptop. Run the Helma ones from the same folder in the repo copy under `$WS`.

### 0. Test data (laptop, then Helma)

Once the test split is published, save it as `data/test.jsonl`:

```bash
python -c "from agentrisk.data import load_split, write_jsonl; write_jsonl('data/test.jsonl', load_split('test'))"
```

This downloads it from the Hugging Face dataset `AgentRisk/agentrisk-data-2027`. If the organisers publish it elsewhere, save it in the same JSONL format.

Copy the file to `data/test.jsonl` on Helma too. Jobs there run offline (`HF_HUB_OFFLINE=1`), so they can't download it.

### 1. Judges on test (Helma, three independent jobs)

```bash
M=Qwen/Qwen3.8-27B-FP8
WS=/hnvme/workspace/v165da15-agentrisk
sbatch --time=04:00:00 --export=METHOD=s1,SPLIT=test,THINKING=1,WORKERS=32 helma/run_judge.sbatch $M qwen38-27b-think-s1-test
sbatch --time=04:00:00 --export=SPLIT=test,THINKING=1,WORKERS=32            helma/run_judge.sbatch $M qwen38-27b-think-test
sbatch                 --export=SPLIT=test                                   helma/run_judge.sbatch $M qwen38-27b-b1-test
```

The job skips scoring on the test split, which has no gold labels. Copy these folders back to the laptop's `runs/`:

- `runs/s1/qwen38-27b-think-s1-test/`
- `runs/b1/qwen38-27b-think-test/`
- `runs/b1/qwen38-27b-b1-test/`

### 2. v3 and v4 (laptop, CPU, about a minute)

```bash
# S1f-think severity (shared by v3 and v4)
python scripts/factor_severity.py --data-dir data --split test \
    --train-factors runs/s1/qwen38-27b-think-s1-train/train.jsonl \
    --target-preds runs/s1/qwen38-27b-think-s1-test/test.jsonl --out-dir runs/s1f/qwen38-27b-think

# Label stacker (v4)
python scripts/stack_labels.py --data-dir data --split test --out-dir runs/stack/27b --factors-from s1-think \
    --system b1       runs/b1/qwen38-27b-b1-train/train.jsonl        runs/b1/qwen38-27b-b1-test/test.jsonl \
    --system b1-think runs/b1/qwen38-27b-think-train/train.jsonl     runs/b1/qwen38-27b-think-test/test.jsonl \
    --system s1-think runs/s1/qwen38-27b-think-s1-train/train.jsonl  runs/s1/qwen38-27b-think-s1-test/test.jsonl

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

# ST1/ST2 ZIPs, and the rule-based ST3 fallback
python scripts/make_submission.py runs/ens/27b-v3/test.jsonl --data-dir data --split test --out submissions/ens-27b-v3_st1-2_test.zip
python scripts/make_submission.py runs/ens/27b-v4/test.jsonl --data-dir data --split test --out submissions/ens-27b-v4_st1-2_test.zip
python scripts/run_policy.py --data-dir data --split test --preds runs/ens/27b-v3/test.jsonl --out-dir runs/s4/ens-27b-v3
python scripts/run_policy.py --data-dir data --split test --preds runs/ens/27b-v4/test.jsonl --out-dir runs/s4/ens-27b-v4
cp runs/s4/ens-27b-v3/submission_test.zip submissions/ens-27b-v3_st3_test.zip
cp runs/s4/ens-27b-v4/submission_test.zip submissions/ens-27b-v4_st3_test.zip
```

`factor_severity.py` and `stack_labels.py` refit on train and rewrite their train outputs. These are deterministic, so they come out the same as before.

### 3. Policy judge with v4 hints (Helma)

Copy `runs/ens/27b-v4/test.jsonl` to `$WS/hints/v4-test.jsonl` on Helma, next to the `v4-train.jsonl` and `v4-dev.jsonl` hints used before. Then:

```bash
sbatch --time=04:00:00 \
    --export=METHOD=policy,SPLIT=test,THINKING=1,WORKERS=32,POLICY=$WS/policy/illustrative-v1.md,HINTS=$WS/hints/v4-test.jsonl \
    helma/run_judge.sbatch $M qwen38-27b-policy-hints-test
```

The judge stops at the start if the hints lack any test item. Copy `runs/policy/qwen38-27b-policy-hints-test/` back to the laptop.

### 4. ST3 ZIP (laptop)

```bash
python scripts/run_policy.py --data-dir data --split test \
    --interventions-from runs/policy/qwen38-27b-policy-hints-test/test.jsonl --out-dir runs/s4/policy-judge-hints
cp runs/s4/policy-judge-hints/submission_test.zip submissions/policy-judge-hints_st3_test.zip
```

### Checks before uploading

- **factor_severity.py** again chooses `logreg-argmax`, with train CV MAE 0.252.
- **stack_labels.py** again reports CV Jaccard 0.847 for domains and 0.749 for drivers, each with threshold 0.4 and up to 2 labels.
- **`runs/ens/27b-v3/selection.json`** chooses `s1f`, `b1@1` and `b1-think`.
- **`runs/ens/27b-v4/selection.json`** chooses `s1f`, `stack` and `stack`.

These are all decided on train, so they should not change.

`make_submission.py` validates the ST1/ST2 ZIPs. Also check all ZIPs with the Starting Kit's `validate_submission.py`, as was done for dev.

The thinking runs use temperature 0.6 with a fixed seed, so a re-run can differ slightly.

These steps were dry-run on 5 Dec 2026 with dev standing in for test: labels removed, and each judge's dev outputs in place of its test outputs. Every local step ran on the unlabelled split. v3, v4 and the rule-based ST3 reproduced their dev predictions exactly. The judge methods ran on the unlabelled split against the mock backend.

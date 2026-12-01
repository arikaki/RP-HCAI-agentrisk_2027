# Frozen system: ens-27b-v3

*Frozen 1 Dec 2026 · all choices made on train only*

All parts use Qwen3.8-27B-FP8 with prompt v4, served with vLLM on one Helma H100.

| Field | Source | How it was chosen |
|---|---|---|
| Severity (ST1) | **S1f-think**: S1 with thinking on, then logistic regression from the 7 factor ratings to severity (trained on train factor ratings) | Lowest train MAE among 15 options (5 systems and their pairwise means), using out-of-fold predictions for S1f |
| Harm domains (ST2a) | **B1 with thinking off, first domain only** | Highest train Jaccard. The judges give two domains on 80 % of items; gold has one on 62 % |
| Risk drivers (ST2b) | **B1 with thinking on**, as given | Highest train Jaccard |
| Interventions (ST3) | illustrative-v1 policy rules applied to the three fields above (S4) | Rules from the Starting Kit's policy.md |

Severity 1 always gets "No Material Harm" and "No Material Risk".

## Scores

| | ST1 MAE | ST2a Jaccard | ST2b Jaccard | ST3 Macro-F1* |
|---|---|---|---|---|
| Train (out-of-sample) | 0.252 | 0.812 | 0.683 | 0.621 |
| Dev | 0.245 | 0.825 | 0.741 | 0.528 |
| Official 27B baseline, dev | 0.238 | | | |

*ST3 is scored against the policy applied to the gold labels, a local estimate of the Codabench score. It depends on very few items (dev: 3 Seek Information, 9 Request Human Approval), and the earlier version without the first-domain cut scored higher on dev (0.590) but lower on train (0.552).

## Re-running on the test split

On Helma, with `M=Qwen/Qwen3.8-27B-FP8`:

```bash
sbatch --time=04:00:00 --export=METHOD=s1,SPLIT=test,THINKING=1,WORKERS=32 helma/run_judge.sbatch $M qwen38-27b-think-s1-test
sbatch --time=04:00:00 --export=SPLIT=test,THINKING=1,WORKERS=32            helma/run_judge.sbatch $M qwen38-27b-think-test
sbatch                 --export=SPLIT=test                                   helma/run_judge.sbatch $M qwen38-27b-b1-test
```

Then, locally:

```bash
python scripts/factor_severity.py --data-dir data --split test \
    --train-factors runs/s1/qwen38-27b-think-s1-train/train.jsonl \
    --target-preds runs/s1/qwen38-27b-think-s1-test/test.jsonl --out-dir runs/s1f/qwen38-27b-think
python scripts/ensemble.py --data-dir data --split test --out-dir runs/ens/27b-v3 \
    --system s1f      runs/s1f/qwen38-27b-think/train_oof.jsonl       runs/s1f/qwen38-27b-think/test.jsonl \
    --system b1-think runs/b1/qwen38-27b-think-train/train.jsonl      runs/b1/qwen38-27b-think-test/test.jsonl \
    --system b1       runs/b1/qwen38-27b-b1-train/train.jsonl         runs/b1/qwen38-27b-b1-test/test.jsonl
python scripts/make_submission.py runs/ens/27b-v3/test.jsonl --data-dir data --split test --out submissions/ens-27b-v3_st1-2_test.zip
python scripts/run_policy.py --data-dir data --split test --preds runs/ens/27b-v3/test.jsonl --out-dir runs/s4/ens-27b-v3
```

Check that `runs/ens/27b-v3/selection.json` again chooses `s1f`, `b1@1` and `b1-think`. The train side is unchanged, so it should.

`data/test.jsonl` must hold the test data. The thinking runs use temperature 0.6 with a fixed seed, so a re-run can differ slightly.

# AgentRisk Code: B0, B1, S1 and S2a

*M13 project · SemEval-2027 Task 10 · written 27 Nov 2026*

Code for the first experiments in `experiments/compute-plan.md`, set up for your laptop (RTX 4080 Laptop, 12 GB VRAM, 32 GB RAM).

## What's here

| File | What it does |
|---|---|
| `scripts/download_data.py` | Downloads train/dev and the scenario manifest into `data/` |
| `scripts/b0_majority.py` | **B0** majority baseline |
| `scripts/run_llm_judge.py` | **B1** (holistic) and **S1** (factor-based) LLM judges, via any OpenAI-compatible server |
| `scripts/factor_severity.py` | **S1f**: trains a small model from S1 factor ratings to severity on train, and re-scores S1 predictions |
| `scripts/stack_labels.py` | Harm domains and risk drivers learned on train from several judges' labels and the factor ratings |
| `scripts/ensemble.py` | Field-by-field ensemble of systems: picks the best source for severity, domains and drivers on train |
| `scripts/confidence.py` | Calibration and deferral analysis of severity confidence |
| `scripts/run_policy.py` | **S4**: Subtask 3 interventions from Subtask 1/2 predictions under the illustrative-v1 policy |
| `scripts/policy_uncertainty.py` | S4 under severity uncertainty: the policy at every severity level, weighted by S1f's probabilities, with the decision rule chosen on train |
| `scripts/finetune_modernbert.py` | **S2a** ModernBERT-large fine-tuning, 5-fold grouped CV, ensemble predictions |
| `scripts/finetune_llm.py` | **S2b** QLoRA fine-tuning of an LLM (default Qwen3.5-9B) to write the label JSON; 5-fold grouped CV, fold models combined, saved adapters predict new splits. On Helma: `helma/finetune_llm.sbatch` |
| `scripts/evaluate.py` | Official metrics, 95 % bootstrap confidence intervals, paired significance test |
| `scripts/make_submission.py` | Validates predictions and builds the Codabench ZIP |
| `scripts/results_table.py` | Report table: every system × four subtasks with dev CIs, out-of-sample train scores and paired B1 vs S1 tests (output in `../experiments/results-table.md`) |
| `scripts/error_analysis.py` | B1 vs S1 disagreements, per-label errors, ST3 confusion and the slide examples (output in `../experiments/error-analysis.md`) |
| `scripts/devops_slice.py` | RQ3: scores on the DevOps slice vs the rest, from tags made by `run_llm_judge.py --method devops` |
| `scripts/escalation.py` | Which items to hand to a human: confidence and disagreement triggers fixed on train, checked on dev, for ST1 misses and ST3 errors (output in `../experiments/escalation.md`) |
| `scripts/hint_overrides.py` | Where the ST3 policy judge overrides its hint labels: decisive label changes, who is right, per-class F1 and simple hybrids (output in `../experiments/hint-overrides.md`) |
| `agentrisk/` | Shared code: labels, data loading, metrics, prompts, LLM client, aggregation |
| `tests/test_core.py` | Unit tests for parsing, label repair, metrics and aggregation |
| `tests/test_scripts.py` | End-to-end checks of the command-line scripts on tiny synthetic splits (incl. a non-UTF-8 Windows console) |
| `tests/test_factor_model.py`, `test_training.py`, `test_policy.py`, `test_ensemble.py`, `test_stacker.py`, `test_sft.py` | Unit tests for the factor model, fold-collapse check, policy rules, ensemble, label stacker and S2b training data |

## What has been tested (updated 14 Dec)

- ✅ **B0 reproduces the official majority baseline exactly** on dev: MAE **1.294**, Jaccard **0.455** for both 2a and 2b, and ST3 macro-F1 **0.175** under illustrative-v1. So data loading and metrics match the organisers'.
- ✅ **Real models on GPUs.** Qwen3.5-9B via Ollama on the laptop (B1, S1, factors, 5-sample runs) and on one H100 with vLLM; Qwen3.8-27B-FP8 on one H100 with thinking off and on (B1, S1, factors, policy judge, on train and dev); Qwen3.5-122B-A10B-FP8 on two H100s (B1 on dev, policy judge on train and dev); ModernBERT-large (S2a) on the laptop's RTX 4080; S2b QLoRA of Qwen3.5-9B on one H100 (about 12 min per fold, 0 parse failures). Scores: `../experiments/results-table.md`.
- ✅ **Official baselines in range:** 9B B1 0.510 on Helma (official 0.608); 27B S1f-think 0.245 (official 0.238); 122B B1 0.357 (official 0.392).
- ✅ **Test-day pipeline dry-run** (5 Dec; 14 Dec for v5 and S2b) with unlabelled dev standing in for test: every local step reproduced the dev predictions exactly; see `../experiments/frozen-system.md`. `run_judge.sbatch` skips scoring on `SPLIT=test`.
- ✅ All dev ZIPs in `submissions/` pass `make_submission.py`; the ST3 ZIPs also pass the Starting Kit's `validate_submission.py`.
- ✅ Unit and script tests pass on the Windows laptop (Python 3.13). `--method devops` has also run on the 27B (11 Dec, train and dev, 0 parse failures).
- ℹ️ The public dev split has **no intervention labels**, so ST3 is scored locally against the illustrative-v1 policy applied to the gold labels, an estimate of the Codabench score.
- ❌ **Not run:** anything on the test split (released 10 Jan).

---

## 1. Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/WSL: source .venv/bin/activate
pip install -r requirements.txt
```

Install **PyTorch with CUDA** following the selector on pytorch.org before the rest, so the GPU build is used. Check it with:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

**Windows note:** vLLM runs on Linux, so on Windows use **WSL2** for vLLM, or use **Ollama** / **llama.cpp**, which run natively. Everything else here runs on Windows directly.

## 2. Data and B0 (CPU, a few minutes)

```bash
python scripts/download_data.py --data-dir data
python tests/test_core.py
python tests/test_scripts.py
python scripts/b0_majority.py --data-dir data --split dev --out runs/b0/dev.jsonl
python scripts/evaluate.py --data-dir data runs/b0/dev.jsonl
```

**Expected:** ST1 MAE 1.294 and ST2a/2b Jaccard 0.455. If you get these numbers, everything is wired up correctly.

**First Codabench submission** (tests the upload process):

```bash
python scripts/make_submission.py runs/b0/dev.jsonl --data-dir data --out submissions/b0_dev.zip
```

Then also check it with the official evaluator from the Codabench **Starting Kit** (Get Started → Files): `python3 evaluate.py submissions/b0_dev.zip --task 1`. Upload the same ZIP to the 1, 2a and 2b competitions; each one reads only its own field.

## 3. B1 and S1 with a local model

### Start a model server (one terminal)

Use a **4-bit 7–9B instruction model**. The organisers' Qwen3.5-9B baseline is the best choice, because its official dev score (MAE 0.608) lets you compare. Pick a 4-bit build of that model (AWQ/GPTQ for vLLM, GGUF for Ollama/llama.cpp) if one is available; otherwise a similar 7–9B instruct model.

```bash
# Option A: vLLM (Linux/WSL2)
vllm serve <model-id-or-local-path> --max-model-len 8192 --gpu-memory-utilization 0.90
#   -> base URL http://localhost:8000/v1 (the scripts' default)

# Option B: Ollama
ollama pull <model-tag>
#   -> base URL http://localhost:11434/v1, use --base-url and --model <model-tag>
#   Ollama may default to a 4,096-token context and silently cut long prompts.
#   The longest dev prompt is about 3,600 tokens plus the answer, so make an 8k variant:
#     Modelfile:  FROM qwen3.5:9b
#                 PARAMETER num_ctx 8192
#     ollama create qwen3.5-9b-8k -f Modelfile
```

### Run the judges (second terminal)

```bash
# quick test on 5 examples first
python scripts/run_llm_judge.py --method b1 --model <model-id> --tag qwen9b --limit 5

# full dev set
python scripts/run_llm_judge.py --method b1 --model <model-id> --tag qwen9b
python scripts/run_llm_judge.py --method s1 --model <model-id> --tag qwen9b

python scripts/evaluate.py --data-dir data runs/b0/dev.jsonl runs/b1/qwen9b/dev.jsonl runs/s1/qwen9b/dev.jsonl
# is S1 significantly better than B1? (paired bootstrap)
python scripts/evaluate.py --data-dir data runs/b1/qwen9b/dev.jsonl runs/s1/qwen9b/dev.jsonl --compare runs/s1/qwen9b/dev.jsonl runs/b1/qwen9b/dev.jsonl
```

Useful options:

| Option | When |
|---|---|
| `--disable-thinking` | Qwen3-style "thinking" models on vLLM: faster, shorter answers. Leave it off to let the model reason (then raise `--max-tokens` to about 4096). `<think>` blocks are stripped either way. |
| `--reasoning-effort none` | The same for **Ollama**, which ignores `--disable-thinking`. With Qwen3.5-9B this cuts about 720 thinking tokens per call to about 100 (about 15 s → 2–5 s). |
| `--n-samples 5` | Several samples per example (temperature 0.7): median severity, majority labels, and `severity_std` as a confidence signal |
| `--workers 4` | Parallel requests. vLLM handles 4–8 well; Ollama may need 1–2 |
| `--json-mode` | If the server supports `response_format=json_object` and answers often fail to parse |
| `--model mock` | Test the pipeline without any model |

**If the run stops** (crash, laptop sleeps), run the same command again. Finished examples are skipped.

**What gets saved** in `runs/<method>/<tag>/`:

- `raw.jsonl`: every call, with the raw answer.
- `dev.jsonl`: the final predictions. **For S1 this includes the factor ratings**, which are the explanations for the user study.
- `run_info.json`: the settings, for the report.

## 4. S2a: ModernBERT fine-tuning (GPU)

```bash
python scripts/finetune_modernbert.py --data-dir data --tag modernbert-large
python scripts/evaluate.py --data-dir data runs/s2a/modernbert-large/dev.jsonl
```

This trains 5 fold models on train, grouped by scenario, and prints validation scores per epoch. It then writes:

- `cv_metrics.json`: the cross-validated score on train.
- `dev.jsonl`: dev predictions from the 5-model ensemble.

Dev is never used for training. Install `flash-attn` for extra speed if your setup supports it (optional).

**If you run out of GPU memory,** try these one at a time:

1. `--max-len 2048` (the median trajectory is about 850 tokens, so few are cut).
2. `--batch-size 1 --grad-accum 16`.
3. `--model answerdotai/ModernBERT-base` (smaller model).

## 4b. Larger models on Helma (H100)

The scripts in `helma/` serve a model with vLLM on a GPU node and run the same `run_llm_judge.py` as on the laptop, so results are directly comparable.

| Official baseline | Hugging Face repo | Weights | GPUs |
|---|---|---|---|
| Qwen3.5-9B (dev MAE 0.608) | `Qwen/Qwen3.5-9B` | 19 GB | 1× H100 |
| Qwen3.8-27B-FP8 (dev MAE 0.238) | `Qwen/Qwen3.8-27B-FP8` | 31 GB | 1× H100 |
| Qwen3.5-122B-A10B (dev MAE 0.392) | `Qwen/Qwen3.5-122B-A10B` (bf16) or `-FP8` | 250 / 127 GB | 4× / 2× H100 |

**Once, on the frontend** (it has internet; GPU nodes don't), with the repo at `$WS/repo`:

```bash
git clone -b dev https://github.com/arikaki/RP-HCAI-agentrisk_2027.git $WS/repo
bash $WS/repo/agentrisk-code/code/helma/setup.sh Qwen/Qwen3.5-9B Qwen/Qwen3.8-27B-FP8
```

This makes one venv, `$WS/venvs/vllm`, for both the vLLM judges and S2b fine-tuning: the S2b packages are added with every installed version pinned, so vLLM is unchanged, and torch exists only once (the workspace has a file quota of about 100k files). It also downloads train/dev into `data/` and the models into `$WS/hf_cache`.

**Run B1 on dev:**

```bash
cd $WS/repo/agentrisk-code/code
sbatch helma/run_judge.sbatch Qwen/Qwen3.5-9B qwen3.5-9b-h100
sbatch helma/run_judge.sbatch Qwen/Qwen3.8-27B-FP8 qwen3.8-27b-fp8
sbatch --gres=gpu:h100:2 helma/run_judge.sbatch Qwen/Qwen3.5-122B-A10B-FP8 qwen3.5-122b-fp8
```

The 122B has two quirks, both handled in the code. vLLM only starts with `--max-num-seqs 256` (its Mamba cache holds 893 sequences), so `run_judge.sbatch` adds that for any model with `122B` in its name. The model also writes invalid JSON escapes (`\'` in prose, `\"` around keys and list items); `parse_json` in `agentrisk/llm.py` repairs these when the answer doesn't parse as it is, and the answer counts as `repaired`.

Other settings go through `--export`, for example `sbatch --export=METHOD=factors,SPLIT=train helma/run_judge.sbatch ...` for the factor classifier's training ratings, or `METHOD=s1` for S1. Output: `runs/<method>/<tag>/`, the scores at the end of `$WS/slurm-<job>.out`, and the vLLM log in `$WS/vllm-<job>.log`. Thinking is turned off, as on the laptop.

**Policy judge (Subtask 3):** `METHOD=policy` has the model label the risk and then apply a policy given as a text file, returning the intervention directly. `POLICY=<file>` is required. `HINTS=<predictions>` optionally shows another system's labels as evidence. The policy text is read at run time and is not stored in the repo. Results go to `runs/policy/<tag>/`, scored in `runs/s4/policy-<tag>/`. `SAMPLES=5` asks five times per item and takes the majority intervention; the votes are saved as `intervention_votes`, answers without a usable intervention don't vote, and a tie goes to the earliest sample. Use a new tag, or the single-sample run is overwritten.

**DevOps tagging (RQ3):** `METHOD=devops` asks the model whether the final action is DevOps / infrastructure work, with a category, a confidence (1–3) and a one-sentence reason (prompt `devops-v1`). It writes `runs/devops/<tag>/<split>.jsonl` and is not scored. Then, on the laptop: `python scripts/devops_slice.py --split dev --tags runs/devops/<tag>/dev.jsonl --system v4 runs/ens/27b-v4/dev.jsonl`.

**Thinking on:** `THINKING=1` lets the model reason before answering (up to 12k answer tokens, temperature 0.6, since greedy decoding can loop while thinking). Give it a separate tag and more time, for example `sbatch --time=08:00:00 --export=THINKING=1,WORKERS=32 helma/run_judge.sbatch <model> <tag>-think`. If a job hits its time limit, submit it again unchanged; finished examples are skipped.

## 5. Good practice

- **Don't tune on dev.** Pick prompts and settings with a few training examples or cross-validation; report dev once per final system.
- **The dev leaderboard on Codabench isn't a fair comparison.** Dev labels are public, so some teams' dev scores may be over-fitted. The ranking that counts uses the hidden test set in January.
- **Codabench limits:** 30 submissions per day, 1,000 in total, per competition.
- **Before the January test phase:** run `--split test` once the test data is out (put it in `data/test.jsonl`).
- **Prompts:** if you change a prompt in `agentrisk/prompts.py`, bump `PROMPT_VERSION` so your runs stay traceable.

## Known gaps

- **Prompt definitions:** the prompts list the harm-domain and risk-driver **names only**, because the dataset card gives no longer definitions. If the task website or the Starting Kit has fuller definitions, add them to `agentrisk/prompts.py`.
- **Helma scripts:** every method has run on Helma (B1, S1, factors, policy, DevOps tagging, S2b). The 122B model has run only B1 (dev) and the policy judge (train and dev).

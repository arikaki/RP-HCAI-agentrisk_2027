#!/bin/bash -l
#SBATCH --job-name=s2b
#SBATCH --partition=h100
#SBATCH --gres=gpu:h100:1
#SBATCH --time=08:00:00
#SBATCH --output=/hnvme/workspace/v165da15-agentrisk/slurm-%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
# S2b: QLoRA fine-tune of a ~9B LLM with 5-fold CV on train, then predict a split (scripts/finetune_llm.py).
#   sbatch finetune_llm.sbatch [extra finetune_llm.py args]
# Settings via --export (all optional):
#   MODEL          Hugging Face model id (default Qwen/Qwen3.5-9B; must be in $WS/hf_cache)
#   TAG            run name under runs/s2b/ (default qwen35-9b-qlora)
#   SPLIT          dev (default) or test: the split the fold models predict
#   FROM_ADAPTERS=1  skip training; predict SPLIT with the saved fold adapters (e.g. test in January)
# Smoke test first (about 15 min):
#   sbatch --time=00:30:00 --export=TAG=smoke finetune_llm.sbatch --limit-train 32 --limit-target 8 --folds 2 --epochs 1
# A job that hits its time limit can be resubmitted unchanged: finished folds are loaded (--reuse-folds).
set -eo pipefail

WS=/hnvme/workspace/v165da15-agentrisk
CODE=$WS/repo/agentrisk-code/code
MODEL=${MODEL:-Qwen/Qwen3.5-9B}
TAG=${TAG:-qwen35-9b-qlora}
SPLIT=${SPLIT:-dev}

source "$WS/venvs/vllm/bin/activate"   # helma/setup.sh adds the S2b packages to this venv
set -u
export HF_HOME=$WS/hf_cache HF_HUB_OFFLINE=1
# No __pycache__: the workspace has a ~81k file quota and the venv already uses ~71k
export PYTHONDONTWRITEBYTECODE=1
nvidia-smi -L

cd "$CODE"
ARGS=(--model "$MODEL" --tag "$TAG" --data-dir data --target-split "$SPLIT")
if [ "${FROM_ADAPTERS:-0}" = 1 ]; then
    ARGS+=(--from-adapters)
else
    ARGS+=(--reuse-folds)
fi
python scripts/finetune_llm.py "${ARGS[@]}" "$@"

# A smoke test (--limit-...) predicts only some items, so score just those.
EVAL_ARGS=()
case " $* " in *" --limit-"*) EVAL_ARGS=(--partial) ;; esac
if [ "${FROM_ADAPTERS:-0}" != 1 ]; then
    python scripts/evaluate.py --data-dir data --split train ${EVAL_ARGS[@]+"${EVAL_ARGS[@]}"} "runs/s2b/$TAG/oof_train.jsonl"
fi
if [ "$SPLIT" != test ]; then
    python scripts/evaluate.py --data-dir data --split "$SPLIT" ${EVAL_ARGS[@]+"${EVAL_ARGS[@]}"} "runs/s2b/$TAG/$SPLIT.jsonl"
fi

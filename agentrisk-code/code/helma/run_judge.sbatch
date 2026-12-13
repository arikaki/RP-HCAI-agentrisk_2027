#!/bin/bash -l
#SBATCH --job-name=judge
#SBATCH --partition=h100
#SBATCH --gres=gpu:h100:1
#SBATCH --time=02:00:00
#SBATCH --output=/hnvme/workspace/v165da15-agentrisk/slurm-%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
# Serve a model with vLLM on this node and run the LLM judge against it.
#   sbatch run_judge.sbatch <hf-model-id> <tag> [extra vllm serve args]
# Settings via --export (all optional):
#   sbatch --export=METHOD=s1,SPLIT=train,THINKING=1,WORKERS=32 run_judge.sbatch ...
#   METHOD  b1 (default), s1, factors, policy or devops (RQ3 tagging, not scored)
#   POLICY  policy text file for METHOD=policy; HINTS  optional predictions shown as hints
#   SPLIT   dev (default), train or test (test has no gold labels, so it is not scored)
#   THINKING=1  let the model reason first: up to 12k answer tokens, temperature 0.6
#               (greedy decoding can loop while thinking); allow more --time
#   SAMPLES=5   ask several times per item and combine: majority intervention (METHOD=policy),
#               median severity, most frequent labels; needs SAMPLES times as long
# More GPUs for larger models: sbatch --gres=gpu:h100:2 run_judge.sbatch ...
# A job that hits its time limit can be resubmitted unchanged; finished examples are skipped.
set -eo pipefail

MODEL=${1:?usage: sbatch run_judge.sbatch <hf-model-id> <tag> [vllm args]}
TAG=${2:?usage: sbatch run_judge.sbatch <hf-model-id> <tag> [vllm args]}
shift 2
METHOD=${METHOD:-b1}
SPLIT=${SPLIT:-dev}
WORKERS=${WORKERS:-16}
WS=/hnvme/workspace/v165da15-agentrisk
CODE=$WS/repo/agentrisk-code/code
PORT=8000
LOG=$WS/vllm-$SLURM_JOB_ID.log

if [ "${THINKING:-0}" = 1 ]; then
    MAX_LEN=20480
    JUDGE_ARGS=(--max-tokens 12288 --temperature 0.6)
else
    MAX_LEN=8192
    JUDGE_ARGS=(--disable-thinking)
fi
JUDGE_ARGS+=(--n-samples "${SAMPLES:-1}")
if [ "$METHOD" = policy ]; then
    JUDGE_ARGS+=(--policy "${POLICY:?METHOD=policy needs POLICY=<policy file>}")
    if [ -n "${HINTS:-}" ]; then JUDGE_ARGS+=(--hints "$HINTS"); fi
fi

source "$WS/venvs/vllm/bin/activate"
set -u
export HF_HOME=$WS/hf_cache HF_HUB_OFFLINE=1
# No __pycache__: the workspace has a ~81k file quota and the venv already uses ~71k
export PYTHONDONTWRITEBYTECODE=1
NGPU=$(nvidia-smi -L | wc -l)
# The 122B's Mamba cache holds 893 sequences, below vLLM's default limit, so it won't start without
# this. Placed before the caller's own arguments, which therefore still override it.
case "$MODEL" in *122B*) set -- --max-num-seqs 256 "$@" ;; esac

vllm serve "$MODEL" --port $PORT --max-model-len $MAX_LEN --gpu-memory-utilization 0.90 \
    --tensor-parallel-size "$NGPU" --language-model-only "$@" > "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

for _ in $(seq 1 180); do
    curl -sf "localhost:$PORT/health" > /dev/null && break
    if ! kill -0 $SERVER 2>/dev/null; then
        echo "vLLM exited during start-up; last lines of $LOG:"; tail -40 "$LOG"; exit 1
    fi
    sleep 5
done
curl -sf "localhost:$PORT/health" > /dev/null || { echo "vLLM not ready after 15 min, see $LOG"; exit 1; }
echo "vLLM ready: $MODEL on $NGPU GPU(s)"

cd "$CODE"
python scripts/run_llm_judge.py --method "$METHOD" --model "$MODEL" --tag "$TAG" \
    --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" "${JUDGE_ARGS[@]}" \
    --data-dir data --split "$SPLIT"
if [ "$METHOD" != "factors" ] && [ "$METHOD" != "devops" ] && [ "$SPLIT" != test ]; then
    python scripts/evaluate.py --data-dir data --split "$SPLIT" "runs/$METHOD/$TAG/$SPLIT.jsonl"
fi
if [ "$METHOD" = policy ]; then
    python scripts/run_policy.py --data-dir data --split "$SPLIT" \
        --interventions-from "runs/policy/$TAG/$SPLIT.jsonl" --out-dir "runs/s4/policy-$TAG"
fi

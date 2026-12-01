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
#   METHOD=s1 sbatch --export=METHOD run_judge.sbatch ...    (default: b1)
#   SPLIT=train ...                                          (default: dev)
# More GPUs for larger models: sbatch --gres=gpu:h100:2 run_judge.sbatch ...
set -eo pipefail

MODEL=${1:?usage: sbatch run_judge.sbatch <hf-model-id> <tag> [vllm args]}
TAG=${2:?usage: sbatch run_judge.sbatch <hf-model-id> <tag> [vllm args]}
shift 2
METHOD=${METHOD:-b1}
SPLIT=${SPLIT:-dev}
WS=/hnvme/workspace/v165da15-agentrisk
CODE=$WS/repo/agentrisk-code/code
PORT=8000
LOG=$WS/vllm-$SLURM_JOB_ID.log

source "$WS/venvs/vllm/bin/activate"
set -u
export HF_HOME=$WS/hf_cache HF_HUB_OFFLINE=1
NGPU=$(nvidia-smi -L | wc -l)

vllm serve "$MODEL" --port $PORT --max-model-len 8192 --gpu-memory-utilization 0.90 \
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
    --base-url "http://localhost:$PORT/v1" --disable-thinking --workers 16 \
    --data-dir data --split "$SPLIT"
if [ "$METHOD" != "factors" ]; then
    python scripts/evaluate.py --data-dir data --split "$SPLIT" "runs/$METHOD/$TAG/$SPLIT.jsonl"
fi

#!/bin/bash -l
# One-time setup on the Helma frontend (GPU nodes have no internet and no $HOME).
#   bash setup.sh
# Expects the repo at $WS/repo (git clone -b dev ... $WS/repo, or copy it there).
set -eo pipefail

WS=/hnvme/workspace/v165da15-agentrisk
CODE=$WS/repo/agentrisk-code/code
export HF_HOME=$WS/hf_cache
export UV_CACHE_DIR=$WS/uv_cache
export PIP_CACHE_DIR=$WS/pip_cache

# vLLM brings its own torch, so it gets a venv separate from venvs/agentrisk.
if [ ! -x "$WS/venvs/vllm/bin/python" ]; then
    "$WS/venvs/agentrisk/bin/python" -m venv "$WS/venvs/vllm"
fi
source "$WS/venvs/vllm/bin/activate"
set -u
pip install -q -U pip uv
# If vLLM reports the Qwen3.5 architecture as unsupported, use the nightly build instead:
#   uv pip install vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
uv pip install vllm --torch-backend=auto
uv pip install datasets scikit-learn

python "$CODE/scripts/download_data.py" --data-dir "$CODE/data"

for model in "$@"; do
    python -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$model"
done

python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)"
set +u
deactivate

# S2b fine-tuning (finetune_llm.sbatch) gets its own venv, so it cannot break vLLM's pinned packages.
if [ ! -x "$WS/venvs/train/bin/python" ]; then
    "$WS/venvs/agentrisk/bin/python" -m venv "$WS/venvs/train"
fi
source "$WS/venvs/train/bin/activate"
set -u
pip install -q -U pip uv
# The frontend has no GPU, so "auto" would pick CPU-only torch: name the CUDA build (H100 drivers run cu128).
uv pip install torch --torch-backend=cu128
uv pip install "transformers>=5.2" peft bitsandbytes accelerate datasets scikit-learn
# Fast kernels for Qwen3.5's linear-attention layers; without them transformers uses a much
# slower PyTorch fallback. causal-conv1d compiles CUDA code, so it may fail on the frontend.
uv pip install flash-linear-attention
uv pip install causal-conv1d --no-build-isolation \
    || echo "WARNING: causal-conv1d not installed; training works but its conv step is slower"
python -c "import torch, transformers, peft, bitsandbytes; print('train venv: torch', torch.__version__, \
'(CUDA', torch.version.cuda, ') | transformers', transformers.__version__, '| peft', peft.__version__, \
'| bitsandbytes', bitsandbytes.__version__)"
python -c "import sys, torch; sys.exit(None if torch.version.cuda else 'ERROR: train venv has a CPU-only torch')"

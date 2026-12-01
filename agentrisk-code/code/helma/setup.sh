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

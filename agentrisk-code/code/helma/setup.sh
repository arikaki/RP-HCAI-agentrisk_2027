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
# No __pycache__ / .pyc: the workspace has a ~81k file quota and the venv already uses ~71k
export PYTHONDONTWRITEBYTECODE=1

# One venv for everything (vLLM judges and S2b fine-tuning), so torch and its CUDA libraries are
# installed once: the workspace has a file quota (~100k files) and a second torch takes thousands.
if [ ! -x "$WS/venvs/vllm/bin/python" ]; then
    python3 -m venv "$WS/venvs/vllm"
fi
source "$WS/venvs/vllm/bin/activate"
set -u
pip install -q --no-compile -U pip uv
# If vLLM reports the Qwen3.5 architecture as unsupported, use the nightly build instead:
#   uv pip install vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
uv pip install vllm --torch-backend=auto
uv pip install datasets scikit-learn

python "$CODE/scripts/download_data.py" --data-dir "$CODE/data"

for model in "$@"; do
    python -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$model"
done

python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)"

# S2b fine-tuning (finetune_llm.sbatch) needs four more packages. Every package already installed
# is pinned to its current version (-c), so uv only adds packages and never changes what vLLM runs
# on; if that is impossible it stops and installs nothing. flash-linear-attention gives fast kernels
# for Qwen3.5's linear-attention layers. causal-conv1d is left out: it compiles CUDA code, and
# without it only the small conv step of those layers runs in plain PyTorch.
CONSTRAINTS=$(mktemp)
trap 'rm -f "$CONSTRAINTS"' EXIT
uv pip freeze | grep -v -e '^-e ' -e ' @ ' > "$CONSTRAINTS"
uv pip install -c "$CONSTRAINTS" "peft>=0.17" "accelerate>=1.0" "bitsandbytes>=0.45" flash-linear-attention
python - <<'PY'
import sys
import bitsandbytes, fla, peft, torch, transformers
from packaging.version import Version
print("S2b: torch", torch.__version__, "(CUDA", torch.version.cuda, ") | transformers", transformers.__version__,
      "| peft", peft.__version__, "| bitsandbytes", bitsandbytes.__version__, "| fla", fla.__version__)
if not torch.version.cuda:
    sys.exit("ERROR: torch in venvs/vllm is a CPU-only build")
if Version(transformers.__version__) < Version("5.2"):
    sys.exit("ERROR: Qwen3.5 needs transformers>=5.2; upgrading it in venvs/vllm could break vLLM")
PY

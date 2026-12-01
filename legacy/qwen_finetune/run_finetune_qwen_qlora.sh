#!/bin/bash
# Run Qwen2.5-VL QLoRA finetuning directly (no SLURM).
# Usage:
#   bash run_finetune_qwen_qlora.sh [config.json]

set -euo pipefail
cd "$(dirname "$0")"

mkdir -p logs
LOG_FILE="logs/qwen_qlora_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "Logging to $LOG_FILE"

START_TS=$(date +%s)
START_HUMAN=$(date '+%Y-%m-%d %H:%M:%S')

echo "========================================"
echo "Starting Qwen2.5-VL QLoRA Finetuning"
echo "========================================"
echo "Start time: $START_HUMAN"
echo "Host: $(hostname)"
echo "GPU: $(nvidia-smi -L)"
echo "========================================"

MAMBA="${HOME}/bin/micromamba"
ENV_NAME="gemma"
export HF_HOME="${HF_HOME:-/home/yzy21/yy/huggingface}"

echo "Python: $($MAMBA run -n $ENV_NAME which python)"

# echo "Running import preflight..."
# $MAMBA run -n $ENV_NAME python - <<'PY'
# import numpy, torch, transformers, peft
# from transformers import Qwen2_5_VLForConditionalGeneration
# print("Preflight OK")
# print(f"NumPy:        {numpy.__version__}")
# print(f"PyTorch:      {torch.__version__}")
# print(f"Transformers: {transformers.__version__}")
# print(f"PEFT:         {peft.__version__}")
# print(f"CUDA:         {torch.cuda.is_available()}")
# if torch.cuda.is_available():
#     cc = torch.cuda.get_device_capability()
#     print(f"Compute cap:  {cc[0]}.{cc[1]}")
#     try:
#         import flash_attn; print(f"flash_attn:   {flash_attn.__version__}")
#     except ImportError:
#         print("flash_attn:   not installed (will use sdpa)")
# PY

DEFAULT_CONFIG="config_qwen_qlora_default.json"

if [ -n "${1:-}" ] && [ -f "$1" ]; then
    echo "Using config: $1"
    $MAMBA run -n $ENV_NAME python finetune_qwen_qlora.py "$1"
elif [ -f "$DEFAULT_CONFIG" ]; then
    echo "Using default config: $DEFAULT_CONFIG"
    $MAMBA run -n $ENV_NAME python finetune_qwen_qlora.py "$DEFAULT_CONFIG"
else
    echo "No config found. Using Python defaults."
    $MAMBA run -n $ENV_NAME python finetune_qwen_qlora.py
fi

END_TS=$(date +%s)
ELAPSED=$((END_TS - START_TS))
echo "========================================"
echo "Done. Elapsed: $(printf '%02d:%02d:%02d' $((ELAPSED/3600)) $(((ELAPSED%3600)/60)) $((ELAPSED%60)))"
echo "========================================"

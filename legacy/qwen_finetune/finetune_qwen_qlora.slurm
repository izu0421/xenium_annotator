#!/bin/bash

#SBATCH --job-name=qwen_qlora_finetune
#SBATCH --account=TEICHLAB-SL2-GPU
#SBATCH -p ampere
#SBATCH --time=36:00:00
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/qwen_qlora_finetune_%j.out
#SBATCH --error=logs/qwen_qlora_finetune_%j.err
#SBATCH -D /home/yzy21/yy/space_agent

# Description: SLURM submission script for Qwen2.5-VL QLoRA finetuning on Xenium data

START_TS=$(date +%s)
START_HUMAN=$(date '+%Y-%m-%d %H:%M:%S')

echo "========================================"
echo "Starting Qwen2.5-VL QLoRA Finetuning"
echo "========================================"
echo "Start time: $START_HUMAN"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi -L)"
echo "========================================"

mkdir -p logs

# Activate micromamba environment
source ~/.bashrc
micromamba activate gemma
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

echo "Python: $(which python)"
echo "CONDA_PREFIX: $CONDA_PREFIX"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"

echo "Running import preflight..."
python - <<'PY'
import numpy
import torch
import transformers
import peft
from transformers import Qwen2_5_VLForConditionalGeneration
print("Preflight OK")
print(f"NumPy: {numpy.__version__}")
print(f"PyTorch: {torch.__version__}")
print(f"Transformers: {transformers.__version__}")
print(f"PEFT: {peft.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability()
    print(f"GPU compute capability: {cc[0]}.{cc[1]}")
    try:
        import flash_attn
        print(f"flash_attn: {flash_attn.__version__}")
    except ImportError:
        print("flash_attn: not installed (will use sdpa)")
PY

DEFAULT_CONFIG="config_qwen_qlora_default.json"

# Run finetuning script with optional config override
if [ -f "$1" ]; then
    echo "Using config file: $1"
    python finetune_qwen_qlora.py "$1"
elif [ -f "$DEFAULT_CONFIG" ]; then
    echo "No config argument provided. Using default config: $DEFAULT_CONFIG"
    python finetune_qwen_qlora.py "$DEFAULT_CONFIG"
else
    echo "No config file found. Falling back to Python defaults."
    python finetune_qwen_qlora.py
fi

END_TS=$(date +%s)
END_HUMAN=$(date '+%Y-%m-%d %H:%M:%S')
ELAPSED_SEC=$((END_TS - START_TS))
ELAPSED_HMS=$(printf '%02d:%02d:%02d' $((ELAPSED_SEC/3600)) $(((ELAPSED_SEC%3600)/60)) $((ELAPSED_SEC%60)))

echo "========================================"
echo "Qwen2.5-VL QLoRA Finetuning Complete"
echo "End time: $END_HUMAN"
echo "Elapsed: $ELAPSED_HMS (${ELAPSED_SEC}s)"
echo "========================================"

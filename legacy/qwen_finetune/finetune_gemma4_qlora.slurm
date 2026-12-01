#!/bin/bash

#SBATCH --job-name=gemma4_qlora_finetune
#SBATCH --account=TEICHLAB-SL2-GPU
#SBATCH -p ampere
#SBATCH --time=36:00:00
#SBATCH --gres=gpu:3
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --output=logs/gemma4_qlora_finetune_%j.out
#SBATCH --error=logs/gemma4_qlora_finetune_%j.err
#SBATCH -D /home/yzy21/yy/space_agent

# Description: SLURM submission script for Gemma4 QLoRA finetuning on Xenium data

START_TS=$(date +%s)
START_HUMAN=$(date '+%Y-%m-%d %H:%M:%S')

echo "========================================"
echo "Starting Gemma4 QLoRA Finetuning"
echo "========================================"
echo "Start time: $START_HUMAN"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi -L)"
echo "========================================"

# Ensure logs directory exists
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
print("Preflight OK")
print(f"NumPy: {numpy.__version__}")
print(f"PyTorch: {torch.__version__}")
print(f"Transformers: {transformers.__version__}")
print(f"PEFT: {peft.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
PY

DEFAULT_CONFIG="config_qlora_default.json"

# Run finetuning script with optional config
if [ -f "$1" ]; then
    echo "Using config file: $1"
    python finetune_gemma4_qlora.py "$1"
elif [ -f "$DEFAULT_CONFIG" ]; then
    echo "No config argument provided. Using default config: $DEFAULT_CONFIG"
    python finetune_gemma4_qlora.py "$DEFAULT_CONFIG"
else
    echo "No config file provided. Falling back to Python defaults."
    python finetune_gemma4_qlora.py
fi

END_TS=$(date +%s)
END_HUMAN=$(date '+%Y-%m-%d %H:%M:%S')
ELAPSED_SEC=$((END_TS - START_TS))
ELAPSED_HMS=$(printf '%02d:%02d:%02d' $((ELAPSED_SEC/3600)) $(((ELAPSED_SEC%3600)/60)) $((ELAPSED_SEC%60)))

echo "========================================"
echo "Gemma4 QLoRA Finetuning Complete"
echo "End time: $END_HUMAN"
echo "Elapsed: $ELAPSED_HMS (${ELAPSED_SEC}s)"
echo "========================================"

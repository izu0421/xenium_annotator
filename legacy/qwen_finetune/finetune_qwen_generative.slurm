#!/bin/bash

#SBATCH --job-name=qwen_generative
#SBATCH --account=TEICHLAB-SL2-GPU
#SBATCH -p ampere
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/qwen_generative_%j.out
#SBATCH --error=logs/qwen_generative_%j.err
#SBATCH -D /home/yzy21/yy/space_agent

START_TS=$(date +%s)
START_HUMAN=$(date '+%Y-%m-%d %H:%M:%S')

echo "========================================"
echo "Qwen2.5-VL Generative QLoRA Finetuning"
echo "========================================"
echo "Start time: $START_HUMAN"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi -L)"
echo "========================================"

mkdir -p logs

source ~/.bashrc
micromamba activate gemma
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

echo "Python: $(which python)"

echo "Running import preflight..."
python - <<'PY'
import torch, transformers, peft
from transformers import Qwen2_5_VLForConditionalGeneration
print("Preflight OK")
print(f"PyTorch: {torch.__version__}")
print(f"Transformers: {transformers.__version__}")
print(f"PEFT: {peft.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability()
    print(f"GPU compute capability: {cc[0]}.{cc[1]}")
    try:
        import flash_attn; print(f"flash_attn: {flash_attn.__version__}")
    except ImportError:
        print("flash_attn: not available")
PY

python finetune_qwen_generative.py

END_TS=$(date +%s)
ELAPSED=$((END_TS - START_TS))
echo "========================================"
echo "Done. Elapsed: $(printf '%02d:%02d:%02d' $((ELAPSED/3600)) $(((ELAPSED%3600)/60)) $((ELAPSED%60)))"
echo "========================================"

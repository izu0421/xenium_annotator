#!/bin/bash

#SBATCH --job-name=compare_zeroshot_finetuned
#SBATCH --account=TEICHLAB-SL2-GPU
#SBATCH -p ampere
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/compare_zeroshot_finetuned_%j.out
#SBATCH --error=logs/compare_zeroshot_finetuned_%j.err
#SBATCH -D /home/yzy21/yy/space_agent

START_TS=$(date +%s)
START_HUMAN=$(date '+%Y-%m-%d %H:%M:%S')

echo "========================================"
echo "Starting Qwen2.5-VL zero-shot vs QLoRA comparison"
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

python compare_zeroshot_finetuned.py \
  --num-samples 100 \
  --checkpoint qwen_qlora_checkpoints/final \
  --cache-dir /home/yzy21/yy/huggingface

END_TS=$(date +%s)
END_HUMAN=$(date '+%Y-%m-%d %H:%M:%S')
ELAPSED_SEC=$((END_TS - START_TS))
ELAPSED_HMS=$(printf '%02d:%02d:%02d' $((ELAPSED_SEC/3600)) $(((ELAPSED_SEC%3600)/60)) $((ELAPSED_SEC%60)))

echo "========================================"
echo "Qwen2.5-VL comparison complete"
echo "End time: $END_HUMAN"
echo "Elapsed: $ELAPSED_HMS (${ELAPSED_SEC}s)"
echo "========================================"

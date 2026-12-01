#!/bin/bash
#SBATCH -p icelake-himem
#SBATCH -A TEICHLAB-SL2-CPU
#SBATCH --ntasks=8
#SBATCH -t 32:00:00
#SBATCH -J xenium_dl_dataset
#SBATCH -e logs/%x_%j.err
#SBATCH -o logs/%x_%j.out
#SBATCH -D /home/yzy21/yy/space_agent

source /home/yzy21/.bashrc

micromamba activate spatial

mkdir -p logs "$OUT_DIR"

echo "[$(date)] Starting Xenium DL dataset generation"

python generate_dl_dataset.py --dt-dir dt --out-dir dt_out/dl_dataset_v2 --pad-pct 0.1

echo "[$(date)] Done"

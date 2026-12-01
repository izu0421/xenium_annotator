#!/bin/bash

START_TS=$(date +%s)
START_HUMAN=$(date '+%Y-%m-%d %H:%M:%S')

echo "========================================"
echo "Gemma-4-31B Trace Generation"
echo "========================================"
echo "Start time: $START_HUMAN"
echo "GPU: $(nvidia-smi -L)"
echo "========================================"

mkdir -p logs dt_out
eval "$(micromamba shell hook --shell bash)"
micromamba activate transformers5
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

echo "Python: $(which python)"

python generate_traces_gemma4.py \
    --model-id "google/gemma-4-31b-it" \
    --cache-dir /home/yzy21/yy/huggingface \
    --dataset-root dt_out/dl_dataset \
    --master-sheet master_sheet.csv \
    --n-cells 10000 \
    --output dt_out/traces_10k.jsonl

END_TS=$(date +%s)
ELAPSED=$((END_TS - START_TS))
echo "========================================"
echo "Done. Elapsed: $(printf '%02d:%02d:%02d' $((ELAPSED/3600)) $(((ELAPSED%3600)/60)) $((ELAPSED%60)))"
echo "========================================"

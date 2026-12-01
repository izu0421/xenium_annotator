#!/usr/bin/env bash
# End-to-end jepa pipeline: smoke test, then full training + eval + export.
#
# Usage:
#   ./run.sh smoke      # quick sanity run on 512 cells
#   ./run.sh full       # full training run
#   ./run.sh eval       # evaluate the best checkpoint
#   ./run.sh embed      # export aligned per-cell embeddings
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

ENV=jepa
GPU="${GPU:-0}"
RUN="micromamba run -n ${ENV}"
export CUDA_VISIBLE_DEVICES="${GPU}"

MODE="${1:-smoke}"

case "$MODE" in
  smoke)
    echo "== data sanity =="
    $RUN python data.py
    echo "== smoke train (512 cells, 2 epochs) =="
    $RUN python train.py --max-cells 512 --epochs 2 --batch-size 16 --num-workers 4
    echo "== smoke eval =="
    $RUN python eval.py --num-workers 4
    ;;
  full)
    echo "== full train =="
    $RUN python train.py --num-workers 8
    echo "== eval =="
    $RUN python eval.py --num-workers 8
    echo "== export embeddings =="
    $RUN python embed.py --split all --num-workers 8
    ;;
  eval)
    $RUN python eval.py --num-workers 8
    ;;
  embed)
    $RUN python embed.py --split all --num-workers 8
    ;;
  *)
    echo "unknown mode: $MODE (use: smoke | full | eval | embed)" >&2
    exit 1
    ;;
esac

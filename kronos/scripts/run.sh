#!/usr/bin/env bash
# kronos-jepa pipeline: embed (once) -> smoke/full train -> eval -> export
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-python}"
MODE="${1:-smoke}"

case "$MODE" in
  embed)
    echo "=== 1/2 KRONOS stain embeddings ==="
    $PY embed_kronos.py
    echo "=== 2/2 scVI GEX embeddings ==="
    $PY embed_scvi.py
    ;;
  smoke)
    echo "=== smoke: verify config + tiny train ==="
    $PY config.py
    $PY train.py --max-cells 512 --epochs 3 --batch-size 128
    $PY eval.py --ckpt last.pt --max-pairs 2000
    ;;
  full)
    echo "=== full: train -> eval -> export ==="
    $PY train.py
    $PY eval.py
    $PY export.py --split all
    ;;
  *)
    echo "usage: ./run.sh [embed|smoke|full]" >&2
    exit 1
    ;;
esac
echo "DONE ($MODE)"

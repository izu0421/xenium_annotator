#!/usr/bin/env bash
# aaran — convenience runner.  Run from the repo root (/home/yzy21/yy).
#
#   ./aaran/run.sh smoke    # quick test: 3 channels, Gemma GMM agent, capped cells
#   ./aaran/run.sh full     # full slide, Gemma decides GMM background peaks
#   ./aaran/run.sh claude   # full slide using Claude (needs ANTHROPIC_API_KEY)
set -euo pipefail

MODE="${1:-smoke}"
ENV=gemma
PY="micromamba run -n ${ENV} python -m aaran.pipeline"

case "$MODE" in
  smoke)
    $PY --out-dir aaran/out_smoke --max-cells 3000 \
        --channels CD8A CD3E CD20 --per-channel-umap
    ;;
  full)
    $PY --out-dir aaran/out
    ;;
  claude)
    : "${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY}"
    $PY --out-dir aaran/out_claude \
        --vlm-model claude-opus-4-5 --claude-api-key "$ANTHROPIC_API_KEY"
    ;;
  *)
    echo "usage: $0 {smoke|full|claude}" >&2; exit 1 ;;
esac

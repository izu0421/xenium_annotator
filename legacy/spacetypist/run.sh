#!/usr/bin/env bash
# Run the spacetypist pipeline with Gemma (default) or Claude, then generate a report.
#
# Usage:
#   bash spacetypist/run.sh                              # full run with Gemma (GPU 0, resolution 1.0)
#   USE_CLAUDE=1 bash spacetypist/run.sh                 # use Claude Fable 5 instead of Gemma
#   CUDA_VISIBLE_DEVICES=1 bash spacetypist/run.sh       # use GPU 1
#   bash spacetypist/run.sh --leiden-resolution 2.0      # more clusters (default: 1.0)
#   bash spacetypist/run.sh --max-cells 300              # limit cells
#   bash spacetypist/run.sh --channels CD8A CD4          # specific channels only
#
# Outputs (in OUT_DIR):
#   signal_noise_matrix.csv   cell × channel SIGNAL/NOISE matrix  ← main output
#   results.csv               long-format with reasoning + UMAP coords
#   report.html               visual report
#
# Extra args are forwarded to the pipeline (except --vlm-model which is set below).
set -euo pipefail

# ── Model ─────────────────────────────────────────────────────────────────────
GEMMA_MODEL="google/gemma-4-31b-it"
CLAUDE_MODEL="claude-opus-4-8"

# Set USE_CLAUDE=1 to use Claude instead of Gemma.
USE_CLAUDE="${USE_CLAUDE:-0}"

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"

MASTER_SHEET="$ROOT/space_agent/dt_out/dl_dataset/master_sheet.csv"
DATASET_ROOT="$ROOT/space_agent/dt_out/dl_dataset"

if [[ "$USE_CLAUDE" == "1" ]]; then
    OUT_DIR="$ROOT/spacetypist_out/claude"
    ENV="gemma"   # Claude runs via the Anthropic API — no local GPU needed
    VLM_MODEL="$CLAUDE_MODEL"
    if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
        echo "ERROR: ANTHROPIC_API_KEY is not set. Export it before running with USE_CLAUDE=1."
        exit 1
    fi
else
    OUT_DIR="$ROOT/spacetypist_out/gemma"
    ENV="gemma"
    VLM_MODEL="$GEMMA_MODEL"
fi

mkdir -p "$OUT_DIR"

# ── Pipeline args ─────────────────────────────────────────────────────────────
ARGS=(
    --master-sheet  "$MASTER_SHEET"
    --dataset-root  "$DATASET_ROOT"
    --out-dir       "$OUT_DIR"
    --vlm-model     "$VLM_MODEL"
    --n-reps        3
    "$@"
)

if [[ "$USE_CLAUDE" == "1" ]]; then
    ARGS+=(--claude-api-key "$ANTHROPIC_API_KEY")
fi

echo "Using model: $VLM_MODEL  →  $OUT_DIR"

# ── Run all stages ────────────────────────────────────────────────────────────
for STAGE in embed cluster select vlm propagate; do
    echo ""
    echo "============================================"
    echo " Stage: $STAGE"
    echo "============================================"
    micromamba run -n "$ENV" python -m spacetypist.pipeline \
        "${ARGS[@]}" \
        --stage "$STAGE"
done

# ── Report ────────────────────────────────────────────────────────────────────
echo ""
echo "--- generating report ---"
micromamba run -n "$ENV" python -m spacetypist.generate_figures \
    --out-dir "$OUT_DIR" \
    --root    "$ROOT"

echo ""
echo "Done."
echo "  matrix : $OUT_DIR/signal_noise_matrix.csv"
echo "  results: $OUT_DIR/results.csv"
echo "  report : $OUT_DIR/report.html"

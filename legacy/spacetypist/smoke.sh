#!/usr/bin/env bash
# Smoke test: run embed/cluster/select on a small subset, then call BOTH
# Gemma and Claude on the SAME clusters and print a side-by-side comparison.
#
# Usage:
#   bash spacetypist/smoke.sh                        # 50 cells, 3 clusters compared
#   bash spacetypist/smoke.sh --max-cells 100        # bigger subset
#   bash spacetypist/smoke.sh --smoke-n 5            # compare 5 clusters instead of 3
#   bash spacetypist/smoke.sh --channels CD8A CD4    # specific channels only
#
# Extra args are forwarded to the pipeline.
set -euo pipefail

# ── API key ───────────────────────────────────────────────────────────────────
CLAUDE_API_KEY="<REDACTED: use $ANTHROPIC_API_KEY>"
CLAUDE_MODEL="claude-opus-4-8"
GEMMA_MODEL="google/gemma-4-31b-it"

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"

MASTER_SHEET="$ROOT/space_agent/dt_out/dl_dataset/master_sheet.csv"
DATASET_ROOT="$ROOT/space_agent/dt_out/dl_dataset"
SMOKE_OUT="$ROOT/spacetypist_out/smoke"
ENV="gemma"

mkdir -p "$SMOKE_OUT"

# Always start fresh — wipe any cached parquets from a previous smoke run so
# --channels / --max-cells filters are actually honoured.
find "$SMOKE_OUT" -maxdepth 1 -name "*.parquet" -delete 2>/dev/null || true

# ── Default overrides (can be superseded by extra args) ───────────────────────
MAX_CELLS=50
SMOKE_N=3

# Parse out --max-cells and --smoke-n from extra args so we can set sensible
# defaults while still letting the caller override them.
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --max-cells)  MAX_CELLS="$2";  shift 2 ;;
        --smoke-n)    SMOKE_N="$2";    shift 2 ;;
        *)            EXTRA_ARGS+=("$1"); shift ;;
    esac
done

COMMON_ARGS=(
    --master-sheet  "$MASTER_SHEET"
    --dataset-root  "$DATASET_ROOT"
    --out-dir       "$SMOKE_OUT"
    --n-reps        3
    --max-cells     "$MAX_CELLS"
    "${EXTRA_ARGS[@]}"
)

# ── Stage 1-3: embed / cluster / select ───────────────────────────────────────
echo "============================================"
echo " Smoke: embed / cluster / select"
echo " max-cells : $MAX_CELLS"
echo " out-dir   : $SMOKE_OUT"
echo "============================================"

for STAGE in embed cluster select; do
    micromamba run -n "$ENV" python -m spacetypist.pipeline \
        "${COMMON_ARGS[@]}" \
        --stage "$STAGE"
done

# ── Stage smoke: Gemma vs Claude on the same clusters ─────────────────────────
echo ""
echo "============================================"
echo " Smoke compare: Gemma vs Claude"
echo " clusters compared : $SMOKE_N"
echo "============================================"

micromamba run -n "$ENV" python -m spacetypist.pipeline \
    "${COMMON_ARGS[@]}"              \
    --stage          smoke           \
    --vlm-model      "$GEMMA_MODEL"  \
    --claude-model   "$CLAUDE_MODEL" \
    --claude-api-key "$CLAUDE_API_KEY" \
    --smoke-n        "$SMOKE_N"

echo ""
echo "--- generating report ---"

micromamba run -n "$ENV" python -m spacetypist.generate_figures \
    --out-dir "$SMOKE_OUT" \
    --root    "$ROOT"

echo ""
echo "--- done ---"
echo "  comparison : $SMOKE_OUT/smoke_compare.parquet"
echo "  report     : $SMOKE_OUT/report.html"

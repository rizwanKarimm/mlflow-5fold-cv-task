#!/usr/bin/env bash
set -e

echo "=== Running Shell Tests ==="

WORKDIR="$(pwd)/workspace"
OUTPUT_DIR="$WORKDIR/output"

# Check workspace exists
if [ ! -d "$WORKDIR" ]; then
    echo "❌ Workspace not found!"
    exit 1
fi

# Check output directory
if [ ! -d "$OUTPUT_DIR" ]; then
    echo "❌ Output directory not found!"
    exit 1
fi

# Check leaderboard.csv
if [ ! -f "$OUTPUT_DIR/leaderboard.csv" ]; then
    echo "❌ leaderboard.csv missing!"
    exit 1
fi

# Check at least one model file
MODEL_FILES=$(ls $OUTPUT_DIR/model_*.pkl 2>/dev/null || true)
if [ -z "$MODEL_FILES" ]; then
    echo "❌ Model files missing!"
    exit 1
fi

# Check at least one plot file
PLOT_FILES=$(ls $OUTPUT_DIR/cm_*.png 2>/dev/null || true)
if [ -z "$PLOT_FILES" ]; then
    echo "❌ Confusion matrix plots missing!"
    exit 1
fi

PLOT_FILES_PR=$(ls $OUTPUT_DIR/pr_*.png 2>/dev/null || true)
if [ -z "$PLOT_FILES_PR" ]; then
    echo "❌ PR curve plots missing!"
    exit 1
fi

echo "✅ All shell tests passed!"

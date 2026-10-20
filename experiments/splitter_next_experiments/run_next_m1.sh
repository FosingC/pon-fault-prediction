#!/usr/bin/env bash
set -euo pipefail
# Explicit modes: screen (default), leads, month. Repeating resumes checkpoints.
MODE="${1:-screen}"
PYTHON="${PYTHON:-python3}"
SOURCE_RUN="${SOURCE_RUN:-run_splitter_model_validation_v1}"
LEGACY_DIR="${LEGACY_DIR:-splitter_model_validation}"
OUTPUT="${OUTPUT:-run_splitter_next_m1_v1}"
WORKERS="${WORKERS:-2}"
case "$MODE" in
  screen|leads|month) ;;
  *) printf '%s\n' 'Usage: bash splitter_next_experiments/run_next_m1.sh [screen|leads|month]' >&2; exit 2 ;;
esac
"$PYTHON" -B splitter_next_experiments/run_next_experiments.py prepare-mlp --source-run "$SOURCE_RUN" --legacy-dir "$LEGACY_DIR" --output "$OUTPUT"
"$PYTHON" -B splitter_next_experiments/run_next_experiments.py fit-mlp --output "$OUTPUT"
"$PYTHON" -B splitter_next_experiments/run_next_experiments.py verify-models --output "$OUTPUT"
"$PYTHON" -B splitter_next_experiments/run_next_experiments.py score-events --output "$OUTPUT" --workers "$WORKERS" --limit-anchors 2
"$PYTHON" -B splitter_next_experiments/run_next_experiments.py check-controls --output "$OUTPUT"
"$PYTHON" -B splitter_next_experiments/run_next_experiments.py score-events --output "$OUTPUT" --workers "$WORKERS"
if [[ "$MODE" == leads || "$MODE" == month ]]; then
  "$PYTHON" -B splitter_next_experiments/run_next_experiments.py score-leads --output "$OUTPUT" --workers "$WORKERS"
fi
if [[ "$MODE" == month ]]; then
  "$PYTHON" -B splitter_next_experiments/run_next_experiments.py replay --output "$OUTPUT" --workers "$WORKERS"
  "$PYTHON" -B splitter_next_experiments/run_next_experiments.py alert-policy --source-run "$OUTPUT" --output "${OUTPUT}_policy" --models selected_preaug,same_samples_c_0p001,s3_counter_lr_preaug,s3_mlp_preaug
  "$PYTHON" -B splitter_next_experiments/run_next_experiments.py collect --output "${OUTPUT}_policy"
fi
"$PYTHON" -B splitter_next_experiments/run_next_experiments.py collect --output "$OUTPUT"

#!/usr/bin/env bash
set -euo pipefail
# Run from full_network_reverse_relation_store_bundle, using the original environment.
PYTHON="${PYTHON:-python3}"
SOURCE_RUN="${SOURCE_RUN:-run_splitter_model_validation_v1}"
AUDIT_OUTPUT="${AUDIT_OUTPUT:-run_splitter_next_d1_v1}"
POLICY_OUTPUT="${POLICY_OUTPUT:-run_splitter_next_a1_v1}"
"$PYTHON" -B splitter_next_experiments/run_next_experiments.py audit-data --source-run "$SOURCE_RUN" --output "$AUDIT_OUTPUT"
"$PYTHON" -B splitter_next_experiments/run_next_experiments.py alert-policy --source-run "$SOURCE_RUN" --output "$POLICY_OUTPUT"
"$PYTHON" -B splitter_next_experiments/run_next_experiments.py collect --output "$AUDIT_OUTPUT"
"$PYTHON" -B splitter_next_experiments/run_next_experiments.py collect --output "$POLICY_OUTPUT"

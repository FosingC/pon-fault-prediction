#!/usr/bin/env bash
set -euo pipefail
# Run from the existing project bundle root. Inputs are never modified.
python3 -B splitter_feature_contract_experiment/run_feature_contract.py screen "$@"

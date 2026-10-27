#!/usr/bin/env bash
set -euo pipefail
# This step verifies the frozen selection and uses August only for confirmation.
python3 -B splitter_feature_contract_experiment/run_feature_contract.py confirm "$@"

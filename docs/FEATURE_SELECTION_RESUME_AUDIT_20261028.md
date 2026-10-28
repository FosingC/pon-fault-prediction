# Feature selection resume audit — 2026-10-28

## Finding and scope

The frozen v1.1 experiment has a repeat-selection defect. In
`experiments/splitter_feature_contract_experiment/contract_replay.py`,
`selection_report.totals()` returns tuples. The gate `results` and `baseline`
store those tuples. The first `select()` writes the report and its seal correctly.
JSON converts tuples to lists. A subsequent `select()` directly compares the
JSON-loaded dictionary with the recomputed dictionary containing tuples and raises
`Selection inputs changed; preserve existing result`, even for identical inputs.

This explains a reproducible false positive; the server's actual inputs have not
been inspected. A failed equality comparison alone does not establish whether
server evidence is unchanged. The previous recommendation to rerun `select` was
incorrect for this frozen implementation.

## Safe current-run procedure

Use the existing read-only `load_selection()` function. It already performs the
JSON-canonical comparison and is the same function invoked by `confirm`. It checks
the raw report seal, frozen contract, evidence/audit hashes, current score/model
provenance, primary window/checkpoint validity, and recomputed selection.

From the existing Linux project root, without updating installed Python files:

```bash
python3 -B - <<'PY'
import json
import sys
sys.path.insert(0, "splitter_feature_contract_experiment")
from contract_replay import load_selection
selection = load_selection("run_feature_contract_v1")
print("[selection verified]", json.dumps(selection["choices"], ensure_ascii=False))
PY
```

Only after `[selection verified]` appears without a traceback:

```bash
nohup python3 -B splitter_feature_contract_experiment/run_feature_contract.py confirm --output run_feature_contract_v1 --workers 2 > run_feature_contract_confirm.txt 2>&1 &
```

No training, scoring, or selection evidence must be regenerated to fix this type
comparison. Do not delete selection/contract files, regenerate their seals, or
edit frozen runtime code. If validation fails, preserve the output and collect:

```bash
python3 -B splitter_feature_contract_experiment/run_feature_contract.py collect --output run_feature_contract_v1
```

Review the generated ZIP and full validation traceback before further action.

Do not rerun `screen` as a remedy: it regenerates score summaries and gzip
exports. Gzip headers may change bytes even when scores are identical, changing
export/audit hashes and creating a separate evidence-provenance problem.

## Confirmation acceptance

Successful process exit alone does not establish full replay completeness.
Missing windows are recorded and may leave audits incomplete without raising.
Review the latest preaug events/leads/month score audits, expected versus committed
anchors, and the window ledger. A full August month grid contains 2,976 anchors;
any unavailable windows remain explicit and cannot count as evaluated normal
objects. August remains development confirmation, not independent testing.

## Validation evidence

Command (local environment, synthetic fixtures):

```bash
/Users/fosingchan/Downloads/pon_dependency_upgrade_20261018/.venv-core/bin/python -B -m unittest discover -s tests -p 'test_feature_selection_resume.py' -v
```

10 tests passed. The tests exercise the original selection/report/seal code and
mock external training context and score I/O. They confirm:

- The first selection succeeds; repeating select fails from tuple/list equality.
- The existing loader accepts unchanged evidence and writes no output bytes.
- Changed report seal, metrics bytes, audit bytes, contract, or recomputed
  selection are rejected.
- The actual metrics reader still rejects missing windows/checkpoints.
- `confirm` verifies the frozen selection before invoking fitting.

All 42 existing Python files in the feature, next and followup experiment
directories retain their pre-audit SHA256 values. Runtime code, selection rules,
model packages and frozen contracts were not edited. No server experiment was
run; no claims are made about model performance or the server evidence state.

## Future-version correction

For a separately versioned future experiment, replace raw Python dictionary
equality in `select()` with the canonical comparison already used by
`load_selection()`, and add a successful first-select/repeated-select/confirm
round-trip test. Retain all evidence-hash and seal checks. Do not apply that
runtime change to the installed code of the current frozen run.

# A2 causal budget replay

`budget_a2.py` streams a frozen month-long Top-50 replay and evaluates alert
dispatch under independent daily budgets. It does not score models or use
future slots to reorder candidates.

## Interpretation

- Each `B` is a per-model, per-layer daily cap. S2 and S3 each receive `B`, so
  a model with both layers has a combined daily capacity of `2B`. Models and
  Top-K values are separate experiments and never share capacity.
- `budgets=(20, 50, 100, 200)` are sensitivity points, not selected deployment
  limits. `None` or `"unlimited"` requests the uncapped baseline; zero is
  rejected. The single-point and two-consecutive policies both have an
  uncapped version.
- `single` confirms at the first point of an episode. `two_consecutive`
  confirms at the second adjacent scored 15-minute point only. A missing or
  incomplete group breaks continuity.
- The optional 60/120-minute cooldowns apply to the same object within one
  model/layer/K/policy experiment. The timer starts at the last actual send and
  persists across midnight. A cooldown- or budget-suppressed candidate is
  logged, not queued, and cannot be retried later in that episode.
- Simultaneous candidates are ordered within each independent model/layer/K/
  policy/budget cell by frozen rank and then object ID. A daily budget resets at
  the date boundary in the source's timezone-naive `decision_time` values.
- Actual event coverage uses only sends in `[OM - 6 hours, OM)` that are also
  at or before strict-primary time. `sent_active_*` is a separate measure of a
  sent target remaining in that same episode during the event window. Raw
  `raw_nearest_*` values are copied from the source event metrics. Unlabeled
  sends remain workload; they are not classified as false positives.
- Formal-source and calendar event cohorts remain separate (`formal84` and
  `calendar85` for the M1 review bundle). Missing mappings remain unavailable,
  and any incomplete replay suppresses actual coverage rates while retaining
  workload counts.

## API and outputs

The callable API is:

```python
run_policy(source_run, output, month="202608",
           models=("selected_preaug", "s3_mlp_preaug"),
           budgets=(20, 50, 100, 200), cooldowns=(0, 60, 120),
           top_k=(10, 20, 50), token="refit")
```

`source_run` may be a review ZIP or replay directory supported by
`followup_common.SourceFiles`. The run validates pointer/contract/audit
signatures, model hashes, the complete anchor schedule, ranking groups,
formal and calendar event tables, target mappings, and frozen input digests.
It supports `splitter_validation_streaming_v1`, `splitter_next_score_v1`, and
`splitter_followup_score_v1`; any other score schema is rejected.

The output directory is immutable for a given input/configuration contract
and guarded by the shared writer lock. It contains `input_contract.json`,
`budget_audit.json`, `budget_summary.csv`, `daily_workload.csv`,
`event_metrics.csv`, `paired_event_changes.csv`, `alert_decisions.csv.gz`, and
`sent_alerts.csv.gz`. Decision logs include both sent and suppressed
confirmation candidates; the sent-alert file contains only actual sends.

## Verification

Run the focused tests with:

```sh
python -m unittest -v splitter_followup_experiments.test_budget_a2
```

An initial full-grid run established source completeness. A subsequent review
found and fixed the `either` workload aggregation; its earlier summary is not
the final acceptance result. After that correction, the final focused real
run used both models, K=50, unlimited/B20 budgets and 0/60/120-minute
cooldowns. It completed 2,976/2,976 anchors and 32,736/32,736 model-stage
slots, streamed 3,273,600 ranking rows, retained 84 formal and 85 calendar
events, and reported no partial reasons.

The unlimited single/two-point controls agree with the old policy on all
1,008 formal event/model/stage/policy keys and all 248 S2/S3 daily workload
cells. At K50, unlimited single-episode sends cover 38/84 events for the old
champion and 39/84 for the MLP combination; these are 6-hour-window actual
sends, not the nearest-board 36/84 and 37/84 metrics. With B20 per layer/day,
both single-point models cover only 1/84; two-point models cover 0/84. The
early chronological capacity limit therefore cannot be adopted as an
unqualified coverage improvement. No deployment budget is selected here.

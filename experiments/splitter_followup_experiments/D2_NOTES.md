# D2 audit and availability diagnostics

`splitter_followup_experiments.signal_d2.run_audit(...)` implements D2 without
changing the frozen source run, topology, event labels, or model package. The
root-owned CLI can wrap this API.

Export mode accepts either a review ZIP or a run directory. It resolves
`refit_YYYYMM_latest.json` first and falls back to `m1_month_latest.json`, then
checks the score contract/audit/pointer signatures and model hashes when the
export provides them. It accepts the M1 `splitter_next_score_v1` and the M2
`splitter_followup_score_v1` schemas. Model names come from the score contract;
baseline, counter-LR, MLP, and HistGB roles use explicit `model_roles` when
present and otherwise recognized aliases/prefixes. Unrecognized models remain
in the ledger as `other`. The LR/MLP comparison export contains both the frozen
selected availability-LR champion versus the primary MLP and the distinct
counter-LR versus the primary MLP when those roles are available.

Export files include:

- `source_event_model_audit.csv`: all source OMs for every model, with separate
  calendar and formal classifications. August remains 85 calendar / 84 formal.
- `target_rank_ledger.csv.gz` and `target_rank_bucket_counts.csv`: primary
  target identities, raw source OM fields, per-model ranks and 51–100,
  101–500, and over-500 buckets.
- `model_new_lost_events.csv`, `lr_mlp_complementarity.csv`, and its summary:
  event-level changes against the selected model and S3 LR/MLP target pairing.
- `identity_repair_template.csv`: current target IDs (when known), plus blank
  `proposed_new_id` and `evidence` fields and `待人工核查` status. It does not
  infer or apply an identity correction.
- `d2_input_contract.json` and `d2_audit.json`: input hashes, immutable rules,
  denominators, model labels, and classification counts.

Each model is classified from its own `event_metrics` rows. The code parses
string booleans strictly, checks Top-50 hit flags against primary target ranks,
and keeps boundary events outside the formal denominator. Missing anchors take
precedence over zero observation counts; no observation is only assigned when
the target rows were scored and observation counts are complete.
For an S3-only diagnostic model, a source event mapped only to S2 is labeled
`not_applicable_stage`, not `unresolved`. Each event/model row records supported
and source-mapped stages, so a missing model layer is not mistaken for a
topology failure. The source event remains in the full ledger.

Server mode is enabled when `source_run`, `legacy_dir`, and `m1_run` are passed.
It loads `runtime_bridge.server_context` before creating output, then protects
the output path against the validation run, M1/legacy inputs, the distinct
`original["source"]` tree and its raw cache, and the run-local overlay/cache
roots. It uses `runtime_bridge.feature_rows`, with up to four
threads over distinct anchors. It evaluates every formal mapped target unless
`limit_events` is set. The curve contains 15-minute decisions from the first
quarter-hour at/after OM time minus six hours through the strictly pre-OM
decision anchor. At each anchor, target and stable-hash sampled, same-stage /
same-PON unlabelled background objects are read together; background selection
does not inspect model scores and excludes mapped OM targets within a fixed
24-hour same-PON neighborhood. `limit_events` selects the first N formal events
that actually have mapped targets; unmapped formal events remain in the audit.
Server scoring currently accepts only M1 review exports and refuses to proceed
unless the fitted model SHA matches a model hash in the frozen score contract.
The fitted `classes_` metadata determines the positive-class-1 probability
column. The input contract, server contract, checkpoints, and final outputs are
written under one output writer lock for the whole run.

Server outputs include `d2_server_window_audit.csv`, a target/control link
table, `d2_cohort_features.csv.gz` with the original feature rows and cohort
scores, `d2_availability_curve_summary.csv.gz`, a feature manifest, and a
target member table with cache indices and key values where available. Feature
values are kept as returned, including negative counter deviations. Missing
windows remain explicit with no synthetic feature values. Cohort scores have
no cohort rank; `full_network_rank` is joined from the frozen source
`target_trajectories.csv.gz` for target rows only. Per-anchor files under
`checkpoints/` are resumable only when the run signature, cache stamps, and
file hash still match.

The server integration test uses synthetic cache/model adapters but executes
the production `run_audit` path through mapping, feature-row grouping, scoring,
checkpointing, and curve-summary writing. It is not evidence that the local
real server cache or fitted weights were available or executed.

The local read-only review ZIP
`/Users/fosingchan/Downloads/run_splitter_next_m1_v1_review.zip` completed
export mode. It reproduced the M1 reference classification for
`selected_preaug` (36 hit, 21 observed missed, 20 unresolved, 7 no observation)
and independently recalculated `s3_mlp_preaug` (37 hit, 20 observed missed,
20 unresolved, 7 no observation) among the 84 formal events. This is a
development review result. Local raw cache and model weights were unavailable,
so server feature extraction and risk scoring have not been run here.

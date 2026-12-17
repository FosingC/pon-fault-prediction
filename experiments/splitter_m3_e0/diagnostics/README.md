# Cache visibility diagnostic

This read-only utility checks where observations are lost between a daily
telemetry cache, a frozen ONU-to-splitter topology join, and the RX support
rules used by a rolling experiment. It does not call an API, read raw files,
fit a model, or modify an existing cache.

## Inputs

Provide four paths explicitly so that the script does not assume a server
layout.

* `--review` is the review ZIP. It must contain `manifest.json`, window files,
  target links, and day checks.
* `--cache8` is the verified cache root. It must contain a `days/` directory
  with one compressed daily cache per date listed in the review.
* `--topology` is the topology snapshot accepted by the project input reader.
* `--repo` is the project checkout containing
  `experiments/splitter_m3_e0/e0_inputs.py`.

The output directory must be new or empty. Existing files are never replaced.

```bash
python3 -I -B audit_m3_cache.py \
  --review /path/to/review.zip \
  --cache8 /path/to/cache \
  --topology /path/to/topology.zip \
  --repo /path/to/project \
  --output /path/to/new/diagnostic_output
```

The program verifies the ZIP manifest, validates each date and 15-minute grid,
checks duplicate ONU-slot identities, compares rows before and after the
topology join, and counts finite RX observations. It never fills a missing slot
with zero. The generated ZIP is written inside the requested output directory.

## Output files

* `audit.json` records input fingerprints, the scope sizes discovered at run
  time, and the purpose of the calculation.
* `daily_pon.csv` compares source, joined, and finite-RX slots per day and PON.
* `pon_summary.csv` aggregates those counts across the review period.
* `target_support.csv` reports member support and the first failed condition
  for each linked target.
* `event_support.csv` aggregates target support by event.
* `candidate_support.csv` reports the number of candidates meeting each daily
  threshold.

The diagnostic is observational. A lower threshold can show sensitivity to
missing data, but it does not create a new model score or a prediction hit.

## Tests

The unit tests use synthetic data only and do not require any project data.

```bash
python3 -B test_cache.py
```

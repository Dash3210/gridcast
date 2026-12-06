# Model card

**Status: Production `lgbm-v3` serving via FastAPI container (ADR-035 & ADR-036), accuracy gate PASS (`22.198 <= 43.3379`, closing `74.97%` of the persistence-to-operator gap), multi-model live scoreboard active.** LightGBM regressor (`lgb.train`, 300 trees) trained natively on **39 issue-time-safe features** (adding 3h-fresh 8-fuel generation mix including `imports` and `hydro` + 24h mix deltas + 3-hub Open-Meteo 100m Wind & Solar NWP forecasts per ADR-036; temperature features remain dropped per ADR-018), evaluated against three baselines (issue-anchored persistence, seasonal-naive, and published NESO forecast) across 15 fixed rolling origins (`2026-09-04 23:00 UTC` to `2026-10-31 00:00 UTC`, covering local issue dates `2026-09-05` to `2026-10-31`).

## What is serving today

`lgbm-v3` is the live prediction model served by the containerised FastAPI service (`gridcast.serve:app`, exposing `/forecast`, `/health`, `/ready`, `/model`, `/metrics`, and `/reload`). In the nightly public scoreboard (`.github/workflows/nightly.yml`), `gridcast forecast` issues **both** `lgbm-v3` and the flat `persistence-v0` baseline (`persistence-v0` has run continuously since `2026-11-02`; all `1,720` historical `lgbm-v2` live rows remain preserved in `data/scoreboard/scores.csv`) alongside live forward NESO `/fw48h` snapshots (`ADR-035`):

```
forecast_persistence(issue, h) = actual at (issue_time - ACTUAL_AVAILABILITY_LAG)     for h in 1..96
```

`persistence-v0` is deliberately weak and exists so the public record carries a continuous baseline from day one; every score row records `model_version`, so `lgbm-v3` (and historical `lgbm-v2`) appends alongside it rather than rewriting history.

## Inputs

- **Target**: realised half-hourly carbon intensity for GB, in gCO2/kWh.
- **Issue cadence**: one issue per day at 00:00 Europe/London (23:00Z in BST, 00:00Z in GMT).
- **Horizon**: 1–96 half-hours ahead, as an absolute offset from the issue instant, so DST changes the
  calendar day's length but never the horizon count.

| feature group | definition | availability |
|---|---|---|
| recent level | actual at `issue − 3h` | the 3-hour allowance is conservative, see below |
| lags | actual at `issue − 24h`, `−48h`, `−168h` | always available |
| rolling | mean and std over 3h, 24h, 168h ending at `issue − 3h` | always available |
| calendar | hour, weekday, month, weekend, UK bank holiday, cyclical encodings of the target period | deterministic |
| generation mix (fresh 3h) | 8 fuel shares (`wind`, `solar`, `gas`, `coal`, `nuclear`, `biomass`, `imports`, `hydro`) at `issue − 3h` + 24h deltas (`wind`, `gas`, `imports`) | published before cutoff |
| 3-hub Wind (100m) & Solar NWP | Open-Meteo `wind_speed_100m` + `shortwave_radiation` across Scotland (`57.15,-2.10`), North Sea/Humber (`53.75,0.10`), South England (`51.20,-1.10`) + GB means (`previous_day1` for `h<=48`, `previous_day2` for `h>48`; live forward run for serving) | issue-time forecast only (no reanalysis) |

**Availability allowance: three hours.** Chosen 2026-11-02. Observed on 2026-11-01 that settlement
periods ending at 20:00Z were still null at 20:11Z, and earlier that evening periods were still null
40 minutes after they ended. NESO does not publish actuals instantly, so a feature that reads the last
half hour before issue is correct by timestamp but unavailable in production. The value is conservative
pending measurement: `first_seen_at` now records when each actual first appeared, and the allowance is
tightened from that distribution once enough nights have accumulated.

**Weather features dropped (ADR-018):**
Weather features (`temperature`, `temperature_24h_mean`, `temperature_24h_min`) were dropped by a pre-registered decision rule in ADR-018. At inference the targets are in the future, and previous-runs has no future values, producing an irreconcilable train/serve lead distribution mismatch. An empirical ablation on the frozen 15-origin split (frozen fixture v1, sha256 205222ce9b109e9ff28f663bef979c9c6d6d6be7c5c8e6ea7086b6067e40e7d4, archive commit 3617143, window 2026-09-05 to 2026-11-01, 15 origins) demonstrated that removing weather features changed aggregate GATE_VALUE by only +0.086 gCO2/kWh (+0.22%) and long-horizon (h >= 48) error by +0.328 gCO2/kWh (+0.86%), satisfying both pre-registered drop criteria. Across horizon bands, each horizon has 15 origins; the +11-15% and -6.4% differences are consistent with sampling noise at that sample size rather than evidence of horizon dependence, and answering that question requires more origins, not more analysis of these 15. The decision was a pre-registered mean test.

## Service Metadata (GET /model contract)

The prediction service exposes `GET /model`, returning the following computed metadata describing the loaded model artifact:

- **Model Version**: `lgbm-v3`
- **Artifact SHA-256**: `3ae480fee47ccfdbbb6798c338f113b494013e4cdcd6962d0a05e4176ee1d556`
- **Interval Artifact SHA-256**: `d19cc165336d13b01f3eedf7fdd94a6dd84da43b228d0938d9a3278c4f4e221b`
- **Training Window**: `2024-11-08` to `2026-11-30` (753 issue dates, 00:00 Europe/London daily)
- **Feature Count**: 39 declared features

### Prediction Intervals (Empirical Residual Quantiles)

The model has no native interval. Prediction intervals are generated using per-horizon empirical residual quantiles from the **validation split only** (`2026-06-05` to `2026-08-30`), 10th and 90th percentiles, written to `data/models/interval_v3.json`.

- **Calibration method**: For each horizon $h \in [1, 96]$, calculate empirical residual $r = y - \hat{y}$ on the validation split. Let $q_{10}(h) = \text{quantile}_{0.10}(r)$ and $q_{90}(h) = \text{quantile}_{0.90}(r)$.
- **Interval construction**: `lower = pred + q10(h)`, `upper = pred + q90(h)`.
- **Bracketing invariant**: By construction, $q_{10}(h) \le 0 \le q_{90}(h)$ guarantees that `lower <= value <= upper` and `value >= 0` for every horizon. All 96 horizons satisfy this natively without widening. `lower >= 0` is not asserted or clamped, as long-horizon lower bounds can legitimately be negative after refreeze. Interval width does not strictly increase with horizon (measured on `interval_v3.json`: 39 of 95 steps are non-monotonic, far/near mean ratio is 1.13x; direction recorded, magnitude not asserted).
- **Empirical validation coverage**: The empirical coverage of these bands on the validation split is **79.31%** (6,624 of 8,352 points covered), and **80.49%** (1,159 of 1,440 points covered) on the held-out frozen test split (`frozen_split_v3.parquet`).
- **Caveat & Calibration Notice**: 87 summer samples per horizon understate winter volatility; calibration is descriptive, not a guarantee.
- **Fixture Isolation**: Quantiles are calibrated strictly on the validation split (`2026-06-05` to `2026-08-30`) and never on `data/eval`, preventing evaluation test data leakage into served predictions.

### Serving Endpoints (Phase P4 Contracts)

| Endpoint | Method | Contract & Invariants |
|---|---|---|
| `/health` | `GET` | Liveness probe: returns HTTP 200 while process is up and model booster is loaded. Reports `status="healthy"`, `model_version`, `training_date`, `training_window`, `content_sha256`, `feature_count`, `interval_sha256`, `data_freshness_at`, `served_issue_time`, and `is_current_issue`. |
| `/ready` | `GET` | Readiness probe (routing signal): returns HTTP 200 while any buildable issue can be served; returns HTTP 503 Service Unavailable only when nothing is servable. Publish lateness is observability, not routing: exposes `publish_status` ("on_time" \| "late"), `publish_deadline_utc` ("11:00 UTC", derived from a single constant), and `is_current_issue`, accompanied by `gridcast_publish_lateness_seconds` (negative before deadline) and `gridcast_served_issue_age_seconds` gauges in `/metrics`. |
| `/forecast` | `GET` | Parameter `hours` is anchor-relative, counted strictly from the anchor (`target_time = issue_time + horizon * 30min`), validated to `1..48` integer (invalid values return HTTP 422 with accepted range `[1, 48]`). Anchors (`date` or `issue_time`) are strictly enforced at the boundary to 00:00 Europe/London across timezones/offsets; non-midnight anchors, naive timestamps, or invalid dates return HTTP 422 with structured errors without reflecting inputs or host paths. Any `issue_time` without an explicit UTC offset (including date-only) is rejected with HTTP 422, requiring an explicit offset and pointing to `date=YYYY-MM-DD` as the supported form for date-only queries. A literal `+` arrives as a space and is read as an offset sign; percent-encode it as `%2B`. Returns response wrapper with `issue_time`, `generated_at`, `is_current_issue`, `contains_future_points`, `retrospective_horizons`, `hours`, `model_version`, `content_sha256`, `interval_sha256`, `model_hash`, `interval_hash`, `generation`, `state_version`, and `points`. When `is_current_issue` is false, includes `fallback_reason` naming the null feature and date. For `hours` in 1..48, `len(points) == hours * 2` with timestamps strictly increasing by 30 minutes; each point contains `horizon`, `timestamp`, `target_time`, `value`, `lower`, and `upper` where `lower <= value <= upper` and `value >= 0`. Features are cached in a bounded cache keyed by `(issue_time, model_sha256, curated_freshness)`. |
| `/metrics` | `GET` | Exposes Prometheus text exposition including request counter (`gridcast_requests_total`), latency histogram (`gridcast_request_duration_seconds`), served issue age (`gridcast_served_issue_age_seconds`), publish lateness (`gridcast_publish_lateness_seconds`), last measured MAE macro mean (`gridcast_last_measured_mae` with `plane="live_scoreboard"` and `horizons` labels) computed as the unweighted mean of per-horizon MAEs matching project scalar evaluation, and companion sample size gauge (`gridcast_last_measured_mae_samples{series,plane}`). The operator series is labeled `status="partial"`, `horizons="1-33"` (n=33), never "settled". Unsettled series (candidate) are exposed as absent with status label and NaN. Exact endpoint label set is `{"/forecast", "/health", "/metrics", "/model", "/ready", "/reload", "unmatched"}`, strictly bounded to the registered application routes plus `unmatched`. |
| `/model` | `GET` | Returns JSON matching model card metadata: `version`, `content_sha256`, `training_window`, `feature_count`, `interval_sha256`, and monotonic `generation`. |
| `/reload` | `POST` | Reloads model and interval artifacts. Authenticated exclusively via `Authorization: Bearer <token>` header (or `X-Reload-Token`) using constant-time `secrets.compare_digest`. Status codes: 401 for a missing or wrong token when configured, 503 when `GRIDCAST_RELOAD_TOKEN` is unset, 200 on success, 422 when reloaded booster features do not match the canonical feature set (`V3_FEATURE_COLUMNS` or legacy `FEATURE_COLUMNS`) or interval quantiles violate 96-horizon `q10 <= 0.0 <= q90` invariants (without mutating the active snapshot), 500 when artifact is missing or unreadable (returning generic error detail without host paths or filenames while keeping active in-memory snapshot intact). |

### Feature Path & Source Gap Handling

- **Single feature path**: In-service feature resolution calls `resolve_features_for_issue()`, which drives `build_example_frame()`, asserting row-for-row equality with the backtest frame.
- **No nulls reach the model**: When an upstream source gap causes null values in any required model feature, the service refuses the request with named structured error `FeatureSourceGapError` (HTTP 503), reporting the corrupted features and timestamp without exposing internal directory paths. Silent NaNs are strictly forbidden.

### Operational Characteristics and Serving Contract (ADR-025, ADR-026)

- **Issue availability timing**: The current-day issue becomes buildable only after the nightly ingest, because `actual_recent_3h` needs the previous day's 21:00 actual and the ingest runs around 09:00Z.
- **Explicit fallback labeling**: Before the nightly ingest lands, the service serves the newest buildable issue and says so via `issue_time` and `is_current_issue` (with `fallback_reason` naming the null feature and date when `is_current_issue` is false). Refusing to build with a null feature is deliberate: imputing the missing actual would be fabrication.
- **Retrospective horizons**: Horizons earlier than the publication time are retrospective (`retrospective_horizons`), because the 00:00 issue is published when the nightly ingest makes it buildable.
- **Fixed 00:00 Europe/London anchor**: Anchors are fixed at 00:00 Europe/London. Non-00:00 Europe/London timestamps return HTTP 422 at the serving boundary. Arbitrary anchors would require a multi-anchor model trained across a spread of anchor hours, with its own fixture - not a serving-time change.
- **Reload status codes**: 401 for a missing or wrong token when a token is configured (header only), 503 when `GRIDCAST_RELOAD_TOKEN` is unset (no auth configured, so the endpoint is closed), 200 on success, 422 when reloaded booster features do not match the canonical feature set (`V3_FEATURE_COLUMNS` or legacy `FEATURE_COLUMNS`) or interval quantiles fail 96-horizon `q10 <= 0.0 <= q90` validation (old snapshot retained), 500 when the artifact cannot be loaded and the old booster is kept.
- **Startup integrity and deferred import**: `verify_startup_environment()` requires `data/models/runtime.json` (`lightgbm_version == "4.7.0"`, `model_sha256`, `interval_sha256`), validates `lightgbm.__version__` directly without env-var overrides, and cross-checks artifact SHA-256 digests against `models.py` and `runtime.json`. Module-level `app = create_app(defer_startup=True)` defers verification and artifact loading to FastAPI `lifespan` so `import gridcast.serve` succeeds from any working directory while `uvicorn` startup enforces integrity.
- **Snapshot Reload Mechanism**: One immutable snapshot reference (`ModelSnapshot`), read once per request; a mutex serialises reload writers across the whole reload (artifact loading, generation increment, and swap) across the read-modify-write so generations are strictly increasing and unique, while readers remain lock-free, observing an internally consistent snapshot without reader locks.

### Lineage and Historical Artifacts
Two prior model versions existed before `lgbm-v3`:
- **`lgbm-v2`** (superseded by `lgbm-v3` per ADR-036; 26 features, 48h-lagged mix, no NWP):
  - **Artifact SHA-256**: `1cd13471d793735748f81d17fb195e34f6f784e8f642ac60a16f016280c45310`
  - **Git Object ID**: `fe838f87dac4cb5412f5118600353b5293d52cd4`
  - **Training Window**: `2024-11-08` to `2026-11-07` (730 issue dates, 00:00 Europe/London daily)
  - **Frozen Split (`frozen_split_v2.parquet`)**: `GATE_VALUE = 39.118 gCO2/kWh` (`34.75%` gap closed)
  - **Live Scoreboard Record**: `1,720` settled points (`2026-11-16` to `2026-12-05`, `30.77` macro MAE vs `36.57` overall persistence), preserved intact in `data/scoreboard/scores.csv`.
- **`lgbm-v1`** (superseded by `lgbm-v2` when 2m temperature/weather features were dropped per ADR-018; 29 features):
  - **Artifact SHA-256**: `5ddfe624a05dee49fa2ec339f6d22ba4ad6783dfcb1ea30eb7bca4a501e19e15`
  - **Git Object ID**: `8f841a6f048242085a36c33ed8b92b7acdf6d8e7`
  - **Training Window**: `2024-11-08` to `2026-11-01` (724 issue dates, 00:00 Europe/London daily)

### Model Artifact Hashing and Verification Commands

Two distinct hash values exist for the model artifact `data/models/lgbm_model.txt`. `git hash-object` is shell-proof but yields the **object ID** (git object database hash), a different function from the content **SHA-256** pinned by this card:

1. **Content SHA-256 (64 hex characters)**:
   Exact command:
   ```bash
   python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('data/models/lgbm_model.txt').read_text(encoding='utf-8').encode('utf-8')).hexdigest())"
   ```
   Output: `3ae480fee47ccfdbbb6798c338f113b494013e4cdcd6962d0a05e4176ee1d556`
   This is the value returned by `GET /model` (`artifact_sha256`). Marked `binary` in `.gitattributes` beside the parquet rule so a CRLF checkout cannot change the bytes.

2. **Git Object ID (40 hex characters, SHA-1)**:
   Exact command:
   ```bash
   git hash-object data/models/lgbm_model.txt
   ```
   Output: `0f05dffe311e8afd9c6333758b9ce16cca33db38`
   This is git's internal object ID in the git object database (computed over `blob <size>\0<content>`).


## Evaluation

Leakage and value correctness are checked on a grid covering DST transitions, gap-adjacent dates, and
the first and last week of the archive.

### Evaluation Metrics on the Frozen Split (frozen fixture v3, sha256 d99c3c35f64032a8aba5c694d4d91d41eec8cee0f6038b41acb9a174a6517c0f, archive commit 3617143, window 2026-09-05 to 2026-11-01, 15 origins)

The scalar evaluation metric is defined as the unweighted mean of per-horizon MAEs:

```
MAE_h      = mean absolute error over scored periods at horizon h
GATE_VALUE = (1 / 96) * sum_{h=1..96} MAE_h
```

Evaluated on the frozen split (frozen fixture v3, sha256 d99c3c35f64032a8aba5c694d4d91d41eec8cee0f6038b41acb9a174a6517c0f, archive commit 3617143, window 2026-09-05 to 2026-11-01, 15 origins; 2026-09-04 23:00 UTC to 2026-10-31 00:00 UTC, 15 rolling origins), each number carrying this origin range:

| candidate | GATE_VALUE (gCO2/kWh) | Notes |
|---|---|---|
| LightGBM candidate (`lgbm-v3`) | 22.198 | 39 features (3h fresh mix + 3-hub Wind/Solar NWP, ADR-036); closes 74.97% of gap (down -43.3% from `lgbm-v2` 39.118) |
| persistence (frozen backtest, 15 origins) | 53.741 | Unchanged across commits |
| seasonal-naive | 51.495 | Unchanged across commits |
| NESO operator (frozen backtest, 15 origins) | 11.666 | Published NESO forecast, vintage unverified (ADR-022) |

On this fixed 15-origin window, `lgbm-v3` cuts persistence error by 58.7% (`22.198` vs `53.741`) and remains 1.90x the unverified NESO operator baseline (`11.666`, ADR-022); any future number must be quoted beside its exact origin window and fixture SHA-256.

All candidates and baselines are scored strictly on the identical intersection of valid periods where model predictions, actuals, and operator forecasts are present (1,440 periods scored, 0 excluded periods). All 96 horizons contribute (`96 / 96`).

### Operator Baseline Information Set Caveat (ADR-022)

The operator forecast is read from the curated `forecast` column at `target_time`. That column is NESO's published forecast for that settlement period, and it is published relative to the **target**, not to our issue instant. For a long horizon the operator therefore had information closer to the target than the candidate did; for a short horizon it may have had less. The published upstream data does not expose the publication timestamp, so alignment to what genuinely existed at issue instant $T$ is not possible from this source.

The introduction of `forecast_first_seen_at` to the curated contract records the timestamp when a forecast is first observed going forward, but this does not recover the true day-ahead value for anything already backfilled. Comparisons against this archived baseline carry the statement: *Published NESO forecast for the same periods, vintage unverified*. No claim of beating or losing to the operator is made without this caveat.

### Gate Verdict Status (ADR-020, ADR-030)

Phase P3 closed with **no gate verdict (neither a pass nor a fail)**. The previously considered threshold of 35.0 gCO2/kWh was derived from the candidate's own validation score (33.815 gCO2/kWh) plus 3.5%. It was therefore never an external standard: a model cannot be judged against a bar computed from itself. The first scoring is void, no pass or fail is claimed, and ADR-020's void P3 result stays recorded as history:

```
GATE VERDICT: NONE - threshold invalid (ADR-020); no pass or fail is claimed
```

Nothing failed, because nothing was judged.

For Phase P5 (ADR-030), the external gap-closure gate defined in ADR-021 is wired against the committed threshold artifact `data/eval/gate_threshold.json`. The gate rule requires closing >= 30% of the persistence-to-operator MAE gap, derived from the validation split (`2026-06-05` to `2026-08-30`, 15 origins; persistence MAE 57.776, operator MAE 9.649), establishing the external required MAE threshold of **43.3379 gCO2/kWh**.

On the active pinned evaluation split (frozen fixture v3, sha256 d99c3c35f64032a8aba5c694d4d91d41eec8cee0f6038b41acb9a174a6517c0f, archive commit 3617143, window 2026-09-05 to 2026-11-01, 15 origins), the candidate scores **`GATE_VALUE = 22.198 gCO2/kWh`** (closing 74.97% of the gap relative to persistence 53.741 gCO2/kWh, seasonal-naive 51.495 gCO2/kWh, and NESO operator 11.666 gCO2/kWh). Because 22.198 <= 43.3379, the current model on fixture v3 passes the wired gate with verdict **PASS**:

```
==============================================================================
GRIDCAST ACCURACY GATE EVALUATION
==============================================================================
Gate Rule:                   candidate closes >= 30% of the persistence-to-operator MAE gap (ADR-021)
Gate Fraction:               0.30
Threshold (required MAE):    43.3379 gCO2/kWh
Derived from split:          validation (2026-06-05 to 2026-08-30, 15 origins)
  Persistence MAE (val):     57.776 gCO2/kWh
  Operator MAE (val):        9.649 gCO2/kWh
Fixture SHA-256:             d99c3c35f64032a8aba5c694d4d91d41eec8cee0f6038b41acb9a174a6517c0f
Archive commit:              3617143
Evaluated origin window:     2026-09-04 23:00 UTC to 2026-10-31 00:00 UTC
Origins evaluated (15):
  2026-09-04 23:00 UTC
  2026-09-08 23:00 UTC
  2026-09-12 23:00 UTC
  2026-09-16 23:00 UTC
  2026-09-20 23:00 UTC
  2026-09-24 23:00 UTC
  2026-09-28 23:00 UTC
  2026-10-02 23:00 UTC
  2026-10-06 23:00 UTC
  2026-10-10 23:00 UTC
  2026-10-14 23:00 UTC
  2026-10-18 23:00 UTC
  2026-10-22 23:00 UTC
  2026-10-27 00:00 UTC
  2026-10-31 00:00 UTC
Contributing horizons:       96 / 96
Intersection periods scored: 1440 (excluded 0 periods: null actuals=0, null operator=0)
Gate Scalar (GATE_VALUE):    22.198 gCO2/kWh
Candidate GATE_VALUE:        22.198 gCO2/kWh
Operator GATE_VALUE (NESO):  11.666 gCO2/kWh
Persistence GATE_VALUE:      53.741 gCO2/kWh
Seasonal-Naive GATE_VALUE:   51.495 gCO2/kWh
Overall Skill vs Operator:   -90.28%
Skill vs Operator @ h=2:     -81.19%
Skill vs Operator @ h=48:    -85.17%
Skill vs Operator @ h=96:    -185.90%
------------------------------------------------------------------------------
Historical note (P3 / v1):   GATE VERDICT: NONE - threshold invalid (ADR-020); no pass or fail is claimed
GATE VERDICT: PASS
==============================================================================
```

### Negative Control Verification (`data/eval/negative_control.parquet`)

A gate that has never failed is not a gate. The negative control artifact `data/eval/negative_control.parquet` preserves the exact ground truth of the pinned evaluation fixture, replacing `candidate_pred` with `persistence_pred` (scoring 53.741 gCO2/kWh). `make gate-negative` runs the identical gate function on this control, verifying rejection:

```
GATE VERDICT: FAIL
```

exiting 0 only because rejection was expected. If the gate function is weakened to pass unconditionally, `make gate-negative` immediately fails with non-zero exit code.

### The Evaluation Gate Rule (ADR-021, ADR-030)

The evaluation gate rule is defined outside the model:

> On the frozen evaluation split, with candidate, persistence and operator measured on identical periods:
> the candidate must close at least 30 percent of the MAE gap between issue-anchored persistence and the
> operator.
>
> gap = MAE_persistence - MAE_operator
> required = MAE_persistence - 0.30 * gap
> passes only if MAE_candidate <= required

Derived from the VALIDATION split only (`2026-06-05` to `2026-08-30`, 15 rolling origins):
- `MAE_persistence = 57.776 gCO2/kWh`
- `MAE_operator = 9.649 gCO2/kWh`
- `gap = 48.127 gCO2/kWh`
- `required = 43.338 gCO2/kWh`

The frozen-split threshold is deliberately not computed or quoted in this ADR: that split is scored once, later, and a threshold printed beside a result looks tuned.

Why 30 percent: a floor demanding much of the distance between doing nothing and the operator, without requiring a solo model to beat an operator with information it does not have. State that the fraction is a policy choice fixed now, changeable only before a model is trained, never after a score is seen.

The gate is wired into CI in Phase P5 (ADR-030).

The benchmark is a data source, not an oracle, and needs the same alignment discipline as any feature; the vintage of an archived forecast is a property to be recorded, not assumed; the only fair comparison is between two forecasts made at the same instant.

### Key Horizons Detail (frozen fixture v3, sha256 d99c3c35f64032a8aba5c694d4d91d41eec8cee0f6038b41acb9a174a6517c0f, archive commit 3617143, window 2026-09-05 to 2026-11-01, 15 origins)

| Horizon | Lead Time | Model MAE (gCO2/kWh) | Operator MAE (gCO2/kWh)* | Persistence MAE (gCO2/kWh) | Seasonal-Naive MAE (gCO2/kWh) | Scored Periods |
|---|---|---|---|---|---|---|
| h = 2 | 1.0 hr | 13.89 | 7.67 | 34.67 | 30.13 | 15 |
| h = 48 | 24.0 hr | 26.79 | 14.47 | 63.60 | 47.00 | 15 |
| h = 96 | 48.0 hr | 24.21 | 8.47 | 53.67 | 54.93 | 15 |

*\* Published NESO forecast for the same periods, vintage unverified (ADR-022).*

Dropping weather costs roughly 11-15% at h=82-93 and gains roughly 5-6% at h=49-65 and h=96; the decision was a pre-registered mean test.

All skill metrics are computed inside `compute_skill_score` asserting identical period sets at the point of division. Gate evaluation is executed locally via `make eval` (`python -m gridcast.cli eval`).

### Benchmark Target Mutability and Guard Blind Spot (ADR-023)

- **Target mutability & Frozen Fixture Resolution**: The split was previously frozen in origins, not in targets; its target values were a snapshot of the archive at run time. Nightly `--reconcile-recent --window-days 3` re-fetches recent partitions, so the final ~48 hours of every evaluation window were revised after the fact. Between commit `0bbb497` and commit `3617143`, revisions caused `GATE_VALUE` to move from 39.043 to 39.032. ADR-023 resolved this by materialising immutable evaluation fixtures (`data/eval/frozen_split_v1.parquet` and `data/eval/frozen_split_v2.parquet`), decoupling evaluation from live archive reconciliations.
- **Fixture v3, v2, and v1 Lineage**: Evaluation fixture v3 is the active pinned fixture. Ground truth is shared byte-for-byte with v1 and v2 (`actual`, `neso_forecast`, `persistence_pred`, `seasonal_naive_pred` are asserted identical); only `candidate_pred` was updated for the 39-feature `lgbm-v3` retrain (GATE_VALUE 22.198 gCO2/kWh, closing 74.97% of the persistence-to-operator gap, bitwise reproducible via `make eval-reproduce`). Fixtures v1 and v2 are retained on disk for provenance and PR #1 reproducibility.
- **Two Data Planes**: The evaluation fixture is immutable, read exclusively by `make eval`; the live scoreboard reads the reconciled store so it captures late actuals.
- **Guard blind spot**: `test_model_card_consistency.py` previously compared documents to a static JSON fixture. Under ADR-023, it computes published metrics directly from `data/eval/` at test time, making `data/eval/` the single source of truth. Every published number is qualified with: `frozen fixture v3, sha256 d99c3c35f64032a8aba5c694d4d91d41eec8cee0f6038b41acb9a174a6517c0f, archive commit 3617143, window 2026-09-05 to 2026-11-01, 15 origins`.

### Comparison Across the Two Evaluation Planes

```
frozen fixture v2 (Sep 5 - Nov 1, 15 origins)   persistence 53.741   operator 11.666
live scoreboard   (Nov 2 - Nov 7, settled)      persistence 29.308   operator  9.152
```

Card lines for both planes:
- `persistence (frozen backtest, 15 origins)`: **53.741** gCO2/kWh (n=1440)
- `operator (frozen backtest, 15 origins)`: **11.666** gCO2/kWh (n=1440)
- `persistence (live scoreboard, settled horizons)`: **29.308** gCO2/kWh (n=464)
- `operator (live scoreboard, partial horizons 1-33)`: **9.152** gCO2/kWh (n=33)

Persistence is the same definition in both planes: the project scalar macro mean (unweighted mean of per-horizon MAEs). On the live window, persistence macro mean is 29.308 gCO2/kWh (row mean is 28.625 gCO2/kWh, n=464). The live record is also not short-horizon weighted: 464 rows across horizons 1-96, median horizon 44. The difference is the sample - six days were far more persistence-friendly (24h band 22.4 live vs 55.6 frozen) and calmer (mean 30-min change 4.00 vs 5.50, std 42.56 vs 51.51).
The operator series on the live scoreboard is partial: 33 rows from one issue across horizons 1-33 (n=33, MAE 9.152), compared to 15 origins x 96 (n=1440, MAE 11.666) in the frozen backtest. It is never labeled "settled". When it settles across all horizons, the sample size will expand and the score will reflect longer horizons.

## Known failure modes (When This Model Is Wrong)

Measured on the pinned evaluation split (`data/eval/frozen_split_v3.parquet`, `n=1,440` points across 15 origins, `2026-09-05` to `2026-11-01`), joining `target_time` against `data/mix/` and the UK bank holiday register:

- **Wind droughts (`mix.wind < 15%`, n=239, mean actual `181.6` gCO2/kWh)**: `lgbm-v3` MAE **`25.18`** gCO2/kWh (down `-56.7%` from `lgbm-v2`'s **`58.12`**!) vs Persistence **`57.60`** vs NESO **`12.22`** (compare high-wind `>= 30%`, n=833, mean actual `89.5`: `lgbm-v3` **`18.98`**, Persistence **`53.09`**, NESO **`10.97`**; mid-wind `15–30%`, n=368, mean actual `142.4`: `lgbm-v3` **`27.55`**, Persistence **`52.71`**, NESO **`12.89`**). Adding 3-hub 100m wind speed forecasts cut low-wind error by more than half, though mid-wind ramp transitions (`15–30%`) remain the largest error bucket.
- **Interconnector trips / ramps (`|Δimports_30m| >= 2.0 pp`, n=154)**: `lgbm-v3` MAE **`24.69`** gCO2/kWh (down from `lgbm-v2` `41.40`) vs `21.90` calm (Persistence `54.55` vs `53.64`; NESO `12.83` vs `11.53`). For rapid 30-minute intensity jumps (`|Δactual_30m| >= 15` gCO2/kWh, n=89), `lgbm-v3` MAE is **`19.45`** vs `22.38` calm (outperforming NESO's `24.00` during sudden 30-minute ramps). Sudden unplanned interconnector trips after issue time remain invisible to issue-time inputs.
- **Public holidays (`n=0` in frozen evaluation window)**: `n=0` UK bank holidays occurred inside `frozen_split_v3.parquet` (`2026-09-05` to `2026-11-01`; Summer Bank Holiday `2026-08-31` fell inside the 4-day embargo), so holiday accuracy is unmeasured in this split; the UK bank holiday register covers 2024–2027.

## The public record

The scoreboard starts at the first issued forecast and appends as targets settle. A forecast settles at
`issue + 48h`, so the calendar claim lags the work:

> 21 consecutive **settled** days from a 2026-11-02 start requires 21 issues (2026-11-02 … 2026-11-22),
> the last of which settles at 2026-11-24. The earliest date the claim can honestly be made is therefore
> **2026-11-24**, before allowing for any missed night.

No history is backfilled. The date range in `docs/scoreboard.md` is the proof, and it can only be as
long as the record has actually run.

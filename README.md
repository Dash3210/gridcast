# gridcast

[![CI](https://github.com/Dash3210/gridcast/actions/workflows/ci.yml/badge.svg)](https://github.com/Dash3210/gridcast/actions/workflows/ci.yml) [![Nightly](https://github.com/Dash3210/gridcast/actions/workflows/nightly.yml/badge.svg)](https://github.com/Dash3210/gridcast/actions/workflows/nightly.yml)

**Why this exists.** Great Britain's electricity grid swings between clean wind power (~20 gCO2/kWh) and fossil gas (~250+ gCO2/kWh) every day. Forecasting that swing 48 hours ahead lets EV chargers, heat pumps, and compute workloads shift to cleaner, cheaper hours.

`gridcast` is a live forecasting service that predicts UK carbon intensity every 30 minutes for the next 48 hours and scores itself publicly against actual grid outcomes and Britain's national grid operator (NESO). Every model change is gated in CI on real forecast accuracy so a degraded model cannot be merged silently.

- **Live public scoreboard:** [dash3210.github.io/gridcast](https://dash3210.github.io/gridcast/) (updated nightly via GitHub Actions; Markdown log in [docs/scoreboard.md](docs/scoreboard.md))
- **Proof the safety gate works:** [Failing-Gate PR #1](https://github.com/Dash3210/gridcast/pull/1) deliberately submits a weaker model — lint, typing, 337 unit tests, and Docker all pass, and CI fails specifically on the forecast accuracy gate.
- **Model card & architecture log:** [MODEL_CARD.md](MODEL_CARD.md) · [docs/decisions.md](docs/decisions.md)

## How It Works (The Short Story)

1. **Pull official data every night:** Half-hourly carbon intensity and fuel mix from NESO, plus 100m wind-turbine-height wind and solar weather forecasts from Open-Meteo across 3 UK hubs (Scotland, North Sea, South England).
2. **Lock inputs to UK midnight (zero leakage):** Every feature is restricted to information genuinely available at `00:00 Europe/London` with a 3-hour actuals lag. Mutation tests fail if any future row leaks in.
3. **Forecast and score publicly:** A LightGBM tree model (`lgbm-v3`, 39 features) and a simple flat baseline (`persistence-v0`) both issue 96 half-hourly forecasts every night, then score themselves once actuals settle.
4. **What worked vs. what still breaks:** Adding 3-hub 100m wind/solar weather and fresh 3-hour fuel mix cut error by **43.3%** over our earlier model (`39.12` -> `22.20` MAE on the frozen benchmark). Error is still highest during calm wind droughts (`<15%` wind share) and sudden cross-border cable ramps.

### How to Read the Numbers

- **MAE (`gCO2/kWh`, ↓ lower is better):** Mean Absolute Error in grams of CO2 per kilowatt-hour. Against a typical `20–250+` gCO2/kWh daily swing, `~22` MAE is roughly 8–10% of the range.
- **Macro MAE vs. Row MAE:** Macro MAE averages error equally across all 96 half-hour steps so near-term hours cannot hide long-horizon error.
- **Why live NESO (`25.47`) differs from frozen NESO (`11.67`):** Live skill compares forecasts captured at the **exact same issue time** (`snapshot_at_issue`). The historical NESO archive used in the frozen benchmark (`11.67`) has unverified vintage and may contain later near-real-time revisions, so the two planes are never mixed ([ADR-022](docs/decisions.md)).

## Live Scoreboard (as of 2026-12-27)

- **Record span:** `49` scored issue days across `56` calendar days (`2026-11-02` to `2026-12-27`; opening unbroken streak: `30` days).
- **Headline live result (`lgbm-v3`):** **`22.39` gCO2/kWh** macro MAE across `873` settled points vs. **`38.05`** for `persistence-v0` (**-41.2% lower error**). Against verified at-issue NESO `/fw48h` snapshots (`n = 600`), `lgbm-v3` scores **`23.31`** vs. **`25.47`** NESO (**`+8.49%` skill**; `+13.55%` at 24–36h and `+9.89%` at 36–48h).

| Live Plane / Source | Model | Date Range | Scored Points | Model MAE (Macro / Row) ↓ | Operator MAE ↓ | Notes |
|---|---|---|---|---|---|---|
| All Settled Points | `lgbm-v3` | `2026-12-07` to `2026-12-27` | `873` | **22.39** / `22.12` | — | `0–12h`: `19.16` (`255`), `12–24h`: `21.14` (`227`), `24–36h`: `23.24` (`212`), `36–48h`: `26.23` (`179`) |
| All Settled Points | `lgbm-v2` (retired) | `2026-11-16` to `2026-12-08` | `1,920` | `33.18` / `33.18` | — | Historical pre-NWP model preserved for auditability |
| All Settled Points | `persistence-v0` | `2026-11-02` to `2026-12-27` | `4,441` | `38.05` / `37.88` | — | Simple flat baseline (`issue_time - 3h`) |
| `snapshot_at_issue` (verified) | `lgbm-v3` | `2026-12-07` to `2026-12-27` | `600` | **23.31** | `25.47` | **+8.49% skill vs NESO** (`target_time >= issued_at`, [ADR-035](docs/decisions.md)) |
| `snapshot_at_issue` (verified) | `persistence-v0` | `2026-12-07` to `2026-12-27` | `808` | `48.28` | `24.51` | `-97.00%` skill vs NESO ([ADR-035](docs/decisions.md)) |
| `archive_at_scoring` (unverified) | `persistence-v0` | `2026-11-02` to `2026-11-02` | `33` (`h=1..33`) | `24.67` | `9.15` | *Vintage unverified; never pooled with live snapshots ([ADR-022](docs/decisions.md))* |

![GridCast lgbm-v3 live scoreboard and horizon performance](docs/assets/gridcast_v3_live_linkedin.png)

### Frozen 15-Origin CI Benchmark

Evaluated on `data/eval/frozen_split_v3.parquet` (`sha256: d99c3c35f640...`, window `2026-09-05` to `2026-11-01`, 15 test days / `1,440` half-hourly periods, external CI gate threshold `<= 43.3379 gCO2/kWh`, [ADR-036](docs/decisions.md)): `lgbm-v3` scores `GATE_VALUE = 22.198 gCO2/kWh` vs persistence (`53.741 gCO2/kWh`), seasonal-naive (`51.495 gCO2/kWh`), and NESO operator (`11.666 gCO2/kWh`).

| Model / Baseline | Macro MAE (`GATE_VALUE`) ↓ | Notes |
|---|---|---|
| `lgbm-v3` (production) | **22.198** | **PASS** (`22.198 <= 43.3379`) · closes **74.97%** of persistence-to-operator gap (`-43.3%` vs `lgbm-v2`) |
| `lgbm-v2` (prior) | `39.118` | Prior 26-feature baseline (`frozen_split_v2.parquet`, `34.75%` gap closed) |
| `persistence` | `53.741` | Naive floor: holds last known actual (`issue_time - 3h`) flat |
| `seasonal-naive` | `51.495` | Repeats actual from 24h earlier |
| NESO operator archive* | `11.666` | *Published NESO archive for the same periods, vintage unverified ([ADR-022](docs/decisions.md))* |

### Live Failing-Gate Proof ([PR #1](https://github.com/Dash3210/gridcast/pull/1))

To prove the CI accuracy gate actually blocks regressions instead of rubber-stamping code:

- **Pull Request:** [PR #1 — deliberately degraded model](https://github.com/Dash3210/gridcast/pull/1) (`demo/p6-failing-accuracy-gate`)
- **Red CI Runs:** [`actions/runs/43953778363`](https://github.com/Dash3210/gridcast/actions/runs/43953778363) and [`actions/runs/43934808856`](https://github.com/Dash3210/gridcast/actions/runs/43934808856)
- **Outcome:** A 10-feature degraded model passed lint, typing, all 337 unit tests, and Docker smoke checks, then failed specifically on `make eval` (`48.682 > 43.3379 gCO2/kWh`, `GATE VERDICT: FAIL`).

## Status

| Phase | Description | Status |
|---|---|---|
| P0 | Setup: repository skeleton, environment, CLI gating, and smoke tests | done |
| P1 | Ingest: half-hourly API fetch to append-only Parquet daily partitions | done |
| P2 | Features: feature extraction and temporal leakage test suite | done |
| P3 | Models: baseline models, backtesting engine, and evaluation gate | closed (no gate verdict; ADR-020) |
| P4 | Service: FastAPI prediction API and Prometheus metrics endpoint | done |
| P5 | Packaging: Docker containerisation and GitHub Actions CI workflow | done |
| P6 | Verification: deliberately failing pull request demonstrating accuracy gate | done ([PR #1](https://github.com/Dash3210/gridcast/pull/1) open; red CI verified) |
| P7 | Deployment: automated schedule, documentation, and scoreboard publication | done (nightly dual-model scoreboard live, [GitHub Pages](https://dash3210.github.io/gridcast/) live, `MODEL_CARD.md` failure modes, `render.yaml` ready) |

## Quickstart

### Prerequisites

- Python 3.10+
- GNU Make
  - Windows: `winget install ezwinports.make`
  - Debian / Ubuntu: `sudo apt-get install make python3-venv`

### Clone and setup

```bash
git clone https://github.com/Dash3210/gridcast.git
cd gridcast
make install
```

If your Python 3.10+ interpreter is not the default `python` on PATH, pass `PYTHON` to override it:

```bash
make install PYTHON=/path/to/python3.10
```

### Verification targets

Run the test suite, linter, and type checker:

```bash
make test
make lint
make typecheck
```

`make test` runs pytest with coverage reporting and strictly enforces the 85% code coverage gate.

### Quality gates

`make check` runs lint, typecheck, test, and data-check; nothing is committed without it.

### Running the CLI

Run subcommands using the virtual environment interpreter without needing manual shell activation:

- Windows:
  ```cmd
  .venv\Scripts\python.exe -m gridcast version
  ```
- Linux / macOS:
  ```bash
  .venv/bin/python -m gridcast version
  ```

Alternatively, if the virtual environment is activated in your shell:

```bash
python -m gridcast version
```

## What works today

Today (Phase P7), the working automation targets are:
- `make install` — creates the virtual environment and installs dependencies in editable mode
- `make test` — runs the test suite with coverage enforcement (>= 85%) and temporal leakage validation
- `make lint` — checks codebase formatting and linting rules with ruff
- `make typecheck` — validates static typing with mypy across `src` and `tests`
- `make check` — runs `lint`, `typecheck`, `test`, and `data-check`
- `make clean` — removes virtual environment, caches, and build artefacts
- `make ingest` — automatically catches up curated, weather, generation-mix, and 3-hub NWP stores from the latest local partition to today (`gridcast ingest --catch-up`, `--reconcile-recent`, `--weather --catch-up`, `--mix --catch-up`, and `--nwp --catch-up`)
- `make features` — builds and inspects the canonical example feature frame keyed by `(issue_time, horizon)`
- `make train` — trains the native `lgbm-v3` LightGBM model (39 features, 300 boosting rounds) on settled features and writes artifact hash
- `make eval` — evaluates candidate model from `data/eval/frozen_split_v3.parquet` against `data/eval/gate_threshold.json` (`43.3379 gCO2/kWh`), prints the full provenance block and `GATE VERDICT: PASS`, and exits non-zero (`1`) on gate failure or integrity mismatch
- `make eval-serve` — verifies pinned serve artifacts (`data/models/lgbm_model.txt`, `data/models/interval_v3.json`), 39-feature resolution on settled issue `2026-11-01`, 96-horizon interval bracketing (`lower <= pred <= upper`, `upper > lower`), and bitwise `<f8` prediction SHA-256 (`1c4ba5a9...`) across platforms (`SERVE GATE VERDICT: PASS`)
- `make gate-negative` — runs gate on `data/eval/negative_control.parquet` and asserts rejection (`GATE VERDICT: FAIL`, exiting `0` only when rejected)
- `make eval-reproduce` — manual, platform-scoped train-path check that retrains 15 folds and compares predictions against `frozen_split_v3.parquet` (Windows and Linux LightGBM 4.7.0 wheels diverge structurally despite identical parameters/seeds, so CI runs `eval`, `gate-negative`, and `eval-serve` instead; see ADR-031)
- `make eval-refresh` — manual command to rebuild and refresh the frozen evaluation fixture
- `make ablation-weather` — runs the pre-registered weather removal ablation against the frozen fixture
- `make metrics-fixture` — regenerates `tests/fixtures/frozen_split_metrics.json` hashes from `data/eval/`
- `make serve` — runs the FastAPI prediction service (`python -m gridcast.cli serve --run`)
- `make docker` — builds the multi-stage, non-root (`UID 10001`) production Docker image `gridcast:latest`
- `make data-check` — runs `tests/test_data_integrity.py` to assert partition completeness and schema/audit invariants for `data/curated`, `data/mix`, `data/weather`, and `data/nwp` up to yesterday (`Europe/London`); a fresh clone behind today's date should run `make ingest` before `make data-check` or `make check`

### Features

Phase P2 provides a bounded feature construction pipeline in `gridcast.features`, with two leakage properties checked separately: **temporal** (no value stamped after the target period) and **operational** (no value that did not exist at the issue instant). The evidence is a horizon contract enforced in code, invariance tests on multi-issue frames, and a value grid compared against an independent naive oracle:
- **Issue-Time Framing (ADR-011, ADR-012)**: Forecasts Great Britain's carbon intensity 48 hours ahead from a single issue time. The canonical frame is keyed by `(issue_time, horizon)` where `issue_time` is anchored to `00:00 Europe/London` for each local day (`target_time = issue_time + horizon * 30min` for `horizon in range(1, 97)`). In BST, the issue instant is 23:00Z of the previous UTC date; in GMT, it is 00:00Z. Consecutive issue instants are 23, 24, or 25 hours apart across clock changes, and the horizon is an absolute half-hour offset so DST never changes the horizon count. The issue schedule is configurable via the `issue_times` parameter.
- **Horizon Contract Enforced in Code (ADR-011)**: Every feature declares the maximum source timestamp it is permitted to read, asserting directly in code that all values are computable strictly from information available at `<= issue_time`. Any feature build attempting to read source data timestamped after `issue_time` raises `ValueError`.
- **Temporal and Operational Leakage Guard**: Guarded by a sampled per-row perturbation invariance test across 25+ `(issue_time, horizon)` pairs covering dataset endpoints, DST transition days, and horizon limits (h=1 and h=96), asserting strict invariance when source rows stamped after `issue_time` are altered.
- **Time-based Keying**: All lags and rolling stats are resolved by UTC timestamp lookup rather than row positions, ensuring correctness across 46-period (spring forward) and 50-period (autumn back) clock changes.
- **Auxiliary Store Requirement**: `load_feature_sources()` loads source datasets from `data/curated/`, `data/weather/`, and `data/mix/`. `build_example_frame(..., require_aux=True)` enforces that auxiliary stores are present and populated.
- **Split Embargo (ADR-013)**: Because targets extend 48 hours ahead (`issue_time + 48h`), `split_by_issue_date(frame, train_end, val_end, embargo_days=4)` cuts splits strictly on `issue_time` (local issue date) and drops at least `embargo_days` issue dates at both split boundaries, guaranteeing that training targets never overlap validation or test targets (`max(target_time) of train < min(target_time) of val - 48h`). Rows with null `y` are excluded from all splits.
- **Bounded Feature Set (ADR-006, ADR-008, ADR-011)**:
  - *Keys*: `issue_time`, `horizon`, `target_time` (`issue_time + horizon * 30min`).
  - *Target (`y`)*: Realised carbon intensity `actual` at `target_time` (nullable for unsettled targets).
  - *Actual Features (ADR-016)*: Parameterized availability allowance `ACTUAL_AVAILABILITY_LAG = 3 hours` (`pd.Timedelta(hours=3)`), chosen on 2026-11-02 based on observed NESO publication delays, applied uniformly across all 96 horizons. Features comprise `actual_recent_3h` (the actual for the half-hour starting at `issue_time - ACTUAL_AVAILABILITY_LAG`, renamed from `actual_lag_1h`), and historical lags `actual_lag_24h`, `actual_lag_48h`, `actual_lag_168h` relative to `issue_time`. `actual_lag_2h` and `actual_lag_3h` are dropped as unavailable under the 3-hour allowance.
  - *Actual Rolling Stats*: 3h, 24h, and 168h rolling mean and std, each window strictly ending at `issue_time - ACTUAL_AVAILABILITY_LAG`.
  - *Calendar*: `hour_of_day`, `day_of_week`, `month`, `is_weekend`, `is_uk_bank_holiday` (from static 2024-2027 register), plus sin/cos cyclical encodings of hour and day-of-year evaluated at `target_time`.
  - *2m Temperature Weather (ADR-018)*: Dropped per pre-registered ablation (`temperature`, `temperature_24h_mean`, `temperature_24h_min` remain excluded).
  - *3-Hub 100m Wind & Solar NWP Forecasts (`lgbm-v3`, ADR-036)*: Hourly `wind_speed_100m` and `shortwave_radiation` across Scotland (`scot`), North Sea/Humber (`northsea`), and South England (`south`) plus GB means, aligned strictly to issue-time forecast leads (`previous_day1` for `h <= 48`, `previous_day2` for `h > 48`; zero reanalysis leakage).
  - *Generation Mix (`lgbm-v3`, ADR-036)*: Fresh 3-hour fuel shares (`mix_3h_*` for all 8 fuels including `imports` and `hydro`) at `issue_time - 3h` plus 24-hour deltas (`wind`, `gas`, `imports`), bringing `V3_FEATURE_COLUMNS` to 39 features (while legacy 26-feature `FEATURE_COLUMNS` remains intact for backward compatibility).

#### How to Build and Inspect Features

You can build and inspect the feature frame directly from the CLI or in Python without reading module internals:

**Via Make / CLI**:
```bash
make features
# or: .venv/bin/python -m gridcast.cli features
```

**In Python**:
```python
from gridcast.features import (
    V3_FEATURE_COLUMNS,
    build_example_frame,
    load_feature_sources,
    select_training_arrays,
)
from gridcast.nwp import load_nwp_store

# 1. Load source datasets (curated intensity, weather, generation mix, and 3-hub 100m NWP)
intensity_df, weather_df, mix_df = load_feature_sources()
nwp_df = load_nwp_store()

# 2. Build example frame keyed by (issue_time, horizon)
df = build_example_frame(intensity_df, weather_df, mix_df, nwp_df=nwp_df, require_aux=True)

# 3. Extract training feature matrix X and target y (safely dropping unsettled targets)
X, y = select_training_arrays(df, feature_columns=V3_FEATURE_COLUMNS)

print(f"Dataset: {len(df):,} examples across {df['issue_time'].nunique()} issue times.")
print(f"Training arrays: {X.shape[0]:,} settled rows ({len(V3_FEATURE_COLUMNS)} features)")
print(f"y shape: {y.shape} (strictly non-null training labels)")
```

`select_training_arrays(df)` drops unsettled target rows and verifies `y` contains no nulls before returning `(X, y)`. Model inputs `X` is a positive selection constructed via `select_model_inputs(df)` for inference, and `df.drop(columns=["y"])` is strictly forbidden.

### Models and Evaluation (Phase P3)

Phase P3 builds the forecast model, three comparison baselines, and the evaluation backtesting engine:
- **Models**:
  - *Candidate (`lgbm-v3`)*: LightGBM regressor (`train_lgbm`) using the native `lgb.train` API (no scikit-learn dependency), trained deterministically (`seed=42`, `num_threads=1`, `num_boost_round=300`) on the 39 `V3_FEATURE_COLUMNS` (3-hub 100m wind & solar NWP + 3h fresh mix, ADR-036; 2m temperature remains dropped per ADR-018).
  - *Persistence Baseline*: Reads the most recent actual available at issue instant (`actual` at `issue_time - ACTUAL_AVAILABILITY_LAG`), held flat across all 96 horizons. Guarded by a strict non-tautological provenance assertion against the raw curated store (`source_period_start_utc == issue_time - ACTUAL_AVAILABILITY_LAG` and forecast equals raw store actual).
  - *Seasonal-Naive Baseline*: Reads the realised actual from 24 hours before the target time (`target_time - 24h`) from history strictly available at `<= issue_time - ACTUAL_AVAILABILITY_LAG`.
  - *Operator Baseline*: Published forecast from the National Energy System Operator (NESO). Vintage is unverified for historical archive rows (ADR-022); live snapshots at issue instant are recorded going forward.
- **Evaluation Integrity Principles**:
  - *Identical Period Scoring*: Models and baselines are scored exclusively on the exact intersection where model forecast, realised actual, and operator forecast are all present. Exclusion counts are audited per reason.
  - *Division-Time Period Set Assertion*: All skill scores are evaluated strictly through `compute_skill_score`, asserting that numerator and denominator period sets are identical at the point of division on the live path.
  - *Temporal Fold Isolation*: On every fold, the training set is asserted strictly to terminate before the fold issue origin: $\max(\text{train}[\text{target\_time}]) < T$.
  - *Single Scalar Metric*: Avoids pool-weighting bias where middle horizons are evaluated three times more frequently than edge horizons by defining:
    $$\text{MAE}_h = \text{mean absolute error at horizon } h$$
    $$\text{GATE\_VALUE} = \frac{1}{96} \sum_{h=1}^{96} \text{MAE}_h$$
    All 96 horizons are strictly required to contribute non-null MAEs (preventing silent denominator division by 95).
- **Evaluation Verdict Status (ADR-020)**:
  - The previously considered threshold of `35.000 gCO2/kWh` was derived from the candidate's own validation score (33.815 gCO2/kWh plus 3.5%) and was therefore invalid as an external gate. A model cannot be judged against a bar computed from itself; the first scoring is void, and Phase P3 closes with **no gate verdict (neither a pass nor a fail)**.
  - On the frozen test split (frozen fixture v3, sha256 d99c3c35f64032a8aba5c694d4d91d41eec8cee0f6038b41acb9a174a6517c0f, archive commit 3617143, window 2026-09-05 to 2026-11-01, 15 origins; `2026-09-04 23:00 UTC` to `2026-10-31 00:00 UTC`), `lgbm-v3` scores `GATE_VALUE = 22.198 gCO2/kWh` vs persistence `53.741 gCO2/kWh`, seasonal-naive `51.495 gCO2/kWh`, and NESO operator `11.666 gCO2/kWh`, cutting error by 43.3% over `lgbm-v2` (`39.118 gCO2/kWh`, frozen fixture v2, restated from `39.032 gCO2/kWh` at commit `3617143`). Every number is quoted beside its exact origin window and fixture SHA-256.
  - *Benchmark Target Mutability & Frozen Fixtures (ADR-023, ADR-036)*: The split was previously frozen in origins, not in targets; targets were a snapshot of the archive at run time. Revisions in recent partitions caused GATE_VALUE to move from 39.043 to 39.032. ADR-023 froze both origins and targets into immutable evaluation fixtures (`data/eval/frozen_split_v1.parquet`, `frozen_split_v2.parquet`, and `frozen_split_v3.parquet`, sharing byte-for-byte identical ground truth and baseline columns), separating evaluation from live archive reconciliations into dual data planes.
  - In Phase P3 (ADR-020), `make eval` printed `GATE VERDICT: NONE - threshold invalid (ADR-020); no pass or fail is claimed` and exited `0` because no external bar existed yet. Under Phase P5/v3 (ADR-030, ADR-031, ADR-036), `make eval` (`python -m gridcast.cli eval`) evaluates `data/eval/frozen_split_v3.parquet` against `data/eval/gate_threshold.json` (`43.3379 gCO2/kWh`), prints the full provenance block (retaining the historical P3 note) followed by `GATE VERDICT: PASS` (since `22.198 <= 43.3379`, closing `74.97%` of the gap), and exits non-zero (`1`) on gate failure (`GATE VERDICT: FAIL`) or fixture SHA-256 mismatch. `make gate-negative` asserts rejection on `data/eval/negative_control.parquet`, and `make eval-serve` verifies cross-platform serve-path determinism (`SERVE GATE VERDICT: PASS`).
- **Phase P4/P5 Gate Specification (ADR-021, ADR-030)**:
  - Defined prior to Phase P4 training in terms of external quantities:
    > On the frozen evaluation split, with candidate, persistence and operator measured on identical periods:
    > the candidate must close at least 30 percent of the MAE gap between issue-anchored persistence and the
    > operator.
    >
    > gap = MAE_persistence - MAE_operator
    > required = MAE_persistence - 0.30 * gap
    > passes only if MAE_candidate <= required
  - Derived on the validation split only (`2026-06-05` to `2026-08-30`, 15 rolling origins: persistence 57.776, operator 9.649, gap 48.127, required 43.338). Wired in CI in Phase P5 (`.github/workflows/ci.yml` runs `make check`, `make eval`, `make gate-negative`, `make eval-serve`, and the `docker` verification job; `make eval-reproduce` remains manual/platform-scoped per ADR-031).

### Ingest

`gridcast` ingests half-hourly GB grid carbon intensity data, generation fuel mix, and previous-runs weather forecasts from official public APIs:
- **Carbon Intensity**: Official NESO Carbon Intensity API (`api.carbonintensity.org.uk/intensity`)
- **Generation Mix**: Official NESO Generation Mix API (`api.carbonintensity.org.uk/generation`)
- **Weather Forecasts (Legacy 2m temp, dropped per [ADR-018](docs/decisions.md))**: Open-Meteo previous-runs API (`temperature_2m_previous_day1` / `day2`).
- **3-Hub 100m Wind & Solar NWP (`data/nwp/`, active in `lgbm-v3`, [ADR-036](docs/decisions.md))**: Open-Meteo previous-runs API (`wind_speed_100m` and `shortwave_radiation` at `previous_day1` for `h <= 48` and `previous_day2` for `h > 48`) across Scotland, North Sea/Humber, and South England.

#### Data Layout

```
data/
  curated/     # Committed daily carbon intensity partitions (half-hourly)
  nwp/         # Committed daily 3-hub 100m wind & solar NWP partitions (hourly previous-runs)
  weather/     # Committed daily legacy 2m temperature partitions (hourly previous-runs)
  mix/         # Committed daily generation mix partitions (half-hourly fuel shares)
  cache/       # Ephemeral raw HTTP caches (http, weather, mix)
  audit/       # Gaps, source-gaps, and conflicts audit logs
```

- **Curated Intensity Schema Contract**:
  - `period_start_utc` (`datetime64[ns, UTC]`): Half-hour start timestamp in UTC (inclusive). Primary key.
  - `period_end_utc` (`datetime64[ns, UTC]`): Half-hour end timestamp in UTC (`to` exclusive).
  - `utc_date` (`object`, `datetime.date`): Calendar date of `period_start_utc` in UTC.
  - `local_date` (`object`, `datetime.date`): Calendar date of `period_start_utc` in `Europe/London`.
  - `forecast` (`Int32`, nullable): Operator's published forecast for the period, vintage unverified, in gCO2/kWh.
  - `actual` (`Int32`, nullable): Realised half-hourly intensity in gCO2/kWh.
  - `index` (`string`, nullable): Intensity category descriptor (`very low`, `low`, `moderate`, `high`, `very high`).
  - `ingested_at` (`datetime64[ns, UTC]`): Timestamp of ingestion run.
  - `first_seen_at` (`datetime64[ns, UTC]`, nullable): Timestamp when a realised actual was first observed for this period.
  - `forecast_first_seen_at` (`datetime64[ns, UTC]`, nullable): Timestamp when a forecast was first observed for this period (stamped on first non-null forecast, never overwritten).

- **Weather Schema Contract (`data/weather/date=YYYY-MM-DD.parquet`)**:
  - `period_start_utc` (`datetime64[ns, UTC]`): Hourly start timestamp in UTC.
  - `local_date` (`object`, `datetime.date`): Calendar date in `Europe/London`.
  - `temperature_2m_previous_day1` (`float64`): NWP 2-meter air temperature (°C) forecasted 24h prior (consumed by horizons h <= 48).
  - `temperature_2m_previous_day2` (`float64`): NWP 2-meter air temperature (°C) forecasted 48h prior (consumed by horizons h > 48).

- **Generation Mix Schema Contract (`data/mix/date=YYYY-MM-DD.parquet`)**:
  - `period_start_utc` (`datetime64[ns, UTC]`): Half-hourly start timestamp in UTC.
  - `local_date` (`object`, `datetime.date`): Calendar date in `Europe/London`.
  - Fuel share columns (`float64`): `wind`, `solar`, `gas`, `coal`, `nuclear`, `biomass`, `hydro`, `imports`, `other` (percentages summing to 100%).

- **Local-Day Partitioning & DST**:
  Partitions are addressed and partitioned by the `Europe/London` local calendar day (`date=<YYYY-MM-DD>.parquet`). Due to UK Daylight Saving Time (DST):
  - Normal day: exactly 48 half-hourly rows / 24 hourly weather rows.
  - Autumn clock change (clocks go back in October): exactly 50 half-hourly rows / 25 hourly weather rows.
  - Spring clock change (clocks go forward in March): exactly 46 half-hourly rows / 23 hourly weather rows.

- **Coverage & CLI Usage**:
  The repository maintains historical curated partitions from `2024-11-01` to the present day. Ingest coverage is managed and extended via the CLI:
  - `gridcast ingest [--days N | --catch-up | --start YYYY-MM-DD --end YYYY-MM-DD]`: Ingest carbon intensity (`--catch-up` computes `max(2, (today_london - latest_date).days + 2)` from the latest local partition).
  - `gridcast ingest --weather [--days N | --catch-up | --start YYYY-MM-DD --end YYYY-MM-DD]`: Ingest hourly weather forecasts.
  - `gridcast ingest --mix [--days N | --catch-up | --start YYYY-MM-DD --end YYYY-MM-DD]`: Ingest half-hourly generation mix.
  - `gridcast ingest --force`: Re-fetch and re-evaluate partitions that look complete.
  - `gridcast ingest --prune-cache`: Manually prune raw HTTP cache files older than 90 days.

- **Pending Observations, Missing Gaps, and Null Forecasts**:
  - A `null` actual value inside a partition means the observation was **not settled at ingest time** (intraday periods awaiting settlement). These values are naturally updated when downstream actuals publish.
  - A genuinely missing observation (an actual that has remained null for a period that ended more than 2 hours ago) or an omitted period withheld by upstream is audited and recorded in `data/audit/gaps.csv` (`local_date,period_start_utc,reason`) with reasons `missing_actual` or `missing_period`. Missing observations are never interpolated or synthesised.
  - A `null` forecast also occurs in the dataset (43 rows across three historical dates: `2025-01-12`, `2025-01-13`, and `2025-08-11`). On these dates, the upstream date endpoint (`/intensity/date`) emitted malformed/invalid JSON, and the `/intensity/{from}/{to}` range fallback endpoint had genuinely absent forecast values. These absent values are preserved as null rather than synthesised.
  - `data/audit/gaps.csv` is created only when a gap exists, which is why it may be absent in clean runs. When actuals publish downstream and a date is re-ingested with `--force`, stale `missing_actual` records are reconciled and removed, and the file is deleted if empty.

- **Auxiliary Store Coverage and Source Gaps (ADR-009)**:
  - Both auxiliary stores (`data/mix/` and `data/weather/`) are subject to the same strict completeness invariant as the curated intensity archive: every period is either present in storage or recorded in `data/audit/source-gaps.csv`.
  - Ingestion performs an automated post-fetch coverage check against the curated grid (`check_mix_coverage_and_retry`, `check_weather_coverage_and_retry`). For missing periods, targeted retries recover boundary straddling periods (e.g. `2024-12-31T23:30Z` and `2025-12-31T23:30Z` on month boundaries).
  - Periods that remain missing after retries because upstream returns empty payloads (`data: []`) are audited in `data/audit/source-gaps.csv` (`store,local_date,period_start_utc,reason`). In the current window, 25 generation mix periods grouped by `local_date` (2 on `2025-01-12`, 15 on `2025-01-13`, and 8 on `2025-08-11`; the partition for `2025-08-10` is complete at 48/48 periods) are documented source gaps (`upstream_empty`), while weather coverage is 100% complete.
  - At the point of use in feature extraction, mix feature columns reflect these 25 unrecoverable periods as nulls alongside the initial 96 warmup periods (at `t-48h`). These are reported transparently in `load_feature_sources()` and are never artificially imputed.

- **Upstream Retractions and Conflict Audit**:
  - When an incoming payload offers a null where a non-null observation already exists in storage, this indicates an upstream disagreement or retraction. Gridcast treats `actual` and `index` as an atomic observation, never overwriting existing non-null observations with incoming nulls.
  - Disagreements between upstream responses are logged once in `data/audit/conflicts.csv` (`local_date,period_start_utc,field,stored_value`) to keep retractions visible rather than silent.

- **Two-tier storage architecture & Cache Usability**:
  - **Raw HTTP cache buffer**: `data/cache/http/<YYYY-MM-DD>.json.gz` (gitignored, 90-day retention pruned automatically at the end of successful ingest runs).
  - **Curated partition table**: `data/curated/date=<YYYY-MM-DD>.parquet` (committed, append-only, deduplicated on primary key `period_start_utc`).
  - The raw HTTP cache is used only when the cached payload is *settled* (date is before today, has the expected row count for the DST type, and contains no null actuals for periods ended >2 hours ago). Today is always fetched live.

### How to Load the Dataset

`pd.read_parquet("data/curated")` is the supported loader and works out-of-the-box because `data/curated/` holds only pure Parquet partition files (`date=*.parquet`); audit CSV files live separately in `data/audit/`. If you load via filesystem globbing instead of directory loading, match `data/curated/date=*.parquet`.

```python
import datetime
import pandas as pd

# Load the entire curated dataset directly from the partition directory
df = pd.read_parquet("data/curated")

# Sanity check: historical backfill begins 2024-11-01 (731 partitions = 35,088 rows through 2026-11-01)
# and grows nightly with new daily partitions
assert len(df) >= 35088, f"Unexpected row count: {len(df)}"
assert df["local_date"].min() == datetime.date(2024, 11, 1)
assert df["period_start_utc"].is_monotonic_increasing, "Dataset must be sorted by period_start_utc"
print(f"Loaded {len(df):,} rows successfully across {df['local_date'].nunique()} daily partitions.")
```

**Temporal Indexing and Daylight Saving Time (DST)**:
- Always sort and filter using `period_start_utc`, which is UTC-aware and strictly monotonic.
- When shifting or lagging by 24 hours (e.g. for seasonal day-ahead features), **use a time offset** (e.g. `df.set_index("period_start_utc").shift(freq="24h")` or join on `period_start_utc - pd.Timedelta(hours=24)`), **not a fixed 48-row shift** (`shift(48)`). Because UK clock changes occur in March and October, local days contain 46 rows (spring clock change) or 50 rows (autumn clock change).

**Audit Files**:
Audit logs are stored in `data/audit/` and created lazily only when anomalies occur:
- `data/audit/gaps.csv`: Records genuinely missing observations (`missing_actual` when an actual remains unpublished >2 hours post period end) or omitted periods withheld by upstream (`missing_period`). When downstream actuals publish and a date is re-ingested with `--force`, stale `missing_actual` entries are automatically reconciled and dropped, and the file is deleted if no gaps remain.
- `data/audit/source-gaps.csv`: Records settlement periods genuinely absent from auxiliary stores (`mix` or `weather`) where the upstream API returned empty responses (`upstream_empty`) after targeted boundary retries. Created lazily, automatically reconciled if data appears on subsequent re-ingestion, and strictly verified by `make data-check`.
- `data/audit/conflicts.csv`: Records upstream retractions where an incoming payload presents a null value for a period where a non-null observation is already stored in curated partitions.

Phase milestones:
- `make serve` runs the FastAPI forecast prediction service (`python -m gridcast.cli serve --run`, P4).
- `make docker` builds the multi-stage, non-root (`UID 10001`) production Docker image `gridcast:latest` (P5).
- `make train`, `make eval`, `make eval-serve`, and `make gate-negative` are active automation targets (P3/P5/P6).
- `gridcast forecast` issues both `lgbm-v3` and `persistence-v0` forecasts (capturing live NESO `/fw48h` issue-time snapshots per ADR-035); `gridcast score` updates `data/scoreboard/scores.csv`, `docs/scoreboard.md`, and `docs/index.html` (P7).

### Serving API (Phase P4)

The prediction service is served by FastAPI + uvicorn, exposing six contracts:

- **`GET /health`**: Liveness probe. Returns HTTP 200 while the process is up and the model booster is loaded; exposes `status="healthy"`, `model_version`, `training_date`, `training_window`, `content_sha256`, `feature_count`, `interval_sha256`, `data_freshness_at`, `served_issue_time`, and `is_current_issue`.
- **`GET /ready`**: Readiness probe (routing signal). Returns HTTP 200 while any buildable issue can be served; returns HTTP 503 Service Unavailable only when nothing is servable. Publish lateness is observability, not routing: exposes `publish_status` ("on_time" | "late"), `publish_deadline_utc` ("11:00 UTC", derived from a single constant), and `is_current_issue`, accompanied by `gridcast_publish_lateness_seconds` (negative before deadline) and `gridcast_served_issue_age_seconds` in `/metrics`.
- **`GET /forecast?hours=48`**: Returns half-hourly forecast points in a response envelope with `issue_time`, `generated_at`, `is_current_issue`, `contains_future_points`, `retrospective_horizons`, `hours`, `model_version`, `content_sha256`, `interval_sha256`, `model_hash`, `interval_hash`, `generation`, `state_version`, and `points`. Anchors (`date` or `issue_time`) are strictly enforced at the boundary to 00:00 Europe/London across timezones and offsets; non-midnight anchors, naive timestamps, or invalid dates return HTTP 422 with structured errors without reflecting inputs or host paths. Any `issue_time` without an explicit UTC offset (including date-only) is rejected with HTTP 422, requiring an explicit offset and pointing to `date=YYYY-MM-DD` as the supported form for date-only queries. A literal `+` arrives as a space and is read as an offset sign; percent-encode it as `%2B`. When `is_current_issue` is false, includes `fallback_reason` naming the null feature and date. Parameter `hours` is anchor-relative, counted strictly from the anchor (never from now), and validated to 1..48 integer (invalid inputs return HTTP 422 with accepted range `[1, 48]`). For `hours` in 1..48, `len(points) == hours * 2` with timestamps increasing at exactly 30 minutes; each point includes `horizon`, `timestamp`, `target_time`, `value`, `lower`, and `upper` where `lower <= value <= upper` and `value >= 0`. Features are cached in a bounded cache keyed by `(issue_time, model_sha256, curated_freshness)`.
- **`GET /metrics`**: Prometheus text exposition format containing request counts (`gridcast_requests_total`), latency histogram (`gridcast_request_duration_seconds`), served issue age (`gridcast_served_issue_age_seconds`), publish lateness (`gridcast_publish_lateness_seconds`), and last measured MAE macro mean (`gridcast_last_measured_mae` with `plane="live_scoreboard"` and `horizons` labels) computed from live `data/scoreboard/scores.csv`, accompanied by companion sample size gauge (`gridcast_last_measured_mae_samples{series,plane}`). Endpoint cardinality is `{"/forecast", "/health", "/metrics", "/model", "/ready", "/reload", "unmatched"}`, strictly bounded to the registered application routes plus `"unmatched"`.
- **`GET /model`**: Exposes JSON matching `MODEL_CARD.md`: `version` (`lgbm-v3`), content `sha256` (`3ae480fe...`), `training_window` (`2024-11-08 to 2026-11-30`), `feature_count` (39), `interval_sha256`, and monotonic `generation`.
- **`POST /reload`**: Reloads model and interval artifacts under snapshot swap. Authenticated exclusively via `Authorization: Bearer <token>` header (or `X-Reload-Token`) using constant-time `secrets.compare_digest` (query parameters and JSON body tokens are strictly rejected). Returns HTTP 401 for a missing or wrong token when configured; HTTP 503 if unconfigured (endpoint closed); HTTP 200 on success; HTTP 422 if reloaded booster features do not match the canonical feature set or interval quantiles violate 96-horizon `q10 <= 0.0 <= q90` invariants; HTTP 500 on missing or unreadable artifact (returning generic error detail without host paths or filenames while keeping the active in-memory booster intact).

**Prediction Intervals**:
Prediction intervals are calibrated using per-horizon empirical residual quantiles from the **validation split only** (`2026-06-05` to `2026-08-30`, 87 daily issue dates, 8,352 points), written to `data/models/interval_v3.json`. Bounds are defined by `lower = pred + q10(h)` and `upper = pred + q90(h)`. Empirical coverage on the validation split is **79.31%** (**80.49%** on the frozen test split). 87 summer samples per horizon understate winter volatility; calibration is descriptive, not a guarantee. Long-horizon lower bounds can legitimately be negative after refreeze; `lower >= 0` is not clamped. `data/eval` is never used for calibration to prevent leakage.

**Source Gap Policy**:
The request path shares the canonical builder `build_example_frame`. If any required feature contains null values due to an upstream source gap, the service refuses the request with named structured error `FeatureSourceGapError` (HTTP 503), reporting the corrupted features and timestamp without exposing internal directory paths. No silent NaNs reach the model.

**Operational Characteristics & Serving Contract (ADR-025, ADR-026, ADR-028, ADR-029)**:
- Today's issue becomes buildable only after the nightly ingest lands (~08:50-09:36 UTC, ahead of the `11:00 UTC` publish deadline) because `actual_recent_3h` requires the previous day's 21:00 actual.
- Prior to that, the service serves the newest buildable issue and labels it with `is_current_issue: false`, `fallback_reason`, and `retrospective_horizons`.
- Horizons earlier than publication time are retrospective (`target_time < generated_at`).
- Anchors are strictly fixed at 00:00 Europe/London; non-00:00 Europe/London timestamps return HTTP 422 at the serving boundary. Arbitrary anchors would require a multi-anchor model trained across a spread of anchor hours, with its own fixture - not a serving-time change.
- Refusing to build with a null feature is deliberate: imputing missing actuals would be fabrication.
- State reload mechanism: one immutable snapshot reference (`ModelSnapshot`), read once per request; the writer lock serialises reload writers across the whole reload (artifact load, generation increment, and snapshot swap) across the read-modify-write so generations are strictly increasing and unique, while readers remain lock-free, observing an internally consistent snapshot without reader locks.

### Container Usage and CI Gate (Phase P5)

Phase P5 packages `gridcast` as a multi-stage, non-root production Docker image (`Dockerfile`, built via `make docker`) and enforces accuracy and container gates in `.github/workflows/ci.yml`:

- **Base Image & Lockfile**: Both builder and runtime stages pin `python:3.10-slim` by SHA-256 digest (`sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d`). Runtime dependencies are hash-verified (`pip install --require-hashes --no-deps -r requirements.lock`, 30 Linux packages; `httpx2` used by Starlette `TestClient` is isolated to `[project.optional-dependencies].dev` in `pyproject.toml`). The runtime stage installs `libgomp1` for LightGBM, runs as non-root user `gridcast` (`UID/GID 10001`), exposes port `8000` with a `/health` `HEALTHCHECK`, and is verified `< 400 MB` in CI.
- **Startup Integrity (`data/models/runtime.json`)**: `runtime.json` pins `lightgbm_version` (`4.7.0`), `model_sha256` (`3ae480fe...`), and `interval_sha256` (`d19cc165...`). `verify_startup_environment()` runs at Docker image build time and service startup, refusing to boot if `runtime.json` is missing/invalid or if the installed `lightgbm` version or artifact SHA-256 digests mismatch.
- **Baked Snapshot & Read-Only Data Mounts (ADR-034, ADR-036)**: `.dockerignore` excludes `data/weather/`, `data/audit/`, `data/cache/`, `tests/`, and `docs/`, while `Dockerfile` copies the committed `data/curated/`, `data/mix/`, `data/nwp/`, and `data/scoreboard/` snapshot into `/app/data/` so stateless container platforms (such as Render) serve HTTP `200` on `/health`, `/ready`, and `/forecast` immediately on boot. When running with live host-updated partitions, mount `data/curated`, `data/mix`, `data/nwp`, and `data/scoreboard` read-only (`:ro`) to overlay the baked snapshot; serving paths perform zero filesystem writes. Always run with a single worker / replica (`--workers 1` / `replicas: 1`) because `ModelSnapshot` reload state and the Prometheus metrics registry are held in-process.
- **Reload Authentication (`GRIDCAST_RELOAD_TOKEN`)**: Pass `-e GRIDCAST_RELOAD_TOKEN="<secret>"` to arm `POST /reload` (via `Authorization: Bearer <secret>` or `X-Reload-Token` header). When unset, `POST /reload` remains closed (HTTP 503).

Run the containerised service with read-only operational mounts:

```bash
make docker
docker run --rm -p 8000:8000 \
  -e GRIDCAST_RELOAD_TOKEN="replace-with-secret-token" \
  -v "$PWD/data/curated:/app/data/curated:ro" \
  -v "$PWD/data/mix:/app/data/mix:ro" \
  -v "$PWD/data/nwp:/app/data/nwp:ro" \
  -v "$PWD/data/scoreboard:/app/data/scoreboard:ro" \
  gridcast:latest
```

Run the cross-platform serve-path determinism gate inside the container:

```bash
docker run --rm \
  -v "$PWD/data/curated:/app/data/curated:ro" \
  -v "$PWD/data/mix:/app/data/mix:ro" \
  -v "$PWD/data/nwp:/app/data/nwp:ro" \
  gridcast:latest python -m gridcast.cli eval-serve
```

- **CI Pipeline (`.github/workflows/ci.yml`)**:
  - `gate` job runs `make check` (`lint`, `typecheck`, `test`, `data-check`), `make eval` (asserting `GATE VERDICT: PASS` and pinned fixture SHA-256), `make gate-negative` (asserting rejection), `make eval-serve` (asserting `SERVE GATE VERDICT: PASS`, `0.00000000` delta, pinned model and prediction SHA-256s), and `git diff --exit-code`. `make eval-reproduce` is kept manual/platform-scoped per ADR-031.
  - `docker` job runs `make docker`, checks image size `< 400 MB`, verifies `id -u == 10001`, runs in-container `eval-serve` with `:ro` mounts, and smoke-tests `/health`, `/ready`, `/model`, `/metrics`, `/forecast?hours=48`, and `/reload` (`401` unauthenticated, `200` with `GRIDCAST_RELOAD_TOKEN`).

### Deployment (Render + GitHub Pages, Phase P7)

- **Render (`render.yaml`)**: Defines a single-instance free-tier Docker web service (`type: web`, `name: gridcast`, `runtime: docker`, `plan: free`, `dockerfilePath: ./Dockerfile`, `numInstances: 1`, `healthCheckPath: /health`, `autoDeploy: true`, with `PORT=8000` and `GRIDCAST_RELOAD_TOKEN` marked `sync: false`). Because `Dockerfile` bakes the committed `data/curated/`, `data/mix/`, `data/nwp/`, and `data/scoreboard/` snapshot, the Blueprint is ready in the repo; live hosting requires connecting the repository as a Render Blueprint and setting `GRIDCAST_RELOAD_TOKEN` in Render (no live Render URL is deployed yet).
- **GitHub Pages (`docs/index.html` + `.github/workflows/nightly.yml`)**: Live at **[https://dash3210.github.io/gridcast/](https://dash3210.github.io/gridcast/)** (`main /docs`). Every nightly workflow run executes `make ingest` (curated, mix, and 3-hub NWP), issues both `persistence-v0` and `lgbm-v3` forecasts with live NESO `/fw48h` snapshots via `gridcast forecast`, scores settled targets via `gridcast score`, and deterministically regenerates `docs/scoreboard.md` and the zero-dependency static HTML/CSS/SVG report `docs/index.html`, automatically redeploying Pages.

## Layout

```
gridcast/
|-- .dockerignore         # Excludes weather, audit, cache, tests, and docs from Docker build context
|-- .gitattributes        # Binary/LF attributes for Parquet and pinned model artifacts
|-- .github/
|   `-- workflows/
|       |-- ci.yml        # CI gate (check, eval, gate-negative, eval-serve) and docker jobs
|       `-- nightly.yml   # Scheduled ingest, dual-model forecast, and scoreboard/Pages update
|-- Dockerfile            # Multi-stage, non-root (UID 10001) production container (< 400 MB)
|-- LICENSE               # MIT License
|-- Makefile              # Automation recipes restricted to cmd/sh common subset
|-- MODEL_CARD.md         # Model lineage, serving contracts, failure modes, and pinned metrics
|-- pyproject.toml        # PEP 621 package metadata, dependencies, and tool configurations
|-- README.md             # Project overview, live scoreboard, status tracking, and module guide
|-- render.yaml           # Render free-tier single-instance Docker deployment blueprint
|-- requirements.lock     # Hash-pinned Linux runtime lockfile (30 packages) for Docker builds
|-- docs/
|   |-- ablations/        # Ablation study records
|   |-- decisions.md      # Architecture Decision Records (ADRs)
|   |-- index.html        # Deterministic static GitHub Pages scoreboard (HTML/CSS/inline SVG)
|   `-- scoreboard.md     # Live forecast-vs-actual Markdown scoreboard report
|-- src/
|   `-- gridcast/
|       |-- py.typed      # PEP 561 marker for inline type annotations
|       |-- __init__.py   # Package version resolution from metadata
|       |-- __main__.py   # Module entry point (`python -m gridcast`)
|       |-- _phase.py     # Loud exit helper for unimplemented phase milestones
|       |-- cli.py        # CLI entry point routing subcommands and evaluation gates
|       |-- ingest.py     # Half-hourly API data ingest to Parquet partitions (P1)
|       |-- holidays.py   # Static UK bank holiday register (2024-2027)
|       |-- features.py   # Feature engineering and temporal/operational leakage guards (P2)
|       |-- models.py     # LightGBM model, baselines, and pinned artifact hashes (P3/P5)
|       |-- backtest.py   # Backtesting engine, fixture gate, and eval-serve verifier (P3/P5)
|       |-- scoreboard.py # Live forecast generation and settled-target scoring (P4/P7)
|       `-- serve.py      # FastAPI service, startup verification, and API endpoints (P4/P5)
|-- tests/
|   |-- fixtures/         # Static API payload and platform determinism fixtures
|   |-- conftest.py       # Shared pytest configuration
|   |-- helpers.py        # Test helpers
|   |-- test_ablation_weather.py      # Pre-registered weather ablation tests
|   |-- test_backtest.py              # Backtest engine and per-platform determinism tests
|   |-- test_data_integrity.py        # Completeness, schema, and audit invariants (`make data-check`)
|   |-- test_eval_fixture.py          # Frozen fixture integrity and `eval-serve` tests
|   |-- test_features.py              # Feature correctness and leakage invariance tests
|   |-- test_gate.py                  # Accuracy gate threshold and negative control tests
|   |-- test_ingest.py                # Unit and integration tests for ingest pipeline and schema
|   |-- test_model_card_consistency.py # Cross-doc figure and fixture hash consistency tests
|   |-- test_models.py                # Model training and provenance tests
|   |-- test_scoreboard.py            # Live scoreboard generation and scoring tests
|   |-- test_serve_api.py             # FastAPI endpoint, reload, and startup integrity tests
|   |-- test_serve_servability.py     # Serving feature parity and servability checks
|   `-- test_smoke.py                 # Package metadata, CLI routing, and gating smoke tests
`-- data/
    |-- audit/            # Audited anomalies: gaps.csv, source-gaps.csv, conflicts.csv (created lazily)
    |-- cache/
    |   `-- http/         # Raw gzipped HTTP cache replay buffer (gitignored, 90-day retention)
    |-- curated/          # Committed append-only daily carbon intensity Parquet partitions
    |-- eval/             # Frozen evaluation fixtures (`frozen_split_v3.parquet`/`.json`, historical `v1/v2`, `gate_threshold.json`, `negative_control.parquet`)
    |-- mix/              # Committed daily generation mix Parquet partitions
    |-- models/           # Pinned production artifacts (`lgbm_model.txt`, `interval_v3.json`, `runtime.json`)
    |-- nwp/              # Committed 3-hub 100m wind & solar NWP Parquet partitions (`previous_runs` + forward `live_forecast`)
    |-- scoreboard/       # Live scoreboard forecasts (`forecasts.parquet`) and scores (`scores.csv`)
    `-- weather/          # Committed daily weather forecast Parquet partitions
```

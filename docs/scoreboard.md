# Scoreboard

scoreboard started 2026-11-02; consecutive days recorded: 30

## Live Model Performance (All Settled Points)

### lgbm-v2

- **Date range covered:** 2026-11-16 to 2026-12-08
- **Scored points:** 1920
- **Model MAE (macro mean, h=1..96):** 33.18
- **Model MAE (row mean):** 33.18
- **Operator vintage breakdown:** snapshot_at_issue: 0, archive_at_scoring: 0, none: 1920

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 480 | 28.31 |
| 12–24h | 480 | 30.21 |
| 24–36h | 480 | 41.70 |
| 36–48h | 480 | 32.50 |

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2026-12-31
- **Scored points:** 987
- **Model MAE (macro mean, h=1..96):** 22.24
- **Model MAE (row mean):** 22.03
- **Operator vintage breakdown:** snapshot_at_issue: 678, archive_at_scoring: 0, none: 309

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 296 | 19.68 |
| 12–24h | 251 | 22.46 |
| 24–36h | 237 | 22.57 |
| 36–48h | 203 | 24.30 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-31
- **Scored points:** 4827
- **Model MAE (macro mean, h=1..96):** 35.92
- **Model MAE (row mean):** 35.78
- **Operator vintage breakdown:** snapshot_at_issue: 1116, archive_at_scoring: 33, none: 3678

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 1256 | 27.65 |
| 12–24h | 1211 | 34.77 |
| 24–36h | 1197 | 40.60 |
| 36–48h | 1163 | 40.64 |

## Snapshot at Issue (Verified Vintage)

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2026-12-31
- **Scored points:** 678
- **Model MAE:** 23.27
- **Operator MAE (at issue):** 25.93
- **Skill vs Operator:** +10.25%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 37 | 22.36 | 12.27 | -82.24% |
| 12–24h | 209 | 23.32 | 23.35 | +0.16% |
| 24–36h | 237 | 22.57 | 29.56 | +23.63% |
| 36–48h | 195 | 24.25 | 26.88 | +9.79% |

### persistence-v0

- **Date range covered:** 2026-12-07 to 2026-12-31
- **Scored points:** 1116
- **Model MAE:** 38.30
- **Operator MAE (at issue):** 23.07
- **Skill vs Operator:** -66.03%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 68 | 24.21 | 9.87 | -145.31% |
| 12–24h | 334 | 35.77 | 19.79 | -80.71% |
| 24–36h | 381 | 40.50 | 27.32 | -48.23% |
| 36–48h | 333 | 41.20 | 24.18 | -70.37% |

## Archive at Scoring (Vintage Unverified)

> Published NESO forecast for the same periods, vintage unverified.
> Refusing to aggregate across sources; not eligible for skill comparison.

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-11-02
- **Scored points:** 33
- **Model MAE:** 24.67
- **Operator MAE (vintage unverified):** 9.15

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE |
|---|---|---|---|
| 0–12h | 24 | 27.33 | 10.21 |
| 12–24h | 9 | 17.56 | 6.33 |
| 24–36h | 0 | N/A | N/A |
| 36–48h | 0 | N/A | N/A |

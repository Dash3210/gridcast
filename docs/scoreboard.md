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

- **Date range covered:** 2026-12-07 to 2026-12-19
- **Scored points:** 671
- **Model MAE (macro mean, h=1..96):** 21.36
- **Model MAE (row mean):** 21.41
- **Operator vintage breakdown:** snapshot_at_issue: 435, archive_at_scoring: 0, none: 236

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 197 | 20.60 |
| 12–24h | 168 | 18.04 |
| 24–36h | 162 | 24.37 |
| 36–48h | 144 | 23.10 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-19
- **Scored points:** 4031
- **Model MAE (macro mean, h=1..96):** 38.11
- **Model MAE (row mean):** 38.01
- **Operator vintage breakdown:** snapshot_at_issue: 487, archive_at_scoring: 33, none: 3511

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 1037 | 29.47 |
| 12–24h | 1008 | 36.18 |
| 24–36h | 1002 | 43.96 |
| 36–48h | 984 | 42.84 |

## Snapshot at Issue (Verified Vintage)

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2026-12-19
- **Scored points:** 435
- **Model MAE:** 21.84
- **Operator MAE (at issue):** 29.43
- **Skill vs Operator:** +25.78%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 9 | 13.89 | 14.89 | +6.71% |
| 12–24h | 126 | 17.99 | 24.46 | +26.45% |
| 24–36h | 162 | 24.37 | 32.59 | +25.21% |
| 36–48h | 138 | 22.91 | 31.21 | +26.59% |

### persistence-v0

- **Date range covered:** 2026-12-07 to 2026-12-19
- **Scored points:** 487
- **Model MAE:** 53.74
- **Operator MAE (at issue):** 29.44
- **Skill vs Operator:** -82.55%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 9 | 21.11 | 14.89 | -41.79% |
| 12–24h | 131 | 48.14 | 24.98 | -92.67% |
| 24–36h | 186 | 58.50 | 33.16 | -76.44% |
| 36–48h | 161 | 54.62 | 29.58 | -84.67% |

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

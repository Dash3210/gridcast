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

- **Date range covered:** 2026-12-07 to 2026-12-26
- **Scored points:** 791
- **Model MAE (macro mean, h=1..96):** 22.24
- **Model MAE (row mean):** 22.04
- **Operator vintage breakdown:** snapshot_at_issue: 521, archive_at_scoring: 0, none: 270

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 246 | 19.42 |
| 12–24h | 203 | 22.12 |
| 24–36h | 187 | 23.57 |
| 36–48h | 155 | 24.24 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-26
- **Scored points:** 4343
- **Model MAE (macro mean, h=1..96):** 38.66
- **Model MAE (row mean):** 38.48
- **Operator vintage breakdown:** snapshot_at_issue: 729, archive_at_scoring: 33, none: 3581

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 1134 | 29.53 |
| 12–24h | 1091 | 37.12 |
| 24–36h | 1075 | 44.04 |
| 36–48h | 1043 | 43.89 |

## Snapshot at Issue (Verified Vintage)

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2026-12-26
- **Scored points:** 521
- **Model MAE:** 23.35
- **Operator MAE (at issue):** 27.70
- **Skill vs Operator:** +15.71%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 24 | 18.35 | 15.38 | -19.32% |
| 12–24h | 161 | 23.14 | 23.19 | +0.23% |
| 24–36h | 187 | 23.57 | 29.75 | +20.79% |
| 36–48h | 149 | 24.11 | 31.98 | +24.62% |

### persistence-v0

- **Date range covered:** 2026-12-07 to 2026-12-26
- **Scored points:** 729
- **Model MAE:** 52.29
- **Operator MAE (at issue):** 25.99
- **Skill vs Operator:** -101.16%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 38 | 34.58 | 13.24 | -161.23% |
| 12–24h | 214 | 48.32 | 20.75 | -132.85% |
| 24–36h | 259 | 54.73 | 29.86 | -83.27% |
| 36–48h | 218 | 56.37 | 28.77 | -95.97% |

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

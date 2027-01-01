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

- **Date range covered:** 2026-12-07 to 2027-01-01
- **Scored points:** 1085
- **Model MAE (macro mean, h=1..96):** 21.51
- **Model MAE (row mean):** 21.32
- **Operator vintage breakdown:** snapshot_at_issue: 755, archive_at_scoring: 0, none: 330

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 321 | 18.90 |
| 12–24h | 275 | 21.81 |
| 24–36h | 262 | 22.02 |
| 36–48h | 227 | 23.33 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2027-01-01
- **Scored points:** 4925
- **Model MAE (macro mean, h=1..96):** 35.56
- **Model MAE (row mean):** 35.42
- **Operator vintage breakdown:** snapshot_at_issue: 1193, archive_at_scoring: 33, none: 3699

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 1281 | 27.61 |
| 12–24h | 1235 | 34.26 |
| 24–36h | 1222 | 40.29 |
| 36–48h | 1187 | 40.05 |

## Snapshot at Issue (Verified Vintage)

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2027-01-01
- **Scored points:** 755
- **Model MAE:** 22.51
- **Operator MAE (at issue):** 27.41
- **Skill vs Operator:** +17.90%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 42 | 21.52 | 14.90 | -44.36% |
| 12–24h | 233 | 22.46 | 26.40 | +14.94% |
| 24–36h | 262 | 22.02 | 31.15 | +29.30% |
| 36–48h | 218 | 23.33 | 26.42 | +11.70% |

### persistence-v0

- **Date range covered:** 2026-12-07 to 2027-01-01
- **Scored points:** 1193
- **Model MAE:** 36.78
- **Operator MAE (at issue):** 24.19
- **Skill vs Operator:** -52.02%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 73 | 22.99 | 11.55 | -99.05% |
| 12–24h | 358 | 33.93 | 22.02 | -54.12% |
| 24–36h | 406 | 39.58 | 28.49 | -38.94% |
| 36–48h | 356 | 39.28 | 24.08 | -63.11% |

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

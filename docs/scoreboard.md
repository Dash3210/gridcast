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

- **Date range covered:** 2026-12-07 to 2026-12-18
- **Scored points:** 575
- **Model MAE (macro mean, h=1..96):** 21.40
- **Model MAE (row mean):** 21.47
- **Operator vintage breakdown:** snapshot_at_issue: 356, archive_at_scoring: 0, none: 219

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 173 | 21.31 |
| 12–24h | 144 | 16.16 |
| 24–36h | 138 | 25.64 |
| 36–48h | 120 | 23.25 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-18
- **Scored points:** 3935
- **Model MAE (macro mean, h=1..96):** 38.29
- **Model MAE (row mean):** 38.19
- **Operator vintage breakdown:** snapshot_at_issue: 408, archive_at_scoring: 33, none: 3494

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 1013 | 29.78 |
| 12–24h | 984 | 36.34 |
| 24–36h | 978 | 44.17 |
| 36–48h | 960 | 42.86 |

## Snapshot at Issue (Verified Vintage)

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2026-12-18
- **Scored points:** 356
- **Model MAE:** 21.83
- **Operator MAE (at issue):** 26.96
- **Skill vs Operator:** +19.01%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 1 | 21.25 | 11.00 | -93.20% |
| 12–24h | 102 | 15.32 | 20.75 | +26.19% |
| 24–36h | 138 | 25.64 | 29.31 | +12.52% |
| 36–48h | 115 | 23.05 | 29.78 | +22.61% |

### persistence-v0

- **Date range covered:** 2026-12-07 to 2026-12-18
- **Scored points:** 408
- **Model MAE:** 57.72
- **Operator MAE (at issue):** 27.28
- **Skill vs Operator:** -111.54%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 1 | 38.00 | 11.00 | -245.45% |
| 12–24h | 107 | 52.34 | 21.57 | -142.63% |
| 24–36h | 162 | 61.92 | 30.45 | -103.34% |
| 36–48h | 138 | 57.10 | 28.12 | -103.09% |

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

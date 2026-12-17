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

- **Date range covered:** 2026-12-07 to 2026-12-17
- **Scored points:** 535
- **Model MAE (macro mean, h=1..96):** 22.51
- **Model MAE (row mean):** 22.52
- **Operator vintage breakdown:** snapshot_at_issue: 332, archive_at_scoring: 0, none: 203

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 159 | 22.84 |
| 12–24h | 132 | 16.68 |
| 24–36h | 124 | 27.62 |
| 36–48h | 120 | 23.25 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-17
- **Scored points:** 3895
- **Model MAE (macro mean, h=1..96):** 38.28
- **Model MAE (row mean):** 38.19
- **Operator vintage breakdown:** snapshot_at_issue: 384, archive_at_scoring: 33, none: 3478

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 999 | 29.89 |
| 12–24h | 972 | 36.30 |
| 24–36h | 964 | 44.02 |
| 36–48h | 960 | 42.86 |

## Snapshot at Issue (Verified Vintage)

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2026-12-13
- **Scored points:** 332
- **Model MAE:** 22.82
- **Operator MAE (at issue):** 26.15
- **Skill vs Operator:** +12.74%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 1 | 21.25 | 11.00 | -93.20% |
| 12–24h | 92 | 16.08 | 19.45 | +17.29% |
| 24–36h | 124 | 27.62 | 27.88 | +0.95% |
| 36–48h | 115 | 23.05 | 29.78 | +22.61% |

### persistence-v0

- **Date range covered:** 2026-12-07 to 2026-12-16
- **Scored points:** 384
- **Model MAE:** 58.12
- **Operator MAE (at issue):** 26.60
- **Skill vs Operator:** -118.47%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 1 | 38.00 | 11.00 | -245.45% |
| 12–24h | 97 | 52.92 | 20.41 | -159.24% |
| 24–36h | 148 | 62.62 | 29.36 | -113.30% |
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

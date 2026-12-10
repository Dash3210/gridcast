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

- **Date range covered:** 2026-12-07 to 2026-12-10
- **Scored points:** 304
- **Model MAE (macro mean, h=1..96):** 22.12
- **Model MAE (row mean):** 21.83
- **Operator vintage breakdown:** snapshot_at_issue: 192, archive_at_scoring: 0, none: 112

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 96 | 21.26 |
| 12–24h | 80 | 16.13 |
| 24–36h | 72 | 25.38 |
| 36–48h | 56 | 26.37 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-10
- **Scored points:** 3568
- **Model MAE (macro mean, h=1..96):** 36.94
- **Model MAE (row mean):** 36.86
- **Operator vintage breakdown:** snapshot_at_issue: 192, archive_at_scoring: 33, none: 3343

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 912 | 29.57 |
| 12–24h | 896 | 34.60 |
| 24–36h | 888 | 42.10 |
| 36–48h | 872 | 41.47 |

## Snapshot at Issue (Verified Vintage)

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2026-12-10
- **Scored points:** 192
- **Model MAE:** 21.88
- **Operator MAE (at issue):** 23.88
- **Skill vs Operator:** +8.36%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 1 | 21.25 | 11.00 | -93.20% |
| 12–24h | 65 | 14.52 | 15.60 | +6.95% |
| 24–36h | 72 | 25.38 | 27.61 | +8.10% |
| 36–48h | 54 | 26.09 | 29.09 | +10.31% |

### persistence-v0

- **Date range covered:** 2026-12-07 to 2026-12-10
- **Scored points:** 192
- **Model MAE:** 52.63
- **Operator MAE (at issue):** 23.88
- **Skill vs Operator:** -120.44%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 1 | 38.00 | 11.00 | -245.45% |
| 12–24h | 65 | 41.98 | 15.60 | -169.13% |
| 24–36h | 72 | 58.60 | 27.61 | -112.22% |
| 36–48h | 54 | 57.76 | 29.09 | -98.54% |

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

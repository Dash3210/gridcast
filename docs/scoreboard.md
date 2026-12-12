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

- **Date range covered:** 2026-12-07 to 2026-12-12
- **Scored points:** 462
- **Model MAE (macro mean, h=1..96):** 22.39
- **Model MAE (row mean):** 22.52
- **Operator vintage breakdown:** snapshot_at_issue: 296, archive_at_scoring: 0, none: 166

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 135 | 23.48 |
| 12–24h | 120 | 16.20 |
| 24–36h | 111 | 28.57 |
| 36–48h | 96 | 22.10 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-12
- **Scored points:** 3726
- **Model MAE (macro mean, h=1..96):** 37.58
- **Model MAE (row mean):** 37.52
- **Operator vintage breakdown:** snapshot_at_issue: 296, archive_at_scoring: 33, none: 3397

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 951 | 29.72 |
| 12–24h | 936 | 36.65 |
| 24–36h | 927 | 42.87 |
| 36–48h | 912 | 41.10 |

## Snapshot at Issue (Verified Vintage)

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2026-12-12
- **Scored points:** 296
- **Model MAE:** 22.52
- **Operator MAE (at issue):** 27.08
- **Skill vs Operator:** +16.82%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 1 | 21.25 | 11.00 | -93.20% |
| 12–24h | 92 | 16.08 | 19.45 | +17.29% |
| 24–36h | 111 | 28.57 | 28.41 | -0.58% |
| 36–48h | 92 | 21.68 | 33.28 | +34.85% |

### persistence-v0

- **Date range covered:** 2026-12-07 to 2026-12-12
- **Scored points:** 296
- **Model MAE:** 53.99
- **Operator MAE (at issue):** 27.08
- **Skill vs Operator:** -99.40%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 1 | 38.00 | 11.00 | -245.45% |
| 12–24h | 92 | 54.63 | 19.45 | -180.94% |
| 24–36h | 111 | 59.23 | 28.41 | -108.53% |
| 36–48h | 92 | 47.21 | 33.28 | -41.84% |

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

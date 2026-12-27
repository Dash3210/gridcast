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

- **Date range covered:** 2026-12-07 to 2026-12-27
- **Scored points:** 873
- **Model MAE (macro mean, h=1..96):** 22.39
- **Model MAE (row mean):** 22.12
- **Operator vintage breakdown:** snapshot_at_issue: 600, archive_at_scoring: 0, none: 273

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 255 | 19.16 |
| 12–24h | 227 | 21.14 |
| 24–36h | 212 | 23.24 |
| 36–48h | 179 | 26.23 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-27
- **Scored points:** 4441
- **Model MAE (macro mean, h=1..96):** 38.05
- **Model MAE (row mean):** 37.88
- **Operator vintage breakdown:** snapshot_at_issue: 808, archive_at_scoring: 33, none: 3600

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 1159 | 29.14 |
| 12–24h | 1115 | 36.55 |
| 24–36h | 1100 | 43.31 |
| 36–48h | 1067 | 43.17 |

## Snapshot at Issue (Verified Vintage)

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2026-12-27
- **Scored points:** 600
- **Model MAE:** 23.31
- **Operator MAE (at issue):** 25.47
- **Skill vs Operator:** +8.49%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 31 | 16.92 | 14.10 | -19.99% |
| 12–24h | 185 | 21.81 | 22.44 | +2.84% |
| 24–36h | 212 | 23.24 | 26.89 | +13.55% |
| 36–48h | 172 | 26.17 | 29.04 | +9.89% |

### persistence-v0

- **Date range covered:** 2026-12-07 to 2026-12-27
- **Scored points:** 808
- **Model MAE:** 48.28
- **Operator MAE (at issue):** 24.51
- **Skill vs Operator:** -97.00%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 45 | 30.73 | 12.69 | -142.21% |
| 12–24h | 238 | 44.51 | 20.42 | -118.03% |
| 24–36h | 284 | 50.96 | 27.71 | -83.86% |
| 36–48h | 241 | 52.12 | 26.98 | -93.22% |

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

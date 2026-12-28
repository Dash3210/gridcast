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

- **Date range covered:** 2026-12-07 to 2026-12-28
- **Scored points:** 905
- **Model MAE (macro mean, h=1..96):** 21.99
- **Model MAE (row mean):** 21.86
- **Operator vintage breakdown:** snapshot_at_issue: 631, archive_at_scoring: 0, none: 274

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 255 | 19.16 |
| 12–24h | 227 | 21.14 |
| 24–36h | 220 | 23.49 |
| 36–48h | 203 | 24.30 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-28
- **Scored points:** 4541
- **Model MAE (macro mean, h=1..96):** 37.40
- **Model MAE (row mean):** 37.24
- **Operator vintage breakdown:** snapshot_at_issue: 888, archive_at_scoring: 33, none: 3620

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 1185 | 28.69 |
| 12–24h | 1139 | 35.97 |
| 24–36h | 1126 | 42.47 |
| 36–48h | 1091 | 42.45 |

## Snapshot at Issue (Verified Vintage)

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2026-12-27
- **Scored points:** 631
- **Model MAE:** 22.91
- **Operator MAE (at issue):** 24.68
- **Skill vs Operator:** +7.20%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 31 | 16.92 | 14.10 | -19.99% |
| 12–24h | 185 | 21.81 | 22.44 | +2.84% |
| 24–36h | 220 | 23.49 | 26.11 | +10.06% |
| 36–48h | 195 | 24.25 | 26.88 | +9.79% |

### persistence-v0

- **Date range covered:** 2026-12-07 to 2026-12-28
- **Scored points:** 888
- **Model MAE:** 44.73
- **Operator MAE (at issue):** 23.40
- **Skill vs Operator:** -91.10%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 52 | 27.83 | 11.62 | -139.57% |
| 12–24h | 262 | 41.28 | 19.28 | -114.14% |
| 24–36h | 310 | 47.26 | 27.04 | -74.82% |
| 36–48h | 264 | 48.49 | 25.56 | -89.74% |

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

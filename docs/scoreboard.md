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

- **Date range covered:** 2026-12-07 to 2026-12-30
- **Scored points:** 922
- **Model MAE (macro mean, h=1..96):** 22.04
- **Model MAE (row mean):** 21.87
- **Operator vintage breakdown:** snapshot_at_issue: 631, archive_at_scoring: 0, none: 291

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 272 | 19.36 |
| 12–24h | 227 | 21.14 |
| 24–36h | 220 | 23.49 |
| 36–48h | 203 | 24.30 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-30
- **Scored points:** 4731
- **Model MAE (macro mean, h=1..96):** 36.44
- **Model MAE (row mean):** 36.29
- **Operator vintage breakdown:** snapshot_at_issue: 1039, archive_at_scoring: 33, none: 3659

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 1232 | 28.12 |
| 12–24h | 1187 | 35.11 |
| 24–36h | 1173 | 41.28 |
| 36–48h | 1139 | 41.22 |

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

- **Date range covered:** 2026-12-07 to 2026-12-30
- **Scored points:** 1039
- **Model MAE:** 40.24
- **Operator MAE (at issue):** 21.98
- **Skill vs Operator:** -83.12%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 62 | 26.21 | 10.55 | -148.47% |
| 12–24h | 310 | 37.15 | 18.97 | -95.78% |
| 24–36h | 357 | 42.71 | 25.29 | -68.86% |
| 36–48h | 310 | 43.30 | 23.45 | -84.70% |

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

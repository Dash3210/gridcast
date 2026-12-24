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
- **Scored points:** 713
- **Model MAE (macro mean, h=1..96):** 21.49
- **Model MAE (row mean):** 21.35
- **Operator vintage breakdown:** snapshot_at_issue: 476, archive_at_scoring: 0, none: 237

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 207 | 19.90 |
| 12–24h | 179 | 18.62 |
| 24–36h | 172 | 23.32 |
| 36–48h | 155 | 24.24 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-24
- **Scored points:** 4153
- **Model MAE (macro mean, h=1..96):** 39.27
- **Model MAE (row mean):** 39.10
- **Operator vintage breakdown:** snapshot_at_issue: 575, archive_at_scoring: 33, none: 3545

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 1087 | 30.53 |
| 12–24h | 1043 | 38.46 |
| 24–36h | 1028 | 44.82 |
| 36–48h | 995 | 43.24 |

## Snapshot at Issue (Verified Vintage)

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2026-12-19
- **Scored points:** 476
- **Model MAE:** 21.76
- **Operator MAE (at issue):** 29.74
- **Skill vs Operator:** +26.84%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 18 | 10.24 | 18.22 | +43.80% |
| 12–24h | 137 | 18.75 | 25.84 | +27.43% |
| 24–36h | 172 | 23.32 | 32.11 | +27.37% |
| 36–48h | 149 | 24.11 | 31.98 | +24.62% |

### persistence-v0

- **Date range covered:** 2026-12-07 to 2026-12-24
- **Scored points:** 575
- **Model MAE:** 58.70
- **Operator MAE (at issue):** 28.58
- **Skill vs Operator:** -105.34%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 25 | 49.24 | 16.84 | -192.40% |
| 12–24h | 166 | 59.97 | 24.24 | -147.39% |
| 24–36h | 212 | 60.86 | 31.94 | -90.56% |
| 36–48h | 172 | 56.17 | 30.35 | -85.08% |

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

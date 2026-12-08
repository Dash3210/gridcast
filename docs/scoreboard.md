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

- **Date range covered:** 2026-12-07 to 2026-12-08
- **Scored points:** 98
- **Model MAE (macro mean, h=1..96):** 17.26
- **Model MAE (row mean):** 17.95
- **Operator vintage breakdown:** snapshot_at_issue: 50, archive_at_scoring: 0, none: 48

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 48 | 19.88 |
| 12–24h | 25 | 11.10 |
| 24–36h | 24 | 21.48 |
| 36–48h | 1 | 11.24 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-08
- **Scored points:** 3362
- **Model MAE (macro mean, h=1..96):** 35.32
- **Model MAE (row mean):** 35.23
- **Operator vintage breakdown:** snapshot_at_issue: 50, archive_at_scoring: 33, none: 3279

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 864 | 27.71 |
| 12–24h | 841 | 33.42 |
| 24–36h | 840 | 40.01 |
| 36–48h | 817 | 40.13 |

## Snapshot at Issue (Verified Vintage)

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2026-12-08
- **Scored points:** 50
- **Model MAE:** 16.06
- **Operator MAE (at issue):** 11.46
- **Skill vs Operator:** -40.12%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 1 | 21.25 | 11.00 | -93.20% |
| 12–24h | 24 | 10.62 | 5.46 | -94.53% |
| 24–36h | 24 | 21.48 | 17.12 | -25.45% |
| 36–48h | 1 | 11.24 | 20.00 | +43.80% |

### persistence-v0

- **Date range covered:** 2026-12-07 to 2026-12-08
- **Scored points:** 50
- **Model MAE:** 22.40
- **Operator MAE (at issue):** 11.46
- **Skill vs Operator:** -95.46%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 1 | 38.00 | 11.00 | -245.45% |
| 12–24h | 24 | 24.92 | 5.46 | -356.49% |
| 24–36h | 24 | 18.33 | 17.12 | -7.06% |
| 36–48h | 1 | 44.00 | 20.00 | -120.00% |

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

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

- **Date range covered:** 2026-12-07 to 2026-12-09
- **Scored points:** 200
- **Model MAE (macro mean, h=1..96):** 17.87
- **Model MAE (row mean):** 17.39
- **Operator vintage breakdown:** snapshot_at_issue: 122, archive_at_scoring: 0, none: 78

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 72 | 16.75 |
| 12–24h | 52 | 10.73 |
| 24–36h | 48 | 22.86 |
| 36–48h | 28 | 22.07 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-09
- **Scored points:** 3464
- **Model MAE (macro mean, h=1..96):** 36.07
- **Model MAE (row mean):** 35.98
- **Operator vintage breakdown:** snapshot_at_issue: 122, archive_at_scoring: 33, none: 3309

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 888 | 27.86 |
| 12–24h | 868 | 33.92 |
| 24–36h | 864 | 41.47 |
| 36–48h | 844 | 41.02 |

## Snapshot at Issue (Verified Vintage)

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2026-12-09
- **Scored points:** 122
- **Model MAE:** 17.65
- **Operator MAE (at issue):** 21.04
- **Skill vs Operator:** +16.12%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 1 | 21.25 | 11.00 | -93.20% |
| 12–24h | 46 | 9.60 | 10.17 | +5.69% |
| 24–36h | 48 | 22.86 | 24.25 | +5.74% |
| 36–48h | 27 | 21.97 | 34.22 | +35.79% |

### persistence-v0

- **Date range covered:** 2026-12-07 to 2026-12-09
- **Scored points:** 122
- **Model MAE:** 50.85
- **Operator MAE (at issue):** 21.04
- **Skill vs Operator:** -141.68%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 1 | 38.00 | 11.00 | -245.45% |
| 12–24h | 46 | 38.33 | 10.17 | -276.71% |
| 24–36h | 48 | 55.54 | 24.25 | -129.04% |
| 36–48h | 27 | 64.33 | 34.22 | -87.99% |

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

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

- **Date range covered:** 2026-12-07 to 2026-12-11
- **Scored points:** 406
- **Model MAE (macro mean, h=1..96):** 20.26
- **Model MAE (row mean):** 20.38
- **Operator vintage breakdown:** snapshot_at_issue: 257, archive_at_scoring: 0, none: 149

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 120 | 22.89 |
| 12–24h | 107 | 14.64 |
| 24–36h | 96 | 23.15 |
| 36–48h | 83 | 20.97 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-11
- **Scored points:** 3670
- **Model MAE (macro mean, h=1..96):** 37.22
- **Model MAE (row mean):** 37.14
- **Operator vintage breakdown:** snapshot_at_issue: 257, archive_at_scoring: 33, none: 3380

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 936 | 30.03 |
| 12–24h | 923 | 35.70 |
| 24–36h | 912 | 41.96 |
| 36–48h | 899 | 41.13 |

## Snapshot at Issue (Verified Vintage)

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2026-12-11
- **Scored points:** 257
- **Model MAE:** 19.54
- **Operator MAE (at issue):** 26.06
- **Skill vs Operator:** +25.02%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 1 | 21.25 | 11.00 | -93.20% |
| 12–24h | 80 | 13.85 | 18.77 | +26.25% |
| 24–36h | 96 | 23.15 | 26.96 | +14.13% |
| 36–48h | 80 | 20.87 | 32.45 | +35.67% |

### persistence-v0

- **Date range covered:** 2026-12-07 to 2026-12-11
- **Scored points:** 257
- **Model MAE:** 49.68
- **Operator MAE (at issue):** 26.06
- **Skill vs Operator:** -90.64%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 1 | 38.00 | 11.00 | -245.45% |
| 12–24h | 80 | 47.04 | 18.77 | -150.53% |
| 24–36h | 96 | 53.10 | 26.96 | -96.99% |
| 36–48h | 80 | 48.35 | 32.45 | -49.00% |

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

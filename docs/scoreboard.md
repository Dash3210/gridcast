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

- **Date range covered:** 2026-12-07 to 2027-01-02
- **Scored points:** 1177
- **Model MAE (macro mean, h=1..96):** 21.54
- **Model MAE (row mean):** 21.35
- **Operator vintage breakdown:** snapshot_at_issue: 829, archive_at_scoring: 0, none: 348

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 343 | 18.61 |
| 12–24h | 299 | 22.37 |
| 24–36h | 284 | 21.63 |
| 36–48h | 251 | 23.58 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2027-01-02
- **Scored points:** 5017
- **Model MAE (macro mean, h=1..96):** 35.85
- **Model MAE (row mean):** 35.71
- **Operator vintage breakdown:** snapshot_at_issue: 1267, archive_at_scoring: 33, none: 3717

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 1303 | 27.78 |
| 12–24h | 1259 | 34.77 |
| 24–36h | 1244 | 40.33 |
| 36–48h | 1211 | 40.48 |

## Snapshot at Issue (Verified Vintage)

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2027-01-02
- **Scored points:** 829
- **Model MAE:** 22.64
- **Operator MAE (at issue):** 26.33
- **Skill vs Operator:** +13.99%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 47 | 21.58 | 14.47 | -49.15% |
| 12–24h | 257 | 23.05 | 25.55 | +9.80% |
| 24–36h | 284 | 21.63 | 29.85 | +27.55% |
| 36–48h | 241 | 23.62 | 25.31 | +6.68% |

### persistence-v0

- **Date range covered:** 2026-12-07 to 2027-01-02
- **Scored points:** 1267
- **Model MAE:** 37.99
- **Operator MAE (at issue):** 23.67
- **Skill vs Operator:** -60.52%

#### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 78 | 26.65 | 11.50 | -131.77% |
| 12–24h | 382 | 35.64 | 21.72 | -64.07% |
| 24–36h | 428 | 39.72 | 27.76 | -43.08% |
| 36–48h | 379 | 40.75 | 23.51 | -73.28% |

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

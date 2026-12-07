# Scoreboard

scoreboard started 2026-11-02; consecutive days recorded: 30

## Live Model Performance (All Settled Points)

### lgbm-v2

- **Date range covered:** 2026-11-16 to 2026-12-07
- **Scored points:** 1893
- **Model MAE (macro mean, h=1..96):** 33.56
- **Model MAE (row mean):** 33.56
- **Operator vintage breakdown:** snapshot_at_issue: 0, archive_at_scoring: 0, none: 1893

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 480 | 28.31 |
| 12–24h | 480 | 30.21 |
| 24–36h | 477 | 41.92 |
| 36–48h | 456 | 33.85 |

### lgbm-v3

- **Date range covered:** 2026-12-07 to 2026-12-07
- **Scored points:** 21
- **Model MAE (macro mean, h=1..96):** 19.58
- **Model MAE (row mean):** 19.58
- **Operator vintage breakdown:** snapshot_at_issue: 0, archive_at_scoring: 0, none: 21

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 21 | 19.58 |
| 12–24h | 0 | N/A |
| 24–36h | 0 | N/A |
| 36–48h | 0 | N/A |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-07
- **Scored points:** 3258
- **Model MAE (macro mean, h=1..96):** 35.71
- **Model MAE (row mean):** 35.62
- **Operator vintage breakdown:** snapshot_at_issue: 0, archive_at_scoring: 33, none: 3225

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 837 | 28.22 |
| 12–24h | 816 | 33.68 |
| 24–36h | 813 | 40.63 |
| 36–48h | 792 | 40.29 |

## Snapshot at Issue (Verified Vintage)

> No settled periods have a verified issue-time NESO snapshot yet (`snapshot_at_issue: 0`).
> Refusing to aggregate across sources; awaiting verified snapshots for skill comparison.

- **Date range covered:** None
- **Scored points:** 0
- **Model MAE:** N/A
- **Operator MAE (at issue):** N/A
- **Skill vs Operator:** N/A

### Horizon Performance

| Horizon Bucket | Scored Points | Model MAE | Operator MAE | Skill vs Operator |
|---|---|---|---|---|
| 0–12h | 0 | N/A | N/A | N/A |
| 12–24h | 0 | N/A | N/A | N/A |
| 24–36h | 0 | N/A | N/A | N/A |
| 36–48h | 0 | N/A | N/A | N/A |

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

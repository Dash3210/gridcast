# Scoreboard

scoreboard started 2026-11-02; consecutive days recorded: 30

## Live Model Performance (All Settled Points)

### lgbm-v2

- **Date range covered:** 2026-11-16 to 2026-12-06
- **Scored points:** 1814
- **Model MAE (macro mean, h=1..96):** 32.73
- **Model MAE (row mean):** 32.70
- **Operator vintage breakdown:** snapshot_at_issue: 0, archive_at_scoring: 0, none: 1814

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 475 | 28.20 |
| 12–24h | 456 | 29.54 |
| 24–36h | 451 | 42.43 |
| 36–48h | 432 | 30.83 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-06
- **Scored points:** 3158
- **Model MAE (macro mean, h=1..96):** 36.19
- **Model MAE (row mean):** 36.10
- **Operator vintage breakdown:** snapshot_at_issue: 0, archive_at_scoring: 33, none: 3125

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 811 | 28.79 |
| 12–24h | 792 | 34.23 |
| 24–36h | 787 | 41.29 |
| 36–48h | 768 | 40.44 |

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

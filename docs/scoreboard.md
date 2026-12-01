# Scoreboard

scoreboard started 2026-11-02; consecutive days recorded: 30

## Live Model Performance (All Settled Points)

### lgbm-v2

- **Date range covered:** 2026-11-16 to 2026-12-01
- **Scored points:** 1466
- **Model MAE (macro mean, h=1..96):** 28.47
- **Model MAE (row mean):** 28.42
- **Operator vintage breakdown:** snapshot_at_issue: 0, archive_at_scoring: 0, none: 1466

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 384 | 25.35 |
| 12–24h | 373 | 26.68 |
| 24–36h | 360 | 37.15 |
| 36–48h | 349 | 24.63 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-12-01
- **Scored points:** 2810
- **Model MAE (macro mean, h=1..96):** 37.19
- **Model MAE (row mean):** 37.11
- **Operator vintage breakdown:** snapshot_at_issue: 0, archive_at_scoring: 33, none: 2777

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 720 | 31.63 |
| 12–24h | 709 | 35.86 |
| 24–36h | 696 | 41.42 |
| 36–48h | 685 | 39.80 |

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

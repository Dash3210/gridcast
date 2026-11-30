# Scoreboard

scoreboard started 2026-11-02; consecutive days recorded: 29

## Live Model Performance (All Settled Points)

### lgbm-v2

- **Date range covered:** 2026-11-16 to 2026-11-30
- **Scored points:** 1338
- **Model MAE (macro mean, h=1..96):** 27.16
- **Model MAE (row mean):** 27.19
- **Operator vintage breakdown:** snapshot_at_issue: 0, archive_at_scoring: 0, none: 1338

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 357 | 25.00 |
| 12–24h | 336 | 24.74 |
| 24–36h | 333 | 35.91 |
| 36–48h | 312 | 23.03 |

### persistence-v0

- **Date range covered:** 2026-11-02 to 2026-11-30
- **Scored points:** 2682
- **Model MAE (macro mean, h=1..96):** 37.77
- **Model MAE (row mean):** 37.69
- **Operator vintage breakdown:** snapshot_at_issue: 0, archive_at_scoring: 33, none: 2649

| Horizon Bucket | Scored Points | Model MAE |
|---|---|---|
| 0–12h | 693 | 31.88 |
| 12–24h | 672 | 36.59 |
| 24–36h | 669 | 41.64 |
| 36–48h | 648 | 40.97 |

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

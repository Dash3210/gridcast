"""Regression tests for bugs identified in the multi-agent deep code review."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gridcast.backtest import compute_gate_value
from gridcast.features import select_model_inputs
from gridcast.ingest import cache_path, partition_path
from gridcast.models import assert_baseline_provenance, predict_seasonal_naive
from gridcast.nwp import _is_historical_partition_complete
from gridcast.scoreboard import fetch_live_neso_fw48h, score_forecasts
from gridcast.serve import resolve_features_for_issue


def test_serve_preserves_pd_timestamp_during_bst(monkeypatch: Any) -> None:
    """pd.Timestamp in BST (23:00Z = next London day 00:00) must not shift backward by 1 day."""
    captured: list[pd.Timestamp] = []

    class _DummyBooster:
        def feature_name(self) -> list[str]:
            return ["hour_of_day"]

    def _fake_build(
        *,
        intensity_df: pd.DataFrame,
        weather_df: pd.DataFrame | None,
        mix_df: pd.DataFrame | None,
        nwp_df: pd.DataFrame | None,
        issue_times: list[pd.Timestamp],
        **kwargs: Any,
    ) -> pd.DataFrame:
        captured.extend(issue_times)
        return pd.DataFrame(
            {
                "issue_time": [issue_times[0]] * 96,
                "horizon": list(range(1, 97)),
                "target_time": pd.date_range(
                    issue_times[0] + pd.Timedelta(minutes=30), periods=96, freq="30min", tz="UTC"
                ),
                "hour_of_day": [0] * 96,
            }
        )

    monkeypatch.setattr("gridcast.serve.build_example_frame", _fake_build)
    bst_midnight_utc = pd.Timestamp("2026-05-31 23:00:00+00:00")
    dummy_int = pd.DataFrame(
        {"period_start_utc": [bst_midnight_utc], "actual": [120.0]}
    )
    resolve_features_for_issue(
        issue_time=bst_midnight_utc,
        booster=_DummyBooster(),  # type: ignore[arg-type]
        intensity_df=dummy_int,
    )
    assert captured == [bst_midnight_utc]


def test_select_model_inputs_rejects_target_and_key_columns() -> None:
    """select_model_inputs must reject y, issue_time, and target_time as model features."""
    frame = pd.DataFrame(
        {
            "issue_time": [pd.Timestamp("2026-11-10 00:00:00+00:00")],
            "horizon": [1],
            "target_time": [pd.Timestamp("2026-11-10 00:30:00+00:00")],
            "y": [150.0],
            "hour_of_day": [0],
        }
    )
    for forbidden in ("y", "issue_time", "target_time"):
        with pytest.raises(ValueError, match="non-feature/forbidden"):
            select_model_inputs(frame, feature_columns=[forbidden])


def test_provenance_rejects_empty_and_seasonal_naive_rejects_dup_series() -> None:
    """Empty prediction frame fails provenance; duplicate Series index fails seasonal naive."""
    empty_preds = pd.DataFrame(
        columns=["issue_time", "horizon", "target_time", "forecast", "source_period_start_utc"]
    )
    with pytest.raises(AssertionError, match="empty"):
        assert_baseline_provenance(empty_preds, raw_store=pd.DataFrame())

    frame = pd.DataFrame(
        {
            "issue_time": [pd.Timestamp("2026-11-10 00:00:00+00:00")],
            "horizon": [1],
            "target_time": [pd.Timestamp("2026-11-10 00:30:00+00:00")],
        }
    )
    dup_series = pd.Series(
        [100.0, 110.0],
        index=pd.to_datetime(["2026-11-09 00:30:00Z", "2026-11-09 00:30:00Z"], utc=True),
    )
    with pytest.raises(ValueError, match="duplicate timestamps"):
        predict_seasonal_naive(frame, history_actuals=dup_series)


def test_compute_gate_value_rejects_duplicate_horizons_and_inf() -> None:
    """compute_gate_value requires unique horizons 1..96 and finite MAEs."""
    dup_table = pd.DataFrame({"horizon": [1] * 96, "count": [10] * 96, "model_mae": [20.0] * 96})
    with pytest.raises(ValueError, match="unique horizon 1..96"):
        compute_gate_value(dup_table)

    inf_table = pd.DataFrame(
        {"horizon": list(range(1, 97)), "count": [10] * 96, "model_mae": [np.inf] + [20.0] * 95}
    )
    with pytest.raises(ValueError, match="finite"):
        compute_gate_value(inf_table)


def test_partition_and_cache_path_reject_traversal() -> None:
    """Raw non-ISO date strings must be rejected before path construction."""
    with pytest.raises(ValueError):
        partition_path("../outside")
    with pytest.raises(ValueError):
        cache_path("../../etc/passwd")


def test_nwp_historical_completeness_rejects_partial_23h_normal_day(tmp_path: Path) -> None:
    """A normal 24-hour day with only 23 hourly rows must not be treated as complete."""
    p = tmp_path / "date=2026-12-10.parquet"
    hours = pd.date_range("2026-12-10 00:00:00+00:00", periods=23, freq="h")
    data: dict[str, Any] = {
        "period_start_utc": hours,
        "local_date": [date(2026, 12, 10)] * 23,
        "source_kind": ["previous_runs"] * 23,
        "forecast_issued_at": [pd.Timestamp("2026-12-11 00:00:00+00:00")] * 23,
    }
    for hub in ("scot", "northsea", "south"):
        for var in ("wind100", "solar"):
            for lead in ("d1", "d2"):
                data[f"{var}_{hub}_{lead}"] = [10.0] * 23
    pd.DataFrame(data).to_parquet(p, index=False)
    assert not _is_historical_partition_complete(p)


def test_fetch_live_neso_fw48h_fails_closed_on_malformed_payload(monkeypatch: Any) -> None:
    """Malformed upstream NESO /fw48h payload must return {} rather than raising."""

    class _BadPayloadResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"data": [{"from": "not-a-timestamp", "intensity": {"forecast": "bad"}}]}

    monkeypatch.setattr("gridcast.scoreboard.requests.get", lambda *a, **k: _BadPayloadResp())
    assert fetch_live_neso_fw48h(pd.Timestamp("2026-12-15 00:00:00+00:00")) == {}


def test_run_score_cli_upgrades_legacy_9col_scores_csv(tmp_path: Path) -> None:
    """Appending new 10-column scores to a legacy 9-column scores.csv rewrites header cleanly."""
    curated_dir = tmp_path / "curated"
    curated_dir.mkdir()
    target_ts = pd.Timestamp("2026-11-05 00:30:00+00:00")
    pd.DataFrame(
        {"period_start_utc": [target_ts], "actual": [140.0], "forecast": [135.0]}
    ).to_parquet(curated_dir / "date=2026-11-05.parquet", index=False)

    forecasts_path = tmp_path / "forecasts.parquet"
    pd.DataFrame(
        {
            "issue_time": [pd.Timestamp("2026-11-05 00:00:00+00:00")],
            "horizon": [1],
            "target_time": [target_ts],
            "model_version": ["persistence-v0"],
            "value": [130.0],
            "neso_forecast_at_issue": [132.0],
            "neso_snapshot_issued_at": [pd.Timestamp("2026-11-05 00:00:00+00:00")],
            "neso_source": ["snapshot_at_issue"],
        }
    ).to_parquet(forecasts_path, index=False)

    scores_path = tmp_path / "scores.csv"
    legacy_df = pd.DataFrame(
        [
            {
                "issue_time": "2026-11-02 00:00:00+00:00",
                "horizon": 1,
                "target_time": "2026-11-02 00:30:00+00:00",
                "model_version": "persistence-v0",
                "forecast": 100.0,
                "actual": 110.0,
                "neso_forecast": 105.0,
                "abs_error": 10.0,
                "neso_abs_error": 5.0,
            }
        ]
    )
    legacy_df.to_csv(scores_path, index=False)

    md_path = tmp_path / "scoreboard.md"
    score_forecasts(
        curated_dir=curated_dir,
        forecasts_path=forecasts_path,
        scores_path=scores_path,
        scoreboard_md_path=md_path,
    )
    reloaded = pd.read_csv(scores_path)
    assert "neso_source" in reloaded.columns
    assert len(reloaded) == 2
    assert list(reloaded["neso_source"]) == ["archive_at_scoring", "snapshot_at_issue"]

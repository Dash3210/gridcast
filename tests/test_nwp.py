"""Tests for 3-hub Wind & Solar NWP ingest and partition protection (ADR-036)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from gridcast.nwp import (
    NWP_HUBS,
    NWP_SCHEMA_COLUMNS,
    NWP_VALUE_COLUMNS,
    _normalise_hub_hourly,
    _write_daily_partitions,
    load_nwp_store,
)


def test_normalise_hub_hourly_previous_runs_and_live() -> None:
    """Normalisation produces exact canonical columns for both previous_runs and live modes."""
    prev_payload: dict[str, Any] = {
        "hourly": {
            "time": ["2026-11-01T00:00", "2026-11-01T01:00"],
            "wind_speed_100m_previous_day1": [22.5, 24.0],
            "wind_speed_100m_previous_day2": [19.0, 20.5],
            "shortwave_radiation_previous_day1": [0.0, 12.0],
            "shortwave_radiation_previous_day2": [0.0, 10.0],
        }
    }
    df_prev = _normalise_hub_hourly(prev_payload, "scot", is_live=False)
    assert list(df_prev["wind100_scot_d1"]) == [22.5, 24.0]
    assert list(df_prev["wind100_scot_d2"]) == [19.0, 20.5]
    assert list(df_prev["solar_scot_d1"]) == [0.0, 12.0]
    assert list(df_prev["solar_scot_d2"]) == [0.0, 10.0]

    live_payload: dict[str, Any] = {
        "hourly": {
            "time": ["2026-12-05T00:00", "2026-12-05T01:00"],
            "wind_speed_100m": [31.2, 33.4],
            "shortwave_radiation": [0.0, 0.0],
        }
    }
    df_live = _normalise_hub_hourly(live_payload, "northsea", is_live=True)
    assert list(df_live["wind100_northsea_d1"]) == [31.2, 33.4]
    assert list(df_live["wind100_northsea_d2"]) == [31.2, 33.4]


def test_previous_runs_partition_is_protected_from_live_overwrite(tmp_path: Path) -> None:
    """A complete historical previous_runs partition must never be overwritten by live data."""
    nwp_dir = tmp_path / "nwp"
    d = date(2026, 11, 10)
    hours = pd.date_range("2026-11-10 00:00:00+00:00", periods=24, freq="h")

    base_data: dict[str, Any] = {
        "period_start_utc": hours,
        "local_date": [d] * 24,
        "source_kind": ["previous_runs"] * 24,
        "forecast_issued_at": [pd.Timestamp("2026-11-11 00:00:00+00:00")] * 24,
    }
    for col in NWP_VALUE_COLUMNS:
        base_data[col] = [15.0] * 24
    df_hist = pd.DataFrame(base_data)[NWP_SCHEMA_COLUMNS]

    w1 = _write_daily_partitions(df_hist, nwp_dir, allowed_dates={d}, protect_previous_runs=True)
    assert w1 == 1

    # Attempt to overwrite with live_forecast carrying different values
    df_live = df_hist.copy()
    df_live["source_kind"] = "live_forecast"
    for col in NWP_VALUE_COLUMNS:
        df_live[col] = 99.0
    w2 = _write_daily_partitions(df_live, nwp_dir, allowed_dates={d}, protect_previous_runs=True)
    assert w2 == 0

    loaded = load_nwp_store(nwp_dir)
    assert len(loaded) == 24
    assert (loaded["source_kind"] == "previous_runs").all()
    assert (loaded[NWP_VALUE_COLUMNS[0]] == 15.0).all()
    assert len(NWP_HUBS) == 3


def test_v3_features_future_perturbation_and_lead_isolation() -> None:
    """TDD anti-leakage guard: mutating future mix or wrong-lead NWP has zero effect."""
    from gridcast.features import (
        FRESH_MIX_FEATURE_COLUMNS,
        NWP_FEATURE_COLUMNS,
        V3_FEATURE_COLUMNS,
        build_example_frame,
        max_source_timestamp_allowed,
    )

    assert len(V3_FEATURE_COLUMNS) == 39
    issue_ts = pd.Timestamp("2026-11-10 00:00:00+00:00")
    assert max_source_timestamp_allowed(
        "mix_3h_wind", issue_ts, issue_ts + pd.Timedelta(hours=1)
    ) == issue_ts - pd.Timedelta(hours=3)
    assert max_source_timestamp_allowed(
        "nwp_wind100_scot", issue_ts, issue_ts + pd.Timedelta(hours=12)
    ) == issue_ts + pd.Timedelta(hours=12) - pd.Timedelta(hours=24)
    assert max_source_timestamp_allowed(
        "nwp_wind100_scot", issue_ts, issue_ts + pd.Timedelta(hours=36)
    ) == issue_ts + pd.Timedelta(hours=36) - pd.Timedelta(hours=48)

    periods_30m = pd.date_range(
        "2026-11-01 00:00:00+00:00", "2026-11-13 00:00:00+00:00", freq="30min"
    )
    intensity_df = pd.DataFrame({"period_start_utc": periods_30m, "actual": 150.0})
    mix_df = pd.DataFrame(
        {
            "period_start_utc": periods_30m,
            "wind": 35.0,
            "solar": 5.0,
            "gas": 30.0,
            "coal": 0.0,
            "nuclear": 15.0,
            "biomass": 5.0,
            "imports": 8.0,
            "hydro": 2.0,
        }
    )
    hours_1h = pd.date_range(
        "2026-11-01 00:00:00+00:00", "2026-11-13 00:00:00+00:00", freq="h"
    )
    nwp_data: dict[str, Any] = {"period_start_utc": hours_1h}
    for col in NWP_VALUE_COLUMNS:
        nwp_data[col] = 20.0 if col.endswith("_d1") else 12.0
    nwp_df = pd.DataFrame(nwp_data)

    f_clean = build_example_frame(
        intensity_df=intensity_df,
        mix_df=mix_df,
        nwp_df=nwp_df,
        issue_times=[issue_ts],
        include_nwp=True,
        require_aux=False,
    )
    for c in FRESH_MIX_FEATURE_COLUMNS + NWP_FEATURE_COLUMNS:
        assert c in f_clean.columns
        assert not f_clean[c].isna().any(), f"Unexpected null in {c}"

    # Verify h<=48 reads d1 (20.0) and h>48 reads d2 (12.0)
    assert (f_clean.loc[f_clean["horizon"] <= 48, "nwp_wind100_scot"] == 20.0).all()
    assert (f_clean.loc[f_clean["horizon"] > 48, "nwp_wind100_scot"] == 12.0).all()

    # Mutate future mix (> issue_ts - 3h) and wrong-lead NWP:
    # Hours < issue_ts + 24h are read only by h<=47 via d1; > 24h only by h>=50 via d2.
    mix_mut = mix_df.copy()
    mix_mut.loc[mix_mut["period_start_utc"] > issue_ts - pd.Timedelta(hours=3), "wind"] = 999.0
    nwp_mut = nwp_df.copy()
    h24 = issue_ts + pd.Timedelta(hours=24)
    nwp_mut.loc[nwp_mut["period_start_utc"] < h24, "wind100_scot_d2"] = 888.0
    nwp_mut.loc[nwp_mut["period_start_utc"] > h24, "wind100_scot_d1"] = 777.0

    f_mut = build_example_frame(
        intensity_df=intensity_df,
        mix_df=mix_mut,
        nwp_df=nwp_mut,
        issue_times=[issue_ts],
        include_nwp=True,
        require_aux=False,
    )
    pd.testing.assert_frame_equal(f_clean[V3_FEATURE_COLUMNS], f_mut[V3_FEATURE_COLUMNS])


def test_ingest_nwp_range_mocked_historical_and_live(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Offline mocked ingest writes historical previous_runs and forward live_forecast."""
    import pytest

    from gridcast.nwp import ingest_nwp_range

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    def _fake_get(url: str, params: dict[str, Any], **kwargs: Any) -> _FakeResp:
        if "previous-runs-api" in url:
            hours = pd.date_range(
                f"{params['start_date']} 00:00",
                f"{params['end_date']} 23:00",
                freq="h",
            )
            ts = [t.strftime("%Y-%m-%dT%H:%M") for t in hours]
            n = len(ts)
            return _FakeResp(
                {
                    "hourly": {
                        "time": ts,
                        "wind_speed_100m_previous_day1": [22.0] * n,
                        "wind_speed_100m_previous_day2": [18.0] * n,
                        "shortwave_radiation_previous_day1": [45.0] * n,
                        "shortwave_radiation_previous_day2": [40.0] * n,
                    }
                }
            )
        hours = pd.date_range("2026-12-03 00:00", "2026-12-07 23:00", freq="h")
        ts = [t.strftime("%Y-%m-%dT%H:%M") for t in hours]
        n = len(ts)
        return _FakeResp(
            {
                "hourly": {
                    "time": ts,
                    "wind_speed_100m": [28.0] * n,
                    "shortwave_radiation": [30.0] * n,
                }
            }
        )

    monkeypatch.setattr("gridcast.nwp.requests.get", _fake_get)
    nwp_dir = tmp_path / "nwp"

    summary = ingest_nwp_range(
        start_date=date(2026, 12, 2),
        end_date=date(2026, 12, 4),
        nwp_dir=nwp_dir,
        include_forward_days=2,
        today_london=date(2026, 12, 4),
    )
    assert summary["historical_partitions_written"] == 2
    assert summary["live_partitions_written"] == 3

    # Second run skips already-complete historical partitions
    summary2 = ingest_nwp_range(
        start_date=date(2026, 12, 2),
        end_date=date(2026, 12, 4),
        nwp_dir=nwp_dir,
        include_forward_days=2,
        today_london=date(2026, 12, 4),
    )
    assert summary2["historical_partitions_written"] == 0
    assert summary2["live_partitions_written"] == 3

    loaded = load_nwp_store(nwp_dir)
    assert not loaded.empty
    hist_mask = loaded["local_date"] == date(2026, 12, 2)
    live_mask = loaded["local_date"] == date(2026, 12, 5)
    assert (loaded.loc[hist_mask, "source_kind"] == "previous_runs").all()
    assert (loaded.loc[live_mask, "source_kind"] == "live_forecast").all()

    with pytest.raises(FileNotFoundError):
        load_nwp_store(tmp_path / "does_not_exist")
    empty_dir = tmp_path / "empty_nwp"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        load_nwp_store(empty_dir)


def test_nwp_fetch_retries_on_timeout_429_and_5xx(monkeypatch: Any) -> None:
    """NWP HTTP fetch retries transient ReadTimeout, 429 (with Retry-After), and 503."""
    import requests

    from gridcast.nwp import _fetch_json_with_retry

    class _Resp:
        def __init__(
            self,
            status_code: int,
            payload: Any = None,
            headers: dict[str, str] | None = None,
        ) -> None:
            self.status_code = status_code
            self._payload = payload
            self.headers = headers or {}

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise requests.HTTPError(f"HTTP {self.status_code}")

        def json(self) -> Any:
            return self._payload

    outcomes: list[Any] = [
        requests.exceptions.ReadTimeout("read timed out"),
        _Resp(429, headers={"Retry-After": "3"}),
        _Resp(503),
        _Resp(200, payload=[{"hourly": {"time": []}}] * 3),
    ]
    calls = 0
    sleeps: list[float] = []

    def _fake_get(url: str, **kwargs: Any) -> Any:
        nonlocal calls
        outcome = outcomes[calls]
        calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr("gridcast.nwp.requests.get", _fake_get)
    result = _fetch_json_with_retry(
        "https://previous-runs-api.open-meteo.com/v1/forecast",
        params={"timezone": "UTC"},
        max_attempts=5,
        base_backoff=2.0,
        backoff_cap=30.0,
        sleep_fn=sleeps.append,
        jitter_fn=lambda _: 0.0,
    )
    assert calls == 4
    assert len(result) == 3
    assert sleeps == [2.0, 3.0, 8.0]


def test_nwp_fetch_does_not_retry_400_and_exhausts_timeout(monkeypatch: Any) -> None:
    """Non-retryable 400 fails immediately; persistent ReadTimeout raises after max_attempts."""
    import pytest
    import requests

    from gridcast.nwp import _fetch_json_with_retry

    class _BadResp:
        status_code = 400
        headers: dict[str, str] = {}

        def raise_for_status(self) -> None:
            raise requests.HTTPError("400 Bad Request")

    sleeps: list[float] = []
    calls = 0

    def _fake_400(url: str, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return _BadResp()

    monkeypatch.setattr("gridcast.nwp.requests.get", _fake_400)
    with pytest.raises(requests.HTTPError):
        _fetch_json_with_retry(
            "https://previous-runs-api.open-meteo.com/v1/forecast",
            params={},
            max_attempts=4,
            sleep_fn=sleeps.append,
            jitter_fn=lambda _: 0.0,
        )
    assert calls == 1
    assert sleeps == []

    timeout_calls = 0

    def _fake_timeout(url: str, **kwargs: Any) -> Any:
        nonlocal timeout_calls
        timeout_calls += 1
        raise requests.exceptions.ReadTimeout("still timing out")

    monkeypatch.setattr("gridcast.nwp.requests.get", _fake_timeout)
    with pytest.raises(requests.exceptions.ReadTimeout):
        _fetch_json_with_retry(
            "https://previous-runs-api.open-meteo.com/v1/forecast",
            params={},
            max_attempts=3,
            base_backoff=1.0,
            sleep_fn=sleeps.append,
            jitter_fn=lambda _: 0.0,
        )
    assert timeout_calls == 3
    assert sleeps == [1.0, 2.0]


def test_nwp_batched_multi_hub_list_payload(monkeypatch: Any) -> None:
    """Batched 3-hub request issues 1 HTTP call and maps each hub's series accurately."""
    import pytest

    from gridcast.nwp import _fetch_previous_runs_chunk, _normalise_multi_hub_payload

    class _ListResp:
        status_code = 200
        headers: dict[str, str] = {}

        def __init__(self, payload: list[dict[str, Any]]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> list[dict[str, Any]]:
            return self._payload

    seen_params: list[dict[str, Any]] = []

    def _fake_get(url: str, params: dict[str, Any], **kwargs: Any) -> _ListResp:
        seen_params.append(params)
        ts = ["2026-12-15T00:00", "2026-12-15T01:00"]
        return _ListResp(
            [
                {
                    "hourly": {
                        "time": ts,
                        "wind_speed_100m_previous_day1": [10.0, 11.0],
                        "wind_speed_100m_previous_day2": [9.0, 10.0],
                        "shortwave_radiation_previous_day1": [1.0, 2.0],
                        "shortwave_radiation_previous_day2": [0.5, 1.5],
                    }
                },
                {
                    "hourly": {
                        "time": ts,
                        "wind_speed_100m_previous_day1": [20.0, 21.0],
                        "wind_speed_100m_previous_day2": [19.0, 20.0],
                        "shortwave_radiation_previous_day1": [3.0, 4.0],
                        "shortwave_radiation_previous_day2": [2.5, 3.5],
                    }
                },
                {
                    "hourly": {
                        "time": ts,
                        "wind_speed_100m_previous_day1": [30.0, 31.0],
                        "wind_speed_100m_previous_day2": [29.0, 30.0],
                        "shortwave_radiation_previous_day1": [5.0, 6.0],
                        "shortwave_radiation_previous_day2": [4.5, 5.5],
                    }
                },
            ]
        )

    monkeypatch.setattr("gridcast.nwp.requests.get", _fake_get)
    df = _fetch_previous_runs_chunk(date(2026, 12, 15), date(2026, 12, 15))
    assert len(seen_params) == 1
    assert seen_params[0]["latitude"] == "57.15,53.75,51.2"
    assert seen_params[0]["longitude"] == "-2.1,0.1,-1.1"
    assert list(df["wind100_scot_d1"]) == [10.0, 11.0]
    assert list(df["wind100_northsea_d1"]) == [20.0, 21.0]
    assert list(df["wind100_south_d1"]) == [30.0, 31.0]
    assert list(df["solar_south_d2"]) == [4.5, 5.5]

    with pytest.raises(ValueError, match="Expected 3 hub payloads"):
        _normalise_multi_hub_payload([{"hourly": {}}], is_live=False)

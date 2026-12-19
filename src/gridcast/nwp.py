"""Issue-time-safe 3-hub GB Wind (100m) & Solar NWP ingest and store (ADR-036).

Stores hourly forecasts across three Great Britain generation hubs:
- ``scot`` (57.15, -2.10): Aberdeen / Scottish onshore & offshore wind corridor
- ``northsea`` (53.75, 0.10): Humber / North Sea offshore wind hub
- ``south`` (51.20, -1.10): Southern England solar + demand hub

Historical partitions (strictly before today Europe/London) are fetched from Open-Meteo's
``previous-runs-api`` (``_previous_day1`` and ``_previous_day2``), preserving honest
issue-time forecast availability without reanalysis leakage. Current and next-48h forward
partitions (today, today+1, today+2) are fetched from ``api.open-meteo.com/v1/forecast``
with an explicit ``forecast_issued_at`` timestamp and ``source_kind="live_forecast"`` so
serving and containerised deployments stay 100% offline-deterministic.
"""

from __future__ import annotations

import logging
import os
import random
import tempfile
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo

import pandas as pd
import requests

logger = logging.getLogger(__name__)

LONDON_TZ: Final[ZoneInfo] = ZoneInfo("Europe/London")
NWP_DIR_DEFAULT: Final[Path] = Path("data/nwp")

PREVIOUS_RUNS_URL: Final[str] = "https://previous-runs-api.open-meteo.com/v1/forecast"
LIVE_FORECAST_URL: Final[str] = "https://api.open-meteo.com/v1/forecast"
DEFAULT_USER_AGENT: Final[str] = "gridcast/0.1.0 (+https://github.com/Dash3210/gridcast)"
DEFAULT_TIMEOUT: Final[float] = 45.0
DEFAULT_MAX_ATTEMPTS: Final[int] = 5
DEFAULT_BASE_BACKOFF: Final[float] = 2.0
DEFAULT_BACKOFF_CAP: Final[float] = 30.0

NWP_HUBS: Final[tuple[tuple[str, float, float], ...]] = (
    ("scot", 57.15, -2.10),
    ("northsea", 53.75, 0.10),
    ("south", 51.20, -1.10),
)

NWP_VALUE_COLUMNS: Final[list[str]] = [
    col
    for hub, _, _ in NWP_HUBS
    for col in (
        f"wind100_{hub}_d1",
        f"wind100_{hub}_d2",
        f"solar_{hub}_d1",
        f"solar_{hub}_d2",
    )
]

NWP_SCHEMA_COLUMNS: Final[list[str]] = [
    "period_start_utc",
    "local_date",
    *NWP_VALUE_COLUMNS,
    "source_kind",
    "forecast_issued_at",
]


def _normalise_hub_hourly(
    payload: dict[str, Any],
    hub: str,
    *,
    is_live: bool,
) -> pd.DataFrame:
    """Convert one Open-Meteo hourly JSON payload into a UTC-indexed DataFrame."""
    hourly = payload.get("hourly", {}) if isinstance(payload, dict) else {}
    times = hourly.get("time", [])
    if not times:
        return pd.DataFrame(columns=["period_start_utc"])

    ts = pd.to_datetime(times, utc=True)
    if is_live:
        w = pd.to_numeric(pd.Series(hourly.get("wind_speed_100m", [])), errors="coerce")
        s = pd.to_numeric(pd.Series(hourly.get("shortwave_radiation", [])), errors="coerce")
        return pd.DataFrame(
            {
                "period_start_utc": ts,
                f"wind100_{hub}_d1": w.to_numpy(dtype=float),
                f"wind100_{hub}_d2": w.to_numpy(dtype=float),
                f"solar_{hub}_d1": s.to_numpy(dtype=float),
                f"solar_{hub}_d2": s.to_numpy(dtype=float),
            }
        )

    w1 = pd.to_numeric(pd.Series(hourly.get("wind_speed_100m_previous_day1", [])), errors="coerce")
    w2 = pd.to_numeric(pd.Series(hourly.get("wind_speed_100m_previous_day2", [])), errors="coerce")
    s1 = pd.to_numeric(
        pd.Series(hourly.get("shortwave_radiation_previous_day1", [])), errors="coerce"
    )
    s2 = pd.to_numeric(
        pd.Series(hourly.get("shortwave_radiation_previous_day2", [])), errors="coerce"
    )
    return pd.DataFrame(
        {
            "period_start_utc": ts,
            f"wind100_{hub}_d1": w1.to_numpy(dtype=float),
            f"wind100_{hub}_d2": w2.to_numpy(dtype=float),
            f"solar_{hub}_d1": s1.to_numpy(dtype=float),
            f"solar_{hub}_d2": s2.to_numpy(dtype=float),
        }
    )


def _compute_retry_delay(
    attempt: int,
    *,
    base_backoff: float,
    backoff_cap: float,
    jitter_fn: Callable[[float], float] | None,
    retry_after: str | None = None,
) -> float:
    """Compute bounded exponential backoff delay, honoring numeric Retry-After headers."""
    if retry_after is not None:
        try:
            parsed = float(retry_after)
            if parsed > 0:
                return min(parsed, backoff_cap)
        except ValueError:
            pass
    delay = min(base_backoff * (2.0 ** (attempt - 1)), backoff_cap)
    jitter = jitter_fn(delay) if jitter_fn is not None else random.uniform(0.0, 0.5)
    return float(delay + jitter)


def _fetch_json_with_retry(
    url: str,
    params: dict[str, str | int | float],
    *,
    timeout: float = DEFAULT_TIMEOUT,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    base_backoff: float = DEFAULT_BASE_BACKOFF,
    backoff_cap: float = DEFAULT_BACKOFF_CAP,
    sleep_fn: Callable[[float], None] = time.sleep,
    jitter_fn: Callable[[float], float] | None = None,
) -> Any:
    """GET JSON from Open-Meteo with bounded retries on timeouts, 429, 5xx, and JSON errors."""
    headers = {"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"}
    for attempt in range(1, max_attempts + 1):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            if attempt == max_attempts:
                raise
            delay = _compute_retry_delay(
                attempt, base_backoff=base_backoff, backoff_cap=backoff_cap, jitter_fn=jitter_fn
            )
            logger.warning(
                "NWP request to %s failed (%s) on attempt %d/%d; retrying in %.2fs",
                url,
                exc,
                attempt,
                max_attempts,
                delay,
            )
            sleep_fn(delay)
            continue

        status = getattr(resp, "status_code", 200)
        if status == 429 or 500 <= status <= 599:
            if attempt == max_attempts:
                resp.raise_for_status()
            resp_headers = getattr(resp, "headers", None) or {}
            delay = _compute_retry_delay(
                attempt,
                base_backoff=base_backoff,
                backoff_cap=backoff_cap,
                jitter_fn=jitter_fn,
                retry_after=resp_headers.get("Retry-After"),
            )
            logger.warning(
                "NWP request to %s returned HTTP %d on attempt %d/%d; retrying in %.2fs",
                url,
                status,
                attempt,
                max_attempts,
                delay,
            )
            sleep_fn(delay)
            continue

        resp.raise_for_status()
        try:
            return resp.json()
        except (ValueError, requests.exceptions.JSONDecodeError) as exc:
            if attempt == max_attempts:
                raise
            delay = _compute_retry_delay(
                attempt, base_backoff=base_backoff, backoff_cap=backoff_cap, jitter_fn=jitter_fn
            )
            logger.warning(
                "NWP response from %s had invalid JSON (%s) on attempt %d/%d; retrying in %.2fs",
                url,
                exc,
                attempt,
                max_attempts,
                delay,
            )
            sleep_fn(delay)

    raise RuntimeError(f"Failed to fetch {url} after {max_attempts} attempts.")


def _normalise_multi_hub_payload(payload: Any, *, is_live: bool) -> pd.DataFrame | None:
    """Normalise a batched Open-Meteo multi-location JSON response into one merged DataFrame."""
    if isinstance(payload, list):
        if len(payload) != len(NWP_HUBS):
            raise ValueError(
                f"Expected {len(NWP_HUBS)} hub payloads from Open-Meteo, got {len(payload)}"
            )
        hub_payloads = payload
    elif isinstance(payload, dict):
        # Single-dict fallback for legacy single-location mocks
        hub_payloads = [payload] * len(NWP_HUBS)
    else:
        return None

    merged: pd.DataFrame | None = None
    for (hub, _, _), hub_payload in zip(NWP_HUBS, hub_payloads, strict=True):
        hub_df = _normalise_hub_hourly(hub_payload, hub, is_live=is_live)
        merged = (
            hub_df
            if merged is None
            else merged.merge(hub_df, on="period_start_utc", how="outer")
        )
    return merged


def _fetch_previous_runs_chunk(
    start_date: date,
    end_date: date,
    timeout: float = DEFAULT_TIMEOUT,
) -> pd.DataFrame:
    """Fetch previous_day1/day2 wind_speed_100m + shortwave_radiation for all 3 hubs."""
    params: dict[str, str | int | float] = {
        "latitude": ",".join(str(lat) for _, lat, _ in NWP_HUBS),
        "longitude": ",".join(str(lon) for _, _, lon in NWP_HUBS),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": (
            "wind_speed_100m_previous_day1,wind_speed_100m_previous_day2,"
            "shortwave_radiation_previous_day1,shortwave_radiation_previous_day2"
        ),
        "timezone": "UTC",
    }
    payload = _fetch_json_with_retry(PREVIOUS_RUNS_URL, params=params, timeout=timeout)
    merged = _normalise_multi_hub_payload(payload, is_live=False)

    if merged is None or merged.empty:
        return pd.DataFrame(columns=NWP_SCHEMA_COLUMNS)

    merged = merged.drop_duplicates(subset=["period_start_utc"]).sort_values("period_start_utc")
    merged["local_date"] = merged["period_start_utc"].dt.tz_convert(LONDON_TZ).dt.date
    merged["source_kind"] = "previous_runs"
    merged["forecast_issued_at"] = pd.Timestamp.now(timezone.utc)
    return merged[NWP_SCHEMA_COLUMNS].reset_index(drop=True)


def _fetch_live_forecast_horizon(
    forecast_days: int = 4,
    timeout: float = DEFAULT_TIMEOUT,
) -> pd.DataFrame:
    """Fetch current live NWP forecast for today through today + forecast_days."""
    issued_at = pd.Timestamp.now(timezone.utc)
    params: dict[str, str | int | float] = {
        "latitude": ",".join(str(lat) for _, lat, _ in NWP_HUBS),
        "longitude": ",".join(str(lon) for _, _, lon in NWP_HUBS),
        "forecast_days": forecast_days,
        "past_days": 1,
        "hourly": "wind_speed_100m,shortwave_radiation",
        "timezone": "UTC",
    }
    payload = _fetch_json_with_retry(LIVE_FORECAST_URL, params=params, timeout=timeout)
    merged = _normalise_multi_hub_payload(payload, is_live=True)

    if merged is None or merged.empty:
        return pd.DataFrame(columns=NWP_SCHEMA_COLUMNS)

    merged = merged.drop_duplicates(subset=["period_start_utc"]).sort_values("period_start_utc")
    merged["local_date"] = merged["period_start_utc"].dt.tz_convert(LONDON_TZ).dt.date
    merged["source_kind"] = "live_forecast"
    merged["forecast_issued_at"] = issued_at
    return merged[NWP_SCHEMA_COLUMNS].reset_index(drop=True)


def _expected_hours_for_london_date(d: date) -> int:
    """Return the exact number of hours (23, 24, or 25) for a Europe/London local date."""
    start = datetime(d.year, d.month, d.day, 0, 0, tzinfo=LONDON_TZ).astimezone(timezone.utc)
    next_d = d + timedelta(days=1)
    end = datetime(
        next_d.year, next_d.month, next_d.day, 0, 0, tzinfo=LONDON_TZ
    ).astimezone(timezone.utc)
    return int((end - start).total_seconds() // 3600)


def _is_historical_partition_complete(path: Path) -> bool:
    """Return True if a past partition already holds non-null previous_runs values."""
    if not path.exists():
        return False
    try:
        df = pd.read_parquet(path)
    except Exception:
        return False
    if df.empty or "period_start_utc" not in df.columns:
        return False
    try:
        d_val = date.fromisoformat(path.stem.removeprefix("date="))
        expected_hours = _expected_hours_for_london_date(d_val)
    except ValueError:
        expected_hours = 24
    if len(df) != expected_hours:
        return False
    if not pd.to_datetime(df["period_start_utc"], utc=True).is_unique:
        return False
    if "source_kind" not in df.columns or not (df["source_kind"] == "previous_runs").all():
        return False
    return all(col in df.columns and not df[col].isna().any() for col in NWP_VALUE_COLUMNS)


def _write_daily_partitions(
    df: pd.DataFrame,
    nwp_dir: Path,
    *,
    allowed_dates: set[date],
    protect_previous_runs: bool = True,
) -> int:
    """Write daily NWP parquet partitions atomically, protecting past previous_runs files."""
    nwp_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for local_d, grp in df.groupby("local_date"):
        d_val = local_d if isinstance(local_d, date) else date.fromisoformat(str(local_d))
        if d_val not in allowed_dates:
            continue
        out_path = nwp_dir / f"date={d_val.isoformat()}.parquet"
        if protect_previous_runs and _is_historical_partition_complete(out_path):
            continue
        part = grp.drop_duplicates(subset=["period_start_utc"]).sort_values("period_start_utc")
        part = part[NWP_SCHEMA_COLUMNS].reset_index(drop=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp",
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            part.to_parquet(tmp_path, index=False)
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
        written += 1
    return written


def ingest_nwp_range(
    start_date: date | str,
    end_date: date | str | None = None,
    *,
    nwp_dir: Path = NWP_DIR_DEFAULT,
    include_forward_days: int = 2,
    today_london: date | None = None,
) -> dict[str, int]:
    """Ingest historical previous-runs NWP partitions and current forward forecast days.

    Historical dates (< today_london) are fetched from ``previous-runs-api`` in 180-day
    chunks and skipped when already complete. Dates from ``today_london`` through
    ``today_london + include_forward_days`` are refreshed from ``api.open-meteo.com``
    so 48-hour serving stays offline-deterministic.
    """
    s_d = date.fromisoformat(start_date) if isinstance(start_date, str) else start_date
    today = today_london or datetime.now(LONDON_TZ).date()
    e_d = (
        today
        if end_date is None
        else (date.fromisoformat(end_date) if isinstance(end_date, str) else end_date)
    )

    hist_written = 0
    hist_end = min(e_d, today - timedelta(days=1))
    if s_d <= hist_end:
        needed_dates = [
            s_d + timedelta(days=offset)
            for offset in range((hist_end - s_d).days + 1)
            if not _is_historical_partition_complete(
                nwp_dir / f"date={(s_d + timedelta(days=offset)).isoformat()}.parquet"
            )
        ]
        if needed_dates:
            chunk_start = needed_dates[0]
            while chunk_start <= needed_dates[-1]:
                chunk_end = min(chunk_start + timedelta(days=179), needed_dates[-1])
                chunk_dates = {d for d in needed_dates if chunk_start <= d <= chunk_end}
                if chunk_dates:
                    # Pad +/-1 day in UTC fetch so Europe/London DST edges have full 24h coverage
                    fetch_start = chunk_start - timedelta(days=1)
                    fetch_end = min(chunk_end + timedelta(days=1), today - timedelta(days=1))
                    df_chunk = _fetch_previous_runs_chunk(fetch_start, fetch_end)
                    hist_written += _write_daily_partitions(
                        df_chunk,
                        nwp_dir,
                        allowed_dates=chunk_dates,
                        protect_previous_runs=True,
                    )
                chunk_start = chunk_end + timedelta(days=1)

    live_written = 0
    if include_forward_days >= 0 and e_d >= today:
        live_dates = {today + timedelta(days=i) for i in range(include_forward_days + 1)}
        df_live = _fetch_live_forecast_horizon(forecast_days=max(4, include_forward_days + 2))
        live_written = _write_daily_partitions(
            df_live,
            nwp_dir,
            allowed_dates=live_dates,
            protect_previous_runs=False,
        )

    return {"historical_partitions_written": hist_written, "live_partitions_written": live_written}


def compute_nwp_catch_up_days(
    nwp_dir: Path | str = NWP_DIR_DEFAULT,
    today: date | None = None,
    min_days: int = 3,
) -> int:
    """Compute catch-up days for NWP so all past live_forecast/missing dates become previous_runs.

    Unlike curated/mix stores, data/nwp contains future live_forecast partitions
    (today..today+2), so filename max alone understates the gap since the last
    complete previous_runs partition.
    """
    ref_today = today or datetime.now(LONDON_TZ).date()
    d_p = Path(nwp_dir)
    if not d_p.exists():
        return min_days
    past_dates: list[date] = []
    for p in d_p.glob("date=*.parquet"):
        try:
            d_val = date.fromisoformat(p.stem.removeprefix("date="))
        except ValueError:
            continue
        if d_val < ref_today:
            past_dates.append(d_val)
    if not past_dates:
        return min_days
    # Walk backwards up to 30 days to catch any lingering live_forecast or missing historical day
    scan_start = max(min(past_dates), ref_today - timedelta(days=30))
    earliest_incomplete: date | None = None
    day = scan_start
    while day < ref_today:
        if not _is_historical_partition_complete(d_p / f"date={day.isoformat()}.parquet"):
            earliest_incomplete = day
            break
        day += timedelta(days=1)
    if earliest_incomplete is not None:
        return max(min_days, (ref_today - earliest_incomplete).days + 1)
    return min_days


def load_nwp_store(nwp_dir: Path | str = NWP_DIR_DEFAULT) -> pd.DataFrame:
    """Load all daily NWP partitions into a deduplicated UTC-sorted DataFrame."""
    path = Path(nwp_dir)
    if not path.exists():
        raise FileNotFoundError(f"NWP directory not found: {path}")
    files = sorted(path.glob("date=*.parquet"))
    if not files:
        files = sorted(path.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet partitions found in NWP directory: {path}")
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    df["period_start_utc"] = pd.to_datetime(df["period_start_utc"], utc=True)
    df = df.drop_duplicates(subset=["period_start_utc"], keep="last").sort_values(
        "period_start_utc"
    )
    return df.reset_index(drop=True)

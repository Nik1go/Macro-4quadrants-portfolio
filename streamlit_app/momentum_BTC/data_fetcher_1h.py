"""
Hourly (1H) Crypto Data Fetcher, Historical Backfill & Migration Tool.

Architecture:
- Stores strictly CLOSED 1H candles (`close_time < now_ms`) in Parquet format under:
    data/crypto_1h/ALT_USDT/<SYMBOL>.parquet
    data/crypto_1h/ALT_BTC/<SYMBOL>.parquet
- Keeps daily `data/crypto/` completely untouched and seeds the 1H symbol universe from the
  union of daily `universe_master.json`, `daily_universe.json`, local 1H files, and current
  active Binance Top-N tickers (zero survivorship bias).
- Historical backfill (`--mode backfill`) uses Binance Vision bulk monthly ZIP archives first
  (`data.binance.vision`, zero API rate-limit, handles both ms and post-2025 microsecond timestamps),
  then completes the tail via Binance Spot REST `/api/v3/klines?interval=1h`.
- Incremental hourly update (`--mode update`, called by Airflow at XX:05 UTC) re-reads the last
  `overlap_hours` (default 6h) of strictly closed candles, deduplicates on `timestamp`, writes
  atomically, preserves delisted histories, and supports checkpointed resumption.

Usage on VPS:
    # 1) Full historical migration/backfill from 2023-01-01 (resumable if interrupted)
    ./airflow_venv/bin/python streamlit_app/momentum_BTC/data_fetcher_1h.py --mode backfill --start-date 2023-01-01

    # 2) Incremental hourly update (strictly closed 1H bars)
    ./airflow_venv/bin/python streamlit_app/momentum_BTC/data_fetcher_1h.py --mode update

    # 3) Offline integrity audit of local 1H Parquet datasets
    ./airflow_venv/bin/python streamlit_app/momentum_BTC/data_fetcher_1h.py --mode audit
"""

import argparse
import io
import json
import os
import sys
import time
import zipfile
from typing import List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import data_fetcher as dfetch_daily

API_BASE = dfetch_daily.API_BASE
VISION_BASE = "https://data.binance.vision/data/spot/monthly/klines"
INTERVAL_1H = "1h"
MAX_LIMIT = 1000
DEFAULT_OVERLAP_HOURS = 6
PARQUET_COLS = ["timestamp", "open", "high", "low", "close", "volume", "quote_volume"]


def _get_1h_dirs(data_root_1h: Optional[str] = None) -> Tuple[str, str, str]:
    """Resolve `data/crypto_1h/{ALT_USDT, ALT_BTC}` directories."""
    if data_root_1h is None:
        project_root = os.path.dirname(os.path.dirname(CURRENT_DIR))
        root_1h = os.path.join(project_root, "data", "crypto_1h")
    else:
        root_1h = data_root_1h

    alt_usdt_dir = os.path.join(root_1h, "ALT_USDT")
    alt_btc_dir = os.path.join(root_1h, "ALT_BTC")
    os.makedirs(alt_usdt_dir, exist_ok=True)
    os.makedirs(alt_btc_dir, exist_ok=True)
    return root_1h, alt_usdt_dir, alt_btc_dir


def _last_closed_utc_hour(now_utc: Optional[pd.Timestamp] = None) -> pd.Timestamp:
    """
    Return the tz-naive UTC open timestamp of the most recently CLOSED 1H candle.
    At 14:05 UTC, the candle that just closed at 13:59:59.999 has open timestamp 13:00:00.
    """
    now_ts = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    else:
        now_ts = now_ts.tz_convert("UTC")
    return (now_ts.floor("h") - pd.Timedelta(hours=1)).tz_localize(None)


def _atomic_write_parquet(df: pd.DataFrame, path: str) -> None:
    tmp_path = f"{path}.tmp.{os.getpid()}"
    df.to_parquet(tmp_path, index=False, compression="snappy")
    os.replace(tmp_path, path)


def _existing_parquet_symbols(directory: str) -> Set[str]:
    if not os.path.exists(directory):
        return set()
    return {
        f[:-8]
        for f in os.listdir(directory)
        if f.endswith(".parquet") and not f.startswith(".")
    }


def _normalize_epoch_ms(arr: np.ndarray) -> np.ndarray:
    """
    Normalize Binance timestamps to milliseconds.
    Binance Vision Spot switched from ms (13 digits) to microseconds (16 digits) in Jan 2025.
    """
    vals = arr.astype(np.int64)
    return np.where(vals > 10**14, vals // 1000, vals)


def parse_closed_1h_klines(raw_rows_or_df, now_ms: int) -> pd.DataFrame:
    """
    Convert raw Binance 1H kline rows (from REST JSON or Vision CSV) into a clean,
    deduplicated DataFrame containing ONLY strictly closed candles (`close_time < now_ms`).
    """
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_asset_volume", "number_of_trades",
        "taker_buy_base_vol", "taker_buy_quote_vol", "ignore",
    ]
    if isinstance(raw_rows_or_df, pd.DataFrame):
        if raw_rows_or_df.empty:
            return pd.DataFrame(columns=PARQUET_COLS)
        df = raw_rows_or_df.copy()
        if len(df.columns) >= 12 and "open_time" not in df.columns:
            df = df.iloc[:, :12]
            df.columns = cols
    else:
        if not raw_rows_or_df:
            return pd.DataFrame(columns=PARQUET_COLS)
        df = pd.DataFrame(raw_rows_or_df, columns=cols)

    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df["close_time"] = pd.to_numeric(df["close_time"], errors="coerce")
    df = df.dropna(subset=["open_time", "close_time"])
    if df.empty:
        return pd.DataFrame(columns=PARQUET_COLS)

    open_ms = _normalize_epoch_ms(df["open_time"].to_numpy(dtype=np.float64))
    close_ms = _normalize_epoch_ms(df["close_time"].to_numpy(dtype=np.float64))

    # Strict closed-candle filter: at HH:05 UTC, candle HH has close_time = HH:59:59.999 > now_ms -> excluded!
    closed_mask = close_ms < int(now_ms)
    if not np.any(closed_mask):
        return pd.DataFrame(columns=PARQUET_COLS)

    df = df.loc[closed_mask].copy()
    open_ms = open_ms[closed_mask]

    df["timestamp"] = pd.to_datetime(open_ms, unit="ms", utc=True).tz_localize(None)
    for c in ["open", "high", "low", "close", "volume", "quote_asset_volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.rename(columns={"quote_asset_volume": "quote_volume"})
    df = df.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"])
    df = df[PARQUET_COLS]
    df = df.drop_duplicates(subset=["timestamp"], keep="last")
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def fetch_binance_1h_rest(
    symbol: str,
    start_ts: pd.Timestamp,
    end_ts: Optional[pd.Timestamp] = None,
    now_utc: Optional[pd.Timestamp] = None,
    session: Optional[requests.Session] = None,
    sleep_sec: float = 0.05,
) -> Tuple[pd.DataFrame, str]:
    """
    Fetch strictly closed 1H klines from Binance Spot REST `/api/v3/klines` with pagination.
    Returns `(DataFrame, status)` where `status` in `{"ok", "delisted_or_invalid", "network_error", "empty"}`.
    """
    url = f"{API_BASE}/api/v3/klines"
    now_t = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    if now_t.tzinfo is None:
        now_t = now_t.tz_localize("UTC")
    now_ms = int(now_t.timestamp() * 1000)

    s_ts = pd.Timestamp(start_ts)
    if s_ts.tzinfo is None:
        s_ts = s_ts.tz_localize("UTC")
    start_ms = int(s_ts.timestamp() * 1000)

    if end_ts is not None:
        e_ts = pd.Timestamp(end_ts)
        if e_ts.tzinfo is None:
            e_ts = e_ts.tz_localize("UTC")
        end_ms = min(now_ms, int(e_ts.timestamp() * 1000))
    else:
        end_ms = now_ms

    if start_ms >= end_ms:
        return pd.DataFrame(columns=PARQUET_COLS), "empty"

    http = session or requests.Session()
    all_rows = []
    status = "ok"
    retries_left = 4

    while start_ms < end_ms:
        params = {
            "symbol": symbol,
            "interval": INTERVAL_1H,
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": MAX_LIMIT,
        }
        try:
            r = http.get(url, params=params, timeout=15)
            if r.status_code == 429:
                retry_after = int(r.headers.get("Retry-After", "5") or 5)
                print(f"  Rate limited (429) on {symbol}, sleeping {retry_after}s...")
                time.sleep(max(2, retry_after))
                continue
            if r.status_code == 418:
                print(f"  IP backoff (418) on {symbol}, sleeping 30s...")
                time.sleep(30)
                continue
            if r.status_code in (400, 404):
                status = "delisted_or_invalid"
                break
            r.raise_for_status()
            rows = r.json()
            if not rows:
                break
            all_rows.extend(rows)
            last_close_ms = int(rows[-1][6])
            next_start_ms = last_close_ms + 1
            if next_start_ms <= start_ms:
                break
            start_ms = next_start_ms
            if len(rows) < MAX_LIMIT:
                break
            if sleep_sec > 0:
                time.sleep(sleep_sec)
        except requests.RequestException as e:
            retries_left -= 1
            if retries_left > 0:
                time.sleep(1.5)
                continue
            print(f"  Network error fetching 1H REST {symbol}: {e}")
            status = "network_error"
            break
        except Exception as e:
            print(f"  Unexpected error fetching 1H REST {symbol}: {e}")
            status = "network_error"
            break

    df = parse_closed_1h_klines(all_rows, now_ms=now_ms)
    if df.empty and status == "ok":
        status = "empty"
    return df, status


def fetch_binance_vision_monthly_1h(
    symbol: str,
    start_date: str,
    now_utc: Optional[pd.Timestamp] = None,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """
    Download completed monthly 1H kline ZIP archives from Binance Vision (`data.binance.vision`)
    from `start_date` up to the previous completed calendar month (zero API rate-limit).
    """
    now_t = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    if now_t.tzinfo is None:
        now_t = now_t.tz_localize("UTC")
    now_ms = int(now_t.timestamp() * 1000)

    s_month = pd.Timestamp(start_date).replace(day=1)
    # Only completed months strictly before the current UTC month exist as monthly ZIPs
    cur_month_start = pd.Timestamp(now_t.year, now_t.month, 1)
    last_complete_month = cur_month_start - pd.DateOffset(months=1)
    if s_month > last_complete_month:
        return pd.DataFrame(columns=PARQUET_COLS)

    months = pd.date_range(s_month, last_complete_month, freq="MS")
    http = session or requests.Session()
    frames = []

    for m_dt in months:
        ym = m_dt.strftime("%Y-%m")
        url = f"{VISION_BASE}/{symbol}/1h/{symbol}-1h-{ym}.zip"
        try:
            r = http.get(url, timeout=15)
            if r.status_code == 404:
                continue
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
                if not csv_names:
                    continue
                with zf.open(csv_names[0]) as f:
                    raw_df = pd.read_csv(f, header=None)
            parsed = parse_closed_1h_klines(raw_df, now_ms=now_ms)
            if not parsed.empty:
                frames.append(parsed)
        except Exception:
            continue

    if not frames:
        return pd.DataFrame(columns=PARQUET_COLS)

    out = pd.concat(frames, ignore_index=True)
    out = out[out["timestamp"] >= pd.Timestamp(start_date)]
    out = out.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
    return out


def discover_1h_universe(
    data_root_1h: Optional[str] = None,
    daily_data_root: Optional[str] = None,
    refresh_live_top_n: int = 80,
    max_symbols: Optional[int] = None,
    session: Optional[requests.Session] = None,
    now_utc: Optional[pd.Timestamp] = None,
) -> Tuple[List[str], List[str]]:
    """
    Build the point-in-time historical symbol universe for 1H collection by taking the union of:
    1. Existing daily `universe_master.json` & `daily_universe.json` (zero survivorship bias)
    2. Existing 1H Parquet files on disk
    3. Current live Binance active Top-N (optional network refresh)
    """
    root_1h, alt_u_1h, alt_b_1h = _get_1h_dirs(data_root_1h)
    daily_u_dir, daily_b_dir = dfetch_daily._get_data_dirs(data_root=daily_data_root)
    daily_root = os.path.dirname(daily_u_dir)

    usdt_set: Set[str] = {"BTCUSDT"}
    btc_set: Set[str] = set()

    # 1. Seed from existing 1H Parquets & master_1h
    usdt_set.update(_existing_parquet_symbols(alt_u_1h))
    btc_set.update(_existing_parquet_symbols(alt_b_1h))
    master_1h_path = os.path.join(root_1h, "universe_master_1h.json")
    if os.path.exists(master_1h_path):
        try:
            with open(master_1h_path, "r", encoding="utf-8") as f:
                m1h = json.load(f)
            usdt_set.update(m1h.get("usdt_symbols", []))
            btc_set.update(m1h.get("btc_symbols", []))
        except Exception:
            pass

    # 2. Seed from daily universe_master.json, daily_universe.json, and daily CSVs
    daily_master_path = os.path.join(daily_root, "universe_master.json")
    if os.path.exists(daily_master_path):
        try:
            with open(daily_master_path, "r", encoding="utf-8") as f:
                dm = json.load(f)
            usdt_set.update(dm.get("usdt_symbols", []))
            btc_set.update(dm.get("btc_symbols", []))
        except Exception:
            pass

    daily_univ_path = os.path.join(daily_root, "daily_universe.json")
    if os.path.exists(daily_univ_path):
        try:
            with open(daily_univ_path, "r", encoding="utf-8") as f:
                du = json.load(f)
            for snap in du.values():
                usdt_set.update(snap.get("usdt_symbols", []))
                btc_set.update(snap.get("btc_symbols", []))
        except Exception:
            pass

    usdt_set.update(dfetch_daily._existing_csv_symbols(daily_u_dir))
    btc_set.update(dfetch_daily._existing_csv_symbols(daily_b_dir))

    # 3. Optional live Binance Top-N refresh
    if refresh_live_top_n and refresh_live_top_n > 0:
        try:
            live_u, live_b = dfetch_daily.fetch_top_symbols(
                n=refresh_live_top_n,
                data_root=daily_data_root,
                now_utc=now_utc,
                session=session,
            )
            usdt_set.update(live_u)
            btc_set.update(live_b)
        except Exception as e:
            print(f"Live ticker refresh skipped ({e}), using local historical universe.")

    # Filter out stablecoins / wrapped tokens (keep BTCUSDT)
    usdt_list = sorted(s for s in usdt_set if s == "BTCUSDT" or (s.endswith("USDT") and not dfetch_daily._is_excluded(s)))
    valid_bases = {s[:-4] for s in usdt_list if s != "BTCUSDT"}
    btc_list = sorted(s for s in btc_set if s.endswith("BTC") and s[:-3] in valid_bases)

    if max_symbols is not None and max_symbols > 0 and len(usdt_list) > max_symbols:
        # Prioritize BTCUSDT + symbols appearing most frequently in archived daily_universe.json
        freq = {}
        if os.path.exists(daily_univ_path):
            try:
                du = json.load(open(daily_univ_path, "r", encoding="utf-8"))
                for snap in du.values():
                    for rank_i, sym in enumerate(snap.get("usdt_symbols", [])):
                        freq[sym] = freq.get(sym, 0) + max(1, 30 - rank_i)
            except Exception:
                pass
        others = [s for s in usdt_list if s != "BTCUSDT"]
        others.sort(key=lambda s: (-freq.get(s, 0), s))
        usdt_list = ["BTCUSDT"] + others[: max_symbols - 1]
        kept_bases = {s[:-4] for s in usdt_list if s != "BTCUSDT"}
        btc_list = [s for s in btc_list if s[:-3] in kept_bases]

    dfetch_daily._atomic_write_json(
        {
            "usdt_symbols": usdt_list,
            "btc_symbols": btc_list,
            "updated_at_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        master_1h_path,
    )
    return usdt_list, btc_list


def _clean_existing_1h(df: pd.DataFrame, max_closed_ts: pd.Timestamp) -> pd.DataFrame:
    if df is None or df.empty or "timestamp" not in df.columns:
        return pd.DataFrame(columns=PARQUET_COLS)
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    if getattr(work["timestamp"].dt, "tz", None) is not None:
        work["timestamp"] = work["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)
    for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce")
        else:
            work[c] = np.nan
    work = work.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"])
    work = work[work["timestamp"] <= max_closed_ts]
    work = work[PARQUET_COLS].drop_duplicates(subset=["timestamp"], keep="last")
    return work.sort_values("timestamp").reset_index(drop=True)


def update_1h_symbol(
    symbol: str,
    target_dir: str,
    start_date: str = "2023-01-01",
    overlap_hours: int = DEFAULT_OVERLAP_HOURS,
    use_vision_for_backfill: bool = True,
    force_backfill: bool = False,
    now_utc: Optional[pd.Timestamp] = None,
    session: Optional[requests.Session] = None,
) -> Optional[str]:
    """
    Backfill or incrementally update a single symbol's 1H Parquet file with strictly closed bars.
    Preserves existing local history if Binance no longer returns the symbol.
    """
    pq_path = os.path.join(target_dir, f"{symbol}.parquet")
    max_closed_ts = _last_closed_utc_hour(now_utc)
    start_ts = pd.Timestamp(start_date)

    existing_df = pd.DataFrame(columns=PARQUET_COLS)
    had_unclosed = False
    if os.path.exists(pq_path):
        try:
            raw_ex = pd.read_parquet(pq_path)
            if not raw_ex.empty and "timestamp" in raw_ex.columns:
                raw_max = pd.to_datetime(raw_ex["timestamp"]).max()
                if getattr(raw_max, "tzinfo", None) is not None:
                    raw_max = raw_max.tz_convert("UTC").tz_localize(None)
                if raw_max > max_closed_ts:
                    had_unclosed = True
            existing_df = _clean_existing_1h(raw_ex, max_closed_ts=max_closed_ts)
        except Exception as e:
            print(f"  Could not read existing 1H parquet for {symbol}: {e}")
            existing_df = pd.DataFrame(columns=PARQUET_COLS)

    frames = []
    if not existing_df.empty:
        frames.append(existing_df)

    need_full_backfill = force_backfill or existing_df.empty or (existing_df["timestamp"].min() > start_ts + pd.Timedelta(days=3))
    rest_start = start_ts

    if need_full_backfill and use_vision_for_backfill:
        vis_df = fetch_binance_vision_monthly_1h(symbol, start_date=start_date, now_utc=now_utc, session=session)
        if not vis_df.empty:
            frames.append(vis_df)
            rest_start = vis_df["timestamp"].max() + pd.Timedelta(hours=1)
    elif not existing_df.empty and not force_backfill:
        recheck_ts = existing_df["timestamp"].max() - pd.Timedelta(hours=max(1, int(overlap_hours)))
        rest_start = max(start_ts, recheck_ts)

    # Fetch remaining recent closed candles via REST API
    rest_df, api_status = fetch_binance_1h_rest(
        symbol,
        start_ts=rest_start,
        now_utc=now_utc,
        session=session,
    )
    if not rest_df.empty:
        frames.append(rest_df)

    if not frames:
        print(f"  {symbol}: no 1H closed data available ({api_status})")
        return None

    combined = pd.concat(frames, ignore_index=True)
    combined = combined[combined["timestamp"] <= max_closed_ts]
    combined = combined.drop_duplicates(subset=["timestamp"], keep="last")
    combined = combined.sort_values("timestamp").reset_index(drop=True)

    if combined.empty:
        return None

    if rest_df.empty and not existing_df.empty and not had_unclosed and len(combined) == len(existing_df):
        if api_status == "delisted_or_invalid":
            print(f"  {symbol}: preserved ({len(existing_df)} bars, delisted/inactive on Binance)")
        return pq_path

    _atomic_write_parquet(combined, pq_path)
    print(
        f"  {symbol:<12s} -> {len(combined):6d} closed 1H bars "
        f"({combined['timestamp'].iloc[0].strftime('%Y-%m-%d')} .. {combined['timestamp'].iloc[-1].strftime('%Y-%m-%d %H:%M')})"
    )
    return pq_path


def run_1h_collection(
    mode: str = "update",
    start_date: str = "2023-01-01",
    overlap_hours: int = DEFAULT_OVERLAP_HOURS,
    include_btc_pairs: bool = True,
    use_vision: bool = True,
    max_symbols: Optional[int] = None,
    resume: bool = True,
    data_root_1h: Optional[str] = None,
    daily_data_root: Optional[str] = None,
    now_utc: Optional[pd.Timestamp] = None,
    session: Optional[requests.Session] = None,
) -> dict:
    """
    Run either full historical 1H backfill (`mode='backfill'`) or hourly incremental update (`mode='update'`).
    Checkpointed per symbol for safe resumption after interruption.
    """
    root_1h, alt_u_dir, alt_b_dir = _get_1h_dirs(data_root_1h)
    max_closed_ts = _last_closed_utc_hour(now_utc)
    target_key = max_closed_ts.strftime("%Y-%m-%dT%H:00Z")
    http = session or requests.Session()

    usdt_syms, btc_syms = discover_1h_universe(
        data_root_1h=data_root_1h,
        daily_data_root=daily_data_root,
        refresh_live_top_n=80,
        max_symbols=max_symbols,
        session=http,
        now_utc=now_utc,
    )
    if not include_btc_pairs:
        btc_syms = []

    cp_name = "backfill_1h_checkpoint.json" if mode == "backfill" else "fetch_1h_checkpoint.json"
    cp_path = os.path.join(root_1h, cp_name)
    done_u: Set[str] = set()
    done_b: Set[str] = set()

    if resume and os.path.exists(cp_path):
        try:
            cp = json.load(open(cp_path, "r", encoding="utf-8"))
            same_run = (mode == "backfill" and cp.get("start_date") == start_date) or (
                mode == "update" and cp.get("target_closed_hour") == target_key
            )
            if same_run and not cp.get("completed", False):
                done_u = set(cp.get("completed_usdt", []))
                done_b = set(cp.get("completed_btc", []))
                print(f"Resuming 1H {mode}: {len(done_u)} USDT & {len(done_b)} BTC symbols already completed.")
        except Exception:
            pass

    results = {"ALT_USDT": {}, "ALT_BTC": {}, "target_closed_hour": target_key}
    force_bf = mode == "backfill"

    print(f"\n=== 1H {mode.upper()} | ALT_USDT ({len(usdt_syms)} symbols, up to {target_key}) ===")
    for sym in usdt_syms:
        pq = os.path.join(alt_u_dir, f"{sym}.parquet")
        if sym in done_u and os.path.exists(pq):
            results["ALT_USDT"][sym] = pq
            continue
        p = update_1h_symbol(
            sym,
            alt_u_dir,
            start_date=start_date,
            overlap_hours=overlap_hours,
            use_vision_for_backfill=use_vision,
            force_backfill=force_bf,
            now_utc=now_utc,
            session=http,
        )
        if p:
            results["ALT_USDT"][sym] = p
        done_u.add(sym)
        dfetch_daily._atomic_write_json(
            {
                "mode": mode,
                "start_date": start_date,
                "target_closed_hour": target_key,
                "completed_usdt": sorted(done_u),
                "completed_btc": sorted(done_b),
                "completed": False,
            },
            cp_path,
        )

    if btc_syms:
        print(f"\n=== 1H {mode.upper()} | ALT_BTC ({len(btc_syms)} symbols, up to {target_key}) ===")
        for sym in btc_syms:
            pq = os.path.join(alt_b_dir, f"{sym}.parquet")
            if sym in done_b and os.path.exists(pq):
                results["ALT_BTC"][sym] = pq
                continue
            p = update_1h_symbol(
                sym,
                alt_b_dir,
                start_date=start_date,
                overlap_hours=overlap_hours,
                use_vision_for_backfill=use_vision,
                force_backfill=force_bf,
                now_utc=now_utc,
                session=http,
            )
            if p:
                results["ALT_BTC"][sym] = p
            done_b.add(sym)
            dfetch_daily._atomic_write_json(
                {
                    "mode": mode,
                    "start_date": start_date,
                    "target_closed_hour": target_key,
                    "completed_usdt": sorted(done_u),
                    "completed_btc": sorted(done_b),
                    "completed": False,
                },
                cp_path,
            )

    dfetch_daily._atomic_write_json(
        {
            "mode": mode,
            "start_date": start_date,
            "target_closed_hour": target_key,
            "completed_usdt": sorted(done_u),
            "completed_btc": sorted(done_b),
            "completed": True,
            "finished_at_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        cp_path,
    )
    print(f"\n1H {mode} complete: {len(results['ALT_USDT'])} USDT, {len(results['ALT_BTC'])} BTC datasets ready.")
    return results


def audit_1h_directory(data_root_1h: Optional[str] = None, now_utc: Optional[pd.Timestamp] = None) -> dict:
    """Offline integrity check on local 1H Parquet datasets (duplicates, unclosed bars, large gaps)."""
    root_1h, alt_u_dir, alt_b_dir = _get_1h_dirs(data_root_1h)
    max_closed = _last_closed_utc_hour(now_utc)

    report = {
        "max_closed_hour": max_closed.strftime("%Y-%m-%d %H:%M"),
        "usdt_files": 0,
        "btc_files": 0,
        "total_bars": 0,
        "files_with_duplicates": 0,
        "files_with_unclosed": 0,
        "btc_range": None,
        "btc_missing_hours": 0,
    }
    for label, dpath in [("ALT_USDT", alt_u_dir), ("ALT_BTC", alt_b_dir)]:
        for f in sorted(os.listdir(dpath)):
            if not f.endswith(".parquet"):
                continue
            df = pd.read_parquet(os.path.join(dpath, f))
            if label == "ALT_USDT":
                report["usdt_files"] += 1
            else:
                report["btc_files"] += 1
            if df.empty:
                continue
            ts = pd.to_datetime(df["timestamp"])
            report["total_bars"] += len(df)
            if ts.duplicated().any():
                report["files_with_duplicates"] += 1
            if ts.max() > max_closed:
                report["files_with_unclosed"] += 1
            if f == "BTCUSDT.parquet":
                full_h = pd.date_range(ts.min(), ts.max(), freq="h")
                report["btc_range"] = f"{ts.min()} -> {ts.max()} ({len(df)} bars)"
                report["btc_missing_hours"] = int(len(full_h) - ts.nunique())

    dfetch_daily._atomic_write_json(report, os.path.join(root_1h, "audit_1h_report.json"))
    print("1H Offline Audit:", json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="1H Crypto Data Fetcher & Historical Backfill")
    parser.add_argument("--mode", choices=["backfill", "update", "audit"], default="update")
    parser.add_argument("--start-date", default="2023-01-01", help="Start date for 1H backfill (YYYY-MM-DD).")
    parser.add_argument("--overlap-hours", type=int, default=DEFAULT_OVERLAP_HOURS)
    parser.add_argument("--usdt-only", action="store_true", help="Skip ALT/BTC pairs during fetch.")
    parser.add_argument("--no-vision", action="store_true", help="Use Binance REST API only instead of Vision ZIPs.")
    parser.add_argument("--max-symbols", type=int, default=None, help="Optional cap on USDT symbols (e.g. 100).")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint.")
    parser.add_argument("--data-root-1h", default=None, help="Optional custom data/crypto_1h directory.")
    args = parser.parse_args()

    if args.mode == "audit":
        audit_1h_directory(data_root_1h=args.data_root_1h)
    else:
        run_1h_collection(
            mode=args.mode,
            start_date=args.start_date,
            overlap_hours=args.overlap_hours,
            include_btc_pairs=not args.usdt_only,
            use_vision=not args.no_vision,
            max_symbols=args.max_symbols,
            resume=not args.no_resume,
            data_root_1h=args.data_root_1h,
        )


if __name__ == "__main__":
    main()

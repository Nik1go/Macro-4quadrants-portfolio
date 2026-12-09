"""
Binance USD-M Futures Data Fetcher: Historical Funding Rates & Sentiment Archiver.

Why this module exists:
1. Funding Rate (`/fapi/v1/fundingRate`):
   - Real P&L component on perpetual shorts (when funding is negative, shorts PAY longs every 8h;
     extreme negative funding also flags crowded shorts / squeeze risk).
   - Full multi-year history is available publicly on Binance Futures API (no key required).
2. Open Interest & Whale / Retail Long-Short Ratios (`/futures/data/*`):
   - `openInterestHist` (total perp Open Interest in coins & USD)
   - `topLongShortAccountRatio` (Whales / Top 20% traders by margin - account ratio)
   - `topLongShortPositionRatio` (Whales / Top 20% traders by margin - position size ratio)
   - `globalLongShortAccountRatio` (Retails / All accounts long/short ratio)
   - Binance only retains ~30 days of rolling history on these endpoints. Archiving them hourly
     and deduplicating on `timestamp` builds a clean proprietary time series over time.

Storage layout (isolated from Spot `data/crypto` and `data/crypto_1h`):
    data/crypto_futures/funding/<SYMBOL>.parquet
    data/crypto_futures/sentiment/<SYMBOL>.parquet

Usage on VPS:
    # 1) One-time historical Funding backfill (2023-01-01 -> now) + initial 30d OI & L/S snapshot
    ./airflow_venv/bin/python -u streamlit_app/momentum_BTC/futures_data_fetcher.py --mode backfill --start-date 2023-01-01

    # 2) Incremental update (called hourly by Airflow DAG)
    ./airflow_venv/bin/python -u streamlit_app/momentum_BTC/futures_data_fetcher.py --mode update

    # 3) Offline integrity audit
    ./airflow_venv/bin/python -u streamlit_app/momentum_BTC/futures_data_fetcher.py --mode audit
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

FAPI_BASE = "https://fapi.binance.com"
VISION_METRICS_BASE = "https://data.binance.vision/data/futures/um/daily/metrics"
VISION_S3_LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FUNDING_COLS = ["timestamp", "funding_rate", "mark_price"]
SENTIMENT_COLS = [
    "timestamp",
    "open_interest",
    "open_interest_usd",
    "top_trader_account_ls_ratio",
    "top_trader_position_ls_ratio",
    "global_account_ls_ratio",
]


def _get_futures_dirs(futures_root: Optional[str] = None) -> Tuple[str, str, str]:
    """Resolve `data/crypto_futures/{funding, sentiment}` directories."""
    if futures_root is None:
        project_root = os.path.dirname(os.path.dirname(CURRENT_DIR))
        root = os.path.join(project_root, "data", "crypto_futures")
    else:
        root = futures_root
    funding_dir = os.path.join(root, "funding")
    sentiment_dir = os.path.join(root, "sentiment")
    os.makedirs(funding_dir, exist_ok=True)
    os.makedirs(sentiment_dir, exist_ok=True)
    return root, funding_dir, sentiment_dir


def _atomic_write_parquet(df: pd.DataFrame, path: str) -> None:
    tmp_path = f"{path}.tmp.{os.getpid()}"
    df.to_parquet(tmp_path, index=False, compression="snappy")
    os.replace(tmp_path, path)


def _request_json(
    url: str,
    params: Optional[dict] = None,
    timeout: int = 20,
    max_retries: int = 4,
) -> Optional[object]:
    """GET JSON with polite backoff on Binance 429 / 418 / 5xx."""
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (429, 418):
                retry_after = int(resp.headers.get("Retry-After", 5 * (attempt + 1)))
                time.sleep(min(retry_after, 60))
                continue
            if resp.status_code in (400, 404):
                # Invalid / non-futures symbol
                return None
            if resp.status_code >= 500:
                time.sleep(2 * (attempt + 1))
                continue
            return None
        except requests.RequestException:
            if attempt == max_retries - 1:
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def fetch_futures_perp_symbols(timeout: int = 20) -> Set[str]:
    """Fetch all USDT-margined perpetual symbols listed on Binance Futures."""
    data = _request_json(f"{FAPI_BASE}/fapi/v1/exchangeInfo", timeout=timeout)
    if not isinstance(data, dict):
        return set()
    syms: Set[str] = set()
    for info in data.get("symbols", []):
        if (
            info.get("quoteAsset") == "USDT"
            and info.get("contractType") == "PERPETUAL"
        ):
            syms.add(info["symbol"])
    return syms


def discover_target_symbols(
    futures_root: Optional[str] = None,
    max_symbols: Optional[int] = None,
) -> List[str]:
    """
    Collect candidate USDT symbols prioritized by actual Top-N backtest relevance:
    1) BTCUSDT
    2) Symbols appearing most frequently in `daily_universe.json` + `daily_universe_vision.json`
       (so `--max-symbols 100` always captures ETH, SOL, XRP, BNB, DOGE, SUI, AVAX, LINK, etc.
       rather than alphabetical `A*` micro-caps)
    3) Symbols present in `data/crypto_1h/ALT_USDT`
    4) Remaining daily/funding universe symbols.
    """
    project_root = os.path.dirname(os.path.dirname(CURRENT_DIR))
    freq_counts: Dict[str, int] = {}

    for univ_fname in ("daily_universe.json", "daily_universe_vision.json"):
        upath = os.path.join(project_root, "data", "crypto", univ_fname)
        if os.path.exists(upath):
            try:
                with open(upath, "r", encoding="utf-8") as f:
                    du = json.load(f)
                weight = 3 if univ_fname == "daily_universe.json" else 1
                for snap in du.values():
                    for sym in snap.get("usdt_symbols", []):
                        freq_counts[sym] = freq_counts.get(sym, 0) + weight
            except Exception:
                pass

    hourly_syms: Set[str] = set()
    alt_1h_dir = os.path.join(project_root, "data", "crypto_1h", "ALT_USDT")
    if os.path.exists(alt_1h_dir):
        for fn in os.listdir(alt_1h_dir):
            if fn.endswith(".parquet"):
                hourly_syms.add(fn[:-8])

    candidates: Set[str] = {"BTCUSDT"} | set(freq_counts.keys()) | hourly_syms

    u1h_path = os.path.join(project_root, "data", "crypto_1h", "universe_master_1h.json")
    if os.path.exists(u1h_path):
        try:
            with open(u1h_path, "r", encoding="utf-8") as f:
                candidates.update(json.load(f).get("usdt_symbols", []))
        except Exception:
            pass

    ud_path = os.path.join(project_root, "data", "crypto", "universe_master.json")
    if os.path.exists(ud_path):
        try:
            with open(ud_path, "r", encoding="utf-8") as f:
                candidates.update(json.load(f).get("usdt_symbols", []))
        except Exception:
            pass

    _, funding_dir, _ = _get_futures_dirs(futures_root)
    if os.path.exists(funding_dir):
        for fn in os.listdir(funding_dir):
            if fn.endswith(".parquet"):
                candidates.add(fn[:-8])

    def _sort_key(s: str):
        return (-freq_counts.get(s, 0), 0 if s in hourly_syms else 1, s)

    ordered = ["BTCUSDT"] + sorted((s for s in candidates if s != "BTCUSDT"), key=_sort_key)
    if max_symbols is not None and max_symbols > 0:
        ordered = ordered[: int(max_symbols)]
    return ordered


def fetch_funding_history(
    symbol: str,
    start_ms: int,
    end_ms: int,
    pause_s: float = 0.08,
) -> pd.DataFrame:
    """
    Paginate Binance `/fapi/v1/fundingRate` (limit=1000 per call, 8h intervals -> ~333 days/call).
    Returns tz-naive UTC DataFrame with columns `FUNDING_COLS`.
    """
    rows: List[dict] = []
    cursor = int(start_ms)
    end_ms = int(end_ms)

    while cursor <= end_ms:
        payload = _request_json(
            f"{FAPI_BASE}/fapi/v1/fundingRate",
            params={
                "symbol": symbol,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 1000,
            },
        )
        if not payload or not isinstance(payload, list):
            break

        last_ts = cursor
        for item in payload:
            try:
                ft = int(item["fundingTime"])
                fr = float(item["fundingRate"])
                mp_raw = item.get("markPrice", "")
                mp = float(mp_raw) if mp_raw not in ("", None) else np.nan
                rows.append({"fundingTime": ft, "funding_rate": fr, "mark_price": mp})
                if ft > last_ts:
                    last_ts = ft
            except (KeyError, TypeError, ValueError):
                continue

        if len(payload) < 1000 or last_ts <= cursor:
            break
        cursor = last_ts + 1
        if pause_s > 0:
            time.sleep(pause_s)

    if not rows:
        return pd.DataFrame(columns=FUNDING_COLS)

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True).dt.tz_localize(None)
    # Round to nearest second to neutralize occasional 1-5ms Binance jitter (e.g. 08:00:00.002)
    df["timestamp"] = df["timestamp"].dt.round("min")
    df = df[FUNDING_COLS].drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
    return df


def _fetch_sentiment_series(
    endpoint: str,
    symbol: str,
    period: str = "1h",
    limit: int = 500,
    start_ms: Optional[int] = None,
    end_ms: Optional[int] = None,
) -> List[dict]:
    params = {"symbol": symbol, "period": period, "limit": int(limit)}
    if start_ms is not None:
        params["startTime"] = int(start_ms)
    if end_ms is not None:
        params["endTime"] = int(end_ms)
    payload = _request_json(f"{FAPI_BASE}/futures/data/{endpoint}", params=params)
    return payload if isinstance(payload, list) else []


def fetch_sentiment_snapshot(
    symbol: str,
    period: str = "1h",
    limit: int = 500,
    pause_s: float = 0.05,
) -> pd.DataFrame:
    """
    Fetch Open Interest + Whale (Top Traders) & Retail (Global) Long/Short ratios for `symbol`.
    Note: Binance retains only the last ~30 days on `/futures/data/*`.
    """
    oi_rows = _fetch_sentiment_series("openInterestHist", symbol, period=period, limit=limit)
    if pause_s > 0:
        time.sleep(pause_s)
    top_acc_rows = _fetch_sentiment_series("topLongShortAccountRatio", symbol, period=period, limit=limit)
    if pause_s > 0:
        time.sleep(pause_s)
    top_pos_rows = _fetch_sentiment_series("topLongShortPositionRatio", symbol, period=period, limit=limit)
    if pause_s > 0:
        time.sleep(pause_s)
    glob_rows = _fetch_sentiment_series("globalLongShortAccountRatio", symbol, period=period, limit=limit)

    frames: List[pd.DataFrame] = []

    if oi_rows:
        df_oi = pd.DataFrame(oi_rows)
        if "timestamp" in df_oi.columns:
            df_oi["timestamp"] = pd.to_datetime(df_oi["timestamp"].astype("int64"), unit="ms", utc=True).dt.tz_localize(None).dt.floor("h")
            df_oi["open_interest"] = pd.to_numeric(df_oi.get("sumOpenInterest"), errors="coerce")
            df_oi["open_interest_usd"] = pd.to_numeric(df_oi.get("sumOpenInterestValue"), errors="coerce")
            frames.append(df_oi[["timestamp", "open_interest", "open_interest_usd"]].drop_duplicates("timestamp", keep="last"))

    if top_acc_rows:
        df_ta = pd.DataFrame(top_acc_rows)
        if "timestamp" in df_ta.columns:
            df_ta["timestamp"] = pd.to_datetime(df_ta["timestamp"].astype("int64"), unit="ms", utc=True).dt.tz_localize(None).dt.floor("h")
            df_ta["top_trader_account_ls_ratio"] = pd.to_numeric(df_ta.get("longShortRatio"), errors="coerce")
            frames.append(df_ta[["timestamp", "top_trader_account_ls_ratio"]].drop_duplicates("timestamp", keep="last"))

    if top_pos_rows:
        df_tp = pd.DataFrame(top_pos_rows)
        if "timestamp" in df_tp.columns:
            df_tp["timestamp"] = pd.to_datetime(df_tp["timestamp"].astype("int64"), unit="ms", utc=True).dt.tz_localize(None).dt.floor("h")
            df_tp["top_trader_position_ls_ratio"] = pd.to_numeric(df_tp.get("longShortRatio"), errors="coerce")
            frames.append(df_tp[["timestamp", "top_trader_position_ls_ratio"]].drop_duplicates("timestamp", keep="last"))

    if glob_rows:
        df_gl = pd.DataFrame(glob_rows)
        if "timestamp" in df_gl.columns:
            df_gl["timestamp"] = pd.to_datetime(df_gl["timestamp"].astype("int64"), unit="ms", utc=True).dt.tz_localize(None).dt.floor("h")
            df_gl["global_account_ls_ratio"] = pd.to_numeric(df_gl.get("longShortRatio"), errors="coerce")
            frames.append(df_gl[["timestamp", "global_account_ls_ratio"]].drop_duplicates("timestamp", keep="last"))

    if not frames:
        return pd.DataFrame(columns=SENTIMENT_COLS)

    merged = frames[0]
    for f in frames[1:]:
        merged = pd.merge(merged, f, on="timestamp", how="outer")

    for col in SENTIMENT_COLS:
        if col not in merged.columns:
            merged[col] = np.nan

    merged = (
        merged[SENTIMENT_COLS]
        .drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return merged


def _merge_and_save_parquet(new_df: pd.DataFrame, path: str, cols: List[str]) -> Tuple[int, Optional[str], Optional[str]]:
    """Merge new rows into existing Parquet without ever losing archived history."""
    existing_df = pd.DataFrame(columns=cols)
    if os.path.exists(path):
        try:
            existing_df = pd.read_parquet(path)
            existing_df["timestamp"] = pd.to_datetime(existing_df["timestamp"])
        except Exception:
            existing_df = pd.DataFrame(columns=cols)

    if new_df is None or new_df.empty:
        if existing_df.empty:
            return 0, None, None
        return len(existing_df), str(existing_df["timestamp"].min()), str(existing_df["timestamp"].max())

    if existing_df.empty:
        combined = new_df[cols].copy()
    else:
        combined = pd.concat([existing_df[cols], new_df[cols]], ignore_index=True)

    combined = (
        combined.drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    _atomic_write_parquet(combined, path)
    return len(combined), str(combined["timestamp"].min()), str(combined["timestamp"].max())


def run_futures_collection(
    mode: str = "update",
    start_date: str = "2023-01-01",
    symbols: Optional[List[str]] = None,
    max_symbols: Optional[int] = None,
    include_sentiment: bool = True,
    sentiment_period: str = "1h",
    futures_root: Optional[str] = None,
    now_utc: Optional[pd.Timestamp] = None,
) -> Dict[str, object]:
    """
    Collect Binance USD-M Futures Funding Rates and Open Interest / Whale-Retail L/S ratios.

    - `mode="backfill"`: Full historical 8h funding from `start_date` + 30-day rolling sentiment snapshot.
    - `mode="update"`: Incremental funding (last 3 days overlap) + incremental sentiment (last 48 bars).
    """
    root, funding_dir, sentiment_dir = _get_futures_dirs(futures_root)
    now_ts = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    else:
        now_ts = now_ts.tz_convert("UTC")
    end_ms = int(now_ts.timestamp() * 1000)

    target_symbols = symbols if symbols is not None else discover_target_symbols(futures_root=root, max_symbols=max_symbols)

    # Filter to valid USD-M Perpetual contracts when exchangeInfo is reachable
    perp_symbols = fetch_futures_perp_symbols()
    if perp_symbols:
        valid_symbols = [s for s in target_symbols if s in perp_symbols]
        skipped_spot_only = len(target_symbols) - len(valid_symbols)
    else:
        valid_symbols = list(target_symbols)
        skipped_spot_only = 0

    checkpoint_path = os.path.join(root, "funding_checkpoint.json")
    done_backfill: Set[str] = set()
    if mode == "backfill" and os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                done_backfill = set(json.load(f).get("completed_symbols", []))
        except Exception:
            done_backfill = set()

    funding_ok = 0
    sentiment_ok = 0
    errors: List[str] = []

    print(
        f"Futures collection mode={mode} | targets={len(valid_symbols)} perp symbols "
        f"(skipped {skipped_spot_only} spot-only) | start_date={start_date}"
    )

    for idx, sym in enumerate(valid_symbols, 1):
        funding_path = os.path.join(funding_dir, f"{sym}.parquet")
        sentiment_path = os.path.join(sentiment_dir, f"{sym}.parquet")

        # 1) Funding Rate
        try:
            if mode == "backfill" and sym in done_backfill and os.path.exists(funding_path):
                funding_ok += 1
            else:
                if mode == "update" and os.path.exists(funding_path):
                    start_dt = now_ts - pd.Timedelta(days=3)
                else:
                    start_dt = pd.Timestamp(start_date, tz="UTC")
                start_ms = int(start_dt.timestamp() * 1000)
                df_fund = fetch_funding_history(sym, start_ms=start_ms, end_ms=end_ms)
                n_rows, mn, mx = _merge_and_save_parquet(df_fund, funding_path, FUNDING_COLS)
                if n_rows > 0:
                    funding_ok += 1
                    if mode == "backfill":
                        done_backfill.add(sym)
                        with open(checkpoint_path, "w", encoding="utf-8") as f:
                            json.dump({"completed_symbols": sorted(done_backfill)}, f, indent=2)
                    if idx % 10 == 0 or idx == len(valid_symbols) or sym == "BTCUSDT":
                        print(f"  [{idx:>3d}/{len(valid_symbols)}] {sym:<12s} funding={n_rows:>5d} rows ({str(mn)[:10]} .. {str(mx)[:10]})")
        except Exception as exc:
            errors.append(f"{sym}:funding:{exc}")

        # 2) Open Interest + Whale/Retail L/S ratios
        if include_sentiment:
            try:
                sent_limit = 500 if mode == "backfill" else 48
                df_sent = fetch_sentiment_snapshot(sym, period=sentiment_period, limit=sent_limit)
                n_s, _, _ = _merge_and_save_parquet(df_sent, sentiment_path, SENTIMENT_COLS)
                if n_s > 0:
                    sentiment_ok += 1
            except Exception as exc:
                errors.append(f"{sym}:sentiment:{exc}")

    if mode == "backfill" and os.path.exists(checkpoint_path) and not errors:
        try:
            os.remove(checkpoint_path)
        except OSError:
            pass

    summary = {
        "mode": mode,
        "timestamp_utc": now_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_perp_symbols": len(valid_symbols),
        "skipped_spot_only": skipped_spot_only,
        "funding_updated": funding_ok,
        "sentiment_updated": sentiment_ok,
        "errors": errors[:20],
    }
    print(
        f"Futures collection complete: {funding_ok} funding files, "
        f"{sentiment_ok} sentiment files, {len(errors)} errors."
    )
    return summary


def audit_futures_datasets(futures_root: Optional[str] = None) -> Dict[str, object]:
    """Offline integrity audit of stored Futures funding and sentiment Parquet files."""
    _, funding_dir, sentiment_dir = _get_futures_dirs(futures_root)

    fund_files = sorted(f for f in os.listdir(funding_dir) if f.endswith(".parquet"))
    sent_files = sorted(f for f in os.listdir(sentiment_dir) if f.endswith(".parquet"))

    fund_rows = 0
    fund_dups = 0
    btc_range = None
    for fn in fund_files:
        df = pd.read_parquet(os.path.join(funding_dir, fn))
        fund_rows += len(df)
        fund_dups += int(df["timestamp"].duplicated().sum())
        if fn == "BTCUSDT.parquet" and not df.empty:
            btc_range = f"{df['timestamp'].min()} -> {df['timestamp'].max()} ({len(df)} bars)"

    sent_rows = 0
    sent_dups = 0
    sent_btc_range = None
    for fn in sent_files:
        df = pd.read_parquet(os.path.join(sentiment_dir, fn))
        sent_rows += len(df)
        sent_dups += int(df["timestamp"].duplicated().sum())
        if fn == "BTCUSDT.parquet" and not df.empty:
            sent_btc_range = f"{df['timestamp'].min()} -> {df['timestamp'].max()} ({len(df)} bars)"

    report = {
        "funding_files": len(fund_files),
        "funding_total_rows": fund_rows,
        "funding_duplicates": fund_dups,
        "funding_btc_range": btc_range,
        "sentiment_files": len(sent_files),
        "sentiment_total_rows": sent_rows,
        "sentiment_duplicates": sent_dups,
        "sentiment_btc_range": sent_btc_range,
    }
    print("Futures Offline Audit:", json.dumps(report, indent=2))
    return report


def parse_vision_metrics_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """
    Parse a Binance Vision Futures daily `metrics` CSV (5-minute snapshots) and resample
    cleanly to 1H granularity aligned with `SENTIMENT_COLS`:
      - `sum_open_interest` -> `open_interest`
      - `sum_open_interest_value` -> `open_interest_usd`
      - `count_toptrader_long_short_ratio` -> `top_trader_account_ls_ratio` (Whales accounts)
      - `sum_toptrader_long_short_ratio` -> `top_trader_position_ls_ratio` (Whales positions)
      - `count_long_short_ratio` -> `global_account_ls_ratio` (Retails / all accounts)
    """
    df = pd.read_csv(io.BytesIO(raw_bytes))
    if df.empty or "create_time" not in df.columns:
        return pd.DataFrame(columns=SENTIMENT_COLS)

    ts = pd.to_datetime(df["create_time"], utc=True, errors="coerce").dt.tz_localize(None)
    df = df[ts.notna()].copy()
    if df.empty:
        return pd.DataFrame(columns=SENTIMENT_COLS)

    df["timestamp"] = ts[ts.notna()].dt.floor("h")
    out = pd.DataFrame({
        "timestamp": df["timestamp"],
        "open_interest": pd.to_numeric(df.get("sum_open_interest"), errors="coerce"),
        "open_interest_usd": pd.to_numeric(df.get("sum_open_interest_value"), errors="coerce"),
        "top_trader_account_ls_ratio": pd.to_numeric(df.get("count_toptrader_long_short_ratio"), errors="coerce"),
        "top_trader_position_ls_ratio": pd.to_numeric(df.get("sum_toptrader_long_short_ratio"), errors="coerce"),
        "global_account_ls_ratio": pd.to_numeric(df.get("count_long_short_ratio"), errors="coerce"),
    })
    # Take last 5m snapshot inside each 1H bucket (exact hour-end reading)
    out = (
        out.sort_values("timestamp")
        .groupby("timestamp", as_index=False)
        .last()[SENTIMENT_COLS]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return out


def _list_vision_metrics_keys(symbol: str, start_date: str, end_date: str, timeout: int = 15) -> List[str]:
    """Query Binance Vision S3 listing for exact existing daily metrics ZIP keys for `symbol`."""
    prefix = f"data/futures/um/daily/metrics/{symbol}/"
    keys: List[str] = []
    continuation = None
    pages = 0
    while pages < 10:
        pages += 1
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if continuation:
            params["continuation-token"] = continuation
        try:
            resp = requests.get(VISION_S3_LIST_URL, params=params, timeout=timeout)
            if resp.status_code != 200:
                return []
            root = ET.fromstring(resp.text)
            ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
            for obj in root.findall(f"{ns}Contents"):
                k_el = obj.find(f"{ns}Key")
                if k_el is None or not k_el.text or not k_el.text.endswith(".zip"):
                    continue
                # Filename format: {SYM}-metrics-YYYY-MM-DD.zip
                fname = k_el.text.rsplit("/", 1)[-1]
                date_part = fname.replace(f"{symbol}-metrics-", "").replace(".zip", "")
                if len(date_part) == 10 and start_date <= date_part <= end_date:
                    keys.append(k_el.text)
            is_trunc = root.find(f"{ns}IsTruncated")
            next_tok = root.find(f"{ns}NextContinuationToken")
            if is_trunc is not None and is_trunc.text == "true" and next_tok is not None and next_tok.text:
                continuation = next_tok.text
            else:
                break
        except Exception:
            return []
    return sorted(keys)


def fetch_symbol_vision_metrics(
    symbol: str,
    start_date: str = "2023-01-01",
    end_date: Optional[str] = None,
    workers_per_symbol: int = 8,
    timeout: int = 15,
) -> pd.DataFrame:
    """Download historical daily Futures metrics (OI + Whales + Retails) from Binance Vision for `symbol`."""
    if end_date is None:
        end_date = (pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    keys = _list_vision_metrics_keys(symbol, start_date=start_date, end_date=end_date, timeout=timeout)
    if not keys:
        # Fallback if S3 listing is unavailable
        dates = pd.date_range(start_date, end_date, freq="D")
        keys = [f"data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{d.strftime('%Y-%m-%d')}.zip" for d in dates]

    def _download_one(key: str) -> Optional[pd.DataFrame]:
        url = f"https://data.binance.vision/{key}"
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code != 200:
                return None
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                for name in zf.namelist():
                    if name.endswith(".csv"):
                        parsed = parse_vision_metrics_csv_bytes(zf.read(name))
                        return parsed if not parsed.empty else None
        except Exception:
            return None
        return None

    frames: List[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=max(1, int(workers_per_symbol))) as pool:
        for df_day in pool.map(_download_one, keys):
            if df_day is not None and not df_day.empty:
                frames.append(df_day)

    if not frames:
        return pd.DataFrame(columns=SENTIMENT_COLS)

    combined = pd.concat(frames, ignore_index=True)
    combined = (
        combined.drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return combined


def run_vision_sentiment_backfill(
    start_date: str = "2023-01-01",
    symbols: Optional[List[str]] = None,
    max_symbols: Optional[int] = 100,
    workers: int = 8,
    futures_root: Optional[str] = None,
) -> Dict[str, object]:
    """
    Backfill multi-year Open Interest + Whales & Retails Long/Short ratios from Binance Vision
    (`data.binance.vision/data/futures/um/daily/metrics/`), overcoming the 30-day REST API limit.
    Resumable via `vision_sentiment_checkpoint.json`.
    """
    root, _, sentiment_dir = _get_futures_dirs(futures_root)
    ckpt_path = os.path.join(root, "vision_sentiment_checkpoint.json")

    target_symbols = symbols if symbols is not None else discover_target_symbols(futures_root=root, max_symbols=max_symbols)
    perp_symbols = fetch_futures_perp_symbols()
    if perp_symbols:
        valid_symbols = [s for s in target_symbols if s in perp_symbols]
    else:
        valid_symbols = list(target_symbols)

    done: Set[str] = set()
    if os.path.exists(ckpt_path):
        try:
            with open(ckpt_path, "r", encoding="utf-8") as f:
                done = set(json.load(f).get("completed_symbols", []))
        except Exception:
            done = set()

    print(
        f"Binance Vision Futures Metrics Backfill (OI + Whales + Retails) | "
        f"targets={len(valid_symbols)} | already_done={len(done)} | start_date={start_date}"
    )

    updated = 0
    for idx, sym in enumerate(valid_symbols, 1):
        sent_path = os.path.join(sentiment_dir, f"{sym}.parquet")
        if sym in done and os.path.exists(sent_path):
            updated += 1
            continue
        df_vis = fetch_symbol_vision_metrics(sym, start_date=start_date, workers_per_symbol=workers)
        n_rows, mn, mx = _merge_and_save_parquet(df_vis, sent_path, SENTIMENT_COLS)
        if n_rows > 0:
            updated += 1
        done.add(sym)
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump({"completed_symbols": sorted(done)}, f, indent=2)
        print(f"  [{idx:>3d}/{len(valid_symbols)}] {sym:<12s} sentiment={n_rows:>6d} 1H bars ({str(mn)[:10]} .. {str(mx)[:10]})")

    if os.path.exists(ckpt_path) and len(done) >= len(valid_symbols):
        try:
            os.remove(ckpt_path)
        except OSError:
            pass

    print(f"Binance Vision Futures Metrics backfill complete: {updated} symbols saved.")
    return {"updated_symbols": updated, "start_date": start_date}


def main():
    parser = argparse.ArgumentParser(description="Binance USD-M Futures Funding & Sentiment Archiver")
    parser.add_argument("--mode", choices=["backfill", "backfill-vision", "update", "audit"], default="update")
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--max-symbols", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8, help="Concurrent downloads for --mode backfill-vision")
    parser.add_argument("--no-sentiment", action="store_true", help="Skip OI / Long-Short sentiment endpoints")
    parser.add_argument("--sentiment-period", default="1h", choices=["1h", "4h", "1d"])
    args = parser.parse_args()

    if args.mode == "audit":
        audit_futures_datasets()
    elif args.mode == "backfill-vision":
        run_vision_sentiment_backfill(
            start_date=args.start_date,
            max_symbols=args.max_symbols if args.max_symbols is not None else 100,
            workers=args.workers,
        )
    else:
        run_futures_collection(
            mode=args.mode,
            start_date=args.start_date,
            max_symbols=args.max_symbols,
            include_sentiment=not args.no_sentiment,
            sentiment_period=args.sentiment_period,
        )


if __name__ == "__main__":
    main()

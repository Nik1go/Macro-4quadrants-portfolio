"""
Data Fetcher for Crypto Momentum Pipeline.

Guarantees (Requirements 1 & 2):
- Strictly closed daily candles only (`close_time < as_of_ms`), so a run at 00:05 UTC
  never records the just-opened candle of day J as if day J were complete.
- Re-reads at least the previous closed day (`overlap_days >= 2`, default 3) on every run
  so any previously truncated or interrupted row is automatically corrected.
- Deduplicates by `date` (`keep="last"`), sorts chronologically, and writes CSVs atomically.
- Supports checkpointed resumption (`data/crypto/fetch_checkpoint.json`) after interruption.
- Preserves existing CSV history when Binance no longer serves a delisted/inactive pair,
  and tracks all historical symbols (`universe_master.json` union existing CSVs) so assets
  that leave the Top-N continue to have their price series updated while listed.
- Archives daily universe snapshots in `data/crypto/daily_universe.json` keyed by the latest
  closed candle date (observability date-1) without overwriting past dates, and excludes
  stale/halted tickers (`closeTime` older than 48 hours).
"""

import json
import os
import time
import requests
import pandas as pd

API_BASE = "https://api.binance.com"
INTERVAL = "1d"
MAX_LIMIT = 1000
DEFAULT_OVERLAP_DAYS = 3

# Stablecoins, wrapped tokens, and fiat-backed tokens to exclude
EXCLUDED_SYMBOLS = {
    "USDCUSDT", "BUSDUSDT", "TUSDUSDT", "DAIUSDT", "FDUSDUSDT",
    "USDPUSDT", "EURUSDT", "WBTCUSDT", "WBETHUSDT", "STETHUSDT",
    "BETHUSDT", "USD1USDT", "USDTUSDT", "PYUSDUSDT", "GBPUSDT",
    "AEURUSDT", "USTCUSDT", "USDEUSDT", "TUSD", "RLUSDUSDT",
}

# Keywords that indicate stablecoins/fiat tokens to auto-exclude
EXCLUDED_KEYWORDS = ["USD", "EUR", "GBP", "USDS", "DAI", "TUSD", "BUSD", "FDUSD"]

TOP_N = 80  # Wide universe so rolling/daily top-N selection is free of survivorship bias


def _get_data_dirs(data_root=None):
    """Resolve data directories relative to the project root (or custom `data_root` for tests)."""
    if data_root is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        crypto_dir = os.path.join(project_root, "data", "crypto")
    else:
        crypto_dir = data_root

    alt_usdt_dir = os.path.join(crypto_dir, "ALT_USDT")
    alt_btc_dir = os.path.join(crypto_dir, "ALT_BTC")

    os.makedirs(alt_usdt_dir, exist_ok=True)
    os.makedirs(alt_btc_dir, exist_ok=True)

    return alt_usdt_dir, alt_btc_dir


def _is_excluded(symbol: str) -> bool:
    """Check if a symbol is a stablecoin/fiat/wrapped token by exact match or keyword."""
    if symbol in EXCLUDED_SYMBOLS:
        return True
    base = symbol[:-4] if symbol.endswith("USDT") else symbol
    for kw in EXCLUDED_KEYWORDS:
        if kw in base:
            return True
    return False


def _atomic_write_csv(df: pd.DataFrame, csv_path: str) -> None:
    """Write DataFrame atomically via temporary file + os.replace."""
    tmp_path = f"{csv_path}.tmp.{os.getpid()}"
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, csv_path)


def _atomic_write_json(payload: dict, json_path: str) -> None:
    """Write JSON atomically via temporary file + os.replace."""
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    tmp_path = f"{json_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, json_path)


def _existing_csv_symbols(directory: str) -> set:
    if not os.path.exists(directory):
        return set()
    return {
        f[:-4]
        for f in os.listdir(directory)
        if f.endswith(".csv") and not f.startswith(".")
    }


def _last_closed_utc_date(now_utc: pd.Timestamp = None) -> str:
    """
    Return YYYY-MM-DD of the most recently CLOSED daily UTC candle.
    At 2026-03-31 00:05 UTC, the candle that just closed is 2026-03-30.
    """
    now_ts = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    else:
        now_ts = now_ts.tz_convert("UTC")
    last_closed = (now_ts.floor("D") - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return last_closed


def fetch_top_symbols(n=TOP_N, data_root=None, now_utc=None, session=None):
    """
    Dynamically fetch the Top N active cryptocurrencies by 24h USDT quote volume
    from Binance that also have an active ALT/BTC pair.

    Preserves:
    - `daily_universe.json`: immutable daily snapshots keyed by the closed candle date
      (observable at 00:05 UTC the next morning), plus quote volumes in USDT.
    - `universe_master.json`: cumulative union of all current, previously tracked,
      and locally stored CSV symbols so assets leaving the top continue to be updated.
    """
    url = f"{API_BASE}/api/v3/ticker/24hr"
    alt_usdt_dir, alt_btc_dir = _get_data_dirs(data_root=data_root)
    crypto_dir = os.path.dirname(alt_usdt_dir)
    master_file = os.path.join(crypto_dir, "universe_master.json")
    daily_univ_file = os.path.join(crypto_dir, "daily_universe.json")

    now_ts = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    now_ms = int(now_ts.timestamp() * 1000)
    snapshot_date = _last_closed_utc_date(now_ts)

    # Seed master universe with both universe_master.json AND existing CSV files on disk
    master_usdt = _existing_csv_symbols(alt_usdt_dir)
    master_btc = _existing_csv_symbols(alt_btc_dir)

    if os.path.exists(master_file):
        try:
            with open(master_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                master_usdt.update(data.get("usdt_symbols", []))
                master_btc.update(data.get("btc_symbols", []))
        except Exception as e:
            print(f"⚠️ Error reading master universe: {e}")

    http = session or requests
    try:
        r = http.get(url, timeout=15)
        r.raise_for_status()
        tickers = r.json()
    except Exception as e:
        print(f"❌ Failed to fetch ticker data: {e}")
        if master_usdt:
            print("   Using existing master universe from local storage.")
            return sorted(master_usdt), sorted(master_btc)
        print("   Falling back to default symbol list")
        return _fallback_symbols()

    # Only keep genuinely active symbols (ticker closeTime within last 48h, volume > 0)
    stale_cutoff_ms = now_ms - (48 * 3600 * 1000)
    active_tickers = {}
    for t in tickers:
        sym = t.get("symbol", "")
        close_time_ms = int(t.get("closeTime", 0) or 0)
        qvol = float(t.get("quoteVolume", 0) or 0)
        count = int(t.get("count", 0) or 0)
        if qvol > 0 and count > 0 and (close_time_ms == 0 or close_time_ms >= stale_cutoff_ms):
            active_tickers[sym] = t

    usdt_tickers = [
        t for sym, t in active_tickers.items()
        if sym.endswith("USDT") and not _is_excluded(sym)
    ]
    usdt_tickers.sort(key=lambda t: float(t.get("quoteVolume", 0)), reverse=True)

    top_usdt = ["BTCUSDT"]
    btc_pairs = []
    quote_volumes = {}
    if "BTCUSDT" in active_tickers:
        quote_volumes["BTCUSDT"] = float(active_tickers["BTCUSDT"].get("quoteVolume", 0.0))

    skipped = []
    for t in usdt_tickers:
        sym = t["symbol"]
        if sym == "BTCUSDT":
            continue
        if len(top_usdt) >= n + 1:
            break
        btc_sym = sym[:-4] + "BTC"
        if btc_sym in active_tickers:
            top_usdt.append(sym)
            btc_pairs.append(btc_sym)
            quote_volumes[sym] = float(t.get("quoteVolume", 0.0))
        else:
            skipped.append(sym)

    print(f"\n📋 Top {len(top_usdt)} active symbols selected for closed day {snapshot_date}:")
    for i, sym in enumerate(top_usdt[:25], 1):
        vol = quote_volumes.get(sym, 0.0)
        print(f"   {i:2d}. {sym:<12s} — 24h Quote Vol: ${vol:>15,.0f}")
    if skipped:
        print(f"\n⚠️ Skipped {len(skipped)} (no active BTC pair): {', '.join(skipped[:10])}")

    # Merge into Master Universe (never drop exited assets)
    master_usdt.update(top_usdt)
    master_btc.update(btc_pairs)

    try:
        _atomic_write_json(
            {
                "usdt_symbols": sorted(master_usdt),
                "btc_symbols": sorted(master_btc),
                "updated_at_utc": now_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            master_file,
        )
        print(f"\n💾 Master Universe updated: {len(master_usdt)} USDT pairs tracked historically.")
    except Exception as e:
        print(f"⚠️ Could not save master universe: {e}")

    # Archive Daily Universe snapshot keyed by snapshot_date (never overwrite an already-archived day)
    daily_univ = {}
    if os.path.exists(daily_univ_file):
        try:
            with open(daily_univ_file, "r", encoding="utf-8") as f:
                daily_univ = json.load(f)
        except Exception as e:
            print(f"⚠️ Error reading daily_universe.json: {e}")

    if snapshot_date not in daily_univ:
        daily_univ[snapshot_date] = {
            "usdt_symbols": top_usdt,
            "btc_symbols": btc_pairs,
            "quote_volumes_usdt": quote_volumes,
            "recorded_at_utc": now_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        try:
            _atomic_write_json(dict(sorted(daily_univ.items())), daily_univ_file)
            print(f"💾 Daily Universe archived for closed day {snapshot_date}: {len(top_usdt)} USDT pairs.")
        except Exception as e:
            print(f"⚠️ Could not save daily universe: {e}")
    else:
        print(f"ℹ️ Daily Universe snapshot for {snapshot_date} already archived (preserved intact).")

    return sorted(master_usdt), sorted(master_btc)


def _fallback_symbols():
    """Fallback symbol list if API call fails and no local master universe exists."""
    usdt = [
        "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
        "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "TRXUSDT",
        "DOTUSDT", "LTCUSDT", "NEARUSDT", "UNIUSDT",
        "ATOMUSDT", "AAVEUSDT", "XLMUSDT", "SUIUSDT", "FETUSDT",
    ]
    btc = [s[:-4] + "BTC" for s in usdt if s != "BTCUSDT"]
    return usdt, btc


def parse_closed_klines(all_rows, now_ms: int) -> pd.DataFrame:
    """
    Convert raw Binance kline rows into a clean, deduplicated DataFrame containing
    ONLY strictly closed candles (`close_time < now_ms`).
    """
    if not all_rows:
        return pd.DataFrame()

    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_asset_volume", "number_of_trades",
        "taker_buy_base_vol", "taker_buy_quote_vol", "ignore",
    ]
    df = pd.DataFrame(all_rows, columns=cols)
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df["close_time"] = pd.to_numeric(df["close_time"], errors="coerce")

    # CRITICAL FIX: Discard any candle that has NOT closed yet at `now_ms`!
    # At 00:05 UTC on day J, day J's candle has close_time = J 23:59:59.999 > now_ms -> excluded!
    df = df[df["close_time"] < now_ms].copy()
    if df.empty:
        return pd.DataFrame()

    # Date is derived from open_time (00:00:00 UTC of the closed day)
    df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")

    for c in ["open", "high", "low", "close", "volume", "quote_asset_volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.rename(columns={"quote_asset_volume": "quote_volume"})
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    df = df[["date", "open", "high", "low", "close", "volume", "quote_volume"]]
    df = df.drop_duplicates(subset=["date"], keep="last")
    df = df.sort_values("date").reset_index(drop=True)
    return df


def fetch_binance_klines(
    symbol,
    interval=INTERVAL,
    start_dt="2020-01-01",
    end_dt=None,
    now_utc=None,
    session=None,
    return_status=False,
):
    """
    Download strictly CLOSED daily klines for `symbol` from Binance via pagination.

    Returns:
        DataFrame with columns [date, open, high, low, close, volume, quote_volume]
        (or `(DataFrame, status_str)` when `return_status=True`, where `status_str` is
        one of `"ok"`, `"delisted_or_invalid"`, `"network_error"`, `"empty"`).
    """
    url = f"{API_BASE}/api/v3/klines"
    now_ts = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    now_ms = int(now_ts.timestamp() * 1000)

    start_ms = int(pd.Timestamp(start_dt, tz="UTC").timestamp() * 1000)
    end_ms = now_ms
    if end_dt is not None:
        end_ts = pd.Timestamp(end_dt, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
        end_ms = min(now_ms, int(end_ts.timestamp() * 1000))

    if start_ms >= end_ms:
        empty = pd.DataFrame()
        return (empty, "empty") if return_status else empty

    all_rows = []
    http = session or requests.Session()
    status = "ok"
    retries_left = 3

    while start_ms < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": MAX_LIMIT,
        }
        try:
            r = http.get(url, params=params, timeout=15)
            if r.status_code == 429:
                print(f"  Rate limited on {symbol}, sleeping 5s...")
                time.sleep(5)
                continue
            if r.status_code in (400, 404):
                # Invalid / delisted symbol on Binance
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
            time.sleep(0.04)
        except requests.RequestException as e:
            retries_left -= 1
            if retries_left > 0:
                time.sleep(1.0)
                continue
            print(f"  Error fetching {symbol}: {e}")
            status = "network_error"
            break
        except Exception as e:
            print(f"  Unexpected error fetching {symbol}: {e}")
            status = "network_error"
            break

    df = parse_closed_klines(all_rows, now_ms=now_ms)
    if df.empty and status == "ok":
        status = "empty"
    return (df, status) if return_status else df


def _clean_existing_df(existing_df: pd.DataFrame, max_closed_date: str) -> pd.DataFrame:
    """
    Normalize an existing CSV DataFrame, remove any unclosed future/current-day candle
    (`date > max_closed_date`), deduplicate, and sort chronologically.
    """
    if existing_df is None or existing_df.empty or "date" not in existing_df.columns:
        return pd.DataFrame()
    df = existing_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "quote_volume" in df.columns:
        df["quote_volume"] = pd.to_numeric(df["quote_volume"], errors="coerce")
    else:
        df["quote_volume"] = float("nan")
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    # Drop any candle after max_closed_date (e.g. a 00:05 partial candle written today!)
    df = df[df["date"] <= max_closed_date]
    keep_cols = ["date", "open", "high", "low", "close", "volume", "quote_volume"]
    df = df[[c for c in keep_cols if c in df.columns]]
    df = df.drop_duplicates(subset=["date"], keep="last")
    df = df.sort_values("date").reset_index(drop=True)
    return df


def _update_csv(
    symbol,
    data_dir,
    start_date="2020-01-01",
    overlap_days=DEFAULT_OVERLAP_DAYS,
    now_utc=None,
    session=None,
):
    """
    Incrementally update a CSV file for `symbol`:
    - Only writes strictly closed candles (`date <= last_closed_utc_date`).
    - Always re-fetches at least `overlap_days` (default 3 days >= yesterday) prior to
      the last stored date so any partial candle or stale write is overwritten cleanly.
    - Deduplicates by `date` (`keep="last"`).
    - Preserves existing CSV intact if Binance no longer returns the symbol.
    """
    csv_path = os.path.join(data_dir, f"{symbol}.csv")
    max_closed_date = _last_closed_utc_date(now_utc)

    raw_existing = pd.DataFrame()
    existing_df = pd.DataFrame()
    fetch_start = start_date
    had_unclosed_row = False

    if os.path.exists(csv_path):
        try:
            raw_existing = pd.read_csv(csv_path)
            if not raw_existing.empty and "date" in raw_existing.columns:
                raw_max = str(raw_existing["date"].max())[:10]
                if raw_max > max_closed_date:
                    had_unclosed_row = True
            existing_df = _clean_existing_df(raw_existing, max_closed_date=max_closed_date)
        except Exception as e:
            print(f"  ⚠️ Could not parse existing CSV for {symbol}: {e}")
            existing_df = pd.DataFrame()

        if not existing_df.empty:
            last_date = pd.to_datetime(existing_df["date"].max())
            overlap_days_eff = max(1, int(overlap_days))
            recheck_date = last_date - pd.Timedelta(days=overlap_days_eff)
            fetch_start = max(pd.Timestamp(start_date), recheck_date).strftime("%Y-%m-%d")

    new_df, api_status = fetch_binance_klines(
        symbol,
        start_dt=fetch_start,
        now_utc=now_utc,
        session=session,
        return_status=True,
    )

    if new_df.empty:
        if not existing_df.empty:
            # Preserve existing historical data even if symbol was delisted or returned no rows!
            if had_unclosed_row or len(existing_df) != len(raw_existing):
                _atomic_write_csv(existing_df, csv_path)
            msg_extra = " (delisted/inactive on Binance — history preserved)" if api_status == "delisted_or_invalid" else ""
            print(f"  ✅ {symbol} preserved ({len(existing_df)} rows){msg_extra}")
            return csv_path
        print(f"  ⚠️ {symbol} no closed data available ({api_status})")
        return None

    if not existing_df.empty:
        # Preserve existing quote_volume where new_df doesn't cover older dates
        combined = pd.concat([existing_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["date"], keep="last")
        combined = combined.sort_values("date").reset_index(drop=True)
    else:
        combined = new_df

    combined = combined[combined["date"] <= max_closed_date].reset_index(drop=True)
    _atomic_write_csv(combined, csv_path)
    print(f"  ✅ {symbol} → {len(combined)} closed rows saved (last: {combined['date'].iloc[-1]})")
    return csv_path


def _load_checkpoint(checkpoint_path: str, run_target_date: str) -> dict:
    if os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                cp = json.load(f)
            if cp.get("target_closed_date") == run_target_date and not cp.get("completed", False):
                return cp
        except Exception:
            pass
    return {
        "target_closed_date": run_target_date,
        "completed_usdt": [],
        "completed_btc": [],
        "completed": False,
    }


def fetch_all_crypto_data(
    start_date="2020-01-01",
    overlap_days=DEFAULT_OVERLAP_DAYS,
    data_root=None,
    now_utc=None,
    resume=True,
    session=None,
):
    """
    Fetch and save all crypto data with resume-on-interruption support:
    1. Discover current active Top-N + merge with full historical Master Universe & local CSVs
    2. Download closed candles for USDT pairs (re-reading `overlap_days` >= yesterday)
    3. Download closed candles for ALT/BTC pairs (re-reading `overlap_days` >= yesterday)
    4. Checkpoint progress after each symbol so an interrupted run resumes cleanly.
    """
    alt_usdt_dir, alt_btc_dir = _get_data_dirs(data_root=data_root)
    crypto_dir = os.path.dirname(alt_usdt_dir)
    checkpoint_path = os.path.join(crypto_dir, "fetch_checkpoint.json")
    target_closed_date = _last_closed_utc_date(now_utc)

    results = {"ALT_USDT": {}, "ALT_BTC": {}, "target_closed_date": target_closed_date}
    http = session or requests.Session()

    usdt_symbols, btc_symbols = fetch_top_symbols(
        n=TOP_N, data_root=data_root, now_utc=now_utc, session=http
    )

    cp = _load_checkpoint(checkpoint_path, target_closed_date) if resume else {
        "target_closed_date": target_closed_date,
        "completed_usdt": [],
        "completed_btc": [],
        "completed": False,
    }
    done_usdt = set(cp.get("completed_usdt", []))
    done_btc = set(cp.get("completed_btc", []))

    if done_usdt or done_btc:
        print(
            f"🔄 Resuming interrupted fetch for {target_closed_date}: "
            f"{len(done_usdt)} USDT & {len(done_btc)} BTC symbols already completed."
        )

    print("\n" + "=" * 60)
    print(f"📡 Fetching CLOSED ALT/USDT pairs up to {target_closed_date} (overlap={overlap_days}d)...")
    print("=" * 60)
    for symbol in usdt_symbols:
        csv_path = os.path.join(alt_usdt_dir, f"{symbol}.csv")
        if symbol in done_usdt and os.path.exists(csv_path):
            results["ALT_USDT"][symbol] = csv_path
            continue
        path = _update_csv(
            symbol,
            alt_usdt_dir,
            start_date=start_date,
            overlap_days=overlap_days,
            now_utc=now_utc,
            session=http,
        )
        if path:
            results["ALT_USDT"][symbol] = path
            done_usdt.add(symbol)
            cp["completed_usdt"] = sorted(done_usdt)
            _atomic_write_json(cp, checkpoint_path)

    print("\n" + "=" * 60)
    print(f"📡 Fetching CLOSED ALT/BTC pairs up to {target_closed_date} (overlap={overlap_days}d)...")
    print("=" * 60)
    for symbol in btc_symbols:
        csv_path = os.path.join(alt_btc_dir, f"{symbol}.csv")
        if symbol in done_btc and os.path.exists(csv_path):
            results["ALT_BTC"][symbol] = csv_path
            continue
        path = _update_csv(
            symbol,
            alt_btc_dir,
            start_date=start_date,
            overlap_days=overlap_days,
            now_utc=now_utc,
            session=http,
        )
        if path:
            results["ALT_BTC"][symbol] = path
            done_btc.add(symbol)
            cp["completed_btc"] = sorted(done_btc)
            _atomic_write_json(cp, checkpoint_path)

    cp["completed"] = True
    cp["finished_at_utc"] = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    _atomic_write_json(cp, checkpoint_path)

    print(
        f"\n✅ Total closed datasets ready (up to {target_closed_date}): "
        f"{len(results['ALT_USDT'])} USDT pairs, {len(results['ALT_BTC'])} BTC pairs"
    )
    return results


if __name__ == "__main__":
    fetch_all_crypto_data()

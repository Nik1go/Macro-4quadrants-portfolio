"""
Binance Vision Zero-Survivorship Historical Spot Universe Backfiller (1D).

Why this module exists:
- Before `daily_universe.json` live archiving started (2026-03-23), reconstructing the Top-N
  altcoin universe from only currently surviving coins introduces survivorship bias (delisted
  tokens like LUNAUSDT, FTTUSDT, WAVESUSDT, OMGUSDT, SRMUSDT, XMRUSDT, MATICUSDT are missing).
- Binance Vision (`data.binance.vision`) publicly archives monthly `1d` klines for ALL Spot USDT
  pairs ever listed, INCLUDING delisted coins, with zero API rate limits.

What this script does:
1. Discovers every historical `*USDT` Spot symbol from Binance Vision S3 listing (`ListObjectsV2`)
   combined with Binance Spot `/api/v3/exchangeInfo` (including `status="BREAK"` delisted pairs).
2. Excludes stablecoins, fiat pairs, and leveraged tokens (`UP/DOWN/BULL/BEAR`).
3. Downloads monthly `1d` kline ZIPs from `start_date` (default `2021-01-01`) in parallel with
   checkpointed resumption, handling both ms and post-2025 microsecond timestamps.
4. Merges strictly CLOSED daily candles into `data/crypto/ALT_USDT/<SYMBOL>.csv` WITHOUT ever
   overwriting fresher/repaired recent bars (fills missing symbols and missing historical dates).
5. Reconstructs `data/crypto/daily_universe_vision.json` (point-in-time Top-N by 30-day rolling
   USDT `quote_volume` across ALL active + delisted tokens known on each day) while keeping live
   `data/crypto/daily_universe.json` completely untouched and authoritative for archived dates.

Usage on VPS:
    nohup ./airflow_venv/bin/python -u streamlit_app/momentum_BTC/backfill_vision_universe.py --start-date 2021-01-01 > backfill_vision_univ.log 2>&1 &
    tail -f backfill_vision_univ.log
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import data_fetcher as dfetch

VISION_S3_LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
VISION_SPOT_1D_BASE = "https://data.binance.vision/data/spot/monthly/klines"
LEVERAGED_SUFFIXES = ("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT")

# Extra well-known stablecoins / fiat / synthetic quote pairs to exclude from altcoin Top-N
EXTRA_EXCLUDED_USDT = {
    "USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT", "USDPUSDT", "DAIUSDT",
    "USDDUSDT", "USTUSDT", "USTCUSDT", "EURUSDT", "GBPUSDT", "AUDUSDT",
    "BRLUSDT", "TRYUSDT", "RUBUSDT", "UAHUSDT", "BIDRUSDT", "IDRTUSDT",
    "NGNUSDT", "PLNUSDT", "RONUSDT", "ZARUSDT", "ARSUSDT", "AEURUSDT",
    "EURIUSDT", "USDEUSDT", "BFUSDUSDT", "USD1USDT", "XUSDUSDT", "PAXUSDT",
    "SUSDUSDT", "GUSDUSDT", "VAIUSDT", "PAXGUSDT", "WBTCUSDT", "BETHUSDT",
    "WBETHUSDT", "STETHUSDT", "BTCUSDT",
}


def is_eligible_alt_usdt(symbol: str) -> bool:
    """Return True if `symbol` is a genuine non-stablecoin, non-leveraged USDT altcoin pair."""
    if not symbol or not symbol.endswith("USDT"):
        return False
    if symbol in EXTRA_EXCLUDED_USDT or dfetch._is_excluded(symbol):
        return False
    if any(symbol.endswith(sfx) for sfx in LEVERAGED_SUFFIXES):
        return False
    base = symbol[:-4]
    if not re.match(r"^[A-Z0-9]+$", base):
        return False
    return True


def _normalize_epoch_ms(arr: np.ndarray) -> np.ndarray:
    """Convert Binance Vision post-2025 microsecond timestamps back to milliseconds."""
    vals = arr.astype(np.int64)
    return np.where(vals > 10**14, vals // 1000, vals)


def discover_all_historical_usdt_symbols(timeout: int = 20) -> List[str]:
    """
    Discover ALL historical `*USDT` Spot symbols ever listed on Binance (active + delisted)
    via the public Binance Vision S3 prefix listing + Spot `/api/v3/exchangeInfo`.
    """
    discovered: Set[str] = {"BTCUSDT"}

    # 1) Public S3 ListObjectsV2 on `data/spot/monthly/klines/`
    continuation = None
    pages = 0
    while pages < 40:
        pages += 1
        params = {
            "list-type": "2",
            "prefix": "data/spot/monthly/klines/",
            "delimiter": "/",
            "max-keys": "1000",
        }
        if continuation:
            params["continuation-token"] = continuation
        try:
            resp = requests.get(VISION_S3_LIST_URL, params=params, timeout=timeout)
            if resp.status_code != 200:
                break
            root = ET.fromstring(resp.text)
            ns = ""
            if root.tag.startswith("{"):
                ns = root.tag.split("}")[0] + "}"
            for cp in root.findall(f"{ns}CommonPrefixes"):
                pref_el = cp.find(f"{ns}Prefix")
                if pref_el is None or not pref_el.text:
                    continue
                parts = pref_el.text.strip("/").split("/")
                sym = parts[-1]
                if sym == "BTCUSDT" or is_eligible_alt_usdt(sym):
                    discovered.add(sym)

            is_trunc = root.find(f"{ns}IsTruncated")
            next_tok = root.find(f"{ns}NextContinuationToken")
            if is_trunc is not None and is_trunc.text == "true" and next_tok is not None and next_tok.text:
                continuation = next_tok.text
            else:
                break
        except Exception:
            break

    # 2) Complement with Spot /api/v3/exchangeInfo (includes BREAK / delisted symbols)
    try:
        resp = requests.get(f"{dfetch.API_BASE}/exchangeInfo", timeout=timeout)
        if resp.status_code == 200:
            for s in resp.json().get("symbols", []):
                sym = s.get("symbol", "")
                if sym == "BTCUSDT" or is_eligible_alt_usdt(sym):
                    discovered.add(sym)
    except Exception:
        pass

    return ["BTCUSDT"] + sorted(s for s in discovered if s != "BTCUSDT")


def _month_range(start_date: str, end_date: pd.Timestamp) -> List[Tuple[int, int]]:
    """List of `(year, month)` tuples strictly up to the last completed month before `end_date`."""
    start_ts = pd.Timestamp(start_date)
    # Binance Vision publishes monthly ZIPs for completed months
    cur = pd.Timestamp(year=start_ts.year, month=start_ts.month, day=1)
    last_completed_month = pd.Timestamp(year=end_date.year, month=end_date.month, day=1) - pd.DateOffset(months=1)
    months = []
    while cur <= last_completed_month:
        months.append((cur.year, cur.month))
        cur = cur + pd.DateOffset(months=1)
    return months


def parse_vision_1d_csv_bytes(raw_bytes: bytes, max_closed_date: pd.Timestamp) -> pd.DataFrame:
    """Parse a Binance Vision daily kline CSV (no header, ms or us timestamps) into standard OHLCV."""
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume"]
    df = pd.read_csv(io.BytesIO(raw_bytes), header=None, usecols=list(range(8)), names=cols)
    if df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "quote_volume"])

    # Drop header row if Binance ever includes one
    ot = pd.to_numeric(df["open_time"], errors="coerce")
    df = df[ot.notna()].copy()
    if df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "quote_volume"])

    open_ms = _normalize_epoch_ms(ot[ot.notna()].values)
    dates = pd.to_datetime(open_ms, unit="ms", utc=True).tz_localize(None).normalize()

    out = pd.DataFrame({
        "date": dates,
        "open": pd.to_numeric(df["open"], errors="coerce").values,
        "high": pd.to_numeric(df["high"], errors="coerce").values,
        "low": pd.to_numeric(df["low"], errors="coerce").values,
        "close": pd.to_numeric(df["close"], errors="coerce").values,
        "volume": pd.to_numeric(df["volume"], errors="coerce").values,
        "quote_volume": pd.to_numeric(df["quote_volume"], errors="coerce").values,
    })
    out = out.dropna(subset=["date", "open", "high", "low", "close"])
    out = out[(out["close"] > 0) & (out["date"] <= max_closed_date)]
    return out


def fetch_symbol_vision_1d(
    symbol: str,
    months: List[Tuple[int, int]],
    max_closed_date: pd.Timestamp,
    timeout: int = 15,
) -> pd.DataFrame:
    """Download all available monthly 1D ZIP archives for `symbol` from Binance Vision."""
    sess = requests.Session()
    frames: List[pd.DataFrame] = []
    # Quick probe from most recent month backwards? Better: iterate chronologically; 404s are fast (<40ms)
    for yr, mo in months:
        url = f"{VISION_SPOT_1D_BASE}/{symbol}/1d/{symbol}-1d-{yr:04d}-{mo:02d}.zip"
        try:
            resp = sess.get(url, timeout=timeout)
            if resp.status_code != 200:
                continue
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                for name in zf.namelist():
                    if name.endswith(".csv"):
                        parsed = parse_vision_1d_csv_bytes(zf.read(name), max_closed_date=max_closed_date)
                        if not parsed.empty:
                            frames.append(parsed)
                        break
        except Exception:
            continue

    if not frames:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "quote_volume"])

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    return combined


def _merge_vision_into_daily_csv(vision_df: pd.DataFrame, csv_path: str) -> int:
    """
    Merge historical Vision 1D rows into `csv_path` WITHOUT overwriting existing verified/repaired
    rows (existing rows win on date collisions, Vision fills missing older dates or new delisted pairs).
    """
    cols = ["date", "open", "high", "low", "close", "volume", "quote_volume"]
    existing = pd.DataFrame(columns=cols)
    if os.path.exists(csv_path):
        try:
            existing = pd.read_csv(csv_path, parse_dates=["date"])
            if "quote_volume" not in existing.columns:
                existing["quote_volume"] = (
                    ((existing["high"] + existing["low"] + existing["close"]) / 3.0) * existing["volume"]
                )
            existing = existing[[c for c in cols if c in existing.columns]]
        except Exception:
            existing = pd.DataFrame(columns=cols)

    if vision_df.empty:
        return len(existing)

    if existing.empty:
        merged = vision_df[cols].copy()
    else:
        # Put vision_df first and existing second with keep="last" -> existing repaired rows preserved
        merged = pd.concat([vision_df[cols], existing[cols]], ignore_index=True)

    merged["date"] = pd.to_datetime(merged["date"]).dt.normalize()
    merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    merged["date"] = merged["date"].dt.strftime("%Y-%m-%d")

    tmp_path = f"{csv_path}.tmp.{os.getpid()}"
    merged.to_csv(tmp_path, index=False)
    os.replace(tmp_path, csv_path)
    return len(merged)


def build_vision_historical_universe(
    data_root: Optional[str] = None,
    top_n: int = 20,
    vol_window: int = 30,
    min_active_days_in_window: int = 10,
) -> Dict[str, dict]:
    """
    Build `data/crypto/daily_universe_vision.json` from ALL daily USDT CSVs on disk (active + delisted).
    Uses exact `quote_volume` (USDT) rolling mean over `[d-29 .. d]` on genuinely traded days only.
    Never modifies live-archived `daily_universe.json`.
    """
    alt_usdt_dir, _ = dfetch._get_data_dirs(data_root=data_root)
    crypto_dir = os.path.dirname(alt_usdt_dir)

    qvols: Dict[str, pd.Series] = {}
    fresh: Dict[str, pd.Series] = {}
    for fn in sorted(os.listdir(alt_usdt_dir)):
        if not fn.endswith(".csv"):
            continue
        sym = fn[:-4]
        if sym != "BTCUSDT" and not is_eligible_alt_usdt(sym):
            continue
        try:
            df = pd.read_csv(os.path.join(alt_usdt_dir, fn), parse_dates=["date"])
            if df.empty:
                continue
            df = df.drop_duplicates(subset=["date"], keep="last").set_index("date").sort_index()
            c = pd.to_numeric(df["close"], errors="coerce")
            v = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
            if "quote_volume" in df.columns:
                qv = pd.to_numeric(df["quote_volume"], errors="coerce")
                fallback = ((pd.to_numeric(df["high"], errors="coerce") + pd.to_numeric(df["low"], errors="coerce") + c) / 3.0) * v
                qv = qv.fillna(fallback).fillna(0.0)
            else:
                qv = (((pd.to_numeric(df["high"], errors="coerce") + pd.to_numeric(df["low"], errors="coerce") + c) / 3.0) * v).fillna(0.0)
            valid = c.notna() & (c > 0) & (v > 0)
            qvols[sym] = qv.where(valid, 0.0)
            fresh[sym] = valid
        except Exception:
            continue

    if "BTCUSDT" not in qvols:
        raise RuntimeError("BTCUSDT.csv not found in ALT_USDT directory.")

    btc_idx = qvols["BTCUSDT"].index.sort_values()
    alt_syms = [s for s in sorted(qvols.keys()) if s != "BTCUSDT"]
    qvol_df = pd.DataFrame({s: qvols[s] for s in alt_syms}).reindex(btc_idx).fillna(0.0)
    fresh_df = pd.DataFrame({s: fresh[s] for s in alt_syms}).reindex(btc_idx).astype("boolean").fillna(False).astype(bool)

    roll_qv = qvol_df.rolling(vol_window, min_periods=1).mean()
    roll_cnt = fresh_df.astype(int).rolling(vol_window, min_periods=1).sum()

    vision_univ: Dict[str, dict] = {}
    for dt in btc_idx:
        row_fresh = fresh_df.loc[dt]
        row_cnt = roll_cnt.loc[dt]
        row_qv = roll_qv.loc[dt]
        ok_mask = row_fresh & (row_cnt >= min_active_days_in_window) & (row_qv > 0)
        ranked = row_qv[ok_mask].sort_values(ascending=False)
        top_syms = list(ranked.head(top_n).index)
        if top_syms:
            vision_univ[dt.strftime("%Y-%m-%d")] = {
                "usdt_symbols": top_syms,
                "source": "vision_zero_survivorship",
                "n_active_universe": int(ok_mask.sum()),
            }

    out_path = os.path.join(crypto_dir, "daily_universe_vision.json")
    tmp_path = f"{out_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(vision_univ, f, indent=2)
    os.replace(tmp_path, out_path)

    print(
        f"Built zero-survivorship universe: {len(vision_univ)} dates "
        f"across {len(alt_syms)} total USDT symbols (active + delisted) -> {out_path}"
    )
    return vision_univ


def run_vision_universe_backfill(
    start_date: str = "2021-01-01",
    top_n: int = 20,
    max_workers: int = 8,
    max_symbols: Optional[int] = None,
    data_root: Optional[str] = None,
    rebuild_only: bool = False,
) -> Dict[str, object]:
    """Download all historical Binance Spot 1D USDT pairs (including delisted) and build the universe."""
    alt_usdt_dir, _ = dfetch._get_data_dirs(data_root=data_root)
    crypto_dir = os.path.dirname(alt_usdt_dir)
    ckpt_path = os.path.join(crypto_dir, "vision_universe_checkpoint.json")

    now_utc = pd.Timestamp.now(tz="UTC")
    max_closed_date = (now_utc.normalize() - pd.Timedelta(days=1)).tz_localize(None)
    months = _month_range(start_date, now_utc.tz_localize(None))

    if not rebuild_only:
        all_syms = discover_all_historical_usdt_symbols()
        if max_symbols is not None and max_symbols > 0:
            all_syms = all_syms[: int(max_symbols)]

        done_syms: Set[str] = set()
        if os.path.exists(ckpt_path):
            try:
                with open(ckpt_path, "r", encoding="utf-8") as f:
                    done_syms = set(json.load(f).get("completed_symbols", []))
            except Exception:
                done_syms = set()

        todo = [s for s in all_syms if s not in done_syms]
        print(
            f"Binance Vision 1D Spot Universe Backfill | start={start_date} | "
            f"total_discovered={len(all_syms)} | remaining={len(todo)} | months={len(months)}"
        )

        saved_count = 0
        delisted_added = 0

        def _worker(sym: str) -> Tuple[str, int, bool]:
            csv_p = os.path.join(alt_usdt_dir, f"{sym}.csv")
            existed = os.path.exists(csv_p)
            df_v = fetch_symbol_vision_1d(sym, months=months, max_closed_date=max_closed_date)
            if df_v.empty:
                return sym, 0, False
            n_rows = _merge_vision_into_daily_csv(df_v, csv_p)
            return sym, n_rows, (not existed)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_worker, s): s for s in todo}
            for idx, fut in enumerate(as_completed(futs), 1):
                sym = futs[fut]
                try:
                    _, n_rows, is_new = fut.result()
                    if n_rows > 0:
                        saved_count += 1
                        if is_new:
                            delisted_added += 1
                    done_syms.add(sym)
                    if idx % 25 == 0 or idx == len(todo):
                        with open(ckpt_path, "w", encoding="utf-8") as f:
                            json.dump({"completed_symbols": sorted(done_syms)}, f)
                        print(
                            f"  [{idx:>4d}/{len(todo)}] progress | updated={saved_count} | "
                            f"newly_added_historical={delisted_added}"
                        )
                except Exception as exc:
                    print(f"  WARN {sym}: {exc}")

        if os.path.exists(ckpt_path) and len(done_syms) >= len(all_syms):
            try:
                os.remove(ckpt_path)
            except OSError:
                pass
    else:
        saved_count = 0
        delisted_added = 0

    vision_univ = build_vision_historical_universe(data_root=data_root, top_n=top_n)
    return {
        "updated_symbols": saved_count,
        "newly_added_historical": delisted_added,
        "vision_universe_days": len(vision_univ),
    }


def main():
    parser = argparse.ArgumentParser(description="Binance Vision Zero-Survivorship 1D Universe Backfiller")
    parser.add_argument("--start-date", default="2021-01-01")
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-symbols", type=int, default=None)
    parser.add_argument("--rebuild-only", action="store_true", help="Skip download and rebuild daily_universe_vision.json from local CSVs")
    args = parser.parse_args()

    run_vision_universe_backfill(
        start_date=args.start_date,
        top_n=args.top_n,
        max_workers=args.workers,
        max_symbols=args.max_symbols,
        rebuild_only=args.rebuild_only,
    )


if __name__ == "__main__":
    main()

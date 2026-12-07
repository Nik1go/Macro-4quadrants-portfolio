"""
Historical Crypto Data Audit & Repair Tool (Requirement 1).

Controls and repairs historical daily CSVs in `data/crypto/ALT_USDT` and `data/crypto/ALT_BTC`
that may contain partial/truncated candles recorded when the DAG ran at 00:05 UTC (or intraday)
without re-reading the closed candle afterwards.

Features:
- `--mode audit`  : Offline scan (no network) identifying suspected partial candles,
                    duplicate dates, OHLC inconsistencies, and calendar gaps.
- `--mode repair` : Queries Binance closed klines (`close_time < now_ms`), repairs all
                    corrupted/partial historical candles, backfills internal gaps, adds
                    `quote_volume`, deduplicates, and NEVER deletes history when Binance
                    no longer returns a delisted pair.
- Produces an explicit audit trail in:
    - `data/crypto/audit_repair_report.json` (summary + per-date & per-symbol breakdown)
    - `data/crypto/audit_repair_details.csv` (row-level log of `corrected`, `backfilled`,
      and `unverifiable` dates with before/after values).
- Resumable via checkpoint if interrupted mid-repair on the VPS.

Usage on VPS:
    airflow_venv/bin/python streamlit_app/momentum_BTC/repair_crypto_data.py --mode repair --backup
"""

import argparse
import glob
import json
import os
import shutil
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import data_fetcher as dfetch


def detect_df_anomalies(
    df: pd.DataFrame,
    max_closed_date: str = None,
    gap_thresh_pct: float = 0.35,
    low_vol_ratio_thresh: float = 0.25,
    extreme_low_vol_ratio: float = 0.05,
) -> pd.DataFrame:
    """
    Inspect a single symbol's OHLCV DataFrame for partial-candle signatures and data anomalies.
    On 24/7 crypto markets, Close(t) and Open(t+1) are separated by 1 millisecond at 00:00 UTC,
    so a substantial gap coupled with abnormally low daily volume is the exact fingerprint of an
    unclosed candle frozen early in day `t` (e.g. at 00:05 UTC).
    """
    if df is None or df.empty or "date" not in df.columns:
        return pd.DataFrame()

    work = df.copy()
    work["date_str"] = pd.to_datetime(work["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    for c in ["open", "high", "low", "close", "volume"]:
        work[c] = pd.to_numeric(work[c], errors="coerce")

    dup_dates = set(work.loc[work["date_str"].duplicated(keep=False), "date_str"].dropna())
    work = work.dropna(subset=["date_str"]).sort_values("date_str").reset_index(drop=True)

    work["next_open"] = work["open"].shift(-1)
    work["next_date"] = work["date_str"].shift(-1)
    day_diff = (
        pd.to_datetime(work["next_date"]) - pd.to_datetime(work["date_str"])
    ).dt.days

    # Gap to next consecutive day's open (%)
    work["gap_to_next_open_pct"] = np.where(
        (day_diff == 1) & (work["close"] > 0) & work["next_open"].notna(),
        (work["next_open"] / work["close"] - 1.0) * 100.0,
        0.0,
    )

    vol_med = work["volume"].rolling(20, min_periods=5).median().shift(1)
    work["vol_ratio_20d"] = np.where(
        (vol_med > 0) & work["volume"].notna(),
        work["volume"] / vol_med,
        np.nan,
    )

    m_dup = work["date_str"].isin(dup_dates) if dup_dates else pd.Series(False, index=work.index)
    m_unclosed = (work["date_str"] > max_closed_date) if max_closed_date else pd.Series(False, index=work.index)
    m_nonpos = (
        work["open"].isna() | (work["open"] <= 0)
        | work["high"].isna() | (work["high"] <= 0)
        | work["low"].isna() | (work["low"] <= 0)
        | work["close"].isna() | (work["close"] <= 0)
    )
    max_oc = np.maximum(work["open"], work["close"])
    min_oc = np.minimum(work["open"], work["close"])
    m_bounds = (~m_nonpos) & ((work["high"] + 1e-12 < max_oc) | (work["low"] - 1e-12 > min_oc))

    gap_abs_s = work["gap_to_next_open_pct"].fillna(0.0).abs()
    vrat_s = work["vol_ratio_20d"]
    m_partial = (gap_abs_s >= gap_thresh_pct) & vrat_s.notna() & (vrat_s < low_vol_ratio_thresh)
    m_large_gap = (~m_partial) & (gap_abs_s >= 1.50)
    m_ext_vol = (~m_partial) & (~m_large_gap) & vrat_s.notna() & (vrat_s < extreme_low_vol_ratio)

    any_anom = m_dup | m_unclosed | m_nonpos | m_bounds | m_partial | m_large_gap | m_ext_vol
    if not any_anom.any():
        return pd.DataFrame()

    anomalies = []
    for idx in work.index[any_anom]:
        row = work.loc[idx]
        d = row["date_str"]
        reasons = []
        if bool(m_dup.iat[idx]):
            reasons.append("duplicate_date")
        if bool(m_unclosed.iat[idx]):
            reasons.append("unclosed_current_or_future_candle")
        if bool(m_nonpos.iat[idx]):
            reasons.append("invalid_ohlc_nonpositive")
        elif bool(m_bounds.iat[idx]):
            reasons.append("ohlc_bounds_violation")

        gap_abs = float(gap_abs_s.iat[idx])
        vrat = vrat_s.iat[idx]
        if bool(m_partial.iat[idx]):
            reasons.append(f"partial_candle_gap_{gap_abs:.2f}pct_lowvol_{vrat:.3f}x")
        elif bool(m_large_gap.iat[idx]):
            reasons.append(f"large_close_to_open_gap_{gap_abs:.2f}pct")
        elif bool(m_ext_vol.iat[idx]):
            reasons.append(f"extreme_low_volume_{vrat:.4f}x")

        if reasons:
            anomalies.append({
                "date": d,
                "open": row["open"],
                "high": row["high"],
                "low": row["low"],
                "close": row["close"],
                "volume": row["volume"],
                "next_open": row["next_open"],
                "gap_to_next_open_pct": round(float(row["gap_to_next_open_pct"] or 0.0), 4),
                "vol_ratio_20d": round(float(vrat), 4) if pd.notna(vrat) else None,
                "reasons": ";".join(reasons),
            })

    return pd.DataFrame(anomalies)


def audit_crypto_directory(data_root=None, since="2020-01-01", now_utc=None) -> dict:
    """
    Offline audit of all CSV files in ALT_USDT and ALT_BTC.
    Returns summary dict and detailed anomaly records.
    """
    alt_usdt_dir, alt_btc_dir = dfetch._get_data_dirs(data_root=data_root)
    max_closed_date = dfetch._last_closed_utc_date(now_utc)

    detail_rows = []
    suspect_dates_counter = {}
    total_files = 0

    for folder_label, folder_path in [("ALT_USDT", alt_usdt_dir), ("ALT_BTC", alt_btc_dir)]:
        for csv_path in sorted(glob.glob(os.path.join(folder_path, "*.csv"))):
            total_files += 1
            symbol = os.path.basename(csv_path)[:-4]
            try:
                df = pd.read_csv(csv_path)
            except Exception as e:
                detail_rows.append({
                    "market": folder_label,
                    "symbol": symbol,
                    "date": "",
                    "status": "corrupt_csv",
                    "reasons": str(e),
                })
                continue

            anom_df = detect_df_anomalies(df, max_closed_date=max_closed_date)
            if not anom_df.empty:
                anom_df = anom_df[anom_df["date"] >= since]
                for _, r in anom_df.iterrows():
                    d = r["date"]
                    if folder_label == "ALT_USDT":
                        suspect_dates_counter[d] = suspect_dates_counter.get(d, 0) + 1
                    detail_rows.append({
                        "market": folder_label,
                        "symbol": symbol,
                        "date": d,
                        "status": "suspect_offline",
                        "old_close": r["close"],
                        "new_close": np.nan,
                        "close_diff_pct": r["gap_to_next_open_pct"],
                        "old_volume": r["volume"],
                        "new_volume": np.nan,
                        "reasons": r["reasons"],
                    })

    summary = {
        "mode": "audit",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "max_closed_date": max_closed_date,
        "since": since,
        "total_files_scanned": total_files,
        "total_suspect_rows": len(detail_rows),
        "suspect_dates_usdt_symbol_counts": dict(sorted(suspect_dates_counter.items())),
        "corrected_dates": [],
        "unverifiable_dates": [],
        "unverifiable_symbols": [],
    }
    return {"summary": summary, "details": pd.DataFrame(detail_rows)}


def repair_single_symbol_df(
    existing_df: pd.DataFrame,
    remote_df: pd.DataFrame,
    api_status: str,
    symbol: str,
    market: str,
    max_closed_date: str,
    since: str = "2020-01-01",
    price_rel_tol: float = 1e-5,
    vol_rel_tol: float = 1e-3,
):
    """
    Compare and merge `existing_df` (local CSV) with `remote_df` (authoritative closed Binance klines).

    Guarantees:
    - Never discards historical rows that Binance no longer returns (delisted or truncated API history);
      those rows are preserved and explicitly logged as `unverifiable`.
    - Any row where Binance closed OHLCV differs from the local row is overwritten and logged as `corrected`.
    - Any unclosed row (`date > max_closed_date`) is removed and logged as `removed_unclosed`.
    - Any missing internal date returned by Binance is added and logged as `backfilled`.
    """
    detail_logs = []

    if existing_df is None or existing_df.empty:
        if remote_df is None or remote_df.empty:
            return pd.DataFrame(), detail_logs, {"corrected": 0, "verified_ok": 0, "unverifiable": 0, "backfilled": 0}
        clean_remote = remote_df[remote_df["date"] <= max_closed_date].copy()
        return clean_remote, detail_logs, {
            "corrected": 0, "verified_ok": 0, "unverifiable": 0, "backfilled": len(clean_remote)
        }

    # Pre-compute offline anomaly map on existing_df to flag suspect unverifiable rows
    anom_df = detect_df_anomalies(existing_df, max_closed_date=max_closed_date)
    anom_map = {}
    if not anom_df.empty:
        anom_map = dict(zip(anom_df["date"], anom_df["reasons"]))

    local = existing_df.copy()
    local["date"] = pd.to_datetime(local["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    for c in ["open", "high", "low", "close", "volume"]:
        local[c] = pd.to_numeric(local[c], errors="coerce")
    if "quote_volume" in local.columns:
        local["quote_volume"] = pd.to_numeric(local["quote_volume"], errors="coerce")
    else:
        local["quote_volume"] = np.nan

    # Detect and strip unclosed candles (> max_closed_date) and duplicates
    unclosed_rows = local[local["date"] > max_closed_date]
    for _, ur in unclosed_rows.iterrows():
        detail_logs.append({
            "market": market,
            "symbol": symbol,
            "date": ur["date"],
            "status": "corrected_removed_unclosed",
            "old_close": ur["close"],
            "new_close": np.nan,
            "close_diff_pct": np.nan,
            "old_volume": ur["volume"],
            "new_volume": np.nan,
            "reasons": "unclosed_candle_removed",
        })

    dup_count = int(local["date"].duplicated().sum())
    local = local.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    local = local[local["date"] <= max_closed_date]
    local = local.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

    # Case 1: Binance no longer returns this pair at all (delisted / network failure) -> preserve 100%!
    if remote_df is None or remote_df.empty:
        local_since = local[local["date"] >= since]
        for _, lr in local_since.iterrows():
            d = lr["date"]
            sus_reason = anom_map.get(d, "")
            detail_logs.append({
                "market": market,
                "symbol": symbol,
                "date": d,
                "status": "unverifiable_suspect" if sus_reason else "unverifiable",
                "old_close": lr["close"],
                "new_close": lr["close"],
                "close_diff_pct": 0.0,
                "old_volume": lr["volume"],
                "new_volume": lr["volume"],
                "reasons": f"binance_{api_status}" + (f";{sus_reason}" if sus_reason else ""),
            })
        counts = {
            "corrected": len(unclosed_rows) + dup_count,
            "verified_ok": 0,
            "unverifiable": len(local_since),
            "backfilled": 0,
        }
        return local, detail_logs, counts

    # Case 2: Merge local and authoritative closed remote_df date by date
    remote = remote_df[remote_df["date"] <= max_closed_date].copy()
    remote = remote.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

    local_idx = local.set_index("date")
    remote_idx = remote.set_index("date")

    all_dates = sorted(set(local_idx.index).union(set(remote_idx.index)))
    merged_rows = []
    n_corrected = len(unclosed_rows) + dup_count
    n_verified = 0
    n_unverifiable = 0
    n_backfilled = 0

    local_min_date = local_idx.index.min() if not local_idx.empty else since

    for d in all_dates:
        in_local = d in local_idx.index
        in_remote = d in remote_idx.index

        if in_local and in_remote:
            lr = local_idx.loc[d]
            rr = remote_idx.loc[d]

            ohlc_diff = max(
                abs(float(rr[c]) - float(lr[c])) / max(abs(float(rr[c])), 1e-12)
                for c in ["open", "high", "low", "close"]
            )
            vol_denom = max(abs(float(rr["volume"])), 1e-12)
            vol_diff = abs(float(rr["volume"]) - float(lr["volume"])) / vol_denom

            if ohlc_diff > price_rel_tol or vol_diff > vol_rel_tol:
                if d >= since:
                    n_corrected += 1
                    c_diff_pct = ((float(rr["close"]) / float(lr["close"])) - 1.0) * 100.0 if float(lr["close"]) > 0 else np.nan
                    detail_logs.append({
                        "market": market,
                        "symbol": symbol,
                        "date": d,
                        "status": "corrected",
                        "old_close": float(lr["close"]),
                        "new_close": float(rr["close"]),
                        "close_diff_pct": round(c_diff_pct, 4) if pd.notna(c_diff_pct) else np.nan,
                        "old_volume": float(lr["volume"]),
                        "new_volume": float(rr["volume"]),
                        "reasons": anom_map.get(d, f"ohlc_rel_diff={ohlc_diff:.6f};vol_rel_diff={vol_diff:.4f}"),
                    })
            else:
                if d >= since:
                    n_verified += 1

            merged_rows.append({
                "date": d,
                "open": float(rr["open"]),
                "high": float(rr["high"]),
                "low": float(rr["low"]),
                "close": float(rr["close"]),
                "volume": float(rr["volume"]),
                "quote_volume": float(rr["quote_volume"]) if pd.notna(rr.get("quote_volume")) else lr.get("quote_volume", np.nan),
            })

        elif in_local and not in_remote:
            # Preserve local row untouched; flag as unverifiable if within check window
            lr = local_idx.loc[d]
            if d >= since:
                n_unverifiable += 1
                sus_reason = anom_map.get(d, "")
                detail_logs.append({
                    "market": market,
                    "symbol": symbol,
                    "date": d,
                    "status": "unverifiable_suspect" if sus_reason else "unverifiable",
                    "old_close": float(lr["close"]),
                    "new_close": float(lr["close"]),
                    "close_diff_pct": 0.0,
                    "old_volume": float(lr["volume"]),
                    "new_volume": float(lr["volume"]),
                    "reasons": "not_returned_by_binance" + (f";{sus_reason}" if sus_reason else ""),
                })
            merged_rows.append({
                "date": d,
                "open": float(lr["open"]),
                "high": float(lr["high"]),
                "low": float(lr["low"]),
                "close": float(lr["close"]),
                "volume": float(lr["volume"]),
                "quote_volume": lr.get("quote_volume", np.nan),
            })

        elif in_remote and not in_local:
            rr = remote_idx.loc[d]
            if d >= max(since, local_min_date):
                n_backfilled += 1
                detail_logs.append({
                    "market": market,
                    "symbol": symbol,
                    "date": d,
                    "status": "backfilled",
                    "old_close": np.nan,
                    "new_close": float(rr["close"]),
                    "close_diff_pct": np.nan,
                    "old_volume": np.nan,
                    "new_volume": float(rr["volume"]),
                    "reasons": "missing_date_backfilled_from_binance",
                })
            merged_rows.append({
                "date": d,
                "open": float(rr["open"]),
                "high": float(rr["high"]),
                "low": float(rr["low"]),
                "close": float(rr["close"]),
                "volume": float(rr["volume"]),
                "quote_volume": float(rr["quote_volume"]) if pd.notna(rr.get("quote_volume")) else np.nan,
            })

    merged_df = pd.DataFrame(merged_rows).sort_values("date").reset_index(drop=True)
    counts = {
        "corrected": n_corrected,
        "verified_ok": n_verified,
        "unverifiable": n_unverifiable,
        "backfilled": n_backfilled,
    }
    return merged_df, detail_logs, counts


def repair_all_crypto_data(
    data_root=None,
    since="2020-01-01",
    backup=True,
    symbols_filter=None,
    now_utc=None,
    resume=True,
    session=None,
) -> dict:
    """
    Full historical verification and repair across all ALT_USDT and ALT_BTC CSVs,
    plus synchronization of `universe_master.json`.
    """
    alt_usdt_dir, alt_btc_dir = dfetch._get_data_dirs(data_root=data_root)
    crypto_dir = os.path.dirname(alt_usdt_dir)
    max_closed_date = dfetch._last_closed_utc_date(now_utc)
    http = session or requests.Session()

    if backup:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_dir = os.path.join(crypto_dir, f"backup_before_repair_{ts}")
        os.makedirs(backup_dir, exist_ok=True)
        shutil.copytree(alt_usdt_dir, os.path.join(backup_dir, "ALT_USDT"), dirs_exist_ok=True)
        shutil.copytree(alt_btc_dir, os.path.join(backup_dir, "ALT_BTC"), dirs_exist_ok=True)
        print(f"📦 Backup created at: {backup_dir}")

    # Refresh active top symbols + include all local historical CSVs
    usdt_master, btc_master = dfetch.fetch_top_symbols(
        n=dfetch.TOP_N, data_root=data_root, now_utc=now_utc, session=http
    )
    usdt_all = sorted(set(usdt_master).union(dfetch._existing_csv_symbols(alt_usdt_dir)))
    btc_all = sorted(set(btc_master).union(dfetch._existing_csv_symbols(alt_btc_dir)))

    if symbols_filter:
        filt = set(symbols_filter)
        usdt_all = [s for s in usdt_all if s in filt]
        btc_all = [s for s in btc_all if s in filt]

    cp_path = os.path.join(crypto_dir, "repair_checkpoint.json")
    completed_keys = set()
    all_details = []
    if resume and os.path.exists(cp_path):
        try:
            with open(cp_path, "r", encoding="utf-8") as f:
                cp_data = json.load(f)
            if cp_data.get("max_closed_date") == max_closed_date and not cp_data.get("completed", False):
                completed_keys = set(cp_data.get("completed_keys", []))
                all_details = cp_data.get("details_so_far", [])
                print(f"🔄 Resuming historical repair: {len(completed_keys)} files already processed.")
        except Exception:
            pass

    totals = {"corrected": 0, "verified_ok": 0, "unverifiable": 0, "backfilled": 0}
    unverifiable_symbols = []

    for market, folder_path, sym_list in [
        ("ALT_USDT", alt_usdt_dir, usdt_all),
        ("ALT_BTC", alt_btc_dir, btc_all),
    ]:
        print(f"\n🔧 Repairing {market} ({len(sym_list)} symbols, since={since}, up to {max_closed_date})...")
        for sym in sym_list:
            key = f"{market}:{sym}"
            if key in completed_keys:
                continue

            csv_path = os.path.join(folder_path, f"{sym}.csv")
            existing_df = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame()

            fetch_from = since
            if not existing_df.empty and "date" in existing_df.columns:
                earliest = str(existing_df["date"].min())[:10]
                fetch_from = min(since, earliest)

            remote_df, api_status = dfetch.fetch_binance_klines(
                sym,
                start_dt=fetch_from,
                now_utc=now_utc,
                session=http,
                return_status=True,
            )

            merged_df, logs, counts = repair_single_symbol_df(
                existing_df=existing_df,
                remote_df=remote_df,
                api_status=api_status,
                symbol=sym,
                market=market,
                max_closed_date=max_closed_date,
                since=since,
            )

            if not merged_df.empty:
                dfetch._atomic_write_csv(merged_df, csv_path)

            for k in totals:
                totals[k] += counts[k]
            if counts["unverifiable"] > 0 and (remote_df is None or remote_df.empty):
                unverifiable_symbols.append(f"{market}:{sym} ({api_status})")

            all_details.extend(logs)
            completed_keys.add(key)

            if counts["corrected"] > 0 or counts["unverifiable"] > 0:
                print(
                    f"  • {sym:<12s} | corrected={counts['corrected']:3d} | "
                    f"backfilled={counts['backfilled']:3d} | verified={counts['verified_ok']:4d} | "
                    f"unverifiable={counts['unverifiable']:4d}"
                )

            dfetch._atomic_write_json(
                {
                    "max_closed_date": max_closed_date,
                    "completed": False,
                    "completed_keys": sorted(completed_keys),
                    "details_so_far": all_details,
                },
                cp_path,
            )

    details_df = pd.DataFrame(all_details)
    corrected_dates = []
    backfilled_dates = []
    unverifiable_dates = []
    unverifiable_suspect_dates = []

    if not details_df.empty and "status" in details_df.columns:
        corrected_dates = sorted(
            details_df.loc[details_df["status"].str.startswith("corrected"), "date"].dropna().unique().tolist()
        )
        backfilled_dates = sorted(
            details_df.loc[details_df["status"] == "backfilled", "date"].dropna().unique().tolist()
        )
        unverifiable_dates = sorted(
            details_df.loc[details_df["status"].str.startswith("unverifiable"), "date"].dropna().unique().tolist()
        )
        unverifiable_suspect_dates = sorted(
            details_df.loc[details_df["status"] == "unverifiable_suspect", "date"].dropna().unique().tolist()
        )

    summary = {
        "mode": "repair",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "max_closed_date": max_closed_date,
        "since": since,
        "total_files_processed": len(completed_keys),
        "totals": totals,
        "corrected_dates_count": len(corrected_dates),
        "corrected_dates": corrected_dates,
        "backfilled_dates_count": len(backfilled_dates),
        "backfilled_dates": backfilled_dates,
        "unverifiable_dates_count": len(unverifiable_dates),
        "unverifiable_dates": unverifiable_dates,
        "unverifiable_suspect_dates_count": len(unverifiable_suspect_dates),
        "unverifiable_suspect_dates": unverifiable_suspect_dates,
        "unverifiable_symbols": sorted(unverifiable_symbols),
    }

    report_json_path = os.path.join(crypto_dir, "audit_repair_report.json")
    details_csv_path = os.path.join(crypto_dir, "audit_repair_details.csv")
    dfetch._atomic_write_json(summary, report_json_path)
    if not details_df.empty:
        dfetch._atomic_write_csv(details_df, details_csv_path)
    else:
        pd.DataFrame(
            columns=["market", "symbol", "date", "status", "old_close", "new_close", "close_diff_pct", "old_volume", "new_volume", "reasons"]
        ).to_csv(details_csv_path, index=False)

    dfetch._atomic_write_json(
        {"max_closed_date": max_closed_date, "completed": True, "completed_keys": sorted(completed_keys)},
        cp_path,
    )

    print("\n" + "=" * 65)
    print("✅ HISTORICAL AUDIT & REPAIR COMPLETE")
    print("=" * 65)
    print(f"  Corrected symbol-days   : {totals['corrected']} (across {len(corrected_dates)} distinct dates)")
    print(f"  Backfilled symbol-days  : {totals['backfilled']} (across {len(backfilled_dates)} distinct dates)")
    print(f"  Verified OK symbol-days : {totals['verified_ok']}")
    print(f"  Unverifiable symbol-days: {totals['unverifiable']} (across {len(unverifiable_dates)} dates; {len(unverifiable_suspect_dates)} with suspect signature)")
    print(f"  Report JSON             : {report_json_path}")
    print(f"  Details CSV             : {details_csv_path}")
    return {"summary": summary, "details": details_df}


def main():
    parser = argparse.ArgumentParser(description="Audit and repair Crypto Momentum daily CSV files.")
    parser.add_argument(
        "--mode",
        choices=["audit", "repair"],
        default="audit",
        help="'audit' runs offline anomaly detection; 'repair' queries Binance closed candles and repairs CSVs.",
    )
    parser.add_argument("--since", default="2020-01-01", help="Earliest date (YYYY-MM-DD) to verify/report.")
    parser.add_argument("--backup", action="store_true", help="Create timestamped backup before modifying CSVs.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing repair checkpoint and start fresh.")
    parser.add_argument("--data-root", default=None, help="Optional custom data/crypto directory.")
    parser.add_argument("--symbols", nargs="*", default=None, help="Optional subset of symbols to process.")
    args = parser.parse_args()

    alt_usdt_dir, _ = dfetch._get_data_dirs(data_root=args.data_root)
    crypto_dir = os.path.dirname(alt_usdt_dir)

    if args.mode == "audit":
        res = audit_crypto_directory(data_root=args.data_root, since=args.since)
        report_json_path = os.path.join(crypto_dir, "audit_offline_report.json")
        details_csv_path = os.path.join(crypto_dir, "audit_offline_details.csv")
        dfetch._atomic_write_json(res["summary"], report_json_path)
        if not res["details"].empty:
            dfetch._atomic_write_csv(res["details"], details_csv_path)
        print(f"🔍 Offline audit complete: {res['summary']['total_suspect_rows']} suspect rows across {res['summary']['total_files_scanned']} files.")
        print(f"   Suspect dates (USDT symbol counts): {res['summary']['suspect_dates_usdt_symbol_counts']}")
        print(f"   Saved report: {report_json_path}")
    else:
        repair_all_crypto_data(
            data_root=args.data_root,
            since=args.since,
            backup=args.backup,
            symbols_filter=args.symbols,
            resume=not args.no_resume,
        )


if __name__ == "__main__":
    main()

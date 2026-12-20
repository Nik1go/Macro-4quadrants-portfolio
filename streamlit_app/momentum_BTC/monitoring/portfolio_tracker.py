"""
Portfolio Tracker / Monitoring Module for Crypto Momentum Strategy.
Tracks portfolio state, computes live Mark-to-Market NAV (both daily & hourly/per-DAG-run),
reconciles unified order logs (daily entries/exits + 1H stops), and feeds Streamlit monitoring.
"""

import os
import json
import glob
import numpy as np
import pandas as pd
from datetime import datetime, timezone


def _get_crypto_data_dir(crypto_dir=None):
    """Resolve crypto data directory."""
    if crypto_dir is not None:
        return crypto_dir
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
    return os.path.join(project_root, "data", "crypto")


def load_state(crypto_dir=None):
    """Load current portfolio state."""
    data_dir = _get_crypto_data_dir(crypto_dir=crypto_dir)
    state_path = os.path.join(data_dir, "state.json")
    if os.path.exists(state_path):
        with open(state_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"positions": [], "cash": 10000.0, "initial_cash": 10000.0, "realized_pnl": 0.0}


def _compute_daily_atr(csv_path, atr_period=14):
    """Compute latest closed daily ATR(atr_period) from a symbol's daily OHLCV CSV."""
    if not os.path.exists(csv_path):
        return np.nan
    try:
        df = pd.read_csv(csv_path, parse_dates=["date"]).drop_duplicates(subset=["date"], keep="last").sort_values("date")
        if len(df) < atr_period + 1:
            return np.nan
        h = pd.to_numeric(df["high"], errors="coerce")
        l = pd.to_numeric(df["low"], errors="coerce")
        c = pd.to_numeric(df["close"], errors="coerce")
        prev_c = c.shift(1)
        tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr = tr.rolling(atr_period, min_periods=atr_period).mean().iloc[-1]
        return float(atr) if pd.notna(atr) and atr > 0 else np.nan
    except Exception:
        return np.nan


def load_latest_market_prices(symbols, crypto_dir=None, hourly_usdt_dir=None):
    """
    Resolve the freshest strictly CLOSED price for each requested symbol.
    Prefers 1H Parquet (`data/crypto_1h/ALT_USDT/<SYM>.parquet`) when newer/available,
    falling back to daily CSV (`data/crypto/ALT_USDT/<SYM>.csv`).
    Returns dict: {symbol: {"price": float, "timestamp_utc": str, "source": "1h"|"1d"}}.
    """
    data_dir = _get_crypto_data_dir(crypto_dir=crypto_dir)
    if hourly_usdt_dir is None:
        hourly_usdt_dir = os.path.join(os.path.dirname(data_dir), "crypto_1h", "ALT_USDT")
    daily_usdt_dir = os.path.join(data_dir, "ALT_USDT")

    out = {}
    for sym in sorted(set(symbols)):
        best = None
        pq_path = os.path.join(hourly_usdt_dir, f"{sym}.parquet") if hourly_usdt_dir else ""
        if pq_path and os.path.exists(pq_path):
            try:
                df1h = pd.read_parquet(pq_path, columns=["timestamp", "close"])
                if not df1h.empty:
                    df1h["timestamp"] = pd.to_datetime(df1h["timestamp"])
                    df1h = df1h.dropna(subset=["close"]).sort_values("timestamp")
                    if not df1h.empty:
                        row = df1h.iloc[-1]
                        px = float(row["close"])
                        if px > 0:
                            best = {
                                "price": px,
                                "timestamp_utc": pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d %H:%M UTC"),
                                "bar_ts": pd.Timestamp(row["timestamp"]),
                                "source": "1h",
                            }
            except Exception:
                pass

        csv_path = os.path.join(daily_usdt_dir, f"{sym}.csv")
        if best is None and os.path.exists(csv_path):
            try:
                dfd = pd.read_csv(csv_path, parse_dates=["date"]).dropna(subset=["close"]).sort_values("date")
                if not dfd.empty:
                    row = dfd.iloc[-1]
                    px = float(row["close"])
                    if px > 0:
                        dt_s = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
                        best = {
                            "price": px,
                            "timestamp_utc": f"{dt_s} 23:59 UTC",
                            "bar_ts": pd.Timestamp(row["date"]),
                            "source": "1d",
                        }
            except Exception:
                pass

        if best is not None:
            out[sym] = best
    return out


def format_utc_datetime(raw_ts, fallback_date=""):
    """
    Format a timestamp into a clean human-readable UTC string (`YYYY-MM-DD HH:MM UTC`).
    If the raw value is date-only (`YYYY-MM-DD`) without an hour component, preserves the
    date without fabricating an artificial time.
    """
    s = str(raw_ts).strip() if raw_ts is not None else ""
    if not s or s.lower() in ("none", "nan", "nat", "-"):
        fb = str(fallback_date).strip() if fallback_date is not None else ""
        return fb if fb else "-"

    has_time = ("T" in s) or (":" in s)
    if not has_time:
        return s[:10] if len(s) >= 10 else s

    try:
        ts = pd.Timestamp(s)
        if pd.isna(ts):
            return s
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC")
        return ts.strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return s


def _resolve_position_entry_timestamp(pos, data_dir, exec_cache, sig_cache):
    """
    Resolve the exact UTC trigger timestamp of an open position in priority order:
    1. `pos["entry_timestamp_utc"]` / `pos["entry_time_utc"]` stored in `state.json`
    2. Matching entry order timestamp in `execution_logs/{entry_date}.json`
    3. `decision_timestamp_utc` (or entry timestamp) in `signals/{entry_date}.json`
    4. Fallback to `entry_date` (date-only).
    """
    direct_ts = pos.get("entry_timestamp_utc") or pos.get("entry_time_utc")
    entry_date_str = str(pos.get("entry_date", "") or "").strip()
    if direct_ts:
        return format_utc_datetime(direct_ts, fallback_date=entry_date_str)

    if entry_date_str and data_dir:
        sym = str(pos.get("symbol", ""))
        side = str(pos.get("side", "")).lower()
        pocket_sma = pos.get("pocket_sma")

        # 2. Check execution_logs/{entry_date}.json
        if entry_date_str not in exec_cache:
            log_path = os.path.join(data_dir, "execution_logs", f"{entry_date_str}.json")
            orders_list = []
            if os.path.exists(log_path):
                try:
                    with open(log_path, "r", encoding="utf-8") as f:
                        log_data = json.load(f)
                    if isinstance(log_data, dict) and isinstance(log_data.get("orders"), list):
                        orders_list = log_data["orders"]
                except Exception:
                    orders_list = []
            exec_cache[entry_date_str] = orders_list

        orders_list = exec_cache.get(entry_date_str, [])
        exact_ts = None
        fallback_ts = None
        for o in orders_list:
            if o.get("signal_type") != "entry":
                continue
            if o.get("symbol") != sym:
                continue
            cand_ts = o.get("entry_timestamp_utc") or o.get("timestamp")
            if not cand_ts:
                continue
            o_side = str(o.get("position_side", "")).lower()
            o_pk = o.get("pocket_sma")
            if pocket_sma is not None and o_pk == pocket_sma and (not o_side or o_side == side):
                exact_ts = cand_ts
                break
            if fallback_ts is None and (not o_side or o_side == side):
                fallback_ts = cand_ts
        if exact_ts or fallback_ts:
            return format_utc_datetime(exact_ts or fallback_ts, fallback_date=entry_date_str)

        # 3. Check signals/{entry_date}.json
        if entry_date_str not in sig_cache:
            sig_path = os.path.join(data_dir, "signals", f"{entry_date_str}.json")
            sig_data = None
            if os.path.exists(sig_path):
                try:
                    with open(sig_path, "r", encoding="utf-8") as f:
                        sig_data = json.load(f)
                except Exception:
                    sig_data = None
            sig_cache[entry_date_str] = sig_data

        sig_data = sig_cache.get(entry_date_str)
        if isinstance(sig_data, dict):
            for e in sig_data.get("entries", []) or []:
                if e.get("symbol") == sym and (pocket_sma is None or e.get("pocket_sma") == pocket_sma):
                    if e.get("entry_timestamp_utc"):
                        return format_utc_datetime(e["entry_timestamp_utc"], fallback_date=entry_date_str)
            if sig_data.get("decision_timestamp_utc"):
                return format_utc_datetime(sig_data["decision_timestamp_utc"], fallback_date=entry_date_str)

    return format_utc_datetime(entry_date_str, fallback_date="-")


def enrich_positions_mark_to_market(state, crypto_dir=None, hourly_usdt_dir=None, atr_period=14):
    """
    Compute live Mark-to-Market valuation, unrealized PnL, exact 1H ATR stop price,
    and distance-to-stop for every open position in `state`.
    Returns `(enriched_rows, summary_dict)`.
    """
    data_dir = _get_crypto_data_dir(crypto_dir=crypto_dir)
    daily_usdt_dir = os.path.join(data_dir, "ALT_USDT")
    positions = list(state.get("positions", []))

    syms_needed = [p.get("symbol") for p in positions if p.get("symbol")] + ["BTCUSDT"]
    price_map = load_latest_market_prices(syms_needed, crypto_dir=data_dir, hourly_usdt_dir=hourly_usdt_dir)
    atr_cache = {}
    exec_cache = {}
    sig_cache = {}

    now_utc = datetime.now(timezone.utc)
    enriched = []
    total_notional = 0.0
    total_mtm = 0.0
    total_upnl = 0.0
    freshest_ts = None

    for pos in positions:
        sym = pos.get("symbol", "")
        side = str(pos.get("side", "short")).lower()
        entry_px = float(pos.get("entry_price", 0.0) or 0.0)
        qty = float(pos.get("qty", 0.0) or 0.0)
        notional = entry_px * qty
        eff_mult = float(pos.get("atr_mult", 4.0) or 4.0)

        pinfo = price_map.get(sym)
        if pinfo is not None:
            mark_px = float(pinfo["price"])
            mark_ts = pinfo["timestamp_utc"]
            mark_src = pinfo["source"]
            if freshest_ts is None or pinfo["bar_ts"] > freshest_ts:
                freshest_ts = pinfo["bar_ts"]
        elif pos.get("last_price"):
            mark_px = float(pos["last_price"])
            mark_ts = str(pos.get("last_price_utc", "-"))
            mark_src = "state"
        else:
            mark_px = entry_px
            mark_ts = str(pos.get("entry_date", "-"))
            mark_src = "entry"

        if side == "long":
            upnl = (mark_px - entry_px) * qty
            mtm_val = mark_px * qty
            extremum = max(float(pos.get("peak", entry_px) or entry_px), mark_px)
        else:
            upnl = (entry_px - mark_px) * qty
            mtm_val = max(0.0, notional + upnl)
            extremum = min(float(pos.get("trough", entry_px) or entry_px), mark_px)

        upnl_pct = (upnl / notional) * 100.0 if notional > 1e-9 else 0.0

        if sym not in atr_cache:
            atr_v = _compute_daily_atr(os.path.join(daily_usdt_dir, f"{sym}.csv"), atr_period=atr_period)
            if pd.isna(atr_v) and pos.get("atr_14d"):
                atr_v = float(pos["atr_14d"])
            atr_cache[sym] = atr_v
        atr_val = atr_cache[sym]

        stop_px = np.nan
        dist_stop_pct = np.nan
        if pd.notna(atr_val) and atr_val > 0 and mark_px > 0:
            if side == "short":
                stop_px = extremum + eff_mult * atr_val
                dist_stop_pct = ((stop_px - mark_px) / mark_px) * 100.0
            else:
                stop_px = max(0.0, extremum - eff_mult * atr_val)
                dist_stop_pct = ((mark_px - stop_px) / mark_px) * 100.0

        entry_date_str = str(pos.get("entry_date", ""))
        entry_ts_utc = _resolve_position_entry_timestamp(pos, data_dir, exec_cache, sig_cache)
        age_days = np.nan
        try:
            if entry_date_str:
                age_days = max(0, (now_utc.date() - pd.Timestamp(entry_date_str).date()).days)
        except Exception:
            age_days = np.nan

        total_notional += notional
        total_mtm += mtm_val
        total_upnl += upnl

        enriched.append({
            "pocket_sma": pos.get("pocket_sma"),
            "pocket_label": f"SMA {pos.get('pocket_sma')}" if pos.get("pocket_sma") else "Legacy",
            "venue": str(pos.get("venue", "spot" if side == "long" else "perp")).upper(),
            "symbol": sym,
            "side": side.upper(),
            "entry_date": entry_date_str,
            "entry_timestamp_utc": entry_ts_utc,
            "age_days": age_days,
            "entry_price": entry_px,
            "mark_price": mark_px,
            "mark_ts": mark_ts,
            "mark_source": mark_src,
            "qty": qty,
            "notional": notional,
            "mtm_value": mtm_val,
            "unrealized_pnl": upnl,
            "unrealized_pnl_pct": upnl_pct,
            "extremum": extremum,
            "atr_14d": atr_val,
            "atr_mult": eff_mult,
            "stop_price": stop_px,
            "distance_to_stop_pct": dist_stop_pct,
            "last_1h_check_utc": str(pos.get("last_1h_check_utc", "-")),
        })

    cash = float(state.get("cash", 0.0) or 0.0)
    btc_info = price_map.get("BTCUSDT")
    summary = {
        "cash": round(cash, 2),
        "invested_notional": round(total_notional, 2),
        "positions_mtm": round(total_mtm, 2),
        "unrealized_pnl": round(total_upnl, 2),
        "realized_pnl": round(float(state.get("realized_pnl", 0.0) or 0.0), 2),
        "nav": round(cash + total_mtm, 2),
        "n_positions": len(positions),
        "btc_close": round(float(btc_info["price"]), 2) if btc_info else None,
        "freshest_price_utc": freshest_ts.strftime("%Y-%m-%d %H:%M UTC") if freshest_ts is not None else (btc_info["timestamp_utc"] if btc_info else None),
    }
    return enriched, summary


def compute_nav(state, current_prices):
    """
    Compute current Net Asset Value.
    NAV = cash (available) + unrealized value of open positions.
    """
    nav = float(state.get("cash", 0.0) or 0.0)
    for pos in state.get("positions", []):
        symbol = pos["symbol"]
        qty = float(pos.get("qty", 0.0) or 0.0)
        entry_price = float(pos.get("entry_price", 0.0) or 0.0)
        current_price = float(current_prices.get(symbol, entry_price))

        if pos["side"] == "long":
            position_value = current_price * qty
        else:
            unrealized_pnl = (entry_price - current_price) * qty
            position_value = max(0.0, entry_price * qty + unrealized_pnl)

        nav += position_value

    return nav


def _append_intraday_nav_row(data_dir, row_dict):
    """Append a timestamped NAV/position check snapshot to `nav_history_intraday.csv`."""
    intraday_path = os.path.join(data_dir, "nav_history_intraday.csv")
    row_df = pd.DataFrame([row_dict])
    if os.path.exists(intraday_path):
        try:
            prev_df = pd.read_csv(intraday_path)
            out_df = pd.concat([prev_df, row_df], ignore_index=True)
            out_df = out_df.drop_duplicates(subset=["timestamp_utc"], keep="last").sort_values("timestamp_utc")
        except Exception:
            out_df = row_df
    else:
        out_df = row_df
    out_df.to_csv(intraday_path, index=False)
    return intraday_path


def update_intraday_monitoring(
    crypto_dir=None,
    hourly_usdt_dir=None,
    source="dag_1h",
    triggered_stops=None,
    n_exits=0,
    n_entries=0,
    now_utc=None,
):
    """
    Called on EVERY DAG execution (`dag_crypto_momentum_1h` every hour AND `dag_crypto_momentum` daily).
    1. Marks all open positions in `state.json` to latest closed 1H/1D market prices & stop levels.
    2. Appends a timestamped Mark-to-Market snapshot to `data/crypto/nav_history_intraday.csv`.
    3. Keeps daily `data/crypto/nav_history.csv` synchronized for the current UTC date.
    """
    data_dir = _get_crypto_data_dir(crypto_dir=crypto_dir)
    state_path = os.path.join(data_dir, "state.json")
    state = load_state(crypto_dir=data_dir)

    enriched, summary = enrich_positions_mark_to_market(
        state, crypto_dir=data_dir, hourly_usdt_dir=hourly_usdt_dir
    )

    ts_now = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    if ts_now.tzinfo is None:
        ts_now = ts_now.tz_localize("UTC")
    else:
        ts_now = ts_now.tz_convert("UTC")
    ts_str = ts_now.strftime("%Y-%m-%dT%H:%M:%SZ")
    date_str = ts_now.strftime("%Y-%m-%d")

    # Sync live mark-to-market telemetry back into state.json
    for pos, enr in zip(state.get("positions", []), enriched):
        if not pos.get("entry_timestamp_utc") and enr.get("entry_timestamp_utc") and ":" in str(enr["entry_timestamp_utc"]):
            pos["entry_timestamp_utc"] = enr["entry_timestamp_utc"]
        pos["last_price"] = round(enr["mark_price"], 8)
        pos["last_price_utc"] = enr["mark_ts"]
        pos["unrealized_pnl"] = round(enr["unrealized_pnl"], 4)
        pos["unrealized_pnl_pct"] = round(enr["unrealized_pnl_pct"], 2)
        if pd.notna(enr["atr_14d"]):
            pos["atr_14d"] = round(float(enr["atr_14d"]), 8)
        if pd.notna(enr["stop_price"]):
            pos["stop_price"] = round(float(enr["stop_price"]), 8)
        if pd.notna(enr["distance_to_stop_pct"]):
            pos["distance_to_stop_pct"] = round(float(enr["distance_to_stop_pct"]), 2)

    state["last_check_utc"] = ts_str
    state["last_check_source"] = source
    state["last_nav"] = summary["nav"]
    state["unrealized_pnl"] = summary["unrealized_pnl"]
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, default=str)

    n_stops = len(triggered_stops) if triggered_stops else 0
    snap = {
        "timestamp_utc": ts_str,
        "date": date_str,
        "source": source,
        "nav": summary["nav"],
        "cash": summary["cash"],
        "invested_notional": summary["invested_notional"],
        "unrealized_pnl": summary["unrealized_pnl"],
        "realized_pnl": summary["realized_pnl"],
        "n_positions": summary["n_positions"],
        "n_exits": int(n_exits) + n_stops,
        "n_entries": int(n_entries),
        "n_stops_1h": n_stops,
        "btc_close": summary["btc_close"],
    }
    _append_intraday_nav_row(data_dir, snap)

    # Also keep daily nav_history.csv up-to-date
    nav_history_path = os.path.join(data_dir, "nav_history.csv")
    daily_entry = {
        "date": date_str,
        "nav": summary["nav"],
        "cash": summary["cash"],
        "n_positions": summary["n_positions"],
        "n_exits": int(n_exits) + n_stops,
        "n_entries": int(n_entries),
        "btc_close": summary["btc_close"],
    }
    if os.path.exists(nav_history_path):
        try:
            nav_df = pd.read_csv(nav_history_path)
            nav_df = pd.concat([nav_df, pd.DataFrame([daily_entry])], ignore_index=True)
            nav_df = nav_df.drop_duplicates(subset=["date"], keep="last").sort_values("date")
        except Exception:
            nav_df = pd.DataFrame([daily_entry])
    else:
        nav_df = pd.DataFrame([daily_entry])
    nav_df.to_csv(nav_history_path, index=False)

    print(
        f"  [{source}] Live check @ {ts_str}: NAV=${summary['nav']:,.2f} | "
        f"Cash=${summary['cash']:,.2f} | uPnL=${summary['unrealized_pnl']:+,.2f} | "
        f"Positions={summary['n_positions']} | 1H Stops={n_stops}"
    )
    return summary


def update_monitoring(signal_report, execution_log, indicators=None, crypto_dir=None):
    """
    Update monitoring data after daily signal generation and execution.
    Updates both daily `nav_history.csv` and timestamped `nav_history_intraday.csv`.
    """
    data_dir = _get_crypto_data_dir(crypto_dir=crypto_dir)
    state = load_state(crypto_dir=data_dir)

    current_prices = {}
    if indicators and "alt_usdt_closes" in indicators:
        closes = indicators["alt_usdt_closes"]
        if not closes.empty:
            last_row = closes.iloc[-1]
            for col in closes.columns:
                if pd.notna(last_row[col]):
                    current_prices[col] = float(last_row[col])
    if indicators and "btc_close" in indicators and not indicators["btc_close"].empty:
        last_btc = indicators["btc_close"].iloc[-1]
        if pd.notna(last_btc):
            current_prices["BTCUSDT"] = float(last_btc)
    elif signal_report and signal_report.get("btc_close"):
        current_prices["BTCUSDT"] = float(signal_report["btc_close"])

    nav = compute_nav(state, current_prices)

    # Append to daily NAV history
    nav_history_path = os.path.join(data_dir, "nav_history.csv")
    nav_entry = {
        "date": signal_report["date"],
        "nav": round(nav, 2),
        "cash": round(float(state.get("cash", 0.0) or 0.0), 2),
        "n_positions": len(state.get("positions", [])),
        "n_exits": len(signal_report.get("exits", [])),
        "n_entries": len(signal_report.get("entries", [])),
        "btc_close": signal_report.get("btc_close"),
    }

    if os.path.exists(nav_history_path):
        nav_df = pd.read_csv(nav_history_path)
        nav_df = pd.concat([nav_df, pd.DataFrame([nav_entry])], ignore_index=True)
        nav_df = nav_df.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    else:
        nav_df = pd.DataFrame([nav_entry])

    nav_df.to_csv(nav_history_path, index=False)

    # Also log a timestamped intraday snapshot for this daily DAG run
    ts_str = signal_report.get("decision_timestamp_utc") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    invested = sum(float(p.get("entry_price", 0.0)) * float(p.get("qty", 0.0)) for p in state.get("positions", []))
    cash = float(state.get("cash", 0.0) or 0.0)
    upnl = nav - cash - invested
    _append_intraday_nav_row(
        data_dir,
        {
            "timestamp_utc": ts_str,
            "date": signal_report["date"],
            "source": "dag_daily",
            "nav": round(nav, 2),
            "cash": round(cash, 2),
            "invested_notional": round(invested, 2),
            "unrealized_pnl": round(upnl, 2),
            "realized_pnl": round(float(state.get("realized_pnl", 0.0) or 0.0), 2),
            "n_positions": len(state.get("positions", [])),
            "n_exits": len(signal_report.get("exits", [])),
            "n_entries": len(signal_report.get("entries", [])),
            "n_stops_1h": 0,
            "btc_close": signal_report.get("btc_close"),
        },
    )

    print(f"  NAV updated: ${nav:,.2f} ({signal_report['date']})")
    return nav


def get_unified_order_history(crypto_dir=None, state=None, limit_files=180):
    """
    Build a coherent, chronological ledger combining:
    1. Daily execution logs (`execution_logs/*.json`), enriched with `pocket_sma` & `venue`
    2. Intraday 1H stop exits (`signals/intraday_1h_stops.jsonl`, deduplicated against execution_logs)
    3. Reconciliation check against currently open positions in `state.json` (detects any
       open positions whose entry log was overwritten or predates execution_logs).
    Returns `(orders_df, reconciliation_dict)`.
    """
    data_dir = _get_crypto_data_dir(crypto_dir=crypto_dir)
    logs_dir = os.path.join(data_dir, "execution_logs")
    stops_jsonl = os.path.join(data_dir, "signals", "intraday_1h_stops.jsonl")

    rows = []
    seen_stops = set()

    if os.path.isdir(logs_dir):
        log_files = sorted(glob.glob(os.path.join(logs_dir, "*.json")))[-limit_files:]
        for lf in log_files:
            try:
                with open(lf, "r", encoding="utf-8") as f:
                    log = json.load(f)
                log_date = log.get("date", os.path.basename(lf).replace(".json", ""))
                for order in log.get("orders", []):
                    sig_type = order.get("signal_type", "")
                    stop_bar = str(order.get("stop_bar_utc", ""))
                    if sig_type == "stop_1h" or stop_bar:
                        seen_stops.add((order.get("symbol"), order.get("pocket_sma"), stop_bar))
                    qty_val = float(order.get("quantity", order.get("qty", 0.0)) or 0.0)
                    pocket_sma = order.get("pocket_sma")
                    raw_ts = order.get("stop_bar_utc") or order.get("entry_timestamp_utc") or order.get("timestamp") or log_date
                    rows.append({
                        "date": log_date,
                        "timestamp": raw_ts,
                        "timestamp_utc": format_utc_datetime(raw_ts, fallback_date=log_date),
                        "pocket_sma": pocket_sma,
                        "pocket": f"SMA {pocket_sma}" if pocket_sma else "-",
                        "venue": str(order.get("venue", "")).upper() or "-",
                        "symbol": order.get("symbol", ""),
                        "side": order.get("side", ""),
                        "position_side": str(order.get("position_side", "")).upper(),
                        "type": sig_type,
                        "qty": qty_val,
                        "entry_price": order.get("entry_price"),
                        "exit_price": order.get("exit_price"),
                        "trade_pnl": order.get("trade_pnl"),
                        "reason": order.get("reason", "-"),
                        "status": order.get("status", ""),
                    })
            except Exception:
                continue

    if os.path.exists(stops_jsonl):
        with open(stops_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                    stop_bar = str(ev.get("stop_bar_utc", ""))
                    key = (ev.get("symbol"), ev.get("pocket_sma"), stop_bar)
                    if key in seen_stops:
                        continue
                    seen_stops.add(key)
                    pos_side = str(ev.get("side", "short")).lower()
                    pocket_sma = ev.get("pocket_sma")
                    raw_ts = stop_bar or ev.get("timestamp_utc", "")
                    ev_date = stop_bar[:10] if stop_bar else str(ev.get("timestamp_utc", ""))[:10]
                    rows.append({
                        "date": ev_date,
                        "timestamp": raw_ts,
                        "timestamp_utc": format_utc_datetime(raw_ts, fallback_date=ev_date),
                        "pocket_sma": pocket_sma,
                        "pocket": f"SMA {pocket_sma}" if pocket_sma else "-",
                        "venue": str(ev.get("venue", "spot" if pos_side == "long" else "perp")).upper(),
                        "symbol": ev.get("symbol", ""),
                        "side": "SELL" if pos_side == "long" else "BUY",
                        "position_side": pos_side.upper(),
                        "type": "stop_1h",
                        "qty": float(ev.get("qty", 0.0) or 0.0),
                        "entry_price": ev.get("entry_price"),
                        "exit_price": ev.get("exit_price"),
                        "trade_pnl": ev.get("trade_pnl"),
                        "reason": ev.get("reason", "atr_catastrophe_stop_1h"),
                        "status": "STOP_1H",
                    })
                except Exception:
                    continue

    orders_df = pd.DataFrame(rows)
    if not orders_df.empty:
        orders_df = orders_df.sort_values(["date", "timestamp"], ascending=[True, True]).reset_index(drop=True)

    # Reconciliation against state.json open positions
    if state is None:
        state = load_state(crypto_dir=data_dir)
    open_positions = state.get("positions", [])
    unlogged = []
    if open_positions:
        # Match by (entry_date, symbol, rounded qty) so even legacy logs without pocket_sma match accurately
        logged_entry_pool = []
        if not orders_df.empty:
            entries_only = orders_df[orders_df["type"] == "entry"]
            for _, r in entries_only.iterrows():
                logged_entry_pool.append((str(r["date"]), str(r["symbol"]), round(float(r["qty"] or 0.0), 3)))
        pool_copy = list(logged_entry_pool)
        for p in open_positions:
            sig = (str(p.get("entry_date", "")), str(p.get("symbol", "")), round(float(p.get("qty", 0.0) or 0.0), 3))
            if sig in pool_copy:
                pool_copy.remove(sig)
            else:
                unlogged.append({
                    "pocket": f"SMA {p.get('pocket_sma')}" if p.get("pocket_sma") else "Legacy",
                    "symbol": p.get("symbol", ""),
                    "side": str(p.get("side", "")).upper(),
                    "entry_date": p.get("entry_date", ""),
                    "entry_timestamp_utc": format_utc_datetime(p.get("entry_timestamp_utc"), fallback_date=p.get("entry_date", "")),
                    "entry_price": p.get("entry_price"),
                    "qty": p.get("qty"),
                })

    reconciliation = {
        "n_open_positions": len(open_positions),
        "n_logged_orders": len(orders_df),
        "n_logged_entries": int((orders_df["type"] == "entry").sum()) if not orders_df.empty else 0,
        "n_logged_exits": int(orders_df["type"].isin(["exit", "stop_1h"]).sum()) if not orders_df.empty else 0,
        "unlogged_open_positions": unlogged,
    }
    return orders_df, reconciliation


def get_trade_history(limit=50, crypto_dir=None):
    """Load recent trade history from unified execution logs."""
    df, _ = get_unified_order_history(crypto_dir=crypto_dir, limit_files=limit)
    return df


def get_intraday_nav_history(crypto_dir=None):
    """Load hourly/per-DAG-run NAV history if available, else fall back to daily nav_history.csv."""
    data_dir = _get_crypto_data_dir(crypto_dir=crypto_dir)
    intraday_path = os.path.join(data_dir, "nav_history_intraday.csv")
    if os.path.exists(intraday_path):
        try:
            df = pd.read_csv(intraday_path)
            if not df.empty and "timestamp_utc" in df.columns:
                df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
                return df.dropna(subset=["timestamp_utc"]).sort_values("timestamp_utc")
        except Exception:
            pass
    return pd.DataFrame(columns=["timestamp_utc", "source", "nav", "cash", "unrealized_pnl", "n_positions"])


def get_nav_history(crypto_dir=None):
    """Load full daily NAV history as DataFrame."""
    data_dir = _get_crypto_data_dir(crypto_dir=crypto_dir)
    nav_path = os.path.join(data_dir, "nav_history.csv")
    if os.path.exists(nav_path):
        return pd.read_csv(nav_path, parse_dates=["date"])
    return pd.DataFrame(columns=["date", "nav", "cash", "n_positions"])

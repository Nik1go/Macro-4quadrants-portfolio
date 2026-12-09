"""
Signal Generation Module for Crypto Momentum Strategy.
Evaluates Long/Short entry and exit conditions daily on strictly closed candles.
"""

import os
import json
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


def _get_crypto_dir():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
    return os.path.join(project_root, "data", "crypto")


def _get_signals_dir():
    signals_dir = os.path.join(_get_crypto_dir(), "signals")
    os.makedirs(signals_dir, exist_ok=True)
    return signals_dir


def _get_state_path():
    return os.path.join(_get_crypto_dir(), "state.json")


def _load_active_daily_universe(date_str: str):
    """Return archived USDT symbols for `date_str` if present in `daily_universe.json`."""
    univ_path = os.path.join(_get_crypto_dir(), "daily_universe.json")
    if not os.path.exists(univ_path):
        return None
    try:
        with open(univ_path, "r", encoding="utf-8") as f:
            du = json.load(f)
        if date_str in du:
            return set(du[date_str].get("usdt_symbols", []))
    except Exception:
        pass
    return None


def _is_fresh_symbol(indicators, today, usdt_sym: str, btc_sym: str = None) -> bool:
    """Verify the symbol genuinely traded on `today` (not a forward-filled stale/delisted row)."""
    fm_usdt = indicators.get("fresh_usdt_mask")
    if fm_usdt is not None and not fm_usdt.empty:
        if usdt_sym not in fm_usdt.columns or today not in fm_usdt.index or not bool(fm_usdt.at[today, usdt_sym]):
            return False
    if btc_sym is not None:
        fm_btc = indicators.get("fresh_btc_mask")
        if fm_btc is not None and not fm_btc.empty:
            if btc_sym not in fm_btc.columns or today not in fm_btc.index or not bool(fm_btc.at[today, btc_sym]):
                return False
    return True


def load_state():
    """Load current portfolio state from state.json."""
    state_path = _get_state_path()
    default_state = {
        "positions": [],
        "cash": 10000.0,
        "initial_cash": 10000.0,
        "realized_pnl": 0.0,
        "underperf_streaks": {},
    }
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if "realized_pnl" not in loaded:
                loaded["realized_pnl"] = 0.0
            return loaded
        except Exception:
            return default_state
    return default_state


def save_state(state):
    """Save current portfolio state to state.json."""
    state_path = _get_state_path()
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, default=str)


def evaluate_exits(state, indicators, today_idx):
    """
    Evaluate exit conditions for all open positions on closed candle `today`.
    Avoids fictitious exits on stale/forward-filled prices; if a held asset has been
    genuinely delisted (missing fresh bar), exits cleanly at last valid close.
    """
    exits = []
    today = indicators["ret_daily"].index[today_idx]

    for pos in state["positions"]:
        symbol = pos["symbol"]
        side = pos["side"]
        streak_key = f"{symbol}_{side}"

        if symbol not in indicators["alt_usdt_closes"].columns or not _is_fresh_symbol(indicators, today, symbol):
            exits.append({"symbol": symbol, "side": side, "reason": "symbol_delisted_or_stale"})
            continue

        asset_ret = indicators["ret_daily"].at[today, symbol] if symbol in indicators["ret_daily"].columns else np.nan
        basket_ret = indicators["basket_avg_ret"].iloc[today_idx]

        if pd.isna(asset_ret) or pd.isna(basket_ret):
            continue

        if side == "long":
            if asset_ret < basket_ret:
                state["underperf_streaks"][streak_key] = state["underperf_streaks"].get(streak_key, 0) + 1
            else:
                state["underperf_streaks"][streak_key] = 0

            if state["underperf_streaks"].get(streak_key, 0) >= 3:
                exits.append({"symbol": symbol, "side": side, "reason": "momentum_stop_underperf"})
                continue

            if bool(indicators["btc_below_sma_2d"].iloc[today_idx]):
                exits.append({"symbol": symbol, "side": side, "reason": "btc_trend_stop"})
                continue

            current_price = indicators["alt_usdt_closes"].at[today, symbol]
            if pd.notna(current_price):
                pos["peak"] = max(pos.get("peak", current_price), current_price)
                atr_val = (
                    indicators["alt_atr"].at[today, symbol]
                    if (not indicators["alt_atr"].empty and symbol in indicators["alt_atr"].columns and today in indicators["alt_atr"].index)
                    else np.nan
                )
                if pd.notna(atr_val) and atr_val > 0 and current_price < (pos["peak"] - 2.0 * atr_val):
                    exits.append({"symbol": symbol, "side": side, "reason": "atr_trailing_stop"})
                    continue

        elif side == "short":
            if asset_ret > basket_ret:
                state["underperf_streaks"][streak_key] = state["underperf_streaks"].get(streak_key, 0) + 1
            else:
                state["underperf_streaks"][streak_key] = 0

            if state["underperf_streaks"].get(streak_key, 0) >= 3:
                exits.append({"symbol": symbol, "side": side, "reason": "momentum_stop_outperf"})
                continue

            if bool(indicators["btc_above_sma_2d"].iloc[today_idx]):
                exits.append({"symbol": symbol, "side": side, "reason": "btc_trend_stop"})
                continue

            current_price = indicators["alt_usdt_closes"].at[today, symbol]
            if pd.notna(current_price):
                pos["trough"] = min(pos.get("trough", current_price), current_price)
                atr_val = (
                    indicators["alt_atr"].at[today, symbol]
                    if (not indicators["alt_atr"].empty and symbol in indicators["alt_atr"].columns and today in indicators["alt_atr"].index)
                    else np.nan
                )
                if pd.notna(atr_val) and atr_val > 0 and current_price > (pos["trough"] + 2.0 * atr_val):
                    exits.append({"symbol": symbol, "side": side, "reason": "atr_trailing_stop"})
                    continue

    return exits


BASKET_SIZE = 3  # Equal-weight basket of up to 3 eligible altcoins (Short-only, no Skewness)


def evaluate_short_entries(indicators, today_idx, alt_btc_cols, active_usdt_set=None, max_picks=BASKET_SIZE, held_symbols=None):
    """Evaluate Short-only entry conditions on closed candle `today` (no Skewness filter). Returns up to `max_picks` altcoins."""
    today = indicators["btc_ret_5d"].index[today_idx]
    held = set(held_symbols or ())

    btc_ret = indicators["btc_ret_5d"].iloc[today_idx]
    btc_med = indicators["btc_median"].iloc[today_idx]
    btc_std_val = indicators["btc_std"].iloc[today_idx]

    if pd.isna(btc_ret) or pd.isna(btc_med) or pd.isna(btc_std_val):
        return []

    if "btc_vol_confirm" in indicators:
        vol_ok = indicators["btc_vol_confirm"].iloc[today_idx]
        if pd.notna(vol_ok) and not bool(vol_ok):
            logger.info("[BTC] Conditions Short ignorees : Volume BTC insuffisant.")
            return []

    if btc_ret >= (btc_med - 0.5 * btc_std_val):
        return []

    if not bool(indicators["btc_below_sma_2d"].iloc[today_idx]):
        return []

    filtered_alts = []
    for alt_btc_sym in alt_btc_cols:
        if not alt_btc_sym.endswith("BTC"):
            continue
        usdt_sym = alt_btc_sym[:-3] + "USDT"
        if usdt_sym in held:
            continue
        if active_usdt_set is not None and usdt_sym not in active_usdt_set:
            continue
        if not _is_fresh_symbol(indicators, today, usdt_sym, alt_btc_sym):
            continue
        if alt_btc_sym in indicators["alt_btc_below_sma_2d"].columns:
            if bool(indicators["alt_btc_below_sma_2d"].at[today, alt_btc_sym]):
                if usdt_sym in indicators["ret_3d"].columns:
                    filtered_alts.append(usdt_sym)

    if not filtered_alts:
        print("   SHORT: BTC conditions met, but NO active altcoin passes ALT/BTC < SMA (2d)")
        return []

    ret_3d_today = indicators["ret_3d"].loc[today, filtered_alts].dropna()
    if ret_3d_today.empty:
        return []

    ret_sorted = ret_3d_today.sort_values(ascending=True)
    selected = ret_sorted.head(max(1, int(max_picks)))
    print(f"   SHORT BASKET - {len(ret_sorted)} eligible alts, selecting top {len(selected)}:")
    for sym, ret in selected.items():
        print(f"      -> {sym:<12s}  3D ret: {ret:+.2%}")

    return [
        {"symbol": sym, "side": "short", "ret_3d": float(ret)}
        for sym, ret in selected.items()
    ]


def evaluate_short_entry(indicators, today_idx, alt_btc_cols, active_usdt_set=None):
    """Backward-compatible wrapper returning the top-1 Short candidate (or None)."""
    picks = evaluate_short_entries(indicators, today_idx, alt_btc_cols, active_usdt_set=active_usdt_set, max_picks=1)
    return picks[0] if picks else None


def generate_daily_signals(indicators, state=None, basket_size=BASKET_SIZE):
    """
    Evaluate Short-only signals on the latest CLOSED daily candle (`signal_candle_date = J-1`),
    observed when the DAG executes at `J 00:05 UTC`.
    Position sizing: equal-weight across up to `basket_size` (3) eligible altcoins (no Skewness, no Kelly, no auto-hedge).
    """
    if state is None:
        state = load_state()

    today_idx = len(indicators["btc_ret_5d"]) - 1
    today = indicators["btc_ret_5d"].index[today_idx]
    signal_candle_str = str(today.date()) if hasattr(today, "date") else str(today)[:10]
    decision_utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    active_usdt_set = _load_active_daily_universe(signal_candle_str)
    alt_btc_cols = list(indicators["alt_btc_closes"].columns) if "alt_btc_closes" in indicators else []

    report = {
        "date": signal_candle_str,
        "signal_candle_date": signal_candle_str,
        "decision_timestamp_utc": decision_utc_str,
        "sizing_mode": f"equal_weight_basket_{basket_size}_short_only_no_skew_no_kelly",
        "exits": [],
        "entries": [],
        "btc_close": float(indicators["btc_close"].iloc[today_idx]) if pd.notna(indicators["btc_close"].iloc[today_idx]) else None,
        "btc_sma": float(indicators["btc_sma"].iloc[today_idx]) if pd.notna(indicators["btc_sma"].iloc[today_idx]) else None,
        "btc_ret_5d": float(indicators["btc_ret_5d"].iloc[today_idx]) if pd.notna(indicators["btc_ret_5d"].iloc[today_idx]) else None,
    }

    # STEP 1: Exits (per open position)
    exit_signals = evaluate_exits(state, indicators, today_idx)
    for ex in exit_signals:
        matched_pos = next(
            (p for p in state["positions"] if p["symbol"] == ex["symbol"] and p["side"] == ex["side"]),
            None,
        )
        if matched_pos:
            symbol = ex["symbol"]
            qty = matched_pos.get("qty", 0)
            entry_price = matched_pos.get("entry_price", 0)

            exit_price = None
            if symbol in indicators["alt_usdt_closes"].columns:
                valid_series = indicators["alt_usdt_closes"][symbol].loc[:today].dropna()
                if not valid_series.empty:
                    exit_price = float(valid_series.iloc[-1])
            if not exit_price:
                exit_price = entry_price

            if ex["side"] == "long":
                trade_pnl = (exit_price - entry_price) * qty
                exit_value = entry_price * qty + trade_pnl
            else:
                trade_pnl = (entry_price - exit_price) * qty
                exit_value = entry_price * qty + trade_pnl

            state["cash"] += exit_value
            state["realized_pnl"] = state.get("realized_pnl", 0.0) + trade_pnl

            ex["exit_price"] = round(exit_price, 8)
            ex["entry_price"] = round(entry_price, 8)
            ex["qty"] = round(qty, 6)
            ex["trade_pnl"] = round(trade_pnl, 4)
            ex["exit_value"] = round(exit_value, 4)

            print(
                f"   EXIT {ex['side'].upper()} {symbol}: "
                f"entry=${entry_price:.4f} exit=${exit_price:.4f} "
                f"qty={qty:.2f} PnL=${trade_pnl:+.2f} -> cash back: ${exit_value:.2f}"
            )

        report["exits"].append(ex)
        state["positions"] = [
            p for p in state["positions"] if not (p["symbol"] == ex["symbol"] and p["side"] == ex["side"])
        ]
        streak_key = f"{ex['symbol']}_{ex['side']}"
        state["underperf_streaks"].pop(streak_key, None)

    # STEP 2: Short-Only Entries (fill free slots up to basket_size, equal-weight allocation)
    free_slots = max(0, int(basket_size) - len(state["positions"]))
    if free_slots > 0 and state["cash"] > 1.0:
        held_syms = [p["symbol"] for p in state["positions"]]
        picks = evaluate_short_entries(
            indicators,
            today_idx,
            alt_btc_cols,
            active_usdt_set=active_usdt_set,
            max_picks=free_slots,
            held_symbols=held_syms,
        )
        if picks:
            size_per_slot = state["cash"] / float(free_slots)
            for signal in picks:
                entry_price = float(indicators["alt_usdt_closes"].at[today, signal["symbol"]])
                qty = size_per_slot / entry_price if entry_price > 0 else 0

                signal["entry_price"] = entry_price
                signal["price_reference"] = f"closed_candle_{signal_candle_str}_23h59_utc"
                signal["qty"] = qty
                signal["entry_date"] = signal_candle_str
                signal["size_cash"] = size_per_slot
                report["entries"].append(signal)

                state["positions"].append({
                    "symbol": signal["symbol"],
                    "side": "short",
                    "entry_price": entry_price,
                    "qty": qty,
                    "entry_date": signal_candle_str,
                    "trough": entry_price,
                })
                state["cash"] -= size_per_slot

    signals_dir = _get_signals_dir()
    signal_path = os.path.join(signals_dir, f"{signal_candle_str}.json")
    with open(signal_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    save_state(state)
    return report, state


def _compute_latest_daily_atr(csv_path: str, atr_period: int = 14) -> float:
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


def evaluate_1h_intraday_stops(
    state: dict = None,
    crypto_dir: str = None,
    hourly_usdt_dir: str = None,
    atr_period: int = 14,
    atr_mult: float = 2.0,
) -> dict:
    """
    Live 1H Intraday ATR Trailing Stop Monitor (called every hour by `dag_crypto_momentum_1h`).

    Replays strictly CLOSED 1H candles chronologically since the last check for each open
    position in `state.json`. Uses the same conservative Stop-Market order as the backtest:
    checks the stop threshold BEFORE updating `trough`/`peak` on each 1H bar, and fills at
    `max(open, stop_level)` for Shorts (or `min(open, stop_level)` for Longs) to handle gap-ups.
    """
    c_dir = crypto_dir if crypto_dir is not None else _get_crypto_dir()
    state_path = os.path.join(c_dir, "state.json")

    if state is None:
        if os.path.exists(state_path):
            with open(state_path, "r", encoding="utf-8") as f:
                state = json.load(f)
        else:
            state = load_state()

    positions = list(state.get("positions", []))
    if not positions:
        return {"checked": 0, "triggered": []}

    if hourly_usdt_dir is None:
        hourly_usdt_dir = os.path.join(os.path.dirname(c_dir), "crypto_1h", "ALT_USDT")

    if not os.path.isdir(hourly_usdt_dir):
        return {"checked": 0, "triggered": [], "note": "hourly_dir_missing"}

    surviving = []
    triggered = []
    state_changed = False

    for pos in positions:
        symbol = pos["symbol"]
        side = pos.get("side", "short")
        pq_path = os.path.join(hourly_usdt_dir, f"{symbol}.parquet")
        daily_csv = os.path.join(c_dir, "ALT_USDT", f"{symbol}.csv")

        if not os.path.exists(pq_path):
            surviving.append(pos)
            continue

        atr_val = _compute_latest_daily_atr(daily_csv, atr_period=atr_period)
        if pd.isna(atr_val) or atr_val <= 0:
            surviving.append(pos)
            continue

        try:
            df_1h = pd.read_parquet(pq_path)
            df_1h["timestamp"] = pd.to_datetime(df_1h["timestamp"])
            df_1h = df_1h.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")
        except Exception:
            surviving.append(pos)
            continue

        if pos.get("last_1h_check_utc"):
            since_ts = pd.Timestamp(pos["last_1h_check_utc"])
            bars = df_1h[df_1h["timestamp"] > since_ts]
        else:
            # Signal on `entry_date` (J-1) executes on day J 00:05 UTC -> monitor from J 00:00 UTC onwards
            entry_dt = pd.Timestamp(pos.get("entry_date", "2020-01-01")) + pd.Timedelta(days=1)
            bars = df_1h[df_1h["timestamp"] >= entry_dt]

        if bars.empty:
            surviving.append(pos)
            continue

        hit_price = None
        hit_ts = None
        last_bar_ts = bars["timestamp"].iloc[-1]

        if side == "short":
            trough = float(pos.get("trough", pos["entry_price"]))
            for _, row in bars.iterrows():
                o_h, h_h, l_h = float(row["open"]), float(row["high"]), float(row["low"])
                stop_lvl = trough + float(atr_mult) * atr_val
                if h_h >= stop_lvl:
                    hit_price = max(o_h, stop_lvl)
                    hit_ts = row["timestamp"]
                    break
                if l_h < trough:
                    trough = l_h
            pos["trough"] = trough
        else:
            peak = float(pos.get("peak", pos["entry_price"]))
            for _, row in bars.iterrows():
                o_h, h_h, l_h = float(row["open"]), float(row["high"]), float(row["low"])
                stop_lvl = peak - float(atr_mult) * atr_val
                if l_h <= stop_lvl:
                    hit_price = min(o_h, stop_lvl)
                    hit_ts = row["timestamp"]
                    break
                if h_h > peak:
                    peak = h_h
            pos["peak"] = peak

        pos["last_1h_check_utc"] = str(last_bar_ts)
        state_changed = True

        if hit_price is not None:
            qty = float(pos.get("qty", 0.0))
            entry_price = float(pos.get("entry_price", hit_price))
            if side == "long":
                trade_pnl = (hit_price - entry_price) * qty
            else:
                trade_pnl = (entry_price - hit_price) * qty
            exit_value = max(0.0, entry_price * qty + trade_pnl)

            state["cash"] = float(state.get("cash", 0.0)) + exit_value
            state["realized_pnl"] = float(state.get("realized_pnl", 0.0)) + trade_pnl
            state.setdefault("underperf_streaks", {}).pop(f"{symbol}_{side}", None)

            event_rec = {
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "stop_bar_utc": str(hit_ts),
                "symbol": symbol,
                "side": side,
                "reason": "atr_trailing_stop_1h",
                "entry_price": round(entry_price, 8),
                "exit_price": round(hit_price, 8),
                "atr_14d": round(atr_val, 8),
                "qty": round(qty, 6),
                "trade_pnl": round(trade_pnl, 4),
            }
            triggered.append(event_rec)
            print(
                f"   [1H STOP] EXIT {side.upper()} {symbol} at {hit_ts} | "
                f"entry={entry_price:.4f} stop_fill={hit_price:.4f} PnL={trade_pnl:+.2f} USD"
            )
        else:
            surviving.append(pos)

    state["positions"] = surviving
    if state_changed:
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)

    if triggered:
        signals_dir = os.path.join(c_dir, "signals")
        os.makedirs(signals_dir, exist_ok=True)
        log_path = os.path.join(signals_dir, "intraday_1h_stops.jsonl")
        with open(log_path, "a", encoding="utf-8") as f:
            for rec in triggered:
                f.write(json.dumps(rec, default=str) + "\n")

    return {"checked": len(positions), "triggered": triggered}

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


def evaluate_long_entry(indicators, today_idx, alt_btc_cols, active_usdt_set=None):
    """Evaluate long entry conditions on closed candle `today`."""
    today = indicators["btc_ret_5d"].index[today_idx]

    btc_ret = indicators["btc_ret_5d"].iloc[today_idx]
    btc_med = indicators["btc_median"].iloc[today_idx]
    btc_std_val = indicators["btc_std"].iloc[today_idx]
    btc_skew = indicators["btc_skew"].iloc[today_idx]

    if pd.isna(btc_ret) or pd.isna(btc_med) or pd.isna(btc_std_val) or pd.isna(btc_skew):
        return None

    if btc_skew <= 0.15:
        logger.info(f"[BTC] Conditions Long ignorées : Skewness ({btc_skew:.2f}) <= 0.15.")
        return None

    if "btc_vol_confirm" in indicators:
        vol_ok = indicators["btc_vol_confirm"].iloc[today_idx]
        if pd.notna(vol_ok) and not bool(vol_ok):
            logger.info("[BTC] Conditions Long ignorées : Volume BTC insuffisant.")
            return None

    if btc_ret <= (btc_med + 0.5 * btc_std_val):
        return None

    if not bool(indicators["btc_above_sma_2d"].iloc[today_idx]):
        return None

    filtered_alts = []
    for alt_btc_sym in alt_btc_cols:
        if not alt_btc_sym.endswith("BTC"):
            continue
        usdt_sym = alt_btc_sym[:-3] + "USDT"
        if active_usdt_set is not None and usdt_sym not in active_usdt_set:
            continue
        if not _is_fresh_symbol(indicators, today, usdt_sym, alt_btc_sym):
            continue
        if alt_btc_sym in indicators["alt_btc_above_sma_2d"].columns:
            if bool(indicators["alt_btc_above_sma_2d"].at[today, alt_btc_sym]):
                if usdt_sym in indicators["ret_3d"].columns:
                    filtered_alts.append(usdt_sym)

    if not filtered_alts:
        print("   🟢 LONG: BTC conditions met ✅ but NO active altcoin passes ALT/BTC > SMA (2d)")
        return None

    ret_3d_today = indicators["ret_3d"].loc[today, filtered_alts].dropna()
    if ret_3d_today.empty:
        return None

    ret_sorted = ret_3d_today.sort_values(ascending=False)
    print(f"   🟢 LONG BASKET — {len(ret_sorted)} active altcoins pass ALT/BTC > SMA (2d):")
    for sym, ret in ret_sorted.items():
        print(f"      {'→' if sym == ret_sorted.index[0] else ' '} {sym:<12s}  3D ret: {ret:+.2%}")

    best_alt = ret_sorted.index[0]
    return {"symbol": best_alt, "side": "long", "ret_3d": float(ret_sorted.iloc[0])}


def evaluate_short_entry(indicators, today_idx, alt_btc_cols, active_usdt_set=None):
    """Evaluate short entry conditions on closed candle `today`."""
    today = indicators["btc_ret_5d"].index[today_idx]

    btc_ret = indicators["btc_ret_5d"].iloc[today_idx]
    btc_med = indicators["btc_median"].iloc[today_idx]
    btc_std_val = indicators["btc_std"].iloc[today_idx]
    btc_skew = indicators["btc_skew"].iloc[today_idx]

    if pd.isna(btc_ret) or pd.isna(btc_med) or pd.isna(btc_std_val) or pd.isna(btc_skew):
        return None

    if btc_skew >= -0.15:
        logger.info(f"[BTC] Conditions Short ignorées : Skewness ({btc_skew:.2f}) >= -0.15.")
        return None

    if "btc_vol_confirm" in indicators:
        vol_ok = indicators["btc_vol_confirm"].iloc[today_idx]
        if pd.notna(vol_ok) and not bool(vol_ok):
            logger.info("[BTC] Conditions Short ignorées : Volume BTC insuffisant.")
            return None

    if btc_ret >= (btc_med - 0.5 * btc_std_val):
        return None

    if not bool(indicators["btc_below_sma_2d"].iloc[today_idx]):
        return None

    filtered_alts = []
    for alt_btc_sym in alt_btc_cols:
        if not alt_btc_sym.endswith("BTC"):
            continue
        usdt_sym = alt_btc_sym[:-3] + "USDT"
        if active_usdt_set is not None and usdt_sym not in active_usdt_set:
            continue
        if not _is_fresh_symbol(indicators, today, usdt_sym, alt_btc_sym):
            continue
        if alt_btc_sym in indicators["alt_btc_below_sma_2d"].columns:
            if bool(indicators["alt_btc_below_sma_2d"].at[today, alt_btc_sym]):
                if usdt_sym in indicators["ret_3d"].columns:
                    filtered_alts.append(usdt_sym)

    if not filtered_alts:
        print("   🔴 SHORT: BTC conditions met ✅ but NO active altcoin passes ALT/BTC < SMA (2d)")
        return None

    ret_3d_today = indicators["ret_3d"].loc[today, filtered_alts].dropna()
    if ret_3d_today.empty:
        return None

    ret_sorted = ret_3d_today.sort_values(ascending=True)
    print(f"   🔴 SHORT BASKET — {len(ret_sorted)} active altcoins pass ALT/BTC < SMA (2d):")
    for sym, ret in ret_sorted.items():
        print(f"      {'→' if sym == ret_sorted.index[0] else ' '} {sym:<12s}  3D ret: {ret:+.2%}")

    worst_alt = ret_sorted.index[0]
    return {"symbol": worst_alt, "side": "short", "ret_3d": float(ret_sorted.iloc[0])}


def generate_daily_signals(indicators, state=None):
    """
    Evaluate signals on the latest CLOSED daily candle (`signal_candle_date = J-1`),
    observed when the DAG executes at `J 00:05 UTC`.
    Position sizing: 100% of available cash on 1 single position (no Kelly, no automatic BTC hedge).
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
        "sizing_mode": "100pct_single_slot_no_kelly",
        "exits": [],
        "entries": [],
        "btc_close": float(indicators["btc_close"].iloc[today_idx]) if pd.notna(indicators["btc_close"].iloc[today_idx]) else None,
        "btc_sma": float(indicators["btc_sma"].iloc[today_idx]) if pd.notna(indicators["btc_sma"].iloc[today_idx]) else None,
        "btc_ret_5d": float(indicators["btc_ret_5d"].iloc[today_idx]) if pd.notna(indicators["btc_ret_5d"].iloc[today_idx]) else None,
    }

    # STEP 1: Exits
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
                f"   💰 EXIT {ex['side'].upper()} {symbol}: "
                f"entry=${entry_price:.4f} exit=${exit_price:.4f} "
                f"qty={qty:.2f} PnL=${trade_pnl:+.2f} → cash back: ${exit_value:.2f}"
            )

        report["exits"].append(ex)
        state["positions"] = [
            p for p in state["positions"] if not (p["symbol"] == ex["symbol"] and p["side"] == ex["side"])
        ]
        streak_key = f"{ex['symbol']}_{ex['side']}"
        state["underperf_streaks"].pop(streak_key, None)

    # STEP 2: Entries (1 single position max, 100% capital allocation)
    if len(state["positions"]) == 0:
        long_signal = evaluate_long_entry(indicators, today_idx, alt_btc_cols, active_usdt_set=active_usdt_set)
        short_signal = evaluate_short_entry(indicators, today_idx, alt_btc_cols, active_usdt_set=active_usdt_set)
        signal = long_signal if long_signal else short_signal

        if signal:
            entry_price = float(indicators["alt_usdt_closes"].at[today, signal["symbol"]])
            size_cash = state["cash"]
            qty = size_cash / entry_price if entry_price > 0 else 0

            signal["entry_price"] = entry_price
            signal["price_reference"] = f"closed_candle_{signal_candle_str}_23h59_utc"
            signal["qty"] = qty
            signal["entry_date"] = signal_candle_str
            signal["size_cash"] = size_cash
            report["entries"].append(signal)

            new_pos = {
                "symbol": signal["symbol"],
                "side": signal["side"],
                "entry_price": entry_price,
                "qty": qty,
                "entry_date": signal_candle_str,
            }
            if signal["side"] == "long":
                new_pos["peak"] = entry_price
            else:
                new_pos["trough"] = entry_price

            state["positions"].append(new_pos)
            state["cash"] -= size_cash

    signals_dir = _get_signals_dir()
    signal_path = os.path.join(signals_dir, f"{signal_candle_str}.json")
    with open(signal_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    save_state(state)
    return report, state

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
                signal["entry_timestamp_utc"] = decision_utc_str
                signal["size_cash"] = size_per_slot
                report["entries"].append(signal)

                state["positions"].append({
                    "symbol": signal["symbol"],
                    "side": "short",
                    "entry_price": entry_price,
                    "qty": qty,
                    "entry_date": signal_candle_str,
                    "entry_timestamp_utc": decision_utc_str,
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


def _refresh_position_telemetry(
    pos: dict,
    last_price: float,
    price_ts_str: str,
    atr_val: float = np.nan,
    default_atr_mult: float = 4.0,
) -> None:
    """Populate live Mark-to-Market PnL, exact 1H stop price, and distance-to-stop on a position dict."""
    entry_px = float(pos.get("entry_price", 0.0) or 0.0)
    qty = float(pos.get("qty", 0.0) or 0.0)
    side = str(pos.get("side", "short")).lower()
    eff_mult = float(pos.get("atr_mult", default_atr_mult) or default_atr_mult)

    if pd.notna(last_price) and float(last_price) > 0:
        lp = float(last_price)
        pos["last_price"] = round(lp, 8)
        pos["last_price_utc"] = str(price_ts_str)
        notional = entry_px * qty
        if side == "long":
            upnl = (lp - entry_px) * qty
        else:
            upnl = (entry_px - lp) * qty
        pos["unrealized_pnl"] = round(upnl, 4)
        pos["unrealized_pnl_pct"] = round((upnl / notional) * 100.0, 2) if notional > 1e-9 else 0.0

        if pd.notna(atr_val) and float(atr_val) > 0:
            av = float(atr_val)
            pos["atr_14d"] = round(av, 8)
            if side == "short":
                trough = float(pos.get("trough", entry_px) or entry_px)
                stop_px = trough + eff_mult * av
                dist_pct = ((stop_px - lp) / lp) * 100.0
            else:
                peak = float(pos.get("peak", entry_px) or entry_px)
                stop_px = max(0.0, peak - eff_mult * av)
                dist_pct = ((lp - stop_px) / lp) * 100.0
            pos["stop_price"] = round(stop_px, 8)
            pos["distance_to_stop_pct"] = round(dist_pct, 2)


def evaluate_1h_intraday_stops(
    state: dict = None,
    crypto_dir: str = None,
    hourly_usdt_dir: str = None,
    atr_period: int = 14,
    atr_mult: float = 2.0,
    dry_run: bool = True,
) -> dict:
    """
    Live 1H Intraday ATR Trailing Stop Monitor (called every hour by `dag_crypto_momentum_1h`).

    Replays strictly CLOSED 1H candles chronologically since the last check for each open
    position in `state.json`. Uses the same conservative Stop-Market order as the backtest:
    checks the stop threshold BEFORE updating `trough`/`peak` on each 1H bar, and fills at
    `max(open, stop_level)` for Shorts (or `min(open, stop_level)` for Longs) to handle gap-ups.

    Also refreshes live Mark-to-Market telemetry (`last_price`, `unrealized_pnl`, `stop_price`,
    `distance_to_stop_pct`) on every surviving position and logs triggered stops into
    `execution_logs/` so order history stays synchronized with `state.json`.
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
    now_utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not positions:
        state["last_1h_check_utc"] = now_utc_str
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

        try:
            df_1h = pd.read_parquet(pq_path)
            df_1h["timestamp"] = pd.to_datetime(df_1h["timestamp"])
            df_1h = df_1h.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")
        except Exception:
            surviving.append(pos)
            continue

        if df_1h.empty:
            surviving.append(pos)
            continue

        latest_1h_close = float(df_1h["close"].iloc[-1])
        latest_1h_ts = df_1h["timestamp"].iloc[-1]

        if pd.isna(atr_val) or atr_val <= 0:
            _refresh_position_telemetry(pos, latest_1h_close, str(latest_1h_ts), atr_val=np.nan, default_atr_mult=atr_mult)
            state_changed = True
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
            # Still refresh live mark/stop telemetry even if no brand-new 1H candle appeared since last check
            _refresh_position_telemetry(pos, latest_1h_close, str(latest_1h_ts), atr_val=atr_val, default_atr_mult=atr_mult)
            state_changed = True
            surviving.append(pos)
            continue

        hit_price = None
        hit_ts = None
        last_bar_ts = bars["timestamp"].iloc[-1]
        last_bar_close = float(bars["close"].iloc[-1])
        eff_mult = float(pos.get("atr_mult", atr_mult))

        if side == "short":
            trough = float(pos.get("trough", pos["entry_price"]))
            for _, row in bars.iterrows():
                o_h, h_h, l_h = float(row["open"]), float(row["high"]), float(row["low"])
                stop_lvl = trough + eff_mult * atr_val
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
                stop_lvl = peak - eff_mult * atr_val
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
            pocket_sma = pos.get("pocket_sma")
            if pocket_sma is not None and isinstance(state.get("pockets"), dict):
                pk = str(pocket_sma)
                if pk in state["pockets"]:
                    state["pockets"][pk]["cash"] = float(state["pockets"][pk].get("cash", 0.0)) + exit_value
            state.setdefault("underperf_streaks", {}).pop(f"{symbol}_{side}", None)

            stop_reason = "atr_catastrophe_stop_1h" if eff_mult >= 3.5 else "atr_trailing_stop_1h"
            event_rec = {
                "timestamp_utc": now_utc_str,
                "stop_bar_utc": str(hit_ts),
                "symbol": symbol,
                "side": side,
                "pocket_sma": pocket_sma,
                "venue": pos.get("venue", "spot" if side == "long" else "perp"),
                "atr_mult": eff_mult,
                "reason": stop_reason,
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
            _refresh_position_telemetry(pos, last_bar_close, str(last_bar_ts), atr_val=atr_val, default_atr_mult=eff_mult)
            surviving.append(pos)

    state["positions"] = surviving
    state["last_1h_check_utc"] = now_utc_str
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
        try:
            from execution.binance_executor import append_intraday_stop_orders
            append_intraday_stop_orders(triggered, crypto_dir=c_dir, dry_run=dry_run)
        except Exception as exc:
            logger.warning(f"Failed to sync 1H stop exits to execution_logs: {exc}")

    return {"checked": len(positions), "triggered": triggered}


def generate_multi_sma_cta_signals(
    panel=None,
    state: dict = None,
    smas=(40, 50, 60),
    basket_size: int = 6,
    long_basket_size: int = 3,
    long_btc_core_weight: float = 0.50,
    long_max_breakout_age: int = 15,
    long_fast_exit_half_sma: bool = True,
    rank_window: int = 30,
    target_ann_vol: float = 0.50,
    catastrophe_atr_mult: float = 4.0,
    min_short_funding_3d_ann: float = -0.20,
    use_neutral_spread: bool = False,
    neutral_spread_gross: float = 1.0,
    crypto_dir: str = None,
    save_outputs: bool = True,
):
    """
    Production Multi-SMA 3-Pocket Hybrid CTA Signal Generator (default: 1/3 SMA40 + 1/3 SMA50 + 1/3 SMA60).

    Architecture (100% aligned with `event_study.py` & validated on 697 zero-survivorship Vision pairs):
    - Divides portfolio capital equally across independent SMA pockets (`40`, `50`, `60`).
    - Each pocket evaluates its own 3-State BTC regime on strictly CLOSED daily candles (`J-1`):
      * BULL (`BTC > SMA` & `SMA_fast > SMA`, 2d) -> Hybrid Core/Satellite (`LS3_Hybrid50`, Spot 0% funding, Vol Target 50%):
          - 50% Core: Long Spot `BTCUSDT`
          - 50% Satellite: Long Spot Top-3 Strongest Alts (`ALT/BTC > SMA` 2d, Fresh breakout <= 15d,
            30d Risk-Adjusted Momentum `return/vol` descending, fast exit on `ALT/BTC < SMA/2` = 20/25/30d).
      * BEAR (`BTC < SMA` & `SMA_fast < SMA`, 2d): Short Perp Top-6 Weakest Alts (`ALT/BTC < SMA` 2d,
        30d Risk-Adjusted Momentum `return/vol` ascending, anti-squeeze funding >= -20% ann, Vol Target 50%).
      * NEUTRAL (sideways / disagreement): 100% Cash.
    - Daily structural exits (`btc_regime_exit`, `alt_btc_fast_invalidation` for Long Alts, `alt_btc_invalidation`
      for Shorts) + 1H catastrophe stop (`4.0x ATR`).
    """
    import sys
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    import event_study as es

    c_dir = crypto_dir if crypto_dir is not None else _get_crypto_dir()
    state_path = os.path.join(c_dir, "state.json")

    if panel is None:
        panel = es.load_market_panel(data_root=c_dir)

    if state is None:
        if os.path.exists(state_path):
            with open(state_path, "r", encoding="utf-8") as f:
                state = json.load(f)
        else:
            state = load_state()

    smas_tuple = tuple(int(s) for s in smas)
    sig_dt = panel.dates[-1]
    signal_candle_str = sig_dt.strftime("%Y-%m-%d")
    decision_utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Initialize independent pocket cash ledgers on first run (preserving existing total cash)
    if "pockets" not in state or not isinstance(state["pockets"], dict) or not state["pockets"]:
        per_pocket_cash = float(state.get("cash", 10000.0)) / float(len(smas_tuple))
        state["pockets"] = {
            str(s): {"cash": per_pocket_cash, "regime": "NEUTRAL"}
            for s in smas_tuple
        }
    else:
        for s in smas_tuple:
            if str(s) not in state["pockets"]:
                state["pockets"][str(s)] = {"cash": 0.0, "regime": "NEUTRAL"}

    # Resolve active point-in-time Top-20 universe on `sig_dt`
    univ_map, _ = es.build_point_in_time_universes(
        panel, signal_dates=pd.DatetimeIndex([sig_dt]), top_n=20, require_btc_pair=True
    )
    active_univ, univ_source = univ_map.get(sig_dt, ([], "missing"))

    btc_close_val = float(panel.usdt_close.at[sig_dt, "BTCUSDT"])
    has_1h_dir = panel.hourly_data_dir is not None and os.path.isdir(panel.hourly_data_dir)
    has_funding = panel.funding_daily is not None and not panel.funding_daily.empty

    core_w = max(0.0, min(1.0, float(long_btc_core_weight)))
    long_mode_tag = (
        "btc_only"
        if core_w >= 0.999
        else f"hybrid{int(round(core_w * 100))}btc_alts{int(long_basket_size)}_fresh{int(long_max_breakout_age)}_halfsma"
    )
    report = {
        "date": signal_candle_str,
        "signal_candle_date": signal_candle_str,
        "decision_timestamp_utc": decision_utc_str,
        "sizing_mode": f"multi_sma_cta_pockets_{'_'.join(str(s) for s in smas_tuple)}_{long_mode_tag}_vt{int(target_ann_vol * 100)}_cat{catastrophe_atr_mult}x",
        "universe_source": univ_source,
        "n_active_universe": len(active_univ),
        "pocket_regimes": {},
        "exits": [],
        "entries": [],
        "btc_close": btc_close_val if pd.notna(btc_close_val) else None,
        "btc_sma": None,
        "btc_ret_5d": None,
    }

    all_positions = list(state.get("positions", []))
    kept_positions = []

    # Keep any untracked legacy positions outside pocket_sma untouched until manually closed
    for pos in all_positions:
        if pos.get("pocket_sma") is None:
            kept_positions.append(pos)

    for sma_p in smas_tuple:
        pk = str(sma_p)
        pocket_cash = float(state["pockets"][pk].get("cash", 0.0))
        pocket_positions = [p for p in all_positions if p.get("pocket_sma") == sma_p]
        fast_exit_p = max(5, int(sma_p) // 2) if long_fast_exit_half_sma else None

        cfg = es.StrategyConfig(
            start_date=signal_candle_str,
            allow_long=True,
            allow_short=True,
            basket_size=int(basket_size),
            long_basket_size=int(long_basket_size),
            long_btc_only=(core_w >= 0.999),
            long_btc_core_weight=core_w if core_w < 0.999 else 0.0,
            long_max_breakout_age=int(long_max_breakout_age) if long_max_breakout_age else None,
            long_fast_exit_half_sma=bool(long_fast_exit_half_sma),
            entry_mode="regime_3state",
            exit_mode="catastrophe_plus_regime",
            sma_period=int(sma_p),
            alt_rank_window=int(rank_window),
            alt_rank_mode="risk_adj",
            use_skew_filter=False,
            use_vol_filter=False,
            use_btc_move_filter=False,
            use_btc_trend_filter=True,
            use_alt_btc_filter=True,
            use_confirm_days=True,
            use_alt_ranking=True,
            use_atr_stop=True,
            use_hourly_stops=has_1h_dir,
            catastrophe_atr_mult=float(catastrophe_atr_mult),
            use_basket_stop=False,
            use_vol_targeting=True,
            target_ann_vol=float(target_ann_vol),
            use_funding_pnl=has_funding,
            spot_long_zero_funding=True,
            use_funding_filter=has_funding,
            min_short_funding_3d_ann=float(min_short_funding_3d_ann),
            use_neutral_spread=bool(use_neutral_spread),
            neutral_spread_gross=float(neutral_spread_gross),
        )
        ind = es._precompute_indicators_for_config(panel, cfg)

        is_bull = bool(ind["btc_regime_bull"].at[sig_dt])
        is_bear = bool(ind["btc_regime_bear"].at[sig_dt])
        regime_name = "BULL" if is_bull else ("BEAR" if is_bear else "NEUTRAL")
        state["pockets"][pk]["regime"] = regime_name
        btc_sma_v = float(ind["btc_sma"].at[sig_dt]) if pd.notna(ind["btc_sma"].at[sig_dt]) else None
        report["pocket_regimes"][pk] = {
            "regime": regime_name,
            "btc_sma": round(btc_sma_v, 2) if btc_sma_v is not None else None,
            "long_fast_exit_sma": fast_exit_p,
        }
        if sma_p == smas_tuple[len(smas_tuple) // 2]:
            report["btc_sma"] = btc_sma_v
            if pd.notna(ind["btc_ret"].at[sig_dt]):
                report["btc_ret_5d"] = float(ind["btc_ret"].at[sig_dt])

        # STEP 1 (Pocket): Daily Structural Exits on closed candle `sig_dt`
        surviving_pocket = []
        for pos in pocket_positions:
            psym = pos["symbol"]
            pside = pos["side"]
            is_sp = bool(pos.get("is_spread", False))
            fresh_sig = bool(panel.fresh_usdt.at[sig_dt, psym]) if psym in panel.fresh_usdt.columns else False

            exit_reason = None
            if not fresh_sig:
                exit_reason = "stale_or_delisted_protection"
            else:
                cur_close = float(panel.usdt_close.at[sig_dt, psym])
                if pside == "long":
                    pos["peak"] = max(float(pos.get("peak", cur_close)), cur_close)
                else:
                    pos["trough"] = min(float(pos.get("trough", cur_close)), cur_close)

                if is_sp:
                    if is_bull or is_bear:
                        exit_reason = "neutral_spread_regime_exit"
                else:
                    if pside == "long" and bool(ind["btc_exit_bull"].at[sig_dt]):
                        exit_reason = "btc_regime_exit"
                    elif pside == "short" and bool(ind["btc_exit_bear"].at[sig_dt]):
                        exit_reason = "btc_regime_exit"

                if exit_reason is None and pside == "short":
                    bsym_pos = psym[:-4] + "BTC"
                    if bsym_pos in ind["alt_btc_above"].columns and bool(ind["alt_btc_above"].at[sig_dt, bsym_pos]):
                        exit_reason = "alt_btc_invalidation"
                elif exit_reason is None and pside == "long" and not is_sp and psym != "BTCUSDT":
                    bsym_pos = psym[:-4] + "BTC"
                    if (
                        fast_exit_p is not None
                        and not ind["alt_btc_below_fast"].empty
                        and bsym_pos in ind["alt_btc_below_fast"].columns
                        and bool(ind["alt_btc_below_fast"].at[sig_dt, bsym_pos])
                    ):
                        exit_reason = "alt_btc_fast_invalidation"
                    elif bsym_pos in ind["alt_btc_below"].columns and bool(ind["alt_btc_below"].at[sig_dt, bsym_pos]):
                        exit_reason = "alt_btc_invalidation"

                # Daily catastrophe fallback only when 1H Parquet bars are unavailable for `psym`
                has_1h_sym = has_1h_dir and os.path.exists(os.path.join(panel.hourly_data_dir, f"{psym}.parquet"))
                if exit_reason is None and not has_1h_sym and psym in ind["alt_atr"].columns:
                    atr_v = ind["alt_atr"].at[sig_dt, psym]
                    if pd.notna(atr_v) and atr_v > 0:
                        if pside == "long" and cur_close < (pos["peak"] - float(catastrophe_atr_mult) * atr_v):
                            exit_reason = "atr_catastrophe_stop"
                        elif pside == "short" and cur_close > (pos["trough"] + float(catastrophe_atr_mult) * atr_v):
                            exit_reason = "atr_catastrophe_stop"

            if exit_reason is not None:
                entry_price = float(pos.get("entry_price", 0.0))
                qty = float(pos.get("qty", 0.0))
                if psym in panel.usdt_close.columns:
                    valid_s = panel.usdt_close[psym].loc[:sig_dt].dropna()
                    exit_price = float(valid_s.iloc[-1]) if not valid_s.empty else entry_price
                else:
                    exit_price = entry_price

                trade_pnl = (exit_price - entry_price) * qty if pside == "long" else (entry_price - exit_price) * qty
                exit_value = max(0.0, entry_price * qty + trade_pnl)
                pocket_cash += exit_value
                state["realized_pnl"] = float(state.get("realized_pnl", 0.0)) + trade_pnl

                report["exits"].append({
                    "symbol": psym,
                    "side": pside,
                    "pocket_sma": sma_p,
                    "venue": pos.get("venue", "spot" if pside == "long" else "perp"),
                    "reason": exit_reason,
                    "entry_price": round(entry_price, 8),
                    "exit_price": round(exit_price, 8),
                    "qty": round(qty, 6),
                    "trade_pnl": round(trade_pnl, 4),
                    "exit_value": round(exit_value, 4),
                })
            else:
                surviving_pocket.append(pos)

        pocket_positions = surviving_pocket

        # Helper: select eligible strongest Fresh Long alts for BULL Satellite sleeve
        def _select_long_alts(held_set):
            elig = []
            for sym in active_univ:
                if sym in held_set or sym == "BTCUSDT":
                    continue
                if not bool(panel.fresh_usdt.at[sig_dt, sym]):
                    continue
                bsym = sym[:-4] + "BTC"
                if bsym not in ind["alt_btc_above"].columns or not bool(ind["alt_btc_above"].at[sig_dt, bsym]):
                    continue
                if long_max_breakout_age and bsym in ind["alt_btc_streak_above"].columns:
                    st_age = ind["alt_btc_streak_above"].at[sig_dt, bsym]
                    if pd.notna(st_age) and int(st_age) > int(long_max_breakout_age):
                        continue
                rk = ind["alt_rank_ret"].at[sig_dt, sym] if sym in ind["alt_rank_ret"].columns else np.nan
                if pd.isna(rk):
                    continue
                age_val = int(ind["alt_btc_streak_above"].at[sig_dt, bsym]) if bsym in ind["alt_btc_streak_above"].columns else 0
                elig.append((sym, float(rk), age_val))
            elig.sort(key=lambda x: x[1], reverse=True)
            return elig

        # Helper: select eligible weakest Short alts for BEAR or NEUTRAL spread
        def _select_short_alts(held_set):
            elig = []
            for sym in active_univ:
                if sym in held_set:
                    continue
                if not bool(panel.fresh_usdt.at[sig_dt, sym]):
                    continue
                bsym = sym[:-4] + "BTC"
                if bsym not in ind["alt_btc_below"].columns or not bool(ind["alt_btc_below"].at[sig_dt, bsym]):
                    continue
                if has_funding and not ind["funding_3d_ann"].empty and sym in ind["funding_3d_ann"].columns:
                    f3 = ind["funding_3d_ann"].at[sig_dt, sym]
                    if pd.notna(f3) and float(f3) < float(min_short_funding_3d_ann):
                        continue
                rk = ind["alt_rank_ret"].at[sig_dt, sym] if sym in ind["alt_rank_ret"].columns else np.nan
                if pd.isna(rk):
                    continue
                elig.append((sym, float(rk)))
            elig.sort(key=lambda x: x[1], reverse=False)
            return elig

        def _pocket_equity() -> float:
            eq = pocket_cash
            for p in pocket_positions:
                eq += float(p.get("entry_price", 0.0)) * float(p.get("qty", 0.0))
            return max(1.0, eq)

        def _vol_scalar(sym: str) -> float:
            if sym in ind["alt_ann_vol"].columns and sig_dt in ind["alt_ann_vol"].index:
                av = ind["alt_ann_vol"].at[sig_dt, sym]
                if pd.notna(av) and float(av) > 0.05:
                    return min(1.0, float(target_ann_vol) / float(av))
            return 1.0

        def _open_pocket_pos(sym: str, side: str, notional: float, is_sp: bool, rank_score: float = 0.0, breakout_age: int = None):
            nonlocal pocket_cash
            if notional <= 1.0 or notional > pocket_cash + 1e-6:
                return
            notional = min(notional, pocket_cash)
            px = float(panel.usdt_close.at[sig_dt, sym])
            if pd.isna(px) or px <= 0:
                return
            qty = notional / px
            pocket_cash -= notional
            venue = "spot" if side == "long" else "perp"
            pos_obj = {
                "symbol": sym,
                "side": side,
                "pocket_sma": sma_p,
                "venue": venue,
                "is_spread": bool(is_sp),
                "atr_mult": float(catastrophe_atr_mult),
                "entry_price": px,
                "qty": qty,
                "entry_date": signal_candle_str,
                "entry_timestamp_utc": decision_utc_str,
                "peak": px,
                "trough": px,
            }
            if side == "long" and sym != "BTCUSDT" and fast_exit_p is not None:
                pos_obj["fast_exit_sma"] = fast_exit_p
            if breakout_age is not None:
                pos_obj["breakout_age_days"] = int(breakout_age)
            pocket_positions.append(pos_obj)
            report["entries"].append({
                "symbol": sym,
                "side": side,
                "pocket_sma": sma_p,
                "venue": venue,
                "is_spread": bool(is_sp),
                "entry_price": round(px, 8),
                "price_reference": f"closed_candle_{signal_candle_str}_23h59_utc",
                "qty": round(qty, 6),
                "size_cash": round(notional, 2),
                "rank_score_30d_risk_adj": round(rank_score, 4),
                "breakout_age_days": int(breakout_age) if breakout_age is not None else None,
                "fast_exit_sma": fast_exit_p if (side == "long" and sym != "BTCUSDT") else None,
                "entry_date": signal_candle_str,
                "entry_timestamp_utc": decision_utc_str,
            })

        # STEP 2 (Pocket): Entries per 3-State Regime
        if is_bull and pocket_cash > 1.0:
            pk_eq = _pocket_equity()
            # 2a. Core Spot BTC sleeve (50% in Hybrid mode, or 100% if core_w >= 1.0)
            if core_w > 0.0:
                has_btc = any(p["symbol"] == "BTCUSDT" and p["side"] == "long" for p in pocket_positions)
                if not has_btc and bool(panel.fresh_usdt.at[sig_dt, "BTCUSDT"]):
                    alloc_btc = min(pocket_cash, pk_eq * core_w * _vol_scalar("BTCUSDT"))
                    _open_pocket_pos("BTCUSDT", "long", alloc_btc, is_sp=False)

            # 2b. Satellite Spot Top-3 Fresh Alts sleeve (50% in Hybrid mode, Fresh <= 15d, Exit SMA/2)
            sat_w = max(0.0, 1.0 - core_w)
            if sat_w > 0.0 and pocket_cash > 1.0 and int(long_basket_size) > 0:
                held_long_alts = {p["symbol"] for p in pocket_positions if p["side"] == "long" and p["symbol"] != "BTCUSDT"}
                free_long_slots = max(0, int(long_basket_size) - len(held_long_alts))
                if free_long_slots > 0:
                    long_picks = _select_long_alts(held_long_alts)[:free_long_slots]
                    slot_base = (pk_eq * sat_w) / float(long_basket_size)
                    for sym, rk, age_d in long_picks:
                        alloc_alt = min(pocket_cash, slot_base * _vol_scalar(sym))
                        _open_pocket_pos(sym, "long", alloc_alt, is_sp=False, rank_score=rk, breakout_age=age_d)

        elif is_bear and pocket_cash > 1.0:
            held_s = {p["symbol"] for p in pocket_positions if p["side"] == "short"}
            free_slots = max(0, int(basket_size) - len(held_s))
            if free_slots > 0:
                picks = _select_short_alts(held_s)[:free_slots]
                pk_eq = _pocket_equity()
                for sym, rk in picks:
                    alloc = min(pocket_cash, (pk_eq / float(basket_size)) * _vol_scalar(sym))
                    _open_pocket_pos(sym, "short", alloc, is_sp=False, rank_score=rk)

        elif use_neutral_spread and (not is_bull) and (not is_bear) and not any(not p.get("is_spread", False) for p in pocket_positions):
            held_sp_s = {p["symbol"] for p in pocket_positions if p.get("is_spread", False) and p["side"] == "short"}
            has_sp_btc = any(p.get("is_spread", False) and p["symbol"] == "BTCUSDT" and p["side"] == "long" for p in pocket_positions)
            free_sp = max(0, int(basket_size) - len(held_sp_s))
            picks = _select_short_alts(held_sp_s)[:free_sp]
            if (picks or held_sp_s) and pocket_cash > 1.0 and bool(panel.fresh_usdt.at[sig_dt, "BTCUSDT"]):
                leg_budget = 0.5 * float(neutral_spread_gross) * _pocket_equity()
                if not has_sp_btc:
                    _open_pocket_pos("BTCUSDT", "long", min(pocket_cash, leg_budget * _vol_scalar("BTCUSDT")), is_sp=True)
                for sym, rk in picks:
                    _open_pocket_pos(sym, "short", min(pocket_cash, (leg_budget / float(basket_size)) * _vol_scalar(sym)), is_sp=True, rank_score=rk)

        # Refresh daily mark-to-market & stop telemetry for every position in this pocket
        for p in pocket_positions:
            psym = p["symbol"]
            px_now = (
                float(panel.usdt_close.at[sig_dt, psym])
                if (psym in panel.usdt_close.columns and pd.notna(panel.usdt_close.at[sig_dt, psym]))
                else float(p.get("entry_price", 0.0))
            )
            atr_now = (
                float(ind["alt_atr"].at[sig_dt, psym])
                if (psym in ind["alt_atr"].columns and pd.notna(ind["alt_atr"].at[sig_dt, psym]))
                else np.nan
            )
            _refresh_position_telemetry(
                p,
                last_price=px_now,
                price_ts_str=f"{signal_candle_str} 23:59:59",
                atr_val=atr_now,
                default_atr_mult=float(catastrophe_atr_mult),
            )

        state["pockets"][pk]["cash"] = round(pocket_cash, 6)
        kept_positions.extend(pocket_positions)

    state["positions"] = kept_positions
    state["cash"] = round(sum(float(v.get("cash", 0.0)) for v in state["pockets"].values()), 6)
    state["strategy_mode"] = "multi_sma_cta_3pockets_hybrid50"
    state["last_daily_signal_date"] = signal_candle_str
    state["last_daily_run_utc"] = decision_utc_str

    if save_outputs:
        signals_dir = os.path.join(c_dir, "signals")
        os.makedirs(signals_dir, exist_ok=True)
        signal_path = os.path.join(signals_dir, f"{signal_candle_str}.json")
        report_to_save = dict(report)
        if os.path.exists(signal_path):
            try:
                with open(signal_path, "r", encoding="utf-8") as f:
                    prev_rep = json.load(f)
                if isinstance(prev_rep, dict):
                    if prev_rep.get("entries") and not report_to_save.get("entries"):
                        report_to_save["entries"] = prev_rep["entries"]
                    elif prev_rep.get("entries") and report_to_save.get("entries"):
                        seen_e = {(e.get("pocket_sma"), e.get("symbol"), e.get("side")) for e in prev_rep["entries"]}
                        merged_e = list(prev_rep["entries"])
                        for e in report_to_save["entries"]:
                            k = (e.get("pocket_sma"), e.get("symbol"), e.get("side"))
                            if k not in seen_e:
                                merged_e.append(e)
                                seen_e.add(k)
                        report_to_save["entries"] = merged_e
                    if prev_rep.get("exits") and not report_to_save.get("exits"):
                        report_to_save["exits"] = prev_rep["exits"]
                    elif prev_rep.get("exits") and report_to_save.get("exits"):
                        seen_x = {(x.get("pocket_sma"), x.get("symbol"), x.get("side"), x.get("reason")) for x in prev_rep["exits"]}
                        merged_x = list(prev_rep["exits"])
                        for x in report_to_save["exits"]:
                            k = (x.get("pocket_sma"), x.get("symbol"), x.get("side"), x.get("reason"))
                            if k not in seen_x:
                                merged_x.append(x)
                                seen_x.add(k)
                        report_to_save["exits"] = merged_x
            except Exception:
                pass
        with open(signal_path, "w", encoding="utf-8") as f:
            json.dump(report_to_save, f, indent=2, default=str)
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)

    return report, state

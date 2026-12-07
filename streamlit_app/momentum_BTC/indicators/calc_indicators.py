"""
Indicator Calculation Module for Crypto Momentum Strategy.
Computes technical indicators on strictly CLOSED daily candles.

Time-alignment convention:
- At index `d` (closed daily candle `d`, 00:00:00–23:59:59 UTC), every indicator reflects
  information strictly available once candle `d` has closed (observable at `d+1 00:05 UTC`).
- Live DAG at `J 00:05 UTC` reads `iloc[-1]` which is closed candle `d = J-1`.
- Event study & backtest executing on day `d+1` read indicators at `prev_dt = d`.
- Stale/delisted symbols are NOT forward-filled indefinitely (`ffill(limit=1)` maximum, plus
  an explicit `fresh_usdt_mask` / `fresh_btc_mask` marking genuine traded bars).
"""

import os
import pandas as pd
import numpy as np


def _get_data_dirs(data_root=None):
    """Resolve data directories relative to the project root."""
    if data_root is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
        crypto_dir = os.path.join(project_root, "data", "crypto")
    else:
        crypto_dir = data_root
    alt_usdt_dir = os.path.join(crypto_dir, "ALT_USDT")
    alt_btc_dir = os.path.join(crypto_dir, "ALT_BTC")
    return alt_usdt_dir, alt_btc_dir


def load_closes(data_dir, symbols=None, return_fresh_mask=False, ffill_limit=1):
    """
    Load close prices from CSV files in `data_dir`.
    Avoids unbounded forward-filling of delisted/stale symbols.
    """
    frames = {}
    if not os.path.exists(data_dir):
        empty = pd.DataFrame()
        return (empty, empty) if return_fresh_mask else empty

    target_files = (
        [f"{s}.csv" for s in symbols]
        if symbols is not None
        else [f for f in sorted(os.listdir(data_dir)) if f.endswith(".csv")]
    )

    for fname in target_files:
        csv_path = os.path.join(data_dir, fname)
        if not os.path.exists(csv_path):
            continue
        symbol = fname[:-4]
        try:
            df = pd.read_csv(csv_path, parse_dates=["date"])
            if df.empty or "date" not in df.columns or "close" not in df.columns:
                continue
            df = df.drop_duplicates(subset=["date"], keep="last").set_index("date").sort_index()
            s = pd.to_numeric(df["close"], errors="coerce")
            if "volume" in df.columns:
                vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
                s = s.where(vol > 0)
            frames[symbol] = s
        except Exception:
            continue

    if not frames:
        empty = pd.DataFrame()
        return (empty, empty) if return_fresh_mask else empty

    raw_closes = pd.DataFrame(frames).sort_index()
    fresh_mask = raw_closes.notna()
    closes = raw_closes.ffill(limit=ffill_limit) if ffill_limit and ffill_limit > 0 else raw_closes
    if return_fresh_mask:
        return closes, fresh_mask
    return closes


def load_ohlcv(data_dir, symbol):
    """
    Load full OHLCV (+ optional quote_volume) data for a single symbol.
    """
    csv_path = os.path.join(data_dir, f"{symbol}.csv")
    if not os.path.exists(csv_path):
        return pd.DataFrame()
    df = pd.read_csv(csv_path, parse_dates=["date"])
    if df.empty or "date" not in df.columns:
        return pd.DataFrame()
    df = df.drop_duplicates(subset=["date"], keep="last").set_index("date").sort_index()
    for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _consecutive_bool(cond_df_or_series, n_days: int):
    """True when `cond` holds for `n_days` consecutive closed candles ending at index `d`."""
    n = max(1, int(n_days))
    if n == 1:
        return cond_df_or_series.fillna(False).astype(bool)
    return (cond_df_or_series.fillna(False).astype(int).rolling(n, min_periods=n).sum() == n)


def compute_btc_indicators(
    btc_close,
    sma_period=50,
    roll_lookback=600,
    btc_volume=None,
    btc_ret_window=5,
    skew_window=120,
    vol_window=20,
    confirm_days=2,
):
    """
    Compute BTC-specific indicators aligned on each closed candle `d` (no extra shift).
    """
    min_roll = min(30, max(10, int(roll_lookback) // 2))
    min_skew = min(30, max(10, int(skew_window) // 2))

    btc_ret = btc_close.pct_change(int(btc_ret_window))
    btc_median = btc_ret.rolling(int(roll_lookback), min_periods=min_roll).median()
    btc_skew = btc_ret.rolling(int(skew_window), min_periods=min_skew).skew()
    btc_std = btc_ret.rolling(int(roll_lookback), min_periods=min_roll).std()
    btc_sma = btc_close.rolling(int(sma_period), min_periods=int(sma_period)).mean()

    above_sma = btc_close > btc_sma
    below_sma = btc_close < btc_sma

    btc_above_sma_2d = _consecutive_bool(above_sma, 2)
    btc_below_sma_2d = _consecutive_bool(below_sma, 2)
    btc_above_sma_3d = _consecutive_bool(above_sma, 3)
    btc_below_sma_3d = _consecutive_bool(below_sma, 3)
    btc_above_sma_nd = _consecutive_bool(above_sma, confirm_days)
    btc_below_sma_nd = _consecutive_bool(below_sma, confirm_days)

    if btc_volume is not None and not btc_volume.empty:
        vol_aligned = btc_volume.reindex(btc_close.index)
        vol_sma = vol_aligned.rolling(int(vol_window), min_periods=max(5, int(vol_window) // 2)).mean()
        btc_vol_confirm = (vol_aligned > vol_sma).fillna(False)
    else:
        btc_vol_confirm = pd.Series(True, index=btc_close.index)

    return {
        "btc_ret_5d": btc_ret,
        "btc_median": btc_median,
        "btc_std": btc_std,
        "btc_sma": btc_sma,
        "btc_above_sma_2d": btc_above_sma_2d,
        "btc_below_sma_2d": btc_below_sma_2d,
        "btc_above_sma_3d": btc_above_sma_3d,
        "btc_below_sma_3d": btc_below_sma_3d,
        "btc_above_sma_nd": btc_above_sma_nd,
        "btc_below_sma_nd": btc_below_sma_nd,
        "btc_skew": btc_skew,
        "btc_vol_confirm": btc_vol_confirm,
    }


def compute_alt_btc_sma(alt_btc_closes, sma_period=50, confirm_days=2):
    """
    Compute ALT/BTC SMA and consecutive trend conditions aligned on closed candle `d`.
    """
    if alt_btc_closes.empty:
        empty = pd.DataFrame()
        return {
            "alt_btc_sma": empty,
            "alt_btc_above_sma_2d": empty,
            "alt_btc_below_sma_2d": empty,
            "alt_btc_above_sma_5d": empty,
            "alt_btc_below_sma_5d": empty,
            "alt_btc_above_sma_nd": empty,
            "alt_btc_below_sma_nd": empty,
        }

    sma = alt_btc_closes.rolling(int(sma_period), min_periods=int(sma_period)).mean()
    above = alt_btc_closes > sma
    below = alt_btc_closes < sma

    return {
        "alt_btc_sma": sma,
        "alt_btc_above_sma_2d": _consecutive_bool(above, 2),
        "alt_btc_below_sma_2d": _consecutive_bool(below, 2),
        "alt_btc_above_sma_5d": _consecutive_bool(above, 5),
        "alt_btc_below_sma_5d": _consecutive_bool(below, 5),
        "alt_btc_above_sma_nd": _consecutive_bool(above, confirm_days),
        "alt_btc_below_sma_nd": _consecutive_bool(below, confirm_days),
    }


def compute_alt_returns(alt_usdt_closes, fresh_mask=None, rank_window=3):
    """
    Compute altcoin returns aligned on closed candle `d`.
    Invalidates returns on non-fresh (forward-filled / stale) bars so dead coins never produce
    fake 0.0% returns or fictitious selections.
    """
    alt_cols = [c for c in alt_usdt_closes.columns if c != "BTCUSDT"]
    alt_closes = alt_usdt_closes[alt_cols]

    ret_rank = alt_closes.pct_change(int(rank_window), fill_method=None)
    ret_daily = alt_closes.pct_change(1, fill_method=None)

    if fresh_mask is not None and not fresh_mask.empty:
        fm = fresh_mask.reindex(index=alt_closes.index, columns=alt_cols).fillna(False)
        ret_rank = ret_rank.where(fm)
        ret_daily = ret_daily.where(fm)

    basket_avg_ret = ret_daily.mean(axis=1, skipna=True)

    return {
        "ret_3d": ret_rank,
        "ret_daily": ret_daily,
        "basket_avg_ret": basket_avg_ret,
    }


def compute_alt_atr(alt_usdt_dir, symbols=None, atr_period=14):
    """
    Compute ATR (Average True Range) for each altcoin on closed daily candles.
    """
    frames = {}
    if not os.path.exists(alt_usdt_dir):
        return pd.DataFrame()
    if symbols is None:
        files = [f for f in sorted(os.listdir(alt_usdt_dir)) if f.endswith(".csv")]
        symbols = [f[:-4] for f in files]

    for symbol in symbols:
        if symbol == "BTCUSDT":
            continue
        ohlcv = load_ohlcv(alt_usdt_dir, symbol)
        if ohlcv.empty or not all(c in ohlcv.columns for c in ["high", "low", "close"]):
            continue

        high = ohlcv["high"]
        low = ohlcv["low"]
        close_prev = ohlcv["close"].shift(1)

        tr = pd.concat(
            [high - low, (high - close_prev).abs(), (low - close_prev).abs()],
            axis=1,
        ).max(axis=1)
        frames[symbol] = tr.rolling(int(atr_period), min_periods=int(atr_period)).mean()

    if not frames:
        return pd.DataFrame()

    return pd.DataFrame(frames).sort_index().ffill(limit=1)


def compute_all_indicators(
    sma_period=50,
    roll_lookback=600,
    data_root=None,
    btc_ret_window=5,
    skew_window=120,
    vol_window=20,
    alt_rank_window=3,
    confirm_days=2,
):
    """
    Master function: load closed OHLCV data and compute every indicator consistently.
    """
    alt_usdt_dir, alt_btc_dir = _get_data_dirs(data_root=data_root)

    alt_usdt_closes, fresh_usdt_mask = load_closes(alt_usdt_dir, return_fresh_mask=True, ffill_limit=1)
    alt_btc_closes, fresh_btc_mask = load_closes(alt_btc_dir, return_fresh_mask=True, ffill_limit=1)

    if alt_usdt_closes.empty or "BTCUSDT" not in alt_usdt_closes.columns:
        raise ValueError("BTCUSDT data not found in ALT_USDT directory")

    btc_close = alt_usdt_closes["BTCUSDT"]

    btc_ohlcv = load_ohlcv(alt_usdt_dir, "BTCUSDT")
    btc_volume = None
    if not btc_ohlcv.empty:
        if "quote_volume" in btc_ohlcv.columns and btc_ohlcv["quote_volume"].notna().sum() >= 20:
            btc_volume = btc_ohlcv["quote_volume"]
        elif "volume" in btc_ohlcv.columns:
            btc_volume = btc_ohlcv["volume"] * btc_ohlcv["close"]

    btc_ind = compute_btc_indicators(
        btc_close,
        sma_period=sma_period,
        roll_lookback=roll_lookback,
        btc_volume=btc_volume,
        btc_ret_window=btc_ret_window,
        skew_window=skew_window,
        vol_window=vol_window,
        confirm_days=confirm_days,
    )
    alt_btc_ind = compute_alt_btc_sma(alt_btc_closes, sma_period=sma_period, confirm_days=confirm_days)
    alt_ret = compute_alt_returns(alt_usdt_closes, fresh_mask=fresh_usdt_mask, rank_window=alt_rank_window)
    alt_atr = compute_alt_atr(alt_usdt_dir, atr_period=14)

    return {
        "btc_close": btc_close,
        "alt_usdt_closes": alt_usdt_closes,
        "alt_btc_closes": alt_btc_closes,
        "fresh_usdt_mask": fresh_usdt_mask,
        "fresh_btc_mask": fresh_btc_mask,
        "alt_atr": alt_atr,
        **btc_ind,
        **alt_btc_ind,
        **alt_ret,
    }

"""
Event Study, Historical Universe & Filter Ablation Engine for Crypto Momentum (Requirements 2, 3, 4).

Core principles:
1. Common Evaluation Dates (Warmup Pre-loading):
   Loads historical bars well before `start_date` so that a short window (e.g. SMA 20) and a
   long window (e.g. SMA 120, Lookback 240) are evaluated on the EXACT SAME dates.
2. Point-in-Time Universe & Stale-Price Protection:
   Uses archived `daily_universe.json` snapshots when available, reconstructs non-archived days
   using comparable 30-day rolling USDT quote volume (`quote_volume` or `typical_price * volume`),
   supports `archived_only=True` mode, reports proportions of archived/reconstructed/missing days,
   and blocks fictitious entries/exits on forward-filled stale prices.
3. Event Study vs Single-Slot Portfolio:
   Separates Longs and Shorts, distinguishes all observable events from the 1-position-max
   portfolio backtest, models the 00:05 UTC execution price explicitly (never silently assuming
   00:00 UTC without justification/penalty), and benchmarks net alt returns against BTC in the
   same direction and the eligible altcoin basket at 1, 3, 5, and 10 days.
4. Filter Ablation & Overlap-Adjusted Uncertainty:
   Compares each filter ON vs OFF ceteris paribus (including out-of-sample chronological split)
   with block-bootstrap / HAC Newey-West uncertainty accounting for overlapping event horizons.
"""

from dataclasses import dataclass, replace, asdict
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import data_fetcher as dfetch


HORIZONS_DEFAULT = (1, 3, 5, 10)
DIFFUSIVE_5MIN_FRAC = float(np.sqrt(5.0 / 1440.0))  # ~0.058925565 (5 min out of 24h)


@dataclass(frozen=True)
class StrategyConfig:
    # Universe & date settings
    start_date: str = "2025-01-01"
    end_date: Optional[str] = None
    top_n: int = 20
    archived_only: bool = False

    # Direction & portfolio basket size (Short-only, 3-crypto equal-weight basket by default)
    allow_long: bool = False
    allow_short: bool = True
    basket_size: int = 3

    # Independent filter toggles (True = active, False = genuinely removed)
    use_skew_filter: bool = False
    use_vol_filter: bool = True
    use_btc_move_filter: bool = True
    use_btc_trend_filter: bool = True
    use_alt_btc_filter: bool = True
    use_confirm_days: bool = True
    use_alt_ranking: bool = True

    # Entry window & threshold parameters
    entry_mode: str = "impulse"  # "impulse", "donchian", "dual_sma", "regime_3state", "multi_horizon", "always_on_spread"
    donchian_window: int = 20
    sma_period: int = 50
    alt_btc_sma_period: Optional[int] = None  # Defaults to sma_period if None
    mh_fast_sma: int = 30
    mh_med_sma: int = 60
    mh_slow_sma: int = 120
    mh_require_all_three: bool = False  # True = strict 3/3 only; False = 3/3 (100%) and 2/3 (50%)
    mh_secular_gate: bool = True  # Require slow SMA agreement for 2/3 signals (blocks bull-dip shorts)
    roll_lookback: int = 120
    skew_window: int = 120
    skew_thresh: float = 0.15
    btc_ret_window: int = 5
    std_mult: float = 0.5
    vol_window: int = 20
    btc_confirm_days: int = 2
    alt_btc_confirm_days: int = 2
    alt_rank_window: int = 3
    alt_rank_mode: str = "raw"  # "raw" (pct_change) or "risk_adj" (return / realized vol = Sharpe rank)
    long_btc_only: bool = False  # If True, Bull regime allocates directly to Long BTCUSDT instead of alts
    long_basket_size: Optional[int] = None  # Optional override for Long altcoin slots (e.g. 2 or 3 while Short uses 6)
    long_btc_core_weight: float = 0.0  # Hybrid BULL sleeve: e.g. 0.60 = 60% Spot BTC + 40% Strongest Spot Alts
    long_max_breakout_age: Optional[int] = None  # Fresh breakout cap: max consecutive days ALT/BTC > SMA (e.g. 15)
    long_max_alt_btc_ext: Optional[float] = None  # No-FOMO cap: max (ALT/BTC / SMA - 1) at entry (e.g. 0.20)
    long_min_ker_30d: Optional[float] = None  # Trend cleanliness: min 30d Kaufman Efficiency Ratio (e.g. 0.25)
    long_max_breadth: Optional[float] = None  # Anti-euphoria cap: max fraction of Top-20 with ALT/BTC > SMA (e.g. 0.75)
    long_fast_exit_sma: Optional[int] = None  # Faster ALT/BTC invalidation exit for Long alts only (e.g. 20)
    long_fast_exit_half_sma: bool = False  # If True and long_fast_exit_sma is None, uses sma_period // 2 (40->20, 50->25, 60->30)
    use_neutral_spread: bool = False  # In regime_3state NEUTRAL days, hold market-neutral Long Spot BTC + Short Perp Weakest Alts
    neutral_spread_gross: float = 1.0  # Gross capital budget of neutral/always-on spread (1.0 = 50% BTC + 50% Alts, vol-targeted)

    # Exit parameters (multi-slot portfolio simulation)
    exit_mode: str = "atr_trailing"  # "atr_trailing", "catastrophe_plus_regime", "asymmetric_structural", "daily_swing_invalidation", "alt_btc_invalidation"
    use_atr_stop: bool = True
    use_hourly_stops: bool = True  # Replay exact 1H bars chronologically when data/crypto_1h exists
    atr_period: int = 14
    atr_mult: float = 2.0
    catastrophe_atr_mult: float = 4.0  # Wide 1H safety-net stop for structural exit modes
    swing_exit_window: int = 10  # Daily close swing high/low invalidation window
    use_basket_stop: bool = True
    streak_limit: int = 3
    use_btc_trend_exit: bool = True
    btc_exit_confirm_days: int = 2

    # Position sizing & Funding Rate / Futures Derivatives integration
    use_vol_targeting: bool = False
    target_ann_vol: float = 0.50  # 50% annualized target vol (crypto-realistic, capped at 1x)
    vol_target_window: int = 20
    use_funding_pnl: bool = True
    spot_long_zero_funding: bool = True  # Unleveraged Longs (<= 1x) trade Spot (0% funding); Shorts trade Perp (real 8h funding)
    use_funding_filter: bool = False
    min_short_funding_3d_ann: float = -0.20  # Skip Short if 3d annualized funding < -20% (crowded short / bleed)
    use_long_funding_filter: bool = False
    max_long_funding_3d_ann: float = 0.30  # Skip Long if 3d annualized funding > +30% (crowded long / negative carry)

    # Futures Sentiment & Open Interest filters (strictly causal daily EOD closed values; neutral pass when missing)
    sentiment_z_window: int = 30
    use_retail_contrarian_filter: bool = False
    retail_crowding_z: float = 1.0  # Skip Long if retail L/S z > +1.0 (FOMO); skip Short if z < -1.0 (panic short)
    use_whale_follow_filter: bool = False
    whale_follow_z: float = 0.0  # Require Whale position L/S z >= +z for Long, <= -z for Short
    use_whale_retail_div_filter: bool = False
    whale_retail_div_z: float = 0.0  # Require log(Whale/Retail) z >= +z for Long, <= -z for Short
    use_oi_crowding_filter: bool = False
    oi_crowding_z: float = 1.5  # Skip Long if OI z > 1.5 & funding > +10% ann (liquidation risk); symmetric for Short
    use_oi_expansion_filter: bool = False
    min_oi_chg_7d: float = 0.0  # Require 7d OI USD change > threshold (fresh leverage confirming trend)
    use_btc_leverage_gate: bool = False
    btc_oi_crowding_z: float = 1.25  # Pause new alt Longs if BTC OI z > 1.25 & BTC funding > +25% ann
    btc_max_long_funding_3d_ann: float = 0.25

    # Costs & 00:05 UTC execution price convention
    fees_bps: float = 6.0
    slippage_bps: float = 10.0
    exec_delay_mode: str = "diffusive_5m"  # "diffusive_5m", "fixed_delay_bps", "open_00h00"
    delay_bps: float = 5.0
    hourly_data_root: Optional[str] = None

    def effective_alt_btc_sma(self) -> int:
        return int(self.alt_btc_sma_period if self.alt_btc_sma_period is not None else self.sma_period)

    def effective_long_fast_exit_sma(self) -> Optional[int]:
        if self.long_fast_exit_sma is not None and int(self.long_fast_exit_sma) > 1:
            return int(self.long_fast_exit_sma)
        if self.long_fast_exit_half_sma:
            return max(5, int(self.sma_period) // 2)
        return None

    def effective_btc_confirm(self) -> int:
        return int(self.btc_confirm_days) if self.use_confirm_days else 1

    def effective_alt_btc_confirm(self) -> int:
        return int(self.alt_btc_confirm_days) if self.use_confirm_days else 1

    def max_warmup_bars(self) -> int:
        """Minimum historical bars needed before `start_date` to initialize all windows."""
        mh_max = max(int(self.mh_fast_sma), int(self.mh_med_sma), int(self.mh_slow_sma)) if self.entry_mode == "multi_horizon" else 0
        w_sma = max(int(self.sma_period), self.effective_alt_btc_sma(), int(self.donchian_window), mh_max) + max(
            self.effective_btc_confirm(), self.effective_alt_btc_confirm(), int(self.btc_exit_confirm_days)
        )
        w_roll = int(self.btc_ret_window) + max(int(self.roll_lookback), int(self.skew_window))
        w_vol = max(30, int(self.vol_window), int(self.vol_target_window), int(self.sentiment_z_window))
        w_atr = int(self.atr_period) + 5
        return max(w_sma, w_roll, w_vol, w_atr, int(self.alt_rank_window) + 5) + 5


@dataclass
class MarketPanel:
    dates: pd.DatetimeIndex
    usdt_open: pd.DataFrame
    usdt_high: pd.DataFrame
    usdt_low: pd.DataFrame
    usdt_close: pd.DataFrame
    usdt_quote_vol: pd.DataFrame
    fresh_usdt: pd.DataFrame
    alt_btc_close: pd.DataFrame
    fresh_btc: pd.DataFrame
    daily_universe: Dict[str, dict]
    funding_daily: Optional[pd.DataFrame] = None
    oi_usd_daily: Optional[pd.DataFrame] = None
    whale_pos_ls_daily: Optional[pd.DataFrame] = None
    retail_acc_ls_daily: Optional[pd.DataFrame] = None
    hourly_data_dir: Optional[str] = None


def load_market_panel(data_root: Optional[str] = None, symbols: Optional[List[str]] = None) -> MarketPanel:
    """
    Load all local OHLCV CSVs into an aligned panel without unbounded forward-fill.
    Computes comparable USDT quote volume (`quote_volume` when available, else `typical_price * volume`)
    and sets volume to 0 on non-fresh days so delisted/stale tokens cannot pollute rankings.
    """
    alt_usdt_dir, alt_btc_dir = dfetch._get_data_dirs(data_root=data_root)
    crypto_dir = os.path.dirname(alt_usdt_dir)

    daily_univ_path = os.path.join(crypto_dir, "daily_universe.json")
    vision_univ_path = os.path.join(crypto_dir, "daily_universe_vision.json")
    daily_universe = {}
    if os.path.exists(vision_univ_path):
        try:
            with open(vision_univ_path, "r", encoding="utf-8") as f:
                v_du = json.load(f)
            for k, val in v_du.items():
                if isinstance(val, dict):
                    entry = dict(val)
                    entry.setdefault("source", "vision_zero_survivorship")
                    daily_universe[k] = entry
        except Exception:
            pass
    if os.path.exists(daily_univ_path):
        try:
            with open(daily_univ_path, "r", encoding="utf-8") as f:
                live_du = json.load(f)
            # Live-archived snapshots ALWAYS take precedence over Vision reconstructions
            for k, val in live_du.items():
                if isinstance(val, dict):
                    entry = dict(val)
                    entry["source"] = "archived"
                    daily_universe[k] = entry
        except Exception:
            pass

    if symbols is None:
        usdt_files = sorted([f for f in os.listdir(alt_usdt_dir) if f.endswith(".csv")]) if os.path.exists(alt_usdt_dir) else []
        usdt_syms = [f[:-4] for f in usdt_files]
    else:
        usdt_syms = sorted(set(symbols) | {"BTCUSDT"})

    opens, highs, lows, closes, qvols, fresh_u = {}, {}, {}, {}, {}, {}
    for sym in usdt_syms:
        p = os.path.join(alt_usdt_dir, f"{sym}.csv")
        if not os.path.exists(p):
            continue
        try:
            df = pd.read_csv(p, parse_dates=["date"])
            if df.empty or "date" not in df.columns:
                continue
            df = df.drop_duplicates(subset=["date"], keep="last").set_index("date").sort_index()
            o = pd.to_numeric(df["open"], errors="coerce")
            h = pd.to_numeric(df["high"], errors="coerce")
            l = pd.to_numeric(df["low"], errors="coerce")
            c = pd.to_numeric(df["close"], errors="coerce")
            v = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)

            valid = c.notna() & (c > 0) & o.notna() & (o > 0) & (v > 0)
            if not valid.any():
                continue

            if "quote_volume" in df.columns:
                qv_raw = pd.to_numeric(df["quote_volume"], errors="coerce")
            else:
                qv_raw = pd.Series(np.nan, index=df.index)

            typ_px = (o + h.fillna(c) + l.fillna(c) + c) / 4.0
            qv = qv_raw.where(qv_raw.notna() & (qv_raw > 0), typ_px * v)

            opens[sym] = o.where(valid)
            highs[sym] = h.where(valid)
            lows[sym] = l.where(valid)
            closes[sym] = c.where(valid)
            qvols[sym] = qv.where(valid, 0.0)
            fresh_u[sym] = valid
        except Exception:
            continue

    if "BTCUSDT" not in closes:
        raise ValueError("BTCUSDT.csv is required in ALT_USDT directory.")

    btc_index = closes["BTCUSDT"].dropna().index.sort_values()

    usdt_open = pd.DataFrame(opens).reindex(btc_index)
    usdt_high = pd.DataFrame(highs).reindex(btc_index)
    usdt_low = pd.DataFrame(lows).reindex(btc_index)
    usdt_close = pd.DataFrame(closes).reindex(btc_index)
    usdt_quote_vol = pd.DataFrame(qvols).reindex(btc_index).fillna(0.0)
    fresh_usdt = pd.DataFrame(fresh_u).reindex(btc_index).astype("boolean").fillna(False).astype(bool)

    # Load ALT/BTC pairs (synthesizing ALT/BTC = ALT_USDT / BTCUSDT for delisted pairs lacking an ALT_BTC CSV)
    btc_closes_dict, fresh_b = {}, {}
    btc_ref = usdt_close["BTCUSDT"]
    for sym in usdt_close.columns:
        if sym == "BTCUSDT" or not sym.endswith("USDT"):
            continue
        bsym = sym[:-4] + "BTC"
        bp = os.path.join(alt_btc_dir, f"{bsym}.csv")
        loaded_direct = False
        if os.path.exists(bp):
            try:
                bdf = pd.read_csv(bp, parse_dates=["date"])
                if not bdf.empty and "date" in bdf.columns:
                    bdf = bdf.drop_duplicates(subset=["date"], keep="last").set_index("date").sort_index()
                    bc = pd.to_numeric(bdf["close"], errors="coerce")
                    bv = pd.to_numeric(bdf["volume"], errors="coerce").fillna(1.0) if "volume" in bdf.columns else pd.Series(1.0, index=bdf.index)
                    bvalid = bc.notna() & (bc > 0) & (bv > 0)
                    btc_closes_dict[bsym] = bc.where(bvalid)
                    fresh_b[bsym] = bvalid
                    loaded_direct = True
            except Exception:
                loaded_direct = False
        if not loaded_direct:
            # Cross-rate fallback for historical/delisted Vision USDT pairs without separate ALT_BTC file
            synth = (usdt_close[sym] / btc_ref).where(fresh_usdt[sym] & (btc_ref > 0))
            if synth.notna().any():
                btc_closes_dict[bsym] = synth
                fresh_b[bsym] = synth.notna()

    alt_btc_close = pd.DataFrame(btc_closes_dict).reindex(btc_index)
    fresh_btc = pd.DataFrame(fresh_b).reindex(btc_index).astype("boolean").fillna(False).astype(bool)

    # Auto-detect optional daily funding rates & 1H parquet directory alongside data/crypto
    data_parent = os.path.dirname(crypto_dir)
    hourly_usdt_dir = os.path.join(data_parent, "crypto_1h", "ALT_USDT")
    if not os.path.isdir(hourly_usdt_dir):
        hourly_usdt_dir = None

    funding_dir = os.path.join(data_parent, "crypto_futures", "funding")
    funding_daily = _load_daily_funding_matrix(funding_dir, btc_index, list(usdt_close.columns))

    sentiment_dir = os.path.join(data_parent, "crypto_futures", "sentiment")
    oi_usd_daily, whale_pos_ls_daily, retail_acc_ls_daily = _load_daily_sentiment_matrices(
        sentiment_dir, btc_index, list(usdt_close.columns)
    )

    return MarketPanel(
        dates=btc_index,
        usdt_open=usdt_open,
        usdt_high=usdt_high,
        usdt_low=usdt_low,
        usdt_close=usdt_close,
        usdt_quote_vol=usdt_quote_vol,
        fresh_usdt=fresh_usdt,
        alt_btc_close=alt_btc_close,
        fresh_btc=fresh_btc,
        daily_universe=daily_universe,
        funding_daily=funding_daily,
        oi_usd_daily=oi_usd_daily,
        whale_pos_ls_daily=whale_pos_ls_daily,
        retail_acc_ls_daily=retail_acc_ls_daily,
        hourly_data_dir=hourly_usdt_dir,
    )


def _load_daily_funding_matrix(funding_dir: str, dates_index: pd.DatetimeIndex, symbols: List[str]) -> Optional[pd.DataFrame]:
    """Load 8h Binance Futures funding Parquets aggregated to daily sum (positive = Longs pay Shorts)."""
    if not funding_dir or not os.path.isdir(funding_dir):
        return None
    frames = {}
    for sym in symbols:
        p = os.path.join(funding_dir, f"{sym}.parquet")
        if not os.path.exists(p):
            continue
        try:
            fdf = pd.read_parquet(p)
            if fdf.empty or "timestamp" not in fdf.columns or "funding_rate" not in fdf.columns:
                continue
            ts = pd.to_datetime(fdf["timestamp"])
            if getattr(ts.dt, "tz", None) is not None:
                ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
            s = pd.Series(pd.to_numeric(fdf["funding_rate"], errors="coerce").values, index=ts)
            daily_sum = s.resample("D").sum(min_count=1)
            frames[sym] = daily_sum
        except Exception:
            continue
    if not frames:
        return None
    return pd.DataFrame(frames).reindex(dates_index)


def _load_daily_sentiment_matrices(
    sentiment_dir: str,
    dates_index: pd.DatetimeIndex,
    symbols: List[str],
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """
    Load 1H Binance Futures sentiment Parquets (`data/crypto_futures/sentiment/<SYMBOL>.parquet`)
    aggregated to strictly causal daily end-of-day (last closed UTC bar of day `t`):
    - `oi_usd_daily`: Open Interest in USD (total leverage / liquidation fuel)
    - `whale_pos_ls_daily`: Top-Trader Position Long/Short ratio (Whales)
    - `retail_acc_ls_daily`: Global Account Long/Short ratio (Retails)
    """
    if not sentiment_dir or not os.path.isdir(sentiment_dir):
        return None, None, None

    oi_frames, whale_frames, retail_frames = {}, {}, {}
    for sym in symbols:
        p = os.path.join(sentiment_dir, f"{sym}.parquet")
        if not os.path.exists(p):
            continue
        try:
            sdf = pd.read_parquet(p)
            if sdf.empty or "timestamp" not in sdf.columns:
                continue
            ts = pd.to_datetime(sdf["timestamp"])
            if getattr(ts.dt, "tz", None) is not None:
                ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
            sdf = sdf.copy()
            sdf.index = ts
            sdf = sdf.sort_index()

            if "open_interest_usd" in sdf.columns:
                oi_s = pd.to_numeric(sdf["open_interest_usd"], errors="coerce")
                oi_s = oi_s.where(oi_s > 0).resample("D").last()
                if oi_s.notna().any():
                    oi_frames[sym] = oi_s

            if "top_trader_position_ls_ratio" in sdf.columns:
                wh_s = pd.to_numeric(sdf["top_trader_position_ls_ratio"], errors="coerce")
                wh_s = wh_s.where(wh_s > 0).resample("D").last()
                if wh_s.notna().any():
                    whale_frames[sym] = wh_s

            if "global_account_ls_ratio" in sdf.columns:
                rt_s = pd.to_numeric(sdf["global_account_ls_ratio"], errors="coerce")
                rt_s = rt_s.where(rt_s > 0).resample("D").last()
                if rt_s.notna().any():
                    retail_frames[sym] = rt_s
        except Exception:
            continue

    oi_df = pd.DataFrame(oi_frames).reindex(dates_index) if oi_frames else None
    wh_df = pd.DataFrame(whale_frames).reindex(dates_index) if whale_frames else None
    rt_df = pd.DataFrame(retail_frames).reindex(dates_index) if retail_frames else None
    return oi_df, wh_df, rt_df


def _get_symbol_1h_bars_by_day(panel: MarketPanel, symbol: str, custom_hourly_root: Optional[str] = None) -> Optional[dict]:
    """
    Lazy-load a symbol's 1H OHLC Parquet into a fast `{date_str: (opens, highs, lows, closes)}` dict
    cached directly on `panel` for exact chronological 1H stop-loss replay.
    """
    h_dir = custom_hourly_root or panel.hourly_data_dir
    if not h_dir or not os.path.isdir(h_dir):
        return None
    cache = getattr(panel, "_hourly_bars_cache", None)
    if cache is None:
        cache = {}
        setattr(panel, "_hourly_bars_cache", cache)
    key = (h_dir, symbol)
    if key in cache:
        return cache[key]

    p = os.path.join(h_dir, f"{symbol}.parquet")
    if not os.path.exists(p):
        cache[key] = None
        return None
    try:
        df = pd.read_parquet(p, columns=["timestamp", "open", "high", "low", "close"])
        if df.empty:
            cache[key] = None
            return None
        ts = pd.to_datetime(df["timestamp"])
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
        df = df.assign(_d=ts.dt.strftime("%Y-%m-%d")).sort_values("timestamp")
        by_day = {}
        for d_str, grp in df.groupby("_d", sort=False):
            by_day[d_str] = (
                grp["open"].to_numpy(dtype=float),
                grp["high"].to_numpy(dtype=float),
                grp["low"].to_numpy(dtype=float),
                grp["close"].to_numpy(dtype=float),
            )
        cache[key] = by_day
        return by_day
    except Exception:
        cache[key] = None
        return None


def _check_intraday_1h_atr_stop(
    panel: MarketPanel,
    open_pos: dict,
    exec_dt: pd.Timestamp,
    atr_val: float,
    atr_mult: float,
    custom_hourly_root: Optional[str] = None,
) -> Optional[float]:
    """
    Replay the 24 closed 1H candles of `exec_dt` chronologically to check an exchange Stop-Market
    trailing ATR stop. Updates `open_pos['peak']` / `open_pos['trough']` conservatively (checks
    stop BEFORE updating favorable excursion on the same 1H bar).
    Returns the exact fill price if triggered on `exec_dt`, else None.
    """
    if pd.isna(atr_val) or atr_val <= 0:
        return None
    by_day = _get_symbol_1h_bars_by_day(panel, open_pos["symbol"], custom_hourly_root=custom_hourly_root)
    if not by_day:
        return None
    day_bars = by_day.get(exec_dt.strftime("%Y-%m-%d"))
    if day_bars is None:
        return None

    opens, highs, lows, _ = day_bars
    side = open_pos["side"]
    band = float(atr_mult) * float(atr_val)

    for k in range(len(opens)):
        o_k, h_k, l_k = opens[k], highs[k], lows[k]
        if not (np.isfinite(o_k) and np.isfinite(h_k) and np.isfinite(l_k)):
            continue
        if side == "short":
            stop_px = open_pos["trough"] + band
            if h_k >= stop_px:
                return float(max(o_k, stop_px))
            if l_k < open_pos["trough"]:
                open_pos["trough"] = float(l_k)
        else:
            stop_px = open_pos["peak"] - band
            if l_k <= stop_px:
                return float(min(o_k, stop_px))
            if h_k > open_pos["peak"]:
                open_pos["peak"] = float(h_k)
    return None


def resolve_common_eval_dates(
    panel: MarketPanel,
    start_date: str,
    end_date: Optional[str] = None,
    required_warmup_bars: int = 150,
) -> Tuple[pd.DatetimeIndex, pd.Timestamp, bool]:
    """
    Determine the exact evaluation dates `[effective_start, end_date]` ensuring at least
    `required_warmup_bars` exist in `panel.dates` BEFORE the first signal candle.

    Returns:
        eval_exec_dates: execution dates `dt` (each paired with `prev_dt = panel.dates[idx - 1]`)
        effective_start: first execution date evaluated
        warmup_shifted: True if `start_date` had to be pushed forward due to limited early CSV history
    """
    dates = panel.dates
    req_start = pd.Timestamp(start_date)
    req_end = pd.Timestamp(end_date) if end_date else dates[-1]

    min_exec_idx = min(len(dates) - 1, max(1, int(required_warmup_bars)))
    min_safe_start = dates[min_exec_idx]

    warmup_shifted = req_start < min_safe_start
    effective_start = max(req_start, min_safe_start)

    eval_dates = dates[(dates >= effective_start) & (dates <= req_end)]
    return eval_dates, effective_start, warmup_shifted


def build_point_in_time_universes(
    panel: MarketPanel,
    signal_dates: pd.DatetimeIndex,
    top_n: int = 20,
    require_btc_pair: bool = True,
) -> Tuple[Dict[pd.Timestamp, Tuple[List[str], str]], dict]:
    """
    For each signal date `d` (closed candle `d`, observable at `d+1 00:05 UTC`):
    - If `d` is present in `panel.daily_universe`, use the archived snapshot (filtered to
      non-stablecoins with a genuinely fresh bar on `d`, capped to `top_n`).
    - Otherwise reconstruct the top-`top_n` active altcoins by 30-day rolling mean of
      comparable USDT quote volume known at `d` (`[d-29 .. d]`).
    - Also counts calendar days missing from the BTC series inside `[min(signal_dates), max(signal_dates)]`.

    Returns:
        universe_by_date: `{d: (active_symbols_list, source_str)}` where `source_str` is
                          `"archived"`, `"reconstructed"`, or `"missing"`.
        quality_summary: dict with counts & proportions (%) of archived, reconstructed, missing days.
    """
    if len(signal_dates) == 0:
        return {}, {
            "total_calendar_days": 0,
            "archived_days": 0,
            "reconstructed_days": 0,
            "missing_days": 0,
            "archived_pct": 0.0,
            "reconstructed_pct": 0.0,
            "missing_pct": 0.0,
        }

    cache_store = getattr(panel, "_univ_cache", None)
    if cache_store is None:
        cache_store = {}
        setattr(panel, "_univ_cache", cache_store)
    cache_key = (
        signal_dates[0],
        signal_dates[-1],
        len(signal_dates),
        int(top_n),
        bool(require_btc_pair),
        len(panel.daily_universe),
    )
    if cache_key in cache_store:
        u_cached, q_cached = cache_store[cache_key]
        return u_cached, dict(q_cached)

    # Pre-compute 30-day rolling USDT quote volume up to and including closed candle `d`
    alt_cols = [
        c for c in panel.usdt_quote_vol.columns
        if c != "BTCUSDT" and not dfetch._is_excluded(c)
    ]
    rolling_usdt_vol = panel.usdt_quote_vol[alt_cols].rolling(30, min_periods=5).mean()

    universe_by_date = {}
    n_archived = 0
    n_reconstructed = 0
    n_missing_active = 0

    for d in signal_dates:
        d_str = d.strftime("%Y-%m-%d")
        fresh_u_row = panel.fresh_usdt.loc[d]
        fresh_b_row = panel.fresh_btc.loc[d] if not panel.fresh_btc.empty else pd.Series(dtype=bool)

        def _is_tradable_on_d(usdt_sym: str) -> bool:
            if usdt_sym == "BTCUSDT" or dfetch._is_excluded(usdt_sym):
                return False
            if usdt_sym not in fresh_u_row.index or not bool(fresh_u_row[usdt_sym]):
                return False
            if require_btc_pair:
                bsym = usdt_sym[:-4] + "BTC"
                if bsym not in fresh_b_row.index or not bool(fresh_b_row[bsym]):
                    return False
            return True

        if d_str in panel.daily_universe:
            snap_obj = panel.daily_universe[d_str]
            snap_syms = snap_obj.get("usdt_symbols", [])
            snap_src = snap_obj.get("source", "archived")
            valid_snap = [s for s in snap_syms if _is_tradable_on_d(s)]
            if top_n and top_n > 0:
                if len(valid_snap) < int(top_n) and snap_src == "vision_zero_survivorship":
                    # Extend Vision snapshot up to requested `top_n` using exact 30d rolling USDT quote volume across all 695 pairs
                    vol_row = rolling_usdt_vol.loc[d]
                    seen = set(valid_snap)
                    extra_cands = [
                        s for s in alt_cols
                        if s not in seen and _is_tradable_on_d(s) and pd.notna(vol_row.get(s)) and vol_row[s] > 0
                    ]
                    if extra_cands:
                        ranked_ext = vol_row[extra_cands].sort_values(ascending=False)
                        valid_snap = valid_snap + ranked_ext.head(int(top_n) - len(valid_snap)).index.tolist()
                elif len(valid_snap) < int(top_n) and len(snap_syms) < int(top_n):
                    # When live archive stored Top-20 and caller tests Top-30/40/50, append remaining active coins by 30d USDT vol
                    vol_row = rolling_usdt_vol.loc[d]
                    seen = set(valid_snap)
                    extra_cands = [
                        s for s in alt_cols
                        if s not in seen and _is_tradable_on_d(s) and pd.notna(vol_row.get(s)) and vol_row[s] > 0
                    ]
                    if extra_cands:
                        ranked_ext = vol_row[extra_cands].sort_values(ascending=False)
                        valid_snap = valid_snap + ranked_ext.head(int(top_n) - len(valid_snap)).index.tolist()
                valid_snap = valid_snap[: int(top_n)]
            if valid_snap:
                if snap_src == "vision_zero_survivorship":
                    universe_by_date[d] = (valid_snap, "vision_reconstructed")
                    n_reconstructed += 1
                else:
                    universe_by_date[d] = (valid_snap, "archived")
                    n_archived += 1
                continue

        # Reconstruct using comparable 30-day rolling USDT quote volume
        vol_row = rolling_usdt_vol.loc[d]
        candidates = [s for s in alt_cols if _is_tradable_on_d(s) and pd.notna(vol_row.get(s)) and vol_row[s] > 0]
        if candidates:
            ranked = vol_row[candidates].sort_values(ascending=False)
            top_syms = ranked.head(int(top_n)).index.tolist() if (top_n and top_n > 0) else ranked.index.tolist()
            universe_by_date[d] = (top_syms, "reconstructed")
            n_reconstructed += 1
        else:
            universe_by_date[d] = ([], "missing")
            n_missing_active += 1

    # Also account for missing calendar days in BTC index within [signal_dates[0], signal_dates[-1]]
    full_calendar = pd.date_range(signal_dates.min(), signal_dates.max(), freq="D")
    calendar_gaps = int(len(full_calendar) - len(signal_dates))
    total_days = max(1, len(full_calendar))
    total_missing = calendar_gaps + n_missing_active

    quality = {
        "eval_signal_start": signal_dates.min().strftime("%Y-%m-%d"),
        "eval_signal_end": signal_dates.max().strftime("%Y-%m-%d"),
        "total_calendar_days": int(len(full_calendar)),
        "archived_days": int(n_archived),
        "reconstructed_days": int(n_reconstructed),
        "missing_days": int(total_missing),
        "calendar_gap_days": int(calendar_gaps),
        "archived_pct": round(100.0 * n_archived / total_days, 2),
        "reconstructed_pct": round(100.0 * n_reconstructed / total_days, 2),
        "missing_pct": round(100.0 * total_missing / total_days, 2),
    }
    cache_store[cache_key] = (universe_by_date, dict(quality))
    return universe_by_date, quality


def _modeled_entry_price(
    side: str,
    open_px: float,
    high_px: float,
    low_px: float,
    exec_delay_mode: str,
    delay_bps: float,
) -> Tuple[float, float]:
    """
    Model the achievable entry price at 00:05 UTC on day `d+1` from daily OHLC bars,
    returning `(entry_price_before_fees_slip, delay_penalty_bps)`.

    - `open_00h00`: uses `Open(d+1)` (00:00 UTC), 0 bps extra delay penalty.
    - `fixed_delay_bps`: applies an adverse `delay_bps` shift from `Open(d+1)`.
    - `diffusive_5m`: under intraday diffusion, 5 minutes out of 1440 minutes represents
      `sqrt(5/1440) ≈ 5.89%` of the adverse intraday excursion (`High - Open` for Long,
      `Open - Low` for Short).
    """
    if pd.isna(open_px) or open_px <= 0:
        return np.nan, 0.0

    if exec_delay_mode == "open_00h00":
        return float(open_px), 0.0

    if exec_delay_mode == "fixed_delay_bps":
        pen = max(0.0, float(delay_bps)) / 10000.0
        px = open_px * (1.0 + pen) if side == "long" else open_px * max(1e-6, 1.0 - pen)
        return float(px), float(delay_bps)

    # Default: diffusive_5m
    h = float(high_px) if pd.notna(high_px) and high_px >= open_px else float(open_px)
    l = float(low_px) if pd.notna(low_px) and 0 < low_px <= open_px else float(open_px)
    if side == "long":
        px = float(open_px) + DIFFUSIVE_5MIN_FRAC * (h - float(open_px))
        pen_bps = (px / float(open_px) - 1.0) * 10000.0
    else:
        px = max(1e-12, float(open_px) - DIFFUSIVE_5MIN_FRAC * (float(open_px) - l))
        pen_bps = (1.0 - px / float(open_px)) * 10000.0
    return float(px), float(pen_bps)


def _signed_net_return(
    side: str,
    entry_px: float,
    exit_px: float,
    one_way_cost_frac: float,
) -> float:
    """
    Signed net percentage return (as decimal, e.g. 0.05 = +5%) after entry & exit costs
    (fees + slippage on both legs; `entry_px` already incorporates the 00:05 delay adjustment).
    """
    if pd.isna(entry_px) or pd.isna(exit_px) or entry_px <= 0 or exit_px <= 0:
        return np.nan
    if side == "long":
        eff_in = entry_px * (1.0 + one_way_cost_frac)
        eff_out = exit_px * max(1e-6, 1.0 - one_way_cost_frac)
        return (eff_out / eff_in) - 1.0
    else:
        eff_in = entry_px * max(1e-6, 1.0 - one_way_cost_frac)
        eff_out = exit_px * (1.0 + one_way_cost_frac)
        return (eff_in - eff_out) / eff_in


def _last_valid_close_up_to(panel: MarketPanel, sym: str, start_idx: int, end_idx: int) -> float:
    """
    Return close at `end_idx` if fresh, otherwise the last genuinely fresh close in `[start_idx, end_idx]`.
    Prevents inventing fictitious returns on stale/delisted prices while properly capturing any crash prior to delisting.
    """
    end_i = min(len(panel.dates) - 1, end_idx)
    if sym not in panel.usdt_close.columns:
        return np.nan
    dt_end = panel.dates[end_i]
    if bool(panel.fresh_usdt.at[dt_end, sym]):
        return float(panel.usdt_close.at[dt_end, sym])
    sub_fresh = panel.fresh_usdt[sym].iloc[start_idx : end_i + 1]
    valid_dates = sub_fresh[sub_fresh].index
    if len(valid_dates) == 0:
        return np.nan
    return float(panel.usdt_close.at[valid_dates[-1], sym])


def _consecutive_true(df_or_s, n: int):
    n = max(1, int(n))
    if n == 1:
        return df_or_s.fillna(False).astype(bool)
    return df_or_s.fillna(False).astype(int).rolling(n, min_periods=n).sum() == n


def _precompute_indicators_for_config(panel: MarketPanel, cfg: StrategyConfig) -> dict:
    """Compute all indicator series/DataFrames over the full pre-loaded panel history."""
    usdt_close_ff1 = panel.usdt_close.ffill(limit=1)
    alt_btc_ff1 = panel.alt_btc_close.ffill(limit=1) if not panel.alt_btc_close.empty else pd.DataFrame(index=panel.dates)

    btc_close = usdt_close_ff1["BTCUSDT"]
    btc_qvol = panel.usdt_quote_vol["BTCUSDT"]

    min_roll = min(30, max(10, int(cfg.roll_lookback) // 2))
    min_skew = min(30, max(10, int(cfg.skew_window) // 2))

    btc_ret = btc_close.pct_change(int(cfg.btc_ret_window))
    btc_median = btc_ret.rolling(int(cfg.roll_lookback), min_periods=min_roll).median()
    btc_std = btc_ret.rolling(int(cfg.roll_lookback), min_periods=min_roll).std()
    btc_skew = btc_ret.rolling(int(cfg.skew_window), min_periods=min_skew).skew()

    btc_sma = btc_close.rolling(int(cfg.sma_period), min_periods=int(cfg.sma_period)).mean()
    fast_p = max(5, int(cfg.sma_period) // 3)
    btc_sma_fast = btc_close.rolling(fast_p, min_periods=fast_p).mean()
    btc_above_confirm = _consecutive_true(btc_close > btc_sma, cfg.effective_btc_confirm())
    btc_below_confirm = _consecutive_true(btc_close < btc_sma, cfg.effective_btc_confirm())
    btc_dual_above = _consecutive_true(btc_sma_fast > btc_sma, cfg.effective_btc_confirm())
    btc_dual_below = _consecutive_true(btc_sma_fast < btc_sma, cfg.effective_btc_confirm())
    # Strict 3-State Regime (BULL / NEUTRAL-CASH / BEAR): avoids whipsaw chops in sideways markets
    btc_regime_bull = _consecutive_true((btc_close > btc_sma) & (btc_sma_fast > btc_sma), cfg.effective_btc_confirm())
    btc_regime_bear = _consecutive_true((btc_close < btc_sma) & (btc_sma_fast < btc_sma), cfg.effective_btc_confirm())
    btc_exit_bull = _consecutive_true((btc_close < btc_sma) | (btc_sma_fast < btc_sma), cfg.btc_exit_confirm_days)
    btc_exit_bear = _consecutive_true((btc_close > btc_sma) | (btc_sma_fast > btc_sma), cfg.btc_exit_confirm_days)

    # Multi-Horizon CTA Consensus (Fast / Medium / Slow SMA agreement -> scaled exposure 0.0 / 0.5 / 1.0)
    mh_f = max(5, int(cfg.mh_fast_sma))
    mh_m = max(mh_f + 5, int(cfg.mh_med_sma))
    mh_s = max(mh_m + 5, int(cfg.mh_slow_sma))
    sma_mh_f = btc_close.rolling(mh_f, min_periods=mh_f).mean()
    sma_mh_m = btc_close.rolling(mh_m, min_periods=mh_m).mean()
    sma_mh_s = btc_close.rolling(mh_s, min_periods=mh_s).mean()
    ab_f = (btc_close > sma_mh_f).fillna(False)
    ab_m = (btc_close > sma_mh_m).fillna(False)
    ab_s = (btc_close > sma_mh_s).fillna(False)
    valid_mh = sma_mh_s.notna()
    bull_votes = (ab_f.astype(int) + ab_m.astype(int) + ab_s.astype(int)).where(valid_mh, 0)
    bear_votes = ((~ab_f).astype(int) + (~ab_m).astype(int) + (~ab_s).astype(int)).where(valid_mh, 0)

    c_in = cfg.effective_btc_confirm()
    mh_bull_3 = _consecutive_true(bull_votes == 3, c_in)
    mh_bear_3 = _consecutive_true(bear_votes == 3, c_in)
    if cfg.mh_require_all_three:
        mh_bull_2 = pd.Series(False, index=panel.dates)
        mh_bear_2 = pd.Series(False, index=panel.dates)
    else:
        b2_cond = (bull_votes >= 2) & (ab_s if cfg.mh_secular_gate else True)
        s2_cond = (bear_votes >= 2) & ((~ab_s) if cfg.mh_secular_gate else True)
        mh_bull_2 = _consecutive_true(b2_cond, c_in)
        mh_bear_2 = _consecutive_true(s2_cond, c_in)

    mh_bull_scale = pd.Series(0.0, index=panel.dates)
    mh_bull_scale = mh_bull_scale.where(~mh_bull_2, 0.5)
    mh_bull_scale = mh_bull_scale.where(~mh_bull_3, 1.0)
    mh_bear_scale = pd.Series(0.0, index=panel.dates)
    mh_bear_scale = mh_bear_scale.where(~mh_bear_2, 0.5)
    mh_bear_scale = mh_bear_scale.where(~mh_bear_3, 1.0)

    mh_exit_bull = _consecutive_true(mh_bull_scale <= 0.0, cfg.btc_exit_confirm_days)
    mh_exit_bear = _consecutive_true(mh_bear_scale <= 0.0, cfg.btc_exit_confirm_days)

    don_w = max(5, int(cfg.donchian_window))
    btc_donchian_low = panel.usdt_low["BTCUSDT"].rolling(don_w, min_periods=don_w).min().shift(1)
    btc_donchian_high = panel.usdt_high["BTCUSDT"].rolling(don_w, min_periods=don_w).max().shift(1)
    btc_donchian_breakdown = (btc_close < btc_donchian_low).fillna(False)
    btc_donchian_breakout = (btc_close > btc_donchian_high).fillna(False)

    btc_above_exit = _consecutive_true(btc_close > btc_sma, cfg.btc_exit_confirm_days)
    btc_below_exit = _consecutive_true(btc_close < btc_sma, cfg.btc_exit_confirm_days)

    vol_sma = btc_qvol.rolling(int(cfg.vol_window), min_periods=max(5, int(cfg.vol_window) // 2)).mean()
    btc_vol_ok = (btc_qvol > vol_sma).fillna(False)

    alt_sma_p = cfg.effective_alt_btc_sma()
    if not alt_btc_ff1.empty:
        alt_btc_sma = alt_btc_ff1.rolling(alt_sma_p, min_periods=alt_sma_p).mean()
        alt_btc_above = _consecutive_true(alt_btc_ff1 > alt_btc_sma, cfg.effective_alt_btc_confirm())
        alt_btc_below = _consecutive_true(alt_btc_ff1 < alt_btc_sma, cfg.effective_alt_btc_confirm())
        alt_btc_dist_sma = (alt_btc_ff1 / alt_btc_sma.where(alt_btc_sma > 0)) - 1.0
        # Consecutive days ALT/BTC > SMA (breakout freshness)
        ab_raw_arr = (alt_btc_ff1 > alt_btc_sma).fillna(False).to_numpy(dtype=np.int32)
        streak_arr = np.zeros_like(ab_raw_arr)
        for r_i in range(len(ab_raw_arr)):
            if r_i == 0:
                streak_arr[r_i] = ab_raw_arr[r_i]
            else:
                streak_arr[r_i] = np.where(ab_raw_arr[r_i] == 1, streak_arr[r_i - 1] + 1, 0)
        alt_btc_streak_above = pd.DataFrame(streak_arr, index=alt_btc_ff1.index, columns=alt_btc_ff1.columns)
        fs_p = cfg.effective_long_fast_exit_sma()
        if fs_p is not None and fs_p > 1:
            alt_btc_sma_fast = alt_btc_ff1.rolling(fs_p, min_periods=fs_p).mean()
            alt_btc_below_fast = _consecutive_true(alt_btc_ff1 < alt_btc_sma_fast, cfg.effective_alt_btc_confirm())
        else:
            alt_btc_below_fast = pd.DataFrame(index=panel.dates)
    else:
        alt_btc_above = pd.DataFrame(index=panel.dates)
        alt_btc_below = pd.DataFrame(index=panel.dates)
        alt_btc_dist_sma = pd.DataFrame(index=panel.dates)
        alt_btc_streak_above = pd.DataFrame(index=panel.dates)
        alt_btc_below_fast = pd.DataFrame(index=panel.dates)

    all_cols = list(usdt_close_ff1.columns)
    alt_cols = [c for c in all_cols if c != "BTCUSDT"]
    rk_w = max(1, int(cfg.alt_rank_window))
    raw_alt_rank = usdt_close_ff1[alt_cols].pct_change(rk_w, fill_method=None)
    daily_ret_all = usdt_close_ff1[all_cols].pct_change(1, fill_method=None).where(panel.fresh_usdt[all_cols])
    daily_ret = daily_ret_all[alt_cols]

    # 30-day Kaufman Efficiency Ratio (trend cleanliness: |P_t - P_{t-30}| / sum(|dP|))
    ker_abs_sum = usdt_close_ff1[alt_cols].diff().abs().rolling(30, min_periods=15).sum()
    alt_ker_30d = (
        (usdt_close_ff1[alt_cols] - usdt_close_ff1[alt_cols].shift(30)).abs()
        / ker_abs_sum.where(ker_abs_sum > 1e-12)
    ).where(panel.fresh_usdt[alt_cols])

    if cfg.alt_rank_mode == "risk_adj":
        rk_vol = daily_ret.rolling(max(5, rk_w), min_periods=max(5, rk_w // 2)).std() * np.sqrt(float(rk_w))
        alt_rank_ret = (raw_alt_rank / rk_vol.where(rk_vol > 1e-6)).where(panel.fresh_usdt[alt_cols])
    else:
        alt_rank_ret = raw_alt_rank.where(panel.fresh_usdt[alt_cols])

    vt_w = max(5, int(cfg.vol_target_window))
    alt_ann_vol = daily_ret_all.rolling(vt_w, min_periods=max(5, vt_w // 2)).std() * np.sqrt(365.0)

    # Optional 3-day rolling annualized funding rate (positive = Longs pay Shorts)
    if panel.funding_daily is not None and not panel.funding_daily.empty:
        funding_3d_ann = panel.funding_daily.rolling(3, min_periods=1).mean() * 365.0
    else:
        funding_3d_ann = pd.DataFrame(index=panel.dates)

    # Optional Futures Sentiment & Open Interest causal rolling z-scores (log-transformed for ratio symmetry)
    sent_w = max(10, int(cfg.sentiment_z_window))
    sent_min = max(7, sent_w // 2)

    def _rolling_log_z(df_in: Optional[pd.DataFrame]) -> pd.DataFrame:
        if df_in is None or df_in.empty:
            return pd.DataFrame(index=panel.dates)
        log_df = np.log(df_in.where(df_in > 0))
        mu = log_df.rolling(sent_w, min_periods=sent_min).mean()
        sd = log_df.rolling(sent_w, min_periods=sent_min).std()
        sd = sd.where(sd > 1e-9)
        return (log_df - mu) / sd

    oi_z = _rolling_log_z(panel.oi_usd_daily)
    if panel.oi_usd_daily is not None and not panel.oi_usd_daily.empty:
        oi_chg_7d = panel.oi_usd_daily.where(panel.oi_usd_daily > 0).pct_change(7, fill_method=None)
    else:
        oi_chg_7d = pd.DataFrame(index=panel.dates)

    whale_ls_z = _rolling_log_z(panel.whale_pos_ls_daily)
    retail_ls_z = _rolling_log_z(panel.retail_acc_ls_daily)

    if (
        panel.whale_pos_ls_daily is not None
        and not panel.whale_pos_ls_daily.empty
        and panel.retail_acc_ls_daily is not None
        and not panel.retail_acc_ls_daily.empty
    ):
        common_wr = sorted(set(panel.whale_pos_ls_daily.columns) & set(panel.retail_acc_ls_daily.columns))
        if common_wr:
            wh_pos = panel.whale_pos_ls_daily[common_wr]
            rt_pos = panel.retail_acc_ls_daily[common_wr]
            ratio_wr = (wh_pos.where(wh_pos > 0) / rt_pos.where(rt_pos > 0)).where((wh_pos > 0) & (rt_pos > 0))
            whale_retail_div_z = _rolling_log_z(ratio_wr)
        else:
            whale_retail_div_z = pd.DataFrame(index=panel.dates)
    else:
        whale_retail_div_z = pd.DataFrame(index=panel.dates)

    # ATR and Daily Swing High/Low (for structural daily-close invalidation) on all USDT pairs including BTCUSDT
    prev_c = usdt_close_ff1[all_cols].shift(1)
    h_df = panel.usdt_high[all_cols]
    l_df = panel.usdt_low[all_cols]
    tr1 = (h_df - l_df).abs()
    tr2 = (h_df - prev_c).abs()
    tr3 = (l_df - prev_c).abs()
    tr = np.maximum(tr1, np.maximum(tr2, tr3))
    alt_atr = tr.rolling(int(cfg.atr_period), min_periods=int(cfg.atr_period)).mean().ffill(limit=1)

    sw_w = max(3, int(cfg.swing_exit_window))
    alt_swing_high = h_df.rolling(sw_w, min_periods=sw_w).max().shift(1)
    alt_swing_low = l_df.rolling(sw_w, min_periods=sw_w).min().shift(1)

    return {
        "btc_close": btc_close,
        "btc_ret": btc_ret,
        "btc_median": btc_median,
        "btc_std": btc_std,
        "btc_skew": btc_skew,
        "btc_sma": btc_sma,
        "btc_above_confirm": btc_above_confirm,
        "btc_below_confirm": btc_below_confirm,
        "btc_dual_above": btc_dual_above,
        "btc_dual_below": btc_dual_below,
        "btc_regime_bull": btc_regime_bull,
        "btc_regime_bear": btc_regime_bear,
        "btc_exit_bull": btc_exit_bull,
        "btc_exit_bear": btc_exit_bear,
        "mh_bull_scale": mh_bull_scale,
        "mh_bear_scale": mh_bear_scale,
        "mh_exit_bull": mh_exit_bull,
        "mh_exit_bear": mh_exit_bear,
        "btc_donchian_breakdown": btc_donchian_breakdown,
        "btc_donchian_breakout": btc_donchian_breakout,
        "btc_above_exit": btc_above_exit,
        "btc_below_exit": btc_below_exit,
        "btc_vol_ok": btc_vol_ok,
        "alt_btc_above": alt_btc_above,
        "alt_btc_below": alt_btc_below,
        "alt_btc_dist_sma": alt_btc_dist_sma,
        "alt_btc_streak_above": alt_btc_streak_above,
        "alt_btc_below_fast": alt_btc_below_fast,
        "alt_ker_30d": alt_ker_30d,
        "alt_rank_ret": alt_rank_ret,
        "daily_ret": daily_ret,
        "alt_ann_vol": alt_ann_vol,
        "funding_3d_ann": funding_3d_ann,
        "oi_z": oi_z,
        "oi_chg_7d": oi_chg_7d,
        "whale_ls_z": whale_ls_z,
        "retail_ls_z": retail_ls_z,
        "whale_retail_div_z": whale_retail_div_z,
        "alt_atr": alt_atr,
        "alt_swing_high": alt_swing_high,
        "alt_swing_low": alt_swing_low,
    }


def run_event_and_portfolio_study(
    panel: MarketPanel,
    cfg: StrategyConfig,
    horizons: Tuple[int, ...] = HORIZONS_DEFAULT,
    forced_eval_dates: Optional[pd.DatetimeIndex] = None,
    compute_ci: bool = True,
) -> dict:
    """
    Execute BOTH:
    1) The pure Event Study across ALL observable signal events (Long & Short separated,
       forward returns at `horizons` compared to BTC same-direction and eligible alt basket),
    2) The Single-Slot Portfolio Backtest (100% capital, 1 position max, no Kelly, no auto-hedge).
    """
    if forced_eval_dates is not None:
        eval_exec_dates = forced_eval_dates
        effective_start = eval_exec_dates[0] if len(eval_exec_dates) > 0 else pd.Timestamp(cfg.start_date)
        warmup_shifted = effective_start > pd.Timestamp(cfg.start_date)
    else:
        eval_exec_dates, effective_start, warmup_shifted = resolve_common_eval_dates(
            panel,
            start_date=cfg.start_date,
            end_date=cfg.end_date,
            required_warmup_bars=cfg.max_warmup_bars(),
        )

    if len(eval_exec_dates) == 0:
        return {
            "config": cfg,
            "events_df": pd.DataFrame(),
            "trades_df": pd.DataFrame(),
            "equity_df": pd.DataFrame(),
            "universe_quality": {},
            "portfolio_stats": {},
            "event_summary": {},
        }

    date_to_idx = {dt: i for i, dt in enumerate(panel.dates)}
    exec_indices = [date_to_idx[dt] for dt in eval_exec_dates if date_to_idx[dt] >= 1]
    signal_dates = pd.DatetimeIndex([panel.dates[idx - 1] for idx in exec_indices])

    universe_by_date, univ_quality = build_point_in_time_universes(
        panel,
        signal_dates=signal_dates,
        top_n=cfg.top_n,
        require_btc_pair=cfg.use_alt_btc_filter,
    )
    univ_quality["effective_eval_start"] = effective_start.strftime("%Y-%m-%d")
    univ_quality["warmup_shifted"] = bool(warmup_shifted)

    ind = _precompute_indicators_for_config(panel, cfg)
    one_way_cost = (float(cfg.fees_bps) + float(cfg.slippage_bps)) / 10000.0

    events_records = []
    trades_records = []

    # Multi-slot portfolio state (equal weight across up to `basket_size` simultaneous positions, no Kelly, no auto-hedge)
    init_cash = 10000.0
    equity_cash = init_cash
    basket_slots = max(1, int(cfg.basket_size))
    open_positions: List[dict] = []
    equity_curve = []

    allowed_sides = []
    if cfg.allow_long:
        allowed_sides.append("long")
    if cfg.allow_short:
        allowed_sides.append("short")
    if not allowed_sides:
        allowed_sides = ["short"]

    def _close_position(open_pos: dict, exit_dt: pd.Timestamp, modeled_exit_px: float, exit_reason: str):
        nonlocal equity_cash
        psym = open_pos["symbol"]
        pside = open_pos["side"]
        price_ret = _signed_net_return(pside, open_pos["modeled_entry_px"], modeled_exit_px, one_way_cost)
        if pd.isna(price_ret):
            price_ret = 0.0
        fund_usd = float(open_pos.get("funding_pnl_usd", 0.0))
        returned_cash = max(0.0, open_pos["notional"] * (1.0 + price_ret) + fund_usd)
        pnl_usd = returned_cash - open_pos["notional"]
        total_net_ret = pnl_usd / max(1e-9, open_pos["notional"])
        equity_cash += returned_cash

        btc_in = float(panel.usdt_open.at[open_pos["entry_dt"], "BTCUSDT"])
        btc_out = float(panel.usdt_open.at[exit_dt, "BTCUSDT"]) if exit_dt in panel.usdt_open.index else float(panel.usdt_close.at[exit_dt, "BTCUSDT"])
        btc_same_ret = _signed_net_return(pside, btc_in, btc_out, one_way_cost)
        port_impact_pct = (pnl_usd / max(1e-9, open_pos["portfolio_equity_at_entry"])) * 100.0

        trades_records.append({
            "event_id": open_pos["event_id"],
            "symbol": psym,
            "side": pside,
            "signal_date": open_pos["signal_dt"].strftime("%Y-%m-%d"),
            "entry_date": open_pos["entry_dt"].strftime("%Y-%m-%d"),
            "exit_date": exit_dt.strftime("%Y-%m-%d"),
            "holding_days": int((exit_dt - open_pos["entry_dt"]).days),
            "open_00h00_entry": round(open_pos["raw_entry_px"], 6),
            "modeled_00h05_entry": round(open_pos["modeled_entry_px"], 6),
            "modeled_00h05_exit": round(modeled_exit_px, 6) if pd.notna(modeled_exit_px) else np.nan,
            "net_return_pct": round(total_net_ret * 100.0, 4),
            "funding_pnl_usd": round(fund_usd, 2),
            "portfolio_impact_pct": round(port_impact_pct, 4),
            "notional_usd": round(open_pos["notional"], 2),
            "btc_same_dir_net_pct": round(btc_same_ret * 100.0, 4) if pd.notna(btc_same_ret) else np.nan,
            "pnl_usd": round(pnl_usd, 2),
            "equity_after": round(equity_cash, 2),
            "exit_reason": exit_reason,
            "universe_source": open_pos["univ_source"],
        })
        if open_pos["event_id"] is not None and open_pos["event_id"] < len(events_records):
            prev_tr = events_records[open_pos["event_id"]].get("portfolio_trade_net_pct")
            if pd.isna(prev_tr):
                events_records[open_pos["event_id"]]["portfolio_trade_net_pct"] = round(total_net_ret * 100.0, 4)
            else:
                events_records[open_pos["event_id"]]["portfolio_trade_net_pct"] = round(0.5 * (prev_tr + total_net_ret * 100.0), 4)
            events_records[open_pos["event_id"]]["portfolio_exit_date"] = exit_dt.strftime("%Y-%m-%d")
            events_records[open_pos["event_id"]]["portfolio_exit_reason"] = exit_reason

    has_hourly_root = bool(cfg.use_hourly_stops and (cfg.hourly_data_root or panel.hourly_data_dir))
    has_funding_df = bool(cfg.use_funding_pnl and panel.funding_daily is not None and not panel.funding_daily.empty)

    for exec_idx in exec_indices:
        exec_dt = panel.dates[exec_idx]
        sig_idx = exec_idx - 1
        sig_dt = panel.dates[sig_idx]
        active_univ, univ_source = universe_by_date.get(sig_dt, ([], "missing"))

        # ── 1. PORTFOLIO DAILY EXIT EVALUATION AT 00:05 UTC (per open position in basket) ──
        still_open = []
        for open_pos in open_positions:
            psym = open_pos["symbol"]
            pside = open_pos["side"]
            fresh_on_sig = bool(panel.fresh_usdt.at[sig_dt, psym]) if psym in panel.fresh_usdt.columns else False
            fresh_on_exec = bool(panel.fresh_usdt.at[exec_dt, psym]) if psym in panel.fresh_usdt.columns else False

            # Accrue previous closed day's real Futures funding cashflow (positive rate = Longs pay Shorts).
            # Unleveraged Longs (<= 1x) can execute on Spot with 0% funding when `spot_long_zero_funding=True`.
            apply_funding_pos = has_funding_df and (pside == "short" or not cfg.spot_long_zero_funding)
            if apply_funding_pos and psym in panel.funding_daily.columns and sig_dt in panel.funding_daily.index:
                fr_d = panel.funding_daily.at[sig_dt, psym]
                if pd.notna(fr_d):
                    sign_f = 1.0 if pside == "short" else -1.0
                    open_pos["funding_pnl_usd"] = open_pos.get("funding_pnl_usd", 0.0) + open_pos["notional"] * sign_f * float(fr_d)

            has_1h_for_sym = has_hourly_root and (_get_symbol_1h_bars_by_day(panel, psym, cfg.hourly_data_root) is not None)

            exit_reason = None
            if not fresh_on_sig or not fresh_on_exec:
                exit_reason = "stale_or_delisted_protection"
            else:
                cur_close = float(panel.usdt_close.at[sig_dt, psym])
                if not has_1h_for_sym:
                    if pside == "long":
                        open_pos["peak"] = max(open_pos["peak"], cur_close)
                    else:
                        open_pos["trough"] = min(open_pos["trough"], cur_close)

                # Basket underperformance/outperformance stop
                if cfg.use_basket_stop and psym in ind["daily_ret"].columns:
                    r_sym = ind["daily_ret"].at[sig_dt, psym]
                    b_cols = [s for s in active_univ if s in ind["daily_ret"].columns]
                    r_bask = ind["daily_ret"].loc[sig_dt, b_cols].mean() if b_cols else ind["daily_ret"].loc[sig_dt].mean()
                    if pd.notna(r_sym) and pd.notna(r_bask):
                        if (pside == "long" and r_sym < r_bask) or (pside == "short" and r_sym > r_bask):
                            open_pos["streak"] += 1
                        else:
                            open_pos["streak"] = 0
                    if open_pos["streak"] >= int(cfg.streak_limit):
                        exit_reason = "basket_underperf_stop"

                # BTC trend / 3-state / multi-horizon / spread regime exit
                is_spread_pos = bool(open_pos.get("is_spread", False))
                if exit_reason is None and is_spread_pos:
                    if cfg.entry_mode == "regime_3state":
                        # Close neutral spread cleanly as soon as a directional BULL or BEAR regime starts
                        if bool(ind["btc_regime_bull"].at[sig_dt]) or bool(ind["btc_regime_bear"].at[sig_dt]):
                            exit_reason = "neutral_spread_regime_exit"
                    # For `always_on_spread`, never exit on BTC directional regime
                elif exit_reason is None and cfg.use_btc_trend_exit:
                    if cfg.entry_mode == "multi_horizon":
                        if pside == "long" and bool(ind["mh_exit_bull"].at[sig_dt]):
                            exit_reason = "btc_regime_exit"
                        elif pside == "short" and bool(ind["mh_exit_bear"].at[sig_dt]):
                            exit_reason = "btc_regime_exit"
                    elif cfg.entry_mode == "regime_3state":
                        if pside == "long" and bool(ind["btc_exit_bull"].at[sig_dt]):
                            exit_reason = "btc_regime_exit"
                        elif pside == "short" and bool(ind["btc_exit_bear"].at[sig_dt]):
                            exit_reason = "btc_regime_exit"
                    else:
                        if pside == "long" and bool(ind["btc_below_exit"].at[sig_dt]):
                            exit_reason = "btc_trend_stop"
                        elif pside == "short" and bool(ind["btc_above_exit"].at[sig_dt]):
                            exit_reason = "btc_trend_stop"

                # Structural daily-close invalidation modes (immune to 1H intraday wicks!)
                if exit_reason is None and cfg.exit_mode in ("catastrophe_plus_regime", "alt_btc_invalidation", "asymmetric_structural"):
                    bsym_pos = psym[:-4] + "BTC"
                    if pside == "short" and bsym_pos in ind["alt_btc_above"].columns and bool(ind["alt_btc_above"].at[sig_dt, bsym_pos]):
                        exit_reason = "alt_btc_invalidation"
                    elif pside == "long" and not is_spread_pos and psym != "BTCUSDT":
                        if (
                            cfg.effective_long_fast_exit_sma() is not None
                            and not ind["alt_btc_below_fast"].empty
                            and bsym_pos in ind["alt_btc_below_fast"].columns
                            and bool(ind["alt_btc_below_fast"].at[sig_dt, bsym_pos])
                        ):
                            exit_reason = "alt_btc_fast_invalidation"
                        elif (
                            cfg.exit_mode != "asymmetric_structural"
                            and bsym_pos in ind["alt_btc_below"].columns
                            and bool(ind["alt_btc_below"].at[sig_dt, bsym_pos])
                        ):
                            exit_reason = "alt_btc_invalidation"

                if exit_reason is None and cfg.exit_mode == "daily_swing_invalidation":
                    if pside == "short" and psym in ind["alt_swing_high"].columns:
                        sh = ind["alt_swing_high"].at[sig_dt, psym]
                        if pd.notna(sh) and cur_close > float(sh):
                            exit_reason = "daily_swing_invalidation"
                    elif pside == "long" and psym in ind["alt_swing_low"].columns:
                        sl = ind["alt_swing_low"].at[sig_dt, psym]
                        if pd.notna(sl) and cur_close < float(sl):
                            exit_reason = "daily_swing_invalidation"

                # Daily ATR trailing stop fallback (used when 1H Parquet bars are unavailable for `psym`)
                eff_atr_mult = (
                    float(cfg.catastrophe_atr_mult)
                    if cfg.exit_mode != "atr_trailing"
                    else float(cfg.atr_mult)
                )
                if exit_reason is None and cfg.use_atr_stop and not has_1h_for_sym and psym in ind["alt_atr"].columns:
                    atr_v = ind["alt_atr"].at[sig_dt, psym]
                    if pd.notna(atr_v) and atr_v > 0:
                        if pside == "long" and cur_close < (open_pos["peak"] - eff_atr_mult * atr_v):
                            exit_reason = "atr_catastrophe_stop" if cfg.exit_mode != "atr_trailing" else "atr_trailing_stop"
                        elif pside == "short" and cur_close > (open_pos["trough"] + eff_atr_mult * atr_v):
                            exit_reason = "atr_catastrophe_stop" if cfg.exit_mode != "atr_trailing" else "atr_trailing_stop"

            if exit_reason is not None:
                if fresh_on_exec:
                    raw_exit_open = float(panel.usdt_open.at[exec_dt, psym])
                    exit_high = float(panel.usdt_high.at[exec_dt, psym])
                    exit_low = float(panel.usdt_low.at[exec_dt, psym])
                    close_side = "short" if pside == "long" else "long"
                    modeled_exit_px, _ = _modeled_entry_price(
                        close_side, raw_exit_open, exit_high, exit_low, cfg.exec_delay_mode, cfg.delay_bps
                    )
                else:
                    modeled_exit_px = _last_valid_close_up_to(panel, psym, open_pos["entry_idx"], sig_idx)
                _close_position(open_pos, exec_dt, modeled_exit_px, exit_reason)
            else:
                still_open.append(open_pos)
        open_positions = still_open

        # ── 2. EVENT DETECTION ON `sig_dt` (observable at `exec_dt 00:05 UTC`) ──
        skip_for_archive_mode = cfg.archived_only and (univ_source != "archived")

        # ── 2a. MARKET-NEUTRAL SPREAD MODE (Always-On OR during regime_3state NEUTRAL days) ──
        is_always_on_spread = (cfg.entry_mode == "always_on_spread")
        is_neutral_spread_day = (
            cfg.entry_mode == "regime_3state"
            and cfg.use_neutral_spread
            and not bool(ind["btc_regime_bull"].at[sig_dt])
            and not bool(ind["btc_regime_bear"].at[sig_dt])
            and not any(not p.get("is_spread", False) for p in open_positions)
        )
        if not skip_for_archive_mode and len(active_univ) > 0 and (is_always_on_spread or is_neutral_spread_day):
            if bool(panel.fresh_usdt.at[sig_dt, "BTCUSDT"]) and bool(panel.fresh_usdt.at[exec_dt, "BTCUSDT"]):
                spread_short_elig = []
                for sym in active_univ:
                    if not bool(panel.fresh_usdt.at[sig_dt, sym]) or not bool(panel.fresh_usdt.at[exec_dt, sym]):
                        continue
                    if cfg.use_alt_btc_filter:
                        bsym = sym[:-4] + "BTC"
                        if bsym not in ind["alt_btc_below"].columns or not bool(ind["alt_btc_below"].at[sig_dt, bsym]):
                            continue
                    if cfg.use_funding_filter and not ind["funding_3d_ann"].empty and sym in ind["funding_3d_ann"].columns:
                        f3_ann = ind["funding_3d_ann"].at[sig_dt, sym]
                        if pd.notna(f3_ann) and float(f3_ann) < float(cfg.min_short_funding_3d_ann):
                            continue
                    rk_val = ind["alt_rank_ret"].at[sig_dt, sym] if sym in ind["alt_rank_ret"].columns else np.nan
                    if cfg.use_alt_ranking and pd.isna(rk_val):
                        continue
                    spread_short_elig.append((sym, float(rk_val) if pd.notna(rk_val) else 0.0))

                if cfg.use_alt_ranking:
                    spread_short_elig.sort(key=lambda x: x[1], reverse=False)
                selected_sp_shorts = [x[0] for x in spread_short_elig[:basket_slots]]

                held_sp_shorts = {p["symbol"] for p in open_positions if p.get("is_spread", False) and p["side"] == "short"}
                has_sp_btc_long = any(p.get("is_spread", False) and p["symbol"] == "BTCUSDT" and p["side"] == "long" for p in open_positions)
                free_sp_short_slots = max(0, basket_slots - len(held_sp_shorts))
                new_sp_shorts = [s for s in selected_sp_shorts if s not in held_sp_shorts][:free_sp_short_slots]

                # Never hold a naked Long BTC spread leg if 0 Short alt legs remain open or eligible
                if not held_sp_shorts and not new_sp_shorts and has_sp_btc_long:
                    kept = []
                    for open_pos in open_positions:
                        if open_pos.get("is_spread", False) and open_pos["symbol"] == "BTCUSDT":
                            bo = float(panel.usdt_open.at[exec_dt, "BTCUSDT"])
                            bh = float(panel.usdt_high.at[exec_dt, "BTCUSDT"])
                            bl = float(panel.usdt_low.at[exec_dt, "BTCUSDT"])
                            ex_px, _ = _modeled_entry_price("short", bo, bh, bl, cfg.exec_delay_mode, cfg.delay_bps)
                            _close_position(open_pos, exec_dt, ex_px, "spread_no_short_leg")
                        else:
                            kept.append(open_pos)
                    open_positions = kept
                    has_sp_btc_long = False

                if (new_sp_shorts or held_sp_shorts) and equity_cash > 1.0:
                    cur_pf_eq = equity_cash + sum(p["notional"] for p in open_positions)
                    leg_budget = 0.5 * float(cfg.neutral_spread_gross) * cur_pf_eq

                    # 1) Open Long Spot BTC leg if not already held (vol-targeted -> auto-beta-balanced vs alts)
                    if not has_sp_btc_long:
                        bo = float(panel.usdt_open.at[exec_dt, "BTCUSDT"])
                        bh = float(panel.usdt_high.at[exec_dt, "BTCUSDT"])
                        bl = float(panel.usdt_low.at[exec_dt, "BTCUSDT"])
                        be, _ = _modeled_entry_price("long", bo, bh, bl, cfg.exec_delay_mode, cfg.delay_bps)
                        if pd.notna(be) and be > 0:
                            btc_alloc = leg_budget
                            if cfg.use_vol_targeting and "BTCUSDT" in ind["alt_ann_vol"].columns and sig_dt in ind["alt_ann_vol"].index:
                                bvol = ind["alt_ann_vol"].at[sig_dt, "BTCUSDT"]
                                if pd.notna(bvol) and float(bvol) > 0.05:
                                    btc_alloc = leg_budget * min(1.0, float(cfg.target_ann_vol) / float(bvol))
                            btc_alloc = min(btc_alloc, equity_cash)
                            if btc_alloc > 1.0:
                                equity_cash -= btc_alloc
                                has_1h_b = has_hourly_root and (_get_symbol_1h_bars_by_day(panel, "BTCUSDT", cfg.hourly_data_root) is not None)
                                c_btc_ex = float(panel.usdt_close.at[exec_dt, "BTCUSDT"])
                                open_positions.append({
                                    "event_id": None,
                                    "symbol": "BTCUSDT",
                                    "side": "long",
                                    "is_spread": True,
                                    "signal_dt": sig_dt,
                                    "entry_dt": exec_dt,
                                    "entry_idx": exec_idx,
                                    "raw_entry_px": bo,
                                    "modeled_entry_px": be,
                                    "notional": btc_alloc,
                                    "funding_pnl_usd": 0.0,
                                    "portfolio_equity_at_entry": max(1.0, cur_pf_eq),
                                    "peak": be if has_1h_b else max(be, c_btc_ex),
                                    "trough": be if has_1h_b else min(be, c_btc_ex),
                                    "streak": 0,
                                    "univ_source": univ_source,
                                })

                    # 2) Open new Short Perp alt legs (up to `basket_slots`, vol-targeted per alt)
                    for psym in new_sp_shorts:
                        so = float(panel.usdt_open.at[exec_dt, psym])
                        sh = float(panel.usdt_high.at[exec_dt, psym])
                        sl = float(panel.usdt_low.at[exec_dt, psym])
                        se, _ = _modeled_entry_price("short", so, sh, sl, cfg.exec_delay_mode, cfg.delay_bps)
                        if pd.isna(se) or se <= 0:
                            continue
                        s_alloc = leg_budget / float(basket_slots)
                        if cfg.use_vol_targeting and psym in ind["alt_ann_vol"].columns and sig_dt in ind["alt_ann_vol"].index:
                            avol = ind["alt_ann_vol"].at[sig_dt, psym]
                            if pd.notna(avol) and float(avol) > 0.05:
                                s_alloc = (leg_budget / float(basket_slots)) * min(1.0, float(cfg.target_ann_vol) / float(avol))
                        s_alloc = min(s_alloc, equity_cash)
                        if s_alloc <= 1.0:
                            continue
                        equity_cash -= s_alloc
                        has_1h_p = has_hourly_root and (_get_symbol_1h_bars_by_day(panel, psym, cfg.hourly_data_root) is not None)
                        c_exec = float(panel.usdt_close.at[exec_dt, psym])
                        open_positions.append({
                            "event_id": None,
                            "symbol": psym,
                            "side": "short",
                            "is_spread": True,
                            "signal_dt": sig_dt,
                            "entry_dt": exec_dt,
                            "entry_idx": exec_idx,
                            "raw_entry_px": so,
                            "modeled_entry_px": se,
                            "notional": s_alloc,
                            "funding_pnl_usd": 0.0,
                            "portfolio_equity_at_entry": max(1.0, cur_pf_eq),
                            "peak": se if has_1h_p else max(se, c_exec),
                            "trough": se if has_1h_p else min(se, c_exec),
                            "streak": 0,
                            "univ_source": univ_source,
                        })

        if not skip_for_archive_mode and len(active_univ) > 0 and not is_always_on_spread:
            btc_r = ind["btc_ret"].at[sig_dt]
            btc_m = ind["btc_median"].at[sig_dt]
            btc_sd = ind["btc_std"].at[sig_dt]
            btc_sk = ind["btc_skew"].at[sig_dt]

            need_move_stats = (cfg.entry_mode == "impulse") and cfg.use_btc_move_filter
            need_skew_stats = cfg.use_skew_filter
            stats_valid = True
            if need_move_stats and (pd.isna(btc_r) or pd.isna(btc_m) or pd.isna(btc_sd)):
                stats_valid = False
            if need_skew_stats and pd.isna(btc_sk):
                stats_valid = False

            if stats_valid:
                vol_pass = bool(ind["btc_vol_ok"].at[sig_dt]) if cfg.use_vol_filter else True

                for candidate_side in allowed_sides:
                    regime_scale = 1.0
                    if candidate_side == "long":
                        skew_pass = (btc_sk > float(cfg.skew_thresh)) if cfg.use_skew_filter else True
                        if cfg.entry_mode == "multi_horizon":
                            move_pass = True
                            regime_scale = float(ind["mh_bull_scale"].at[sig_dt])
                            trend_pass = regime_scale > 0.0
                        elif cfg.entry_mode == "donchian":
                            move_pass = bool(ind["btc_donchian_breakout"].at[sig_dt])
                            trend_pass = bool(ind["btc_above_confirm"].at[sig_dt]) if cfg.use_btc_trend_filter else True
                        elif cfg.entry_mode == "dual_sma":
                            move_pass = True
                            trend_pass = bool(ind["btc_dual_above"].at[sig_dt])
                        elif cfg.entry_mode == "regime_3state":
                            move_pass = True
                            trend_pass = bool(ind["btc_regime_bull"].at[sig_dt])
                        else:
                            move_pass = (btc_r > (btc_m + float(cfg.std_mult) * btc_sd)) if cfg.use_btc_move_filter else True
                            trend_pass = bool(ind["btc_above_confirm"].at[sig_dt]) if cfg.use_btc_trend_filter else True
                    else:
                        skew_pass = (btc_sk < -float(cfg.skew_thresh)) if cfg.use_skew_filter else True
                        if cfg.entry_mode == "multi_horizon":
                            move_pass = True
                            regime_scale = float(ind["mh_bear_scale"].at[sig_dt])
                            trend_pass = regime_scale > 0.0
                        elif cfg.entry_mode == "donchian":
                            move_pass = bool(ind["btc_donchian_breakdown"].at[sig_dt])
                            trend_pass = bool(ind["btc_below_confirm"].at[sig_dt]) if cfg.use_btc_trend_filter else True
                        elif cfg.entry_mode == "dual_sma":
                            move_pass = True
                            trend_pass = bool(ind["btc_dual_below"].at[sig_dt])
                        elif cfg.entry_mode == "regime_3state":
                            move_pass = True
                            trend_pass = bool(ind["btc_regime_bear"].at[sig_dt])
                        else:
                            move_pass = (btc_r < (btc_m - float(cfg.std_mult) * btc_sd)) if cfg.use_btc_move_filter else True
                            trend_pass = bool(ind["btc_below_confirm"].at[sig_dt]) if cfg.use_btc_trend_filter else True

                    if not (vol_pass and skew_pass and move_pass and trend_pass):
                        continue

                    # Optional BTC market-wide leverage overheating gate (pause alt Longs before BTC liquidation flushes)
                    if cfg.use_btc_leverage_gate and candidate_side == "long":
                        btc_oi_val = ind["oi_z"].at[sig_dt, "BTCUSDT"] if ("BTCUSDT" in ind["oi_z"].columns and sig_dt in ind["oi_z"].index) else np.nan
                        btc_f_val = ind["funding_3d_ann"].at[sig_dt, "BTCUSDT"] if ("BTCUSDT" in ind["funding_3d_ann"].columns and sig_dt in ind["funding_3d_ann"].index) else np.nan
                        if (
                            pd.notna(btc_oi_val)
                            and pd.notna(btc_f_val)
                            and float(btc_oi_val) > float(cfg.btc_oi_crowding_z)
                            and float(btc_f_val) > float(cfg.btc_max_long_funding_3d_ann)
                        ):
                            continue

                    is_btc_only_long = bool(cfg.long_btc_only and candidate_side == "long")
                    is_hybrid_long = bool(
                        candidate_side == "long"
                        and not is_btc_only_long
                        and 0.0 < float(cfg.long_btc_core_weight) < 1.0
                    )

                    # Hybrid BULL mode: open Core Spot BTC sleeve first before evaluating Satellite Long Alts
                    if is_hybrid_long and equity_cash > 1.0:
                        has_core_btc = any(p["symbol"] == "BTCUSDT" and p["side"] == "long" for p in open_positions)
                        if not has_core_btc and bool(panel.fresh_usdt.at[sig_dt, "BTCUSDT"]) and bool(panel.fresh_usdt.at[exec_dt, "BTCUSDT"]):
                            bo_b = float(panel.usdt_open.at[exec_dt, "BTCUSDT"])
                            bh_b = float(panel.usdt_high.at[exec_dt, "BTCUSDT"])
                            bl_b = float(panel.usdt_low.at[exec_dt, "BTCUSDT"])
                            be_b, _ = _modeled_entry_price("long", bo_b, bh_b, bl_b, cfg.exec_delay_mode, cfg.delay_bps)
                            if pd.notna(be_b) and be_b > 0:
                                cur_pf_eq_h = equity_cash + sum(p["notional"] for p in open_positions)
                                core_budget = cur_pf_eq_h * float(cfg.long_btc_core_weight) * regime_scale
                                if cfg.use_vol_targeting and "BTCUSDT" in ind["alt_ann_vol"].columns and sig_dt in ind["alt_ann_vol"].index:
                                    bvol_h = ind["alt_ann_vol"].at[sig_dt, "BTCUSDT"]
                                    if pd.notna(bvol_h) and float(bvol_h) > 0.05:
                                        core_budget *= min(1.0, float(cfg.target_ann_vol) / float(bvol_h))
                                core_alloc = min(core_budget, equity_cash)
                                if core_alloc > 1.0:
                                    equity_cash -= core_alloc
                                    has_1h_b = has_hourly_root and (_get_symbol_1h_bars_by_day(panel, "BTCUSDT", cfg.hourly_data_root) is not None)
                                    c_btc_ex = float(panel.usdt_close.at[exec_dt, "BTCUSDT"])
                                    open_positions.append({
                                        "event_id": None,
                                        "symbol": "BTCUSDT",
                                        "side": "long",
                                        "signal_dt": sig_dt,
                                        "entry_dt": exec_dt,
                                        "entry_idx": exec_idx,
                                        "raw_entry_px": bo_b,
                                        "modeled_entry_px": be_b,
                                        "notional": core_alloc,
                                        "funding_pnl_usd": 0.0,
                                        "portfolio_equity_at_entry": max(1.0, cur_pf_eq_h),
                                        "peak": be_b if has_1h_b else max(be_b, c_btc_ex),
                                        "trough": be_b if has_1h_b else min(be_b, c_btc_ex),
                                        "streak": 0,
                                        "univ_source": univ_source,
                                    })

                    # Optional Long Altseason anti-euphoria breadth cap (% of Top-20 with ALT/BTC > SMA)
                    if candidate_side == "long" and not is_btc_only_long and cfg.long_max_breadth is not None and not ind["alt_btc_above"].empty:
                        n_above_b = sum(
                            1 for s_b in active_univ
                            if (s_b[:-4] + "BTC") in ind["alt_btc_above"].columns and bool(ind["alt_btc_above"].at[sig_dt, s_b[:-4] + "BTC"])
                        )
                        breadth_val = n_above_b / max(1, len(active_univ))
                        if breadth_val > float(cfg.long_max_breadth):
                            continue

                    eligible = []
                    if is_btc_only_long:
                        if bool(panel.fresh_usdt.at[sig_dt, "BTCUSDT"]) and bool(panel.fresh_usdt.at[exec_dt, "BTCUSDT"]):
                            eligible.append(("BTCUSDT", float(btc_r) if pd.notna(btc_r) else 0.0))
                    else:
                        for sym in active_univ:
                            if not bool(panel.fresh_usdt.at[sig_dt, sym]) or not bool(panel.fresh_usdt.at[exec_dt, sym]):
                                continue
                            bsym = sym[:-4] + "BTC"
                            if cfg.use_alt_btc_filter:
                                if candidate_side == "long":
                                    if bsym not in ind["alt_btc_above"].columns or not bool(ind["alt_btc_above"].at[sig_dt, bsym]):
                                        continue
                                else:
                                    if bsym not in ind["alt_btc_below"].columns or not bool(ind["alt_btc_below"].at[sig_dt, bsym]):
                                        continue

                            # Optional Long Altcoin quality / anti-FOMO filters
                            if candidate_side == "long":
                                if cfg.long_max_breakout_age is not None and bsym in ind["alt_btc_streak_above"].columns:
                                    st_age = ind["alt_btc_streak_above"].at[sig_dt, bsym]
                                    if pd.notna(st_age) and int(st_age) > int(cfg.long_max_breakout_age):
                                        continue
                                if cfg.long_max_alt_btc_ext is not None and bsym in ind["alt_btc_dist_sma"].columns:
                                    ab_ext = ind["alt_btc_dist_sma"].at[sig_dt, bsym]
                                    if pd.notna(ab_ext) and float(ab_ext) > float(cfg.long_max_alt_btc_ext):
                                        continue
                                if cfg.long_min_ker_30d is not None and sym in ind["alt_ker_30d"].columns:
                                    ker_v = ind["alt_ker_30d"].at[sig_dt, sym]
                                    if pd.isna(ker_v) or float(ker_v) < float(cfg.long_min_ker_30d):
                                        continue

                            # Funding Rate filters (Shorts: avoid crowded negative funding; Longs: avoid crowded positive funding bleed)
                            f3_ann = (
                                ind["funding_3d_ann"].at[sig_dt, sym]
                                if (not ind["funding_3d_ann"].empty and sym in ind["funding_3d_ann"].columns and sig_dt in ind["funding_3d_ann"].index)
                                else np.nan
                            )
                            if cfg.use_funding_filter and candidate_side == "short":
                                if pd.notna(f3_ann) and float(f3_ann) < float(cfg.min_short_funding_3d_ann):
                                    continue
                            if cfg.use_long_funding_filter and candidate_side == "long":
                                if pd.notna(f3_ann) and float(f3_ann) > float(cfg.max_long_funding_3d_ann):
                                    continue

                            # Hypothesis A: Retail Contrarian / FOMO filter
                            if cfg.use_retail_contrarian_filter and not ind["retail_ls_z"].empty and sym in ind["retail_ls_z"].columns:
                                rz = ind["retail_ls_z"].at[sig_dt, sym]
                                if pd.notna(rz):
                                    if candidate_side == "long" and float(rz) > float(cfg.retail_crowding_z):
                                        continue
                                    if candidate_side == "short" and float(rz) < -float(cfg.retail_crowding_z):
                                        continue

                            # Hypothesis B: Follow Whales (Top-Trader position L/S ratio z-score)
                            if cfg.use_whale_follow_filter and not ind["whale_ls_z"].empty and sym in ind["whale_ls_z"].columns:
                                wz = ind["whale_ls_z"].at[sig_dt, sym]
                                if pd.notna(wz):
                                    if candidate_side == "long" and float(wz) < float(cfg.whale_follow_z):
                                        continue
                                    if candidate_side == "short" and float(wz) > -float(cfg.whale_follow_z):
                                        continue

                            # Hypothesis C: Whale vs Retail Divergence (Smart Money vs Crowd)
                            if cfg.use_whale_retail_div_filter and not ind["whale_retail_div_z"].empty and sym in ind["whale_retail_div_z"].columns:
                                dz = ind["whale_retail_div_z"].at[sig_dt, sym]
                                if pd.notna(dz):
                                    if candidate_side == "long" and float(dz) < float(cfg.whale_retail_div_z):
                                        continue
                                    if candidate_side == "short" and float(dz) > -float(cfg.whale_retail_div_z):
                                        continue

                            # Hypothesis D1: OI Crowding / Liquidation-Cascade Avoidance (High OI + directional funding crowding)
                            if cfg.use_oi_crowding_filter and not ind["oi_z"].empty and sym in ind["oi_z"].columns:
                                oz = ind["oi_z"].at[sig_dt, sym]
                                if pd.notna(oz) and float(oz) > float(cfg.oi_crowding_z) and pd.notna(f3_ann):
                                    if candidate_side == "long" and float(f3_ann) > 0.10:
                                        continue
                                    if candidate_side == "short" and float(f3_ann) < -0.05:
                                        continue

                            # Hypothesis D2: OI Expansion Trend Confirmation (fresh leverage entering the trend)
                            if cfg.use_oi_expansion_filter and not ind["oi_chg_7d"].empty and sym in ind["oi_chg_7d"].columns:
                                oc7 = ind["oi_chg_7d"].at[sig_dt, sym]
                                if pd.notna(oc7) and float(oc7) < float(cfg.min_oi_chg_7d):
                                    continue

                            rk_val = ind["alt_rank_ret"].at[sig_dt, sym] if sym in ind["alt_rank_ret"].columns else np.nan
                            if cfg.use_alt_ranking and pd.isna(rk_val):
                                continue
                            eligible.append((sym, float(rk_val) if pd.notna(rk_val) else 0.0))

                    if not eligible:
                        continue

                    side_basket_slots = (
                        int(cfg.long_basket_size)
                        if (candidate_side == "long" and not is_btc_only_long and cfg.long_basket_size is not None)
                        else basket_slots
                    )
                    if cfg.use_alt_ranking:
                        eligible.sort(key=lambda x: x[1], reverse=(candidate_side == "long"))
                        selected_items = eligible[:side_basket_slots]
                    else:
                        # Without momentum ranking: select top-K most liquid eligible (active_univ is volume-ranked)
                        selected_items = eligible[:side_basket_slots]

                    selected_syms = [x[0] for x in selected_items]
                    sel_sym = selected_syms[0]
                    sel_rank_ret = float(np.mean([x[1] for x in selected_items]))
                    elig_syms = [x[0] for x in eligible]

                    # Pre-compute modeled entry prices for every eligible basket constituent
                    bask_entries = {}
                    bask_opens = {}
                    bask_delays = {}
                    for bsym in elig_syms:
                        bo = float(panel.usdt_open.at[exec_dt, bsym])
                        bh = float(panel.usdt_high.at[exec_dt, bsym])
                        bl = float(panel.usdt_low.at[exec_dt, bsym])
                        be, bpen = _modeled_entry_price(candidate_side, bo, bh, bl, cfg.exec_delay_mode, cfg.delay_bps)
                        if pd.notna(be) and be > 0:
                            bask_entries[bsym] = be
                            bask_opens[bsym] = bo
                            bask_delays[bsym] = bpen

                    selected_syms = [s for s in selected_syms if s in bask_entries]
                    if not selected_syms:
                        continue
                    sel_sym = selected_syms[0]
                    raw_open = bask_opens[sel_sym]
                    mod_entry = bask_entries[sel_sym]
                    delay_pen_bps = float(np.mean([bask_delays[s] for s in selected_syms]))

                    btc_open_exec = float(panel.usdt_open.at[exec_dt, "BTCUSDT"])
                    btc_high_exec = float(panel.usdt_high.at[exec_dt, "BTCUSDT"])
                    btc_low_exec = float(panel.usdt_low.at[exec_dt, "BTCUSDT"])
                    btc_mod_entry, _ = _modeled_entry_price(
                        candidate_side, btc_open_exec, btc_high_exec, btc_low_exec, cfg.exec_delay_mode, cfg.delay_bps
                    )

                    move_start_idx = max(0, sig_idx - int(cfg.btc_ret_window))
                    move_start_dt = panel.dates[move_start_idx]

                    held_syms = {p["symbol"] for p in open_positions}
                    held_for_slots = (
                        [p for p in open_positions if p["symbol"] != "BTCUSDT"]
                        if is_hybrid_long
                        else open_positions
                    )
                    free_slots = side_basket_slots - len(held_for_slots)
                    picks_for_pf = [s for s in selected_syms if s not in held_syms][:free_slots] if (free_slots > 0 and equity_cash > 1.0) else []
                    took_in_pf = len(picks_for_pf) > 0

                    ev_id = len(events_records)
                    sel_label = ", ".join(selected_syms) if cfg.use_alt_ranking else f"BASKET({len(elig_syms)})"
                    ev_row = {
                        "event_id": ev_id,
                        "side": candidate_side,
                        "btc_move_start": move_start_dt.strftime("%Y-%m-%d"),
                        "signal_candle_date": sig_dt.strftime("%Y-%m-%d"),
                        "observable_at_utc": f"{exec_dt.strftime('%Y-%m-%d')} 00:05 UTC",
                        "entry_date": exec_dt.strftime("%Y-%m-%d"),
                        "universe_source": univ_source,
                        "n_active_universe": len(active_univ),
                        "n_eligible_alts": len(elig_syms),
                        "selected_symbol": sel_label,
                        "traded_symbol": sel_sym,
                        "basket_picked": len(selected_syms),
                        "btc_move_pct": round(float(btc_r) * 100.0, 3) if pd.notna(btc_r) else np.nan,
                        "btc_skew": round(float(btc_sk), 4) if pd.notna(btc_sk) else np.nan,
                        "alt_pre_rank_ret_pct": round(sel_rank_ret * 100.0, 3),
                        "open_00h00_price": round(raw_open, 6),
                        "modeled_00h05_entry": round(mod_entry, 6),
                        "delay_00h05_penalty_bps": round(delay_pen_bps, 2),
                        "roundtrip_fees_slip_bps": round(2.0 * (cfg.fees_bps + cfg.slippage_bps), 2),
                        "took_in_portfolio": bool(took_in_pf),
                        "portfolio_trade_net_pct": np.nan,
                        "portfolio_exit_date": None,
                        "portfolio_exit_reason": None,
                    }

                    # Forward returns at h = 1, 3, 5, 10 trading days after entry
                    for h in horizons:
                        target_idx = exec_idx + int(h) - 1
                        if target_idx >= len(panel.dates):
                            ev_row[f"alt_net_{h}d_pct"] = np.nan
                            ev_row[f"btc_net_{h}d_pct"] = np.nan
                            ev_row[f"basket_net_{h}d_pct"] = np.nan
                            ev_row[f"excess_vs_btc_{h}d_pct"] = np.nan
                            ev_row[f"excess_vs_basket_{h}d_pct"] = np.nan
                            continue

                        btc_out_h = _last_valid_close_up_to(panel, "BTCUSDT", exec_idx, target_idx)
                        btc_ret_h = _signed_net_return(candidate_side, btc_mod_entry, btc_out_h, one_way_cost)

                        bask_rets_h = []
                        sel_rets_h = []
                        sel_set = set(selected_syms)
                        for bsym, b_in in bask_entries.items():
                            b_out = _last_valid_close_up_to(panel, bsym, exec_idx, target_idx)
                            br = _signed_net_return(candidate_side, b_in, b_out, one_way_cost)
                            if pd.notna(br):
                                bask_rets_h.append(br)
                                if bsym in sel_set:
                                    sel_rets_h.append(br)
                        basket_ret_h = float(np.mean(bask_rets_h)) if bask_rets_h else np.nan

                        if cfg.use_alt_ranking:
                            alt_ret_h = float(np.mean(sel_rets_h)) if sel_rets_h else np.nan
                        else:
                            alt_ret_h = basket_ret_h

                        ev_row[f"alt_net_{h}d_pct"] = round(alt_ret_h * 100.0, 4) if pd.notna(alt_ret_h) else np.nan
                        ev_row[f"btc_net_{h}d_pct"] = round(btc_ret_h * 100.0, 4) if pd.notna(btc_ret_h) else np.nan
                        ev_row[f"basket_net_{h}d_pct"] = round(basket_ret_h * 100.0, 4) if pd.notna(basket_ret_h) else np.nan
                        ev_row[f"excess_vs_btc_{h}d_pct"] = (
                            round((alt_ret_h - btc_ret_h) * 100.0, 4)
                            if (pd.notna(alt_ret_h) and pd.notna(btc_ret_h))
                            else np.nan
                        )
                        ev_row[f"excess_vs_basket_{h}d_pct"] = (
                            round((alt_ret_h - basket_ret_h) * 100.0, 4)
                            if (pd.notna(alt_ret_h) and pd.notna(basket_ret_h))
                            else np.nan
                        )

                    events_records.append(ev_row)

                    # Open positions in available basket slots (equal-weight OR inverse-volatility targeting, scaled by multi-horizon consensus)
                    if picks_for_pf:
                        cur_pf_eq = equity_cash + sum(p["notional"] for p in open_positions)
                        sleeve_frac = (1.0 - float(cfg.long_btc_core_weight)) if is_hybrid_long else 1.0
                        eff_slots = 1.0 if is_btc_only_long else float(side_basket_slots)
                        eff_free = 1.0 if is_btc_only_long else float(free_slots)
                        base_slot_budget = min(equity_cash / eff_free, (cur_pf_eq * sleeve_frac / eff_slots) * regime_scale)
                        for psym in picks_for_pf:
                            alloc = base_slot_budget
                            if cfg.use_vol_targeting and psym in ind["alt_ann_vol"].columns and sig_dt in ind["alt_ann_vol"].index:
                                avol = ind["alt_ann_vol"].at[sig_dt, psym]
                                if pd.notna(avol) and float(avol) > 0.05:
                                    scalar = min(1.0, float(cfg.target_ann_vol) / float(avol))
                                    alloc = min(equity_cash, (cur_pf_eq * sleeve_frac / eff_slots) * scalar * regime_scale)
                            if alloc <= 1.0 or alloc > equity_cash + 1e-6:
                                continue
                            alloc = min(alloc, equity_cash)
                            equity_cash -= alloc
                            pe_px = bask_entries[psym]
                            po_px = bask_opens[psym]
                            has_1h_p = has_hourly_root and (_get_symbol_1h_bars_by_day(panel, psym, cfg.hourly_data_root) is not None)
                            c_exec = float(panel.usdt_close.at[exec_dt, psym])
                            open_positions.append({
                                "event_id": ev_id,
                                "symbol": psym,
                                "side": candidate_side,
                                "signal_dt": sig_dt,
                                "entry_dt": exec_dt,
                                "entry_idx": exec_idx,
                                "raw_entry_px": po_px,
                                "modeled_entry_px": pe_px,
                                "notional": alloc,
                                "funding_pnl_usd": 0.0,
                                "portfolio_equity_at_entry": max(1.0, cur_pf_eq),
                                "peak": pe_px if has_1h_p else max(pe_px, c_exec),
                                "trough": pe_px if has_1h_p else min(pe_px, c_exec),
                                "streak": 0,
                                "univ_source": univ_source,
                            })

        # ── 2b. EXACT 1H INTRADAY ATR TRAILING / CATASTROPHE STOP REPLAY ON `exec_dt` ──
        if has_hourly_root and cfg.use_atr_stop and open_positions:
            eff_1h_mult = (
                float(cfg.catastrophe_atr_mult)
                if cfg.exit_mode != "atr_trailing"
                else float(cfg.atr_mult)
            )
            stop_label = "atr_catastrophe_stop_1h" if cfg.exit_mode != "atr_trailing" else "atr_trailing_stop_1h"
            surviving = []
            for open_pos in open_positions:
                psym = open_pos["symbol"]
                atr_v = (
                    ind["alt_atr"].at[sig_dt, psym]
                    if (psym in ind["alt_atr"].columns and sig_dt in ind["alt_atr"].index)
                    else np.nan
                )
                stop_fill = _check_intraday_1h_atr_stop(
                    panel, open_pos, exec_dt, atr_v, eff_1h_mult, custom_hourly_root=cfg.hourly_data_root
                )
                if stop_fill is not None:
                    _close_position(open_pos, exec_dt, stop_fill, stop_label)
                else:
                    surviving.append(open_pos)
            open_positions = surviving

        # ── 3. DAILY MARK-TO-MARKET EQUITY (INCLUDING ACCRUED FUNDING) ──
        mtm_eq = equity_cash
        for open_pos in open_positions:
            psym = open_pos["symbol"]
            mtm_px = _last_valid_close_up_to(panel, psym, open_pos["entry_idx"], exec_idx)
            fund_u = float(open_pos.get("funding_pnl_usd", 0.0))
            if pd.notna(mtm_px) and mtm_px > 0:
                if open_pos["side"] == "long":
                    eff_in = open_pos["modeled_entry_px"] * (1.0 + one_way_cost)
                    mtm_ret = (mtm_px / eff_in) - 1.0
                else:
                    eff_in = open_pos["modeled_entry_px"] * max(1e-6, 1.0 - one_way_cost)
                    mtm_ret = (eff_in - mtm_px) / eff_in
                mtm_eq += max(0.0, open_pos["notional"] * (1.0 + mtm_ret) + fund_u)
            else:
                mtm_eq += max(0.0, open_pos["notional"] + fund_u)

        equity_curve.append({"date": exec_dt, "Momentum_Equity": mtm_eq})

    # Close any still-open positions at end of sample for complete trade accounting
    if open_positions and len(exec_indices) > 0:
        last_idx = exec_indices[-1]
        last_dt = panel.dates[last_idx]
        for open_pos in open_positions:
            last_px = _last_valid_close_up_to(panel, open_pos["symbol"], open_pos["entry_idx"], last_idx)
            _close_position(open_pos, last_dt, last_px, "open_end_of_sample")

    events_df = pd.DataFrame(events_records)
    trades_df = pd.DataFrame(trades_records)
    equity_df = pd.DataFrame(equity_curve).set_index("date") if equity_curve else pd.DataFrame()
    if not equity_df.empty:
        btc_slice = panel.usdt_close.loc[equity_df.index, "BTCUSDT"]
        equity_df["Buy_and_Hold_BTC"] = (btc_slice / btc_slice.iloc[0]) * init_cash

    pf_stats = compute_portfolio_metrics(equity_df, trades_df, init_cash=init_cash)
    ev_summary = summarize_events(events_df, horizons=horizons, compute_ci=compute_ci)

    return {
        "config": cfg,
        "events_df": events_df,
        "trades_df": trades_df,
        "equity_df": equity_df,
        "universe_quality": univ_quality,
        "portfolio_stats": pf_stats,
        "event_summary": ev_summary,
    }


def compute_portfolio_metrics(equity_df: pd.DataFrame, trades_df: pd.DataFrame, init_cash: float = 10000.0) -> dict:
    """Compute portfolio metrics including top-trade concentration (`Ex-Top1 Return`)."""
    if equity_df is None or equity_df.empty:
        return {
            "tot_ret_pct": 0.0,
            "sharpe": 0.0,
            "max_dd_pct": 0.0,
            "win_rate_pct": 0.0,
            "n_trades": 0,
            "n_long_trades": 0,
            "n_short_trades": 0,
            "top1_trade_ret_pct": 0.0,
            "ex_top1_tot_ret_pct": 0.0,
            "top1_pnl_share_pct": 0.0,
        }

    eq = equity_df["Momentum_Equity"].astype(float)
    tot_ret_pct = (float(eq.iloc[-1]) / float(init_cash) - 1.0) * 100.0

    daily_r = eq.pct_change().dropna()
    if len(daily_r) > 2 and float(daily_r.std()) > 1e-12:
        sharpe = float((daily_r.mean() / daily_r.std()) * np.sqrt(365.0))
    else:
        sharpe = 0.0

    running_max = eq.cummax().replace(0, np.nan)
    dd = (1.0 - eq / running_max) * 100.0
    max_dd_pct = float(dd.max()) if not dd.empty and pd.notna(dd.max()) else 0.0

    if trades_df is None or trades_df.empty:
        return {
            "tot_ret_pct": round(tot_ret_pct, 2),
            "sharpe": round(sharpe, 2),
            "max_dd_pct": round(max_dd_pct, 2),
            "win_rate_pct": 0.0,
            "n_trades": 0,
            "n_long_trades": 0,
            "n_short_trades": 0,
            "top1_trade_ret_pct": 0.0,
            "ex_top1_tot_ret_pct": 0.0,
            "top1_pnl_share_pct": 0.0,
        }

    tr_rets = trades_df["net_return_pct"].astype(float) / 100.0
    n_tr = len(tr_rets)
    win_rate = float((tr_rets > 0).mean() * 100.0)
    n_long = int((trades_df["side"] == "long").sum())
    n_short = int((trades_df["side"] == "short").sum())

    if "portfolio_impact_pct" in trades_df.columns and trades_df["portfolio_impact_pct"].notna().any():
        imp = trades_df["portfolio_impact_pct"].astype(float) / 100.0
        best_idx = int(imp.idxmax())
        top1_ret_pct = float(tr_rets.loc[best_idx] * 100.0)
        best_imp = float(imp.loc[best_idx])
        # Exact portfolio return removing the single best trade's weighted contribution
        ex_top1_tot_pct = float((((1.0 + tot_ret_pct / 100.0) / max(1e-6, 1.0 + best_imp)) - 1.0) * 100.0)
    else:
        best_idx = int(tr_rets.idxmax())
        top1_ret_pct = float(tr_rets.loc[best_idx] * 100.0)
        ex_top1_rets = tr_rets.drop(index=best_idx)
        ex_top1_tot_pct = float((np.prod(1.0 + ex_top1_rets.values) - 1.0) * 100.0) if len(ex_top1_rets) > 0 else 0.0

    pos_gains = trades_df.loc[trades_df["pnl_usd"] > 0, "pnl_usd"].sum()
    best_pnl = float(trades_df["pnl_usd"].max())
    top1_share = float(100.0 * best_pnl / pos_gains) if pos_gains > 0 and best_pnl > 0 else 0.0

    return {
        "tot_ret_pct": round(tot_ret_pct, 2),
        "sharpe": round(sharpe, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "win_rate_pct": round(win_rate, 2),
        "n_trades": int(n_tr),
        "n_long_trades": n_long,
        "n_short_trades": n_short,
        "top1_trade_ret_pct": round(top1_ret_pct, 2),
        "ex_top1_tot_ret_pct": round(ex_top1_tot_pct, 2),
        "top1_pnl_share_pct": round(top1_share, 1),
    }


def count_non_overlapping_episodes(entry_dates: pd.Series, horizon_days: int) -> int:
    """Count distinct non-overlapping event episodes separated by at least `horizon_days`."""
    if entry_dates is None or len(entry_dates) == 0:
        return 0
    dts = pd.to_datetime(entry_dates).sort_values().tolist()
    episodes = 0
    last_end = None
    gap = pd.Timedelta(days=max(1, int(horizon_days)))
    for dt in dts:
        if last_end is None or dt >= last_end:
            episodes += 1
            last_end = dt + gap
    return episodes


def overlap_adjusted_ci(
    values: np.ndarray,
    entry_dates: pd.Series,
    horizon_days: int = 5,
    stat: str = "median",
    n_boot: int = 400,
    seed: int = 42,
) -> Tuple[float, float, float, int]:
    """
    Compute point estimate, 95% confidence interval `(ci_low, ci_high)`, and effective
    non-overlapping episode count `n_eff` accounting for overlapping event windows.

    Uses cluster-level block bootstrap (resampling non-overlapping temporal clusters of
    events whose `[t, t + horizon_days)` windows overlap) so clustered daily triggers
    cannot artificially shrink uncertainty!
    """
    mask = np.isfinite(values)
    vals = np.asarray(values, dtype=float)[mask]
    if len(vals) == 0:
        return np.nan, np.nan, np.nan, 0

    dts = pd.to_datetime(pd.Series(entry_dates).iloc[np.where(mask)[0]]).reset_index(drop=True)
    order = np.argsort(dts.values)
    vals = vals[order]
    dts = dts.iloc[order].reset_index(drop=True)

    # Partition events into independent non-overlapping temporal clusters
    clusters = []
    cur_cluster = [vals[0]]
    cluster_end = dts.iloc[0] + pd.Timedelta(days=max(1, int(horizon_days)))

    for k in range(1, len(vals)):
        if dts.iloc[k] < cluster_end:
            cur_cluster.append(vals[k])
            cluster_end = max(cluster_end, dts.iloc[k] + pd.Timedelta(days=max(1, int(horizon_days))))
        else:
            clusters.append(np.asarray(cur_cluster, dtype=float))
            cur_cluster = [vals[k]]
            cluster_end = dts.iloc[k] + pd.Timedelta(days=max(1, int(horizon_days)))
    clusters.append(np.asarray(cur_cluster, dtype=float))

    n_eff = len(clusters)
    fn = np.median if stat == "median" else np.mean
    point = float(fn(vals))

    if n_eff < 3:
        return point, np.nan, np.nan, n_eff

    rng = np.random.default_rng(seed)
    boot_stats = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        chosen_idx = rng.integers(0, n_eff, size=n_eff)
        sample = np.concatenate([clusters[idx] for idx in chosen_idx])
        boot_stats[b] = fn(sample)

    ci_low, ci_high = np.percentile(boot_stats, [2.5, 97.5])
    return point, float(ci_low), float(ci_high), n_eff


def summarize_events(
    events_df: pd.DataFrame,
    horizons: Tuple[int, ...] = HORIZONS_DEFAULT,
    compute_ci: bool = True,
) -> dict:
    """Summarize event study returns separately for All, Long, and Short across horizons."""
    if events_df is None or events_df.empty:
        return {"all": [], "long": [], "short": []}

    out = {}
    for bucket, sub in [
        ("all", events_df),
        ("long", events_df[events_df["side"] == "long"]),
        ("short", events_df[events_df["side"] == "short"]),
    ]:
        rows = []
        for h in horizons:
            col_alt = f"alt_net_{h}d_pct"
            col_btc = f"btc_net_{h}d_pct"
            col_bsk = f"basket_net_{h}d_pct"
            col_ex_btc = f"excess_vs_btc_{h}d_pct"
            col_ex_bsk = f"excess_vs_basket_{h}d_pct"
            if col_alt not in sub.columns or sub[col_alt].dropna().empty:
                rows.append({
                    "horizon_days": h,
                    "n_events": 0,
                    "n_eff_episodes": 0,
                    "alt_median_net_pct": np.nan,
                    "alt_mean_net_pct": np.nan,
                    "alt_ci95_low": np.nan,
                    "alt_ci95_high": np.nan,
                    "win_rate_pct": np.nan,
                    "btc_same_dir_median_pct": np.nan,
                    "basket_median_pct": np.nan,
                    "excess_vs_btc_median_pct": np.nan,
                    "excess_vs_basket_median_pct": np.nan,
                    "excess_vs_basket_ci95_low": np.nan,
                    "excess_vs_basket_ci95_high": np.nan,
                })
                continue

            valid = sub.dropna(subset=[col_alt])
            if compute_ci:
                med_alt, ci_l, ci_h, n_eff = overlap_adjusted_ci(
                    valid[col_alt].to_numpy(), valid["entry_date"], horizon_days=h, stat="median"
                )
                med_ex_b, ex_l, ex_h, _ = overlap_adjusted_ci(
                    valid[col_ex_bsk].to_numpy(), valid["entry_date"], horizon_days=h, stat="median"
                )
            else:
                med_alt = float(valid[col_alt].median())
                med_ex_b = float(valid[col_ex_bsk].median()) if valid[col_ex_bsk].notna().any() else np.nan
                ci_l = ci_h = ex_l = ex_h = np.nan
                n_eff = count_non_overlapping_episodes(valid["entry_date"], h)

            rows.append({
                "horizon_days": int(h),
                "n_events": int(len(valid)),
                "n_eff_episodes": int(n_eff),
                "alt_median_net_pct": round(med_alt, 3),
                "alt_mean_net_pct": round(float(valid[col_alt].mean()), 3),
                "alt_ci95_low": round(ci_l, 3) if pd.notna(ci_l) else np.nan,
                "alt_ci95_high": round(ci_h, 3) if pd.notna(ci_h) else np.nan,
                "win_rate_pct": round(float((valid[col_alt] > 0).mean() * 100.0), 1),
                "btc_same_dir_median_pct": round(float(valid[col_btc].median()), 3),
                "basket_median_pct": round(float(valid[col_bsk].median()), 3),
                "excess_vs_btc_median_pct": round(float(valid[col_ex_btc].median()), 3),
                "excess_vs_basket_median_pct": round(med_ex_b, 3) if pd.notna(med_ex_b) else np.nan,
                "excess_vs_basket_ci95_low": round(ex_l, 3) if pd.notna(ex_l) else np.nan,
                "excess_vs_basket_ci95_high": round(ex_h, 3) if pd.notna(ex_h) else np.nan,
            })
        out[bucket] = rows
    return out


def _paired_cluster_diff_ci(
    df_on: pd.DataFrame,
    df_off: pd.DataFrame,
    col: str,
    horizon_days: int = 5,
    n_boot: int = 400,
    seed: int = 42,
) -> Tuple[float, float, float, int]:
    """
    Overlap-aware block-bootstrap 95% CI for `Median(Filter ON) - Median(Filter OFF)`.
    Partitions calendar time into contiguous non-overlapping blocks of length `max(10, 2*horizon_days)`
    and resamples identical calendar blocks simultaneously for ON and OFF so both overlap AND
    common market shocks are properly accounted for!
    """
    s_on = df_on.dropna(subset=[col]) if (df_on is not None and not df_on.empty and col in df_on.columns) else pd.DataFrame()
    s_off = df_off.dropna(subset=[col]) if (df_off is not None and not df_off.empty and col in df_off.columns) else pd.DataFrame()

    if s_on.empty or s_off.empty:
        return np.nan, np.nan, np.nan, 0

    med_on = float(s_on[col].median())
    med_off = float(s_off[col].median())
    diff_pt = med_on - med_off

    all_dts = pd.concat([pd.to_datetime(s_on["entry_date"]), pd.to_datetime(s_off["entry_date"])])
    d_min, d_max = all_dts.min(), all_dts.max()
    block_len = pd.Timedelta(days=max(10, 2 * int(horizon_days)))

    on_dts = pd.to_datetime(s_on["entry_date"])
    off_dts = pd.to_datetime(s_off["entry_date"])
    on_vals = s_on[col].to_numpy(dtype=float)
    off_vals = s_off[col].to_numpy(dtype=float)

    blocks = []
    cur = d_min
    while cur <= d_max:
        nxt = cur + block_len
        b_on = on_vals[(on_dts >= cur) & (on_dts < nxt)]
        b_off = off_vals[(off_dts >= cur) & (off_dts < nxt)]
        if len(b_on) > 0 or len(b_off) > 0:
            blocks.append((b_on, b_off))
        cur = nxt

    n_active_blocks = len(blocks)
    if n_active_blocks < 4:
        return diff_pt, np.nan, np.nan, n_active_blocks

    rng = np.random.default_rng(seed)
    boot_diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_active_blocks, size=n_active_blocks)
        cat_on = [blocks[i][0] for i in idx if len(blocks[i][0]) > 0]
        cat_off = [blocks[i][1] for i in idx if len(blocks[i][1]) > 0]
        if not cat_on or not cat_off:
            continue
        arr_on = np.concatenate(cat_on)
        arr_off = np.concatenate(cat_off)
        boot_diffs.append(float(np.median(arr_on) - np.median(arr_off)))

    if len(boot_diffs) < 50:
        return diff_pt, np.nan, np.nan, n_active_blocks

    ci_l, ci_h = np.percentile(boot_diffs, [2.5, 97.5])
    return diff_pt, float(ci_l), float(ci_h), n_active_blocks


def run_filter_ablation(
    panel: MarketPanel,
    base_cfg: StrategyConfig,
    target_horizon: int = 5,
    oos_fraction: float = 0.30,
) -> Tuple[pd.DataFrame, dict]:
    """
    Compare each filter ENABLED vs DISABLED (all other settings identical to `base_cfg`),
    measuring:
    - Events retained vs eliminated (Total, Long, Short),
    - Net median return at `target_horizon` days,
    - Median surperformance vs eligible altcoin basket,
    - Chronological Out-of-Sample (last `oos_fraction` of evaluation dates) performance,
    - Overlap-adjusted block-bootstrap 95% CI & explicit sufficiency verdict.
    """
    eval_dates, eff_start, _ = resolve_common_eval_dates(
        panel,
        start_date=base_cfg.start_date,
        end_date=base_cfg.end_date,
        required_warmup_bars=base_cfg.max_warmup_bars(),
    )
    if len(eval_dates) < 10:
        return pd.DataFrame(), {"oos_split_date": None}

    split_idx = max(1, min(len(eval_dates) - 1, int(len(eval_dates) * (1.0 - float(oos_fraction)))))
    oos_split_dt = eval_dates[split_idx]
    oos_split_str = oos_split_dt.strftime("%Y-%m-%d")

    filters_spec = [
        ("use_skew_filter", f"Skewness BTC ({base_cfg.skew_window}j, |sk| > {base_cfg.skew_thresh})"),
        ("use_vol_filter", f"Volume BTC > SMA({base_cfg.vol_window})"),
        ("use_btc_move_filter", f"Amplitude BTC ({base_cfg.btc_ret_window}j > Med ± {base_cfg.std_mult}σ)"),
        ("use_btc_trend_filter", f"Tendance BTC vs SMA({base_cfg.sma_period})"),
        ("use_alt_btc_filter", f"Tendance relative ALT/BTC vs SMA({base_cfg.effective_alt_btc_sma()})"),
        ("use_confirm_days", f"Confirmation multi-jours ({base_cfg.btc_confirm_days}j / {base_cfg.alt_btc_confirm_days}j vs 1j)"),
        ("use_alt_ranking", f"Classement Momentum Alts ({base_cfg.alt_rank_window}j vs panier)"),
    ]

    col_ret = f"alt_net_{target_horizon}d_pct"
    col_ex = f"excess_vs_basket_{target_horizon}d_pct"
    horizons = tuple(sorted(set(HORIZONS_DEFAULT) | {int(target_horizon)}))

    # Cache runs for identical configs to avoid redundant passes
    run_cache = {}

    def _get_run(c: StrategyConfig):
        if c not in run_cache:
            run_cache[c] = run_event_and_portfolio_study(
                panel, c, horizons=horizons, forced_eval_dates=eval_dates
            )
        return run_cache[c]

    rows = []
    for attr_name, label in filters_spec:
        cfg_on = replace(base_cfg, **{attr_name: True})
        cfg_off = replace(base_cfg, **{attr_name: False})

        res_on = _get_run(cfg_on)
        res_off = _get_run(cfg_off)

        ev_on = res_on["events_df"]
        ev_off = res_off["events_df"]

        n_on = int(len(ev_on))
        n_off = int(len(ev_off))
        n_elim = n_off - n_on

        n_on_l = int((ev_on["side"] == "long").sum()) if not ev_on.empty else 0
        n_on_s = int((ev_on["side"] == "short").sum()) if not ev_on.empty else 0

        med_on = float(ev_on[col_ret].median()) if (not ev_on.empty and col_ret in ev_on.columns and ev_on[col_ret].notna().any()) else np.nan
        med_off = float(ev_off[col_ret].median()) if (not ev_off.empty and col_ret in ev_off.columns and ev_off[col_ret].notna().any()) else np.nan

        ex_on = float(ev_on[col_ex].median()) if (not ev_on.empty and col_ex in ev_on.columns and ev_on[col_ex].notna().any()) else np.nan
        ex_off = float(ev_off[col_ex].median()) if (not ev_off.empty and col_ex in ev_off.columns and ev_off[col_ex].notna().any()) else np.nan

        diff_med, ci_l, ci_h, n_blocks = _paired_cluster_diff_ci(
            ev_on, ev_off, col=col_ret, horizon_days=target_horizon
        )
        n_eff_on = count_non_overlapping_episodes(ev_on["entry_date"], target_horizon) if not ev_on.empty else 0

        # Out-of-Sample slice (`entry_date >= oos_split_str`)
        oos_on = ev_on[ev_on["entry_date"] >= oos_split_str] if not ev_on.empty else pd.DataFrame()
        oos_off = ev_off[ev_off["entry_date"] >= oos_split_str] if not ev_off.empty else pd.DataFrame()

        n_oos_on = int(len(oos_on))
        n_oos_off = int(len(oos_off))
        oos_med_on = float(oos_on[col_ret].median()) if (not oos_on.empty and oos_on[col_ret].notna().any()) else np.nan
        oos_med_off = float(oos_off[col_ret].median()) if (not oos_off.empty and oos_off[col_ret].notna().any()) else np.nan
        oos_ex_on = float(oos_on[col_ex].median()) if (not oos_on.empty and oos_on[col_ex].notna().any()) else np.nan

        # Statistical verdict accounting for overlap & sample size
        if n_eff_on < 8 or pd.isna(ci_l) or pd.isna(ci_h):
            verdict = "Données insuffisantes (N_eff trop faible)"
        elif ci_l > 0:
            verdict = "Apport positif (IC 95% > 0)"
        elif ci_h < 0:
            verdict = "Filtre pénalisant (IC 95% < 0)"
        else:
            verdict = "Non départageable (IC 95% chevauche 0)"

        rows.append({
            "Filtre": label,
            "Actif actuellement": bool(getattr(base_cfg, attr_name)),
            "Événements ON (L/S)": f"{n_on} ({n_on_l}L / {n_on_s}S)",
            "Événements OFF": n_off,
            "Éliminés (OFF - ON)": n_elim,
            "Épisodes indép. (N_eff ON)": n_eff_on,
            f"Médiane nette {target_horizon}j ON (%)": round(med_on, 2) if pd.notna(med_on) else np.nan,
            f"Médiane nette {target_horizon}j OFF (%)": round(med_off, 2) if pd.notna(med_off) else np.nan,
            "Gain médian ON - OFF (pts)": round(diff_med, 2) if pd.notna(diff_med) else np.nan,
            "IC 95% Gain (corrigé chevauchement)": (
                f"[{ci_l:+.2f}, {ci_h:+.2f}]" if (pd.notna(ci_l) and pd.notna(ci_h)) else "N/A (<4 blocs)"
            ),
            f"Alpha vs Panier {target_horizon}j ON (%)": round(ex_on, 2) if pd.notna(ex_on) else np.nan,
            f"Alpha vs Panier {target_horizon}j OFF (%)": round(ex_off, 2) if pd.notna(ex_off) else np.nan,
            "OOS N (ON / OFF)": f"{n_oos_on} / {n_oos_off}",
            f"OOS Médiane {target_horizon}j ON (%)": round(oos_med_on, 2) if pd.notna(oos_med_on) else np.nan,
            f"OOS Médiane {target_horizon}j OFF (%)": round(oos_med_off, 2) if pd.notna(oos_med_off) else np.nan,
            f"OOS Alpha Panier ON (%)": round(oos_ex_on, 2) if pd.notna(oos_ex_on) else np.nan,
            "Diagnostic statistique": verdict,
        })

    meta = {
        "eval_start": eff_start.strftime("%Y-%m-%d"),
        "eval_end": eval_dates[-1].strftime("%Y-%m-%d"),
        "oos_split_date": oos_split_str,
        "oos_fraction": oos_fraction,
        "target_horizon": target_horizon,
    }
    return pd.DataFrame(rows), meta


def run_2d_parameter_heatmap(
    panel: MarketPanel,
    base_cfg: StrategyConfig,
    param_y: str = "sma_period",
    values_y: List = (20, 30, 50, 80, 120),
    param_x: str = "roll_lookback",
    values_x: List = (30, 60, 120, 180, 240),
    target_horizon: int = 5,
) -> Tuple[pd.DataFrame, dict]:
    """
    Evaluate a clean 2D parameter grid where ALL cells are evaluated on the EXACT SAME dates
    (determined by the maximum warmup across all grid cells).

    Computes for each cell:
    - Portfolio Total Return (%), Ex-Top1 Return (%), Top-1 PnL Share (%), Sharpe, n_trades
    - Event Study n_events, Event Median Net Return (%), Event Excess vs Basket (%)
    - Local 3x3 Neighborhood Median Return & Sharpe (highlighting stable parameter plateaus!)
    """
    configs = []
    max_warmup = base_cfg.max_warmup_bars()
    for vy in values_y:
        for vx in values_x:
            c = replace(base_cfg, **{param_y: vy, param_x: vx})
            configs.append((vy, vx, c))
            max_warmup = max(max_warmup, c.max_warmup_bars())

    common_eval_dates, eff_start, warmup_shifted = resolve_common_eval_dates(
        panel,
        start_date=base_cfg.start_date,
        end_date=base_cfg.end_date,
        required_warmup_bars=max_warmup,
    )

    col_ev_ret = f"alt_net_{target_horizon}d_pct"
    col_ev_ex = f"excess_vs_basket_{target_horizon}d_pct"
    horizons = tuple(sorted(set(HORIZONS_DEFAULT) | {int(target_horizon)}))

    records = []
    for vy, vx, c in configs:
        res = run_event_and_portfolio_study(
            panel, c, horizons=horizons, forced_eval_dates=common_eval_dates, compute_ci=False
        )
        pstats = res["portfolio_stats"]
        ev_df = res["events_df"]

        ev_med = float(ev_df[col_ev_ret].median()) if (not ev_df.empty and ev_df[col_ev_ret].notna().any()) else np.nan
        ev_ex = float(ev_df[col_ev_ex].median()) if (not ev_df.empty and ev_df[col_ev_ex].notna().any()) else np.nan

        records.append({
            param_y: vy,
            param_x: vx,
            "Total Return (%)": pstats.get("tot_ret_pct", 0.0),
            "Ex-Top1 Return (%)": pstats.get("ex_top1_tot_ret_pct", 0.0),
            "Top1 Trade (%)": pstats.get("top1_trade_ret_pct", 0.0),
            "Top1 PnL Share (%)": pstats.get("top1_pnl_share_pct", 0.0),
            "Sharpe Ratio": pstats.get("sharpe", 0.0),
            "Max Drawdown (%)": pstats.get("max_dd_pct", 0.0),
            "Win Rate (%)": pstats.get("win_rate_pct", 0.0),
            "n_trades": pstats.get("n_trades", 0),
            "n_events": int(len(ev_df)),
            f"Event Median {target_horizon}d (%)": round(ev_med, 2) if pd.notna(ev_med) else 0.0,
            f"Event Alpha Basket {target_horizon}d (%)": round(ev_ex, 2) if pd.notna(ev_ex) else 0.0,
            "eval_start": eff_start.strftime("%Y-%m-%d"),
            "eval_end": common_eval_dates[-1].strftime("%Y-%m-%d") if len(common_eval_dates) > 0 else "",
            "n_eval_days": int(len(common_eval_dates)),
        })

    grid_df = pd.DataFrame(records)
    if not grid_df.empty:
        # Compute 3x3 neighborhood median stability score on Total Return (%) and Event Median
        piv_ret = grid_df.pivot(index=param_y, columns=param_x, values="Total Return (%)")
        vals = piv_ret.to_numpy(dtype=float)
        nr, nc = vals.shape
        neigh_med = np.zeros_like(vals)
        for r in range(nr):
            for c_idx in range(nc):
                patch = vals[max(0, r - 1) : min(nr, r + 2), max(0, c_idx - 1) : min(nc, c_idx + 2)]
                neigh_med[r, c_idx] = float(np.nanmedian(patch))
        neigh_df = pd.DataFrame(neigh_med, index=piv_ret.index, columns=piv_ret.columns)
        grid_df["Plateau Voisinage 3x3 (%)"] = [
            round(float(neigh_df.loc[row[param_y], row[param_x]]), 2) for _, row in grid_df.iterrows()
        ]

    meta = {
        "common_eval_start": eff_start.strftime("%Y-%m-%d") if len(common_eval_dates) > 0 else None,
        "common_eval_end": common_eval_dates[-1].strftime("%Y-%m-%d") if len(common_eval_dates) > 0 else None,
        "n_common_eval_days": int(len(common_eval_dates)),
        "max_warmup_bars": int(max_warmup),
        "warmup_shifted": bool(warmup_shifted),
    }
    return grid_df, meta


def run_multi_sma_ensemble_study(
    panel: MarketPanel,
    base_cfg: StrategyConfig,
    smas: Tuple[int, ...] = (40, 50, 60),
    weights: Optional[Tuple[float, ...]] = None,
    init_cash: float = 10000.0,
) -> dict:
    """
    First-class Multi-SMA Pocket Ensemble Backtester (default: 1/3 SMA40 + 1/3 SMA50 + 1/3 SMA60).

    Each SMA pocket manages its own independent slice of initial capital (`w_k * init_cash`) on
    100% IDENTICAL common evaluation dates (pre-aligned to `max(smas)` warmup).
    Returns:
      - `equity_df`: unified portfolio `Momentum_Equity` + per-pocket `Equity_SMA{k}` columns
      - `trades_df`: unified chronological trade log with `pocket_sma` column and scaled USD PnL/funding
      - `portfolio_stats`: unified portfolio metrics (Return, Sharpe, Max DD, Win Rate, Ex-Top1)
      - `pocket_results`: per-SMA detailed results dict.
    """
    smas_tuple = tuple(int(s) for s in smas)
    if not smas_tuple:
        raise ValueError("`smas` must contain at least one SMA period.")

    if weights is None:
        w_arr = np.full(len(smas_tuple), 1.0 / float(len(smas_tuple)), dtype=float)
    else:
        if len(weights) != len(smas_tuple):
            raise ValueError("`weights` length must match `smas` length.")
        w_arr = np.array(weights, dtype=float)
        w_arr = w_arr / max(1e-12, float(w_arr.sum()))

    cfgs = [replace(base_cfg, sma_period=s) for s in smas_tuple]
    max_warmup = max(c.max_warmup_bars() for c in cfgs)
    common_dates, eff_start, warmup_shifted = resolve_common_eval_dates(
        panel,
        start_date=base_cfg.start_date,
        end_date=base_cfg.end_date,
        required_warmup_bars=max_warmup,
    )
    if len(common_dates) == 0:
        return {
            "smas": smas_tuple,
            "weights": tuple(float(w) for w in w_arr),
            "equity_df": pd.DataFrame(),
            "trades_df": pd.DataFrame(),
            "portfolio_stats": {},
            "pocket_results": {},
        }

    pocket_results: Dict[int, dict] = {}
    eq_cols: Dict[str, pd.Series] = {}
    scaled_trades_list: List[pd.DataFrame] = []

    for sma_p, w_k, c in zip(smas_tuple, w_arr, cfgs):
        res = run_event_and_portfolio_study(panel, c, forced_eval_dates=common_dates, compute_ci=False)
        pocket_results[sma_p] = res
        eq_df = res["equity_df"]
        if not eq_df.empty and "Momentum_Equity" in eq_df.columns:
            # Each pocket starts at `w_k * init_cash` (engine baseline is 10000.0)
            scale_factor = (float(w_k) * float(init_cash)) / 10000.0
            eq_cols[f"Equity_SMA{sma_p}"] = eq_df["Momentum_Equity"].astype(float) * scale_factor

        tdf = res["trades_df"]
        if not tdf.empty:
            tc = tdf.copy()
            scale_factor = (float(w_k) * float(init_cash)) / 10000.0
            tc["pocket_sma"] = int(sma_p)
            tc["pocket_weight"] = round(float(w_k), 4)
            for usd_col in ("notional_usd", "pnl_usd", "funding_pnl_usd"):
                if usd_col in tc.columns:
                    tc[usd_col] = (pd.to_numeric(tc[usd_col], errors="coerce") * scale_factor).round(2)
            scaled_trades_list.append(tc)

    if eq_cols:
        comb_eq_df = pd.DataFrame(eq_cols).sort_index()
        comb_eq_df.insert(0, "Momentum_Equity", comb_eq_df.sum(axis=1))
    else:
        comb_eq_df = pd.DataFrame()

    if scaled_trades_list:
        comb_trades = pd.concat(scaled_trades_list, ignore_index=True)
        sort_cols = [c for c in ("entry_date", "exit_date", "pocket_sma", "symbol") if c in comb_trades.columns]
        if sort_cols:
            comb_trades = comb_trades.sort_values(sort_cols).reset_index(drop=True)
    else:
        comb_trades = pd.DataFrame()

    comb_stats = compute_portfolio_metrics(comb_eq_df, comb_trades, init_cash=init_cash)
    comb_stats["funding_pnl_usd"] = (
        round(float(comb_trades["funding_pnl_usd"].sum()), 2)
        if (not comb_trades.empty and "funding_pnl_usd" in comb_trades.columns)
        else 0.0
    )

    return {
        "smas": smas_tuple,
        "weights": tuple(float(w) for w in w_arr),
        "common_eval_start": eff_start.strftime("%Y-%m-%d"),
        "warmup_shifted": bool(warmup_shifted),
        "equity_df": comb_eq_df,
        "trades_df": comb_trades,
        "portfolio_stats": comb_stats,
        "pocket_results": pocket_results,
    }

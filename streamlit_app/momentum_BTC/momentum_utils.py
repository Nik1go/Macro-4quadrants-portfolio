"""
Shared Momentum Utilities, Data Access & VectorBT Backtest Helpers.

Synchronized with `data_fetcher.py` and `event_study.py`:
- Strictly closed candles (`close_time < now_ms`), overlap re-read of yesterday, deduplication,
  and preservation of delisted histories.
- Comparable USDT quote volume (`quote_volume` or `typical_price * volume`) for historical
  universe reconstruction (eliminating raw token-count bias).
- Full warmup history loaded BEFORE `start_date` so SMA 20 and SMA 120 are evaluated on the
  exact same dates.
- Stale-price protection (no entries/exits on unbounded forward-filled dead symbols).
- Independent boolean filter toggles (`use_skew_filter=False` genuinely removes skewness).
- Position sizing: 100% of available capital on at most 1 open position (no Kelly sizing in code,
  no automatic BTC hedge).
"""

import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd
import vectorbt as vbt

warnings.filterwarnings("ignore")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import data_fetcher as dfetch

API_BASE = dfetch.API_BASE
INTERVAL = dfetch.INTERVAL


def _get_pipeline_data_dirs(data_root=None):
    return dfetch._get_data_dirs(data_root=data_root)


def _is_btc_pair(symbol: str) -> bool:
    return symbol.endswith("BTC") and symbol != "BTCUSDT"


def _csv_path_for(symbol: str, data_root=None) -> str:
    alt_usdt_dir, alt_btc_dir = _get_pipeline_data_dirs(data_root=data_root)
    if _is_btc_pair(symbol):
        return os.path.join(alt_btc_dir, f"{symbol}.csv")
    return os.path.join(alt_usdt_dir, f"{symbol}.csv")


def fetch_binance_klines(symbol, interval=INTERVAL, start_dt="2020-01-01", now_utc=None):
    """Download strictly CLOSED 1D klines for `symbol`, indexed by closed date."""
    df = dfetch.fetch_binance_klines(symbol, interval=interval, start_dt=start_dt, now_utc=now_utc)
    if df.empty:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def _fetch_and_save_csv(symbol: str, start_date: str, data_root=None) -> pd.DataFrame:
    """Update shared CSV using closed-candle overlap fetcher and return indexed DataFrame."""
    alt_usdt_dir, alt_btc_dir = _get_pipeline_data_dirs(data_root=data_root)
    target_dir = alt_btc_dir if _is_btc_pair(symbol) else alt_usdt_dir
    csv_path = dfetch._update_csv(symbol, target_dir, start_date=start_date)
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path, parse_dates=["date"])
        return df.drop_duplicates(subset=["date"], keep="last").set_index("date").sort_index()
    return pd.DataFrame()


def load_or_download(symbol: str, start_date: str = "2020-01-01", allow_network: bool = False, data_root=None) -> pd.DataFrame:
    """
    Load OHLCV data from shared local CSV (`data/crypto/ALT_USDT/` or `ALT_BTC/`).
    Never triggers silent uncontrolled downloads when `allow_network=False` (default for offline research);
    if `allow_network=True` and CSV is missing, fetches strictly closed candles via `data_fetcher`.
    """
    csv_path = _csv_path_for(symbol, data_root=data_root)
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path, parse_dates=["date"])
        if not df.empty and "date" in df.columns:
            df = df.drop_duplicates(subset=["date"], keep="last").set_index("date").sort_index()
            for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            return df
    if allow_network:
        return _fetch_and_save_csv(symbol, start_date, data_root=data_root)
    return pd.DataFrame()


def _is_stablecoin(symbol: str) -> bool:
    return dfetch._is_excluded(symbol)


def get_rolling_universe(
    all_quote_volumes_usdt: pd.DataFrame,
    date,
    n: int = 20,
    fresh_mask: pd.DataFrame = None,
    close_prices_for_conversion: pd.DataFrame = None,
) -> list:
    """
    Return top-N altcoin USDT symbols by 30-day rolling average USDT quote volume known at `date`
    (inclusive of closed candle `date`, which is `prev_dt` before execution on `date + 1`),
    excluding BTCUSDT, stablecoins, and symbols that are not genuinely fresh on `date`.

    If `close_prices_for_conversion` is supplied, converts raw base-token volumes to USDT volume
    via `close * volume`.
    """
    vols = all_quote_volumes_usdt
    if close_prices_for_conversion is not None:
        common = vols.columns.intersection(close_prices_for_conversion.columns)
        vols = vols[common] * close_prices_for_conversion[common]

    past = vols.index[vols.index <= date]
    if past.empty:
        return []
    target_dt = past[-1]
    idx = vols.index.get_loc(target_dt)

    window_start = max(0, idx - 29)
    window_df = vols.iloc[window_start : idx + 1]  # 30 closed days ending at `target_dt`
    avg_vol = window_df.mean(skipna=True)

    valid_syms = [
        s for s in avg_vol.index
        if s != "BTCUSDT"
        and not _is_stablecoin(s)
        and pd.notna(avg_vol[s])
        and avg_vol[s] > 0
    ]
    if fresh_mask is not None and target_dt in fresh_mask.index:
        valid_syms = [s for s in valid_syms if s in fresh_mask.columns and bool(fresh_mask.at[target_dt, s])]

    return avg_vol[valid_syms].nlargest(int(n)).index.tolist()


def run_momentum_backtest(
    symbols,
    start_date="2025-01-01",
    sma_period=50,
    roll_lookback=120,
    fees_bps=6,
    slippage_bps=10,
    daily_universe_dict=None,
    skew_thresh=None,
    use_skew_filter=False,
    std_mult=0.5,
    atr_mult=2.0,
    streak_limit=3,
    use_vol_filter=True,
    archived_only=False,
    top_n=20,
    basket_size=3,
    allow_long=False,
    allow_short=True,
    data_root=None,
):
    """
    Execute the Short-only Crypto Momentum Strategy (equal-weight basket of up to `basket_size`
    eligible altcoins, no Skewness by default, no Kelly, no auto-hedge) via `event_study`.
    """
    from event_study import StrategyConfig, load_market_panel, run_event_and_portfolio_study

    panel = load_market_panel(data_root=data_root, symbols=symbols)
    if daily_universe_dict is not None:
        panel.daily_universe = daily_universe_dict

    cfg = StrategyConfig(
        start_date=start_date,
        top_n=top_n,
        archived_only=archived_only,
        allow_long=bool(allow_long),
        allow_short=bool(allow_short),
        basket_size=int(basket_size),
        use_skew_filter=bool(use_skew_filter and skew_thresh is not None),
        skew_thresh=float(skew_thresh) if skew_thresh is not None else 0.0,
        use_vol_filter=bool(use_vol_filter),
        sma_period=int(sma_period),
        roll_lookback=int(roll_lookback),
        std_mult=float(std_mult),
        atr_mult=float(atr_mult),
        streak_limit=int(streak_limit),
        fees_bps=float(fees_bps),
        slippage_bps=float(slippage_bps),
    )

    study = run_event_and_portfolio_study(panel, cfg)
    trades_df = study["trades_df"]
    if trades_df.empty:
        return None, study

    return _PortfolioAdapter(study), study


class _PortfolioAdapter:
    """Lightweight adapter exposing VectorBT-compatible `.stats()`, `.value()`, and `.trades`."""

    def __init__(self, study: dict):
        self._study = study
        self._stats = study["portfolio_stats"]
        self._eq = study["equity_df"]["Momentum_Equity"]
        self.trades = _TradesAdapter(study["trades_df"])

    def value(self) -> pd.Series:
        return self._eq

    def stats(self) -> dict:
        return {
            "Total Return [%]": self._stats.get("tot_ret_pct", 0.0),
            "Ex-Top1 Return [%]": self._stats.get("ex_top1_tot_ret_pct", 0.0),
            "Top1 Trade [%]": self._stats.get("top1_trade_ret_pct", 0.0),
            "Top1 PnL Share [%]": self._stats.get("top1_pnl_share_pct", 0.0),
            "Win Rate [%]": self._stats.get("win_rate_pct", 0.0),
            "Sharpe Ratio": self._stats.get("sharpe", 0.0),
            "Max Drawdown [%]": self._stats.get("max_dd_pct", 0.0),
            "Total Trades": self._stats.get("n_trades", 0),
        }


class _TradesAdapter:
    def __init__(self, trades_df: pd.DataFrame):
        if trades_df.empty:
            self.records_readable = pd.DataFrame()
            return
        df = trades_df.copy()
        df["Column"] = df["symbol"]
        df["Side"] = df["side"].str.capitalize()
        df["Direction"] = df["Side"]
        df["Entry Timestamp"] = df["entry_date"]
        df["Exit Timestamp"] = df["exit_date"]
        df["Avg Entry Price"] = df["modeled_00h05_entry"]
        df["Avg Exit Price"] = df["modeled_00h05_exit"]
        df["Return"] = df["net_return_pct"] / 100.0
        df["PnL"] = df["pnl_usd"]
        df["Size"] = 1.0
        self.records_readable = df


def run_grid_search_simulation(
    symbols,
    start_date="2025-01-01",
    sma_periods=(20, 30, 50, 80, 120),
    roll_lookbacks=(30, 60, 120, 180, 240),
    skew_threshs=(None,),
    std_mults=(0.3, 0.5, 0.8),
    atr_mults=(2.0, 3.0),
    streak_limits=(3,),
    vol_filters=(True, False),
    basket_sizes=(3,),
    allow_long=False,
    allow_short=True,
    fees_bps=6,
    slippage_bps=10,
    daily_universe_dict=None,
    archived_only=False,
    top_n=20,
    data_root=None,
):
    """
    Run the Short-only multi-parameter grid search ensuring ALL parameter combinations
    (e.g. SMA 20 and SMA 120) are evaluated over the EXACT SAME date range (warmup pre-loaded).
    """
    from event_study import (
        StrategyConfig,
        load_market_panel,
        resolve_common_eval_dates,
        run_event_and_portfolio_study,
    )

    panel = load_market_panel(data_root=data_root, symbols=symbols)
    if daily_universe_dict is not None:
        panel.daily_universe = daily_universe_dict

    grid_configs = []
    max_warmup = 0
    for sma, lb, sk, stm, atm, lim, vflt, bsz in itertools.product(
        sma_periods, roll_lookbacks, skew_threshs, std_mults, atr_mults, streak_limits, vol_filters, basket_sizes
    ):
        use_sk = sk is not None and str(sk).upper() != "OFF"
        sk_val = float(sk) if use_sk else 0.0
        cfg = StrategyConfig(
            start_date=start_date,
            top_n=top_n,
            archived_only=archived_only,
            allow_long=bool(allow_long),
            allow_short=bool(allow_short),
            basket_size=int(bsz),
            use_skew_filter=use_sk,
            skew_thresh=sk_val,
            use_vol_filter=bool(vflt),
            sma_period=int(sma),
            roll_lookback=int(lb),
            std_mult=float(stm),
            atr_mult=float(atm),
            streak_limit=int(lim),
            fees_bps=float(fees_bps),
            slippage_bps=float(slippage_bps),
        )
        max_warmup = max(max_warmup, cfg.max_warmup_bars())
        grid_configs.append((sma, lb, sk, use_sk, stm, atm, lim, vflt, bsz, cfg))

    common_eval_dates, eff_start, _ = resolve_common_eval_dates(
        panel, start_date=start_date, required_warmup_bars=max_warmup
    )

    results = []
    best_pf = None
    best_sharpe = -1e9
    best_params = None

    for sma, lb, sk, use_sk, stm, atm, lim, vflt, bsz, cfg in grid_configs:
        study = run_event_and_portfolio_study(
            panel, cfg, forced_eval_dates=common_eval_dates, compute_ci=False
        )
        pstats = study["portfolio_stats"]
        ev_df = study["events_df"]

        tot_ret = pstats.get("tot_ret_pct", 0.0)
        ex_top1 = pstats.get("ex_top1_tot_ret_pct", 0.0)
        top1_share = pstats.get("top1_pnl_share_pct", 0.0)
        sharpe = pstats.get("sharpe", 0.0)
        win_rate = pstats.get("win_rate_pct", 0.0)
        max_dd = pstats.get("max_dd_pct", 0.0)
        n_trades = pstats.get("n_trades", 0)
        n_events = int(len(ev_df))
        ev_med_5d = float(ev_df["alt_net_5d_pct"].median()) if (not ev_df.empty and ev_df["alt_net_5d_pct"].notna().any()) else 0.0

        if n_trades > 0 and sharpe > best_sharpe:
            best_sharpe = sharpe
            best_pf = _PortfolioAdapter(study)
            best_params = (sma, lb, sk if use_sk else "OFF", stm, atm, lim, vflt, bsz)

        results.append({
            "SMA": int(sma),
            "Lookback": int(lb),
            "Skew": "OFF" if not use_sk else float(sk),
            "StdMult": float(stm),
            "ATR": float(atm),
            "Streak": int(lim),
            "VolFilter": bool(vflt),
            "Basket": int(bsz),
            "Trades": int(n_trades),
            "Events": int(n_events),
            "Event Median 5d (%)": round(ev_med_5d, 2),
            "Total Return (%)": tot_ret,
            "Ex-Top1 Return (%)": ex_top1,
            "Top1 PnL Share (%)": top1_share,
            "Sharpe Ratio": sharpe,
            "Win Rate (%)": win_rate,
            "Max Drawdown (%)": max_dd,
            "Eval Start": eff_start.strftime("%Y-%m-%d") if len(common_eval_dates) > 0 else start_date,
            "Eval Days": int(len(common_eval_dates)),
        })

    results_df = pd.DataFrame(results)
    btc_series = panel.usdt_close.loc[common_eval_dates, "BTCUSDT"] if len(common_eval_dates) > 0 else pd.Series(dtype=float)
    return results_df, best_params, best_pf, btc_series

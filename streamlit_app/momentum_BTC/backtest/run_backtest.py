"""
Offline Research & Backtest Generator for Crypto Momentum 3-Pocket Multi-SMA CTA Strategy.

Generates the clean artifacts consumed by `app_momentum.py` (Tab 3 - Recherche & Etudes):
1. 3-Pocket Multi-SMA Ensemble (`1/3 SMA40 + 1/3 SMA50 + 1/3 SMA60`) equity curves, trade log & summary
   (Long Spot BTC in BULL / Short Perp Top-6 Risk-Adj 30d Alts in BEAR / Cash in NEUTRAL,
   Vol Target 50%, 4xATR 1H catastrophe stop, ALT/BTC structural invalidation).
2. Multi-parameter Plateau Heatmap Grid (`SMA 30..90` x `Rank Mode` x `Basket Size` x `Long Mode`)
   evaluated on 100% identical common warmup-aligned dates.
3. SMA Stability Plateau & BTC Alpha/Beta Attribution table.

Usage:
    ./airflow_venv/bin/python -u streamlit_app/momentum_BTC/backtest/run_backtest.py --offline --start-date 2023-01-01
    ./airflow_venv/bin/python -u streamlit_app/momentum_BTC/backtest/run_backtest.py --offline --archived-only --start-date 2026-03-23
"""

import argparse
from dataclasses import replace
import json
import os
import sys

import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
momentum_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(os.path.dirname(momentum_dir))

if momentum_dir not in sys.path:
    sys.path.insert(0, momentum_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import data_fetcher as dfetch
from event_study import (
    StrategyConfig,
    load_market_panel,
    resolve_common_eval_dates,
    run_event_and_portfolio_study,
    run_multi_sma_ensemble_study,
)
from research_walkforward import (
    _yearly_returns_from_equity,
    compute_btc_benchmark_attribution,
    run_sma_plateau_and_btc_attribution,
)


def run_offline_backtest(
    start_date: str = "2023-01-01",
    offline: bool = False,
    archived_only: bool = False,
    top_n: int = 20,
    data_root: str = None,
):
    print("=" * 68)
    print("Crypto Momentum 3-Pocket Multi-SMA CTA Offline Backtest Generator")
    print("=" * 68)

    alt_usdt_dir, _ = dfetch._get_data_dirs(data_root=data_root)
    crypto_data_dir = os.path.dirname(alt_usdt_dir)
    backtest_out_dir = os.path.join(crypto_data_dir, "backtest_results")
    os.makedirs(backtest_out_dir, exist_ok=True)

    if not offline:
        try:
            dfetch.fetch_top_symbols(n=80, data_root=data_root)
        except Exception as e:
            print(f"Network symbol refresh skipped ({e}), using local CSV symbols.")

    panel = load_market_panel(data_root=data_root)
    has_1h = panel.hourly_data_dir is not None and os.path.isdir(panel.hourly_data_dir)
    has_funding = panel.funding_daily is not None and not panel.funding_daily.empty

    print(
        f"Panel loaded: {len(panel.usdt_close.columns)} USDT symbols | start={start_date} | "
        f"archived_only={archived_only} | 1H_stops={has_1h} | funding={has_funding}"
    )

    # 1. Production 3-Pocket Multi-SMA Hybrid CTA Ensemble (1/3 SMA40 + 1/3 SMA50 + 1/3 SMA60)
    # BULL: 50% Core Spot BTC + 50% Satellite Top-3 Fresh Alts (<=15d, Fast Exit ALT/BTC < SMA/2 = 20/25/30)
    # BEAR: Short Perp Top-6 Weakest Alts (Risk-Adj 30d, Funding >= -20% ann) | NEUTRAL: 100% Cash
    prod_cfg = StrategyConfig(
        start_date=start_date,
        top_n=int(top_n),
        archived_only=archived_only,
        allow_long=True,
        allow_short=True,
        basket_size=6,
        long_basket_size=3,
        long_btc_only=False,
        long_btc_core_weight=0.50,
        long_max_breakout_age=15,
        long_fast_exit_half_sma=True,
        entry_mode="regime_3state",
        exit_mode="catastrophe_plus_regime",
        sma_period=50,
        alt_rank_window=30,
        alt_rank_mode="risk_adj",
        use_skew_filter=False,
        use_vol_filter=False,
        use_btc_move_filter=False,
        use_btc_trend_filter=True,
        use_alt_btc_filter=True,
        use_confirm_days=True,
        use_alt_ranking=True,
        use_atr_stop=True,
        use_hourly_stops=has_1h,
        catastrophe_atr_mult=4.0,
        use_basket_stop=False,
        use_vol_targeting=True,
        target_ann_vol=0.50,
        use_funding_pnl=has_funding,
        spot_long_zero_funding=True,
        use_funding_filter=has_funding,
        min_short_funding_3d_ann=-0.20,
    )

    ens = run_multi_sma_ensemble_study(panel, prod_cfg, smas=(40, 50, 60), init_cash=10000.0)
    eq_df = ens["equity_df"].copy()
    trades_df = ens["trades_df"]
    pstats = ens["portfolio_stats"]

    btc_close = panel.usdt_close["BTCUSDT"]
    if not eq_df.empty:
        btc_sub = btc_close.reindex(eq_df.index).ffill()
        if pd.notna(btc_sub.iloc[0]) and float(btc_sub.iloc[0]) > 0:
            eq_df["Buy_and_Hold_BTC"] = 10000.0 * (btc_sub / float(btc_sub.iloc[0]))
        equity_path = os.path.join(backtest_out_dir, "equity_curves.csv")
        eq_df.to_csv(equity_path)
        print(f"Saved: {equity_path} ({len(eq_df)} days)")

    if not trades_df.empty:
        trades_path = os.path.join(backtest_out_dir, "trades_log.csv")
        trades_df.to_csv(trades_path, index=False)
        print(f"Saved: {trades_path} ({len(trades_df)} trades)")

    btc_attr = compute_btc_benchmark_attribution(eq_df, btc_close, init_cash=10000.0)
    yr_rets = _yearly_returns_from_equity(eq_df, init_cash=10000.0)

    # 2. Clean CTA Parameter Plateau Grid (on 100% identical common dates) for Tab 3 Cluster Heatmap
    common_dates, eff_start, _ = resolve_common_eval_dates(
        panel, start_date=start_date, required_warmup_bars=105
    )
    grid_rows = []
    if len(common_dates) > 0:
        long_leg_specs = [
            ("Hybrid50_Fresh15", dict(long_btc_only=False, long_btc_core_weight=0.50, long_basket_size=3, long_max_breakout_age=15, long_fast_exit_half_sma=True)),
            ("SpotBTC_Only", dict(long_btc_only=True, long_btc_core_weight=0.0, long_max_breakout_age=None, long_fast_exit_half_sma=False)),
            ("Alts3_Fresh15", dict(long_btc_only=False, long_btc_core_weight=0.0, long_basket_size=3, long_max_breakout_age=15, long_fast_exit_half_sma=True)),
        ]
        for sma_p in (30, 40, 50, 60, 75, 90):
            for long_mode_lbl, long_kw in long_leg_specs:
                for rank_lbl, rk_w, rk_m in [("Raw14d", 14, "raw"), ("RiskAdj30d", 30, "risk_adj")]:
                    for bsk in (3, 6):
                        c_g = replace(
                            prod_cfg,
                            sma_period=sma_p,
                            alt_rank_window=rk_w,
                            alt_rank_mode=rk_m,
                            basket_size=bsk,
                            **long_kw,
                        )
                        res_g = run_event_and_portfolio_study(
                            panel, c_g, forced_eval_dates=common_dates, compute_ci=False
                        )
                        ps_g = res_g["portfolio_stats"]
                        tr_g = float(ps_g.get("tot_ret_pct", 0.0))
                        dd_g = float(ps_g.get("max_dd_pct", 0.0))
                        grid_rows.append({
                            "SMA": int(sma_p),
                            "LongLeg": long_mode_lbl,
                            "RankMode": rank_lbl,
                            "Basket": int(bsk),
                            "Total Return (%)": tr_g,
                            "Ex-Top1 Return (%)": float(ps_g.get("ex_top1_tot_ret_pct", 0.0)),
                            "Sharpe Ratio": float(ps_g.get("sharpe", 0.0)),
                            "Calmar": round(tr_g / dd_g, 2) if dd_g > 1e-6 else 0.0,
                            "Max Drawdown (%)": dd_g,
                            "Win Rate (%)": float(ps_g.get("win_rate_pct", 0.0)),
                            "Trades": int(ps_g.get("n_trades", 0)),
                        })

    grid_df = pd.DataFrame(grid_rows)
    grid_path = os.path.join(backtest_out_dir, "grid_search_results.csv")
    if not grid_df.empty:
        grid_df.to_csv(grid_path, index=False)
        print(f"Saved: {grid_path} ({len(grid_df)} CTA plateau combinations)")

    # 3. SMA Plateau & BTC Attribution Table
    plateau_df = run_sma_plateau_and_btc_attribution(
        panel, start_date=start_date, archived_only=archived_only
    )
    if not plateau_df.empty:
        plat_path = os.path.join(backtest_out_dir, "sma_plateau_btc_attribution.csv")
        plateau_df.to_csv(plat_path, index=False)
        print(f"Saved: {plat_path}")

    tot_ret = float(pstats.get("tot_ret_pct", 0.0))
    max_dd = float(pstats.get("max_dd_pct", 0.0))
    calmar = round(tot_ret / max_dd, 2) if max_dd > 1e-6 else 0.0

    summary_payload = {
        "strategy_mode": "multi_sma_cta_3pockets_40_50_60_hybrid50_fresh15_halfsma",
        "sma_pockets": [40, 50, 60],
        "best_sma": 50,
        "basket_size": 6,
        "long_basket_size": 3,
        "long_btc_core_weight": 0.50,
        "long_max_breakout_age": 15,
        "long_fast_exit_half_sma": True,
        "rank_window": 30,
        "rank_mode": "risk_adj",
        "target_ann_vol": 0.50,
        "catastrophe_atr_mult": 4.0,
        "start_date": start_date,
        "effective_eval_start": ens.get("common_eval_start", start_date),
        "archived_only": archived_only,
        "has_1h_stops": has_1h,
        "has_funding_data": has_funding,
        "tot_ret_pct": tot_ret,
        "ex_top1_tot_ret_pct": float(pstats.get("ex_top1_tot_ret_pct", 0.0)),
        "top1_trade_ret_pct": float(pstats.get("top1_trade_ret_pct", 0.0)),
        "sharpe": float(pstats.get("sharpe", 0.0)),
        "calmar": calmar,
        "win_rate_pct": float(pstats.get("win_rate_pct", 0.0)),
        "max_dd_pct": max_dd,
        "n_trades": int(pstats.get("n_trades", 0)),
        "funding_pnl_usd": float(pstats.get("funding_pnl_usd", 0.0)),
        "btc_attribution": btc_attr,
        "yearly_returns": yr_rets,
    }
    summary_path = os.path.join(backtest_out_dir, "backtest_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=4, ensure_ascii=False)
    print(f"Saved: {summary_path}")

    print(
        f"Done | 3-Pocket Ensemble (40/50/60): Ret={tot_ret:+.2f}% | "
        f"Sharpe={summary_payload['sharpe']:.2f} | Calmar={calmar:.2f} | DD=-{max_dd:.1f}%"
    )
    return summary_payload


def main():
    parser = argparse.ArgumentParser(description="Run Crypto Momentum 3-Pocket Multi-SMA CTA Offline Backtest.")
    parser.add_argument("--start-date", default="2023-01-01", help="Evaluation start date (YYYY-MM-DD).")
    parser.add_argument("--offline", action="store_true", help="Do not call Binance API; use local CSVs only.")
    parser.add_argument("--archived-only", action="store_true", help="Evaluate strictly on archived daily_universe.json days.")
    parser.add_argument("--top-n", type=int, default=20, help="Point-in-time Top-N universe size.")
    parser.add_argument("--data-root", default=None, help="Optional custom data/crypto directory.")
    args = parser.parse_args()

    run_offline_backtest(
        start_date=args.start_date,
        offline=args.offline,
        archived_only=args.archived_only,
        top_n=args.top_n,
        data_root=args.data_root,
    )


if __name__ == "__main__":
    main()

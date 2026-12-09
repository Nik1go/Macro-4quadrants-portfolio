"""
Offline Research & Backtest Generator for Crypto Momentum Strategy.

Runs on strictly closed candles using the corrected point-in-time universe,
common warmup-aligned evaluation dates, 00:05 UTC execution price modeling,
and filter ablation analysis.

Usage:
    airflow_venv/bin/python streamlit_app/momentum_BTC/backtest/run_backtest.py --start-date 2025-01-01
    airflow_venv/bin/python streamlit_app/momentum_BTC/backtest/run_backtest.py --offline --archived-only
"""

import argparse
import json
import os
import sys
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
momentum_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(os.path.dirname(momentum_dir))

if momentum_dir not in sys.path:
    sys.path.insert(0, momentum_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import data_fetcher as dfetch
import momentum_utils as mu
from event_study import (
    StrategyConfig,
    load_market_panel,
    run_event_and_portfolio_study,
    run_filter_ablation,
)


def run_offline_backtest(
    start_date: str = "2025-01-01",
    offline: bool = False,
    archived_only: bool = False,
    top_n: int = 20,
    data_root: str = None,
):
    print("=" * 65)
    print("Starting Corrected Crypto Momentum Research & Backtest...")
    print("=" * 65)

    alt_usdt_dir, _ = dfetch._get_data_dirs(data_root=data_root)
    crypto_data_dir = os.path.dirname(alt_usdt_dir)
    backtest_out_dir = os.path.join(crypto_data_dir, "backtest_results")
    os.makedirs(backtest_out_dir, exist_ok=True)

    if not offline:
        try:
            top_symbols, _ = dfetch.fetch_top_symbols(n=80, data_root=data_root)
        except Exception as e:
            print(f"⚠️ Network symbol refresh skipped ({e}), using local CSV symbols.")
            top_symbols = sorted(dfetch._existing_csv_symbols(alt_usdt_dir))
    else:
        top_symbols = sorted(dfetch._existing_csv_symbols(alt_usdt_dir))

    print(f"Symbols loaded: {len(top_symbols)} | Start date: {start_date} | Archived-only: {archived_only}")

    daily_univ_path = os.path.join(crypto_data_dir, "daily_universe.json")
    daily_universe_dict = {}
    if os.path.exists(daily_univ_path):
        with open(daily_univ_path, "r", encoding="utf-8") as f:
            daily_universe_dict = json.load(f)
        print(f"Loaded daily_universe.json snapshots: {len(daily_universe_dict)} archived days.")

    # 1. Full Multi-Parameter Grid Search (Short-only, No Skew, Basket 3 & 1 for comparison, common evaluation dates)
    results_df, best_params, pf, btc_close = mu.run_grid_search_simulation(
        symbols=top_symbols,
        start_date=start_date,
        sma_periods=[20, 30, 50, 80, 120],
        roll_lookbacks=[30, 60, 120, 180, 240],
        skew_threshs=[None],
        std_mults=[0.3, 0.5, 0.8],
        atr_mults=[2.0, 3.0],
        streak_limits=[2, 3],
        vol_filters=[True, False],
        basket_sizes=[3],
        allow_long=False,
        allow_short=True,
        fees_bps=6,
        slippage_bps=10,
        daily_universe_dict=daily_universe_dict,
        archived_only=archived_only,
        top_n=top_n,
        data_root=data_root,
    )

    grid_path = os.path.join(backtest_out_dir, "grid_search_results.csv")
    if results_df is not None and not results_df.empty:
        results_df.to_csv(grid_path, index=False)
        print(f"Saved: {grid_path} ({len(results_df)} combinations on identical dates)")

    # 2. Run Baseline Short-Only 3-Crypto Basket Event Study & Filter Ablation
    panel = load_market_panel(data_root=data_root, symbols=top_symbols)
    base_cfg = StrategyConfig(
        start_date=start_date,
        top_n=top_n,
        archived_only=archived_only,
        allow_long=False,
        allow_short=True,
        basket_size=3,
        sma_period=int(best_params[0]) if best_params else 50,
        roll_lookback=int(best_params[1]) if best_params else 120,
        use_skew_filter=False,
        skew_thresh=0.0,
        std_mult=float(best_params[3]) if best_params else 0.5,
        atr_mult=float(best_params[4]) if best_params else 2.0,
        streak_limit=int(best_params[5]) if best_params else 3,
        use_vol_filter=bool(best_params[6]) if best_params else True,
    )
    study = run_event_and_portfolio_study(panel, base_cfg)
    ablation_df, ablation_meta = run_filter_ablation(panel, base_cfg, target_horizon=5)

    events_path = os.path.join(backtest_out_dir, "events_log.csv")
    study["events_df"].to_csv(events_path, index=False)
    print(f"Saved: {events_path} ({len(study['events_df'])} events)")

    ablation_path = os.path.join(backtest_out_dir, "filter_ablation.csv")
    ablation_df.to_csv(ablation_path, index=False)
    print(f"Saved: {ablation_path}")

    if not study["equity_df"].empty:
        equity_path = os.path.join(backtest_out_dir, "equity_curves.csv")
        study["equity_df"].to_csv(equity_path)
        print(f"Saved: {equity_path}")

    pstats = study["portfolio_stats"]
    summary_payload = {
        "strategy_mode": "short_only_basket_3_no_skew",
        "basket_size": 3,
        "best_sma": int(base_cfg.sma_period),
        "best_lookback": int(base_cfg.roll_lookback),
        "best_std_mult": base_cfg.std_mult,
        "best_atr_mult": base_cfg.atr_mult,
        "best_streak_limit": base_cfg.streak_limit,
        "best_vol_filter": base_cfg.use_vol_filter,
        "start_date": start_date,
        "effective_eval_start": study["universe_quality"].get("effective_eval_start", start_date),
        "archived_only": archived_only,
        "tot_ret_pct": float(pstats.get("tot_ret_pct", 0.0)),
        "ex_top1_tot_ret_pct": float(pstats.get("ex_top1_tot_ret_pct", 0.0)),
        "top1_trade_ret_pct": float(pstats.get("top1_trade_ret_pct", 0.0)),
        "top1_pnl_share_pct": float(pstats.get("top1_pnl_share_pct", 0.0)),
        "sharpe": float(pstats.get("sharpe", 0.0)),
        "win_rate_pct": float(pstats.get("win_rate_pct", 0.0)),
        "max_dd_pct": float(pstats.get("max_dd_pct", 0.0)),
        "n_trades": int(pstats.get("n_trades", 0)),
        "n_events": int(len(study["events_df"])),
        "universe_quality": study["universe_quality"],
        "ablation_meta": ablation_meta,
    }
    summary_path = os.path.join(backtest_out_dir, "backtest_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=4, ensure_ascii=False)
    print(f"Saved: {summary_path}")

    if pf is not None and not pf.trades.records_readable.empty:
        trades_path = os.path.join(backtest_out_dir, "trades_log.csv")
        pf.trades.records_readable.to_csv(trades_path, index=False)
        print(f"Saved: {trades_path}")

    print("✅ Offline Research & Backtest completed successfully!")
    return summary_payload


def main():
    parser = argparse.ArgumentParser(description="Run corrected Crypto Momentum backtest & event study.")
    parser.add_argument("--start-date", default="2025-01-01", help="Evaluation start date (YYYY-MM-DD).")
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

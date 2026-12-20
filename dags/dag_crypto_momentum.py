"""
Airflow DAG: Crypto Momentum Trading Pipeline

Orchestrates the daily crypto momentum strategy:
1. fetch_data        — Download/update Top 20 + BTC klines from Binance (USDT + BTC pairs)
2. calc_indicators   — Compute BTC SMA, 5D returns, rolling stats, ALT/BTC SMAs
3. generate_signals  — Evaluate Long/Short entry & exit conditions
4. execute_orders    — Send orders to Binance Futures Testnet (dry-run by default)
5. update_monitoring — Update NAV history, execution logs, portfolio state

Schedule: Daily at 00:05 UTC (after daily candle close)
Trigger:  airflow dags trigger dag_crypto_momentum
"""

import os
import sys
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

# === Dynamic Paths Configuration ===
AIRFLOW_HOME = os.environ.get('AIRFLOW_HOME')
if AIRFLOW_HOME:
    PROJECT_ROOT = os.path.abspath(os.path.join(AIRFLOW_HOME, '..'))
else:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Add project paths for module imports
MOMENTUM_DIR = os.path.join(PROJECT_ROOT, 'streamlit_app', 'momentum_BTC')
if MOMENTUM_DIR not in sys.path:
    sys.path.insert(0, MOMENTUM_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# === Strategy Parameters (Validated Multi-SMA 3-Pocket Hybrid CTA Architecture - LS3_Hybrid50) ===
SMA_POCKETS = (40, 50, 60)      # Equal-weight 1/3 SMA40 + 1/3 SMA50 + 1/3 SMA60 pockets
SMA_PERIOD = 50                 # Reference SMA for indicator logging
ROLL_LOOKBACK = 120
BASKET_SIZE = 6                 # Up to 6 weakest Risk-Adjusted 30d Perp Shorts per pocket in BEAR
LONG_BASKET_SIZE = 3            # Up to 3 strongest Fresh Spot Alts per pocket in BULL Satellite
LONG_BTC_CORE_WEIGHT = 0.50     # BULL Hybrid: 50% Core Spot BTC + 50% Satellite Top-3 Fresh Spot Alts
LONG_MAX_BREAKOUT_AGE = 15      # Fresh breakout cap: ALT/BTC > SMA for <= 15 consecutive days
LONG_FAST_EXIT_HALF_SMA = True  # Fast exit on ALT/BTC < SMA/2 (SMA40->20, SMA50->25, SMA60->30)
RANK_WINDOW = 30                # 30-day Risk-Adjusted Momentum (return / realized vol)
TARGET_ANN_VOL = 0.50           # 50% annualized target vol (capped at 1.0x leverage)
CATASTROPHE_ATR_MULT = 4.0      # Wide 1H catastrophe stop (monitored hourly by dag_crypto_momentum_1h)
MIN_SHORT_FUNDING_ANN = -0.20
USE_NEUTRAL_SPREAD = False
NEUTRAL_SPREAD_GROSS = 1.0
START_DATE = "2020-01-01"
DRY_RUN = True                  # Set to False to execute on Binance Testnet

# === DAG Default Args ===
default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}


# === Task Functions ===

def task_fetch_data(**kwargs):
    """Task 1: Fetch strictly CLOSED crypto daily candles from Binance (re-reading yesterday + overlap)."""
    from data_fetcher import fetch_all_crypto_data

    print("=" * 60)
    print("TASK 1: Fetching closed crypto klines from Binance (00:05 UTC safe)...")
    print("=" * 60)

    results = fetch_all_crypto_data(start_date=START_DATE, overlap_days=3, resume=True)

    n_usdt = len(results.get("ALT_USDT", {}))
    n_btc = len(results.get("ALT_BTC", {}))
    closed_dt = results.get("target_closed_date", "N/A")
    print(f"\n✅ Fetch complete up to closed day {closed_dt}: {n_usdt} USDT pairs, {n_btc} BTC pairs")

    return results


def task_calc_indicators(**kwargs):
    """Task 2: Calculate all technical indicators."""
    import pandas as pd
    from indicators.calc_indicators import compute_all_indicators

    print("=" * 60)
    print("TASK 2: Computing indicators...")
    print("=" * 60)

    indicators = compute_all_indicators(
        sma_period=SMA_PERIOD,
        roll_lookback=ROLL_LOOKBACK
    )

    # Log summary
    btc_close = indicators["btc_close"].iloc[-1]
    btc_sma = indicators["btc_sma"].iloc[-1]
    btc_ret = indicators["btc_ret_5d"].iloc[-1]
    btc_med = indicators["btc_median"].iloc[-1]
    btc_std = indicators["btc_std"].iloc[-1]
    above = indicators["btc_above_sma_2d"].iloc[-1]
    below = indicators["btc_below_sma_2d"].iloc[-1]

    short_threshold = btc_med - 0.5 * btc_std
    vol_ok = bool(indicators.get("btc_vol_confirm", pd.Series([True])).iloc[-1])

    print(f"\n BTC Close: ${btc_close:,.0f}")
    print(f" BTC SMA({SMA_PERIOD}): ${btc_sma:,.0f}")
    print(f" BTC 5D Return: {btc_ret:.2%}")
    print(f" Rolling Median (5D): {btc_med:.2%} | StdDev: {btc_std:.2%}")
    print(f" Short Threshold (Med - 0.5s): {short_threshold:.2%}  {'TRIGGERED' if btc_ret < short_threshold else 'Not met'}")
    print(f" BTC < SMA (2d): {below} | Volume > SMA(20): {vol_ok}")

    # Preview: Top 3 Short altcoins selected (Short-only, no Skewness)
    today_idx = len(indicators["btc_ret_5d"]) - 1
    today = indicators["btc_ret_5d"].index[today_idx]
    alt_btc_cols = list(indicators["alt_btc_closes"].columns)

    short_conditions_met = (btc_ret < short_threshold) and below and vol_ok
    print(f"\n{'-' * 50}")
    if short_conditions_met:
        short_filtered = []
        for sym in alt_btc_cols:
            if sym in indicators["alt_btc_below_sma_2d"].columns:
                if indicators["alt_btc_below_sma_2d"].at[today, sym]:
                    usdt_sym = sym.replace("BTC", "USDT")
                    if usdt_sym in indicators["ret_3d"].columns:
                        ret_val = indicators["ret_3d"].at[today, usdt_sym]
                        if pd.notna(ret_val):
                            short_filtered.append((usdt_sym, ret_val))
        if short_filtered:
            short_filtered.sort(key=lambda x: x[1])
            top_picks = short_filtered[:BASKET_SIZE]
            print(f"SHORT BASKET PREVIEW - {len(short_filtered)} eligible alts, top {len(top_picks)} selected:")
            for idx, (sym, ret) in enumerate(top_picks, 1):
                print(f"   {idx}. {sym:<12s}  3D ret: {ret:+.2%}")
        else:
            print("SHORT: BTC conditions met, no alt passes ALT/BTC < SMA (2d)")
    else:
        print("SHORT: Pas de signal (conditions BTC non remplies)")
    print(f"{'-' * 50}")

    # Store indicators in XCom (serializable summary only)
    kwargs['ti'].xcom_push(key='btc_close', value=float(btc_close))
    kwargs['ti'].xcom_push(key='btc_sma', value=float(btc_sma))

    return "indicators_computed"


def task_generate_signals(**kwargs):
    """Task 3: Generate Multi-SMA 3-Pocket Hybrid CTA signals (LS3_Hybrid50: 50% BTC + 50% Top-3 Fresh Alts in BULL / Top-6 Shorts in BEAR)."""
    from signals.generate_signals import generate_multi_sma_cta_signals

    print("=" * 60)
    print(
        f" TASK 3: Generating Multi-SMA Hybrid CTA signals "
        f"(pockets={SMA_POCKETS}, Long=50%BTC+50%Top{LONG_BASKET_SIZE} Fresh<={LONG_MAX_BREAKOUT_AGE}d Exit=SMA/2, "
        f"Short=Top{BASKET_SIZE}, VT={int(TARGET_ANN_VOL*100)}%)..."
    )
    print("=" * 60)

    report, state = generate_multi_sma_cta_signals(
        smas=SMA_POCKETS,
        basket_size=BASKET_SIZE,
        long_basket_size=LONG_BASKET_SIZE,
        long_btc_core_weight=LONG_BTC_CORE_WEIGHT,
        long_max_breakout_age=LONG_MAX_BREAKOUT_AGE,
        long_fast_exit_half_sma=LONG_FAST_EXIT_HALF_SMA,
        rank_window=RANK_WINDOW,
        target_ann_vol=TARGET_ANN_VOL,
        catastrophe_atr_mult=CATASTROPHE_ATR_MULT,
        min_short_funding_3d_ann=MIN_SHORT_FUNDING_ANN,
        use_neutral_spread=USE_NEUTRAL_SPREAD,
        neutral_spread_gross=NEUTRAL_SPREAD_GROSS,
    )

    print(f"\n Date: {report['date']} | Regimes: {report.get('pocket_regimes')}")
    print(f" Exits: {len(report['exits'])}")
    for ex in report['exits']:
        print(f"   -> [SMA{ex.get('pocket_sma')}] {ex['side'].upper()} EXIT {ex['symbol']} ({ex['reason']})")

    print(f" Entries: {len(report['entries'])}")
    for entry in report['entries']:
        print(
            f"   -> [SMA{entry.get('pocket_sma')} | {entry.get('venue', '').upper()}] "
            f"{entry['side'].upper()} ENTRY {entry['symbol']} @ ${entry['entry_price']:,.2f} (${entry['size_cash']:,.2f})"
        )

    print(f" Cash remaining: ${state['cash']:,.2f} | Pockets: {state.get('pockets')}")
    print(f" Open positions: {len(state['positions'])}")

    kwargs['ti'].xcom_push(key='signal_report', value=report)
    return report


def task_execute_orders(**kwargs):
    """Task 4: Execute orders on Binance Testnet."""
    from execution.binance_executor import execute_signals

    print("=" * 60)
    print(f" TASK 4: Executing orders ({'DRY RUN' if DRY_RUN else 'LIVE TESTNET'})...")
    print("=" * 60)

    ti = kwargs['ti']
    signal_report = ti.xcom_pull(task_ids='generate_signals', key='signal_report')

    if not signal_report:
        print("⚠️ No signal report found — skipping execution")
        return None

    execution_log = execute_signals(signal_report, dry_run=DRY_RUN)

    n_orders = len(execution_log.get("orders", []))
    print(f"\n✅ Execution complete: {n_orders} orders processed")

    kwargs['ti'].xcom_push(key='execution_log', value=execution_log)
    return execution_log


def task_update_monitoring(**kwargs):
    """Task 5: Update monitoring data (NAV, logs)."""
    from indicators.calc_indicators import compute_all_indicators
    from monitoring.portfolio_tracker import update_monitoring

    print("=" * 60)
    print(" TASK 5: Updating monitoring...")
    print("=" * 60)

    ti = kwargs['ti']
    signal_report = ti.xcom_pull(task_ids='generate_signals', key='signal_report')
    execution_log = ti.xcom_pull(task_ids='execute_orders', key='execution_log')

    if not signal_report:
        print("⚠️ No signal report — skipping monitoring update")
        return

    # Reload indicators for current prices
    indicators = compute_all_indicators(
        sma_period=SMA_PERIOD,
        roll_lookback=ROLL_LOOKBACK
    )

    nav = update_monitoring(signal_report, execution_log or {}, indicators)
    print(f"\n Monitoring updated — NAV: ${nav:,.2f}")

    return nav


# === DAG Definition ===
with DAG(
    dag_id='dag_crypto_momentum',
    default_args=default_args,
    description='Crypto Momentum Trading Pipeline (Long & Short) — Top 20 Altcoins',
    schedule='5 0 * * *',  # Daily at 00:05 UTC
    catchup=False,
    max_active_runs=1,
    tags=['crypto', 'momentum', 'trading'],
) as dag:

    fetch_data = PythonOperator(
        task_id='fetch_data',
        python_callable=task_fetch_data,
    )

    calc_indicators = PythonOperator(
        task_id='calc_indicators',
        python_callable=task_calc_indicators,
    )

    generate_signals = PythonOperator(
        task_id='generate_signals',
        python_callable=task_generate_signals,
    )

    execute_orders = PythonOperator(
        task_id='execute_orders',
        python_callable=task_execute_orders,
    )

    update_monitor = PythonOperator(
        task_id='update_monitoring',
        python_callable=task_update_monitoring,
    )

    # Offline research & backtest generator (uses the freshly synced local CSVs without double-fetching)
    run_offline_backtest = BashOperator(
        task_id='generate_offline_backtest',
        bash_command=f'{sys.executable} {os.path.join(PROJECT_ROOT, "streamlit_app", "momentum_BTC", "backtest", "run_backtest.py")} --offline',
    )

    # Task dependencies: linear pipeline
    fetch_data >> calc_indicators >> generate_signals >> execute_orders >> update_monitor >> run_offline_backtest

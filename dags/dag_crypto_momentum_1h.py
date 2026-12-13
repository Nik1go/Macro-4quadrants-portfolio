"""
Airflow DAG: Crypto Momentum 1H Intraday, Live 1H Stops & Futures Data Pipeline

Orchestrates every hour at XX:05 UTC:
1. fetch_1h_data                 - Fetch strictly CLOSED 1H klines (Parquet, 6h overlap, resumable)
2. check_1h_live_stops           - Evaluate exact 1H ATR trailing stops on open positions in state.json
3. fetch_futures_funding_sentiment - Update Binance Futures 8h Funding Rate & archive 1H Open Interest + Whale/Retail L/S ratios
4. refresh_1h_research           - Refresh 1H VAR/SVAR & intraday impulse study (once daily at 00:05 UTC or if missing)

Schedule: Hourly at XX:05 UTC (5 * * * *)
Trigger:  airflow dags trigger dag_crypto_momentum_1h
"""

import os
import sys
from datetime import datetime, timedelta, timezone

from airflow import DAG
from airflow.operators.python import PythonOperator

AIRFLOW_HOME = os.environ.get("AIRFLOW_HOME")
if AIRFLOW_HOME:
    PROJECT_ROOT = os.path.abspath(os.path.join(AIRFLOW_HOME, ".."))
else:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MOMENTUM_DIR = os.path.join(PROJECT_ROOT, "streamlit_app", "momentum_BTC")
if MOMENTUM_DIR not in sys.path:
    sys.path.insert(0, MOMENTUM_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

START_DATE_1H = "2023-01-01"

default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "start_date": datetime(2024, 1, 1),
    "retries": 2,
    "retry_delay": timedelta(minutes=3),
}


def task_fetch_1h_data(**kwargs):
    """Task 1: Fetch strictly CLOSED 1H candles from Binance (re-reading last 6h)."""
    from data_fetcher_1h import run_1h_collection

    print("=" * 60)
    print("TASK 1 (1H): Fetching closed hourly klines from Binance (XX:05 UTC safe)...")
    print("=" * 60)

    res = run_1h_collection(
        mode="update",
        start_date=START_DATE_1H,
        overlap_hours=6,
        include_btc_pairs=True,
        use_vision=False,  # Incremental updates only need a 6h REST tail (1 call/symbol)
        resume=True,
    )
    print(
        f"1H fetch complete up to {res.get('target_closed_hour')}: "
        f"{len(res.get('ALT_USDT', {}))} USDT, {len(res.get('ALT_BTC', {}))} BTC pairs."
    )
    return res.get("target_closed_hour")


def task_check_1h_live_stops(**kwargs):
    """
    Task 2: Monitor exact 1H ATR catastrophe stops on any open positions in data/crypto/state.json,
    then record an hourly Mark-to-Market position check & NAV snapshot (`nav_history_intraday.csv`).
    """
    from signals.generate_signals import evaluate_1h_intraday_stops
    from monitoring.portfolio_tracker import update_intraday_monitoring

    print("=" * 60)
    print("TASK 2 (1H): Checking intraday 1H ATR catastrophe stops (default 4.0x) & updating hourly NAV...")
    print("=" * 60)

    res = evaluate_1h_intraday_stops(atr_period=14, atr_mult=4.0)
    triggered = res.get("triggered", [])
    print(f"1H Live Stop Check: checked={res.get('checked', 0)} positions, triggered={len(triggered)}")

    summary = update_intraday_monitoring(
        source="dag_1h",
        triggered_stops=triggered,
    )
    print(
        f"1H Live MtM Snapshot: NAV=${summary.get('nav', 0.0):,.2f} | "
        f"uPnL=${summary.get('unrealized_pnl', 0.0):+,.2f} | "
        f"Open={summary.get('n_positions', 0)}"
    )
    return len(triggered)


def task_fetch_futures_funding_sentiment(**kwargs):
    """Task 3: Update Binance Futures Funding Rate & archive 1H Open Interest + Whale/Retail L/S ratios."""
    from futures_data_fetcher import run_futures_collection

    print("=" * 60)
    print("TASK 3 (Futures): Updating Funding Rates & Archiving OI / Whale-Retail L/S ratios...")
    print("=" * 60)

    summary = run_futures_collection(
        mode="update",
        start_date=START_DATE_1H,
        include_sentiment=True,
        sentiment_period="1h",
    )
    return f"funding={summary.get('funding_updated', 0)},sentiment={summary.get('sentiment_updated', 0)}"


def task_refresh_1h_research(**kwargs):
    """Task 4: Recompute 1H VAR/SVAR and intraday impulse study at 00:05 UTC (or if not yet generated)."""
    from lead_lag_var_1h import run_full_1h_research_suite

    summary_path = os.path.join(PROJECT_ROOT, "data", "crypto_1h", "research_1h", "var_svar_1h_summary.json")
    now_utc = datetime.now(timezone.utc)
    if os.path.exists(summary_path) and now_utc.hour != 0:
        print(f"Skipping heavy 1H research refresh at {now_utc.strftime('%H:%M')} UTC (scheduled at 00:05 UTC).")
        return "skipped_intraday"

    print("=" * 60)
    print("TASK 4 (1H): Running 1H VAR/SVAR and Intraday Impulse Event Study...")
    print("=" * 60)
    payload = run_full_1h_research_suite(start_date=START_DATE_1H)
    return f"refreshed_{payload.get('n_hours_panel', 0)}_hours"


with DAG(
    dag_id="dag_crypto_momentum_1h",
    default_args=default_args,
    description="Crypto Momentum 1H Collector, Intraday 1H ATR Stops, Futures Funding/OI Archiver & SVAR Research",
    schedule="5 * * * *",
    catchup=False,
    max_active_runs=1,
    tags=["crypto", "momentum", "1h", "intraday", "futures"],
) as dag:
    fetch_1h = PythonOperator(
        task_id="fetch_1h_data",
        python_callable=task_fetch_1h_data,
    )

    check_stops_1h = PythonOperator(
        task_id="check_1h_live_stops",
        python_callable=task_check_1h_live_stops,
    )

    fetch_futures = PythonOperator(
        task_id="fetch_futures_funding_sentiment",
        python_callable=task_fetch_futures_funding_sentiment,
    )

    research_1h = PythonOperator(
        task_id="refresh_1h_research",
        python_callable=task_refresh_1h_research,
    )

    fetch_1h >> check_stops_1h >> fetch_futures >> research_1h

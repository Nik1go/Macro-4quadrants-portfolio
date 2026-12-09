"""
Airflow DAG: Crypto Momentum 1H Intraday Pipeline

Orchestrates the hourly (1H) closed-candle collection and daily 1H VAR/SVAR & impulse refresh:
1. fetch_1h_data       - Incrementally fetch strictly CLOSED 1H klines (Parquet, 6h overlap, resumable)
2. refresh_1h_research - Refresh 1H VAR/SVAR & intraday BTC impulse study (once daily at 00:05 UTC or if missing)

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


def task_refresh_1h_research(**kwargs):
    """Task 2: Recompute 1H VAR/SVAR and intraday impulse study at 00:05 UTC (or if not yet generated)."""
    from lead_lag_var_1h import run_full_1h_research_suite

    summary_path = os.path.join(PROJECT_ROOT, "data", "crypto_1h", "research_1h", "var_svar_1h_summary.json")
    now_utc = datetime.now(timezone.utc)
    if os.path.exists(summary_path) and now_utc.hour != 0:
        print(f"Skipping heavy 1H research refresh at {now_utc.strftime('%H:%M')} UTC (scheduled at 00:05 UTC).")
        return "skipped_intraday"

    print("=" * 60)
    print("TASK 2 (1H): Running 1H VAR/SVAR and Intraday Impulse Event Study...")
    print("=" * 60)
    payload = run_full_1h_research_suite(start_date=START_DATE_1H)
    return f"refreshed_{payload.get('n_hours_panel', 0)}_hours"


with DAG(
    dag_id="dag_crypto_momentum_1h",
    default_args=default_args,
    description="Crypto Momentum 1H Closed-Candle Collector & Intraday VAR/SVAR Research",
    schedule="5 * * * *",
    catchup=False,
    max_active_runs=1,
    tags=["crypto", "momentum", "1h", "intraday"],
) as dag:
    fetch_1h = PythonOperator(
        task_id="fetch_1h_data",
        python_callable=task_fetch_1h_data,
    )

    research_1h = PythonOperator(
        task_id="refresh_1h_research",
        python_callable=task_refresh_1h_research,
    )

    fetch_1h >> research_1h

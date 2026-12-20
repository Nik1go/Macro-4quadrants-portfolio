"""
Binance Executor Module for Crypto Momentum Strategy.
Handles order placement via Binance Futures Testnet API.

Testnet URLs:
- Futures: https://testnet.binancefuture.com
- API: https://testnet.binancefuture.com/fapi/v1

For now, this module logs orders locally (dry-run mode).
To activate live paper trading, set BINANCE_TESTNET_API_KEY and BINANCE_TESTNET_SECRET
in environment variables or .env file.
"""

import os
import json
import time
import hmac
import hashlib
import requests
from datetime import datetime
from urllib.parse import urlencode


# Binance Futures Testnet endpoints
TESTNET_BASE = "https://testnet.binancefuture.com"
TESTNET_ORDER_URL = f"{TESTNET_BASE}/fapi/v1/order"
TESTNET_ACCOUNT_URL = f"{TESTNET_BASE}/fapi/v2/account"


def _get_api_credentials():
    """Load API credentials from environment or .env file."""
    api_key = os.environ.get("BINANCE_TESTNET_API_KEY", "")
    api_secret = os.environ.get("BINANCE_TESTNET_SECRET", "")
    return api_key, api_secret


def _sign_request(params, secret):
    """Sign request parameters with HMAC SHA256."""
    query_string = urlencode(params)
    signature = hmac.new(
        secret.encode("utf-8"),
        query_string.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()
    return signature


def _get_execution_logs_dir(crypto_dir=None):
    """Resolve execution logs directory."""
    if crypto_dir is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
        crypto_dir = os.path.join(project_root, "data", "crypto")
    logs_dir = os.path.join(crypto_dir, "execution_logs")
    os.makedirs(logs_dir, exist_ok=True)
    return logs_dir


def _merge_execution_log(log_path, execution_log):
    """
    Persist execution log without wiping orders recorded earlier on the same date
    (e.g., if a DAG is manually re-triggered after positions were already opened).
    """
    existing_orders = []
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                prev = json.load(f)
            if isinstance(prev, dict) and isinstance(prev.get("orders"), list):
                existing_orders = prev["orders"]
        except Exception:
            existing_orders = []

    new_orders = execution_log.get("orders", [])
    if existing_orders:
        seen = {
            (
                o.get("signal_type"),
                o.get("pocket_sma"),
                o.get("symbol"),
                o.get("side"),
                round(float(o.get("quantity", o.get("qty", 0.0)) or 0.0), 6),
                round(float(o.get("entry_price") or 0.0), 6),
                round(float(o.get("exit_price") or 0.0), 6),
                o.get("reason", ""),
                o.get("stop_bar_utc", ""),
            )
            for o in existing_orders
        }
        merged = list(existing_orders)
        for o in new_orders:
            key = (
                o.get("signal_type"),
                o.get("pocket_sma"),
                o.get("symbol"),
                o.get("side"),
                round(float(o.get("quantity", o.get("qty", 0.0)) or 0.0), 6),
                round(float(o.get("entry_price") or 0.0), 6),
                round(float(o.get("exit_price") or 0.0), 6),
                o.get("reason", ""),
                o.get("stop_bar_utc", ""),
            )
            if key not in seen:
                merged.append(o)
                seen.add(key)
        execution_log["orders"] = merged

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(execution_log, f, indent=2, default=str)
    return execution_log


def append_intraday_stop_orders(triggered_events, crypto_dir=None, dry_run=True):
    """
    Record intraday 1H catastrophe/trailing stop exits directly into execution_logs/{date}.json
    so the order ledger remains 100% consistent with state.json.
    """
    if not triggered_events:
        return []

    logs_dir = _get_execution_logs_dir(crypto_dir=crypto_dir)
    by_date = {}
    for ev in triggered_events:
        bar_utc = str(ev.get("stop_bar_utc") or ev.get("timestamp_utc") or datetime.utcnow().strftime("%Y-%m-%d"))
        date_str = bar_utc[:10]
        pos_side = str(ev.get("side", "short")).lower()
        side_action = "SELL" if pos_side == "long" else "BUY"
        qty = float(ev.get("qty", 0.0) or 0.0)
        order = {
            "symbol": ev.get("symbol", ""),
            "side": side_action,
            "quantity": round(qty, 6),
            "qty": round(qty, 6),
            "type": "STOP_MARKET_1H",
            "timestamp": ev.get("timestamp_utc") or datetime.utcnow().isoformat(),
            "stop_bar_utc": str(ev.get("stop_bar_utc", "")),
            "dry_run": dry_run,
            "status": "DRY_RUN" if dry_run else "FILLED",
            "signal_type": "stop_1h",
            "position_side": pos_side,
            "pocket_sma": ev.get("pocket_sma"),
            "venue": ev.get("venue", "spot" if pos_side == "long" else "perp"),
            "reason": ev.get("reason", "atr_catastrophe_stop_1h"),
            "entry_price": ev.get("entry_price"),
            "exit_price": ev.get("exit_price"),
            "trade_pnl": ev.get("trade_pnl"),
            "atr_14d": ev.get("atr_14d"),
        }
        by_date.setdefault(date_str, []).append(order)

    saved = []
    for date_str, orders in by_date.items():
        log_path = os.path.join(logs_dir, f"{date_str}.json")
        payload = {
            "date": date_str,
            "timestamp": datetime.utcnow().isoformat(),
            "dry_run": dry_run,
            "orders": orders,
        }
        saved.append(_merge_execution_log(log_path, payload))
    return saved


def place_order(symbol, side, quantity, order_type="MARKET", dry_run=True):
    """
    Place an order on Binance Futures Testnet.
    
    Args:
        symbol: Trading pair (e.g., "ETHUSDT")
        side: "BUY" or "SELL"
        quantity: Amount to trade
        order_type: "MARKET" or "LIMIT"
        dry_run: If True, only log the order without sending to Binance
        
    Returns:
        dict with order result
    """
    order_info = {
        "symbol": symbol,
        "side": side,
        "quantity": round(quantity, 6),
        "type": order_type,
        "timestamp": datetime.utcnow().isoformat(),
        "dry_run": dry_run,
    }

    if dry_run:
        order_info["status"] = "DRY_RUN"
        order_info["message"] = "Order logged locally (dry-run mode)"
        print(f"  🔸 DRY RUN: {side} {quantity:.6f} {symbol}")
        return order_info

    # Live Testnet execution
    api_key, api_secret = _get_api_credentials()
    if not api_key or not api_secret:
        order_info["status"] = "ERROR"
        order_info["message"] = "Missing BINANCE_TESTNET_API_KEY or BINANCE_TESTNET_SECRET"
        print(f"  ❌ Missing API credentials for {symbol}")
        return order_info

    params = {
        "symbol": symbol,
        "side": side,
        "type": order_type,
        "quantity": round(quantity, 6),
        "timestamp": int(time.time() * 1000),
    }
    params["signature"] = _sign_request(params, api_secret)

    headers = {"X-MBX-APIKEY": api_key}

    try:
        r = requests.post(TESTNET_ORDER_URL, params=params, headers=headers, timeout=10)
        r.raise_for_status()
        result = r.json()
        order_info["status"] = "FILLED"
        order_info["response"] = result
        print(f"  ✅ ORDER FILLED: {side} {quantity:.6f} {symbol}")
    except Exception as e:
        order_info["status"] = "ERROR"
        order_info["message"] = str(e)
        print(f"  ❌ ORDER FAILED: {side} {quantity:.6f} {symbol} — {e}")

    return order_info


def execute_signals(signal_report, dry_run=True, crypto_dir=None):
    """
    Execute all signals from a signal report.
    Preserves pocket_sma & venue metadata and merges safely into execution_logs/{date}.json
    so re-running the DAG on the same day NEVER erases previously executed orders.
    """
    execution_log = {
        "date": signal_report["date"],
        "timestamp": datetime.utcnow().isoformat(),
        "dry_run": dry_run,
        "orders": [],
    }

    # Process exits
    for ex in signal_report.get("exits", []):
        symbol = ex["symbol"]
        side_action = "SELL" if ex["side"] == "long" else "BUY"  # Close position
        qty = ex.get("qty", 0)

        order = place_order(symbol, side_action, qty, dry_run=dry_run)
        order["signal_type"] = "exit"
        order["position_side"] = ex.get("side", "")
        order["pocket_sma"] = ex.get("pocket_sma")
        order["venue"] = ex.get("venue", "spot" if ex.get("side") == "long" else "perp")
        order["reason"] = ex.get("reason", "unknown")
        order["qty"] = qty
        order["entry_price"] = ex.get("entry_price")
        order["exit_price"] = ex.get("exit_price")
        order["trade_pnl"] = ex.get("trade_pnl")
        order["exit_value"] = ex.get("exit_value")
        execution_log["orders"].append(order)

    # Process entries
    for entry in signal_report.get("entries", []):
        symbol = entry["symbol"]
        side_action = "BUY" if entry["side"] == "long" else "SELL"
        qty = entry.get("qty", 0)

        order = place_order(symbol, side_action, qty, dry_run=dry_run)
        order["signal_type"] = "entry"
        order["position_side"] = entry["side"]
        order["pocket_sma"] = entry.get("pocket_sma")
        order["venue"] = entry.get("venue", "spot" if entry.get("side") == "long" else "perp")
        order["is_spread"] = bool(entry.get("is_spread", False))
        order["qty"] = qty
        order["entry_price"] = entry.get("entry_price")
        order["entry_timestamp_utc"] = entry.get("entry_timestamp_utc") or order["timestamp"]
        order["size_cash"] = entry.get("size_cash")
        execution_log["orders"].append(order)

    # Merge-save execution log (never wipe previous orders from the same date)
    logs_dir = _get_execution_logs_dir(crypto_dir=crypto_dir)
    log_path = os.path.join(logs_dir, f"{signal_report['date']}.json")
    merged_log = _merge_execution_log(log_path, execution_log)

    n_new = len(signal_report.get("exits", [])) + len(signal_report.get("entries", []))
    n_total = len(merged_log.get("orders", []))
    mode = "DRY RUN" if dry_run else "LIVE"
    print(f"  Execution log saved: {n_new} new / {n_total} total orders on {signal_report['date']} ({mode})")

    return merged_log

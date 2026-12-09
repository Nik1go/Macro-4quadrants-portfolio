"""
Intraday (1H) Lead-Lag VAR / SVAR & BTC Impulse Event Study.

Answers whether a Bitcoin impulse produces an exploitable intraday delayed reaction
on altcoins over +1h .. +24h AFTER the closed-candle decision time (HH:05 UTC):
1. Hourly AR(p) vs Bivariate VAR(p) out-of-sample forecast test on post-HH:05 tradable
   hourly returns (Diebold-Mariano HAC test + OOS net-of-costs simulation).
2. Intraday SVAR Cholesky IRF over h = 0h (same hour, before entry) vs h = +1h .. +24h,
   with variable ordering reversal check ([BTC, ALT] vs [ALT, BTC]).
3. Intraday 1H Impulse Event Study (Short & Long BTC impulses over 4h window, selecting
   Top-3 eligible altcoins on ALT/BTC trend, net forward returns at +1h, +2h, +4h, +8h,
   +12h, +24h vs BTC same-direction and eligible basket with overlap-adjusted 95% CIs).

Usage on VPS:
    ./airflow_venv/bin/python streamlit_app/momentum_BTC/lead_lag_var_1h.py --start-date 2023-01-01
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import data_fetcher as dfetch_daily
import data_fetcher_1h as dfetch_1h

DIFFUSIVE_5M_OF_1H = float(np.sqrt(5.0 / 60.0))  # ~0.288675 (5 min out of 60 min)
HORIZONS_1H = (1, 2, 4, 8, 12, 24)
DEFAULT_1H_TARGETS = (
    "DYNAMIC_BASKET_1H",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "SUIUSDT",
)


@dataclass
class HourlyMarketPanel:
    timestamps: pd.DatetimeIndex
    usdt_open: pd.DataFrame
    usdt_high: pd.DataFrame
    usdt_low: pd.DataFrame
    usdt_close: pd.DataFrame
    usdt_quote_vol: pd.DataFrame
    fresh_usdt: pd.DataFrame
    alt_btc_close: pd.DataFrame
    fresh_btc: pd.DataFrame
    daily_universe: Dict[str, dict]


def load_hourly_panel(
    data_root_1h: Optional[str] = None,
    daily_data_root: Optional[str] = None,
    start_date: Optional[str] = None,
    symbols: Optional[List[str]] = None,
) -> HourlyMarketPanel:
    """Load 1H Parquet datasets from `data/crypto_1h/` into an aligned panel without unbounded ffill."""
    root_1h, alt_u_dir, alt_b_dir = dfetch_1h._get_1h_dirs(data_root_1h)
    daily_u_dir, _ = dfetch_daily._get_data_dirs(data_root=daily_data_root)
    daily_root = os.path.dirname(daily_u_dir)

    daily_universe = {}
    du_path = os.path.join(daily_root, "daily_universe.json")
    if os.path.exists(du_path):
        try:
            with open(du_path, "r", encoding="utf-8") as f:
                daily_universe = json.load(f)
        except Exception:
            daily_universe = {}

    if symbols is None:
        usdt_syms = sorted(dfetch_1h._existing_parquet_symbols(alt_u_dir))
    else:
        usdt_syms = sorted(set(symbols) | {"BTCUSDT"})

    btc_path = os.path.join(alt_u_dir, "BTCUSDT.parquet")
    if not os.path.exists(btc_path):
        raise ValueError(f"BTCUSDT.parquet not found in {alt_u_dir}. Run data_fetcher_1h.py --mode backfill first.")

    s_ts = pd.Timestamp(start_date) if start_date else None
    opens, highs, lows, closes, qvols, fresh_u = {}, {}, {}, {}, {}, {}

    for sym in usdt_syms:
        p = os.path.join(alt_u_dir, f"{sym}.parquet")
        if not os.path.exists(p):
            continue
        try:
            df = pd.read_parquet(p)
            if df.empty or "timestamp" not in df.columns:
                continue
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            if s_ts is not None:
                # Load 14 days of extra warmup prior to start_date
                df = df[df["timestamp"] >= s_ts - pd.Timedelta(days=14)]
            if df.empty:
                continue
            df = df.drop_duplicates(subset=["timestamp"], keep="last").set_index("timestamp").sort_index()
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
            typ = (o + h.fillna(c) + l.fillna(c) + c) / 4.0
            qv = qv_raw.where(qv_raw.notna() & (qv_raw > 0), typ * v)

            opens[sym] = o.where(valid)
            highs[sym] = h.where(valid)
            lows[sym] = l.where(valid)
            closes[sym] = c.where(valid)
            qvols[sym] = qv.where(valid, 0.0)
            fresh_u[sym] = valid
        except Exception:
            continue

    if "BTCUSDT" not in closes:
        raise ValueError("BTCUSDT 1H series is empty after filtering.")

    btc_index = closes["BTCUSDT"].dropna().index.sort_values()
    usdt_open = pd.DataFrame(opens).reindex(btc_index)
    usdt_high = pd.DataFrame(highs).reindex(btc_index)
    usdt_low = pd.DataFrame(lows).reindex(btc_index)
    usdt_close = pd.DataFrame(closes).reindex(btc_index)
    usdt_quote_vol = pd.DataFrame(qvols).reindex(btc_index).fillna(0.0)
    fresh_usdt = pd.DataFrame(fresh_u).reindex(btc_index).astype("boolean").fillna(False).astype(bool)

    btc_closes, fresh_b = {}, {}
    if os.path.exists(alt_b_dir):
        for sym in usdt_close.columns:
            if sym == "BTCUSDT" or not sym.endswith("USDT"):
                continue
            bsym = sym[:-4] + "BTC"
            bp = os.path.join(alt_b_dir, f"{bsym}.parquet")
            if not os.path.exists(bp):
                continue
            try:
                bdf = pd.read_parquet(bp)
                if bdf.empty or "timestamp" not in bdf.columns:
                    continue
                bdf["timestamp"] = pd.to_datetime(bdf["timestamp"])
                if s_ts is not None:
                    bdf = bdf[bdf["timestamp"] >= s_ts - pd.Timedelta(days=14)]
                if bdf.empty:
                    continue
                bdf = bdf.drop_duplicates(subset=["timestamp"], keep="last").set_index("timestamp").sort_index()
                bc = pd.to_numeric(bdf["close"], errors="coerce")
                bv = pd.to_numeric(bdf["volume"], errors="coerce").fillna(1.0) if "volume" in bdf.columns else pd.Series(1.0, index=bdf.index)
                bvalid = bc.notna() & (bc > 0) & (bv > 0)
                btc_closes[bsym] = bc.where(bvalid)
                fresh_b[bsym] = bvalid
            except Exception:
                continue

    alt_btc_close = pd.DataFrame(btc_closes).reindex(btc_index)
    fresh_btc = pd.DataFrame(fresh_b).reindex(btc_index).astype("boolean").fillna(False).astype(bool)

    return HourlyMarketPanel(
        timestamps=btc_index,
        usdt_open=usdt_open,
        usdt_high=usdt_high,
        usdt_low=usdt_low,
        usdt_close=usdt_close,
        usdt_quote_vol=usdt_quote_vol,
        fresh_usdt=fresh_usdt,
        alt_btc_close=alt_btc_close,
        fresh_btc=fresh_btc,
        daily_universe=daily_universe,
    )


def _daily_top_n_universe_for_hours(panel: HourlyMarketPanel, top_n: int = 20) -> Dict[str, List[str]]:
    """
    Map each calendar date `YYYY-MM-DD` to its point-in-time Top-N active USDT altcoins known
    BEFORE that date starts (archived daily_universe[d-1] if available, else 30-day rolling USDT volume).
    """
    alt_cols = [c for c in panel.usdt_quote_vol.columns if c != "BTCUSDT" and not dfetch_daily._is_excluded(c)]
    if not alt_cols:
        return {}
    daily_vol = panel.usdt_quote_vol[alt_cols].resample("D").sum()
    roll_30d = daily_vol.rolling(30, min_periods=3).mean().shift(1)

    univ_by_day: Dict[str, List[str]] = {}
    for day_ts in roll_30d.index:
        prev_str = (day_ts - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        day_str = day_ts.strftime("%Y-%m-%d")
        if prev_str in panel.daily_universe:
            snaps = [
                s for s in panel.daily_universe[prev_str].get("usdt_symbols", [])
                if s in alt_cols and s != "BTCUSDT" and not dfetch_daily._is_excluded(s)
            ]
            if snaps:
                univ_by_day[day_str] = snaps[: int(top_n)]
                continue
        row = roll_30d.loc[day_ts].dropna()
        row = row[row > 0]
        univ_by_day[day_str] = row.nlargest(int(top_n)).index.tolist() if not row.empty else []
    return univ_by_day


def build_hourly_return_series(
    panel: HourlyMarketPanel,
    target: str = "DYNAMIC_BASKET_1H",
    start_date: str = "2023-01-01",
    end_date: Optional[str] = None,
    top_n: int = 20,
) -> Tuple[pd.DataFrame, dict]:
    """
    Build aligned 1H log-returns `r_btc`, `r_alt`, `r_alt_open_00`, and `r_alt_post_05m`
    (tradable return entering 5 minutes after candle open: `ln(Close_t / (Open_t + sqrt(5/60)*(High_t - Open_t)))`).
    """
    ts = panel.timestamps
    s_ts = pd.Timestamp(start_date)
    e_ts = pd.Timestamp(end_date) if end_date else ts[-1]
    sub_ts = ts[(ts >= s_ts) & (ts <= e_ts)]

    btc_c = panel.usdt_close.loc[sub_ts, "BTCUSDT"]
    r_btc = np.log(btc_c / btc_c.shift(1))
    # Mask non-consecutive hour gaps so multi-hour jumps never distort 1H VAR dynamics
    is_consec = (sub_ts.to_series().diff() == pd.Timedelta(hours=1)).values
    r_btc = r_btc.where(is_consec)

    if target == "DYNAMIC_BASKET_1H":
        univ_by_day = _daily_top_n_universe_for_hours(panel, top_n=top_n)
        alt_cols = [c for c in panel.usdt_close.columns if c != "BTCUSDT" and not dfetch_daily._is_excluded(c)]
        c_df = panel.usdt_close.loc[sub_ts, alt_cols]
        o_df = panel.usdt_open.loc[sub_ts, alt_cols]
        h_df = panel.usdt_high.loc[sub_ts, alt_cols].fillna(o_df)
        f_df = panel.fresh_usdt.loc[sub_ts, alt_cols]

        r_all = np.log(c_df / c_df.shift(1)).where(f_df & f_df.shift(1, fill_value=False))
        r_all.loc[~is_consec, :] = np.nan
        r_open00_all = np.log(c_df / o_df).where(f_df)
        entry_05m = o_df + DIFFUSIVE_5M_OF_1H * np.maximum(0.0, h_df - o_df)
        r_post05_all = np.log(c_df / entry_05m).where(f_df)

        # Group hours by calendar day so basket lookup runs once per day (fast!)
        day_keys = sub_ts.strftime("%Y-%m-%d")
        r_alt_arr = np.full(len(sub_ts), np.nan)
        r_o00_arr = np.full(len(sub_ts), np.nan)
        r_p05_arr = np.full(len(sub_ts), np.nan)

        unique_days, inverse = np.unique(day_keys, return_inverse=True)
        for d_i, d_str in enumerate(unique_days):
            syms = univ_by_day.get(d_str, [])
            if not syms:
                continue
            pos_idx = np.where(inverse == d_i)[0]
            cols_ok = [s for s in syms if s in r_all.columns]
            if not cols_ok:
                continue
            r_alt_arr[pos_idx] = r_all.iloc[pos_idx][cols_ok].mean(axis=1, skipna=True).to_numpy()
            r_o00_arr[pos_idx] = r_open00_all.iloc[pos_idx][cols_ok].mean(axis=1, skipna=True).to_numpy()
            r_p05_arr[pos_idx] = r_post05_all.iloc[pos_idx][cols_ok].mean(axis=1, skipna=True).to_numpy()

        r_alt = pd.Series(r_alt_arr, index=sub_ts)
        r_alt_open00 = pd.Series(r_o00_arr, index=sub_ts)
        r_alt_post05 = pd.Series(r_p05_arr, index=sub_ts)
    else:
        if target not in panel.usdt_close.columns:
            raise ValueError(f"Symbol {target} not found in 1H panel.")
        c_s = panel.usdt_close.loc[sub_ts, target]
        o_s = panel.usdt_open.loc[sub_ts, target]
        h_s = panel.usdt_high.loc[sub_ts, target].fillna(o_s)
        f_s = panel.fresh_usdt.loc[sub_ts, target]

        r_alt = np.log(c_s / c_s.shift(1)).where(f_s & f_s.shift(1, fill_value=False) & is_consec)
        r_alt_open00 = np.log(c_s / o_s).where(f_s)
        entry_05m = o_s + DIFFUSIVE_5M_OF_1H * np.maximum(0.0, h_s - o_s)
        r_alt_post05 = np.log(c_s / entry_05m).where(f_s)

    df = pd.DataFrame({
        "r_btc": r_btc,
        "r_alt": r_alt,
        "r_alt_open00": r_alt_open00,
        "r_alt_post05": r_alt_post05,
    }).replace([np.inf, -np.inf], np.nan).dropna()

    meta = {
        "target": target,
        "n_hours": int(len(df)),
        "start_ts": df.index.min().strftime("%Y-%m-%d %H:%M") if not df.empty else None,
        "end_ts": df.index.max().strftime("%Y-%m-%d %H:%M") if not df.empty else None,
    }
    return df, meta


def _diebold_mariano_hac(err_bench: np.ndarray, err_cand: np.ndarray, maxlags: int = 6) -> Tuple[float, float]:
    d = np.square(err_bench) - np.square(err_cand)
    d = d[np.isfinite(d)]
    if len(d) < 30 or np.ptp(d) < 1e-16:
        return np.nan, np.nan
    X = np.ones((len(d), 1))
    res = sm.OLS(d, X).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, max(1, len(d) // 10))})
    return float(res.tvalues[0]), float(res.pvalues[0])


def run_hourly_var_svar(
    panel: HourlyMarketPanel,
    target: str = "DYNAMIC_BASKET_1H",
    start_date: str = "2023-01-01",
    end_date: Optional[str] = None,
    top_n: int = 20,
    max_lags: int = 12,
    train_fraction: float = 0.70,
    irf_horizon_hours: int = 24,
    refit_step_hours: int = 24,
    fees_bps: float = 6.0,
    slippage_bps: float = 10.0,
) -> dict:
    """
    Full 1H intraday VAR / SVAR study:
    - ADF stationarity, BIC lag selection (1..max_lags hours), Granger BTC -> ALT.
    - Expanding-window OOS comparison AR(p) vs VAR(p) refit every `refit_step_hours` (no look-ahead),
      evaluated on BOTH immediate `Open(HH:00)` and realistic `HH:05` post-entry returns.
    - Intraday SVAR Cholesky IRF over `h = 0h .. 24h` comparing `[BTC, ALT]` vs `[ALT, BTC]`.
    """
    df, meta = build_hourly_return_series(panel, target=target, start_date=start_date, end_date=end_date, top_n=top_n)
    if len(df) < 200:
        raise ValueError(f"Serie 1H trop courte ({len(df)} heures) pour estimer un VAR/SVAR horaire (min 200).")

    # Stationarity check (subsample stride if very long to keep ADF instant)
    stride = max(1, len(df) // 4000)
    adf_btc_p = float(adfuller(df["r_btc"].values[::stride], autolag="AIC")[1])
    adf_alt_p = float(adfuller(df["r_alt"].values[::stride], autolag="AIC")[1])

    split_idx = max(120, min(len(df) - 48, int(len(df) * float(train_fraction))))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    # Lag selection strictly on training split
    var_tr_model = VAR(train_df[["r_btc", "r_alt"]].to_numpy())
    sel = var_tr_model.select_order(maxlags=min(int(max_lags), max(1, len(train_df) // 30)))
    p = int(sel.selected_orders.get("bic") or sel.selected_orders.get("aic") or 1)
    p = max(1, min(p, int(max_lags)))

    var_tr_res = VAR(train_df[["r_btc", "r_alt"]].to_numpy()).fit(p)
    try:
        gc = var_tr_res.test_causality(caused=1, causing=[0], kind="f")
        granger_f, granger_p = float(gc.test_statistic), float(gc.pvalue)
    except Exception:
        granger_f, granger_p = np.nan, np.nan

    # Build vectorized lag design matrices once (fast!)
    y_btc = df["r_btc"].to_numpy(dtype=float)
    y_alt = df["r_alt"].to_numpy(dtype=float)
    y_o00 = df["r_alt_open00"].to_numpy(dtype=float)
    y_p05 = df["r_alt_post05"].to_numpy(dtype=float)
    n_tot = len(df)

    cols_ar = [np.ones(n_tot)] + [np.roll(y_alt, k) for k in range(1, p + 1)]
    cols_var = cols_ar + [np.roll(y_btc, k) for k in range(1, p + 1)]
    X_ar_all = np.column_stack(cols_ar)
    X_var_all = np.column_stack(cols_var)

    # Expanding-window OOS forecasts (re-estimated every `refit_step_hours` strictly on `[p .. t-1]`)
    n_oos = n_tot - split_idx
    pred_ar = np.empty(n_oos, dtype=float)
    pred_var = np.empty(n_oos, dtype=float)
    step = max(1, int(refit_step_hours))

    for offset in range(0, n_oos, step):
        t_start = split_idx + offset
        t_end = min(n_tot, t_start + step)
        beta_ar, _, _, _ = np.linalg.lstsq(X_ar_all[p:t_start], y_alt[p:t_start], rcond=None)
        beta_var, _, _, _ = np.linalg.lstsq(X_var_all[p:t_start], y_alt[p:t_start], rcond=None)
        pred_ar[offset : offset + (t_end - t_start)] = X_ar_all[t_start:t_end] @ beta_ar
        pred_var[offset : offset + (t_end - t_start)] = X_var_all[t_start:t_end] @ beta_var

    act_c2c = y_alt[split_idx:]
    act_o00 = y_o00[split_idx:]
    act_p05 = y_p05[split_idx:]

    # 1) Immediate Open HH:00 (0 delay upper bound)
    err_ar_00 = act_o00 - pred_ar
    err_var_00 = act_o00 - pred_var
    r2_oos_open00 = float(1.0 - np.sum(np.square(err_var_00)) / max(1e-16, np.sum(np.square(err_ar_00))))
    dm_t_00, dm_p_00 = _diebold_mariano_hac(err_ar_00, err_var_00, maxlags=max(2, p))

    # 2) Realistic HH:05 entry
    err_ar_05 = act_p05 - pred_ar
    err_var_05 = act_p05 - pred_var
    r2_oos_post05 = float(1.0 - np.sum(np.square(err_var_05)) / max(1e-16, np.sum(np.square(err_ar_05))))
    dm_t_05, dm_p_05 = _diebold_mariano_hac(err_ar_05, err_var_05, maxlags=max(2, p))

    # Net-of-costs hourly OOS directional strategy (trade only when |E[r]| > roundtrip cost)
    rt_cost = 2.0 * (float(fees_bps) + float(slippage_bps)) / 10000.0
    pos_var = np.where(pred_var > rt_cost, 1.0, np.where(pred_var < -rt_cost, -1.0, 0.0))
    net_ret_00 = np.where(pos_var != 0.0, pos_var * act_o00 - rt_cost, 0.0)
    net_ret_05 = np.where(pos_var != 0.0, pos_var * act_p05 - rt_cost, 0.0)
    cum_net_00_pct = float((np.exp(np.clip(np.sum(net_ret_00), -10, 10)) - 1.0) * 100.0)
    cum_net_05_pct = float((np.exp(np.clip(np.sum(net_ret_05), -10, 10)) - 1.0) * 100.0)

    # Full-sample SVAR Cholesky IRF over 0..irf_horizon_hours
    var_full_ab = VAR(df[["r_btc", "r_alt"]].to_numpy()).fit(p)
    sigma_u = np.asarray(var_full_ab.sigma_u, dtype=float)
    corr_u = float(sigma_u[0, 1] / np.sqrt(max(1e-16, sigma_u[0, 0] * sigma_u[1, 1])))
    contemp_beta = float(sigma_u[0, 1] / max(1e-16, sigma_u[0, 0]))

    irf_ab = var_full_ab.irf(irf_horizon_hours)
    orth_ab_alt = np.asarray(irf_ab.orth_irfs[:, 1, 0], dtype=float) * 100.0
    orth_ab_btc = np.asarray(irf_ab.orth_irfs[:, 0, 0], dtype=float) * 100.0
    se_ab = np.asarray(irf_ab.stderr(orth=True)[:, 1, 0], dtype=float) * 100.0
    orth_low = orth_ab_alt - 1.96 * se_ab
    orth_high = orth_ab_alt + 1.96 * se_ab

    # Reversed ordering [ALT, BTC]
    var_full_ba = VAR(df[["r_alt", "r_btc"]].to_numpy()).fit(p)
    orth_ba_alt = np.asarray(var_full_ba.irf(irf_horizon_hours).orth_irfs[:, 0, 1], dtype=float) * 100.0

    h0_abs = abs(float(orth_ab_alt[0]))
    delayed_abs = float(np.sum(np.abs(orth_ab_alt[1:])))
    pre_entry_share_pct = 100.0 * h0_abs / max(1e-12, h0_abs + delayed_abs)
    cum_delayed_1_to_H = float(np.sum(orth_ab_alt[1:]))
    peak_h = int(np.argmax(np.abs(orth_ab_alt[1:])) + 1) if len(orth_ab_alt) > 1 else 1
    peak_val = float(orth_ab_alt[peak_h]) if len(orth_ab_alt) > 1 else 0.0

    irf_table = pd.DataFrame({
        "horizon_hours": np.arange(0, irf_horizon_hours + 1),
        "btc_shock_on_btc_pct": np.round(orth_ab_btc, 4),
        "alt_resp_order_BTC_first_pct": np.round(orth_ab_alt, 4),
        "alt_resp_ci95_low_pct": np.round(orth_low, 4),
        "alt_resp_ci95_high_pct": np.round(orth_high, 4),
        "alt_resp_order_ALT_first_pct": np.round(orth_ba_alt, 4),
        "cum_post_entry_only_pct": np.round(np.concatenate([[0.0], np.cumsum(orth_ab_alt[1:])]), 4),
    })

    oos_sig_00 = bool(r2_oos_open00 > 0 and pd.notna(dm_p_00) and dm_p_00 < 0.05)
    oos_sig_05 = bool(r2_oos_post05 > 0 and pd.notna(dm_p_05) and dm_p_05 < 0.05)

    return {
        "meta": meta,
        "lag_order_hours": p,
        "train_hours": int(len(train_df)),
        "test_hours": int(len(test_df)),
        "oos_split_ts": test_df.index[0].strftime("%Y-%m-%d %H:%M"),
        "adf_btc_p": adf_btc_p,
        "adf_alt_p": adf_alt_p,
        "granger_f": round(granger_f, 3) if pd.notna(granger_f) else np.nan,
        "granger_pvalue": granger_p,
        "oos_metrics": {
            "r2_oos_open00_pct": round(r2_oos_open00 * 100.0, 3),
            "dm_tstat_open00": round(dm_t_00, 3) if pd.notna(dm_t_00) else np.nan,
            "dm_pvalue_open00": dm_p_00,
            "oos_sig_open00": oos_sig_00,
            "r2_oos_post05_pct": round(r2_oos_post05 * 100.0, 3),
            "dm_tstat_post05": round(dm_t_05, 3) if pd.notna(dm_t_05) else np.nan,
            "dm_pvalue_post05": dm_p_05,
            "oos_sig_post05": oos_sig_05,
            "n_active_oos_hours": int(np.sum(pos_var != 0.0)),
            "cum_net_oos_open00_pct": round(cum_net_00_pct, 2),
            "cum_net_oos_post05_pct": round(cum_net_05_pct, 2),
            "hit_rate_var_open00_pct": round(float(np.mean(np.sign(pred_var) == np.sign(act_o00)) * 100.0), 1),
        },
        "svar_diagnostics": {
            "residual_corr_contemp": round(corr_u, 4),
            "contemp_beta_alt_on_btc": round(contemp_beta, 3),
            "h0_move_pct_1sd_shock": round(float(orth_ab_alt[0]), 4),
            "cum_delayed_1_to_24h_pct": round(cum_delayed_1_to_H, 4),
            "pre_entry_abs_share_pct": round(pre_entry_share_pct, 1),
            "peak_delayed_hour": peak_h,
            "peak_delayed_response_pct": round(peak_val, 4),
            "max_ordering_diff_pct": round(float(np.max(np.abs(orth_ab_alt - orth_ba_alt))), 4),
        },
        "irf_table": irf_table,
    }


def _hourly_cluster_ci(vals: np.ndarray, ts_list: pd.Series, horizon_hours: int, n_boot: int = 300, seed: int = 42):
    mask = np.isfinite(vals)
    v = np.asarray(vals, dtype=float)[mask]
    if len(v) == 0:
        return np.nan, np.nan, np.nan, 0
    dts = pd.to_datetime(pd.Series(ts_list).iloc[np.where(mask)[0]]).reset_index(drop=True)
    order = np.argsort(dts.values)
    v = v[order]
    dts = dts.iloc[order].reset_index(drop=True)

    clusters = []
    cur = [v[0]]
    c_end = dts.iloc[0] + pd.Timedelta(hours=max(1, int(horizon_hours)))
    for i in range(1, len(v)):
        if dts.iloc[i] < c_end:
            cur.append(v[i])
            c_end = max(c_end, dts.iloc[i] + pd.Timedelta(hours=max(1, int(horizon_hours))))
        else:
            clusters.append(np.asarray(cur, dtype=float))
            cur = [v[i]]
            c_end = dts.iloc[i] + pd.Timedelta(hours=max(1, int(horizon_hours)))
    clusters.append(np.asarray(cur, dtype=float))
    n_eff = len(clusters)
    pt = float(np.median(v))
    if n_eff < 3:
        return pt, np.nan, np.nan, n_eff
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_eff, size=n_eff)
        boots[b] = np.median(np.concatenate([clusters[j] for j in idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pt, float(lo), float(hi), n_eff


def run_hourly_impulse_event_study(
    panel: HourlyMarketPanel,
    start_date: str = "2023-01-01",
    impulse_hours: int = 4,
    roll_lookback_hours: int = 240,
    sma_hours: int = 120,
    std_mult: float = 1.5,
    basket_size: int = 3,
    top_n: int = 20,
    fees_bps: float = 6.0,
    slippage_bps: float = 10.0,
    horizons: Tuple[int, ...] = HORIZONS_1H,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Intraday 1H BTC Impulse Event Study (Short & Long separated):
    Detects sharp `impulse_hours` BTC moves (> median ± std_mult * std, confirmed by SMA & volume),
    enters the Top-`basket_size` eligible altcoins at `HH:05 UTC` (diffusive 5-min delay + costs),
    and measures net forward returns over `+1h, +2h, +4h, +8h, +12h, +24h` vs BTC and eligible basket.
    """
    btc_c = panel.usdt_close["BTCUSDT"]
    btc_qv = panel.usdt_quote_vol["BTCUSDT"]

    btc_ret = btc_c.pct_change(int(impulse_hours))
    btc_med = btc_ret.rolling(int(roll_lookback_hours), min_periods=48).median()
    btc_sd = btc_ret.rolling(int(roll_lookback_hours), min_periods=48).std()
    btc_sma = btc_c.rolling(int(sma_hours), min_periods=int(sma_hours)).mean()
    btc_vol_ok = btc_qv > btc_qv.rolling(24, min_periods=12).mean()

    alt_cols = [c for c in panel.usdt_close.columns if c != "BTCUSDT" and not dfetch_daily._is_excluded(c)]
    alt_rank_ret = panel.usdt_close[alt_cols].pct_change(int(impulse_hours), fill_method=None).where(panel.fresh_usdt[alt_cols])

    if not panel.alt_btc_close.empty:
        ab_sma = panel.alt_btc_close.rolling(int(sma_hours), min_periods=int(sma_hours)).mean()
        ab_below = (panel.alt_btc_close < ab_sma).fillna(False)
        ab_above = (panel.alt_btc_close > ab_sma).fillna(False)
    else:
        ab_below = pd.DataFrame(index=panel.timestamps)
        ab_above = pd.DataFrame(index=panel.timestamps)

    univ_by_day = _daily_top_n_universe_for_hours(panel, top_n=top_n)
    one_way_cost = (float(fees_bps) + float(slippage_bps)) / 10000.0

    s_ts = pd.Timestamp(start_date)
    ts = panel.timestamps
    start_idx = max(int(roll_lookback_hours) + int(impulse_hours), int(np.searchsorted(ts, s_ts)))
    max_h = max(horizons)

    events = []
    # Cooldown of `impulse_hours` hours per side to avoid counting the exact same candle cluster every hour
    last_side_idx = {"short": -999, "long": -999}

    for exec_i in range(start_idx, len(ts) - max_h):
        sig_i = exec_i - 1
        sig_ts = ts[sig_i]
        exec_ts = ts[exec_i]
        if (exec_ts - sig_ts) != pd.Timedelta(hours=1):
            continue

        br = btc_ret.iat[sig_i]
        bm = btc_med.iat[sig_i]
        bsd = btc_sd.iat[sig_i]
        bsma = btc_sma.iat[sig_i]
        bc = btc_c.iat[sig_i]
        if pd.isna(br) or pd.isna(bm) or pd.isna(bsd) or pd.isna(bsma) or not bool(btc_vol_ok.iat[sig_i]):
            continue

        triggered_sides = []
        if br < (bm - float(std_mult) * bsd) and bc < bsma and (exec_i - last_side_idx["short"] >= impulse_hours):
            triggered_sides.append("short")
        if br > (bm + float(std_mult) * bsd) and bc > bsma and (exec_i - last_side_idx["long"] >= impulse_hours):
            triggered_sides.append("long")

        if not triggered_sides:
            continue

        active_univ = univ_by_day.get(sig_ts.strftime("%Y-%m-%d"), [])
        if not active_univ:
            continue

        for side in triggered_sides:
            elig = []
            for sym in active_univ:
                if not bool(panel.fresh_usdt.at[sig_ts, sym]) or not bool(panel.fresh_usdt.at[exec_ts, sym]):
                    continue
                bsym = sym[:-4] + "BTC"
                if side == "short":
                    if not ab_below.empty and (bsym not in ab_below.columns or not bool(ab_below.at[sig_ts, bsym])):
                        continue
                else:
                    if not ab_above.empty and (bsym not in ab_above.columns or not bool(ab_above.at[sig_ts, bsym])):
                        continue
                rk = alt_rank_ret.at[sig_ts, sym] if sym in alt_rank_ret.columns else np.nan
                if pd.notna(rk):
                    elig.append((sym, float(rk)))
            if not elig:
                continue

            elig.sort(key=lambda x: x[1], reverse=(side == "long"))
            picks = [x[0] for x in elig[: max(1, int(basket_size))]]
            elig_syms = [x[0] for x in elig]
            last_side_idx[side] = exec_i

            # Modeled HH:05 entry prices
            def _entry_05(sym_name):
                o = float(panel.usdt_open.at[exec_ts, sym_name])
                h = float(panel.usdt_high.at[exec_ts, sym_name])
                l = float(panel.usdt_low.at[exec_ts, sym_name])
                if side == "long":
                    return o + DIFFUSIVE_5M_OF_1H * max(0.0, h - o)
                return max(1e-12, o - DIFFUSIVE_5M_OF_1H * max(0.0, o - l))

            def _net_ret(ein, eout):
                if pd.isna(ein) or pd.isna(eout) or ein <= 0 or eout <= 0:
                    return np.nan
                if side == "long":
                    return (eout * (1.0 - one_way_cost)) / (ein * (1.0 + one_way_cost)) - 1.0
                eff_in = ein * (1.0 - one_way_cost)
                eff_out = eout * (1.0 + one_way_cost)
                return (eff_in - eff_out) / eff_in

            btc_in = _entry_05("BTCUSDT")
            alt_ins = {s: _entry_05(s) for s in elig_syms}

            ev = {
                "timestamp": exec_ts.strftime("%Y-%m-%d %H:%M"),
                "side": side,
                "btc_impulse_pct": round(float(br) * 100.0, 3),
                "picked_alts": ", ".join(picks),
                "n_eligible": len(elig_syms),
            }
            for hz in horizons:
                t_idx = exec_i + int(hz) - 1
                t_ts = ts[t_idx]
                btc_out = float(panel.usdt_close.at[t_ts, "BTCUSDT"])
                r_btc_h = _net_ret(btc_in, btc_out)

                bask_r = []
                pick_r = []
                pick_set = set(picks)
                for s, ein in alt_ins.items():
                    if bool(panel.fresh_usdt.at[t_ts, s]):
                        r_s = _net_ret(ein, float(panel.usdt_close.at[t_ts, s]))
                        if pd.notna(r_s):
                            bask_r.append(r_s)
                            if s in pick_set:
                                pick_r.append(r_s)
                r_pick_h = float(np.mean(pick_r)) if pick_r else np.nan
                r_bask_h = float(np.mean(bask_r)) if bask_r else np.nan

                ev[f"alt_net_{hz}h_pct"] = round(r_pick_h * 100.0, 4) if pd.notna(r_pick_h) else np.nan
                ev[f"btc_net_{hz}h_pct"] = round(r_btc_h * 100.0, 4) if pd.notna(r_btc_h) else np.nan
                ev[f"basket_net_{hz}h_pct"] = round(r_bask_h * 100.0, 4) if pd.notna(r_bask_h) else np.nan
                ev[f"excess_vs_btc_{hz}h_pct"] = round((r_pick_h - r_btc_h) * 100.0, 4) if (pd.notna(r_pick_h) and pd.notna(r_btc_h)) else np.nan
                ev[f"excess_vs_basket_{hz}h_pct"] = round((r_pick_h - r_bask_h) * 100.0, 4) if (pd.notna(r_pick_h) and pd.notna(r_bask_h)) else np.nan
            events.append(ev)

    ev_df = pd.DataFrame(events)
    if ev_df.empty:
        return pd.DataFrame(), ev_df

    summary_rows = []
    for side in ("short", "long"):
        sub = ev_df[ev_df["side"] == side]
        if sub.empty:
            continue
        for hz in horizons:
            col_a = f"alt_net_{hz}h_pct"
            valid = sub.dropna(subset=[col_a])
            if valid.empty:
                continue
            med, lo, hi, n_eff = _hourly_cluster_ci(valid[col_a].to_numpy(), valid["timestamp"], horizon_hours=hz)
            summary_rows.append({
                "side": side,
                "horizon_hours": int(hz),
                "n_events": int(len(valid)),
                "n_eff_episodes": int(n_eff),
                "alt_median_net_pct": round(med, 3),
                "ci95_low_pct": round(lo, 3) if pd.notna(lo) else np.nan,
                "ci95_high_pct": round(hi, 3) if pd.notna(hi) else np.nan,
                "btc_median_net_pct": round(float(valid[f"btc_net_{hz}h_pct"].median()), 3),
                "basket_median_net_pct": round(float(valid[f"basket_net_{hz}h_pct"].median()), 3),
                "excess_vs_btc_pct": round(float(valid[f"excess_vs_btc_{hz}h_pct"].median()), 3),
                "excess_vs_basket_pct": round(float(valid[f"excess_vs_basket_{hz}h_pct"].median()), 3),
                "win_rate_pct": round(float((valid[col_a] > 0).mean() * 100.0), 1),
            })

    return pd.DataFrame(summary_rows), ev_df


def run_full_1h_research_suite(
    start_date: str = "2023-01-01",
    data_root_1h: Optional[str] = None,
    daily_data_root: Optional[str] = None,
    targets: Tuple[str, ...] = DEFAULT_1H_TARGETS,
) -> dict:
    """Run complete 1H VAR/SVAR + 1H Impulse Event Study and save artifacts into `data/crypto_1h/research_1h/`."""
    root_1h, _, _ = dfetch_1h._get_1h_dirs(data_root_1h)
    out_dir = os.path.join(root_1h, "research_1h")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading 1H Market Panel (start_date={start_date})...")
    panel = load_hourly_panel(data_root_1h=data_root_1h, daily_data_root=daily_data_root, start_date=start_date)
    print(
        f"1H Panel ready: {len(panel.timestamps)} hours "
        f"({panel.timestamps[0]} -> {panel.timestamps[-1]}) | {len(panel.usdt_close.columns)} USDT pairs"
    )

    var_rows = []
    basket_irf = pd.DataFrame()
    basket_detail = {}

    for tgt in targets:
        if tgt != "DYNAMIC_BASKET_1H" and tgt not in panel.usdt_close.columns:
            continue
        try:
            vr = run_hourly_var_svar(panel, target=tgt, start_date=start_date)
            om = vr["oos_metrics"]
            sd = vr["svar_diagnostics"]
            var_rows.append({
                "target": tgt,
                "n_hours": vr["meta"]["n_hours"],
                "lag_hours": vr["lag_order_hours"],
                "granger_f": vr["granger_f"],
                "granger_pvalue": vr["granger_pvalue"],
                "r2_oos_open00_pct": om["r2_oos_open00_pct"],
                "dm_pvalue_open00": om["dm_pvalue_open00"],
                "r2_oos_post05_pct": om["r2_oos_post05_pct"],
                "dm_pvalue_post05": om["dm_pvalue_post05"],
                "h0_pre_entry_share_pct": sd["pre_entry_abs_share_pct"],
                "h0_move_pct": sd["h0_move_pct_1sd_shock"],
                "cum_delayed_1_to_24h_pct": sd["cum_delayed_1_to_24h_pct"],
                "peak_delayed_hour": sd["peak_delayed_hour"],
                "peak_delayed_resp_pct": sd["peak_delayed_response_pct"],
                "residual_corr_contemp": sd["residual_corr_contemp"],
                "contemp_beta": sd["contemp_beta_alt_on_btc"],
                "cum_net_oos_open00_pct": om["cum_net_oos_open00_pct"],
                "cum_net_oos_post05_pct": om["cum_net_oos_post05_pct"],
            })
            print(
                f"  1H VAR/SVAR {tgt:<18s} | lag={vr['lag_order_hours']:2d}h | Granger p={vr['granger_pvalue']:.4f} | "
                f"R2(00m)={om['r2_oos_open00_pct']:+.2f}% (DM p={om['dm_pvalue_open00']:.3f}) | "
                f"R2(05m)={om['r2_oos_post05_pct']:+.2f}% | h0_share={sd['pre_entry_abs_share_pct']:.1f}% | "
                f"delayed_24h={sd['cum_delayed_1_to_24h_pct']:+.3f}%"
            )
            if tgt == "DYNAMIC_BASKET_1H":
                basket_irf = vr["irf_table"]
                basket_detail = {k: v for k, v in vr.items() if k != "irf_table"}
        except Exception as e:
            print(f"  Skipped 1H VAR/SVAR on {tgt}: {e}")

    var_df = pd.DataFrame(var_rows)
    if not var_df.empty:
        var_df.to_csv(os.path.join(out_dir, "var_svar_1h_table.csv"), index=False)
    if not basket_irf.empty:
        basket_irf.to_csv(os.path.join(out_dir, "var_svar_1h_irf_basket.csv"), index=False)

    print("\nRunning 1H Intraday Impulse Event Study (4h BTC impulse, Top-3 eligible alts)...")
    ev_sum_df, ev_log_df = run_hourly_impulse_event_study(panel, start_date=start_date)
    if not ev_sum_df.empty:
        ev_sum_df.to_csv(os.path.join(out_dir, "event_study_1h_summary.csv"), index=False)
        print(ev_sum_df.to_string(index=False))
    if not ev_log_df.empty:
        ev_log_df.to_csv(os.path.join(out_dir, "event_study_1h_events.csv"), index=False)

    payload = {
        "generated_at_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "start_date": start_date,
        "panel_start": panel.timestamps[0].strftime("%Y-%m-%d %H:%M"),
        "panel_end": panel.timestamps[-1].strftime("%Y-%m-%d %H:%M"),
        "n_hours_panel": int(len(panel.timestamps)),
        "n_usdt_symbols": int(len(panel.usdt_close.columns)),
        "basket_svar": basket_detail,
        "targets_evaluated": len(var_rows),
        "n_1h_events_total": int(len(ev_log_df)),
    }
    dfetch_daily._atomic_write_json(payload, os.path.join(out_dir, "var_svar_1h_summary.json"))
    print(f"\n1H Research Suite saved to {out_dir}")
    return payload


def main():
    parser = argparse.ArgumentParser(description="Run 1H Intraday VAR/SVAR and BTC Impulse Event Study.")
    parser.add_argument("--start-date", default="2023-01-01", help="Study start date (YYYY-MM-DD).")
    parser.add_argument("--data-root-1h", default=None, help="Optional custom data/crypto_1h directory.")
    parser.add_argument("--daily-data-root", default=None, help="Optional custom data/crypto directory.")
    args = parser.parse_args()

    run_full_1h_research_suite(
        start_date=args.start_date,
        data_root_1h=args.data_root_1h,
        daily_data_root=args.daily_data_root,
    )


if __name__ == "__main__":
    main()

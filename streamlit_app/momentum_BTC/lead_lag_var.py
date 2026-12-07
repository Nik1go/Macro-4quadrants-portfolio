"""
Lead-Lag Econometric Analysis: BTC -> Altcoins via AR vs VAR / SVAR (Requirement 5).

Answers three concrete questions:
1. Out-of-Sample Forecast Value:
   Does adding lagged BTC returns in a bivariate VAR(p) improve forecasts of altcoin (or
   dynamic alt-basket) returns AFTER the 00:05 UTC entry time, compared to an AR(p) model
   that uses only the altcoin's own past?
2. Reaction Horizon & Pre-Entry Leakage:
   At what horizon h (in days) does any delayed reaction appear, and what share of the total
   altcoin move has ALREADY occurred contemporaneously on day h=0 BEFORE the algorithm can
   enter at 00:05 UTC?
3. Structural VAR (SVAR) Identification & Ordering Sensitivity:
   Explains the Cholesky recursive identification assumption for a structural BTC shock,
   compares Ordering [BTC, ALT] vs reversed Ordering [ALT, BTC], and diagnoses when daily
   bars cannot separate two moves occurring on the same calendar day.
"""

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller

from event_study import MarketPanel, build_point_in_time_universes, DIFFUSIVE_5MIN_FRAC
from repair_crypto_data import detect_df_anomalies


def build_clean_return_series(
    panel: MarketPanel,
    target: str = "DYNAMIC_BASKET",
    start_date: str = "2023-01-01",
    end_date: Optional[str] = None,
    top_n: int = 20,
    exclude_suspect_partial_days: bool = True,
) -> Tuple[pd.DataFrame, dict]:
    """
    Build aligned daily log-returns for BTC and `target` (either `"DYNAMIC_BASKET"` for the
    point-in-time equal-weighted active USDT-volume top-N basket, or a specific symbol like `"ETHUSDT"`),
    plus the tradable post-00:05-UTC intraday return on day `t` (`ln(Close_t / ModeledEntry00h05_t)`).

    Optionally masks days flagged with partial-candle anomalies (00:05 UTC frozen closes) so
    collection artifacts cannot manufacture fake lead-lag autocorrelation.
    """
    dates = panel.dates
    s_dt = pd.Timestamp(start_date)
    e_dt = pd.Timestamp(end_date) if end_date else dates[-1]
    sub_dates = dates[(dates >= s_dt) & (dates <= e_dt)]

    btc_close = panel.usdt_close.loc[sub_dates, "BTCUSDT"]
    r_btc = np.log(btc_close / btc_close.shift(1))

    suspect_dates = set()
    if exclude_suspect_partial_days:
        btc_raw_df = pd.DataFrame({
            "date": sub_dates.strftime("%Y-%m-%d"),
            "open": panel.usdt_open.loc[sub_dates, "BTCUSDT"].values,
            "high": panel.usdt_high.loc[sub_dates, "BTCUSDT"].values,
            "low": panel.usdt_low.loc[sub_dates, "BTCUSDT"].values,
            "close": panel.usdt_close.loc[sub_dates, "BTCUSDT"].values,
            "volume": panel.usdt_quote_vol.loc[sub_dates, "BTCUSDT"].values,
        })
        anom = detect_df_anomalies(btc_raw_df)
        if not anom.empty:
            for d_str in anom["date"]:
                d_ts = pd.Timestamp(d_str)
                suspect_dates.add(d_ts)
                # Return on d+1 also uses Close(d) in denominator -> mask both d and next day!
                suspect_dates.add(d_ts + pd.Timedelta(days=1))

    if target == "DYNAMIC_BASKET":
        univ_map, _ = build_point_in_time_universes(
            panel, signal_dates=sub_dates, top_n=top_n, require_btc_pair=False
        )
        alt_all = [c for c in panel.usdt_close.columns if c != "BTCUSDT"]
        log_ret_all = np.log(panel.usdt_close.loc[sub_dates, alt_all] / panel.usdt_close.loc[sub_dates, alt_all].shift(1))
        log_ret_all = log_ret_all.where(panel.fresh_usdt.loc[sub_dates, alt_all] & panel.fresh_usdt.loc[sub_dates, alt_all].shift(1, fill_value=False))

        # Post-00:05 entry return on day t: ln(Close_t / (Open_t + 0.0589*(High_t - Open_t)))
        o_df = panel.usdt_open.loc[sub_dates, alt_all]
        h_df = panel.usdt_high.loc[sub_dates, alt_all].fillna(o_df)
        entry_00h05_long = o_df + DIFFUSIVE_5MIN_FRAC * np.maximum(0.0, h_df - o_df)
        tradable_ret_all = np.log(panel.usdt_close.loc[sub_dates, alt_all] / entry_00h05_long)
        tradable_ret_all = tradable_ret_all.where(panel.fresh_usdt.loc[sub_dates, alt_all])

        r_alt_vals = []
        r_trad_vals = []
        prev_u = []
        for dt in sub_dates:
            # Basket composition must be known BEFORE day `dt` starts (from `dt - 1`)
            active_syms = prev_u
            if active_syms:
                cols = [s for s in active_syms if s in log_ret_all.columns]
                r_alt_vals.append(float(log_ret_all.loc[dt, cols].mean()) if cols else np.nan)
                r_trad_vals.append(float(tradable_ret_all.loc[dt, cols].mean()) if cols else np.nan)
            else:
                r_alt_vals.append(np.nan)
                r_trad_vals.append(np.nan)
            prev_u, _ = univ_map.get(dt, ([], "missing"))

        r_alt = pd.Series(r_alt_vals, index=sub_dates, name="r_alt")
        r_alt_tradable = pd.Series(r_trad_vals, index=sub_dates, name="r_alt_post_00h05")
    else:
        if target not in panel.usdt_close.columns:
            raise ValueError(f"Target symbol {target} not found in market panel.")
        c_s = panel.usdt_close.loc[sub_dates, target]
        o_s = panel.usdt_open.loc[sub_dates, target]
        h_s = panel.usdt_high.loc[sub_dates, target].fillna(o_s)
        f_s = panel.fresh_usdt.loc[sub_dates, target]

        r_alt = np.log(c_s / c_s.shift(1)).where(f_s & f_s.shift(1, fill_value=False))
        entry_00h05 = o_s + DIFFUSIVE_5MIN_FRAC * np.maximum(0.0, h_s - o_s)
        r_alt_tradable = np.log(c_s / entry_00h05).where(f_s)

    df = pd.DataFrame({
        "r_btc": r_btc,
        "r_alt": r_alt,
        "r_alt_post_00h05": r_alt_tradable,
    }).replace([np.inf, -np.inf], np.nan)

    n_before_mask = int(df.dropna().shape[0])
    if suspect_dates:
        in_idx = [d for d in suspect_dates if d in df.index]
        df.loc[in_idx, :] = np.nan

    clean_df = df.dropna().copy()
    meta = {
        "target": target,
        "n_obs_clean": int(len(clean_df)),
        "n_masked_partial_days": int(max(0, n_before_mask - len(clean_df))),
        "start_date": clean_df.index.min().strftime("%Y-%m-%d") if not clean_df.empty else None,
        "end_date": clean_df.index.max().strftime("%Y-%m-%d") if not clean_df.empty else None,
    }
    return clean_df, meta


def _diebold_mariano_hac(err_benchmark: np.ndarray, err_candidate: np.ndarray, maxlags: int = 3) -> Tuple[float, float]:
    """
    Diebold-Mariano test comparing squared forecast errors `d_t = e_bench_t^2 - e_cand_t^2`.
    `d_t > 0` means the candidate model (VAR) is more accurate than the benchmark (AR).
    Returns `(dm_tstat, two_sided_pvalue)` using HAC Newey-West covariance.
    """
    d = np.square(err_benchmark) - np.square(err_candidate)
    d = d[np.isfinite(d)]
    if len(d) < 15 or np.ptp(d) < 1e-16:
        return np.nan, np.nan
    X = np.ones((len(d), 1))
    res = sm.OLS(d, X).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, max(1, len(d) // 6))})
    return float(res.tvalues[0]), float(res.pvalues[0])


def run_var_svar_study(
    panel: MarketPanel,
    target: str = "DYNAMIC_BASKET",
    start_date: str = "2023-01-01",
    end_date: Optional[str] = None,
    top_n: int = 20,
    max_lags: int = 5,
    fixed_lag: Optional[int] = None,
    train_fraction: float = 0.70,
    irf_horizon: int = 10,
    fees_bps: float = 6.0,
    slippage_bps: float = 10.0,
    exclude_suspect_partial_days: bool = True,
) -> dict:
    """
    Full VAR / SVAR Lead-Lag study:
    1. ADF stationarity diagnostics on r_btc and r_alt.
    2. Lag selection on training sample + Granger causality test (BTC -> ALT).
    3. Rolling/Expanding Out-of-Sample comparison: Univariate AR(p) vs Bivariate VAR(p),
       evaluating forecasts BOTH on full daily return `r_alt[t]` and strictly post-00:05-UTC
       tradable return `r_alt_post_00h05[t]`, plus net-of-costs OOS trading simulation.
    4. Horizon decomposition: share of total BTC-shock response occurring at h=0 (BEFORE 00:05 UTC)
       vs delayed response at h >= 1.
    5. SVAR Cholesky identification under [BTC, ALT] vs reversed [ALT, BTC].
    """
    df, meta = build_clean_return_series(
        panel=panel,
        target=target,
        start_date=start_date,
        end_date=end_date,
        top_n=top_n,
        exclude_suspect_partial_days=exclude_suspect_partial_days,
    )

    if len(df) < 60:
        raise ValueError(f"Série trop courte ({len(df)} jours propres) pour estimer un VAR/SVAR fiable (minimum 60).")

    # 1. ADF Stationarity Tests
    adf_btc_stat, adf_btc_p = adfuller(df["r_btc"].values, autolag="AIC")[:2]
    adf_alt_stat, adf_alt_p = adfuller(df["r_alt"].values, autolag="AIC")[:2]

    stationarity = {
        "btc_adf_stat": round(float(adf_btc_stat), 3),
        "btc_adf_pvalue": float(adf_btc_p),
        "alt_adf_stat": round(float(adf_alt_stat), 3),
        "alt_adf_pvalue": float(adf_alt_p),
        "both_stationary_5pct": bool(adf_btc_p < 0.05 and adf_alt_p < 0.05),
    }

    split_idx = max(40, min(len(df) - 20, int(len(df) * float(train_fraction))))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    # 2. Select lag order p on training split ONLY (no look-ahead)
    var_train_model = VAR(train_df[["r_btc", "r_alt"]].to_numpy())
    if fixed_lag is not None and int(fixed_lag) >= 1:
        p = int(fixed_lag)
    else:
        sel = var_train_model.select_order(maxlags=min(int(max_lags), max(1, len(train_df) // 10)))
        p = int(sel.selected_orders.get("bic") or sel.selected_orders.get("aic") or 1)
        p = max(1, min(p, int(max_lags)))

    var_train_res = VAR(train_df[["r_btc", "r_alt"]]).fit(p)

    # Granger causality H0: lagged r_btc does NOT Granger-cause r_alt
    try:
        gc = var_train_res.test_causality(caused="r_alt", causing=["r_btc"], kind="f")
        granger_f = float(gc.test_statistic)
        granger_p = float(gc.pvalue)
    except Exception:
        granger_f, granger_p = np.nan, np.nan

    # 3. Expanding-Window Out-of-Sample Forecast Test: AR(p) vs VAR(p)
    # At each test step t (split_idx .. len(df)-1), we only know returns up to t-1 (closed at 00:00 UTC)
    # and we forecast the post-00:05-UTC move on day t!
    y_all_btc = df["r_btc"].to_numpy(dtype=float)
    y_all_alt = df["r_alt"].to_numpy(dtype=float)
    y_all_trad = df["r_alt_post_00h05"].to_numpy(dtype=float)

    oos_dates = []
    pred_ar = []
    pred_var = []
    actual_close_to_close = []
    actual_post_00h05 = []

    for t in range(split_idx, len(df)):
        # Build design matrices on [p .. t-1]
        rows_ar = []
        rows_var = []
        target_y = []
        for s in range(p, t):
            alt_lags = [y_all_alt[s - k] for k in range(1, p + 1)]
            btc_lags = [y_all_btc[s - k] for k in range(1, p + 1)]
            rows_ar.append([1.0] + alt_lags)
            rows_var.append([1.0] + alt_lags + btc_lags)
            target_y.append(y_all_alt[s])

        X_ar = np.asarray(rows_ar, dtype=float)
        X_var = np.asarray(rows_var, dtype=float)
        Y_tr = np.asarray(target_y, dtype=float)

        beta_ar, _, _, _ = np.linalg.lstsq(X_ar, Y_tr, rcond=None)
        beta_var, _, _, _ = np.linalg.lstsq(X_var, Y_tr, rcond=None)

        x_ar_t = np.asarray([1.0] + [y_all_alt[t - k] for k in range(1, p + 1)], dtype=float)
        x_var_t = np.asarray(
            [1.0] + [y_all_alt[t - k] for k in range(1, p + 1)] + [y_all_btc[t - k] for k in range(1, p + 1)],
            dtype=float,
        )

        oos_dates.append(df.index[t])
        pred_ar.append(float(x_ar_t @ beta_ar))
        pred_var.append(float(x_var_t @ beta_var))
        actual_close_to_close.append(float(y_all_alt[t]))
        actual_post_00h05.append(float(y_all_trad[t]))

    pred_ar_arr = np.asarray(pred_ar)
    pred_var_arr = np.asarray(pred_var)
    act_c2c = np.asarray(actual_close_to_close)
    act_00h05 = np.asarray(actual_post_00h05)

    # Evaluate OOS errors on post-00:05 tradable return (what the algo can actually capture!)
    err_ar_00h05 = act_00h05 - pred_ar_arr
    err_var_00h05 = act_00h05 - pred_var_arr
    rmse_ar = float(np.sqrt(np.mean(np.square(err_ar_00h05))))
    rmse_var = float(np.sqrt(np.mean(np.square(err_var_00h05))))
    r2_oos_vs_ar = float(1.0 - np.sum(np.square(err_var_00h05)) / max(1e-16, np.sum(np.square(err_ar_00h05))))
    r2_oos_vs_zero = float(1.0 - np.sum(np.square(err_var_00h05)) / max(1e-16, np.sum(np.square(act_00h05 - np.mean(train_df["r_alt"])))))

    dm_tstat, dm_pvalue = _diebold_mariano_hac(err_ar_00h05, err_var_00h05, maxlags=max(1, p))

    hit_ar = float(np.mean(np.sign(pred_ar_arr) == np.sign(act_00h05)) * 100.0)
    hit_var = float(np.mean(np.sign(pred_var_arr) == np.sign(act_00h05)) * 100.0)

    # Net-of-costs OOS directional strategy based on VAR forecast (only trade when |E[r]| > roundtrip cost)
    roundtrip_cost = 2.0 * (float(fees_bps) + float(slippage_bps)) / 10000.0
    pos_var = np.where(pred_var_arr > roundtrip_cost, 1.0, np.where(pred_var_arr < -roundtrip_cost, -1.0, 0.0))
    turnover_var = np.abs(np.diff(np.concatenate([[0.0], pos_var])))
    one_way_cost = (float(fees_bps) + float(slippage_bps)) / 10000.0
    # Note: switching 0 -> 1 costs 1 leg; holding 1 -> 1 avoids exit+re-entry; closing at day end if day-trading costs 2 legs
    # Since act_00h05 is intraday [00:05 -> 23:59], each active day incurs round-trip cost unless position held continuous:
    net_daily_var = np.where(pos_var != 0.0, pos_var * act_00h05 - roundtrip_cost, 0.0)
    n_active_oos_days = int(np.sum(pos_var != 0.0))
    cum_net_oos_pct = float((np.exp(np.sum(net_daily_var)) - 1.0) * 100.0)

    oos_df = pd.DataFrame({
        "date": oos_dates,
        "actual_post_00h05_pct": act_00h05 * 100.0,
        "actual_c2c_pct": act_c2c * 100.0,
        "pred_ar_pct": pred_ar_arr * 100.0,
        "pred_var_pct": pred_var_arr * 100.0,
        "var_net_strat_cum_pct": (np.exp(np.cumsum(net_daily_var)) - 1.0) * 100.0,
    }).set_index("date")

    # 4 & 5. Full-sample (or train) SVAR Cholesky & Pre-Entry vs Post-Entry Horizon Decomposition
    # Fit on full clean sample for structural IRF curves & ordering sensitivity
    var_full_ab = VAR(df[["r_btc", "r_alt"]]).fit(p)
    sigma_u = np.asarray(var_full_ab.sigma_u, dtype=float)
    corr_u = float(sigma_u[0, 1] / np.sqrt(max(1e-16, sigma_u[0, 0] * sigma_u[1, 1])))
    contemp_beta = float(sigma_u[0, 1] / max(1e-16, sigma_u[0, 0]))

    irf_ab = var_full_ab.irf(irf_horizon)
    # Orth IRF: response of variable 1 (r_alt) to 1-sd shock in variable 0 (r_btc) under Ordering [BTC, ALT]
    orth_ab_alt = np.asarray(irf_ab.orth_irfs[:, 1, 0], dtype=float) * 100.0  # in %
    orth_ab_btc = np.asarray(irf_ab.orth_irfs[:, 0, 0], dtype=float) * 100.0
    try:
        orth_ab_err = np.asarray(irf_ab.errband_mc(orth=True, repl=200, signif=0.05, seed=42), dtype=float)
        orth_ab_low = orth_ab_err[0][:, 1, 0] * 100.0
        orth_ab_high = orth_ab_err[1][:, 1, 0] * 100.0
    except Exception:
        se_approx = irf_ab.stderr(orth=True)[:, 1, 0] * 100.0
        orth_ab_low = orth_ab_alt - 1.96 * se_approx
        orth_ab_high = orth_ab_alt + 1.96 * se_approx

    # Reversed ordering: [ALT, BTC] -> shock to BTC is now index 1, response of ALT is index 0!
    var_full_ba = VAR(df[["r_alt", "r_btc"]]).fit(p)
    irf_ba = var_full_ba.irf(irf_horizon)
    orth_ba_alt = np.asarray(irf_ba.orth_irfs[:, 0, 1], dtype=float) * 100.0

    # Share of movement already realized BEFORE 00:05 UTC entry (h = 0 vs h = 1..H)
    move_h0_abs = abs(float(orth_ab_alt[0]))
    delayed_abs_sum = float(np.sum(np.abs(orth_ab_alt[1:])))
    cum_total_after_H = float(np.sum(orth_ab_alt))
    cum_delayed_only = float(np.sum(orth_ab_alt[1:]))

    pre_entry_abs_share_pct = 100.0 * move_h0_abs / max(1e-12, move_h0_abs + delayed_abs_sum)
    # Also compute signed cumulative share if same sign, bounded cleanly
    peak_delayed_lag = int(np.argmax(np.abs(orth_ab_alt[1:])) + 1) if len(orth_ab_alt) > 1 else 1
    peak_delayed_val_pct = float(orth_ab_alt[peak_delayed_lag]) if len(orth_ab_alt) > 1 else 0.0

    irf_table = pd.DataFrame({
        "horizon_days": np.arange(0, irf_horizon + 1),
        "timing": ["Jour J (AVANT entrée 00h05 — déjà réalisé)"] + [f"J+{h} (APRÈS entrée 00h05)" for h in range(1, irf_horizon + 1)],
        "btc_shock_on_btc_pct": np.round(orth_ab_btc, 4),
        "alt_resp_order_BTC_first_pct": np.round(orth_ab_alt, 4),
        "alt_resp_ci95_low_pct": np.round(orth_ab_low, 4),
        "alt_resp_ci95_high_pct": np.round(orth_ab_high, 4),
        "alt_resp_order_ALT_first_pct": np.round(orth_ba_alt, 4),
        "cum_post_entry_only_pct": np.round(np.concatenate([[0.0], np.cumsum(orth_ab_alt[1:])]), 4),
    })

    max_order_diff_pct = float(np.max(np.abs(orth_ab_alt - orth_ba_alt)))
    order_sensitive = bool(abs(corr_u) >= 0.20 or max_order_diff_pct >= 0.25)

    # Clear diagnostic conclusion
    oos_improves = bool((r2_oos_vs_ar > 0) and (pd.notna(dm_pvalue) and dm_pvalue < 0.05))
    if oos_improves:
        conclusion = (
            f"Le VAR({p}) améliore significativement la prévision hors échantillon par rapport à l'AR({p}) "
            f"(R²_OOS vs AR = {r2_oos_vs_ar:+.2%}, Diebold-Mariano p = {dm_pvalue:.3f}). "
            f"Néanmoins, {pre_entry_abs_share_pct:.1f}% de l'intensité de la réaction a déjà lieu à h=0 avant l'entrée de 00h05 UTC."
        )
    else:
        conclusion = (
            f"Hors échantillon, l'ajout des retards journaliers du BTC dans le VAR({p}) n'améliore pas "
            f"significativement la prévision post-00h05 par rapport au simple passé de l'actif AR({p}) "
            f"(R²_OOS vs AR = {r2_oos_vs_ar:+.2%}, Diebold-Mariano p = {dm_pvalue if pd.notna(dm_pvalue) else float('nan'):.3f}). "
            f"{pre_entry_abs_share_pct:.1f}% de la réaction au choc BTC se produit le jour même (h=0, β_0 = {contemp_beta:.2f}, "
            f"corrélation contemporaine des résidus ρ = {corr_u:.2f}) AVANT que le DAG ne puisse entrer à 00h05 UTC."
        )

    return {
        "meta": meta,
        "stationarity": stationarity,
        "lag_order": p,
        "train_n": int(len(train_df)),
        "test_n": int(len(test_df)),
        "oos_split_date": test_df.index[0].strftime("%Y-%m-%d"),
        "granger_btc_to_alt_f": round(granger_f, 3) if pd.notna(granger_f) else np.nan,
        "granger_btc_to_alt_pvalue": granger_p,
        "oos_metrics": {
            "rmse_ar_pct": round(rmse_ar * 100.0, 4),
            "rmse_var_pct": round(rmse_var * 100.0, 4),
            "r2_oos_vs_ar_pct": round(r2_oos_vs_ar * 100.0, 3),
            "r2_oos_vs_mean_pct": round(r2_oos_vs_zero * 100.0, 3),
            "dm_tstat": round(dm_tstat, 3) if pd.notna(dm_tstat) else np.nan,
            "dm_pvalue": dm_pvalue,
            "hit_rate_ar_pct": round(hit_ar, 1),
            "hit_rate_var_pct": round(hit_var, 1),
            "n_active_oos_trades": n_active_oos_days,
            "cum_net_oos_return_pct": round(cum_net_oos_pct, 2),
            "oos_significantly_better": oos_improves,
        },
        "svar_diagnostics": {
            "residual_corr_contemp": round(corr_u, 4),
            "contemp_beta_alt_on_btc": round(contemp_beta, 3),
            "h0_move_pct_1sd_shock": round(float(orth_ab_alt[0]), 3),
            "cum_delayed_1_to_H_pct": round(cum_delayed_only, 3),
            "cum_total_0_to_H_pct": round(cum_total_after_H, 3),
            "pre_entry_abs_share_pct": round(pre_entry_abs_share_pct, 1),
            "peak_delayed_horizon_days": peak_delayed_lag,
            "peak_delayed_response_pct": round(peak_delayed_val_pct, 3),
            "max_ordering_diff_pct": round(max_order_diff_pct, 3),
            "ordering_changes_result": order_sensitive,
            "daily_data_intraday_identifiable": False,
        },
        "irf_table": irf_table,
        "oos_df": oos_df,
        "conclusion": conclusion,
    }

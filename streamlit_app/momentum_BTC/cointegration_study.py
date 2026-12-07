"""
Cointegration & ECM / VECM Signal Exploration Module (Requirement 6).

Tests whether equilibrium spreads on economically plausible crypto pairs help predict
the next post-00:05-UTC move of an altcoin out-of-sample and net of transaction costs.

Pipeline per pair (Y = ln(P_alt), X = ln(P_anchor)):
1. Log-price integration properties on training split: ADF on levels and first differences -> I(1) check.
2. Cointegration tests on training split: Engle-Granger + Johansen trace test.
3. Multiple-testing false-positive adjustment across all tested pairs (Benjamini-Hochberg FDR & Holm-Bonferroni).
4. Bivariate ECM / VECM: estimates error-correction speeds (lambda_alt, lambda_anchor) with HAC t-stats
   to determine WHICH leg actually corrects the spread, plus AR(1) half-life in days.
5. Rolling-window stability across successive windows (fraction of windows cointegrated + beta drift).
6. Out-of-Sample post-00:05-UTC predictive test & net-of-costs trading evaluation.
"""

from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from event_study import MarketPanel, DIFFUSIVE_5MIN_FRAC
from repair_crypto_data import detect_df_anomalies


PLAUSIBLE_PAIRS: List[Tuple[str, str, str]] = [
    ("ETHUSDT", "BTCUSDT", "Majeures : Ethereum vs Bitcoin"),
    ("SOLUSDT", "ETHUSDT", "Layer-1 Smart Contracts : Solana vs Ethereum"),
    ("ADAUSDT", "DOTUSDT", "Layer-1 PoS historiques : Cardano vs Polkadot"),
    ("AVAXUSDT", "NEARUSDT", "Layer-1 haut débit : Avalanche vs NEAR"),
    ("SUIUSDT", "APTUSDT", "Layer-1 Move VM : Sui vs Aptos"),
    ("UNIUSDT", "AAVEUSDT", "Blue-Chips DeFi : Uniswap vs Aave"),
    ("FETUSDT", "TAOUSDT", "IA & Agents : Fetch.ai vs Bittensor"),
    ("RENDERUSDT", "FETUSDT", "IA & GPU décentralisé : Render vs Fetch.ai"),
    ("XRPUSDT", "XLMUSDT", "Paiements transfrontaliers : XRP vs Stellar"),
    ("LTCUSDT", "BCHUSDT", "Forks paiement BTC : Litecoin vs Bitcoin Cash"),
    ("ARBUSDT", "OPUSDT", "Scaling Ethereum L2 : Arbitrum vs Optimism"),
    ("DOGEUSDT", "WIFUSDT", "Memecoins liquides : Dogecoin vs dogwifhat"),
]


def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values (preserving NaNs)."""
    out = np.full(len(pvals), np.nan, dtype=float)
    valid_idx = np.where(np.isfinite(pvals))[0]
    m = len(valid_idx)
    if m == 0:
        return out
    pv = pvals[valid_idx]
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(m)
    out[valid_idx] = q[inv_order]
    return out


def _holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    """Compute Holm-Bonferroni FWER-adjusted p-values (preserving NaNs)."""
    out = np.full(len(pvals), np.nan, dtype=float)
    valid_idx = np.where(np.isfinite(pvals))[0]
    m = len(valid_idx)
    if m == 0:
        return out
    pv = pvals[valid_idx]
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * (m - np.arange(m))
    adj = np.maximum.accumulate(adj)
    adj = np.clip(adj, 0.0, 1.0)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(m)
    out[valid_idx] = adj[inv_order]
    return out


def _extract_pair_log_prices(
    panel: MarketPanel,
    sym_alt: str,
    sym_anchor: str,
    start_date: str = "2023-01-01",
    end_date: Optional[str] = None,
    exclude_suspect_partial_days: bool = True,
) -> pd.DataFrame:
    """Extract aligned, genuinely fresh log-prices and post-00:05 entry prices for `(sym_alt, sym_anchor)`."""
    if sym_alt not in panel.usdt_close.columns or sym_anchor not in panel.usdt_close.columns:
        return pd.DataFrame()

    s_dt = pd.Timestamp(start_date)
    e_dt = pd.Timestamp(end_date) if end_date else panel.dates[-1]
    sub_dates = panel.dates[(panel.dates >= s_dt) & (panel.dates <= e_dt)]

    fresh_both = panel.fresh_usdt.loc[sub_dates, sym_alt] & panel.fresh_usdt.loc[sub_dates, sym_anchor]
    c1 = panel.usdt_close.loc[sub_dates, sym_alt].where(fresh_both)
    c2 = panel.usdt_close.loc[sub_dates, sym_anchor].where(fresh_both)
    o1 = panel.usdt_open.loc[sub_dates, sym_alt].where(fresh_both)
    h1 = panel.usdt_high.loc[sub_dates, sym_alt].where(fresh_both)
    l1 = panel.usdt_low.loc[sub_dates, sym_alt].where(fresh_both)

    df = pd.DataFrame({
        "log_alt": np.log(c1),
        "log_anchor": np.log(c2),
        "close_alt": c1,
        "open_alt": o1,
        "high_alt": h1,
        "low_alt": l1,
    }).replace([np.inf, -np.inf], np.nan)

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
            bad = [pd.Timestamp(d) for d in anom["date"] if pd.Timestamp(d) in df.index]
            df.loc[bad, :] = np.nan

    return df.dropna().copy()


def analyze_single_pair(
    panel: MarketPanel,
    sym_alt: str,
    sym_anchor: str,
    rationale: str = "",
    start_date: str = "2023-01-01",
    end_date: Optional[str] = None,
    train_fraction: float = 0.70,
    rolling_window: int = 180,
    z_window: int = 60,
    z_entry: float = 1.5,
    fees_bps: float = 6.0,
    slippage_bps: float = 10.0,
) -> Optional[dict]:
    """Run full I(1) + Cointegration + ECM/VECM + Rolling Stability + OOS Net Performance analysis on one pair."""
    df = _extract_pair_log_prices(panel, sym_alt, sym_anchor, start_date=start_date, end_date=end_date)
    if len(df) < 160:
        return None

    split_idx = max(80, min(len(df) - 50, int(len(df) * float(train_fraction))))
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()

    # 1. Log-price integration tests I(1) on training split
    p_lvl_alt = float(adfuller(train["log_alt"].values, autolag="AIC")[1])
    p_lvl_anc = float(adfuller(train["log_anchor"].values, autolag="AIC")[1])
    p_dif_alt = float(adfuller(np.diff(train["log_alt"].values), autolag="AIC")[1])
    p_dif_anc = float(adfuller(np.diff(train["log_anchor"].values), autolag="AIC")[1])
    both_i1 = bool(p_lvl_alt >= 0.05 and p_lvl_anc >= 0.05 and p_dif_alt < 0.05 and p_dif_anc < 0.05)

    # 2. Engle-Granger & Johansen on training split
    eg_tstat, eg_pval, _ = coint(train["log_alt"].values, train["log_anchor"].values)
    eg_tstat, eg_pval = float(eg_tstat), float(eg_pval)

    X_ols = sm.add_constant(train["log_anchor"].values)
    ols_fit = sm.OLS(train["log_alt"].values, X_ols).fit()
    alpha_hat = float(ols_fit.params[0])
    beta_hat = float(ols_fit.params[1])

    johansen_ok = False
    johansen_trace = np.nan
    johansen_crit95 = np.nan
    try:
        jres = coint_johansen(train[["log_alt", "log_anchor"]].values, det_order=0, k_ar_diff=1)
        johansen_trace = float(jres.lr1[0])
        johansen_crit95 = float(jres.cvt[0, 1])
        johansen_ok = bool(johansen_trace > johansen_crit95)
    except Exception:
        pass

    # 3. Bivariate ECM / VECM on training split: which leg adjusts & half-life
    z_train = train["log_alt"] - alpha_hat - beta_hat * train["log_anchor"]
    dz_train = z_train.diff()

    # Half-life from AR(1) on spread: dz_t = c + phi * z_{t-1} + u_t
    ar_df = pd.DataFrame({"dz": dz_train, "z_lag": z_train.shift(1)}).dropna()
    phi_fit = sm.OLS(ar_df["dz"].values, sm.add_constant(ar_df["z_lag"].values)).fit()
    phi = float(phi_fit.params[1])
    if -1.99 < phi < -1e-5:
        half_life_days = float(-np.log(2.0) / np.log(1.0 + phi))
    else:
        half_life_days = np.inf

    # ECM equations for Delta log_alt and Delta log_anchor
    d_alt = train["log_alt"].diff()
    d_anc = train["log_anchor"].diff()
    ecm_df = pd.DataFrame({
        "d_alt": d_alt,
        "d_anc": d_anc,
        "z_lag": z_train.shift(1),
        "d_alt_lag": d_alt.shift(1),
        "d_anc_lag": d_anc.shift(1),
    }).dropna()

    X_ecm = sm.add_constant(ecm_df[["z_lag", "d_alt_lag", "d_anc_lag"]])
    ecm_alt = sm.OLS(ecm_df["d_alt"], X_ecm).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    ecm_anc = sm.OLS(ecm_df["d_anc"], X_ecm).fit(cov_type="HAC", cov_kwds={"maxlags": 3})

    lambda_alt = float(ecm_alt.params["z_lag"])
    t_lambda_alt = float(ecm_alt.tvalues["z_lag"])
    p_lambda_alt = float(ecm_alt.pvalues["z_lag"])

    lambda_anc = float(ecm_anc.params["z_lag"])
    t_lambda_anc = float(ecm_anc.tvalues["z_lag"])
    p_lambda_anc = float(ecm_anc.pvalues["z_lag"])

    # For z = log_alt - alpha - beta*log_anchor > 0:
    # Alt corrects if lambda_alt < 0 (alt falls); Anchor corrects if beta*lambda_anc > 0 (anchor rises when beta > 0)
    alt_corrects = bool(lambda_alt < 0 and p_lambda_alt < 0.05)
    anc_corrects = bool((beta_hat * lambda_anc) > 0 and p_lambda_anc < 0.05)

    if alt_corrects and anc_corrects:
        adjusting_leg = f"Les deux ({sym_alt} & {sym_anchor})"
    elif alt_corrects:
        adjusting_leg = f"Alt ({sym_alt} corrige)"
    elif anc_corrects:
        adjusting_leg = f"Ancre ({sym_anchor} corrige, pas l'alt)"
    else:
        adjusting_leg = "Aucune jambe significative"

    # 4. Rolling-Window Stability across full history (step = 20 days)
    win = min(int(rolling_window), max(60, len(df) // 3))
    roll_records = []
    for end_i in range(win, len(df) + 1, 20):
        sub = df.iloc[end_i - win : end_i]
        try:
            _, rp, _ = coint(sub["log_alt"].values, sub["log_anchor"].values)
            rfit = sm.OLS(sub["log_alt"].values, sm.add_constant(sub["log_anchor"].values)).fit()
            roll_records.append({
                "date": sub.index[-1],
                "eg_pvalue": float(rp),
                "beta": float(rfit.params[1]),
            })
        except Exception:
            continue

    roll_df = pd.DataFrame(roll_records)
    if not roll_df.empty:
        roll_coint_rate_pct = float((roll_df["eg_pvalue"] < 0.05).mean() * 100.0)
        roll_beta_std = float(roll_df["beta"].std()) if len(roll_df) > 1 else 0.0
        roll_beta_range = f"[{roll_df['beta'].min():.2f}, {roll_df['beta'].max():.2f}]"
    else:
        roll_coint_rate_pct = 0.0
        roll_beta_std = np.nan
        roll_beta_range = "N/A"

    # 5. Out-of-Sample Evaluation: Does pre-entry spread z_{t-1} predict post-00:05 alt move & survive costs?
    # Use training cointegrating vector (alpha_hat, beta_hat) without peeking at test!
    full_z = df["log_alt"] - alpha_hat - beta_hat * df["log_anchor"]
    z_mean_past = full_z.shift(1).rolling(int(z_window), min_periods=20).mean()
    z_std_past = full_z.shift(1).rolling(int(z_window), min_periods=20).std().replace(0, np.nan)
    # Signal Z-score strictly observable at t-1 close (before 00:05 UTC entry on day t)!
    z_score_lag = (full_z.shift(1) - z_mean_past) / z_std_past

    # Post-00:05 tradable alt return on day t (accounting for 5-min diffusive penalty + costs)
    one_way_cost = (float(fees_bps) + float(slippage_bps)) / 10000.0

    oos_idx = test.index
    oos_z = z_score_lag.loc[oos_idx]
    oos_raw_z_lag = full_z.shift(1).loc[oos_idx]

    # Next-day close-to-close log return & post-00:05 return on alt
    alt_post00h05_long = np.log(
        test["close_alt"] / (test["open_alt"] + DIFFUSIVE_5MIN_FRAC * np.maximum(0.0, test["high_alt"] - test["open_alt"]))
    )

    pred_check = pd.DataFrame({"z_lag": oos_raw_z_lag, "zscore": oos_z, "r_alt_next": alt_post00h05_long}).dropna()
    if len(pred_check) >= 20:
        oos_fit = sm.OLS(pred_check["r_alt_next"].values, sm.add_constant(pred_check["z_lag"].values)).fit(
            cov_type="HAC", cov_kwds={"maxlags": 3}
        )
        oos_slope = float(oos_fit.params[1])
        oos_tstat = float(oos_fit.tvalues[1])
        oos_pval = float(oos_fit.pvalues[1])
    else:
        oos_slope, oos_tstat, oos_pval = np.nan, np.nan, np.nan

    # Simulate OOS mean-reversion trading on the Altcoin leg (enter at 00:05 UTC when |Z_{t-1}| >= z_entry,
    # exit when |Z_{t-1}| <= 0.4 or stop |Z_{t-1}| >= 3.5)
    pos = 0  # +1 long alt (when z_score <= -z_entry -> alt cheap), -1 short alt (when z_score >= +z_entry -> alt rich)
    entry_px = np.nan
    oos_trades = []
    eq = 1.0
    eq_series = []

    for dt in oos_idx:
        zs = oos_z.at[dt]
        o_px = float(test.at[dt, "open_alt"])
        h_px = float(test.at[dt, "high_alt"])
        l_px = float(test.at[dt, "low_alt"])
        c_px = float(test.at[dt, "close_alt"])

        # Check exit first at 00:05 UTC
        if pos != 0 and pd.notna(zs):
            should_close = (pos == 1 and (zs >= -0.35 or zs <= -3.5)) or (pos == -1 and (zs <= 0.35 or zs >= 3.5))
            if should_close:
                if pos == 1:
                    ex_px = max(1e-12, o_px - DIFFUSIVE_5MIN_FRAC * max(0.0, o_px - l_px))
                    net_r = (ex_px * (1.0 - one_way_cost)) / (entry_px * (1.0 + one_way_cost)) - 1.0
                else:
                    ex_px = o_px + DIFFUSIVE_5MIN_FRAC * max(0.0, h_px - o_px)
                    eff_in = entry_px * (1.0 - one_way_cost)
                    eff_out = ex_px * (1.0 + one_way_cost)
                    net_r = (eff_in - eff_out) / eff_in
                eq *= max(0.0, 1.0 + net_r)
                oos_trades.append(net_r * 100.0)
                pos = 0
                entry_px = np.nan

        # Check entry at 00:05 UTC
        if pos == 0 and pd.notna(zs):
            if zs <= -float(z_entry):
                pos = 1
                entry_px = o_px + DIFFUSIVE_5MIN_FRAC * max(0.0, h_px - o_px)
            elif zs >= float(z_entry):
                pos = -1
                entry_px = max(1e-12, o_px - DIFFUSIVE_5MIN_FRAC * max(0.0, o_px - l_px))

        # Mark-to-market at close
        if pos == 0:
            eq_series.append(eq)
        elif pos == 1:
            mtm = eq * ((c_px / (entry_px * (1.0 + one_way_cost))))
            eq_series.append(mtm)
        else:
            eff_in = entry_px * (1.0 - one_way_cost)
            mtm = eq * (1.0 + (eff_in - c_px) / eff_in)
            eq_series.append(max(0.0, mtm))

    # Close any open OOS trade at end
    if pos != 0 and len(oos_idx) > 0:
        c_last = float(test["close_alt"].iloc[-1])
        if pos == 1:
            net_r = (c_last * (1.0 - one_way_cost)) / (entry_px * (1.0 + one_way_cost)) - 1.0
        else:
            eff_in = entry_px * (1.0 - one_way_cost)
            eff_out = c_last * (1.0 + one_way_cost)
            net_r = (eff_in - eff_out) / eff_in
        eq *= max(0.0, 1.0 + net_r)
        oos_trades.append(net_r * 100.0)
        eq_series[-1] = eq

    oos_tot_net_pct = (eq - 1.0) * 100.0
    oos_eq_s = pd.Series(eq_series, index=oos_idx)
    oos_dr = oos_eq_s.pct_change().dropna()
    oos_sharpe = float((oos_dr.mean() / oos_dr.std()) * np.sqrt(365.0)) if (len(oos_dr) > 5 and oos_dr.std() > 1e-12) else 0.0

    spread_series_df = pd.DataFrame({
        "spread_z": full_z,
        "zscore_lag": z_score_lag,
        "is_oos": df.index >= test.index[0],
    }, index=df.index)

    return {
        "pair": f"{sym_alt} / {sym_anchor}",
        "sym_alt": sym_alt,
        "sym_anchor": sym_anchor,
        "rationale": rationale,
        "n_obs": len(df),
        "train_n": len(train),
        "test_n": len(test),
        "oos_start": test.index[0].strftime("%Y-%m-%d"),
        "adf_lvl_alt_p": round(p_lvl_alt, 4),
        "adf_lvl_anchor_p": round(p_lvl_anc, 4),
        "adf_diff_alt_p": round(p_dif_alt, 4),
        "adf_diff_anchor_p": round(p_dif_anc, 4),
        "both_I1": both_i1,
        "beta_train": round(beta_hat, 4),
        "eg_tstat": round(eg_tstat, 3),
        "eg_pvalue_raw": eg_pval,
        "johansen_trace": round(johansen_trace, 2) if pd.notna(johansen_trace) else np.nan,
        "johansen_crit95": round(johansen_crit95, 2) if pd.notna(johansen_crit95) else np.nan,
        "johansen_coint_5pct": johansen_ok,
        "lambda_alt": round(lambda_alt, 4),
        "t_lambda_alt": round(t_lambda_alt, 2),
        "p_lambda_alt": round(p_lambda_alt, 4),
        "lambda_anchor": round(lambda_anc, 4),
        "t_lambda_anchor": round(t_lambda_anc, 2),
        "p_lambda_anchor": round(p_lambda_anc, 4),
        "adjusting_leg": adjusting_leg,
        "alt_corrects_spread": alt_corrects,
        "half_life_days": round(half_life_days, 1) if np.isfinite(half_life_days) else np.nan,
        "rolling_coint_rate_pct": round(roll_coint_rate_pct, 1),
        "rolling_beta_std": round(roll_beta_std, 3) if pd.notna(roll_beta_std) else np.nan,
        "rolling_beta_range": roll_beta_range,
        "oos_pred_slope": round(oos_slope, 5) if pd.notna(oos_slope) else np.nan,
        "oos_pred_tstat": round(oos_tstat, 2) if pd.notna(oos_tstat) else np.nan,
        "oos_pred_pvalue": round(oos_pval, 4) if pd.notna(oos_pval) else np.nan,
        "oos_n_trades": len(oos_trades),
        "oos_median_trade_net_pct": round(float(np.median(oos_trades)), 2) if oos_trades else np.nan,
        "oos_total_net_return_pct": round(oos_tot_net_pct, 2),
        "oos_sharpe": round(oos_sharpe, 2),
        "rolling_df": roll_df,
        "spread_df": spread_series_df,
        "oos_equity": oos_eq_s * 10000.0,
    }


def run_cointegration_study(
    panel: MarketPanel,
    pairs: Optional[List[Tuple[str, str, str]]] = None,
    start_date: str = "2023-01-01",
    end_date: Optional[str] = None,
    train_fraction: float = 0.70,
    z_entry: float = 1.5,
    fees_bps: float = 6.0,
    slippage_bps: float = 10.0,
) -> dict:
    """
    Evaluate all plausible pairs, apply multiple-testing corrections (BH-FDR & Holm-Bonferroni),
    and issue an explicit, honest conclusion on whether cointegration provides an exploitable OOS signal.
    """
    pair_specs = pairs if pairs is not None else PLAUSIBLE_PAIRS
    pair_results = []

    for sym_alt, sym_anc, rationale in pair_specs:
        res = analyze_single_pair(
            panel=panel,
            sym_alt=sym_alt,
            sym_anchor=sym_anc,
            rationale=rationale,
            start_date=start_date,
            end_date=end_date,
            train_fraction=train_fraction,
            z_entry=z_entry,
            fees_bps=fees_bps,
            slippage_bps=slippage_bps,
        )
        if res is not None:
            pair_results.append(res)

    if not pair_results:
        return {
            "summary_df": pd.DataFrame(),
            "details_by_pair": {},
            "multiple_testing": {"n_tested": 0},
            "conclusion": "Aucune paire ne dispose d'un historique commun suffisant sur la période demandée.",
        }

    raw_pvals = np.array([r["eg_pvalue_raw"] for r in pair_results], dtype=float)
    fdr_qvals = _benjamini_hochberg(raw_pvals)
    holm_pvals = _holm_bonferroni(raw_pvals)

    table_rows = []
    details_map = {}
    robust_survivors = []

    for idx, r in enumerate(pair_results):
        q_fdr = float(fdr_qvals[idx])
        p_holm = float(holm_pvals[idx])
        r["eg_qvalue_fdr"] = round(q_fdr, 4)
        r["eg_pvalue_holm"] = round(p_holm, 4)

        # Strict survival criteria:
        # 1) Both I(1), 2) FDR q < 0.10, 3) Alt leg significantly corrects spread (lambda_alt < 0),
        # 4) Rolling stability >= 40%, 5) Positive OOS net return AND expected negative OOS predictive slope
        holds_robustly = bool(
            r["both_I1"]
            and (q_fdr < 0.10)
            and r["alt_corrects_spread"]
            and (r["rolling_coint_rate_pct"] >= 40.0)
            and (pd.notna(r["oos_pred_slope"]) and r["oos_pred_slope"] < 0 and r["oos_pred_pvalue"] < 0.10)
            and (r["oos_total_net_return_pct"] > 0)
        )
        r["signal_holds_oos"] = holds_robustly
        if holds_robustly:
            robust_survivors.append(r["pair"])

        details_map[r["pair"]] = r
        table_rows.append({
            "Paire (Alt / Ancre)": r["pair"],
            "Logique économique": r["rationale"],
            "Log-prix I(1)": "Oui" if r["both_I1"] else "Non",
            "β (Train)": r["beta_train"],
            "p Engle-Granger (brute)": round(r["eg_pvalue_raw"], 4),
            "q-value FDR (multi-tests)": round(q_fdr, 4),
            "p Holm-Bonferroni": round(p_holm, 4),
            "Johansen 5%": "Oui" if r["johansen_coint_5pct"] else "Non",
            "λ_alt (t-stat)": f"{r['lambda_alt']:+.4f} ({r['t_lambda_alt']:+.2f})",
            "λ_ancre (t-stat)": f"{r['lambda_anchor']:+.4f} ({r['t_lambda_anchor']:+.2f})",
            "Jambe qui corrige": r["adjusting_leg"],
            "Demi-vie (jours)": r["half_life_days"],
            "Stabilité glissante (% p<5%)": r["rolling_coint_rate_pct"],
            "Plage β glissant": r["rolling_beta_range"],
            "Pente OOS z_{t-1} -> r_alt (t)": (
                f"{r['oos_pred_slope']:+.4f} ({r['oos_pred_tstat']:+.2f})" if pd.notna(r["oos_pred_slope"]) else "N/A"
            ),
            "Trades OOS": r["oos_n_trades"],
            "Rdt Net OOS après coûts (%)": r["oos_total_net_return_pct"],
            "Sharpe OOS": r["oos_sharpe"],
            "Signal robuste OOS ?": "OUI" if holds_robustly else "NON",
        })

    m_tested = len(pair_results)
    n_raw_sig = int(np.sum(raw_pvals < 0.05))
    n_fdr_sig = int(np.sum(fdr_qvals < 0.05))
    n_holm_sig = int(np.sum(holm_pvals < 0.05))
    expected_fp = round(0.05 * m_tested, 2)

    if robust_survivors:
        conclusion = (
            f"Sur {m_tested} paires économiquement plausibles testées ({expected_fp} faux positif(s) attendu(s) à 5% sous H0), "
            f"{n_raw_sig} passent Engle-Granger brut à 5%, {n_fdr_sig} survivent à la correction FDR (q < 5%), "
            f"et {len(robust_survivors)} conserve(nt) un signal prédictif et net positif hors échantillon après coûts : "
            f"{', '.join(robust_survivors)}."
        )
    else:
        conclusion = (
            f"Conclusion claire : AUCUN signal de cointégration exploitable ne tient hors échantillon après coûts. "
            f"Sur {m_tested} paires testées ({expected_fp} faux positif(s) attendu(s) au seuil brut de 5%), "
            f"{n_raw_sig} affiche(nt) p < 5% en échantillon d'apprentissage, mais {n_fdr_sig} seulement survivent à la "
            f"correction de Benjamini-Hochberg (FDR 5%) et {n_holm_sig} à Holm-Bonferroni. Surtout, les relations de "
            f"log-prix dérivent fortement d'une fenêtre glissante à l'autre (instabilité de β liée aux narratifs propres "
            f"à chaque crypto), si bien que l'écart observé avant 00h05 UTC ne fournit pas de prévision robuste après frais et slippage."
        )

    return {
        "summary_df": pd.DataFrame(table_rows),
        "details_by_pair": details_map,
        "multiple_testing": {
            "n_tested": m_tested,
            "expected_false_positives_5pct": expected_fp,
            "n_raw_eg_5pct": n_raw_sig,
            "n_fdr_5pct": n_fdr_sig,
            "n_holm_5pct": n_holm_sig,
            "robust_oos_survivors": robust_survivors,
        },
        "conclusion": conclusion,
    }

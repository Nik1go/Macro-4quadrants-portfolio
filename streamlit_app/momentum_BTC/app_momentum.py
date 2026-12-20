"""
Streamlit Dashboard for Crypto Momentum Trading (Multi-SMA 3-Pocket CTA Architecture).

Tab order:
1. STRATÉGIE & PIPELINE      : 3-Pocket Multi-SMA (40/50/60) CTA rules, eliminated hypotheses & Airflow architecture.
2. LIVE PIPELINE MONITORING  : Live 3-pocket BTC regimes, Top-6 Risk-Adj 30d Short candidates, alt bar chart, Live Paper Portfolio & NAV.
3. RECHERCHE & ÉTUDES        : 3-Pocket Ensemble vs BTC Buy & Hold, full parameter cluster heatmap, SMA stability plateau & Alpha/Beta attribution, 1H SVAR synthesis, and ZIP export.
"""

import glob
import json
import os
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from event_study import (
    MarketPanel,
    StrategyConfig,
    _precompute_indicators_for_config,
    build_point_in_time_universes,
    load_market_panel,
)


COLOR_POS_GREEN = "#00e676"
COLOR_NEG_RED = "#ff4444"
COLOR_ZERO_GREY = "#8890b5"
COLOR_ACCENT = "#00d4ff"
COLOR_BTC_ORANGE = "#f7931a"
BG_DARK = "#0a0e27"

SMA_POCKETS = (40, 50, 60)


def return_to_bar_color(val: float, tol: float = 1e-12) -> str:
    """
    Map a numeric percentage return strictly to bar color:
    - positive (> +tol) -> green
    - negative (< -tol) -> red
    - zero (|val| <= tol) -> grey
    Raises ValueError on missing (NaN/None) so missing values never become fake zeros.
    """
    if val is None or pd.isna(val):
        raise ValueError("Missing return (NaN/None) must be excluded before coloring, never mapped to zero.")
    v = float(val)
    if v > tol:
        return COLOR_POS_GREEN
    if v < -tol:
        return COLOR_NEG_RED
    return COLOR_ZERO_GREY


def build_alt_performance_bar_data(
    indicators: dict,
    today,
    max_per_side: int = 10,
) -> Tuple[pd.DataFrame, List[str], List[Tuple[str, float]], List[Tuple[str, float]], int]:
    """
    Build clean DataFrame & bar color list for 'Heatmap Performance Altcoins':
    - Excludes missing/NaN returns instead of turning them into fake 0.0% values.
    - Colors bars strictly by return sign: positive=green, negative=red, zero=grey.
    """
    alt_btc_cols = list(indicators.get("alt_btc_closes", pd.DataFrame()).columns)
    ret_3d_df = indicators.get("ret_3d", pd.DataFrame())
    above_df = indicators.get("alt_btc_above_sma_2d", pd.DataFrame())
    below_df = indicators.get("alt_btc_below_sma_2d", pd.DataFrame())
    fresh_u = indicators.get("fresh_usdt_mask", pd.DataFrame())

    rows = []
    long_candidates: List[Tuple[str, float]] = []
    short_candidates: List[Tuple[str, float]] = []
    n_missing_excluded = 0

    for sym in alt_btc_cols:
        if not sym.endswith("BTC"):
            continue
        base = sym[:-3]
        usdt_sym = base + "USDT"

        if (
            usdt_sym not in ret_3d_df.columns
            or today not in ret_3d_df.index
            or pd.isna(ret_3d_df.at[today, usdt_sym])
        ):
            n_missing_excluded += 1
            continue

        if not fresh_u.empty and (usdt_sym not in fresh_u.columns or not bool(fresh_u.at[today, usdt_sym])):
            n_missing_excluded += 1
            continue

        ret_val = float(ret_3d_df.at[today, usdt_sym])
        ret_pct = round(ret_val * 100.0, 2)

        above_2d = bool(above_df.at[today, sym]) if (sym in above_df.columns and today in above_df.index) else False
        below_2d = bool(below_df.at[today, sym]) if (sym in below_df.columns and today in below_df.index) else False

        rows.append({
            "Crypto": base,
            "Symbol": usdt_sym,
            "3D Return (%)": ret_pct,
            "raw_ret_3d": ret_val,
            "ALT/BTC > SMA (2d)": above_2d,
            "ALT/BTC < SMA (2d)": below_2d,
            "Statut Relatif": (
                "ALT/BTC < SMA (2j) - Éligible Short"
                if below_2d
                else ("ALT/BTC > SMA (2j)" if above_2d else "Neutre vs BTC")
            ),
        })

        if above_2d:
            long_candidates.append((usdt_sym, ret_val))
        if below_2d:
            short_candidates.append((usdt_sym, ret_val))

    if not rows:
        return pd.DataFrame(), [], long_candidates, short_candidates, n_missing_excluded

    full_df = pd.DataFrame(rows)
    df_short = full_df[full_df["ALT/BTC < SMA (2d)"]].nsmallest(max_per_side, "raw_ret_3d")
    df_long = full_df[full_df["ALT/BTC > SMA (2d)"]].nlargest(max_per_side, "raw_ret_3d")
    hm_df = pd.concat([df_long, df_short], ignore_index=True)

    if hm_df.empty:
        hm_df = pd.concat(
            [full_df.nlargest(max_per_side, "raw_ret_3d"), full_df.nsmallest(max_per_side, "raw_ret_3d")],
            ignore_index=True,
        )

    hm_df = hm_df.drop_duplicates(subset=["Crypto"]).sort_values("raw_ret_3d", ascending=False).reset_index(drop=True)
    colors = [return_to_bar_color(v) for v in hm_df["3D Return (%)"]]
    return hm_df, colors, long_candidates, short_candidates, n_missing_excluded


def _style_map(styler, func, subset):
    valid_cols = [c for c in subset if c in styler.data.columns]
    if not valid_cols:
        return styler
    if hasattr(styler, "map"):
        return styler.map(func, subset=valid_cols)
    return styler.applymap(func, subset=valid_cols)


def _color_signed_cell(val):
    if pd.isna(val):
        return ""
    try:
        v = float(val)
        if v > 0:
            return f"color: {COLOR_POS_GREEN}; font-weight: 600;"
        if v < 0:
            return f"color: {COLOR_NEG_RED}; font-weight: 600;"
        return f"color: {COLOR_ZERO_GREY};"
    except Exception:
        return ""


@st.cache_data(show_spinner=False)
def _cached_market_panel(crypto_data_dir: str, dir_stamp: float) -> MarketPanel:
    return load_market_panel(data_root=crypto_data_dir)


def _get_dir_stamp(crypto_data_dir: str) -> float:
    btc_csv = os.path.join(crypto_data_dir, "ALT_USDT", "BTCUSDT.csv")
    du_json = os.path.join(crypto_data_dir, "daily_universe.json")
    t1 = os.path.getmtime(btc_csv) if os.path.exists(btc_csv) else 0.0
    t2 = os.path.getmtime(du_json) if os.path.exists(du_json) else 0.0
    return max(t1, t2)


def _dark_plotly_layout(fig, title: str = "", height: int = 380):
    layout_kwargs = dict(
        plot_bgcolor=BG_DARK,
        paper_bgcolor=BG_DARK,
        font=dict(color="white"),
        height=height,
        margin=dict(l=35, r=25, t=48 if title else 25, b=40),
        legend=dict(bgcolor="rgba(10,14,39,0.85)", bordercolor="#3d4263", font=dict(color="white")),
    )
    if title:
        layout_kwargs["title"] = dict(text=title, font=dict(color="white", size=14))
    else:
        layout_kwargs["title"] = dict(text="")
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(gridcolor="#1e2448", zerolinecolor="#3d4263")
    fig.update_yaxes(gridcolor="#1e2448", zerolinecolor="#3d4263")
    return fig


def _render_full_cluster_heatmap(grid_df: pd.DataFrame, hm_metric: str):
    """Render the full multi-parameter cluster heatmap (supports both CTA plateau & legacy grids)."""
    df_hm = grid_df.copy()
    cands_y = ["SMA", "Lookback"]
    cands_x = ["LongLeg", "RankMode", "Basket", "StdMult", "ATR", "VolFilter", "Streak", "Skew"]

    vary_y = [c for c in cands_y if c in df_hm.columns and df_hm[c].nunique() > 1]
    vary_x = [c for c in cands_x if c in df_hm.columns and df_hm[c].nunique() > 1]

    if vary_y:
        df_hm = df_hm.sort_values(vary_y)
        df_hm["_Y"] = df_hm[vary_y[0]].astype(str).str.zfill(3)
        for yc in vary_y[1:]:
            df_hm["_Y"] = df_hm["_Y"] + " / " + df_hm[yc].astype(str).str.zfill(3)
        y_title = " / ".join(vary_y)
    else:
        df_hm["_Y"] = "Config"
        y_title = "Paramètres Y"

    abbrev = {
        "LongLeg": "Long",
        "RankMode": "Rank",
        "Basket": "K",
        "StdMult": "Std",
        "ATR": "ATR",
        "VolFilter": "Vol",
        "Streak": "Str",
        "Skew": "Sk",
    }
    if vary_x:
        parts = []
        for xc in vary_x:
            v = df_hm[xc].astype(str)
            if df_hm[xc].dtype == bool or set(df_hm[xc].dropna().unique()).issubset({True, False, "True", "False"}):
                v = v.str[0]
            parts.append(f"{abbrev.get(xc, xc)}=" + v)
        df_hm["_X"] = parts[0]
        for p in parts[1:]:
            df_hm["_X"] = df_hm["_X"] + " | " + p
        x_title = " | ".join(abbrev.get(c, c) for c in vary_x)
    else:
        df_hm["_X"] = "All"
        x_title = "Paramètres X"

    pivot_val = df_hm.pivot_table(index="_Y", columns="_X", values=hm_metric, aggfunc="mean")
    pivot_val = pivot_val.sort_index().reindex(sorted(pivot_val.columns), axis=1)

    pivot_tr = (
        df_hm.pivot_table(index="_Y", columns="_X", values="Trades", aggfunc="mean").reindex_like(pivot_val)
        if "Trades" in df_hm.columns
        else None
    )
    pivot_ex1 = (
        df_hm.pivot_table(index="_Y", columns="_X", values="Ex-Top1 Return (%)", aggfunc="mean").reindex_like(pivot_val)
        if "Ex-Top1 Return (%)" in df_hm.columns
        else None
    )
    pivot_ret = (
        df_hm.pivot_table(index="_Y", columns="_X", values="Total Return (%)", aggfunc="mean").reindex_like(pivot_val)
        if "Total Return (%)" in df_hm.columns
        else None
    )

    n_rows, n_cols = pivot_val.shape
    z_raw = pivot_val.to_numpy(dtype=float)

    y_labels = [
        " / ".join(str(int(tok.strip())) if tok.strip().isdigit() else tok.strip() for tok in lbl.split("/"))
        for lbl in pivot_val.index
    ]

    text_mat = []
    hover_mat = []
    for r_i in range(n_rows):
        t_row = []
        h_row = []
        for c_i in range(n_cols):
            val = z_raw[r_i, c_i]
            if np.isnan(val):
                t_row.append("")
                h_row.append("")
                continue
            fmt = f"{val:.2f}" if hm_metric in ("Sharpe Ratio", "Calmar") else f"{val:.1f}"
            t_row.append(fmt)
            h_parts = [f"<b>{y_title}: {y_labels[r_i]}</b>", f"{pivot_val.columns[c_i]}", f"{hm_metric}: <b>{val:.2f}</b>"]
            if pivot_ret is not None and pd.notna(pivot_ret.iat[r_i, c_i]):
                h_parts.append(f"Total Return: {pivot_ret.iat[r_i, c_i]:+.2f}%")
            if pivot_ex1 is not None and pd.notna(pivot_ex1.iat[r_i, c_i]):
                h_parts.append(f"Hors Meilleur Trade: {pivot_ex1.iat[r_i, c_i]:+.2f}%")
            if pivot_tr is not None and pd.notna(pivot_tr.iat[r_i, c_i]):
                h_parts.append(f"Trades: {int(round(pivot_tr.iat[r_i, c_i]))}")
            h_row.append("<br>".join(h_parts))
        text_mat.append(t_row)
        hover_mat.append(h_row)

    colorscale = "RdYlGn_r" if hm_metric == "Max Drawdown (%)" else "RdYlGn"
    hm_kwargs = dict(
        z=z_raw.tolist(),
        x=list(pivot_val.columns),
        y=y_labels,
        colorscale=colorscale,
        text=text_mat,
        texttemplate="%{text}",
        textfont=dict(size=max(9, min(12, int(130 / max(n_cols, 1)))), color="white"),
        hovertext=hover_mat,
        hoverinfo="text",
        showscale=True,
        xgap=2,
        ygap=2,
        colorbar=dict(
            title=dict(text=hm_metric, font=dict(color="white", size=11)),
            tickfont=dict(color="white", size=10),
            thickness=14,
            len=0.85,
        ),
    )
    if hm_metric in ("Sharpe Ratio", "Calmar", "Total Return (%)", "Ex-Top1 Return (%)"):
        hm_kwargs["zmid"] = 0.0

    row_px = max(34, min(52, int(420 / max(n_rows, 1))))
    total_h = max(360, n_rows * row_px + 170)
    x_fsize = max(9, min(11, int(1050 / max(n_cols * 9, 1))))

    fig_hm = go.Figure(data=go.Heatmap(**hm_kwargs))
    fig_hm.update_layout(
        title=dict(
            text=f"{hm_metric} - Cartographie du Plateau ({n_rows} SMA x {n_cols} variantes = {n_rows * n_cols} configs)",
            font=dict(color="white", size=13),
        ),
        xaxis=dict(
            title=x_title,
            tickfont=dict(color="white", size=x_fsize),
            title_font=dict(color="white", size=11),
            tickangle=-35,
        ),
        yaxis=dict(
            title=y_title,
            tickfont=dict(color="white", size=11),
            title_font=dict(color="white", size=11),
            autorange="reversed",
        ),
        plot_bgcolor=BG_DARK,
        paper_bgcolor=BG_DARK,
        margin=dict(l=80, r=30, t=55, b=140),
        height=total_h,
    )
    st.plotly_chart(fig_hm, use_container_width=True)


def _render_sma_plateau_and_attribution_section(plat_df: pd.DataFrame):
    """
    Visual, reader-friendly rendering of Section 3:
    1) Left chart : SMA stability plateau curve (Risk-Adj 30j vs Raw 14j vs BTC Buy & Hold Sharpe).
    2) Right chart: Color-coded annual returns & Alpha heatmap (2023..2026 + Alpha/yr).
    3) Clear dynamic takeaway box explaining what the reader should conclude.
    4) Compact, cleanly formatted comparison table inside a collapsed expander.
    """
    if plat_df is None or plat_df.empty or "variant" not in plat_df.columns:
        st.info("Données du plateau SMA indisponibles.")
        return

    df = plat_df.copy()
    btc_rows = df[df["variant"].astype(str).str.contains("BTC_BuyAndHold", case=False, na=False)]
    btc_row = btc_rows.iloc[0] if not btc_rows.empty else None

    def _extract_sma_series(prefix: str) -> pd.DataFrame:
        sub = df[df["variant"].astype(str).str.startswith(prefix) & df["variant"].astype(str).str.contains("_SMA")].copy()
        if sub.empty:
            return sub
        sub["sma"] = sub["variant"].astype(str).str.extract(r"_SMA(\d+)").astype(float)
        return sub.dropna(subset=["sma"]).sort_values("sma").reset_index(drop=True)

    # Support both new Hybrid LS3_Hybrid50 plateau CSV and legacy M12_RiskAdj30 / M11_Raw14 CSVs
    primary_sma = _extract_sma_series("LS3_Hybrid50_Fresh15_HalfSMA")
    primary_label = "Hybride 50/50 Fresh15 + Exit SMA/2 (Retenu)"
    ref_sma = _extract_sma_series("M12_SpotBTC_RiskAdj30")
    ref_label = "Spot BTC Seul + Short 6 (Référence)"
    ens_rows = df[df["variant"].astype(str).str.startswith("LS3_Hybrid50_Fresh15_HalfSMA_Ensemble")]

    if primary_sma.empty:
        primary_sma = _extract_sma_series("M12_RiskAdj30")
        primary_label = "Risk-Adj 30j (Retenu)"
        ref_sma = _extract_sma_series("M11_Raw14")
        ref_label = "Brut 14j (Référence)"
        ens_rows = df[df["variant"].astype(str).str.startswith("M12_RiskAdj30_Ensemble")]

    m12_sma = primary_sma
    m11_sma = ref_sma
    ens_row = ens_rows.iloc[0] if not ens_rows.empty else None

    col_left, col_right = st.columns([1.05, 1.15])

    # ── LEFT: SMA STABILITY PLATEAU CURVE (SHARPE) ──
    with col_left:
        fig_plat = go.Figure()
        if not m12_sma.empty:
            # Shaded green band highlighting the validated 40-60 production plateau
            fig_plat.add_vrect(
                x0=37,
                x1=63,
                fillcolor="rgba(0, 230, 118, 0.10)",
                line=dict(color="rgba(0, 230, 118, 0.35)", width=1, dash="dot"),
                annotation_text="Plateau retenu (40-60)",
                annotation_position="top left",
                annotation_font=dict(color=COLOR_POS_GREEN, size=11),
            )
            hover_m12 = [
                (
                    f"<b>SMA {int(r['sma'])} ({primary_label})</b><br>"
                    f"Sharpe : {r['sharpe']:.2f}<br>"
                    f"Rendement : {r['total_return_pct']:+.1f}%<br>"
                    f"Calmar : {r['calmar']:.2f} | Max DD : -{r['max_dd_pct']:.1f}%<br>"
                    f"Alpha vs BTC : {r.get('alpha_ann_pct', 0.0):+.1f}%/an | Bêta : {r.get('beta_btc', 0.0):.2f}"
                )
                for _, r in m12_sma.iterrows()
            ]
            fig_plat.add_trace(go.Scatter(
                x=m12_sma["sma"],
                y=m12_sma["sharpe"],
                mode="lines+markers+text",
                name=primary_label,
                line=dict(color=COLOR_POS_GREEN, width=3.0),
                marker=dict(size=9, color=COLOR_POS_GREEN),
                text=[f"{v:.2f}" for v in m12_sma["sharpe"]],
                textposition="top center",
                textfont=dict(color=COLOR_POS_GREEN, size=10),
                hovertext=hover_m12,
                hoverinfo="text",
            ))

        if not m11_sma.empty:
            fig_plat.add_trace(go.Scatter(
                x=m11_sma["sma"],
                y=m11_sma["sharpe"],
                mode="lines+markers",
                name=ref_label,
                line=dict(color=COLOR_ACCENT, width=1.8, dash="dot"),
                marker=dict(size=6, color=COLOR_ACCENT),
                hovertemplate=f"<b>SMA %{{x:.0f}} ({ref_label})</b><br>Sharpe : %{{y:.2f}}<extra></extra>",
            ))

        if btc_row is not None and pd.notna(btc_row.get("sharpe")):
            btc_sr = float(btc_row["sharpe"])
            fig_plat.add_hline(
                y=btc_sr,
                line_dash="dash",
                line_color=COLOR_BTC_ORANGE,
                annotation_text=f"BTC Buy & Hold (Sharpe {btc_sr:.2f})",
                annotation_position="bottom right",
                annotation_font=dict(color=COLOR_BTC_ORANGE, size=11),
            )

        _dark_plotly_layout(fig_plat, "Plateau de stabilité du Sharpe par horizon SMA", height=370)
        fig_plat.update_layout(
            xaxis=dict(title="Période SMA (jours)", tickmode="array", tickvals=[30, 40, 50, 60, 75, 90]),
            yaxis=dict(title="Sharpe Ratio", rangemode="tozero"),
            legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5),
            margin=dict(l=45, r=20, t=48, b=75),
        )
        st.plotly_chart(fig_plat, use_container_width=True)

    # ── RIGHT: COLOR-CODED ANNUAL RETURNS & ALPHA HEATMAP ──
    with col_right:
        yr_cols = sorted([c for c in df.columns if c.startswith("ret_") and df[c].notna().any()])
        hm_rows = []
        if btc_row is not None:
            hm_rows.append(("BTC Buy & Hold", btc_row))
        sma_label_map = {
            30: "SMA 30 (trop rapide)",
            40: "SMA 40 (Poche 1)",
            50: "SMA 50 (Poche 2)",
            60: "SMA 60 (Poche 3)",
            75: "SMA 75",
            90: "SMA 90 (trop lente)",
        }
        for _, r in m12_sma.iterrows():
            s_int = int(r["sma"])
            hm_rows.append((sma_label_map.get(s_int, f"SMA {s_int}"), r))
        if ens_row is not None:
            hm_rows.append(("Ensemble Multi-SMA", ens_row))

        if hm_rows and yr_cols:
            col_keys = yr_cols + (["alpha_ann_pct"] if "alpha_ann_pct" in df.columns else [])
            col_labels = [c.replace("ret_", "") for c in yr_cols] + (["Alpha / an"] if "alpha_ann_pct" in df.columns else [])
            row_labels = [lbl for lbl, _ in hm_rows]

            z_vals, txt_vals, hov_vals = [], [], []
            for lbl, r in hm_rows:
                z_r, t_r, h_r = [], [], []
                for ck, cl in zip(col_keys, col_labels):
                    v = r.get(ck, np.nan)
                    if pd.isna(v):
                        z_r.append(None)
                        t_r.append("-")
                        h_r.append(f"<b>{lbl}</b><br>{cl} : N/A")
                    else:
                        vf = float(v)
                        z_r.append(vf)
                        t_r.append(f"{vf:+.1f}%")
                        h_r.append(
                            f"<b>{lbl} - {cl}</b><br>"
                            f"Performance : <b>{vf:+.1f}%</b><br>"
                            f"Sharpe global : {r.get('sharpe', 0.0):.2f} | Max DD : -{r.get('max_dd_pct', 0.0):.1f}%<br>"
                            f"Bêta vs BTC : {r.get('beta_btc', 0.0):.2f}"
                        )
                z_vals.append(z_r)
                txt_vals.append(t_r)
                hov_vals.append(h_r)

            fig_yr_hm = go.Figure(data=go.Heatmap(
                z=z_vals,
                x=col_labels,
                y=row_labels,
                colorscale="RdYlGn",
                zmid=0.0,
                zmin=-55.0,
                zmax=55.0,
                text=txt_vals,
                texttemplate="%{text}",
                textfont=dict(size=11, color="white"),
                hovertext=hov_vals,
                hoverinfo="text",
                xgap=3,
                ygap=3,
                showscale=True,
                colorbar=dict(
                    title=dict(text="Perf (%)", font=dict(color="white", size=10)),
                    tickfont=dict(color="white", size=9),
                    thickness=12,
                ),
            ))
            _dark_plotly_layout(fig_yr_hm, "Heatmap des rendements par année & Alpha vs BTC (%)", height=370)
            fig_yr_hm.update_layout(
                yaxis=dict(autorange="reversed", tickfont=dict(color="white", size=11)),
                xaxis=dict(side="top", tickfont=dict(color="white", size=11)),
                margin=dict(l=145, r=20, t=75, b=20),
            )
            st.plotly_chart(fig_yr_hm, use_container_width=True)

    # ── DYNAMIC ANALYTICAL TAKEAWAYS BOX ──
    core_40_60 = m12_sma[m12_sma["sma"].isin([40, 50, 60])] if not m12_sma.empty else pd.DataFrame()
    sr_min = float(core_40_60["sharpe"].min()) if not core_40_60.empty else 0.0
    sr_max = float(core_40_60["sharpe"].max()) if not core_40_60.empty else 0.0
    alpha_min = float(core_40_60["alpha_ann_pct"].min()) if (not core_40_60.empty and "alpha_ann_pct" in core_40_60.columns) else 0.0
    alpha_max = float(core_40_60["alpha_ann_pct"].max()) if (not core_40_60.empty and "alpha_ann_pct" in core_40_60.columns) else 0.0
    beta_avg = float(core_40_60["beta_btc"].mean()) if (not core_40_60.empty and "beta_btc" in core_40_60.columns) else 0.0
    corr_avg = float(core_40_60["corr_btc"].mean()) if (not core_40_60.empty and "corr_btc" in core_40_60.columns) else 0.0

    n_dom = 0
    n_tot_cmp = 0
    if not m12_sma.empty and not m11_sma.empty:
        merged_cmp = pd.merge(m12_sma[["sma", "sharpe"]], m11_sma[["sma", "sharpe"]], on="sma", suffixes=("_12", "_11"))
        n_tot_cmp = len(merged_cmp)
        n_dom = int((merged_cmp["sharpe_12"] > merged_cmp["sharpe_11"]).sum())

    btc_2026 = float(btc_row["ret_2026"]) if (btc_row is not None and "ret_2026" in btc_row and pd.notna(btc_row["ret_2026"])) else None
    core_2026 = float(core_40_60["ret_2026"].mean()) if (not core_40_60.empty and "ret_2026" in core_40_60.columns) else None
    bear_line = (
        f"En marché baissier 2026, le plateau 40-60 délivre en moyenne <b>{core_2026:+.1f}%</b> alors que BTC Buy & Hold recule de <b>{btc_2026:+.1f}%</b>."
        if (btc_2026 is not None and core_2026 is not None)
        else "Le profil reste fortement protecteur lors des phases baissières du Bitcoin."
    )

    st.markdown(
        f"""
        <div style="background-color:#121633; border-left:4px solid #00d4ff; border-radius:6px; padding:14px 18px; margin-top:8px; margin-bottom:12px;">
            <div style="color:#00d4ff; font-weight:700; font-size:14px; margin-bottom:8px;">CE QU'IL FAUT RETENIR DE CETTE ANALYSE</div>
            <ul style="color:#e2e8f0; margin:0; padding-left:18px; line-height:1.65; font-size:13.5px;">
                <li><b>Vrai plateau de stabilité sur SMA 40 à 60 (pas de sur-optimisation) :</b> toutes les SMA de cette zone affichent un Sharpe compris entre <b>{sr_min:.2f}</b> et <b>{sr_max:.2f}</b>, tandis que SMA 30 (trop bruitée) et SMA 90 (trop lente) décrochent nettement. Répartir le capital en <b>3 poches (40 / 50 / 60)</b> supprime le risque de parier sur une seule fenêtre.</li>
                <li><b>Domination du classement ajusté du risque (30j) :</b> le tri par <i>rendement / volatilité</i> sur 30 jours bat le classement brut 14 jours sur <b>{n_dom}/{n_tot_cmp} horizons SMA</b> en éliminant les altcoins erratiques.</li>
                <li><b>Forte décorrélation & alpha pur face au BTC :</b> avec un Bêta moyen de <b>{beta_avg:.2f}</b> et une corrélation de <b>{corr_avg:.2f}</b>, le plateau génère entre <b>{alpha_min:+.1f}%</b> et <b>{alpha_max:+.1f}%/an</b> d'alpha annualisé. {bear_line}</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── CLEAN COMPACT SUMMARY TABLE (COLLAPSED BY DEFAULT) ──
    with st.expander("Tableau comparatif détaillé (métriques essentielles formatées)", expanded=False):
        clean_rows = []
        for lbl, r in hm_rows:
            up_c = r.get("up_cap_pct", np.nan)
            dn_c = r.get("down_cap_pct", np.nan)
            cap_str = f"{up_c:.0f}% / {dn_c:.0f}%" if (pd.notna(up_c) and pd.notna(dn_c)) else "-"
            ex1_v = r.get("ex_top1_return_pct", np.nan)
            clean_rows.append({
                "Configuration": lbl,
                "Rendement": f"{r['total_return_pct']:+.1f}%" if pd.notna(r.get("total_return_pct")) else "-",
                "Sharpe": f"{r['sharpe']:.2f}" if pd.notna(r.get("sharpe")) else "-",
                "Calmar": f"{r['calmar']:.2f}" if pd.notna(r.get("calmar")) else "-",
                "Max DD": f"-{r['max_dd_pct']:.1f}%" if pd.notna(r.get("max_dd_pct")) else "-",
                "Hors Top-1": f"{ex1_v:+.1f}%" if pd.notna(ex1_v) else "-",
                "Alpha / an": f"{r['alpha_ann_pct']:+.1f}%" if pd.notna(r.get("alpha_ann_pct")) else "-",
                "Bêta BTC": f"{r['beta_btc']:.2f}" if pd.notna(r.get("beta_btc")) else "-",
                "Capture +/-": cap_str,
            })
        if clean_rows:
            st.dataframe(pd.DataFrame(clean_rows), use_container_width=True, hide_index=True)


def render():
    st.title("Crypto Momentum Trading")
    st.markdown(
        "**Stratégie de portefeuille Trend-Following visant à capter la tendance de l'environnement crypto "
        "à travers les mouvements du Bitcoin.**"
    )
    st.markdown("---")

    st.markdown(
        """
        <style>
        div[data-baseweb="popover"] ul { background-color: #0a0e27 !important; }
        div[data-baseweb="popover"] ul li { color: white !important; }
        div[data-baseweb="select"] > div { background-color: #0a0e27 !important; color: white !important; }
        span[data-baseweb="tag"] { color: white !important; }
        div[data-testid="stExpander"] details {
            background-color: #1a1d35 !important;
            border: 1px solid #3d4263 !important;
            border-radius: 8px !important;
        }
        div[data-testid="stExpander"] summary {
            background-color: #1e2139 !important;
            color: #00d4ff !important;
            padding: 13px !important;
            font-size: 15px !important;
            font-weight: 700 !important;
        }
        div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
            background-color: #0a0e27 !important;
            padding: 16px !important;
            border-top: 1px solid #3d4263 !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0px !important;
            border-bottom: 2px solid #3d4263 !important;
            width: 100% !important;
        }
        .stTabs [data-baseweb="tab"] {
            flex: 1 !important;
            justify-content: center !important;
            font-size: 16px !important;
            font-weight: 700 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.4px !important;
            padding: 13px 20px !important;
            color: #8890b5 !important;
            border-right: 1px solid #3d4263 !important;
        }
        .stTabs [data-baseweb="tab"]:last-child { border-right: none !important; }
        .stTabs [data-baseweb="tab"][aria-selected="true"] {
            color: #00d4ff !important;
            background: rgba(0, 212, 255, 0.08) !important;
            border-bottom: 3px solid #00d4ff !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    crypto_data_dir = os.path.join(PROJECT_ROOT, "data", "crypto")
    alt_usdt_dir = os.path.join(crypto_data_dir, "ALT_USDT")
    backtest_out_dir = os.path.join(crypto_data_dir, "backtest_results")

    tab_strat, tab_live, tab_research = st.tabs([
        "STRATÉGIE & PIPELINE",
        "LIVE PIPELINE MONITORING",
        "RECHERCHE & ÉTUDES",
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1: STRATÉGIE & PIPELINE (EXPLICATION COMPLÈTE DE A À Z)
    # ══════════════════════════════════════════════════════════════════════════
    with tab_strat:
        st.markdown("### 1. Philosophie & Intuition Économique (Le Pourquoi du Comment)")
        st.markdown(
            """
            Le marché crypto obéit à **deux forces structurelles complémentaires** :
            1. **Un régime macro dicté par Bitcoin (`BTCUSDT`)** : lorsque BTC est en tendance haussière confirmée, la liquidité afflue et crée des vagues de surperformance sur quelques altcoins leaders (*effet de mode* durant plusieurs semaines). Lorsque BTC passe en tendance baissière, la liquidité se retire et les altcoins faibles chutent beaucoup plus vite que BTC.
            2. **Une asymétrie structurelle sur les altcoins (`ALT/BTC`)** :
               - **À la hausse (BULL)**, les altcoins ont un profil de *ticket de loterie* (forte volatilité, pics rapides puis essoufflement). Une poche 100 % altcoins souffre lors des années de dominance BTC pure (comme 2024), tandis qu'une poche 100 % BTC rate les rotations altcoins. La réponse retenue est donc **Hybride 50 % Core Spot BTC + 50 % Satellite Top-3 Alts Leaders**, en entrant **tôt** dans la vague (*breakout frais ≤ 15j*) et en coupant **vite** dès que la mode retombe (*sortie rapide `SMA / 2`*).
               - **À la baisse (BEAR)**, les altcoins subissent une dilution continue (unlocks VC/équipe, émissions) et des taux de funding Perp structurellement positifs. Vendre à découvert (Short Perp) un panier diversifié de **6 altcoins structurellement faibles** capte à la fois la dérive baissière et un **carry de funding positif**.
            """
        )

        st.markdown("---")
        st.markdown("### 2. Pourquoi 3 Poches Indépendantes (`1/3 SMA 40` · `1/3 SMA 50` · `1/3 SMA 60`) ?")
        st.markdown(
            """
            Plutôt que de tout miser sur une seule moyenne mobile (risque de timing et de sur-ajustement), le capital est divisé en **3 poches autonomes à poids égal** :
            - **Poche 1 (`33.3 %`)** : horizon court-moyen **`SMA 40`** (sortie rapide Long Alts sur **`SMA 20`**).
            - **Poche 2 (`33.3 %`)** : horizon central **`SMA 50`** (sortie rapide Long Alts sur **`SMA 25`**).
            - **Poche 3 (`33.3 %`)** : horizon moyen-long **`SMA 60`** (sortie rapide Long Alts sur **`SMA 30`**).

            Cette construction couvre tout le **plateau de stabilité validé sur 697 paires Binance Vision (zéro biais du survivant)**, lisse les transitions entre régimes (par ex. 1/3 du capital peut sortir en Cash pendant que les 2/3 restent investis), et élimine le besoin de ré-optimisation dynamique.
            """
        )

        st.markdown("---")
        st.markdown("### 3. Les 3 Régimes de Marché & Règles Exactes par Poche")
        st.caption(
            "Chaque poche évalue quotidiennement à 00h05 UTC (strictement sur bougies 1D clôturées J-1, zéro lookahead) "
            "son propre régime BTC avec SMA_fast = SMA / 3 :"
        )

        c_bull, c_bear, c_neut = st.columns(3)
        with c_bull:
            st.markdown("#### Régime BULL (Hybride 50/50 Spot)")
            st.markdown(
                """
                **Condition d'entrée (obligatoire)** :
                `BTC > SMA` **et** `SMA_fast > SMA` pendant **2 jours consécutifs**.

                - **50 % Core — Long Spot `BTCUSDT`**
                  - Exécution Spot (**0 % de funding**).
                  - Assure la capture de la tendance crypto même en forte dominance BTC.
                - **50 % Satellite — Top-3 Alts Leaders (Spot, 0 % funding)**
                  - Univers : Top-20 volume USDT du jour (point-in-time).
                  - Force relative : **`ALT/BTC > SMA`** depuis 2 jours.
                  - **Filtre Fraîcheur (`≤ 15 jours`)** : l'alt doit être au-dessus de `ALT/BTC SMA` depuis **au plus 15 jours** (capte le début de la tendance, évite les fins de cycle déjà essoufflées).
                  - Classement : **Momentum 30j ajusté du risque (`ret_30j / vol_30j`)** décroissant.
                  - **Sortie rapide demi-fenêtre (`SMA / 2`)** : clôture dès que `ALT/BTC < SMA(20 / 25 / 30)` pendant 2j.
                """
            )
        with c_bear:
            st.markdown("#### Régime BEAR (Short Perp Top-6)")
            st.markdown(
                """
                **Condition d'entrée** :
                `BTC < SMA` **et** `SMA_fast < SMA` pendant **2 jours consécutifs**.

                - **100 % de la poche — Short Perp sur les 6 Alts les plus faibles**
                  - Univers : Top-20 volume USDT du jour (hors stablecoins).
                  - Faiblesse relative : **`ALT/BTC < SMA`** depuis 2 jours consécutifs.
                  - Classement : **Momentum 30j ajusté du risque (`ret_30j / vol_30j`)** croissant (les plus faibles et les plus réguliers à la baisse).
                  - **Filtre anti-squeeze funding** : exclut tout alt dont le funding annualisé 3j est `< -20 %` (évite les shorts surpeuplés).
                  - **Sortie structurelle** : si le régime BTC s'inverse ou si `ALT/BTC > SMA` pendant 2 jours.
                """
            )
        with c_neut:
            st.markdown("#### Régime NEUTRAL (Range / Chop)")
            st.markdown(
                """
                **Condition** :
                Désaccord entre le prix BTC et sa `SMA_fast` (ni BULL ni BEAR confirmé).

                - **100 % Cash**
                  - Aucune position directionnelle ni spread en range.
                  - Protège le capital contre les faux signaux et le *whipsaw* des marchés sans direction.
                """
            )

        st.markdown("---")
        st.markdown("### 4. Processus Opérationnel Pas-à-Pas & Gestion du Risque")
        process_df = pd.DataFrame([
            {
                "Étape": "1. Collecte 1D (00h05 UTC)",
                "Fréquence": "Quotidienne (dag_crypto_momentum)",
                "Rôle Exact": "Télécharge strictement les bougies 1D clôturées (J-1) avec relecture 3j, déduplication et préservation des paires délistées.",
                "Garantie": "Zéro lookahead / zéro bougie partielle",
            },
            {
                "Étape": "2. Univers Point-in-Time",
                "Fréquence": "Quotidienne (00h05 UTC)",
                "Rôle Exact": "Archive le Top-20 volume USDT réel du jour dans daily_universe.json (hors stablecoins/leveraged tokens).",
                "Garantie": "Zéro biais du survivant",
            },
            {
                "Étape": "3. Sorties Structurelles",
                "Fréquence": "Quotidienne (00h05 UTC)",
                "Rôle Exact": "Clôture si le régime BTC se rompt (2j), si ALT/BTC < SMA/2 (Long Alts), si ALT/BTC > SMA (Shorts), ou si une paire est délistée.",
                "Garantie": "Coupe vite les faux départs sans être chassé par le bruit 1H",
            },
            {
                "Étape": "4. Entrées & Vol Targeting",
                "Fréquence": "Quotidienne (00h05 UTC)",
                "Rôle Exact": "Dimensionne chaque slot à 50 % de volatilité annualisée cible : poids = min(1.0, 50% / vol_20j). Aucun levier (> 1x interdit), aucun Kelly.",
                "Garantie": "Même budget de risque sur BTC (~50% vol) et Alts (~110% vol)",
            },
            {
                "Étape": "5. Collecte 1H & Futures",
                "Fréquence": "Horaire (XXh05 UTC · dag_crypto_momentum_1h)",
                "Rôle Exact": "Télécharge chaque heure les bougies 1H clôturées (Parquet, overlap 6h) et archive Funding 8H, Open Interest et ratios Whales/Retails.",
                "Garantie": "Données horaires fraîches et sans trou pour le live monitoring",
            },
            {
                "Étape": "6. Filet Catastrophe 1H",
                "Fréquence": "Horaire (XXh05 UTC)",
                "Rôle Exact": "Rejoue chaque heure les bougies 1H clôturées (gaps inclus) : coupe toute position qui touche 4.0 x ATR(14) depuis son pic/creux.",
                "Garantie": "Protection contre les short-squeezes / krachs soudains",
            },
            {
                "Étape": "7. Live Monitoring MtM & Journal",
                "Fréquence": "Horaire (XXh05 UTC)",
                "Rôle Exact": "Valorise state.json aux derniers prix 1H, ajoute un snapshot horaire de NAV (nav_history_intraday.csv) pour Streamlit et fusionne les ordres sans écrasement.",
                "Garantie": "Live monitoring à jour heure par heure & traçabilité 100 % cohérente",
            },
        ])
        st.dataframe(process_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        with st.expander("5. Preuves Empiriques : Ce que la Recherche a Validé vs Éliminé (697 paires Vision)", expanded=False):
            st.markdown(
                """
                Toutes les décisions ci-dessous ont été arbitrées sur **697 paires Binance Vision sans biais du survivant**, avec **vrais stops horaires 1H** et **vrai funding 8H Binance Futures** :

                **Ce qui a été VALIDÉ (et intégré en production) :**
                - **Poche Long Hybride `50 % Spot BTC + 50 % Top-3 Fresh Alts (≤ 15j) + Sortie Rapide SMA/2`** : sur la grille de stabilité 4x4 (`Fresh 10..25j` x `Exit SMA 15..30j`), **16/16 configs (100 %)** battent `100 % Spot BTC` sur le rendement hors meilleur trade (`Ex-Top1`) aussi bien sur **2021–2026** (`+138.8 %` vs `+65.1 %`, Sharpe `0.76` vs `0.65`) que sur **2023–2026** (`+116.0 %` vs `+76.8 %`, Sharpe `0.92` vs `0.88`, Max DD `-41.6 %` vs `-42.8 %`).
                - **Ensemble statique 3 poches (`SMA 40/50/60`)** : bat systématiquement la ré-optimisation Walk-Forward dynamique tous les 90j (`+145.2 %` statique vs `+30.0 %` dynamique sur 2022–2026 OOS aveugle).
                - **Exécution Spot sur les Longs (0 % funding) + Perp sur les Shorts (carry positif)** + Vol Target 50 % + Stop catastrophe 1H `4.0 x ATR`.

                **Ce qui a été TESTÉ puis ÉLIMINÉ (faute d'avantage statistique) :**
                - **Poche Long `100 % Alts` sans socle BTC (`LS1`)** : trop fragile en dominance BTC pure (`2023–2026` : seulement 6.2 % du plateau bat `Spot BTC` en Sharpe).
                - **Filtres Long additionnels (`No-FOMO ≤ 20 %`, `KER ≥ 0.25`, `Breadth ≤ 75 %`)** : `No-FOMO` coupe les meilleurs breakouts (`+106.6 % -> +48.0 %` sur 2021–2026) ; `KER` et `Breadth` n'apportent aucun gain significatif isolés.
                - **Impulsion BTC -> Altcoin (`std`) & décalage 1H (SVAR)** : 94.5 % à 99.1 % de la réaction a lieu dans la même heure (`h=0`).
                - **Skewness BTC, Cointégration ECM/VECM, Donchian Breakdown (`-62 %`), Stop serré `2.0 x ATR` 1H** (coupe 81 % des trades sur mèches intraday).
                - **Filtres dérivés Futures (Whales, Retails, OI, Spread neutre en Range)** : détruisent tous la performance hors-échantillon (`-19 %` à `-75 %`).
                """
            )

        with st.expander("6. Architecture Technique (Apache Airflow - Quotidien 00h05 UTC + Horaire XXh05 UTC)", expanded=False):
            st.markdown(
                """
                Deux DAGs Airflow orchestrent la production :
                1. **`dag_crypto_momentum` (00h05 UTC)** : collecte strictement sur bougies 1D clôturées, archivage `daily_universe.json`, génération des signaux **Hybride 3 Poches (`SMA 40/50/60`, Long 50 % BTC + 50 % Top-3 Fresh Alts / Short Top-6)**, exécution paper trading (`DRY_RUN`) avec fusion non-destructive des logs, mise à jour NAV, et recalcul offline des artefacts de recherche.
                2. **`dag_crypto_momentum_1h` (XXh05 UTC, chaque heure)** : collecte des bougies 1H clôturées (Parquet), surveillance horaire des **stops catastrophe 1H (`4.0 x ATR`)**, mise à jour **Mark-to-Market horaire de la NAV (`nav_history_intraday.csv`)**, et archivage horaire Binance Futures (Funding 8H, OI, ratios Whales/Retails).
                """
            )
            image_path = os.path.join(PROJECT_ROOT, "streamlit_app", "images", "momentum_workflow.png")
            if os.path.exists(image_path):
                from PIL import Image
                st.image(Image.open(image_path), caption="Architecture Data Engineering & Pipeline Crypto Momentum", use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2: LIVE PIPELINE MONITORING
    # ══════════════════════════════════════════════════════════════════════════
    with tab_live:
        st.markdown("### Live Pipeline Monitoring - 3 Poches Multi-SMA")

        state_path = os.path.join(crypto_data_dir, "state.json")
        nav_path = os.path.join(crypto_data_dir, "nav_history.csv")

        if not os.path.exists(alt_usdt_dir) or not os.listdir(alt_usdt_dir):
            st.warning("Aucune donnée crypto disponible localement. Déclenchez le DAG Airflow pour initialiser la collecte.")
            st.code("airflow dags trigger dag_crypto_momentum", language="bash")
        else:
            try:
                dir_stamp = _get_dir_stamp(crypto_data_dir)
                panel = _cached_market_panel(crypto_data_dir, dir_stamp)
                sig_dt = panel.dates[-1]
                today_str = sig_dt.strftime("%Y-%m-%d")
                btc_close = float(panel.usdt_close.at[sig_dt, "BTCUSDT"])

                univ_map, _ = build_point_in_time_universes(
                    panel, signal_dates=pd.DatetimeIndex([sig_dt]), top_n=20, require_btc_pair=True
                )
                active_univ, univ_src = univ_map.get(sig_dt, ([], "missing"))

                st.caption(
                    f"Dernière bougie 1D clôturée : {today_str} | Univers actif : {len(active_univ)} alts ({univ_src}) | "
                    f"Poches : SMA 40 / 50 / 60 | Vol Target : 50 % | Stop 1H Catastrophe : 4.0 x ATR"
                )
                st.markdown("---")

                # Compute exact 3-State regime per SMA pocket
                pocket_info = {}
                ind_ref50 = None
                for sma_p in SMA_POCKETS:
                    cfg_p = StrategyConfig(
                        start_date=today_str,
                        sma_period=sma_p,
                        long_basket_size=3,
                        long_btc_core_weight=0.50,
                        long_max_breakout_age=15,
                        long_fast_exit_half_sma=True,
                        alt_rank_window=30,
                        alt_rank_mode="risk_adj",
                        entry_mode="regime_3state",
                        exit_mode="catastrophe_plus_regime",
                        use_vol_targeting=True,
                        target_ann_vol=0.50,
                        use_funding_filter=True,
                        min_short_funding_3d_ann=-0.20,
                    )
                    ind_p = _precompute_indicators_for_config(panel, cfg_p)
                    if sma_p == 50:
                        ind_ref50 = ind_p
                    is_bull = bool(ind_p["btc_regime_bull"].at[sig_dt])
                    is_bear = bool(ind_p["btc_regime_bear"].at[sig_dt])
                    reg_lbl = "BULL" if is_bull else ("BEAR" if is_bear else "NEUTRAL")
                    fast_ex = max(5, sma_p // 2)
                    action_lbl = (
                        f"50 % Long Spot BTC + 50 % Top-3 Fresh Alts (<=15j, Exit SMA{fast_ex})"
                        if is_bull
                        else ("Short Perp Top-6 Alts (Risk-Adj 30j)" if is_bear else "100 % Cash (Range)")
                    )
                    sma_val = float(ind_p["btc_sma"].at[sig_dt]) if pd.notna(ind_p["btc_sma"].at[sig_dt]) else np.nan
                    pocket_info[sma_p] = {
                        "regime": reg_lbl,
                        "action": action_lbl,
                        "sma_val": sma_val,
                        "ind": ind_p,
                    }

                st.markdown("#### État des 3 Poches Bitcoin (Bougie Clôturée)")
                c_btc, c_p40, c_p50, c_p60 = st.columns(4)
                btc_vol_20d = (
                    float(ind_ref50["alt_ann_vol"].at[sig_dt, "BTCUSDT"])
                    if (ind_ref50 is not None and "BTCUSDT" in ind_ref50["alt_ann_vol"].columns and pd.notna(ind_ref50["alt_ann_vol"].at[sig_dt, "BTCUSDT"]))
                    else np.nan
                )
                c_btc.metric(
                    "BTC Close",
                    f"${btc_close:,.0f}",
                    delta=f"Vol 20j : {btc_vol_20d * 100:.0f}% ann" if pd.notna(btc_vol_20d) else None,
                    delta_color="off",
                )
                for col_w, sma_p in [(c_p40, 40), (c_p50, 50), (c_p60, 60)]:
                    pi = pocket_info[sma_p]
                    sma_v = pi["sma_val"]
                    diff_pct = ((btc_close / sma_v) - 1.0) * 100.0 if (pd.notna(sma_v) and sma_v > 0) else 0.0
                    col_w.metric(
                        f"Poche SMA {sma_p} (33.3%)",
                        pi["regime"],
                        delta=f"SMA={sma_v:,.0f}$ ({diff_pct:+.1f}%)" if pd.notna(sma_v) else "N/A",
                        delta_color="normal" if pi["regime"] == "BULL" else ("inverse" if pi["regime"] == "BEAR" else "off"),
                    )

                # Compact regime action summary table
                reg_tbl = pd.DataFrame([
                    {
                        "Poche": f"SMA {sma_p}",
                        "Poids Capital": "33.3%",
                        "Régime BTC": pocket_info[sma_p]["regime"],
                        "Niveau SMA ($)": round(pocket_info[sma_p]["sma_val"], 2) if pd.notna(pocket_info[sma_p]["sma_val"]) else np.nan,
                        "Action Cible": pocket_info[sma_p]["action"],
                    }
                    for sma_p in SMA_POCKETS
                ])
                st.dataframe(reg_tbl, use_container_width=True, hide_index=True)

                st.markdown("---")
                col_long_p, col_short_p = st.columns(2)

                # Build Top-3 Fresh Long Alts candidates (BULL Satellite, Ref SMA 50)
                with col_long_p:
                    st.markdown("#### Top-3 Long Fresh Éligibles (Satellite BULL, Réf SMA 50)")
                    long_rows = []
                    if ind_ref50 is not None:
                        st_ab = ind_ref50.get("alt_btc_streak_above", pd.DataFrame())
                        for sym in active_univ:
                            if sym == "BTCUSDT" or not bool(panel.fresh_usdt.at[sig_dt, sym]):
                                continue
                            bsym = sym[:-4] + "BTC"
                            if bsym not in ind_ref50["alt_btc_above"].columns or not bool(ind_ref50["alt_btc_above"].at[sig_dt, bsym]):
                                continue
                            age_d = int(st_ab.at[sig_dt, bsym]) if (not st_ab.empty and bsym in st_ab.columns and pd.notna(st_ab.at[sig_dt, bsym])) else 0
                            if age_d > 15:
                                continue
                            rk = ind_ref50["alt_rank_ret"].at[sig_dt, sym] if sym in ind_ref50["alt_rank_ret"].columns else np.nan
                            if pd.isna(rk):
                                continue
                            raw30 = float(panel.usdt_close[sym].pct_change(30, fill_method=None).at[sig_dt]) if sym in panel.usdt_close.columns else np.nan
                            avol = float(ind_ref50["alt_ann_vol"].at[sig_dt, sym]) if sym in ind_ref50["alt_ann_vol"].columns else np.nan
                            vt_w = min(1.0, 0.50 / avol) * (50.0 / 3.0) if (pd.notna(avol) and avol > 0.05) else (50.0 / 3.0)
                            long_rows.append({
                                "Symbole": sym,
                                "Âge Breakout (j)": age_d,
                                "Score Risk-Adj 30j": round(float(rk), 2),
                                "Ret 30j (%)": round(raw30 * 100.0, 1) if pd.notna(raw30) else np.nan,
                                "Poids Slot (% poche)": round(vt_w, 1),
                            })
                    if long_rows:
                        l_df = pd.DataFrame(long_rows).sort_values("Score Risk-Adj 30j", ascending=False).head(3).reset_index(drop=True)
                        l_df.insert(0, "Rang", range(1, len(l_df) + 1))
                        st.dataframe(
                            _style_map(l_df.style, _color_signed_cell, ["Score Risk-Adj 30j", "Ret 30j (%)"]),
                            use_container_width=True,
                            hide_index=True,
                        )
                        st.caption(f"{len(long_rows)} altcoins du Top-20 passent ALT/BTC > SMA(50) (2j) avec Âge ≤ 15j (Exit rapide SMA 25).")
                    else:
                        st.info("Aucun altcoin en breakout frais (≤ 15j) sur la dernière clôture.")

                # Build Top-6 Risk-Adj 30d Short candidates (BEAR, Ref SMA 50)
                with col_short_p:
                    st.markdown("#### Top-6 Short Éligibles (BEAR, Réf SMA 50)")
                    short_rows = []
                    if ind_ref50 is not None:
                        f3_df = ind_ref50.get("funding_3d_ann", pd.DataFrame())
                        for sym in active_univ:
                            if not bool(panel.fresh_usdt.at[sig_dt, sym]):
                                continue
                            bsym = sym[:-4] + "BTC"
                            if bsym not in ind_ref50["alt_btc_below"].columns or not bool(ind_ref50["alt_btc_below"].at[sig_dt, bsym]):
                                continue
                            f3 = float(f3_df.at[sig_dt, sym]) if (not f3_df.empty and sym in f3_df.columns and pd.notna(f3_df.at[sig_dt, sym])) else np.nan
                            if pd.notna(f3) and f3 < -0.20:
                                continue
                            rk = ind_ref50["alt_rank_ret"].at[sig_dt, sym] if sym in ind_ref50["alt_rank_ret"].columns else np.nan
                            if pd.isna(rk):
                                continue
                            raw30 = float(panel.usdt_close[sym].pct_change(30, fill_method=None).at[sig_dt]) if sym in panel.usdt_close.columns else np.nan
                            avol = float(ind_ref50["alt_ann_vol"].at[sig_dt, sym]) if sym in ind_ref50["alt_ann_vol"].columns else np.nan
                            vt_w = min(1.0, 0.50 / avol) * (100.0 / 6.0) if (pd.notna(avol) and avol > 0.05) else (100.0 / 6.0)
                            short_rows.append({
                                "Symbole": sym,
                                "Score Risk-Adj 30j": round(float(rk), 2),
                                "Ret 30j (%)": round(raw30 * 100.0, 1) if pd.notna(raw30) else np.nan,
                                "Funding 3j (% ann)": round(f3 * 100.0, 1) if pd.notna(f3) else np.nan,
                                "Poids Slot (% poche)": round(vt_w, 1),
                            })
                    if short_rows:
                        s_df = pd.DataFrame(short_rows).sort_values("Score Risk-Adj 30j", ascending=True).head(6).reset_index(drop=True)
                        s_df.insert(0, "Rang", range(1, len(s_df) + 1))
                        st.dataframe(
                            _style_map(s_df.style, _color_signed_cell, ["Score Risk-Adj 30j", "Ret 30j (%)", "Funding 3j (% ann)"]),
                            use_container_width=True,
                            hide_index=True,
                        )
                        st.caption(f"{len(short_rows)} altcoins du Top-20 passent ALT/BTC < SMA(50) (2j) et Funding ≥ -20 % ann.")
                    else:
                        st.info("Aucun altcoin actif ne remplit les conditions Short sur la dernière clôture.")

                # Altcoin Performance Bar Chart (strictly green/red/grey, NaNs excluded)
                st.markdown("#### Heatmap Performance Altcoins (3 jours, hors NaN)")
                try:
                    from indicators.calc_indicators import compute_all_indicators
                    legacy_ind = compute_all_indicators(sma_period=50, roll_lookback=120)
                    hm_df, bar_colors, _, _, n_missing = build_alt_performance_bar_data(
                        legacy_ind, today=legacy_ind["btc_close"].index[-1], max_per_side=8
                    )
                except Exception:
                    hm_df, bar_colors, n_missing = pd.DataFrame(), [], 0

                if not hm_df.empty:
                    fig_bar = go.Figure(data=[
                        go.Bar(
                            x=hm_df["Crypto"],
                            y=hm_df["3D Return (%)"],
                            marker_color=bar_colors,
                            text=[f"{v:+.1f}%" for v in hm_df["3D Return (%)"]],
                            textposition="outside",
                            textfont=dict(color="white", size=10),
                            customdata=hm_df["Statut Relatif"],
                            hovertemplate="<b>%{x}</b><br>Rendement 3j : %{y:+.2f}%<br>%{customdata}<extra></extra>",
                        )
                    ])
                    fig_bar.add_hline(y=0, line_dash="dash", line_color=COLOR_ZERO_GREY)
                    _dark_plotly_layout(fig_bar, height=300)
                    fig_bar.update_layout(yaxis_title="Rendement 3j (%)", xaxis_title="")
                    st.plotly_chart(fig_bar, use_container_width=True)
                    st.caption(f"Vert (> 0 %), Rouge (< 0 %), Gris (= 0 %). Valeurs manquantes exclues : {n_missing}.")
                else:
                    st.info("Aucun rendement 3j valide disponible.")

            except Exception as e:
                st.error(f"Erreur de chargement du monitoring live : {e}")

            # ── LIVE PAPER PORTFOLIO STATE (MARK-TO-MARKET + HOURLY CHECKS + RECONCILIATION) ──
            st.markdown("---")
            st.markdown("#### État du Portefeuille Live Paper (Mark-to-Market)")
            from monitoring.portfolio_tracker import (
                enrich_positions_mark_to_market,
                get_intraday_nav_history,
                get_unified_order_history,
            )

            if os.path.exists(state_path):
                with open(state_path, "r", encoding="utf-8") as f:
                    state = json.load(f)

                initial_cash = float(state.get("initial_cash", 10000.0))
                enriched_pos, mtm_sum = enrich_positions_mark_to_market(state, crypto_dir=crypto_data_dir)
                realized_pnl = float(mtm_sum["realized_pnl"])
                unrealized_pnl = float(mtm_sum["unrealized_pnl"])
                current_cash = float(mtm_sum["cash"])
                positions_mtm = float(mtm_sum["positions_mtm"])
                invested_notional = float(mtm_sum["invested_notional"])
                nav_total = float(mtm_sum["nav"])
                n_pos = int(mtm_sum["n_positions"])
                pockets_state = state.get("pockets", {})

                last_chk = state.get("last_check_utc") or state.get("last_1h_check_utc") or mtm_sum.get("freshest_price_utc") or "N/A"
                last_src = state.get("last_check_source", "live_calc")
                freshest_px = mtm_sum.get("freshest_price_utc") or "N/A"
                st.caption(
                    f"Dernier check DAG : {last_chk} ({last_src}) | Dernière bougie de valorisation : {freshest_px} | "
                    f"Exposition brute : ${invested_notional:,.2f} ({(invested_notional / max(1.0, nav_total)) * 100:.1f}% NAV)"
                )

                col_a, col_b, col_c, col_d, col_e = st.columns(5)
                total_pct = ((nav_total - initial_cash) / initial_cash) if initial_cash > 0 else 0.0
                col_a.metric("NAV Totale (MtM)", f"${nav_total:,.2f}", delta=f"{total_pct:+.2%}")
                cash_pct = (current_cash / max(1.0, nav_total)) * 100.0
                col_b.metric("Cash Disponible", f"${current_cash:,.2f}", delta=f"{cash_pct:.1f}% NAV", delta_color="off")
                col_c.metric("Positions Ouvertes", f"{n_pos} / 18", delta=f"MtM ${positions_mtm:,.2f}", delta_color="off")
                upnl_pct = (unrealized_pnl / invested_notional) if invested_notional > 1e-9 else 0.0
                col_d.metric("P/L Latent (Ouvert)", f"${unrealized_pnl:+,.2f}", delta=f"{upnl_pct:+.2%} s/ notionnel")
                rpnl_pct = (realized_pnl / initial_cash) if initial_cash > 0 else 0.0
                col_e.metric("P/L Réalisé (Clos)", f"${realized_pnl:+,.2f}", delta=f"{rpnl_pct:+.2%}")

                # 1) Synthèse Mark-to-Market par Poche (SMA 40 / 50 / 60)
                if isinstance(pockets_state, dict) and pockets_state:
                    pk_rows = []
                    for pk_k in sorted(pockets_state.keys()):
                        pv = pockets_state[pk_k]
                        pk_enr = [p for p in enriched_pos if str(p.get("pocket_sma")) == str(pk_k)]
                        pk_cash = float(pv.get("cash", 0.0))
                        pk_notional = sum(p["notional"] for p in pk_enr)
                        pk_mtm = sum(p["mtm_value"] for p in pk_enr)
                        pk_upnl = sum(p["unrealized_pnl"] for p in pk_enr)
                        pk_upnl_pct = (pk_upnl / pk_notional) * 100.0 if pk_notional > 1e-9 else 0.0
                        pk_triggers = sorted({
                            str(p.get("entry_timestamp_utc") or p.get("entry_date") or "").strip()
                            for p in pk_enr
                            if str(p.get("entry_timestamp_utc") or p.get("entry_date") or "").strip() not in ("", "-")
                        })
                        pk_trigger_lbl = pk_triggers[-1] if pk_triggers else "-"
                        pk_rows.append({
                            "Poche": f"SMA {pk_k}",
                            "Régime": pv.get("regime", "NEUTRAL"),
                            "Déclenchement (UTC)": pk_trigger_lbl,
                            "Cash ($)": round(pk_cash, 2),
                            "Notionnel Entrée ($)": round(pk_notional, 2),
                            "Valeur MtM ($)": round(pk_mtm, 2),
                            "P/L Latent ($)": round(pk_upnl, 2),
                            "P/L Latent (%)": round(pk_upnl_pct, 2),
                            "Équité Poche ($)": round(pk_cash + pk_mtm, 2),
                            "Positions": f"{len(pk_enr)} / 6",
                        })
                    pk_df = pd.DataFrame(pk_rows)
                    st.markdown("##### Synthèse par Poche (SMA 40 / 50 / 60)")
                    st.dataframe(
                        _style_map(pk_df.style, _color_signed_cell, ["P/L Latent ($)", "P/L Latent (%)"]).format({
                            "Cash ($)": "${:,.2f}",
                            "Notionnel Entrée ($)": "${:,.2f}",
                            "Valeur MtM ($)": "${:,.2f}",
                            "P/L Latent ($)": "${:+,.2f}",
                            "P/L Latent (%)": "{:+.2f}%",
                            "Équité Poche ($)": "${:,.2f}",
                        }),
                        use_container_width=True,
                        hide_index=True,
                    )

                # 2) Suivi Détaillé des Positions Ouvertes + Vue Agrégée par Crypto
                if enriched_pos:
                    view_mode = st.radio(
                        "Vue des positions ouvertes",
                        options=[
                            f"Détail par Poche ({len(enriched_pos)} positions)",
                            "Agrégée par Crypto (exposition nette)",
                        ],
                        horizontal=True,
                        key="live_pos_view_mode",
                    )

                    if view_mode.startswith("Détail"):
                        pos_rows = []
                        for p in enriched_pos:
                            pos_rows.append({
                                "Poche": p["pocket_label"],
                                "Symbol": p["symbol"],
                                "Side": p["side"],
                                "Venue": p["venue"],
                                "Déclenchement (UTC)": p.get("entry_timestamp_utc") or p["entry_date"],
                                "Jours": int(p["age_days"]) if pd.notna(p["age_days"]) else None,
                                "Entry $": p["entry_price"],
                                "Prix Actuel $": p["mark_price"],
                                "P/L Latent ($)": round(p["unrealized_pnl"], 2),
                                "P/L Latent (%)": round(p["unrealized_pnl_pct"], 2),
                                "Notional $": round(p["notional"], 2),
                                "Extremum $": p["extremum"],
                                "Stop 1H ($)": p["stop_price"] if pd.notna(p["stop_price"]) else np.nan,
                                "Dist. Stop (%)": round(p["distance_to_stop_pct"], 2) if pd.notna(p["distance_to_stop_pct"]) else np.nan,
                                "Check 1H": p["last_1h_check_utc"],
                            })
                        pos_df = pd.DataFrame(pos_rows)
                        st.dataframe(
                            _style_map(pos_df.style, _color_signed_cell, ["P/L Latent ($)", "P/L Latent (%)"]).format({
                                "Entry $": "${:,.4f}",
                                "Prix Actuel $": "${:,.4f}",
                                "P/L Latent ($)": "${:+,.2f}",
                                "P/L Latent (%)": "{:+.2f}%",
                                "Notional $": "${:,.2f}",
                                "Extremum $": "${:,.4f}",
                                "Stop 1H ($)": "${:,.4f}",
                                "Dist. Stop (%)": "{:+.2f}%",
                            }, na_rep="-"),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        enr_df = pd.DataFrame(enriched_pos)
                        agg_rows = []
                        for (sym, side), grp in enr_df.groupby(["symbol", "side"], sort=True):
                            tot_qty = float(grp["qty"].sum())
                            tot_not = float(grp["notional"].sum())
                            w_entry = tot_not / tot_qty if tot_qty > 1e-12 else float(grp["entry_price"].iloc[0])
                            mark_px = float(grp["mark_price"].iloc[0])
                            tot_upnl = float(grp["unrealized_pnl"].sum())
                            upnl_pct = (tot_upnl / tot_not) * 100.0 if tot_not > 1e-9 else 0.0
                            stops_valid = grp["stop_price"].dropna()
                            stop_px = float(stops_valid.min()) if (not stops_valid.empty and side == "SHORT") else (float(stops_valid.max()) if not stops_valid.empty else np.nan)
                            dist_v = grp["distance_to_stop_pct"].dropna()
                            dist_min = float(dist_v.min()) if not dist_v.empty else np.nan
                            pockets_str = ", ".join(sorted(grp["pocket_label"].unique()))
                            ts_col = "entry_timestamp_utc" if "entry_timestamp_utc" in grp.columns else "entry_date"
                            trig_vals = sorted({
                                str(v).strip() for v in grp[ts_col].dropna().tolist()
                                if str(v).strip() not in ("", "-")
                            })
                            if not trig_vals:
                                trig_str = "-"
                            elif len(trig_vals) == 1:
                                trig_str = trig_vals[0]
                            else:
                                trig_str = f"{trig_vals[0]} → {trig_vals[-1]}"
                            agg_rows.append({
                                "Symbol": sym,
                                "Side": side,
                                "Poches Actives": pockets_str,
                                "Nb Poches": len(grp),
                                "Déclenchement (UTC)": trig_str,
                                "Qty Totale": tot_qty,
                                "Prix Moyen Entrée $": w_entry,
                                "Prix Actuel $": mark_px,
                                "Notionnel Total $": round(tot_not, 2),
                                "P/L Latent ($)": round(tot_upnl, 2),
                                "P/L Latent (%)": round(upnl_pct, 2),
                                "Stop 1H le + proche ($)": stop_px,
                                "Dist. Stop (%)": round(dist_min, 2) if pd.notna(dist_min) else np.nan,
                            })
                        agg_df = pd.DataFrame(agg_rows).sort_values("Notionnel Total $", ascending=False)
                        st.dataframe(
                            _style_map(agg_df.style, _color_signed_cell, ["P/L Latent ($)", "P/L Latent (%)"]).format({
                                "Qty Totale": "{:,.4f}",
                                "Prix Moyen Entrée $": "${:,.4f}",
                                "Prix Actuel $": "${:,.4f}",
                                "Notionnel Total $": "${:,.2f}",
                                "P/L Latent ($)": "${:+,.2f}",
                                "P/L Latent (%)": "{:+.2f}%",
                                "Stop 1H le + proche ($)": "${:,.4f}",
                                "Dist. Stop (%)": "{:+.2f}%",
                            }, na_rep="-"),
                            use_container_width=True,
                            hide_index=True,
                        )
                else:
                    st.info("Aucune position ouverte actuellement (100 % Cash).")
            else:
                state = {"positions": []}
                st.info("Portefeuille live paper non initialisé.")

            # ── NAV EVOLUTION (HOURLY PER-DAG CHECKS vs DAILY) ──
            intraday_nav_df = get_intraday_nav_history(crypto_dir=crypto_data_dir)
            daily_nav_df = pd.read_csv(nav_path, parse_dates=["date"]) if os.path.exists(nav_path) else pd.DataFrame()

            if not intraday_nav_df.empty or not daily_nav_df.empty:
                st.markdown("#### Évolution de la NAV Live Paper")
                gran_opts = []
                if not intraday_nav_df.empty:
                    gran_opts.append("Horaire (chaque exécution DAG)")
                if not daily_nav_df.empty:
                    gran_opts.append("Journalier (clôture 1D)")

                gran = st.radio("Granularité NAV", options=gran_opts, horizontal=True, key="live_nav_gran") if len(gran_opts) > 1 else gran_opts[0]

                fig_nav = go.Figure()
                if gran.startswith("Horaire") and not intraday_nav_df.empty:
                    custom_d = intraday_nav_df[["cash", "unrealized_pnl", "n_positions", "source"]].fillna(0).values
                    fig_nav.add_trace(go.Scatter(
                        x=intraday_nav_df["timestamp_utc"],
                        y=intraday_nav_df["nav"],
                        mode="lines+markers",
                        name="NAV Live ($)",
                        line=dict(color=COLOR_ACCENT, width=2),
                        marker=dict(size=5),
                        customdata=custom_d,
                        hovertemplate=(
                            "<b>%{x|%Y-%m-%d %H:%M UTC}</b><br>"
                            "NAV : <b>$%{y:,.2f}</b><br>"
                            "Cash : $%{customdata[0]:,.2f}<br>"
                            "P/L Latent : $%{customdata[1]:+,.2f}<br>"
                            "Positions : %{customdata[2]}<br>"
                            "Source : %{customdata[3]}<extra></extra>"
                        ),
                    ))
                    chart_title = f"NAV Live Paper - Suivi par Exécution DAG ({len(intraday_nav_df)} checks)"
                else:
                    fig_nav.add_trace(go.Scatter(
                        x=daily_nav_df["date"],
                        y=daily_nav_df["nav"],
                        mode="lines+markers",
                        name="NAV 1D ($)",
                        line=dict(color=COLOR_ACCENT, width=2),
                        marker=dict(size=5),
                        hovertemplate="<b>%{x|%Y-%m-%d}</b><br>NAV : <b>$%{y:,.2f}</b><extra></extra>",
                    ))
                    chart_title = f"NAV Live Paper - Historique Journalier ({len(daily_nav_df)} jours)"
                _dark_plotly_layout(fig_nav, title=chart_title, height=310)
                st.plotly_chart(fig_nav, use_container_width=True)

            # ── UNIFIED ORDER HISTORY & RECONCILIATION ──
            orders_df, recon = get_unified_order_history(crypto_dir=crypto_data_dir, state=state)
            session_start = None
            if not daily_nav_df.empty and "date" in daily_nav_df.columns:
                try:
                    session_start = pd.to_datetime(daily_nav_df["date"]).min().strftime("%Y-%m-%d")
                except Exception:
                    session_start = None

            unlogged = recon.get("unlogged_open_positions", [])
            has_legacy_orders = bool(session_start and not orders_df.empty and (orders_df["date"] < session_start).any())
            active_orders_df = orders_df[orders_df["date"] >= session_start] if (session_start and not orders_df.empty) else orders_df

            n_orders = len(active_orders_df)
            n_entries_log = int((active_orders_df["type"] == "entry").sum()) if not active_orders_df.empty else 0
            n_exits_log = int(active_orders_df["type"].isin(["exit", "stop_1h"]).sum()) if not active_orders_df.empty else 0
            since_lbl = f" depuis {session_start}" if session_start else ""
            exp_label = (
                f"Journal unifié des ordres{since_lbl} ({n_orders} ordres : {n_entries_log} entrées, {n_exits_log} sorties/stops | "
                f"{recon.get('n_open_positions', 0)} positions ouvertes)"
            )
            with st.expander(exp_label, expanded=bool(unlogged)):
                if unlogged:
                    st.warning(
                        f"Réconciliation : {len(unlogged)} position(s) ouverte(s) dans `state.json` n'ont pas "
                        "d'entrée correspondante dans `execution_logs/` (typiquement à cause d'une ré-exécution du DAG "
                        "le même jour avant le correctif de fusion des logs). Elles sont listées ci-dessous :"
                    )
                    st.dataframe(pd.DataFrame(unlogged), use_container_width=True, hide_index=True)

                show_legacy = False
                if has_legacy_orders:
                    show_legacy = st.checkbox(
                        f"Afficher aussi les ordres legacy antérieurs au reset ({session_start})",
                        value=False,
                        key="live_show_legacy_orders",
                    )
                table_orders_df = orders_df if show_legacy else active_orders_df

                if not table_orders_df.empty:
                    disp_df = table_orders_df.copy()
                    if "timestamp_utc" not in disp_df.columns:
                        disp_df["timestamp_utc"] = disp_df["timestamp"].fillna(disp_df["date"])
                    disp_df["Qty"] = disp_df["qty"].apply(
                        lambda q: f"{q:,.4f}" if q and q < 1000 else (f"{q:,.2f}" if q else "-")
                    )
                    disp_df["Entry $"] = disp_df["entry_price"].apply(
                        lambda x: f"${float(x):,.4f}" if pd.notna(x) and float(x) > 0 else "-"
                    )
                    disp_df["Exit $"] = disp_df["exit_price"].apply(
                        lambda x: f"${float(x):,.4f}" if pd.notna(x) and float(x) > 0 else "-"
                    )
                    disp_df["PnL $"] = disp_df["trade_pnl"].apply(
                        lambda x: f"${float(x):+,.2f}" if pd.notna(x) else "-"
                    )
                    view_cols = [
                        "timestamp_utc", "pocket", "venue", "symbol", "side", "type",
                        "Qty", "Entry $", "Exit $", "PnL $", "reason", "status",
                    ]
                    rename_map = {
                        "timestamp_utc": "Date / Heure (UTC)",
                        "pocket": "Poche",
                        "venue": "Venue",
                        "symbol": "Symbol",
                        "side": "Side",
                        "type": "Type",
                        "reason": "Reason",
                        "status": "Status",
                    }
                    st.dataframe(
                        disp_df[view_cols].rename(columns=rename_map),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("Aucun ordre enregistré dans `execution_logs/`.")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3: RECHERCHE & ÉTUDES (MULTI-SMA ENSEMBLE, PLATEAU HEATMAP, ALPHA/BETA, SVAR 1H)
    # ══════════════════════════════════════════════════════════════════════════
    with tab_research:
        st.markdown("### Recherche Quantitative - Ensemble Hybride CTA 3 Poches & Plateau de Stabilité")

        grid_path = os.path.join(backtest_out_dir, "grid_search_results.csv")
        equity_path = os.path.join(backtest_out_dir, "equity_curves.csv")
        summary_path = os.path.join(backtest_out_dir, "backtest_summary.json")
        trades_path = os.path.join(backtest_out_dir, "trades_log.csv")
        plateau_path = os.path.join(backtest_out_dir, "sma_plateau_btc_attribution.csv")
        if not os.path.exists(plateau_path):
            alt_plat = os.path.join(backtest_out_dir, "walkforward_from_2023-01-01", "sma_plateau_btc_attribution.csv")
            if os.path.exists(alt_plat):
                plateau_path = alt_plat

        # ── 1. PERFORMANCE DE L'ENSEMBLE 3 POCHES VS BTC BUY & HOLD ──
        st.markdown("#### 1. Performance de l'Ensemble 3 Poches (SMA 40 / 50 / 60) vs BTC Buy & Hold")
        if not os.path.exists(summary_path):
            st.warning("Les résultats offline ne sont pas encore générés (`run_backtest.py --offline --start-date 2023-01-01`).")
        else:
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)

            btc_attr = summary.get("btc_attribution", {}) or {}
            yr_rets = summary.get("yearly_returns", {}) or {}

            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric(
                "Rendement Total",
                f"{summary.get('tot_ret_pct', 0.0):+.1f}%",
                f"Ex-Top1 : {summary.get('ex_top1_tot_ret_pct', 0.0):+.1f}%",
            )
            k2.metric(
                "Sharpe / Calmar",
                f"{summary.get('sharpe', 0.0):.2f}",
                f"Calmar : {summary.get('calmar', 0.0):.2f}",
            )
            k3.metric(
                "Max Drawdown",
                f"-{summary.get('max_dd_pct', 0.0):.1f}%",
                f"{int(summary.get('n_trades', 0))} trades ({summary.get('win_rate_pct', 0.0):.1f}% WR)",
            )
            k4.metric(
                "Alpha Ann. vs BTC",
                f"{btc_attr.get('alpha_ann_pct', 0.0):+.1f}%/an" if pd.notna(btc_attr.get("alpha_ann_pct")) else "N/A",
                f"Bêta : {btc_attr.get('beta_btc', 0.0):.2f} | Corr : {btc_attr.get('corr_btc', 0.0):.2f}",
            )
            k5.metric(
                "Up / Down Capture",
                f"{btc_attr.get('up_cap_pct', 0.0):.0f}% / {btc_attr.get('down_cap_pct', 0.0):.0f}%",
                "vs jours BTC +/-",
            )
            k6.metric(
                "Funding Net Perp",
                f"${summary.get('funding_pnl_usd', 0.0):+,.0f}",
                "Longs Spot = 0% funding",
            )

            # Equity Curve (Ensemble + 3 individual pockets + BTC Buy & Hold)
            if os.path.exists(equity_path):
                eq_df = pd.read_csv(equity_path, index_col=0)
                try:
                    eq_df.index = pd.to_datetime(eq_df.index)
                except Exception:
                    pass

                fig_eq = go.Figure()
                if "Momentum_Equity" in eq_df.columns:
                    fig_eq.add_trace(go.Scatter(
                        x=eq_df.index, y=eq_df["Momentum_Equity"],
                        mode="lines", name="Ensemble 3 Poches (SMA 40/50/60)",
                        line=dict(color=COLOR_POS_GREEN, width=2.6),
                    ))
                for sma_k, col_k in [(40, "#4ecdc4"), (50, "#00d4ff"), (60, "#a29bfe")]:
                    col_name = f"Equity_SMA{sma_k}"
                    if col_name in eq_df.columns:
                        # Rebase individual pocket (1/3 scale) to 10,000 for visual comparison
                        s_pk = eq_df[col_name].astype(float)
                        if pd.notna(s_pk.iloc[0]) and s_pk.iloc[0] > 0:
                            fig_eq.add_trace(go.Scatter(
                                x=eq_df.index, y=10000.0 * (s_pk / s_pk.iloc[0]),
                                mode="lines", name=f"Poche SMA {sma_k} (base 10k)",
                                line=dict(color=col_k, width=1.1, dash="dot"),
                                opacity=0.65,
                            ))
                if "Buy_and_Hold_BTC" in eq_df.columns:
                    fig_eq.add_trace(go.Scatter(
                        x=eq_df.index, y=eq_df["Buy_and_Hold_BTC"],
                        mode="lines", name="Buy & Hold BTC",
                        line=dict(color=COLOR_BTC_ORANGE, width=1.8, dash="dash"),
                    ))
                _dark_plotly_layout(fig_eq, "Courbe d'équité : Ensemble 3 Poches (SMA 40/50/60) vs Buy & Hold BTC", height=370)
                st.plotly_chart(fig_eq, use_container_width=True)

                # Yearly calendar returns bar chart (Ensemble vs BTC Buy & Hold)
                if yr_rets:
                    yrs = sorted(yr_rets.keys())
                    ens_y = [yr_rets[y] for y in yrs]
                    btc_y = []
                    if "Buy_and_Hold_BTC" in eq_df.columns:
                        s_btc = eq_df["Buy_and_Hold_BTC"].astype(float).dropna()
                        prev_b = 10000.0
                        btc_yr_map = {}
                        for yr_i, grp in s_btc.groupby(s_btc.index.year):
                            end_b = float(grp.iloc[-1])
                            btc_yr_map[f"ret_{int(yr_i)}"] = round(((end_b / prev_b) - 1.0) * 100.0, 1)
                            prev_b = end_b
                        btc_y = [btc_yr_map.get(y, 0.0) for y in yrs]

                    fig_yr = go.Figure()
                    x_y = [y.replace("ret_", "") for y in yrs]
                    fig_yr.add_trace(go.Bar(
                        name="Ensemble 3 Poches (40/50/60)", x=x_y, y=ens_y,
                        marker_color=COLOR_POS_GREEN,
                        text=[f"{v:+.1f}%" for v in ens_y], textposition="outside",
                    ))
                    if btc_y:
                        fig_yr.add_trace(go.Bar(
                            name="BTC Buy & Hold", x=x_y, y=btc_y,
                            marker_color=COLOR_BTC_ORANGE,
                            text=[f"{v:+.1f}%" for v in btc_y], textposition="outside",
                        ))
                    fig_yr.update_layout(barmode="group")
                    fig_yr.add_hline(y=0, line_dash="dash", line_color=COLOR_ZERO_GREY)
                    _dark_plotly_layout(fig_yr, "Rendements par année calendaire : Ensemble 3 Poches vs BTC Buy & Hold", height=320)
                    st.plotly_chart(fig_yr, use_container_width=True)

        # ── 2. GRANDE HEATMAP DES CLUSTERS DE ROBUSTESSE (PLATEAU SMA) ──
        st.markdown("---")
        st.markdown("#### 2. Cartographie des Clusters de Robustesse (Plateau SMA 30..90)")
        if os.path.exists(grid_path):
            grid_df = pd.read_csv(grid_path)
            if not grid_df.empty and "Sharpe Ratio" in grid_df.columns:
                avail_metrics = [
                    m for m in ["Sharpe Ratio", "Calmar", "Total Return (%)", "Ex-Top1 Return (%)", "Win Rate (%)", "Max Drawdown (%)"]
                    if m in grid_df.columns
                ]
                hm_metric = st.selectbox("Métrique affichée sur la matrice", options=avail_metrics, index=0, key="hm_full_metric")
                _render_full_cluster_heatmap(grid_df, hm_metric)

                if "SMA" in grid_df.columns:
                    fig_sma = px.box(
                        grid_df,
                        x=grid_df["SMA"].astype(str),
                        y="Sharpe Ratio",
                        color=grid_df["SMA"].astype(str),
                        title="Distribution du Sharpe Ratio par période SMA (zone stable 40-60)",
                        labels={"x": "SMA (jours)", "Sharpe Ratio": "Sharpe Ratio"},
                    )
                    _dark_plotly_layout(fig_sma, "Distribution du Sharpe Ratio par période SMA", height=310)
                    fig_sma.update_layout(showlegend=False)
                    st.plotly_chart(fig_sma, use_container_width=True)
        else:
            st.info("Grille de robustesse non générée (`run_backtest.py --offline --start-date 2023-01-01`).")

        # ── 3. PLATEAU SMA & ATTRIBUTION ALPHA / BETA VS BTC (VISUEL + HEATMAP + SYNTHÈSE) ──
        if os.path.exists(plateau_path):
            st.markdown("---")
            st.markdown("#### 3. Stabilité par Horizon SMA & Attribution Face au BTC")
            plat_df = pd.read_csv(plateau_path)
            _render_sma_plateau_and_attribution_section(plat_df)

        if os.path.exists(trades_path):
            with st.expander("Journal complet des trades de l'Ensemble 3 Poches", expanded=False):
                tr_df = pd.read_csv(trades_path)
                if not tr_df.empty:
                    st.dataframe(tr_df.tail(80), use_container_width=True, hide_index=True)

        # ── 4. SYNTHÈSE SVAR 1H (PREUVE CONTRE LE DÉCALAGE INTRAJOURNALIER) ──
        research_1h_dir = os.path.join(PROJECT_ROOT, "data", "crypto_1h", "research_1h")
        sum_1h_path = os.path.join(research_1h_dir, "var_svar_1h_summary.json")
        irf_1h_path = os.path.join(research_1h_dir, "var_svar_1h_irf_basket.csv")
        if os.path.exists(sum_1h_path):
            st.markdown("---")
            st.markdown("#### 4. Synthèse Économétrique 1H (SVAR) : Pourquoi Pas d'Arbitrage de Décalage BTC -> Alts")
            with open(sum_1h_path, "r", encoding="utf-8") as f:
                s1h = json.load(f)
            b_svar = s1h.get("basket_svar", {})
            om1 = b_svar.get("oos_metrics", {})
            sd1 = b_svar.get("svar_diagnostics", {})

            h1, h2, h3, h4 = st.columns(4)
            h1.metric("Ajustement dans l'heure (h=0)", f"{sd1.get('pre_entry_abs_share_pct', 0.0):.1f}%", f"Choc +1s BTC -> {sd1.get('h0_move_pct_1sd_shock', 0.0):+.2f}%")
            h2.metric("Réponse différée (+1h..+24h)", f"{sd1.get('cum_delayed_1_to_24h_pct', 0.0):+.3f}%", "Après HH:05 UTC")
            h3.metric("R2 OOS VAR vs AR (HH:05)", f"{om1.get('r2_oos_post05_pct', 0.0):+.2f}%", "Aucun avantage prédictif")
            h4.metric("Corrélation horaire", f"{sd1.get('residual_corr_contemp', 0.0):.2f}", f"{s1h.get('n_hours_panel', 0)} heures 1H")

            if os.path.exists(irf_1h_path):
                irf1 = pd.read_csv(irf_1h_path)
                fig_irf1 = go.Figure()
                bcols1 = ["#ff9f43"] + [COLOR_ACCENT] * (len(irf1) - 1)
                fig_irf1.add_trace(go.Bar(
                    x=["h=0 (Même heure)" if h == 0 else f"+{int(h)}h" for h in irf1["horizon_hours"]],
                    y=irf1["alt_resp_order_BTC_first_pct"],
                    name="SVAR 1H [BTC -> Panier Alts]",
                    marker_color=bcols1,
                ))
                fig_irf1.add_hline(y=0, line_dash="dash", line_color=COLOR_ZERO_GREY)
                _dark_plotly_layout(fig_irf1, "Réponse impulsionnelle horaire (SVAR 1H) à un choc BTC (+1 sigma)", height=310)
                st.plotly_chart(fig_irf1, use_container_width=True)

        # ── 5. EXPORT DONNÉES (DISCRET, FERMÉ PAR DÉFAUT) ──
        if os.path.exists(os.path.join(alt_usdt_dir, "BTCUSDT.csv")):
            st.markdown("---")
            with st.expander("Export des données de recherche (CSV / ZIP)", expanded=False):
                st.markdown("Exporte les prix USDT et ALT/BTC, l'univers point-in-time et les résultats de backtest en archive ZIP.")
                if st.button("Préparer l'export ZIP", key="prep_export_btn"):
                    from export_bundle import build_export_zip
                    dir_stamp = _get_dir_stamp(crypto_data_dir)
                    panel_exp = _cached_market_panel(crypto_data_dir, dir_stamp)
                    cfg_exp = StrategyConfig(
                        start_date="2023-01-01",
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
                    )
                    with st.spinner("Génération de l'archive ZIP..."):
                        st.session_state["crypto_export_zip"] = build_export_zip(
                            panel_exp, cfg_exp, crypto_dir=crypto_data_dir
                        )
                if "crypto_export_zip" in st.session_state:
                    zbytes = st.session_state["crypto_export_zip"]
                    st.download_button(
                        f"Télécharger crypto_momentum_export.zip ({len(zbytes) / 1e6:.1f} Mo)",
                        data=zbytes,
                        file_name="crypto_momentum_export.zip",
                        mime="application/zip",
                        key="dl_export_btn",
                    )

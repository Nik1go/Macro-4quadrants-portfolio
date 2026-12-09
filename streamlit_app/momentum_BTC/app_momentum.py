"""
Streamlit Dashboard for Crypto Momentum Trading (Short-Only, 3-Alt Basket, No Skewness).

Tab order:
1. STRATEGIE & PIPELINE      : Updated strategy rules (Short-only, no skewness, equal-weight 3-alt basket) & Airflow architecture.
2. LIVE PIPELINE MONITORING  : BTC Short regime, 3D altcoin return bar chart (green/red/grey, NaNs excluded), Top 3 Short picks, portfolio & NAV.
3. RECHERCHE & ETUDES        : Full multi-parameter cluster heatmap, robustness boxplots, equity curve, Short event study, VAR/SVAR lag synthesis, and ZIP data export.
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
    HORIZONS_DEFAULT,
    MarketPanel,
    StrategyConfig,
    load_market_panel,
    run_event_and_portfolio_study,
)
from lead_lag_var import run_var_svar_study


COLOR_POS_GREEN = "#00e676"
COLOR_NEG_RED = "#ff4444"
COLOR_ZERO_GREY = "#8890b5"
COLOR_ACCENT = "#00d4ff"
BG_DARK = "#0a0e27"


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
    - Colors bars strictly by 3D return sign: positive=green, negative=red, zero=grey.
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
                "ALT/BTC < SMA (2j) - Eligible Short"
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


@st.cache_data(show_spinner=False)
def _cached_short_study(crypto_data_dir: str, dir_stamp: float, start_date: str, archived_only: bool) -> dict:
    panel = _cached_market_panel(crypto_data_dir, dir_stamp)
    cfg = StrategyConfig(
        start_date=start_date,
        top_n=20,
        archived_only=archived_only,
        allow_long=False,
        allow_short=True,
        basket_size=3,
        use_skew_filter=False,
        use_vol_filter=True,
        sma_period=50,
        roll_lookback=120,
        std_mult=0.5,
        atr_mult=2.0,
        streak_limit=3,
    )
    return run_event_and_portfolio_study(panel, cfg, horizons=HORIZONS_DEFAULT)


@st.cache_data(show_spinner=False)
def _cached_var_svar(crypto_data_dir: str, dir_stamp: float, target: str) -> dict:
    panel = _cached_market_panel(crypto_data_dir, dir_stamp)
    return run_var_svar_study(
        panel=panel,
        target=target,
        start_date="2023-01-01",
        top_n=20,
        max_lags=5,
        fees_bps=6.0,
        slippage_bps=10.0,
        exclude_suspect_partial_days=True,
    )


def _get_dir_stamp(crypto_data_dir: str) -> float:
    btc_csv = os.path.join(crypto_data_dir, "ALT_USDT", "BTCUSDT.csv")
    du_json = os.path.join(crypto_data_dir, "daily_universe.json")
    t1 = os.path.getmtime(btc_csv) if os.path.exists(btc_csv) else 0.0
    t2 = os.path.getmtime(du_json) if os.path.exists(du_json) else 0.0
    return max(t1, t2)


def _dark_plotly_layout(fig, title: str = "", height: int = 380):
    fig.update_layout(
        title=dict(text=title, font=dict(color="white", size=14)) if title else None,
        plot_bgcolor=BG_DARK,
        paper_bgcolor=BG_DARK,
        font=dict(color="white"),
        height=height,
        margin=dict(l=35, r=25, t=48 if title else 25, b=40),
        legend=dict(bgcolor="rgba(10,14,39,0.85)", bordercolor="#3d4263", font=dict(color="white")),
    )
    fig.update_xaxes(gridcolor="#1e2448", zerolinecolor="#3d4263")
    fig.update_yaxes(gridcolor="#1e2448", zerolinecolor="#3d4263")
    return fig


def _render_full_cluster_heatmap(grid_df: pd.DataFrame, hm_metric: str):
    """Render the full multi-parameter cluster heatmap (SMA/Lookback vs Std|ATR|Vol|Streak|Basket)."""
    df_hm = grid_df.copy()
    cands_y = ["SMA", "Lookback"]
    cands_x = ["StdMult", "ATR", "VolFilter", "Streak", "Basket", "Skew"]

    vary_y = [c for c in cands_y if c in df_hm.columns and df_hm[c].nunique() > 1]
    vary_x = [c for c in cands_x if c in df_hm.columns and df_hm[c].nunique() > 1]

    if vary_y:
        sort_cols_y = [c for c in vary_y]
        df_hm = df_hm.sort_values(sort_cols_y)
        df_hm["_Y"] = df_hm[vary_y[0]].astype(str).str.zfill(3)
        for yc in vary_y[1:]:
            df_hm["_Y"] = df_hm["_Y"] + " / " + df_hm[yc].astype(str).str.zfill(3)
        y_title = " / ".join(vary_y)
    else:
        df_hm["_Y"] = "Config"
        y_title = "Parametres Y"

    abbrev = {"StdMult": "Std", "ATR": "ATR", "VolFilter": "Vol", "Streak": "Str", "Basket": "Bsk", "Skew": "Sk"}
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
        x_title = "Parametres X"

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

    # Clean display labels (strip zero-padding on Y labels)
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
            fmt = f"{val:.2f}" if hm_metric == "Sharpe Ratio" else f"{val:.1f}"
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
        textfont=dict(size=max(8, min(11, int(130 / max(n_cols, 1)))), color="white"),
        hovertext=hover_mat,
        hoverinfo="text",
        showscale=True,
        xgap=1,
        ygap=1,
        colorbar=dict(
            title=dict(text=hm_metric, font=dict(color="white", size=11)),
            tickfont=dict(color="white", size=10),
            thickness=14,
            len=0.85,
        ),
    )
    if hm_metric in ("Sharpe Ratio", "Total Return (%)", "Ex-Top1 Return (%)"):
        hm_kwargs["zmid"] = 0.0

    row_px = max(24, min(42, int(620 / max(n_rows, 1))))
    total_h = max(420, n_rows * row_px + 180)
    x_fsize = max(8, min(10, int(1050 / max(n_cols * 9, 1))))

    fig_hm = go.Figure(data=go.Heatmap(**hm_kwargs))
    fig_hm.update_layout(
        title=dict(
            text=f"{hm_metric} - Matrice complete ({n_rows} lignes x {n_cols} colonnes = {n_rows * n_cols} combinaisons)",
            font=dict(color="white", size=13),
        ),
        xaxis=dict(
            title=x_title,
            tickfont=dict(color="white", size=x_fsize),
            title_font=dict(color="white", size=11),
            tickangle=-40,
        ),
        yaxis=dict(
            title=y_title,
            tickfont=dict(color="white", size=10),
            title_font=dict(color="white", size=11),
            autorange="reversed",
        ),
        plot_bgcolor=BG_DARK,
        paper_bgcolor=BG_DARK,
        margin=dict(l=95, r=30, t=55, b=150),
        height=total_h,
    )
    st.plotly_chart(fig_hm, use_container_width=True)


def render():
    st.title("Crypto Momentum Trading")
    st.markdown("**Strategie Short-Only sur panier de 3 altcoins eligibles, pilotee par les ruptures de tendance Bitcoin.**")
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

    # Exact requested tab order: 1. Strategie & Pipeline -> 2. Live Pipeline -> 3. Recherche & Etudes
    tab_strat, tab_live, tab_research = st.tabs([
        "STRATEGIE & PIPELINE",
        "LIVE PIPELINE MONITORING",
        "RECHERCHE & ETUDES",
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1: STRATEGIE & PIPELINE
    # ══════════════════════════════════════════════════════════════════════════
    with tab_strat:
        st.markdown("### Hypothese & Evolution de la Strategie")
        st.markdown(
            """
            L'etude empirique menee sur les donnees 2023-2026 a montre une asymetrie nette entre les phases haussieres et baissieres :
            - En phase **Long**, acheter l'altcoin ayant le plus surperforme sur 3 jours apres une impulsion BTC revient a chasser un mouvement deja essouffle (rendement median net negatif a 1, 3, 5 et 10 jours).
            - En phase **Short**, lors d'une rupture baissiere du Bitcoin confirmee en volume, les altcoins deja en faiblesse relative (`ALT/BTC < SMA`) subissent des degagements durables.
            - La **Skewness BTC** a ete supprimee (aucun gain statistique demontre, forte perte d'opportunites) et l'allocation sur un seul actif a ete remplacee par un **panier equipondere de 3 altcoins eligibles** pour reduire le risque idiosyncratique.
            """
        )

        st.markdown("---")
        col_ent, col_ext = st.columns(2)

        with col_ent:
            st.markdown("#### Regles d'Entree (Short-Only, Panier 3 Alts)")
            st.markdown(
                """
                1. **Univers dynamique** : Top 20 des altcoins par volume USDT (hors stablecoins), capture quotidiennement sans biais du survivant.
                2. **Impulsion baissiere BTC** : Rendement 5 jours BTC < Mediane glissante - 0.5 x Ecart-type.
                3. **Confirmation volume** : Volume BTC > SMA(20) des volumes.
                4. **Tendance BTC** : Cloture BTC < SMA(50) depuis 2 jours consecutifs.
                5. **Faiblesse relative** : Paire ALT/BTC < SMA(50) depuis 2 jours consecutifs.
                6. **Selection & Allocation** : Selection des **3 altcoins eligibles les plus faibles (rendement 3j)**, alloues a poids egal (1/3 du capital disponible par slot, sans levier ni Kelly).
                """
            )

        with col_ext:
            st.markdown("#### Regles de Sortie (Independantes par Position)")
            st.markdown(
                """
                - **Momentum Stop (Panier)** : L'altcoin surperforme la moyenne du panier pendant **3 jours consecutifs**.
                - **Trend Stop (BTC)** : Le Bitcoin repasse au-dessus de sa SMA(50) pendant **2 jours consecutifs**.
                - **Trailing Stop (ATR)** : Rebond du prix au-dessus de **Creux + 2.0 x ATR(14)**.
                - **Protection liquidite** : Cloture automatique si une paire devient inactive ou delistee.
                """
            )

        st.markdown("---")
        with st.expander("Architecture Technique (Apache Airflow - 00h05 UTC)", expanded=False):
            st.markdown(
                """
                Le pipeline tourne quotidiennement a **00h05 UTC** sur le serveur via Apache Airflow :
                1. **Collecte strictement sur bougies cloturees** (`close_time < now`) avec relecture des 3 derniers jours, deduplication et preservation de l'historique des paires sorties du Top.
                2. **Archivage quotidien** de l'univers reel (`daily_universe.json`) et calcul des indicateurs.
                3. **Generation des signaux Short (panier 3 slots)**, execution paper trading et mise a jour de la NAV.
                4. **Recalcul offline de la grille multi-parametres** sur dates communes (warmup pre-charge).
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
        st.markdown("### Live Pipeline Monitoring")

        state_path = os.path.join(crypto_data_dir, "state.json")
        nav_path = os.path.join(crypto_data_dir, "nav_history.csv")

        if not os.path.exists(alt_usdt_dir) or not os.listdir(alt_usdt_dir):
            st.warning("Aucune donnee crypto disponible localement. Declenchez le DAG Airflow pour initialiser la collecte.")
            st.code("airflow dags trigger dag_crypto_momentum", language="bash")
        else:
            try:
                from indicators.calc_indicators import compute_all_indicators

                summary_path = os.path.join(backtest_out_dir, "backtest_summary.json")
                live_lookback = 120
                live_sma = 50
                if os.path.exists(summary_path):
                    with open(summary_path, "r", encoding="utf-8") as f:
                        summary_live = json.load(f)
                        live_lookback = int(summary_live.get("best_lookback", 120))
                        live_sma = int(summary_live.get("best_sma", 50))

                indicators = compute_all_indicators(sma_period=live_sma, roll_lookback=live_lookback)
                today_idx = len(indicators["btc_close"]) - 1
                today = indicators["btc_close"].index[today_idx]
                today_str = today.strftime("%Y-%m-%d") if hasattr(today, "strftime") else str(today)[:10]

                st.caption(
                    f"Derniere bougie cloturee : {today_str} | Mode : Short-Only (Panier 3 altcoins, sans Skewness) | "
                    f"SMA = {live_sma} | Lookback = {live_lookback}"
                )
                st.markdown("---")
                data_loaded = True
            except Exception as e:
                st.error(f"Erreur de chargement des indicateurs : {e}")
                data_loaded = False

            if data_loaded:
                btc_close = float(indicators["btc_close"].iloc[today_idx])
                btc_sma = float(indicators["btc_sma"].iloc[today_idx])
                btc_ret = float(indicators["btc_ret_5d"].iloc[today_idx])
                btc_med = float(indicators["btc_median"].iloc[today_idx])
                btc_std = float(indicators["btc_std"].iloc[today_idx])
                below_2d = bool(indicators["btc_below_sma_2d"].iloc[today_idx])
                above_2d = bool(indicators["btc_above_sma_2d"].iloc[today_idx])
                vol_ok_now = bool(indicators.get("btc_vol_confirm", pd.Series([True])).iloc[-1])

                short_threshold = btc_med - 0.5 * btc_std
                short_momentum = btc_ret < short_threshold
                short_triggered = short_momentum and below_2d and vol_ok_now

                st.markdown("#### Regime Bitcoin (Bougie Cloturee)")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("BTC Close", f"${btc_close:,.0f}")
                c2.metric(f"SMA({live_sma})", f"${btc_sma:,.0f}", delta="Sous SMA" if btc_close < btc_sma else "Au-dessus SMA", delta_color="inverse" if btc_close < btc_sma else "normal")
                c3.metric("Rendement 5j", f"{btc_ret:+.2%}", delta=f"Seuil Short : {short_threshold:+.2%}", delta_color="off")
                trend_lbl = "Baissier (2j)" if below_2d else ("Haussier (2j)" if above_2d else "Neutre")
                c4.metric("Tendance BTC", trend_lbl)

                st.markdown("---")
                col_cond, col_picks = st.columns([1, 1])

                with col_cond:
                    st.markdown("#### Conditions d'Entree Short")
                    st.markdown(f"- [{'OK' if short_momentum else '--'}] Rendement 5j BTC ({btc_ret:+.2%}) < Seuil ({short_threshold:+.2%})")
                    st.markdown(f"- [{'OK' if vol_ok_now else '--'}] Volume BTC > SMA(20) Volume")
                    st.markdown(f"- [{'OK' if below_2d else '--'}] BTC < SMA({live_sma}) depuis 2 jours")
                    if short_triggered:
                        st.error("Signal SHORT actif : ouverture / completement du panier de 3 altcoins.")
                    else:
                        st.info("Signal SHORT inactif : aucune nouvelle entree aujourd'hui.")

                hm_df, bar_colors, _, short_candidates, n_missing = build_alt_performance_bar_data(
                    indicators, today=today, max_per_side=10
                )

                with col_picks:
                    st.markdown("#### Panier Short Eligible (Top 3 Faiblesse 3j)")
                    if short_candidates:
                        short_candidates.sort(key=lambda x: x[1])
                        top3_df = pd.DataFrame([
                            {"Rang": i, "Symbole": sym, "Rendement 3j (%)": round(ret * 100.0, 2), "Poids cible": "33.3%"}
                            for i, (sym, ret) in enumerate(short_candidates[:3], 1)
                        ])
                        st.dataframe(
                            _style_map(top3_df.style, _color_signed_cell, ["Rendement 3j (%)"]),
                            use_container_width=True,
                            hide_index=True,
                        )
                        st.caption(f"{len(short_candidates)} altcoins actifs passent le filtre ALT/BTC < SMA (2j).")
                    else:
                        st.info("Aucun altcoin actif ne passe actuellement le filtre ALT/BTC < SMA (2j).")

                st.markdown("---")
                st.markdown("#### Heatmap Performance Altcoins (Rendement 3 jours)")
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
                    _dark_plotly_layout(fig_bar, height=350)
                    fig_bar.update_layout(yaxis_title="Rendement 3j (%)", xaxis_title="")
                    st.plotly_chart(fig_bar, use_container_width=True)
                    st.caption(
                        f"Couleurs par rendement : vert (> 0 %), rouge (< 0 %), gris (= 0 %). "
                        f"Valeurs manquantes exclues : {n_missing}."
                    )
                else:
                    st.info("Aucun rendement 3j valide disponible sur la derniere date.")

            st.markdown("---")
            st.markdown("#### Etat du Portefeuille Live Paper")
            if os.path.exists(state_path):
                with open(state_path, "r", encoding="utf-8") as f:
                    state = json.load(f)

                initial_cash = float(state.get("initial_cash", 10000.0))
                realized_pnl = float(state.get("realized_pnl", 0.0))
                current_cash = float(state.get("cash", 0.0))
                positions = state.get("positions", [])
                n_pos = len(positions)

                col_a, col_b, col_c, col_d = st.columns(4)
                col_a.metric("Cash Disponible", f"${current_cash:,.2f}")
                col_b.metric("Positions Ouvertes", f"{n_pos} / 3")
                pnl_pct = (realized_pnl / initial_cash) if initial_cash > 0 else 0.0
                col_c.metric("P/L Realise", f"${realized_pnl:+,.2f}", delta=f"{pnl_pct:+.2%}")

                nav_total = current_cash + realized_pnl
                if n_pos > 0 and os.path.exists(nav_path):
                    try:
                        nav_tmp = pd.read_csv(nav_path)
                        valid_nav = nav_tmp[nav_tmp["nav"] > 100]
                        if not valid_nav.empty:
                            nav_total = float(valid_nav.iloc[-1]["nav"])
                    except Exception:
                        pass
                elif n_pos == 0:
                    if current_cash == 0 and realized_pnl == 0 and os.path.exists(nav_path):
                        try:
                            nav_tmp = pd.read_csv(nav_path)
                            valid_nav = nav_tmp[nav_tmp["nav"] > 100]
                            nav_total = float(valid_nav.iloc[-1]["nav"]) if not valid_nav.empty else initial_cash
                        except Exception:
                            nav_total = initial_cash
                    else:
                        nav_total = current_cash

                total_pct = ((nav_total - initial_cash) / initial_cash) if initial_cash > 0 else 0.0
                col_d.metric("NAV Totale", f"${nav_total:,.2f}", delta=f"{total_pct:+.2%}")

                if positions:
                    pos_df = pd.DataFrame([
                        {
                            "Symbol": p.get("symbol", ""),
                            "Side": str(p.get("side", "")).upper(),
                            "Entry Price": f"${p.get('entry_price', 0):,.4f}",
                            "Qty": f"{p.get('qty', 0):,.4f}",
                            "Entry Date": p.get("entry_date", ""),
                            "Notional": f"${p.get('entry_price', 0) * p.get('qty', 0):,.2f}",
                        }
                        for p in positions
                    ])
                    st.dataframe(pos_df, use_container_width=True, hide_index=True)
            else:
                st.info("Portefeuille live paper non initialise.")

            if os.path.exists(nav_path):
                nav_df = pd.read_csv(nav_path, parse_dates=["date"])
                if not nav_df.empty:
                    st.markdown("#### Evolution de la NAV")
                    fig_nav = go.Figure()
                    fig_nav.add_trace(go.Scatter(
                        x=nav_df["date"], y=nav_df["nav"],
                        mode="lines+markers", name="NAV ($)",
                        line=dict(color=COLOR_ACCENT, width=2),
                        marker=dict(size=4),
                    ))
                    _dark_plotly_layout(fig_nav, height=310)
                    st.plotly_chart(fig_nav, use_container_width=True)

            exec_logs_dir = os.path.join(crypto_data_dir, "execution_logs")
            if os.path.exists(exec_logs_dir):
                log_files = sorted(glob.glob(os.path.join(exec_logs_dir, "*.json")))[-30:]
                all_trades = []
                for lf in log_files:
                    try:
                        with open(lf, "r", encoding="utf-8") as f:
                            log = json.load(f)
                        for order in log.get("orders", []):
                            qty_val = order.get("quantity", order.get("qty", 0))
                            qty_disp = f"{qty_val:,.4f}" if qty_val and qty_val < 1000 else (f"{qty_val:,.2f}" if qty_val else "-")
                            exit_px = order.get("exit_price")
                            entry_px = order.get("entry_price")
                            trade_pnl = order.get("trade_pnl")
                            all_trades.append({
                                "Date": log.get("date", ""),
                                "Symbol": order.get("symbol", ""),
                                "Side": order.get("side", ""),
                                "Qty": qty_disp,
                                "Type": order.get("signal_type", ""),
                                "Entry $": f"${entry_px:,.4f}" if entry_px else "-",
                                "Exit $": f"${exit_px:,.4f}" if exit_px else "-",
                                "PnL $": f"${trade_pnl:+,.2f}" if trade_pnl is not None else "-",
                                "Reason": order.get("reason", "-"),
                                "Status": order.get("status", ""),
                            })
                    except Exception:
                        continue
                if all_trades:
                    with st.expander(f"Historique des executions recentes ({len(all_trades)} ordres)", expanded=False):
                        st.dataframe(pd.DataFrame(all_trades), use_container_width=True, hide_index=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3: RECHERCHE & ETUDES (CLEAN, CONCLUSIVE, FULL CLUSTER HEATMAP)
    # ══════════════════════════════════════════════════════════════════════════
    with tab_research:
        st.markdown("### Recherche Quantitative & Cartographie des Parametres")

        grid_path = os.path.join(backtest_out_dir, "grid_search_results.csv")
        equity_path = os.path.join(backtest_out_dir, "equity_curves.csv")
        summary_path = os.path.join(backtest_out_dir, "backtest_summary.json")
        trades_path = os.path.join(backtest_out_dir, "trades_log.csv")

        # ── 1. GRANDE HEATMAP MULTI-PARAMETRES (CLUSTERS DE SUCCES / ECHEC) ──
        st.markdown("#### 1. Cartographie Globale des Parametres (Clusters de Robustesse)")
        if not os.path.exists(grid_path) or not os.path.exists(summary_path):
            st.warning("Les resultats de grille offline ne sont pas encore generes (`run_backtest.py --offline`).")
        else:
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
            grid_df = pd.read_csv(grid_path)
            if not grid_df.empty and "Sharpe Ratio" in grid_df.columns:
                grid_sorted = grid_df.sort_values("Sharpe Ratio", ascending=False).reset_index(drop=True)
                best_row = grid_sorted.iloc[0]
                worst_row = grid_sorted.iloc[-1]
                pct_pos = float((grid_df["Total Return (%)"] > 0).mean() * 100.0) if "Total Return (%)" in grid_df.columns else 0.0
                med_sharpe = float(grid_df["Sharpe Ratio"].median())

                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Meilleur Rendement", f"{summary.get('tot_ret_pct', best_row.get('Total Return (%)', 0.0)):+.2f}%", f"Ex-Top1 : {summary.get('ex_top1_tot_ret_pct', best_row.get('Ex-Top1 Return (%)', 0.0)):+.1f}%")
                k2.metric("Meilleur Sharpe", f"{summary.get('sharpe', best_row.get('Sharpe Ratio', 0.0)):.2f}", f"Mediane grille : {med_sharpe:.2f}")
                k3.metric("Win Rate / Trades", f"{summary.get('win_rate_pct', best_row.get('Win Rate (%)', 0.0)):.1f}%", f"{int(summary.get('n_trades', best_row.get('Trades', 0)))} trades")
                k4.metric("Max Drawdown", f"-{summary.get('max_dd_pct', best_row.get('Max Drawdown (%)', 0.0)):.1f}%", f"Combos > 0% : {pct_pos:.0f}%")
                k5.metric(
                    "Meilleure Config",
                    f"SMA {int(best_row.get('SMA', 50))} / LB {int(best_row.get('Lookback', 120))}",
                    f"Std {best_row.get('StdMult', 0.5)} | ATR {best_row.get('ATR', 2.0)} | Vol {bool(best_row.get('VolFilter', True))}",
                )

                avail_metrics = [
                    m for m in ["Sharpe Ratio", "Total Return (%)", "Ex-Top1 Return (%)", "Win Rate (%)", "Max Drawdown (%)"]
                    if m in grid_df.columns
                ]
                hm_metric = st.selectbox("Metrique affichee sur la matrice", options=avail_metrics, index=0, key="hm_full_metric")
                _render_full_cluster_heatmap(grid_df, hm_metric)

                # Robustness Boxplots side-by-side
                col_b1, col_b2 = st.columns(2)
                with col_b1:
                    if "SMA" in grid_df.columns:
                        fig_sma = px.box(
                            grid_df,
                            x=grid_df["SMA"].astype(str),
                            y="Sharpe Ratio",
                            color=grid_df["SMA"].astype(str),
                            title="Stabilite du Sharpe par SMA",
                            labels={"x": "SMA (jours)", "Sharpe Ratio": "Sharpe Ratio"},
                        )
                        _dark_plotly_layout(fig_sma, "Stabilite du Sharpe par SMA", height=320)
                        fig_sma.update_layout(showlegend=False)
                        st.plotly_chart(fig_sma, use_container_width=True)
                with col_b2:
                    if "Lookback" in grid_df.columns:
                        fig_lb = px.box(
                            grid_df,
                            x=grid_df["Lookback"].astype(str),
                            y="Sharpe Ratio",
                            color=grid_df["Lookback"].astype(str),
                            title="Stabilite du Sharpe par Lookback",
                            labels={"x": "Lookback (jours)", "Sharpe Ratio": "Sharpe Ratio"},
                        )
                        _dark_plotly_layout(fig_lb, "Stabilite du Sharpe par Lookback", height=320)
                        fig_lb.update_layout(showlegend=False)
                        st.plotly_chart(fig_lb, use_container_width=True)

                # Equity Curve vs BTC Buy & Hold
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
                            mode="lines", name="Strategie Short (Panier 3 Alts)",
                            line=dict(color=COLOR_POS_GREEN, width=2.2),
                        ))
                    if "Buy_and_Hold_BTC" in eq_df.columns:
                        fig_eq.add_trace(go.Scatter(
                            x=eq_df.index, y=eq_df["Buy_and_Hold_BTC"],
                            mode="lines", name="Buy & Hold BTC",
                            line=dict(color="#f7931a", width=1.6, dash="dot"),
                        ))
                    _dark_plotly_layout(fig_eq, "Courbe d'equite (Meilleure config grille vs Buy & Hold BTC)", height=340)
                    st.plotly_chart(fig_eq, use_container_width=True)

                with st.expander(f"Tableau complet des {len(grid_sorted)} combinaisons & journal des trades", expanded=False):
                    styled_g = _style_map(
                        grid_sorted.style,
                        _color_signed_cell,
                        ["Total Return (%)", "Ex-Top1 Return (%)", "Sharpe Ratio"],
                    )
                    st.dataframe(styled_g, use_container_width=True, hide_index=True)
                    if os.path.exists(trades_path):
                        tr_df = pd.read_csv(trades_path)
                        if not tr_df.empty:
                            st.markdown("##### Trades de la meilleure configuration")
                            st.dataframe(tr_df.tail(40), use_container_width=True, hide_index=True)

        # ── 2. ETUDE D'EVENEMENTS SHORT & DECALAGE BTC -> ALTCOINS ──
        if os.path.exists(os.path.join(alt_usdt_dir, "BTCUSDT.csv")):
            dir_stamp = _get_dir_stamp(crypto_data_dir)
            st.markdown("---")
            st.markdown("#### 2. Etude d'Evenements Short (Panier 3 Alts vs BTC vs Panier Global)")

            period_choice = st.radio(
                "Periode d'etude",
                options=["2025-2026 (Recent)", "2023-2026 (4 ans)", "2026 Archive uniquement"],
                horizontal=True,
                key="res_period_sel",
            )
            p_map = {
                "2025-2026 (Recent)": ("2025-01-01", False),
                "2023-2026 (4 ans)": ("2023-01-01", False),
                "2026 Archive uniquement": ("2026-03-01", True),
            }
            p_start, p_arch = p_map[period_choice]
            study = _cached_short_study(crypto_data_dir, dir_stamp, p_start, p_arch)
            short_rows = study["event_summary"].get("short", [])
            short_df = pd.DataFrame(short_rows)

            if short_df.empty or short_df["n_events"].sum() == 0:
                st.info("Aucun evenement Short detecte sur cette periode.")
            else:
                r5 = short_df[short_df["horizon_days"] == 5].iloc[0]
                pstats = study["portfolio_stats"]
                e1, e2, e3, e4 = st.columns(4)
                e1.metric("Evenements Short", f"{int(r5['n_events'])}", f"{int(r5['n_eff_episodes'])} episodes indep.")
                e2.metric("Mediane Nette J+5 (Panier 3)", f"{r5['alt_median_net_pct']:+.2f}%", f"Win Rate : {r5['win_rate_pct']:.0f}%")
                e3.metric("Alpha vs BTC J+5", f"{r5['excess_vs_btc_median_pct']:+.2f} pts", f"Alpha Panier : {r5['excess_vs_basket_median_pct']:+.2f} pts")
                e4.metric("Portefeuille Short 3-Alts", f"{pstats.get('tot_ret_pct', 0.0):+.2f}%", f"Sharpe {pstats.get('sharpe', 0.0):.2f} | DD -{pstats.get('max_dd_pct', 0.0):.1f}%")

                fig_hz = go.Figure()
                x_lbls = [f"J+{int(h)}" for h in short_df["horizon_days"]]
                fig_hz.add_trace(go.Bar(name="Panier 3 Alts Short (net)", x=x_lbls, y=short_df["alt_median_net_pct"], marker_color=COLOR_ACCENT))
                fig_hz.add_trace(go.Bar(name="BTC Short (meme sens)", x=x_lbls, y=short_df["btc_same_dir_median_pct"], marker_color="#f7931a"))
                fig_hz.add_trace(go.Bar(name="Panier Alts eligibles", x=x_lbls, y=short_df["basket_median_pct"], marker_color="#9c88ff"))
                fig_hz.update_layout(barmode="group")
                fig_hz.add_hline(y=0, line_dash="dash", line_color=COLOR_ZERO_GREY)
                _dark_plotly_layout(fig_hz, "Rendements medians nets apres entree 00h05 UTC selon l'horizon", height=330)
                st.plotly_chart(fig_hz, use_container_width=True)

                disp_ev = short_df[[
                    "horizon_days", "n_events", "n_eff_episodes",
                    "alt_median_net_pct", "alt_ci95_low", "alt_ci95_high",
                    "btc_same_dir_median_pct", "basket_median_pct",
                    "excess_vs_btc_median_pct", "win_rate_pct",
                ]].rename(columns={
                    "horizon_days": "Horizon (j)",
                    "n_events": "Evenements",
                    "n_eff_episodes": "Episodes indep.",
                    "alt_median_net_pct": "Panier 3 Alts Net (%)",
                    "alt_ci95_low": "IC95 Bas (%)",
                    "alt_ci95_high": "IC95 Haut (%)",
                    "btc_same_dir_median_pct": "BTC Short (%)",
                    "basket_median_pct": "Panier Global (%)",
                    "excess_vs_btc_median_pct": "Alpha vs BTC (pts)",
                    "win_rate_pct": "Win Rate (%)",
                })
                st.dataframe(
                    _style_map(disp_ev.style, _color_signed_cell, ["Panier 3 Alts Net (%)", "BTC Short (%)", "Panier Global (%)", "Alpha vs BTC (pts)"]),
                    use_container_width=True,
                    hide_index=True,
                )

            # ── 3. DECALAGE BTC -> ALTCOINS (SYNTHESE VAR / SVAR) ──
            st.markdown("---")
            st.markdown("#### 3. Transmission BTC -> Altcoins (SVAR Daily : Pourquoi Zoomer en 1H)")
            try:
                vres = _cached_var_svar(crypto_data_dir, dir_stamp, "DYNAMIC_BASKET")
                om = vres["oos_metrics"]
                sd = vres["svar_diagnostics"]

                v1, v2, v3, v4 = st.columns(4)
                v1.metric("Reaction deja passee avant 00h05 (h=0)", f"{sd['pre_entry_abs_share_pct']:.1f}%", f"Choc +1 sigma BTC -> {sd['h0_move_pct_1sd_shock']:+.2f}%")
                v2.metric("Reaction differee J+1..J+10", f"{sd['cum_delayed_1_to_H_pct']:+.2f}%", "Apres heure d'entree DAG")
                v3.metric("R2 OOS (VAR vs AR)", f"{om['r2_oos_vs_ar_pct']:+.2f}%", f"Diebold-Mariano p = {om['dm_pvalue']:.3f}" if pd.notna(om["dm_pvalue"]) else "N/A")
                v4.metric("Correlation residus jour J", f"{sd['residual_corr_contemp']:.2f}", f"Beta contemporain : {sd['contemp_beta_alt_on_btc']:.2f}")

                irf_df = vres["irf_table"]
                fig_irf = go.Figure()
                bar_cols = ["#ff9f43"] + [COLOR_ACCENT] * (len(irf_df) - 1)
                fig_irf.add_trace(go.Bar(
                    x=["h=0 (Avant 00h05)" if h == 0 else f"J+{h}" for h in irf_df["horizon_days"]],
                    y=irf_df["alt_resp_order_BTC_first_pct"],
                    name="Reponse SVAR [BTC -> Alts]",
                    marker_color=bar_cols,
                ))
                fig_irf.add_trace(go.Scatter(
                    x=["h=0 (Avant 00h05)" if h == 0 else f"J+{h}" for h in irf_df["horizon_days"]],
                    y=irf_df["alt_resp_order_ALT_first_pct"],
                    mode="lines+markers",
                    name="Ordre inverse [Alts -> BTC]",
                    line=dict(color="#ff6b81", width=1.8, dash="dash"),
                ))
                fig_irf.add_hline(y=0, line_dash="dash", line_color=COLOR_ZERO_GREY)
                _dark_plotly_layout(
                    fig_irf,
                    "Reponse impulsionnelle du panier d'altcoins a un choc BTC (+1 sigma) : jour J (orange) vs J+1..J+10 (bleu)",
                    height=340,
                )
                st.plotly_chart(fig_irf, use_container_width=True)
                st.caption(
                    "En bougies journalieres, plus de 93 % de l'ajustement des altcoins a un choc BTC a lieu dans la meme journee avant 00h05 UTC. "
                    "Mesurer un eventuel decalage exploitable necessite de passer en frequence horaire (1H)."
                )
            except Exception as e:
                st.info(f"Synthese VAR/SVAR indisponible : {e}")

            # ── 4. ANALYSE HORAIRE (1H) : SVAR & IMPULSIONS INTRAJOURNALIERES ──
            st.markdown("---")
            st.markdown("#### 4. Analyse Horaire (1H) : Dependance Intrajournaliere BTC -> Altcoins")
            research_1h_dir = os.path.join(PROJECT_ROOT, "data", "crypto_1h", "research_1h")
            sum_1h_path = os.path.join(research_1h_dir, "var_svar_1h_summary.json")
            irf_1h_path = os.path.join(research_1h_dir, "var_svar_1h_irf_basket.csv")
            tbl_1h_path = os.path.join(research_1h_dir, "var_svar_1h_table.csv")
            ev_1h_path = os.path.join(research_1h_dir, "event_study_1h_summary.csv")

            if not os.path.exists(sum_1h_path):
                st.info(
                    "L'etude horaire 1H n'est pas encore generee sur ce serveur. "
                    "Lancez le backfill 1H puis `lead_lag_var_1h.py` pour activer cette section."
                )
            else:
                with open(sum_1h_path, "r", encoding="utf-8") as f:
                    s1h = json.load(f)
                b_svar = s1h.get("basket_svar", {})
                om1 = b_svar.get("oos_metrics", {})
                sd1 = b_svar.get("svar_diagnostics", {})

                st.caption(
                    f"Echantillon 1H : {s1h.get('panel_start', '')} -> {s1h.get('panel_end', '')} "
                    f"({s1h.get('n_hours_panel', 0)} heures, {s1h.get('n_usdt_symbols', 0)} paires USDT)."
                )
                h1, h2, h3, h4 = st.columns(4)
                h1.metric(
                    "Part deja passee dans l'heure (h=0)",
                    f"{sd1.get('pre_entry_abs_share_pct', 0.0):.1f}%",
                    f"Choc +1 sigma BTC -> {sd1.get('h0_move_pct_1sd_shock', 0.0):+.2f}%",
                )
                h2.metric(
                    "Reaction differee (+1h..+24h)",
                    f"{sd1.get('cum_delayed_1_to_24h_pct', 0.0):+.3f}%",
                    f"Pic a +{sd1.get('peak_delayed_hour', 1)}h ({sd1.get('peak_delayed_resp_pct', sd1.get('peak_delayed_response_pct', 0.0)):+.3f}%)",
                )
                h3.metric(
                    "R2 OOS VAR vs AR (HH:00 / HH:05)",
                    f"{om1.get('r2_oos_open00_pct', 0.0):+.2f}% / {om1.get('r2_oos_post05_pct', 0.0):+.2f}%",
                    f"DM p (05m) = {om1.get('dm_pvalue_post05', float('nan')):.3f}" if pd.notna(om1.get("dm_pvalue_post05")) else "DM N/A",
                )
                h4.metric(
                    "Granger BTC -> Panier (1H)",
                    f"p = {b_svar.get('granger_pvalue', float('nan')):.4f}" if pd.notna(b_svar.get("granger_pvalue")) else "N/A",
                    f"Lag BIC : {b_svar.get('lag_order_hours', 1)}h | rho = {sd1.get('residual_corr_contemp', 0.0):.2f}",
                )

                if os.path.exists(irf_1h_path):
                    irf1 = pd.read_csv(irf_1h_path)
                    fig_irf1 = go.Figure()
                    bcols1 = ["#ff9f43"] + [COLOR_ACCENT] * (len(irf1) - 1)
                    fig_irf1.add_trace(go.Bar(
                        x=["h=0 (Meme heure)" if h == 0 else f"+{int(h)}h" for h in irf1["horizon_hours"]],
                        y=irf1["alt_resp_order_BTC_first_pct"],
                        name="SVAR 1H [BTC -> Panier Alts]",
                        marker_color=bcols1,
                    ))
                    fig_irf1.add_trace(go.Scatter(
                        x=["h=0 (Meme heure)" if h == 0 else f"+{int(h)}h" for h in irf1["horizon_hours"]],
                        y=irf1["alt_resp_order_ALT_first_pct"],
                        mode="lines+markers",
                        name="Ordre inverse [Alts -> BTC]",
                        line=dict(color="#ff6b81", width=1.6, dash="dash"),
                    ))
                    fig_irf1.add_hline(y=0, line_dash="dash", line_color=COLOR_ZERO_GREY)
                    _dark_plotly_layout(
                        fig_irf1,
                        "Reponse impulsionnelle horaire (SVAR 1H) a un choc BTC (+1 sigma) : heure h=0 (orange) vs +1h..+24h (bleu)",
                        height=340,
                    )
                    st.plotly_chart(fig_irf1, use_container_width=True)

                if os.path.exists(ev_1h_path):
                    ev1 = pd.read_csv(ev_1h_path)
                    if not ev1.empty:
                        st.markdown("##### Impulsions BTC 4H -> Rendement net Panier 3 Alts (entree HH:05 UTC)")
                        fig_ev1 = go.Figure()
                        for side_k, lbl_k, col_k in [("short", "Short (Panier 3 Alts)", COLOR_NEG_RED), ("long", "Long (Panier 3 Alts)", COLOR_POS_GREEN)]:
                            sub1 = ev1[ev1["side"] == side_k]
                            if not sub1.empty:
                                fig_ev1.add_trace(go.Bar(
                                    name=lbl_k,
                                    x=[f"+{int(h)}h" for h in sub1["horizon_hours"]],
                                    y=sub1["alt_median_net_pct"],
                                    marker_color=col_k,
                                ))
                        fig_ev1.update_layout(barmode="group")
                        fig_ev1.add_hline(y=0, line_dash="dash", line_color=COLOR_ZERO_GREY)
                        _dark_plotly_layout(fig_ev1, "Mediane nette post-HH:05 apres impulsion BTC 4H (Short vs Long)", height=310)
                        st.plotly_chart(fig_ev1, use_container_width=True)

                if os.path.exists(tbl_1h_path):
                    with st.expander("Detail VAR/SVAR 1H par actif & tableau des impulsions", expanded=False):
                        st.dataframe(pd.read_csv(tbl_1h_path), use_container_width=True, hide_index=True)
                        if os.path.exists(ev_1h_path):
                            st.dataframe(pd.read_csv(ev_1h_path), use_container_width=True, hide_index=True)

            # ── 5. EXPORT DONNEES (DISCRET, FERME PAR DEFAUT) ──
            st.markdown("---")
            with st.expander("Export des donnees de recherche (CSV / ZIP)", expanded=False):
                st.markdown("Exporte les prix USDT et ALT/BTC, l'univers point-in-time, les evenements et les trades en archive ZIP.")
                if st.button("Preparer l'export ZIP", key="prep_export_btn"):
                    from export_bundle import build_export_zip
                    panel_exp = _cached_market_panel(crypto_data_dir, dir_stamp)
                    cfg_exp = StrategyConfig(start_date="2025-01-01", allow_long=False, allow_short=True, basket_size=3, use_skew_filter=False)
                    with st.spinner("Generation de l'archive ZIP..."):
                        st.session_state["crypto_export_zip"] = build_export_zip(
                            panel_exp, cfg_exp, study=study, crypto_dir=crypto_data_dir
                        )
                if "crypto_export_zip" in st.session_state:
                    zbytes = st.session_state["crypto_export_zip"]
                    st.download_button(
                        f"Telecharger crypto_momentum_export.zip ({len(zbytes) / 1e6:.1f} Mo)",
                        data=zbytes,
                        file_name="crypto_momentum_export.zip",
                        mime="application/zip",
                        key="dl_export_btn",
                    )

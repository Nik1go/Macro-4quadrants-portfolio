"""
Streamlit Dashboard for Crypto Momentum Trading & Event Study Research.

Covers:
1. STRATÉGIE & ARCHITECTURE : Hypothesis, rules, closed-candle 00:05 UTC pipeline, verified sizing
   (100% single-slot capital, no Kelly sizing in code, no automatic BTC hedge).
2. RECHERCHE : ÉTUDE D'ÉVÉNEMENTS & ÉCONOMÉTRIE :
   - Data & Historical Universe Quality (archived vs USDT-reconstructed vs missing days, plus
     offline/repair partial-candle audit status).
   - Interactive Event Study (core of research): independent filter toggles (including genuine
     Skewness OFF vs 0.0 sign threshold), 00:05 UTC execution price modeling, Long vs Short split,
     1/3/5/10-day net returns vs BTC same-direction and eligible alt basket, and explicit distinction
     between All Observable Events and the 1-Position-Max Portfolio Backtest (including Top-1 / ZEC
     concentration metrics).
   - Filter Ablation (ON vs OFF ceteris paribus, chronological OOS split, overlap-adjusted 95% CIs,
     explicit data-sufficiency verdict) & Readable 2D Parameter Heatmap (common warmup-aligned dates,
     3x3 neighborhood plateau score, trade count & Ex-Top1 dependence).
   - Lead-Lag BTC -> Altcoins (AR vs VAR OOS post-00:05 forecast test, IRF pre-entry h=0 share,
     SVAR Cholesky identification & variable-ordering reversal check).
   - Cointegration Exploration (I(1) log-prices, Engle-Granger & Johansen, BH-FDR / Holm-Bonferroni
     false-positive control, ECM/VECM adjusting leg & half-life, rolling stability, OOS net return).
3. LIVE PIPELINE MONITORING : Live BTC regime, "Heatmap Performance Altcoins" colored strictly by
   return (positive = green, negative = red, zero = grey; missing NaNs excluded, never turned into
   fake zeros), live paper portfolio state, NAV & recent executions.
"""

import glob
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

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
    run_2d_parameter_heatmap,
    run_event_and_portfolio_study,
    run_filter_ablation,
)
from lead_lag_var import run_var_svar_study
from cointegration_study import PLAUSIBLE_PAIRS, run_cointegration_study


COLOR_POS_GREEN = "#00e676"
COLOR_NEG_RED = "#ff4444"
COLOR_ZERO_GREY = "#8890b5"


def return_to_bar_color(val: float, tol: float = 1e-12) -> str:
    """
    Map a numeric percentage return strictly to bar color (Requirement 7):
    - positive (> +tol) -> green
    - negative (< -tol) -> red
    - zero (|val| <= tol) -> grey
    Raises ValueError if `val` is NaN/None so missing data can never silently become grey/zero.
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
    Build clean DataFrame & bar color list for 'Heatmap Performance Altcoins' (Requirement 7):
    - Excludes missing/NaN returns instead of turning them into fake 0.0% values.
    - Colors bars strictly by 3D return sign: positive=green, negative=red, zero=grey.

    Returns:
        `(hm_df, colors, long_candidates, short_candidates, n_missing_excluded)`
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

        # Verify genuine non-missing return (never turn NaN into 0!)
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
                "ALT/BTC > SMA (2j)" if above_2d else ("ALT/BTC < SMA (2j)" if below_2d else "Neutre vs BTC")
            ),
        })

        if above_2d:
            long_candidates.append((usdt_sym, ret_val))
        if below_2d:
            short_candidates.append((usdt_sym, ret_val))

    if not rows:
        return pd.DataFrame(), [], long_candidates, short_candidates, n_missing_excluded

    full_df = pd.DataFrame(rows)
    df_long = full_df[full_df["ALT/BTC > SMA (2d)"]].nlargest(max_per_side, "raw_ret_3d")
    df_short = full_df[full_df["ALT/BTC < SMA (2d)"]].nsmallest(max_per_side, "raw_ret_3d")
    hm_df = pd.concat([df_long, df_short], ignore_index=True)

    # Fallback: if neither trend filter has candidates today, show top/bottom active movers with valid returns
    if hm_df.empty:
        hm_df = pd.concat(
            [full_df.nlargest(max_per_side, "raw_ret_3d"), full_df.nsmallest(max_per_side, "raw_ret_3d")],
            ignore_index=True,
        )

    hm_df = hm_df.drop_duplicates(subset=["Crypto"]).sort_values("raw_ret_3d", ascending=False).reset_index(drop=True)
    colors = [return_to_bar_color(v) for v in hm_df["3D Return (%)"]]
    return hm_df, colors, long_candidates, short_candidates, n_missing_excluded


def _style_map(styler, func, subset):
    """Pandas 2.1+ `.map` with fallback to `.applymap`."""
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
    fig.update_layout(
        title=dict(text=title, font=dict(color="white", size=14)) if title else None,
        plot_bgcolor="#0a0e27",
        paper_bgcolor="#0a0e27",
        font=dict(color="white"),
        height=height,
        margin=dict(l=30, r=25, t=45 if title else 25, b=35),
        legend=dict(bgcolor="rgba(10,14,39,0.8)", bordercolor="#3d4263", font=dict(color="white")),
    )
    fig.update_xaxes(gridcolor="#1e2448", zerolinecolor="#3d4263")
    fig.update_yaxes(gridcolor="#1e2448", zerolinecolor="#3d4263")
    return fig


def _render_data_and_universe_banner(crypto_data_dir: str, univ_quality: dict):
    """Display archived/reconstructed/missing day proportions + 00:05 UTC audit/repair status."""
    repair_report_path = os.path.join(crypto_data_dir, "audit_repair_report.json")
    offline_report_path = os.path.join(crypto_data_dir, "audit_offline_report.json")

    st.markdown("#### Qualité des Données & Couverture de l'Univers Historique")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric(
        "Jours Archivés (Snapshots Live)",
        f"{univ_quality.get('archived_days', 0)} j",
        f"{univ_quality.get('archived_pct', 0.0):.1f}% de la période",
    )
    q2.metric(
        "Jours Reconstruits (Vol. USDT 30j)",
        f"{univ_quality.get('reconstructed_days', 0)} j",
        f"{univ_quality.get('reconstructed_pct', 0.0):.1f}% de la période",
    )
    q3.metric(
        "Jours Manquants",
        f"{univ_quality.get('missing_days', 0)} j",
        f"{univ_quality.get('missing_pct', 0.0):.1f}% de la période",
        delta_color="inverse",
    )
    q4.metric(
        "Fenêtre évaluée (après Warmup)",
        f"{univ_quality.get('effective_eval_start', 'N/A')}",
        f"→ {univ_quality.get('eval_signal_end', 'N/A')} ({univ_quality.get('total_calendar_days', 0)} j)",
    )

    if os.path.exists(repair_report_path):
        try:
            with open(repair_report_path, "r", encoding="utf-8") as f:
                rep = json.load(f)
            tots = rep.get("totals", {})
            n_corr_d = rep.get("corrected_dates_count", 0)
            n_unv_d = rep.get("unverifiable_dates_count", 0)
            n_unv_sus = rep.get("unverifiable_suspect_dates_count", 0)
            st.success(
                f"✅ **Historique réparé via Binance (bougies clôturées)** — "
                f"**{tots.get('corrected', 0)}** lignes corrigées sur **{n_corr_d}** dates distinctes | "
                f"**{tots.get('backfilled', 0)}** lignes comblées | "
                f"**{tots.get('unverifiable', 0)}** lignes invérifiables (paires délistées préservées sur {n_unv_d} dates, "
                f"dont {n_unv_sus} avec signature suspecte)."
            )
            with st.expander("Voir le détail des dates corrigées et invérifiables", expanded=False):
                c_a, c_b = st.columns(2)
                c_a.markdown("**Dates corrigées (bougies partielles 00h05 remplacées par la clôture 23h59) :**")
                c_a.code(", ".join(rep.get("corrected_dates", [])[:60]) or "Aucune")
                c_b.markdown("**Symboles / Dates invérifiables (historique local préservé intact) :**")
                c_b.code(", ".join(rep.get("unverifiable_symbols", [])[:40]) or "Aucun")
        except Exception:
            pass
    elif os.path.exists(offline_report_path):
        try:
            with open(offline_report_path, "r", encoding="utf-8") as f:
                off = json.load(f)
            sus_map = off.get("suspect_dates_usdt_symbol_counts", {})
            heavy_dates = [f"{d} ({cnt} paires)" for d, cnt in sus_map.items() if cnt >= 10]
            if heavy_dates:
                st.warning(
                    f"⚠️ **Audit local des CSV (`audit_offline_report.json`)** : **{len(heavy_dates)} journées** "
                    f"présentent l'empreinte d'une bougie partielle figée à **00h05 UTC** (volume journalier anormalement "
                    f"bas + gap à l'ouverture suivante, ex. {', '.join(heavy_dates[:6])}...). "
                    f"Exécutez `repair_crypto_data.py --mode repair --backup` sur le VPS pour les réparer."
                )
        except Exception:
            pass


def render():
    st.title("Crypto Momentum Trading & Event Study")
    st.markdown(
        "**Étude d'événements, qualité des données 00h05 UTC et tests économétriques du décalage BTC → Altcoins.**"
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
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3) !important;
        }
        div[data-testid="stExpander"] summary {
            background-color: #1e2139 !important;
            color: #00d4ff !important;
            padding: 14px !important;
            font-size: 16px !important;
            font-weight: 700 !important;
        }
        div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
            background-color: #0a0e27 !important;
            padding: 18px !important;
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
            padding: 12px 20px !important;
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

    tab_research, tab_live, tab_strat = st.tabs([
        "RECHERCHE & ÉTUDE D'ÉVÉNEMENTS",
        "LIVE PIPELINE MONITORING",
        "STRATÉGIE & PIPELINE",
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1: RESEARCH — EVENT STUDY, FILTER ABLATION, VAR/SVAR, COINTEGRATION
    # ══════════════════════════════════════════════════════════════════════════
    with tab_research:
        if not os.path.exists(alt_usdt_dir) or not os.path.exists(os.path.join(alt_usdt_dir, "BTCUSDT.csv")):
            st.warning("⚠️ Données CSV introuvables dans `data/crypto/ALT_USDT`. Synchronisez les CSV depuis le VPS.")
        else:
            panel = _cached_market_panel(crypto_data_dir, _get_dir_stamp(crypto_data_dir))
            min_panel_dt = panel.dates[0].strftime("%Y-%m-%d")
            max_panel_dt = panel.dates[-1].strftime("%Y-%m-%d")

            with st.expander("⚙️ Paramètres, Filtres Activables/Désactivables & Convention d'Entrée 00h05 UTC", expanded=True):
                r1c1, r1c2, r1c3, r1c4 = st.columns(4)
                start_date_in = r1c1.selectbox(
                    "Début de l'étude (Warmup pré-chargé avant)",
                    options=["2025-01-01", "2024-01-01", "2023-01-01", "2026-01-01", "2022-01-01"],
                    index=0,
                    help="Les données antérieures à cette date sont automatiquement chargées pour initialiser SMA 20 comme SMA 120 sur les MÊMES dates.",
                )
                top_n_in = r1c2.number_input("Taille Univers Top-N (Vol. USDT)", min_value=5, max_value=80, value=20, step=5)
                archived_only_in = r1c3.checkbox(
                    "Jours archivés uniquement",
                    value=False,
                    help="Restreint l'étude aux seules journées disposant d'un snapshot réel dans daily_universe.json.",
                )
                exec_mode_label = r1c4.selectbox(
                    "Prix d'entrée à 00h05 UTC (DAG)",
                    options=[
                        "Diffusion 5 min (√(5/1440) excursion adverse)",
                        "Pénalité fixe +5 bps vs Open 00h00",
                        "Open 00h00 exact (approximation sans délai)",
                    ],
                    index=0,
                    help="Le DAG décide à 00h05 UTC après clôture de J-1. Par défaut, on n'attribue PAS gratuitement l'Open de 00h00 : on pénalise de √(5/1440) ≈ 5,89% de l'excursion adverse du jour.",
                )
                exec_mode_map = {
                    "Diffusion 5 min (√(5/1440) excursion adverse)": "diffusive_5m",
                    "Pénalité fixe +5 bps vs Open 00h00": "fixed_delay_bps",
                    "Open 00h00 exact (approximation sans délai)": "open_00h00",
                }
                exec_delay_mode = exec_mode_map[exec_mode_label]

                st.markdown("##### 1. Activation indépendante des 7 filtres d'entrée")
                f1, f2, f3, f4 = st.columns(4)
                use_skew = f1.checkbox("1. Skewness BTC", value=True, help="Décoché = filtre réellement supprimé (contrairement à un seuil 0.0 qui filtre encore selon le signe).")
                use_vol = f2.checkbox("2. Volume BTC > SMA", value=True)
                use_move = f3.checkbox("3. Amplitude mouv. BTC", value=True)
                use_btc_tr = f4.checkbox("4. Tendance BTC vs SMA", value=True)

                f5, f6, f7, f8 = st.columns(4)
                use_alt_tr = f5.checkbox("5. Tendance relative ALT/BTC", value=True)
                use_conf = f6.checkbox("6. Confirmation multi-jours", value=True)
                use_rank = f7.checkbox("7. Classement momentum Alts", value=True)
                fees_bps_in = f8.number_input("Frais aller (bps)", min_value=0.0, max_value=50.0, value=6.0, step=1.0)

                st.markdown("##### 2. Fenêtres de calcul, seuils & paramètres de sortie (Portefeuille 1-slot)")
                p1, p2, p3, p4, p5, p6 = st.columns(6)
                sma_in = p1.number_input("SMA Tendance (j)", min_value=10, max_value=200, value=50, step=10)
                lb_in = p2.number_input("Lookback Méd/Std (j)", min_value=20, max_value=600, value=120, step=20)
                btc_w_in = p3.number_input("Fenêtre mouv. BTC (j)", min_value=1, max_value=20, value=5, step=1)
                std_in = p4.number_input("Seuil Amplitude (×σ)", min_value=0.0, max_value=3.0, value=0.5, step=0.1)
                skew_w_in = p5.number_input("Fenêtre Skewness (j)", min_value=20, max_value=360, value=120, step=20, disabled=not use_skew)
                skew_th_in = p6.number_input(
                    "Seuil |Skewness|",
                    min_value=0.0,
                    max_value=1.5,
                    value=0.15,
                    step=0.05,
                    disabled=not use_skew,
                    help="Attention : si activé avec seuil = 0.0, exige Skew > 0 en Long et Skew < 0 en Short. Décochez '1. Skewness BTC' pour retirer complètement le filtre.",
                )

                e1, e2, e3, e4, e5, e6 = st.columns(6)
                conf_d_in = e1.number_input("Jours confirmation", min_value=1, max_value=7, value=2, step=1, disabled=not use_conf)
                rank_w_in = e2.number_input("Fenêtre rank Alt (j)", min_value=1, max_value=15, value=3, step=1, disabled=not use_rank)
                vol_w_in = e3.number_input("SMA Volume BTC (j)", min_value=5, max_value=60, value=20, step=5, disabled=not use_vol)
                atr_m_in = e4.number_input("Stop ATR (×ATR14)", min_value=0.5, max_value=6.0, value=2.0, step=0.5)
                streak_in = e5.number_input("Stop Sous-perf Panier (j)", min_value=1, max_value=10, value=3, step=1)
                slip_bps_in = e6.number_input("Slippage aller (bps)", min_value=0.0, max_value=50.0, value=10.0, step=1.0)

            cfg = StrategyConfig(
                start_date=start_date_in,
                top_n=int(top_n_in),
                archived_only=bool(archived_only_in),
                use_skew_filter=bool(use_skew),
                use_vol_filter=bool(use_vol),
                use_btc_move_filter=bool(use_move),
                use_btc_trend_filter=bool(use_btc_tr),
                use_alt_btc_filter=bool(use_alt_tr),
                use_confirm_days=bool(use_conf),
                use_alt_ranking=bool(use_rank),
                sma_period=int(sma_in),
                roll_lookback=int(lb_in),
                skew_window=int(skew_w_in),
                skew_thresh=float(skew_th_in),
                btc_ret_window=int(btc_w_in),
                std_mult=float(std_in),
                vol_window=int(vol_w_in),
                btc_confirm_days=int(conf_d_in),
                alt_btc_confirm_days=int(conf_d_in),
                alt_rank_window=int(rank_w_in),
                atr_mult=float(atr_m_in),
                streak_limit=int(streak_in),
                fees_bps=float(fees_bps_in),
                slippage_bps=float(slip_bps_in),
                exec_delay_mode=exec_delay_mode,
            )

            study = run_event_and_portfolio_study(panel, cfg, horizons=HORIZONS_DEFAULT)
            _render_data_and_universe_banner(crypto_data_dir, study["universe_quality"])
            st.caption(
                f"📊 Panel local chargé : **{len(panel.usdt_close.columns)}** paires USDT ({min_panel_dt} → {max_panel_dt}). "
                f"Sizing vérifié dans le moteur : **100 % du capital sur 1 seule position à la fois** (aucun dimensionnement de Kelly dans le code, aucun hedge BTC automatique)."
            )
            st.markdown("---")

            with st.expander("📦 Export des données (ZIP de tables plates) & aperçu de l'univers Top-N", expanded=False):
                st.markdown(
                    "Génère un ZIP (prix, univers point-in-time, snapshots bruts, événements, trades, ablation, rapport de réparation) "
                    "à télécharger puis analyser en local. Les actifs délistés ou sortis du top y restent."
                )
                if st.button("Préparer l'export ZIP", key="prep_export_btn"):
                    from export_bundle import build_export_zip
                    with st.spinner("Construction du ZIP..."):
                        abl_exp, _ = run_filter_ablation(panel, cfg, target_horizon=5)
                        st.session_state["crypto_export_zip"] = build_export_zip(
                            panel, cfg, study=study, ablation_df=abl_exp, crypto_dir=crypto_data_dir
                        )
                if "crypto_export_zip" in st.session_state:
                    zbytes = st.session_state["crypto_export_zip"]
                    st.download_button(
                        f"⬇️ Télécharger crypto_momentum_export.zip ({len(zbytes) / 1e6:.1f} Mo)",
                        data=zbytes,
                        file_name="crypto_momentum_export.zip",
                        mime="application/zip",
                        key="dl_export_btn",
                    )

                from export_bundle import build_universe_table
                view_dates = panel.dates[panel.dates >= pd.Timestamp(start_date_in)]
                if len(view_dates) > 0:
                    pick = st.select_slider(
                        "Date du classement affiché",
                        options=[d.strftime("%Y-%m-%d") for d in view_dates[::7]],
                        value=view_dates[::7][-1].strftime("%Y-%m-%d"),
                        key="univ_view_date",
                    )
                    sub_start = (pd.Timestamp(pick) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                    ut = build_universe_table(panel, top_n=int(top_n_in), start_date=pick)
                    ut = ut[ut["date"] == pick]
                    if ut.empty:
                        st.info("Aucun univers disponible à cette date.")
                    else:
                        st.caption(f"Source : **{ut['source'].iloc[0]}** (archived = snapshot live, reconstructed = volume USDT 30j)")
                        st.dataframe(ut[["rank", "symbol", "rolling30d_quote_vol_usdt"]], use_container_width=True, hide_index=True)

            sub_mode = st.radio(
                "Module de recherche :",
                options=[
                    "1. Étude d'Événements vs Portefeuille",
                    "2. Apport des Filtres & Heatmap",
                    "3. Décalage BTC → Alts (VAR / SVAR)",
                    "4. Cointégration (ECM / VECM)",
                ],
                horizontal=True,
                key="research_sub_mode",
            )

            # ──────────────────────────────────────────────────────────────────
            # SUB-TAB 1: EVENT STUDY (CORE) VS 1-SLOT PORTFOLIO
            # ──────────────────────────────────────────────────────────────────
            if sub_mode == "1. Étude d'Événements vs Portefeuille":
                events_df = study["events_df"]
                trades_df = study["trades_df"]
                pstats = study["portfolio_stats"]
                ev_sum = study["event_summary"]

                if exec_delay_mode == "open_00h00":
                    st.warning(
                        "⚠️ **Approximation active (`Open 00h00`)** : vous attribuez aux trades le prix d'ouverture de 00h00 UTC "
                        "alors que le DAG décide à **00h05 UTC**. Passez sur *Diffusion 5 min* pour inclure l'excursion adverse de 5 minutes."
                    )
                else:
                    med_pen = float(events_df["delay_00h05_penalty_bps"].median()) if not events_df.empty else 0.0
                    st.info(
                        f"⏱️ **Modélisation réaliste de l'entrée à 00h05 UTC (`{exec_delay_mode}`)** : le signal n'est observable qu'après "
                        f"clôture de la bougie J-1 (00h00 UTC) et exécution du DAG à **00h05 UTC**. L'entrée intègre une pénalité "
                        f"d'excursion adverse médiane de **{med_pen:.1f} bps** par rapport à l'Open 00h00, en plus de "
                        f"**{2.0 * (cfg.fees_bps + cfg.slippage_bps):.0f} bps** aller-retour de frais + slippage."
                    )

                col_ev_box, col_pf_box = st.columns(2)
                with col_ev_box:
                    n_ev = len(events_df)
                    n_ev_l = int((events_df["side"] == "long").sum()) if not events_df.empty else 0
                    n_ev_s = int((events_df["side"] == "short").sum()) if not events_df.empty else 0
                    st.markdown("#### 🎯 Mesure de TOUS les Événements (Sans contrainte 1-slot)")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Événements totaux", n_ev)
                    m2.metric("Événements LONG", n_ev_l)
                    m3.metric("Événements SHORT", n_ev_s)
                    st.caption(
                        "Évalue chaque date où les conditions d'entrée sont réunies à 00h05 UTC, même si le portefeuille était déjà en position."
                    )

                with col_pf_box:
                    st.markdown("#### 💼 Backtest Portefeuille (1 position max à 100 % capital)")
                    pm1, pm2, pm3, pm4 = st.columns(4)
                    pm1.metric("Trades pris", f"{pstats.get('n_trades', 0)} / {len(events_df)}")
                    pm2.metric("Rendement Net", f"{pstats.get('tot_ret_pct', 0.0):+.2f}%")
                    pm3.metric(
                        "Hors Meilleur Trade",
                        f"{pstats.get('ex_top1_tot_ret_pct', 0.0):+.2f}%",
                        help="Rendement cumulé du portefeuille si l'on retire l'unique meilleur trade (mesure de dépendance aux outliers type ZEC).",
                    )
                    pm4.metric("Sharpe / Max DD", f"{pstats.get('sharpe', 0.0):.2f} / -{pstats.get('max_dd_pct', 0.0):.1f}%")
                    st.caption(
                        f"Meilleur trade individuel : **{pstats.get('top1_trade_ret_pct', 0.0):+.2f}%** "
                        f"(concentre **{pstats.get('top1_pnl_share_pct', 0.0):.1f}%** des gains bruts positifs)."
                    )

                if events_df.empty:
                    st.warning("Aucun événement détecté sur cette période avec la combinaison actuelle de filtres.")
                else:
                    st.markdown("---")
                    st.markdown("#### Comparaison multi-horizons (1, 3, 5, 10 jours) : Alt sélectionné vs BTC même sens vs Panier éligible")
                    st.markdown(
                        "*Rendements **nets de frais, slippage et délai 00h05**, orientés dans le sens du signal (+ = gain pour un Long comme pour un Short). "
                        "Les intervalles de confiance à 95 % (`IC 95%`) sont calculés par **bootstrap par grappes non chevauchantes** (`N_eff` épisodes indépendants).* "
                    )

                    hz_tabs = st.tabs(["🟢 Événements LONG uniquement", "🔴 Événements SHORT uniquement", "🔵 Tous Événements confondus"])
                    for bucket_key, htab in zip(["long", "short", "all"], hz_tabs):
                        with htab:
                            bdf = pd.DataFrame(ev_sum.get(bucket_key, []))
                            if bdf.empty or bdf["n_events"].sum() == 0:
                                st.info("Aucun événement dans cette catégorie.")
                            else:
                                disp_b = bdf.rename(columns={
                                    "horizon_days": "Horizon (j)",
                                    "n_events": "N événements",
                                    "n_eff_episodes": "N_eff épisodes indép.",
                                    "alt_median_net_pct": "Médiane Alt Net (%)",
                                    "alt_mean_net_pct": "Moyenne Alt Net (%)",
                                    "alt_ci95_low": "IC95% Bas (%)",
                                    "alt_ci95_high": "IC95% Haut (%)",
                                    "win_rate_pct": "Taux gain > 0 (%)",
                                    "btc_same_dir_median_pct": "Médiane BTC même sens (%)",
                                    "basket_median_pct": "Médiane Panier Alts (%)",
                                    "excess_vs_btc_median_pct": "Alpha médian vs BTC (pts)",
                                    "excess_vs_basket_median_pct": "Alpha médian vs Panier (pts)",
                                })
                                show_cols = [
                                    "Horizon (j)", "N événements", "N_eff épisodes indép.",
                                    "Médiane Alt Net (%)", "IC95% Bas (%)", "IC95% Haut (%)",
                                    "Médiane BTC même sens (%)", "Médiane Panier Alts (%)",
                                    "Alpha médian vs BTC (pts)", "Alpha médian vs Panier (pts)",
                                    "Taux gain > 0 (%)",
                                ]
                                styled_b = _style_map(
                                    disp_b[show_cols].style,
                                    _color_signed_cell,
                                    [
                                        "Médiane Alt Net (%)", "Médiane BTC même sens (%)",
                                        "Médiane Panier Alts (%)", "Alpha médian vs BTC (pts)",
                                        "Alpha médian vs Panier (pts)",
                                    ],
                                )
                                st.dataframe(styled_b, use_container_width=True, hide_index=True)

                                fig_h = go.Figure()
                                x_lbls = [f"J+{int(h)}" for h in bdf["horizon_days"]]
                                fig_h.add_trace(go.Bar(
                                    name="Alt sélectionné (Médiane nette)",
                                    x=x_lbls,
                                    y=bdf["alt_median_net_pct"],
                                    marker_color="#00d4ff",
                                ))
                                fig_h.add_trace(go.Bar(
                                    name="BTC même sens (Médiane nette)",
                                    x=x_lbls,
                                    y=bdf["btc_same_dir_median_pct"],
                                    marker_color="#f7931a",
                                ))
                                fig_h.add_trace(go.Bar(
                                    name="Panier Alts éligibles (Médiane nette)",
                                    x=x_lbls,
                                    y=bdf["basket_median_pct"],
                                    marker_color="#9c88ff",
                                ))
                                fig_h.update_layout(barmode="group")
                                fig_h.add_hline(y=0, line_dash="dash", line_color="#8890b5")
                                _dark_plotly_layout(fig_h, "Comparaison des rendements médians nets post-entrée 00h05 (%)", height=340)
                                st.plotly_chart(fig_h, use_container_width=True)

                    st.markdown("---")
                    st.markdown("#### Chronologie détaillée de chaque événement (Mouvement BTC → Signal 00h05 → Trajectoire Alt)")
                    ev_disp_cols = [
                        "event_id", "side", "btc_move_start", "signal_candle_date", "observable_at_utc",
                        "universe_source", "selected_symbol", "n_eligible_alts", "btc_move_pct",
                        "open_00h00_price", "modeled_00h05_entry", "delay_00h05_penalty_bps",
                        "alt_net_1d_pct", "alt_net_3d_pct", "alt_net_5d_pct", "alt_net_10d_pct",
                        "excess_vs_btc_5d_pct", "excess_vs_basket_5d_pct",
                        "took_in_portfolio", "portfolio_trade_net_pct", "portfolio_exit_reason",
                    ]
                    ev_view = events_df[[c for c in ev_disp_cols if c in events_df.columns]].copy()
                    styled_ev = _style_map(
                        ev_view.style,
                        _color_signed_cell,
                        [
                            "alt_net_1d_pct", "alt_net_3d_pct", "alt_net_5d_pct", "alt_net_10d_pct",
                            "excess_vs_btc_5d_pct", "excess_vs_basket_5d_pct", "portfolio_trade_net_pct",
                        ],
                    )
                    st.dataframe(styled_ev, use_container_width=True, hide_index=True)

                    if not study["equity_df"].empty:
                        st.markdown("#### Courbe d'Équité du Portefeuille 1-Slot vs Buy & Hold BTC")
                        eq_df = study["equity_df"]
                        fig_eq = go.Figure()
                        fig_eq.add_trace(go.Scatter(
                            x=eq_df.index, y=eq_df["Momentum_Equity"],
                            mode="lines", name="Portefeuille Momentum (1-slot, 00h05 net)",
                            line=dict(color=COLOR_POS_GREEN, width=2.2),
                        ))
                        fig_eq.add_trace(go.Scatter(
                            x=eq_df.index, y=eq_df["Buy_and_Hold_BTC"],
                            mode="lines", name="Buy & Hold BTC",
                            line=dict(color="#f7931a", width=1.8, dash="dot"),
                        ))
                        _dark_plotly_layout(fig_eq, "Évolution comparée d'un capital de 10 000 USDT", height=360)
                        st.plotly_chart(fig_eq, use_container_width=True)

                    if not trades_df.empty:
                        with st.expander(f"Voir les {len(trades_df)} trades exécutés par le Portefeuille 1-Slot", expanded=False):
                            styled_tr = _style_map(
                                trades_df.style, _color_signed_cell, ["net_return_pct", "btc_same_dir_net_pct", "pnl_usd"]
                            )
                            st.dataframe(styled_tr, use_container_width=True, hide_index=True)

            # ──────────────────────────────────────────────────────────────────
            # SUB-TAB 2: FILTER ABLATION & READABLE PARAMETER HEATMAP
            # ──────────────────────────────────────────────────────────────────
            elif sub_mode == "2. Apport des Filtres & Heatmap":
                st.markdown("#### Apport marginal de chaque filtre (« Activé vs Désactivé », tous les autres réglages identiques)")
                abl_h = st.selectbox("Horizon cible d'évaluation des événements (jours)", options=[1, 3, 5, 10], index=2, key="abl_h_sel")
                abl_df, abl_meta = run_filter_ablation(panel, cfg, target_horizon=int(abl_h), oos_fraction=0.30)

                if abl_df.empty:
                    st.warning("Période trop courte pour exécuter l'analyse d'ablation.")
                else:
                    st.caption(
                        f"Période commune : **{abl_meta['eval_start']} → {abl_meta['eval_end']}** | "
                        f"Coupure chronologique **Hors Échantillon (OOS 30 %)** à partir du **{abl_meta['oos_split_date']}**. "
                        f"L'incertitude (`IC 95%`) utilise un bootstrap par blocs calendaires corrigeant le chevauchement des fenêtres de {abl_h} jours."
                    )
                    styled_abl = _style_map(
                        abl_df.style,
                        _color_signed_cell,
                        [
                            f"Médiane nette {abl_h}j ON (%)",
                            f"Médiane nette {abl_h}j OFF (%)",
                            "Gain médian ON - OFF (pts)",
                            f"Alpha vs Panier {abl_h}j ON (%)",
                            f"OOS Médiane {abl_h}j ON (%)",
                        ],
                    )
                    st.dataframe(styled_abl, use_container_width=True, hide_index=True)

                    n_undecidable = int(
                        abl_df["Diagnostic statistique"].str.contains("insuffisantes|Non départageable", case=False, na=False).sum()
                    )
                    if n_undecidable > 0:
                        st.info(
                            f"📌 **Constat statistique** : sur **{n_undecidable} / {len(abl_df)}** filtres, l'intervalle de confiance "
                            f"à 95 % corrigé du chevauchement couvre zéro (ou le nombre d'épisodes indépendants `N_eff` est trop faible). "
                            f"Les données actuelles ne permettent pas d'affirmer que ces filtres apportent un avantage robuste hors échantillon."
                        )

                st.markdown("---")
                st.markdown("#### Heatmap 2D Lisible : Zones de stabilité, nombre de trades et dépendance au meilleur trade")
                st.markdown(
                    "*Contrairement à l'ancien backtest où `SMA 120` perdait ses 120 premiers jours faute de pré-chargement (ce qui produisait "
                    "**+164,76 % sur 4 trades** dominés par **+105,47 % sur ZEC** en sautant les pertes du début d'année), **toutes les cellules ci-dessous "
                    "sont évaluées exactement sur les mêmes dates** après pré-chargement complet du warmup.*"
                )

                hm_c1, hm_c2 = st.columns([2, 1])
                hm_metric = hm_c1.selectbox(
                    "Métrique colorée sur la Heatmap",
                    options=[
                        "Plateau Voisinage 3x3 (%)",
                        "Total Return (%)",
                        "Ex-Top1 Return (%)",
                        f"Event Median {int(abl_h)}d (%)",
                        "Sharpe Ratio",
                    ],
                    index=0,
                    help="'Plateau Voisinage 3x3 (%)' affiche la médiane des réglages voisins : une zone verte indique un vrai plateau robuste et non un pic isolé. 'Ex-Top1 Return (%)' retire le meilleur trade.",
                )
                sma_grid_vals = [20, 30, 50, 80, 120]
                lb_grid_vals = [30, 60, 120, 180, 240]

                grid2d_df, grid_meta = run_2d_parameter_heatmap(
                    panel,
                    cfg,
                    param_y="sma_period",
                    values_y=sma_grid_vals,
                    param_x="roll_lookback",
                    values_x=lb_grid_vals,
                    target_horizon=int(abl_h),
                )
                hm_c2.metric(
                    "Jours communs évalués",
                    f"{grid_meta.get('n_common_eval_days', 0)} j",
                    f"{grid_meta.get('common_eval_start', '')} → {grid_meta.get('common_eval_end', '')}",
                )

                if not grid2d_df.empty:
                    piv_val = grid2d_df.pivot(index="sma_period", columns="roll_lookback", values=hm_metric)
                    piv_tr = grid2d_df.pivot(index="sma_period", columns="roll_lookback", values="n_trades")
                    piv_ev = grid2d_df.pivot(index="sma_period", columns="roll_lookback", values="n_events")
                    piv_ex1 = grid2d_df.pivot(index="sma_period", columns="roll_lookback", values="Ex-Top1 Return (%)")
                    piv_tot = grid2d_df.pivot(index="sma_period", columns="roll_lookback", values="Total Return (%)")

                    text_matrix = []
                    hover_matrix = []
                    for r_sma in piv_val.index:
                        t_row = []
                        h_row = []
                        for c_lb in piv_val.columns:
                            v = float(piv_val.loc[r_sma, c_lb])
                            nt = int(piv_tr.loc[r_sma, c_lb])
                            ne = int(piv_ev.loc[r_sma, c_lb])
                            ex1 = float(piv_ex1.loc[r_sma, c_lb])
                            tot = float(piv_tot.loc[r_sma, c_lb])
                            t_row.append(f"<b>{v:+.1f}</b><br>{nt}T / {ne}E<br>ExTop1: {ex1:+.0f}%")
                            h_row.append(
                                f"SMA={r_sma} | Lookback={c_lb}<br>"
                                f"{hm_metric}: {v:+.2f}<br>"
                                f"Total Return: {tot:+.2f}%<br>"
                                f"Hors Meilleur Trade (Ex-Top1): {ex1:+.2f}%<br>"
                                f"Trades portefeuille: {nt} | Événements: {ne}"
                            )
                        text_matrix.append(t_row)
                        hover_matrix.append(h_row)

                    fig_hm2d = go.Figure(data=go.Heatmap(
                        z=piv_val.values,
                        x=[f"LB {c}j" for c in piv_val.columns],
                        y=[f"SMA {r}j" for r in piv_val.index],
                        colorscale="RdYlGn",
                        zmid=0.0,
                        text=text_matrix,
                        texttemplate="%{text}",
                        textfont=dict(size=11, color="white"),
                        hovertext=hover_matrix,
                        hoverinfo="text",
                        xgap=3,
                        ygap=3,
                        colorbar=dict(title=dict(text=hm_metric, font=dict(color="white")), tickfont=dict(color="white")),
                    ))
                    _dark_plotly_layout(
                        fig_hm2d,
                        f"{hm_metric} — Chaque cellule indique : Valeur | Trades (T) / Événements (E) | Rdt hors meilleur trade (ExTop1)",
                        height=460,
                    )
                    st.plotly_chart(fig_hm2d, use_container_width=True)

            # ──────────────────────────────────────────────────────────────────
            # SUB-TAB 3: LEAD-LAG BTC -> ALTCOINS (VAR / SVAR)
            # ──────────────────────────────────────────────────────────────────
            elif sub_mode == "3. Décalage BTC → Alts (VAR / SVAR)":
                st.markdown("#### Étude du décalage BTC → Altcoins (AR univarié vs VAR / SVAR bivarié)")
                vc1, vc2, vc3, vc4 = st.columns(4)
                avail_alts = ["DYNAMIC_BASKET"] + [
                    s for s in ["ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "ZECUSDT"]
                    if s in panel.usdt_close.columns
                ]
                var_target = vc1.selectbox(
                    "Cible à prévoir après 00h05 UTC",
                    options=avail_alts,
                    index=0,
                    format_func=lambda x: "Panier Dynamique Top-N Alts (équipondéré)" if x == "DYNAMIC_BASKET" else x,
                )
                var_start = vc2.selectbox("Début échantillon VAR", options=["2023-01-01", "2022-01-01", "2024-01-01", "2025-01-01"], index=0)
                var_maxlags = vc3.number_input("Retards max testés (BIC)", min_value=1, max_value=10, value=5, step=1)
                var_mask_anom = vc4.checkbox("Exclure jours suspects 00h05", value=True, help="Masque les journées présentant une bougie partielle figée à 00h05 UTC pour éviter toute autocorrélation artificielle.")

                try:
                    vres = run_var_svar_study(
                        panel=panel,
                        target=var_target,
                        start_date=var_start,
                        top_n=int(top_n_in),
                        max_lags=int(var_maxlags),
                        fees_bps=float(fees_bps_in),
                        slippage_bps=float(slip_bps_in),
                        exclude_suspect_partial_days=bool(var_mask_anom),
                    )
                    oos_m = vres["oos_metrics"]
                    svar_d = vres["svar_diagnostics"]

                    if oos_m["oos_significantly_better"]:
                        st.success(f"📈 **Conclusion VAR/SVAR** : {vres['conclusion']}")
                    else:
                        st.warning(f"📌 **Conclusion VAR/SVAR** : {vres['conclusion']}")

                    vk1, vk2, vk3, vk4 = st.columns(4)
                    vk1.metric(
                        f"R² OOS (VAR({vres['lag_order']}) vs AR({vres['lag_order']}))",
                        f"{oos_m['r2_oos_vs_ar_pct']:+.3f}%",
                        f"DM p = {oos_m['dm_pvalue']:.3f}" if pd.notna(oos_m["dm_pvalue"]) else "DM N/A",
                    )
                    vk2.metric(
                        "Part déjà réalisée AVANT 00h05 (h=0)",
                        f"{svar_d['pre_entry_abs_share_pct']:.1f}%",
                        f"Choc 1σ BTC → {svar_d['h0_move_pct_1sd_shock']:+.2f}% le jour J",
                    )
                    vk3.metric(
                        "Réaction cumulée APRÈS 00h05 (J+1..J+10)",
                        f"{svar_d['cum_delayed_1_to_H_pct']:+.2f}%",
                        f"Pic différé à J+{svar_d['peak_delayed_horizon_days']} ({svar_d['peak_delayed_response_pct']:+.2f}%)",
                    )
                    vk4.metric(
                        "Stratégie VAR OOS nette de coûts",
                        f"{oos_m['cum_net_oos_return_pct']:+.2f}%",
                        f"{oos_m['n_active_oos_trades']} jours tradés (depuis {vres['oos_split_date']})",
                    )

                    irf_df = vres["irf_table"]
                    fig_irf = go.Figure()
                    bar_cols = ["#ff9f43"] + ["#00d4ff"] * (len(irf_df) - 1)
                    fig_irf.add_trace(go.Bar(
                        x=[f"h={h} (Avant 00h05)" if h == 0 else f"J+{h}" for h in irf_df["horizon_days"]],
                        y=irf_df["alt_resp_order_BTC_first_pct"],
                        name="SVAR Ordre [BTC → ALT] (Cholesky)",
                        marker_color=bar_cols,
                    ))
                    fig_irf.add_trace(go.Scatter(
                        x=[f"h={h} (Avant 00h05)" if h == 0 else f"J+{h}" for h in irf_df["horizon_days"]],
                        y=irf_df["alt_resp_order_ALT_first_pct"],
                        mode="lines+markers",
                        name="SVAR Ordre inversé [ALT → BTC]",
                        line=dict(color="#ff6b81", width=2, dash="dash"),
                    ))
                    fig_irf.add_trace(go.Scatter(
                        x=[f"h={h} (Avant 00h05)" if h == 0 else f"J+{h}" for h in irf_df["horizon_days"]],
                        y=irf_df["alt_resp_ci95_high_pct"],
                        mode="lines",
                        line=dict(width=0),
                        showlegend=False,
                    ))
                    fig_irf.add_trace(go.Scatter(
                        x=[f"h={h} (Avant 00h05)" if h == 0 else f"J+{h}" for h in irf_df["horizon_days"]],
                        y=irf_df["alt_resp_ci95_low_pct"],
                        mode="lines",
                        fill="tonexty",
                        fillcolor="rgba(0, 212, 255, 0.14)",
                        line=dict(width=0),
                        name="IC 95% [BTC → ALT]",
                    ))
                    fig_irf.add_hline(y=0, line_dash="dash", line_color="#8890b5")
                    _dark_plotly_layout(
                        fig_irf,
                        "Réponse impulsionnelle structurelle (SVAR) d'un choc BTC de +1σ : Jour J (orange, avant entrée) vs J+1..J+10 (bleu, tradable)",
                        height=400,
                    )
                    st.plotly_chart(fig_irf, use_container_width=True)

                    st.info(
                        f"**Identification SVAR & Sensibilité à l'ordre des variables** :\n"
                        f"- **Hypothèse de Cholesky `[BTC, ALT]`** : la matrice d'impact contemporain est triangulaire inférieure — on suppose que le BTC "
                        f"ne réagit pas dans la même journée aux chocs idiosyncratiques d'un altcoin, tandis que l'altcoin réagit instantanément au choc BTC "
                        f"($\\beta_0 = {svar_d['contemp_beta_alt_on_btc']:.2f}$).\n"
                        f"- **Inversion de l'ordre `[ALT, BTC]`** : la corrélation contemporaine des résidus journaliers est très forte "
                        f"($\\rho = {svar_d['residual_corr_contemp']:.2f}$). Quand on inverse l'ordre, la réponse contemporaine à $h=0$ tombe par construction à **0 %** "
                        f"(écart maximal de **{svar_d['max_ordering_diff_pct']:.2f} pts** entre les deux ordres).\n"
                        f"- **Limite des données journalières** : deux mouvements survenus le même jour calendaire (entre 00h00 et 23h59 UTC) sont agrégés dans "
                        f"la même barre quotidienne ; **des bougies journalières ne permettent pas de départager économétriquement l'ordre intra-journalier** "
                        f"sans données horaires ou 5 minutes."
                    )

                    with st.expander("Voir le tableau IRF complet et les diagnostics ADF / Granger", expanded=False):
                        st.markdown(
                            f"- **Stationnarité ADF** : `r_btc` p = `{vres['stationarity']['btc_adf_pvalue']:.4e}`, "
                            f"`r_alt` p = `{vres['stationarity']['alt_adf_pvalue']:.4e}` | "
                            f"**Causalité de Granger (Train, BTC → ALT)** : F = `{vres['granger_btc_to_alt_f']}`, p = `{vres['granger_btc_to_alt_pvalue']:.4f}`\n"
                            f"- **RMSE Hors Échantillon post-00h05** : AR({vres['lag_order']}) = `{oos_m['rmse_ar_pct']:.3f}%` vs "
                            f"VAR({vres['lag_order']}) = `{oos_m['rmse_var_pct']:.3f}%` | Hit-rate AR = `{oos_m['hit_rate_ar_pct']}%` vs VAR = `{oos_m['hit_rate_var_pct']}%`."
                        )
                        st.dataframe(irf_df, use_container_width=True, hide_index=True)
                except Exception as e:
                    st.error(f"Impossible d'exécuter l'étude VAR/SVAR sur cette sélection : {e}")

            # ──────────────────────────────────────────────────────────────────
            # SUB-TAB 4: COINTEGRATION & ECM / VECM SIGNAL EXPLORATION
            # ──────────────────────────────────────────────────────────────────
            elif sub_mode == "4. Cointégration (ECM / VECM)":
                st.markdown("#### Exploration de la Cointégration & Modèle à Correction d'Erreur (ECM / VECM)")
                cc1, cc2, cc3 = st.columns(3)
                coint_start = cc1.selectbox("Début d'analyse des log-prix", options=["2023-01-01", "2022-01-01", "2024-01-01"], index=0)
                coint_z_in = cc2.number_input("Seuil d'entrée OOS |Z-score|", min_value=1.0, max_value=3.0, value=1.5, step=0.25)
                coint_train_frac = cc3.slider("Part échantillon d'estimation (Train)", min_value=0.50, max_value=0.80, value=0.70, step=0.05)

                cres = run_cointegration_study(
                    panel=panel,
                    pairs=PLAUSIBLE_PAIRS,
                    start_date=coint_start,
                    train_fraction=float(coint_train_frac),
                    z_entry=float(coint_z_in),
                    fees_bps=float(fees_bps_in),
                    slippage_bps=float(slip_bps_in),
                )
                mt = cres["multiple_testing"]

                if mt.get("robust_oos_survivors"):
                    st.success(f"✅ {cres['conclusion']}")
                else:
                    st.warning(f"📌 {cres['conclusion']}")

                ck1, ck2, ck3, ck4 = st.columns(4)
                ck1.metric("Paires plausibles testées", mt.get("n_tested", 0), f"{mt.get('expected_false_positives_5pct', 0)} faux positif attendu à 5%")
                ck2.metric("Engle-Granger brut (p < 5%)", mt.get("n_raw_eg_5pct", 0))
                ck3.metric("Survivantes FDR / Holm (5%)", f"{mt.get('n_fdr_5pct', 0)} / {mt.get('n_holm_5pct', 0)}")
                ck4.metric("Signaux robustes OOS nets", len(mt.get("robust_oos_survivors", [])))

                if not cres["summary_df"].empty:
                    styled_c = _style_map(
                        cres["summary_df"].style,
                        _color_signed_cell,
                        ["Rdt Net OOS après coûts (%)", "Sharpe OOS"],
                    )
                    st.dataframe(styled_c, use_container_width=True, hide_index=True)

                    pair_names = list(cres["details_by_pair"].keys())
                    sel_pair = st.selectbox("Inspecter la stabilité glissante et l'écart OOS d'une paire", options=pair_names, index=0)
                    pdet = cres["details_by_pair"][sel_pair]

                    pc1, pc2 = st.columns(2)
                    with pc1:
                        rdf = pdet["rolling_df"]
                        if not rdf.empty:
                            fig_rp = go.Figure()
                            fig_rp.add_trace(go.Scatter(
                                x=rdf["date"], y=rdf["eg_pvalue"],
                                mode="lines+markers", name="p-value Engle-Granger glissante (180j)",
                                line=dict(color="#00d4ff", width=2),
                            ))
                            fig_rp.add_hline(y=0.05, line_dash="dash", line_color=COLOR_POS_GREEN, annotation_text="Seuil 5%")
                            _dark_plotly_layout(fig_rp, f"Stabilité temporelle de la cointégration — {sel_pair}", height=320)
                            st.plotly_chart(fig_rp, use_container_width=True)
                    with pc2:
                        sdf = pdet["spread_df"]
                        if not sdf.empty:
                            fig_sp = go.Figure()
                            fig_sp.add_trace(go.Scatter(
                                x=sdf.index, y=sdf["zscore_lag"],
                                mode="lines", name="Z-score pré-entrée (t-1)",
                                line=dict(color="#f7931a", width=1.6),
                            ))
                            fig_sp.add_hline(y=float(coint_z_in), line_dash="dot", line_color=COLOR_NEG_RED)
                            fig_sp.add_hline(y=-float(coint_z_in), line_dash="dot", line_color=COLOR_POS_GREEN)
                            fig_sp.add_vline(x=pd.Timestamp(pdet["oos_start"]), line_dash="dash", line_color="white")
                            _dark_plotly_layout(fig_sp, f"Z-score de l'écart avant 00h05 (ligne blanche = début OOS {pdet['oos_start']})", height=320)
                            st.plotly_chart(fig_sp, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2: LIVE PIPELINE MONITORING (WITH REQUIREMENT 7 BAR COLOR & NAN FIX)
    # ══════════════════════════════════════════════════════════════════════════
    with tab_live:
        st.markdown("### Live Pipeline Monitoring (Exécution quotidienne 00h05 UTC)")

        state_path = os.path.join(crypto_data_dir, "state.json")
        nav_path = os.path.join(crypto_data_dir, "nav_history.csv")

        if not os.path.exists(alt_usdt_dir) or not os.listdir(alt_usdt_dir):
            st.warning("⚠️ Aucune donnée crypto locale. Lancez le DAG Airflow pour initialiser la collecte.")
            st.code("airflow dags trigger dag_crypto_momentum", language="bash")
        else:
            try:
                from indicators.calc_indicators import compute_all_indicators

                summary_path = os.path.join(crypto_data_dir, "backtest_results", "backtest_summary.json")
                live_lookback = 120
                live_sma = 50
                if os.path.exists(summary_path):
                    with open(summary_path, "r", encoding="utf-8") as f:
                        summary = json.load(f)
                        live_lookback = int(summary.get("best_lookback", 120))
                        live_sma = int(summary.get("best_sma", 50))

                indicators = compute_all_indicators(sma_period=live_sma, roll_lookback=live_lookback)
                today_idx = len(indicators["btc_close"]) - 1
                today = indicators["btc_close"].index[today_idx]
                today_str = today.strftime("%Y-%m-%d") if hasattr(today, "strftime") else str(today)[:10]

                st.caption(
                    f"**Dernière bougie journalière clôturée :** `{today_str}` | "
                    f"**Paramètres monitoring :** SMA = `{live_sma}` | Lookback = `{live_lookback}` | "
                    f"**Sizing actif :** `100 % du capital sur 1 position unique (aucun Kelly, aucun hedge BTC automatique)`"
                )
                st.markdown("---")
                data_loaded = True
            except Exception as e:
                st.error(f"Erreur de chargement des indicateurs: {e}")
                data_loaded = False

            if data_loaded:
                btc_close = float(indicators["btc_close"].iloc[today_idx])
                btc_sma = float(indicators["btc_sma"].iloc[today_idx])
                btc_ret = float(indicators["btc_ret_5d"].iloc[today_idx])
                btc_med = float(indicators["btc_median"].iloc[today_idx])
                btc_std = float(indicators["btc_std"].iloc[today_idx])
                btc_skew = float(indicators["btc_skew"].iloc[today_idx])
                above_2d = bool(indicators["btc_above_sma_2d"].iloc[today_idx])
                below_2d = bool(indicators["btc_below_sma_2d"].iloc[today_idx])

                long_threshold = btc_med + 0.5 * btc_std
                short_threshold = btc_med - 0.5 * btc_std
                long_momentum = btc_ret > long_threshold
                short_momentum = btc_ret < short_threshold

                st.markdown("#### Conditions BTC (Bougie clôturée)")
                col1, col2, col3, col4, col5 = st.columns(5)
                col1.metric("BTC Close", f"${btc_close:,.0f}")
                col2.metric(f"SMA({live_sma})", f"${btc_sma:,.0f}", delta="Above" if btc_close > btc_sma else "Below")
                col3.metric("5D Return", f"{btc_ret:.2%}")
                col4.metric(
                    "120d Skewness",
                    f"{btc_skew:.2f}",
                    delta="Bullish Regime" if btc_skew > 0 else "Bearish Regime",
                    delta_color="normal" if btc_skew > 0 else "inverse",
                )
                trend = "🟢 Haussier" if above_2d else ("🔴 Baissier" if below_2d else "⚪ Neutre")
                col5.metric("Trend (2d)", trend)

                st.markdown("---")
                st.markdown("#### Conditions d'Entrée")
                col_long, col_short = st.columns(2)
                vol_ok_now = bool(indicators.get("btc_vol_confirm", pd.Series([True])).iloc[-1])

                with col_long:
                    st.markdown("**🟢 LONG**")
                    c3_met = btc_skew > 0.15
                    st.markdown(f"{'✅' if c3_met else '❌'} Régime Distribution: Skewness > 0.15")
                    st.markdown(f"{'✅' if long_momentum else '❌'} 5D Ret ({btc_ret:.2%}) > Seuil ({long_threshold:.2%})")
                    st.markdown(f"{'✅' if vol_ok_now else '❌'} Volume BTC > SMA(20) Volume")
                    st.markdown(f"{'✅' if above_2d else '❌'} BTC > SMA depuis 2 jours")
                    if long_momentum and above_2d and c3_met and vol_ok_now:
                        st.success("**Signal LONG activé !**")
                    else:
                        st.info("Signal Long inactif")

                with col_short:
                    st.markdown("**🔴 SHORT**")
                    c3_met_s = btc_skew < -0.15
                    st.markdown(f"{'✅' if c3_met_s else '❌'} Régime Distribution: Skewness < -0.15")
                    st.markdown(f"{'✅' if short_momentum else '❌'} 5D Ret ({btc_ret:.2%}) < Seuil ({short_threshold:.2%})")
                    st.markdown(f"{'✅' if vol_ok_now else '❌'} Volume BTC > SMA(20) Volume")
                    st.markdown(f"{'✅' if below_2d else '❌'} BTC < SMA depuis 2 jours")
                    if short_momentum and below_2d and c3_met_s and vol_ok_now:
                        st.success("**Signal SHORT activé !**")
                    else:
                        st.info("Signal Short inactif")

                st.markdown("---")
                st.markdown("#### Heatmap Performance Altcoins (Rendement 3 jours)")
                hm_df, bar_colors, long_candidates, short_candidates, n_missing = build_alt_performance_bar_data(
                    indicators, today=today, max_per_side=10
                )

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
                    _dark_plotly_layout(fig_bar, height=360)
                    fig_bar.update_layout(yaxis_title="3D Return (%)", xaxis_title="")
                    st.plotly_chart(fig_bar, use_container_width=True)
                    st.caption(
                        f"Couleurs indexées strictement sur le rendement 3j : **Vert** (> 0 %), **Rouge** (< 0 %), **Gris** (0,00 %). "
                        f"Valeurs manquantes / paires inactives exclues sans faux zéro : **{n_missing}**."
                    )
                else:
                    st.info("Aucun altcoin actif avec rendement 3j valide sur la dernière date clôturée.")

                st.markdown("---")
                st.markdown("#### Crypto Sélectionnée")
                col_star, col_skull = st.columns(2)

                with col_star:
                    st.markdown("### Star du moment (Candidat Long)")
                    if long_candidates:
                        long_candidates.sort(key=lambda x: x[1], reverse=True)
                        star_sym, star_ret = long_candidates[0]
                        st.markdown(f"**{star_sym}** — 3D ret: **{star_ret:+.2%}**")
                        st.markdown(f"*{len(long_candidates)} cryptos actives passent le filtre ALT/BTC > SMA (2j)*")
                        if long_momentum and above_2d and (btc_skew > 0.15) and vol_ok_now:
                            st.success("🟢 → Trade LONG actif !")
                        else:
                            st.info("Conditions BTC non remplies (pas de trade)")
                    else:
                        st.info("Aucune crypto ne passe le filtre ALT/BTC > SMA (2j)")

                with col_skull:
                    st.markdown("### Absente du moment (Candidat Short)")
                    if short_candidates:
                        short_candidates.sort(key=lambda x: x[1])
                        skull_sym, skull_ret = short_candidates[0]
                        st.markdown(f"**{skull_sym}** — 3D ret: **{skull_ret:+.2%}**")
                        st.markdown(f"*{len(short_candidates)} cryptos actives passent le filtre ALT/BTC < SMA (2j)*")
                        if short_momentum and below_2d and (btc_skew < -0.15) and vol_ok_now:
                            st.success("🔴 → Trade SHORT actif !")
                        else:
                            st.info("Conditions BTC non remplies (pas de trade)")
                    else:
                        st.info("Aucune crypto ne passe le filtre ALT/BTC < SMA (2j)")

            st.markdown("---")
            st.markdown("#### État du Portefeuille Live Paper")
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
                col_b.metric("Positions Ouvertes", n_pos)
                pnl_pct = (realized_pnl / initial_cash) if initial_cash > 0 else 0.0
                col_c.metric("P/L Réalisé (trades fermés)", f"${realized_pnl:+,.2f}", delta=f"{pnl_pct:+.2%}")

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
                col_d.metric("NAV Totale (réalisé + latent)", f"${nav_total:,.2f}", delta=f"{total_pct:+.2%}")

                if positions:
                    st.markdown("##### Position Active")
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
                st.info("Portefeuille live paper non initialisé.")

            if os.path.exists(nav_path):
                nav_df = pd.read_csv(nav_path, parse_dates=["date"])
                if not nav_df.empty:
                    st.markdown("---")
                    st.markdown("#### Évolution de la NAV Live Paper")
                    fig_nav = go.Figure()
                    fig_nav.add_trace(go.Scatter(
                        x=nav_df["date"], y=nav_df["nav"],
                        mode="lines+markers", name="NAV ($)",
                        line=dict(color="#00d4ff", width=2),
                        marker=dict(size=5),
                    ))
                    _dark_plotly_layout(fig_nav, height=330)
                    st.plotly_chart(fig_nav, use_container_width=True)

            st.markdown("---")
            st.markdown("#### Trades Récents (Logs d'exécution)")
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
                            qty_disp = f"{qty_val:,.4f}" if qty_val and qty_val < 1000 else (f"{qty_val:,.2f}" if qty_val else "—")
                            exit_px = order.get("exit_price")
                            entry_px = order.get("entry_price")
                            trade_pnl = order.get("trade_pnl")
                            all_trades.append({
                                "Date": log.get("date", ""),
                                "Symbol": order.get("symbol", ""),
                                "Side": order.get("side", ""),
                                "Qty": qty_disp,
                                "Type": order.get("signal_type", ""),
                                "Entry $": f"${entry_px:,.4f}" if entry_px else "—",
                                "Exit $": f"${exit_px:,.4f}" if exit_px else "—",
                                "PnL $": f"${trade_pnl:+,.2f}" if trade_pnl is not None else "—",
                                "Reason": order.get("reason", "—"),
                                "Status": order.get("status", ""),
                            })
                    except Exception:
                        continue
                if all_trades:
                    st.dataframe(pd.DataFrame(all_trades), use_container_width=True, hide_index=True)
                else:
                    st.info("Aucun trade exécuté dans les logs récents.")
            else:
                st.info("Aucun dossier `execution_logs` trouvé.")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3: STRATEGY, DATA PIPELINE & SIZING VERIFICATION
    # ══════════════════════════════════════════════════════════════════════════
    with tab_strat:
        st.markdown("### Question de Recherche & Hypothèse Économique")
        st.markdown(
            """
            **Question centrale :** *Après une impulsion significative du Bitcoin observée à la clôture journalière (00h00 UTC),
            reste-t-il un mouvement directionnel exploitable sur certains altcoins au moment où l'algorithme peut réellement
            entrer en position (**00h05 UTC**), net de frais, de slippage et du délai d'exécution ?*

            - **Effet de diffusion / richesse (Long) :** Lors d'une accélération haussière du BTC confirmée par la tendance et le volume,
              l'attention se reporte vers les altcoins présentant déjà une force relative face au BTC (`ALT/BTC > SMA`).
            - **Fragilité relative (Short) :** Lors d'une cassure baissière du BTC, les altcoins structurellement faibles (`ALT/BTC < SMA`)
              subissent des liquidations ou sorties amplifiées.
            """
        )

        st.markdown("---")
        with st.expander("Garanties d'Intégrité des Données & Univers Point-in-Time (Correctifs 2026)", expanded=True):
            st.markdown(
                """
                1. **Collecte 00h05 UTC strictement sur bougies clôturées (`close_time < now_ms`)** :
                   Le DAG Airflow tourne à `00h05 UTC`. Le collecteur exclut systématiquement la bougie du jour `J` ouverte depuis 5 minutes,
                   relit systématiquement les **3 dernières journées clôturées** (dont la veille `J-1`), déduplique par date, supporte la reprise
                   sur interruption (`fetch_checkpoint.json`), et **préserve intégralement les historiques locaux** lorsqu'une paire est délistée de Binance.
                2. **Univers historique sans biais de survie ni biais d'unité** :
                   Chaque décision utilise le snapshot quotidien archivé dans `daily_universe.json`. Pour les dates antérieures à l'archivage live,
                   le classement Top-N est reconstruit à partir du **volume comparable en USDT (`quote_volume` moyen 30j)** — et non du nombre brut de jetons —
                   avec protection contre les prix figés (`fresh_mask`, aucun `ffill` infini). Un mode *« Jours archivés uniquement »* permet de refaire
                   toute l'étude sans aucune reconstruction.
                3. **Alignement des dates de comparaison (Warmup pré-chargé)** :
                   L'historique antérieur à `start_date` est chargé avant le calcul des indicateurs afin qu'une `SMA 20` et une `SMA 120` soient
                   évaluées exactement sur les **mêmes journées**.
                4. **Vérification du Sizing (Kelly & Hedge)** :
                   L'audit complet du code (`generate_signals.py`, `momentum_utils.py`, `binance_executor.py`, `event_study.py`) confirme qu'**aucune formule
                   de Kelly ne dimensionne les positions** : le moteur alloue **100 % du capital disponible sur au plus une position ouverte à la fois**,
                   sans levier dynamique ni hedge BTC automatique.
                """
            )

        with st.expander("Architecture Technique (Apache Airflow @ 00h05 UTC)", expanded=False):
            image_path = os.path.join(PROJECT_ROOT, "streamlit_app", "images", "momentum_workflow.png")
            if os.path.exists(image_path):
                from PIL import Image
                st.image(Image.open(image_path), caption="Pipeline Data Engineering & Recherche Crypto Momentum", use_container_width=True)
            else:
                st.info("Schéma `momentum_workflow.png` non trouvé localement.")

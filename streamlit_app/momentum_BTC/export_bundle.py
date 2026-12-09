"""
Export "carré" (tidy) des données crypto momentum pour analyse locale.

Produit un ZIP unique contenant des tables plates (CSV) prêtes pour pandas / Excel / R :
- prices_usdt_daily.csv        : date, symbol, open, high, low, close, volume, quote_volume_usdt, is_fresh
- prices_alt_btc_daily.csv     : date, symbol, close, is_fresh
- universe_pit_daily.csv       : date, rank, symbol, source (archived|reconstructed), rolling30d_quote_vol_usdt
- universe_archived_raw.json   : snapshots quotidiens bruts (jamais modifiés)
- events_log.csv / trades_log.csv / filter_ablation.csv (selon la config courante)
- audit_repair_report.json / audit_repair_details.csv (si présents)
- config.json + README_export.md (schéma & conventions)
Les actifs sortis du top ou délistés restent dans les prix et dans l'univers des dates où ils y étaient
(aucune reconstruction sur la liste actuelle -> pas de biais du survivant).
"""

import io
import json
import os
import zipfile
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

import data_fetcher as dfetch
from event_study import MarketPanel, StrategyConfig, build_point_in_time_universes


def build_universe_table(panel: MarketPanel, top_n: int = 20, start_date: Optional[str] = None) -> pd.DataFrame:
    """Univers point-in-time (une ligne par date/rang) avec source archived|reconstructed|missing."""
    dates = panel.dates
    if start_date:
        dates = dates[dates >= pd.Timestamp(start_date)]
    if len(dates) == 0:
        return pd.DataFrame(columns=["date", "rank", "symbol", "source", "rolling30d_quote_vol_usdt"])

    alt_cols = [c for c in panel.usdt_quote_vol.columns if c != "BTCUSDT" and not dfetch._is_excluded(c)]
    rolling = panel.usdt_quote_vol[alt_cols].rolling(30, min_periods=5).mean()
    univ, _ = build_point_in_time_universes(panel, dates, top_n=top_n, require_btc_pair=False)

    rows = []
    for d in dates:
        syms, src = univ.get(d, ([], "missing"))
        for r, s in enumerate(syms, 1):
            v = rolling.at[d, s] if s in rolling.columns else np.nan
            rows.append({
                "date": d.strftime("%Y-%m-%d"),
                "rank": r,
                "symbol": s,
                "source": src,
                "rolling30d_quote_vol_usdt": float(v) if pd.notna(v) else np.nan,
            })
    return pd.DataFrame(rows)


def build_prices_long(panel: MarketPanel) -> pd.DataFrame:
    """Prix USDT en format long (NaN conservés : jamais de faux zéro / prix prolongé)."""
    frames = []
    for sym in panel.usdt_close.columns:
        frames.append(pd.DataFrame({
            "date": panel.dates.strftime("%Y-%m-%d"),
            "symbol": sym,
            "open": panel.usdt_open[sym].values,
            "high": panel.usdt_high[sym].values,
            "low": panel.usdt_low[sym].values,
            "close": panel.usdt_close[sym].values,
            "volume_quote_usdt": panel.usdt_quote_vol[sym].values,
            "is_fresh": panel.fresh_usdt[sym].values.astype(bool),
        }))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return out[out["is_fresh"]].reset_index(drop=True) if not out.empty else out


def build_alt_btc_long(panel: MarketPanel) -> pd.DataFrame:
    frames = []
    for sym in panel.alt_btc_close.columns:
        frames.append(pd.DataFrame({
            "date": panel.dates.strftime("%Y-%m-%d"),
            "symbol": sym,
            "close": panel.alt_btc_close[sym].values,
            "is_fresh": panel.fresh_btc[sym].values.astype(bool) if sym in panel.fresh_btc.columns else True,
        }))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return out[out["is_fresh"]].reset_index(drop=True) if not out.empty else out


_README = """# Export Crypto Momentum

Généré le {generated} (UTC). Période des prix : {first} -> {last}.

| Fichier | Contenu |
|---|---|
| prices_usdt_daily.csv | OHLC + volume en USDT, lignes uniquement quand la paire a réellement tradé (is_fresh) |
| prices_alt_btc_daily.csv | clôtures ALT/BTC |
| universe_pit_daily.csv | top-N connu à chaque date (source archived = snapshot live, reconstructed = volume USDT 30j) |
| universe_archived_raw.json | snapshots bruts archivés par le collecteur |
| events_log.csv | un événement par signal (config courante) |
| trades_log.csv | trades du portefeuille 1 position |
| filter_ablation.csv | filtre activé vs désactivé |
| config.json | paramètres de l'étude exportée |

Conventions : `date` = jour UTC de la bougie clôturée. Un signal du jour d est exécutable à d+1 00h05 UTC.
Les actifs délistés / sortis du top restent présents aux dates où ils existaient (pas de biais du survivant).
"""


def build_export_zip(
    panel: MarketPanel,
    cfg: StrategyConfig,
    study: Optional[dict] = None,
    ablation_df: Optional[pd.DataFrame] = None,
    crypto_dir: Optional[str] = None,
) -> bytes:
    """Construit le ZIP en mémoire et renvoie ses octets."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        def put_df(name, df):
            if df is not None and not df.empty:
                z.writestr(name, df.to_csv(index=False))

        put_df("prices_usdt_daily.csv", build_prices_long(panel))
        put_df("prices_alt_btc_daily.csv", build_alt_btc_long(panel))
        put_df("universe_pit_daily.csv", build_universe_table(panel, top_n=cfg.top_n))
        z.writestr("universe_archived_raw.json", json.dumps(panel.daily_universe, ensure_ascii=False))

        if study:
            put_df("events_log.csv", study.get("events_df"))
            put_df("trades_log.csv", study.get("trades_df"))
        put_df("filter_ablation.csv", ablation_df)

        if crypto_dir:
            for fname in ("audit_repair_report.json", "audit_repair_details.csv"):
                p = os.path.join(crypto_dir, fname)
                if os.path.exists(p):
                    z.write(p, fname)
            r1h_dir = os.path.join(os.path.dirname(crypto_dir), "crypto_1h", "research_1h")
            if os.path.exists(r1h_dir):
                for fname in ("var_svar_1h_summary.json", "var_svar_1h_table.csv", "var_svar_1h_irf_basket.csv", "event_study_1h_summary.csv"):
                    p = os.path.join(r1h_dir, fname)
                    if os.path.exists(p):
                        z.write(p, f"research_1h/{fname}")

        z.writestr("config.json", json.dumps(asdict(cfg), indent=2, default=str))
        z.writestr("README_export.md", _README.format(
            generated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
            first=panel.dates[0].strftime("%Y-%m-%d"),
            last=panel.dates[-1].strftime("%Y-%m-%d"),
        ))
    return buf.getvalue()

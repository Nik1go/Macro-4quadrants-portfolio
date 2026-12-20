import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOM_DIR = os.path.join(REPO_ROOT, "streamlit_app", "momentum_BTC")
if MOM_DIR not in sys.path:
    sys.path.insert(0, MOM_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import data_fetcher as dfetch
import repair_crypto_data as rcd
from event_study import (
    DIFFUSIVE_5MIN_FRAC,
    StrategyConfig,
    _modeled_entry_price,
    build_point_in_time_universes,
    load_market_panel,
    overlap_adjusted_ci,
    resolve_common_eval_dates,
    run_2d_parameter_heatmap,
    run_event_and_portfolio_study,
    run_filter_ablation,
)
from lead_lag_var import run_var_svar_study
from cointegration_study import run_cointegration_study
from app_momentum import (
    COLOR_NEG_RED,
    COLOR_POS_GREEN,
    COLOR_ZERO_GREY,
    build_alt_performance_bar_data,
    return_to_bar_color,
)


class _FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else []

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _MockBinanceSession:
    """Deterministic mock of Binance REST endpoints (/api/v3/klines & /api/v3/ticker/24hr)."""

    def __init__(self, klines_by_symbol, status_by_symbol=None, tickers=None):
        self.klines_by_symbol = klines_by_symbol
        self.status_by_symbol = status_by_symbol or {}
        self.tickers = tickers or []

    def get(self, url, params=None, timeout=15):
        if url.endswith("/api/v3/ticker/24hr"):
            return _FakeResponse(200, self.tickers)
        sym = params["symbol"]
        code = self.status_by_symbol.get(sym, 200)
        if code != 200:
            return _FakeResponse(code, [])
        start_ms = int(params.get("startTime", 0))
        end_ms = int(params.get("endTime", 9999999999999))
        rows = [
            r for r in self.klines_by_symbol.get(sym, [])
            if int(r[0]) >= start_ms and int(r[0]) <= end_ms
        ]
        return _FakeResponse(200, rows)


def _make_binance_kline_row(date_str, o, h, l, c, vol, qvol=None):
    open_ts = pd.Timestamp(date_str, tz="UTC")
    open_ms = int(open_ts.timestamp() * 1000)
    close_ms = int((open_ts + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)).timestamp() * 1000)
    qv = qvol if qvol is not None else float(c) * float(vol)
    return [
        open_ms, str(o), str(h), str(l), str(c), str(vol),
        close_ms, str(qv), 100, str(vol * 0.5), str(qv * 0.5), "0",
    ]


def _build_synthetic_crypto_dir(tmp_dir: str, n_days: int = 320, seed: int = 123):
    """Create a controlled synthetic `data/crypto` directory with BTCUSDT + 4 altcoins (USDT & BTC pairs)."""
    rng = np.random.default_rng(seed)
    alt_u = os.path.join(tmp_dir, "ALT_USDT")
    alt_b = os.path.join(tmp_dir, "ALT_BTC")
    os.makedirs(alt_u, exist_ok=True)
    os.makedirs(alt_b, exist_ok=True)

    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")

    # BTC with clear trending impulses so signals trigger deterministically
    btc_rets = rng.normal(0.0015, 0.018, size=n_days)
    for burst_start in (160, 190, 230, 270):
        if burst_start + 6 < n_days:
            btc_rets[burst_start : burst_start + 6] = 0.032
    for dump_start in (210, 250):
        if dump_start + 6 < n_days:
            btc_rets[dump_start : dump_start + 6] = -0.035

    btc_close = 40000.0 * np.exp(np.cumsum(btc_rets))
    btc_open = np.concatenate([[btc_close[0]], btc_close[:-1]])
    btc_high = np.maximum(btc_open, btc_close) * 1.012
    btc_low = np.minimum(btc_open, btc_close) * 0.988
    btc_vol = np.full(n_days, 25000.0)
    btc_vol[160:280] = 45000.0

    pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "open": btc_open,
        "high": btc_high,
        "low": btc_low,
        "close": btc_close,
        "volume": btc_vol,
        "quote_volume": btc_close * btc_vol,
    }).to_csv(os.path.join(alt_u, "BTCUSDT.csv"), index=False)

    # Alt 1: ETHUSDT (cointegrated with BTCUSDT + high USDT volume)
    u_coint = np.zeros(n_days)
    for t in range(1, n_days):
        u_coint[t] = 0.72 * u_coint[t - 1] + rng.normal(0, 0.012)
    eth_close = np.exp(-2.5 + 1.0 * np.log(btc_close) + u_coint)
    # Boost relative performance during bursts so ALT/BTC > SMA triggers
    eth_close[155:205] *= np.linspace(1.0, 1.25, 50)
    eth_close[225:285] *= np.linspace(1.0, 1.30, 60)

    # Alt 2: SOLUSDT (high beta + lagged reaction to BTC)
    sol_rets = 1.2 * btc_rets + 0.35 * np.roll(btc_rets, 1) + rng.normal(0.0005, 0.015, size=n_days)
    sol_rets[0] = 0.0
    sol_close = 100.0 * np.exp(np.cumsum(sol_rets))

    # Alt 3: CHEAPUSDT (huge raw token count 1e9, tiny unit price $0.000001 -> tiny USDT quote volume $1,000!)
    cheap_close = 0.000001 * np.exp(np.cumsum(rng.normal(0, 0.02, size=n_days)))

    # Alt 4: DEADUSDT (delisted / halted after day 180 -> volume=0 / missing afterwards)
    dead_close = 50.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=n_days)))

    # Alt 5: COINTUSDT (strictly cointegrated with BTCUSDT without structural regime drift)
    u_pure = np.zeros(n_days)
    for t in range(1, n_days):
        u_pure[t] = 0.55 * u_pure[t - 1] + rng.normal(0, 0.035)
    coint_close = np.exp(-3.0 + 1.0 * np.log(btc_close) + u_pure)

    specs = [
        ("ETHUSDT", eth_close, 200000.0, n_days),     # ~$500M USDT vol
        ("SOLUSDT", sol_close, 1500000.0, n_days),    # ~$150M USDT vol
        ("COINTUSDT", coint_close, 10000.0, n_days),  # Pure cointegrated test pair
        ("CHEAPUSDT", cheap_close, 1_000_000_000.0, n_days),  # 1B tokens * $1e-6 = only $1,000 USDT vol!
        ("DEADUSDT", dead_close, 400000.0, 180),      # stops trading at index 180!
    ]

    for sym, c_arr, base_vol, active_len in specs:
        sub_d = dates[:active_len]
        c_sub = c_arr[:active_len]
        o_sub = np.concatenate([[c_sub[0]], c_sub[:-1]])
        h_sub = np.maximum(o_sub, c_sub) * 1.015
        l_sub = np.minimum(o_sub, c_sub) * 0.985
        v_sub = np.full(active_len, base_vol)
        pd.DataFrame({
            "date": sub_d.strftime("%Y-%m-%d"),
            "open": o_sub,
            "high": h_sub,
            "low": l_sub,
            "close": c_sub,
            "volume": v_sub,
            "quote_volume": c_sub * v_sub,
        }).to_csv(os.path.join(alt_u, f"{sym}.csv"), index=False)

        bsym = sym[:-4] + "BTC"
        bc_sub = c_sub / btc_close[:active_len]
        bo_sub = np.concatenate([[bc_sub[0]], bc_sub[:-1]])
        pd.DataFrame({
            "date": sub_d.strftime("%Y-%m-%d"),
            "open": bo_sub,
            "high": bc_sub * 1.01,
            "low": bc_sub * 0.99,
            "close": bc_sub,
            "volume": v_sub,
            "quote_volume": bc_sub * v_sub,
        }).to_csv(os.path.join(alt_b, f"{bsym}.csv"), index=False)

    # Archive 20 days in daily_universe.json
    daily_univ = {}
    for dt in dates[-25:-5]:
        daily_univ[dt.strftime("%Y-%m-%d")] = {
            "usdt_symbols": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
            "btc_symbols": ["ETHBTC", "SOLBTC"],
        }
    with open(os.path.join(tmp_dir, "daily_universe.json"), "w", encoding="utf-8") as f:
        json.dump(daily_univ, f)

    return dates


class TestCryptoMomentumSuite(unittest.TestCase):
    # ──────────────────────────────────────────────────────────────────────────
    # REQUIREMENT 1: 00:05 UTC CLOSED CANDLES, OVERLAP, RESUME & REPAIR
    # ──────────────────────────────────────────────────────────────────────────
    def test_00h05_utc_discards_just_opened_candle_and_rereads_yesterday(self):
        now_00h05 = pd.Timestamp("2026-03-31T00:05:00Z")
        now_ms = int(now_00h05.timestamp() * 1000)

        rows = [
            _make_binance_kline_row("2026-03-29", 66000, 67000, 65500, 66500, 15000),
            _make_binance_kline_row("2026-03-30", 66500, 68100, 65800, 66800, 18350),
            # Partial candle of 2026-03-31 opened 5 minutes ago (close_time = 23:59:59.999 > now_ms)
            _make_binance_kline_row("2026-03-31", 66800, 66850, 66790, 66810, 42),
        ]
        parsed = dfetch.parse_closed_klines(rows, now_ms=now_ms)
        self.assertEqual(list(parsed["date"]), ["2026-03-29", "2026-03-30"])
        self.assertNotIn("2026-03-31", set(parsed["date"]))

        # Verify _update_csv overwrites a previously corrupted yesterday row & preserves delisted history
        with tempfile.TemporaryDirectory() as tmp:
            alt_u, _ = dfetch._get_data_dirs(data_root=tmp)
            corrupted = pd.DataFrame([
                {"date": "2026-03-29", "open": 66000, "high": 67000, "low": 65500, "close": 66500, "volume": 15000},
                # Truncated partial row written earlier for 03-30 + accidental unclosed 03-31 row
                {"date": "2026-03-30", "open": 66500, "high": 66520, "low": 66490, "close": 66510, "volume": 50},
                {"date": "2026-03-31", "open": 66800, "high": 66850, "low": 66790, "close": 66810, "volume": 42},
            ])
            corrupted.to_csv(os.path.join(alt_u, "BTCUSDT.csv"), index=False)

            delisted_df = pd.DataFrame([
                {"date": "2025-05-01", "open": 10.0, "high": 11.0, "low": 9.5, "close": 10.5, "volume": 50000},
                {"date": "2025-05-02", "open": 10.5, "high": 10.8, "low": 8.0, "close": 8.2, "volume": 90000},
            ])
            delisted_path = os.path.join(alt_u, "OLDCOINUSDT.csv")
            delisted_df.to_csv(delisted_path, index=False)

            mock_sess = _MockBinanceSession(
                klines_by_symbol={"BTCUSDT": rows},
                status_by_symbol={"OLDCOINUSDT": 400},  # Delisted on Binance!
            )
            dfetch._update_csv("BTCUSDT", alt_u, overlap_days=3, now_utc=now_00h05, session=mock_sess)
            repaired_btc = pd.read_csv(os.path.join(alt_u, "BTCUSDT.csv"))
            self.assertEqual(list(repaired_btc["date"]), ["2026-03-29", "2026-03-30"])
            self.assertAlmostEqual(float(repaired_btc.loc[repaired_btc["date"] == "2026-03-30", "close"].iloc[0]), 66800.0)
            self.assertAlmostEqual(float(repaired_btc.loc[repaired_btc["date"] == "2026-03-30", "volume"].iloc[0]), 18350.0)

            # Delisted pair must be preserved intact!
            dfetch._update_csv("OLDCOINUSDT", alt_u, overlap_days=3, now_utc=now_00h05, session=mock_sess)
            preserved = pd.read_csv(delisted_path)
            self.assertEqual(len(preserved), 2)
            self.assertEqual(list(preserved["date"]), ["2025-05-01", "2025-05-02"])

    def test_repair_reports_corrected_and_unverifiable_dates_and_resumes(self):
        local_df = pd.DataFrame([
            {"date": "2025-01-01", "open": 100.0, "high": 105.0, "low": 98.0, "close": 102.0, "volume": 1000.0},  # Not returned by API -> unverifiable
            {"date": "2026-03-28", "open": 200.0, "high": 201.0, "low": 199.5, "close": 200.2, "volume": 15.0},   # Partial candle -> corrected
            {"date": "2026-03-29", "open": 210.0, "high": 215.0, "low": 208.0, "close": 212.0, "volume": 1200.0}, # Matches -> verified_ok
        ])
        remote_df = pd.DataFrame([
            {"date": "2026-03-28", "open": 200.0, "high": 212.0, "low": 198.0, "close": 210.0, "volume": 1400.0, "quote_volume": 294000.0},
            {"date": "2026-03-29", "open": 210.0, "high": 215.0, "low": 208.0, "close": 212.0, "volume": 1200.0, "quote_volume": 254400.0},
            {"date": "2026-03-30", "open": 212.0, "high": 220.0, "low": 211.0, "close": 218.0, "volume": 1300.0, "quote_volume": 283400.0},
        ])
        merged, logs, counts = rcd.repair_single_symbol_df(
            existing_df=local_df,
            remote_df=remote_df,
            api_status="ok",
            symbol="ETHUSDT",
            market="ALT_USDT",
            max_closed_date="2026-03-30",
            since="2025-01-01",
        )
        self.assertEqual(len(merged), 4)  # 2025-01-01 preserved + 3 remote dates!
        self.assertEqual(counts["corrected"], 1)
        self.assertEqual(counts["unverifiable"], 1)
        self.assertEqual(counts["verified_ok"], 1)
        self.assertEqual(counts["backfilled"], 1)
        statuses = {row["date"]: row["status"] for row in logs}
        self.assertEqual(statuses["2026-03-28"], "corrected")
        self.assertTrue(statuses["2025-01-01"].startswith("unverifiable"))
        self.assertEqual(statuses["2026-03-30"], "backfilled")

    # ──────────────────────────────────────────────────────────────────────────
    # REQUIREMENT 2: POINT-IN-TIME USDT UNIVERSE, ARCHIVED-ONLY & COMMON WARMUP
    # ──────────────────────────────────────────────────────────────────────────
    def test_usdt_quote_volume_universe_and_common_warmup_dates(self):
        with tempfile.TemporaryDirectory() as tmp:
            _build_synthetic_crypto_dir(tmp, n_days=320)
            panel = load_market_panel(data_root=tmp)

            # Top-2 reconstructed universe must pick ETHUSDT & SOLUSDT (high USDT quote vol)
            # and NEVER CHEAPUSDT (1 billion raw tokens worth only $1,000 USDT) or DEADUSDT after day 180!
            sig_dates = panel.dates[200:]
            univ_map, qual = build_point_in_time_universes(panel, sig_dates, top_n=2, require_btc_pair=True)

            self.assertGreater(qual["archived_days"], 0)
            self.assertGreater(qual["reconstructed_days"], 0)
            self.assertAlmostEqual(qual["archived_pct"] + qual["reconstructed_pct"] + qual["missing_pct"], 100.0, places=1)

            for dt, (syms, src) in univ_map.items():
                self.assertNotIn("CHEAPUSDT", syms)
                self.assertNotIn("DEADUSDT", syms)  # Dead after index 180!

            # SMA 20 and SMA 120 must be evaluated on the EXACT SAME dates when pre-start warmup exists
            start_dt = panel.dates[160].strftime("%Y-%m-%d")
            grid_df, meta = run_2d_parameter_heatmap(
                panel,
                StrategyConfig(start_date=start_dt, top_n=2, use_skew_filter=False),
                param_y="sma_period",
                values_y=[20, 120],
                param_x="roll_lookback",
                values_x=[30, 120],
            )
            self.assertEqual(grid_df["eval_start"].nunique(), 1)
            self.assertEqual(grid_df["n_eval_days"].nunique(), 1)
            self.assertEqual(meta["common_eval_start"], start_dt)

            # archived_only=True must restrict events strictly to archived dates
            st_arch = run_event_and_portfolio_study(
                panel, StrategyConfig(start_date=start_dt, top_n=2, archived_only=True, use_skew_filter=False, use_btc_move_filter=False, use_btc_trend_filter=False, use_alt_btc_filter=False, use_vol_filter=False)
            )
            self.assertFalse(st_arch["events_df"].empty)
            self.assertTrue((st_arch["events_df"]["universe_source"] == "archived").all())

    # ──────────────────────────────────────────────────────────────────────────
    # REQUIREMENTS 3 & 4: SKEWNESS OFF VS 0.0, 00:05 PRICE & FILTER ABLATION
    # ──────────────────────────────────────────────────────────────────────────
    def test_skewness_off_differs_from_zero_threshold_and_00h05_price_penalty(self):
        # 00:05 diffusive entry penalty check
        px_long, pen_l = _modeled_entry_price("long", 100.0, 110.0, 95.0, "diffusive_5m", 5.0)
        px_short, pen_s = _modeled_entry_price("short", 100.0, 110.0, 90.0, "diffusive_5m", 5.0)
        self.assertAlmostEqual(px_long, 100.0 + DIFFUSIVE_5MIN_FRAC * 10.0, places=6)
        self.assertAlmostEqual(px_short, 100.0 - DIFFUSIVE_5MIN_FRAC * 10.0, places=6)
        self.assertGreater(pen_l, 0.0)
        self.assertGreater(pen_s, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            _build_synthetic_crypto_dir(tmp, n_days=320)
            panel = load_market_panel(data_root=tmp)
            start_dt = panel.dates[150].strftime("%Y-%m-%d")

            # Disable other filters so skewness alone distinguishes OFF vs thresh=0.0
            base_kw = dict(
                start_date=start_dt,
                top_n=2,
                allow_long=True,
                allow_short=True,
                basket_size=1,
                use_vol_filter=False,
                use_btc_move_filter=False,
                use_btc_trend_filter=False,
                use_alt_btc_filter=False,
            )
            st_skew_zero = run_event_and_portfolio_study(
                panel, StrategyConfig(**base_kw, use_skew_filter=True, skew_thresh=0.0)
            )
            st_skew_off = run_event_and_portfolio_study(
                panel, StrategyConfig(**base_kw, use_skew_filter=False, skew_thresh=0.0)
            )
            # With skew_thresh=0.0 ON, on any day only Long (skew>0) OR Short (skew<0) can trigger (1 event/day).
            # With use_skew_filter=False, BOTH Long and Short pass when all other directional filters are OFF (2 events/day)!
            self.assertGreater(len(st_skew_off["events_df"]), len(st_skew_zero["events_df"]))

            # Default config must be Short-only, No Skewness, Basket of 3
            default_cfg = StrategyConfig(start_date=start_dt, top_n=5, use_btc_move_filter=False, use_btc_trend_filter=False, use_alt_btc_filter=False, use_vol_filter=False)
            self.assertFalse(default_cfg.allow_long)
            self.assertTrue(default_cfg.allow_short)
            self.assertFalse(default_cfg.use_skew_filter)
            self.assertEqual(default_cfg.basket_size, 3)
            st_def = run_event_and_portfolio_study(panel, default_cfg)
            self.assertFalse(st_def["events_df"].empty)
            self.assertTrue((st_def["events_df"]["side"] == "short").all())
            self.assertGreaterEqual(int(st_def["events_df"]["basket_picked"].max()), 2)
            self.assertLessEqual(int(st_def["events_df"]["basket_picked"].max()), 3)
            self.assertTrue((st_def["trades_df"]["side"] == "short").all())

            # Overlap-adjusted CI must cluster consecutive daily events into fewer independent episodes
            ev = st_skew_zero["events_df"]
            _, _, _, n_eff = overlap_adjusted_ci(ev["alt_net_5d_pct"].to_numpy(), ev["entry_date"], horizon_days=5)
            self.assertLess(n_eff, len(ev))

            # Filter ablation table check
            abl_df, abl_meta = run_filter_ablation(panel, StrategyConfig(start_date=start_dt, top_n=2))
            self.assertEqual(len(abl_df), 7)
            self.assertIn("Diagnostic statistique", abl_df.columns)
            self.assertIsNotNone(abl_meta["oos_split_date"])

    # ──────────────────────────────────────────────────────────────────────────
    # REQUIREMENTS 5 & 6: VAR / SVAR LEAD-LAG & COINTEGRATION ECM / VECM
    # ──────────────────────────────────────────────────────────────────────────
    def test_var_svar_and_cointegration_ecm_pipelines(self):
        with tempfile.TemporaryDirectory() as tmp:
            _build_synthetic_crypto_dir(tmp, n_days=320)
            panel = load_market_panel(data_root=tmp)

            vres = run_var_svar_study(panel, target="SOLUSDT", start_date="2024-01-05", top_n=2)
            self.assertIn("oos_metrics", vres)
            self.assertIn("svar_diagnostics", vres)
            self.assertEqual(len(vres["irf_table"]), 11)
            self.assertFalse(vres["svar_diagnostics"]["daily_data_intraday_identifiable"])

            cres = run_cointegration_study(
                panel,
                pairs=[
                    ("COINTUSDT", "BTCUSDT", "Synthetic cointegrated pair"),
                    ("SOLUSDT", "BTCUSDT", "Non-cointegrated high-beta pair"),
                ],
                start_date="2024-01-05",
            )
            self.assertEqual(cres["multiple_testing"]["n_tested"], 2)
            coint_det = cres["details_by_pair"]["COINTUSDT / BTCUSDT"]
            self.assertLess(coint_det["eg_pvalue_raw"], 0.05)
            self.assertTrue(coint_det["alt_corrects_spread"])
            self.assertLess(coint_det["lambda_alt"], 0.0)
            self.assertTrue(len(cres["conclusion"]) > 20)

    # ──────────────────────────────────────────────────────────────────────────
    # REQUIREMENT 7: BAR CHART COLORS (POS=GREEN, NEG=RED, 0=GREY) & NO FAKE ZERO
    # ──────────────────────────────────────────────────────────────────────────
    def test_heatmap_alt_bar_colors_and_missing_value_exclusion(self):
        self.assertEqual(return_to_bar_color(3.45), COLOR_POS_GREEN)
        self.assertEqual(return_to_bar_color(-1.20), COLOR_NEG_RED)
        self.assertEqual(return_to_bar_color(0.0), COLOR_ZERO_GREY)
        with self.assertRaises(ValueError):
            return_to_bar_color(np.nan)

        dt = pd.Timestamp("2026-03-30")
        indicators = {
            "alt_btc_closes": pd.DataFrame(
                {"POSBTC": [0.05], "NEGBTC": [0.02], "ZEROBTC": [0.01], "NANBTC": [0.03]},
                index=[dt],
            ),
            # Notice: NEGBTC has ALT/BTC > SMA (2d) = True, yet its 3D USDT return is NEGATIVE (-4.5%)!
            # And POSBTC has ALT/BTC < SMA (2d) = True, yet its 3D USDT return is POSITIVE (+2.5%)!
            # Colors MUST follow return sign, NOT the ALT/BTC filter boolean, and NANUSDT must be excluded!
            "ret_3d": pd.DataFrame(
                {"POSUSDT": [0.025], "NEGUSDT": [-0.045], "ZEROUSDT": [0.0], "NANUSDT": [np.nan]},
                index=[dt],
            ),
            "alt_btc_above_sma_2d": pd.DataFrame(
                {"POSBTC": [False], "NEGBTC": [True], "ZEROBTC": [True], "NANBTC": [True]},
                index=[dt],
            ),
            "alt_btc_below_sma_2d": pd.DataFrame(
                {"POSBTC": [True], "NEGBTC": [False], "ZEROBTC": [False], "NANBTC": [False]},
                index=[dt],
            ),
            "fresh_usdt_mask": pd.DataFrame(
                {"POSUSDT": [True], "NEGUSDT": [True], "ZEROUSDT": [True], "NANUSDT": [True]},
                index=[dt],
            ),
        }

        hm_df, colors, _, _, n_missing = build_alt_performance_bar_data(indicators, today=dt)
        self.assertEqual(n_missing, 1)
        self.assertNotIn("NAN", set(hm_df["Crypto"]))
        color_by_crypto = dict(zip(hm_df["Crypto"], colors))
        self.assertEqual(color_by_crypto["POS"], COLOR_POS_GREEN)
        self.assertEqual(color_by_crypto["NEG"], COLOR_NEG_RED)
        self.assertEqual(color_by_crypto["ZERO"], COLOR_ZERO_GREY)



class TestExportBundle(unittest.TestCase):
    def test_export_zip_contains_flat_tables_and_keeps_delisted_history(self):
        import io
        import zipfile
        from export_bundle import build_export_zip, build_universe_table

        with tempfile.TemporaryDirectory() as tmp:
            _build_synthetic_crypto_dir(tmp, n_days=320)
            panel = load_market_panel(data_root=tmp)
            cfg = StrategyConfig(start_date=panel.dates[150].strftime("%Y-%m-%d"), top_n=2)
            study = run_event_and_portfolio_study(panel, cfg)
            data = build_export_zip(panel, cfg, study=study, crypto_dir=tmp)
            z = zipfile.ZipFile(io.BytesIO(data))
            names = set(z.namelist())
            for n in ("prices_usdt_daily.csv", "universe_pit_daily.csv", "universe_archived_raw.json", "config.json", "README_export.md"):
                self.assertIn(n, names)

            prices = pd.read_csv(z.open("prices_usdt_daily.csv"))
            # DEADUSDT stopped trading at day 180 but its history must be kept, with no rows afterwards
            dead = prices[prices["symbol"] == "DEADUSDT"]
            self.assertGreater(len(dead), 100)
            self.assertLessEqual(dead["date"].max(), panel.dates[179].strftime("%Y-%m-%d"))

            # DEADUSDT (high volume) was in an early top-3 universe, and left it after delisting
            ut = build_universe_table(panel, top_n=5, start_date=panel.dates[100].strftime("%Y-%m-%d"))
            early = ut[ut["date"] == panel.dates[120].strftime("%Y-%m-%d")]
            late = ut[ut["date"] == panel.dates[300].strftime("%Y-%m-%d")]
            self.assertIn("DEADUSDT", set(early["symbol"]))
            self.assertNotIn("DEADUSDT", set(late["symbol"]))


class TestHourlyPipelineAndSVAR(unittest.TestCase):
    def test_1h_closed_candles_ms_and_microseconds_and_delisted_preservation(self):
        import data_fetcher_1h as df1h

        now_1405 = pd.Timestamp("2026-06-15T14:05:00Z")
        now_ms = int(now_1405.timestamp() * 1000)

        def _row_1h(ts_str, o, c, vol, micro=False):
            t0 = pd.Timestamp(ts_str, tz="UTC")
            o_ms = int(t0.timestamp() * 1000)
            c_ms = int((t0 + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)).timestamp() * 1000)
            mult = 1000 if micro else 1
            return [o_ms * mult, str(o), str(max(o, c) * 1.005), str(min(o, c) * 0.995), str(c), str(vol),
                    c_ms * mult, str(c * vol), 50, str(vol * 0.5), str(c * vol * 0.5), "0"]

        rows = [
            _row_1h("2026-06-15 12:00:00", 70000, 70200, 800, micro=False),
            _row_1h("2026-06-15 13:00:00", 70200, 70500, 950, micro=True),   # Binance Vision post-2025 microseconds!
            _row_1h("2026-06-15 14:00:00", 70500, 70510, 12, micro=False),   # Still open at 14:05 -> MUST be discarded
        ]
        parsed = df1h.parse_closed_1h_klines(rows, now_ms=now_ms)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed["timestamp"].max(), pd.Timestamp("2026-06-15 13:00:00"))

        with tempfile.TemporaryDirectory() as tmp:
            _, alt_u, _ = df1h._get_1h_dirs(tmp)
            delisted_df = pd.DataFrame([{
                "timestamp": pd.Timestamp("2025-02-01 10:00:00"),
                "open": 5.0, "high": 5.1, "low": 4.9, "close": 5.05, "volume": 1000.0, "quote_volume": 5050.0,
            }])
            delisted_path = os.path.join(alt_u, "GONEUSDT.parquet")
            delisted_df.to_parquet(delisted_path, index=False)

            rest_rows = [
                _row_1h("2026-06-15 12:00:00", 70000, 70200, 800, micro=False),
                _row_1h("2026-06-15 13:00:00", 70200, 70500, 950, micro=False),
                _row_1h("2026-06-15 14:00:00", 70500, 70510, 12, micro=False),
            ]
            mock_sess = _MockBinanceSession(
                klines_by_symbol={"BTCUSDT": rest_rows},
                status_by_symbol={"GONEUSDT": 400},
            )
            df1h.update_1h_symbol("BTCUSDT", alt_u, start_date="2026-06-15", use_vision_for_backfill=False, now_utc=now_1405, session=mock_sess)
            saved_btc = pd.read_parquet(os.path.join(alt_u, "BTCUSDT.parquet"))
            self.assertEqual(len(saved_btc), 2)
            self.assertEqual(saved_btc["timestamp"].max(), pd.Timestamp("2026-06-15 13:00:00"))

            df1h.update_1h_symbol("GONEUSDT", alt_u, start_date="2025-01-01", use_vision_for_backfill=False, now_utc=now_1405, session=mock_sess)
            self.assertEqual(len(pd.read_parquet(delisted_path)), 1)

    def test_1h_var_svar_and_impulse_study_end_to_end(self):
        import data_fetcher_1h as df1h
        from lead_lag_var_1h import run_full_1h_research_suite

        rng = np.random.default_rng(77)
        n_h = 720  # 30 days of 1H bars
        ts = pd.date_range("2025-01-01", periods=n_h, freq="h")

        btc_r = rng.normal(0.0, 0.006, size=n_h)
        for k in (300, 420, 540, 620):
            btc_r[k : k + 4] = -0.015
        btc_c = 80000.0 * np.exp(np.cumsum(btc_r))
        btc_o = np.concatenate([[btc_c[0]], btc_c[:-1]])

        sol_r = 0.9 * btc_r + 0.40 * np.roll(btc_r, 1) + rng.normal(0.0, 0.005, size=n_h)
        sol_r[0] = 0.0
        sol_c = 150.0 * np.exp(np.cumsum(sol_r))
        sol_o = np.concatenate([[sol_c[0]], sol_c[:-1]])

        eth_r = 0.85 * btc_r + 0.25 * np.roll(btc_r, 1) + rng.normal(0.0, 0.004, size=n_h)
        eth_r[0] = 0.0
        eth_c = 3000.0 * np.exp(np.cumsum(eth_r))
        eth_o = np.concatenate([[eth_c[0]], eth_c[:-1]])

        with tempfile.TemporaryDirectory() as tmp:
            root_1h = os.path.join(tmp, "crypto_1h")
            daily_root = os.path.join(tmp, "crypto")
            _, alt_u, alt_b = df1h._get_1h_dirs(root_1h)
            os.makedirs(os.path.join(daily_root, "ALT_USDT"), exist_ok=True)
            os.makedirs(os.path.join(daily_root, "ALT_BTC"), exist_ok=True)

            for sym, o, c, vol in [
                ("BTCUSDT", btc_o, btc_c, 1500.0),
                ("SOLUSDT", sol_o, sol_c, 80000.0),
                ("ETHUSDT", eth_o, eth_c, 10000.0),
            ]:
                v_arr = np.full(n_h, vol)
                v_arr[290:650] *= 2.0
                pd.DataFrame({
                    "timestamp": ts,
                    "open": o,
                    "high": np.maximum(o, c) * 1.003,
                    "low": np.minimum(o, c) * 0.997,
                    "close": c,
                    "volume": v_arr,
                    "quote_volume": c * v_arr,
                }).to_parquet(os.path.join(alt_u, f"{sym}.parquet"), index=False)

                if sym != "BTCUSDT":
                    bc = c / btc_c
                    bo = np.concatenate([[bc[0]], bc[:-1]])
                    pd.DataFrame({
                        "timestamp": ts,
                        "open": bo, "high": bc * 1.002, "low": bc * 0.998, "close": bc,
                        "volume": v_arr, "quote_volume": bc * v_arr,
                    }).to_parquet(os.path.join(alt_b, f"{sym[:-4]}BTC.parquet"), index=False)

            payload = run_full_1h_research_suite(
                start_date="2025-01-05",
                data_root_1h=root_1h,
                daily_data_root=daily_root,
                targets=("DYNAMIC_BASKET_1H", "SOLUSDT", "ETHUSDT"),
            )
            self.assertEqual(payload["targets_evaluated"], 3)
            self.assertTrue(os.path.exists(os.path.join(root_1h, "research_1h", "var_svar_1h_summary.json")))
            self.assertTrue(os.path.exists(os.path.join(root_1h, "research_1h", "var_svar_1h_irf_basket.csv")))
            self.assertLess(payload["basket_svar"]["granger_pvalue"], 0.01)


class TestHourlyStopsFundingAndWalkForward(unittest.TestCase):
    """Tests for exact 1H ATR stops, Futures Funding/OI archiver, Donchian/VolTarget & Walk-Forward."""

    def test_exact_1h_intraday_stop_and_live_monitor(self):
        import event_study as es
        from signals.generate_signals import evaluate_1h_intraday_stops

        with tempfile.TemporaryDirectory() as tmp:
            crypto_dir = os.path.join(tmp, "crypto")
            alt_u_daily = os.path.join(crypto_dir, "ALT_USDT")
            alt_u_1h = os.path.join(tmp, "crypto_1h", "ALT_USDT")
            os.makedirs(alt_u_daily, exist_ok=True)
            os.makedirs(alt_u_1h, exist_ok=True)

            # 20 daily bars with steady ATR ~ 4.0 (high-low = 4.0)
            dates = pd.date_range("2025-05-01", periods=20, freq="D")
            pd.DataFrame({
                "date": dates,
                "open": np.full(20, 100.0),
                "high": np.full(20, 102.0),
                "low": np.full(20, 98.0),
                "close": np.full(20, 100.0),
                "volume": np.full(20, 10000.0),
            }).to_csv(os.path.join(alt_u_daily, "SOLUSDT.csv"), index=False)

            # Day 2025-05-21 1H bars:
            # 00:00 -> dips to 95 (trough updates to 95 -> stop_level becomes 95 + 2*4 = 103)
            # 01:00 -> opens at 104 (gap-up above stop 103!) -> MUST fill at 104.0, NOT 103.0
            # 02:00 -> crashes back to 90 (daily close would miss this stop!)
            ts_1h = pd.date_range("2025-05-21 00:00:00", periods=4, freq="h")
            pd.DataFrame({
                "timestamp": ts_1h,
                "open": [100.0, 104.0, 96.0, 92.0],
                "high": [101.0, 105.0, 97.0, 93.0],
                "low": [95.0, 96.0, 90.0, 90.0],
                "close": [96.0, 97.0, 92.0, 91.0],
                "volume": [1000.0] * 4,
                "quote_volume": [100000.0] * 4,
            }).to_parquet(os.path.join(alt_u_1h, "SOLUSDT.parquet"), index=False)

            # 1) Test backtest engine 1H replay helper directly
            panel = es.MarketPanel(
                dates=dates,
                usdt_open=pd.DataFrame(),
                usdt_high=pd.DataFrame(),
                usdt_low=pd.DataFrame(),
                usdt_close=pd.DataFrame(),
                usdt_quote_vol=pd.DataFrame(),
                fresh_usdt=pd.DataFrame(),
                alt_btc_close=pd.DataFrame(),
                fresh_btc=pd.DataFrame(),
                daily_universe={},
                hourly_data_dir=alt_u_1h,
            )
            pos = {"symbol": "SOLUSDT", "side": "short", "trough": 100.0}
            fill_px = es._check_intraday_1h_atr_stop(panel, pos, pd.Timestamp("2025-05-21"), atr_val=4.0, atr_mult=2.0)
            self.assertEqual(fill_px, 104.0)
            self.assertEqual(pos["trough"], 95.0)

            # 2) Test live 1H stop monitor mutating state.json & writing jsonl
            state = {
                "positions": [{
                    "symbol": "SOLUSDT",
                    "side": "short",
                    "entry_price": 100.0,
                    "qty": 10.0,
                    "entry_date": "2025-05-20",
                    "trough": 100.0,
                }],
                "cash": 9000.0,
                "initial_cash": 10000.0,
                "realized_pnl": 0.0,
                "underperf_streaks": {"SOLUSDT_short": 1},
            }
            with open(os.path.join(crypto_dir, "state.json"), "w", encoding="utf-8") as f:
                json.dump(state, f)

            res = evaluate_1h_intraday_stops(
                crypto_dir=crypto_dir, hourly_usdt_dir=alt_u_1h, atr_period=14, atr_mult=2.0
            )
            self.assertEqual(len(res["triggered"]), 1)
            self.assertEqual(res["triggered"][0]["exit_price"], 104.0)
            self.assertAlmostEqual(res["triggered"][0]["trade_pnl"], -40.0, places=4)

            with open(os.path.join(crypto_dir, "state.json"), "r", encoding="utf-8") as f:
                updated_state = json.load(f)
            self.assertEqual(len(updated_state["positions"]), 0)
            self.assertAlmostEqual(updated_state["realized_pnl"], -40.0, places=4)
            self.assertTrue(os.path.exists(os.path.join(crypto_dir, "signals", "intraday_1h_stops.jsonl")))

    def test_funding_pnl_filter_donchian_and_vol_targeting(self):
        import event_study as es

        # Synthetic 140-day downtrend so Donchian breakdown & Short signals trigger cleanly
        dates = pd.date_range("2025-01-01", periods=140, freq="D")
        btc_c = np.concatenate([
            np.linspace(100000, 105000, 90),
            np.linspace(104000, 60000, 50),
        ])
        alt_a = np.concatenate([
            np.linspace(100, 105, 90),
            np.linspace(102, 35, 50),
        ])
        alt_b = np.concatenate([
            np.linspace(50, 52, 90),
            np.linspace(50, 15, 50),
        ])

        usdt_close = pd.DataFrame({"BTCUSDT": btc_c, "AAAUSDT": alt_a, "BBBUSDT": alt_b}, index=dates)
        usdt_open = usdt_close.shift(1).bfill()
        usdt_high = np.maximum(usdt_open, usdt_close) * 1.002
        usdt_low = np.minimum(usdt_open, usdt_close) * 0.998
        usdt_qvol = pd.DataFrame({"BTCUSDT": 1e9, "AAAUSDT": 5e7, "BBBUSDT": 4e7}, index=dates)
        fresh_u = pd.DataFrame(True, index=dates, columns=usdt_close.columns)
        alt_btc = pd.DataFrame({"AAABTC": alt_a / btc_c, "BBBBTC": alt_b / btc_c}, index=dates)
        fresh_b = pd.DataFrame(True, index=dates, columns=alt_btc.columns)

        # Extreme negative funding on AAAUSDT (-0.3% / day = -109.5% annualized -> shorts bleed & filter blocks it)
        # Positive funding on BBBUSDT (+0.1% / day = +36.5% annualized -> shorts RECEIVE funding!)
        funding_daily = pd.DataFrame(
            {"BTCUSDT": 0.0001, "AAAUSDT": -0.003, "BBBUSDT": 0.001},
            index=dates,
        )

        panel = es.MarketPanel(
            dates=dates,
            usdt_open=usdt_open,
            usdt_high=usdt_high,
            usdt_low=usdt_low,
            usdt_close=usdt_close,
            usdt_quote_vol=usdt_qvol,
            fresh_usdt=fresh_u,
            alt_btc_close=alt_btc,
            fresh_btc=fresh_b,
            daily_universe={},
            funding_daily=funding_daily,
        )

        # 1) Donchian breakdown with Funding Filter ON must block AAAUSDT (crowded negative funding)
        cfg_filt = es.StrategyConfig(
            start_date="2025-04-05",
            entry_mode="donchian",
            donchian_window=15,
            sma_period=20,
            roll_lookback=30,
            skew_window=30,
            use_vol_filter=False,
            use_funding_pnl=True,
            use_funding_filter=True,
            min_short_funding_3d_ann=-0.20,
            use_hourly_stops=False,
            basket_size=2,
        )
        res_filt = es.run_event_and_portfolio_study(panel, cfg_filt, compute_ci=False)
        self.assertGreater(len(res_filt["trades_df"]), 0)
        self.assertNotIn("AAAUSDT", set(res_filt["trades_df"]["symbol"]))
        # Shorts on BBBUSDT receive positive funding
        self.assertGreater(float(res_filt["trades_df"]["funding_pnl_usd"].sum()), 0.0)

        # 2) Volatility Targeting scales notional down vs identical equal-weight config when asset vol > target_ann_vol
        rng_v = np.random.default_rng(7)
        noise = rng_v.normal(0.0, 0.04, size=140)
        alt_b_vol = alt_b * np.exp(noise)
        panel_v = es.MarketPanel(
            dates=dates,
            usdt_open=pd.DataFrame({"BTCUSDT": usdt_open["BTCUSDT"], "AAAUSDT": usdt_open["AAAUSDT"], "BBBUSDT": pd.Series(alt_b_vol, index=dates).shift(1).bfill()}, index=dates),
            usdt_high=pd.DataFrame({"BTCUSDT": usdt_high["BTCUSDT"], "AAAUSDT": usdt_high["AAAUSDT"], "BBBUSDT": alt_b_vol * 1.01}, index=dates),
            usdt_low=pd.DataFrame({"BTCUSDT": usdt_low["BTCUSDT"], "AAAUSDT": usdt_low["AAAUSDT"], "BBBUSDT": alt_b_vol * 0.99}, index=dates),
            usdt_close=pd.DataFrame({"BTCUSDT": btc_c, "AAAUSDT": alt_a, "BBBUSDT": alt_b_vol}, index=dates),
            usdt_quote_vol=usdt_qvol,
            fresh_usdt=fresh_u,
            alt_btc_close=pd.DataFrame({"AAABTC": alt_a / btc_c, "BBBBTC": alt_b_vol / btc_c}, index=dates),
            fresh_btc=fresh_b,
            daily_universe={},
            funding_daily=funding_daily,
        )
        cfg_ew = es.StrategyConfig(
            start_date="2025-04-05",
            entry_mode="donchian",
            donchian_window=15,
            sma_period=20,
            roll_lookback=30,
            skew_window=30,
            use_vol_filter=False,
            use_vol_targeting=False,
            use_funding_filter=True,
            use_hourly_stops=False,
            basket_size=2,
        )
        cfg_vt = es.StrategyConfig(
            start_date="2025-04-05",
            entry_mode="donchian",
            donchian_window=15,
            sma_period=20,
            roll_lookback=30,
            skew_window=30,
            use_vol_filter=False,
            use_vol_targeting=True,
            target_ann_vol=0.10,
            use_funding_filter=True,
            use_hourly_stops=False,
            basket_size=2,
        )
        res_ew = es.run_event_and_portfolio_study(panel_v, cfg_ew, compute_ci=False)
        res_vt = es.run_event_and_portfolio_study(panel_v, cfg_vt, compute_ci=False)
        self.assertGreater(len(res_vt["trades_df"]), 0)
        self.assertLess(
            float(res_vt["trades_df"]["notional_usd"].iloc[0]),
            float(res_ew["trades_df"]["notional_usd"].iloc[0]),
        )

    def test_futures_archiver_preserves_history_beyond_30d(self):
        import futures_data_fetcher as fdf

        with tempfile.TemporaryDirectory() as tmp:
            _, _, sent_dir = fdf._get_futures_dirs(tmp)
            sent_path = os.path.join(sent_dir, "BTCUSDT.parquet")
            # Pre-seed an old 60-day-ago archived sentiment row
            old_df = pd.DataFrame([{
                "timestamp": pd.Timestamp("2025-01-01 00:00:00"),
                "open_interest": 50000.0,
                "open_interest_usd": 4.5e9,
                "top_trader_account_ls_ratio": 1.4,
                "top_trader_position_ls_ratio": 1.6,
                "global_account_ls_ratio": 1.8,
            }])
            fdf._merge_and_save_parquet(old_df, sent_path, fdf.SENTIMENT_COLS)

            # Merge a newer row (simulating Binance rolling 30d window that no longer has Jan 1)
            new_df = pd.DataFrame([{
                "timestamp": pd.Timestamp("2025-03-01 00:00:00"),
                "open_interest": 60000.0,
                "open_interest_usd": 5.1e9,
                "top_trader_account_ls_ratio": 1.2,
                "top_trader_position_ls_ratio": 1.3,
                "global_account_ls_ratio": 1.5,
            }])
            n_rows, mn, mx = fdf._merge_and_save_parquet(new_df, sent_path, fdf.SENTIMENT_COLS)
            self.assertEqual(n_rows, 2)
            self.assertIn("2025-01-01", mn)
            self.assertIn("2025-03-01", mx)

            audit = fdf.audit_futures_datasets(tmp)
            self.assertEqual(audit["sentiment_files"], 1)
            self.assertEqual(audit["sentiment_duplicates"], 0)

    def test_deflated_sharpe_ratio_penalizes_multiple_testing(self):
        import research_walkforward as rwf

        rng = np.random.default_rng(123)
        rets = pd.Series(rng.normal(0.0012, 0.015, size=250))
        dsr_1 = rwf.compute_deflated_sharpe_ratio(rets, n_trials=1)
        dsr_100 = rwf.compute_deflated_sharpe_ratio(rets, n_trials=100)
        self.assertGreater(dsr_1["dsr_probability"], dsr_100["dsr_probability"])
        self.assertGreater(dsr_100["expected_max_noise_sharpe"], 0.0)

    def test_vision_1d_parser_and_zero_survivorship_universe_builder(self):
        import backfill_vision_universe as bvu
        import event_study as es

        # 1) Parse both millisecond and post-2025 microsecond Vision 1D rows
        t1_ms = int(pd.Timestamp("2022-05-01", tz="UTC").timestamp() * 1000)
        t2_us = int(pd.Timestamp("2025-02-01", tz="UTC").timestamp() * 1_000_000)
        csv_text = (
            f"{t1_ms},80.0,85.0,75.0,78.0,100000.0,{t1_ms + 86399999},7800000.0,10,0,0,0\n"
            f"{t2_us},10.0,11.0,9.5,10.5,50000.0,{t2_us + 86399999000},525000.0,10,0,0,0\n"
        ).encode("utf-8")
        parsed = bvu.parse_vision_1d_csv_bytes(csv_text, max_closed_date=pd.Timestamp("2025-02-10"))
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed["date"].iloc[0], pd.Timestamp("2022-05-01"))
        self.assertEqual(parsed["date"].iloc[1], pd.Timestamp("2025-02-01"))
        self.assertFalse(bvu.is_eligible_alt_usdt("USDCUSDT"))
        self.assertFalse(bvu.is_eligible_alt_usdt("BTCUPUSDT"))
        self.assertTrue(bvu.is_eligible_alt_usdt("LUNAUSDT"))

        # 2) Build zero-survivorship universe including a delisted coin without ALT_BTC CSV
        with tempfile.TemporaryDirectory() as tmp:
            alt_u = os.path.join(tmp, "ALT_USDT")
            alt_b = os.path.join(tmp, "ALT_BTC")
            os.makedirs(alt_u, exist_ok=True)
            os.makedirs(alt_b, exist_ok=True)

            dates = pd.date_range("2022-04-01", periods=35, freq="D")
            pd.DataFrame({
                "date": dates.strftime("%Y-%m-%d"),
                "open": 40000.0, "high": 41000.0, "low": 39000.0, "close": 40000.0,
                "volume": 50000.0, "quote_volume": 2e9,
            }).to_csv(os.path.join(alt_u, "BTCUSDT.csv"), index=False)
            pd.DataFrame({
                "date": dates.strftime("%Y-%m-%d"),
                "open": 80.0, "high": 82.0, "low": 78.0, "close": 80.0,
                "volume": 2e6, "quote_volume": 1.6e8,
            }).to_csv(os.path.join(alt_u, "LUNAUSDT.csv"), index=False)

            vis_univ = bvu.build_vision_historical_universe(data_root=tmp, top_n=5, vol_window=15, min_active_days_in_window=5)
            self.assertIn("2022-04-20", vis_univ)
            self.assertIn("LUNAUSDT", vis_univ["2022-04-20"]["usdt_symbols"])

            # Load panel -> synthetic LUNABTC must be created automatically and source tagged vision_reconstructed
            panel = es.load_market_panel(data_root=tmp)
            self.assertIn("LUNABTC", panel.alt_btc_close.columns)
            u_map, _ = es.build_point_in_time_universes(panel, pd.DatetimeIndex([pd.Timestamp("2022-04-20")]), top_n=5)
            syms, src = u_map[pd.Timestamp("2022-04-20")]
            self.assertIn("LUNAUSDT", syms)
            self.assertEqual(src, "vision_reconstructed")

    def test_vision_futures_metrics_parser_resamples_5m_to_1h(self):
        import futures_data_fetcher as fdf

        csv_bytes = (
            "create_time,symbol,sum_open_interest,sum_open_interest_value,"
            "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
            "count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
            "2024-03-01 00:05:00,BTCUSDT,80000,5000000000,1.25,1.40,1.60,0.95\n"
            "2024-03-01 00:55:00,BTCUSDT,81000,5100000000,1.30,1.45,1.55,1.10\n"
            "2024-03-01 01:05:00,BTCUSDT,82000,5200000000,1.35,1.50,1.50,1.05\n"
        ).encode("utf-8")
        out = fdf.parse_vision_metrics_csv_bytes(csv_bytes)
        self.assertEqual(len(out), 2)
        self.assertEqual(out["timestamp"].iloc[0], pd.Timestamp("2024-03-01 00:00:00"))
        # Hour-end reading (00:55) wins for 00:00 bucket
        self.assertAlmostEqual(float(out["open_interest"].iloc[0]), 81000.0)
        self.assertAlmostEqual(float(out["top_trader_position_ls_ratio"].iloc[0]), 1.45)
        self.assertAlmostEqual(float(out["global_account_ls_ratio"].iloc[0]), 1.55)

    def test_3state_long_short_regime_and_structural_exit_invalidations(self):
        import event_study as es

        # 200 days: Bull trend (days 0..100) -> Bear trend (days 100..200)
        dates = pd.date_range("2024-01-01", periods=200, freq="D")
        btc_c = np.concatenate([
            np.linspace(40000, 75000, 100),
            np.linspace(74000, 42000, 100),
        ])
        # Alt outperforms BTC in Bull (high beta) and underperforms BTC in Bear
        alt_c = np.concatenate([
            np.linspace(50, 160, 100),
            np.linspace(155, 45, 100),
        ])

        usdt_close = pd.DataFrame({"BTCUSDT": btc_c, "SOLUSDT": alt_c}, index=dates)
        usdt_open = usdt_close.shift(1).bfill()
        usdt_high = np.maximum(usdt_open, usdt_close) * 1.005
        usdt_low = np.minimum(usdt_open, usdt_close) * 0.995
        usdt_qvol = pd.DataFrame({"BTCUSDT": 1e9, "SOLUSDT": 1e8}, index=dates)
        fresh_u = pd.DataFrame(True, index=dates, columns=usdt_close.columns)
        alt_btc = pd.DataFrame({"SOLBTC": alt_c / btc_c}, index=dates)
        fresh_b = pd.DataFrame(True, index=dates, columns=alt_btc.columns)

        panel = es.MarketPanel(
            dates=dates,
            usdt_open=usdt_open,
            usdt_high=usdt_high,
            usdt_low=usdt_low,
            usdt_close=usdt_close,
            usdt_quote_vol=usdt_qvol,
            fresh_usdt=fresh_u,
            alt_btc_close=alt_btc,
            fresh_btc=fresh_b,
            daily_universe={},
        )

        cfg = es.StrategyConfig(
            start_date="2024-02-20",
            allow_long=True,
            allow_short=True,
            entry_mode="regime_3state",
            exit_mode="daily_swing_invalidation",
            swing_exit_window=10,
            sma_period=30,
            roll_lookback=30,
            skew_window=30,
            use_vol_filter=False,
            use_basket_stop=False,
            use_vol_targeting=True,
            target_ann_vol=0.50,
            use_hourly_stops=False,
            basket_size=2,
        )
        res = es.run_event_and_portfolio_study(panel, cfg, compute_ci=False)
        tdf = res["trades_df"]
        self.assertGreater(len(tdf), 0)
        # Must capture BOTH Long leg during bull regime AND Short leg during bear regime
        self.assertIn("long", set(tdf["side"]))
        self.assertIn("short", set(tdf["side"]))
        self.assertGreater(res["portfolio_stats"]["tot_ret_pct"], 0.0)

    def test_futures_derivatives_filters_funding_whales_retails_oi(self):
        from dataclasses import replace
        import event_study as es
        import research_walkforward as rwf

        # 120-day clean bull trend so Long entries trigger repeatedly on AAAUSDT & BBBUSDT
        dates = pd.date_range("2024-01-01", periods=120, freq="D")
        btc_c = np.linspace(40000.0, 75000.0, 120)
        alt_a = np.linspace(100.0, 300.0, 120)  # stronger momentum -> picked first unless filtered
        alt_b = np.linspace(50.0, 125.0, 120)

        usdt_close = pd.DataFrame({"BTCUSDT": btc_c, "AAAUSDT": alt_a, "BBBUSDT": alt_b}, index=dates)
        usdt_open = usdt_close.shift(1).bfill()
        usdt_high = np.maximum(usdt_open, usdt_close) * 1.004
        usdt_low = np.minimum(usdt_open, usdt_close) * 0.996
        usdt_qvol = pd.DataFrame({"BTCUSDT": 1e9, "AAAUSDT": 8e7, "BBBUSDT": 6e7}, index=dates)
        fresh_u = pd.DataFrame(True, index=dates, columns=usdt_close.columns)
        alt_btc = pd.DataFrame({"AAABTC": alt_a / btc_c, "BBBBTC": alt_b / btc_c}, index=dates)
        fresh_b = pd.DataFrame(True, index=dates, columns=alt_btc.columns)

        # AAAUSDT: extreme positive funding (+0.15%/d = +54.75% ann), retail FOMO spike, whales dumping, OI crowding
        # BBBUSDT: healthy funding (+0.02%/d = +7.3% ann), retails cautious, whales accumulating, OI expanding steadily
        funding_daily = pd.DataFrame(
            {"BTCUSDT": 0.0002, "AAAUSDT": 0.0015, "BBBUSDT": 0.0002},
            index=dates,
        )

        # Build sentiment curves with a sustained exponential drift after day 55 so 20d log-z stays cleanly > +1.2 (or < -1.2)
        rng = np.random.default_rng(42)
        base_noise = rng.normal(0.0, 0.005, size=120)
        retail_a = np.concatenate([1.0 + base_noise[:55], np.geomspace(1.2, 18.0, 65)])
        retail_b = np.concatenate([1.5 + base_noise[:55], np.geomspace(1.4, 0.25, 65)])
        whale_a = np.concatenate([1.5 + base_noise[:55], np.geomspace(1.4, 0.25, 65)])
        whale_b = np.concatenate([1.0 + base_noise[:55], np.geomspace(1.2, 18.0, 65)])
        oi_a = np.concatenate([1e8 * (1.0 + base_noise[:55]), np.geomspace(1.2e8, 2e9, 65)])
        oi_b = np.concatenate([1e8 * (1.0 + base_noise[:55]), np.geomspace(1.05e8, 1.5e8, 65)])
        oi_btc = np.concatenate([1e10 * (1.0 + base_noise[:55]), np.geomspace(1.2e10, 2e11, 65)])

        # Also test Parquet loader `_load_daily_sentiment_matrices`
        with tempfile.TemporaryDirectory() as tmp:
            s_dir = os.path.join(tmp, "sentiment")
            os.makedirs(s_dir, exist_ok=True)
            for sym, oi_arr, wh_arr, rt_arr in [
                ("BTCUSDT", oi_btc, np.full(120, 1.2), np.full(120, 1.2)),
                ("AAAUSDT", oi_a, whale_a, retail_a),
                ("BBBUSDT", oi_b, whale_b, retail_b),
            ]:
                pd.DataFrame({
                    "timestamp": dates + pd.Timedelta(hours=23),
                    "open_interest": oi_arr / 100.0,
                    "open_interest_usd": oi_arr,
                    "top_trader_account_ls_ratio": wh_arr,
                    "top_trader_position_ls_ratio": wh_arr,
                    "global_account_ls_ratio": rt_arr,
                }).to_parquet(os.path.join(s_dir, f"{sym}.parquet"), index=False)

            oi_df, wh_df, rt_df = es._load_daily_sentiment_matrices(s_dir, dates, ["BTCUSDT", "AAAUSDT", "BBBUSDT"])
            self.assertIsNotNone(oi_df)
            self.assertIn("AAAUSDT", oi_df.columns)
            self.assertIn("BBBUSDT", wh_df.columns)
            self.assertIn("AAAUSDT", rt_df.columns)

        panel = es.MarketPanel(
            dates=dates,
            usdt_open=usdt_open,
            usdt_high=usdt_high,
            usdt_low=usdt_low,
            usdt_close=usdt_close,
            usdt_quote_vol=usdt_qvol,
            fresh_usdt=fresh_u,
            alt_btc_close=alt_btc,
            fresh_btc=fresh_b,
            daily_universe={},
            funding_daily=funding_daily,
            oi_usd_daily=oi_df,
            whale_pos_ls_daily=wh_df,
            retail_acc_ls_daily=rt_df,
        )

        base_cfg = es.StrategyConfig(
            start_date="2024-03-01",
            allow_long=True,
            allow_short=False,
            entry_mode="regime_3state",
            exit_mode="catastrophe_plus_regime",
            sma_period=20,
            roll_lookback=30,
            skew_window=30,
            sentiment_z_window=20,
            use_vol_filter=False,
            use_basket_stop=False,
            use_hourly_stops=False,
            basket_size=2,
        )

        # 1) Crowded-Long Funding filter blocks AAAUSDT (+54.75% ann > +30%), allows BBBUSDT
        res_lf = es.run_event_and_portfolio_study(
            panel, replace(base_cfg, use_long_funding_filter=True, max_long_funding_3d_ann=0.30), compute_ci=False
        )
        self.assertGreater(len(res_lf["trades_df"]), 0)
        self.assertNotIn("AAAUSDT", set(res_lf["trades_df"]["symbol"]))
        self.assertIn("BBBUSDT", set(res_lf["trades_df"]["symbol"]))

        # 2) Retail Contrarian FOMO filter blocks AAAUSDT (retail euphoric z > 1.0), allows BBBUSDT
        res_rc = es.run_event_and_portfolio_study(
            panel, replace(base_cfg, use_retail_contrarian_filter=True, retail_crowding_z=1.0), compute_ci=False
        )
        self.assertGreater(len(res_rc["trades_df"]), 0)
        self.assertNotIn("AAAUSDT", set(res_rc["trades_df"]["symbol"]))

        # 3) Whale Follow & Whale-vs-Retail Divergence block AAAUSDT (whales dumping), allow BBBUSDT
        res_wf = es.run_event_and_portfolio_study(
            panel, replace(base_cfg, use_whale_follow_filter=True, whale_follow_z=0.0), compute_ci=False
        )
        self.assertNotIn("AAAUSDT", set(res_wf["trades_df"]["symbol"]))
        res_div = es.run_event_and_portfolio_study(
            panel, replace(base_cfg, use_whale_retail_div_filter=True, whale_retail_div_z=0.0), compute_ci=False
        )
        self.assertNotIn("AAAUSDT", set(res_div["trades_df"]["symbol"]))

        # 4) OI Crowding Liquidation Avoidance blocks AAAUSDT (high OI z + high funding), allows BBBUSDT
        res_oic = es.run_event_and_portfolio_study(
            panel, replace(base_cfg, use_oi_crowding_filter=True, oi_crowding_z=1.0), compute_ci=False
        )
        self.assertNotIn("AAAUSDT", set(res_oic["trades_df"]["symbol"]))

        # 5) BTC Market-Wide Leverage Gate pauses ALL alt Longs when BTC OI z > 1.0 & BTC funding > +25% ann
        panel_btc_hot = es.MarketPanel(
            dates=dates,
            usdt_open=usdt_open,
            usdt_high=usdt_high,
            usdt_low=usdt_low,
            usdt_close=usdt_close,
            usdt_quote_vol=usdt_qvol,
            fresh_usdt=fresh_u,
            alt_btc_close=alt_btc,
            fresh_btc=fresh_b,
            daily_universe={},
            funding_daily=pd.DataFrame({"BTCUSDT": 0.0012, "AAAUSDT": 0.0002, "BBBUSDT": 0.0002}, index=dates),
            oi_usd_daily=oi_df,
            whale_pos_ls_daily=wh_df,
            retail_acc_ls_daily=rt_df,
        )
        res_gate = es.run_event_and_portfolio_study(
            panel_btc_hot,
            replace(base_cfg, use_btc_leverage_gate=True, btc_oi_crowding_z=1.0, btc_max_long_funding_3d_ann=0.25),
            compute_ci=False,
        )
        self.assertEqual(len(res_gate["trades_df"]), 0)

        # 6) Futures Derivatives Ablation table produces all 11 isolated & combo rows
        ab_df = rwf.run_futures_derivatives_ablation(panel, start_date="2024-03-01")
        self.assertEqual(len(ab_df), 11)
        self.assertIn("delta_ret_pct", ab_df.columns)
        self.assertIn("delta_sharpe", ab_df.columns)

    def test_multi_horizon_secular_gate_risk_adj_rank_and_long_btc(self):
        import event_study as es
        import research_walkforward as rwf

        # 260 days: Strong secular BTC uptrend (days 0..170), brief mid-bull pullback (170..200)
        # where BTC drops below SMA(30) & SMA(60) while STAYING ABOVE SMA(120), then resumes rally (200..260).
        dates = pd.date_range("2023-06-01", periods=260, freq="D")
        btc_c = np.concatenate([
            np.linspace(25000.0, 68000.0, 170),
            np.linspace(67500.0, 56000.0, 30),  # pulls below SMA30 (~63k) & SMA60 (~60k), stays above SMA120 (~53k)
            np.linspace(57000.0, 82000.0, 60),
        ])
        # STEADYUSDT: smooth trend with low vol; NOISYUSDT: identical endpoint return but huge daily whipsaw
        steady = np.linspace(50.0, 220.0, 260)
        rng = np.random.default_rng(123)
        wiggle = np.sin(np.arange(260) * 1.3) * 0.14
        noisy = steady * (1.0 + wiggle)

        usdt_close = pd.DataFrame({"BTCUSDT": btc_c, "STEADYUSDT": steady, "NOISYUSDT": noisy}, index=dates)
        usdt_open = usdt_close.shift(1).bfill()
        usdt_high = np.maximum(usdt_open, usdt_close) * 1.005
        usdt_low = np.minimum(usdt_open, usdt_close) * 0.995
        usdt_qvol = pd.DataFrame({"BTCUSDT": 1e9, "STEADYUSDT": 8e7, "NOISYUSDT": 8e7}, index=dates)
        fresh_u = pd.DataFrame(True, index=dates, columns=usdt_close.columns)
        alt_btc = pd.DataFrame({"STEADYBTC": steady / btc_c, "NOISYBTC": noisy / btc_c}, index=dates)
        fresh_b = pd.DataFrame(True, index=dates, columns=alt_btc.columns)

        panel = es.MarketPanel(
            dates=dates,
            usdt_open=usdt_open,
            usdt_high=usdt_high,
            usdt_low=usdt_low,
            usdt_close=usdt_close,
            usdt_quote_vol=usdt_qvol,
            fresh_usdt=fresh_u,
            alt_btc_close=alt_btc,
            fresh_btc=fresh_b,
            daily_universe={},
        )

        # 1) Secular gate blocks counter-trend shorts during the mid-bull dip (days 170..200)
        cfg_gate = es.StrategyConfig(
            start_date="2023-11-01",
            allow_long=True,
            allow_short=True,
            entry_mode="multi_horizon",
            mh_fast_sma=30,
            mh_med_sma=60,
            mh_slow_sma=120,
            mh_secular_gate=True,
            exit_mode="asymmetric_structural",
            sma_period=60,
            alt_rank_window=30,
            alt_rank_mode="risk_adj",
            use_vol_filter=False,
            use_basket_stop=False,
            use_hourly_stops=False,
            basket_size=1,
        )
        res_gate = es.run_event_and_portfolio_study(panel, cfg_gate, compute_ci=False)
        self.assertEqual(res_gate["portfolio_stats"]["n_short_trades"], 0)
        self.assertGreater(res_gate["portfolio_stats"]["n_long_trades"], 0)
        # Risk-adjusted ranking must pick STEADYUSDT over noisy coin on first slot
        self.assertEqual(res_gate["trades_df"].iloc[0]["symbol"], "STEADYUSDT")

        # 2) long_btc_only buys BTCUSDT directly in Bull regime, and Spot-Long pays 0% funding while Perp-Long pays funding
        panel_f = es.MarketPanel(
            dates=dates,
            usdt_open=usdt_open,
            usdt_high=usdt_high,
            usdt_low=usdt_low,
            usdt_close=usdt_close,
            usdt_quote_vol=usdt_qvol,
            fresh_usdt=fresh_u,
            alt_btc_close=alt_btc,
            fresh_btc=fresh_b,
            daily_universe={},
            funding_daily=pd.DataFrame({"BTCUSDT": 0.001, "STEADYUSDT": 0.001, "NOISYUSDT": 0.001}, index=dates),
        )
        cfg_btc_spot = es.StrategyConfig(
            start_date="2023-11-01",
            allow_long=True,
            allow_short=True,
            entry_mode="multi_horizon",
            mh_secular_gate=True,
            long_btc_only=True,
            exit_mode="catastrophe_plus_regime",
            sma_period=60,
            use_vol_filter=False,
            use_basket_stop=False,
            use_hourly_stops=False,
            use_funding_pnl=True,
            spot_long_zero_funding=True,
            basket_size=6,
        )
        res_btc = es.run_event_and_portfolio_study(panel_f, cfg_btc_spot, compute_ci=False)
        self.assertGreater(len(res_btc["trades_df"]), 0)
        self.assertEqual(set(res_btc["trades_df"]["symbol"]), {"BTCUSDT"})
        self.assertEqual(float(res_btc["trades_df"]["funding_pnl_usd"].sum()), 0.0)

        cfg_btc_perp = es.StrategyConfig(
            start_date="2023-11-01",
            allow_long=True,
            allow_short=True,
            entry_mode="multi_horizon",
            mh_secular_gate=True,
            long_btc_only=True,
            exit_mode="catastrophe_plus_regime",
            sma_period=60,
            use_vol_filter=False,
            use_basket_stop=False,
            use_hourly_stops=False,
            use_funding_pnl=True,
            spot_long_zero_funding=False,
            basket_size=6,
        )
        res_btc_perp = es.run_event_and_portfolio_study(panel_f, cfg_btc_perp, compute_ci=False)
        self.assertLess(float(res_btc_perp["trades_df"]["funding_pnl_usd"].sum()), 0.0)

        # 3) Multi-Horizon CTA study runner returns all 13 rows (M0..M12) with yearly return columns
        cta_df = rwf.run_multi_horizon_cta_study(panel, start_date="2023-11-01")
        self.assertEqual(len(cta_df), 13)
        self.assertIn("delta_sharpe", cta_df.columns)
        self.assertIn("ret_2024", cta_df.columns)

        # 4) SMA Plateau & BTC Alpha/Beta Attribution study returns BTC benchmark + SMA rows + Ensembles
        plat_df = rwf.run_sma_plateau_and_btc_attribution(
            panel, start_date="2023-11-01", sma_values=(40, 60, 75)
        )
        # 1 BTC B&H + (3 SMAs + 1 Ensemble) * 2 rank modes = 9 rows
        self.assertEqual(len(plat_df), 9)
        self.assertIn("beta_btc", plat_df.columns)
        self.assertIn("alpha_ann_pct", plat_df.columns)
        self.assertIn("down_cap_pct", plat_df.columns)
        self.assertAlmostEqual(float(plat_df.iloc[0]["beta_btc"]), 1.0, places=3)

    def test_market_neutral_range_spread_and_ensemble_40_50_60(self):
        import event_study as es
        import research_walkforward as rwf

        # 180 days: BTC ranges sideways around 60k while WEAKUSDT steadily bleeds (-50%) against BTC
        dates = pd.date_range("2024-01-01", periods=180, freq="D")
        btc_c = 60000.0 + 2500.0 * np.sin(np.arange(180) * 0.22)
        weak_alt = np.linspace(100.0, 45.0, 180)

        usdt_close = pd.DataFrame({"BTCUSDT": btc_c, "WEAKUSDT": weak_alt}, index=dates)
        usdt_open = usdt_close.shift(1).bfill()
        usdt_high = np.maximum(usdt_open, usdt_close) * 1.004
        usdt_low = np.minimum(usdt_open, usdt_close) * 0.996
        usdt_qvol = pd.DataFrame({"BTCUSDT": 1e9, "WEAKUSDT": 5e7}, index=dates)
        fresh_u = pd.DataFrame(True, index=dates, columns=usdt_close.columns)
        alt_btc = pd.DataFrame({"WEAKBTC": weak_alt / btc_c}, index=dates)
        fresh_b = pd.DataFrame(True, index=dates, columns=alt_btc.columns)
        funding_daily = pd.DataFrame({"BTCUSDT": 0.0004, "WEAKUSDT": 0.0005}, index=dates)

        panel = es.MarketPanel(
            dates=dates,
            usdt_open=usdt_open,
            usdt_high=usdt_high,
            usdt_low=usdt_low,
            usdt_close=usdt_close,
            usdt_quote_vol=usdt_qvol,
            fresh_usdt=fresh_u,
            alt_btc_close=alt_btc,
            fresh_btc=fresh_b,
            daily_universe={},
            funding_daily=funding_daily,
        )

        # 1) Always-on market-neutral spread holds Long Spot BTC (0% funding) + Short Perp WEAKUSDT (+funding) and profits in range
        cfg_ao = es.StrategyConfig(
            start_date="2024-03-20",
            allow_long=True,
            allow_short=True,
            entry_mode="always_on_spread",
            exit_mode="catastrophe_plus_regime",
            sma_period=40,
            alt_rank_window=20,
            alt_rank_mode="risk_adj",
            use_vol_filter=False,
            use_basket_stop=False,
            use_hourly_stops=False,
            use_vol_targeting=True,
            target_ann_vol=0.50,
            use_funding_pnl=True,
            spot_long_zero_funding=True,
            basket_size=1,
        )
        res_ao = es.run_event_and_portfolio_study(panel, cfg_ao, compute_ci=False)
        tdf_ao = res_ao["trades_df"]
        self.assertIn("BTCUSDT", set(tdf_ao["symbol"]))
        self.assertIn("WEAKUSDT", set(tdf_ao["symbol"]))
        # Spot BTC Long pays 0 funding; Perp WEAKUSDT Short receives positive funding
        btc_fund = float(tdf_ao.loc[tdf_ao["symbol"] == "BTCUSDT", "funding_pnl_usd"].sum())
        alt_fund = float(tdf_ao.loc[tdf_ao["symbol"] == "WEAKUSDT", "funding_pnl_usd"].sum())
        self.assertEqual(btc_fund, 0.0)
        self.assertGreater(alt_fund, 0.0)
        self.assertGreater(res_ao["portfolio_stats"]["tot_ret_pct"], 0.0)

        # 2) Full Range Spread & Ensemble 40/50/60 study returns all 13 rows (BTC B&H + R1..R12)
        rng_df = rwf.run_range_spread_and_ensemble_study(panel, start_date="2024-03-20")
        self.assertEqual(len(rng_df), 13)
        self.assertIn("R4_M12_Ensemble_40_50_60_TrendOnly", set(rng_df["variant"]))
        self.assertIn("R9_Ens_40_50_60_Plus_NeutralSpread_Full", set(rng_df["variant"]))
        self.assertIn("R11_Blend_70pct_Ens405060_30pct_AlwaysOnSpread", set(rng_df["variant"]))

    def test_multi_sma_3pocket_ensemble_backtest_and_live_signals(self):
        import event_study as es
        from signals.generate_signals import generate_multi_sma_cta_signals, evaluate_1h_intraday_stops

        # 200 days: 110d clean Bull (BTC rallies) -> 90d clean Bear (BTC drops, ALT crashes faster)
        dates = pd.date_range("2024-01-01", periods=200, freq="D")
        btc_c = np.concatenate([
            np.linspace(40000.0, 72000.0, 110),
            np.linspace(71000.0, 38000.0, 90),
        ])
        alt_c = np.concatenate([
            np.linspace(100.0, 190.0, 110),
            np.linspace(185.0, 45.0, 90),
        ])
        usdt_close = pd.DataFrame({"BTCUSDT": btc_c, "SOLUSDT": alt_c}, index=dates)
        usdt_open = usdt_close.shift(1).bfill()
        usdt_high = np.maximum(usdt_open, usdt_close) * 1.005
        usdt_low = np.minimum(usdt_open, usdt_close) * 0.995
        usdt_qvol = pd.DataFrame({"BTCUSDT": 1e9, "SOLUSDT": 8e7}, index=dates)
        fresh_u = pd.DataFrame(True, index=dates, columns=usdt_close.columns)
        alt_btc = pd.DataFrame({"SOLBTC": alt_c / btc_c}, index=dates)
        fresh_b = pd.DataFrame(True, index=dates, columns=alt_btc.columns)

        panel = es.MarketPanel(
            dates=dates,
            usdt_open=usdt_open,
            usdt_high=usdt_high,
            usdt_low=usdt_low,
            usdt_close=usdt_close,
            usdt_quote_vol=usdt_qvol,
            fresh_usdt=fresh_u,
            alt_btc_close=alt_btc,
            fresh_btc=fresh_b,
            daily_universe={},
        )

        # 1) Backtest Multi-SMA 3-pocket engine (`1/3 SMA40 + 1/3 SMA50 + 1/3 SMA60`)
        base_cfg = es.StrategyConfig(
            start_date="2024-03-15",
            allow_long=True,
            allow_short=True,
            basket_size=6,
            long_btc_only=True,
            entry_mode="regime_3state",
            exit_mode="catastrophe_plus_regime",
            alt_rank_window=30,
            alt_rank_mode="risk_adj",
            use_vol_filter=False,
            use_basket_stop=False,
            use_vol_targeting=True,
            target_ann_vol=0.50,
            use_hourly_stops=False,
        )
        ens_res = es.run_multi_sma_ensemble_study(panel, base_cfg, smas=(40, 50, 60))
        self.assertIn("Momentum_Equity", ens_res["equity_df"].columns)
        self.assertIn("Equity_SMA40", ens_res["equity_df"].columns)
        self.assertIn("Equity_SMA50", ens_res["equity_df"].columns)
        self.assertIn("Equity_SMA60", ens_res["equity_df"].columns)
        self.assertEqual(set(ens_res["trades_df"]["pocket_sma"]), {40, 50, 60})
        self.assertGreater(ens_res["portfolio_stats"]["tot_ret_pct"], 0.0)

        # 2) Live 3-pocket Hybrid CTA signal generator on Bull end-of-panel (day 105) -> Core Spot BTC + Fresh Spot SOL
        # Make SOLUSDT break out fresh above SOLBTC SMA only in the last 8 days before day 105
        sol_bull = np.concatenate([
            np.linspace(100.0, 120.0, 97),
            np.linspace(125.0, 220.0, 8),
        ])
        usdt_close_b = pd.DataFrame({"BTCUSDT": btc_c[:105], "SOLUSDT": sol_bull}, index=dates[:105])
        usdt_open_b = usdt_close_b.shift(1).bfill()
        alt_btc_b = pd.DataFrame({"SOLBTC": sol_bull / btc_c[:105]}, index=dates[:105])
        bull_panel = es.MarketPanel(
            dates=dates[:105],
            usdt_open=usdt_open_b,
            usdt_high=np.maximum(usdt_open_b, usdt_close_b) * 1.005,
            usdt_low=np.minimum(usdt_open_b, usdt_close_b) * 0.995,
            usdt_close=usdt_close_b,
            usdt_quote_vol=usdt_qvol.iloc[:105],
            fresh_usdt=fresh_u.iloc[:105],
            alt_btc_close=alt_btc_b,
            fresh_btc=fresh_b.iloc[:105],
            daily_universe={},
        )
        with tempfile.TemporaryDirectory() as tmp:
            crypto_dir = os.path.join(tmp, "crypto")
            os.makedirs(crypto_dir, exist_ok=True)
            init_state = {"positions": [], "cash": 9000.0, "initial_cash": 9000.0, "realized_pnl": 0.0, "underperf_streaks": {}}
            rep_bull, st_bull = generate_multi_sma_cta_signals(
                panel=bull_panel, state=init_state, smas=(40, 50, 60), crypto_dir=crypto_dir, save_outputs=True
            )
            # Each of the 3 pockets opens 1 Core Spot BTCUSDT + 1 Fresh Spot SOLUSDT = 6 entries!
            self.assertEqual(len(rep_bull["entries"]), 6)
            self.assertEqual({e["pocket_sma"] for e in rep_bull["entries"]}, {40, 50, 60})
            self.assertEqual({e["symbol"] for e in rep_bull["entries"]}, {"BTCUSDT", "SOLUSDT"})
            self.assertEqual({e["venue"] for e in rep_bull["entries"]}, {"spot"})
            self.assertEqual({p["atr_mult"] for p in st_bull["positions"]}, {4.0})
            sol_fast_exits = {p["pocket_sma"]: p.get("fast_exit_sma") for p in st_bull["positions"] if p["symbol"] == "SOLUSDT"}
            self.assertEqual(sol_fast_exits, {40: 20, 50: 25, 60: 30})

            # 3) Live 3-pocket CTA on Bear end-of-panel (day 200) -> exits all 6 Longs (3 BTC + 3 SOL) and opens Short SOLUSDT
            rep_bear, st_bear = generate_multi_sma_cta_signals(
                panel=panel, state=st_bull, smas=(40, 50, 60), crypto_dir=crypto_dir, save_outputs=True
            )
            self.assertEqual(len(rep_bear["exits"]), 6)
            self.assertEqual(len(rep_bear["entries"]), 3)
            self.assertEqual({e["symbol"] for e in rep_bear["entries"]}, {"SOLUSDT"})
            self.assertEqual({e["side"] for e in rep_bear["entries"]}, {"short"})
            self.assertEqual({e["venue"] for e in rep_bear["entries"]}, {"perp"})

            # 4) Verify 1H stop respects per-position atr_mult=4.0 and credits pocket cash when triggered
            alt_u_daily = os.path.join(crypto_dir, "ALT_USDT")
            alt_u_1h = os.path.join(tmp, "crypto_1h", "ALT_USDT")
            os.makedirs(alt_u_daily, exist_ok=True)
            os.makedirs(alt_u_1h, exist_ok=True)
            pd.DataFrame({
                "date": dates[-25:],
                "open": np.full(25, 45.0), "high": np.full(25, 46.0), "low": np.full(25, 44.0), "close": np.full(25, 45.0),
                "volume": np.full(25, 10000.0),
            }).to_csv(os.path.join(alt_u_daily, "SOLUSDT.csv"), index=False)  # ATR = 2.0 -> 4xATR stop = 45 + 8 = 53
            # Bar 1 spikes to 50 (would hit 2xATR=49, must NOT hit 4xATR=53); Bar 2 spikes to 54 (MUST hit 4xATR=53)
            next_day = dates[-1] + pd.Timedelta(days=1)
            pd.DataFrame({
                "timestamp": pd.date_range(next_day, periods=2, freq="h"),
                "open": [45.0, 48.0], "high": [50.0, 54.0], "low": [45.0, 47.0], "close": [48.0, 52.0],
                "volume": [1000.0, 1000.0], "quote_volume": [48000.0, 52000.0],
            }).to_parquet(os.path.join(alt_u_1h, "SOLUSDT.parquet"), index=False)

            cash_before = st_bear["cash"]
            stop_res = evaluate_1h_intraday_stops(crypto_dir=crypto_dir, hourly_usdt_dir=alt_u_1h, atr_period=14, atr_mult=2.0)
            self.assertEqual(len(stop_res["triggered"]), 3)
            self.assertEqual(stop_res["triggered"][0]["exit_price"], 53.0)  # proved 4.0x ATR used, not 2.0x!
            self.assertEqual(stop_res["triggered"][0]["reason"], "atr_catastrophe_stop_1h")
            with open(os.path.join(crypto_dir, "state.json"), "r", encoding="utf-8") as f:
                st_after = json.load(f)
            self.assertGreater(st_after["cash"], cash_before)
            self.assertAlmostEqual(
                st_after["cash"],
                sum(v["cash"] for v in st_after["pockets"].values()),
                places=3,
            )

    def test_live_paper_order_merge_hourly_mtm_and_reconciliation(self):
        from execution.binance_executor import execute_signals
        from signals.generate_signals import evaluate_1h_intraday_stops
        from monitoring.portfolio_tracker import (
            enrich_positions_mark_to_market,
            get_intraday_nav_history,
            get_unified_order_history,
            update_intraday_monitoring,
        )

        with tempfile.TemporaryDirectory() as tmp:
            crypto_dir = os.path.join(tmp, "crypto")
            alt_u_daily = os.path.join(crypto_dir, "ALT_USDT")
            alt_u_1h = os.path.join(tmp, "crypto_1h", "ALT_USDT")
            os.makedirs(alt_u_daily, exist_ok=True)
            os.makedirs(alt_u_1h, exist_ok=True)

            # Seed daily CSVs (for ATR=0.40 on UNIUSDT and BTCUSDT close)
            dates = pd.date_range("2026-11-15", periods=25, freq="D")
            pd.DataFrame({
                "date": dates.strftime("%Y-%m-%d"),
                "open": np.full(25, 4.0), "high": np.full(25, 4.2), "low": np.full(25, 3.8), "close": np.full(25, 4.0),
                "volume": np.full(25, 100000.0),
            }).to_csv(os.path.join(alt_u_daily, "UNIUSDT.csv"), index=False)
            pd.DataFrame({
                "date": dates.strftime("%Y-%m-%d"),
                "open": np.full(25, 90000.0), "high": np.full(25, 91000.0), "low": np.full(25, 89000.0), "close": np.full(25, 90000.0),
                "volume": np.full(25, 10000.0),
            }).to_csv(os.path.join(alt_u_daily, "BTCUSDT.csv"), index=False)

            # Seed 1H Parquets (UNIUSDT drops from 4.0 -> 3.60 -> Short profit = +10%)
            h_ts = pd.date_range("2026-12-10 00:00:00", periods=4, freq="h")
            pd.DataFrame({
                "timestamp": h_ts,
                "open": [4.00, 3.90, 3.80, 3.70],
                "high": [4.05, 3.95, 3.85, 3.75],
                "low": [3.85, 3.75, 3.65, 3.55],
                "close": [3.90, 3.80, 3.70, 3.60],
                "volume": [1000.0] * 4,
                "quote_volume": [3800.0] * 4,
            }).to_parquet(os.path.join(alt_u_1h, "UNIUSDT.parquet"), index=False)
            pd.DataFrame({
                "timestamp": h_ts,
                "open": [90000.0] * 4, "high": [90500.0] * 4, "low": [89500.0] * 4, "close": [90100.0] * 4,
                "volume": [100.0] * 4, "quote_volume": [9000000.0] * 4,
            }).to_parquet(os.path.join(alt_u_1h, "BTCUSDT.parquet"), index=False)

            # 1) execute_signals preserves pocket_sma & does NOT wipe orders on same-day empty rerun
            sig_rep = {
                "date": "2026-12-09",
                "entries": [
                    {"symbol": "UNIUSDT", "side": "short", "pocket_sma": 40, "venue": "perp", "qty": 100.0, "entry_price": 4.0, "size_cash": 400.0},
                    {"symbol": "UNIUSDT", "side": "short", "pocket_sma": 50, "venue": "perp", "qty": 100.0, "entry_price": 4.0, "size_cash": 400.0},
                ],
                "exits": [],
            }
            log1 = execute_signals(sig_rep, dry_run=True, crypto_dir=crypto_dir)
            self.assertEqual(len(log1["orders"]), 2)
            self.assertEqual({o["pocket_sma"] for o in log1["orders"]}, {40, 50})

            # Re-run on same date with empty entries/exits -> MUST preserve the 2 original orders!
            log2 = execute_signals({"date": "2026-12-09", "entries": [], "exits": []}, dry_run=True, crypto_dir=crypto_dir)
            self.assertEqual(len(log2["orders"]), 2)

            # 2) Seed state.json with 3 open positions (2 logged + 1 legacy unlogged in SMA 60)
            state = {
                "initial_cash": 10000.0,
                "cash": 8800.0,
                "realized_pnl": 0.0,
                "pockets": {
                    "40": {"cash": 2933.33, "regime": "BEAR"},
                    "50": {"cash": 2933.33, "regime": "BEAR"},
                    "60": {"cash": 2933.34, "regime": "BEAR"},
                },
                "positions": [
                    {"symbol": "UNIUSDT", "side": "short", "pocket_sma": 40, "venue": "perp", "atr_mult": 4.0, "entry_price": 4.0, "qty": 100.0, "entry_date": "2026-12-09", "trough": 4.0},
                    {"symbol": "UNIUSDT", "side": "short", "pocket_sma": 50, "venue": "perp", "atr_mult": 4.0, "entry_price": 4.0, "qty": 100.0, "entry_date": "2026-12-09", "trough": 4.0},
                    {"symbol": "UNIUSDT", "side": "short", "pocket_sma": 60, "venue": "perp", "atr_mult": 4.0, "entry_price": 4.0, "qty": 100.0, "entry_date": "2026-12-09", "trough": 4.0},
                ],
            }
            with open(os.path.join(crypto_dir, "state.json"), "w", encoding="utf-8") as f:
                json.dump(state, f)

            # 3) Hourly 1H stop check updates trough & telemetry on surviving positions
            stop_res = evaluate_1h_intraday_stops(crypto_dir=crypto_dir, hourly_usdt_dir=alt_u_1h, atr_period=14, atr_mult=4.0)
            self.assertEqual(stop_res["checked"], 3)
            self.assertEqual(len(stop_res["triggered"]), 0)

            # 4) Multiple hourly monitoring snapshots produce multiple intraday NAV points on the same day
            s1 = update_intraday_monitoring(crypto_dir=crypto_dir, hourly_usdt_dir=alt_u_1h, source="dag_1h", now_utc="2026-12-10T04:05:00Z")
            s2 = update_intraday_monitoring(crypto_dir=crypto_dir, hourly_usdt_dir=alt_u_1h, source="dag_1h", now_utc="2026-12-10T05:05:00Z")
            self.assertAlmostEqual(s1["unrealized_pnl"], 120.0, places=2)  # 3 * (4.0 - 3.6) * 100 = +$120
            self.assertAlmostEqual(s2["nav"], 10120.0, places=2)
            intra_df = get_intraday_nav_history(crypto_dir=crypto_dir)
            self.assertEqual(len(intra_df), 2)

            # 5) Enriched MtM + Unified order history reconciliation detects the 1 unlogged position cleanly
            with open(os.path.join(crypto_dir, "state.json"), "r", encoding="utf-8") as f:
                st_reloaded = json.load(f)
            enr, msum = enrich_positions_mark_to_market(st_reloaded, crypto_dir=crypto_dir, hourly_usdt_dir=alt_u_1h)
            self.assertEqual(len(enr), 3)
            self.assertAlmostEqual(enr[0]["mark_price"], 3.60, places=4)
            self.assertAlmostEqual(enr[0]["unrealized_pnl_pct"], 10.0, places=2)
            self.assertGreater(enr[0]["stop_price"], 3.60)
            self.assertGreater(enr[0]["distance_to_stop_pct"], 0.0)
            self.assertAlmostEqual(msum["nav"], 10120.0, places=2)

            orders_df, recon = get_unified_order_history(crypto_dir=crypto_dir, state=st_reloaded)
            self.assertEqual(len(orders_df), 2)
            self.assertEqual(recon["n_open_positions"], 3)
            self.assertEqual(len(recon["unlogged_open_positions"]), 1)
            self.assertEqual(recon["unlogged_open_positions"][0]["pocket"], "SMA 60")

    def test_long_altcoin_filters_hybrid_core_and_ablation_runner(self):
        import event_study as es
        import research_walkforward as rwf

        dates = pd.date_range("2024-01-01", periods=220, freq="D")
        btc_c = np.linspace(40000.0, 68000.0, 220)
        # CLEANUSDT lags BTC until day 140 (after 130d warmup), then breaks out cleanly -> fresh & not overextended
        clean_c = np.concatenate([
            np.linspace(100.0, 120.0, 140),
            np.linspace(120.0, 260.0, 80),
        ])
        # FOMOUSDT spikes vertically +250% in 2 days on day 140 -> blocked by No-FOMO (ALT/BTC ext > +20%)
        fomo_c = np.concatenate([
            np.linspace(50.0, 60.0, 140),
            np.array([150.0, 220.0]),
            np.linspace(210.0, 70.0, 78),
        ])

        usdt_close = pd.DataFrame({"BTCUSDT": btc_c, "CLEANUSDT": clean_c, "FOMOUSDT": fomo_c}, index=dates)
        usdt_open = usdt_close.shift(1).bfill()
        usdt_high = np.maximum(usdt_open, usdt_close) * 1.005
        usdt_low = np.minimum(usdt_open, usdt_close) * 0.995
        usdt_qvol = pd.DataFrame({"BTCUSDT": 1e9, "CLEANUSDT": 8e7, "FOMOUSDT": 9e7}, index=dates)
        fresh_u = pd.DataFrame(True, index=dates, columns=usdt_close.columns)
        alt_btc = pd.DataFrame({"CLEANBTC": clean_c / btc_c, "FOMOBTC": fomo_c / btc_c}, index=dates)
        fresh_b = pd.DataFrame(True, index=dates, columns=alt_btc.columns)

        panel = es.MarketPanel(
            dates=dates,
            usdt_open=usdt_open,
            usdt_high=usdt_high,
            usdt_low=usdt_low,
            usdt_close=usdt_close,
            usdt_quote_vol=usdt_qvol,
            fresh_usdt=fresh_u,
            alt_btc_close=alt_btc,
            fresh_btc=fresh_b,
            daily_universe={},
        )

        # Hybrid 60% Core Spot BTC + 40% Fresh/No-FOMO Alts with Fast SMA20 Exit must hold BOTH BTCUSDT & CLEANUSDT
        cfg_hyb = es.StrategyConfig(
            start_date="2024-05-15",
            allow_long=True,
            allow_short=False,
            basket_size=6,
            long_basket_size=2,
            long_btc_only=False,
            long_btc_core_weight=0.60,
            long_max_breakout_age=15,
            long_max_alt_btc_ext=0.20,
            long_min_ker_30d=0.25,
            long_fast_exit_sma=20,
            entry_mode="regime_3state",
            exit_mode="catastrophe_plus_regime",
            sma_period=40,
            alt_rank_window=20,
            alt_rank_mode="risk_adj",
            use_vol_filter=False,
            use_basket_stop=False,
            use_hourly_stops=False,
            use_vol_targeting=True,
            target_ann_vol=0.50,
        )
        res_hyb = es.run_event_and_portfolio_study(panel, cfg_hyb, compute_ci=False)
        syms_traded = set(res_hyb["trades_df"]["symbol"])
        self.assertIn("BTCUSDT", syms_traded)
        self.assertIn("CLEANUSDT", syms_traded)
        self.assertNotIn("FOMOUSDT", syms_traded)

        # Full Long-sleeve ablation runner returns all 13 Long-only variants + 6 Full L+S variants
        ab = rwf.run_long_sleeve_ablation_study(panel, start_date="2024-05-15", smas=(40, 50))
        self.assertEqual(len(ab["long_only_df"]), 13)
        self.assertEqual(len(ab["full_ls_df"]), 6)
        self.assertIn("ex_top1_return_pct", ab["long_only_df"].columns)

        # Plateau stability + summary runner works cleanly on compact grid
        lp = rwf.run_long_plateau_and_walkforward_study(
            panel,
            start_date="2024-05-15",
            fresh_values=(10, 15),
            exit_sma_values=(15, 20),
            smas=(40, 50),
            run_wf=False,
        )
        # 1 LS0 + 2x2 LS1 + 2x2 LS3 = 9 rows
        self.assertEqual(len(lp["plateau_df"]), 9)
        self.assertIn("LS1_Alts3", lp["plateau_summary"])
        self.assertIn("LS3_Hybrid50", lp["plateau_summary"])


if __name__ == "__main__":
    unittest.main()

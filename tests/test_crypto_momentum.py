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


if __name__ == "__main__":
    unittest.main()

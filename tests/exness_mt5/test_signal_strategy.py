"""Unit tests for the Exness MT5 Buy/Sell signal generator and backtracker."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from exness_mt5.chart import build_signal_chart
from exness_mt5.signal_strategy import SignalParams, backtrack_signals, compute_indicators, format_report


def _make_sine_bars(n: int = 200) -> pd.DataFrame:
    """Create deterministic oscillating OHLC bars that trigger both BUY and SELL signals."""
    x = np.linspace(0, 6 * np.pi, n)
    close = 1.1000 + 0.0100 * np.sin(x)
    high = close + 0.0012
    low = close - 0.0012
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    times = [f"2026-12-01 {i // 60:02d}:{i % 60:02d}" for i in range(n)]
    return pd.DataFrame(
        {
            "time_str": times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": np.full(n, 50),
        }
    )


def test_compute_indicators_generates_buy_and_sell() -> None:
    df = _make_sine_bars(240)
    enriched = compute_indicators(df, SignalParams())
    signals = set(enriched["signal"].unique())
    assert "BUY" in signals
    assert "SELL" in signals
    assert "HOLD" in signals


def test_backtrack_signals_produces_metrics_and_report() -> None:
    df = _make_sine_bars(240)
    summary = backtrack_signals(df, symbol="EURUSDm", timeframe="M5")

    assert summary.bars_analyzed == 240
    assert summary.total_signals >= 2
    assert summary.closed_trades >= 1
    assert 0.0 <= summary.win_rate_pct <= 100.0
    assert summary.latest_signal in ("BUY", "SELL", "HOLD")

    report = format_report(summary, recent_count=5)
    assert "EURUSDm (M5)" in report
    assert "Total signals" in report


def test_build_signal_chart_writes_html(tmp_path: Path) -> None:
    df = _make_sine_bars(240)
    params = SignalParams()
    enriched = compute_indicators(df, params)
    summary = backtrack_signals(df, symbol="XAUUSDm", timeframe="M15", params=params)
    out = build_signal_chart(enriched, summary, tmp_path / "gold.html")

    assert out.is_file()
    html = out.read_text(encoding="utf-8")
    assert "XAUUSDm (M15)" in html
    assert "BUY Signal" in html
    assert "SELL Signal" in html


def test_kama_hma_and_ichimoku_strategies_run() -> None:
    df = _make_sine_bars(260)
    for strat in (
        "kama_hma",
        "ichimoku_tenkan",
        "vwap_pullback",
        "stoch_pullback",
        "cci_hook",
        "vidya_macd",
        "donchian_vhf",
        "alligator_aroon_adx",
        "dema_amat",
        "linreg_pullback",
        "kc_bb_squeeze",
    ):
        summary = backtrack_signals(df, symbol="XAUUSDm", timeframe="M1", params=SignalParams(strategy=strat))
        assert summary.bars_analyzed == 260
        assert summary.latest_signal in ("BUY", "SELL", "HOLD")


def test_pullback_engines_never_trade_against_ema200() -> None:
    df = _make_sine_bars(320)
    for strat in ("stoch_pullback", "cci_hook", "vwap_pullback"):
        enr = compute_indicators(df, SignalParams(strategy=strat))
        buys = enr[enr["signal"] == "BUY"]
        sells = enr[enr["signal"] == "SELL"]
        assert (buys["close"] > buys["ema_200"]).all()
        assert (sells["close"] < sells["ema_200"]).all()


def test_confidence_scores_against_actual_signal_direction() -> None:
    # Build a steady downtrend with a brief sharp pullback bounce so cci_hook fires SELL
    # while st_trend is temporarily +1 (BUY) — confidence must NOT award Supertrend +35 points.
    n = 260
    closes = np.linspace(50000.0, 44000.0, n)
    # Create a counter-trend bounce near the end to flip Supertrend bullish, then hook down
    for k, delta in enumerate([120, 260, 420, 620, 860, 1120, 1380, 1550, 1620, 1450, 1100]):
        closes[235 + k] = closes[234] + delta
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    highs = np.maximum(opens, closes) + 80.0
    lows = np.minimum(opens, closes) - 80.0
    times = [f"2026-12-01 {i // 60:02d}:{i % 60:02d}" for i in range(n)]
    df = pd.DataFrame(
        {
            "time_str": times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "tick_volume": np.full(n, 100.0),
        }
    )

    enr = compute_indicators(df, SignalParams(strategy="cci_hook"))
    sells = enr[enr["signal"] == "SELL"]
    assert not sells.empty, "Expected at least one cci_hook SELL signal on bounce hook-down"
    counter_st = sells[sells["st_trend"] == 1]
    assert not counter_st.empty, "Expected SELL signal while Supertrend is still bullish"
    # Without Supertrend +35 alignment, max possible confidence is 65 (< 70 gate)
    assert (counter_st["confidence"] <= 65).all()

    # Meanwhile aligned signals (trend strategy where signal always agrees with st_trend) still reach >= 70
    enr_trend = compute_indicators(_make_sine_bars(240), SignalParams(strategy="trend"))
    aligned = enr_trend[enr_trend["signal"].isin(["BUY", "SELL"])]
    assert (aligned["confidence"] >= 70).any()

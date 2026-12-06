"""Unit tests for the replay of the Binance demo bot's rules on historical candles."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from exness_mt5 import binance_backtest
from exness_mt5.binance_backtest import Replay, Report, Rules, bootstrap_mean, fetch_klines, summarize, window_ema
from exness_mt5.binance_trader import BinanceBotConfig, BinanceDemoLiveTrader, TF_TO_BINANCE_INTERVAL
from exness_mt5.market_guards import MarketGuardConfig


M15 = "M15:cci_hook"
M5 = "M5:alligator_aroon_adx"
H4 = "H4:alligator_aroon_adx"
MONDAY = int(datetime(2026, 12, 7, tzinfo=timezone.utc).timestamp())
SATURDAY = MONDAY - 2 * 86400

# Bot rules without the fee cap, so each test switches on only what it is about
RULES = Rules(
    slots=frozenset({M15, M5}),
    qty=0.01,
    min_confidence=70,
    weekday_only=True,
    macro_gate=True,
    boss_gate=True,
    cooldown_minutes=90,
    trend_exit=True,
    max_fee_to_risk=None,
    taker_fee_rate=0.0005,
)


def _signal(slot: str, side: str, close: float = 50000.0, atr: float = 100.0) -> dict[str, Any]:
    """A candidate as the bot shapes it: stop at 2 x ATR, target at 4 x ATR."""
    timeframe, strategy = slot.split(":")
    return {
        "slot": slot,
        "timeframe": timeframe,
        "strategy": strategy,
        "side": side,
        "barTime": "",
        "atr": atr,
        "slMult": 2.0,
        "tpMult": 4.0,
        "rsi": 50.0,
        "confidence": 90,
        "close": close,
    }


def _bars(start: int, count: int, price: float = 50000.0) -> pd.DataFrame:
    """One-minute exit bars that stay within a dollar of `price`."""
    return pd.DataFrame({"time": start + 60 * np.arange(count), "open": price, "high": price + 1.0, "low": price - 1.0})


def _replay(
    events: dict[int, list[dict[str, Any]]],
    bars: pd.DataFrame,
    m15: pd.DataFrame | None = None,
    macro: pd.DataFrame | None = None,
) -> Replay:
    """Replay over hand-made bars; by default the boss and the macro bias say BUY throughout."""
    start = int(bars["time"].iloc[0])
    if m15 is None:
        m15 = pd.DataFrame({"close_time": [start - 900], "close": [50000.0], "ema200": [49000.0], "side": ["BUY"]})
    if macro is None:
        macro = pd.DataFrame({"close_time": [start - 3600], "side": ["BUY"]})
    return Replay(events, bars, m15, macro, start_time=start - 1)


def test_long_that_reaches_its_target_pays_taker_in_and_maker_out() -> None:
    bars = _bars(MONDAY, 10)
    bars.loc[5, "high"] = 50450.0
    trades = _replay({MONDAY: [_signal(M15, "BUY")]}, bars).run(RULES)

    assert len(trades) == 1
    trade = trades[0]
    assert trade["reason"] == "TP"
    assert trade["exit_t"] == MONDAY + 6 * 60
    assert trade["gross"] == pytest.approx(4.0)  # 50000 -> 50400 on 0.01 BTC
    assert trade["fees"] == pytest.approx(0.25 + 0.1008)  # 0.05% of 500 + 0.02% of 504
    assert trade["net"] == pytest.approx(3.6492)
    assert trade["risk"] == pytest.approx(2.0)
    assert trade["net_r"] == pytest.approx(1.8246)


def test_bar_holding_both_stop_and_target_counts_as_a_stop() -> None:
    bars = _bars(MONDAY, 10)
    bars.loc[3, ["high", "low"]] = [50410.0, 49790.0]
    trades = _replay({MONDAY: [_signal(M15, "BUY")]}, bars).run(RULES)

    assert [x["reason"] for x in trades] == ["SL"]
    assert trades[0]["gross"] == pytest.approx(-2.0)  # filled at the stop, 49800
    assert trades[0]["fees"] == pytest.approx(0.25 + 0.249)  # taker both ways


def test_stop_that_price_gaps_through_fills_at_the_open() -> None:
    bars = _bars(MONDAY, 10)
    bars.loc[3, ["open", "high", "low"]] = [49700.0, 49720.0, 49650.0]
    trades = _replay({MONDAY: [_signal(M15, "BUY")]}, bars).run(RULES)

    assert [x["reason"] for x in trades] == ["SL"]
    assert trades[0]["gross"] == pytest.approx(-3.0)  # 49700, not the 49800 stop


def test_short_mirrors_the_long_for_target_and_gapped_stop() -> None:
    won = _bars(MONDAY, 10)
    won.loc[4, "low"] = 49590.0
    lost = _bars(MONDAY, 10)
    lost.loc[4, ["open", "high", "low"]] = [50300.0, 50320.0, 50290.0]
    macro = pd.DataFrame({"close_time": [MONDAY - 3600], "side": ["SELL"]})
    events = {MONDAY: [_signal(M15, "SELL")]}

    target = _replay(events, won, macro=macro).run(replace(RULES, trend_exit=False))
    stop = _replay(events, lost, macro=macro).run(replace(RULES, trend_exit=False))

    assert [x["reason"] for x in target] == ["TP"]
    assert target[0]["gross"] == pytest.approx(4.0)  # 50000 -> 49600
    assert [x["reason"] for x in stop] == ["SL"]
    assert stop[0]["gross"] == pytest.approx(-3.0)  # gapped above the 50200 stop to 50300


def test_trend_shift_closes_at_the_m15_close_and_frees_that_bar_for_a_new_entry() -> None:
    bars = _bars(MONDAY, 60)
    bars.loc[40, "high"] = 50400.0
    # The bar closing 15 minutes after the entry closes below EMA200; the one after is back above
    m15 = pd.DataFrame(
        {
            "close_time": [MONDAY, MONDAY + 900, MONDAY + 1800],
            "close": [50000.0, 49950.0, 50100.0],
            "ema200": [49900.0, 50010.0, 50000.0],
            "side": ["BUY", "NEUTRAL", "BUY"],
        }
    )
    events = {MONDAY: [_signal(M15, "BUY")], MONDAY + 900: [_signal(M15, "BUY", close=49950.0)]}

    trades = _replay(events, bars, m15=m15).run(RULES)
    assert [(x["t"], x["reason"]) for x in trades] == [(MONDAY, "TREND"), (MONDAY + 900, "TP")]
    assert trades[0]["exit_t"] == MONDAY + 900
    assert trades[0]["gross"] == pytest.approx(-0.5)  # closed at 49950, the M15 close

    # Without the trend-shift exit the first trade is still open when the second signal fires
    held = _replay(events, bars, m15=m15).run(replace(RULES, trend_exit=False))
    assert [(x["t"], x["reason"]) for x in held] == [(MONDAY, "TP")]


def test_h4_trade_is_sized_by_its_share_and_left_alone_by_the_trend_shift_exit() -> None:
    bars = _bars(MONDAY, 60)
    bars.loc[40, "high"] = 50450.0
    # The M15 bar closing 15 minutes after the entry closes below EMA200
    m15 = pd.DataFrame(
        {
            "close_time": [MONDAY, MONDAY + 900],
            "close": [50000.0, 49950.0],
            "ema200": [49900.0, 50010.0],
            "side": ["BUY", "NEUTRAL"],
        }
    )
    events = {MONDAY: [_signal(H4, "BUY")]}
    rules = replace(RULES, slots=frozenset({H4}), trend_exit_exempt=frozenset({"H4"}), qty_scale=(("H4", 0.3),))

    trades = _replay(events, bars, m15=m15).run(rules)
    assert [x["reason"] for x in trades] == ["TP"]
    assert trades[0]["gross"] == pytest.approx(1.2)  # 50000 -> 50400 on 0.003 BTC
    assert trades[0]["fees"] == pytest.approx(0.3 * (0.25 + 0.1008))
    assert trades[0]["risk"] == pytest.approx(0.6)
    assert trades[0]["net_r"] == pytest.approx(1.8246)  # in R the same trade as at the full quantity

    managed = _replay(events, bars, m15=m15).run(replace(rules, trend_exit_exempt=frozenset()))
    assert [x["reason"] for x in managed] == ["TREND"]
    assert managed[0]["gross"] == pytest.approx(-0.15)  # closed at 49950 on 0.003 BTC


def test_weekend_signals_are_only_traded_without_the_weekday_rule() -> None:
    bars = _bars(SATURDAY, 10)
    bars.loc[5, "high"] = 50450.0
    replay = _replay({SATURDAY: [_signal(M15, "BUY")]}, bars)

    assert replay.run(RULES) == []
    assert len(replay.run(replace(RULES, weekday_only=False))) == 1


def test_fee_cap_skips_a_signal_whose_stop_is_too_close() -> None:
    bars = _bars(MONDAY, 10)
    bars.loc[5, "high"] = 50450.0
    capped = replace(RULES, max_fee_to_risk=0.25)
    # Two 0.05% taker fees on 50000 cost 50 per BTC: 41.7% of a 120 stop, exactly 25% of a 200 stop
    tight = _replay({MONDAY: [_signal(M15, "BUY", atr=60.0)]}, bars)
    wide = _replay({MONDAY: [_signal(M15, "BUY", atr=100.0)]}, bars)

    assert tight.run(capped) == []
    assert len(tight.run(RULES)) == 1
    assert len(wide.run(capped)) == 1


def test_m5_loss_blocks_m5_entries_for_the_cooldown_but_not_m15_entries() -> None:
    bars = _bars(MONDAY, 120)
    bars.loc[2, "low"] = 49790.0  # the first M5 trade is stopped out three minutes in
    bars.loc[110, "high"] = 50450.0
    m5_only = {MONDAY: [_signal(M5, "BUY")], MONDAY + 1800: [_signal(M5, "BUY")], MONDAY + 6000: [_signal(M5, "BUY")]}

    cooled = _replay(m5_only, bars).run(RULES)
    assert [x["t"] for x in cooled] == [MONDAY, MONDAY + 6000]

    uncooled = _replay(m5_only, bars).run(replace(RULES, cooldown_minutes=0))
    assert [x["t"] for x in uncooled] == [MONDAY, MONDAY + 1800]

    with_m15 = {MONDAY: [_signal(M5, "BUY")], MONDAY + 1800: [_signal(M5, "BUY"), _signal(M15, "BUY")]}
    mixed = _replay(with_m15, bars).run(RULES)
    assert [(x["t"], x["slot"]) for x in mixed] == [(MONDAY, M5), (MONDAY + 1800, M15)]


def test_gates_are_read_from_the_latest_bar_closed_at_the_signal_time() -> None:
    bars = _bars(MONDAY, 120)
    bars.loc[110, "high"] = 50450.0
    macro = pd.DataFrame({"close_time": [MONDAY - 3600, MONDAY + 3600], "side": ["SELL", "BUY"]})
    events = {MONDAY + 1800: [_signal(M15, "BUY")], MONDAY + 3600: [_signal(M15, "BUY")]}
    assert [x["t"] for x in _replay(events, bars, macro=macro).run(RULES)] == [MONDAY + 3600]

    boss = pd.DataFrame(
        {
            "close_time": [MONDAY, MONDAY + 900],
            "close": [50000.0, 50000.0],
            "ema200": [49000.0, 49000.0],
            "side": ["NEUTRAL", "BUY"],
        }
    )
    events = {MONDAY + 300: [_signal(M5, "BUY")], MONDAY + 900: [_signal(M5, "BUY")]}
    assert [x["t"] for x in _replay(events, bars, m15=boss).run(RULES)] == [MONDAY + 900]


def test_window_ema_matches_an_ema_seeded_at_the_first_bar_of_each_window() -> None:
    close = 50000.0 + np.cumsum(np.random.default_rng(5).normal(0.0, 40.0, size=900))
    windowed = window_ema(close, span=200, window=260)

    assert np.isnan(windowed[:259]).all()
    for t in (259, 260, 500, 899):
        direct = pd.Series(close[t - 259 : t + 1]).ewm(span=200, adjust=False).mean().iloc[-1]
        assert windowed[t] == pytest.approx(direct, rel=1e-12)
    # The whole-series EMA differs: it has long forgotten the bar the window is seeded with
    whole = pd.Series(close).ewm(span=200, adjust=False).mean().to_numpy()
    assert abs(windowed[899] - whole[899]) > 1.0


def test_rules_of_bot_mirror_the_bot_configuration() -> None:
    cfg = BinanceBotConfig()
    rules = Rules.of_bot(cfg)

    assert rules.slots == frozenset({M15, H4})
    assert rules.qty == cfg.fixed_qty
    assert rules.qty_scale == (("H4", 0.3),)
    assert rules.trend_exit_exempt == frozenset({"H4"})
    assert rules.weekday_only is cfg.weekday_only
    assert rules.max_fee_to_risk == cfg.max_fee_to_risk
    assert rules.cooldown_minutes == cfg.ltf_loss_cooldown_minutes
    assert rules.taker_fee_rate == cfg.taker_fee_rate
    assert Rules.of_bot(replace(cfg, weekday_only=False, max_fee_to_risk=None)).weekday_only is False
    with pytest.raises(ValueError, match="fixed quantity"):
        Rules.of_bot(replace(cfg, fixed_qty=None))


def test_summarize_reports_win_rate_profit_factor_and_drawdown() -> None:
    trades = [{"net": net, "gross": net + 0.3, "fees": 0.3, "net_r": net / 2.0} for net in (2.0, -1.0, -1.5)]
    s = summarize(trades)

    assert s["n"] == 3
    assert s["win_rate"] == pytest.approx(1 / 3)
    assert s["profit_factor"] == pytest.approx(0.8)
    assert s["net"] == pytest.approx(-0.5)
    assert s["fees"] == pytest.approx(0.9)
    assert s["max_drawdown"] == pytest.approx(-2.5)  # from +2.0 down to -0.5
    assert summarize([])["n"] == 0


def test_bootstrap_mean_needs_five_trades_and_brackets_the_mean() -> None:
    assert bootstrap_mean(np.array([1.0, 2.0, 3.0])) is None

    boot = bootstrap_mean(np.array([0.4, 0.5, 0.6, 0.5, 0.4, 0.6]))
    assert boot is not None
    low, high, above_zero = boot
    assert 0.4 <= low <= 0.5 <= high <= 0.6
    assert above_zero == 1.0


def test_fetch_klines_pages_back_to_the_window_start_and_leaves_out_the_forming_bar(monkeypatch: pytest.MonkeyPatch) -> None:
    bar_ms = 4 * 3600 * 1000
    now_ms = 1_800_000_000_000 + bar_ms // 2  # halfway through a 4-hour bar
    history = [[1_800_000_000_000 - i * bar_ms, "1", "2", "0.5", "1.5", "10", 1_800_000_000_000 - i * bar_ms + bar_ms - 1] for i in range(1200)]
    history.reverse()
    calls: list[int] = []

    def fake_page(symbol: str, interval: str, end_ms: int) -> list[list[Any]]:
        calls.append(end_ms)
        return [k for k in history if k[0] <= end_ms][-300:]

    monkeypatch.setattr(binance_backtest, "KLINES_PAGE_LIMIT", 300)
    monkeypatch.setattr(binance_backtest, "_get_klines_page", fake_page)
    monkeypatch.setattr(binance_backtest.time, "time", lambda: now_ms / 1000.0)
    monkeypatch.setattr(binance_backtest.time, "sleep", lambda seconds: None)

    frame = fetch_klines("BTCUSDT", "H4", days=10)  # 60 bars of window + 800 of warm-up

    assert len(frame) == 860
    assert len(calls) == 3
    assert frame["time"].iloc[-1] == (1_800_000_000_000 - bar_ms) // 1000  # the last finished bar
    assert (np.diff(frame["time"]) == 4 * 3600).all()
    assert list(frame.columns) == ["time", "open", "high", "low", "close", "tick_volume"]
    assert frame["close"].iloc[0] == 1.5


def _aggregate(m5: pd.DataFrame, factor: int) -> pd.DataFrame:
    rows = len(m5) // factor

    def grid(column: str) -> np.ndarray:
        return m5[column].to_numpy()[: rows * factor].reshape(rows, factor)

    return pd.DataFrame(
        {
            "time": grid("time")[:, 0],
            "open": grid("open")[:, 0],
            "high": grid("high").max(axis=1),
            "low": grid("low").min(axis=1),
            "close": grid("close")[:, -1],
            "tick_volume": grid("tick_volume").sum(axis=1),
        }
    )


@pytest.fixture(scope="module")
def synthetic_klines() -> dict[str, pd.DataFrame]:
    """120 days of M5 candles on a random walk with five-day drift regimes, plus M15, H1 and H4."""
    rng = np.random.default_rng(3)
    count = 34560
    drift = np.repeat(rng.choice([-0.0001, 0.0, 0.0001], size=count // 1440), 1440)
    close = 50000.0 * np.exp(np.cumsum(drift + rng.normal(0.0, 0.0012, size=count)))
    open_ = np.concatenate(([50000.0], close[:-1]))
    wick = np.abs(rng.normal(0.0, 0.0006, size=count)) * close
    m5 = pd.DataFrame(
        {
            "time": MONDAY - 130 * 86400 + 300 * np.arange(count),
            "open": open_,
            "high": np.maximum(open_, close) + wick,
            "low": np.minimum(open_, close) - wick,
            "close": close,
            "tick_volume": 100.0,
        }
    )
    klines = {"M5": m5, "M15": _aggregate(m5, 3), "H1": _aggregate(m5, 12), "H4": _aggregate(m5, 48)}
    for frame in klines.values():
        frame["time_str"] = pd.to_datetime(frame["time"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M")
    return klines


@pytest.fixture(scope="module")
def synthetic_replay(synthetic_klines: dict[str, pd.DataFrame]) -> Replay:
    cfg = BinanceBotConfig()
    return Replay.from_klines(synthetic_klines, cfg.slots, "M5", cfg.m15_boss_adx_min)


def test_grid_scores_the_settings_of_the_first_half_on_the_second(capsys: pytest.CaptureFixture[str]) -> None:
    # Eight days of one-minute bars on a random walk wide enough to close a trade within the hour,
    # and a BUY signal every hour from alternating slots
    rng = np.random.default_rng(9)
    count = 8 * 1440
    start = MONDAY - 8 * 86400
    price = 50000.0 + np.cumsum(rng.normal(0.0, 60.0, size=count))
    bars = pd.DataFrame({"time": start + 60 * np.arange(count), "open": price, "high": price + 40.0, "low": price - 40.0})
    events = {start + 3600 * hour: [_signal(M15 if hour % 2 else M5, "BUY", close=float(price[60 * hour]))] for hour in range(1, 8 * 24)}

    Report(_replay(events, bars), RULES, max_drawdown_usd=100.0).grid_section(frozenset({M15, M5}))

    out = capsys.readouterr().out
    assert "288 settings" in out
    assert "profitable in the first half" in out
    assert "winner of the first half, on the second half: n=" in out


class WindowClient:
    """Serves the bars closed by `now`, newest last, the way the exchange answers the bot."""

    SECONDS = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400}
    TIMEFRAME = {interval: tf for tf, interval in TF_TO_BINANCE_INTERVAL.items()}

    def __init__(self, klines: dict[str, pd.DataFrame], now: int) -> None:
        self.klines = klines
        self.now = now

    def get_closed_klines(self, symbol: str, interval: str, limit: int = 260) -> pd.DataFrame:
        frame = self.klines[self.TIMEFRAME[interval]]
        closed = frame[frame["time"] + self.SECONDS[interval] <= self.now]
        return closed.tail(limit).reset_index(drop=True)


def test_replay_gates_agree_with_the_bot_on_its_own_260_bar_windows(
    synthetic_klines: dict[str, pd.DataFrame],
    synthetic_replay: Replay,
    tmp_path: Path,
) -> None:
    cfg = BinanceBotConfig(guards=MarketGuardConfig(fetch_live_calendar=False))
    replay = synthetic_replay

    # Bars from which the bot has 260 closed bars on every timeframe, a few for each boss verdict
    eligible = np.flatnonzero(replay.m15_close_time >= int(synthetic_klines["H4"]["time"].iloc[259]) + 14400)
    assert {str(side) for side in replay.m15_side[eligible]} == {"BUY", "SELL", "NEUTRAL"}
    sample = [int(i) for side in ("BUY", "SELL", "NEUTRAL") for i in eligible[replay.m15_side[eligible] == side][::40][:5]]

    for i in sample:
        now = int(replay.m15_close_time[i])
        trader = BinanceDemoLiveTrader(
            WindowClient(synthetic_klines, now),  # type: ignore[arg-type]
            cfg,
            state_path=tmp_path / "state.json",
            events_path=tmp_path / "events.jsonl",
        )
        consensus = trader._get_m15_consensus()
        macro = trader._get_htf_macro_bias()

        assert consensus["barCloseTs"] == now
        assert consensus["side"] == replay.m15_side[i]
        assert macro["side"] == replay._latest(replay.macro_close_time, replay.macro_side, now)
        # The trend-shift exit closes a long below EMA200 and a short above it
        assert (consensus["close"] < consensus["ema200"]) == (replay.next_breach[1][i] == i)
        assert (consensus["close"] > consensus["ema200"]) == (replay.next_breach[-1][i] == i)


def test_replay_events_are_bot_shaped_candidates_keyed_by_bar_close(
    synthetic_klines: dict[str, pd.DataFrame],
    synthetic_replay: Replay,
) -> None:
    replay = synthetic_replay

    assert len(replay.events) > 0
    bar_seconds = {"M15": 900, "H4": 14400}
    closes = {tf: dict(zip(synthetic_klines[tf]["time"], synthetic_klines[tf]["close"])) for tf in bar_seconds}
    for t, candidates in replay.events.items():
        for cand in candidates:
            assert cand["side"] in ("BUY", "SELL")
            assert cand["atr"] > 0
            assert (cand["slMult"], cand["tpMult"]) == (2.0, 4.0)
            assert cand["close"] == closes[cand["timeframe"]][t - bar_seconds[cand["timeframe"]]]


def test_command_line_report_runs_end_to_end_on_cached_candles(
    synthetic_klines: dict[str, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_load(symbol: str, tf: str, days: int, cache_dir: Path, refresh: bool) -> pd.DataFrame:
        return synthetic_klines[tf]

    monkeypatch.setattr(binance_backtest, "load_klines", fake_load)
    # 120 days of candles: start the tested window after 300 bars instead of the usual warm-up, which
    # on H4 leaves 70 days and enough trades of both slots for the bootstrap interval
    monkeypatch.setattr(binance_backtest, "WARMUP_BARS", dict.fromkeys(binance_backtest.WARMUP_BARS, 300))
    monkeypatch.setattr("sys.argv", ["binance_backtest", "--days", "120", "--exit-tf", "M5", "--sections", "base", "rr", "toggles", "years"])

    binance_backtest.main()

    out = capsys.readouterr().out
    for heading in ("BOT CONFIG", "TARGET DISTANCE", "ONE CHANGE AT A TIME", "YEAR BY YEAR"):
        assert heading in out
    assert "exits on 5-minute bars" in out
    assert "bot config: slots H4:alligator_aroon_adx, M15:cci_hook | conf>=70, weekdays, fee cap 0.25" in out
    assert "quantity: H4 trades 0.3 x qty" in out
    assert "trend-shift exit leaves alone: H4 trades" in out
    assert "edge after fees : n=" in out
    assert "M15:cci_hook alone" in out
    assert "H4:alligator_aroon_adx alone" in out
    # The slot the bot stopped trading is still replayed, so the report can show what adding it back does
    assert "add M5:alligator_aroon_adx" in out
    assert "trend-shift exit for every slot" in out
    assert "every slot at the full quantity" in out
    assert "as before the loss reducers (24/7, M15:cci_hook, M5:alligator_aroon_adx, no fee cap)" in out

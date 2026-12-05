"""Unit tests for the Demo-only live BTC trader."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from exness_mt5.config import ExnessMT5Config
from exness_mt5.live_trader import (
    DEFAULT_BTC_SLOTS,
    DEFAULT_GOLD_DAYTRADE_SLOTS,
    GOLD_BOT_MAGIC_NUMBER,
    DemoLiveTrader,
    LiveBotConfig,
    StrategySlot,
)
from exness_mt5.market_guards import MarketGuardConfig, MarketGuards, classify_macro_event, write_guards_enabled


class FakeBotMT5:
    TIMEFRAME_M1 = 1
    TIMEFRAME_M5 = 5
    TIMEFRAME_M15 = 15
    TIMEFRAME_M30 = 30
    TIMEFRAME_H1 = 16385
    TIMEFRAME_H4 = 16388
    TRADE_ACTION_DEAL = 1
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TIME_GTC = 0
    ORDER_FILLING_IOC = 1
    TRADE_RETCODE_DONE = 10009
    POSITION_TYPE_BUY = 0
    DEAL_ENTRY_OUT = 1

    def __init__(
        self,
        trade_mode: int = 0,
        deal_profit: float = 0.0,
        open_positions: tuple = (),
        spread: float = 6.4,
    ) -> None:
        self.trade_mode = trade_mode
        self.deal_profit = deal_profit
        self.open_positions = list(open_positions)
        self.spread = spread
        self.sent_requests: list[dict] = []

    def initialize(self, **kwargs) -> bool:
        return True

    def shutdown(self) -> None:
        pass

    def last_error(self) -> tuple[int, str]:
        return (1, "Success")

    def account_info(self):
        return SimpleNamespace(
            login=475045092,
            server="Exness-MT5Trial15",
            trade_mode=self.trade_mode,
            balance=10000.0,
            equity=10000.0,
        )

    def symbol_select(self, symbol: str, enable: bool) -> bool:
        return True

    def symbol_info(self, symbol: str):
        return SimpleNamespace(digits=2, volume_min=0.01)

    def symbol_info_tick(self, symbol: str):
        return SimpleNamespace(bid=43000.0, ask=43000.0 + self.spread, time=1796307000)

    def positions_get(self, **kwargs):
        return tuple(self.open_positions)

    def history_deals_get(self, start: int, end: int):
        if self.deal_profit == 0.0:
            return ()
        return (
            SimpleNamespace(
                ticket=9001,
                order=8001,
                symbol="BTCUSDm",
                magic=20260002,
                entry=self.DEAL_ENTRY_OUT,
                price=43200.0,
                volume=0.01,
                profit=self.deal_profit,
                swap=0.0,
                commission=0.0,
                comment="nt-M1-ichimoku",
                time=1796307000,
            ),
        )

    def copy_rates_from_pos(self, symbol: str, tf: int, start_pos: int, count: int):
        dtype = np.dtype(
            [
                ("time", "i8"),
                ("open", "f8"),
                ("high", "f8"),
                ("low", "f8"),
                ("close", "f8"),
                ("tick_volume", "i8"),
            ]
        )
        rows = []
        base = 43000.0
        for i in range(count):
            c = base + i * 2.0
            rows.append((1796200000 + i * 60, c - 1.0, c + 5.0, c - 5.0, c, 100))
        return np.array(rows, dtype=dtype)

    def order_send(self, request: dict):
        self.sent_requests.append(request)
        if "position" in request:
            self.open_positions = [p for p in self.open_positions if p.ticket != request["position"]]
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=111, deal=222, price=request["price"], comment="ok")


def test_real_account_is_blocked(tmp_path: Path) -> None:
    mt5 = FakeBotMT5(trade_mode=2)  # Real account!
    trader = DemoLiveTrader(
        ExnessMT5Config(),
        LiveBotConfig(),
        mt5_module=mt5,
        state_path=tmp_path / "state.json",
        events_path=tmp_path / "events.jsonl",
    )
    with pytest.raises(RuntimeError, match="DEMO accounts"):
        trader.connect()


def test_max_drawdown_halts_bot(tmp_path: Path) -> None:
    mt5 = FakeBotMT5(trade_mode=0, deal_profit=-30.0)
    trader = DemoLiveTrader(
        ExnessMT5Config(),
        LiveBotConfig(
            budget_usd=100.0,
            max_drawdown_usd=25.0,
            slots=(StrategySlot("M1", "ichimoku_tenkan"),),
            guards=MarketGuardConfig(fetch_live_calendar=False),
        ),
        mt5_module=mt5,
        state_path=tmp_path / "state.json",
        events_path=tmp_path / "events.jsonl",
    )
    trader.connect()
    state = trader.step()
    assert state["status"] == "HALTED"
    assert state["allocatedEquityUsd"] == 70.0
    assert (tmp_path / "state.json").is_file()


def test_gold_daytrade_session_and_eod_flatten(tmp_path: Path) -> None:
    open_pos = SimpleNamespace(
        ticket=5555,
        symbol="XAUUSDm",
        type=0,  # BUY
        volume=0.01,
        price_open=3750.0,
        sl=3730.0,
        tp=3790.0,
        profit=5.0,
        swap=0.0,
        magic=GOLD_BOT_MAGIC_NUMBER,
        comment="nt-M15-kama_hma",
    )
    mt5 = FakeBotMT5(trade_mode=0, open_positions=(open_pos,))
    cfg = LiveBotConfig(
        symbol="XAUUSDm",
        magic_number=GOLD_BOT_MAGIC_NUMBER,
        day_trade=True,
        slots=DEFAULT_GOLD_DAYTRADE_SLOTS,
        guards=MarketGuardConfig(fetch_live_calendar=False),
    )
    trader = DemoLiveTrader(
        ExnessMT5Config(),
        cfg,
        mt5_module=mt5,
        state_path=tmp_path / "gold.json",
        events_path=tmp_path / "gold.jsonl",
    )
    trader.connect()

    # Before 20:30 UTC (Monday 12:00 UTC) -> keeps position open
    state_midday = trader.step(now_utc=datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc))
    assert len(state_midday["openPositions"]) == 1
    assert state_midday["dayTrade"] is True

    # At 20:30 UTC -> auto-flattens open Gold position before rollover
    state_eod = trader.step(now_utc=datetime(2026, 12, 7, 20, 30, tzinfo=timezone.utc))
    assert len(state_eod["openPositions"]) == 0
    assert len(mt5.sent_requests) == 1
    assert mt5.sent_requests[0]["position"] == 5555
    assert mt5.sent_requests[0]["type"] == FakeBotMT5.ORDER_TYPE_SELL


def test_market_guards_news_blackout_and_circuit_breaker() -> None:
    cfg = MarketGuardConfig(
        fetch_live_calendar=False,
        max_spread_price=20.0,
        shock_atr_mult=3.0,
        cooldown_minutes=15,
    )
    cpi_ev = classify_macro_event("CPI m/m", datetime(2026, 12, 10, 13, 30, tzinfo=timezone.utc), cfg)
    fomc_ev = classify_macro_event(
        "FOMC Statement", datetime(2026, 12, 16, 19, 0, tzinfo=timezone.utc), cfg
    )
    powell_ev = classify_macro_event(
        "Fed Chair Powell Speaks", datetime(2026, 12, 11, 15, 0, tzinfo=timezone.utc), cfg
    )
    guards = MarketGuards("BTCUSDm", cfg, initial_events=[cpi_ev, fomc_ev, powell_ev])

    # Clear 20 min before CPI
    st_clear = guards.evaluate(datetime(2026, 12, 10, 13, 10, tzinfo=timezone.utc), spread_price=6.4, bar_range_atr_ratio=1.2)
    assert st_clear["blocked"] is False
    assert st_clear["nextEvent"]["title"] == "CPI m/m"

    # Blocked inside -10m / +30m CPI window
    st_cpi = guards.evaluate(datetime(2026, 12, 10, 13, 25, tzinfo=timezone.utc), spread_price=6.4, bar_range_atr_ratio=1.2)
    assert st_cpi["blocked"] is True
    assert "CPI" in str(st_cpi["reason"])

    # Full-day skip on FOMC date
    st_fomc = guards.evaluate(datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc), spread_price=6.4, bar_range_atr_ratio=1.0)
    assert st_fomc["blocked"] is True
    assert "full-day" in str(st_fomc["reason"]).lower()

    # 2h speaker pause for Powell
    st_powell = guards.evaluate(datetime(2026, 12, 11, 16, 45, tzinfo=timezone.utc), spread_price=6.4, bar_range_atr_ratio=1.0)
    assert st_powell["blocked"] is True
    assert "Powell" in str(st_powell["reason"])

    # Spread spike latches 15m cooldown even after spread returns to normal
    st_spike = guards.evaluate(datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc), spread_price=28.0, bar_range_atr_ratio=1.0)
    assert st_spike["blocked"] is True
    assert "Spread spike" in str(st_spike["reason"])

    st_latch = guards.evaluate(datetime(2026, 12, 12, 10, 10, tzinfo=timezone.utc), spread_price=6.4, bar_range_atr_ratio=1.0)
    assert st_latch["blocked"] is True

    # Cooldown auto-expires after 15m
    st_after = guards.evaluate(datetime(2026, 12, 12, 10, 16, tzinfo=timezone.utc), spread_price=6.4, bar_range_atr_ratio=1.0)
    assert st_after["blocked"] is False

    # ATR shock bar (> 3.0x ATR) latches cooldown
    st_shock = guards.evaluate(datetime(2026, 12, 12, 11, 0, tzinfo=timezone.utc), spread_price=6.4, bar_range_atr_ratio=3.6)
    assert st_shock["blocked"] is True
    assert "Volatility shock" in str(st_shock["reason"])


def test_bot_includes_alligator_m5_slot_and_blocks_entries_on_spread_spike(tmp_path: Path) -> None:
    assert any(s.timeframe == "M5" and s.strategy == "alligator_aroon_adx" for s in DEFAULT_BTC_SLOTS)

    mt5 = FakeBotMT5(trade_mode=0, spread=35.0)  # > $20 BTC max spread
    cfg = LiveBotConfig(
        symbol="BTCUSDm",
        guards=MarketGuardConfig(fetch_live_calendar=False, max_spread_price=20.0),
    )
    trader = DemoLiveTrader(
        ExnessMT5Config(),
        cfg,
        mt5_module=mt5,
        state_path=tmp_path / "btc.json",
        events_path=tmp_path / "btc.jsonl",
    )
    trader.connect()
    state = trader.step(now_utc=datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc))
    assert state["guardStatus"]["blocked"] is True
    assert "Spread spike" in str(state["guardStatus"]["reason"])
    assert len(mt5.sent_requests) == 0


def test_policy_d_selector_ranking_consensus_and_ltf_cooldown(tmp_path: Path) -> None:
    # Exact 3 BTC & 2 Gold 6-month-validated Policy D slots
    slot_pairs = [(s.timeframe, s.strategy) for s in DEFAULT_BTC_SLOTS]
    assert slot_pairs == [
        ("M15", "cci_hook"),
        ("M5", "alligator_aroon_adx"),
        ("M1", "stoch_pullback"),
    ]
    gold_pairs = [(s.timeframe, s.strategy) for s in DEFAULT_GOLD_DAYTRADE_SLOTS]
    assert gold_pairs == [
        ("M15", "donchian_vhf"),
        ("M15", "vidya_macd"),
    ]

    mt5 = FakeBotMT5(trade_mode=0)
    trader = DemoLiveTrader(
        ExnessMT5Config(),
        LiveBotConfig(guards=MarketGuardConfig(fetch_live_calendar=False)),
        mt5_module=mt5,
        state_path=tmp_path / "p.json",
        events_path=tmp_path / "p.jsonl",
    )

    cands = [
        {"timeframe": "M1", "strategy": "stoch_pullback", "side": "BUY", "confidence": 85},
        {"timeframe": "M5", "strategy": "alligator_aroon_adx", "side": "BUY", "confidence": 80},
        {"timeframe": "M15", "strategy": "cci_hook", "side": "BUY", "confidence": 75},
    ]
    # 1) Ranks by composite score (M15 cci_hook: 75+20+12=107 beats M5 allig: 98 and M1 stoch: 89)
    best = trader._select_best_signal(cands, {"side": "BUY", "adx": 28.0}, ltf_in_cooldown=False)
    assert best is not None
    assert best["timeframe"] == "M15"
    assert best["strategy"] == "cci_hook"
    assert best["score"] == 107

    # 2) Below min_confidence=70 rejected
    low = [{"timeframe": "M15", "strategy": "cci_hook", "side": "BUY", "confidence": 65}]
    assert trader._select_best_signal(low, {"side": "BUY", "adx": 28.0}, ltf_in_cooldown=False) is None

    # 3) When M15 consensus is NEUTRAL or SELL, M1/M5 BUY blocked while M15 BUY still allowed
    ltf_only = cands[:2]
    assert trader._select_best_signal(ltf_only, {"side": "NEUTRAL", "adx": 14.0}, ltf_in_cooldown=False) is None
    assert trader._select_best_signal(ltf_only, {"side": "SELL", "adx": 30.0}, ltf_in_cooldown=False) is None
    m15_still = trader._select_best_signal(cands, {"side": "NEUTRAL", "adx": 14.0}, ltf_in_cooldown=False)
    assert m15_still is not None and m15_still["timeframe"] == "M15"

    # 4) 90m LTF cooldown after M1/M5 loss blocks M1/M5 but keeps M15 live
    loss_ts = int(datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc).timestamp())
    deals = [{"entryComment": "nt-M1-stoch_pu", "profitUsd": -5.0, "closeTs": loss_ts}]
    now_30m = datetime(2026, 12, 8, 10, 30, tzinfo=timezone.utc)
    now_95m = datetime(2026, 12, 8, 11, 35, tzinfo=timezone.utc)
    assert trader._compute_ltf_cooldown_until(deals, now_30m) is not None
    assert trader._compute_ltf_cooldown_until(deals, now_95m) is None
    assert trader._select_best_signal(ltf_only, {"side": "BUY", "adx": 28.0}, ltf_in_cooldown=True) is None
    m15_cool = trader._select_best_signal(cands, {"side": "BUY", "adx": 28.0}, ltf_in_cooldown=True)
    assert m15_cool is not None and m15_cool["timeframe"] == "M15"


def test_m15_ema200_trend_shift_exit(tmp_path: Path) -> None:
    buy_pos = SimpleNamespace(
        ticket=7771,
        symbol="BTCUSDm",
        type=0,  # BUY
        volume=0.01,
        price_open=43000.0,
        sl=42500.0,
        tp=44000.0,
        profit=-2.0,
        swap=0.0,
        magic=20260002,
        comment="nt-M5-alligato",
        time=1796300000,
    )
    mt5 = FakeBotMT5(trade_mode=0, open_positions=(buy_pos,))
    trader = DemoLiveTrader(
        ExnessMT5Config(),
        LiveBotConfig(guards=MarketGuardConfig(fetch_live_calendar=False)),
        mt5_module=mt5,
        state_path=tmp_path / "exit.json",
        events_path=tmp_path / "exit.jsonl",
    )

    # 1) Stale M15 candle that closed BEFORE position opened -> must NOT close
    stale = {"close": 42000.0, "ema200": 42500.0, "barCloseTs": 1796299900}
    assert trader._check_m15_ema200_invalidation([buy_pos], stale) is False
    assert len(mt5.sent_requests) == 0

    # 2) Fresh M15 candle closing ABOVE EMA200 -> BUY stays open
    valid_bull = {"close": 43100.0, "ema200": 42500.0, "barCloseTs": 1796300900}
    assert trader._check_m15_ema200_invalidation([buy_pos], valid_bull) is False
    assert len(mt5.sent_requests) == 0

    # 3) Fresh M15 candle closing BELOW EMA200 -> BUY invalidated & closed
    broken_bull = {"close": 42400.0, "ema200": 42500.0, "barCloseTs": 1796301800}
    assert trader._check_m15_ema200_invalidation([buy_pos], broken_bull) is True
    assert len(mt5.sent_requests) == 1
    assert mt5.sent_requests[0]["position"] == 7771
    assert mt5.sent_requests[0]["type"] == FakeBotMT5.ORDER_TYPE_SELL
    assert mt5.sent_requests[0]["comment"] == "nt-m15-e200-exit"
    assert trader.recent_events[-1]["event"] == "TREND_SHIFT_EXIT"


def test_row7_weekday_only_and_htf_macro_gate(tmp_path: Path) -> None:
    mt5 = FakeBotMT5(trade_mode=0)
    trader = DemoLiveTrader(
        ExnessMT5Config(),
        LiveBotConfig(guards=MarketGuardConfig(fetch_live_calendar=False)),
        mt5_module=mt5,
        state_path=tmp_path / "r7.json",
        events_path=tmp_path / "r7.jsonl",
    )

    # 1) Saturday blocked, Monday allowed
    sat = datetime(2026, 12, 5, 14, 0, tzinfo=timezone.utc)
    mon = datetime(2026, 12, 7, 14, 0, tzinfo=timezone.utc)
    assert trader._is_entry_window_open(sat) is False
    assert trader._is_entry_window_open(mon) is True

    # 2) HTF macro gate blocks counter-trend trades on ALL timeframes (including M15)
    cands = [
        {"timeframe": "M15", "strategy": "cci_hook", "side": "BUY", "confidence": 90},
        {"timeframe": "M5", "strategy": "alligator_aroon_adx", "side": "BUY", "confidence": 85},
    ]
    assert trader._select_best_signal(cands, {"side": "BUY"}, False, htf_macro={"side": "SELL"}) is None
    assert trader._select_best_signal(cands, {"side": "BUY"}, False, htf_macro={"side": "NEUTRAL"}) is None
    ok = trader._select_best_signal(cands, {"side": "BUY"}, False, htf_macro={"side": "BUY"})
    assert ok is not None and ok["timeframe"] == "M15" and ok["htfMacro"] == "BUY"

    # 3) Weekend step exposes weekendPaused=True and H4/H1 bias
    trader.connect()
    st_sat = trader.step(now_utc=sat)
    assert st_sat["selectorStatus"]["weekendPaused"] is True
    assert st_sat["entryWindowUtc"] == "Mon-Fri UTC"
    assert st_sat["selectorStatus"]["htfMacro"] in ("BUY", "SELL", "NEUTRAL")


def test_market_guards_runtime_toggle(tmp_path: Path) -> None:
    ctrl = tmp_path / "bot_controls.json"
    cfg = MarketGuardConfig(
        fetch_live_calendar=False,
        max_spread_price=20.0,
        controls_path=ctrl,
    )
    guards = MarketGuards("BTCUSDT", cfg)
    now = datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc)

    # Enabled by default -> spread spike blocks entries
    st_on = guards.evaluate(now, spread_price=35.0, bar_range_atr_ratio=1.0)
    assert st_on["enabled"] is True
    assert st_on["blocked"] is True

    # Runtime toggle OFF -> immediately unblocks and clears cooldown
    write_guards_enabled(False, ctrl)
    st_off = guards.evaluate(now, spread_price=35.0, bar_range_atr_ratio=5.0)
    assert st_off["enabled"] is False
    assert st_off["blocked"] is False

    # Runtime toggle back ON -> immediately resumes protection
    write_guards_enabled(True, ctrl)
    st_back = guards.evaluate(now, spread_price=35.0, bar_range_atr_ratio=1.0)
    assert st_back["enabled"] is True
    assert st_back["blocked"] is True

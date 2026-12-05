"""Unit tests for the Demo-only live BTC trader."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from exness_mt5.config import ExnessMT5Config
from exness_mt5.live_trader import (
    DEFAULT_GOLD_DAYTRADE_SLOTS,
    GOLD_BOT_MAGIC_NUMBER,
    DemoLiveTrader,
    LiveBotConfig,
    StrategySlot,
)


class FakeBotMT5:
    TIMEFRAME_M1 = 1
    TIMEFRAME_M5 = 5
    TIMEFRAME_M15 = 15
    TIMEFRAME_M30 = 30
    TRADE_ACTION_DEAL = 1
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TIME_GTC = 0
    ORDER_FILLING_IOC = 1
    TRADE_RETCODE_DONE = 10009
    POSITION_TYPE_BUY = 0
    DEAL_ENTRY_OUT = 1

    def __init__(self, trade_mode: int = 0, deal_profit: float = 0.0, open_positions: tuple = ()) -> None:
        self.trade_mode = trade_mode
        self.deal_profit = deal_profit
        self.open_positions = list(open_positions)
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
        return SimpleNamespace(bid=43000.0, ask=43006.4, time=1796307000)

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

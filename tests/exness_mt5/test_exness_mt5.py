"""Unit tests for exness_mt5 config and client using a mocked MetaTrader5 backend."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from nautilus_trader.model.enums import OrderSide

from exness_mt5.client import ExnessMT5Client, ExnessMT5Error
from exness_mt5.config import ExnessMT5Config


class FakeMT5:
    TIMEFRAME_M1 = 1
    TIMEFRAME_M5 = 5
    TIMEFRAME_M15 = 15
    TIMEFRAME_M30 = 30
    TIMEFRAME_H1 = 16385
    TIMEFRAME_H4 = 16388
    TIMEFRAME_D1 = 16408

    TRADE_ACTION_DEAL = 1
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TIME_GTC = 0
    ORDER_FILLING_IOC = 1
    TRADE_RETCODE_DONE = 10009
    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1

    def __init__(self, init_ok: bool = True, retcode: int = 10009) -> None:
        self.init_ok = init_ok
        self.retcode = retcode
        self.init_kwargs: dict | None = None
        self.shutdown_called = False
        self.last_order_request: dict | None = None

    def initialize(self, **kwargs) -> bool:
        self.init_kwargs = kwargs
        return self.init_ok

    def shutdown(self) -> None:
        self.shutdown_called = True

    def last_error(self) -> tuple[int, str]:
        return (-1, "mock error")

    def account_info(self):
        return SimpleNamespace(
            login=9990001,
            server="Exness-MT5Trial8",
            currency="USD",
            balance=10000.0,
            equity=10025.5,
            margin_free=9500.0,
            leverage=500,
            trade_allowed=True,
        )

    def symbol_select(self, symbol: str, enable: bool) -> bool:
        return True

    def symbol_info(self, symbol: str):
        if symbol == "MISSING":
            return None
        return SimpleNamespace(
            name=symbol,
            currency_base="EUR",
            currency_profit="USD",
            digits=5,
            volume_step=0.01,
            volume_min=0.01,
            volume_max=100.0,
        )

    def symbol_info_tick(self, symbol: str):
        return SimpleNamespace(
            bid=1.08500,
            ask=1.08512,
            time=1733270400,
            time_msc=1733270400123,
            volume=10,
            volume_real=1.5,
        )

    def copy_rates_from_pos(self, symbol: str, timeframe: int, start_pos: int, count: int):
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
        return np.array(
            [
                (1733270400, 1.08500, 1.08550, 1.08480, 1.08520, 42),
                (1733270460, 1.08520, 1.08580, 1.08510, 1.08560, 55),
            ],
            dtype=dtype,
        )

    def order_send(self, request: dict):
        self.last_order_request = request
        return SimpleNamespace(
            retcode=self.retcode,
            order=123456,
            deal=654321,
            volume=request["volume"],
            price=request["price"],
            comment="ok",
        )

    def positions_get(self, **kwargs):
        pos = SimpleNamespace(
            ticket=777,
            symbol="EURUSDm",
            type=self.POSITION_TYPE_BUY,
            volume=0.10,
            price_open=1.08512,
            profit=12.5,
            magic=20260001,
        )
        if "ticket" in kwargs and kwargs["ticket"] != 777:
            return ()
        return (pos,)


def test_config_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "EXNESS_LOGIN",
        "EXNESS_PASSWORD",
        "EXNESS_SERVER",
        "EXNESS_MT5_PATH",
        "EXNESS_SYMBOLS",
    ):
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "EXNESS_LOGIN=12345\n"
        "EXNESS_PASSWORD=secret\n"
        "EXNESS_SERVER=Exness-MT5Trial8\n"
        "EXNESS_SYMBOLS=EURUSDm,XAUUSDm\n",
        encoding="utf-8",
    )

    cfg = ExnessMT5Config.from_env(env_file)
    assert cfg.login == 12345
    assert cfg.password == "secret"
    assert cfg.server == "Exness-MT5Trial8"
    assert cfg.symbols == ("EURUSDm", "XAUUSDm")


def test_connect_and_account_info() -> None:
    mt5 = FakeMT5()
    cfg = ExnessMT5Config(login=9990001, password="pw", server="Exness-MT5Trial8")

    with ExnessMT5Client(cfg, mt5_module=mt5) as client:
        assert client.is_connected
        acct = client.account_info()
        assert acct["login"] == 9990001
        assert acct["server"] == "Exness-MT5Trial8"
        assert acct["balance"] == 10000.0

    assert mt5.shutdown_called
    assert mt5.init_kwargs == {"login": 9990001, "password": "pw", "server": "Exness-MT5Trial8"}


def test_connect_failure_raises() -> None:
    mt5 = FakeMT5(init_ok=False)
    client = ExnessMT5Client(ExnessMT5Config(), mt5_module=mt5)
    with pytest.raises(ExnessMT5Error, match="MT5 initialize failed"):
        client.connect()


def test_nautilus_instrument_tick_and_bars() -> None:
    mt5 = FakeMT5()
    with ExnessMT5Client(ExnessMT5Config(), mt5_module=mt5) as client:
        inst = client.to_nautilus_currency_pair("EURUSDm")
        assert str(inst.id) == "EURUSDm.EXNESS"
        assert inst.price_precision == 5
        assert inst.size_precision == 2

        tick = client.to_nautilus_quote_tick("EURUSDm")
        assert str(tick.instrument_id) == "EURUSDm.EXNESS"
        assert float(tick.bid_price) == pytest.approx(1.08500)
        assert float(tick.ask_price) == pytest.approx(1.08512)

        bar_type, bars = client.get_nautilus_bars("EURUSDm", timeframe="M1", count=2)
        assert str(bar_type) == "EURUSDm.EXNESS-1-MINUTE-BID-EXTERNAL"
        assert len(bars) == 2
        assert float(bars[-1].close) == pytest.approx(1.08560)


def test_place_order_and_close_position() -> None:
    mt5 = FakeMT5()
    with ExnessMT5Client(ExnessMT5Config(), mt5_module=mt5) as client:
        res = client.place_market_order("EURUSDm", OrderSide.BUY, volume=0.10, sl=1.0800, tp=1.0950)
        assert res["order"] == 123456
        assert mt5.last_order_request is not None
        assert mt5.last_order_request["type"] == FakeMT5.ORDER_TYPE_BUY
        assert mt5.last_order_request["sl"] == 1.0800
        assert mt5.last_order_request["tp"] == 1.0950

        positions = client.get_positions()
        assert len(positions) == 1
        assert positions[0]["ticket"] == 777

        closed = client.close_position(777)
        assert closed["ticket"] == 777
        assert mt5.last_order_request["type"] == FakeMT5.ORDER_TYPE_SELL


def test_rejected_order_raises() -> None:
    mt5 = FakeMT5(retcode=10018)
    with ExnessMT5Client(ExnessMT5Config(), mt5_module=mt5) as client:
        with pytest.raises(ExnessMT5Error, match="retcode=10018"):
            client.place_market_order("EURUSDm", OrderSide.SELL, volume=0.05)

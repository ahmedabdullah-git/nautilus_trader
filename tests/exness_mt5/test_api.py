"""Unit tests for the FastAPI live Exness MT5 signal API."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from exness_mt5.api import _classify_signal_strength, create_app
from exness_mt5.config import ExnessMT5Config


class FakeLiveMT5:
    TIMEFRAME_M5 = 5
    TIMEFRAME_M15 = 15
    TIMEFRAME_M30 = 30
    TIMEFRAME_H1 = 16385
    TIMEFRAME_H4 = 16388

    def initialize(self, **kwargs) -> bool:
        return True

    def last_error(self) -> tuple[int, str]:
        return (1, "Success")

    def symbol_select(self, symbol: str, enable: bool) -> bool:
        return True

    def account_info(self):
        return SimpleNamespace(
            login=475045092,
            server="Exness-MT5Trial15",
            currency="USD",
            balance=10000.0,
            equity=10050.0,
            margin_free=9900.0,
            leverage=200,
            trade_allowed=True,
        )

    def symbol_info_tick(self, symbol: str):
        return SimpleNamespace(bid=3720.10, ask=3720.35, time=1796306918)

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
        n = count
        x = np.linspace(0, 6 * np.pi, n)
        close = 3700.0 + 30.0 * np.sin(x)
        base_ts = 1796200000 if start_pos == 1 else 1796200000 + 300 * 900
        rows = []
        for i in range(n):
            c = float(close[i])
            rows.append((base_ts + i * 900, c - 1.0, c + 3.0, c - 3.0, c, 100))
        return np.array(rows, dtype=dtype)


def test_api_health_and_chart_endpoints() -> None:
    app = create_app(config=ExnessMT5Config(), mt5_module=FakeLiveMT5())
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["connected"] is True

    chart = client.get("/api/chart?symbol=XAUUSDm&timeframe=M15&bars=200")
    assert chart.status_code == 200
    body = chart.json()
    assert body["symbol"] == "XAUUSDm"
    assert len(body["candles"]) >= 200
    assert len(body["signals"]) >= 1
    assert len(body["supertrend"]) >= 200
    assert body["regime"]["trend"] in ("BULL", "BEAR")
    assert body["signals"][0]["tp1"] > 0
    assert body["tick"]["bid"] == 3720.10

    overview = client.get("/api/gold/overview?timeframes=M5,M15,H1&bars=120")
    assert overview.status_code == 200
    items = overview.json()["items"]
    assert len(items) == 3
    assert items[0]["symbol"] == "XAUUSDm"
    assert items[0]["timeframe"] == "M5"

    btc_overview = client.get("/api/overview?symbol=BTCUSDm&timeframes=M5,M15&bars=120")
    assert btc_overview.status_code == 200
    btc_items = btc_overview.json()["items"]
    assert len(btc_items) == 2
    assert btc_items[0]["symbol"] == "BTCUSDm"


def test_classify_signal_strength_respects_hold() -> None:
    assert _classify_signal_strength(True, "HOLD", 95) == "HOLD"
    assert _classify_signal_strength(False, "HOLD", 95) == "HOLD"
    assert _classify_signal_strength(True, "BUY", 85) == "STRONG BUY"
    assert _classify_signal_strength(True, "BUY", 65) == "BUY"
    assert _classify_signal_strength(False, "SELL", 85) == "STRONG SELL"


def test_toggle_bot_guards_endpoint(tmp_path, monkeypatch) -> None:
    import exness_mt5.api as api_mod

    monkeypatch.setattr(api_mod, "BOT_CONTROLS_FILE", tmp_path / "bot_controls.json")
    app = create_app(config=ExnessMT5Config(), mt5_module=FakeLiveMT5())
    client = TestClient(app)

    r_off = client.post("/api/bot/guards", json={"enabled": False})
    assert r_off.status_code == 200
    assert r_off.json()["guardsEnabled"] is False

    r_on = client.post("/api/bot/guards", json={"enabled": True})
    assert r_on.status_code == 200
    assert r_on.json()["guardsEnabled"] is True

    r_bad = client.post("/api/bot/guards", json={"enabled": "yes"})
    assert r_bad.status_code == 400

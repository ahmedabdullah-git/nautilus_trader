"""Unit tests for the Demo-only Binance USD-M Futures BTCUSDT trader."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from exness_mt5.binance_trader import (
    BinanceBotConfig,
    BinanceDemoLiveTrader,
    BinanceFuturesDemoClient,
    round_step,
    round_tick,
)
from exness_mt5.market_guards import MarketGuardConfig


class FakeBinanceClient:
    def __init__(self, position: dict[str, Any] | None = None, user_trades: list[dict[str, Any]] | None = None) -> None:
        self.position = position
        self.user_trades = user_trades or []
        self.orders: list[dict[str, Any]] = []
        self.sl_orders: list[dict[str, Any]] = []
        self.canceled_all = 0
        self.leverage_set: tuple[str, int, str] | None = None

    def get_exchange_filters(self, symbol: str) -> dict[str, float]:
        return {"tickSize": 0.1, "stepSize": 0.0001, "minQty": 0.0001, "minNotional": 50.0}

    def configure_margin_and_leverage(self, symbol: str, leverage: int, margin_type: str = "ISOLATED") -> None:
        self.leverage_set = (symbol, leverage, margin_type)

    def get_book_ticker(self, symbol: str) -> dict[str, float]:
        return {"bid": 42500.0, "ask": 42500.5, "spread": 0.5}

    def get_closed_klines(self, symbol: str, interval: str, limit: int = 260) -> pd.DataFrame:
        n = min(limit, 260)
        base = 42000.0
        rows = []
        for i in range(n):
            c = base + i * 2.0
            ts = 1796200000 + i * 900
            rows.append(
                {
                    "time": ts,
                    "open": c - 1.0,
                    "high": c + 5.0,
                    "low": c - 5.0,
                    "close": c,
                    "tick_volume": 100.0,
                    "time_str": datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
                }
            )
        return pd.DataFrame(rows)

    def get_account(self) -> dict[str, Any]:
        return {"totalWalletBalance": "5000.00", "availableBalance": "5000.00"}

    def get_position(self, symbol: str) -> dict[str, Any] | None:
        return self.position

    def cancel_all_open_orders(self, symbol: str) -> None:
        self.canceled_all += 1

    def get_user_trades(self, symbol: str, start_time_ms: int) -> list[dict[str, Any]]:
        return list(self.user_trades)

    def place_order(self, params: dict[str, Any]) -> dict[str, Any]:
        self.orders.append(params)
        if params.get("reduceOnly") == "true" and params.get("type") == "MARKET":
            self.position = None
        return {
            "orderId": 1000 + len(self.orders),
            "status": "FILLED",
            "avgPrice": "42500.0",
            "executedQty": params.get("quantity", "0.0235"),
        }

    def place_stop_loss_order(self, symbol: str, close_side: str, stop_price: float, qty: float) -> dict[str, Any]:
        rec = {"symbol": symbol, "side": close_side, "stopPrice": stop_price, "qty": qty}
        self.sl_orders.append(rec)
        return {"orderId": 9999}

    def get_order(self, symbol: str, order_id: int) -> dict[str, Any]:
        return {"orderId": order_id, "status": "FILLED", "avgPrice": "42500.0", "executedQty": "0.0235"}

    def cancel_order(self, symbol: str, order_id: int) -> dict[str, Any]:
        return {"orderId": order_id, "status": "CANCELED"}


def test_live_mainnet_binance_url_is_blocked() -> None:
    with pytest.raises(RuntimeError, match="SAFETY BLOCK"):
        BinanceFuturesDemoClient("https://fapi.binance.com", "k", "s")


def test_order_qty_and_rounding_for_100_margin_10x(tmp_path: Path) -> None:
    assert round_step(0.023529, 0.0001) == 0.0235
    assert round_tick(42487.54, 0.1) == 42487.5

    client = FakeBinanceClient()
    # Default fixed_qty=0.01 BTC (Exness-style sizing)
    trader_fixed = BinanceDemoLiveTrader(
        client,  # type: ignore[arg-type]
        BinanceBotConfig(margin_usd=100.0, leverage=10, fixed_qty=0.01, guards=MarketGuardConfig(fetch_live_calendar=False)),
        state_path=tmp_path / "bf.json",
        events_path=tmp_path / "bf.jsonl",
    )
    trader_fixed.connect()
    assert client.leverage_set == ("BTCUSDT", 10, "ISOLATED")
    assert trader_fixed.compute_order_qty(42500.0) == 0.01

    # Notional mode (fixed_qty=None): $100 margin * 10x = $1,000 / $42,500 = 0.0235 BTC
    trader_notional = BinanceDemoLiveTrader(
        client,  # type: ignore[arg-type]
        BinanceBotConfig(margin_usd=100.0, leverage=10, fixed_qty=None, guards=MarketGuardConfig(fetch_live_calendar=False)),
        state_path=tmp_path / "bn.json",
        events_path=tmp_path / "bn.jsonl",
    )
    trader_notional.connect()
    assert trader_notional.compute_order_qty(42500.0) == 0.0235


def test_binance_entry_brackets_and_rule4c_exit(tmp_path: Path) -> None:
    client = FakeBinanceClient()
    trader = BinanceDemoLiveTrader(
        client,  # type: ignore[arg-type]
        BinanceBotConfig(
            margin_usd=100.0,
            leverage=10,
            prefer_maker_entry=True,
            guards=MarketGuardConfig(fetch_live_calendar=False),
        ),
        state_path=tmp_path / "b.json",
        events_path=tmp_path / "b.jsonl",
    )
    trader.connect()

    # Place BUY entry + 1:2 brackets
    sig = {
        "timeframe": "M15",
        "strategy": "cci_hook",
        "side": "BUY",
        "atr": 100.0,
        "slMult": 2.0,
        "tpMult": 4.0,
        "confidence": 85,
    }
    res = trader._place_entry_and_brackets(sig, {"bid": 42500.0, "ask": 42500.5, "spread": 0.5})
    assert res["orderMode"] == "MAKER_LIMIT"
    assert res["sl"] == 42300.0  # 2x ATR
    assert res["tp"] == 42900.0  # 4x ATR (strict 1:2 RR)
    assert len(client.sl_orders) == 1
    assert any(o.get("reduceOnly") == "true" and o.get("type") == "LIMIT" for o in client.orders)


def test_binance_max_drawdown_halts_bot(tmp_path: Path) -> None:
    loss_trades = [
        {"orderId": 501, "side": "SELL", "price": "42000", "qty": "0.0235", "realizedPnl": "-105.0", "commission": "0.40", "time": 1796300000000}
    ]
    client = FakeBinanceClient(user_trades=loss_trades)
    trader = BinanceDemoLiveTrader(
        client,  # type: ignore[arg-type]
        BinanceBotConfig(
            margin_usd=100.0,
            leverage=10,
            max_drawdown_usd=100.0,
            guards=MarketGuardConfig(fetch_live_calendar=False),
        ),
        state_path=tmp_path / "b.json",
        events_path=tmp_path / "b.jsonl",
    )
    trader.connect()
    st = trader.step(now_utc=datetime(2026, 12, 5, 16, 0, tzinfo=timezone.utc))
    assert st["status"] == "HALTED"
    assert st["venue"] == "BINANCE_DEMO"
    assert st["lotSize"] == 0.01
    assert st["notionalUsd"] == 425.0
    assert st["realizedPnlUsd"] == pytest.approx(-105.4, abs=0.01)

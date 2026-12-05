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
from exness_mt5.live_trader import evaluate_signal_candidates, format_decision_log_line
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


def test_evaluate_signal_candidates_records_selected_outscored_and_rejected() -> None:
    candidates = [
        {
            "slot": "M15:cci_hook",
            "timeframe": "M15",
            "strategy": "cci_hook",
            "side": "SELL",
            "barTime": "2026-12-05 18:15",
            "confidence": 85,
            "rsi": 42.0,
            "atr": 180.0,
        },
        {
            "slot": "M5:alligator_aroon_adx",
            "timeframe": "M5",
            "strategy": "alligator_aroon_adx",
            "side": "SELL",
            "barTime": "2026-12-05 18:15",
            "confidence": 80,
            "rsi": 45.0,
            "atr": 120.0,
        },
        {
            "slot": "M1:stoch_pullback",
            "timeframe": "M1",
            "strategy": "stoch_pullback",
            "side": "BUY",
            "barTime": "2026-12-05 18:15",
            "confidence": 65,
            "rsi": 55.0,
            "atr": 50.0,
        },
    ]
    winner, decision = evaluate_signal_candidates(
        candidates,
        min_confidence=70,
        m15_consensus={"side": "SELL"},
        ltf_in_cooldown=False,
        htf_macro={"side": "SELL"},
        require_htf_macro_gate=True,
        require_m15_consensus_for_ltf=True,
    )
    assert winner is not None
    assert decision is not None
    assert winner["slot"] == "M15:cci_hook"
    assert winner["score"] == 117  # 85 + 20 + 12
    assert decision["winner"]["slot"] == "M15:cci_hook"
    assert decision["candidatesCount"] == 3
    assert decision["eligibleCount"] == 2

    by_slot = {row["slot"]: row for row in decision["evaluated"]}
    assert by_slot["M15:cci_hook"]["status"] == "SELECTED"
    assert by_slot["M5:alligator_aroon_adx"]["status"] == "OUTSCORED"
    assert "Outscored by M15:cci_hook (117 vs 98)" in by_slot["M5:alligator_aroon_adx"]["reason"]
    assert by_slot["M1:stoch_pullback"]["status"] == "REJECTED"
    assert "conf 65 < 70" in by_slot["M1:stoch_pullback"]["reason"]
    assert "htfMacro=SELL" in by_slot["M1:stoch_pullback"]["reason"]
    assert "m15Boss=SELL" in by_slot["M1:stoch_pullback"]["reason"]

    log_line = format_decision_log_line(decision)
    assert "winner=M15:cci_hook SELL (score=117)" in log_line
    assert "[OUTSCORED:" in log_line
    assert "[REJECTED:" in log_line


def test_binance_step_logs_signal_decision_and_slot_snapshots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    client = FakeBinanceClient()
    events_file = tmp_path / "events.jsonl"
    state_file = tmp_path / "state.json"
    trader = BinanceDemoLiveTrader(
        client,  # type: ignore[arg-type]
        BinanceBotConfig(
            margin_usd=100.0,
            leverage=10,
            guards=MarketGuardConfig(fetch_live_calendar=False),
        ),
        state_path=state_file,
        events_path=events_file,
    )
    trader.connect()

    # Simulate M1 firing BUY while macro=SELL and M15=NEUTRAL -> rejected and logged
    monkeypatch.setattr(trader, "_get_htf_macro_bias", lambda: {"side": "SELL", "h1Bias": "SELL", "h4Bias": "SELL"})
    monkeypatch.setattr(
        trader,
        "_get_m15_consensus",
        lambda: {"side": "NEUTRAL", "adx": 30.0, "emaBias": "SELL", "stTrend": "BUY", "close": 44000.0, "ema200": 47000.0, "barCloseTs": 0},
    )

    def fake_eval(slot: Any) -> dict[str, Any] | None:
        key = f"{slot.timeframe}:{slot.strategy}"
        if slot.timeframe == "M1":
            trader.slot_snapshots[key] = {
                "slot": key,
                "timeframe": "M1",
                "strategy": slot.strategy,
                "barTime": "2026-12-05 18:16",
                "signal": "BUY",
                "confidence": 80,
                "rsi": 48.0,
                "atr": 60.0,
                "close": 44000.0,
                "status": "PENDING",
                "score": None,
                "reason": "Candidate signal",
                "evaluatedAt": "2026-12-05T18:16:00+00:00",
            }
            return {
                "slot": key,
                "timeframe": "M1",
                "strategy": slot.strategy,
                "side": "BUY",
                "barTime": "2026-12-05 18:16",
                "atr": 60.0,
                "slMult": 2.0,
                "tpMult": 4.0,
                "rsi": 48.0,
                "confidence": 80,
            }
        trader.slot_snapshots[key] = {
            "slot": key,
            "timeframe": slot.timeframe,
            "strategy": slot.strategy,
            "barTime": "2026-12-05 18:15",
            "signal": "HOLD",
            "confidence": 60,
            "rsi": 50.0,
            "atr": 120.0,
            "close": 44000.0,
            "status": "HOLD",
            "score": None,
            "reason": "No trigger on closed bar",
            "evaluatedAt": "2026-12-05T18:16:00+00:00",
        }
        return None

    monkeypatch.setattr(trader, "_evaluate_slot", fake_eval)
    st = trader.step(now_utc=datetime(2026, 12, 5, 18, 16, tzinfo=timezone.utc))

    assert len(st["slotSnapshots"]) == 3
    m1_snap = next(s for s in st["slotSnapshots"] if s["timeframe"] == "M1")
    assert m1_snap["status"] == "REJECTED"
    assert "htfMacro=SELL" in m1_snap["reason"]
    assert "m15Boss=NEUTRAL" in m1_snap["reason"]

    assert len(st["recentDecisions"]) == 1
    assert st["recentDecisions"][0]["winner"] is None

    lines = [json.loads(line) for line in events_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(ev.get("event") == "SIGNAL_DECISION" for ev in lines)
    assert len(client.orders) == 0


def test_configure_margin_ignores_open_order_restart_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    client = BinanceFuturesDemoClient("https://demo-fapi.binance.com", "k", "s")
    calls: list[tuple[str, str]] = []

    def fake_signed(method: str, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        calls.append((method, path))
        if path == "/fapi/v1/marginType":
            raise RuntimeError('Binance POST /fapi/v1/marginType HTTP 400: {"code":-4067,"msg":"open orders"}')
        return {"leverage": 10}

    monkeypatch.setattr(client, "_signed_request", fake_signed)
    client.configure_margin_and_leverage("BTCUSDT", 10, "ISOLATED")
    assert calls == [("POST", "/fapi/v1/marginType"), ("POST", "/fapi/v1/leverage")]

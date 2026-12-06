"""Unit tests for the Demo-only Binance USD-M Futures BTCUSDT trader."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from exness_mt5.binance_trader import (
    BinanceBotConfig,
    BinanceDemoLiveTrader,
    BinanceFuturesDemoClient,
    main,
    round_step,
    round_tick,
)
from exness_mt5.live_trader import DEFAULT_BTC_SLOTS, evaluate_signal_candidates, format_decision_log_line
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

    def get_user_trades(
        self,
        symbol: str,
        start_time_ms: int,
        end_time_ms: int | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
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
        {"id": 1, "orderId": 501, "side": "SELL", "price": "42000", "qty": "0.0235", "realizedPnl": "-105.0", "commission": "0.40", "time": 1796300000000}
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
            # This scenario is a Saturday bar with the M1 slot, neither of which the defaults trade
            weekday_only=False,
            slots=DEFAULT_BTC_SLOTS,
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
                "barCloseTs": int(datetime(2026, 12, 5, 18, 16, tzinfo=timezone.utc).timestamp()),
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


def _make_trader(client: FakeBinanceClient, tmp_path: Path, **config: Any) -> BinanceDemoLiveTrader:
    trader = BinanceDemoLiveTrader(
        client,  # type: ignore[arg-type]
        BinanceBotConfig(guards=MarketGuardConfig(fetch_live_calendar=False), **config),
        state_path=tmp_path / "state.json",
        events_path=tmp_path / "events.jsonl",
    )
    trader.connect()
    return trader


def _logged_events(tmp_path: Path) -> list[str]:
    import json

    lines = (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["event"] for line in lines if line.strip()]


def _open_position(side: str, entry: float, update_ms: int) -> dict[str, Any]:
    return {
        "symbol": "BTCUSDT",
        "side": side,
        "qty": 0.01,
        "entryPrice": entry,
        "markPrice": entry,
        "profitUsd": 0.0,
        "leverage": 10,
        "isolatedMargin": entry * 0.001,
        "updateTimeMs": update_ms,
    }


class ClockedKlineClient(FakeBinanceClient):
    """Fake whose klines follow a clock: a slow downtrend that jumps far above EMA200 at `shift_ts`."""

    INTERVAL_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400}

    def __init__(self, now: float, shift_ts: float, position: dict[str, Any]) -> None:
        super().__init__(position=position)
        self.now = now
        self.shift_ts = shift_ts

    def price(self, ts: np.ndarray) -> np.ndarray:
        return 50000.0 - 0.2 * (ts - self.shift_ts) / 60.0 + 1500.0 * (ts >= self.shift_ts)

    def get_closed_klines(self, symbol: str, interval: str, limit: int = 260) -> pd.DataFrame:
        sec = self.INTERVAL_SECONDS[interval]
        last_open = (int(self.now) // sec - 1) * sec
        opens = (last_open - sec * np.arange(limit - 1, -1, -1)).astype(float)
        open_px = self.price(opens)
        close_px = self.price(opens + sec - 1)
        return pd.DataFrame(
            {
                "time": opens.astype(int),
                "open": open_px,
                "high": np.maximum(open_px, close_px) + 5.0,
                "low": np.minimum(open_px, close_px) - 5.0,
                "close": close_px,
                "tick_volume": 100.0,
                "time_str": [
                    datetime.fromtimestamp(int(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M") for t in opens
                ],
            }
        )


def test_trend_shift_exit_fires_while_position_open_at_steady_poll_cadence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boundary = 1_800_000_000.0 + 1800.0  # M15 bar close that breaks above EMA200 against the short
    start = boundary - 300.0
    client = ClockedKlineClient(
        now=start,
        shift_ts=boundary - 600.0,
        position=_open_position("SELL", 50000.0, int(start * 1000)),
    )
    monkeypatch.setattr("exness_mt5.binance_trader.time.time", lambda: client.now)
    trader = _make_trader(client, tmp_path)
    trader.active_trade_meta = {
        "orderId": 1,
        "timeframe": "M5",
        "strategy": "alligator_aroon_adx",
        "side": "SELL",
        "entryPrice": 50000.0,
        "sl": 55000.0,
        "tp": 45000.0,
        "qty": 0.01,
        "openTs": int(start),
    }

    # A fixed 7s poll never lets the M15 frame age past the consensus TTL on its own
    exit_at: float | None = None
    while client.now < boundary + 120.0:
        trader.step(now_utc=datetime.fromtimestamp(client.now, tz=timezone.utc))
        if client.position is None:
            exit_at = client.now
            break
        client.now += 7.0

    assert exit_at is not None, "Rule 4c never closed the short after M15 closed above EMA200"
    assert boundary <= exit_at <= boundary + 30.0
    assert "TREND_SHIFT_EXIT" in _logged_events(tmp_path)


ROUND_TRIP_FILLS: list[dict[str, Any]] = [
    # Short opened 2026-12-05 18:30:24 UTC, closed 2026-12-06 07:11:40 UTC
    {"id": 1, "orderId": 101, "side": "SELL", "price": "44061.30", "qty": "0.0100", "realizedPnl": "0", "commission": "0.17624520", "time": 1796495424000},
    {"id": 2, "orderId": 102, "side": "BUY", "price": "43529", "qty": "0.0100", "realizedPnl": "5.32300000", "commission": "0.17411600", "time": 1796541100000},
    # Short opened 07:30:18 UTC, stopped out 07:35:24 UTC
    {"id": 3, "orderId": 103, "side": "SELL", "price": "43614.90", "qty": "0.0100", "realizedPnl": "0", "commission": "0.17445960", "time": 1796542218000},
    {"id": 4, "orderId": 104, "side": "BUY", "price": "43832.90", "qty": "0.0100", "realizedPnl": "-2.18000000", "commission": "0.17533160", "time": 1796542524000},
]


def test_closed_trade_pnl_carries_entry_and_exit_commissions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeBinanceClient(user_trades=ROUND_TRIP_FILLS)
    trader = _make_trader(client, tmp_path)
    monkeypatch.setattr(trader, "_evaluate_slot", lambda slot: None)

    st = trader.step(now_utc=datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc))

    assert st["closedTrades"] == 2
    assert (st["wins"], st["losses"]) == (1, 1)
    assert st["totalFeesUsd"] == pytest.approx(-0.7002, abs=1e-4)
    # Gross 5.323 - 2.18 = 3.143, minus all four commissions (0.7002)
    assert st["realizedPnlUsd"] == pytest.approx(2.4428, abs=1e-4)

    loser, winner = st["closedDeals"]  # newest first
    assert loser["side"] == "SELL"
    assert loser["entryPrice"] == 43614.9
    assert loser["exitPrice"] == 43832.9
    assert loser["grossProfitUsd"] == pytest.approx(-2.18)
    assert loser["feesUsd"] == pytest.approx(-0.3498, abs=1e-4)
    assert loser["profitUsd"] == pytest.approx(-2.5298, abs=1e-4)

    assert winner["entryPrice"] == 44061.3
    assert winner["exitPrice"] == 43529.0
    assert winner["feesUsd"] == pytest.approx(-0.3504, abs=1e-4)
    assert winner["profitUsd"] == pytest.approx(4.9726, abs=1e-4)
    assert winner["openTime"] == "2026-12-05 18:30"
    assert winner["closeTime"] == "2026-12-06 07:11"


def test_fill_ledger_keeps_exit_of_older_position_and_fee_of_open_trade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fills = [
        # Exit of a long whose entry predates the bot's fill history
        {"id": 1, "orderId": 201, "side": "SELL", "price": "44000", "qty": "0.0100", "realizedPnl": "3.00", "commission": "0.20", "time": 1796495000000},
        # Entry of the short that is still open
        {"id": 2, "orderId": 202, "side": "SELL", "price": "44100", "qty": "0.0100", "realizedPnl": "0", "commission": "0.25", "time": 1796496000000},
    ]
    client = FakeBinanceClient(position=_open_position("SELL", 44100.0, 1796496000000), user_trades=fills)
    trader = _make_trader(client, tmp_path)
    monkeypatch.setattr(trader, "_evaluate_slot", lambda slot: None)

    st = trader.step(now_utc=datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc))

    assert st["closedTrades"] == 1
    assert st["closedDeals"][0]["side"] == "BUY"
    assert st["closedDeals"][0]["profitUsd"] == pytest.approx(2.80)
    # The open short has already paid its entry fee: 3.00 - 0.20 - 0.25
    assert st["realizedPnlUsd"] == pytest.approx(2.55)
    assert len(st["openPositions"]) == 1


def test_fill_that_reverses_the_position_is_split_between_both_trades(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fills = [
        {"id": 1, "orderId": 301, "side": "BUY", "price": "50000", "qty": "0.0100", "realizedPnl": "0", "commission": "0.20", "time": 1796495000000},
        # One 0.03 sell closes the 0.01 long and opens a 0.02 short
        {"id": 2, "orderId": 302, "side": "SELL", "price": "50100", "qty": "0.0300", "realizedPnl": "1.00", "commission": "0.60", "time": 1796496000000},
        {"id": 3, "orderId": 303, "side": "BUY", "price": "50000", "qty": "0.0200", "realizedPnl": "2.00", "commission": "0.40", "time": 1796497000000},
    ]
    client = FakeBinanceClient(user_trades=fills)
    trader = _make_trader(client, tmp_path)
    monkeypatch.setattr(trader, "_evaluate_slot", lambda slot: None)

    st = trader.step(now_utc=datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc))

    short_trade, long_trade = st["closedDeals"]  # newest first
    assert (long_trade["side"], long_trade["volume"]) == ("BUY", 0.01)
    assert (long_trade["entryPrice"], long_trade["exitPrice"]) == (50000.0, 50100.0)
    assert long_trade["feesUsd"] == pytest.approx(-0.40)  # its entry fee plus a third of the reversing fill's
    assert long_trade["profitUsd"] == pytest.approx(0.60)
    assert (short_trade["side"], short_trade["volume"]) == ("SELL", 0.02)
    assert (short_trade["entryPrice"], short_trade["exitPrice"]) == (50100.0, 50000.0)
    assert short_trade["feesUsd"] == pytest.approx(-0.80)
    assert short_trade["profitUsd"] == pytest.approx(1.20)
    assert st["realizedPnlUsd"] == pytest.approx(1.80)


class PagedTradesClient(FakeBinanceClient):
    """Fake enforcing the real userTrades contract: oldest first, `limit` rows, at most a 7-day span."""

    MAX_SPAN_MS = 7 * 24 * 3600 * 1000

    def __init__(self, user_trades: list[dict[str, Any]]) -> None:
        super().__init__(user_trades=user_trades)
        self.trade_calls: list[tuple[int, int | None, int]] = []

    def get_user_trades(
        self,
        symbol: str,
        start_time_ms: int,
        end_time_ms: int | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        self.trade_calls.append((start_time_ms, end_time_ms, limit))
        end = end_time_ms if end_time_ms is not None else start_time_ms + self.MAX_SPAN_MS
        if end - start_time_ms > self.MAX_SPAN_MS:
            raise RuntimeError(
                'Binance GET /fapi/v1/userTrades HTTP 400: {"code":-4165,"msg":"Maximum time interval is 7 days."}'
            )
        rows = [t for t in self.user_trades if start_time_ms <= int(t["time"]) <= end]
        return rows[:limit]


def test_fill_ledger_walks_past_page_limit_and_seven_day_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = 1_800_000_000.0
    clock = {"now": started}
    monkeypatch.setattr("exness_mt5.binance_trader.time.time", lambda: clock["now"])

    # 1,300 winning round trips, one every 10 minutes: 2,600 fills across ~9 days
    fills: list[dict[str, Any]] = []
    for i in range(1300):
        opened_ms = int((started + 600 + i * 600) * 1000)
        fills.append({"id": 2 * i + 1, "orderId": 5000 + 2 * i, "side": "SELL", "price": "50000", "qty": "0.0100", "realizedPnl": "0", "commission": "0.20", "time": opened_ms})
        fills.append({"id": 2 * i + 2, "orderId": 5001 + 2 * i, "side": "BUY", "price": "49900", "qty": "0.0100", "realizedPnl": "1.00", "commission": "0.20", "time": opened_ms + 60_000})

    client = PagedTradesClient(fills)
    trader = _make_trader(client, tmp_path)
    monkeypatch.setattr(trader, "_evaluate_slot", lambda slot: None)

    clock["now"] = started + 10 * 86400
    st = trader.step(now_utc=datetime.fromtimestamp(clock["now"], tz=timezone.utc))

    assert st["closedTrades"] == 1300
    assert st["realizedPnlUsd"] == pytest.approx(1300 * 0.60)
    assert st["totalFeesUsd"] == pytest.approx(-1300 * 0.40)
    first_pass = len(client.trade_calls)
    assert first_pass >= 3  # 2,600 fills over 10 days cannot come back in one request

    clock["now"] += 10.0
    st = trader.step(now_utc=datetime.fromtimestamp(clock["now"], tz=timezone.utc))

    assert st["closedTrades"] == 1300
    assert len(client.trade_calls) == first_pass + 1  # later polls only ask for what is new
    assert client.trade_calls[-1][0] > int((started + 9 * 86400) * 1000)


def test_fill_ledger_sees_new_fills_when_local_clock_runs_ahead_of_exchange(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = 1_800_000_000.0
    clock = {"now": started}
    monkeypatch.setattr("exness_mt5.binance_trader.time.time", lambda: clock["now"])
    client = PagedTradesClient([])
    trader = _make_trader(client, tmp_path)
    monkeypatch.setattr(trader, "_evaluate_slot", lambda slot: None)

    clock["now"] = started + 10 * 86400
    st = trader.step(now_utc=datetime.fromtimestamp(clock["now"], tz=timezone.utc))
    assert st["closedTrades"] == 0

    # Fills carry the exchange's clock, here two hours behind this machine's
    clock["now"] += 10.0
    exchange_ms = int((clock["now"] - 7200.0) * 1000)
    client.user_trades = [
        {"id": 1, "orderId": 401, "side": "BUY", "price": "50000", "qty": "0.0100", "realizedPnl": "0", "commission": "0.20", "time": exchange_ms - 1000},
        {"id": 2, "orderId": 402, "side": "SELL", "price": "50100", "qty": "0.0100", "realizedPnl": "1.00", "commission": "0.20", "time": exchange_ms},
    ]
    st = trader.step(now_utc=datetime.fromtimestamp(clock["now"], tz=timezone.utc))

    assert st["closedTrades"] == 1
    assert st["realizedPnlUsd"] == pytest.approx(0.60)


class AckMarketClient(FakeBinanceClient):
    """Fake whose MARKET entry answers like Binance's default ACK: no fill price or quantity."""

    def place_order(self, params: dict[str, Any]) -> dict[str, Any]:
        if params.get("type") == "MARKET" and params.get("reduceOnly") != "true":
            self.orders.append(params)
            self.position = _open_position(str(params["side"]), 42510.0, 0)
            return {"orderId": 2001, "status": "NEW", "avgPrice": "0.00000", "executedQty": "0"}
        return super().place_order(params)


def test_market_entry_anchors_brackets_to_real_fill(tmp_path: Path) -> None:
    client = AckMarketClient()
    trader = _make_trader(client, tmp_path, prefer_maker_entry=False)
    sig = {"timeframe": "M5", "strategy": "alligator_aroon_adx", "side": "BUY", "atr": 100.0, "slMult": 2.0, "tpMult": 4.0, "confidence": 90}

    res = trader._place_entry_and_brackets(sig, {"bid": 42500.0, "ask": 42500.5, "spread": 0.5})

    market = next(o for o in client.orders if o["type"] == "MARKET")
    assert market["newOrderRespType"] == "RESULT"
    assert res["orderMode"] == "MARKET"
    assert res["price"] == 42510.0  # the position's entry, not the 42500.5 quote read before the order
    assert res["qty"] == 0.01
    assert res["sl"] == 42310.0
    assert res["tp"] == 42910.0
    assert client.sl_orders[0]["stopPrice"] == 42310.0


class FailingStopClient(FakeBinanceClient):
    """Fake whose stop-loss placement fails `failures` times before it starts working."""

    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures
        self.sl_attempts = 0

    def place_stop_loss_order(self, symbol: str, close_side: str, stop_price: float, qty: float) -> dict[str, Any]:
        self.sl_attempts += 1
        if self.sl_attempts <= self.failures:
            raise RuntimeError("Binance POST /fapi/v1/order HTTP 503: service unavailable")
        return super().place_stop_loss_order(symbol, close_side, stop_price, qty)


ENTRY_SIGNAL: dict[str, Any] = {
    "timeframe": "M15",
    "strategy": "cci_hook",
    "side": "BUY",
    "atr": 100.0,
    "slMult": 2.0,
    "tpMult": 4.0,
    "confidence": 85,
}


def test_stop_loss_placement_is_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("exness_mt5.binance_trader.time.sleep", lambda _seconds: None)
    client = FailingStopClient(failures=1)
    trader = _make_trader(client, tmp_path)

    res = trader._place_entry_and_brackets(ENTRY_SIGNAL, {"bid": 42500.0, "ask": 42500.5, "spread": 0.5})

    assert client.sl_attempts == 2
    assert res["slBracket"] is True
    assert trader.active_trade_meta is not None
    assert trader.active_trade_meta["slBracket"] is True
    assert not any(o.get("reduceOnly") == "true" and o.get("type") == "MARKET" for o in client.orders)


def test_entry_is_flattened_when_stop_loss_cannot_be_placed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("exness_mt5.binance_trader.time.sleep", lambda _seconds: None)
    client = FailingStopClient(failures=99)
    trader = _make_trader(client, tmp_path)

    res = trader._place_entry_and_brackets(ENTRY_SIGNAL, {"bid": 42500.0, "ask": 42500.5, "spread": 0.5})

    assert client.sl_attempts == 3
    assert res["slBracket"] is False
    closes = [o for o in client.orders if o.get("reduceOnly") == "true" and o.get("type") == "MARKET"]
    assert len(closes) == 1
    assert closes[0]["side"] == "SELL"
    assert closes[0]["quantity"] == "0.0235"
    assert client.canceled_all >= 1  # resting take-profit removed with the position
    assert trader.active_trade_meta is None
    assert "NO_STOP_EXIT" in _logged_events(tmp_path)


def test_step_flattens_position_whose_stop_never_attached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeBinanceClient(position=_open_position("BUY", 42500.0, 1796500000000))
    trader = _make_trader(client, tmp_path)
    monkeypatch.setattr(trader, "_evaluate_slot", lambda slot: None)
    trader.active_trade_meta = {
        "orderId": 7,
        "timeframe": "M5",
        "strategy": "alligator_aroon_adx",
        "side": "BUY",
        "entryPrice": 42500.0,
        "sl": 42300.0,
        "tp": 42900.0,
        "qty": 0.01,
        "openTs": 1796500000,
        "slBracket": False,
    }

    st = trader.step(now_utc=datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc))

    assert client.position is None
    assert st["openPositions"] == []
    assert "NO_STOP_EXIT" in _logged_events(tmp_path)


def test_default_config_trades_weekdays_without_m1_and_caps_fees() -> None:
    cfg = BinanceBotConfig()

    assert cfg.weekday_only is True
    assert [(s.timeframe, s.strategy) for s in cfg.slots] == [("M15", "cci_hook"), ("H4", "alligator_aroon_adx")]
    assert cfg.max_fee_to_risk == 0.25
    assert cfg.taker_fee_rate == 0.0005


def test_default_config_sizes_the_h4_slot_down_and_keeps_it_out_of_rule4c() -> None:
    cfg = BinanceBotConfig()

    assert dict(cfg.qty_scale_by_timeframe) == {"H4": 0.3}
    assert cfg.trend_exit_exempt_timeframes == ("H4",)
    assert cfg.max_signal_age_seconds == 120.0


def test_selector_rejects_candidates_whose_fees_exceed_the_risk_cap() -> None:
    candidates = [
        {"slot": "M15:cci_hook", "timeframe": "M15", "strategy": "cci_hook", "side": "BUY", "confidence": 90, "atr": 70.0, "feeToRisk": 0.31},
        {
            "slot": "M5:alligator_aroon_adx",
            "timeframe": "M5",
            "strategy": "alligator_aroon_adx",
            "side": "BUY",
            "confidence": 80,
            "atr": 120.0,
            "feeToRisk": 0.18,
        },
    ]
    gates: dict[str, Any] = {
        "min_confidence": 70,
        "m15_consensus": {"side": "BUY"},
        "ltf_in_cooldown": False,
        "htf_macro": {"side": "BUY"},
        "require_htf_macro_gate": True,
        "require_m15_consensus_for_ltf": True,
    }

    uncapped, _ = evaluate_signal_candidates(candidates, **gates)
    assert uncapped is not None
    assert uncapped["slot"] == "M15:cci_hook"

    capped, decision = evaluate_signal_candidates(candidates, **gates, max_fee_to_risk=0.25)
    assert capped is not None
    assert decision is not None
    assert capped["slot"] == "M5:alligator_aroon_adx"
    by_slot = {row["slot"]: row for row in decision["evaluated"]}
    assert by_slot["M15:cci_hook"]["status"] == "REJECTED"
    assert by_slot["M15:cci_hook"]["reason"] == "fees 31.0% of risk > 25.0%"
    assert by_slot["M5:alligator_aroon_adx"]["status"] == "SELECTED"


# 08:00 UTC closes a bar on every timeframe, so each default slot has a signal that is seconds old
MONDAY = datetime(2026, 12, 7, 8, 0, tzinfo=timezone.utc)
SATURDAY = datetime(2026, 12, 5, 8, 0, tzinfo=timezone.utc)


class BarClockClient(FakeBinanceClient):
    """Fake whose newest bar on every interval is the one that closed last at `now`.

    Prices keep rising as in the base fake until `htf_downtrend` is set, which mirrors the H1 and
    H4 candles into a falling market.
    """

    def __init__(self, now: float) -> None:
        super().__init__()
        self.now = now
        self.htf_downtrend = False

    def get_closed_klines(self, symbol: str, interval: str, limit: int = 260) -> pd.DataFrame:
        df = super().get_closed_klines(symbol, interval, limit)
        sec = ClockedKlineClient.INTERVAL_SECONDS[interval]
        last_open = (int(self.now) // sec - 1) * sec
        df["time"] = last_open - sec * np.arange(len(df) - 1, -1, -1)
        df["time_str"] = [datetime.fromtimestamp(int(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M") for t in df["time"]]
        if self.htf_downtrend and interval in ("1h", "4h"):
            df[["open", "high", "low", "close"]] = 84000.0 - df[["open", "low", "high", "close"]].to_numpy()
        return df


def _buy_signal_on_last_bar(atr: float) -> Any:
    """Stand-in for the indicator engine: every slot fires a 90-confidence BUY on its last closed bar."""

    def fake_indicators(df: pd.DataFrame, params: Any) -> pd.DataFrame:
        out = df.copy()
        out["signal"] = "HOLD"
        out.loc[out.index[-1], "signal"] = "BUY"
        out["atr"] = atr
        out["rsi"] = 55.0
        out["confidence"] = 90
        return out

    return fake_indicators


def _step_with_buy_signal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    atr: float,
    now_utc: datetime,
) -> tuple[FakeBinanceClient, dict[str, Any]]:
    """Run one step of a default-config trader while every slot signals BUY and every gate agrees."""
    client = BarClockClient(now_utc.timestamp())
    trader = _make_trader(client, tmp_path)
    monkeypatch.setattr("exness_mt5.binance_trader.compute_indicators", _buy_signal_on_last_bar(atr))
    monkeypatch.setattr(trader, "_get_htf_macro_bias", lambda: {"side": "BUY", "h1Bias": "BUY", "h4Bias": "BUY"})
    monkeypatch.setattr(
        trader,
        "_get_m15_consensus",
        lambda: {"side": "BUY", "adx": 30.0, "emaBias": "BUY", "stTrend": "BUY", "close": 42518.0, "ema200": 42000.0, "barCloseTs": 0},
    )
    return client, trader.step(now_utc=now_utc)


def test_entry_is_taken_when_fees_fit_within_the_risk_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The last closed bar is at 42518, so two 0.05% taker fees cost 42.52 per BTC. Against a stop of
    # 2 x ATR = 200 that is 21.3% of the risk.
    client, st = _step_with_buy_signal(tmp_path, monkeypatch, atr=100.0, now_utc=MONDAY)

    assert len(client.sl_orders) == 1
    filled = next(ev for ev in st["recentEvents"] if ev["event"] == "ORDER_FILLED")
    # With both slots at confidence 90 the H4 slot outscores the M15 one, 90 + 25 + 8 against 90 + 20 + 12
    assert filled["slot"] == "H4:alligator_aroon_adx"
    assert client.orders[0]["quantity"] == "0.003"
    assert filled["feeToRisk"] == pytest.approx(0.2126)


def test_entry_is_skipped_when_fees_exceed_the_risk_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Same bar with a stop of 2 x ATR = 120: the fees are 35.4% of the risk, above the 25% cap
    client, st = _step_with_buy_signal(tmp_path, monkeypatch, atr=60.0, now_utc=MONDAY)

    assert client.orders == []
    assert st["selectorStatus"]["maxFeeToRisk"] == 0.25
    assert st["recentDecisions"][0]["winner"] is None
    assert [snap["status"] for snap in st["slotSnapshots"]] == ["REJECTED", "REJECTED"]
    assert {snap["reason"] for snap in st["slotSnapshots"]} == {"fees 35.4% of risk > 25.0%"}


def test_default_config_pauses_entries_on_weekends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, st = _step_with_buy_signal(tmp_path, monkeypatch, atr=100.0, now_utc=SATURDAY)

    assert client.orders == []
    assert st["entryWindowUtc"] == "Mon-Fri UTC"
    assert st["selectorStatus"]["weekendPaused"] is True
    assert {snap["reason"] for snap in st["slotSnapshots"]} == {"Weekend pause"}


@pytest.mark.parametrize(
    ("extra_args", "weekday_only", "max_fee_to_risk"),
    [
        ([], True, 0.25),
        (["--no-weekday-only", "--max-fee-risk", "0"], False, None),
    ],
)
def test_usual_launch_command_gets_the_loss_reducers_unless_switched_off(
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
    weekday_only: bool,
    max_fee_to_risk: float | None,
) -> None:
    captured: dict[str, BinanceBotConfig] = {}

    class RecordingTrader:
        def __init__(self, client: Any, bot_config: BinanceBotConfig) -> None:
            captured["cfg"] = bot_config

        def run_forever(self) -> None:
            pass

    launch = ["binance_trader", "--symbol", "BTCUSDT", "--margin-usd", "100", "--leverage", "10", "--qty", "0.01", "--max-dd", "100", "--poll", "2"]
    monkeypatch.setattr("sys.argv", launch + extra_args)
    monkeypatch.setattr("exness_mt5.binance_trader.load_binance_demo_credentials", lambda: ("https://demo-fapi.binance.com", "k", "s"))
    monkeypatch.setattr("exness_mt5.binance_trader.BinanceDemoLiveTrader", RecordingTrader)

    main()

    cfg = captured["cfg"]
    assert cfg.weekday_only is weekday_only
    assert cfg.max_fee_to_risk == max_fee_to_risk
    assert [s.timeframe for s in cfg.slots] == ["M15", "H4"]
    assert dict(cfg.qty_scale_by_timeframe) == {"H4": 0.3}


def test_order_quantity_is_scaled_for_h4_in_both_sizing_modes(tmp_path: Path) -> None:
    fixed = _make_trader(FakeBinanceClient(), tmp_path)
    assert fixed.compute_order_qty(42500.0, "M15") == 0.01
    assert fixed.compute_order_qty(42500.0, "H4") == 0.003
    # The reduced order is refused, not raised to the minimum, once it falls below it: 0.003 BTC at $16,000 is $48
    with pytest.raises(ValueError, match="minNotional"):
        fixed.compute_order_qty(16000.0, "H4")

    notional = _make_trader(FakeBinanceClient(), tmp_path, fixed_qty=None)
    assert notional.compute_order_qty(42500.0, "M15") == 0.0235
    assert notional.compute_order_qty(42500.0, "H4") == 0.007  # 30% of $1,000 at $42,500


@pytest.mark.parametrize(
    ("timeframe", "strategy", "quantity"),
    [
        ("M15", "cci_hook", "0.01"),
        ("H4", "alligator_aroon_adx", "0.003"),
    ],
)
def test_entry_and_its_brackets_use_the_quantity_of_the_signal_timeframe(
    tmp_path: Path,
    timeframe: str,
    strategy: str,
    quantity: str,
) -> None:
    client = FakeBinanceClient()
    trader = _make_trader(client, tmp_path, prefer_maker_entry=False)
    sig = {"timeframe": timeframe, "strategy": strategy, "side": "BUY", "atr": 100.0, "slMult": 2.0, "tpMult": 4.0, "confidence": 90}

    res = trader._place_entry_and_brackets(sig, {"bid": 42500.0, "ask": 42500.5, "spread": 0.5})

    entry = next(o for o in client.orders if o["type"] == "MARKET")
    take_profit = next(o for o in client.orders if o["type"] == "LIMIT" and o.get("reduceOnly") == "true")
    assert entry["quantity"] == quantity
    assert take_profit["quantity"] == quantity
    assert client.sl_orders[0]["qty"] == float(quantity)
    assert res["qty"] == float(quantity)
    assert trader.active_trade_meta is not None
    assert trader.active_trade_meta["timeframe"] == timeframe


def test_trend_shift_exit_leaves_an_h4_trade_to_its_stop_and_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The scenario that closes an M5 short above: M15 closes far above EMA200 at `boundary`
    boundary = 1_800_000_000.0 + 1800.0
    start = boundary - 300.0
    client = ClockedKlineClient(
        now=start,
        shift_ts=boundary - 600.0,
        position=_open_position("SELL", 50000.0, int(start * 1000)),
    )
    monkeypatch.setattr("exness_mt5.binance_trader.time.time", lambda: client.now)
    trader = _make_trader(client, tmp_path)
    trader.active_trade_meta = {
        "orderId": 1,
        "timeframe": "H4",
        "strategy": "alligator_aroon_adx",
        "side": "SELL",
        "entryPrice": 50000.0,
        "sl": 55000.0,
        "tp": 45000.0,
        "qty": 0.003,
        "openTs": int(start),
    }

    st: dict[str, Any] = {}
    while client.now < boundary + 120.0:
        st = trader.step(now_utc=datetime.fromtimestamp(client.now, tz=timezone.utc))
        client.now += 7.0

    assert st["selectorStatus"]["m15Close"] > st["selectorStatus"]["m15Ema200"]  # the breach did happen
    assert client.position is not None
    assert len(st["openPositions"]) == 1
    assert all(ev["event"] != "TREND_SHIFT_EXIT" for ev in trader.recent_events)
    assert not any(o.get("reduceOnly") == "true" for o in client.orders)


@pytest.mark.parametrize(
    ("seconds_after_close", "traded"),
    [
        (0, True),
        (120, True),
        (121, False),
    ],
)
def test_signal_is_only_traded_within_two_minutes_of_its_bar_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seconds_after_close: int,
    traded: bool,
) -> None:
    # 09:00 UTC closes an M15 bar. The newest H4 bar closed at 08:00, as it would after a restart.
    now = datetime(2026, 12, 7, 9, 0, tzinfo=timezone.utc) + timedelta(seconds=seconds_after_close)
    client, st = _step_with_buy_signal(tmp_path, monkeypatch, atr=100.0, now_utc=now)

    stale = {ev["slot"]: ev["reason"] for ev in st["recentEvents"] if ev["event"] == "STALE_SIGNAL"}
    assert stale["H4:alligator_aroon_adx"] == f"Signal bar closed {3600 + seconds_after_close}s ago (limit 120s)"
    by_slot = {snap["slot"]: snap for snap in st["slotSnapshots"]}
    assert by_slot["H4:alligator_aroon_adx"]["status"] == "REJECTED"
    assert by_slot["H4:alligator_aroon_adx"]["reason"] == stale["H4:alligator_aroon_adx"]

    if traded:
        filled = next(ev for ev in st["recentEvents"] if ev["event"] == "ORDER_FILLED")
        assert filled["slot"] == "M15:cci_hook"
        assert client.orders[0]["quantity"] == "0.01"
        assert len(client.sl_orders) == 1
    else:
        assert client.orders == []
        assert stale["M15:cci_hook"] == "Signal bar closed 121s ago (limit 120s)"
        assert st["recentDecisions"] == []


def test_macro_gate_is_read_from_candles_fetched_after_the_signal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before_close = MONDAY.timestamp() - 30.0
    client = BarClockClient(before_close)
    trader = _make_trader(client, tmp_path)
    monkeypatch.setattr(trader, "_evaluate_slot", lambda slot: None)
    st = trader.step(now_utc=datetime.fromtimestamp(before_close, tz=timezone.utc))
    assert st["selectorStatus"]["htfMacro"] == "BUY"

    # The H1 and H4 bars that close at 08:00 turn the macro bias, and an M15 BUY fires on that close
    # while the H1 and H4 frames cached half a minute earlier are still within their cache lifetime
    client.now = MONDAY.timestamp()
    client.htf_downtrend = True
    signal = {
        "slot": "M15:cci_hook",
        "timeframe": "M15",
        "strategy": "cci_hook",
        "side": "BUY",
        "barTime": "2026-12-07 07:45",
        "barCloseTs": int(MONDAY.timestamp()),
        "atr": 100.0,
        "slMult": 2.0,
        "tpMult": 4.0,
        "rsi": 55.0,
        "confidence": 90,
    }
    monkeypatch.setattr(trader, "_evaluate_slot", lambda slot: dict(signal) if slot.timeframe == "M15" else None)
    st = trader.step(now_utc=MONDAY)

    assert client.orders == []
    assert st["selectorStatus"]["htfMacro"] == "SELL"
    assert st["recentDecisions"][0]["winner"] is None
    assert st["recentDecisions"][0]["evaluated"][0]["reason"] == "htfMacro=SELL (need BUY)"


def test_macro_bias_follows_a_new_h4_bar_while_the_h1_frame_is_still_cached(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": MONDAY.timestamp() - 30.0}
    monkeypatch.setattr("exness_mt5.binance_trader.time.time", lambda: clock["now"])
    client = BarClockClient(clock["now"])
    trader = _make_trader(client, tmp_path)
    assert trader._get_htf_macro_bias()["side"] == "BUY"

    # 35 seconds later the H4 slot's own poll, on its 15-second cache, loads the H4 bar that closed
    # at 08:00 and turned the trend. The H1 frame was cached for a minute and has not been read again.
    clock["now"] = client.now = MONDAY.timestamp() + 5.0
    client.htf_downtrend = True
    trader._get_klines_cached("H4", limit=260, ttl_sec=15.0)
    macro = trader._get_htf_macro_bias()

    assert (macro["h1Bias"], macro["h4Bias"], macro["side"]) == ("BUY", "SELL", "NEUTRAL")

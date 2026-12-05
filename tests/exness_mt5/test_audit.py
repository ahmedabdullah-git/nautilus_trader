"""Unit tests for the live Demo bot per-slot & Go/No-Go auditor."""

from __future__ import annotations

from exness_mt5.audit import format_audit_report, summarize_trades


def test_summarize_trades_per_slot_and_go_nogo() -> None:
    events = [
        {"event": "ORDER_FILLED", "order": 1, "timeframe": "M15", "strategy": "cci_hook"},
        {"event": "ORDER_FILLED", "order": 2, "timeframe": "M5", "strategy": "alligator_aroon_adx"},
        {"event": "ORDER_FILLED", "order": 3, "timeframe": "M1", "strategy": "stoch_pullback"},
        {"event": "TREND_SHIFT_EXIT"},
        {"event": "GUARD_BLOCKED"},
    ]
    deals = [
        {"order": 1, "profitUsd": 12.0, "closeTs": 100, "entryComment": "nt-M15-cci_hook"},
        {"order": 2, "profitUsd": -5.0, "closeTs": 200, "entryComment": "nt-M5-alligato"},
        {"order": 3, "profitUsd": 10.0, "closeTs": 300, "entryComment": "nt-M1-stoch_pu"},
    ]
    summary = summarize_trades(deals, events, budget_usd=100.0)
    assert summary["trades"] == 3
    assert summary["wins"] == 2
    assert summary["losses"] == 1
    assert summary["netPnlUsd"] == 17.0
    assert summary["maxDrawdownUsd"] == 5.0
    assert summary["trendShiftExits"] == 1
    assert summary["guardBlocks"] == 1
    assert "M15:cci_hook" in summary["perSlot"]
    assert "M5:alligator_aroon_adx" in summary["perSlot"]
    assert "M1:stoch_pullback" in summary["perSlot"]
    assert summary["readyForLive"] is False  # < 50 trades

    text = format_audit_report(summary)
    assert "M15:cci_hook" in text
    assert "KEEP TESTING ON DEMO" in text

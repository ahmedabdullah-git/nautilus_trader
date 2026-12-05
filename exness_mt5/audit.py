"""Per-slot scoreboard & live-vs-backtest parity auditor for DemoLiveTrader."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from exness_mt5.config import ExnessMT5Config
from exness_mt5.live_trader import BOT_MAGIC_NUMBER, EVENTS_FILE, STATE_FILE
from exness_mt5.signal_strategy import MT5_TIMEFRAMES, SignalParams, compute_indicators


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def _extract_slot(deal: dict[str, Any], order_map: dict[int, dict[str, Any]]) -> str:
    order_id = int(deal.get("order", 0) or 0)
    if order_id in order_map:
        rec = order_map[order_id]
        tf = str(rec.get("timeframe", ""))
        strat = str(rec.get("strategy", ""))
        if tf and strat:
            return f"{tf}:{strat}"
    comment = str(deal.get("entryComment") or deal.get("comment") or "")
    parts = comment.split("-")
    if len(parts) >= 3 and parts[0] == "nt":
        return f"{parts[1].upper()}:{'-'.join(parts[2:])}"
    return "UNKNOWN"


def summarize_trades(
    closed_deals: list[dict[str, Any]],
    events: list[dict[str, Any]],
    budget_usd: float = 100.0,
) -> dict[str, Any]:
    """Compute overall metrics, per-slot breakdown, and Go/No-Go readiness scorecard."""
    order_map = {
        int(ev["order"]): ev
        for ev in events
        if ev.get("event") == "ORDER_FILLED" and ev.get("order")
    }
    ordered = sorted(closed_deals, key=lambda d: int(d.get("closeTs", 0)))
    pnls = np.array([float(d.get("profitUsd", 0.0)) for d in ordered], dtype=float)

    eq = budget_usd
    peak = budget_usd
    max_dd = 0.0
    for p in pnls:
        eq += float(p)
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)

    n = len(pnls)
    wins = pnls[pnls > 0]
    losses = -pnls[pnls <= 0]
    wr = (100.0 * len(wins) / n) if n else 0.0
    pf = float(wins.sum() / losses.sum()) if losses.sum() > 0 else (float("inf") if len(wins) else 0.0)
    net = float(pnls.sum()) if n else 0.0
    exp = (net / n) if n else 0.0

    # Per-slot breakdown
    slot_groups: dict[str, list[float]] = {}
    for d in ordered:
        slot = _extract_slot(d, order_map)
        slot_groups.setdefault(slot, []).append(float(d.get("profitUsd", 0.0)))

    per_slot: dict[str, dict[str, Any]] = {}
    for slot, vals in sorted(slot_groups.items()):
        arr = np.array(vals, dtype=float)
        sw = arr[arr > 0]
        sl = -arr[arr <= 0]
        spf = float(sw.sum() / sl.sum()) if sl.sum() > 0 else (float("inf") if len(sw) else 0.0)
        swr = 100.0 * len(sw) / len(arr)
        per_slot[slot] = {
            "trades": len(arr),
            "wins": int(len(sw)),
            "losses": int(len(sl)),
            "winRatePct": round(swr, 1),
            "profitFactor": round(spf, 2) if np.isfinite(spf) else None,
            "netPnlUsd": round(float(arr.sum()), 2),
            "flagWeak": bool(len(arr) >= 20 and spf < 1.0),
        }

    trend_exits = sum(1 for ev in events if ev.get("event") == "TREND_SHIFT_EXIT")
    guard_blocks = sum(1 for ev in events if ev.get("event") == "GUARD_BLOCKED")

    go_checks = {
        "minTrades50": n >= 50,
        "winRate42": wr >= 42.0,
        "profitFactor140": pf >= 1.40,
        "maxDdUnder20": max_dd < 20.0,
    }
    return {
        "trades": n,
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "winRatePct": round(wr, 1),
        "profitFactor": round(pf, 2) if np.isfinite(pf) else None,
        "netPnlUsd": round(net, 2),
        "netPnlPct": round((net / budget_usd * 100.0) if budget_usd > 0 else 0.0, 2),
        "expectancyUsd": round(exp, 3),
        "maxDrawdownUsd": round(max_dd, 2),
        "trendShiftExits": trend_exits,
        "guardBlocks": guard_blocks,
        "perSlot": per_slot,
        "goNoGo": go_checks,
        "readyForLive": all(go_checks.values()),
    }


def check_live_backtest_parity(
    events: list[dict[str, Any]],
    symbol: str,
    mt5_module: Any,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Replay historical bars up to each live ORDER_FILLED barTime and check exact signal match."""
    fills = [ev for ev in events if ev.get("event") == "ORDER_FILLED"][-limit:]
    results: list[dict[str, Any]] = []
    for ev in fills:
        tf = str(ev.get("timeframe", ""))
        strat = str(ev.get("strategy", ""))
        side = str(ev.get("side", ""))
        bar_time = str(ev.get("barTime", ""))
        fill_price = float(ev.get("price", 0.0))
        if tf not in MT5_TIMEFRAMES or not strat or not bar_time:
            continue
        try:
            target_dt = datetime.strptime(bar_time, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        mt5_tf = getattr(mt5_module, MT5_TIMEFRAMES[tf], None)
        if mt5_tf is None:
            continue
        # Fetch 260 bars ending right on target_dt
        rates = mt5_module.copy_rates_from(symbol, mt5_tf, target_dt, 260)
        if rates is None or len(rates) < 85:
            results.append({"barTime": bar_time, "slot": f"{tf}:{strat}", "liveSide": side, "status": "NO_DATA"})
            continue
        df = pd.DataFrame(rates)
        df["time_str"] = [
            datetime.fromtimestamp(int(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
            for t in df["time"]
        ]
        enr = compute_indicators(df, SignalParams(strategy=strat))
        sub = enr[enr["time_str"] == bar_time]
        if sub.empty:
            results.append({"barTime": bar_time, "slot": f"{tf}:{strat}", "liveSide": side, "status": "BAR_MISSING"})
            continue
        row = sub.iloc[-1]
        bt_sig = str(row["signal"])
        bar_close = float(row["close"])
        slip = (fill_price - bar_close) if side == "BUY" else (bar_close - fill_price)
        results.append(
            {
                "barTime": bar_time,
                "slot": f"{tf}:{strat}",
                "liveSide": side,
                "backtestSide": bt_sig,
                "match": bt_sig == side,
                "barClose": round(bar_close, 2),
                "fillPrice": round(fill_price, 2),
                "slippagePrice": round(slip, 2),
            }
        )
    return results


def format_audit_report(summary: dict[str, Any], parity: list[dict[str, Any]] | None = None) -> str:
    lines = [
        "=== LIVE DEMO BOT AUDIT SCOREBOARD ===",
        (
            f"Trades: {summary['trades']} ({summary['wins']}W/{summary['losses']}L) | "
            f"WR: {summary['winRatePct']:.1f}% | PF: {summary['profitFactor']} | "
            f"Net: ${summary['netPnlUsd']:+.2f} ({summary['netPnlPct']:+.2f}%) | "
            f"Exp: ${summary['expectancyUsd']:+.3f}/tr | MaxDD: -${summary['maxDrawdownUsd']:.2f}"
        ),
        f"Guards blocked: {summary['guardBlocks']} | Rule 4c exits: {summary['trendShiftExits']}",
        "",
        "Per-Slot Breakdown:",
    ]
    if not summary["perSlot"]:
        lines.append("  (no closed trades yet)")
    else:
        for slot, st in summary["perSlot"].items():
            flag = " [WEAK >=20t PF<1]" if st["flagWeak"] else ""
            lines.append(
                f"  {slot:24s} | n={st['trades']:3d} ({st['wins']}W/{st['losses']}L) "
                f"| WR={st['winRatePct']:4.1f}% | PF={st['profitFactor']} | Net=${st['netPnlUsd']:+6.2f}{flag}"
            )
    g = summary["goNoGo"]
    lines.extend(
        [
            "",
            "Go / No-Go Criteria:",
            f"  [{'PASS' if g['minTrades50'] else 'WAIT'}] >= 50 closed trades ({summary['trades']}/50)",
            f"  [{'PASS' if g['winRate42'] else 'FAIL'}] Win Rate >= 42.0% ({summary['winRatePct']:.1f}%)",
            f"  [{'PASS' if g['profitFactor140'] else 'FAIL'}] Profit Factor >= 1.40 ({summary['profitFactor']})",
            f"  [{'PASS' if g['maxDdUnder20'] else 'FAIL'}] Max DD < $20.00 (-${summary['maxDrawdownUsd']:.2f})",
            f"VERDICT: {'READY FOR MICRO LIVE' if summary['readyForLive'] else 'KEEP TESTING ON DEMO'}",
        ]
    )
    if parity is not None:
        lines.append("")
        matches = sum(1 for p in parity if p.get("match") is True)
        checked = sum(1 for p in parity if "match" in p)
        lines.append(f"Live-vs-Backtest Parity ({matches}/{checked} exact matches):")
        for p in parity[-10:]:
            if "match" in p:
                tag = "MATCH" if p["match"] else "MISMATCH"
                lines.append(
                    f"  {p['barTime']} {p['slot']:22s} live={p['liveSide']:4s} bt={p['backtestSide']:4s} "
                    f"[{tag}] slip=${p['slippagePrice']:+.2f}"
                )
            else:
                lines.append(f"  {p['barTime']} {p['slot']:22s} [{p.get('status')}]")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit DemoLiveTrader per-slot stats & backtest parity")
    parser.add_argument("--state", type=Path, default=STATE_FILE)
    parser.add_argument("--events", type=Path, default=EVENTS_FILE)
    parser.add_argument("--parity", action="store_true", help="Connect to MT5 to verify live-vs-backtest parity")
    args = parser.parse_args()

    state = json.loads(args.state.read_text(encoding="utf-8")) if args.state.is_file() else {}
    events = _load_jsonl(args.events)
    started_at = str(state.get("startedAt", ""))
    if started_at:
        events = [ev for ev in events if str(ev.get("ts", "")) >= started_at]

    deals = state.get("closedDeals", [])
    budget = float(state.get("budgetUsd", 100.0))
    summary = summarize_trades(deals, events, budget_usd=budget)

    parity = None
    if args.parity:
        import MetaTrader5 as mt5  # type: ignore[import-not-found]

        cfg = ExnessMT5Config.from_env()
        mt5.initialize(path=cfg.mt5_path, login=cfg.login, password=cfg.password, server=cfg.server)
        try:
            symbol = str(state.get("symbol", "BTCUSDm"))
            mt5.symbol_select(symbol, True)
            parity = check_live_backtest_parity(events, symbol, mt5)
        finally:
            mt5.shutdown()

    print(format_audit_report(summary, parity=parity))


if __name__ == "__main__":
    main()

"""Demo-only live multi-timeframe BTCUSDm trader with strict $100 allocation cap."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from exness_mt5.config import ExnessMT5Config
from exness_mt5.market_guards import BOT_CONTROLS_FILE, MarketGuardConfig, MarketGuards, write_guards_enabled
from exness_mt5.signal_strategy import (
    MT5_TIMEFRAMES,
    SignalParams,
    compute_indicators,
)


BOT_MAGIC_NUMBER = 20260002
GOLD_BOT_MAGIC_NUMBER = 20260003
STATE_FILE = Path("logs") / "btc_live_bot.json"
EVENTS_FILE = Path("logs") / "btc_live_trades.jsonl"
GOLD_STATE_FILE = Path("logs") / "gold_live_bot.json"
GOLD_EVENTS_FILE = Path("logs") / "gold_live_trades.jsonl"


@dataclass(frozen=True)
class StrategySlot:
    """A single timeframe + strategy pairing evaluated on each closed candle."""

    timeframe: str
    strategy: str
    sl_atr_mult: float = 2.0
    tp_atr_mult: float = 1.5
    bars: int = 260


TF_SCORE_WEIGHT: dict[str, int] = {
    "H4": 25,
    "H1": 22,
    "M30": 20,
    "M15": 20,
    "M5": 10,
    "M1": 0,
}

ENGINE_SCORE_WEIGHT: dict[str, int] = {
    "cci_hook": 12,
    "vwap_pullback": 10,
    "vidya_macd": 10,
    "alligator_aroon_adx": 8,
    "kama_hma": 8,
    "donchian_vhf": 8,
    "ichimoku_tenkan": 6,
    "stoch_pullback": 4,
}


def evaluate_signal_candidates(
    candidates: list[dict[str, Any]],
    *,
    min_confidence: int,
    m15_consensus: dict[str, Any],
    ltf_in_cooldown: bool,
    htf_macro: dict[str, Any] | None,
    require_htf_macro_gate: bool,
    require_m15_consensus_for_ltf: bool,
    max_fee_to_risk: float | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Compare all closed-bar candidates, record exact pass/reject/score reasons, and pick the best."""
    if not candidates:
        return None, None

    boss_side = str(m15_consensus.get("side", "NEUTRAL"))
    macro_side = str(htf_macro.get("side", "ANY")) if htf_macro is not None else "ANY"

    eligible: list[tuple[int, int, int, int, int, dict[str, Any]]] = []
    reject_map: dict[int, list[str]] = {}
    meta_rows: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        tf = str(cand.get("timeframe", ""))
        strat = str(cand.get("strategy", ""))
        side = str(cand.get("side", ""))
        slot_key = str(cand.get("slot") or f"{tf}:{strat}")
        conf = int(cand.get("confidence", 0))
        tf_w = TF_SCORE_WEIGHT.get(tf, 0)
        eng_w = ENGINE_SCORE_WEIGHT.get(strat, 0)
        score = conf + tf_w + eng_w

        rejects: list[str] = []
        if conf < min_confidence:
            rejects.append(f"conf {conf} < {min_confidence}")
        if require_htf_macro_gate and macro_side != "ANY" and side != macro_side:
            rejects.append(f"htfMacro={macro_side} (need {side})")
        if tf in ("M1", "M5"):
            if ltf_in_cooldown:
                rejects.append("ltf 90m cooldown")
            if require_m15_consensus_for_ltf and side != boss_side:
                rejects.append(f"m15Boss={boss_side} (need {side})")
        # Only a venue that can price a round trip attaches feeToRisk; other candidates are not capped
        fee_to_risk = cand.get("feeToRisk")
        if max_fee_to_risk is not None and fee_to_risk is not None and float(fee_to_risk) > max_fee_to_risk:
            rejects.append(f"fees {float(fee_to_risk):.1%} of risk > {max_fee_to_risk:.1%}")

        meta_rows.append(
            {
                "idx": idx,
                "slot": slot_key,
                "timeframe": tf,
                "strategy": strat,
                "side": side,
                "barTime": str(cand.get("barTime", "")),
                "confidence": conf,
                "tfWeight": tf_w,
                "engineWeight": eng_w,
                "score": score,
                "rsi": cand.get("rsi"),
                "atr": round(float(cand["atr"]), 2) if cand.get("atr") is not None else None,
            }
        )
        if rejects:
            reject_map[idx] = rejects
        else:
            eligible.append((score, tf_w, eng_w, conf, idx, cand))

    eligible.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
    winner_tuple = eligible[0] if eligible else None
    winner_idx = winner_tuple[4] if winner_tuple is not None else -1
    winner_score = winner_tuple[0] if winner_tuple is not None else 0
    winner_cand = winner_tuple[5] if winner_tuple is not None else None
    winner_slot = (
        str(winner_cand.get("slot") or f"{winner_cand.get('timeframe', '')}:{winner_cand.get('strategy', '')}")
        if winner_cand is not None
        else None
    )

    evaluated: list[dict[str, Any]] = []
    status_order = {"SELECTED": 0, "OUTSCORED": 1, "REJECTED": 2}
    for row in meta_rows:
        idx = int(row["idx"])
        if idx == winner_idx:
            status = "SELECTED"
            reason = f"Selected ({row['confidence']}+{row['tfWeight']}+{row['engineWeight']}={row['score']})"
        elif idx in reject_map:
            status = "REJECTED"
            reason = "; ".join(reject_map[idx])
        else:
            status = "OUTSCORED"
            reason = f"Outscored by {winner_slot} ({winner_score} vs {row['score']})"
        evaluated.append(
            {
                "slot": row["slot"],
                "timeframe": row["timeframe"],
                "strategy": row["strategy"],
                "side": row["side"],
                "barTime": row["barTime"],
                "confidence": row["confidence"],
                "tfWeight": row["tfWeight"],
                "engineWeight": row["engineWeight"],
                "score": row["score"],
                "rsi": row["rsi"],
                "atr": row["atr"],
                "status": status,
                "reason": reason,
            }
        )
    evaluated.sort(key=lambda r: (status_order[r["status"]], -int(r["score"])))

    decision = {
        "event": "SIGNAL_DECISION",
        "m15Consensus": boss_side,
        "htfMacro": macro_side,
        "ltfCooldown": ltf_in_cooldown,
        "candidatesCount": len(candidates),
        "eligibleCount": len(eligible),
        "winner": (
            {
                "slot": winner_slot,
                "timeframe": str(winner_cand.get("timeframe", "")),
                "strategy": str(winner_cand.get("strategy", "")),
                "side": str(winner_cand.get("side", "")),
                "score": winner_score,
                "confidence": int(winner_cand.get("confidence", 0)),
            }
            if winner_cand is not None
            else None
        ),
        "evaluated": evaluated,
    }

    if winner_cand is None:
        return None, decision

    selected = {
        **winner_cand,
        "score": winner_score,
        "candidatesCount": len(candidates),
        "m15Consensus": boss_side,
        "htfMacro": macro_side,
    }
    return selected, decision


def format_decision_log_line(decision: dict[str, Any]) -> str:
    """Format a compact 1-line console summary of how candidate signals were compared."""
    win = decision.get("winner")
    win_str = f"{win['slot']} {win['side']} (score={win['score']})" if isinstance(win, dict) else "NONE"
    parts = [
        f"{r['slot']} {r['side']} {r['confidence']}+{r['tfWeight']}+{r['engineWeight']}={r['score']} [{r['status']}: {r['reason']}]"
        for r in decision.get("evaluated", [])
    ]
    return (
        f"[SIGNAL_DECISION] winner={win_str} | "
        f"H4/H1={decision.get('htfMacro')} M15={decision.get('m15Consensus')} | "
        + " ; ".join(parts)
    )


DEFAULT_BTC_SLOTS: tuple[StrategySlot, ...] = (
    StrategySlot(timeframe="M15", strategy="cci_hook", sl_atr_mult=2.0, tp_atr_mult=4.0),
    StrategySlot(timeframe="M5", strategy="alligator_aroon_adx", sl_atr_mult=2.0, tp_atr_mult=4.0),
    StrategySlot(timeframe="M1", strategy="stoch_pullback", sl_atr_mult=2.0, tp_atr_mult=4.0),
)

DEFAULT_GOLD_DAYTRADE_SLOTS: tuple[StrategySlot, ...] = (
    StrategySlot(timeframe="M15", strategy="donchian_vhf", sl_atr_mult=2.0, tp_atr_mult=4.0, bars=300),
    StrategySlot(timeframe="M15", strategy="vidya_macd", sl_atr_mult=2.0, tp_atr_mult=4.0, bars=300),
)


@dataclass(frozen=True)
class LiveBotConfig:
    """Risk and execution bounds for the live Demo BTC / Gold Day-Trade tester."""

    symbol: str = "BTCUSDm"
    budget_usd: float = 100.0
    max_drawdown_usd: float = 25.0
    lot_size: float = 0.01
    max_open_positions: int = 1
    magic_number: int = BOT_MAGIC_NUMBER
    poll_seconds: float = 5.0
    deviation: int = 50
    day_trade: bool = False
    weekday_only: bool = True
    entry_start_utc: int = 7
    entry_end_utc: int = 16
    flat_hour_utc: int = 20
    flat_minute_utc: int = 30
    min_confidence: int = 70
    m15_boss_adx_min: float = 20.0
    require_m15_consensus_for_ltf: bool = True
    require_htf_macro_gate: bool = True
    ltf_loss_cooldown_minutes: int = 90
    exit_on_m15_ema200_breach: bool = True
    slots: tuple[StrategySlot, ...] = DEFAULT_BTC_SLOTS
    guards: MarketGuardConfig = MarketGuardConfig()


class DemoLiveTrader:
    """Watches closed MT5 candles, executes Demo-only trades, and tracks real MT5 PnL."""

    def __init__(
        self,
        mt5_config: ExnessMT5Config,
        bot_config: LiveBotConfig | None = None,
        mt5_module: Any | None = None,
        state_path: Path | None = None,
        events_path: Path | None = None,
        market_guards: MarketGuards | None = None,
    ) -> None:
        self.mt5_config = mt5_config
        self.bot_config = bot_config if bot_config is not None else LiveBotConfig()
        self._mt5 = mt5_module
        self.state_path = state_path if state_path is not None else STATE_FILE
        self.events_path = events_path if events_path is not None else EVENTS_FILE
        self.market_guards = (
            market_guards
            if market_guards is not None
            else MarketGuards(self.bot_config.symbol, self.bot_config.guards)
        )
        self._last_guard_reason: str | None = None
        self.started_at_ts = int(time.time())
        self.started_at_iso = datetime.now(tz=timezone.utc).isoformat()
        self.recent_events: list[dict[str, Any]] = []
        self.recent_decisions: list[dict[str, Any]] = []
        self.slot_snapshots: dict[str, dict[str, Any]] = {}
        # Resume previous session start time & recent events if state file exists
        if self.state_path.is_file():
            try:
                prev = json.loads(self.state_path.read_text(encoding="utf-8"))
                prev_iso = prev.get("startedAt")
                if isinstance(prev_iso, str) and prev_iso:
                    self.started_at_iso = prev_iso
                    self.started_at_ts = int(datetime.fromisoformat(prev_iso).timestamp())
                prev_events = prev.get("recentEvents")
                if isinstance(prev_events, list):
                    self.recent_events = prev_events[-20:]
                prev_decisions = prev.get("recentDecisions")
                if isinstance(prev_decisions, list):
                    self.recent_decisions = list(reversed(prev_decisions))[-30:]
            except Exception:
                pass
        self.last_bar_time: dict[str, int] = {}
        self.halted_reason: str | None = None
        self._connected = False
        self._m15_cache_bar_ts: int | None = None
        self._m15_cache_consensus: dict[str, Any] = {
            "side": "NEUTRAL",
            "adx": None,
            "emaBias": "NEUTRAL",
            "stTrend": "NEUTRAL",
            "close": None,
            "ema200": None,
            "barCloseTs": 0,
        }
        self._htf_cache_bar_ts: int | None = None
        self._htf_cache_macro: dict[str, Any] = {
            "side": "ANY",
            "h1Bias": "NEUTRAL",
            "h4Bias": "NEUTRAL",
        }

    @property
    def mt5(self) -> Any:
        if self._mt5 is None:
            import MetaTrader5 as mt5  # type: ignore[import-not-found]

            self._mt5 = mt5
        return self._mt5

    def connect(self) -> None:
        kwargs: dict[str, Any] = {}
        if self.mt5_config.mt5_path:
            kwargs["path"] = self.mt5_config.mt5_path
        if (
            self.mt5_config.login is not None
            and self.mt5_config.password is not None
            and self.mt5_config.server is not None
        ):
            kwargs["login"] = self.mt5_config.login
            kwargs["password"] = self.mt5_config.password
            kwargs["server"] = self.mt5_config.server

        if not self.mt5.initialize(**kwargs):
            raise RuntimeError(f"MT5 initialize failed: {self.mt5.last_error()}")

        acct = self.mt5.account_info()
        if acct is None:
            raise RuntimeError(f"MT5 account_info failed: {self.mt5.last_error()}")
        if int(getattr(acct, "trade_mode", -1)) != 0:
            self.mt5.shutdown()
            raise RuntimeError("SAFETY BLOCK: DemoLiveTrader only allows DEMO accounts (trade_mode=0).")

        self.mt5.symbol_select(self.bot_config.symbol, True)
        self._connected = True

    def disconnect(self) -> None:
        if self._connected:
            self.mt5.shutdown()
            self._connected = False

    def _log_event(self, event: dict[str, Any]) -> None:
        record = {"ts": datetime.now(tz=timezone.utc).isoformat(), **event}
        self.recent_events.append(record)
        self.recent_events = self.recent_events[-30:]
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def _get_bot_positions(self) -> list[Any]:
        raw = self.mt5.positions_get(symbol=self.bot_config.symbol) or ()
        return [p for p in raw if int(getattr(p, "magic", 0)) == self.bot_config.magic_number]

    def _get_closed_deals(self) -> list[dict[str, Any]]:
        deals = self.mt5.history_deals_get(self.started_at_ts - 60, int(time.time()) + 3600) or ()
        deal_entry_in = getattr(self.mt5, "DEAL_ENTRY_IN", 0)
        deal_entry_out = getattr(self.mt5, "DEAL_ENTRY_OUT", 1)

        # Pair open + close deals by position_id so opening commission/fee & entry comment are preserved
        in_fees_by_pos: dict[int, float] = {}
        in_comment_by_pos: dict[int, str] = {}
        for d in deals:
            if int(getattr(d, "magic", 0)) != self.bot_config.magic_number:
                continue
            if int(getattr(d, "entry", -1)) == deal_entry_in:
                pos_id = int(getattr(d, "position_id", 0) or 0)
                if pos_id > 0:
                    in_fees_by_pos[pos_id] = in_fees_by_pos.get(pos_id, 0.0) + (
                        float(getattr(d, "commission", 0.0))
                        + float(getattr(d, "fee", 0.0))
                        + float(getattr(d, "swap", 0.0))
                    )
                    c_in = str(getattr(d, "comment", "") or "")
                    if c_in:
                        in_comment_by_pos[pos_id] = c_in

        closed: list[dict[str, Any]] = []
        for d in deals:
            if int(getattr(d, "magic", 0)) != self.bot_config.magic_number:
                continue
            if int(getattr(d, "entry", -1)) != deal_entry_out:
                continue
            pos_id = int(getattr(d, "position_id", 0) or 0)
            out_fees = (
                float(getattr(d, "commission", 0.0))
                + float(getattr(d, "fee", 0.0))
                + float(getattr(d, "swap", 0.0))
            )
            open_fees = in_fees_by_pos.pop(pos_id, 0.0)
            entry_comment = in_comment_by_pos.get(pos_id, "") or str(getattr(d, "comment", "") or "")
            total_fees = open_fees + out_fees
            gross_profit = float(getattr(d, "profit", 0.0))
            net_profit = gross_profit + total_fees
            close_ts = int(d.time)
            closed.append(
                {
                    "deal": int(d.ticket),
                    "order": int(d.order),
                    "symbol": str(d.symbol),
                    "price": float(d.price),
                    "volume": float(d.volume),
                    "grossProfitUsd": round(gross_profit, 4),
                    "feesUsd": round(total_fees, 4),
                    "profitUsd": round(net_profit, 4),
                    "comment": str(getattr(d, "comment", "")),
                    "entryComment": entry_comment,
                    "closeTs": close_ts,
                    "time": datetime.fromtimestamp(close_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
        return closed

    def _evaluate_slot(self, slot: StrategySlot) -> dict[str, Any] | None:
        mt5_tf = getattr(self.mt5, MT5_TIMEFRAMES[slot.timeframe])
        rates = self.mt5.copy_rates_from_pos(self.bot_config.symbol, mt5_tf, 1, slot.bars)
        if rates is None or len(rates) < 85:
            return None

        latest_bar_ts = int(rates[-1]["time"])
        slot_key = f"{slot.timeframe}:{slot.strategy}"
        if self.last_bar_time.get(slot_key) == latest_bar_ts:
            return None

        self.last_bar_time[slot_key] = latest_bar_ts

        df = pd.DataFrame(rates)
        df["time_str"] = [
            datetime.fromtimestamp(int(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
            for t in df["time"]
        ]
        params = SignalParams(
            strategy=slot.strategy,
            sl_atr_mult=slot.sl_atr_mult,
            tp1_atr_mult=slot.tp_atr_mult,
        )
        enr = compute_indicators(df, params)
        last = enr.iloc[-1]
        sig = str(last["signal"])
        atr = float(last["atr"])
        self.slot_snapshots[slot_key] = {
            "slot": slot_key,
            "timeframe": slot.timeframe,
            "strategy": slot.strategy,
            "barTime": str(last["time_str"]),
            "signal": sig,
            "confidence": int(last["confidence"]),
            "rsi": round(float(last["rsi"]), 1),
            "atr": round(atr, 2),
            "close": round(float(last["close"]), 2),
            "status": "HOLD" if sig not in ("BUY", "SELL") else "PENDING",
            "score": None,
            "reason": "No trigger on closed bar" if sig not in ("BUY", "SELL") else "Candidate signal",
            "evaluatedAt": datetime.now(tz=timezone.utc).isoformat(),
        }
        if sig not in ("BUY", "SELL"):
            return None

        if atr <= 0:
            return None

        return {
            "slot": slot_key,
            "timeframe": slot.timeframe,
            "strategy": slot.strategy,
            "side": sig,
            "barTime": str(last["time_str"]),
            "atr": atr,
            "slMult": slot.sl_atr_mult,
            "tpMult": slot.tp_atr_mult,
            "rsi": round(float(last["rsi"]), 1),
            "confidence": int(last["confidence"]),
        }

    def _place_demo_order(self, signal_info: dict[str, Any]) -> dict[str, Any]:
        sym = self.bot_config.symbol
        info = self.mt5.symbol_info(sym)
        tick = self.mt5.symbol_info_tick(sym)
        if info is None or tick is None:
            raise RuntimeError(f"Missing symbol info/tick for {sym}")

        digits = int(getattr(info, "digits", 2))
        side = signal_info["side"]
        atr = float(signal_info["atr"])
        if side == "BUY":
            order_type = self.mt5.ORDER_TYPE_BUY
            entry = float(tick.ask)
            sl = round(entry - float(signal_info["slMult"]) * atr, digits)
            tp = round(entry + float(signal_info["tpMult"]) * atr, digits)
        else:
            order_type = self.mt5.ORDER_TYPE_SELL
            entry = float(tick.bid)
            sl = round(entry + float(signal_info["slMult"]) * atr, digits)
            tp = round(entry - float(signal_info["tpMult"]) * atr, digits)

        comment = f"nt-{signal_info['timeframe']}-{signal_info['strategy'][:8]}"
        req = {
            "action": self.mt5.TRADE_ACTION_DEAL,
            "symbol": sym,
            "volume": float(self.bot_config.lot_size),
            "type": order_type,
            "price": entry,
            "sl": sl,
            "tp": tp,
            "deviation": self.bot_config.deviation,
            "magic": self.bot_config.magic_number,
            "comment": comment,
            "type_time": self.mt5.ORDER_TIME_GTC,
            "type_filling": self.mt5.ORDER_FILLING_IOC,
        }
        res = self.mt5.order_send(req)
        if res is None:
            raise RuntimeError(f"order_send returned None: {self.mt5.last_error()}")

        payload = {
            "event": "ORDER_FILLED" if res.retcode == self.mt5.TRADE_RETCODE_DONE else "ORDER_REJECTED",
            "retcode": int(res.retcode),
            "comment": str(getattr(res, "comment", "")),
            "order": int(getattr(res, "order", 0)),
            "deal": int(getattr(res, "deal", 0)),
            "price": float(getattr(res, "price", entry)),
            "sl": sl,
            "tp": tp,
            "volume": float(self.bot_config.lot_size),
            **signal_info,
        }
        self._log_event(payload)
        return payload

    def _is_entry_window_open(self, now_utc: datetime) -> bool:
        if (self.bot_config.weekday_only or self.bot_config.day_trade) and now_utc.weekday() >= 5:
            return False
        if not self.bot_config.day_trade:
            return True
        return self.bot_config.entry_start_utc <= now_utc.hour <= self.bot_config.entry_end_utc

    def _is_eod_flatten_time(self, now_utc: datetime) -> bool:
        if not self.bot_config.day_trade:
            return False
        return (now_utc.hour, now_utc.minute) >= (
            self.bot_config.flat_hour_utc,
            self.bot_config.flat_minute_utc,
        )

    def _close_position(
        self,
        pos: Any,
        reason: str,
        event_name: str = "EOD_FLATTENED",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        sym = str(pos.symbol)
        tick = self.mt5.symbol_info_tick(sym)
        if tick is None:
            return None
        is_buy = int(pos.type) == getattr(self.mt5, "POSITION_TYPE_BUY", 0)
        close_type = self.mt5.ORDER_TYPE_SELL if is_buy else self.mt5.ORDER_TYPE_BUY
        price = float(tick.bid) if is_buy else float(tick.ask)
        req = {
            "action": self.mt5.TRADE_ACTION_DEAL,
            "symbol": sym,
            "position": int(pos.ticket),
            "volume": float(pos.volume),
            "type": close_type,
            "price": price,
            "deviation": self.bot_config.deviation,
            "magic": self.bot_config.magic_number,
            "comment": reason[:30],
            "type_time": self.mt5.ORDER_TIME_GTC,
            "type_filling": self.mt5.ORDER_FILLING_IOC,
        }
        res = self.mt5.order_send(req)
        payload: dict[str, Any] = {
            "event": event_name,
            "reason": reason,
            "ticket": int(pos.ticket),
            "retcode": int(getattr(res, "retcode", -1)) if res is not None else -1,
            "price": float(getattr(res, "price", price)) if res is not None else price,
        }
        if extra:
            payload.update(extra)
        self._log_event(payload)
        return payload

    def _latest_bar_atr_ratio(self) -> float | None:
        """Compute latest closed M5 candle range / ATR(14) to detect unscheduled shock bars."""
        mt5_tf = getattr(self.mt5, MT5_TIMEFRAMES["M5"], None)
        if mt5_tf is None:
            return None
        rates = self.mt5.copy_rates_from_pos(self.bot_config.symbol, mt5_tf, 1, 25)
        if rates is None or len(rates) < 16:
            return None
        df = pd.DataFrame(rates)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)
        prev_close = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        # Compare latest closed bar against prior 14-bar ATR so the shock bar itself doesn't dilute ATR
        prior_atr = float(tr.iloc[:-1].ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])
        if prior_atr <= 0:
            return None
        latest_range = float(high.iloc[-1] - low.iloc[-1])
        return latest_range / prior_atr

    def _get_m15_consensus(self) -> dict[str, Any]:
        """Compute Policy D M15 Trend Boss consensus (cached per closed M15 candle)."""
        mt5_tf = getattr(self.mt5, MT5_TIMEFRAMES["M15"], None)
        if mt5_tf is None:
            return self._m15_cache_consensus
        rates = self.mt5.copy_rates_from_pos(self.bot_config.symbol, mt5_tf, 1, 260)
        if rates is None or len(rates) < 85:
            return self._m15_cache_consensus
        latest_ts = int(rates[-1]["time"])
        if self._m15_cache_bar_ts == latest_ts:
            return self._m15_cache_consensus

        df = pd.DataFrame(rates)
        df["time_str"] = [
            datetime.fromtimestamp(int(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
            for t in df["time"]
        ]
        enr = compute_indicators(df, SignalParams(strategy="cci_hook"))
        last = enr.iloc[-1]
        close = float(last["close"])
        ema50 = float(last["ema_50"])
        ema200 = float(last["ema_200"])
        st = int(last["st_trend"])
        adx = round(float(last["adx"]), 1)

        ema_bias = "BUY" if (ema50 > ema200 and close > ema200) else ("SELL" if (ema50 < ema200 and close < ema200) else "NEUTRAL")
        st_bias = "BUY" if st == 1 else ("SELL" if st == -1 else "NEUTRAL")
        if ema_bias in ("BUY", "SELL") and ema_bias == st_bias and adx >= self.bot_config.m15_boss_adx_min:
            side = ema_bias
        else:
            side = "NEUTRAL"

        self._m15_cache_bar_ts = latest_ts
        self._m15_cache_consensus = {
            "side": side,
            "adx": adx,
            "emaBias": ema_bias,
            "stTrend": st_bias,
            "close": round(close, 4),
            "ema200": round(ema200, 4),
            "barCloseTs": latest_ts + 900,
        }
        return self._m15_cache_consensus

    def _check_m15_ema200_invalidation(
        self,
        positions: list[Any],
        m15_consensus: dict[str, Any],
    ) -> bool:
        """Rule 4c: close open trade if a fresh closed M15 candle breaks M15 EMA200 against it."""
        if not self.bot_config.exit_on_m15_ema200_breach or not positions:
            return False
        m15_close = m15_consensus.get("close")
        m15_ema200 = m15_consensus.get("ema200")
        bar_close_ts = int(m15_consensus.get("barCloseTs") or 0)
        if m15_close is None or m15_ema200 is None or bar_close_ts <= 0:
            return False

        closed_any = False
        buy_type = getattr(self.mt5, "POSITION_TYPE_BUY", 0)
        for pos in positions:
            pos_open_ts = int(getattr(pos, "time", 0) or 0)
            # Only act on an M15 bar that closed strictly AFTER the position was opened
            if pos_open_ts > 0 and bar_close_ts <= pos_open_ts:
                continue
            is_buy = int(pos.type) == buy_type
            invalidated = (is_buy and float(m15_close) < float(m15_ema200)) or (
                (not is_buy) and float(m15_close) > float(m15_ema200)
            )
            if invalidated:
                self._close_position(
                    pos,
                    reason="nt-m15-e200-exit",
                    event_name="TREND_SHIFT_EXIT",
                    extra={
                        "side": "BUY" if is_buy else "SELL",
                        "m15Close": float(m15_close),
                        "m15Ema200": float(m15_ema200),
                    },
                )
                closed_any = True
        return closed_any

    def _compute_ltf_cooldown_until(
        self,
        closed_deals: list[dict[str, Any]],
        now_utc: datetime,
    ) -> datetime | None:
        """Policy D: pause M1/M5 for N minutes after an M1/M5 stop-out (M15 stays live)."""
        cooldown_min = self.bot_config.ltf_loss_cooldown_minutes
        if cooldown_min <= 0 or not closed_deals:
            return None

        ltf_deals: list[dict[str, Any]] = []
        for d in closed_deals:
            comment = str(d.get("entryComment") or d.get("comment") or "")
            parts = comment.split("-")
            tf = parts[1].upper() if len(parts) >= 3 and parts[0] == "nt" else ""
            if tf in ("M1", "M5"):
                ltf_deals.append(d)
        if not ltf_deals:
            return None

        latest = max(ltf_deals, key=lambda d: int(d.get("closeTs", 0)))
        if float(latest.get("profitUsd", 0.0)) >= 0.0:
            return None
        close_ts = int(latest.get("closeTs", 0))
        if close_ts <= 0:
            return None
        until_dt = datetime.fromtimestamp(close_ts, tz=timezone.utc) + timedelta(minutes=cooldown_min)
        return until_dt if now_utc < until_dt else None

    def _get_htf_macro_bias(self) -> dict[str, Any]:
        """Compute Row 7 macro gate: H4 close vs EMA200 + H1 EMA50/200 alignment (cached per H1 bar)."""
        h1_tf = getattr(self.mt5, MT5_TIMEFRAMES["H1"], None)
        h4_tf = getattr(self.mt5, MT5_TIMEFRAMES["H4"], None)
        if h1_tf is None or h4_tf is None:
            return self._htf_cache_macro
        h1_rates = self.mt5.copy_rates_from_pos(self.bot_config.symbol, h1_tf, 1, 260)
        if h1_rates is None or len(h1_rates) < 85:
            return self._htf_cache_macro
        latest_h1_ts = int(h1_rates[-1]["time"])
        if self._htf_cache_bar_ts == latest_h1_ts:
            return self._htf_cache_macro

        h4_rates = self.mt5.copy_rates_from_pos(self.bot_config.symbol, h4_tf, 1, 260)
        if h4_rates is None or len(h4_rates) < 85:
            return self._htf_cache_macro

        def _ema_close(rates_arr: Any) -> tuple[float, float, float]:
            c = pd.Series(pd.DataFrame(rates_arr)["close"].astype(float))
            e50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
            e200 = float(c.ewm(span=200, adjust=False).mean().iloc[-1])
            return float(c.iloc[-1]), e50, e200

        h1_c, h1_e50, h1_e200 = _ema_close(h1_rates)
        h4_c, _h4_e50, h4_e200 = _ema_close(h4_rates)

        h1_bias = (
            "BUY"
            if (h1_e50 > h1_e200 and h1_c > h1_e200)
            else ("SELL" if (h1_e50 < h1_e200 and h1_c < h1_e200) else "NEUTRAL")
        )
        h4_bias = "BUY" if h4_c > h4_e200 else ("SELL" if h4_c < h4_e200 else "NEUTRAL")
        side = h1_bias if (h1_bias in ("BUY", "SELL") and h1_bias == h4_bias) else "NEUTRAL"

        self._htf_cache_bar_ts = latest_h1_ts
        self._htf_cache_macro = {
            "side": side,
            "h1Bias": h1_bias,
            "h4Bias": h4_bias,
        }
        return self._htf_cache_macro

    def _select_best_signal(
        self,
        candidates: list[dict[str, Any]],
        m15_consensus: dict[str, Any],
        ltf_in_cooldown: bool,
        htf_macro: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Policy D + Row 7 selector: HTF macro gate, conf>=70, M15 consensus + cooldown on M1/M5, rank by score."""
        best, _ = evaluate_signal_candidates(
            candidates,
            min_confidence=self.bot_config.min_confidence,
            m15_consensus=m15_consensus,
            ltf_in_cooldown=ltf_in_cooldown,
            htf_macro=htf_macro,
            require_htf_macro_gate=self.bot_config.require_htf_macro_gate,
            require_m15_consensus_for_ltf=self.bot_config.require_m15_consensus_for_ltf,
        )
        return best

    def step(self, now_utc: datetime | None = None) -> dict[str, Any]:
        """Run one poll cycle: sync MT5 state, enforce $100 drawdown, day-trade & macro/shock guards."""
        now = now_utc if now_utc is not None else datetime.now(tz=timezone.utc)
        positions = self._get_bot_positions()
        m15_consensus = self._get_m15_consensus()

        # Rule 4c: structural M15 EMA200 trend-shift invalidation exit
        if positions and self._check_m15_ema200_invalidation(positions, m15_consensus):
            positions = self._get_bot_positions()

        # Day-trade EOD flatten before rollover (default 20:30 UTC)
        if positions and self._is_eod_flatten_time(now):
            for pos in positions:
                self._close_position(pos, "nt-eod-flat")
            positions = self._get_bot_positions()

        closed_deals = self._get_closed_deals()

        realized_usd = sum(d["profitUsd"] for d in closed_deals)
        total_fees_usd = sum(float(d.get("feesUsd", 0.0)) for d in closed_deals)
        floating_usd = sum(
            float(getattr(p, "profit", 0.0)) + float(getattr(p, "swap", 0.0)) for p in positions
        )
        total_pnl_usd = realized_usd + floating_usd
        budget = self.bot_config.budget_usd
        allocated_equity = budget + total_pnl_usd
        total_pnl_pct = (total_pnl_usd / budget * 100.0) if budget > 0 else 0.0
        realized_pnl_pct = (realized_usd / budget * 100.0) if budget > 0 else 0.0
        floating_pnl_pct = (floating_usd / budget * 100.0) if budget > 0 else 0.0

        wins = sum(1 for d in closed_deals if d["profitUsd"] > 0)
        losses = sum(1 for d in closed_deals if d["profitUsd"] <= 0)
        win_rate_pct = (wins / len(closed_deals) * 100.0) if closed_deals else 0.0

        # Hard risk kill-switch on allocated $100 budget
        if self.halted_reason is None and total_pnl_usd <= -self.bot_config.max_drawdown_usd:
            self.halted_reason = (
                f"Max drawdown reached (${total_pnl_usd:.2f} <= -${self.bot_config.max_drawdown_usd:.2f})"
            )
            self._log_event({"event": "HALTED", "reason": self.halted_reason})

        tick = self.mt5.symbol_info_tick(self.bot_config.symbol)
        spread_price = (
            max(0.0, float(tick.ask) - float(tick.bid))
            if tick is not None and hasattr(tick, "ask") and hasattr(tick, "bid")
            else None
        )
        bar_atr_ratio = self._latest_bar_atr_ratio()
        guard_status = self.market_guards.evaluate(
            now,
            spread_price=spread_price,
            bar_range_atr_ratio=bar_atr_ratio,
        )
        if guard_status["blocked"] and guard_status["reason"] != self._last_guard_reason:
            self._last_guard_reason = guard_status["reason"]
            self._log_event(
                {
                    "event": "GUARD_BLOCKED",
                    "reason": guard_status["reason"],
                    "blockedUntilUtc": guard_status["blockedUntilUtc"],
                }
            )
        elif not guard_status["blocked"]:
            self._last_guard_reason = None

        ltf_cooldown_until = self._compute_ltf_cooldown_until(closed_deals, now)
        ltf_in_cooldown = ltf_cooldown_until is not None
        htf_macro = self._get_htf_macro_bias()
        weekend_paused = bool((self.bot_config.weekday_only or self.bot_config.day_trade) and now.weekday() >= 5)

        # Policy D + Row 7: evaluate ALL slots whose candle closed and pick the single highest-scoring trade
        entry_allowed = self._is_entry_window_open(now) and not bool(guard_status["blocked"])
        if self.halted_reason is None and entry_allowed and len(positions) < self.bot_config.max_open_positions:
            candidates: list[dict[str, Any]] = []
            for slot in self.bot_config.slots:
                sig = self._evaluate_slot(slot)
                if sig is not None:
                    candidates.append(sig)
            best_sig, decision = evaluate_signal_candidates(
                candidates,
                min_confidence=self.bot_config.min_confidence,
                m15_consensus=m15_consensus,
                ltf_in_cooldown=ltf_in_cooldown,
                htf_macro=htf_macro,
                require_htf_macro_gate=self.bot_config.require_htf_macro_gate,
                require_m15_consensus_for_ltf=self.bot_config.require_m15_consensus_for_ltf,
            )
            if decision is not None:
                rec = {"ts": datetime.now(tz=timezone.utc).isoformat(), **decision}
                self.recent_decisions.append(rec)
                self.recent_decisions = self.recent_decisions[-30:]
                self._log_event(decision)
                for row in decision["evaluated"]:
                    snap = self.slot_snapshots.get(row["slot"])
                    if snap is not None:
                        snap["status"] = row["status"]
                        snap["score"] = row["score"]
                        snap["reason"] = row["reason"]
                print(format_decision_log_line(decision), flush=True)
            if best_sig is not None:
                self._place_demo_order(best_sig)
                positions = self._get_bot_positions()
        else:
            # Advance bar trackers without trading while in a position, outside session, or guard-paused
            for slot in self.bot_config.slots:
                mt5_tf = getattr(self.mt5, MT5_TIMEFRAMES[slot.timeframe])
                rates = self.mt5.copy_rates_from_pos(self.bot_config.symbol, mt5_tf, 1, 2)
                if rates is not None and len(rates) > 0:
                    self.last_bar_time[f"{slot.timeframe}:{slot.strategy}"] = int(rates[-1]["time"])

        acct = self.mt5.account_info()
        open_pos_list = [
            {
                "ticket": int(p.ticket),
                "symbol": str(p.symbol),
                "side": "BUY" if int(p.type) == getattr(self.mt5, "POSITION_TYPE_BUY", 0) else "SELL",
                "volume": float(p.volume),
                "priceOpen": float(p.price_open),
                "sl": float(getattr(p, "sl", 0.0)),
                "tp": float(getattr(p, "tp", 0.0)),
                "profitUsd": round(float(getattr(p, "profit", 0.0)), 4),
                "comment": str(getattr(p, "comment", "")),
            }
            for p in positions
        ]

        state = {
            "status": "HALTED" if self.halted_reason else "RUNNING",
            "haltedReason": self.halted_reason,
            "symbol": self.bot_config.symbol,
            "demoOnly": True,
            "magicNumber": self.bot_config.magic_number,
            "startedAt": self.started_at_iso,
            "updatedAt": datetime.now(tz=timezone.utc).isoformat(),
            "budgetUsd": self.bot_config.budget_usd,
            "maxDrawdownUsd": self.bot_config.max_drawdown_usd,
            "lotSize": self.bot_config.lot_size,
            "leverage": int(getattr(acct, "leverage", 0)) if acct is not None else None,
            "riskReward": "1:2",
            "dayTrade": self.bot_config.day_trade,
            "entryWindowUtc": (
                f"{self.bot_config.entry_start_utc:02d}:00-{self.bot_config.entry_end_utc:02d}:59 UTC"
                if self.bot_config.day_trade
                else ("Mon-Fri UTC" if self.bot_config.weekday_only else "24/7")
            ),
            "flatAtUtc": (
                f"{self.bot_config.flat_hour_utc:02d}:{self.bot_config.flat_minute_utc:02d} UTC"
                if self.bot_config.day_trade
                else None
            ),
            "allocatedEquityUsd": round(allocated_equity, 2),
            "realizedPnlUsd": round(realized_usd, 4),
            "realizedPnlPct": round(realized_pnl_pct, 2),
            "floatingPnlUsd": round(floating_usd, 4),
            "floatingPnlPct": round(floating_pnl_pct, 2),
            "totalPnlUsd": round(total_pnl_usd, 4),
            "totalPnlPct": round(total_pnl_pct, 2),
            "totalFeesUsd": round(total_fees_usd, 4),
            "closedTrades": len(closed_deals),
            "wins": wins,
            "losses": losses,
            "winRatePct": round(win_rate_pct, 1),
            "bid": float(tick.bid) if tick is not None else None,
            "ask": float(tick.ask) if tick is not None else None,
            "guardStatus": guard_status,
            "selectorStatus": {
                "policy": "POLICY_D_MACRO",
                "minConfidence": self.bot_config.min_confidence,
                "m15Consensus": m15_consensus["side"],
                "m15Adx": m15_consensus["adx"],
                "m15EmaBias": m15_consensus["emaBias"],
                "m15StTrend": m15_consensus["stTrend"],
                "m15Close": m15_consensus["close"],
                "m15Ema200": m15_consensus["ema200"],
                "htfMacro": htf_macro["side"],
                "h1Bias": htf_macro["h1Bias"],
                "h4Bias": htf_macro["h4Bias"],
                "weekendPaused": weekend_paused,
                "trendShiftExit": "M15_EMA200_BREACH" if self.bot_config.exit_on_m15_ema200_breach else "OFF",
                "ltfPaused": ltf_in_cooldown,
                "ltfCooldownUntilUtc": ltf_cooldown_until.isoformat() if ltf_cooldown_until is not None else None,
            },
            "slots": [asdict(s) for s in self.bot_config.slots],
            "slotSnapshots": [
                self.slot_snapshots[f"{s.timeframe}:{s.strategy}"]
                for s in self.bot_config.slots
                if f"{s.timeframe}:{s.strategy}" in self.slot_snapshots
            ],
            "recentDecisions": list(reversed(self.recent_decisions[-20:])),
            "openPositions": open_pos_list,
            "closedDeals": closed_deals[-20:],
            "recentEvents": self.recent_events[-15:],
        }

        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return state

    def run_forever(self) -> None:
        self.connect()
        self._log_event(
            {
                "event": "BOT_STARTED",
                "symbol": self.bot_config.symbol,
                "budgetUsd": self.bot_config.budget_usd,
                "lotSize": self.bot_config.lot_size,
                "slots": [f"{s.timeframe}:{s.strategy}" for s in self.bot_config.slots],
            }
        )
        print(
            f"[DemoLiveTrader] Started on {self.bot_config.symbol} | "
            f"Budget=${self.bot_config.budget_usd:.2f} | MaxDD=${self.bot_config.max_drawdown_usd:.2f} | "
            f"Lot={self.bot_config.lot_size}",
            flush=True,
        )
        try:
            while True:
                try:
                    state = self.step()
                    print(
                        f"[{state['updatedAt']}] {state['symbol']} bid={state['bid']} | "
                        f"Eq=${state['allocatedEquityUsd']:.2f} (PnL={state['totalPnlUsd']:+.2f}) | "
                        f"Open={len(state['openPositions'])} Closed={state['closedTrades']} "
                        f"WR={state['winRatePct']:.1f}%",
                        flush=True,
                    )
                except Exception as exc:
                    self._log_event({"event": "STEP_ERROR", "error": str(exc)})
                    print(f"[DemoLiveTrader] Transient error: {exc} — reconnecting in 5s", flush=True)
                    time.sleep(5.0)
                    try:
                        self.disconnect()
                        self.connect()
                    except Exception as reconn_exc:
                        print(f"[DemoLiveTrader] Reconnect retry failed: {reconn_exc}", flush=True)
                    continue
                time.sleep(self.bot_config.poll_seconds)
        except KeyboardInterrupt:
            pass
        finally:
            self.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Demo BTC / Gold Day-Trade trader")
    parser.add_argument(
        "--gold-daytrade",
        action="store_true",
        help="Use Gold (XAUUSDm) day-trade preset (M15 Donchian+VHF, M15 VIDYA+MACD, 07-16 UTC entries, 20:30 UTC EOD flat)",
    )
    parser.add_argument("--symbol", default="BTCUSDm")
    parser.add_argument("--budget", type=float, default=100.0)
    parser.add_argument("--max-dd", type=float, default=25.0)
    parser.add_argument("--lot", type=float, default=0.01)
    parser.add_argument("--poll", type=float, default=5.0)
    parser.add_argument("--no-guards", action="store_true", help="Disable macro news blackout and spread/ATR circuit breaker")
    parser.add_argument("--once", action="store_true", help="Run a single poll cycle and exit")
    args = parser.parse_args()

    if args.no_guards:
        write_guards_enabled(False, BOT_CONTROLS_FILE)
    guard_cfg = MarketGuardConfig(enabled=not args.no_guards, controls_path=BOT_CONTROLS_FILE)

    mt5_cfg = ExnessMT5Config.from_env()
    if args.gold_daytrade:
        bot_cfg = LiveBotConfig(
            symbol="XAUUSDm",
            budget_usd=args.budget,
            max_drawdown_usd=args.max_dd,
            lot_size=args.lot,
            magic_number=GOLD_BOT_MAGIC_NUMBER,
            poll_seconds=args.poll,
            day_trade=True,
            slots=DEFAULT_GOLD_DAYTRADE_SLOTS,
            guards=guard_cfg,
        )
        trader = DemoLiveTrader(
            mt5_cfg,
            bot_cfg,
            state_path=GOLD_STATE_FILE,
            events_path=GOLD_EVENTS_FILE,
        )
    else:
        bot_cfg = LiveBotConfig(
            symbol=args.symbol,
            budget_usd=args.budget,
            max_drawdown_usd=args.max_dd,
            lot_size=args.lot,
            poll_seconds=args.poll,
            guards=guard_cfg,
        )
        trader = DemoLiveTrader(mt5_cfg, bot_cfg)
    if args.once:
        trader.connect()
        try:
            state = trader.step()
            print(json.dumps(state, indent=2))
        finally:
            trader.disconnect()
    else:
        trader.run_forever()


if __name__ == "__main__":
    main()

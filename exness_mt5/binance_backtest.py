"""Replay the Binance demo bot's rules on mainnet BTCUSDT perpetual candles.

Research tool. It downloads public candles (no API key, no orders) and reports what the bot's
entry and exit rules would have earned on them, so a setting can be judged on far more history
than the demo account has traded.

Modelled as the bot applies it: the slots, confidence gate, H4/H1 macro gate, M15 boss, M1/M5
loss cooldown, weekday rule, fee cap, one position at a time, the quantity each timeframe trades,
the ATR stop and target, and the trend-shift exit (M15 close through EMA200) on the trades it
manages. The M15 and H1/H4 EMAs are computed over 260 bars, as the bot sees them.

Assumed: entry at the signal bar's close; exits resolved on the `--exit-tf` bars, stop first when
stop and target fall inside the same bar, a stop that price gaps through filled at that bar's open,
a target filled at its own price; taker fee on entries, stops and trend-shift exits, maker fee on
targets; gates read from the latest bar closed at the signal time; no slippage, no funding, market
guards off. Real trading would do somewhat worse than these numbers. Funding weighs most on the
H4 slot, whose trades stay open for days: over 2020-2026 it took about 6% of that slot's profit.

Slot signals come from indicators over the whole series rather than the bot's 260 bars. Checked
against the bot's own windows on every M15 bar of 12 months: all 93 whole-series signals that
pass the confidence gate fired in the windows too, which had one more, and the replay came out
the same. About 5% of the weaker signals differ, so runs without the confidence gate are approximate.
The M5 engine was compared on a sample of 400 signal bars and showed no difference. The H4 engine
was compared on every H4 bar of 2020-2026: all 1353 signals were the same.

Floats throughout: this is a statistical replay, not an account ledger.

Run from the repository root:

    python -m exness_mt5.binance_backtest --days 365
    python -m exness_mt5.binance_backtest --days 2650 --exit-tf M5 --sections base years

Candles are cached under `logs/backtest_klines` and reused on later runs: pass `--refresh` to
download the latest ones.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from exness_mt5.binance_trader import BinanceBotConfig, TF_SECONDS, TF_TO_BINANCE_INTERVAL, fee_to_risk
from exness_mt5.live_trader import DEFAULT_BTC_SLOTS, StrategySlot, evaluate_signal_candidates
from exness_mt5.signal_strategy import SignalParams, compute_indicators


# Public market data endpoint: requests are unsigned and nothing here can place an order
MAINNET_KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"
KLINES_CACHE_DIR = Path("logs") / "backtest_klines"
KLINES_PAGE_LIMIT = 1500
KLINES_FETCH_ATTEMPTS = 4

# Bars loaded ahead of the tested window so that every indicator is warmed up when it starts
WARMUP_BARS: dict[str, int] = {"M1": 600, "M5": 600, "M15": 800, "H1": 800, "H4": 800}
# Bars the bot loads for the M15 consensus and the H1/H4 macro bias
BOT_WINDOW_BARS = 260
MAKER_FEE_RATE = 0.0002

SECTIONS = ("base", "rr", "toggles", "years", "grid")


def slot_key(slot: StrategySlot) -> str:
    return f"{slot.timeframe}:{slot.strategy}"


@dataclass(frozen=True)
class Rules:
    """One rule set to replay. `Rules.of_bot()` mirrors the bot's own configuration."""

    slots: frozenset[str]
    qty: float
    min_confidence: int
    weekday_only: bool
    macro_gate: bool
    boss_gate: bool
    cooldown_minutes: int
    trend_exit: bool
    max_fee_to_risk: float | None
    taker_fee_rate: float
    maker_fee_rate: float = MAKER_FEE_RATE
    # The bot tries a post-only entry first; the replay charges the taker rate unless told otherwise
    maker_entry: bool = False
    # None keeps each slot's own ATR multiplier
    sl_atr_mult: float | None = None
    tp_atr_mult: float | None = None
    # Timeframes whose trades the trend-shift exit leaves to their stop and target
    trend_exit_exempt: frozenset[str] = frozenset()
    # Share of `qty` traded per timeframe as (timeframe, share) pairs, 1.0 when not listed
    qty_scale: tuple[tuple[str, float], ...] = ()

    @classmethod
    def of_bot(cls, cfg: BinanceBotConfig | None = None) -> Rules:
        cfg = cfg if cfg is not None else BinanceBotConfig()
        if cfg.fixed_qty is None:
            raise ValueError("The replay sizes every trade with a fixed quantity: set fixed_qty")
        return cls(
            slots=frozenset(slot_key(s) for s in cfg.slots),
            qty=cfg.fixed_qty,
            min_confidence=cfg.min_confidence,
            weekday_only=cfg.weekday_only,
            macro_gate=cfg.require_htf_macro_gate,
            boss_gate=cfg.require_m15_consensus_for_ltf,
            cooldown_minutes=cfg.ltf_loss_cooldown_minutes,
            trend_exit=cfg.exit_on_m15_ema200_breach,
            max_fee_to_risk=cfg.max_fee_to_risk,
            taker_fee_rate=cfg.taker_fee_rate,
            trend_exit_exempt=frozenset(cfg.trend_exit_exempt_timeframes),
            qty_scale=cfg.qty_scale_by_timeframe,
        )


def _get_klines_page(symbol: str, interval: str, end_ms: int) -> list[list[Any]]:
    query = urlencode({"symbol": symbol, "interval": interval, "limit": KLINES_PAGE_LIMIT, "endTime": end_ms})
    request = Request(f"{MAINNET_KLINES_URL}?{query}", headers={"User-Agent": "binance-backtest/1.0"})
    for attempt in range(KLINES_FETCH_ATTEMPTS):
        try:
            with urlopen(request, timeout=25.0) as resp:
                return list(json.loads(resp.read().decode("utf-8")))
        except OSError:
            if attempt + 1 == KLINES_FETCH_ATTEMPTS:
                raise
            time.sleep(2.0)
    return []


def fetch_klines(symbol: str, tf: str, days: int) -> pd.DataFrame:
    """Download the closed bars of the last `days` days plus the indicator warm-up, oldest first."""
    wanted = days * 86400 // TF_SECONDS[tf] + WARMUP_BARS[tf]
    now_ms = int(time.time() * 1000)
    rows: dict[int, list[Any]] = {}
    end_ms = now_ms
    while len(rows) < wanted:
        page = _get_klines_page(symbol, TF_TO_BINANCE_INTERVAL[tf], end_ms)
        if not page:
            break
        for k in page:
            # A close time in the past marks a finished bar; the forming one is left out
            if int(k[6]) < now_ms:
                rows[int(k[0])] = k
        end_ms = int(page[0][0]) - 1
        if len(page) < KLINES_PAGE_LIMIT:
            break
        time.sleep(0.25)
    ordered = [rows[open_ms] for open_ms in sorted(rows)][-wanted:]
    return pd.DataFrame(
        {
            "time": [int(k[0]) // 1000 for k in ordered],
            "open": [float(k[1]) for k in ordered],
            "high": [float(k[2]) for k in ordered],
            "low": [float(k[3]) for k in ordered],
            "close": [float(k[4]) for k in ordered],
            "tick_volume": [float(k[5]) for k in ordered],
        }
    )


def load_klines(symbol: str, tf: str, days: int, cache_dir: Path = KLINES_CACHE_DIR, refresh: bool = False) -> pd.DataFrame:
    """Return the cached candles of this window, downloading them first when missing or asked to."""
    path = cache_dir / f"{symbol}_{tf}_{days}d.csv"
    if refresh or not path.is_file():
        print(f"downloading {symbol} {tf} ({days} days) ...", flush=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        fetch_klines(symbol, tf, days).to_csv(path, index=False)
    frame = pd.read_csv(path)
    frame["time_str"] = pd.to_datetime(frame["time"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M")
    return frame


def window_ema(close: np.ndarray, span: int, window: int = BOT_WINDOW_BARS) -> np.ndarray:
    """EMA as the bot computes it: over the `window` bars ending at each bar, seeded with the first of them.

    The bot never loads more than `window` bars, so its EMA200 still carries 7.5% of the seed bar.
    Unrolling the recursion gives that value exactly from the EMA over the whole series, `full`:
    `full[t] + (1 - alpha) ** (window - 1) * (close[t - window + 1] - full[t - window + 1])`.
    Bars without a complete window are NaN.
    """
    full = pd.Series(close).ewm(span=span, adjust=False).mean().to_numpy()
    out = np.full(len(close), np.nan)
    if len(close) >= window:
        seed_weight = (1.0 - 2.0 / (span + 1.0)) ** (window - 1)
        seed = np.arange(len(close) - window + 1)
        out[window - 1 :] = full[window - 1 :] + seed_weight * (close[seed] - full[seed])
    return out


def _trend_bias(close: np.ndarray, ema_fast: np.ndarray, ema_slow: np.ndarray) -> np.ndarray:
    bias = np.full(len(close), "NEUTRAL", dtype=object)
    bias[(ema_fast > ema_slow) & (close > ema_slow)] = "BUY"
    bias[(ema_fast < ema_slow) & (close < ema_slow)] = "SELL"
    return bias


def _side_of(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    side = np.full(len(values), "NEUTRAL", dtype=object)
    side[values > reference] = "BUY"
    side[values < reference] = "SELL"
    return side


def _next_true(mask: np.ndarray) -> np.ndarray:
    """nxt[k] is the smallest k' >= k with mask[k'], or len(mask) when there is none."""
    nxt = np.full(len(mask) + 1, len(mask), dtype=np.int64)
    for k in range(len(mask) - 1, -1, -1):
        nxt[k] = k if mask[k] else nxt[k + 1]
    return nxt


def _first_hit(values: np.ndarray, start: int, level: float, below: bool) -> int:
    """Index of the first bar from `start` whose value reaches `level`, or -1."""
    i, step = start, 256
    while i < len(values):
        j = min(len(values), i + step)
        chunk = values[i:j]
        hit = np.flatnonzero(chunk <= level if below else chunk >= level)
        if hit.size:
            return i + int(hit[0])
        i, step = j, min(step * 4, 1 << 17)
    return -1


class Replay:
    """Signals, gates and exit bars prepared once, then replayed under any number of rule sets.

    - `events` maps a bar-close time to the candidates that fired on that bar, shaped like the
      bot's own candidates plus the bar's `close`.
    - `exit_bars` has `time`, `open`, `high`, `low` of the bars that resolve stops and targets.
    - `m15` has one row per closed M15 bar: `close_time`, `close`, `ema200`, `side` (the boss).
    - `macro` has one row per closed H1 bar: `close_time`, `side` (the H4/H1 macro bias).
    """

    def __init__(
        self,
        events: dict[int, list[dict[str, Any]]],
        exit_bars: pd.DataFrame,
        m15: pd.DataFrame,
        macro: pd.DataFrame,
        start_time: int,
    ) -> None:
        self.events = events
        self.event_times = np.array(sorted(events), dtype=np.int64)
        # 1970-01-01 was a Thursday, which is weekday 3 when Monday is 0
        self.event_weekday = (self.event_times // 86400 + 3) % 7
        self.exit_time = exit_bars["time"].to_numpy(np.int64)
        self.exit_open = exit_bars["open"].to_numpy(float)
        self.exit_high = exit_bars["high"].to_numpy(float)
        self.exit_low = exit_bars["low"].to_numpy(float)
        self.exit_seconds = int(self.exit_time[1] - self.exit_time[0])
        self.m15_close_time = m15["close_time"].to_numpy(np.int64)
        self.m15_close = m15["close"].to_numpy(float)
        self.m15_side = m15["side"].to_numpy(object)
        ema200 = m15["ema200"].to_numpy(float)
        # Trend-shift exit: next M15 bar that closes on the wrong side of EMA200, by trade direction
        self.next_breach = {1: _next_true(self.m15_close < ema200), -1: _next_true(self.m15_close > ema200)}
        self.macro_close_time = macro["close_time"].to_numpy(np.int64)
        self.macro_side = macro["side"].to_numpy(object)
        self.start_time = start_time
        self.end_time = int(self.exit_time[-1])

    @classmethod
    def from_klines(
        cls,
        klines: dict[str, pd.DataFrame],
        slots: tuple[StrategySlot, ...],
        exit_tf: str,
        boss_adx_min: float,
    ) -> Replay:
        """Run the bot's engines over the candles: slot signals, the M15 boss and the H4/H1 macro bias."""
        events: dict[int, list[dict[str, Any]]] = {}
        for slot in slots:
            params = SignalParams(strategy=slot.strategy, sl_atr_mult=slot.sl_atr_mult, tp1_atr_mult=slot.tp_atr_mult)
            enr = compute_indicators(klines[slot.timeframe], params)
            fired = enr[enr["signal"].isin(["BUY", "SELL"]) & (enr["atr"] > 0)]
            columns = ["time", "signal", "time_str", "atr", "rsi", "confidence", "close"]
            for row in fired[columns].itertuples(index=False):
                events.setdefault(int(row.time) + TF_SECONDS[slot.timeframe], []).append(
                    {
                        "slot": slot_key(slot),
                        "timeframe": slot.timeframe,
                        "strategy": slot.strategy,
                        "side": str(row.signal),
                        "barTime": str(row.time_str),
                        "atr": float(row.atr),
                        "slMult": slot.sl_atr_mult,
                        "tpMult": slot.tp_atr_mult,
                        "rsi": round(float(row.rsi), 1),
                        "confidence": int(row.confidence),
                        "close": float(row.close),
                    }
                )

        boss_params = SignalParams(strategy="cci_hook")
        m15 = compute_indicators(klines["M15"], boss_params)
        close = m15["close"].to_numpy(float)
        ema200 = window_ema(close, boss_params.htf_ema)
        ema_bias = _trend_bias(close, window_ema(close, 50), ema200)
        st_trend = m15["st_trend"].to_numpy()
        st_bias = np.full(len(close), "NEUTRAL", dtype=object)
        st_bias[st_trend == 1] = "BUY"
        st_bias[st_trend == -1] = "SELL"
        agreed = (ema_bias != "NEUTRAL") & (ema_bias == st_bias) & (np.round(m15["adx"].to_numpy(float), 1) >= boss_adx_min)
        boss = pd.DataFrame(
            {
                "close_time": m15["time"].to_numpy(np.int64) + TF_SECONDS["M15"],
                "close": close,
                "ema200": ema200,
                "side": np.where(agreed, ema_bias, "NEUTRAL"),
            }
        )

        h1_close = klines["H1"]["close"].to_numpy(float)
        h4_close = klines["H4"]["close"].to_numpy(float)
        h1_bias = _trend_bias(h1_close, window_ema(h1_close, 50), window_ema(h1_close, 200))
        h4_bias = _side_of(h4_close, window_ema(h4_close, 200))
        h1_close_time = klines["H1"]["time"].to_numpy(np.int64) + TF_SECONDS["H1"]
        h4_close_time = klines["H4"]["time"].to_numpy(np.int64) + TF_SECONDS["H4"]
        # Every H4 close is also an H1 close, so the latest H4 bar can be looked up per H1 bar
        latest_h4 = np.searchsorted(h4_close_time, h1_close_time, side="right") - 1
        h4_at_h1 = np.where(latest_h4 >= 0, h4_bias[np.maximum(latest_h4, 0)], "NEUTRAL")
        macro = pd.DataFrame(
            {
                "close_time": h1_close_time,
                "side": np.where((h1_bias != "NEUTRAL") & (h1_bias == h4_at_h1), h1_bias, "NEUTRAL"),
            }
        )

        start_time = max(int(frame["time"].iloc[min(WARMUP_BARS[tf], len(frame) - 1)]) for tf, frame in klines.items())
        return cls(events, klines[exit_tf][["time", "open", "high", "low"]], boss, macro, start_time)

    @staticmethod
    def _latest(times: np.ndarray, sides: np.ndarray, t: int) -> str:
        i = int(np.searchsorted(times, t, side="right")) - 1
        return str(sides[i]) if i >= 0 else "NEUTRAL"

    def run(self, rules: Rules) -> list[dict[str, Any]]:
        """Replay one rule set and return its closed trades in order."""
        trades: list[dict[str, Any]] = []
        cooldown_until = 0
        pos = int(np.searchsorted(self.event_times, self.start_time, side="right"))
        while pos < len(self.event_times):
            t = int(self.event_times[pos])
            weekday = int(self.event_weekday[pos])
            pos += 1
            if rules.weekday_only and weekday >= 5:
                continue
            candidates = []
            for cand in self.events[t]:
                if cand["slot"] not in rules.slots:
                    continue
                sl_mult = rules.sl_atr_mult if rules.sl_atr_mult is not None else cand["slMult"]
                tp_mult = rules.tp_atr_mult if rules.tp_atr_mult is not None else cand["tpMult"]
                candidates.append(
                    {
                        **cand,
                        "slMult": sl_mult,
                        "tpMult": tp_mult,
                        "feeToRisk": fee_to_risk(cand["close"], cand["atr"], sl_mult, rules.taker_fee_rate),
                    }
                )
            best, _ = evaluate_signal_candidates(
                candidates,
                min_confidence=rules.min_confidence,
                m15_consensus={"side": self._latest(self.m15_close_time, self.m15_side, t)},
                ltf_in_cooldown=t < cooldown_until,
                htf_macro={"side": self._latest(self.macro_close_time, self.macro_side, t)},
                require_htf_macro_gate=rules.macro_gate,
                require_m15_consensus_for_ltf=rules.boss_gate,
                max_fee_to_risk=rules.max_fee_to_risk,
            )
            if best is None:
                continue
            trade = self._resolve(best, t, rules)
            if trade is None:
                break
            trades.append(trade)
            if rules.cooldown_minutes > 0 and trade["tf"] in ("M1", "M5") and trade["net"] < 0:
                cooldown_until = trade["exit_t"] + rules.cooldown_minutes * 60
            # The bot is flat again from the exit on, so a bar closing at that very moment can be traded
            pos = int(np.searchsorted(self.event_times, trade["exit_t"], side="left"))
        return trades

    def _resolve(self, signal: dict[str, Any], t: int, rules: Rules) -> dict[str, Any] | None:
        """Follow one entry to its exit. None when the data ends with the trade still open."""
        direction = 1 if signal["side"] == "BUY" else -1
        entry = float(signal["close"])
        risk_px = float(signal["slMult"]) * float(signal["atr"])
        stop = entry - direction * risk_px
        target = entry + direction * float(signal["tpMult"]) * float(signal["atr"])
        first_bar = int(np.searchsorted(self.exit_time, t, side="left"))
        if direction > 0:
            stop_bar = _first_hit(self.exit_low, first_bar, stop, below=True)
            target_bar = _first_hit(self.exit_high, first_bar, target, below=False)
        else:
            stop_bar = _first_hit(self.exit_high, first_bar, stop, below=False)
            target_bar = _first_hit(self.exit_low, first_bar, target, below=True)

        # (exit bar, order inside that bar, reason): the trend shift is acted on at the bar's open,
        # and a bar holding both stop and target counts as a stop
        exits: list[tuple[int, int, str]] = []
        breach = len(self.m15_close_time)
        if rules.trend_exit and signal["timeframe"] not in rules.trend_exit_exempt:
            after_entry = int(np.searchsorted(self.m15_close_time, t, side="right"))
            if after_entry < len(self.m15_close_time):
                breach = int(self.next_breach[direction][after_entry])
            if breach < len(self.m15_close_time):
                breach_bar = int(np.searchsorted(self.exit_time, self.m15_close_time[breach], side="left"))
                if breach_bar < len(self.exit_time):
                    exits.append((breach_bar, 0, "TREND"))
        if stop_bar >= 0:
            exits.append((stop_bar, 1, "SL"))
        if target_bar >= 0:
            exits.append((target_bar, 2, "TP"))
        if not exits:
            return None

        bar, _, reason = min(exits)
        if reason == "TREND":
            exit_px, exit_t = float(self.m15_close[breach]), int(self.m15_close_time[breach])
        elif reason == "SL":
            gap_open = float(self.exit_open[bar])
            exit_px = min(stop, gap_open) if direction > 0 else max(stop, gap_open)
            exit_t = int(self.exit_time[bar]) + self.exit_seconds
        else:
            exit_px, exit_t = target, int(self.exit_time[bar]) + self.exit_seconds

        entry_rate = rules.maker_fee_rate if rules.maker_entry else rules.taker_fee_rate
        exit_rate = rules.maker_fee_rate if reason == "TP" else rules.taker_fee_rate
        qty = rules.qty * dict(rules.qty_scale).get(signal["timeframe"], 1.0)
        gross = (exit_px - entry) * direction * qty
        fees = (entry_rate * entry + exit_rate * exit_px) * qty
        risk = risk_px * qty
        return {
            "t": t,
            "exit_t": exit_t,
            "slot": signal["slot"],
            "tf": signal["timeframe"],
            "side": signal["side"],
            "reason": reason,
            "gross": gross,
            "fees": fees,
            "net": gross - fees,
            "risk": risk,
            "gross_r": gross / risk,
            "net_r": (gross - fees) / risk,
        }


def summarize(trades: list[dict[str, Any]]) -> dict[str, float]:
    """Trade count, win rate, profit factor, USD totals, mean result in R and worst drawdown."""
    if not trades:
        return dict.fromkeys(("n", "win_rate", "profit_factor", "net", "gross", "fees", "mean_r", "sum_r", "max_drawdown"), 0.0)
    net = np.array([x["net"] for x in trades])
    won, lost = float(net[net > 0].sum()), float(-net[net <= 0].sum())
    equity = np.cumsum(net)
    net_r = np.array([x["net_r"] for x in trades])
    return {
        "n": len(trades),
        "win_rate": float(np.mean(net > 0)),
        "profit_factor": won / lost if lost > 0 else float("inf"),
        "net": float(net.sum()),
        "gross": float(sum(x["gross"] for x in trades)),
        "fees": float(sum(x["fees"] for x in trades)),
        "mean_r": float(net_r.mean()),
        "sum_r": float(net_r.sum()),
        "max_drawdown": float((equity - np.maximum.accumulate(np.maximum(equity, 0.0))).min()),
    }


def bootstrap_mean(values: np.ndarray, reps: int = 4000, seed: int = 7) -> tuple[float, float, float] | None:
    """95% bootstrap interval of the mean and the share of resamples with a mean above zero."""
    if len(values) < 5:
        return None
    rng = np.random.default_rng(seed)
    means = np.empty(reps)
    for lo in range(0, reps, 200):
        picks = rng.integers(0, len(values), size=(min(200, reps - lo), len(values)))
        means[lo : lo + len(picks)] = values[picks].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high), float((means > 0).mean())


def _describe(s: dict[str, float]) -> str:
    if s["n"] == 0:
        return "n=0"
    return (
        f"n={s['n']:<4.0f} WR={s['win_rate']:5.1%} PF={s['profit_factor']:4.2f} net=${s['net']:+8.1f} "
        f"avgR={s['mean_r']:+.3f} maxDD=${s['max_drawdown']:7.1f}"
    )


def _brief(s: dict[str, float]) -> str:
    if s["n"] == 0:
        return "n=0"
    return f"n={s['n']:<4.0f} WR={s['win_rate']:4.0%} PF={s['profit_factor']:4.2f} avgR={s['mean_r']:+.3f} ${s['net']:+7.1f}"


def _interval(trades: list[dict[str, Any]], key: str) -> str:
    values = np.array([x[key] for x in trades])
    boot = bootstrap_mean(values)
    if boot is None:
        return "too few trades"
    return f"n={len(values)} mean {key}={values.mean():+.3f} 95% CI [{boot[0]:+.3f}, {boot[1]:+.3f}] P(mean>0)={boot[2]:.0%}"


def _day(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def _by_period(trades: list[dict[str, Any]], fmt: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for x in trades:
        out.setdefault(datetime.fromtimestamp(x["t"], tz=timezone.utc).strftime(fmt), []).append(x)
    return dict(sorted(out.items()))


class Report:
    """Prints the sections. Every line shows the whole window and its three equal thirds."""

    def __init__(self, replay: Replay, base: Rules, max_drawdown_usd: float) -> None:
        self.replay = replay
        self.base = base
        self.max_drawdown_usd = max_drawdown_usd
        span = replay.end_time - replay.start_time
        self.cuts = (replay.start_time + span // 3, replay.start_time + 2 * span // 3)
        self.days = span / 86400.0

    def thirds(self, trades: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], ...]:
        a, b = self.cuts
        return ([x for x in trades if x["t"] < a], [x for x in trades if a <= x["t"] < b], [x for x in trades if x["t"] >= b])

    def line(self, label: str, trades: list[dict[str, Any]]) -> None:
        parts = "  ".join(f"{name}[{_brief(summarize(part))}]" for name, part in zip(("1st", "2nd", "3rd"), self.thirds(trades)))
        print(f"   {label}\n      ALL {_describe(summarize(trades))}\n      {parts}")

    def variant(self, label: str, **changes: Any) -> None:
        self.line(label, self.replay.run(replace(self.base, **changes)))

    def header(self) -> None:
        a, b = self.cuts
        r = self.replay
        window = f"window {_day(r.start_time)} -> {_day(r.end_time)} ({self.days:.0f} days)"
        print(f"{window} | qty {self.base.qty} BTC | exits on {r.exit_seconds // 60}-minute bars")
        print(f"thirds: 1st {_day(r.start_time)}..{_day(a)} | 2nd {_day(a)}..{_day(b)} | 3rd {_day(b)}..{_day(r.end_time)}")
        gates = f"conf>={self.base.min_confidence}, {'weekdays' if self.base.weekday_only else '24/7'}, fee cap {self.base.max_fee_to_risk}"
        print(f"bot config: slots {', '.join(sorted(self.base.slots))} | {gates}")
        if self.base.qty_scale:
            print("   quantity: " + ", ".join(f"{tf} trades {share:g} x qty" for tf, share in self.base.qty_scale))
        if self.base.trend_exit_exempt:
            print(f"   trend-shift exit leaves alone: {', '.join(sorted(self.base.trend_exit_exempt))} trades")

    def base_section(self) -> None:
        trades = self.replay.run(self.base)
        s = summarize(trades)
        print("\nBOT CONFIG (as the bot runs with its defaults)")
        self.line("all slots", trades)
        if not trades:
            return
        print(f"   gross=${s['gross']:+.1f} fees=${s['fees']:.1f} | trades/day={s['n'] / self.days:.2f} | worst drawdown ${s['max_drawdown']:.1f}")
        equity = np.cumsum([x["net"] for x in trades])
        halted = np.flatnonzero(equity <= -self.max_drawdown_usd)
        if halted.size:
            print(f"   kill switch (-${self.max_drawdown_usd:.0f}) would have halted the bot on {_day(trades[int(halted[0])]['exit_t'])}")
        print(f"   edge before fees: {_interval(trades, 'gross_r')}")
        print(f"   edge after fees : {_interval(trades, 'net_r')}")
        for key in sorted({x["slot"] for x in trades}):
            sub = [x for x in trades if x["slot"] == key]
            reasons = {r: sum(1 for x in sub if x["reason"] == r) for r in ("TP", "SL", "TREND")}
            fee_r = float(np.mean([x["fees"] / x["risk"] for x in sub]))
            # At 1:2 a win pays 2R and a loss costs 1R, both less fees: break-even is (1 + fee) / 3
            print(
                f"   {key:<24} {_describe(summarize(sub))}\n"
                f"      TP/SL/TREND={reasons['TP']}/{reasons['SL']}/{reasons['TREND']} fees={fee_r:.0%} of 1R, "
                f"win rate needed at 1:2 ~{(1.0 + fee_r) / 3.0:.0%}"
            )
        periods = _by_period(trades, "%Y-%m" if self.days <= 400 else "%Y")
        print("   net USD (trades) per period: " + "  ".join(f"{p}:{summarize(v)['net']:+.0f}({len(v)})" for p, v in periods.items()))
        print(f"   profitable periods: {sum(1 for v in periods.values() if summarize(v)['net'] > 0)}/{len(periods)}")
        self.line("BUY trades", [x for x in trades if x["side"] == "BUY"])
        self.line("SELL trades", [x for x in trades if x["side"] == "SELL"])

    def rr_section(self) -> None:
        print("\nTARGET DISTANCE (stop kept at each slot's own distance): win rate against profit")
        for tp in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
            self.variant(f"TP {tp:g} x ATR", tp_atr_mult=tp)
        print("STOP DISTANCE (target at twice the stop)")
        for sl in (1.0, 1.5, 2.0, 3.0):
            self.variant(f"SL {sl:g} x ATR, TP {2 * sl:g} x ATR", sl_atr_mult=sl, tp_atr_mult=2.0 * sl)

    def toggles_section(self, available: frozenset[str]) -> None:
        print("\nONE CHANGE AT A TIME (against the bot config)")
        base = self.base
        if base.weekday_only:
            self.variant("weekends too (24/7)", weekday_only=False)
        else:
            self.variant("weekdays only (Mon-Fri UTC)", weekday_only=True)
        if base.max_fee_to_risk is not None:
            self.variant("no fee cap", max_fee_to_risk=None)
        self.variant("fee cap 15% of 1R", max_fee_to_risk=0.15)
        for key in sorted(available - base.slots):
            self.variant(f"add {key}", slots=base.slots | {key})
        for key in sorted(base.slots):
            self.variant(f"{key} alone", slots=frozenset({key}))
        self.variant("no confidence gate", min_confidence=0)
        self.variant("confidence >= 50", min_confidence=50)
        self.variant("no H4/H1 macro gate", macro_gate=False)
        self.variant("no M15 boss gate", boss_gate=False)
        self.variant("trend-shift exit off", trend_exit=False)
        if base.trend_exit_exempt:
            self.variant("trend-shift exit for every slot", trend_exit_exempt=frozenset())
        if base.qty_scale:
            self.variant("every slot at the full quantity", qty_scale=())
        self.variant("no M1/M5 loss cooldown", cooldown_minutes=0)
        self.variant("maker entry always", maker_entry=True)
        legacy = available & frozenset(slot_key(s) for s in DEFAULT_BTC_SLOTS)
        self.variant(
            f"as before the loss reducers (24/7, {', '.join(sorted(legacy))}, no fee cap)",
            weekday_only=False,
            slots=legacy,
            max_fee_to_risk=None,
        )

    def years_section(self, available: frozenset[str]) -> None:
        print("\nYEAR BY YEAR")
        for label, slots in [("bot config", self.base.slots)] + [(f"{key} alone", frozenset({key})) for key in sorted(available)]:
            trades = self.replay.run(replace(self.base, slots=slots))
            years = "  ".join(f"{y}: {_brief(summarize(v))}" for y, v in _by_period(trades, "%Y").items())
            print(f"   {label}\n      ALL {_describe(summarize(trades))}\n      {years}\n      after fees: {_interval(trades, 'net_r')}")

    def grid_section(self, available: frozenset[str]) -> None:
        """Pick the best of many settings on the first half, then see what it earns on the second."""
        print("\nGRID: how well does a setting chosen on the first half hold up on the second half?")
        middle = (self.replay.start_time + self.replay.end_time) // 2
        slot_sets = list(dict.fromkeys([available, self.base.slots, *(frozenset({key}) for key in sorted(available))]))
        grid: dict[str, list[Any]] = {
            "weekday_only": [False, True],
            "slots": slot_sets,
            "min_confidence": [0, 70],
            "tp_atr_mult": [3.0, 4.0, 6.0],
            "trend_exit": [True, False],
            "boss_gate": [True, False],
            "max_fee_to_risk": [None, 0.25],
        }
        rows = []
        for combo in itertools.product(*grid.values()):
            changes = dict(zip(grid, combo))
            trades = self.replay.run(replace(self.base, **changes))
            first, second = [x for x in trades if x["t"] < middle], [x for x in trades if x["t"] >= middle]
            rows.append((changes, summarize(first), summarize(second), second))
        tested = [r for r in rows if r[1]["n"] >= 80]
        if not tested:
            print("   too few trades for a grid: use a longer window")
            return
        good_first = [r for r in tested if r[1]["sum_r"] > 0]
        print(f"   {len(rows)} settings, {len(tested)} with at least 80 trades in the first half")
        held = sum(1 for r in good_first if r[2]["sum_r"] > 0)
        print(f"   profitable in the first half: {len(good_first)} | of those, profitable in the second half too: {held}")
        print(f"   profitable in the second half among all {len(tested)}: {sum(1 for r in tested if r[2]['sum_r'] > 0)}")
        ranks = pd.Series([r[1]["mean_r"] for r in tested]).rank().corr(pd.Series([r[2]["mean_r"] for r in tested]).rank())
        print(f"   rank correlation of avgR between the halves: {ranks:+.2f}")
        print("   best five of the first half, and what they did next:")
        for changes, first, second, _ in sorted(tested, key=lambda r: -r[1]["mean_r"])[:5]:
            shown = {k: (sorted(v) if isinstance(v, frozenset) else v) for k, v in changes.items()}
            print(f"     {shown}\n        first [{_brief(first)}]  second [{_brief(second)}]")
        winner = max(tested, key=lambda r: r[1]["mean_r"])
        print(f"   winner of the first half, on the second half: {_interval(winner[3], 'net_r')}")


def main() -> None:
    cfg = BinanceBotConfig()
    parser = argparse.ArgumentParser(description="Replay the Binance demo bot's rules on mainnet candles (public data, no orders)")
    parser.add_argument("--symbol", default=cfg.symbol)
    parser.add_argument("--days", type=int, default=365, help="Length of the tested window")
    parser.add_argument("--exit-tf", choices=("M1", "M5"), default="M1", help="Bars that resolve stops and targets (M5 for long windows)")
    parser.add_argument("--sections", nargs="+", choices=SECTIONS, default=["base", "rr", "toggles"])
    parser.add_argument("--refresh", action="store_true", help="Download the candles again even when cached")
    parser.add_argument("--cache-dir", type=Path, default=KLINES_CACHE_DIR)
    args = parser.parse_args()

    started = time.time()
    timeframes = ["H4", "H1", "M15", "M5"] + (["M1"] if args.exit_tf == "M1" else [])
    klines = {tf: load_klines(args.symbol, tf, args.days, args.cache_dir, args.refresh) for tf in timeframes}
    # The slots the bot used to trade stay in the replay so that the report can add them back; where
    # the bot still trades one, its own settings apply. The M1 slot is only replayed when M1 candles
    # are loaded anyway to resolve exits
    universe = tuple({slot_key(s): s for s in (*DEFAULT_BTC_SLOTS, *cfg.slots) if s.timeframe in klines}.values())
    replay = Replay.from_klines(klines, universe, args.exit_tf, cfg.m15_boss_adx_min)
    available = frozenset(slot_key(s) for s in universe)
    report = Report(replay, Rules.of_bot(cfg), cfg.max_drawdown_usd)
    report.header()
    if "base" in args.sections:
        report.base_section()
    if "rr" in args.sections:
        report.rr_section()
    if "toggles" in args.sections:
        report.toggles_section(available)
    if "years" in args.sections:
        report.years_section(available)
    if "grid" in args.sections:
        report.grid_section(available)
    print(f"\ndone in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()

"""FastAPI live data, chart overlays, and multi-pair signal scanner for Exness MT5."""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from exness_mt5.config import ExnessMT5Config
from exness_mt5.market_guards import BOT_CONTROLS_FILE, read_guards_enabled, write_guards_enabled
from exness_mt5.signal_strategy import (
    MT5_TIMEFRAMES,
    SignalParams,
    backtrack_signals,
    compute_indicators,
)


_STRATEGY_LABELS: dict[str, str] = {
    "stoch_pu": "Stoch Pullback",
    "stoch_pullback": "Stoch Pullback",
    "cci_hook": "CCI Hook",
    "vidya_ma": "VIDYA + MACD",
    "vidya_macd": "VIDYA + MACD",
    "donchian": "Donchian + VHF",
    "donchian_vhf": "Donchian + VHF",
    "alligato": "Alligator + Aroon + ADX",
    "alligator_aroon_adx": "Alligator + Aroon + ADX",
    "vwap_pul": "VWAP Pullback",
    "vwap_pullback": "VWAP Pullback",
    "ichimoku": "Ichimoku Tenkan",
    "ichimoku_tenkan": "Ichimoku Tenkan",
    "kama_hma": "KAMA + HMA + ER",
    "trend": "Trend (VixAlgo)",
    "mean_rev": "Mean Reversion",
    "mean_reversion": "Mean Reversion",
    "hurst_au": "Hurst Auto",
    "hurst_auto": "Hurst Auto",
}


def _parse_signal_meta(comment: str, order_lookup: dict[int, dict[str, str]] | None = None, order_id: int = 0) -> tuple[str, str]:
    """Resolve (timeframe, strategy_label) from trade log or MT5 comment like 'nt-M1-vwap_pul'."""
    if order_lookup and order_id in order_lookup:
        rec = order_lookup[order_id]
        tf = rec.get("timeframe", "")
        strat = _STRATEGY_LABELS.get(rec.get("strategy", ""), rec.get("strategy", ""))
        if tf or strat:
            return tf, strat
    parts = comment.split("-")
    if len(parts) >= 3 and parts[0] == "nt":
        tf = parts[1].upper()
        strat_key = "-".join(parts[2:])
        return tf, _STRATEGY_LABELS.get(strat_key, strat_key)
    return "", ""


def _load_order_signal_lookup() -> dict[int, dict[str, str]]:
    """Map MT5 order/position IDs to exact timeframe + strategy from logs/btc_live_trades.jsonl."""
    path = Path("logs") / "btc_live_trades.jsonl"
    lookup: dict[int, dict[str, str]] = {}
    if not path.is_file():
        return lookup
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("event") == "ORDER_FILLED" and ev.get("order"):
                lookup[int(ev["order"])] = {
                    "timeframe": str(ev.get("timeframe", "")),
                    "strategy": str(ev.get("strategy", "")),
                }
    except Exception:
        pass
    return lookup


def _rates_to_df(rates: Any) -> pd.DataFrame:
    df = pd.DataFrame(rates)
    df["time_str"] = [
        datetime.fromtimestamp(int(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        for t in df["time"]
    ]
    return df


def _classify_signal_strength(trend_bull: bool, latest_signal: str, confidence: int) -> str:
    """Return actual engine entry signal strength; never fabricate BUY/SELL when engine says HOLD."""
    _ = trend_bull
    if latest_signal == "BUY":
        return "STRONG BUY" if confidence >= 80 else "BUY"
    if latest_signal == "SELL":
        return "STRONG SELL" if confidence >= 80 else "SELL"
    return "HOLD"


class _MT5LiveBridge:
    """Thread-safe persistent MT5 connection for low-latency live dashboard polling."""

    def __init__(self, config: ExnessMT5Config, mt5_module: Any | None = None) -> None:
        self.config = config
        self._mt5 = mt5_module
        self._lock = threading.Lock()
        self._initialized = False

    def _get_mt5(self) -> Any:
        if self._mt5 is None:
            import MetaTrader5 as mt5  # type: ignore[import-not-found]

            self._mt5 = mt5
        return self._mt5

    def _ensure_connected_locked(self) -> Any:
        mt5 = self._get_mt5()
        if not self._initialized:
            kwargs: dict[str, Any] = {}
            if self.config.mt5_path:
                kwargs["path"] = self.config.mt5_path
            if (
                self.config.login is not None
                and self.config.password is not None
                and self.config.server is not None
            ):
                kwargs["login"] = self.config.login
                kwargs["password"] = self.config.password
                kwargs["server"] = self.config.server
            if not mt5.initialize(**kwargs):
                raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
            self._initialized = True
        return mt5

    def get_live_snapshot(self, symbol: str, timeframe: str) -> dict[str, Any]:
        """Return ultra-fast live tick, forming candle, account, and live bot position PnL directly from MT5."""
        tf_key = timeframe.upper()
        with self._lock:
            mt5 = self._ensure_connected_locked()
            mt5.symbol_select(symbol, True)
            mt5_tf = getattr(mt5, MT5_TIMEFRAMES.get(tf_key, "TIMEFRAME_M15"))
            live_rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 0, 1)
            tick = mt5.symbol_info_tick(symbol)
            acct = mt5.account_info()
            raw_pos = mt5.positions_get() or ()

        candle = None
        if live_rates is not None and len(live_rates) > 0:
            r = live_rates[0]
            candle = {
                "time": int(r["time"]),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": int(r["tick_volume"]),
            }

        tick_payload = None
        if tick is not None:
            bid = float(tick.bid)
            ask = float(tick.ask)
            tick_payload = {
                "bid": bid,
                "ask": ask,
                "spread": round(ask - bid, 5),
                "time": int(tick.time),
                "timeMsc": int(getattr(tick, "time_msc", int(tick.time) * 1000)),
            }

        bot_positions = []
        floating_usd = 0.0
        order_lookup = _load_order_signal_lookup()
        for p in raw_pos:
            if int(getattr(p, "magic", 0)) == 20260002:
                prof = float(getattr(p, "profit", 0.0)) + float(getattr(p, "swap", 0.0))
                floating_usd += prof
                comment_str = str(getattr(p, "comment", ""))
                tf_label, strat_label = _parse_signal_meta(comment_str, order_lookup, int(p.ticket))
                bot_positions.append(
                    {
                        "ticket": int(p.ticket),
                        "symbol": str(p.symbol),
                        "side": "BUY" if int(p.type) == getattr(mt5, "POSITION_TYPE_BUY", 0) else "SELL",
                        "volume": float(p.volume),
                        "priceOpen": float(p.price_open),
                        "sl": float(getattr(p, "sl", 0.0)),
                        "tp": float(getattr(p, "tp", 0.0)),
                        "profitUsd": round(prof, 4),
                        "comment": comment_str,
                        "timeframe": tf_label,
                        "strategy": strat_label,
                    }
                )

        acct_payload = None
        if acct is not None:
            acct_payload = {
                "login": int(acct.login),
                "server": str(acct.server),
                "currency": str(acct.currency),
                "balance": float(acct.balance),
                "equity": float(acct.equity),
                "marginFree": float(acct.margin_free),
                "leverage": int(acct.leverage),
            }

        return {
            "symbol": symbol,
            "timeframe": tf_key,
            "serverTimeMs": int(time.time() * 1000),
            "tick": tick_payload,
            "liveCandle": candle,
            "account": acct_payload,
            "openPositions": bot_positions,
            "floatingPnlUsd": round(floating_usd, 4),
        }

    def get_trade_history(
        self,
        magic_number: int = 20260002,
        days: int = 14,
        budget_usd: float = 100.0,
    ) -> dict[str, Any]:
        """Fetch real MT5 closed trades paired by position_id with open+close fees and ROI%."""
        now_ts = int(time.time())
        start_ts = now_ts - days * 86400
        with self._lock:
            mt5 = self._ensure_connected_locked()
            deals = mt5.history_deals_get(start_ts, now_ts + 3600) or ()
            deal_in = getattr(mt5, "DEAL_ENTRY_IN", 0)
            deal_out = getattr(mt5, "DEAL_ENTRY_OUT", 1)
            deal_buy = getattr(mt5, "DEAL_TYPE_BUY", 0)

        by_pos: dict[int, dict[str, Any]] = {}
        for d in deals:
            pos_id = int(getattr(d, "position_id", 0) or 0)
            if pos_id <= 0:
                continue
            entry_kind = int(getattr(d, "entry", -1))
            bucket = by_pos.setdefault(pos_id, {"in": None, "out": []})
            if entry_kind == deal_in and bucket["in"] is None:
                bucket["in"] = d
            elif entry_kind == deal_out:
                bucket["out"].append(d)

        all_trades: list[dict[str, Any]] = []
        bot_trades: list[dict[str, Any]] = []
        order_lookup = _load_order_signal_lookup()

        for pos_id, pair in by_pos.items():
            outs = pair["out"]
            if not outs:
                continue
            in_d = pair["in"]
            last_out = outs[-1]
            magic = int(getattr(in_d or last_out, "magic", 0))

            open_fees = (
                float(getattr(in_d, "commission", 0.0))
                + float(getattr(in_d, "fee", 0.0))
                + float(getattr(in_d, "swap", 0.0))
                if in_d is not None
                else 0.0
            )
            close_fees = sum(
                float(getattr(o, "commission", 0.0))
                + float(getattr(o, "fee", 0.0))
                + float(getattr(o, "swap", 0.0))
                for o in outs
            )
            total_fees = open_fees + close_fees
            gross_profit = sum(float(getattr(o, "profit", 0.0)) for o in outs)
            net_profit = gross_profit + total_fees
            roi_pct = (net_profit / budget_usd * 100.0) if budget_usd > 0 else 0.0

            if in_d is not None:
                side = "BUY" if int(getattr(in_d, "type", 0)) == deal_buy else "SELL"
                entry_px = float(getattr(in_d, "price", 0.0))
                open_ts = int(getattr(in_d, "time", 0))
                tag = str(getattr(in_d, "comment", "") or getattr(last_out, "comment", ""))
                in_order = int(getattr(in_d, "order", 0))
            else:
                side = "SELL" if int(getattr(last_out, "type", 0)) == deal_buy else "BUY"
                entry_px = 0.0
                open_ts = int(getattr(last_out, "time", 0))
                tag = str(getattr(last_out, "comment", ""))
                in_order = 0

            tf_label, strat_label = _parse_signal_meta(tag, order_lookup, in_order or pos_id)
            close_ts = int(getattr(last_out, "time", 0))
            record = {
                "positionId": pos_id,
                "symbol": str(getattr(last_out, "symbol", "")),
                "side": side,
                "volume": float(getattr(last_out, "volume", 0.0)),
                "entryPrice": entry_px,
                "exitPrice": float(getattr(last_out, "price", 0.0)),
                "openTime": datetime.fromtimestamp(open_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "closeTime": datetime.fromtimestamp(close_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "closeTs": close_ts,
                "grossProfitUsd": round(gross_profit, 2),
                "feesUsd": round(total_fees, 2),
                "profitUsd": round(net_profit, 2),
                "roiPct": round(roi_pct, 2),
                "outcome": "WIN" if net_profit > 0 else ("BE" if abs(net_profit) < 1e-6 else "LOSS"),
                "tag": tag,
                "timeframe": tf_label,
                "strategy": strat_label,
                "magic": magic,
            }
            all_trades.append(record)
            if magic == magic_number:
                bot_trades.append(record)

        all_trades.sort(key=lambda r: r["closeTs"], reverse=True)
        bot_trades.sort(key=lambda r: r["closeTs"], reverse=True)
        return {"botTrades": bot_trades[:50], "allTrades": all_trades[:50]}

    def get_account(self) -> dict[str, Any]:
        with self._lock:
            mt5 = self._ensure_connected_locked()
            info = mt5.account_info()
            if info is None:
                raise RuntimeError(f"MT5 account_info failed: {mt5.last_error()}")
            return {
                "login": int(info.login),
                "server": str(info.server),
                "currency": str(info.currency),
                "balance": float(info.balance),
                "equity": float(info.equity),
                "marginFree": float(info.margin_free),
                "leverage": int(info.leverage),
                "tradeAllowed": bool(getattr(info, "trade_allowed", True)),
            }

    def _mtf_trends_locked(self, mt5: Any, symbol: str, params: SignalParams) -> dict[str, str]:
        """Compute BULL/BEAR trend bias across M5, M15, and H1."""
        mtf: dict[str, str] = {}
        for tf_key in ("M5", "M15", "H1"):
            mt5_tf = getattr(mt5, MT5_TIMEFRAMES[tf_key], None)
            if mt5_tf is None:
                mtf[tf_key] = "FLAT"
                continue
            rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 1, 60)
            if rates is None or len(rates) < 25:
                mtf[tf_key] = "FLAT"
                continue
            df = _rates_to_df(rates)
            enr = compute_indicators(df, params)
            mtf[tf_key] = "BULL" if int(enr.iloc[-1]["st_trend"]) == 1 else "BEAR"
        return mtf

    def get_chart_payload(
        self,
        symbol: str,
        timeframe: str,
        bars: int,
        params: SignalParams,
    ) -> dict[str, Any]:
        tf_key = timeframe.upper()
        if tf_key not in MT5_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe: {timeframe}")

        with self._lock:
            mt5 = self._ensure_connected_locked()
            mt5.symbol_select(symbol, True)
            mt5_tf = getattr(mt5, MT5_TIMEFRAMES[tf_key])

            closed_rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 1, bars)
            live_rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 0, 1)
            tick = mt5.symbol_info_tick(symbol)
            acct_info = mt5.account_info()
            mtf = self._mtf_trends_locked(mt5, symbol, params)

            if closed_rates is None or len(closed_rates) == 0:
                raise RuntimeError(f"No bars for {symbol} {tf_key}: {mt5.last_error()}")

        # Deduct real live MT5 bid/ask spread in backtrack calculations
        live_spread = max(0.0, float(tick.ask) - float(tick.bid)) if tick is not None else 0.0
        eff_params = SignalParams(
            strategy=params.strategy,
            use_filters=params.use_filters,
            session_only=params.session_only,
            fast_ema=params.fast_ema,
            slow_ema=params.slow_ema,
            supertrend_mult=params.supertrend_mult,
            spread_cost=live_spread,
        )

        closed_df = _rates_to_df(closed_rates)
        enriched = compute_indicators(closed_df, eff_params)
        summary = backtrack_signals(closed_df, symbol=symbol, timeframe=tf_key, params=eff_params)

        time_by_str = dict(zip(closed_df["time_str"], closed_df["time"].astype(int), strict=False))

        candles = [
            {
                "time": int(row["time"]),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": int(row["tick_volume"]),
            }
            for _, row in closed_df.iterrows()
        ]

        if live_rates is not None and len(live_rates) > 0:
            live_row = live_rates[0]
            live_ts = int(live_row["time"])
            if not candles or live_ts > candles[-1]["time"]:
                candles.append(
                    {
                        "time": live_ts,
                        "open": float(live_row["open"]),
                        "high": float(live_row["high"]),
                        "low": float(live_row["low"]),
                        "close": float(live_row["close"]),
                        "volume": int(live_row["tick_volume"]),
                    }
                )

        ema_fast = [
            {"time": int(row["time"]), "value": float(row["ema_fast"])}
            for _, row in enriched.iterrows()
        ]
        ema_slow = [
            {"time": int(row["time"]), "value": float(row["ema_slow"])}
            for _, row in enriched.iterrows()
        ]
        supertrend = [
            {
                "time": int(row["time"]),
                "value": float(row["supertrend"]),
                "color": "#00e676" if int(row["st_trend"]) == 1 else "#ff5252",
            }
            for _, row in enriched.iterrows()
        ]

        structure = [
            {
                "time": int(row["time"]),
                "label": str(row["structure"]).replace("BULL_", "").replace("BEAR_", ""),
                "side": "BULL" if str(row["structure"]).startswith("BULL_") else "BEAR",
            }
            for _, row in enriched.iterrows()
            if str(row["structure"])
        ]

        signals = [
            {
                "time": int(time_by_str.get(tr.signal.timestamp, candles[-1]["time"])),
                "timestamp": tr.signal.timestamp,
                "side": tr.signal.side,
                "strength": tr.signal.strength,
                "confidence": int(tr.signal.confidence),
                "entry": float(tr.signal.entry),
                "sl": float(tr.signal.sl),
                "tp": float(tr.signal.tp),
                "tp1": float(tr.signal.tp1),
                "tp2": float(tr.signal.tp2),
                "tp3": float(tr.signal.tp3),
                "rsi": round(float(tr.signal.rsi), 1),
                "outcome": tr.outcome,
                "exitTime": tr.exit_time,
                "exitPrice": float(tr.exit_price),
                "pnl": float(tr.pnl_price),
            }
            for tr in summary.trades
        ]

        last_row = enriched.iloc[-1]
        trend_bull = int(last_row["st_trend"]) == 1
        conf = int(last_row["confidence"])
        atr_ratio = float(last_row["atr_ratio"])
        hurst_val = float(last_row["hurst"])
        adx_val = float(last_row["adx"])
        market_mode = "TRENDING" if hurst_val > 0.55 else ("RANGING" if hurst_val < 0.45 else "NOISE")
        vol_regime = "HIGH" if atr_ratio >= 1.25 else ("LOW" if atr_ratio <= 0.75 else "NORMAL")
        signal_strength = _classify_signal_strength(trend_bull, summary.latest_signal, conf)

        pf = float(summary.profit_factor)
        pf_clean = round(pf, 2) if math.isfinite(pf) else None

        tick_payload = None
        if tick is not None:
            bid = float(tick.bid)
            ask = float(tick.ask)
            tick_payload = {
                "bid": bid,
                "ask": ask,
                "spread": round(ask - bid, 5),
                "time": int(tick.time),
            }

        account_payload = None
        if acct_info is not None:
            account_payload = {
                "login": int(acct_info.login),
                "server": str(acct_info.server),
                "currency": str(acct_info.currency),
                "balance": float(acct_info.balance),
                "equity": float(acct_info.equity),
                "marginFree": float(acct_info.margin_free),
                "leverage": int(acct_info.leverage),
            }

        return {
            "symbol": symbol,
            "timeframe": tf_key,
            "account": account_payload,
            "tick": tick_payload,
            "candles": candles,
            "emaFast": ema_fast,
            "emaSlow": ema_slow,
            "supertrend": supertrend,
            "structure": structure,
            "signals": signals,
            "regime": {
                "trend": "BULL" if trend_bull else "BEAR",
                "volatility": vol_regime,
                "atrRatio": round(atr_ratio, 2),
                "rsi": round(float(last_row["rsi"]), 1),
                "adx": round(adx_val, 1),
                "hurst": round(hurst_val, 2),
                "marketMode": market_mode,
                "strategy": params.strategy,
                "useFilters": params.use_filters,
                "confidence": conf,
                "signalStrength": signal_strength,
                "mtf": mtf,
            },
            "summary": {
                "barsAnalyzed": summary.bars_analyzed,
                "totalSignals": summary.total_signals,
                "closedTrades": summary.closed_trades,
                "wins": summary.wins,
                "losses": summary.losses,
                "winRatePct": round(summary.win_rate_pct, 1),
                "netPnlPrice": round(summary.net_pnl_price, 5),
                "netPnlPct": round(
                    (summary.net_pnl_price / summary.latest_close * 100.0)
                    if summary.latest_close > 0
                    else 0.0,
                    2,
                ),
                "spreadDeducted": round(live_spread, 5),
                "profitFactor": pf_clean,
                "latestBarTime": summary.latest_bar_time,
                "latestClose": summary.latest_close,
                "latestSignal": summary.latest_signal,
                "latestSl": summary.latest_sl,
                "latestTp": summary.latest_tp,
            },
        }

    def gold_overview(
        self,
        symbol: str,
        timeframes: list[str],
        bars: int,
        params: SignalParams,
    ) -> list[dict[str, Any]]:
        """Scan Gold across multiple timeframes in one MT5 batch."""
        results: list[dict[str, Any]] = []
        with self._lock:
            mt5 = self._ensure_connected_locked()
            mt5.symbol_select(symbol, True)
            tick = mt5.symbol_info_tick(symbol)

            for tf_raw in timeframes:
                tf_key = tf_raw.upper()
                if tf_key not in MT5_TIMEFRAMES:
                    continue
                mt5_tf = getattr(mt5, MT5_TIMEFRAMES[tf_key], None)
                if mt5_tf is None:
                    continue
                try:
                    rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 1, bars)
                    if rates is None or len(rates) < 30:
                        continue
                except Exception:
                    continue

                df = _rates_to_df(rates)
                ov_spread = max(0.0, float(tick.ask) - float(tick.bid)) if tick is not None else 0.0
                ov_params = SignalParams(
                    strategy=params.strategy,
                    use_filters=params.use_filters,
                    session_only=params.session_only,
                    fast_ema=params.fast_ema,
                    slow_ema=params.slow_ema,
                    supertrend_mult=params.supertrend_mult,
                    spread_cost=ov_spread,
                )
                enr = compute_indicators(df, ov_params)
                summary = backtrack_signals(df, symbol=symbol, timeframe=tf_key, params=ov_params)
                last_row = enr.iloc[-1]
                trend_bull = int(last_row["st_trend"]) == 1
                conf = int(last_row["confidence"])
                strength = _classify_signal_strength(trend_bull, summary.latest_signal, conf)
                pf = float(summary.profit_factor)
                pf_clean = round(pf, 2) if math.isfinite(pf) else None
                last_trade = summary.trades[-1] if summary.trades else None

                results.append(
                    {
                        "symbol": symbol,
                        "timeframe": tf_key,
                        "bid": float(tick.bid) if tick is not None else float(last_row["close"]),
                        "ask": float(tick.ask) if tick is not None else float(last_row["close"]),
                        "trend": "BULL" if trend_bull else "BEAR",
                        "signalStrength": strength,
                        "confidence": conf,
                        "rsi": round(float(last_row["rsi"]), 1),
                        "winRatePct": round(summary.win_rate_pct, 1),
                        "profitFactor": pf_clean,
                        "netPnlPrice": round(summary.net_pnl_price, 2),
                        "totalSignals": summary.total_signals,
                        "lastSide": last_trade.signal.side if last_trade else "HOLD",
                    }
                )
        return results


def create_app(
    config: ExnessMT5Config | None = None,
    mt5_module: Any | None = None,
) -> FastAPI:
    """Create the FastAPI app serving live Exness MT5 data, overlays, and scanner."""
    cfg = config if config is not None else ExnessMT5Config.from_env()
    bridge = _MT5LiveBridge(cfg, mt5_module=mt5_module)

    app = FastAPI(title="Exness MT5 Live Signal API", version="0.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        try:
            acct = bridge.get_account()
            return {"status": "ok", "connected": True, "account": acct}
        except Exception as exc:
            return {"status": "degraded", "connected": False, "error": str(exc)}

    @app.get("/api/chart")
    def chart(
        symbol: str = Query("XAUUSDm"),
        timeframe: str = Query("M15"),
        bars: int = Query(300, ge=60, le=2000),
        fast_ema: int = Query(9, ge=2, le=100),
        slow_ema: int = Query(21, ge=5, le=200),
        supertrend_mult: float = Query(2.0, ge=0.5, le=6.0),
        strategy: str = Query("trend"),
        use_filters: bool = Query(False),
        session_only: bool = Query(False),
    ) -> dict[str, Any]:
        params = SignalParams(
            strategy=strategy,
            use_filters=use_filters,
            session_only=session_only,
            fast_ema=fast_ema,
            slow_ema=slow_ema,
            supertrend_mult=supertrend_mult,
        )
        try:
            return bridge.get_chart_payload(
                symbol=symbol,
                timeframe=timeframe,
                bars=bars,
                params=params,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/overview")
    @app.get("/api/gold/overview")
    def market_overview(
        symbol: str = Query("XAUUSDm"),
        timeframes: str = Query("M5,M15,M30,H1,H4"),
        bars: int = Query(250, ge=60, le=1000),
        fast_ema: int = Query(9, ge=2, le=100),
        slow_ema: int = Query(21, ge=5, le=200),
        supertrend_mult: float = Query(2.0, ge=0.5, le=6.0),
        strategy: str = Query("trend"),
        use_filters: bool = Query(False),
        session_only: bool = Query(False),
    ) -> dict[str, Any]:
        tf_list = [t.strip().upper() for t in timeframes.split(",") if t.strip()]
        params = SignalParams(
            strategy=strategy,
            use_filters=use_filters,
            session_only=session_only,
            fast_ema=fast_ema,
            slow_ema=slow_ema,
            supertrend_mult=supertrend_mult,
        )
        try:
            items = bridge.gold_overview(
                symbol=symbol,
                timeframes=tf_list,
                bars=bars,
                params=params,
            )
            return {"symbol": symbol, "items": items}
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/gold/engines")
    def gold_engine_stats() -> dict[str, Any]:
        stats_file = Path("logs") / "backtest_klines" / "gold_engine_stats.json"
        if not stats_file.is_file():
            return {"symbol": "XAUUSDm", "engines": [], "message": "Gold engine stats cache not built yet."}
        try:
            return json.loads(stats_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to read Gold engine stats: {exc}") from exc

    @app.get("/api/bot/status")
    def bot_status() -> dict[str, Any]:
        binance_state_file = Path("logs") / "binance_live_bot.json"
        if binance_state_file.is_file():
            try:
                bdata = json.loads(binance_state_file.read_text(encoding="utf-8"))
                updated_raw = str(bdata.get("updatedAt", ""))
                if updated_raw:
                    age_sec = (datetime.now(tz=timezone.utc) - datetime.fromisoformat(updated_raw)).total_seconds()
                    if age_sec <= 60.0:
                        if isinstance(bdata.get("guardStatus"), dict):
                            eff = read_guards_enabled(
                                bool(bdata["guardStatus"].get("enabled", True)),
                                BOT_CONTROLS_FILE,
                            )
                            bdata["guardStatus"]["enabled"] = eff
                            if not eff:
                                bdata["guardStatus"]["blocked"] = False
                                bdata["guardStatus"]["reason"] = None
                        return bdata
            except Exception:
                pass

        state_file = Path("logs") / "btc_live_bot.json"
        if not state_file.is_file():
            return {"status": "STOPPED", "message": "Live Demo bot is not running."}
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to read bot state: {exc}") from exc

        # Enrich with live MT5 tick, leverage, and open position PnL (zero file lag)
        try:
            sym = str(data.get("symbol", "BTCUSDm"))
            snap = bridge.get_live_snapshot(sym, "M1")
            if snap["tick"] is not None:
                data["bid"] = snap["tick"]["bid"]
                data["ask"] = snap["tick"]["ask"]
            if snap["account"] is not None:
                data["leverage"] = snap["account"]["leverage"]
            data["openPositions"] = snap["openPositions"]
            data["floatingPnlUsd"] = snap["floatingPnlUsd"]
            budget = float(data.get("budgetUsd", 100.0))
            realized = float(data.get("realizedPnlUsd", 0.0))
            floating = float(snap["floatingPnlUsd"])
            total = realized + floating
            data["totalPnlUsd"] = round(total, 4)
            data["totalPnlPct"] = round((total / budget * 100.0) if budget > 0 else 0.0, 2)
            data["realizedPnlPct"] = round((realized / budget * 100.0) if budget > 0 else 0.0, 2)
            data["floatingPnlPct"] = round((floating / budget * 100.0) if budget > 0 else 0.0, 2)
            data["allocatedEquityUsd"] = round(budget + total, 2)
            data["updatedAt"] = datetime.now(tz=timezone.utc).isoformat()
            if snap["tick"] is not None:
                spread_px = float(snap["tick"]["spread"])
                lot = float(data.get("lotSize", 0.01))
                data["spreadUsdPerTrade"] = round(
                    spread_px * lot * (100.0 if "XAU" in sym else 1.0), 4
                )
            hist = bridge.get_trade_history(
                int(data.get("magicNumber", 20260002)),
                budget_usd=budget,
            )
            data["botTrades"] = hist["botTrades"]
            data["allTrades"] = hist["allTrades"]
            data["totalFeesUsd"] = round(sum(float(t.get("feesUsd", 0.0)) for t in hist["botTrades"]), 4)
        except Exception:
            pass
        if isinstance(data.get("guardStatus"), dict):
            eff = read_guards_enabled(bool(data["guardStatus"].get("enabled", True)), BOT_CONTROLS_FILE)
            data["guardStatus"]["enabled"] = eff
            if not eff:
                data["guardStatus"]["blocked"] = False
                data["guardStatus"]["reason"] = None
        return data

    @app.post("/api/bot/guards")
    def set_bot_guards(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        if "enabled" not in payload or not isinstance(payload["enabled"], bool):
            raise HTTPException(status_code=400, detail="Body must include boolean 'enabled'")
        saved = write_guards_enabled(payload["enabled"], BOT_CONTROLS_FILE)
        return {"ok": True, "guardsEnabled": saved["guardsEnabled"], "updatedAt": saved["updatedAt"]}

    @app.websocket("/ws/live")
    async def ws_live(
        websocket: WebSocket,
        symbol: str = "BTCUSDm",
        timeframe: str = "M15",
    ) -> None:
        await websocket.accept()
        try:
            while True:
                snap = await asyncio.to_thread(bridge.get_live_snapshot, symbol, timeframe)
                await websocket.send_json(snap)
                await asyncio.sleep(0.25)
        except WebSocketDisconnect:
            return
        except Exception:
            await websocket.close()

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("exness_mt5.api:app", host="127.0.0.1", port=8000, reload=False)

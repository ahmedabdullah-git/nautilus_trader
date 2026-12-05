"""FastAPI live data, chart overlays, and multi-pair signal scanner for Exness MT5."""

from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from exness_mt5.config import ExnessMT5Config
from exness_mt5.signal_strategy import (
    MT5_TIMEFRAMES,
    SignalParams,
    backtrack_signals,
    compute_indicators,
)


def _rates_to_df(rates: Any) -> pd.DataFrame:
    df = pd.DataFrame(rates)
    df["time_str"] = [
        datetime.fromtimestamp(int(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        for t in df["time"]
    ]
    return df


def _classify_signal_strength(trend_bull: bool, latest_signal: str, confidence: int) -> str:
    if latest_signal == "BUY":
        return "STRONG BUY" if confidence >= 80 else "BUY"
    if latest_signal == "SELL":
        return "STRONG SELL" if confidence >= 80 else "SELL"
    if confidence >= 80:
        return "STRONG BUY" if trend_bull else "STRONG SELL"
    if confidence >= 60:
        return "BUY" if trend_bull else "SELL"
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

        closed_df = _rates_to_df(closed_rates)
        enriched = compute_indicators(closed_df, params)
        summary = backtrack_signals(closed_df, symbol=symbol, timeframe=tf_key, params=params)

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
                enr = compute_indicators(df, params)
                summary = backtrack_signals(df, symbol=symbol, timeframe=tf_key, params=params)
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

    @app.get("/api/bot/status")
    def bot_status() -> dict[str, Any]:
        state_file = Path("logs") / "btc_live_bot.json"
        if not state_file.is_file():
            return {"status": "STOPPED", "message": "Live Demo bot is not running."}
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to read bot state: {exc}") from exc
        return data

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("exness_mt5.api:app", host="127.0.0.1", port=8000, reload=False)

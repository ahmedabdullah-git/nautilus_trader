"""FastAPI live data & signal server bridging Exness MT5 to the Vite web dashboard."""

from __future__ import annotations

import math
import threading
from datetime import datetime, timezone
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

            # Fetch closed bars for non-repainting signals + latest live bar (pos=0)
            closed_rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 1, bars)
            live_rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 0, 1)
            tick = mt5.symbol_info_tick(symbol)
            acct_info = mt5.account_info()

            if closed_rates is None or len(closed_rates) == 0:
                raise RuntimeError(f"No bars for {symbol} {tf_key}: {mt5.last_error()}")

        closed_df = pd.DataFrame(closed_rates)
        closed_df["time_str"] = [
            datetime.fromtimestamp(int(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
            for t in closed_df["time"]
        ]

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

        # Append currently forming live bar if newer than last closed bar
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

        signals = [
            {
                "time": int(time_by_str.get(tr.signal.timestamp, candles[-1]["time"])),
                "timestamp": tr.signal.timestamp,
                "side": tr.signal.side,
                "entry": float(tr.signal.entry),
                "sl": float(tr.signal.sl),
                "tp": float(tr.signal.tp),
                "rsi": round(float(tr.signal.rsi), 1),
                "outcome": tr.outcome,
                "exitTime": tr.exit_time,
                "exitPrice": float(tr.exit_price),
                "pnl": float(tr.pnl_price),
            }
            for tr in summary.trades
        ]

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
            "signals": signals,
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


def create_app(
    config: ExnessMT5Config | None = None,
    mt5_module: Any | None = None,
) -> FastAPI:
    """Create the FastAPI app serving live Exness MT5 data and signals."""
    cfg = config if config is not None else ExnessMT5Config.from_env()
    bridge = _MT5LiveBridge(cfg, mt5_module=mt5_module)

    app = FastAPI(title="Exness MT5 Live Signal API", version="0.1.0")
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
    ) -> dict[str, Any]:
        params = SignalParams(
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

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("exness_mt5.api:app", host="127.0.0.1", port=8001, reload=False)

"""Demo-only live Binance USD-M Futures BTCUSDT trader (10x Isolated, $100 margin, 1:2 RR)."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from exness_mt5.live_trader import (
    ENGINE_SCORE_WEIGHT,
    StrategySlot,
    TF_SCORE_WEIGHT,
    evaluate_signal_candidates,
    format_decision_log_line,
)
from exness_mt5.market_guards import BOT_CONTROLS_FILE, MarketGuardConfig, MarketGuards, write_guards_enabled
from exness_mt5.signal_strategy import SignalParams, compute_indicators


BINANCE_ENV_FILE = Path("exness_mt5") / "binance.env"
BINANCE_STATE_FILE = Path("logs") / "binance_live_bot.json"
BINANCE_EVENTS_FILE = Path("logs") / "binance_live_trades.jsonl"

DEMO_BASE_URLS: dict[str, str] = {
    "DEMO": "https://demo-fapi.binance.com",
    "TESTNET": "https://testnet.binancefuture.com",
}

ALLOWED_DEMO_URLS: frozenset[str] = frozenset(DEMO_BASE_URLS.values())

TF_TO_BINANCE_INTERVAL: dict[str, str] = {
    "M1": "1m",
    "M5": "5m",
    "M15": "15m",
    "M30": "30m",
    "H1": "1h",
    "H4": "4h",
}

TF_SECONDS: dict[str, int] = {"M1": 60, "M5": 300, "M15": 900, "M30": 1800, "H1": 3600, "H4": 14400}

STRATEGY_LABELS: dict[str, str] = {
    "cci_hook": "CCI Hook",
    "alligator_aroon_adx": "Alligator + Aroon + ADX",
    "stoch_pullback": "Stoch Pullback",
    "vwap_pullback": "VWAP Pullback",
}

# Binance serves userTrades oldest-first, at most 1000 rows per request, and only for the 7 days
# after startTime (a longer startTime..endTime span is refused with -4165). Windows stay a day
# short of that so the local clock may differ from the exchange clock without hiding fills.
USER_TRADES_PAGE_LIMIT = 1000
USER_TRADES_WINDOW_MS = 6 * 24 * 3600 * 1000
# Each poll re-reads this much history before the newest known fill, in case one is listed late
USER_TRADES_OVERLAP_MS = 10 * 60 * 1000

SL_BRACKET_ATTEMPTS = 3
SL_BRACKET_RETRY_SECONDS = 0.5

RECV_WINDOW_MS = 10000
# Binance refuses a signed request that reaches it more than recvWindow after its timestamp, so an
# order the exchange still does not know this long after its request failed will never exist
ENTRY_SETTLE_SECONDS = RECV_WINDOW_MS / 1000.0 + 5.0
ENTRY_CANCEL_ATTEMPTS = 3
ENTRY_CANCEL_RETRY_SECONDS = 0.5
ORDER_LIVE_STATUSES = ("NEW", "PARTIALLY_FILLED")
# Binance documents -1006 and -1007 as "execution status unknown". -1000 (unknown error) and -1001
# (internal error) are read the same way: looking an order up costs nothing, and taking a filled
# order for a refused one leaves a position without a stop.
UNKNOWN_OUTCOME_CODES = frozenset({-1000, -1001, -1006, -1007})

# Funding is settled every few hours and the income request is a heavy one (weight 30), so the
# exchange is asked for it this often rather than on every poll
FUNDING_POLL_SECONDS = 600.0
FUNDING_PAGE_LIMIT = 1000
FUNDING_WINDOW_MS = 6 * 24 * 3600 * 1000
# Each poll re-reads this much history before the present, which covers a payment that is listed
# late and a local clock that runs ahead of the exchange's
FUNDING_REREAD_MS = 24 * 3600 * 1000
# Binance keeps income history for three months, so payments older than that cannot be read back
FUNDING_HISTORY_MS = 89 * 24 * 3600 * 1000
# Funding is charged up to 15 seconds off its nominal time: a payment this close to a trade's
# open or close belongs to that trade when no trade was open at the nominal time
FUNDING_MATCH_TOLERANCE_MS = 60 * 1000

# Binance trades the M15 hook and the H4 Alligator. M1 is left out because its stop sits so close
# to the entry that two taker fees average about 79% of the risk per trade, which takes a win rate
# near 60% to break even at 1:2. The M5 Alligator is left out because it lost over 2020-2026 on
# mainnet candles (profit factor 0.90), where the same engine on H4 gained in each of the 7 years.
BINANCE_BTC_SLOTS: tuple[StrategySlot, ...] = (
    StrategySlot(timeframe="M15", strategy="cci_hook", sl_atr_mult=2.0, tp_atr_mult=4.0),
    StrategySlot(timeframe="H4", strategy="alligator_aroon_adx", sl_atr_mult=2.0, tp_atr_mult=4.0),
)


def load_binance_demo_credentials(env_path: Path = BINANCE_ENV_FILE) -> tuple[str, str, str]:
    """Load (base_url, api_key, api_secret) strictly for DEMO/TESTNET endpoints."""
    if not env_path.is_file():
        raise RuntimeError(f"Missing Binance Demo credentials file: {env_path}")
    kv: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        kv[k.strip()] = v.strip()

    env_name = kv.get("BINANCE_ENV", "DEMO").upper()
    if env_name not in DEMO_BASE_URLS:
        raise RuntimeError(
            f"SAFETY BLOCK: BINANCE_ENV={env_name!r} not allowed. Only DEMO or TESTNET permitted."
        )
    api_key = kv.get("BINANCE_API_KEY", "")
    api_secret = kv.get("BINANCE_API_SECRET", "")
    if not api_key or not api_secret:
        raise RuntimeError("BINANCE_API_KEY and BINANCE_API_SECRET must be set in binance.env")
    return DEMO_BASE_URLS[env_name], api_key, api_secret


def round_step(value: float, step: float) -> float:
    if step <= 0:
        return value
    decimals = max(0, -int(math.floor(math.log10(step))))
    floored = math.floor(value / step + 1e-12) * step
    return round(floored, decimals)


def round_tick(price: float, tick: float) -> float:
    if tick <= 0:
        return round(price, 2)
    decimals = max(0, -int(math.floor(math.log10(tick))))
    return round(round(price / tick) * tick, decimals)


def fee_to_risk(price: float, atr: float, sl_atr_mult: float, taker_fee_rate: float) -> float:
    """Worst-case round trip (taker in, taker out at the stop) as a share of the stop distance."""
    return round((2.0 * taker_fee_rate * price) / (sl_atr_mult * atr), 4)


class BinanceRequestError(RuntimeError):
    """An HTTP error reply from the exchange, with its HTTP status and Binance error code (0 if none)."""

    def __init__(self, method: str, path: str, status: int, body: str) -> None:
        super().__init__(f"Binance {method} {path} HTTP {status}: {body}")
        self.status = status
        self.code = 0
        try:
            self.code = int(json.loads(body)["code"])
        except (ValueError, TypeError, KeyError):
            pass


class EntryOutcomeUnknown(RuntimeError):
    """An entry order may be on the exchange in a state the bot does not know."""


def order_was_refused(exc: Exception) -> bool:
    """Tell whether the exchange answered an order request with a refusal, so that no order exists.

    Every other failure leaves the outcome open: after a timeout, a dropped connection, HTTP 408,
    a 5xx reply or one of Binance's "execution status unknown" error codes the exchange may have
    executed the order without the answer arriving.
    """
    return (
        isinstance(exc, BinanceRequestError)
        and 400 <= exc.status < 500
        and exc.status != 408
        and exc.code not in UNKNOWN_OUTCOME_CODES
    )


def order_not_found(exc: Exception) -> bool:
    """Tell whether an order lookup was answered with Binance's 'Order does not exist' (-2013)."""
    return isinstance(exc, BinanceRequestError) and exc.code == -2013


def executed_part(order: dict[str, Any] | None) -> tuple[Decimal, Decimal]:
    """Return the (quantity, average price) an order has executed, both zero for no order or no fill."""
    if order is None:
        return Decimal(0), Decimal(0)
    return Decimal(str(order.get("executedQty") or "0")), Decimal(str(order.get("avgPrice") or "0"))


def entry_order_ids(event: dict[str, Any]) -> list[int]:
    """Return the ids of the orders that opened the trade an ORDER_FILLED event records."""
    ids = event.get("entryOrders") or [event.get("order")]
    return [int(oid) for oid in ids if oid]


class BinanceFuturesDemoClient:
    """Thin signed REST client strictly locked to Binance Futures Demo / Testnet."""

    def __init__(self, base_url: str, api_key: str, api_secret: str) -> None:
        clean_url = base_url.rstrip("/")
        if clean_url not in ALLOWED_DEMO_URLS:
            raise RuntimeError(
                f"SAFETY BLOCK: Refusing non-demo Binance URL {clean_url!r}. "
                f"Allowed: {sorted(ALLOWED_DEMO_URLS)}"
            )
        self.base_url = clean_url
        self.api_key = api_key
        self.api_secret = api_secret
        self._time_offset_ms = 0
        self._last_time_sync = 0.0

    def _sync_time(self, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_time_sync) < 300.0:
            return
        data = self._public_get("/fapi/v1/time")
        srv_ms = int(data["serverTime"])
        local_ms = int(time.time() * 1000)
        self._time_offset_ms = srv_ms - local_ms
        self._last_time_sync = now

    def _public_get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        qs = urlencode(params) if params else ""
        url = f"{self.base_url}{path}" + (f"?{qs}" if qs else "")
        req = Request(url, headers={"User-Agent": "NautilusBinanceDemoBot/1.0"})
        with urlopen(req, timeout=8.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _signed_request(self, method: str, path: str, params: dict[str, Any] | None = None) -> Any:
        self._sync_time()
        payload = dict(params or {})
        payload["timestamp"] = int(time.time() * 1000) + self._time_offset_ms
        payload["recvWindow"] = RECV_WINDOW_MS
        qs = urlencode(payload)
        sig = hmac.new(self.api_secret.encode("utf-8"), qs.encode("utf-8"), hashlib.sha256).hexdigest()
        url = f"{self.base_url}{path}?{qs}&signature={sig}"
        req = Request(
            url,
            method=method,
            headers={
                "X-MBX-APIKEY": self.api_key,
                "User-Agent": "NautilusBinanceDemoBot/1.0",
            },
        )
        try:
            with urlopen(req, timeout=10.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise BinanceRequestError(method, path, exc.code, body) from exc

    def get_exchange_filters(self, symbol: str) -> dict[str, float]:
        info = self._public_get("/fapi/v1/exchangeInfo")
        for sym in info.get("symbols", []):
            if sym.get("symbol") == symbol:
                out = {"tickSize": 0.1, "stepSize": 0.0001, "minQty": 0.0001, "minNotional": 50.0}
                for flt in sym.get("filters", []):
                    ft = flt.get("filterType")
                    if ft == "PRICE_FILTER":
                        out["tickSize"] = float(flt.get("tickSize", 0.1))
                    elif ft == "LOT_SIZE":
                        out["stepSize"] = float(flt.get("stepSize", 0.0001))
                        out["minQty"] = float(flt.get("minQty", 0.0001))
                    elif ft == "MIN_NOTIONAL":
                        out["minNotional"] = float(flt.get("notional", 50.0))
                return out
        return {"tickSize": 0.1, "stepSize": 0.0001, "minQty": 0.0001, "minNotional": 50.0}

    def configure_margin_and_leverage(self, symbol: str, leverage: int, margin_type: str = "ISOLATED") -> None:
        try:
            self._signed_request("POST", "/fapi/v1/marginType", {"symbol": symbol, "marginType": margin_type})
        except RuntimeError as exc:
            # -4046: already set; -4047/-4048/-4067: cannot change while open orders or position exist
            msg = str(exc)
            if not any(code in msg for code in ("-4046", "-4047", "-4048", "-4067")):
                raise
        self._signed_request("POST", "/fapi/v1/leverage", {"symbol": symbol, "leverage": int(leverage)})

    def get_book_ticker(self, symbol: str) -> dict[str, float]:
        data = self._public_get("/fapi/v1/ticker/bookTicker", {"symbol": symbol})
        bid = float(data["bidPrice"])
        ask = float(data["askPrice"])
        return {"bid": bid, "ask": ask, "spread": max(0.0, ask - bid)}

    def get_closed_klines(self, symbol: str, interval: str, limit: int = 260) -> pd.DataFrame:
        raw = self._public_get("/fapi/v1/klines", {"symbol": symbol, "interval": interval, "limit": limit + 1})
        if not raw or len(raw) < 2:
            return pd.DataFrame()
        # Drop currently-forming candle so indicators only read closed candles (zero repainting)
        closed = raw[:-1]
        rows = [
            {
                "time": int(k[0]) // 1000,
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "tick_volume": float(k[5]),
                "time_str": datetime.fromtimestamp(int(k[0]) // 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
            }
            for k in closed
        ]
        return pd.DataFrame(rows)

    def get_account(self) -> dict[str, Any]:
        return self._signed_request("GET", "/fapi/v2/account")

    def get_position(self, symbol: str) -> dict[str, Any] | None:
        rows = self._signed_request("GET", "/fapi/v2/positionRisk", {"symbol": symbol})
        for row in rows:
            if row.get("symbol") == symbol:
                amt = float(row.get("positionAmt", 0.0))
                if abs(amt) > 1e-9:
                    return {
                        "symbol": symbol,
                        "side": "BUY" if amt > 0 else "SELL",
                        "qty": abs(amt),
                        "entryPrice": float(row.get("entryPrice", 0.0)),
                        "markPrice": float(row.get("markPrice", 0.0)),
                        "profitUsd": float(row.get("unRealizedProfit", 0.0)),
                        "leverage": int(float(row.get("leverage", 10))),
                        "isolatedMargin": float(row.get("isolatedMargin", 0.0)),
                        "updateTimeMs": int(row.get("updateTime", 0)),
                    }
        return None

    def get_open_orders(self, symbol: str) -> list[dict[str, Any]]:
        return list(self._signed_request("GET", "/fapi/v1/openOrders", {"symbol": symbol}))

    def cancel_all_open_orders(self, symbol: str) -> None:
        try:
            self._signed_request("DELETE", "/fapi/v1/allOpenOrders", {"symbol": symbol})
        except Exception:
            pass
        try:
            self._signed_request("DELETE", "/fapi/v1/algoOpenOrders", {"symbol": symbol})
        except Exception:
            pass

    def get_user_trades(
        self,
        symbol: str,
        start_time_ms: int,
        end_time_ms: int | None = None,
        limit: int = USER_TRADES_PAGE_LIMIT,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"symbol": symbol, "startTime": start_time_ms, "limit": limit}
        if end_time_ms is not None:
            params["endTime"] = end_time_ms
        return list(self._signed_request("GET", "/fapi/v1/userTrades", params))

    def get_funding_income(
        self,
        symbol: str,
        start_time_ms: int,
        end_time_ms: int | None = None,
        limit: int = FUNDING_PAGE_LIMIT,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"symbol": symbol, "incomeType": "FUNDING_FEE", "startTime": start_time_ms, "limit": limit}
        if end_time_ms is not None:
            params["endTime"] = end_time_ms
        return list(self._signed_request("GET", "/fapi/v1/income", params))

    def place_order(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._signed_request("POST", "/fapi/v1/order", params)

    def place_stop_loss_order(self, symbol: str, close_side: str, stop_price: float, qty: float) -> dict[str, Any]:
        """Place broker-side SL order; falls back to /fapi/v1/algoOrder if Binance requires conditional algo endpoint."""
        try:
            return self._signed_request(
                "POST",
                "/fapi/v1/order",
                {
                    "symbol": symbol,
                    "side": close_side,
                    "type": "STOP_MARKET",
                    "stopPrice": f"{stop_price}",
                    "closePosition": "true",
                    "workingType": "MARK_PRICE",
                },
            )
        except RuntimeError as exc:
            if "-4120" in str(exc):
                return self._signed_request(
                    "POST",
                    "/fapi/v1/algoOrder",
                    {
                        "algoType": "CONDITIONAL",
                        "symbol": symbol,
                        "side": close_side,
                        "type": "STOP_MARKET",
                        "triggerPrice": f"{stop_price}",
                        "quantity": f"{qty}",
                        "reduceOnly": "true",
                        "workingType": "MARK_PRICE",
                    },
                )
            raise

    def get_order(self, symbol: str, order_id: int) -> dict[str, Any]:
        return self._signed_request("GET", "/fapi/v1/order", {"symbol": symbol, "orderId": order_id})

    def get_order_by_client_id(self, symbol: str, client_order_id: str) -> dict[str, Any]:
        return self._signed_request("GET", "/fapi/v1/order", {"symbol": symbol, "origClientOrderId": client_order_id})

    def cancel_order(self, symbol: str, order_id: int) -> dict[str, Any]:
        return self._signed_request("DELETE", "/fapi/v1/order", {"symbol": symbol, "orderId": order_id})


@dataclass(frozen=True)
class BinanceBotConfig:
    """Configuration for the Binance USD-M Futures Demo bot ($100 budget, fixed 0.01 BTC at 10x, 1:2 RR)."""

    symbol: str = "BTCUSDT"
    margin_usd: float = 100.0
    leverage: int = 10
    fixed_qty: float | None = 0.01
    margin_type: str = "ISOLATED"
    max_drawdown_usd: float = 100.0
    poll_seconds: float = 2.0
    weekday_only: bool = True  # Skipping Sat/Sun entries improved both the 12-month and the 4-year backtest
    min_confidence: int = 70
    m15_boss_adx_min: float = 20.0
    require_m15_consensus_for_ltf: bool = True
    require_htf_macro_gate: bool = True
    ltf_loss_cooldown_minutes: int = 90
    exit_on_m15_ema200_breach: bool = True
    # Rule 4c judges a trade on the M15 chart. A trade entered on one of these timeframes is left
    # to its stop and target: on 2020-2026 candles the H4 slot lost with the rule and gained without it.
    trend_exit_exempt_timeframes: tuple[str, ...] = ("H4",)
    # Share of the quantity that an entry on a timeframe trades (1.0 when not listed). An H4 stop
    # sits about five times as far from the entry as an M15 stop, so the H4 slot trades less.
    qty_scale_by_timeframe: tuple[tuple[str, float], ...] = (("H4", 0.3),)
    # A signal is only acted on this soon after its bar closed. After a restart the latest closed
    # bar can be hours old, and the price is no longer the one the signal fired at.
    max_signal_age_seconds: float = 120.0
    prefer_maker_entry: bool = True
    maker_wait_seconds: float = 2.5
    # A signal is skipped when a round trip at the taker rate would cost more than this share of
    # its stop distance (None turns the cap off)
    max_fee_to_risk: float | None = 0.25
    # Mainnet USD-M taker rate at the base fee tier, which the cap was backtested with (the demo
    # venue charges 0.04%)
    taker_fee_rate: float = 0.0005
    slots: tuple[StrategySlot, ...] = BINANCE_BTC_SLOTS
    guards: MarketGuardConfig = MarketGuardConfig(max_spread_price=25.0)


class BinanceDemoLiveTrader:
    """Executes POLICY_D_MACRO + Rule 4c + Market Guards on Binance USD-M Futures Demo."""

    def __init__(
        self,
        client: BinanceFuturesDemoClient,
        bot_config: BinanceBotConfig | None = None,
        state_path: Path = BINANCE_STATE_FILE,
        events_path: Path = BINANCE_EVENTS_FILE,
        market_guards: MarketGuards | None = None,
    ) -> None:
        self.client = client
        self.bot_config = bot_config if bot_config is not None else BinanceBotConfig()
        self.state_path = state_path
        self.events_path = events_path
        self.market_guards = (
            market_guards
            if market_guards is not None
            else MarketGuards(self.bot_config.symbol, self.bot_config.guards)
        )
        self.started_at_iso = datetime.now(tz=timezone.utc).isoformat()
        self.started_at_ms = int(time.time() * 1000)
        self.recent_events: list[dict[str, Any]] = []
        self.recent_decisions: list[dict[str, Any]] = []
        self.slot_snapshots: dict[str, dict[str, Any]] = {}
        self.active_trade_meta: dict[str, Any] | None = None
        # An entry whose orders have gone out but whose fill is not yet bracketed and recorded
        self.pending_entry: dict[str, Any] | None = None
        if self.state_path.is_file():
            try:
                prev = json.loads(self.state_path.read_text(encoding="utf-8"))
                prev_iso = prev.get("startedAt")
                if isinstance(prev_iso, str) and prev_iso:
                    self.started_at_iso = prev_iso
                    self.started_at_ms = int(datetime.fromisoformat(prev_iso).timestamp() * 1000)
                if isinstance(prev.get("recentEvents"), list):
                    self.recent_events = prev["recentEvents"][-25:]
                if isinstance(prev.get("recentDecisions"), list):
                    self.recent_decisions = list(reversed(prev["recentDecisions"]))[-30:]
                if isinstance(prev.get("activeTradeMeta"), dict):
                    self.active_trade_meta = prev["activeTradeMeta"]
                if isinstance(prev.get("pendingEntry"), dict):
                    self.pending_entry = prev["pendingEntry"]
                    # Which of its orders went out is not known after a restart, and one may still
                    # be on its way: look both up, and rule neither out before a full window from now
                    for sent_key in ("makerSentTs", "marketSentTs"):
                        self.pending_entry[sent_key] = time.time()
            except Exception:
                pass

        self.filters: dict[str, float] = {
            "tickSize": 0.1,
            "stepSize": 0.0001,
            "minQty": 0.0001,
            "minNotional": 50.0,
        }
        self.last_bar_time: dict[str, int] = {}
        self.halted_reason: str | None = None
        self._last_guard_reason: str | None = None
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
        self._htf_cache_bar_ts: tuple[int, int] | None = None
        self._htf_cache_macro: dict[str, Any] = {
            "side": "ANY",
            "h1Bias": "NEUTRAL",
            "h4Bias": "NEUTRAL",
        }
        self._kline_cache: dict[str, tuple[float, int, pd.DataFrame]] = {}
        self._fills: dict[int, dict[str, Any]] = {}
        self._fills_cursor_ms = self.started_at_ms - 60000
        self._funding: dict[int, dict[str, Any]] = {}
        self._funding_cursor_ms = self.started_at_ms - 60000
        self._funding_next_poll = 0.0
        self._funding_warned = False
        self._entry_labels = self._load_entry_labels()

    def _load_entry_labels(self) -> dict[int, tuple[str, str]]:
        """Map each entry order id in the event log to the timeframe and strategy that sent it.

        The log is the one lasting record of which slot opened a trade: a trade can stay open for
        days, long after its entry has left the short list of recent events.
        """
        labels: dict[int, tuple[str, str]] = {}
        if not self.events_path.is_file():
            return labels
        with self.events_path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"ORDER_FILLED"' not in line:
                    continue
                try:
                    event = json.loads(line)
                    for oid in entry_order_ids(event):
                        labels[oid] = (str(event.get("timeframe", "")), str(event.get("strategy", "")))
                except (ValueError, TypeError, AttributeError):
                    continue
        return labels

    def connect(self) -> None:
        self.filters = self.client.get_exchange_filters(self.bot_config.symbol)
        self.client.configure_margin_and_leverage(
            self.bot_config.symbol,
            self.bot_config.leverage,
            self.bot_config.margin_type,
        )

    def _log_event(self, event: dict[str, Any]) -> None:
        record = {"ts": datetime.now(tz=timezone.utc).isoformat(), **event}
        self.recent_events.append(record)
        self.recent_events = self.recent_events[-30:]
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def _get_klines_cached(self, tf: str, limit: int = 260, ttl_sec: float = 8.0) -> pd.DataFrame:
        now = time.time()
        cached = self._kline_cache.get(tf)
        # A cached frame only answers requests it is long enough for: a short frame must never
        # stand in for the history the M15 consensus and the slot engines need
        if cached is not None and (now - cached[0]) < ttl_sec and cached[1] >= limit:
            df = cached[2]
            return df if len(df) <= limit else df.tail(limit).reset_index(drop=True)
        df = self.client.get_closed_klines(self.bot_config.symbol, TF_TO_BINANCE_INTERVAL[tf], limit=limit)
        if not df.empty:
            self._kline_cache[tf] = (now, limit, df)
        return df

    def _sized_qty(self, price: float, timeframe: str = "") -> tuple[float, float]:
        """Return the (quantity, notional) an entry on `timeframe` is sized at, before the exchange minimums."""
        scale = dict(self.bot_config.qty_scale_by_timeframe).get(timeframe, 1.0)
        if self.bot_config.fixed_qty is not None:
            qty = round_step(self.bot_config.fixed_qty * scale, self.filters["stepSize"])
            return qty, qty * price
        notional = self.bot_config.margin_usd * self.bot_config.leverage * scale
        return round_step(notional / price, self.filters["stepSize"]), notional

    def compute_order_qty(self, price: float, timeframe: str = "") -> float:
        if price <= 0:
            raise ValueError(f"Invalid price {price}")
        qty, notional = self._sized_qty(price, timeframe)
        if notional < self.filters["minNotional"]:
            raise ValueError(f"Order notional ${notional:.2f} < minNotional ${self.filters['minNotional']:.2f}")
        if qty < self.filters["minQty"]:
            raise ValueError(f"Computed qty {qty} < minQty {self.filters['minQty']}")
        return qty

    def _get_m15_consensus(self) -> dict[str, Any]:
        df = self._get_klines_cached("M15", limit=260, ttl_sec=15.0)
        if df.empty or len(df) < 85:
            return self._m15_cache_consensus
        latest_ts = int(df["time"].iloc[-1])
        if self._m15_cache_bar_ts == latest_ts:
            return self._m15_cache_consensus
        enr = compute_indicators(df, SignalParams(strategy="cci_hook"))
        last = enr.iloc[-1]
        close = float(last["close"])
        ema50 = float(last["ema_50"])
        ema200 = float(last["ema_200"])
        st = int(last["st_trend"])
        adx = round(float(last["adx"]), 1)
        ema_bias = (
            "BUY"
            if (ema50 > ema200 and close > ema200)
            else ("SELL" if (ema50 < ema200 and close < ema200) else "NEUTRAL")
        )
        st_bias = "BUY" if st == 1 else ("SELL" if st == -1 else "NEUTRAL")
        side = ema_bias if (ema_bias in ("BUY", "SELL") and ema_bias == st_bias and adx >= self.bot_config.m15_boss_adx_min) else "NEUTRAL"
        self._m15_cache_bar_ts = latest_ts
        self._m15_cache_consensus = {
            "side": side,
            "adx": adx,
            "emaBias": ema_bias,
            "stTrend": st_bias,
            "close": round(close, 2),
            "ema200": round(ema200, 2),
            "barCloseTs": latest_ts + 900,
        }
        return self._m15_cache_consensus

    def _get_htf_macro_bias(self) -> dict[str, Any]:
        h1_df = self._get_klines_cached("H1", limit=260, ttl_sec=60.0)
        if h1_df.empty or len(h1_df) < 85:
            return self._htf_cache_macro
        h4_df = self._get_klines_cached("H4", limit=260, ttl_sec=120.0)
        if h4_df.empty or len(h4_df) < 85:
            return self._htf_cache_macro
        # Keyed on both frames: an H4 slot refreshes the shared H4 frame on its own schedule, so
        # a new H4 bar can arrive without a new H1 bar
        latest_bars = (int(h1_df["time"].iloc[-1]), int(h4_df["time"].iloc[-1]))
        if self._htf_cache_bar_ts == latest_bars:
            return self._htf_cache_macro

        def _ema_close(frame: pd.DataFrame) -> tuple[float, float, float]:
            c = frame["close"].astype(float)
            return (
                float(c.iloc[-1]),
                float(c.ewm(span=50, adjust=False).mean().iloc[-1]),
                float(c.ewm(span=200, adjust=False).mean().iloc[-1]),
            )

        h1_c, h1_e50, h1_e200 = _ema_close(h1_df)
        h4_c, _h4_e50, h4_e200 = _ema_close(h4_df)
        h1_bias = "BUY" if (h1_e50 > h1_e200 and h1_c > h1_e200) else ("SELL" if (h1_e50 < h1_e200 and h1_c < h1_e200) else "NEUTRAL")
        h4_bias = "BUY" if h4_c > h4_e200 else ("SELL" if h4_c < h4_e200 else "NEUTRAL")
        side = h1_bias if (h1_bias in ("BUY", "SELL") and h1_bias == h4_bias) else "NEUTRAL"
        self._htf_cache_bar_ts = latest_bars
        self._htf_cache_macro = {"side": side, "h1Bias": h1_bias, "h4Bias": h4_bias}
        return self._htf_cache_macro

    def _latest_bar_atr_ratio(self) -> float | None:
        df = self._get_klines_cached("M5", limit=260, ttl_sec=10.0)
        if df.empty or len(df) < 16:
            return None
        sub = df.tail(25)
        high = sub["high"].astype(float)
        low = sub["low"].astype(float)
        close = sub["close"].astype(float)
        prev_close = close.shift(1)
        tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
        prior_atr = float(tr.iloc[:-1].ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])
        if prior_atr <= 0:
            return None
        return float(high.iloc[-1] - low.iloc[-1]) / prior_atr

    def _evaluate_slot(self, slot: StrategySlot) -> dict[str, Any] | None:
        ttl = 4.0 if slot.timeframe == "M1" else (10.0 if slot.timeframe == "M5" else 15.0)
        df = self._get_klines_cached(slot.timeframe, limit=slot.bars, ttl_sec=ttl)
        if df.empty or len(df) < 85:
            return None
        latest_ts = int(df["time"].iloc[-1])
        slot_key = f"{slot.timeframe}:{slot.strategy}"
        if self.last_bar_time.get(slot_key) == latest_ts:
            return None
        self.last_bar_time[slot_key] = latest_ts

        params = SignalParams(strategy=slot.strategy, sl_atr_mult=slot.sl_atr_mult, tp1_atr_mult=slot.tp_atr_mult)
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
            "barCloseTs": latest_ts + TF_SECONDS[slot.timeframe],
            "atr": atr,
            "slMult": slot.sl_atr_mult,
            "tpMult": slot.tp_atr_mult,
            "rsi": round(float(last["rsi"]), 1),
            "confidence": int(last["confidence"]),
            "feeToRisk": fee_to_risk(float(last["close"]), atr, slot.sl_atr_mult, self.bot_config.taker_fee_rate),
        }

    def _select_best_signal(
        self,
        candidates: list[dict[str, Any]],
        m15_consensus: dict[str, Any],
        ltf_in_cooldown: bool,
        htf_macro: dict[str, Any],
    ) -> dict[str, Any] | None:
        best, _ = evaluate_signal_candidates(
            candidates,
            min_confidence=self.bot_config.min_confidence,
            m15_consensus=m15_consensus,
            ltf_in_cooldown=ltf_in_cooldown,
            htf_macro=htf_macro,
            require_htf_macro_gate=self.bot_config.require_htf_macro_gate,
            require_m15_consensus_for_ltf=self.bot_config.require_m15_consensus_for_ltf,
            max_fee_to_risk=self.bot_config.max_fee_to_risk,
        )
        return best

    def _place_entry_and_brackets(self, signal_info: dict[str, Any], tick: dict[str, float]) -> dict[str, Any] | None:
        """Enter on a signal and bracket the fill. Returns the fill record, or None when nothing filled."""
        sym = self.bot_config.symbol
        side = signal_info["side"]
        entry_ref = tick["bid"] if side == "BUY" else tick["ask"]
        qty = self.compute_order_qty(entry_ref, str(signal_info["timeframe"]))
        stamp = int(time.time() * 1000)

        # Written down before an order goes out: if a reply is lost, the orders can still be found
        # under these ids and their fill bracketed, in this run or after a restart
        pending: dict[str, Any] = {
            "signal": dict(signal_info),
            "qty": qty,
            "makerClientOrderId": f"nbot-{stamp}-m" if self.bot_config.prefer_maker_entry else None,
            "marketClientOrderId": f"nbot-{stamp}-t",
            "makerSentTs": None,
            "marketSentTs": None,
            "createdTs": time.time(),
        }
        self.pending_entry = pending
        self._store_pending_entry()
        try:
            maker, market = self._send_entry_orders(pending, side, qty, tick)
        except Exception as exc:
            if order_was_refused(exc):
                # The exchange turned the entry down with nothing executed: there is nothing to settle
                self.pending_entry = None
                raise
            self._log_event({"event": "ENTRY_UNCONFIRMED", "error": str(exc), **signal_info})
            record = self._reconcile_pending_entry()
            if self.pending_entry is not None:
                raise
            return record

        maker_qty, maker_px = executed_part(maker)
        market_qty, market_px = executed_part(market)
        filled_qty = maker_qty + market_qty
        exec_qty = float(filled_qty)
        avg_px = float((maker_qty * maker_px + market_qty * market_px) / filled_qty) if filled_qty > 0 else 0.0
        market_unreported = market is not None and (market_qty <= 0 or market_px <= 0)
        if avg_px <= 0 or exec_qty <= 0 or market_unreported:
            # No fill details in the reply: read the real entry from the position rather than
            # anchoring SL/TP to the quote sampled before the order went out
            try:
                live_pos = self.client.get_position(sym)
            except Exception:
                live_pos = None
            if live_pos is not None and live_pos["side"] == side:
                avg_px = float(live_pos["entryPrice"])
                exec_qty = float(live_pos["qty"])
            elif market_unreported:
                # The MARKET order's share is not known: assume the quantity sent was filled
                exec_qty = 0.0
        if avg_px <= 0:
            avg_px = tick["ask"] if side == "BUY" else tick["bid"]
        if exec_qty <= 0:
            exec_qty = qty

        entry_orders: list[tuple[str, dict[str, Any]]] = []
        if maker is not None and maker_qty > 0:
            entry_orders.append(("MAKER_LIMIT", maker))
        if market is not None:
            entry_orders.append(("MARKET", market))
        return self._bracket_and_record_entry(
            signal_info,
            avg_px,
            exec_qty,
            [int(order.get("orderId", 0)) for _, order in entry_orders],
            "+".join(mode for mode, _ in entry_orders),
        )

    def _send_entry_orders(
        self,
        pending: dict[str, Any],
        side: str,
        qty: float,
        tick: dict[str, float],
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Send the maker-first entry and return the final (maker, market) orders, None for one not placed.

        Raises `EntryOutcomeUnknown` whenever an order may be on the exchange in a state the bot
        does not know, and the exchange's own error when it refused the entry with nothing executed.
        """
        sym = self.bot_config.symbol
        maker: dict[str, Any] | None = None

        # 1) Try Post-Only Maker limit entry first (0.02% fee instead of 0.05% taker)
        if pending["makerClientOrderId"] is not None:
            limit_px = round_tick(tick["bid"] if side == "BUY" else tick["ask"], self.filters["tickSize"])
            pending["makerSentTs"] = time.time()
            try:
                maker = self.client.place_order(
                    {
                        "symbol": sym,
                        "side": side,
                        "type": "LIMIT",
                        "timeInForce": "GTX",
                        "quantity": f"{qty}",
                        "price": f"{limit_px}",
                        "newClientOrderId": pending["makerClientOrderId"],
                    }
                )
            except Exception as exc:
                if not order_was_refused(exc):
                    # The request can still reach the exchange for a receive window from now
                    pending["makerSentTs"] = time.time()
                    raise EntryOutcomeUnknown(
                        f"Maker entry order {pending['makerClientOrderId']} may be on the exchange: {exc}"
                    ) from exc
                # Refused, as a post-only order is when its price would cross the book
                pending["makerSentTs"] = None
            if maker is not None:
                maker = self._await_maker_fill(maker)
        maker_qty, _ = executed_part(maker)

        # 2) MARKET order for whatever the maker order left unfilled. After a partial maker fill the
        #    rest is only sent when it is an order the exchange accepts on its own.
        remaining = round_step(float(Decimal(str(qty)) - maker_qty), self.filters["stepSize"])
        quote = tick["ask"] if side == "BUY" else tick["bid"]
        market: dict[str, Any] | None = None
        if maker_qty == 0 or (remaining >= self.filters["minQty"] and remaining * quote >= self.filters["minNotional"]):
            pending["marketSentTs"] = time.time()
            try:
                market = self.client.place_order(
                    {
                        "symbol": sym,
                        "side": side,
                        "type": "MARKET",
                        "quantity": f"{remaining}",
                        # The default ACK reply carries no fill price; RESULT returns the executed order
                        "newOrderRespType": "RESULT",
                        "newClientOrderId": pending["marketClientOrderId"],
                    }
                )
            except Exception as exc:
                if not order_was_refused(exc):
                    pending["marketSentTs"] = time.time()
                    raise EntryOutcomeUnknown(
                        f"Market entry order {pending['marketClientOrderId']} may be on the exchange: {exc}"
                    ) from exc
                pending["marketSentTs"] = None
                if maker_qty == 0:
                    raise
                # The part the maker order filled stands as the entry
                self._log_event({"event": "ENTRY_TOPUP_WARN", "error": str(exc), "filledQty": float(maker_qty)})
        return maker, market

    def _await_maker_fill(self, order: dict[str, Any]) -> dict[str, Any]:
        """Give a resting maker entry its window to fill, then take it off the book. Returns its final state."""
        sym = self.bot_config.symbol
        oid = int(order["orderId"])
        deadline = time.time() + self.bot_config.maker_wait_seconds
        while time.time() < deadline:
            try:
                state = self.client.get_order(sym, oid)
            except Exception:
                # A missed poll is not an answer: the order is settled below whatever its state
                state = None
            if state is not None and state.get("status") not in ORDER_LIVE_STATUSES:
                return state
            time.sleep(0.4)
        return self._settle_entry_order(oid)

    def _settle_entry_order(self, order_id: int) -> dict[str, Any]:
        """Take an entry order off the book and return its final state, with whatever it executed.

        Raises `EntryOutcomeUnknown` when the order cannot be shown to be off the book: no other
        entry order may go out while this one can still fill.
        """
        sym = self.bot_config.symbol
        error: Exception | None = None
        for attempt in range(ENTRY_CANCEL_ATTEMPTS):
            try:
                canceled = self.client.cancel_order(sym, order_id)
                # A reply that shows the order cancelled with nothing executed needs no second look
                if canceled.get("status") == "CANCELED" and canceled.get("executedQty") is not None and executed_part(canceled)[0] == 0:
                    return canceled
            except Exception as exc:
                # Refused once the order has filled or expired, or the reply was lost: the read below tells
                error = exc
            try:
                state = self.client.get_order(sym, order_id)
                if state.get("status") not in ORDER_LIVE_STATUSES:
                    return state
            except Exception as exc:
                error = exc
            if attempt + 1 < ENTRY_CANCEL_ATTEMPTS:
                time.sleep(ENTRY_CANCEL_RETRY_SECONDS)
        raise EntryOutcomeUnknown(f"Entry order {order_id} could not be confirmed off the book: {error}") from error

    def _reconcile_pending_entry(self) -> dict[str, Any] | None:
        """Settle an entry whose orders were left in an unknown state.

        Orders still resting are taken off the book, and whatever executed is bracketed and recorded
        like any other entry. Returns that fill record, or None. The entry stays pending while the
        exchange cannot yet rule an order out, and no new entry is taken until it is settled.
        """
        pending = self.pending_entry
        if pending is None:
            return None
        sym = self.bot_config.symbol
        signal_info = dict(pending["signal"])
        executed: list[tuple[str, int]] = []
        for leg, mode in (("maker", "MAKER_LIMIT"), ("market", "MARKET")):
            client_order_id = pending.get(f"{leg}ClientOrderId")
            sent_ts = pending.get(f"{leg}SentTs")
            if client_order_id is None or sent_ts is None:
                continue  # never sent, or refused by the exchange
            try:
                state = self.client.get_order_by_client_id(sym, str(client_order_id))
            except BinanceRequestError as exc:
                if not order_not_found(exc):
                    raise
                if time.time() - float(sent_ts) < ENTRY_SETTLE_SECONDS:
                    return None  # the request may still reach the exchange: too early to rule the order out
                continue
            if state.get("status") in ORDER_LIVE_STATUSES:
                state = self._settle_entry_order(int(state["orderId"]))
            if executed_part(state)[0] > 0:
                executed.append((mode, int(state["orderId"])))

        order_ids = [oid for _, oid in executed]
        if not executed:
            self._log_event({"event": "ENTRY_NOT_FILLED", "reason": "No entry order executed", **signal_info})
            self.pending_entry = None
            return None
        pos = self.client.get_position(sym)
        if pos is None or pos["side"] != signal_info["side"]:
            if pos is None:
                # A bracket left by an interrupted attempt has nothing to protect any more, and must
                # not be on the book when a later position is opened
                self.client.cancel_all_open_orders(sym)
            reason = "The position its orders opened is no longer open"
            self._log_event({"event": "ENTRY_ALREADY_CLOSED", "reason": reason, "entryOrders": order_ids, **signal_info})
            self.pending_entry = None
            return None
        # Anything left of an earlier attempt to bracket this fill goes before the brackets are attached
        self.client.cancel_all_open_orders(sym)
        return self._bracket_and_record_entry(
            signal_info,
            float(pos["entryPrice"]),
            float(pos["qty"]),
            order_ids,
            "+".join(mode for mode, _ in executed),
            recovered=True,
        )

    def _store_pending_entry(self) -> None:
        """Put the pending entry into the state file at once, so that a restart can still settle it."""
        state: Any = None
        if self.state_path.is_file():
            try:
                state = json.loads(self.state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                state = None
        if not isinstance(state, dict):
            state = {}
        state["pendingEntry"] = self.pending_entry
        state["activeTradeMeta"] = self.active_trade_meta
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def _bracket_and_record_entry(
        self,
        signal_info: dict[str, Any],
        avg_px: float,
        exec_qty: float,
        order_ids: list[int],
        order_mode: str,
        recovered: bool = False,
    ) -> dict[str, Any]:
        """Attach the stop and the target to a filled entry and record the trade."""
        sym = self.bot_config.symbol
        side = signal_info["side"]
        close_side = "SELL" if side == "BUY" else "BUY"
        tick_sz = self.filters["tickSize"]
        atr = float(signal_info["atr"])
        sl_px = round_tick(avg_px - float(signal_info["slMult"]) * atr if side == "BUY" else avg_px + float(signal_info["slMult"]) * atr, tick_sz)
        tp_px = round_tick(avg_px + float(signal_info["tpMult"]) * atr if side == "BUY" else avg_px - float(signal_info["tpMult"]) * atr, tick_sz)

        # Record the trade before attaching brackets so the local SL/TP failsafe covers it from here on
        self.active_trade_meta = {
            "orderId": order_ids[0],
            "entryOrderIds": order_ids,
            "timeframe": signal_info["timeframe"],
            "strategy": signal_info["strategy"],
            "side": side,
            "entryPrice": avg_px,
            "sl": sl_px,
            "tp": tp_px,
            "qty": exec_qty,
            "openTs": int(time.time()),
            "orderMode": order_mode,
            "slBracket": False,
        }
        self.pending_entry = None
        for oid in order_ids:
            if oid:
                self._entry_labels[oid] = (str(signal_info["timeframe"]), str(signal_info["strategy"]))

        # 3) Attach broker-side Reduce-Only Maker Limit TP + Mark-Price SL
        tp_ok = False
        try:
            self.client.place_order(
                {
                    "symbol": sym,
                    "side": close_side,
                    "type": "LIMIT",
                    "timeInForce": "GTC",
                    "reduceOnly": "true",
                    "quantity": f"{exec_qty}",
                    "price": f"{tp_px}",
                }
            )
            tp_ok = True
        except Exception as exc:
            self._log_event({"event": "BRACKET_TP_WARN", "error": str(exc)})

        sl_ok = False
        sl_error = ""
        for attempt in range(SL_BRACKET_ATTEMPTS):
            try:
                self.client.place_stop_loss_order(sym, close_side, sl_px, exec_qty)
                sl_ok = True
                break
            except Exception as exc:
                sl_error = str(exc)
                if attempt + 1 < SL_BRACKET_ATTEMPTS:
                    time.sleep(SL_BRACKET_RETRY_SECONDS)
        self.active_trade_meta["slBracket"] = sl_ok
        if not sl_ok:
            self._log_event({"event": "BRACKET_SL_WARN", "error": sl_error, "attempts": SL_BRACKET_ATTEMPTS})

        payload = {
            "event": "ORDER_FILLED",
            "venue": "BINANCE_DEMO",
            "order": order_ids[0],
            "entryOrders": order_ids,
            "recovered": recovered,
            "orderMode": order_mode,
            "price": avg_px,
            "qty": exec_qty,
            "notionalUsd": round(avg_px * exec_qty, 2),
            "sl": sl_px,
            "tp": tp_px,
            "tpBracket": tp_ok,
            "slBracket": sl_ok,
            **signal_info,
        }
        self._log_event(payload)

        if not sl_ok:
            # Never hold a position guarded only by this poll loop: it stops during outages
            self._close_position_now(
                {"side": side, "qty": exec_qty, "markPrice": avg_px},
                "NO_STOP_EXIT",
                "bn-no-sl-flatten",
            )
        return payload

    def _close_position_now(self, pos: dict[str, Any], event_name: str, reason: str, extra: dict[str, Any] | None = None) -> None:
        sym = self.bot_config.symbol
        close_side = "SELL" if pos["side"] == "BUY" else "BUY"
        self.client.cancel_all_open_orders(sym)
        res = self.client.place_order(
            {
                "symbol": sym,
                "side": close_side,
                "type": "MARKET",
                "reduceOnly": "true",
                "quantity": f"{pos['qty']}",
            }
        )
        payload: dict[str, Any] = {
            "event": event_name,
            "reason": reason,
            "order": int(res.get("orderId", 0)),
            "side": pos["side"],
            "qty": pos["qty"],
            "price": float(res.get("avgPrice") or pos["markPrice"]),
        }
        if extra:
            payload.update(extra)
        self._log_event(payload)
        self.active_trade_meta = None

    def _sync_fills(self) -> list[dict[str, Any]]:
        """Pull fills not yet in the local ledger and return every fill since the bot started.

        History is walked forward in windows, each paged until it is exhausted; later polls
        only re-read the recent past.
        """
        now_ms = int(time.time() * 1000)
        start = self._fills_cursor_ms
        newest_ms = 0
        while True:
            end = start + USER_TRADES_WINDOW_MS
            final = end >= now_ms
            # The final request carries no endTime: Binance then serves up to startTime + 7 days,
            # which reaches the newest fill even when the local clock runs behind the exchange
            page = self.client.get_user_trades(
                self.bot_config.symbol,
                start,
                None if final else end,
                USER_TRADES_PAGE_LIMIT,
            )
            for fill in page:
                self._fills[int(fill["id"])] = fill
                newest_ms = max(newest_ms, int(fill["time"]))
            if len(page) >= USER_TRADES_PAGE_LIMIT:
                # Truncated page: resume from its last fill (ids absorb the re-read rows)
                last_ms = max(int(fill["time"]) for fill in page)
                start = last_ms if last_ms > start else start + 1
                continue
            if final:
                break
            start = end
        # Both bounds trail the exchange clock: fills carry exchange timestamps, and a full
        # window back from local time stays in the past unless the local clock is days ahead
        self._fills_cursor_ms = max(
            self._fills_cursor_ms,
            newest_ms - USER_TRADES_OVERLAP_MS,
            now_ms - USER_TRADES_WINDOW_MS,
        )
        return list(self._fills.values())

    def _sync_funding(self) -> list[dict[str, Any]]:
        """Return every funding payment since the bot started, oldest first.

        The exchange is asked for new payments at most once per `FUNDING_POLL_SECONDS`. Funding is
        not what keeps a position safe, so a failed request does not fail the poll: the payments
        known so far stand and the request is repeated at the next interval.
        """
        now = time.time()
        if now >= self._funding_next_poll:
            self._funding_next_poll = now + FUNDING_POLL_SECONDS
            try:
                self._pull_funding(int(now * 1000))
                self._funding_warned = False
            except Exception as exc:
                if not self._funding_warned:
                    self._funding_warned = True
                    self._log_event({"event": "FUNDING_SYNC_WARN", "error": str(exc)})
        return sorted(self._funding.values(), key=lambda row: int(row["time"]))

    def _pull_funding(self, now_ms: int) -> None:
        """Walk the funding history forward from the cursor, as `_sync_fills` does for fills."""
        start = max(self._funding_cursor_ms, now_ms - FUNDING_HISTORY_MS)
        while True:
            end = start + FUNDING_WINDOW_MS
            final = end >= now_ms
            page = self.client.get_funding_income(
                self.bot_config.symbol,
                start,
                None if final else end,
                FUNDING_PAGE_LIMIT,
            )
            for row in page:
                self._funding[int(row["tranId"])] = row
            if len(page) >= FUNDING_PAGE_LIMIT:
                last_ms = max(int(row["time"]) for row in page)
                start = last_ms if last_ms > start else start + 1
                continue
            if final:
                break
            start = end
        self._funding_cursor_ms = max(self._funding_cursor_ms, now_ms - FUNDING_REREAD_MS)

    def _aggregate_closed_trades(
        self,
        user_trades: list[dict[str, Any]],
        funding: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], float, float, float]:
        """Rebuild round trips from fills so each closed trade carries its commissions and its funding.

        Returns (closed rows newest first, realized PnL net of every commission and funding payment,
        total commission, total funding with payments made negative).
        """

        zero = Decimal(0)

        def _new_trade(direction: int, opened_ms: int) -> dict[str, Any]:
            return {
                "dir": direction,
                "openQty": zero,
                "openNotional": zero,
                "closeQty": zero,
                "closeNotional": zero,
                "gross": zero,
                "comm": zero,
                "funding": zero,
                "openedMs": opened_ms,
                "closedMs": 0,
                "closeOrderId": 0,
                "openOrderIds": [],
            }

        total_comm = zero
        gross_sum = zero
        done: list[dict[str, Any]] = []
        orphans: dict[int, dict[str, Any]] = {}
        cur: dict[str, Any] | None = None
        pos = zero  # signed position rebuilt from the fills
        for f in sorted(user_trades, key=lambda t: (int(t.get("time", 0)), int(t.get("id", 0)))):
            qty = Decimal(str(f.get("qty", 0)))
            price = Decimal(str(f.get("price", 0)))
            comm = Decimal(str(f.get("commission", 0)))
            rpnl = Decimal(str(f.get("realizedPnl", 0)))
            direction = 1 if str(f.get("side", "")) == "BUY" else -1
            t_ms = int(f.get("time", 0))
            oid = int(f.get("orderId", 0))
            total_comm += comm
            gross_sum += rpnl
            if qty <= 0:
                continue

            if cur is None and rpnl != 0:
                # Exit of a position opened before the fills in view: its entry fee is out of reach
                orphan = orphans.setdefault(oid, _new_trade(-direction, 0))
                orphan["closeQty"] += qty
                orphan["closeNotional"] += price * qty
                orphan["gross"] += rpnl
                orphan["comm"] += comm
                orphan["closedMs"] = t_ms
                orphan["closeOrderId"] = oid
                continue

            if cur is None:
                cur = _new_trade(direction, t_ms)
            if direction == cur["dir"]:
                cur["openQty"] += qty
                cur["openNotional"] += price * qty
                cur["comm"] += comm
                if oid not in cur["openOrderIds"]:
                    cur["openOrderIds"].append(oid)
                pos += direction * qty
                continue

            closed_qty = min(qty, abs(pos))
            closing_comm = comm * closed_qty / qty
            cur["closeQty"] += closed_qty
            cur["closeNotional"] += price * closed_qty
            cur["gross"] += rpnl
            cur["comm"] += closing_comm
            cur["closedMs"] = t_ms
            cur["closeOrderId"] = oid
            pos += direction * closed_qty
            if pos == 0:
                done.append(cur)
                cur = None
                if qty > closed_qty:
                    # The fill carried the position through flat: its remainder opens the next trade
                    cur = _new_trade(direction, t_ms)
                    cur["openQty"] = qty - closed_qty
                    cur["openNotional"] = price * (qty - closed_qty)
                    cur["comm"] = comm - closing_comm
                    cur["openOrderIds"] = [oid]
                    pos = direction * (qty - closed_qty)

        # Each funding payment goes to the trade that was open when it was charged. Trades follow one
        # another, so they are already in the order they opened in; the trade still open comes last.
        funding_total = zero
        timeline = done if cur is None else [*done, cur]
        opened_at = [int(t["openedMs"]) for t in timeline]
        for row in funding:
            income = Decimal(str(row.get("income", 0)))
            funding_total += income
            paid_ms = int(row.get("time", 0))
            idx = bisect_right(opened_at, paid_ms) - 1
            owner: dict[str, Any] | None = None
            gap_ms = FUNDING_MATCH_TOLERANCE_MS + 1
            if idx >= 0:
                owner = timeline[idx]
                # Zero once the payment falls inside the trade (the open trade has no end yet)
                gap_ms = 0 if owner is cur else max(0, paid_ms - int(owner["closedMs"]))
            if gap_ms > 0 and idx + 1 < len(timeline) and opened_at[idx + 1] - paid_ms < gap_ms:
                owner = timeline[idx + 1]
                gap_ms = opened_at[idx + 1] - paid_ms
            if owner is not None and gap_ms <= FUNDING_MATCH_TOLERANCE_MS:
                owner["funding"] += income

        done.extend(orphans.values())
        done.sort(key=lambda t: int(t["closedMs"]))

        closed_rows: list[dict[str, Any]] = []
        budget = self.bot_config.margin_usd

        for trade in done:
            qty = float(trade["closeQty"])
            gross = float(trade["gross"])
            comm = float(trade["comm"])
            exit_px = float(trade["closeNotional"] / trade["closeQty"])
            close_ts = int(trade["closedMs"]) // 1000
            orig_side = "BUY" if trade["dir"] > 0 else "SELL"
            if trade["openQty"] > 0:
                entry_px = float(trade["openNotional"] / trade["openQty"])
                open_ts = int(trade["openedMs"]) // 1000
            else:
                # Entry fills out of view: back the entry price out of the realized PnL
                entry_px = exit_px - trade["dir"] * gross / qty
                open_ts = close_ts
            oid = int(trade["closeOrderId"])
            funding_usd = float(trade["funding"])
            net = float(trade["gross"] - trade["comm"] + trade["funding"])

            # The slot that opened the trade, found through the order that filled its entry
            tf_label, strat_label = "", ""
            for entry_oid in trade["openOrderIds"]:
                if entry_oid in self._entry_labels:
                    tf_label, strat_raw = self._entry_labels[entry_oid]
                    strat_label = STRATEGY_LABELS.get(strat_raw, strat_raw)
                    break

            closed_rows.append(
                {
                    "positionId": oid,
                    "symbol": self.bot_config.symbol,
                    "side": orig_side,
                    "volume": round(qty, 4),
                    "entryPrice": round(entry_px, 2),
                    "exitPrice": round(exit_px, 2),
                    "openTime": datetime.fromtimestamp(open_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
                    "closeTime": datetime.fromtimestamp(close_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
                    "closeTs": close_ts,
                    "grossProfitUsd": round(gross, 4),
                    "feesUsd": round(-comm, 4),
                    "fundingUsd": round(funding_usd, 4),
                    "profitUsd": round(net, 4),
                    "roiPct": round((net / budget * 100.0) if budget > 0 else 0.0, 2),
                    "outcome": "WIN" if net > 0.01 else ("LOSS" if net < -0.01 else "BE"),
                    "tag": f"bn-{tf_label}-{strat_label}" if tf_label else "Binance Demo",
                    "timeframe": tf_label,
                    "strategy": strat_label or "Binance Demo",
                    "magic": 0,
                }
            )
        closed_rows.reverse()
        return closed_rows, float(gross_sum - total_comm + funding_total), float(total_comm), float(funding_total)

    def _compute_ltf_cooldown_until(self, closed_rows: list[dict[str, Any]], now_utc: datetime) -> datetime | None:
        cooldown_min = self.bot_config.ltf_loss_cooldown_minutes
        if cooldown_min <= 0 or not closed_rows:
            return None
        ltf = [r for r in closed_rows if r.get("timeframe") in ("M1", "M5")]
        if not ltf:
            return None
        latest = max(ltf, key=lambda r: int(r.get("closeTs", 0)))
        if float(latest.get("profitUsd", 0.0)) >= 0.0:
            return None
        until_dt = datetime.fromtimestamp(int(latest["closeTs"]), tz=timezone.utc) + timedelta(minutes=cooldown_min)
        return until_dt if now_utc < until_dt else None

    def step(self, now_utc: datetime | None = None) -> dict[str, Any]:
        now = now_utc if now_utc is not None else datetime.now(tz=timezone.utc)
        sym = self.bot_config.symbol

        tick = self.client.get_book_ticker(sym)
        if self.pending_entry is not None:
            # An entry order was left in an unknown state: settle it before anything else
            self._reconcile_pending_entry()
        pos = self.client.get_position(sym)
        m15_consensus = self._get_m15_consensus()

        # If flat but leftover SL/TP bracket orders exist, cancel them cleanly
        if pos is None:
            if self.active_trade_meta is not None:
                self.client.cancel_all_open_orders(sym)
                self.active_trade_meta = None
        else:
            # Local failsafe SL/TP check (backs up broker brackets) + Rule 4c M15 EMA200 exit
            meta = self.active_trade_meta or {}
            sl_val = float(meta.get("sl") or 0.0)
            tp_val = float(meta.get("tp") or 0.0)
            mark = float(pos["markPrice"] or tick["bid"])
            is_buy = pos["side"] == "BUY"

            closed_now = False
            if meta.get("slBracket") is False:
                # Entry never got its exchange-side stop and the flatten did not go through: retry it
                self._close_position_now(pos, "NO_STOP_EXIT", "bn-no-sl-flatten")
                closed_now = True
            elif sl_val > 0 and ((is_buy and mark <= sl_val) or ((not is_buy) and mark >= sl_val)):
                self._close_position_now(pos, "LOCAL_SL_EXIT", "bn-sl-failsafe")
                closed_now = True
            elif tp_val > 0 and ((is_buy and mark >= tp_val) or ((not is_buy) and mark <= tp_val)):
                self._close_position_now(pos, "LOCAL_TP_EXIT", "bn-tp-failsafe")
                closed_now = True
            elif (
                self.bot_config.exit_on_m15_ema200_breach
                and meta.get("timeframe") not in self.bot_config.trend_exit_exempt_timeframes
            ):
                m15_c = m15_consensus.get("close")
                m15_e200 = m15_consensus.get("ema200")
                bar_close_ts = int(m15_consensus.get("barCloseTs") or 0)
                open_ts = int(meta.get("openTs") or (int(pos.get("updateTimeMs", 0)) // 1000))
                if m15_c is not None and m15_e200 is not None and bar_close_ts > open_ts:
                    if (is_buy and float(m15_c) < float(m15_e200)) or ((not is_buy) and float(m15_c) > float(m15_e200)):
                        self._close_position_now(
                            pos,
                            "TREND_SHIFT_EXIT",
                            "bn-m15-e200-exit",
                            extra={"m15Close": float(m15_c), "m15Ema200": float(m15_e200)},
                        )
                        closed_now = True
            if closed_now:
                pos = self.client.get_position(sym)

        closed_rows, realized_usd, total_comm, total_funding = self._aggregate_closed_trades(
            self._sync_fills(),
            self._sync_funding(),
        )

        floating_usd = float(pos["profitUsd"]) if pos is not None else 0.0
        total_pnl_usd = realized_usd + floating_usd
        budget = self.bot_config.margin_usd
        allocated_equity = budget + total_pnl_usd

        wins = sum(1 for r in closed_rows if r["outcome"] == "WIN")
        losses = sum(1 for r in closed_rows if r["outcome"] == "LOSS")
        wr_pct = (wins / len(closed_rows) * 100.0) if closed_rows else 0.0

        if self.halted_reason is None and total_pnl_usd <= -self.bot_config.max_drawdown_usd:
            self.halted_reason = (
                f"Max drawdown reached (${total_pnl_usd:.2f} <= -${self.bot_config.max_drawdown_usd:.2f})"
            )
            self._log_event({"event": "HALTED", "reason": self.halted_reason})

        bar_atr_ratio = self._latest_bar_atr_ratio()
        guard_status = self.market_guards.evaluate(
            now,
            spread_price=tick["spread"],
            bar_range_atr_ratio=bar_atr_ratio,
        )
        if guard_status["blocked"] and guard_status["reason"] != self._last_guard_reason:
            self._last_guard_reason = guard_status["reason"]
            self._log_event({"event": "GUARD_BLOCKED", "reason": guard_status["reason"]})
        elif not guard_status["blocked"]:
            self._last_guard_reason = None

        htf_macro = self._get_htf_macro_bias()
        ltf_cooldown_until = self._compute_ltf_cooldown_until(closed_rows, now)
        ltf_in_cooldown = ltf_cooldown_until is not None
        weekend_paused = bool(self.bot_config.weekday_only and now.weekday() >= 5)

        entry_pending = self.pending_entry is not None
        entry_allowed = (not weekend_paused) and (not bool(guard_status["blocked"])) and (not entry_pending)
        if self.halted_reason is None and entry_allowed and pos is None:
            candidates: list[dict[str, Any]] = []
            for slot in self.bot_config.slots:
                sig = self._evaluate_slot(slot)
                if sig is None:
                    continue
                age_seconds = now.timestamp() - float(sig["barCloseTs"])
                if age_seconds > self.bot_config.max_signal_age_seconds:
                    reason = f"Signal bar closed {age_seconds:.0f}s ago (limit {self.bot_config.max_signal_age_seconds:.0f}s)"
                    snap = self.slot_snapshots.get(sig["slot"])
                    if snap is not None:
                        snap["status"] = "REJECTED"
                        snap["reason"] = reason
                    self._log_event({"event": "STALE_SIGNAL", "reason": reason, **sig})
                    continue
                candidates.append(sig)
            if candidates:
                # The cached H1 and H4 frames may predate the bar that just fired: gate it on fresh ones
                self._kline_cache.pop("H1", None)
                self._kline_cache.pop("H4", None)
                htf_macro = self._get_htf_macro_bias()
            best, decision = evaluate_signal_candidates(
                candidates,
                min_confidence=self.bot_config.min_confidence,
                m15_consensus=m15_consensus,
                ltf_in_cooldown=ltf_in_cooldown,
                htf_macro=htf_macro,
                require_htf_macro_gate=self.bot_config.require_htf_macro_gate,
                require_m15_consensus_for_ltf=self.bot_config.require_m15_consensus_for_ltf,
                max_fee_to_risk=self.bot_config.max_fee_to_risk,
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
            if best is not None:
                self._place_entry_and_brackets(best, tick)
                pos = self.client.get_position(sym)
                floating_usd = float(pos["profitUsd"]) if pos is not None else 0.0
                total_pnl_usd = realized_usd + floating_usd
                allocated_equity = budget + total_pnl_usd
        else:
            # Advance bar trackers without trading while open/paused, and record why entry was skipped
            skip_status = (
                "SKIPPED_HALTED"
                if self.halted_reason is not None
                else ("SKIPPED_OPEN" if pos is not None else "SKIPPED_PAUSED")
            )
            skip_reason = (
                self.halted_reason
                if self.halted_reason is not None
                else (
                    "Position already open"
                    if pos is not None
                    else (
                        "Earlier entry order not yet confirmed"
                        if entry_pending
                        else (
                            "Weekend pause"
                            if weekend_paused
                            else f"Guard blocked: {guard_status.get('reason') or 'active'}"
                        )
                    )
                )
            )
            for slot in self.bot_config.slots:
                df = self._get_klines_cached(slot.timeframe, limit=slot.bars, ttl_sec=10.0)
                if not df.empty:
                    slot_key = f"{slot.timeframe}:{slot.strategy}"
                    latest_ts = int(df["time"].iloc[-1])
                    if self.last_bar_time.get(slot_key) != latest_ts:
                        self.last_bar_time[slot_key] = latest_ts
                        self.slot_snapshots[slot_key] = {
                            "slot": slot_key,
                            "timeframe": slot.timeframe,
                            "strategy": slot.strategy,
                            "barTime": str(df["time_str"].iloc[-1]),
                            "signal": "HOLD",
                            "confidence": 0,
                            "rsi": None,
                            "atr": None,
                            "close": round(float(df["close"].iloc[-1]), 2),
                            "status": skip_status,
                            "score": None,
                            "reason": skip_reason,
                            "evaluatedAt": datetime.now(tz=timezone.utc).isoformat(),
                        }

        open_pos_list: list[dict[str, Any]] = []
        if pos is not None:
            meta = self.active_trade_meta or {}
            strat_raw = str(meta.get("strategy", ""))
            open_pos_list.append(
                {
                    "ticket": int(meta.get("orderId", 1)),
                    "symbol": sym,
                    "side": pos["side"],
                    "volume": round(float(pos["qty"]), 4),
                    "priceOpen": round(float(pos["entryPrice"]), 2),
                    "sl": round(float(meta.get("sl", 0.0)), 2),
                    "tp": round(float(meta.get("tp", 0.0)), 2),
                    "profitUsd": round(float(pos["profitUsd"]), 4),
                    "comment": f"bn-{meta.get('timeframe', '')}-{strat_raw[:8]}",
                    "timeframe": str(meta.get("timeframe", "")),
                    "strategy": STRATEGY_LABELS.get(strat_raw, strat_raw or "Binance Demo"),
                }
            )

        acct = self.client.get_account()
        # lotSize is the full quantity; a slot whose timeframe trades a share of it shows its own
        est_qty, _ = self._sized_qty(max(tick["bid"], 1.0))
        notional = round(est_qty * tick["bid"], 2)
        slot_rows: list[dict[str, Any]] = []
        for slot in self.bot_config.slots:
            slot_qty, _ = self._sized_qty(max(tick["bid"], 1.0), slot.timeframe)
            slot_rows.append({**asdict(slot), "qty": slot_qty, "notionalUsd": round(slot_qty * tick["bid"], 2)})
        state = {
            "venue": "BINANCE_DEMO",
            "status": "HALTED" if self.halted_reason else "RUNNING",
            "haltedReason": self.halted_reason,
            "symbol": sym,
            "demoOnly": True,
            "startedAt": self.started_at_iso,
            "updatedAt": datetime.now(tz=timezone.utc).isoformat(),
            "budgetUsd": budget,
            "notionalUsd": notional,
            "maxDrawdownUsd": self.bot_config.max_drawdown_usd,
            "lotSize": est_qty,
            "leverage": self.bot_config.leverage,
            "riskReward": "1:2",
            "entryWindowUtc": "Mon-Fri UTC" if self.bot_config.weekday_only else "24/7",
            "demoWalletBalanceUsd": round(float(acct.get("totalWalletBalance", 0.0)), 2),
            "allocatedEquityUsd": round(allocated_equity, 2),
            "realizedPnlUsd": round(realized_usd, 4),
            "realizedPnlPct": round((realized_usd / budget * 100.0) if budget > 0 else 0.0, 2),
            "floatingPnlUsd": round(floating_usd, 4),
            "floatingPnlPct": round((floating_usd / budget * 100.0) if budget > 0 else 0.0, 2),
            "totalPnlUsd": round(total_pnl_usd, 4),
            "totalPnlPct": round((total_pnl_usd / budget * 100.0) if budget > 0 else 0.0, 2),
            "totalFeesUsd": round(-total_comm, 4),
            "totalFundingUsd": round(total_funding, 4),
            "spreadUsdPerTrade": round(tick["spread"] * est_qty, 4),
            "closedTrades": len(closed_rows),
            "wins": wins,
            "losses": losses,
            "winRatePct": round(wr_pct, 1),
            "bid": tick["bid"],
            "ask": tick["ask"],
            "guardStatus": guard_status,
            "selectorStatus": {
                "policy": "POLICY_D_MACRO",
                "minConfidence": self.bot_config.min_confidence,
                "maxFeeToRisk": self.bot_config.max_fee_to_risk,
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
            "slots": slot_rows,
            "slotSnapshots": [
                self.slot_snapshots[f"{s.timeframe}:{s.strategy}"]
                for s in self.bot_config.slots
                if f"{s.timeframe}:{s.strategy}" in self.slot_snapshots
            ],
            "recentDecisions": list(reversed(self.recent_decisions[-20:])),
            "activeTradeMeta": self.active_trade_meta,
            "pendingEntry": self.pending_entry,
            "openPositions": open_pos_list,
            "closedDeals": closed_rows[:20],
            "botTrades": closed_rows[:50],
            "allTrades": closed_rows[:50],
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
                "venue": "BINANCE_DEMO",
                "symbol": self.bot_config.symbol,
                "marginUsd": self.bot_config.margin_usd,
                "leverage": self.bot_config.leverage,
                "notionalUsd": self.bot_config.margin_usd * self.bot_config.leverage,
                "slots": [f"{s.timeframe}:{s.strategy}" for s in self.bot_config.slots],
            }
        )
        print(
            f"[BinanceDemoTrader] Started on {self.bot_config.symbol} | "
            f"Budget=${self.bot_config.margin_usd:.0f} | Qty={self.bot_config.fixed_qty} BTC | "
            f"Lev={self.bot_config.leverage}x | MaxDD=${self.bot_config.max_drawdown_usd:.0f} | "
            f"24/7={not self.bot_config.weekday_only}",
            flush=True,
        )
        try:
            while True:
                try:
                    st = self.step()
                    print(
                        f"[{st['updatedAt']}] BINANCE_DEMO {st['symbol']} bid={st['bid']} | "
                        f"Eq=${st['allocatedEquityUsd']:.2f} (PnL={st['totalPnlUsd']:+.2f}) | "
                        f"Open={len(st['openPositions'])} Closed={st['closedTrades']} "
                        f"H4/H1={st['selectorStatus']['htfMacro']} M15={st['selectorStatus']['m15Consensus']}",
                        flush=True,
                    )
                except Exception as exc:
                    self._log_event({"event": "STEP_ERROR", "error": str(exc)})
                    print(f"[BinanceDemoTrader] Transient error: {exc} — retrying in 5s", flush=True)
                    time.sleep(5.0)
                    continue
                time.sleep(self.bot_config.poll_seconds)
        except KeyboardInterrupt:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Binance USD-M Futures Demo BTCUSDT trader")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--margin-usd", type=float, default=100.0)
    parser.add_argument("--leverage", type=int, default=10)
    parser.add_argument("--qty", type=float, default=0.01, help="Fixed BTC quantity per trade (0 to use margin*leverage)")
    parser.add_argument("--max-dd", type=float, default=100.0)
    parser.add_argument("--poll", type=float, default=2.0)
    parser.add_argument(
        "--weekday-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip Sat/Sun weekend entries (--no-weekday-only trades 24/7)",
    )
    parser.add_argument(
        "--max-fee-risk",
        type=float,
        default=0.25,
        help="Skip signals whose round-trip taker fees exceed this share of the stop distance (0 to disable)",
    )
    parser.add_argument("--no-guards", action="store_true", help="Disable macro news blackout and spread/ATR circuit breaker")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    if args.no_guards:
        write_guards_enabled(False, BOT_CONTROLS_FILE)

    base_url, api_key, api_secret = load_binance_demo_credentials()
    client = BinanceFuturesDemoClient(base_url, api_key, api_secret)
    cfg = BinanceBotConfig(
        symbol=args.symbol,
        margin_usd=args.margin_usd,
        leverage=args.leverage,
        fixed_qty=args.qty if args.qty > 0 else None,
        max_drawdown_usd=args.max_dd,
        poll_seconds=args.poll,
        weekday_only=args.weekday_only,
        max_fee_to_risk=args.max_fee_risk if args.max_fee_risk > 0 else None,
        guards=MarketGuardConfig(
            enabled=not args.no_guards,
            max_spread_price=25.0,
            controls_path=BOT_CONTROLS_FILE,
        ),
    )
    trader = BinanceDemoLiveTrader(client, cfg)
    if args.once:
        trader.connect()
        print(json.dumps(trader.step(), indent=2))
    else:
        trader.run_forever()


if __name__ == "__main__":
    main()

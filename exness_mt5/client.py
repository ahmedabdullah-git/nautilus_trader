"""Exness MetaTrader 5 client with NautilusTrader model conversion helpers."""

from __future__ import annotations

import time
from decimal import Decimal
from typing import Any

from nautilus_trader.model.currencies import Currency
from nautilus_trader.model.data import Bar, BarSpecification, BarType, QuoteTick
from nautilus_trader.model.enums import (
    AggregationSource,
    BarAggregation,
    OrderSide,
    PriceType,
)
from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
from nautilus_trader.model.instruments import CurrencyPair
from nautilus_trader.model.objects import Price, Quantity

from exness_mt5.config import ExnessMT5Config


class ExnessMT5Error(RuntimeError):
    """Raised when an MT5 API operation fails."""


def _import_mt5() -> Any:
    try:
        import MetaTrader5 as mt5  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ExnessMT5Error(
            "MetaTrader5 package is not installed. Run: uv pip install MetaTrader5"
        ) from exc
    return mt5


def _price_increment_from_digits(digits: int) -> Price:
    step = Decimal(10) ** (-digits)
    return Price(step, precision=digits)


def _size_precision_from_step(step: float) -> int:
    text = f"{step:.8f}".rstrip("0").rstrip(".")
    if "." not in text:
        return 0
    return len(text.split(".", 1)[1])


def _infer_base_quote(symbol: str, info: Any) -> tuple[str, str]:
    base = getattr(info, "currency_base", "") or ""
    quote = getattr(info, "currency_profit", "") or ""
    if base and quote:
        return base.upper(), quote.upper()
    cleaned = "".join(ch for ch in symbol.upper() if ch.isalpha())
    if len(cleaned) >= 6:
        return cleaned[:3], cleaned[3:6]
    return cleaned or "USD", "USD"


class ExnessMT5Client:
    """Thin, testable wrapper over MetaTrader5 for Exness accounts."""

    TIMEFRAME_MAP: dict[str, tuple[str, int, BarAggregation]] = {
        "M1": ("TIMEFRAME_M1", 1, BarAggregation.MINUTE),
        "M5": ("TIMEFRAME_M5", 5, BarAggregation.MINUTE),
        "M15": ("TIMEFRAME_M15", 15, BarAggregation.MINUTE),
        "M30": ("TIMEFRAME_M30", 30, BarAggregation.MINUTE),
        "H1": ("TIMEFRAME_H1", 1, BarAggregation.HOUR),
        "H4": ("TIMEFRAME_H4", 4, BarAggregation.HOUR),
        "D1": ("TIMEFRAME_D1", 1, BarAggregation.DAY),
    }

    def __init__(self, config: ExnessMT5Config, mt5_module: Any | None = None) -> None:
        self.config = config
        self._mt5 = mt5_module
        self._connected = False

    @property
    def mt5(self) -> Any:
        if self._mt5 is None:
            self._mt5 = _import_mt5()
        return self._mt5

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> dict[str, Any]:
        """Initialize MT5 terminal and optionally log in using configured credentials."""
        kwargs: dict[str, Any] = {}
        if self.config.mt5_path:
            kwargs["path"] = self.config.mt5_path
        if self.config.login is not None:
            kwargs["login"] = self.config.login
        if self.config.password is not None:
            kwargs["password"] = self.config.password
        if self.config.server is not None:
            kwargs["server"] = self.config.server

        ok = self.mt5.initialize(**kwargs) if kwargs else self.mt5.initialize()
        if not ok:
            err = self.mt5.last_error()
            raise ExnessMT5Error(f"MT5 initialize failed: {err}")

        self._connected = True
        return self.account_info()

    def disconnect(self) -> None:
        """Shut down the MT5 terminal connection."""
        if self._connected:
            self.mt5.shutdown()
            self._connected = False

    def __enter__(self) -> ExnessMT5Client:
        self.connect()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.disconnect()

    def _ensure_connected(self) -> None:
        if not self._connected:
            raise ExnessMT5Error("Not connected to MT5. Call connect() first.")

    def account_info(self) -> dict[str, Any]:
        """Return account summary fields as a plain dict."""
        self._ensure_connected()
        info = self.mt5.account_info()
        if info is None:
            raise ExnessMT5Error(f"MT5 account_info failed: {self.mt5.last_error()}")
        return {
            "login": info.login,
            "server": info.server,
            "currency": info.currency,
            "balance": float(info.balance),
            "equity": float(info.equity),
            "margin_free": float(info.margin_free),
            "leverage": int(info.leverage),
            "trade_allowed": bool(getattr(info, "trade_allowed", True)),
        }

    def get_symbol_info(self, symbol: str) -> Any:
        """Ensure symbol is selected in Market Watch and return its MT5 SymbolInfo."""
        self._ensure_connected()
        self.mt5.symbol_select(symbol, True)
        info = self.mt5.symbol_info(symbol)
        if info is None:
            raise ExnessMT5Error(f"Symbol '{symbol}' not found in MT5: {self.mt5.last_error()}")
        return info

    def get_tick(self, symbol: str) -> Any:
        """Return the latest MT5 tick for symbol."""
        self._ensure_connected()
        self.mt5.symbol_select(symbol, True)
        tick = self.mt5.symbol_info_tick(symbol)
        if tick is None:
            raise ExnessMT5Error(f"No tick available for '{symbol}': {self.mt5.last_error()}")
        return tick

    def to_nautilus_currency_pair(self, symbol: str) -> CurrencyPair:
        """Convert an Exness MT5 symbol into a NautilusTrader CurrencyPair instrument."""
        info = self.get_symbol_info(symbol)
        base_code, quote_code = _infer_base_quote(symbol, info)
        digits = int(getattr(info, "digits", 5))
        vol_step = float(getattr(info, "volume_step", 0.01) or 0.01)
        vol_min = float(getattr(info, "volume_min", vol_step) or vol_step)
        vol_max = float(getattr(info, "volume_max", 100.0) or 100.0)
        size_precision = _size_precision_from_step(vol_step)

        now_ns = time.time_ns()
        instrument_id = InstrumentId(Symbol(symbol), Venue(self.config.venue_name))

        return CurrencyPair(
            instrument_id=instrument_id,
            raw_symbol=Symbol(symbol),
            base_currency=Currency.from_str(base_code),
            quote_currency=Currency.from_str(quote_code),
            price_precision=digits,
            size_precision=size_precision,
            price_increment=_price_increment_from_digits(digits),
            size_increment=Quantity(vol_step, precision=size_precision),
            lot_size=Quantity(vol_step, precision=size_precision),
            max_quantity=Quantity(vol_max, precision=size_precision),
            min_quantity=Quantity(vol_min, precision=size_precision),
            max_price=None,
            min_price=None,
            margin_init=Decimal("0.01"),
            margin_maint=Decimal("0.005"),
            maker_fee=Decimal("0.0"),
            taker_fee=Decimal("0.0"),
            ts_event=now_ns,
            ts_init=now_ns,
        )

    def to_nautilus_quote_tick(self, symbol: str, tick: Any | None = None) -> QuoteTick:
        """Convert an MT5 tick into a NautilusTrader QuoteTick."""
        info = self.get_symbol_info(symbol)
        raw_tick = tick if tick is not None else self.get_tick(symbol)
        digits = int(getattr(info, "digits", 5))
        vol_step = float(getattr(info, "volume_step", 0.01) or 0.01)
        size_precision = _size_precision_from_step(vol_step)

        ts_msc = getattr(raw_tick, "time_msc", None)
        if ts_msc:
            ts_ns = int(ts_msc) * 1_000_000
        else:
            ts_ns = int(getattr(raw_tick, "time", int(time.time()))) * 1_000_000_000

        instrument_id = InstrumentId(Symbol(symbol), Venue(self.config.venue_name))
        volume = float(getattr(raw_tick, "volume_real", 0.0) or getattr(raw_tick, "volume", 1.0) or 1.0)

        return QuoteTick(
            instrument_id=instrument_id,
            bid_price=Price(float(raw_tick.bid), precision=digits),
            ask_price=Price(float(raw_tick.ask), precision=digits),
            bid_size=Quantity(volume, precision=size_precision),
            ask_size=Quantity(volume, precision=size_precision),
            ts_event=ts_ns,
            ts_init=time.time_ns(),
        )

    def get_nautilus_bars(
        self,
        symbol: str,
        timeframe: str = "M1",
        count: int = 200,
    ) -> tuple[BarType, list[Bar]]:
        """Fetch historical OHLCV bars from MT5 and convert them to NautilusTrader Bar objects."""
        self._ensure_connected()
        tf_key = timeframe.upper()
        if tf_key not in self.TIMEFRAME_MAP:
            raise ValueError(f"Unsupported timeframe '{timeframe}'. Supported: {sorted(self.TIMEFRAME_MAP)}")

        mt5_attr, step, aggregation = self.TIMEFRAME_MAP[tf_key]
        mt5_tf = getattr(self.mt5, mt5_attr)
        info = self.get_symbol_info(symbol)
        digits = int(getattr(info, "digits", 5))

        rates = self.mt5.copy_rates_from_pos(symbol, mt5_tf, 0, count)
        if rates is None or len(rates) == 0:
            raise ExnessMT5Error(f"No historical bars for '{symbol}' ({tf_key}): {self.mt5.last_error()}")

        instrument_id = InstrumentId(Symbol(symbol), Venue(self.config.venue_name))
        bar_spec = BarSpecification(step, aggregation, PriceType.BID)
        bar_type = BarType(instrument_id, bar_spec, AggregationSource.EXTERNAL)

        bars: list[Bar] = []
        now_ns = time.time_ns()
        for row in rates:
            ts_ns = int(row["time"]) * 1_000_000_000
            vol = int(row["tick_volume"]) if "tick_volume" in row.dtype.names else 1
            bars.append(
                Bar(
                    bar_type=bar_type,
                    open=Price(float(row["open"]), precision=digits),
                    high=Price(float(row["high"]), precision=digits),
                    low=Price(float(row["low"]), precision=digits),
                    close=Price(float(row["close"]), precision=digits),
                    volume=Quantity(max(vol, 0), precision=0),
                    ts_event=ts_ns,
                    ts_init=now_ns,
                )
            )
        return bar_type, bars

    def place_market_order(
        self,
        symbol: str,
        side: OrderSide,
        volume: float,
        sl: float | None = None,
        tp: float | None = None,
        comment: str = "nautilus-exness",
    ) -> dict[str, Any]:
        """Submit an immediate market order to Exness via MT5."""
        self._ensure_connected()
        tick = self.get_tick(symbol)
        if side == OrderSide.BUY:
            order_type = self.mt5.ORDER_TYPE_BUY
            price = float(tick.ask)
        elif side == OrderSide.SELL:
            order_type = self.mt5.ORDER_TYPE_SELL
            price = float(tick.bid)
        else:
            raise ValueError(f"Unsupported order side: {side}")

        request: dict[str, Any] = {
            "action": self.mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(volume),
            "type": order_type,
            "price": price,
            "deviation": self.config.deviation,
            "magic": self.config.magic_number,
            "comment": comment,
            "type_time": self.mt5.ORDER_TIME_GTC,
            "type_filling": self.mt5.ORDER_FILLING_IOC,
        }
        if sl is not None:
            request["sl"] = float(sl)
        if tp is not None:
            request["tp"] = float(tp)

        result = self.mt5.order_send(request)
        if result is None:
            raise ExnessMT5Error(f"MT5 order_send returned None: {self.mt5.last_error()}")
        if result.retcode != self.mt5.TRADE_RETCODE_DONE:
            raise ExnessMT5Error(
                f"MT5 order rejected (retcode={result.retcode}): {getattr(result, 'comment', '')}"
            )

        return {
            "retcode": int(result.retcode),
            "order": int(result.order),
            "deal": int(result.deal),
            "volume": float(result.volume),
            "price": float(result.price),
            "comment": getattr(result, "comment", ""),
        }

    def get_positions(self, symbol: str | None = None) -> list[dict[str, Any]]:
        """List open MT5 positions (optionally filtered by symbol)."""
        self._ensure_connected()
        positions = self.mt5.positions_get(symbol=symbol) if symbol else self.mt5.positions_get()
        if positions is None:
            return []
        return [
            {
                "ticket": int(p.ticket),
                "symbol": str(p.symbol),
                "type": int(p.type),
                "volume": float(p.volume),
                "price_open": float(p.price_open),
                "profit": float(p.profit),
                "magic": int(getattr(p, "magic", 0)),
            }
            for p in positions
        ]

    def close_position(self, ticket: int) -> dict[str, Any]:
        """Close an open MT5 position by ticket ID."""
        self._ensure_connected()
        positions = self.mt5.positions_get(ticket=ticket)
        if not positions:
            raise ExnessMT5Error(f"Position ticket {ticket} not found")
        pos = positions[0]
        tick = self.get_tick(pos.symbol)

        is_buy = pos.type == self.mt5.POSITION_TYPE_BUY
        close_type = self.mt5.ORDER_TYPE_SELL if is_buy else self.mt5.ORDER_TYPE_BUY
        price = float(tick.bid) if is_buy else float(tick.ask)

        request = {
            "action": self.mt5.TRADE_ACTION_DEAL,
            "symbol": pos.symbol,
            "position": int(pos.ticket),
            "volume": float(pos.volume),
            "type": close_type,
            "price": price,
            "deviation": self.config.deviation,
            "magic": self.config.magic_number,
            "comment": "nautilus-exness-close",
            "type_time": self.mt5.ORDER_TIME_GTC,
            "type_filling": self.mt5.ORDER_FILLING_IOC,
        }
        result = self.mt5.order_send(request)
        if result is None or result.retcode != self.mt5.TRADE_RETCODE_DONE:
            code = getattr(result, "retcode", None)
            raise ExnessMT5Error(f"Failed to close position {ticket} (retcode={code})")
        return {
            "ticket": int(ticket),
            "retcode": int(result.retcode),
            "deal": int(result.deal),
            "price": float(result.price),
        }

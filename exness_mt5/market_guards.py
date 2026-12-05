"""Macro news blackout & real-time volatility/spread circuit breaker for DemoLiveTrader."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen


CALENDAR_URLS: tuple[str, ...] = (
    "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
    "https://nfs.faireconomy.media/ff_calendar_nextweek.json",
)

DEFAULT_MAX_SPREAD_BY_SYMBOL: dict[str, float] = {
    "BTCUSDm": 20.0,   # ~3x normal $6.40 Exness Standard spread
    "XAUUSDm": 0.70,   # ~3x normal $0.22 Exness Standard spread
    "US500m": 1.50,
}

FULL_DAY_KEYWORDS: tuple[str, ...] = (
    "fomc",
    "federal funds rate",
    "jackson hole",
)

SPEAKER_KEYWORDS: tuple[str, ...] = (
    "powell",
    "fed chair",
    "trump",
)


@dataclass(frozen=True)
class NewsEvent:
    """A scheduled high-impact macro event with explicit entry-blackout window."""

    title: str
    event_utc: datetime
    pre_minutes: int = 10
    post_minutes: int = 30
    full_day: bool = False
    category: str = "HIGH_IMPACT"

    def is_active(self, now_utc: datetime) -> bool:
        if self.full_day:
            return now_utc.date() == self.event_utc.date()
        start = self.event_utc - timedelta(minutes=self.pre_minutes)
        end = self.event_utc + timedelta(minutes=self.post_minutes)
        return start <= now_utc <= end

    def window_end(self) -> datetime:
        if self.full_day:
            next_day = self.event_utc.date() + timedelta(days=1)
            return datetime(next_day.year, next_day.month, next_day.day, tzinfo=timezone.utc)
        return self.event_utc + timedelta(minutes=self.post_minutes)


BOT_CONTROLS_FILE = Path("logs") / "bot_controls.json"


def read_guards_enabled(default: bool = True, controls_path: Path | None = BOT_CONTROLS_FILE) -> bool:
    """Read live runtime market-guards toggle override from disk if present."""
    if controls_path is None or not controls_path.is_file():
        return default
    try:
        data = json.loads(controls_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "guardsEnabled" in data:
            return bool(data["guardsEnabled"])
    except Exception:
        pass
    return default


def write_guards_enabled(enabled: bool, controls_path: Path = BOT_CONTROLS_FILE) -> dict[str, Any]:
    """Persist runtime market-guards ON/OFF toggle for running live Demo bots."""
    controls_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    if controls_path.is_file():
        try:
            existing = json.loads(controls_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                payload.update(existing)
        except Exception:
            pass
    payload["guardsEnabled"] = bool(enabled)
    payload["updatedAt"] = datetime.now(tz=timezone.utc).isoformat()
    controls_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


@dataclass(frozen=True)
class MarketGuardConfig:
    """Thresholds for macro blackout and real-time spread/ATR shock protection."""

    enabled: bool = True
    pre_news_minutes: int = 10
    post_news_minutes: int = 30
    speaker_post_minutes: int = 120
    skip_fomc_full_day: bool = True
    max_spread_price: float | None = None
    shock_atr_mult: float = 3.0
    cooldown_minutes: int = 15
    fetch_live_calendar: bool = True
    calendar_refresh_seconds: int = 21600  # 6 hours
    custom_events_path: Path = Path("exness_mt5") / "news_events.json"
    controls_path: Path | None = None


def default_max_spread(symbol: str) -> float:
    return DEFAULT_MAX_SPREAD_BY_SYMBOL.get(symbol, 25.0)


def _parse_iso_utc(raw: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def classify_macro_event(title: str, event_utc: datetime, cfg: MarketGuardConfig) -> NewsEvent:
    low = title.lower()
    if cfg.skip_fomc_full_day and any(k in low for k in FULL_DAY_KEYWORDS):
        return NewsEvent(
            title=title,
            event_utc=event_utc,
            pre_minutes=cfg.pre_news_minutes,
            post_minutes=cfg.post_news_minutes,
            full_day=True,
            category="FOMC_DAY",
        )
    if any(k in low for k in SPEAKER_KEYWORDS):
        return NewsEvent(
            title=title,
            event_utc=event_utc,
            pre_minutes=cfg.pre_news_minutes,
            post_minutes=cfg.speaker_post_minutes,
            full_day=False,
            category="SPEAKER_2H",
        )
    return NewsEvent(
        title=title,
        event_utc=event_utc,
        pre_minutes=cfg.pre_news_minutes,
        post_minutes=cfg.post_news_minutes,
        full_day=False,
        category="USD_HIGH",
    )


def fetch_usd_high_impact_events(cfg: MarketGuardConfig, timeout_seconds: float = 3.0) -> list[NewsEvent]:
    """Fetch this week + next week USD High-impact events from FairEconomy JSON feed."""
    events: list[NewsEvent] = []
    seen: set[tuple[str, str]] = set()
    for url in CALENDAR_URLS:
        try:
            req = Request(url, headers={"User-Agent": "NautilusExnessBot/1.0"})
            with urlopen(req, timeout=timeout_seconds) as resp:
                rows = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            if str(row.get("country", "")).upper() != "USD":
                continue
            if str(row.get("impact", "")).lower() != "high":
                continue
            title = str(row.get("title", "")).strip()
            raw_date = str(row.get("date", "")).strip()
            dt = _parse_iso_utc(raw_date)
            if not title or dt is None:
                continue
            key = (title, dt.isoformat())
            if key in seen:
                continue
            seen.add(key)
            events.append(classify_macro_event(title, dt, cfg))
    events.sort(key=lambda e: e.event_utc)
    return events


def load_custom_events(path: Path, cfg: MarketGuardConfig) -> list[NewsEvent]:
    """Load optional user-defined events from JSON (custom speeches, FOMC overrides, etc.)."""
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(raw, list):
        return []
    out: list[NewsEvent] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        dt = _parse_iso_utc(str(item.get("utc", item.get("date", ""))).strip())
        if not title or dt is None:
            continue
        base = classify_macro_event(title, dt, cfg)
        out.append(
            NewsEvent(
                title=title,
                event_utc=dt,
                pre_minutes=int(item.get("preMinutes", base.pre_minutes)),
                post_minutes=int(item.get("postMinutes", base.post_minutes)),
                full_day=bool(item.get("fullDay", base.full_day)),
                category=str(item.get("category", base.category)),
            )
        )
    return out


class MarketGuards:
    """Stateful news-blackout + spread/volatility circuit breaker gating new bot entries."""

    def __init__(
        self,
        symbol: str,
        config: MarketGuardConfig | None = None,
        initial_events: list[NewsEvent] | None = None,
    ) -> None:
        self.symbol = symbol
        self.config = config if config is not None else MarketGuardConfig()
        self.max_spread_price = (
            float(self.config.max_spread_price)
            if self.config.max_spread_price is not None
            else default_max_spread(symbol)
        )
        self._events: list[NewsEvent] = list(initial_events) if initial_events is not None else []
        self._last_refresh_utc: datetime | None = None
        self._cooldown_until_utc: datetime | None = None
        self._cooldown_reason: str | None = None

    def refresh_events(self, now_utc: datetime, force: bool = False) -> None:
        if not self.config.enabled:
            return
        if (
            not force
            and self._last_refresh_utc is not None
            and (now_utc - self._last_refresh_utc).total_seconds() < self.config.calendar_refresh_seconds
        ):
            return
        merged: list[NewsEvent] = []
        if self.config.fetch_live_calendar:
            merged.extend(fetch_usd_high_impact_events(self.config))
        merged.extend(load_custom_events(self.config.custom_events_path, self.config))
        # Preserve explicitly injected events when live calendar is disabled (tests/custom)
        if not self.config.fetch_live_calendar and self._events:
            existing_keys = {(e.title, e.event_utc.isoformat()) for e in merged}
            for ev in self._events:
                if (ev.title, ev.event_utc.isoformat()) not in existing_keys:
                    merged.append(ev)
        merged.sort(key=lambda e: e.event_utc)
        self._events = merged
        self._last_refresh_utc = now_utc

    def _next_event_info(self, now_utc: datetime) -> dict[str, Any] | None:
        for ev in self._events:
            if ev.window_end() >= now_utc:
                mins_away = round((ev.event_utc - now_utc).total_seconds() / 60.0, 1)
                return {
                    "title": ev.title,
                    "utc": ev.event_utc.isoformat(),
                    "category": ev.category,
                    "fullDay": ev.full_day,
                    "minutesAway": mins_away,
                }
        return None

    def evaluate(
        self,
        now_utc: datetime,
        spread_price: float | None = None,
        bar_range_atr_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Return guard status dict; `blocked=True` pauses new entries while leaving open trades alone."""
        is_enabled = read_guards_enabled(self.config.enabled, self.config.controls_path)
        if not is_enabled:
            self._cooldown_until_utc = None
            self._cooldown_reason = None
            return {
                "enabled": False,
                "blocked": False,
                "reason": None,
                "blockedUntilUtc": None,
                "spreadPrice": round(spread_price, 4) if spread_price is not None else None,
                "maxSpreadPrice": self.max_spread_price,
                "barAtrRatio": round(bar_range_atr_ratio, 2) if bar_range_atr_ratio is not None else None,
                "maxAtrRatio": self.config.shock_atr_mult,
                "eventsLoaded": len(self._events),
                "nextEvent": None,
            }

        self.refresh_events(now_utc)

        # Expire elapsed volatility cooldown
        if self._cooldown_until_utc is not None and now_utc >= self._cooldown_until_utc:
            self._cooldown_until_utc = None
            self._cooldown_reason = None

        # 1) Check real-time spread spike (latches cooldown)
        if spread_price is not None and spread_price > self.max_spread_price:
            self._cooldown_until_utc = now_utc + timedelta(minutes=self.config.cooldown_minutes)
            self._cooldown_reason = (
                f"Spread spike (${spread_price:.2f} > ${self.max_spread_price:.2f} max)"
            )

        # 2) Check candle shock > shock_atr_mult * ATR(14) (latches cooldown)
        if bar_range_atr_ratio is not None and bar_range_atr_ratio > self.config.shock_atr_mult:
            self._cooldown_until_utc = now_utc + timedelta(minutes=self.config.cooldown_minutes)
            self._cooldown_reason = (
                f"Volatility shock (bar {bar_range_atr_ratio:.1f}x ATR > {self.config.shock_atr_mult:.1f}x)"
            )

        # 3) Check scheduled USD macro news blackout
        active_news: NewsEvent | None = None
        for ev in self._events:
            if ev.is_active(now_utc):
                active_news = ev
                break

        blocked = False
        reason: str | None = None
        blocked_until: datetime | None = None

        if active_news is not None:
            blocked = True
            if active_news.full_day:
                reason = f"Macro full-day skip: {active_news.title}"
            else:
                reason = f"Macro news blackout (-{active_news.pre_minutes}m/+{active_news.post_minutes}m): {active_news.title}"
            blocked_until = active_news.window_end()
        elif self._cooldown_until_utc is not None and now_utc < self._cooldown_until_utc:
            blocked = True
            reason = self._cooldown_reason
            blocked_until = self._cooldown_until_utc

        return {
            "enabled": True,
            "blocked": blocked,
            "reason": reason,
            "blockedUntilUtc": blocked_until.isoformat() if blocked_until is not None else None,
            "spreadPrice": round(spread_price, 4) if spread_price is not None else None,
            "maxSpreadPrice": self.max_spread_price,
            "barAtrRatio": round(bar_range_atr_ratio, 2) if bar_range_atr_ratio is not None else None,
            "maxAtrRatio": self.config.shock_atr_mult,
            "eventsLoaded": len(self._events),
            "nextEvent": self._next_event_info(now_utc),
        }

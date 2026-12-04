"""Configuration for the Exness MetaTrader 5 adapter."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_MT5_PATHS: tuple[str, ...] = (
    r"C:\Program Files\MetaTrader 5 EXNESS\terminal64.exe",
    r"C:\Program Files\MetaTrader 5\terminal64.exe",
)


def detect_mt5_path() -> str | None:
    """Return the first existing MetaTrader 5 terminal executable path, if found."""
    for candidate in DEFAULT_MT5_PATHS:
        if Path(candidate).is_file():
            return candidate
    return None


def _load_dotenv(dotenv_path: Path) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ without overwriting existing keys."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class ExnessMT5Config:
    """Connection and execution settings for an Exness MT5 account."""

    login: int | None = None
    password: str | None = None
    server: str | None = None
    mt5_path: str | None = None
    symbols: tuple[str, ...] = ("EURUSDm",)
    magic_number: int = 20260001
    deviation: int = 20
    poll_interval_ms: int = 250
    venue_name: str = "EXNESS"
    extra: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls, dotenv_path: str | Path | None = None) -> ExnessMT5Config:
        """Build configuration from environment variables (and optional .env file)."""
        if dotenv_path is not None:
            _load_dotenv(Path(dotenv_path))
        else:
            _load_dotenv(Path(__file__).resolve().parent / ".env")

        login_raw = os.environ.get("EXNESS_LOGIN", "").strip()
        login = int(login_raw) if login_raw else None
        password = os.environ.get("EXNESS_PASSWORD", "").strip() or None
        server = os.environ.get("EXNESS_SERVER", "").strip() or None
        mt5_path = os.environ.get("EXNESS_MT5_PATH", "").strip() or detect_mt5_path()

        symbols_raw = os.environ.get("EXNESS_SYMBOLS", "EURUSDm").strip()
        symbols = tuple(s.strip() for s in symbols_raw.split(",") if s.strip()) or ("EURUSDm",)

        magic_number = int(os.environ.get("EXNESS_MAGIC_NUMBER", "20260001"))
        deviation = int(os.environ.get("EXNESS_DEVIATION", "20"))
        poll_interval_ms = int(os.environ.get("EXNESS_POLL_INTERVAL_MS", "250"))

        return cls(
            login=login,
            password=password,
            server=server,
            mt5_path=mt5_path,
            symbols=symbols,
            magic_number=magic_number,
            deviation=deviation,
            poll_interval_ms=poll_interval_ms,
        )

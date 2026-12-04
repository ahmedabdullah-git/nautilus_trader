"""CLI entry point to test your Exness MT5 connection or run a quick backtest on Exness bars."""

from __future__ import annotations

import argparse
from decimal import Decimal

from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.model.currencies import USD
from nautilus_trader.model.enums import AccountType, OmsType
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Money

from exness_mt5.client import ExnessMT5Client
from exness_mt5.config import ExnessMT5Config


def run_check(config: ExnessMT5Config) -> None:
    """Connect to Exness MT5 and print account summary and latest quote ticks."""
    with ExnessMT5Client(config) as client:
        acct = client.account_info()
        print("Connected to Exness MT5:")
        for key, value in acct.items():
            print(f"  {key}: {value}")
        for sym in config.symbols:
            tick = client.to_nautilus_quote_tick(sym)
            print(f"  {sym}: bid={tick.bid_price} ask={tick.ask_price}")


def run_backtest(config: ExnessMT5Config, symbol: str, timeframe: str, bars_count: int) -> None:
    """Fetch historical Exness bars from MT5 and run a NautilusTrader backtest."""
    with ExnessMT5Client(config) as client:
        instrument = client.to_nautilus_currency_pair(symbol)
        bar_type, bars = client.get_nautilus_bars(symbol, timeframe=timeframe, count=bars_count)

    engine = BacktestEngine(config=BacktestEngineConfig(logging=LoggingConfig(log_level="ERROR")))
    engine.add_venue(
        venue=Venue(config.venue_name),
        oms_type=OmsType.HEDGING,
        account_type=AccountType.MARGIN,
        base_currency=USD,
        starting_balances=[Money(Decimal("10000"), USD)],
    )
    engine.add_instrument(instrument)
    engine.add_data(bars)
    engine.run()

    print(f"Loaded {len(bars)} {timeframe} bars for {bar_type} from Exness MT5.")
    print(engine.trader.generate_account_report(Venue(config.venue_name)))
    engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Exness MetaTrader 5 <-> NautilusTrader runner")
    parser.add_argument("--env", default=None, help="Path to .env file (default: exness_mt5/.env)")
    parser.add_argument("--check", action="store_true", help="Verify Exness MT5 login and live ticks")
    parser.add_argument("--backtest", action="store_true", help="Pull Exness bars and run Nautilus backtest")
    parser.add_argument("--symbol", default="EURUSDm", help="MT5 symbol (e.g. EURUSDm, XAUUSDm)")
    parser.add_argument("--timeframe", default="M5", help="Bar timeframe (M1, M5, M15, M30, H1, H4, D1)")
    parser.add_argument("--bars", type=int, default=300, help="Number of historical bars to load")
    args = parser.parse_args()

    config = ExnessMT5Config.from_env(args.env)
    if args.backtest:
        run_backtest(config, symbol=args.symbol, timeframe=args.timeframe, bars_count=args.bars)
    else:
        run_check(config)


if __name__ == "__main__":
    main()

# Exness MT5 Integration for NautilusTrader

Connects an Exness MetaTrader 5 account (Demo or Real) to NautilusTrader on Windows via the official `MetaTrader5` Python package.

## Quick Setup

1. Open **MetaTrader 5 EXNESS**, log in to your Exness **Demo** account, and enable **Algo Trading** in the toolbar.
2. Copy `exness_mt5/.env.example` to `exness_mt5/.env` and fill in:
   - `EXNESS_LOGIN`
   - `EXNESS_PASSWORD`
   - `EXNESS_SERVER` (for example `Exness-MT5Trial8`)
3. Verify your connection and live ticks:
   ```powershell
   .\.venv-exness\Scripts\python.exe -m exness_mt5.run_exness --check
   ```
4. Pull real Exness historical bars and run a NautilusTrader backtest:
   ```powershell
   .\.venv-exness\Scripts\python.exe -m exness_mt5.run_exness --backtest --symbol EURUSDm --timeframe M5 --bars 500
   ```

## Tests

```powershell
.\.venv-exness\Scripts\pytest.exe tests\exness_mt5
```

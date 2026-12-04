import { useCallback, useEffect, useState } from "react";
import { LiveChart } from "./components/LiveChart";
import type { ChartPayload } from "./types";

const PRESET_SYMBOLS = ["XAUUSDm", "EURUSDm", "GBPUSDm", "USDJPYm", "BTCUSDm"];
const TIMEFRAMES = ["M1", "M5", "M15", "M30", "H1", "H4"];

function fmtPrice(value: number, symbol: string): string {
  const digits = symbol.includes("XAU") || symbol.includes("BTC") ? 2 : 5;
  return value.toFixed(digits);
}

export function App() {
  const [symbol, setSymbol] = useState("XAUUSDm");
  const [timeframe, setTimeframe] = useState("M15");
  const [fastEma, setFastEma] = useState(9);
  const [slowEma, setSlowEma] = useState(21);
  const [supertrendMult, setSupertrendMult] = useState(2.0);
  const [livePolling, setLivePolling] = useState(true);
  const [data, setData] = useState<ChartPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastUpdated, setLastUpdated] = useState<string>("--");

  const fetchChart = useCallback(async () => {
    try {
      const params = new URLSearchParams({
        symbol,
        timeframe,
        bars: "300",
        fast_ema: String(fastEma),
        slow_ema: String(slowEma),
        supertrend_mult: String(supertrendMult),
      });
      const res = await fetch(`/api/chart?${params.toString()}`);
      if (!res.ok) {
        const body = await res.text();
        throw new Error(body || `HTTP ${res.status}`);
      }
      const payload = (await res.json()) as ChartPayload;
      setData(payload);
      setError(null);
      setLastUpdated(new Date().toLocaleTimeString());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to fetch live MT5 data");
    }
  }, [symbol, timeframe, fastEma, slowEma, supertrendMult]);

  useEffect(() => {
    void fetchChart();
    if (!livePolling) return;
    const timer = window.setInterval(() => {
      void fetchChart();
    }, 2000);
    return () => window.clearInterval(timer);
  }, [fetchChart, livePolling]);

  const recentSignals = data ? [...data.signals].reverse().slice(0, 12) : [];

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand">
          <span className="dot" data-live={livePolling && !error} />
          <h1>Exness MT5 Live Signals</h1>
          {data?.account && (
            <span className="pill">
              #{data.account.login} · {data.account.server} · ${data.account.equity.toFixed(2)}{" "}
              {data.account.currency}
            </span>
          )}
        </div>

        <div className="controls">
          <select value={symbol} onChange={(e) => setSymbol(e.target.value)} aria-label="Symbol">
            {PRESET_SYMBOLS.map((sym) => (
              <option key={sym} value={sym}>
                {sym}
              </option>
            ))}
          </select>

          <div className="tf-group">
            {TIMEFRAMES.map((tf) => (
              <button
                key={tf}
                type="button"
                className={tf === timeframe ? "active" : ""}
                onClick={() => setTimeframe(tf)}
              >
                {tf}
              </button>
            ))}
          </div>

          <button
            type="button"
            className={livePolling ? "live-btn on" : "live-btn"}
            onClick={() => setLivePolling((prev) => !prev)}
          >
            {livePolling ? "LIVE 2s" : "PAUSED"}
          </button>
        </div>
      </header>

      <section className="params-bar">
        <label>
          Fast EMA
          <input
            type="number"
            min={2}
            max={100}
            value={fastEma}
            onChange={(e) => setFastEma(Math.max(2, Number(e.target.value) || 9))}
          />
        </label>
        <label>
          Slow EMA
          <input
            type="number"
            min={5}
            max={200}
            value={slowEma}
            onChange={(e) => setSlowEma(Math.max(5, Number(e.target.value) || 21))}
          />
        </label>
        <label>
          Supertrend ATR×
          <input
            type="number"
            step={0.1}
            min={0.5}
            max={6.0}
            value={supertrendMult}
            onChange={(e) => setSupertrendMult(Math.max(0.5, Number(e.target.value) || 2.0))}
          />
        </label>

        {data?.tick && (
          <div className="tick-strip">
            <span>
              BID <strong>{fmtPrice(data.tick.bid, symbol)}</strong>
            </span>
            <span>
              ASK <strong>{fmtPrice(data.tick.ask, symbol)}</strong>
            </span>
            <span className="muted">Updated {lastUpdated}</span>
          </div>
        )}
      </section>

      {error && <div className="error-banner">API error: {error}</div>}

      {data && (
        <section className="stats-grid">
          <div className="stat-card">
            <span className="label">Latest Signal</span>
            <span className={`value sig-${data.summary.latestSignal.toLowerCase()}`}>
              {data.summary.latestSignal}
            </span>
          </div>
          <div className="stat-card">
            <span className="label">Total Signals</span>
            <span className="value">
              {data.summary.totalSignals} ({data.summary.wins}W / {data.summary.losses}L)
            </span>
          </div>
          <div className="stat-card">
            <span className="label">Win Rate</span>
            <span className="value">{data.summary.winRatePct.toFixed(1)}%</span>
          </div>
          <div className="stat-card">
            <span className="label">Net PnL (Price)</span>
            <span className={`value ${data.summary.netPnlPrice >= 0 ? "pos" : "neg"}`}>
              {data.summary.netPnlPrice >= 0 ? "+" : ""}
              {fmtPrice(data.summary.netPnlPrice, symbol)}
            </span>
          </div>
          <div className="stat-card">
            <span className="label">Profit Factor</span>
            <span className="value">
              {data.summary.profitFactor !== null ? data.summary.profitFactor.toFixed(2) : "INF"}
            </span>
          </div>
        </section>
      )}

      <main className="chart-card">
        <LiveChart data={data} />
      </main>

      <section className="table-card">
        <h2>Recent Signals ({recentSignals.length})</h2>
        <table>
          <thead>
            <tr>
              <th>Time (UTC)</th>
              <th>Side</th>
              <th>Entry</th>
              <th>SL</th>
              <th>TP</th>
              <th>Exit</th>
              <th>Result</th>
              <th>PnL</th>
            </tr>
          </thead>
          <tbody>
            {recentSignals.map((sig) => (
              <tr key={`${sig.timestamp}-${sig.side}`}>
                <td>{sig.timestamp}</td>
                <td className={sig.side === "BUY" ? "pos" : "neg"}>{sig.side}</td>
                <td>{fmtPrice(sig.entry, symbol)}</td>
                <td>{fmtPrice(sig.sl, symbol)}</td>
                <td>{fmtPrice(sig.tp, symbol)}</td>
                <td>{fmtPrice(sig.exitPrice, symbol)}</td>
                <td>{sig.outcome}</td>
                <td className={sig.pnl >= 0 ? "pos" : "neg"}>
                  {sig.pnl >= 0 ? "+" : ""}
                  {fmtPrice(sig.pnl, symbol)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}

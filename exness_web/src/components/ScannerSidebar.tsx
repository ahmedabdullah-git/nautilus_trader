import type { ScannerItem } from "../types";

interface ScannerSidebarProps {
  items: ScannerItem[];
  activeSymbol: string;
  timeframe: string;
  onSelectSymbol: (symbol: string) => void;
}

function fmtPrice(value: number, symbol: string): string {
  const digits = symbol.includes("XAU") || symbol.includes("BTC") ? 2 : 5;
  return value.toFixed(digits);
}

function strengthClass(strength: string): string {
  if (strength.includes("BUY")) return "badge-buy";
  if (strength.includes("SELL")) return "badge-sell";
  return "badge-hold";
}

export function ScannerSidebar({
  items,
  activeSymbol,
  timeframe,
  onSelectSymbol,
}: ScannerSidebarProps) {
  return (
    <aside className="scanner-sidebar">
      <div className="scanner-header">
        <h2>Signal Scanner</h2>
        <span className="pill">{timeframe}</span>
      </div>

      <div className="scanner-list">
        {items.length === 0 && <div className="scanner-empty">Scanning Exness pairs...</div>}

        {items.map((item) => {
          const isActive = item.symbol === activeSymbol;
          return (
            <button
              key={item.symbol}
              type="button"
              className={`scanner-card ${isActive ? "selected" : ""}`}
              onClick={() => onSelectSymbol(item.symbol)}
            >
              <div className="scanner-row-top">
                <span className="scanner-sym">{item.symbol}</span>
                <span className={`strength-badge ${strengthClass(item.signalStrength)}`}>
                  {item.signalStrength}
                </span>
              </div>

              <div className="scanner-row-mid">
                <span className="scanner-price">{fmtPrice(item.bid, item.symbol)}</span>
                <span className={item.trend === "BULL" ? "pos" : "neg"}>{item.trend}</span>
              </div>

              <div className="conf-bar-wrap" title={`Confluence ${item.confidence}%`}>
                <div
                  className={`conf-bar-fill ${item.trend === "BULL" ? "bull" : "bear"}`}
                  style={{ width: `${item.confidence}%` }}
                />
              </div>

              <div className="scanner-row-bot">
                <div className="mtf-pills">
                  {(["M5", "M15", "H1"] as const).map((tf) => {
                    const dir = item.mtf[tf] ?? "FLAT";
                    return (
                      <span
                        key={tf}
                        className={`mtf-dot ${dir === "BULL" ? "bull" : dir === "BEAR" ? "bear" : ""}`}
                      >
                        {tf}
                      </span>
                    );
                  })}
                </div>
                <span className="scanner-meta">
                  {item.confidence}% · WR {item.winRatePct.toFixed(0)}%
                </span>
              </div>
            </button>
          );
        })}
      </div>
    </aside>
  );
}

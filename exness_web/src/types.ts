export interface CandlePoint {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface LinePoint {
  time: number;
  value: number;
}

export interface SignalRecord {
  time: number;
  timestamp: string;
  side: "BUY" | "SELL";
  entry: number;
  sl: number;
  tp: number;
  rsi: number;
  outcome: "TP" | "SL" | "REVERSE" | "OPEN";
  exitTime: string;
  exitPrice: number;
  pnl: number;
}

export interface AccountSummary {
  login: number;
  server: string;
  currency: string;
  balance: number;
  equity: number;
  marginFree: number;
  leverage: number;
}

export interface LiveTick {
  bid: number;
  ask: number;
  spread: number;
  time: number;
}

export interface BacktestSummaryPayload {
  barsAnalyzed: number;
  totalSignals: number;
  closedTrades: number;
  wins: number;
  losses: number;
  winRatePct: number;
  netPnlPrice: number;
  profitFactor: number | null;
  latestBarTime: string;
  latestClose: number;
  latestSignal: "BUY" | "SELL" | "HOLD";
  latestSl: number | null;
  latestTp: number | null;
}

export interface ChartPayload {
  symbol: string;
  timeframe: string;
  account: AccountSummary | null;
  tick: LiveTick | null;
  candles: CandlePoint[];
  emaFast: LinePoint[];
  emaSlow: LinePoint[];
  signals: SignalRecord[];
  summary: BacktestSummaryPayload;
}

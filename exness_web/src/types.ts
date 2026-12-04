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

export interface SupertrendPoint {
  time: number;
  value: number;
  color: string;
}

export interface StructureMarker {
  time: number;
  label: string;
  side: "BULL" | "BEAR";
}

export type SignalStrength = "STRONG BUY" | "BUY" | "HOLD" | "SELL" | "STRONG SELL";

export interface SignalRecord {
  time: number;
  timestamp: string;
  side: "BUY" | "SELL";
  strength: SignalStrength;
  confidence: number;
  entry: number;
  sl: number;
  tp: number;
  tp1: number;
  tp2: number;
  tp3: number;
  rsi: number;
  outcome: "TP" | "SL" | "REVERSE" | "OPEN";
  exitTime: string;
  exitPrice: number;
  pnl: number;
}

export interface RegimeInfo {
  trend: "BULL" | "BEAR";
  volatility: "HIGH" | "NORMAL" | "LOW";
  atrRatio: number;
  rsi: number;
  confidence: number;
  signalStrength: SignalStrength;
  mtf: Record<string, "BULL" | "BEAR" | "FLAT">;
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
  supertrend: SupertrendPoint[];
  structure: StructureMarker[];
  signals: SignalRecord[];
  regime: RegimeInfo;
  summary: BacktestSummaryPayload;
}

export interface ScannerItem {
  symbol: string;
  timeframe: string;
  bid: number;
  ask: number;
  trend: "BULL" | "BEAR";
  signalStrength: SignalStrength;
  confidence: number;
  rsi: number;
  mtf: Record<string, "BULL" | "BEAR" | "FLAT">;
  winRatePct: number;
  profitFactor: number | null;
  lastSide: "BUY" | "SELL" | "HOLD";
  lastEntry: number | null;
  lastSl: number | null;
  lastTp1: number | null;
  lastTp2: number | null;
  lastTp3: number | null;
}

export interface ScannerPayload {
  timeframe: string;
  items: ScannerItem[];
}

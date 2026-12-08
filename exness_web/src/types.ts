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
  outcome: "TP" | "SL" | "BE" | "REVERSE" | "OPEN";
  exitTime: string;
  exitPrice: number;
  pnl: number;
}

export type StrategyMode =
  | "kama_hma"
  | "ichimoku_tenkan"
  | "vwap_pullback"
  | "stoch_pullback"
  | "cci_hook"
  | "vidya_macd"
  | "donchian_vhf"
  | "alligator_aroon_adx"
  | "dema_amat"
  | "linreg_pullback"
  | "kc_bb_squeeze"
  | "trend"
  | "mean_reversion"
  | "hurst_auto";

export interface RegimeInfo {
  trend: "BULL" | "BEAR";
  volatility: "HIGH" | "NORMAL" | "LOW";
  atrRatio: number;
  rsi: number;
  adx: number;
  hurst: number;
  marketMode: "TRENDING" | "RANGING" | "NOISE";
  strategy: StrategyMode;
  useFilters: boolean;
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
  netPnlPct?: number;
  spreadDeducted?: number;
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

export interface GoldOverviewItem {
  symbol: string;
  timeframe: string;
  bid: number;
  ask: number;
  trend: "BULL" | "BEAR";
  signalStrength: SignalStrength;
  confidence: number;
  rsi: number;
  winRatePct: number;
  profitFactor: number | null;
  netPnlPrice: number;
  totalSignals: number;
  lastSide: "BUY" | "SELL" | "HOLD";
}

export interface GoldOverviewPayload {
  symbol: string;
  items: GoldOverviewItem[];
}

export interface GoldEngineStat {
  id: string;
  strategy: string;
  label: string;
  timeframe: string;
  years: number;
  rr: string;
  dayTrade: boolean;
  chartSupported: boolean;
  recentSlPerOz: number;
  trades: number;
  tradesPerYear: number;
  winRatePct: number;
  pfR: number;
  swapFreePfR: number;
  avgR: number;
  sumR: number;
  maxDdR: number;
  pPosPct: number;
  safeOz: number;
  slUsd: number;
  marginUsd: number;
  estAnnualUsd: number;
  estAnnualPct: number;
  swapFreeAnnualPct: number;
  greenYears: number;
  totalYears: number;
}

export interface GoldEnginesPayload {
  symbol: string;
  generatedAtUtc?: string;
  budgetUsd?: number;
  leverage?: number;
  goldPriceRef?: number;
  standardMinNotionalUsd?: number;
  standardMinMargin10xUsd?: number;
  portfolioNote?: string;
  engines: GoldEngineStat[];
}

export interface StrategyFormValues {
  strategy: StrategyMode;
  useFilters: boolean;
  sessionOnly: boolean;
  fastEma: number;
  slowEma: number;
  supertrendMult: number;
  bars: number;
}

export interface LiveBotPosition {
  ticket: number;
  symbol: string;
  side: "BUY" | "SELL";
  volume: number;
  priceOpen: number;
  sl: number;
  tp: number;
  profitUsd: number;
  comment: string;
  timeframe?: string;
  strategy?: string;
}

export interface LiveBotDeal {
  deal: number;
  order: number;
  symbol: string;
  price: number;
  volume: number;
  profitUsd: number;
  comment: string;
  time: string;
}

export interface LiveBotHistoryTrade {
  positionId: number;
  symbol: string;
  side: "BUY" | "SELL";
  volume: number;
  entryPrice: number;
  exitPrice: number;
  openTime: string;
  closeTime: string;
  closeTs: number;
  grossProfitUsd?: number;
  feesUsd?: number;
  fundingUsd?: number;
  profitUsd: number;
  roiPct?: number;
  outcome: "WIN" | "LOSS" | "BE";
  tag: string;
  timeframe?: string;
  strategy?: string;
  magic: number;
}

export interface LiveBotSlot {
  timeframe: string;
  strategy: string;
  sl_atr_mult: number;
  tp_atr_mult: number;
  bars?: number;
  qty?: number;
  notionalUsd?: number;
}

export interface LiveBotGuardEvent {
  title: string;
  utc: string;
  category: string;
  fullDay: boolean;
  minutesAway: number;
}

export interface LiveBotGuardStatus {
  enabled: boolean;
  blocked: boolean;
  reason: string | null;
  blockedUntilUtc: string | null;
  spreadPrice: number | null;
  maxSpreadPrice: number;
  barAtrRatio: number | null;
  maxAtrRatio: number;
  eventsLoaded: number;
  nextEvent: LiveBotGuardEvent | null;
}

export interface LiveBotSelectorStatus {
  policy: string;
  minConfidence: number;
  m15Consensus: "BUY" | "SELL" | "NEUTRAL";
  m15Adx: number | null;
  m15EmaBias: "BUY" | "SELL" | "NEUTRAL";
  m15StTrend: "BUY" | "SELL" | "NEUTRAL";
  htfMacro?: "BUY" | "SELL" | "NEUTRAL" | "ANY";
  h1Bias?: "BUY" | "SELL" | "NEUTRAL";
  h4Bias?: "BUY" | "SELL" | "NEUTRAL";
  weekendPaused?: boolean;
  ltfPaused: boolean;
  ltfCooldownUntilUtc: string | null;
}

export interface LiveBotSlotSnapshot {
  slot: string;
  timeframe: string;
  strategy: string;
  barTime: string;
  signal: "BUY" | "SELL" | "HOLD";
  confidence: number;
  rsi: number | null;
  atr: number | null;
  close: number;
  status:
    | "HOLD"
    | "PENDING"
    | "SELECTED"
    | "OUTSCORED"
    | "REJECTED"
    | "SKIPPED_OPEN"
    | "SKIPPED_PAUSED"
    | "SKIPPED_HALTED";
  score: number | null;
  reason: string;
  evaluatedAt: string;
}

export interface LiveBotEvaluatedCandidate {
  slot: string;
  timeframe: string;
  strategy: string;
  side: "BUY" | "SELL";
  barTime: string;
  confidence: number;
  tfWeight: number;
  engineWeight: number;
  score: number;
  rsi: number | null;
  atr: number | null;
  status: "SELECTED" | "OUTSCORED" | "REJECTED";
  reason: string;
}

export interface LiveBotDecision {
  ts: string;
  event: string;
  m15Consensus: string;
  htfMacro: string;
  ltfCooldown: boolean;
  candidatesCount: number;
  eligibleCount: number;
  winner: {
    slot: string;
    timeframe: string;
    strategy: string;
    side: "BUY" | "SELL";
    score: number;
    confidence: number;
  } | null;
  evaluated: LiveBotEvaluatedCandidate[];
}

export interface LiveBotStatus {
  venue?: string;
  status: "RUNNING" | "HALTED" | "STOPPED";
  haltedReason?: string | null;
  symbol?: string;
  budgetUsd?: number;
  notionalUsd?: number;
  demoWalletBalanceUsd?: number;
  maxDrawdownUsd?: number;
  lotSize?: number;
  leverage?: number | null;
  riskReward?: string;
  guardStatus?: LiveBotGuardStatus;
  selectorStatus?: LiveBotSelectorStatus;
  slots?: LiveBotSlot[];
  slotSnapshots?: LiveBotSlotSnapshot[];
  recentDecisions?: LiveBotDecision[];
  allocatedEquityUsd?: number;
  realizedPnlUsd?: number;
  realizedPnlPct?: number;
  floatingPnlUsd?: number;
  floatingPnlPct?: number;
  totalPnlUsd?: number;
  totalPnlPct?: number;
  totalFeesUsd?: number;
  totalFundingUsd?: number;
  spreadUsdPerTrade?: number;
  closedTrades?: number;
  wins?: number;
  losses?: number;
  winRatePct?: number;
  bid?: number | null;
  ask?: number | null;
  updatedAt?: string;
  openPositions?: LiveBotPosition[];
  closedDeals?: LiveBotDeal[];
  botTrades?: LiveBotHistoryTrade[];
  allTrades?: LiveBotHistoryTrade[];
}

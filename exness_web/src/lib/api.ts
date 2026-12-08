import type {
  ChartPayload,
  GoldEnginesPayload,
  GoldOverviewPayload,
  LiveBotStatus,
  StrategyFormValues,
} from "@/types";

export type SupportedSymbol = "XAUUSDm" | "BTCUSDm";

export const SUPPORTED_PAIRS: readonly { symbol: SupportedSymbol; label: string }[] = [
  { symbol: "BTCUSDm", label: "Bitcoin" },
  { symbol: "XAUUSDm", label: "Gold" },
];

export async function fetchMarketChart(
  symbol: SupportedSymbol,
  timeframe: string,
  params: StrategyFormValues,
): Promise<ChartPayload> {
  const query = new URLSearchParams({
    symbol,
    timeframe,
    bars: String(params.bars),
    fast_ema: String(params.fastEma),
    slow_ema: String(params.slowEma),
    supertrend_mult: String(params.supertrendMult),
    strategy: params.strategy,
    use_filters: String(params.useFilters),
    session_only: String(params.sessionOnly),
  });
  const res = await fetch(`/api/chart?${query.toString()}`);
  if (!res.ok) {
    const body = await res.text();
    throw new Error(body || `HTTP ${res.status}`);
  }
  return (await res.json()) as ChartPayload;
}

export async function fetchMarketOverview(
  symbol: SupportedSymbol,
  params: StrategyFormValues,
): Promise<GoldOverviewPayload> {
  const query = new URLSearchParams({
    symbol,
    timeframes: "M5,M15,M30,H1,H4",
    bars: String(Math.min(params.bars, 1000)),
    fast_ema: String(params.fastEma),
    slow_ema: String(params.slowEma),
    supertrend_mult: String(params.supertrendMult),
    strategy: params.strategy,
    use_filters: String(params.useFilters),
    session_only: String(params.sessionOnly),
  });
  const res = await fetch(`/api/overview?${query.toString()}`);
  if (!res.ok) {
    const body = await res.text();
    throw new Error(body || `HTTP ${res.status}`);
  }
  return (await res.json()) as GoldOverviewPayload;
}

export async function fetchBotStatus(): Promise<LiveBotStatus> {
  const res = await fetch("/api/bot/status");
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  return (await res.json()) as LiveBotStatus;
}

export async function toggleBotGuards(
  enabled: boolean,
): Promise<{ ok: boolean; guardsEnabled: boolean; updatedAt: string }> {
  const res = await fetch("/api/bot/guards", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled }),
  });
  if (!res.ok) {
    const body = await res.text();
    throw new Error(body || `HTTP ${res.status}`);
  }
  return (await res.json()) as { ok: boolean; guardsEnabled: boolean; updatedAt: string };
}

export async function fetchGoldEngineStats(): Promise<GoldEnginesPayload> {
  const res = await fetch("/api/gold/engines");
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  return (await res.json()) as GoldEnginesPayload;
}

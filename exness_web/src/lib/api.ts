import type { ChartPayload, GoldOverviewPayload, StrategyFormValues } from "@/types";

export const GOLD_SYMBOL = "XAUUSDm";

export async function fetchGoldChart(
  timeframe: string,
  params: StrategyFormValues,
): Promise<ChartPayload> {
  const query = new URLSearchParams({
    symbol: GOLD_SYMBOL,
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

export async function fetchGoldOverview(params: StrategyFormValues): Promise<GoldOverviewPayload> {
  const query = new URLSearchParams({
    timeframes: "M5,M15,M30,H1,H4",
    bars: String(Math.min(params.bars, 1000)),
    fast_ema: String(params.fastEma),
    slow_ema: String(params.slowEma),
    supertrend_mult: String(params.supertrendMult),
    strategy: params.strategy,
    use_filters: String(params.useFilters),
    session_only: String(params.sessionOnly),
  });
  const res = await fetch(`/api/gold/overview?${query.toString()}`);
  if (!res.ok) {
    const body = await res.text();
    throw new Error(body || `HTTP ${res.status}`);
  }
  return (await res.json()) as GoldOverviewPayload;
}

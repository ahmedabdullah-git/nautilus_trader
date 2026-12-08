import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  Bitcoin,
  Coins,
  Pause,
  Play,
  RefreshCw,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import { useEffect, useState } from "react";
import { GoldEnginesCard } from "@/components/GoldEnginesCard";
import { GoldTimeframeMatrix } from "@/components/GoldTimeframeMatrix";
import { LiveBotCard } from "@/components/LiveBotCard";
import { LiveChart } from "@/components/LiveChart";
import { SignalsTable } from "@/components/SignalsTable";
import { DEFAULT_STRATEGY_PARAMS, StrategyForm } from "@/components/StrategyForm";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import {
  fetchBotStatus,
  fetchGoldEngineStats,
  fetchMarketChart,
  fetchMarketOverview,
  SUPPORTED_PAIRS,
  toggleBotGuards,
  type SupportedSymbol,
} from "@/lib/api";
import type {
  AccountSummary,
  CandlePoint,
  LiveBotPosition,
  LiveTick,
  StrategyFormValues,
} from "@/types";

interface LiveWsSnapshot {
  symbol: string;
  timeframe: string;
  serverTimeMs: number;
  tick: LiveTick | null;
  liveCandle: CandlePoint | null;
  account: AccountSummary | null;
  openPositions: LiveBotPosition[];
  floatingPnlUsd: number;
}

const TIMEFRAMES = ["M1", "M5", "M15", "M30", "H1", "H4", "D1"];

export function App() {
  const [symbol, setSymbol] = useState<SupportedSymbol>("BTCUSDm");
  const [timeframe, setTimeframe] = useState("M15");
  const [params, setParams] = useState<StrategyFormValues>({
    ...DEFAULT_STRATEGY_PARAMS,
    strategy: "vwap_pullback",
  });
  const [showStructure, setShowStructure] = useState(true);
  const [livePolling, setLivePolling] = useState(true);
  const [wsSnap, setWsSnap] = useState<LiveWsSnapshot | null>(null);
  const [wsConnected, setWsConnected] = useState(false);

  const pairMeta = SUPPORTED_PAIRS.find((p) => p.symbol === symbol) ?? SUPPORTED_PAIRS[0];

  useEffect(() => {
    setWsSnap(null);
    if (!livePolling) {
      setWsConnected(false);
      return;
    }
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const url = `${proto}://${window.location.host}/ws/live?symbol=${encodeURIComponent(symbol)}&timeframe=${encodeURIComponent(timeframe)}`;
    let closed = false;
    let ws: WebSocket | null = null;
    let retryTimer: number | null = null;

    const connect = () => {
      if (closed) return;
      ws = new WebSocket(url);
      ws.onopen = () => setWsConnected(true);
      ws.onmessage = (evt) => {
        try {
          const parsed = JSON.parse(String(evt.data)) as LiveWsSnapshot;
          setWsSnap(parsed);
        } catch {
          // ignore malformed frame
        }
      };
      ws.onclose = () => {
        setWsConnected(false);
        if (!closed) {
          retryTimer = window.setTimeout(connect, 1000);
        }
      };
      ws.onerror = () => ws?.close();
    };

    connect();
    return () => {
      closed = true;
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      ws?.close();
    };
  }, [symbol, timeframe, livePolling]);

  const chartQuery = useQuery({
    queryKey: ["market-chart", symbol, timeframe, params],
    queryFn: () => fetchMarketChart(symbol, timeframe, params),
    refetchInterval: livePolling ? 2000 : false,
    placeholderData: keepPreviousData,
  });

  const overviewQuery = useQuery({
    queryKey: ["market-overview", symbol, params],
    queryFn: () => fetchMarketOverview(symbol, params),
    refetchInterval: livePolling ? 6000 : false,
    placeholderData: keepPreviousData,
  });

  const queryClient = useQueryClient();
  const botQuery = useQuery({
    queryKey: ["live-bot-status"],
    queryFn: fetchBotStatus,
    refetchInterval: livePolling ? 3000 : false,
    placeholderData: keepPreviousData,
  });

  const goldEnginesQuery = useQuery({
    queryKey: ["gold-engine-stats"],
    queryFn: fetchGoldEngineStats,
    enabled: symbol === "XAUUSDm",
    staleTime: 60_000,
    placeholderData: keepPreviousData,
  });

  const guardMutation = useMutation({
    mutationFn: (enabled: boolean) => toggleBotGuards(enabled),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["live-bot-status"] });
    },
  });

  const data = chartQuery.data ?? null;
  const overviewItems = overviewQuery.data?.items ?? [];
  const activeWsSnap =
    wsSnap && wsSnap.symbol === symbol && wsSnap.timeframe === timeframe ? wsSnap : null;
  const liveTick = activeWsSnap?.tick ?? data?.tick ?? null;
  const liveAccount = activeWsSnap?.account ?? data?.account ?? null;
  const isBinanceBot = botQuery.data?.venue === "BINANCE_DEMO";
  const mergedBot = botQuery.data
    ? isBinanceBot
      ? botQuery.data
      : {
          ...botQuery.data,
          bid: wsSnap?.tick ? wsSnap.tick.bid : botQuery.data.bid,
          ask: wsSnap?.tick ? wsSnap.tick.ask : botQuery.data.ask,
          openPositions: wsSnap ? wsSnap.openPositions : botQuery.data.openPositions,
          floatingPnlUsd: wsSnap ? wsSnap.floatingPnlUsd : botQuery.data.floatingPnlUsd,
          totalPnlUsd: wsSnap
            ? Number(((botQuery.data.realizedPnlUsd ?? 0) + wsSnap.floatingPnlUsd).toFixed(4))
            : botQuery.data.totalPnlUsd,
          totalPnlPct: wsSnap
            ? Number(
                (
                  (((botQuery.data.realizedPnlUsd ?? 0) + wsSnap.floatingPnlUsd) /
                    (botQuery.data.budgetUsd ?? 100)) *
                  100
                ).toFixed(2),
              )
            : botQuery.data.totalPnlPct,
          floatingPnlPct: wsSnap
            ? Number(((wsSnap.floatingPnlUsd / (botQuery.data.budgetUsd ?? 100)) * 100).toFixed(2))
            : botQuery.data.floatingPnlPct,
          allocatedEquityUsd: wsSnap
            ? Number(
                (
                  (botQuery.data.budgetUsd ?? 100) +
                  (botQuery.data.realizedPnlUsd ?? 0) +
                  wsSnap.floatingPnlUsd
                ).toFixed(2),
              )
            : botQuery.data.allocatedEquityUsd,
        }
    : null;
  const liveOpenPosition = mergedBot?.openPositions?.[0] ?? null;
  const lastUpdated = activeWsSnap
    ? new Date(activeWsSnap.serverTimeMs).toLocaleTimeString()
    : chartQuery.dataUpdatedAt
      ? new Date(chartQuery.dataUpdatedAt).toLocaleTimeString()
      : "--";

  return (
    <div className="mx-auto flex max-w-[1560px] flex-col gap-3 p-4">
      <Card>
        <CardContent className="flex flex-wrap items-center justify-between gap-3 p-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <span
              className={`h-2.5 w-2.5 rounded-full ${
                livePolling && !chartQuery.isError
                  ? "bg-emerald-400 shadow-[0_0_8px_#34d399]"
                  : "bg-slate-500"
              }`}
            />

            <div className="flex items-center gap-1 rounded-md border border-border bg-background p-0.5">
              {SUPPORTED_PAIRS.map((pair) => (
                <Button
                  key={pair.symbol}
                  type="button"
                  size="sm"
                  variant={pair.symbol === symbol ? "default" : "ghost"}
                  onClick={() => setSymbol(pair.symbol)}
                >
                  {pair.symbol === "XAUUSDm" ? (
                    <Coins className="h-3.5 w-3.5" />
                  ) : (
                    <Bitcoin className="h-3.5 w-3.5" />
                  )}
                  {pair.label} ({pair.symbol})
                </Button>
              ))}
            </div>

            {liveAccount && (
              <Badge variant="secondary" className="font-mono">
                #{liveAccount.login} · {liveAccount.server} · ${liveAccount.equity.toFixed(2)}{" "}
                {liveAccount.currency}
              </Badge>
            )}
            {liveTick && (
              <Badge variant="gold" className="font-mono">
                BID {liveTick.bid.toFixed(2)} / ASK {liveTick.ask.toFixed(2)}
              </Badge>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1 rounded-md border border-border bg-background p-0.5">
              {TIMEFRAMES.map((tf) => (
                <Button
                  key={tf}
                  type="button"
                  size="sm"
                  variant={tf === timeframe ? "default" : "ghost"}
                  onClick={() => setTimeframe(tf)}
                >
                  {tf}
                </Button>
              ))}
            </div>

            <Button
              type="button"
              size="sm"
              variant={showStructure ? "default" : "outline"}
              onClick={() => setShowStructure((prev) => !prev)}
            >
              BOS / CHoCH
            </Button>

            <Button
              type="button"
              size="sm"
              variant={livePolling ? "success" : "outline"}
              onClick={() => setLivePolling((prev) => !prev)}
            >
              {livePolling ? <Play className="h-3 w-3" /> : <Pause className="h-3 w-3" />}
              {livePolling ? (wsConnected ? "WS 250ms" : "LIVE 2s") : "PAUSED"}
            </Button>

            <Button
              type="button"
              size="icon"
              variant="outline"
              title="Refresh now"
              onClick={() => {
                void chartQuery.refetch();
                void overviewQuery.refetch();
              }}
            >
              <RefreshCw className={`h-3.5 w-3.5 ${chartQuery.isFetching ? "animate-spin" : ""}`} />
            </Button>
          </div>
        </CardContent>
      </Card>

      <div className="grid grid-cols-1 items-start gap-3 lg:grid-cols-[260px_minmax(0,1fr)]">
        <GoldTimeframeMatrix
          symbol={symbol}
          label={pairMeta.label}
          items={overviewItems}
          activeTimeframe={timeframe}
          onSelectTimeframe={setTimeframe}
        />

        <div className="flex min-w-0 flex-col gap-3">
          {symbol === "XAUUSDm" ? (
            <GoldEnginesCard
              data={goldEnginesQuery.data ?? null}
              activeStrategy={params.strategy}
              activeTimeframe={timeframe}
              onSelectEngine={(strategy, tf, dayTrade) => {
                setTimeframe(tf);
                setParams((prev) => ({
                  ...prev,
                  strategy,
                  sessionOnly: dayTrade,
                }));
              }}
            />
          ) : (
            <LiveBotCard
              bot={mergedBot}
              onToggleGuards={(enabled) => guardMutation.mutate(enabled)}
              togglingGuards={guardMutation.isPending}
            />
          )}

          <StrategyForm
            key={`${params.strategy}-${params.sessionOnly}`}
            values={params}
            onApply={setParams}
          />

          {chartQuery.isError && (
            <div className="rounded-lg border border-rose-500/50 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              API error:{" "}
              {chartQuery.error instanceof Error
                ? chartQuery.error.message
                : `Failed to load ${pairMeta.label} data`}
            </div>
          )}

          {data && (
            <div className="grid grid-cols-2 gap-2.5 xl:grid-cols-5">
              <Card>
                <CardContent className="p-3">
                  <div className="text-[11px] uppercase tracking-wider text-muted-foreground">
                    {pairMeta.label} Signal ({data.timeframe})
                  </div>
                  <div className="mt-1 flex items-center gap-1.5 text-base font-bold">
                    {data.regime.trend === "BULL" ? (
                      <TrendingUp className="h-4 w-4 text-emerald-400" />
                    ) : (
                      <TrendingDown className="h-4 w-4 text-rose-400" />
                    )}
                    <span
                      className={
                        data.regime.signalStrength.includes("BUY")
                          ? "text-emerald-400"
                          : data.regime.signalStrength.includes("SELL")
                            ? "text-rose-400"
                            : "text-amber-300"
                      }
                    >
                      {data.regime.signalStrength}
                    </span>
                  </div>
                  <div className="mt-0.5 text-[11px] text-muted-foreground">
                    Bias:{" "}
                    <span
                      className={
                        data.regime.trend === "BULL"
                          ? "font-semibold text-emerald-400"
                          : "font-semibold text-rose-400"
                      }
                    >
                      {data.regime.trend} ({data.regime.confidence}%)
                    </span>
                    {data.signals.length > 0 && (
                      <>
                        {" "}
                        · Last:{" "}
                        <span className="font-mono text-foreground">
                          {data.signals[data.signals.length - 1].side}
                        </span>
                      </>
                    )}
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardContent className="p-3">
                  <div className="text-[11px] uppercase tracking-wider text-muted-foreground">
                    MTF Trend (M5 / M15 / H1)
                  </div>
                  <div className="mt-1.5 flex flex-wrap gap-1">
                    {(["M5", "M15", "H1"] as const).map((tf) => {
                      const dir = data.regime.mtf[tf] ?? "FLAT";
                      return (
                        <Badge
                          key={tf}
                          variant={dir === "BULL" ? "bull" : dir === "BEAR" ? "bear" : "outline"}
                        >
                          {tf}:{dir}
                        </Badge>
                      );
                    })}
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardContent className="p-3">
                  <div className="text-[11px] uppercase tracking-wider text-muted-foreground">
                    Regime (Hurst / ADX / RSI)
                  </div>
                  <div className="mt-1 flex items-center gap-1.5 text-sm font-semibold">
                    <Activity className="h-3.5 w-3.5 text-amber-400" />
                    {data.regime.marketMode} (H={data.regime.hurst}) · ADX {data.regime.adx} · RSI{" "}
                    {data.regime.rsi}
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardContent className="p-3">
                  <div
                    className="text-[11px] uppercase tracking-wider text-muted-foreground"
                    title={`Every signal of this engine on the last ${data.summary.barsAnalyzed} ${data.timeframe} bars. The live bot's entry gates are not applied.`}
                  >
                    Win Rate ({data.timeframe} · {data.summary.totalSignals} signals)
                  </div>
                  <div className="mt-1 text-base font-bold">
                    {data.summary.winRatePct.toFixed(1)}%{" "}
                    <span className="text-xs font-normal text-muted-foreground">
                      ({data.summary.wins}W / {data.summary.losses}L)
                    </span>
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardContent className="p-3">
                  <div className="text-[11px] uppercase tracking-wider text-muted-foreground">
                    Net PnL (Net Spread) · {lastUpdated}
                  </div>
                  <div
                    className={`mt-1 font-mono text-base font-bold ${
                      data.summary.netPnlPrice >= 0 ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {data.summary.netPnlPrice >= 0 ? "+" : ""}
                    {data.summary.netPnlPrice.toFixed(2)}{" "}
                    {data.summary.netPnlPct !== undefined && (
                      <span className="text-xs">
                        ({data.summary.netPnlPct >= 0 ? "+" : ""}
                        {data.summary.netPnlPct.toFixed(2)}%)
                      </span>
                    )}{" "}
                    · PF{" "}
                    {data.summary.profitFactor !== null
                      ? data.summary.profitFactor.toFixed(2)
                      : "∞"}
                  </div>
                </CardContent>
              </Card>
            </div>
          )}

          <Card>
            <CardContent className="p-2">
              <LiveChart
                key={symbol}
                data={data && data.symbol === symbol ? data : null}
                liveCandle={activeWsSnap?.liveCandle ?? null}
                openPosition={liveOpenPosition}
                showStructure={showStructure}
              />
            </CardContent>
          </Card>

          <SignalsTable label={pairMeta.label} signals={data?.signals ?? []} />
        </div>
      </div>
    </div>
  );
}

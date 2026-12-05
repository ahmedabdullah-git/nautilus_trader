import { Bot, ShieldAlert, Target } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { LiveBotPosition, LiveBotStatus } from "@/types";

interface LiveBotCardProps {
  bot: LiveBotStatus | null;
}

function positionStats(pos: LiveBotPosition, currentPrice: number | null) {
  const isBuy = pos.side === "BUY";
  const slDist = Math.abs(pos.priceOpen - pos.sl);
  const tpDist = Math.abs(pos.tp - pos.priceOpen);
  // For BTCUSDm/XAUUSDm contract=1/100; approximate USD risk/reward from lot*dist for BTCUSDm
  const riskUsd = pos.symbol.includes("XAU") ? slDist * pos.volume * 100 : slDist * pos.volume;
  const rewardUsd = pos.symbol.includes("XAU") ? tpDist * pos.volume * 100 : tpDist * pos.volume;
  const rr = slDist > 0 ? tpDist / slDist : 0;

  let progressPct = 50;
  if (currentPrice !== null && pos.tp !== pos.sl) {
    const totalSpan = Math.abs(pos.tp - pos.sl);
    const fromSl = isBuy ? currentPrice - pos.sl : pos.sl - currentPrice;
    progressPct = Math.max(0, Math.min(100, (fromSl / totalSpan) * 100));
  }
  return { riskUsd, rewardUsd, rr, progressPct };
}

export function LiveBotCard({ bot }: LiveBotCardProps) {
  if (!bot || bot.status === "STOPPED") {
    return (
      <Card>
        <CardContent className="flex items-center justify-between p-3 text-xs text-muted-foreground">
          <div className="flex items-center gap-2">
            <Bot className="h-4 w-4" />
            <span>Live Demo Auto-Tester ($100 BTCUSDm budget) is stopped.</span>
          </div>
          <Badge variant="outline">STOPPED</Badge>
        </CardContent>
      </Card>
    );
  }

  const pnl = bot.totalPnlUsd ?? 0;
  const openPos = bot.openPositions ?? [];
  const activePos = openPos[0] ?? null;
  const closedDeals = bot.closedDeals ?? [];
  const currentPrice = activePos
    ? activePos.side === "BUY"
      ? (bot.bid ?? null)
      : (bot.ask ?? bot.bid ?? null)
    : null;
  const posMeta = activePos ? positionStats(activePos, currentPrice) : null;

  return (
    <Card className="border-amber-400/30">
      <CardHeader className="flex-row flex-wrap items-center justify-between gap-2 space-y-0 pb-2">
        <CardTitle className="flex items-center gap-2 text-amber-300">
          <Bot className="h-4 w-4" />
          Live Demo Bot · {bot.symbol} (${(bot.budgetUsd ?? 100).toFixed(0)} · {bot.lotSize ?? 0.01}{" "}
          lot · {bot.riskReward ?? "1:2"} RR
          {bot.leverage ? ` · 1:${bot.leverage}` : ""})
        </CardTitle>
        <div className="flex items-center gap-2">
          <Badge variant="secondary">M15 VWAP · M5 Ichimoku · M1 VWAP (2×SL / 4×TP)</Badge>
          <Badge variant={bot.status === "RUNNING" ? "bull" : "bear"}>{bot.status}</Badge>
        </div>
      </CardHeader>
      <CardContent className="flex flex-col gap-2.5 pt-1">
        {bot.haltedReason && (
          <div className="flex items-center gap-2 rounded-md border border-rose-500/40 bg-rose-500/10 px-2.5 py-1.5 text-xs text-rose-300">
            <ShieldAlert className="h-4 w-4" />
            <span>{bot.haltedReason}</span>
          </div>
        )}

        <div className="grid grid-cols-2 gap-2 sm:grid-cols-5 text-xs">
          <div className="rounded-md border border-border/60 bg-background/60 p-2">
            <div className="text-[10px] uppercase text-muted-foreground">Allocated Equity</div>
            <div className="mt-0.5 font-mono text-sm font-bold">
              ${(bot.allocatedEquityUsd ?? 100).toFixed(2)}
            </div>
          </div>
          <div className="rounded-md border border-border/60 bg-background/60 p-2">
            <div className="text-[10px] uppercase text-muted-foreground">Total PnL</div>
            <div
              className={`mt-0.5 font-mono text-sm font-bold ${
                pnl >= 0 ? "text-emerald-400" : "text-rose-400"
              }`}
            >
              {pnl >= 0 ? "+" : ""}${pnl.toFixed(2)}
            </div>
          </div>
          <div className="rounded-md border border-border/60 bg-background/60 p-2">
            <div className="text-[10px] uppercase text-muted-foreground">Realized / Float</div>
            <div className="mt-0.5 font-mono text-xs">
              ${(bot.realizedPnlUsd ?? 0).toFixed(2)} / ${(bot.floatingPnlUsd ?? 0).toFixed(2)}
            </div>
          </div>
          <div className="rounded-md border border-border/60 bg-background/60 p-2">
            <div className="text-[10px] uppercase text-muted-foreground">Live Win Rate</div>
            <div className="mt-0.5 text-sm font-bold">
              {(bot.winRatePct ?? 0).toFixed(1)}% ({bot.wins ?? 0}W/{bot.losses ?? 0}L)
            </div>
          </div>
          <div className="rounded-md border border-border/60 bg-background/60 p-2">
            <div className="text-[10px] uppercase text-muted-foreground">Current Position</div>
            <div className="mt-0.5 text-xs font-semibold">
              {activePos ? (
                <span className={activePos.side === "BUY" ? "text-emerald-400" : "text-rose-400"}>
                  {activePos.side} {activePos.volume} @ {activePos.priceOpen.toFixed(2)}
                </span>
              ) : (
                "FLAT (watching)"
              )}
            </div>
          </div>
        </div>

        {activePos && posMeta && (
          <div className="flex flex-col gap-2 rounded-lg border border-amber-400/35 bg-background/80 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2">
                <Target className="h-3.5 w-3.5 text-amber-400" />
                <span className="font-semibold">Open Position #{activePos.ticket}</span>
                <Badge variant={activePos.side === "BUY" ? "bull" : "bear"}>{activePos.side}</Badge>
                <Badge variant="outline" className="font-mono">
                  {activePos.volume} lot
                </Badge>
                {activePos.comment && (
                  <Badge variant="secondary" className="font-mono">
                    {activePos.comment}
                  </Badge>
                )}
              </div>
              <span
                className={`font-mono text-sm font-bold ${
                  activePos.profitUsd >= 0 ? "text-emerald-400" : "text-rose-400"
                }`}
              >
                {activePos.profitUsd >= 0 ? "+" : ""}${activePos.profitUsd.toFixed(2)}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2 sm:grid-cols-5 text-xs font-mono">
              <div className="rounded border border-border/50 bg-card/70 px-2 py-1.5">
                <div className="text-[10px] font-sans uppercase text-muted-foreground">Entry</div>
                <div className="font-semibold text-amber-300">{activePos.priceOpen.toFixed(2)}</div>
              </div>
              <div className="rounded border border-border/50 bg-card/70 px-2 py-1.5">
                <div className="text-[10px] font-sans uppercase text-muted-foreground">Current</div>
                <div className="font-semibold">
                  {currentPrice !== null ? currentPrice.toFixed(2) : "--"}
                </div>
              </div>
              <div className="rounded border border-rose-500/30 bg-rose-500/5 px-2 py-1.5">
                <div className="text-[10px] font-sans uppercase text-rose-300">Stop Loss (SL)</div>
                <div className="font-semibold text-rose-400">
                  {activePos.sl > 0 ? activePos.sl.toFixed(2) : "None"}{" "}
                  <span className="text-[10px] opacity-80">(-${posMeta.riskUsd.toFixed(2)})</span>
                </div>
              </div>
              <div className="rounded border border-emerald-500/30 bg-emerald-500/5 px-2 py-1.5">
                <div className="text-[10px] font-sans uppercase text-emerald-300">
                  Take Profit (TP)
                </div>
                <div className="font-semibold text-emerald-400">
                  {activePos.tp > 0 ? activePos.tp.toFixed(2) : "None"}{" "}
                  <span className="text-[10px] opacity-80">(+${posMeta.rewardUsd.toFixed(2)})</span>
                </div>
              </div>
              <div className="rounded border border-border/50 bg-card/70 px-2 py-1.5">
                <div className="text-[10px] font-sans uppercase text-muted-foreground">
                  R:R Ratio
                </div>
                <div className="font-semibold text-foreground">1 : {posMeta.rr.toFixed(2)}</div>
              </div>
            </div>

            <div className="flex items-center gap-2 text-[10px] font-mono text-muted-foreground">
              <span className="text-rose-400">SL {activePos.sl.toFixed(2)}</span>
              <div className="relative h-2 flex-1 overflow-hidden rounded-full bg-secondary">
                <div
                  className={`h-full transition-all ${
                    activePos.profitUsd >= 0 ? "bg-emerald-400" : "bg-rose-400"
                  }`}
                  style={{ width: `${posMeta.progressPct}%` }}
                />
              </div>
              <span className="text-emerald-400">TP {activePos.tp.toFixed(2)}</span>
            </div>
          </div>
        )}

        {closedDeals.length > 0 && (
          <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground">
            <span>Last closed deals:</span>
            {closedDeals.slice(-5).map((d) => (
              <Badge
                key={d.deal}
                variant={d.profitUsd >= 0 ? "bull" : "bear"}
                className="font-mono"
              >
                {d.time.slice(11, 16)} {d.profitUsd >= 0 ? "+" : ""}${d.profitUsd.toFixed(2)}
              </Badge>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

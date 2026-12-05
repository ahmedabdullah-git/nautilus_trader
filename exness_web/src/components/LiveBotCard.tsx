import { Bot, ShieldAlert } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { LiveBotStatus } from "@/types";

interface LiveBotCardProps {
  bot: LiveBotStatus | null;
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
  const closedDeals = bot.closedDeals ?? [];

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
            <div className="text-[10px] uppercase text-muted-foreground">Open Position</div>
            <div className="mt-0.5 text-xs font-semibold">
              {openPos.length > 0
                ? `${openPos[0].side} @ ${openPos[0].priceOpen.toFixed(2)}`
                : "FLAT (watching)"}
            </div>
          </div>
        </div>

        {openPos.length > 0 && (
          <div className="flex flex-wrap items-center gap-3 rounded-md border border-emerald-500/30 bg-emerald-500/5 px-2.5 py-1.5 text-xs font-mono">
            <Badge variant={openPos[0].side === "BUY" ? "bull" : "bear"}>{openPos[0].side}</Badge>
            <span>#{openPos[0].ticket}</span>
            <span>Entry {openPos[0].priceOpen.toFixed(2)}</span>
            <span className="text-rose-400">SL {openPos[0].sl.toFixed(2)}</span>
            <span className="text-emerald-400">TP {openPos[0].tp.toFixed(2)}</span>
            <span className={openPos[0].profitUsd >= 0 ? "text-emerald-400" : "text-rose-400"}>
              Float {openPos[0].profitUsd >= 0 ? "+" : ""}${openPos[0].profitUsd.toFixed(2)}
            </span>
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

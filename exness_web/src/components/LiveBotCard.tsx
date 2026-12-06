import {
  Bot,
  ChevronDown,
  ChevronUp,
  History,
  ListFilter,
  ShieldAlert,
  ShieldCheck,
  ShieldOff,
  Target,
} from "lucide-react";
import { useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type { LiveBotPosition, LiveBotSlot, LiveBotStatus } from "@/types";

const SLOT_SHORT_LABELS: Record<string, string> = {
  cci_hook: "CCI",
  stoch_pullback: "Stoch",
  vwap_pullback: "VWAP",
  alligator_aroon_adx: "Alligator",
  vidya_macd: "VIDYA+MACD",
  donchian_vhf: "Donchian+VHF",
  kama_hma: "KAMA+HMA",
  ichimoku_tenkan: "Ichimoku",
};

function formatSlotsBadge(slots?: LiveBotSlot[]): string {
  if (!slots || slots.length === 0) {
    return "M15 CCI · M5 Alligator · M1 Stoch (2×SL / 4×TP)";
  }
  const list = slots
    .map((s) => {
      const label = `${s.timeframe} ${SLOT_SHORT_LABELS[s.strategy] ?? s.strategy}`;
      return s.qty !== undefined ? `${label} ${s.qty}` : label;
    })
    .join(" · ");
  const sl = slots[0].sl_atr_mult;
  const tp = slots[0].tp_atr_mult;
  return `${list} (${sl}×SL / ${tp}×TP)`;
}

/** Smallest and largest value among the slots, or null when they all share one (or report none). */
function slotRange(
  slots: LiveBotSlot[] | undefined,
  pick: (slot: LiveBotSlot) => number | undefined,
): [number, number] | null {
  const values = (slots ?? []).map(pick).filter((v): v is number => v !== undefined);
  if (values.length === 0) {
    return null;
  }
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  return lo === hi ? null : [lo, hi];
}

function formatSignedUsd(value: number): string {
  return `${value >= 0 ? "+" : "-"}$${Math.abs(value).toFixed(2)}`;
}

interface LiveBotCardProps {
  bot: LiveBotStatus | null;
  onToggleGuards?: (enabled: boolean) => void;
  togglingGuards?: boolean;
}

function positionStats(pos: LiveBotPosition, currentPrice: number | null) {
  const isBuy = pos.side === "BUY";
  const slDist = Math.abs(pos.priceOpen - pos.sl);
  const tpDist = Math.abs(pos.tp - pos.priceOpen);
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

export function LiveBotCard({ bot, onToggleGuards, togglingGuards }: LiveBotCardProps) {
  const [showHistory, setShowHistory] = useState(false);
  const [showDecisions, setShowDecisions] = useState(false);
  const [historyScope, setHistoryScope] = useState<"bot" | "all">("bot");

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

  const isBinance = bot.venue === "BINANCE_DEMO";
  const pnl = bot.totalPnlUsd ?? 0;
  const budget = bot.budgetUsd ?? 100;
  const pnlPct = bot.totalPnlPct ?? (budget > 0 ? (pnl / budget) * 100 : 0);
  const realizedPct =
    bot.realizedPnlPct ?? (budget > 0 ? ((bot.realizedPnlUsd ?? 0) / budget) * 100 : 0);
  const floatingPct =
    bot.floatingPnlPct ?? (budget > 0 ? ((bot.floatingPnlUsd ?? 0) / budget) * 100 : 0);
  const totalFees = bot.totalFeesUsd ?? 0;
  const totalFunding = bot.totalFundingUsd ?? 0;
  const lotRange = slotRange(bot.slots, (slot) => slot.qty);
  const notionalRange = slotRange(bot.slots, (slot) => slot.notionalUsd);
  const spreadUsd = bot.spreadUsdPerTrade ?? null;
  const openPos = bot.openPositions ?? [];
  const activePos = openPos[0] ?? null;
  const botTrades = bot.botTrades ?? [];
  const allTrades = bot.allTrades ?? [];
  const visibleTrades = historyScope === "bot" ? botTrades : allTrades;
  const slotSnapshots = bot.slotSnapshots ?? [];
  const recentDecisions = bot.recentDecisions ?? [];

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
          {isBinance ? "Binance Demo Bot" : "Live Demo Bot"} · {bot.symbol} ($
          {(bot.budgetUsd ?? 100).toFixed(0)} ·{" "}
          {lotRange ? `${lotRange[0]}–${lotRange[1]}` : (bot.lotSize ?? 0.01)}{" "}
          {isBinance ? "BTC" : "lot"}
          {isBinance && bot.notionalUsd
            ? ` · ${bot.leverage ?? 10}× ($${
                notionalRange
                  ? `${notionalRange[0].toFixed(0)}–$${notionalRange[1].toFixed(0)}`
                  : bot.notionalUsd.toFixed(0)
              } pos)`
            : bot.leverage
              ? ` · 1:${bot.leverage}`
              : ""}{" "}
          · {bot.riskReward ?? "1:2"} RR)
        </CardTitle>
        <div className="flex flex-wrap items-center gap-2">
          <Badge variant="secondary">{formatSlotsBadge(bot.slots)}</Badge>
          {bot.selectorStatus && (
            <Badge
              variant={
                bot.selectorStatus.m15Consensus === "BUY"
                  ? "bull"
                  : bot.selectorStatus.m15Consensus === "SELL"
                    ? "bear"
                    : "outline"
              }
              title={`Policy D (conf>=${bot.selectorStatus.minConfidence}%): M15 Boss=${bot.selectorStatus.m15Consensus} (ADX ${bot.selectorStatus.m15Adx ?? "--"}, EMA ${bot.selectorStatus.m15EmaBias}, ST ${bot.selectorStatus.m15StTrend})`}
            >
              M15 Boss: {bot.selectorStatus.m15Consensus}
              {bot.selectorStatus.m15Adx !== null
                ? ` · ADX ${bot.selectorStatus.m15Adx.toFixed(0)}`
                : ""}
            </Badge>
          )}
          {bot.selectorStatus?.htfMacro && bot.selectorStatus.htfMacro !== "ANY" && (
            <Badge
              variant={
                bot.selectorStatus.htfMacro === "BUY"
                  ? "bull"
                  : bot.selectorStatus.htfMacro === "SELL"
                    ? "bear"
                    : "outline"
              }
              title={`Macro gate: H4 EMA200=${bot.selectorStatus.h4Bias ?? "--"} · H1 EMA50/200=${bot.selectorStatus.h1Bias ?? "--"}`}
            >
              H4/H1: {bot.selectorStatus.htfMacro}
            </Badge>
          )}
          {bot.selectorStatus?.weekendPaused && (
            <Badge variant="gold" title="Mon-Fri only: Sat/Sun weekend chop skipped automatically">
              WEEKEND PAUSE
            </Badge>
          )}
          {bot.selectorStatus?.ltfPaused && bot.selectorStatus.ltfCooldownUntilUtc && (
            <Badge variant="gold" title="90m M1/M5 cooldown after stop-out (M15 stays live)">
              M1/M5 Cool {bot.selectorStatus.ltfCooldownUntilUtc.slice(11, 16)} UTC
            </Badge>
          )}
          {bot.guardStatus && (
            <Button
              type="button"
              size="sm"
              disabled={togglingGuards}
              variant={
                !bot.guardStatus.enabled
                  ? "outline"
                  : bot.guardStatus.blocked
                    ? "destructive"
                    : "outline"
              }
              onClick={() => onToggleGuards?.(!bot.guardStatus?.enabled)}
              title={
                !bot.guardStatus.enabled
                  ? "Safety guards OFF (news blackout & spread/ATR shock breaker disabled). Click to turn ON."
                  : bot.guardStatus.blocked
                    ? `${bot.guardStatus.reason ?? "Guard active"} — Click to disable guards`
                    : `Guards ARMED (max spread $${bot.guardStatus.maxSpreadPrice}, max ${bot.guardStatus.maxAtrRatio}x ATR) — Click to turn OFF`
              }
            >
              {!bot.guardStatus.enabled ? (
                <ShieldOff className="h-3.5 w-3.5 text-muted-foreground" />
              ) : bot.guardStatus.blocked ? (
                <ShieldAlert className="h-3.5 w-3.5" />
              ) : (
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
              )}
              {!bot.guardStatus.enabled
                ? "Guards: OFF"
                : bot.guardStatus.blocked
                  ? "GUARD PAUSE"
                  : "Guards: ON"}
            </Button>
          )}
          <Button
            type="button"
            size="sm"
            variant={showDecisions ? "default" : "outline"}
            onClick={() => setShowDecisions((prev) => !prev)}
          >
            <ListFilter className="h-3.5 w-3.5" />
            Decisions ({recentDecisions.length})
            {showDecisions ? (
              <ChevronUp className="h-3.5 w-3.5" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5" />
            )}
          </Button>
          <Button
            type="button"
            size="sm"
            variant={showHistory ? "default" : "outline"}
            onClick={() => setShowHistory((prev) => !prev)}
          >
            <History className="h-3.5 w-3.5" />
            Past Trades ({botTrades.length} / {allTrades.length})
            {showHistory ? (
              <ChevronUp className="h-3.5 w-3.5" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5" />
            )}
          </Button>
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

        {bot.guardStatus?.blocked && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-xs text-amber-200">
            <div className="flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-amber-400" />
              <span>
                <strong>New Entries Paused:</strong> {bot.guardStatus.reason}
              </span>
            </div>
            {bot.guardStatus.blockedUntilUtc && (
              <span className="font-mono text-[11px] text-amber-300">
                Until {bot.guardStatus.blockedUntilUtc.slice(11, 16)} UTC
              </span>
            )}
          </div>
        )}

        {bot.guardStatus?.enabled && !bot.guardStatus.blocked && bot.guardStatus.nextEvent && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border/50 bg-background/40 px-2.5 py-1 text-[11px] text-muted-foreground">
            <span className="flex items-center gap-1.5">
              <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
              Next USD High-Impact Event:{" "}
              <strong className="text-foreground">{bot.guardStatus.nextEvent.title}</strong>
            </span>
            <span className="font-mono">
              {bot.guardStatus.nextEvent.utc.slice(0, 16).replace("T", " ")} UTC
            </span>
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
            <div className="text-[10px] uppercase text-muted-foreground">Total Net PnL</div>
            <div
              className={`mt-0.5 font-mono text-sm font-bold ${
                pnl >= 0 ? "text-emerald-400" : "text-rose-400"
              }`}
            >
              {pnl >= 0 ? "+" : ""}${pnl.toFixed(2)}{" "}
              <span className="text-xs font-semibold">
                ({pnlPct >= 0 ? "+" : ""}
                {pnlPct.toFixed(2)}%)
              </span>
            </div>
          </div>
          <div className="rounded-md border border-border/60 bg-background/60 p-2">
            <div className="text-[10px] uppercase text-muted-foreground">
              Realized / Float · Fees
            </div>
            <div className="mt-0.5 font-mono text-xs">
              ${(bot.realizedPnlUsd ?? 0).toFixed(2)} ({realizedPct >= 0 ? "+" : ""}
              {realizedPct.toFixed(1)}%) / ${(bot.floatingPnlUsd ?? 0).toFixed(2)} (
              {floatingPct >= 0 ? "+" : ""}
              {floatingPct.toFixed(1)}%)
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-muted-foreground">
              Comm/Fee: ${Math.abs(totalFees).toFixed(2)}
              {Math.abs(totalFunding) >= 0.005 ? ` · Funding ${formatSignedUsd(totalFunding)}` : ""}
              {spreadUsd !== null ? ` · Spread ~${spreadUsd.toFixed(2)}/trade` : ""}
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
                  {activePos.volume} {isBinance ? "BTC" : "lot"}
                </Badge>
                {activePos.timeframe && (
                  <Badge variant="gold" className="font-mono">
                    {activePos.timeframe}
                  </Badge>
                )}
                {activePos.strategy && <Badge variant="secondary">{activePos.strategy}</Badge>}
                {!activePos.strategy && activePos.comment && (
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
                {activePos.profitUsd >= 0 ? "+" : ""}${activePos.profitUsd.toFixed(2)} (
                {activePos.profitUsd >= 0 ? "+" : ""}
                {((activePos.profitUsd / budget) * 100).toFixed(2)}%)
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
                  <span className="text-[10px] opacity-80">
                    (-${posMeta.riskUsd.toFixed(2)} / -
                    {((posMeta.riskUsd / budget) * 100).toFixed(1)}%)
                  </span>
                </div>
              </div>
              <div className="rounded border border-emerald-500/30 bg-emerald-500/5 px-2 py-1.5">
                <div className="text-[10px] font-sans uppercase text-emerald-300">
                  Take Profit (TP)
                </div>
                <div className="font-semibold text-emerald-400">
                  {activePos.tp > 0 ? activePos.tp.toFixed(2) : "None"}{" "}
                  <span className="text-[10px] opacity-80">
                    (+${posMeta.rewardUsd.toFixed(2)} / +
                    {((posMeta.rewardUsd / budget) * 100).toFixed(1)}%)
                  </span>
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

        {showDecisions && (
          <div className="flex flex-col gap-2.5 rounded-lg border border-border bg-background/70 p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-foreground">
                Live Slot Scanner &amp; Signal Comparisons
              </span>
              <span className="font-mono text-[11px] text-muted-foreground">
                Score = Conf + TF (M15 +20 / M5 +10 / M1 +0) + Engine (CCI +12 / Allig +8 / Stoch
                +4)
              </span>
            </div>

            {slotSnapshots.length > 0 && (
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                {slotSnapshots.map((snap) => (
                  <div
                    key={snap.slot}
                    className="rounded-md border border-border/60 bg-card/70 p-2 font-mono"
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="font-semibold text-foreground">
                        {snap.timeframe} {SLOT_SHORT_LABELS[snap.strategy] ?? snap.strategy}
                      </span>
                      <Badge
                        variant={
                          snap.status === "SELECTED"
                            ? "bull"
                            : snap.status === "REJECTED"
                              ? "bear"
                              : snap.status === "OUTSCORED"
                                ? "gold"
                                : "outline"
                        }
                      >
                        {snap.signal === "HOLD" ? snap.status : `${snap.signal} · ${snap.status}`}
                      </Badge>
                    </div>
                    <div className="mt-1 flex flex-wrap gap-x-2 text-[11px] text-muted-foreground">
                      <span>Bar {snap.barTime.slice(5)}</span>
                      <span>Conf {snap.confidence}%</span>
                      {snap.rsi !== null && <span>RSI {snap.rsi}</span>}
                      {snap.atr !== null && <span>ATR ${snap.atr}</span>}
                    </div>
                    <div className="mt-1 font-sans text-[11px] text-muted-foreground">
                      {snap.reason}
                    </div>
                  </div>
                ))}
              </div>
            )}

            {recentDecisions.length === 0 ? (
              <div className="py-3 text-center text-xs text-muted-foreground">
                No BUY/SELL triggers evaluated yet — every closed-bar candidate comparison will
                appear here.
              </div>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Time (UTC)</TableHead>
                    <TableHead>Gates</TableHead>
                    <TableHead>Candidate</TableHead>
                    <TableHead>Side</TableHead>
                    <TableHead>Score</TableHead>
                    <TableHead>Outcome</TableHead>
                    <TableHead>Reason</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {recentDecisions.flatMap((dec) =>
                    dec.evaluated.map((cand, idx) => (
                      <TableRow key={`${dec.ts}-${cand.slot}-${idx}`}>
                        <TableCell className="font-mono text-muted-foreground">
                          {dec.ts.slice(11, 19)}
                        </TableCell>
                        <TableCell className="font-mono text-[11px] text-muted-foreground">
                          H4/H1:{dec.htfMacro} · M15:{dec.m15Consensus}
                        </TableCell>
                        <TableCell className="font-mono font-semibold">
                          {cand.timeframe} {SLOT_SHORT_LABELS[cand.strategy] ?? cand.strategy}
                        </TableCell>
                        <TableCell>
                          <Badge variant={cand.side === "BUY" ? "bull" : "bear"}>{cand.side}</Badge>
                        </TableCell>
                        <TableCell className="font-mono">
                          {cand.score}{" "}
                          <span className="text-[10px] text-muted-foreground">
                            ({cand.confidence}+{cand.tfWeight}+{cand.engineWeight})
                          </span>
                        </TableCell>
                        <TableCell>
                          <Badge
                            variant={
                              cand.status === "SELECTED"
                                ? "bull"
                                : cand.status === "OUTSCORED"
                                  ? "gold"
                                  : "bear"
                            }
                          >
                            {cand.status}
                          </Badge>
                        </TableCell>
                        <TableCell className="text-muted-foreground">{cand.reason}</TableCell>
                      </TableRow>
                    )),
                  )}
                </TableBody>
              </Table>
            )}
          </div>
        )}

        {showHistory && (
          <div className="flex flex-col gap-2 rounded-lg border border-border bg-background/70 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-foreground">
                {isBinance ? "Closed Binance Demo Trades" : "Closed MT5 Trades (Last 14 Days)"}
              </span>
              <div className="flex items-center gap-1 rounded-md border border-border bg-card p-0.5">
                <Button
                  type="button"
                  size="sm"
                  variant={historyScope === "bot" ? "default" : "ghost"}
                  onClick={() => setHistoryScope("bot")}
                >
                  Bot Only ({botTrades.length})
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant={historyScope === "all" ? "default" : "ghost"}
                  onClick={() => setHistoryScope("all")}
                >
                  All Demo Account ({allTrades.length})
                </Button>
              </div>
            </div>

            {visibleTrades.length === 0 ? (
              <div className="py-4 text-center text-xs text-muted-foreground">
                No closed {historyScope === "bot" ? "bot " : ""}trades yet — closed positions will
                appear here automatically.
              </div>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Closed (UTC)</TableHead>
                    <TableHead>Symbol</TableHead>
                    <TableHead>TF</TableHead>
                    <TableHead>Signal Strategy</TableHead>
                    <TableHead>Side</TableHead>
                    <TableHead>Lot</TableHead>
                    <TableHead>Entry</TableHead>
                    <TableHead>Exit</TableHead>
                    <TableHead>{isBinance ? "Fees · Funding ($)" : "Fees ($)"}</TableHead>
                    <TableHead>Result</TableHead>
                    <TableHead>Net PnL ($)</TableHead>
                    <TableHead>ROI (%)</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {visibleTrades.map((tr) => {
                    const roi = tr.roiPct ?? (budget > 0 ? (tr.profitUsd / budget) * 100 : 0);
                    return (
                      <TableRow key={tr.positionId}>
                        <TableCell className="font-mono text-muted-foreground">
                          {tr.closeTime}
                        </TableCell>
                        <TableCell className="font-semibold">{tr.symbol}</TableCell>
                        <TableCell>
                          {tr.timeframe ? (
                            <Badge variant="gold" className="font-mono">
                              {tr.timeframe}
                            </Badge>
                          ) : (
                            <span className="text-muted-foreground">--</span>
                          )}
                        </TableCell>
                        <TableCell className="text-foreground">
                          {tr.strategy || tr.tag || "Manual / Test"}
                        </TableCell>
                        <TableCell>
                          <Badge variant={tr.side === "BUY" ? "bull" : "bear"}>{tr.side}</Badge>
                        </TableCell>
                        <TableCell className="font-mono">{tr.volume}</TableCell>
                        <TableCell className="font-mono">{tr.entryPrice.toFixed(2)}</TableCell>
                        <TableCell className="font-mono">{tr.exitPrice.toFixed(2)}</TableCell>
                        <TableCell className="font-mono text-muted-foreground">
                          ${Math.abs(tr.feesUsd ?? 0).toFixed(2)}
                          {Math.abs(tr.fundingUsd ?? 0) >= 0.005 && (
                            <span title="Funding received (+) or paid (-) while the trade was open">
                              {" "}
                              · F {formatSignedUsd(tr.fundingUsd ?? 0)}
                            </span>
                          )}
                        </TableCell>
                        <TableCell>
                          <Badge
                            variant={
                              tr.outcome === "WIN"
                                ? "bull"
                                : tr.outcome === "LOSS"
                                  ? "bear"
                                  : "secondary"
                            }
                          >
                            {tr.outcome}
                          </Badge>
                        </TableCell>
                        <TableCell
                          className={`font-mono font-semibold ${
                            tr.profitUsd >= 0 ? "text-emerald-400" : "text-rose-400"
                          }`}
                        >
                          {tr.profitUsd >= 0 ? "+" : ""}${tr.profitUsd.toFixed(2)}
                        </TableCell>
                        <TableCell
                          className={`font-mono font-semibold ${
                            roi >= 0 ? "text-emerald-400" : "text-rose-400"
                          }`}
                        >
                          {roi >= 0 ? "+" : ""}
                          {roi.toFixed(2)}%
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

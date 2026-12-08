import { AlertTriangle, Coins, LineChart } from "lucide-react";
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
import type { GoldEnginesPayload, GoldEngineStat, StrategyMode } from "@/types";

interface GoldEnginesCardProps {
  data: GoldEnginesPayload | null;
  activeStrategy: StrategyMode;
  activeTimeframe: string;
  onSelectEngine: (strategy: StrategyMode, timeframe: string, dayTrade: boolean) => void;
}

type RrFilter = "1:2" | "high_wr" | "all";

export function GoldEnginesCard({
  data,
  activeStrategy,
  activeTimeframe,
  onSelectEngine,
}: GoldEnginesCardProps) {
  const [filter, setFilter] = useState<RrFilter>("1:2");

  const engines = data?.engines ?? [];
  const visible = engines.filter((e) => {
    if (filter === "1:2") return e.rr === "1:2";
    if (filter === "high_wr") return e.rr !== "1:2";
    return true;
  });

  const handleLoad = (row: GoldEngineStat) => {
    if (!row.chartSupported) return;
    onSelectEngine(row.strategy as StrategyMode, row.timeframe, row.dayTrade);
  };

  return (
    <Card className="border-amber-400/35">
      <CardHeader className="flex-row flex-wrap items-center justify-between gap-2 space-y-0 pb-2">
        <CardTitle className="flex items-center gap-2 text-amber-300">
          <Coins className="h-4 w-4" />
          Gold (XAUUSDm) Engine Backtest · 10.9y–12.9y Exness Data ($
          {data?.budgetUsd ?? 100} @ {data?.leverage ?? 10}×)
        </CardTitle>
        <div className="flex items-center gap-1 rounded-md border border-border bg-card p-0.5">
          <Button
            type="button"
            size="sm"
            variant={filter === "1:2" ? "default" : "ghost"}
            onClick={() => setFilter("1:2")}
          >
            1:2 RR ({engines.filter((e) => e.rr === "1:2").length})
          </Button>
          <Button
            type="button"
            size="sm"
            variant={filter === "high_wr" ? "default" : "ghost"}
            onClick={() => setFilter("high_wr")}
          >
            High-WR 1:1 / 1:1.5 ({engines.filter((e) => e.rr !== "1:2").length})
          </Button>
          <Button
            type="button"
            size="sm"
            variant={filter === "all" ? "default" : "ghost"}
            onClick={() => setFilter("all")}
          >
            All ({engines.length})
          </Button>
        </div>
      </CardHeader>

      <CardContent className="flex flex-col gap-2.5 pt-1">
        {data?.portfolioNote && (
          <div className="flex items-start gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-xs text-amber-200">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            <span>{data.portfolioNote}</span>
          </div>
        )}

        {visible.length === 0 ? (
          <div className="py-4 text-center text-xs text-muted-foreground">
            No cached Gold engine stats found. Run the Gold backtest cache builder first.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Engine</TableHead>
                  <TableHead>TF</TableHead>
                  <TableHead>Yrs</TableHead>
                  <TableHead>RR</TableHead>
                  <TableHead>Trades</TableHead>
                  <TableHead>Win Rate</TableHead>
                  <TableHead>PF (Swap / SF)</TableHead>
                  <TableHead>Max DD</TableHead>
                  <TableHead>P&gt;0</TableHead>
                  <TableHead>$100@10× Size</TableHead>
                  <TableHead>Est / Yr</TableHead>
                  <TableHead className="text-right">Chart</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {visible.map((row) => {
                  const isActive =
                    row.chartSupported &&
                    row.strategy === activeStrategy &&
                    row.timeframe === activeTimeframe;
                  return (
                    <TableRow key={row.id} className={isActive ? "bg-amber-500/10" : undefined}>
                      <TableCell className="font-medium text-foreground">
                        {row.label}
                        {row.dayTrade && (
                          <Badge variant="outline" className="ml-1.5 text-[10px]">
                            07–16 UTC
                          </Badge>
                        )}
                      </TableCell>
                      <TableCell>
                        <Badge variant="gold" className="font-mono">
                          {row.timeframe}
                        </Badge>
                      </TableCell>
                      <TableCell className="font-mono text-muted-foreground">
                        {row.years.toFixed(1)}y
                      </TableCell>
                      <TableCell className="font-mono">{row.rr}</TableCell>
                      <TableCell className="font-mono">
                        {row.trades}{" "}
                        <span className="text-[10px] text-muted-foreground">
                          ({row.tradesPerYear}/y)
                        </span>
                      </TableCell>
                      <TableCell className="font-mono font-semibold text-foreground">
                        {row.winRatePct.toFixed(1)}%
                      </TableCell>
                      <TableCell className="font-mono">
                        <span
                          className={
                            row.pfR >= 1.3
                              ? "font-semibold text-emerald-400"
                              : row.pfR >= 1.15
                                ? "text-amber-300"
                                : "text-muted-foreground"
                          }
                        >
                          {row.pfR.toFixed(2)}
                        </span>
                        <span className="text-[11px] text-muted-foreground">
                          {" "}
                          / {row.swapFreePfR.toFixed(2)}
                        </span>
                      </TableCell>
                      <TableCell className="font-mono text-rose-400">
                        {row.maxDdR.toFixed(1)}R
                      </TableCell>
                      <TableCell className="font-mono">
                        <Badge variant={row.pPosPct >= 95 ? "bull" : "secondary"}>
                          {row.pPosPct.toFixed(0)}%
                        </Badge>
                      </TableCell>
                      <TableCell className="font-mono text-xs">
                        {row.safeOz.toFixed(3)} oz{" "}
                        <span className="text-[10px] text-muted-foreground">
                          (SL ${row.slUsd.toFixed(2)} · Mgn ${row.marginUsd.toFixed(0)})
                        </span>
                      </TableCell>
                      <TableCell
                        className={`font-mono font-semibold ${
                          row.estAnnualUsd >= 0 ? "text-emerald-400" : "text-rose-400"
                        }`}
                      >
                        {row.estAnnualUsd >= 0 ? "+" : ""}${row.estAnnualUsd.toFixed(1)} (
                        {row.estAnnualPct >= 0 ? "+" : ""}
                        {row.estAnnualPct.toFixed(0)}%)
                      </TableCell>
                      <TableCell className="text-right">
                        {row.chartSupported ? (
                          <Button
                            type="button"
                            size="sm"
                            variant={isActive ? "default" : "outline"}
                            onClick={() => handleLoad(row)}
                          >
                            <LineChart className="h-3.5 w-3.5" />
                            {isActive ? "Active" : "Load"}
                          </Button>
                        ) : (
                          <span className="text-[11px] text-muted-foreground">Backtest</span>
                        )}
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

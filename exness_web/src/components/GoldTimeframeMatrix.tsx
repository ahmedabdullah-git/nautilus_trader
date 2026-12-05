import { Clock } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import type { GoldOverviewItem } from "@/types";

interface GoldTimeframeMatrixProps {
  symbol: string;
  label: string;
  items: GoldOverviewItem[];
  activeTimeframe: string;
  onSelectTimeframe: (tf: string) => void;
}

export function GoldTimeframeMatrix({
  symbol,
  label,
  items,
  activeTimeframe,
  onSelectTimeframe,
}: GoldTimeframeMatrixProps) {
  return (
    <Card className="h-fit">
      <CardHeader className="flex-row items-center justify-between space-y-0 pb-3">
        <CardTitle className="flex items-center gap-1.5 text-amber-300">
          <Clock className="h-4 w-4" />
          {label} MTF Matrix
        </CardTitle>
        <Badge variant="gold">{symbol}</Badge>
      </CardHeader>
      <CardContent className="flex flex-col gap-2 pt-0">
        {items.length === 0 && (
          <div className="text-xs text-muted-foreground py-3">Loading {label} timeframes...</div>
        )}

        {items.map((item) => {
          const selected = item.timeframe === activeTimeframe;
          const isBuy = item.signalStrength.includes("BUY");
          const isSell = item.signalStrength.includes("SELL");
          return (
            <button
              key={item.timeframe}
              type="button"
              onClick={() => onSelectTimeframe(item.timeframe)}
              className={cn(
                "w-full rounded-lg border p-2.5 text-left transition-colors cursor-pointer",
                selected
                  ? "border-amber-400/70 bg-amber-400/10"
                  : "border-border/70 bg-background/60 hover:border-amber-400/40",
              )}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-bold tracking-wide">{item.timeframe}</span>
                <div className="flex items-center gap-1">
                  <Badge variant={item.trend === "BULL" ? "bull" : "bear"}>{item.trend}</Badge>
                  <Badge variant={isBuy ? "bull" : isSell ? "bear" : "outline"}>
                    {item.signalStrength}
                  </Badge>
                </div>
              </div>

              <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-secondary">
                <div
                  className={cn(
                    "h-full transition-all",
                    item.trend === "BULL" ? "bg-emerald-400" : "bg-rose-400",
                  )}
                  style={{ width: `${item.confidence}%` }}
                />
              </div>

              <div className="mt-2 flex items-center justify-between text-[11px] text-muted-foreground">
                <span>
                  Conf <strong className="text-foreground">{item.confidence}%</strong> · RSI{" "}
                  {item.rsi}
                </span>
                <span>
                  WR {item.winRatePct.toFixed(0)}% · PF{" "}
                  {item.profitFactor !== null ? item.profitFactor.toFixed(2) : "∞"}
                </span>
              </div>
            </button>
          );
        })}
      </CardContent>
    </Card>
  );
}

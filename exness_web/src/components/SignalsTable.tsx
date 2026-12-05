import { ArrowUpDown } from "lucide-react";
import { useMemo, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type { SignalRecord } from "@/types";

interface SignalsTableProps {
  label: string;
  signals: SignalRecord[];
}

type SortKey = "time" | "confidence" | "pnl";

export function SignalsTable({ label, signals }: SignalsTableProps) {
  const [sortKey, setSortKey] = useState<SortKey>("time");
  const [desc, setDesc] = useState(true);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) {
      setDesc((prev) => !prev);
    } else {
      setSortKey(key);
      setDesc(true);
    }
  };

  const rows = useMemo(() => {
    const copy = [...signals];
    copy.sort((a, b) => {
      const diff = a[sortKey] - b[sortKey];
      return desc ? -diff : diff;
    });
    return copy.slice(0, 15);
  }, [signals, sortKey, desc]);

  return (
    <Card>
      <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
        <CardTitle>
          Recent {label} Signals ({rows.length})
        </CardTitle>
        <span className="text-[11px] text-muted-foreground">Click column headers to sort</span>
      </CardHeader>
      <CardContent className="pt-1">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>
                <button
                  type="button"
                  onClick={() => toggleSort("time")}
                  className="inline-flex items-center gap-1 hover:text-foreground cursor-pointer"
                >
                  Time (UTC) <ArrowUpDown className="h-3 w-3" />
                </button>
              </TableHead>
              <TableHead>Signal</TableHead>
              <TableHead>
                <button
                  type="button"
                  onClick={() => toggleSort("confidence")}
                  className="inline-flex items-center gap-1 hover:text-foreground cursor-pointer"
                >
                  Conf <ArrowUpDown className="h-3 w-3" />
                </button>
              </TableHead>
              <TableHead>Entry</TableHead>
              <TableHead>SL</TableHead>
              <TableHead>TP1</TableHead>
              <TableHead>TP2</TableHead>
              <TableHead>TP3</TableHead>
              <TableHead>Result</TableHead>
              <TableHead>
                <button
                  type="button"
                  onClick={() => toggleSort("pnl")}
                  className="inline-flex items-center gap-1 hover:text-foreground cursor-pointer"
                >
                  PnL ($) <ArrowUpDown className="h-3 w-3" />
                </button>
              </TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((sig) => (
              <TableRow key={`${sig.timestamp}-${sig.side}`}>
                <TableCell className="font-mono text-muted-foreground">{sig.timestamp}</TableCell>
                <TableCell>
                  <Badge variant={sig.side === "BUY" ? "bull" : "bear"}>{sig.strength}</Badge>
                </TableCell>
                <TableCell>{sig.confidence}%</TableCell>
                <TableCell className="font-mono">{sig.entry.toFixed(2)}</TableCell>
                <TableCell className="font-mono text-rose-400">{sig.sl.toFixed(2)}</TableCell>
                <TableCell className="font-mono text-emerald-300">{sig.tp1.toFixed(2)}</TableCell>
                <TableCell className="font-mono text-emerald-400">{sig.tp2.toFixed(2)}</TableCell>
                <TableCell className="font-mono text-emerald-500">{sig.tp3.toFixed(2)}</TableCell>
                <TableCell>
                  <Badge
                    variant={
                      sig.outcome === "TP" ? "bull" : sig.outcome === "SL" ? "bear" : "secondary"
                    }
                  >
                    {sig.outcome}
                  </Badge>
                </TableCell>
                <TableCell
                  className={`font-mono font-semibold ${
                    sig.pnl >= 0 ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  {sig.pnl >= 0 ? "+" : ""}
                  {sig.pnl.toFixed(2)}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  );
}

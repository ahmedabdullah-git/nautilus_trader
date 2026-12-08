import { useForm } from "@tanstack/react-form";
import { RotateCcw, SlidersHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import type { StrategyFormValues, StrategyMode } from "@/types";

export const DEFAULT_STRATEGY_PARAMS: StrategyFormValues = {
  strategy: "kama_hma",
  useFilters: false,
  sessionOnly: false,
  fastEma: 9,
  slowEma: 21,
  supertrendMult: 2.0,
  bars: 1000,
};

interface StrategyFormProps {
  values: StrategyFormValues;
  onApply: (next: StrategyFormValues) => void;
}

export function StrategyForm({ values, onApply }: StrategyFormProps) {
  const form = useForm({
    defaultValues: values,
    validators: {
      onChange: ({ value }) => {
        if (value.fastEma >= value.slowEma) {
          return "Fast EMA must be less than Slow EMA";
        }
        return undefined;
      },
    },
    onSubmit: ({ value }) => {
      onApply({
        strategy: value.strategy,
        useFilters: value.useFilters,
        sessionOnly: value.sessionOnly,
        fastEma: Math.max(2, Math.min(100, Math.round(value.fastEma))),
        slowEma: Math.max(5, Math.min(200, Math.round(value.slowEma))),
        supertrendMult: Math.max(0.5, Math.min(6.0, Number(value.supertrendMult))),
        bars: Math.max(100, Math.min(2000, Math.round(value.bars))),
      });
    },
  });

  return (
    <Card>
      <CardContent className="p-3">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            e.stopPropagation();
            void form.handleSubmit();
          }}
          className="flex flex-wrap items-end gap-3"
        >
          <div className="flex items-center gap-1.5 text-xs font-medium text-amber-300 mr-1 pb-1.5">
            <SlidersHorizontal className="h-3.5 w-3.5" />
            <span>Strategy</span>
          </div>

          <form.Field name="strategy">
            {(field) => (
              <div className="flex flex-col gap-1 w-48">
                <Label htmlFor="strategy">Engine</Label>
                <select
                  id="strategy"
                  value={field.state.value}
                  onChange={(e) => field.handleChange(e.target.value as StrategyMode)}
                  className="flex h-8 w-full rounded-md border border-input bg-background px-2 py-1 text-xs text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  <option value="cci_hook">CCI Hook (BTC M15/H1)</option>
                  <option value="stoch_pullback">Stoch Pullback (BTC All-TF)</option>
                  <option value="alligator_aroon_adx">Alligator + Aroon + ADX (BTC H4)</option>
                  <option value="vidya_macd">VIDYA + MACD (Gold H4)</option>
                  <option value="dema_amat">DEMA + AMAT (Gold D1/H1)</option>
                  <option value="linreg_pullback">Linear Reg Pullback (Gold D1)</option>
                  <option value="kc_bb_squeeze">Keltner + BB Squeeze (Gold H1)</option>
                  <option value="donchian_vhf">Donchian + VHF (Gold H1/H4)</option>
                  <option value="kama_hma">KAMA + HMA + ER (All TF)</option>
                  <option value="ichimoku_tenkan">Ichimoku Tenkan (M1 Scalp)</option>
                  <option value="vwap_pullback">VWAP Pullback (60%+ WR)</option>
                  <option value="trend">Trend (VixAlgo)</option>
                  <option value="mean_reversion">Mean Reversion (Z+RSI)</option>
                  <option value="hurst_auto">Hurst Auto (Regime)</option>
                </select>
              </div>
            )}
          </form.Field>

          <form.Field name="sessionOnly">
            {(field) => (
              <div className="flex flex-col gap-1">
                <Label htmlFor="sessionOnly">Session</Label>
                <Button
                  id="sessionOnly"
                  type="button"
                  size="default"
                  variant={field.state.value ? "success" : "outline"}
                  onClick={() => field.handleChange(!field.state.value)}
                >
                  {field.state.value ? "LDN/NY 07–17 UTC" : "24h All"}
                </Button>
              </div>
            )}
          </form.Field>

          <form.Field name="useFilters">
            {(field) => (
              <div className="flex flex-col gap-1">
                <Label htmlFor="useFilters">Scalp Filters</Label>
                <Button
                  id="useFilters"
                  type="button"
                  size="default"
                  variant={field.state.value ? "success" : "outline"}
                  onClick={() => field.handleChange(!field.state.value)}
                >
                  {field.state.value ? "EMA200+ADX+BE: ON" : "Filters: OFF"}
                </Button>
              </div>
            )}
          </form.Field>

          <form.Field
            name="fastEma"
            validators={{
              onChange: ({ value }) => (value < 2 || value > 100 ? "Fast EMA: 2–100" : undefined),
            }}
          >
            {(field) => (
              <div className="flex flex-col gap-1 w-20">
                <Label htmlFor="fastEma">Fast EMA</Label>
                <Input
                  id="fastEma"
                  type="number"
                  min={2}
                  max={100}
                  value={field.state.value}
                  onBlur={field.handleBlur}
                  onChange={(e) => field.handleChange(Number(e.target.value))}
                />
              </div>
            )}
          </form.Field>

          <form.Field
            name="slowEma"
            validators={{
              onChange: ({ value }) => (value < 5 || value > 200 ? "Slow EMA: 5–200" : undefined),
            }}
          >
            {(field) => (
              <div className="flex flex-col gap-1 w-20">
                <Label htmlFor="slowEma">Slow EMA</Label>
                <Input
                  id="slowEma"
                  type="number"
                  min={5}
                  max={200}
                  value={field.state.value}
                  onBlur={field.handleBlur}
                  onChange={(e) => field.handleChange(Number(e.target.value))}
                />
              </div>
            )}
          </form.Field>

          <form.Field
            name="supertrendMult"
            validators={{
              onChange: ({ value }) =>
                value < 0.5 || value > 6.0 ? "ATR mult: 0.5–6.0" : undefined,
            }}
          >
            {(field) => (
              <div className="flex flex-col gap-1 w-24">
                <Label htmlFor="supertrendMult">ATR Mult</Label>
                <Input
                  id="supertrendMult"
                  type="number"
                  step={0.1}
                  min={0.5}
                  max={6.0}
                  value={field.state.value}
                  onBlur={field.handleBlur}
                  onChange={(e) => field.handleChange(Number(e.target.value))}
                />
              </div>
            )}
          </form.Field>

          <form.Field
            name="bars"
            validators={{
              onChange: ({ value }) => (value < 100 || value > 2000 ? "Bars: 100–2000" : undefined),
            }}
          >
            {(field) => (
              <div className="flex flex-col gap-1 w-22">
                <Label htmlFor="bars">Bars</Label>
                <Input
                  id="bars"
                  type="number"
                  step={50}
                  min={100}
                  max={2000}
                  value={field.state.value}
                  onBlur={field.handleBlur}
                  onChange={(e) => field.handleChange(Number(e.target.value))}
                />
              </div>
            )}
          </form.Field>

          <form.Subscribe selector={(state) => [state.canSubmit, state.errors]}>
            {([canSubmit, errors]) => (
              <div className="flex items-center gap-2">
                <Button type="submit" disabled={!canSubmit}>
                  Apply
                </Button>
                <Button
                  type="button"
                  variant="outline"
                  onClick={() => {
                    form.reset(DEFAULT_STRATEGY_PARAMS);
                    onApply(DEFAULT_STRATEGY_PARAMS);
                  }}
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Reset
                </Button>
                {Array.isArray(errors) && errors.length > 0 && (
                  <span className="text-xs text-rose-400">{String(errors[0])}</span>
                )}
              </div>
            )}
          </form.Subscribe>
        </form>
      </CardContent>
    </Card>
  );
}

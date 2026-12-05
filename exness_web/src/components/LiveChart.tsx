import {
  CandlestickSeries,
  ColorType,
  createChart,
  createSeriesMarkers,
  LineSeries,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type SeriesMarker,
  type Time,
  type UTCTimestamp,
} from "lightweight-charts";
import { useEffect, useRef } from "react";
import type { CandlePoint, ChartPayload, LiveBotPosition } from "../types";

interface LiveChartProps {
  data: ChartPayload | null;
  liveCandle: CandlePoint | null;
  openPosition: LiveBotPosition | null;
  showStructure: boolean;
}

function normalizeAssetSymbol(symbol: string): string {
  return symbol
    .trim()
    .toUpperCase()
    .replace(/M$/, "")
    .replace(/USDT?$/, "");
}

function isSameAssetSymbol(a: string, b: string): boolean {
  return normalizeAssetSymbol(a) === normalizeAssetSymbol(b);
}

export function LiveChart({ data, liveCandle, openPosition, showStructure }: LiveChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const emaFastSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const emaSlowSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const supertrendSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const markersRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);
  const priceLinesRef = useRef<IPriceLine[]>([]);
  const posLinesRef = useRef<IPriceLine[]>([]);
  const lastViewKeyRef = useRef<string>("");
  const lastBarTimeRef = useRef<number>(0);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const chart = createChart(container, {
      layout: {
        background: { type: ColorType.Solid, color: "#0b0f17" },
        textColor: "#b6c2d9",
      },
      grid: {
        vertLines: { color: "#171f2e" },
        horzLines: { color: "#171f2e" },
      },
      crosshair: {
        vertLine: { color: "#4c5b75", width: 1, style: 2 },
        horzLine: { color: "#4c5b75", width: 1, style: 2 },
      },
      rightPriceScale: {
        borderColor: "#1f2a3d",
      },
      timeScale: {
        borderColor: "#1f2a3d",
        timeVisible: true,
        secondsVisible: false,
      },
      width: container.clientWidth,
      height: 520,
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#26a69a",
      downColor: "#ef5350",
      borderVisible: false,
      wickUpColor: "#26a69a",
      wickDownColor: "#ef5350",
    });

    const supertrendSeries = chart.addSeries(LineSeries, {
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    const emaFastSeries = chart.addSeries(LineSeries, {
      color: "#29b6f6",
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    const emaSlowSeries = chart.addSeries(LineSeries, {
      color: "#ffa726",
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    const markersPlugin = createSeriesMarkers(candleSeries, []);

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;
    supertrendSeriesRef.current = supertrendSeries;
    emaFastSeriesRef.current = emaFastSeries;
    emaSlowSeriesRef.current = emaSlowSeries;
    markersRef.current = markersPlugin;

    const resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (entry && chartRef.current) {
        chartRef.current.applyOptions({ width: Math.floor(entry.contentRect.width) });
      }
    });
    resizeObserver.observe(container);

    return () => {
      resizeObserver.disconnect();
      chart.remove();
      chartRef.current = null;
      candleSeriesRef.current = null;
      supertrendSeriesRef.current = null;
      emaFastSeriesRef.current = null;
      emaSlowSeriesRef.current = null;
      markersRef.current = null;
      priceLinesRef.current = [];
      posLinesRef.current = [];
    };
  }, []);

  useEffect(() => {
    const candleSeries = candleSeriesRef.current;
    const supertrendSeries = supertrendSeriesRef.current;
    const emaFastSeries = emaFastSeriesRef.current;
    const emaSlowSeries = emaSlowSeriesRef.current;
    const markersPlugin = markersRef.current;
    const chart = chartRef.current;

    if (
      !data ||
      !candleSeries ||
      !supertrendSeries ||
      !emaFastSeries ||
      !emaSlowSeries ||
      !markersPlugin ||
      !chart
    ) {
      return;
    }

    candleSeries.setData(
      data.candles.map((c) => ({
        time: c.time as UTCTimestamp,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      })),
    );
    lastBarTimeRef.current =
      data.candles.length > 0 ? data.candles[data.candles.length - 1].time : 0;

    supertrendSeries.setData(
      data.supertrend.map((p) => ({
        time: p.time as UTCTimestamp,
        value: p.value,
        color: p.color,
      })),
    );

    emaFastSeries.setData(
      data.emaFast.map((p) => ({
        time: p.time as UTCTimestamp,
        value: p.value,
      })),
    );

    emaSlowSeries.setData(
      data.emaSlow.map((p) => ({
        time: p.time as UTCTimestamp,
        value: p.value,
      })),
    );

    const signalMarkers: SeriesMarker<Time>[] = data.signals.map((s) => ({
      time: s.time as UTCTimestamp,
      position: s.side === "BUY" ? "belowBar" : "aboveBar",
      color: s.side === "BUY" ? "#00e676" : "#ff5252",
      shape: s.side === "BUY" ? "arrowUp" : "arrowDown",
      text: `${s.strength} (${s.outcome})`,
    }));

    const structureMarkers: SeriesMarker<Time>[] = showStructure
      ? data.structure.map((m) => ({
          time: m.time as UTCTimestamp,
          position: m.side === "BULL" ? "aboveBar" : "belowBar",
          color: m.side === "BULL" ? "#38bdf8" : "#f472b6",
          shape: "circle",
          text: m.label,
        }))
      : [];

    const combined = [...signalMarkers, ...structureMarkers].sort(
      (a, b) => Number(a.time) - Number(b.time),
    );
    markersPlugin.setMarkers(combined);

    for (const line of priceLinesRef.current) {
      candleSeries.removePriceLine(line);
    }
    priceLinesRef.current = [];

    const latestTrade = data.signals[data.signals.length - 1];
    if (latestTrade) {
      priceLinesRef.current.push(
        candleSeries.createPriceLine({
          price: latestTrade.sl,
          color: "#ff5252",
          lineWidth: 1,
          lineStyle: 2,
          axisLabelVisible: true,
          title: `SL (${latestTrade.side})`,
        }),
        candleSeries.createPriceLine({
          price: latestTrade.tp1,
          color: "#4ade80",
          lineWidth: 1,
          lineStyle: 2,
          axisLabelVisible: true,
          title: "TP1 (1.5R)",
        }),
        candleSeries.createPriceLine({
          price: latestTrade.tp2,
          color: "#22c55e",
          lineWidth: 1,
          lineStyle: 2,
          axisLabelVisible: true,
          title: "TP2 (2.5R)",
        }),
        candleSeries.createPriceLine({
          price: latestTrade.tp3,
          color: "#00e676",
          lineWidth: 1,
          lineStyle: 2,
          axisLabelVisible: true,
          title: "TP3 (4R)",
        }),
      );
    }

    const viewKey = `${data.symbol}-${data.timeframe}`;
    if (lastViewKeyRef.current !== viewKey) {
      chart.priceScale("right").applyOptions({ autoScale: true });
      chart.timeScale().fitContent();
      lastViewKeyRef.current = viewKey;
    }
  }, [data, showStructure]);

  // Real-time 250ms live candle tick update (guarded against older/mismatched timestamps)
  useEffect(() => {
    const candleSeries = candleSeriesRef.current;
    if (!candleSeries || !liveCandle || lastBarTimeRef.current === 0) return;
    if (liveCandle.time < lastBarTimeRef.current) return;
    try {
      candleSeries.update({
        time: liveCandle.time as UTCTimestamp,
        open: liveCandle.open,
        high: liveCandle.high,
        low: liveCandle.low,
        close: liveCandle.close,
      });
      lastBarTimeRef.current = liveCandle.time;
    } catch {
      // Ignore transient out-of-order frame during timeframe/symbol switch
    }
  }, [liveCandle]);

  // Draw live open position Entry / SL / TP directly on the chart (matches across broker suffixes e.g. BTCUSDT vs BTCUSDm)
  useEffect(() => {
    const candleSeries = candleSeriesRef.current;
    if (!candleSeries) return;
    for (const line of posLinesRef.current) {
      candleSeries.removePriceLine(line);
    }
    posLinesRef.current = [];
    if (!openPosition || !data || !isSameAssetSymbol(openPosition.symbol, data.symbol)) return;

    const lines: IPriceLine[] = [
      candleSeries.createPriceLine({
        price: openPosition.priceOpen,
        color: "#facc15",
        lineWidth: 2,
        lineStyle: 0,
        axisLabelVisible: true,
        title: `LIVE ${openPosition.side} (${openPosition.profitUsd >= 0 ? "+" : ""}$${openPosition.profitUsd.toFixed(2)})`,
      }),
    ];
    if (openPosition.sl > 0) {
      lines.push(
        candleSeries.createPriceLine({
          price: openPosition.sl,
          color: "#fb7185",
          lineWidth: 2,
          lineStyle: 0,
          axisLabelVisible: true,
          title: "LIVE SL",
        }),
      );
    }
    if (openPosition.tp > 0) {
      lines.push(
        candleSeries.createPriceLine({
          price: openPosition.tp,
          color: "#34d399",
          lineWidth: 2,
          lineStyle: 0,
          axisLabelVisible: true,
          title: "LIVE TP",
        }),
      );
    }
    posLinesRef.current = lines;
  }, [openPosition, data]);

  return <div ref={containerRef} className="chart-container" />;
}

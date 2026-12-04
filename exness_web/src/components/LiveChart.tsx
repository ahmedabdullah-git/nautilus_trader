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
import type { ChartPayload } from "../types";

interface LiveChartProps {
  data: ChartPayload | null;
}

export function LiveChart({ data }: LiveChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const emaFastSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const emaSlowSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const markersRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);
  const priceLinesRef = useRef<IPriceLine[]>([]);
  const lastViewKeyRef = useRef<string>("");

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
      height: 540,
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#26a69a",
      downColor: "#ef5350",
      borderVisible: false,
      wickUpColor: "#26a69a",
      wickDownColor: "#ef5350",
    });

    const emaFastSeries = chart.addSeries(LineSeries, {
      color: "#29b6f6",
      lineWidth: 2,
      priceLineVisible: false,
    });

    const emaSlowSeries = chart.addSeries(LineSeries, {
      color: "#ffa726",
      lineWidth: 2,
      priceLineVisible: false,
    });

    const markersPlugin = createSeriesMarkers(candleSeries, []);

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;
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
      emaFastSeriesRef.current = null;
      emaSlowSeriesRef.current = null;
      markersRef.current = null;
      priceLinesRef.current = [];
    };
  }, []);

  useEffect(() => {
    const candleSeries = candleSeriesRef.current;
    const emaFastSeries = emaFastSeriesRef.current;
    const emaSlowSeries = emaSlowSeriesRef.current;
    const markersPlugin = markersRef.current;
    const chart = chartRef.current;

    if (!data || !candleSeries || !emaFastSeries || !emaSlowSeries || !markersPlugin || !chart) {
      return;
    }

    const candles = data.candles.map((c) => ({
      time: c.time as UTCTimestamp,
      open: c.open,
      high: c.high,
      low: c.low,
      close: c.close,
    }));

    const emaFast = data.emaFast.map((p) => ({
      time: p.time as UTCTimestamp,
      value: p.value,
    }));

    const emaSlow = data.emaSlow.map((p) => ({
      time: p.time as UTCTimestamp,
      value: p.value,
    }));

    candleSeries.setData(candles);
    emaFastSeries.setData(emaFast);
    emaSlowSeries.setData(emaSlow);

    const markers: SeriesMarker<Time>[] = data.signals.map((s) => ({
      time: s.time as UTCTimestamp,
      position: s.side === "BUY" ? "belowBar" : "aboveBar",
      color: s.side === "BUY" ? "#00e676" : "#ff5252",
      shape: s.side === "BUY" ? "arrowUp" : "arrowDown",
      text: `${s.side} (${s.outcome})`,
    }));
    markersPlugin.setMarkers(markers);

    for (const line of priceLinesRef.current) {
      candleSeries.removePriceLine(line);
    }
    priceLinesRef.current = [];

    const latestTrade = data.signals[data.signals.length - 1];
    if (latestTrade) {
      priceLinesRef.current.push(
        candleSeries.createPriceLine({
          price: latestTrade.tp,
          color: "#00e676",
          lineWidth: 1,
          lineStyle: 2,
          axisLabelVisible: true,
          title: `TP (${latestTrade.side})`,
        }),
        candleSeries.createPriceLine({
          price: latestTrade.sl,
          color: "#ff5252",
          lineWidth: 1,
          lineStyle: 2,
          axisLabelVisible: true,
          title: `SL (${latestTrade.side})`,
        }),
      );
    }

    const viewKey = `${data.symbol}-${data.timeframe}`;
    if (lastViewKeyRef.current !== viewKey) {
      chart.timeScale().fitContent();
      lastViewKeyRef.current = viewKey;
    }
  }, [data]);

  return <div ref={containerRef} className="chart-container" />;
}

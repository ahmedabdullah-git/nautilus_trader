"""Interactive Plotly candlestick chart with BUY/SELL arrows and SL/TP levels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from exness_mt5.signal_strategy import BacktestSummary


def build_signal_chart(
    enriched_df: pd.DataFrame,
    summary: BacktestSummary,
    output_path: str | Path,
) -> Path:
    """Render an interactive dark-theme candlestick chart with Buy/Sell arrows to HTML."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig = go.Figure()

    # Candlesticks
    fig.add_trace(
        go.Candlestick(
            x=enriched_df["time_str"],
            open=enriched_df["open"],
            high=enriched_df["high"],
            low=enriched_df["low"],
            close=enriched_df["close"],
            name=summary.symbol,
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        )
    )

    # EMAs
    fig.add_trace(
        go.Scatter(
            x=enriched_df["time_str"],
            y=enriched_df["ema_fast"],
            mode="lines",
            name="EMA Fast",
            line={"color": "#29b6f6", "width": 1.3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=enriched_df["time_str"],
            y=enriched_df["ema_slow"],
            mode="lines",
            name="EMA Slow",
            line={"color": "#ffa726", "width": 1.5},
        )
    )

    # Map timestamps to candle low/high for arrow placement
    low_map = dict(zip(enriched_df["time_str"], enriched_df["low"], strict=False))
    high_map = dict(zip(enriched_df["time_str"], enriched_df["high"], strict=False))
    atr_map = dict(zip(enriched_df["time_str"], enriched_df["atr"], strict=False))

    buy_x, buy_y, buy_text = [], [], []
    sell_x, sell_y, sell_text = [], [], []
    exit_x, exit_y, exit_text, exit_colors = [], [], [], []

    for tr in summary.trades:
        sig = tr.signal
        pad = float(atr_map.get(sig.timestamp, sig.atr)) * 0.45
        hover = (
            f"<b>{sig.side}</b> @ {sig.entry:.5f}<br>"
            f"SL: {sig.sl:.5f} | TP: {sig.tp:.5f}<br>"
            f"Result: {tr.outcome} ({tr.pnl_price:+.5f})<br>"
            f"RSI: {sig.rsi:.1f}"
        )
        if sig.side == "BUY":
            buy_x.append(sig.timestamp)
            buy_y.append(float(low_map.get(sig.timestamp, sig.entry)) - pad)
            buy_text.append(hover)
        else:
            sell_x.append(sig.timestamp)
            sell_y.append(float(high_map.get(sig.timestamp, sig.entry)) + pad)
            sell_text.append(hover)

        if tr.outcome != "OPEN":
            exit_x.append(tr.exit_time)
            exit_y.append(tr.exit_price)
            exit_text.append(f"<b>EXIT ({tr.outcome})</b> @ {tr.exit_price:.5f}<br>PnL: {tr.pnl_price:+.5f}")
            exit_colors.append("#00e676" if tr.pnl_price > 0 else "#ff5252")

    if buy_x:
        fig.add_trace(
            go.Scatter(
                x=buy_x,
                y=buy_y,
                mode="markers+text",
                name="BUY Signal",
                text=["BUY"] * len(buy_x),
                textposition="bottom center",
                textfont={"color": "#00e676", "size": 10},
                hovertext=buy_text,
                hoverinfo="text",
                marker={
                    "symbol": "triangle-up",
                    "size": 14,
                    "color": "#00e676",
                    "line": {"color": "#ffffff", "width": 1},
                },
            )
        )

    if sell_x:
        fig.add_trace(
            go.Scatter(
                x=sell_x,
                y=sell_y,
                mode="markers+text",
                name="SELL Signal",
                text=["SELL"] * len(sell_x),
                textposition="top center",
                textfont={"color": "#ff5252", "size": 10},
                hovertext=sell_text,
                hoverinfo="text",
                marker={
                    "symbol": "triangle-down",
                    "size": 14,
                    "color": "#ff5252",
                    "line": {"color": "#ffffff", "width": 1},
                },
            )
        )

    if exit_x:
        fig.add_trace(
            go.Scatter(
                x=exit_x,
                y=exit_y,
                mode="markers",
                name="Exit (TP/SL)",
                hovertext=exit_text,
                hoverinfo="text",
                marker={
                    "symbol": "x",
                    "size": 9,
                    "color": exit_colors,
                    "line": {"width": 1.5},
                },
            )
        )

    pf_str = f"{summary.profit_factor:.2f}" if np.isfinite(summary.profit_factor) else "INF"
    title = (
        f"Exness MT5: {summary.symbol} ({summary.timeframe}) | "
        f"Signals: {summary.total_signals} | WinRate: {summary.win_rate_pct:.1f}% | "
        f"Net PnL: {summary.net_pnl_price:+.2f} | PF: {pf_str} | Latest: {summary.latest_signal}"
    )

    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        height=760,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "right", "x": 1},
        xaxis={"type": "category", "nticks": 18},
    )

    fig.write_html(str(out_file), include_plotlyjs="cdn")
    return out_file

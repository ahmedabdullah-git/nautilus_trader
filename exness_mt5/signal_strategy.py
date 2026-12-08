"""Non-repainting Buy/Sell signal generator and automatic backtracker for Exness MT5."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from exness_mt5.config import ExnessMT5Config


MT5_TIMEFRAMES: dict[str, str] = {
    "M1": "TIMEFRAME_M1",
    "M5": "TIMEFRAME_M5",
    "M15": "TIMEFRAME_M15",
    "M30": "TIMEFRAME_M30",
    "H1": "TIMEFRAME_H1",
    "H4": "TIMEFRAME_H4",
    "D1": "TIMEFRAME_D1",
}


@dataclass(frozen=True)
class SignalParams:
    """Parameters for the Trend, Mean Reversion, and Hurst Auto signal engines."""

    strategy: str = "trend"  # "stoch_pullback" | "cci_hook" | "vidya_macd" | "donchian_vhf" | "kama_hma" | "ichimoku_tenkan" | "vwap_pullback" | "trend" | "mean_reversion" | "hurst_auto"
    use_filters: bool = False  # EMA200 trend gate + ADX chop filter + breakeven
    session_only: bool = False  # Restrict signals to London/NY high-liquidity hours (07:00-17:00 UTC)
    session_start_utc: int = 7
    session_end_utc: int = 17
    fast_ema: int = 9
    slow_ema: int = 21
    htf_ema: int = 200
    atr_period: int = 14
    adx_period: int = 14
    adx_min: float = 20.0
    supertrend_mult: float = 2.0
    rsi_period: int = 14
    rsi_buy_max: float = 70.0
    rsi_sell_min: float = 30.0
    mr_window: int = 20
    mr_z_threshold: float = 1.8
    hurst_window: int = 60
    sl_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    tp1_atr_mult: float = 1.5
    tp2_atr_mult: float = 2.5
    tp3_atr_mult: float = 4.0
    swing_lookback: int = 5
    spread_cost: float = 0.0


@dataclass(frozen=True)
class TradeSignal:
    """A single closed-bar Buy or Sell signal with ATR-based SL and TP1/TP2/TP3."""

    timestamp: str
    side: str  # "BUY" or "SELL"
    entry: float
    sl: float
    tp: float
    rsi: float
    atr: float
    tp1: float = 0.0
    tp2: float = 0.0
    tp3: float = 0.0
    confidence: int = 50
    strength: str = "BUY"


@dataclass(frozen=True)
class BacktestTrade:
    """Simulated trade outcome from backtracking a signal through subsequent bars."""

    signal: TradeSignal
    exit_time: str
    exit_price: float
    outcome: str  # "TP", "SL", "REVERSE", or "OPEN"
    pnl_price: float


@dataclass(frozen=True)
class BacktestSummary:
    """Aggregate backtrack performance metrics and latest live signal."""

    symbol: str
    timeframe: str
    bars_analyzed: int
    total_signals: int
    closed_trades: int
    wins: int
    losses: int
    win_rate_pct: float
    net_pnl_price: float
    profit_factor: float
    latest_bar_time: str
    latest_close: float
    latest_signal: str  # "BUY", "SELL", or "HOLD"
    latest_sl: float | None
    latest_tp: float | None
    trades: list[BacktestTrade]


def _compute_kama(close: pd.Series, period: int = 14, fast: int = 2, slow: int = 30) -> pd.Series:
    """Kaufman Adaptive Moving Average (ported from crates/indicators/src/average/ama.rs)."""
    c = close.to_numpy(float)
    kama = c.copy()
    fast_sc = 2.0 / (fast + 1.0)
    slow_sc = 2.0 / (slow + 1.0)
    for i in range(period, len(c)):
        change = abs(c[i] - c[i - period])
        vol = float(np.sum(np.abs(np.diff(c[i - period : i + 1]))))
        er = (change / vol) if vol > 0 else 0.0
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        kama[i] = kama[i - 1] + sc * (c[i] - kama[i - 1])
    return pd.Series(kama, index=close.index)


def _compute_wma(series: pd.Series, period: int) -> pd.Series:
    weights = np.arange(1, period + 1, dtype=float)
    denom = float(weights.sum())
    return series.rolling(period, min_periods=period).apply(lambda x: float(np.dot(x, weights)) / denom, raw=True)


def _compute_hma(close: pd.Series, period: int = 16) -> pd.Series:
    """Hull Moving Average (ported from crates/indicators/src/average/hma.rs)."""
    half = max(2, period // 2)
    sqrt_p = max(2, int(round(np.sqrt(period))))
    return _compute_wma(2.0 * _compute_wma(close, half) - _compute_wma(close, period), sqrt_p)


def _compute_vidya(close: pd.Series, period: int = 14) -> pd.Series:
    """Variable Index Dynamic Average (ported from crates/indicators/src/average/vidya.rs)."""
    c = close.to_numpy(float)
    vidya = c.copy()
    alpha = 2.0 / (period + 1.0)
    diff = np.diff(c, prepend=c[0])
    up = np.where(diff > 0, diff, 0.0)
    dn = np.where(diff < 0, -diff, 0.0)
    for i in range(period, len(c)):
        su = float(np.sum(up[i - period + 1 : i + 1]))
        sd = float(np.sum(dn[i - period + 1 : i + 1]))
        cmo = abs(su - sd) / (su + sd) if (su + sd) > 0 else 0.0
        sc = alpha * cmo
        vidya[i] = sc * c[i] + (1.0 - sc) * vidya[i - 1]
    return pd.Series(vidya, index=close.index)


def compute_indicators(df: pd.DataFrame, params: SignalParams) -> pd.DataFrame:
    """Compute EMA, ATR, Supertrend, RSI, and non-repainting BUY/SELL signals."""
    out = df.copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)

    out["ema_fast"] = close.ewm(span=params.fast_ema, adjust=False).mean()
    out["ema_slow"] = close.ewm(span=params.slow_ema, adjust=False).mean()
    out["ema_50"] = close.ewm(span=50, adjust=False).mean()
    out["ema_200"] = close.ewm(span=params.htf_ema, adjust=False).mean()

    # Rolling VWAP(50) for pullback-to-value entries
    vol = out["tick_volume"].astype(float).clip(lower=1.0) if "tick_volume" in out.columns else pd.Series(1.0, index=out.index)
    typical = (high + low + close) / 3.0
    out["vwap_50"] = (typical * vol).rolling(50, min_periods=20).sum() / vol.rolling(50, min_periods=20).sum()

    # KAMA, HMA, Kaufman Efficiency Ratio(14), and Ichimoku Cloud (9/26/52, strictly causal)
    out["kama"] = _compute_kama(close, period=14)
    out["hma"] = _compute_hma(close, period=16)
    change14 = (close - close.shift(14)).abs()
    vol14 = close.diff().abs().rolling(14, min_periods=14).sum().replace(0.0, np.nan)
    out["er"] = (change14 / vol14).fillna(0.0)

    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2.0
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2.0
    span_a = ((tenkan + kijun) / 2.0).shift(26)
    span_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2.0).shift(26)
    out["tenkan"] = tenkan
    out["kijun"] = kijun
    out["cloud_top"] = pd.concat([span_a, span_b], axis=1).max(axis=1)
    out["cloud_bot"] = pd.concat([span_a, span_b], axis=1).min(axis=1)

    # Donchian(20) + VHF(28) (ported from dc.rs + vhf.rs)
    out["dc_high"] = high.shift(1).rolling(20, min_periods=20).max()
    out["dc_low"] = low.shift(1).rolling(20, min_periods=20).min()
    vhf_num = (close.rolling(28).max() - close.rolling(28).min()).abs()
    vhf_den = close.diff().abs().rolling(28).sum().replace(0.0, np.nan)
    out["vhf"] = (vhf_num / vhf_den).fillna(0.0)

    # VIDYA(14) + MACD(12, 26, 9) (ported from vidya.rs + macd.rs)
    out["vidya"] = _compute_vidya(close, period=14)
    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = macd_line - macd_sig

    # Stochastic(14, 3, 3) (ported from stochastics.rs)
    ll14 = low.rolling(14, min_periods=14).min()
    hh14 = high.rolling(14, min_periods=14).max()
    raw_k = 100.0 * (close - ll14) / (hh14 - ll14).replace(0.0, np.nan)
    out["stoch_k"] = raw_k.rolling(3).mean().fillna(50.0)
    out["stoch_d"] = out["stoch_k"].rolling(3).mean().fillna(50.0)

    # CCI(20) (ported from cci.rs)
    tp_sma = typical.rolling(20, min_periods=20).mean()
    mad = typical.rolling(20, min_periods=20).apply(
        lambda x: float(np.mean(np.abs(x - np.mean(x)))), raw=True
    )
    out["cci"] = ((typical - tp_sma) / (0.015 * mad.replace(0.0, np.nan))).fillna(0.0)

    # Williams Alligator (causal SMMA 13/8/5 shifted 8/5/3) + Aroon Oscillator(14)
    hl2_allig = (high + low) / 2.0
    out["allig_jaw"] = hl2_allig.ewm(alpha=1.0 / 13.0, adjust=False).mean().shift(8)
    out["allig_teeth"] = hl2_allig.ewm(alpha=1.0 / 8.0, adjust=False).mean().shift(5)
    out["allig_lips"] = hl2_allig.ewm(alpha=1.0 / 5.0, adjust=False).mean().shift(3)
    aroon_p = 14
    h_vals = high.to_numpy(dtype=float)
    l_vals = low.to_numpy(dtype=float)
    aroon_osc = np.zeros(len(out), dtype=float)
    for idx in range(aroon_p, len(out)):
        win_h = h_vals[idx - aroon_p : idx + 1]
        win_l = l_vals[idx - aroon_p : idx + 1]
        bsh = int(np.argmax(win_h[::-1]))
        bsl = int(np.argmin(win_l[::-1]))
        aroon_osc[idx] = 100.0 * (aroon_p - bsh) / aroon_p - 100.0 * (aroon_p - bsl) / aroon_p
    out["aroon_osc"] = aroon_osc

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1.0 / params.atr_period, adjust=False).mean()

    # ADX(14) chop/trend-strength filter
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr_smooth = tr.ewm(alpha=1.0 / params.adx_period, adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=out.index).ewm(alpha=1.0 / params.adx_period, adjust=False).mean() / tr_smooth
    minus_di = 100.0 * pd.Series(minus_dm, index=out.index).ewm(alpha=1.0 / params.adx_period, adjust=False).mean() / tr_smooth
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)).fillna(0.0)
    out["adx"] = dx.ewm(alpha=1.0 / params.adx_period, adjust=False).mean().fillna(0.0)

    # Mean-reversion Z-score (ported from fx_mean_reversion_ax tutorial)
    mr_mean = close.rolling(params.mr_window, min_periods=params.mr_window).mean()
    mr_std = close.rolling(params.mr_window, min_periods=params.mr_window).std().replace(0.0, np.nan)
    out["zscore"] = ((close - mr_mean) / mr_std).fillna(0.0)

    # Fast vectorized rolling Hurst exponent (ported from hurst_vpin_kraken tutorial)
    log_p = np.log(close.clip(lower=1e-9))
    lags = (2, 4, 8, 16)
    log_lags = np.log(np.array(lags, dtype=float))
    log_lags_centered = log_lags - log_lags.mean()
    denom = float(np.sum(log_lags_centered**2))
    hw = max(24, params.hurst_window)
    lag_stds = np.vstack(
        [
            log_p.diff(lag).rolling(hw, min_periods=20).std().fillna(1e-9).clip(lower=1e-9).to_numpy()
            for lag in lags
        ]
    )
    log_stds = np.log(lag_stds)
    hurst_arr = np.sum(log_lags_centered[:, None] * (log_stds - log_stds.mean(axis=0, keepdims=True)), axis=0) / denom
    out["hurst"] = np.clip(hurst_arr, 0.05, 0.95)

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / params.rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / params.rsi_period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out["rsi"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # Supertrend calculation (classic non-repainting closed-bar bands)
    hl2 = (high + low) / 2.0
    upper_basic = (hl2 + params.supertrend_mult * out["atr"]).to_numpy()
    lower_basic = (hl2 - params.supertrend_mult * out["atr"]).to_numpy()
    close_arr = close.to_numpy()
    n = len(out)

    final_upper = upper_basic.copy()
    final_lower = lower_basic.copy()
    trend = np.ones(n, dtype=np.int8)  # 1 = bullish, -1 = bearish

    for i in range(1, n):
        if upper_basic[i] < final_upper[i - 1] or close_arr[i - 1] > final_upper[i - 1]:
            final_upper[i] = upper_basic[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if lower_basic[i] > final_lower[i - 1] or close_arr[i - 1] < final_lower[i - 1]:
            final_lower[i] = lower_basic[i]
        else:
            final_lower[i] = final_lower[i - 1]

        if trend[i - 1] == -1 and close_arr[i] > final_upper[i - 1]:
            trend[i] = 1
        elif trend[i - 1] == 1 and close_arr[i] < final_lower[i - 1]:
            trend[i] = -1
        else:
            trend[i] = trend[i - 1]

    out["st_trend"] = trend
    out["supertrend"] = np.where(trend == 1, final_lower, final_upper)

    # Volatility regime (ATR relative to its 20-bar mean)
    atr_sma = out["atr"].rolling(20, min_periods=1).mean().replace(0.0, np.nan)
    atr_ratio = (out["atr"] / atr_sma).fillna(1.0)
    out["atr_ratio"] = atr_ratio

    # Non-repainting swing-based Market Structure (BOS / CHoCH)
    lb = max(2, params.swing_lookback)
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    structure = np.full(n, "", dtype=object)
    last_swing_high = np.nan
    last_swing_low = np.nan
    market_bias = 0  # 1 bullish, -1 bearish

    for i in range(lb, n):
        # Confirmed pivot from lb bars ago (strictly causal — no lookahead)
        pivot_idx = i - lb
        if pivot_idx >= lb:
            window_hi = high_arr[pivot_idx - lb : i + 1]
            window_lo = low_arr[pivot_idx - lb : i + 1]
            if high_arr[pivot_idx] >= np.max(window_hi):
                last_swing_high = high_arr[pivot_idx]
            if low_arr[pivot_idx] <= np.min(window_lo):
                last_swing_low = low_arr[pivot_idx]

        if not np.isnan(last_swing_high) and close_arr[i] > last_swing_high:
            structure[i] = "BULL_CHOCH" if market_bias == -1 else "BULL_BOS"
            market_bias = 1
            last_swing_high = np.nan
        elif not np.isnan(last_swing_low) and close_arr[i] < last_swing_low:
            structure[i] = "BEAR_CHOCH" if market_bias == 1 else "BEAR_BOS"
            market_bias = -1
            last_swing_low = np.nan

    out["structure"] = structure

    # 1) Trend-following triggers (VixAlgo Supertrend + EMA + RSI + optional EMA200/ADX scalp filters)
    bull_cond = (out["st_trend"] == 1) & (out["ema_fast"] > out["ema_slow"])
    bear_cond = (out["st_trend"] == -1) & (out["ema_fast"] < out["ema_slow"])

    trend_bull_trig = bull_cond & (~bull_cond.shift(1, fill_value=False)) & (out["rsi"] <= params.rsi_buy_max)
    trend_bear_trig = bear_cond & (~bear_cond.shift(1, fill_value=False)) & (out["rsi"] >= params.rsi_sell_min)

    if params.use_filters:
        htf_bull = close >= out["ema_200"]
        htf_bear = close <= out["ema_200"]
        adx_ok = out["adx"] >= params.adx_min
        trend_bull_trig = trend_bull_trig & htf_bull & adx_ok
        trend_bear_trig = trend_bear_trig & htf_bear & adx_ok

    # 2) Mean-reversion triggers (Bollinger Z-score + RSI oversold/overbought + reversal candle)
    open_s = out["open"].astype(float)
    mr_bull_trig = (
        (out["zscore"].shift(1) <= -params.mr_z_threshold)
        & (close > open_s)
        & (out["rsi"] <= 40.0)
    )
    mr_bear_trig = (
        (out["zscore"].shift(1) >= params.mr_z_threshold)
        & (close < open_s)
        & (out["rsi"] >= 60.0)
    )

    # 3) VWAP Pullback Continuation (high-WR: EMA50/200 trend + pullback to VWAP50 + rejection candle)
    candle_ok = (high - low) < 2.5 * out["atr"]
    ema21_bull = (out["ema_slow"] > out["ema_50"]) if params.use_filters else True
    ema21_bear = (out["ema_slow"] < out["ema_50"]) if params.use_filters else True
    vwap_bull_trig = (
        (out["ema_50"] > out["ema_200"])
        & (close > out["ema_200"])
        & ema21_bull
        & (low <= out["vwap_50"])
        & (close > out["vwap_50"])
        & (close > open_s)
        & candle_ok
        & out["rsi"].between(40.0, 65.0)
    )
    vwap_bear_trig = (
        (out["ema_50"] < out["ema_200"])
        & (close < out["ema_200"])
        & ema21_bear
        & (high >= out["vwap_50"])
        & (close < out["vwap_50"])
        & (close < open_s)
        & candle_ok
        & out["rsi"].between(35.0, 60.0)
    )

    # 4) KAMA + HMA + Kaufman Efficiency Ratio (all-timeframe adaptive trend continuation)
    kama_er_min = 0.30 if params.use_filters else 0.25
    kama_bull_trig = (
        (close > out["kama"])
        & (out["kama"] > out["ema_200"])
        & (out["hma"] > out["hma"].shift(1))
        & (out["hma"].shift(1) <= out["hma"].shift(2))
        & (out["er"] >= kama_er_min)
        & (close > open_s)
        & candle_ok
        & out["rsi"].between(45.0, 68.0)
    )
    kama_bear_trig = (
        (close < out["kama"])
        & (out["kama"] < out["ema_200"])
        & (out["hma"] < out["hma"].shift(1))
        & (out["hma"].shift(1) >= out["hma"].shift(2))
        & (out["er"] >= kama_er_min)
        & (close < open_s)
        & candle_ok
        & out["rsi"].between(32.0, 55.0)
    )

    # 5) Ichimoku Tenkan Pullback + Efficiency Ratio (M1/M30 scalping specialist)
    ichi_er_min = 0.25 if params.use_filters else 0.20
    ichi_bull_trig = (
        (close > out["cloud_top"])
        & (out["tenkan"] > out["kijun"])
        & (low <= out["tenkan"])
        & (close > out["tenkan"])
        & (out["er"] >= ichi_er_min)
        & (close > open_s)
        & candle_ok
        & out["rsi"].between(45.0, 68.0)
    )
    ichi_bear_trig = (
        (close < out["cloud_bot"])
        & (out["tenkan"] < out["kijun"])
        & (high >= out["tenkan"])
        & (close < out["tenkan"])
        & (out["er"] >= ichi_er_min)
        & (close < open_s)
        & candle_ok
        & out["rsi"].between(32.0, 55.0)
    )

    # 6) Stochastic Pullback in Trend (BTC M1/M5/M30/H1 all-TF winner; price must agree with EMA200)
    stoch_bull_trig = (
        (out["ema_50"] > out["ema_200"])
        & (close > out["ema_200"])
        & (out["stoch_k"].shift(1) < 30.0)
        & (out["stoch_k"] > out["stoch_d"])
        & (out["stoch_k"].shift(1) <= out["stoch_d"].shift(1))
        & (close > open_s)
        & candle_ok
    )
    stoch_bear_trig = (
        (out["ema_50"] < out["ema_200"])
        & (close < out["ema_200"])
        & (out["stoch_k"].shift(1) > 70.0)
        & (out["stoch_k"] < out["stoch_d"])
        & (out["stoch_k"].shift(1) >= out["stoch_d"].shift(1))
        & (close < open_s)
        & candle_ok
    )

    # 7) CCI Hook Pullback in Trend (BTC M15/H1 top PF winner; price must agree with EMA200)
    cci_bull_trig = (
        (out["ema_50"] > out["ema_200"])
        & (close > out["ema_200"])
        & (out["cci"].shift(1) <= -100.0)
        & (out["cci"] > -100.0)
        & (close > open_s)
        & candle_ok
    )
    cci_bear_trig = (
        (out["ema_50"] < out["ema_200"])
        & (close < out["ema_200"])
        & (out["cci"].shift(1) >= 100.0)
        & (out["cci"] < 100.0)
        & (close < open_s)
        & candle_ok
    )

    # 8) VIDYA + MACD Histogram Turn (Gold M5/M15 day-trading #1 winner)
    vidya_bull_trig = (
        (out["vidya"] > out["ema_200"])
        & (close > out["vidya"])
        & (out["macd_hist"] > 0.0)
        & (out["macd_hist"].shift(1) <= 0.0)
        & (close > open_s)
        & candle_ok
    )
    vidya_bear_trig = (
        (out["vidya"] < out["ema_200"])
        & (close < out["vidya"])
        & (out["macd_hist"] < 0.0)
        & (out["macd_hist"].shift(1) >= 0.0)
        & (close < open_s)
        & candle_ok
    )

    # 9) Donchian Breakout + VHF Trend Filter (Gold all-TF breakout winner)
    vhf_min = 0.40 if params.use_filters else 0.35
    dc_bull_trig = (
        (close > out["ema_200"])
        & (close > out["dc_high"])
        & (out["vhf"] >= vhf_min)
        & (close > open_s)
        & candle_ok
    )
    dc_bear_trig = (
        (close < out["ema_200"])
        & (close < out["dc_low"])
        & (out["vhf"] >= vhf_min)
        & (close < open_s)
        & candle_ok
    )

    # 10) Williams Alligator + Aroon Oscillator + ADX (BTC M5 shallow trend-pullback specialist)
    allig_adx_min = 25.0 if params.use_filters else 20.0
    allig_bull_trig = (
        (out["allig_lips"] > out["allig_teeth"])
        & (out["allig_teeth"] > out["allig_jaw"])
        & (out["allig_lips"] > out["allig_lips"].shift(1))
        & (low <= out["allig_lips"])
        & (low > out["allig_jaw"])
        & (close > out["allig_teeth"])
        & (out["aroon_osc"] >= 30.0)
        & (out["adx"] >= allig_adx_min)
    )
    allig_bear_trig = (
        (out["allig_lips"] < out["allig_teeth"])
        & (out["allig_teeth"] < out["allig_jaw"])
        & (out["allig_lips"] < out["allig_lips"].shift(1))
        & (high >= out["allig_lips"])
        & (high < out["allig_jaw"])
        & (close < out["allig_teeth"])
        & (out["aroon_osc"] <= -30.0)
        & (out["adx"] >= allig_adx_min)
    )

    # 11) DEMA + AMAT Pullback (ported from dema.rs + amat.rs; Gold D1/H1 top high-WR winner)
    e10 = close.ewm(span=10, adjust=False).mean()
    dema10 = 2.0 * e10 - e10.ewm(span=10, adjust=False).mean()
    e30 = close.ewm(span=30, adjust=False).mean()
    dema30 = 2.0 * e30 - e30.ewm(span=30, adjust=False).mean()
    dema_bull_trig = (
        (dema10 > dema30)
        & (dema10 > dema10.shift(1))
        & (dema30 > dema30.shift(1))
        & (close > out["ema_200"])
        & (low <= dema10)
        & (close > dema10)
        & (close > open_s)
        & candle_ok
    )
    dema_bear_trig = (
        (dema10 < dema30)
        & (dema10 < dema10.shift(1))
        & (dema30 < dema30.shift(1))
        & (close < out["ema_200"])
        & (high >= dema10)
        & (close < dema10)
        & (close < open_s)
        & candle_ok
    )

    # 12) Linear Regression Channel Pullback (ported from lr.rs; Gold D1 63% WR champion)
    lr_w = 20
    lr_slope = np.full(n, np.nan)
    lr_val = np.full(n, np.nan)
    if n >= lr_w:
        lr_x = np.arange(lr_w, dtype=float)
        lr_xm = lr_x - lr_x.mean()
        lr_xvar = float(np.sum(lr_xm**2))
        lr_win = np.lib.stride_tricks.sliding_window_view(close_arr, lr_w)
        lr_ym = lr_win.mean(axis=1)
        lr_s_arr = ((lr_win - lr_ym[:, None]) * lr_xm[None, :]).sum(axis=1) / lr_xvar
        lr_slope[lr_w - 1 :] = lr_s_arr
        lr_val[lr_w - 1 :] = lr_ym + lr_s_arr * (lr_w - 1 - lr_x.mean())
    lr_s = pd.Series(lr_slope, index=out.index)
    lr_v = pd.Series(lr_val, index=out.index)
    lr_bull_trig = (lr_s > 0.0) & (close > out["ema_200"]) & (low <= lr_v) & (close > lr_v) & (close > open_s) & candle_ok
    lr_bear_trig = (lr_s < 0.0) & (close < out["ema_200"]) & (high >= lr_v) & (close < lr_v) & (close < open_s) & candle_ok

    # 13) Keltner + Bollinger Squeeze Breakout (ported from kc.rs + bb.rs; Gold H1 breakout winner)
    ema20 = close.ewm(span=20, adjust=False).mean()
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    kc_up = ema20 + 1.5 * out["atr"]
    kc_lo = ema20 - 1.5 * out["atr"]
    in_squeeze = ((bb_mid + 2.0 * bb_std) < kc_up) & ((bb_mid - 2.0 * bb_std) > kc_lo)
    was_squeeze = in_squeeze.rolling(5).max().shift(1).fillna(0) > 0
    sq_bull_trig = was_squeeze & (~in_squeeze) & (close > out["ema_200"]) & (close > kc_up) & (close > open_s) & candle_ok
    sq_bear_trig = was_squeeze & (~in_squeeze) & (close < out["ema_200"]) & (close < kc_lo) & (close < open_s) & candle_ok

    strat = params.strategy.lower()
    warmup = max(params.slow_ema, params.atr_period, params.rsi_period, params.mr_window, 78)
    signal = np.full(n, "HOLD", dtype=object)
    hurst_vals = out["hurst"].to_numpy()

    # Optional London/NY session gate (07:00-17:00 UTC)
    if params.session_only:
        if "time" in out.columns:
            hours = pd.to_datetime(out["time"], unit="s", utc=True).dt.hour
        elif "time_str" in out.columns:
            hours = pd.to_datetime(out["time_str"], utc=True, errors="coerce").dt.hour.fillna(12)
        else:
            hours = pd.Series(12, index=out.index)
        session_ok = hours.between(params.session_start_utc, params.session_end_utc).to_numpy()
    else:
        session_ok = np.ones(n, dtype=bool)

    for i in range(warmup, n):
        if not bool(session_ok[i]):
            continue
        if strat == "stoch_pullback":
            if bool(stoch_bull_trig.iloc[i]):
                signal[i] = "BUY"
            elif bool(stoch_bear_trig.iloc[i]):
                signal[i] = "SELL"
        elif strat == "cci_hook":
            if bool(cci_bull_trig.iloc[i]):
                signal[i] = "BUY"
            elif bool(cci_bear_trig.iloc[i]):
                signal[i] = "SELL"
        elif strat == "vidya_macd":
            if bool(vidya_bull_trig.iloc[i]):
                signal[i] = "BUY"
            elif bool(vidya_bear_trig.iloc[i]):
                signal[i] = "SELL"
        elif strat == "donchian_vhf":
            if bool(dc_bull_trig.iloc[i]):
                signal[i] = "BUY"
            elif bool(dc_bear_trig.iloc[i]):
                signal[i] = "SELL"
        elif strat == "alligator_aroon_adx":
            if bool(allig_bull_trig.iloc[i]):
                signal[i] = "BUY"
            elif bool(allig_bear_trig.iloc[i]):
                signal[i] = "SELL"
        elif strat == "dema_amat":
            if bool(dema_bull_trig.iloc[i]):
                signal[i] = "BUY"
            elif bool(dema_bear_trig.iloc[i]):
                signal[i] = "SELL"
        elif strat == "linreg_pullback":
            if bool(lr_bull_trig.iloc[i]):
                signal[i] = "BUY"
            elif bool(lr_bear_trig.iloc[i]):
                signal[i] = "SELL"
        elif strat == "kc_bb_squeeze":
            if bool(sq_bull_trig.iloc[i]):
                signal[i] = "BUY"
            elif bool(sq_bear_trig.iloc[i]):
                signal[i] = "SELL"
        elif strat == "kama_hma":
            if bool(kama_bull_trig.iloc[i]):
                signal[i] = "BUY"
            elif bool(kama_bear_trig.iloc[i]):
                signal[i] = "SELL"
        elif strat == "ichimoku_tenkan":
            if bool(ichi_bull_trig.iloc[i]):
                signal[i] = "BUY"
            elif bool(ichi_bear_trig.iloc[i]):
                signal[i] = "SELL"
        elif strat == "vwap_pullback":
            if bool(vwap_bull_trig.iloc[i]):
                signal[i] = "BUY"
            elif bool(vwap_bear_trig.iloc[i]):
                signal[i] = "SELL"
        elif strat == "mean_reversion":
            if bool(mr_bull_trig.iloc[i]):
                signal[i] = "BUY"
            elif bool(mr_bear_trig.iloc[i]):
                signal[i] = "SELL"
        elif strat == "hurst_auto":
            h_val = float(hurst_vals[i])
            if h_val > 0.55:
                if bool(trend_bull_trig.iloc[i]):
                    signal[i] = "BUY"
                elif bool(trend_bear_trig.iloc[i]):
                    signal[i] = "SELL"
            elif h_val < 0.45:
                if bool(mr_bull_trig.iloc[i]):
                    signal[i] = "BUY"
                elif bool(mr_bear_trig.iloc[i]):
                    signal[i] = "SELL"
        else:
            if bool(trend_bull_trig.iloc[i]):
                signal[i] = "BUY"
            elif bool(trend_bear_trig.iloc[i]):
                signal[i] = "SELL"

    out["signal"] = signal

    # Confluence confidence score (0-100) aligned with the actual BUY/SELL signal direction
    # (falls back to Supertrend direction on HOLD bars for chart trend-strength display)
    ema_bull = (out["ema_fast"] > out["ema_slow"]).to_numpy()
    rsi_arr = out["rsi"].to_numpy()
    atr_ratio_arr = atr_ratio.to_numpy()
    confidence = np.zeros(n, dtype=np.int32)
    for i in range(n):
        sig_i = signal[i]
        bull = True if sig_i == "BUY" else (False if sig_i == "SELL" else (trend[i] == 1))
        st_aligned = (bull and trend[i] == 1) or ((not bull) and trend[i] == -1)
        score = 35 if st_aligned else 0
        if (bull and ema_bull[i]) or ((not bull) and (not ema_bull[i])):
            score += 25
        if bull and 45.0 <= rsi_arr[i] <= params.rsi_buy_max:
            score += 20
        elif (not bull) and params.rsi_sell_min <= rsi_arr[i] <= 55.0:
            score += 20
        elif (bull and rsi_arr[i] < 45.0) or ((not bull) and rsi_arr[i] > 55.0):
            score += 10
        if atr_ratio_arr[i] >= 0.95:
            score += 10
        if (bull and structure[i] in ("BULL_BOS", "BULL_CHOCH")) or (
            (not bull) and structure[i] in ("BEAR_BOS", "BEAR_CHOCH")
        ):
            score += 10
        confidence[i] = min(score, 100)
    out["confidence"] = confidence
    return out


def backtrack_signals(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    params: SignalParams | None = None,
) -> BacktestSummary:
    """Run indicators and backtrack every Buy/Sell signal through subsequent bars."""
    cfg = params if params is not None else SignalParams()
    enriched = compute_indicators(df, cfg)

    trades: list[BacktestTrade] = []
    open_sig: TradeSignal | None = None
    active_sl: float = 0.0
    strat_key = cfg.strategy.lower()
    is_mr = strat_key == "mean_reversion"
    is_pullback = strat_key in (
        "vwap_pullback",
        "kama_hma",
        "ichimoku_tenkan",
        "stoch_pullback",
        "cci_hook",
        "vidya_macd",
        "donchian_vhf",
        "alligator_aroon_adx",
        "dema_amat",
        "linreg_pullback",
        "kc_bb_squeeze",
    )
    # Pullback engines use strict 1:2 RR (2.0x ATR SL / 4.0x ATR TP) + 3-bar cooldown
    effective_sl_mult = 2.0 if is_pullback else cfg.sl_atr_mult
    effective_tp_mult = 4.0 if is_pullback else (cfg.tp1_atr_mult if is_mr else cfg.tp_atr_mult)
    cooldown = 3 if is_pullback else 0
    last_exit_idx = -cooldown

    for i in range(len(enriched)):
        row = enriched.iloc[i]
        ts = str(row["time_str"])
        hi = float(row["high"])
        lo = float(row["low"])
        cl = float(row["close"])
        sig_str = str(row["signal"])
        atr = float(row["atr"])
        rsi = float(row["rsi"])

        # Check exit on currently open trade first
        if open_sig is not None:
            if open_sig.side == "BUY":
                if lo <= active_sl:
                    pnl = (active_sl - open_sig.entry) - cfg.spread_cost
                    outcome = "BE" if abs(pnl) < 1e-6 else ("TP" if pnl > 0 else "SL")
                    trades.append(BacktestTrade(open_sig, ts, active_sl, outcome, pnl))
                    open_sig = None
                    last_exit_idx = i
                elif hi >= open_sig.tp:
                    pnl = (open_sig.tp - open_sig.entry) - cfg.spread_cost
                    trades.append(BacktestTrade(open_sig, ts, open_sig.tp, "TP", pnl))
                    open_sig = None
                    last_exit_idx = i
                elif (not is_pullback) and sig_str == "SELL":
                    pnl = (cl - open_sig.entry) - cfg.spread_cost
                    trades.append(BacktestTrade(open_sig, ts, cl, "REVERSE", pnl))
                    open_sig = None
                    last_exit_idx = i
                elif (not is_pullback) and cfg.use_filters and hi >= open_sig.tp1 and active_sl < open_sig.entry:
                    # Move stop to breakeven (+small buffer) once TP1 is reached
                    active_sl = open_sig.entry + cfg.spread_cost
            else:
                if hi >= active_sl:
                    pnl = (open_sig.entry - active_sl) - cfg.spread_cost
                    outcome = "BE" if abs(pnl) < 1e-6 else ("TP" if pnl > 0 else "SL")
                    trades.append(BacktestTrade(open_sig, ts, active_sl, outcome, pnl))
                    open_sig = None
                    last_exit_idx = i
                elif lo <= open_sig.tp:
                    pnl = (open_sig.entry - open_sig.tp) - cfg.spread_cost
                    trades.append(BacktestTrade(open_sig, ts, open_sig.tp, "TP", pnl))
                    open_sig = None
                    last_exit_idx = i
                elif (not is_pullback) and sig_str == "BUY":
                    pnl = (open_sig.entry - cl) - cfg.spread_cost
                    trades.append(BacktestTrade(open_sig, ts, cl, "REVERSE", pnl))
                    open_sig = None
                    last_exit_idx = i
                elif (not is_pullback) and cfg.use_filters and lo <= open_sig.tp1 and active_sl > open_sig.entry:
                    active_sl = open_sig.entry - cfg.spread_cost

        # Open a new trade if flat, past cooldown, and signal triggered
        if open_sig is None and (i - last_exit_idx) >= cooldown and sig_str in ("BUY", "SELL") and atr > 0:
            conf = int(row["confidence"])
            if sig_str == "BUY":
                sl = cl - effective_sl_mult * atr
                tp = cl + effective_tp_mult * atr
                tp1 = cl + cfg.tp1_atr_mult * atr
                tp2 = cl + cfg.tp2_atr_mult * atr
                tp3 = cl + cfg.tp3_atr_mult * atr
                strength = "STRONG BUY" if conf >= 80 else "BUY"
            else:
                sl = cl + effective_sl_mult * atr
                tp = cl - effective_tp_mult * atr
                tp1 = cl - cfg.tp1_atr_mult * atr
                tp2 = cl - cfg.tp2_atr_mult * atr
                tp3 = cl - cfg.tp3_atr_mult * atr
                strength = "STRONG SELL" if conf >= 80 else "SELL"
            open_sig = TradeSignal(
                timestamp=ts,
                side=sig_str,
                entry=cl,
                sl=sl,
                tp=tp,
                rsi=rsi,
                atr=atr,
                tp1=tp1,
                tp2=tp2,
                tp3=tp3,
                confidence=conf,
                strength=strength,
            )
            active_sl = sl

    # Mark any still-open trade at the final bar
    last = enriched.iloc[-1]
    if open_sig is not None:
        cl = float(last["close"])
        pnl = (cl - open_sig.entry) if open_sig.side == "BUY" else (open_sig.entry - cl)
        trades.append(BacktestTrade(open_sig, str(last["time_str"]), cl, "OPEN", pnl))

    closed = [t for t in trades if t.outcome != "OPEN"]
    wins = sum(1 for t in closed if t.pnl_price > 0)
    losses = sum(1 for t in closed if t.pnl_price <= 0)
    win_rate = (wins / len(closed) * 100.0) if closed else 0.0
    gross_profit = sum(t.pnl_price for t in closed if t.pnl_price > 0)
    gross_loss = abs(sum(t.pnl_price for t in closed if t.pnl_price < 0))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)
    net_pnl = sum(t.pnl_price for t in closed)

    latest_sig = str(last["signal"])
    latest_close = float(last["close"])
    latest_atr = float(last["atr"])
    latest_sl: float | None = None
    latest_tp: float | None = None
    if latest_sig == "BUY":
        latest_sl = latest_close - cfg.sl_atr_mult * latest_atr
        latest_tp = latest_close + cfg.tp_atr_mult * latest_atr
    elif latest_sig == "SELL":
        latest_sl = latest_close + cfg.sl_atr_mult * latest_atr
        latest_tp = latest_close - cfg.tp_atr_mult * latest_atr

    return BacktestSummary(
        symbol=symbol,
        timeframe=timeframe,
        bars_analyzed=len(enriched),
        total_signals=len(trades),
        closed_trades=len(closed),
        wins=wins,
        losses=losses,
        win_rate_pct=win_rate,
        net_pnl_price=net_pnl,
        profit_factor=profit_factor,
        latest_bar_time=str(last["time_str"]),
        latest_close=latest_close,
        latest_signal=latest_sig,
        latest_sl=latest_sl,
        latest_tp=latest_tp,
        trades=trades,
    )


def fetch_exness_bars_df(
    config: ExnessMT5Config,
    symbol: str,
    timeframe: str = "M5",
    bars: int = 500,
    mt5_module: Any | None = None,
) -> pd.DataFrame:
    """Connect to Exness MT5 and fetch historical closed OHLCV bars as a DataFrame."""
    if mt5_module is None:
        import MetaTrader5 as mt5  # type: ignore[import-not-found]
    else:
        mt5 = mt5_module

    tf_key = timeframe.upper()
    if tf_key not in MT5_TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe '{timeframe}'. Supported: {sorted(MT5_TIMEFRAMES)}")

    kwargs: dict[str, Any] = {}
    if config.mt5_path:
        kwargs["path"] = config.mt5_path
    if config.login is not None and config.password is not None and config.server is not None:
        kwargs["login"] = config.login
        kwargs["password"] = config.password
        kwargs["server"] = config.server

    if not mt5.initialize(**kwargs):
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

    try:
        mt5.symbol_select(symbol, True)
        mt5_tf = getattr(mt5, MT5_TIMEFRAMES[tf_key])
        # Start from pos=1 to use only closed bars (prevents repainting on live forming candle)
        rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 1, bars)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"No bars returned for {symbol} {tf_key}: {mt5.last_error()}")
    finally:
        mt5.shutdown()

    df = pd.DataFrame(rates)
    df["time_str"] = [
        datetime.fromtimestamp(int(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        for t in df["time"]
    ]
    return df


def format_report(summary: BacktestSummary, recent_count: int = 10) -> str:
    """Format a concise terminal summary of signals and backtrack results."""
    pf_str = f"{summary.profit_factor:.2f}" if np.isfinite(summary.profit_factor) else "INF"
    lines = [
        f"=== Exness Signal Backtrack: {summary.symbol} ({summary.timeframe}) ===",
        f"Bars analyzed : {summary.bars_analyzed} (closed bars, non-repainting)",
        f"Total signals : {summary.total_signals} | Closed: {summary.closed_trades} "
        f"(W:{summary.wins} / L:{summary.losses} | WinRate: {summary.win_rate_pct:.1f}%)",
        f"Net PnL (px)  : {summary.net_pnl_price:+.5f} | Profit Factor: {pf_str}",
        f"Latest bar    : {summary.latest_bar_time} UTC | Close: {summary.latest_close:.5f} | "
        f"Signal: {summary.latest_signal}",
    ]
    if summary.latest_sl is not None and summary.latest_tp is not None:
        lines.append(f"Suggested SL/TP: SL={summary.latest_sl:.5f} | TP={summary.latest_tp:.5f}")

    lines.append(f"\nRecent signals (last {min(recent_count, len(summary.trades))}):")
    lines.append(f"{'Time (UTC)':<17} {'Side':<5} {'Entry':>10} {'SL':>10} {'TP':>10} {'Exit':>10} {'Result':<8} {'PnL':>10}")
    for tr in summary.trades[-recent_count:]:
        s = tr.signal
        lines.append(
            f"{s.timestamp:<17} {s.side:<5} {s.entry:>10.5f} {s.sl:>10.5f} "
            f"{s.tp:>10.5f} {tr.exit_price:>10.5f} {tr.outcome:<8} {tr.pnl_price:>+10.5f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exness MT5 Buy/Sell signal generator & backtracker")
    parser.add_argument("--symbol", default="EURUSDm", help="Exness MT5 symbol (e.g. EURUSDm, XAUUSDm)")
    parser.add_argument("--timeframe", default="M5", help="Timeframe (M1, M5, M15, M30, H1, H4, D1)")
    parser.add_argument("--bars", type=int, default=500, help="Number of historical closed bars")
    parser.add_argument("--recent", type=int, default=10, help="Number of recent signals to print")
    parser.add_argument("--env", default=None, help="Path to .env file")
    parser.add_argument("--chart", default=None, help="Output path for interactive HTML chart")
    parser.add_argument("--open", action="store_true", help="Open generated chart in default browser")
    args = parser.parse_args()

    cfg = ExnessMT5Config.from_env(args.env)
    df = fetch_exness_bars_df(cfg, symbol=args.symbol, timeframe=args.timeframe, bars=args.bars)
    params = SignalParams()
    enriched = compute_indicators(df, params)
    summary = backtrack_signals(df, symbol=args.symbol, timeframe=args.timeframe, params=params)
    print(format_report(summary, recent_count=args.recent))

    if args.chart or args.open:
        import webbrowser
        from pathlib import Path

        from exness_mt5.chart import build_signal_chart

        chart_path = (
            Path(args.chart)
            if args.chart
            else Path("logs") / "charts" / f"{args.symbol}_{args.timeframe}.html"
        )
        saved = build_signal_chart(enriched, summary, chart_path)
        print(f"\nChart saved: {saved.resolve()}")
        if args.open:
            webbrowser.open(saved.resolve().as_uri())


if __name__ == "__main__":
    main()

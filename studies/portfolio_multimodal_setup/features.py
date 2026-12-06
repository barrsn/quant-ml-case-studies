"""Causal feature engineering, MTF alignment, sequence & 2D candlestick rasterizer, and causality audit."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numba import njit
from studies.portfolio_multimodal_setup.config import CACHE_DIR
from studies.portfolio_multimodal_setup.data import AssetDataset

from algosoa.features.factory import build_features
from algosoa.features.mtf import MTFSpec, join_causal

# Ordered 24 causal channels fed into the Gated Causal TCN (shape: N x 24 x 48)
SEQ_CHANNEL_NAMES: tuple[str, ...] = (
    "ret_1",
    "ret_4",
    "body_atr",
    "upper_wick_atr",
    "lower_wick_atr",
    "clv",
    "range_atr",
    "ema8_dist_atr",
    "ema20_dist_atr",
    "ema50_dist_atr",
    "vwap_dist_atr",
    "orb_high_dist_atr",
    "orb_low_dist_atr",
    "atr_pct_z",
    "atr_comp",
    "squeeze_ratio",
    "rel_vol_log",
    "effort_vs_result",
    "climax_vol_z",
    "delta_vol_ratio",
    "swing_hi_dist_atr",
    "swing_lo_dist_atr",
    "htf60_trend_z",
    "htf1d_trend_z",
)


@dataclass
class ComputedFeatureBundle:
    """Aligned tabular features, raw OHLCV/ATR arrays, and metadata for one asset."""

    symbol: str
    bars_15m: pd.DataFrame
    feat_df: pd.DataFrame
    tabular_cols: list[str]
    seq_matrix: np.ndarray  # (T, 24) float32 aligned to bars_15m


def _wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int = 14) -> np.ndarray:
    n = len(close)
    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = close[0]
    prev_c[1:] = close[:-1]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr = np.empty(n, dtype=np.float64)
    alpha = 1.0 / float(window)
    atr[0] = tr[0]
    for i in range(1, n):
        atr[i] = (1.0 - alpha) * atr[i - 1] + alpha * tr[i]
    return np.maximum(atr, 1e-6)


@njit(cache=True)
def _causal_swing_arrays(high: np.ndarray, low: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal swing high/low levels: a pivot at p is confirmed ONLY at bar p + k."""
    n = len(high)
    last_hi = np.full(n, np.nan, dtype=np.float64)
    last_lo = np.full(n, np.nan, dtype=np.float64)
    cur_hi = high[0]
    cur_lo = low[0]
    for t in range(n):
        p = t - k
        if p >= k:
            is_hi = True
            is_lo = True
            hp = high[p]
            lp = low[p]
            for d in range(1, k + 1):
                if high[p - d] >= hp or high[p + d] > hp:
                    is_hi = False
                if low[p - d] <= lp or low[p + d] < lp:
                    is_lo = False
            if is_hi:
                cur_hi = hp
            if is_lo:
                cur_lo = lp
        last_hi[t] = cur_hi
        last_lo[t] = cur_lo
    return last_hi, last_lo


def _causal_htf_summary(bars_htf: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Compute causal higher-timeframe trend/vol columns, carrying explicit feature_time."""
    c = bars_htf["Close"].astype(float)
    h = bars_htf["High"].astype(float)
    lo = bars_htf["Low"].astype(float)
    atr = pd.Series(_wilder_atr(h.to_numpy(), lo.to_numpy(), c.to_numpy(), 14), index=bars_htf.index)
    ema10 = c.ewm(span=10, adjust=False).mean()
    ema30 = c.ewm(span=30, adjust=False).mean()
    ret1 = np.log(c / c.shift(1).replace(0.0, np.nan)).fillna(0.0)
    rv20 = ret1.rolling(20, min_periods=5).std().fillna(0.0)
    out = pd.DataFrame(
        {
            "feature_time": pd.to_datetime(bars_htf["available_at"], utc=True),
            f"{prefix}_trend_z": ((ema10 - ema30) / atr).clip(-5.0, 5.0).fillna(0.0),
            f"{prefix}_close_ema_z": ((c - ema10) / atr).clip(-5.0, 5.0).fillna(0.0),
            f"{prefix}_rv20": rv20,
        },
        index=bars_htf.index,
    )
    return out


def compute_feature_bundle(
    asset: AssetDataset,
    *,
    vix_daily: pd.DataFrame | None = None,
    use_core_factory: bool = True,
) -> ComputedFeatureBundle:
    """Compute canonical CORE features + causal Wyckoff/VSA/ORB/VWAP/structure/MTF features."""
    bars = asset.bars_15m.copy()
    o = bars["Open"].to_numpy(dtype=np.float64)
    h = bars["High"].to_numpy(dtype=np.float64)
    lo = bars["Low"].to_numpy(dtype=np.float64)
    c = bars["Close"].to_numpy(dtype=np.float64)
    v = np.maximum(bars["Volume"].to_numpy(dtype=np.float64), 0.0)
    up_v = np.maximum(bars["UpVolume"].to_numpy(dtype=np.float64), 0.0) if "UpVolume" in bars else v * 0.5
    dn_v = np.maximum(bars["DownVolume"].to_numpy(dtype=np.float64), 0.0) if "DownVolume" in bars else v * 0.5

    atr14 = _wilder_atr(h, lo, c, 14)
    atr5 = _wilder_atr(h, lo, c, 5)
    atr20 = _wilder_atr(h, lo, c, 20)

    s_close = pd.Series(c, index=bars.index)
    s_high = pd.Series(h, index=bars.index)
    s_low = pd.Series(lo, index=bars.index)
    s_vol = pd.Series(v, index=bars.index)

    ema8 = s_close.ewm(span=8, adjust=False).mean().to_numpy()
    ema20 = s_close.ewm(span=20, adjust=False).mean().to_numpy()
    ema50 = s_close.ewm(span=50, adjust=False).mean().to_numpy()
    sma20 = s_close.rolling(20, min_periods=1).mean().to_numpy()
    std20 = s_close.rolling(20, min_periods=2).std().fillna(0.0).to_numpy()

    # Causal session VWAP & ORB (first 2 bars = 30m of session)
    sess = bars["session"].to_numpy()
    tp = (h + lo + c) / 3.0
    vwap = np.empty_like(c)
    orb_hi = np.empty_like(c)
    orb_lo = np.empty_like(c)
    orb_ready = np.zeros_like(c)
    bar_in_sess = np.zeros(len(c), dtype=np.int32)

    cum_pv = 0.0
    cum_v = 0.0
    cur_sess = None
    b_idx = 0
    s_hi = h[0]
    s_lo = lo[0]
    for i in range(len(c)):
        if sess[i] != cur_sess:
            cur_sess = sess[i]
            cum_pv = 0.0
            cum_v = 0.0
            b_idx = 0
            s_hi = h[i]
            s_lo = lo[i]
        bar_in_sess[i] = b_idx
        cum_pv += tp[i] * v[i]
        cum_v += v[i]
        vwap[i] = cum_pv / cum_v if cum_v > 0 else tp[i]
        if b_idx < 2:
            s_hi = max(s_hi, h[i]) if b_idx > 0 else h[i]
            s_lo = min(s_lo, lo[i]) if b_idx > 0 else lo[i]
        orb_hi[i] = s_hi
        orb_lo[i] = s_lo
        orb_ready[i] = 1.0 if b_idx >= 2 else 0.0
        b_idx += 1

    # Causal swings (k=3 confirmed at t)
    swing_hi, swing_lo = _causal_swing_arrays(h, lo, k=3)
    prior_20_hi = s_high.shift(1).rolling(20, min_periods=1).max().fillna(s_high).to_numpy()
    prior_20_lo = s_low.shift(1).rolling(20, min_periods=1).min().fillna(s_low).to_numpy()

    # Volume & Wyckoff/VSA metrics
    vol_ma20 = s_vol.rolling(20, min_periods=1).mean().to_numpy()
    vol_sd20 = s_vol.rolling(20, min_periods=2).std().fillna(1.0).to_numpy()
    rel_vol = v / np.maximum(vol_ma20, 1.0)
    climax_vol_z = (v - vol_ma20) / np.maximum(vol_sd20, 1.0)
    bar_range = np.maximum(h - lo, 1e-6)
    clv = (c - lo) / bar_range
    body = c - o
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - lo
    effort_vs_result = rel_vol / (np.abs(body) / atr14 + 0.15)
    delta_vol_ratio = (up_v - dn_v) / np.maximum(v, 1.0)

    # Compression / Bollinger-Keltner squeeze
    bb_width = 4.0 * std20 / np.maximum(sma20, 1e-6)
    kc_width = 3.0 * atr14 / np.maximum(sma20, 1e-6)
    squeeze_ratio = bb_width / np.maximum(kc_width, 1e-6)
    atr_comp = atr5 / np.maximum(atr20, 1e-6)

    # ATR percentile / z-score (rolling 120 bars)
    atr_pct = atr14 / np.maximum(c, 1e-6)
    s_atr_pct = pd.Series(atr_pct, index=bars.index)
    atr_pct_z = (
        (s_atr_pct - s_atr_pct.rolling(120, min_periods=10).mean())
        / s_atr_pct.rolling(120, min_periods=10).std().clip(lower=1e-6)
    ).fillna(0.0).clip(-4.0, 4.0).to_numpy()
    atr_pct_rank = s_atr_pct.rolling(120, min_periods=10).rank(pct=True).fillna(0.5).to_numpy()

    ret_1 = np.log(np.maximum(c, 1e-6) / np.maximum(np.roll(c, 1), 1e-6))
    ret_1[0] = 0.0
    ret_4 = np.log(np.maximum(c, 1e-6) / np.maximum(np.roll(c, 4), 1e-6))
    ret_4[:4] = 0.0

    # Higher-timeframe causal join (60m & 1D) using algosoa.features.mtf.join_causal
    base_time = pd.DataFrame({"decision_time": pd.to_datetime(bars["available_at"], utc=True)}, index=bars.index)
    htf60 = _causal_htf_summary(asset.bars_60m, "m60")
    htf1d = _causal_htf_summary(asset.bars_1d, "d1")

    j60 = join_causal(base_time, htf60, MTFSpec("60m", prefix="htf60"), decision_col="decision_time")
    j1d = join_causal(base_time, htf1d, MTFSpec("1D", prefix="htf1d"), decision_col="decision_time")

    htf60_trend = j60["htf60__m60_trend_z"].fillna(0.0).to_numpy(dtype=np.float64)
    htf60_dist = j60["htf60__m60_close_ema_z"].fillna(0.0).to_numpy(dtype=np.float64)
    htf60_rv = j60["htf60__m60_rv20"].fillna(0.0).to_numpy(dtype=np.float64)
    htf1d_trend = j1d["htf1d__d1_trend_z"].fillna(0.0).to_numpy(dtype=np.float64)
    htf1d_dist = j1d["htf1d__d1_close_ema_z"].fillna(0.0).to_numpy(dtype=np.float64)

    # Prior-day VIX causal join
    if vix_daily is not None and not vix_daily.empty:
        vix_src = pd.DataFrame(
            {
                "feature_time": pd.to_datetime(vix_daily["available_at"], utc=True),
                "vix_close": vix_daily["vix_close"].to_numpy(dtype=np.float64),
                "vix_chg5": (vix_daily["vix_close"] - vix_daily["vix_close"].shift(5)).fillna(0.0).to_numpy(dtype=np.float64),
            },
            index=vix_daily.index,
        )
        jvix = join_causal(base_time, vix_src, MTFSpec("1D", prefix="vix"), decision_col="decision_time")
        vix_level = jvix["vix__vix_close"].fillna(20.0).to_numpy(dtype=np.float64)
        vix_chg5 = jvix["vix__vix_chg5"].fillna(0.0).to_numpy(dtype=np.float64)
    else:
        vix_level = np.full(len(c), 20.0, dtype=np.float64)
        vix_chg5 = np.zeros(len(c), dtype=np.float64)

    # Assemble domain feature DataFrame
    feat_df = pd.DataFrame(
        {
            "ATR_14": atr14,
            "atr_pct": atr_pct,
            "atr_pct_z": atr_pct_z,
            "atr_pct_rank": atr_pct_rank,
            "atr_comp": np.clip(atr_comp, 0.2, 3.0),
            "ret_1": np.clip(ret_1, -0.15, 0.15),
            "ret_4": np.clip(ret_4, -0.25, 0.25),
            "body_atr": np.clip(body / atr14, -5.0, 5.0),
            "upper_wick_atr": np.clip(upper_wick / atr14, 0.0, 5.0),
            "lower_wick_atr": np.clip(lower_wick / atr14, 0.0, 5.0),
            "clv": clv,
            "range_atr": np.clip(bar_range / atr14, 0.0, 6.0),
            "ema8": ema8,
            "ema20": ema20,
            "ema50": ema50,
            "ema8_dist_atr": np.clip((c - ema8) / atr14, -6.0, 6.0),
            "ema20_dist_atr": np.clip((c - ema20) / atr14, -8.0, 8.0),
            "ema50_dist_atr": np.clip((c - ema50) / atr14, -10.0, 10.0),
            "ema_trend_sep": np.clip((ema8 - ema50) / atr14, -8.0, 8.0),
            "vwap": vwap,
            "vwap_dist_atr": np.clip((c - vwap) / atr14, -8.0, 8.0),
            "orb_hi": orb_hi,
            "orb_lo": orb_lo,
            "orb_ready": orb_ready,
            "orb_high_dist_atr": np.clip((c - orb_hi) / atr14, -8.0, 8.0),
            "orb_low_dist_atr": np.clip((c - orb_lo) / atr14, -8.0, 8.0),
            "orb_width_atr": np.clip((orb_hi - orb_lo) / atr14, 0.0, 8.0),
            "bar_in_sess": bar_in_sess.astype(np.float64) / 26.0,
            "squeeze_ratio": np.clip(squeeze_ratio, 0.2, 3.0),
            "rel_vol": np.clip(rel_vol, 0.0, 10.0),
            "rel_vol_log": np.log1p(np.clip(rel_vol, 0.0, 10.0)),
            "effort_vs_result": np.clip(effort_vs_result, 0.0, 10.0),
            "climax_vol_z": np.clip(climax_vol_z, -3.0, 6.0),
            "delta_vol_ratio": np.clip(delta_vol_ratio, -1.0, 1.0),
            "swing_hi": swing_hi,
            "swing_lo": swing_lo,
            "swing_hi_dist_atr": np.clip((c - swing_hi) / atr14, -8.0, 8.0),
            "swing_lo_dist_atr": np.clip((c - swing_lo) / atr14, -8.0, 8.0),
            "prior20_hi_dist_atr": np.clip((c - prior_20_hi) / atr14, -8.0, 8.0),
            "prior20_lo_dist_atr": np.clip((c - prior_20_lo) / atr14, -8.0, 8.0),
            "spring_probe_bull": ((lo < prior_20_lo) & (c > prior_20_lo) & (clv > 0.55)).astype(np.float64),
            "upthrust_probe_bear": ((h > prior_20_hi) & (c < prior_20_hi) & (clv < 0.45)).astype(np.float64),
            "htf60_trend_z": htf60_trend,
            "htf60_dist_z": htf60_dist,
            "htf60_rv": htf60_rv,
            "htf1d_trend_z": htf1d_trend,
            "htf1d_dist_z": htf1d_dist,
            "vix_level": vix_level,
            "vix_chg5": vix_chg5,
        },
        index=bars.index,
    )

    # Optionally merge selected canonical algosoa.features families (strictly causal)
    if use_core_factory:
        core_frame, _ = build_features(
            bars[["Open", "High", "Low", "Close", "Volume"]],
            families=("returns", "trend", "quality", "location", "candle"),
            windows=(8, 20),
        )
        core_cols = [
            col for col in core_frame.columns
            if col not in ("timestamp", "feature_time") and not col.startswith("feature_time__")
        ]
        # Prefix with core__ so names never collide and align to bars.index
        core_sub = core_frame[core_cols].copy()
        core_sub.index = bars.index
        core_sub = core_sub.add_prefix("core__").fillna(0.0)
        feat_df = pd.concat([feat_df, core_sub], axis=1)

    # Exclude raw price levels from ML tabular feature list (use scale-invariant stationary columns)
    raw_price_cols = {"ATR_14", "ema8", "ema20", "ema50", "vwap", "orb_hi", "orb_lo", "swing_hi", "swing_lo"}
    tabular_cols = [col for col in feat_df.columns if col not in raw_price_cols]
    feat_df[tabular_cols] = feat_df[tabular_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    seq_matrix = feat_df[list(SEQ_CHANNEL_NAMES)].to_numpy(dtype=np.float32)
    return ComputedFeatureBundle(
        symbol=asset.symbol,
        bars_15m=bars,
        feat_df=feat_df,
        tabular_cols=tabular_cols,
        seq_matrix=seq_matrix,
    )


@njit(cache=True)
def _rasterize_candlestick_windows(
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    ema20: np.ndarray,
    vwap: np.ndarray,
    swing_hi: np.ndarray,
    swing_lo: np.ndarray,
    indices: np.ndarray,
    lookback: int,
    img_size: int,
) -> np.ndarray:
    """Strictly causal vectorized 4-channel (4, H, W) uint8 candlestick rasterizer.

    Channels:
      0: Bullish candle bodies (255) & wicks (140)
      1: Bearish candle bodies (255) & wicks (140)
      2: Causal overlays (EMA20=210, VWAP=145, active swing H/L levels=255)
      3: Normalized volume bars (0..180) + climax highlight (255 when > 2x local mean)
    """
    n_events = len(indices)
    out = np.zeros((n_events, 4, img_size, img_size), dtype=np.uint8)
    pad = 2
    draw_h = img_size - 2 * pad - 1
    vol_max_h = max(img_size // 4, 8)

    for k in range(n_events):
        end_idx = indices[k]
        start_idx = end_idx - lookback + 1
        if start_idx < 0:
            continue

        # Window-local min/max strictly from bars [start_idx .. end_idx] (100% causal!)
        p_min = low_p[start_idx]
        p_max = high_p[start_idx]
        v_max = 1.0
        v_sum = 0.0
        for j in range(start_idx, end_idx + 1):
            if low_p[j] < p_min:
                p_min = low_p[j]
            if high_p[j] > p_max:
                p_max = high_p[j]
            if volume[j] > v_max:
                v_max = volume[j]
            v_sum += volume[j]
        v_mean = max(v_sum / float(lookback), 1.0)
        p_span = max(p_max - p_min, 1e-8)

        # Anchor swing hi/lo at the decision bar end_idx (causal)
        sh = swing_hi[end_idx]
        sl = swing_lo[end_idx]

        for col in range(lookback):
            b = start_idx + col
            x = int((col * img_size) / lookback)
            if x >= img_size:
                x = img_size - 1

            # Map price -> row y (0=top=p_max, img_size-1=bottom=p_min)
            y_hi = pad + int(((p_max - high_p[b]) / p_span) * draw_h)
            y_lo = pad + int(((p_max - low_p[b]) / p_span) * draw_h)
            y_op = pad + int(((p_max - open_p[b]) / p_span) * draw_h)
            y_cl = pad + int(((p_max - close_p[b]) / p_span) * draw_h)

            if y_hi < 0:
                y_hi = 0
            if y_lo >= img_size:
                y_lo = img_size - 1
            y_btop = min(y_op, y_cl)
            y_bbot = max(y_op, y_cl)

            ch = 0 if close_p[b] >= open_p[b] else 1
            for yy in range(y_hi, y_lo + 1):
                if out[k, ch, yy, x] < 140:
                    out[k, ch, yy, x] = 140
            for yy in range(y_btop, y_bbot + 1):
                out[k, ch, yy, x] = 255

            # Overlays: EMA20 and VWAP
            y_ema = pad + int(((p_max - ema20[b]) / p_span) * draw_h)
            if 0 <= y_ema < img_size and out[k, 2, y_ema, x] < 210:
                out[k, 2, y_ema, x] = 210
            y_vwap = pad + int(((p_max - vwap[b]) / p_span) * draw_h)
            if 0 <= y_vwap < img_size and out[k, 2, y_vwap, x] < 145:
                out[k, 2, y_vwap, x] = 145

            # Draw causal swing high/low reference levels on the right half of the chart
            if col >= lookback // 2:
                if np.isfinite(sh):
                    y_sh = pad + int(((p_max - sh) / p_span) * draw_h)
                    if 0 <= y_sh < img_size:
                        out[k, 2, y_sh, x] = 255
                if np.isfinite(sl):
                    y_sl = pad + int(((p_max - sl) / p_span) * draw_h)
                    if 0 <= y_sl < img_size:
                        out[k, 2, y_sl, x] = 255

            # Channel 3: Volume histogram at bottom + climax flag
            vh = int((volume[b] / v_max) * vol_max_h)
            if vh < 1 and volume[b] > 0:
                vh = 1
            val_v = 255 if volume[b] > 2.0 * v_mean else 175
            for yy in range(img_size - vh, img_size):
                if 0 <= yy < img_size:
                    out[k, 3, yy, x] = val_v

    return out


def extract_multimodal_tensors(
    bundle: ComputedFeatureBundle,
    bar_indices: np.ndarray,
    *,
    lookback: int = 48,
    img_size: int = 48,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (X_tab, X_seq, X_img_uint8) strictly from data <= bar_indices."""
    idx_arr = np.asarray(bar_indices, dtype=np.int64)
    bars = bundle.bars_15m
    fdf = bundle.feat_df

    x_tab = fdf[bundle.tabular_cols].to_numpy(dtype=np.float32)[idx_arr]

    n_ev = len(idx_arr)
    c_seq = bundle.seq_matrix.shape[1]
    x_seq = np.zeros((n_ev, c_seq, lookback), dtype=np.float32)
    seq_mat = bundle.seq_matrix
    for k, end_i in enumerate(idx_arr):
        s_i = end_i - lookback + 1
        if s_i >= 0:
            x_seq[k] = seq_mat[s_i : end_i + 1].T

    x_img = _rasterize_candlestick_windows(
        bars["Open"].to_numpy(dtype=np.float64),
        bars["High"].to_numpy(dtype=np.float64),
        bars["Low"].to_numpy(dtype=np.float64),
        bars["Close"].to_numpy(dtype=np.float64),
        bars["Volume"].to_numpy(dtype=np.float64),
        fdf["ema20"].to_numpy(dtype=np.float64),
        fdf["vwap"].to_numpy(dtype=np.float64),
        fdf["swing_hi"].to_numpy(dtype=np.float64),
        fdf["swing_lo"].to_numpy(dtype=np.float64),
        idx_arr,
        lookback,
        img_size,
    )
    return x_tab, x_seq, x_img


def image_tensor_to_rgb(img_4ch: np.ndarray) -> np.ndarray:
    """Convert a (4, H, W) uint8 causal chart tensor into an RGB (H, W, 3) uint8 visualization."""
    c0, c1, c2, c3 = [img_4ch[i].astype(np.float32) / 255.0 for i in range(4)]
    # Dark slate canvas with green bull candles, vermilion bear candles, sky overlays, amber volume
    rgb = np.full((*c0.shape, 3), 0.08, dtype=np.float32)
    rgb[..., 0] = np.clip(0.08 + 0.90 * c1 + 0.35 * c2 + 0.45 * c3, 0.0, 1.0)
    rgb[..., 1] = np.clip(0.08 + 0.72 * c0 + 0.20 * c1 + 0.70 * c2 + 0.30 * c3, 0.0, 1.0)
    rgb[..., 2] = np.clip(0.11 + 0.48 * c0 + 0.95 * c2 + 0.12 * c3, 0.0, 1.0)
    return (rgb * 255.0).astype(np.uint8)


def cache_key_for_config(payload: dict[str, Any]) -> str:
    s = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def save_tensor_cache(name: str, arrays: dict[str, np.ndarray], cache_dir: Path = CACHE_DIR) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{name}.npz"
    np.savez(path, **arrays)
    return path


def run_future_mutation_audit(
    asset: AssetDataset,
    *,
    lookback: int = 48,
    img_size: int = 48,
) -> dict[str, Any]:
    """Verify zero lookahead across tabular, sequence, and 2D candlestick image tensors.

    Mutates all prices AND volumes strictly after ``t_cut``, recomputes features and
    tensors at probe indices ``<= t_cut``, and checks bit-exact invariance. Also checks
    that a deliberately leaky positive control (centered rolling mean / shift(-1)) IS caught.
    """
    n = len(asset.bars_15m)
    t_cut = min(max(lookback + 40, n // 2), n - 40)
    probe_idx = np.arange(lookback + 10, t_cut + 1, 7, dtype=np.int64)

    base_bundle = compute_feature_bundle(asset, vix_daily=None, use_core_factory=True)
    tab_a, seq_a, img_a = extract_multimodal_tensors(base_bundle, probe_idx, lookback=lookback, img_size=img_size)

    # Mutate strictly future bars (> t_cut)
    mut_bars_15m = asset.bars_15m.copy()
    fut_slice = mut_bars_15m.iloc[t_cut + 1 :]
    for col in ("Open", "High", "Low", "Close"):
        mut_bars_15m.loc[fut_slice.index, col] = mut_bars_15m.loc[fut_slice.index, col] * 1.85 + 25.0
    mut_bars_15m.loc[fut_slice.index, "Volume"] = mut_bars_15m.loc[fut_slice.index, "Volume"] * 7.5 + 1e5
    mut_bars_15m.loc[fut_slice.index, "UpVolume"] = mut_bars_15m.loc[fut_slice.index, "Volume"] * 0.9
    mut_bars_15m.loc[fut_slice.index, "DownVolume"] = mut_bars_15m.loc[fut_slice.index, "Volume"] * 0.1

    # Also mutate 60m & 1D bars whose available_at > cutoff timestamp
    cutoff_ts = mut_bars_15m["available_at"].iloc[t_cut]
    mut_60m = asset.bars_60m.copy()
    m60 = mut_60m["available_at"] > cutoff_ts
    for col in ("Open", "High", "Low", "Close"):
        mut_60m.loc[m60, col] = mut_60m.loc[m60, col] * 1.85 + 25.0
    mut_1d = asset.bars_1d.copy()
    m1d = mut_1d["available_at"] > cutoff_ts
    for col in ("Open", "High", "Low", "Close"):
        mut_1d.loc[m1d, col] = mut_1d.loc[m1d, col] * 1.85 + 25.0

    mut_asset = AssetDataset(
        symbol=asset.symbol,
        bars_15m=mut_bars_15m,
        bars_60m=mut_60m,
        bars_1d=mut_1d,
        exposure_status=asset.exposure_status,
        source_file=asset.source_file,
        source_sha256_prefix=asset.source_sha256_prefix,
        quality_ok=asset.quality_ok,
        n_raw_rows=asset.n_raw_rows,
        n_15m_rows=asset.n_15m_rows,
        cost_bps_per_side=asset.cost_bps_per_side,
        spread_bps=asset.spread_bps,
        slippage_bps=asset.slippage_bps,
    )

    mut_bundle = compute_feature_bundle(mut_asset, vix_daily=None, use_core_factory=True)
    tab_b, seq_b, img_b = extract_multimodal_tensors(mut_bundle, probe_idx, lookback=lookback, img_size=img_size)

    tab_diff = float(np.max(np.abs(tab_a - tab_b)))
    seq_diff = float(np.max(np.abs(seq_a - seq_b)))
    img_diff = int(np.max(np.abs(img_a.astype(np.int32) - img_b.astype(np.int32))))

    # Deliberately leaky positive control: centered window + negative shift
    leaky_a = asset.bars_15m["Close"].rolling(5, center=True).mean().shift(-1).iloc[: t_cut + 1].fillna(0.0).to_numpy()
    leaky_b = mut_bars_15m["Close"].rolling(5, center=True).mean().shift(-1).iloc[: t_cut + 1].fillna(0.0).to_numpy()
    leaky_diff = float(np.max(np.abs(leaky_a - leaky_b)))
    leaky_caught = bool(leaky_diff > 1e-3)

    # Verify CausalConv1d / TCN invariance when future sequence timesteps > t_seq_cut are mutated
    import torch
    from studies.portfolio_multimodal_setup.models import CausalConv1d

    t_seq_cut = lookback // 2
    conv_test = CausalConv1d(seq_a.shape[1], 16, kernel_size=3, dilation=4).eval()
    with torch.no_grad():
        x_s_a = torch.from_numpy(seq_a[:8]).float()
        x_s_b = x_s_a.clone()
        x_s_b[:, :, t_seq_cut + 1 :] += 17.5
        tcn_diff = float((conv_test(x_s_a)[:, :, : t_seq_cut + 1] - conv_test(x_s_b)[:, :, : t_seq_cut + 1]).abs().max())

    passed = (tab_diff < 1e-6) and (seq_diff < 1e-6) and (img_diff == 0) and (tcn_diff < 1e-6) and leaky_caught
    return {
        "passed": passed,
        "t_cut": int(t_cut),
        "n_probes": len(probe_idx),
        "tabular_max_abs_diff": tab_diff,
        "sequence_max_abs_diff": seq_diff,
        "image_max_abs_diff": img_diff,
        "causal_conv1d_max_abs_diff": tcn_diff,
        "leaky_control_diff": leaky_diff,
        "leaky_control_caught": leaky_caught,
    }

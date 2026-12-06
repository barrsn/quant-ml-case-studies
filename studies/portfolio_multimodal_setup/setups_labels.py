"""Causal setup detectors (7 families) and pathwise 2R/4R/5R outcome cube via algosoa.execution."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from studies.portfolio_multimodal_setup.config import StudyConfig
from studies.portfolio_multimodal_setup.data import AssetDataset
from studies.portfolio_multimodal_setup.features import ComputedFeatureBundle

from algosoa.contracts.specs import CostSpec
from algosoa.execution.costs import cost_components
from algosoa.execution.path import PathwiseBarrierSpec, label_pathwise

SETUP_FAMILIES: tuple[str, ...] = (
    "ORB",
    "PULLBACK",
    "TREND_CONT",
    "SPRING_UPTHRUST",
    "COMPRESSION_BO",
    "VWAP_EVENT",
    "VOLUME_CLIMAX",
)


@dataclass
class OutcomeCube:
    """Candidate events, causal setup metadata, and pathwise 2R/4R/5R outcomes."""

    symbol: str
    events_df: pd.DataFrame
    bar_indices: np.ndarray
    parity_ok: bool
    parity_checked: int
    parity_mismatches: int


def detect_causal_setups(
    bundle: ComputedFeatureBundle,
    *,
    lookback: int = 48,
    horizon_bars: int = 48,
    min_spacing: int = 2,
) -> pd.DataFrame:
    """Detect all 7 causal trade setup families strictly from data <= t."""
    fdf = bundle.feat_df
    n = len(fdf)
    max_bar = n - horizon_bars - 3
    if max_bar <= lookback + 10:
        return pd.DataFrame(columns=["bar_idx", "timestamp", "direction", "setup_family"])

    close = bundle.bars_15m["Close"].to_numpy(dtype=np.float64)
    orb_hi = fdf["orb_hi"].to_numpy(dtype=np.float64)
    orb_lo = fdf["orb_lo"].to_numpy(dtype=np.float64)
    orb_ready = fdf["orb_ready"].to_numpy(dtype=np.float64) > 0.5
    clv = fdf["clv"].to_numpy(dtype=np.float64)
    rel_vol = fdf["rel_vol"].to_numpy(dtype=np.float64)
    ema_sep = fdf["ema_trend_sep"].to_numpy(dtype=np.float64)
    ema20_d = fdf["ema20_dist_atr"].to_numpy(dtype=np.float64)
    lw_atr = fdf["lower_wick_atr"].to_numpy(dtype=np.float64)
    uw_atr = fdf["upper_wick_atr"].to_numpy(dtype=np.float64)
    body_atr = fdf["body_atr"].to_numpy(dtype=np.float64)
    range_atr = fdf["range_atr"].to_numpy(dtype=np.float64)
    p20_hi_d = fdf["prior20_hi_dist_atr"].to_numpy(dtype=np.float64)
    p20_lo_d = fdf["prior20_lo_dist_atr"].to_numpy(dtype=np.float64)
    htf60_t = fdf["htf60_trend_z"].to_numpy(dtype=np.float64)
    spring_bull = fdf["spring_probe_bull"].to_numpy(dtype=np.float64) > 0.5
    upthrust_bear = fdf["upthrust_probe_bear"].to_numpy(dtype=np.float64) > 0.5
    sqz = fdf["squeeze_ratio"].to_numpy(dtype=np.float64)
    atr_comp = fdf["atr_comp"].to_numpy(dtype=np.float64)
    vwap_d = fdf["vwap_dist_atr"].to_numpy(dtype=np.float64)
    climax_z = fdf["climax_vol_z"].to_numpy(dtype=np.float64)
    swing_lo_d = fdf["swing_lo_dist_atr"].to_numpy(dtype=np.float64)
    swing_hi_d = fdf["swing_hi_dist_atr"].to_numpy(dtype=np.float64)

    prev_close = np.roll(close, 1)
    prev_orb_hi = np.roll(orb_hi, 1)
    prev_orb_lo = np.roll(orb_lo, 1)
    prev_sqz = np.roll(sqz, 1)
    prev_comp = np.roll(atr_comp, 1)
    prev_vwap_d = np.roll(vwap_d, 1)
    prev_p20_hi_d = np.roll(p20_hi_d, 1)
    prev_p20_lo_d = np.roll(p20_lo_d, 1)

    valid = np.zeros(n, dtype=bool)
    valid[max(lookback, 25) : max_bar] = True

    # Setup 1: ORB
    orb_long = valid & orb_ready & (close > orb_hi) & (prev_close <= prev_orb_hi) & (clv > 0.55) & (rel_vol > 1.05)
    orb_short = valid & orb_ready & (close < orb_lo) & (prev_close >= prev_orb_lo) & (clv < 0.45) & (rel_vol > 1.05)

    # Setup 2: PULLBACK
    pb_long = valid & (ema_sep > 0.25) & (ema20_d >= -1.0) & (ema20_d <= 0.85) & (lw_atr > 0.28) & (clv > 0.58)
    pb_short = valid & (ema_sep < -0.25) & (ema20_d <= 1.0) & (ema20_d >= -0.85) & (uw_atr > 0.28) & (clv < 0.42)

    # Setup 3: TREND_CONT (breakout aligned with HTF)
    tc_long = valid & (p20_hi_d > 0.0) & (prev_p20_hi_d <= 0.0) & (htf60_t > 0.15) & (body_atr > 0.30)
    tc_short = valid & (p20_lo_d < 0.0) & (prev_p20_lo_d >= 0.0) & (htf60_t < -0.15) & (body_atr < -0.30)

    # Setup 4: SPRING_UPTHRUST (Wyckoff sweep + reclaim)
    sp_long = valid & (spring_bull | ((swing_lo_d < 0.35) & (lw_atr > 0.45) & (clv > 0.62)))
    sp_short = valid & (upthrust_bear | ((swing_hi_d > -0.35) & (uw_atr > 0.45) & (clv < 0.38)))

    # Setup 5: COMPRESSION_BO
    comp_prior = (prev_sqz < 1.08) | (prev_comp < 0.88)
    cb_long = valid & comp_prior & (range_atr > 1.10) & (body_atr > 0.40) & (rel_vol > 1.10)
    cb_short = valid & comp_prior & (range_atr > 1.10) & (body_atr < -0.40) & (rel_vol > 1.10)

    # Setup 6: VWAP_EVENT
    vw_long = valid & (prev_vwap_d <= 0.05) & (vwap_d > 0.15) & (clv > 0.56) & (rel_vol > 0.95)
    vw_short = valid & (prev_vwap_d >= -0.05) & (vwap_d < -0.15) & (clv < 0.44) & (rel_vol > 0.95)

    # Setup 7: VOLUME_CLIMAX
    vc_long = valid & (climax_z > 1.65) & (rel_vol > 1.75) & (clv > 0.68)
    vc_short = valid & (climax_z > 1.65) & (rel_vol > 1.75) & (clv < 0.32)

    # Priority order ensures balanced representation & at most 1 clean event per bar
    masks: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("SPRING_UPTHRUST", sp_long, sp_short),
        ("COMPRESSION_BO", cb_long, cb_short),
        ("ORB", orb_long, orb_short),
        ("VWAP_EVENT", vw_long, vw_short),
        ("VOLUME_CLIMAX", vc_long, vc_short),
        ("PULLBACK", pb_long, pb_short),
        ("TREND_CONT", tc_long, tc_short),
    ]

    chosen_family: list[str] = []
    chosen_dir: list[int] = []
    chosen_idx: list[int] = []
    last_bar = -999
    ts_index = bundle.bars_15m.index

    # Vectorized per-bar priority resolution
    assigned_fam = np.full(n, "", dtype=object)
    assigned_dir = np.zeros(n, dtype=np.int64)
    for fam, m_l, m_s in masks:
        free = assigned_dir == 0
        take_l = free & m_l & ~m_s
        take_s = free & m_s & ~m_l
        assigned_fam[take_l] = fam
        assigned_dir[take_l] = 1
        assigned_fam[take_s] = fam
        assigned_dir[take_s] = -1

    active_bars = np.flatnonzero(assigned_dir != 0)
    for b in active_bars:
        if b - last_bar < min_spacing:
            continue
        chosen_idx.append(int(b))
        chosen_dir.append(int(assigned_dir[b]))
        chosen_family.append(str(assigned_fam[b]))
        last_bar = int(b)

    return pd.DataFrame(
        {
            "bar_idx": np.array(chosen_idx, dtype=np.int64),
            "timestamp": ts_index[chosen_idx],
            "direction": np.array(chosen_dir, dtype=np.int64),
            "setup_family": chosen_family,
        }
    )


def _independent_bar_walker_check(
    bars: pd.DataFrame,
    atr: np.ndarray,
    events_ts: pd.DatetimeIndex,
    sides: np.ndarray,
    outcomes_4r: pd.DataFrame,
    *,
    horizon_bars: int,
    tp_mult: float,
    sl_mult: float,
    n_check: int = 200,
    seed: int = 42,
) -> tuple[bool, int, int]:
    """Independently re-walk up to 200 random rows to verify parity with label_pathwise."""
    n = len(outcomes_4r)
    if n == 0:
        return True, 0, 0
    rng = np.random.default_rng(seed)
    k = min(n_check, n)
    sample = rng.choice(n, size=k, replace=False)

    op = bars["Open"].to_numpy(dtype=np.float64)
    hi = bars["High"].to_numpy(dtype=np.float64)
    lo = bars["Low"].to_numpy(dtype=np.float64)
    cl = bars["Close"].to_numpy(dtype=np.float64)
    sess = bars["session"].to_numpy()
    idx_map = {ts: i for i, ts in enumerate(bars.index)}

    mismatches = 0
    for row_i in sample:
        ev_ts = events_ts[row_i]
        b0 = idx_map[ev_ts]
        side = float(sides[row_i])
        entry_i = b0 + 1
        if entry_i >= len(op):
            reason = "censored"
            got_reason = str(outcomes_4r["exit_reason"].iloc[row_i])
            if got_reason != reason:
                mismatches += 1
            continue
        if sess[entry_i] != sess[b0]:
            reason = "rejected"
            got_reason = str(outcomes_4r["exit_reason"].iloc[row_i])
            if got_reason != reason:
                mismatches += 1
            continue

        entry_p = op[entry_i]
        sd = sl_mult * atr[b0]
        stop_p = entry_p - side * sd
        targ_p = entry_p + side * tp_mult * sd

        horizon_end = entry_i + horizon_bars
        end_i = min(len(op) - 1, horizon_end)
        reason = "censored" if horizon_end >= len(op) else "horizon"
        exit_p = cl[end_i]
        for j in range(entry_i, end_i + 1):
            # Gap open check only after entry bar (matches algosoa.execution.path)
            if j > entry_i:
                if (side > 0 and op[j] < stop_p) or (side < 0 and op[j] > stop_p):
                    reason = "sl"
                    exit_p = op[j]
                    break
                if (side > 0 and op[j] > targ_p) or (side < 0 and op[j] < targ_p):
                    reason = "tp"
                    exit_p = op[j]
                    break
            hit_sl = (lo[j] <= stop_p) if side > 0 else (hi[j] >= stop_p)
            hit_tp = (hi[j] >= targ_p) if side > 0 else (lo[j] <= targ_p)
            if hit_sl:
                # Same-bar SL-first rule
                reason = "sl"
                exit_p = stop_p
                break
            if hit_tp:
                reason = "tp"
                exit_p = targ_p
                break
        r_ref = side * (exit_p - entry_p) / sd
        got_reason = str(outcomes_4r["exit_reason"].iloc[row_i])
        got_r = float(outcomes_4r["r_realized"].iloc[row_i])
        if got_reason != reason or (reason not in ("censored", "rejected") and abs(got_r - r_ref) > 1e-6):
            mismatches += 1

    return mismatches == 0, k, mismatches


def build_outcome_cube(
    asset: AssetDataset,
    bundle: ComputedFeatureBundle,
    cfg: StudyConfig,
    *,
    run_parity_check: bool = True,
) -> OutcomeCube:
    """Detect setups and compute pathwise 2R/4R/5R outcomes, MFE/MAE, costs, and Long/Short/Reject labels."""
    cand = detect_causal_setups(
        bundle,
        lookback=cfg.lookback_bars,
        horizon_bars=cfg.horizon_bars,
        min_spacing=2,
    )
    if cand.empty:
        return OutcomeCube(asset.symbol, cand, np.array([], dtype=np.int64), True, 0, 0)

    bars_in = bundle.bars_15m[["Open", "High", "Low", "Close", "Volume", "session"]].copy()
    bars_in["ATR_14"] = bundle.feat_df["ATR_14"].to_numpy(dtype=np.float64)
    ev_ts = pd.DatetimeIndex(cand["timestamp"])
    nat_sides = cand["direction"].to_numpy(dtype=np.float64)

    cost_spec = CostSpec(
        fee_bps_per_side=asset.cost_bps_per_side,
        spread_bps=asset.spread_bps,
        slippage_bps_per_market_fill=asset.slippage_bps,
        source=f"declared_{asset.symbol}",
    )

    def _run_target(tp_mult: float, sides: np.ndarray, ambig: str = "sl_first") -> pd.DataFrame:
        spec = PathwiseBarrierSpec(
            horizon_bars=cfg.horizon_bars,
            tp_mult=tp_mult,
            sl_mult=cfg.stop_atr_mult,
            entry_timing="next_open",
            gap_policy="fill_at_open",
            session_policy="carry",
            ambiguous_policy=ambig,  # type: ignore[arg-type]
            censor_policy="flag",
            costs_r=0.0,
            session_col="session",
        )
        return label_pathwise(bars_in, events=ev_ts, spec=spec, sides=sides)

    # Natural setup direction at 2R, 4R, 5R (SL-first primary) + TP-first sensitivity at 4R
    out_2r = _run_target(2.0, nat_sides, "sl_first")
    out_4r = _run_target(4.0, nat_sides, "sl_first")
    out_5r = _run_target(5.0, nat_sides, "sl_first")
    out_4r_tpfirst = _run_target(4.0, nat_sides, "tp_first")

    # Bidirectional check at 4R (also evaluate long=+1 and short=-1 for Long/Short/Reject decision ground truth)
    long_sides = np.ones_like(nat_sides)
    short_sides = -np.ones_like(nat_sides)
    out_long_4r = _run_target(4.0, long_sides, "sl_first")
    out_short_4r = _run_target(4.0, short_sides, "sl_first")

    def _compute_cost_r(out_df: pd.DataFrame, scale: float = 1.0) -> np.ndarray:
        cs = cost_spec if scale == 1.0 else cost_spec.scaled(scale)
        fees, fills = cost_components(
            out_df["entry_price"].to_numpy(dtype=np.float64),
            out_df["exit_price"].to_numpy(dtype=np.float64),
            out_df["exit_reason"].to_numpy(dtype=object),
            cs,
            quantity=1.0,
            multiplier=1.0,
        )
        sd = out_df["stop_distance"].to_numpy(dtype=np.float64)
        return (fees + fills) / np.maximum(sd, 1e-8)

    cost_4r_1x = _compute_cost_r(out_4r, 1.0)
    cost_4r_2x = _compute_cost_r(out_4r, 2.0)
    cost_4r_3x = _compute_cost_r(out_4r, 3.0)
    cost_5r_1x = _compute_cost_r(out_5r, 1.0)
    cost_2r_1x = _compute_cost_r(out_2r, 1.0)

    r_gross_4r = out_4r["r_realized"].to_numpy(dtype=np.float64)
    r_net_4r_1x = r_gross_4r - cost_4r_1x
    r_net_4r_2x = r_gross_4r - cost_4r_2x
    r_net_4r_3x = r_gross_4r - cost_4r_3x
    r_net_4r_tpfirst = out_4r_tpfirst["r_realized"].to_numpy(dtype=np.float64) - _compute_cost_r(out_4r_tpfirst, 1.0)

    r_gross_5r = out_5r["r_realized"].to_numpy(dtype=np.float64)
    r_net_5r_1x = r_gross_5r - cost_5r_1x
    r_net_2r_1x = out_2r["r_realized"].to_numpy(dtype=np.float64) - cost_2r_1x

    r_long_net = out_long_4r["r_realized"].to_numpy(dtype=np.float64) - _compute_cost_r(out_long_4r, 1.0)
    r_short_net = out_short_4r["r_realized"].to_numpy(dtype=np.float64) - _compute_cost_r(out_short_4r, 1.0)

    # 3-class action target: 0=REJECT, 1=LONG, 2=SHORT (require positive net R > 0.25R so noisy flat exits are REJECT)
    action_label = np.zeros(len(cand), dtype=np.int64)
    long_wins = (r_long_net > 0.25) & (r_long_net >= r_short_net)
    short_wins = (r_short_net > 0.25) & (r_short_net > r_long_net)
    action_label[long_wins] = 1
    action_label[short_wins] = 2

    parity_ok, parity_n, parity_mis = (
        _independent_bar_walker_check(
            bars_in,
            bars_in["ATR_14"].to_numpy(dtype=np.float64),
            ev_ts,
            nat_sides,
            out_4r,
            horizon_bars=cfg.horizon_bars,
            tp_mult=4.0,
            sl_mult=cfg.stop_atr_mult,
            seed=cfg.seed,
        )
        if run_parity_check
        else (True, 0, 0)
    )

    events = pd.DataFrame(
        {
            "symbol": asset.symbol,
            "bar_idx": cand["bar_idx"].to_numpy(dtype=np.int64),
            "timestamp": ev_ts,
            "entry_ts": pd.to_datetime(out_4r["entry_ts"], utc=True),
            "exit_ts_4r": pd.to_datetime(out_4r["exit_ts"], utc=True),
            "exit_ts_5r": pd.to_datetime(out_5r["exit_ts"], utc=True),
            "session": bundle.bars_15m["session"].iloc[cand["bar_idx"].to_numpy()].to_numpy(),
            "direction": nat_sides.astype(np.int64),
            "setup_family": cand["setup_family"].to_numpy(),
            "entry_price": out_4r["entry_price"].to_numpy(dtype=np.float64),
            "stop_price": out_4r["stop_price"].to_numpy(dtype=np.float64),
            "target_price_4r": out_4r["target_price"].to_numpy(dtype=np.float64),
            "target_price_5r": out_5r["target_price"].to_numpy(dtype=np.float64),
            "stop_distance": out_4r["stop_distance"].to_numpy(dtype=np.float64),
            "exit_price_4r": out_4r["exit_price"].to_numpy(dtype=np.float64),
            "exit_reason_2r": out_2r["exit_reason"].to_numpy(),
            "exit_reason_4r": out_4r["exit_reason"].to_numpy(),
            "exit_reason_5r": out_5r["exit_reason"].to_numpy(),
            "hit_2r": (out_2r["exit_reason"].to_numpy() == "tp").astype(np.int64),
            "hit_4r": (out_4r["exit_reason"].to_numpy() == "tp").astype(np.int64),
            "hit_5r": (out_5r["exit_reason"].to_numpy() == "tp").astype(np.int64),
            "r_gross_4r": r_gross_4r,
            "r_net_2r_1x": r_net_2r_1x,
            "r_net_4r_1x": r_net_4r_1x,
            "r_net_4r_2x": r_net_4r_2x,
            "r_net_4r_3x": r_net_4r_3x,
            "r_net_4r_tpfirst": r_net_4r_tpfirst,
            "r_net_5r_1x": r_net_5r_1x,
            "cost_r_4r_1x": cost_4r_1x,
            "mfe_r": out_4r["mfe_to_horizon"].to_numpy(dtype=np.float64),
            "mae_r": out_4r["mae_to_horizon"].to_numpy(dtype=np.float64),
            "bars_held_4r": out_4r["bars_held"].fillna(-1).to_numpy(dtype=np.int64),
            "gap_fill_4r": out_4r["gap_fill"].to_numpy(dtype=bool),
            "censored_4r": out_4r["censored"].to_numpy(dtype=bool),
            "drop_from_training": (
                out_4r["drop_from_training"].to_numpy(dtype=bool)
                | out_5r["drop_from_training"].to_numpy(dtype=bool)
                | np.isnan(r_net_4r_1x)
                | np.isnan(r_net_5r_1x)
            ),
            "action_label": action_label,
            "r_long_4r_1x": r_long_net,
            "r_short_4r_1x": r_short_net,
        }
    )

    # Filter out unresolved / censored rows for clean indexing, while recording counts in attributes
    n_total = len(events)
    events = events.loc[~events["drop_from_training"]].reset_index(drop=True)
    events.attrs["n_raw_candidates"] = n_total
    events.attrs["n_dropped_censored_or_ambig"] = n_total - len(events)

    return OutcomeCube(
        symbol=asset.symbol,
        events_df=events,
        bar_indices=events["bar_idx"].to_numpy(dtype=np.int64),
        parity_ok=parity_ok,
        parity_checked=parity_n,
        parity_mismatches=parity_mis,
    )

"""Purged walk-forward splits, metrics, calibration ECE, portfolio backtest, nulls, Holm, DSR/PBO, and generalization tables."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

from algosoa.contracts.specs import MetricSpec
from algosoa.validation.deflated import deflated_sharpe
from algosoa.validation.metrics import max_drawdown, sharpe, trade_stats
from algosoa.validation.multiplicity import holm_adjust
from algosoa.validation.nulls import MatchedTimingNullSpec, matched_timing_null
from algosoa.validation.splits import ChronologicalPurgedCV


@dataclass
class SplitBundle:
    """Purged chronological splits separating Dev (WF folds) from untouched Frozen OOS."""

    dev_indices: np.ndarray
    oos_indices: np.ndarray
    wf_folds: list[tuple[np.ndarray, np.ndarray]]
    integrity_report: dict[str, Any]


def build_purged_splits(
    events_df: pd.DataFrame,
    *,
    oos_start_ts: pd.Timestamp | None,
    oos_fraction_fallback: float = 0.30,
    n_wf_folds: int = 4,
    embargo_bars: int = 48,
    min_train_events: int = 120,
) -> SplitBundle:
    """Construct chronological Dev WF folds and strictly purged Frozen OOS block."""
    df = events_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    ts = pd.to_datetime(df["timestamp"], utc=True)
    exit_ts = pd.to_datetime(df["exit_ts_4r"], utc=True)
    embargo_td = pd.Timedelta(minutes=15 * embargo_bars)

    if oos_start_ts is not None:
        oos_mask = ts >= oos_start_ts
    else:
        cut_pos = int(len(df) * (1.0 - oos_fraction_fallback))
        oos_start_ts = ts.iloc[cut_pos]
        oos_mask = ts >= oos_start_ts

    oos_indices = np.flatnonzero(oos_mask.to_numpy())
    if len(oos_indices) == 0:
        raise ValueError("OOS split is empty; adjust oos_start_ts")

    oos_open = ts.iloc[oos_indices[0]]
    cutoff = oos_open - embargo_td
    # Full label-interval purge between Dev and Frozen OOS
    dev_mask = (~oos_mask) & (exit_ts < cutoff) & (ts < oos_open)
    dev_indices = np.flatnonzero(dev_mask.to_numpy())

    # Purged walk-forward CV strictly inside Dev
    cv = ChronologicalPurgedCV(
        n_splits=n_wf_folds,
        embargo=embargo_td,
        min_train_events=min(min_train_events, max(30, len(dev_indices) // 6)),
    )
    wf_folds: list[tuple[np.ndarray, np.ndarray]] = []
    dev_starts = ts.iloc[dev_indices].to_numpy()
    dev_ends = exit_ts.iloc[dev_indices].to_numpy()
    for tr_rel, va_rel in cv.split(dev_indices, event_starts=dev_starts, event_ends=dev_ends):
        wf_folds.append((dev_indices[tr_rel], dev_indices[va_rel]))

    # Assert zero overlap and strict chronological ordering
    assert len(np.intersect1d(dev_indices, oos_indices)) == 0, "Dev/OOS index overlap!"
    max_dev_exit = exit_ts.iloc[dev_indices].max()
    assert max_dev_exit < oos_open, f"Dev label interval leaks into OOS: {max_dev_exit} >= {oos_open}"

    fold_checks = []
    for f_i, (tr_idx, va_idx) in enumerate(wf_folds):
        assert len(np.intersect1d(tr_idx, va_idx)) == 0
        tr_max_exit = exit_ts.iloc[tr_idx].max()
        va_min_ts = ts.iloc[va_idx].min()
        assert tr_max_exit < va_min_ts, f"Fold {f_i} purge violation: {tr_max_exit} >= {va_min_ts}"
        fold_checks.append({"fold": f_i, "n_train": len(tr_idx), "n_val": len(va_idx)})

    integrity = {
        "n_total": len(df),
        "n_dev": len(dev_indices),
        "n_oos": len(oos_indices),
        "n_purged_between_dev_oos": int(len(df) - len(dev_indices) - len(oos_indices)),
        "dev_max_exit_ts": str(max_dev_exit),
        "oos_min_ts": str(oos_open),
        "oos_max_ts": str(ts.iloc[oos_indices].max()),
        "n_wf_folds": len(wf_folds),
        "fold_checks": fold_checks,
        "zero_overlap_verified": True,
    }
    return SplitBundle(dev_indices=dev_indices, oos_indices=oos_indices, wf_folds=wf_folds, integrity_report=integrity)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for binomial precision/hit rate."""
    if n <= 0:
        return 0.0, 0.0
    p = k / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> tuple[float, pd.DataFrame]:
    """Expected Calibration Error (10 equal-width bins) + reliability table."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    yb = np.asarray(y, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    n = max(len(p), 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            rows.append({"bin_mid": 0.5 * (lo + hi), "pred_mean": np.nan, "obs_rate": np.nan, "count": 0})
        else:
            pm = float(p[mask].mean())
            om = float(yb[mask].mean())
            ece += (cnt / n) * abs(pm - om)
            rows.append({"bin_mid": 0.5 * (lo + hi), "pred_mean": pm, "obs_rate": om, "count": cnt})
    return float(ece), pd.DataFrame(rows)


def precision_coverage_table(
    scores: np.ndarray,
    hit_4r: np.ndarray,
    hit_5r: np.ndarray,
    r_net_4r: np.ndarray,
    r_net_5r: np.ndarray,
    *,
    coverages: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.50, 1.0),
) -> pd.DataFrame:
    """Compute precision, Wilson 95% CIs, and expectancy across coverage tiers."""
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    order = np.argsort(-s)
    rows = []
    for cov in coverages:
        k_n = max(1, round(cov * n))
        sel = order[:k_n]
        k4 = int(hit_4r[sel].sum())
        k5 = int(hit_5r[sel].sum())
        lo4, hi4 = wilson_ci(k4, k_n)
        lo5, hi5 = wilson_ci(k5, k_n)
        rows.append(
            {
                "coverage": cov,
                "n_trades": k_n,
                "prec_4r": k4 / k_n,
                "prec_4r_lo": lo4,
                "prec_4r_hi": hi4,
                "prec_5r": k5 / k_n,
                "prec_5r_lo": lo5,
                "prec_5r_hi": hi5,
                "mean_net_r_4r": float(r_net_4r[sel].mean()),
                "mean_net_r_5r": float(r_net_5r[sel].mean()),
            }
        )
    return pd.DataFrame(rows)


def simulate_portfolio_backtest(
    events_df: pd.DataFrame,
    selected_mask: np.ndarray,
    *,
    r_col: str = "r_net_4r_1x",
    risk_per_trade: float = 0.01,
    max_concurrent: int = 5,
) -> dict[str, Any]:
    """Chronological realistic portfolio backtest: <=1 open position per symbol, capped concurrent slots."""
    sub = events_df.loc[selected_mask].sort_values("entry_ts").copy()
    if sub.empty:
        return {
            "n_trades": 0,
            "cum_r": 0.0,
            "mean_net_r": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_trade": 0.0,
            "equity_df": pd.DataFrame(columns=["timestamp", "equity", "cum_r", "drawdown"]),
        }

    open_until_by_sym: dict[str, pd.Timestamp] = {}
    active_exits: list[pd.Timestamp] = []
    accepted_rows = []
    for _idx, row in sub.iterrows():
        sym = str(row["symbol"])
        e_ts = pd.Timestamp(row["entry_ts"])
        x_ts = pd.Timestamp(row["exit_ts_4r"])
        # Prune closed global positions
        active_exits = [t for t in active_exits if t > e_ts]
        sym_busy = open_until_by_sym.get(sym)
        if sym_busy is not None and e_ts <= sym_busy:
            continue
        if len(active_exits) >= max_concurrent:
            continue
        open_until_by_sym[sym] = x_ts
        active_exits.append(x_ts)
        accepted_rows.append(row)

    if not accepted_rows:
        return {
            "n_trades": 0,
            "cum_r": 0.0,
            "mean_net_r": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_trade": 0.0,
            "equity_df": pd.DataFrame(columns=["timestamp", "equity", "cum_r", "drawdown"]),
        }

    tr_df = pd.DataFrame(accepted_rows).sort_values("exit_ts_4r").reset_index(drop=True)
    r_vals = tr_df[r_col].to_numpy(dtype=np.float64)
    cum_r = np.cumsum(r_vals)
    # Compounded equity with 1% risk per R unit (capped to avoid negative equity)
    eq = np.ones(len(r_vals) + 1, dtype=np.float64)
    for i, rv in enumerate(r_vals):
        eq[i + 1] = max(0.05, eq[i] * (1.0 + risk_per_trade * rv))
    eq_series = pd.Series(eq, name="equity")
    peak = eq_series.cummax()
    dd = eq_series / peak - 1.0

    ts_marks = pd.DatetimeIndex([pd.Timestamp(tr_df["entry_ts"].iloc[0]), *pd.to_datetime(tr_df["exit_ts_4r"], utc=True)])
    equity_df = pd.DataFrame({"timestamp": ts_marks, "equity": eq, "cum_r": np.concatenate([[0.0], cum_r]), "drawdown": dd.to_numpy()})

    # Core MetricSpec statistics
    m_spec = MetricSpec(return_basis="TRADE_R", annualization="NONE", min_observations=10)
    t_stats = trade_stats(pd.Series(r_vals), m_spec)
    sh_res = sharpe(pd.Series(r_vals), m_spec, periods=None)
    mdd_res = max_drawdown(eq_series, m_spec)

    pos_sum = float(r_vals[r_vals > 0].sum())
    neg_sum = float(-r_vals[r_vals < 0].sum())
    pf = pos_sum / neg_sum if neg_sum > 1e-9 else (10.0 if pos_sum > 0 else 0.0)

    return {
        "n_trades": len(r_vals),
        "cum_r": float(cum_r[-1]),
        "mean_net_r": float(t_stats["mean_net_r"].value) if t_stats["mean_net_r"].status == "COMPUTED" else 0.0,
        "win_rate": float(t_stats["hit_rate"].value) if t_stats["hit_rate"].status == "COMPUTED" else 0.0,
        "profit_factor": float(pf),
        "max_drawdown_pct": float(mdd_res.value * 100.0) if mdd_res.status == "COMPUTED" else 0.0,
        "sharpe_trade": float(sh_res["sharpe_per_obs"].value) if sh_res["sharpe_per_obs"].status == "COMPUTED" else 0.0,
        "metric_id_sharpe": sh_res["sharpe_per_obs"].inputs.get("metric_id", ""),
        "metric_spec_hash": sh_res["sharpe_per_obs"].inputs.get("metric_spec", ""),
        "final_equity": float(eq[-1]),
        "trade_r_series": r_vals,
        "equity_df": equity_df,
    }


def evaluate_model_predictions(
    model_name: str,
    preds: dict[str, np.ndarray],
    events_df: pd.DataFrame,
    *,
    top_frac: float = 0.20,
    frozen_score_threshold: float | None = None,
    calibrator_4r: Any = None,
    calibrator_5r: Any = None,
    action_multipliers: np.ndarray | None = None,
    score_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute complete classification, ranking, calibration, quantile, and portfolio metrics."""
    y4 = events_df["hit_4r"].to_numpy(dtype=np.int64)
    y5 = events_df["hit_5r"].to_numpy(dtype=np.int64)
    r4 = events_df["r_net_4r_1x"].to_numpy(dtype=np.float64)
    r4_2x = events_df["r_net_4r_2x"].to_numpy(dtype=np.float64)
    r4_3x = events_df["r_net_4r_3x"].to_numpy(dtype=np.float64)
    r4_tp = events_df["r_net_4r_tpfirst"].to_numpy(dtype=np.float64)
    r5 = events_df["r_net_5r_1x"].to_numpy(dtype=np.float64)
    mfe = events_df["mfe_r"].to_numpy(dtype=np.float64)
    mae = events_df["mae_r"].to_numpy(dtype=np.float64)
    y_act = events_df["action_label"].to_numpy(dtype=np.int64)

    p4_raw = np.clip(preds["p_4r"], 1e-5, 1.0 - 1e-5)
    p5_raw = np.clip(preds["p_5r"], 1e-5, 1.0 - 1e-5)
    p4_cal = calibrator_4r.transform(p4_raw) if calibrator_4r is not None else p4_raw
    p5_cal = calibrator_5r.transform(p5_raw) if calibrator_5r is not None else p5_raw
    score = np.asarray(score_override if score_override is not None else preds["quality_score"], dtype=np.float64)

    auc4 = float(roc_auc_score(y4, p4_raw)) if len(np.unique(y4)) > 1 else 0.5
    auc5 = float(roc_auc_score(y5, p5_raw)) if len(np.unique(y5)) > 1 else 0.5
    pr4 = float(average_precision_score(y4, p4_raw)) if len(np.unique(y4)) > 1 else float(y4.mean())
    brier4_raw = float(brier_score_loss(y4, p4_raw))
    brier4_cal = float(brier_score_loss(y4, p4_cal))
    ece4_raw, rel_raw = compute_ece(p4_raw, y4, n_bins=10)
    ece4_cal, rel_cal = compute_ece(p4_cal, y4, n_bins=10)

    rank_ic = float(pd.Series(score).corr(pd.Series(r4), method="spearman"))
    if np.isnan(rank_ic):
        rank_ic = 0.0

    # Quantile empirical coverage checks
    mfe_cov25 = float((mfe <= preds["mfe_q25"]).mean())
    mfe_cov50 = float((mfe <= preds["mfe_q50"]).mean())
    mfe_cov75 = float((mfe <= preds["mfe_q75"]).mean())
    mae_cov50 = float((mae <= preds["mae_q50"]).mean())

    # Action Long/Short/Reject metrics
    act_probs = np.asarray(preds["action_probs"], dtype=np.float64)
    if action_multipliers is not None:
        act_probs = act_probs * np.asarray(action_multipliers, dtype=np.float64).reshape(1, -1)
    act_pred = np.argmax(act_probs, axis=1)
    act_f1 = float(f1_score(y_act, act_pred, average="macro", zero_division=0))

    # Precision-coverage table & portfolio simulation (use frozen val threshold when supplied!)
    pc_df = precision_coverage_table(score, y4, y5, r4, r5)
    if frozen_score_threshold is not None and int((score >= frozen_score_threshold).sum()) >= 5:
        thresh = float(frozen_score_threshold)
        top_mask = score >= thresh
    else:
        k_top = max(1, round(top_frac * len(score)))
        thresh = float(np.partition(score, -k_top)[-k_top])
        top_mask = score >= thresh

    bt_1x = simulate_portfolio_backtest(events_df, top_mask, r_col="r_net_4r_1x")
    bt_2x = simulate_portfolio_backtest(events_df, top_mask, r_col="r_net_4r_2x")
    bt_3x = simulate_portfolio_backtest(events_df, top_mask, r_col="r_net_4r_3x")
    bt_tp = simulate_portfolio_backtest(events_df, top_mask, r_col="r_net_4r_tpfirst")

    top_row = pc_df.loc[np.isclose(pc_df["coverage"], top_frac)].iloc[0]
    return {
        "model": model_name,
        "n_events": len(events_df),
        "base_rate_4r": float(y4.mean()),
        "base_rate_5r": float(y5.mean()),
        "base_mean_net_r_4r": float(r4.mean()),
        "auc_4r": auc4,
        "auc_5r": auc5,
        "pr_auc_4r": pr4,
        "rank_ic_4r": rank_ic,
        "brier_4r_raw": brier4_raw,
        "brier_4r_cal": brier4_cal,
        "ece_4r_raw": ece4_raw,
        "ece_4r_cal": ece4_cal,
        "top20_prec_4r": float(top_row["prec_4r"]),
        "top20_prec_4r_ci": (float(top_row["prec_4r_lo"]), float(top_row["prec_4r_hi"])),
        "top20_prec_5r": float(top_row["prec_5r"]),
        "top20_mean_net_r_4r": float(r4[top_mask].mean()),
        "top20_mean_net_r_4r_2x": float(r4_2x[top_mask].mean()),
        "top20_mean_net_r_4r_3x": float(r4_3x[top_mask].mean()),
        "top20_mean_net_r_4r_tpfirst": float(r4_tp[top_mask].mean()),
        "top20_mean_net_r_5r": float(r5[top_mask].mean()),
        "mfe_cov_25_50_75": (mfe_cov25, mfe_cov50, mfe_cov75),
        "mae_cov_50": mae_cov50,
        "action_macro_f1": act_f1,
        "portfolio_1x": bt_1x,
        "portfolio_2x": bt_2x,
        "portfolio_3x": bt_3x,
        "portfolio_tpfirst": bt_tp,
        "precision_coverage_df": pc_df,
        "reliability_raw_df": rel_raw,
        "reliability_cal_df": rel_cal,
        "top_mask": top_mask,
        "p4_cal": p4_cal,
        "p5_cal": p5_cal,
        "score_used": score,
        "act_pred": act_pred,
    }


def run_null_and_multiplicity_checks(
    events_df: pd.DataFrame,
    evals_by_model: dict[str, dict[str, Any]],
    *,
    n_null_samples: int = 400,
    seed: int = 42,
    total_trials_ledger: int | None = None,
) -> dict[str, Any]:
    """Run matched-timing stratum nulls (via algosoa.validation.nulls) + Holm + DSR across models."""
    pool_df = events_df.copy()
    pool_df["event_pos"] = np.arange(len(pool_df), dtype=np.int64)
    r_pool = pool_df["r_net_4r_1x"].to_numpy(dtype=np.float64)

    spec = MatchedTimingNullSpec(
        match_year=True,
        match_direction=True,
        match_time_of_day=False,
        n_samples=max(100, n_null_samples),
        seed=seed,
        min_pool_per_stratum=3,
    )

    p_vals: dict[str, float] = {}
    null_details: dict[str, Any] = {}
    trial_sharpes: list[float] = []

    for m_name, ev in evals_by_model.items():
        mask = ev["top_mask"]
        sel_df = pool_df.loc[mask].copy()
        nres = matched_timing_null(
            sel_df,
            pool_df,
            statistic=lambda arr: float(np.mean(arr)) if len(arr) else 0.0,
            outcome_lookup=lambda idxs: r_pool[idxs],
            spec=spec,
            timestamp_col="timestamp",
            entry_idx_col="event_pos",
        )
        p_vals[m_name] = float(nres.p_value)
        null_details[m_name] = {
            "observed_net_r": float(nres.observed),
            "null_mean_net_r": float(nres.null_mean),
            "null_std": float(nres.null_std),
            "p_value": float(nres.p_value),
            "strata_used": int(nres.strata_used),
        }
        trial_sharpes.append(float(ev["portfolio_1x"]["sharpe_trade"]))

    names = list(p_vals.keys())
    adj = holm_adjust([p_vals[k] for k in names], alpha=0.05)
    for k, ap in zip(names, adj):
        null_details[k]["holm_p"] = float(ap)
        null_details[k]["survives_holm_05"] = bool(ap <= 0.05 and null_details[k]["observed_net_r"] > 0)

    # DSR across the 5 evaluated OOS model families AND cumulative ledger trials (v1 + HPO)
    best_name = max(names, key=lambda k: evals_by_model[k]["portfolio_1x"]["sharpe_trade"])
    best_returns = evals_by_model[best_name]["portfolio_1x"].get("trade_r_series", np.array([]))
    dsr_res = deflated_sharpe(best_returns, trial_sharpes, trial_count=len(trial_sharpes), benchmark_centre="zero")
    cum_trials = max(int(total_trials_ledger or len(trial_sharpes)), len(trial_sharpes))
    dsr_cum = deflated_sharpe(best_returns, trial_sharpes, trial_count=cum_trials, benchmark_centre="zero")

    return {
        "best_model_by_sharpe": best_name,
        "null_by_model": null_details,
        "dsr": {
            "status": dsr_res.status,
            "value": None if dsr_res.value is None else float(dsr_res.value),
            "reason": dsr_res.reason,
            "n_oos_models_deflated": len(trial_sharpes),
        },
        "dsr_cumulative": {
            "status": dsr_cum.status,
            "value": None if dsr_cum.value is None else float(dsr_cum.value),
            "reason": dsr_cum.reason,
            "n_trials_deflated": cum_trials,
        },
    }


def compute_generalization_tables(
    events_df: pd.DataFrame,
    scores: np.ndarray,
    p4_cal: np.ndarray,
    *,
    top_frac: float = 0.20,
) -> dict[str, pd.DataFrame]:
    """Break down model AUC, top-20% precision@4R, and net R by asset, setup family, year, and regime."""
    df = events_df.copy()
    df["score"] = scores
    df["p4_cal"] = p4_cal
    df["year"] = pd.to_datetime(df["timestamp"], utc=True).dt.year.astype(str)
    if "regime_vol" not in df.columns:
        df["regime_vol"] = "MID_VOL"
    if "regime_trend" not in df.columns:
        df["regime_trend"] = "CHOP"

    k_top = max(1, round(top_frac * len(df)))
    thresh = np.partition(scores, -k_top)[-k_top]
    df["selected"] = scores >= thresh

    def _agg_by(col: str) -> pd.DataFrame:
        rows = []
        for grp_val, g in df.groupby(col, sort=True):
            y4 = g["hit_4r"].to_numpy()
            auc = float(roc_auc_score(y4, g["p4_cal"])) if len(np.unique(y4)) > 1 and len(g) >= 10 else np.nan
            sel = g.loc[g["selected"]]
            rows.append(
                {
                    col: grp_val,
                    "n_events": len(g),
                    "base_4r": float(y4.mean()),
                    "base_net_r": float(g["r_net_4r_1x"].mean()),
                    "auc_4r": auc,
                    "n_selected": len(sel),
                    "sel_prec_4r": float(sel["hit_4r"].mean()) if len(sel) > 0 else np.nan,
                    "sel_net_r": float(sel["r_net_4r_1x"].mean()) if len(sel) > 0 else np.nan,
                }
            )
        return pd.DataFrame(rows)

    return {
        "by_asset": _agg_by("symbol"),
        "by_setup": _agg_by("setup_family"),
        "by_year": _agg_by("year"),
        "by_vol_regime": _agg_by("regime_vol"),
        "by_trend_regime": _agg_by("regime_trend"),
    }

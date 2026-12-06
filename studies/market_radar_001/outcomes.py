"""Track B for market_radar_001: exposure audit, detector event study and the weekly sector-rotation baselines.

Composes core pieces: ``ContaminationRegistry`` (exposure), ``TrialLedger`` (trial accounting), the core block bootstraps in
``label_factory.gate_e`` (p-values), ``holm_adjust`` (multiplicity), ``sharpe`` / ``max_drawdown`` / ``deflated_sharpe`` /
``probability_of_backtest_overfitting`` (metrics). It adds no cost model, null generator or CV: event outcomes are plain
next-open to next-open returns minus the declared per-side costs, and the rotation client is an EXPLORATORY panel client in
the sense of ``integrations/panels.py`` - it does not reproduce the core one-position account, so nothing here can be
promoted; a confirmatory test needs a reviewed core multi-asset account.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from radar import edges

from algosoa.contracts.specs import MetricSpec
from algosoa.evidence.exposure import ContaminationRegistry, ExposureStatus
from algosoa.label_factory.gate_e import session_block_bootstrap_p
from algosoa.validation.deflated import deflated_sharpe, probability_of_backtest_overfitting
from algosoa.validation.metrics import max_drawdown, sharpe
from algosoa.validation.multiplicity import holm_adjust


# --------------------------------------------------------------------------------------------- exposure
def exposure_audit(registry_path: str, symbols: list[str], start: str, end: str) -> pd.DataFrame:
    """Every recorded exposure that overlaps [start, end] per symbol; UNSEEN where there is none."""
    reg = ContaminationRegistry(registry_path)
    rows = []
    for s in symbols:
        hits = reg.overlapping(s, start, end)
        if not hits:
            rows.append({"symbol": s, "status": ExposureStatus.UNSEEN.value, "records": 0, "experiments": ""})
            continue
        worst = max(hits, key=lambda r: r.severity)
        rows.append({"symbol": s, "status": worst.status.value, "records": len(hits),
                     "experiments": "; ".join(sorted({r.experiment.split(" | ")[0][:40] for r in hits}))})
    return pd.DataFrame(rows)


def record_reads(registry_path: str, design, symbols: list[str], last_bar: pd.Timestamp, *, agent: str) -> list[dict]:
    """Append what this study actually read: DEVELOPMENT up to DEV_END, EXPOSED after it (idempotent on replay)."""
    reg = ContaminationRegistry(registry_path)
    done = []
    post_start = (pd.Timestamp(design.DEV_END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    from algosoa.evidence.exposure import CONTAMINATION_ORDER

    def once(sym, start, end, status, reason):
        if CONTAMINATION_ORDER[reg.status_for(sym, start, end)] >= CONTAMINATION_ORDER[status]:
            done.append({"asset": sym, "start": start, "end": end, "status": reg.status_for(sym, start, end).value,
                         "already_recorded": True})        # already at or above this status (e.g. CONSUMED_OOS): never downgraded
            return
        for old in reg.records(asset=sym):
            if (old.status is status and old.experiment.startswith(design.STUDY_ID)
                    and old.start == pd.Timestamp(start, tz="UTC") and old.end == pd.Timestamp(end, tz="UTC")):
                done.append({"asset": sym, "start": start, "end": end, "status": status.value, "already_recorded": True})
                return
        reg.record(asset=sym, start=start, end=end, status=status, exposure_reason=reason, agent=agent,
                   experiment=f"{design.STUDY_ID} | {design.POST_DEV_NOTE if status is ExposureStatus.EXPOSED else 'development read'}")
        done.append({"asset": sym, "start": start, "end": end, "status": status.value, "already_recorded": False})

    for s in symbols:
        once(s, design.START, design.DEV_END, ExposureStatus.DEVELOPMENT, "market radar development read")
        once(s, post_start, last_bar.strftime("%Y-%m-%d"), ExposureStatus.EXPOSED,
             "market radar descriptive read (Track A) and frozen-definition report")
    return done


# --------------------------------------------------------------------------------------------- forward outcomes
def side_cost(costs: dict) -> float:
    """Per-side cost as a fraction: fee + half the quoted spread + slippage (spread is the FULL quoted spread)."""
    return (costs["fee"] + costs["spread"] / 2.0 + costs["slippage"]) / 1e4


def forward_excess(open_: pd.DataFrame, bench_open: pd.Series, horizons) -> dict[int, pd.DataFrame]:
    """Gross excess return of entering at the NEXT open after a decision row and exiting ``h`` sessions later (open to open)."""
    out = {}
    for h in horizons:
        asset = open_.shift(-(1 + h)) / open_.shift(-1) - 1.0
        bench = bench_open.shift(-(1 + h)) / bench_open.shift(-1) - 1.0
        out[h] = asset.sub(bench, axis=0)
    return out


def admit(event_flag: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Non-overlapping events: a state entry per asset, admitted only after the previous admitted trade's window elapsed."""
    e = edges(event_flag).to_numpy()
    keep = np.zeros_like(e, dtype=bool)
    for j in range(e.shape[1]):
        last = -10 ** 9
        for i in np.flatnonzero(e[:, j]):
            if i >= last + 1 + horizon:
                keep[i, j] = True
                last = i
    return pd.DataFrame(keep, index=event_flag.index, columns=event_flag.columns)


def cluster_mean(r: np.ndarray, dates: np.ndarray, block: int) -> dict:
    """Mean and cluster-robust CI with clusters = blocks of ``block`` consecutive distinct event dates."""
    r = np.asarray(r, float)
    uniq = np.unique(dates)
    cid = np.searchsorted(uniq, dates) // block
    m = r.mean()
    sums = np.bincount(cid, weights=r - m)
    se = np.sqrt((sums ** 2).sum()) / len(r)
    return {"mean": float(m), "se": float(se), "ci_low": float(m - 1.96 * se), "ci_high": float(m + 1.96 * se),
            "clusters": len(np.unique(cid))}


def event_table(events: pd.DataFrame, fwd: pd.DataFrame, baseline: pd.Series) -> pd.DataFrame:
    """One row per admitted event: gross excess return and the same-date cross-sectional baseline (finite values only)."""
    rows, cols = np.nonzero(events.to_numpy() & np.isfinite(fwd.to_numpy()))
    t = pd.DataFrame({"date": events.index[rows], "symbol": events.columns[cols], "gross": fwd.to_numpy()[rows, cols]})
    t["baseline"] = t["date"].map(baseline).to_numpy()
    return t.dropna(subset=["baseline"]).reset_index(drop=True)


def evaluate(events_t: pd.DataFrame, side: float, design, *, seg: str, rng: np.random.Generator,
             stress: float = 1.0, p_value: bool = False) -> dict:
    """Statistics of one hypothesis on one segment (net = gross - 2 x per-side cost x stress, excess over same-date baseline)."""
    if seg == "discovery":
        t = events_t[events_t["date"] <= pd.Timestamp(design.DISCOVERY_END)]
    elif seg == "validation":
        t = events_t[(events_t["date"] > pd.Timestamp(design.DISCOVERY_END)) & (events_t["date"] <= pd.Timestamp(design.DEV_END))]
    else:                                                   # post-development, EXPOSED_DESCRIPTIVE
        t = events_t[events_t["date"] > pd.Timestamp(design.DEV_END)]
    n, nd = len(t), t["date"].nunique()
    base = {"segment": seg, "events": n, "dates": nd}
    if n < 2:
        return {**base, "status": "NOT_COMPUTABLE", "reason": "fewer than 2 events"}
    cost = 2.0 * side * stress
    net = (t["gross"] - t["baseline"]).to_numpy() - cost            # event excess over the same-date unconditional mean, net
    net_abs = t["gross"].to_numpy() - cost                          # net excess vs the market (no baseline subtraction)
    dates = t["date"].to_numpy()
    c = cluster_mean(net, dates, design.BOOT_BLOCK)
    status = "COMPUTED" if n >= design.MIN_EVENTS and nd >= design.MIN_EVENT_DATES else "SAMPLE_TOO_SMALL"
    # The core bootstrap is a Python loop: p is computed only where it can matter (validation segment, cluster z > 1.64).
    # Otherwise it is recorded as 1.0 with p_computed False; a larger p never changes which smaller p Holm rejects.
    z = c["mean"] / c["se"] if c["se"] > 0 else 0.0
    do_p = p_value and status == "COMPUTED" and z > 1.64
    p = session_block_bootstrap_p(net, dates, block_sessions=design.BOOT_BLOCK, B=design.BOOT_B, rng=rng) if do_p else 1.0
    return {**base, "status": status, "mean_excess_vs_baseline": c["mean"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
            "cluster_z": z, "p_computed": bool(do_p), "p_one_sided": p, "mean_net_excess_vs_market": float(net_abs.mean()), "median_net_excess": float(np.median(net_abs)),
            "gross_excess": float(t["gross"].mean()), "hit_rate": float((net_abs > design.HURDLE).mean()),
            "baseline_excess": float(t["baseline"].mean()), "clusters": c["clusters"],
            "top_symbol_share": float(t["symbol"].value_counts(normalize=True).iloc[0]),
            "top5_event_share": float(np.sort(np.abs(net_abs))[-5:].sum() / max(np.abs(net_abs).sum(), 1e-12))}


# --------------------------------------------------------------------------------------------- weekly rotation (exploratory panel client)
def week_ends(index: pd.DatetimeIndex, every: int = 1) -> pd.DatetimeIndex:
    """Last session of each ISO week (the Friday close, or the last open session before a holiday); every n-th week."""
    iso = index.isocalendar()
    key = iso["year"].astype(int) * 100 + iso["week"].astype(int)
    last = pd.Series(index, index=index).groupby(key.to_numpy()).last()
    return pd.DatetimeIndex(last.to_numpy()[::every])


def run_weights(weights_by_decision: pd.DataFrame, open_: pd.DataFrame, side_cost_frac: float,
                *, cash_return: float = 0.0) -> tuple[pd.Series, pd.DataFrame]:
    """Daily net returns of target weights set at decision closes and filled at the NEXT session open.

    Returns (daily_return indexed by the day whose open-to-next-open return is earned, turnover per rebalance).
    Weights drift with prices between rebalances; idle weight earns ``cash_return``. Costs are charged on the
    rebalance day at ``side_cost_frac`` per unit of one-way turnover.
    """
    idx = open_.index
    ro = (open_.shift(-1) / open_ - 1.0)                           # open d -> open d+1, earned on day d
    pos = idx.get_indexer(weights_by_decision.index)
    ret = pd.Series(0.0, index=idx)
    turns = []
    cur = pd.Series(0.0, index=open_.columns)                     # drifted weights going into the rebalance
    exec_pos = pos + 1
    for k, (i, d) in enumerate(zip(exec_pos, weights_by_decision.index)):
        if i >= len(idx) - 1:
            break
        end = exec_pos[k + 1] if k + 1 < len(exec_pos) else len(idx) - 1
        end = min(end, len(idx) - 1)
        w_new = weights_by_decision.loc[d].reindex(open_.columns).fillna(0.0)
        turnover = float((w_new - cur).abs().sum())
        r = ro.iloc[i:end].fillna(0.0)
        growth = (1.0 + r).cumprod()
        held = growth.mul(w_new, axis=1)                          # value of each sleeve
        cash = (1.0 - w_new.sum()) * (1.0 + cash_return) ** np.arange(1, len(r) + 1)
        value = held.sum(axis=1) + cash
        prev = value.shift(1).fillna(1.0)
        daily = value / prev - 1.0
        daily.iloc[0] -= turnover * side_cost_frac / 1.0
        ret.iloc[i:end] = daily.to_numpy()
        cur = held.iloc[-1] / value.iloc[-1]
        turns.append({"decision": d, "exec": idx[i], "turnover": turnover})
    return ret, pd.DataFrame(turns).set_index("decision")


def top_k_weights(score: pd.DataFrame, eligible: pd.DataFrame, k: int, decisions, *, inv_vol: pd.DataFrame | None) -> pd.DataFrame:
    """Top-k by score among eligible columns at each decision date; equal or inverse-volatility weights; rest is cash."""
    rows = {}
    for d in decisions:
        s = score.loc[d].where(eligible.loc[d].fillna(False)).dropna()
        pick = s.nlargest(k).index
        if len(pick) == 0:
            rows[d] = pd.Series(0.0, index=score.columns)
            continue
        if inv_vol is None:
            wts = pd.Series(1.0 / k, index=pick)                 # fixed 1/k sleeves; absent picks stay in cash
        else:
            iv = inv_vol.loc[d, pick]
            wts = iv / iv.sum() * (len(pick) / k)
        rows[d] = wts.reindex(score.columns).fillna(0.0)
    return pd.DataFrame(rows).T


def rotation_signals(close: pd.DataFrame, design, *, vol_window: int | None = None) -> dict[str, pd.DataFrame]:
    """Signals for the sector set at every session (decision uses data <= that session's close)."""
    R = design.ROTATION
    vw = vol_window or R["vol_window"]
    ret1 = close.pct_change(fill_method=None)
    sd = ret1.rolling(vw, min_periods=vw).std()
    sig = {"vol": sd, "inv_vol": 1.0 / sd}
    for h in (21, 63, 126):
        sig[f"ret{h}"] = close / close.shift(h) - 1.0
        sig[f"vn{h}"] = sig[f"ret{h}"] / (sd * np.sqrt(h))
    sig["b0"] = sig["ret126"]
    sig["b1"] = (sig["vn21"] + sig["vn63"] + sig["vn126"]) / 3.0
    sig["raw_multi"] = (sig["ret21"] + sig["ret63"] + sig["ret126"]) / 3.0
    sig["sma200"] = close.rolling(R["trend_window"], min_periods=R["trend_window"]).mean()
    rank = sig["b1"].rank(axis=1, ascending=False)
    chg = rank.shift(21) - rank                                    # positive = improved
    sig["rank_change_mix"] = (sig["b1"].rank(axis=1, pct=True) + chg.rank(axis=1, pct=True)) / 2.0
    return sig


def metrics_row(daily: pd.Series, turns: pd.DataFrame, seg: slice, name: str, periods: float = 252.0) -> dict:
    r = daily.loc[seg].dropna()
    r = r[r.index >= r.index[(r != 0).to_numpy().argmax()]] if (r != 0).any() else r
    eq = (1 + r).cumprod()
    spec = MetricSpec(return_basis="EQUITY_SESSION_SIMPLE", annualization="SESSIONS")
    sh = sharpe(r, spec, periods=periods)
    years = len(r) / periods
    t = turns.loc[(turns.index >= r.index[0]) & (turns.index <= r.index[-1])] if len(turns) and len(r) else turns
    return {"variant": name, "days": len(r), "cagr": float(eq.iloc[-1] ** (1 / years) - 1) if years > 0 and len(eq) else np.nan,
            "vol_ann": float(r.std(ddof=1) * np.sqrt(periods)) if len(r) > 2 else np.nan,
            "sharpe_ann": float(sh["sharpe_ann"].value) if sh["sharpe_ann"].status == "COMPUTED" else np.nan,
            "max_drawdown": float(max_drawdown(eq, spec).value) if len(eq) > 1 else np.nan,
            "turnover_per_year": float(t["turnover"].sum() / years) if years > 0 and len(t) else np.nan,
            "total_return": float(eq.iloc[-1] - 1) if len(eq) else np.nan}


def paired_p(a: pd.Series, b: pd.Series, seg: slice, design, rng) -> dict:
    """One-sided p that mean(a - b) <= 0 on a segment, 21-session block bootstrap (core)."""
    d = (a - b).loc[seg].dropna()
    d = d[d.index >= max(a.loc[seg].ne(0).idxmax(), b.loc[seg].ne(0).idxmax())] if a.loc[seg].ne(0).any() and b.loc[seg].ne(0).any() else d
    if len(d) < 60:
        return {"n_days": len(d), "mean_daily_diff": np.nan, "p": np.nan}
    p = session_block_bootstrap_p(d.to_numpy(), d.index.to_numpy(), block_sessions=21, B=design.BOOT_B, rng=rng)
    return {"n_days": len(d), "mean_daily_diff": float(d.mean()), "p": p}


def holm(p: list[float], alpha: float = 0.05) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = holm_adjust(p[ok], alpha=alpha)
    return out


def trial_overfit(matrix: pd.DataFrame) -> dict:
    """Probability of backtest overfitting over the registered rotation variants (CSCV, core)."""
    res = probability_of_backtest_overfitting(matrix.dropna(), n_splits=8)
    return {"status": res.status, "value": getattr(res, "value", None), "reason": getattr(res, "reason", None)}


def dsr(returns: pd.Series, trial_sharpes: np.ndarray) -> dict:
    res = deflated_sharpe(returns.dropna().to_numpy(), trial_sharpes, benchmark_centre="zero")
    return {"status": res.status, "value": getattr(res, "value", None), "reason": getattr(res, "reason", None)}


# --------------------------------------------------------------------------------------------- orchestration
def group_open_index(open_: pd.DataFrame, members: dict[str, list[str]], min_active: int) -> pd.DataFrame:
    """Equal-weight index of constituents' OPEN-to-open returns: level[d] is the value at open d (next-open executable proxy)."""
    from radar import group_index
    arrived = open_.pct_change(fill_method=None)                  # return that arrives at open d
    level, _, _ = group_index(arrived, members, min_active=min_active)
    return level


def run_event_study(world, design, ledger, rng) -> tuple[pd.DataFrame, dict]:
    """Every (level, detector, horizon) hypothesis on discovery / validation / post-development segments, all counted."""
    p = world.panel
    spy_open = p.open[design.MARKET]
    etfs = list(design.SECTOR_ETFS)
    levels = {
        "sector": (p.open[etfs], world.d_sec, "etf"),
        "industry": (group_open_index(p.open[world.stocks], world.members_i, world.min_active), world.d_ind, "stock"),
        "stock": (p.open[world.stocks], world.d_stk, "stock"),
    }
    rows, tables = [], {}
    for level, (open_, det, cost_key) in levels.items():
        side = side_cost(design.COSTS_BPS[cost_key])
        fwd = forward_excess(open_, spy_open, design.FORWARD)
        for h in design.FORWARD:
            baseline = fwd[h].mean(axis=1)                       # same-date cross-sectional unconditional mean excess
            for name in design.HYPOTHESIS_DETECTORS:
                flag = det[name].reindex(index=open_.index, columns=open_.columns).fillna(False)
                events = admit(flag, h)
                tbl = event_table(events, fwd[h], baseline)
                tables[(level, name, h)] = tbl
                hid = f"{level}|{name}|h{h}"
                for seg in ("discovery", "validation", "post_dev"):
                    r = evaluate(tbl, side, design, seg=seg, rng=rng, p_value=(seg == "validation"))
                    if seg == "validation":
                        for k in (2.0, 3.0):
                            rk = evaluate(tbl, side, design, seg=seg, rng=np.random.default_rng(0), stress=k) if r.get("events", 0) > 1 else {}
                            r[f"mean_net_excess_vs_market_cost{int(k)}x"] = rk.get("mean_net_excess_vs_market", np.nan)
                    rows.append({"hypothesis": hid, "level": level, "detector": name, "horizon": h, **r})
                ledger.record(trial_id=hid, stage="event_study", parameters={"level": level, "detector": name, "horizon": h,
                                                                             "cost_bps_per_side": side * 1e4})
    res = pd.DataFrame(rows)
    return res, tables


def survivors(res: pd.DataFrame, design) -> pd.DataFrame:
    """Frozen survival rule on the validation segment with Holm over every hypothesis that was computable."""
    val = res[res["segment"] == "validation"].copy()
    ok = val["status"].eq("COMPUTED")
    val["p_holm"] = np.nan
    val.loc[ok, "p_holm"] = holm(val.loc[ok, "p_one_sided"].to_numpy(), design.ALPHA)
    disc = res[res["segment"] == "discovery"].set_index("hypothesis")
    val["discovery_mean"] = val["hypothesis"].map(disc["mean_excess_vs_baseline"])
    val["discovery_events"] = val["hypothesis"].map(disc["events"])
    val["survivor"] = (ok & (val["p_holm"] < design.ALPHA) & (val["mean_net_excess_vs_market_cost2x"] > 0)
                       & (val["discovery_mean"] > 0) & (val["mean_excess_vs_baseline"] > 0))
    return val


def run_rotation(world, design, ledger, rng) -> dict:
    """B0 / B1 / ablations / stability on the nine registered sectors (+ B0/B1 on all eleven), costs, tests."""
    p, R = world.panel, design.ROTATION
    side = side_cost(design.COSTS_BPS["etf"])
    nine = list(design.NINE_SECTORS)

    def prep(cols):
        return p.close[cols], p.open[cols]

    def variant_specs(cols):
        close, open_ = prep(cols)
        sig = rotation_signals(close, design)
        sig126 = rotation_signals(close, design, vol_window=126)
        all_true = pd.DataFrame(True, index=close.index, columns=cols)
        brd = (world.part_sec.reindex(columns=cols) >= R["breadth_min"] * 100)
        ind_pos = (world.m_ind["excess63"] > 0)
        ind_ok = world.ind_ew.notna()
        conf = pd.DataFrame({c: (ind_pos & ind_ok).loc[:, [i for i in ind_pos.columns if world.industry_sector.get(i) == c]].sum(axis=1)
                             / ind_ok.loc[:, [i for i in ind_pos.columns if world.industry_sector.get(i) == c]].sum(axis=1).replace(0, np.nan)
                             for c in cols}) >= 0.5
        opp = (world.d_sec["A_emerging"] | world.d_sec["B_continuation"] | world.d_sec["C_pullback"]).reindex(columns=cols)
        trend = close > sig["sma200"]
        return close, open_, {
            "B0": {"score": sig["b0"], "elig": all_true, "k": 3, "inv": None, "every": 1},
            "B1": {"score": sig["b1"], "elig": all_true, "k": 3, "inv": sig["inv_vol"], "every": 1},
            "A1_single_horizon_B1": {"score": sig["vn126"], "elig": all_true, "k": 3, "inv": sig["inv_vol"], "every": 1},
            "A2_raw_multi_horizon": {"score": sig["raw_multi"], "elig": all_true, "k": 3, "inv": sig["inv_vol"], "every": 1},
            "A3_equal_weight_B1": {"score": sig["b1"], "elig": all_true, "k": 3, "inv": None, "every": 1},
            "A4_rank_change_B1": {"score": sig["rank_change_mix"], "elig": all_true, "k": 3, "inv": sig["inv_vol"], "every": 1},
            "A5_trend_filter_B1": {"score": sig["b1"], "elig": trend, "k": 3, "inv": sig["inv_vol"], "every": 1},
            "A6_breadth_confirmation_B1": {"score": sig["b1"], "elig": brd, "k": 3, "inv": sig["inv_vol"], "every": 1},
            "A7_industry_confirmation_B1": {"score": sig["b1"], "elig": conf, "k": 3, "inv": sig["inv_vol"], "every": 1},
            "A8_opportunity_state_B1": {"score": sig["b1"], "elig": opp, "k": 3, "inv": sig["inv_vol"], "every": 1},
            "S1_top2_B1": {"score": sig["b1"], "elig": all_true, "k": 2, "inv": sig["inv_vol"], "every": 1},
            "S2_top4_B1": {"score": sig["b1"], "elig": all_true, "k": 4, "inv": sig["inv_vol"], "every": 1},
            "S3_biweekly_B1": {"score": sig["b1"], "elig": all_true, "k": 3, "inv": sig["inv_vol"], "every": 2},
            "S4_vol126_B1": {"score": sig126["b1"], "elig": all_true, "k": 3, "inv": sig126["inv_vol"], "every": 1},
        }

    def run(cols, name, spec, close, open_, stress=1.0, start=None):
        dec = week_ends(close.index, spec["every"])
        valid = spec["score"].dropna(how="all").index
        first = max(valid[0], pd.Timestamp(start)) if start is not None else valid[0]
        dec = dec[(dec >= first)]
        w = top_k_weights(spec["score"], spec["elig"], spec["k"], dec, inv_vol=spec["inv"])
        return run_weights(w, open_, side * stress)

    out = {"daily": {}, "turns": {}}
    close, open_, specs = variant_specs(nine)
    common_start = max(pd.Timestamp(design.START) + pd.Timedelta(days=380), close.index[0])
    for name in R["variants"]:
        d, t = run(nine, name, specs[name], close, open_, start=common_start)
        out["daily"][name], out["turns"][name] = d, t
        ledger.record(trial_id=f"rot|{name}", stage="rotation_variant", parameters={"variant": name, "universe": "nine"})
    # benchmarks: SPY buy and hold, equal weight nine sectors rebalanced weekly
    dec = week_ends(close.index)
    dec = dec[dec >= common_start]
    spy_w = pd.DataFrame(0.0, index=dec[:1], columns=[design.MARKET])
    spy_w[design.MARKET] = 1.0
    out["daily"]["SPY"], out["turns"]["SPY"] = run_weights(spy_w, p.open[[design.MARKET]], side)
    ew_w = pd.DataFrame(1.0 / len(nine), index=dec, columns=nine)
    out["daily"]["EW9"], out["turns"]["EW9"] = run_weights(ew_w, open_, side)
    for stress in (2.0, 3.0):                                      # cost sensitivity of B0 / B1 (not new hypotheses)
        for name in ("B0", "B1"):
            d, t = run(nine, name, specs[name], close, open_, stress=stress, start=common_start)
            out["daily"][f"{name}@cost{int(stress)}x"], out["turns"][f"{name}@cost{int(stress)}x"] = d, t
    # all eleven sectors over their common valid history
    cols11 = list(design.SECTOR_ETFS)
    close11, open11, specs11 = variant_specs(cols11)
    start11 = close11[cols11].dropna().index[0] + pd.Timedelta(days=380)
    for name in R["eleven_sector_variants"]:
        d, t = run(cols11, name, specs11[name], close11, open11, start=start11)
        out["daily"][f"{name}_11"], out["turns"][f"{name}_11"] = d, t
        ledger.record(trial_id=f"rot|{name}_11", stage="rotation_variant", parameters={"variant": name, "universe": "eleven"})
    out["start"], out["start11"] = common_start, start11
    return out

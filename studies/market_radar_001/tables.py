"""market_radar_001 as-of tables (Track A). Pure data selection over a ``radar.World``; no plotting, no outcomes.

Every row is a function of data with index <= ``asof``. Rankings carry their as-of date. Scores are research
assumptions (design.COMPONENT_WEIGHTS) and component scores are always shown beside the composite.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import radar

SETUP_LABEL = {
    "A_emerging": "A Emerging", "B_continuation": "B Trend continuation", "C_pullback": "C Constructive pullback",
    "D_contraction": "D Volatility contraction", "E_breakout": "E Breakout", "E2_retest": "E2 Breakout retest",
    "F_rs_divergence": "F RS divergence", "G_rotation": "G Rotation candidate", "H_exhaustion": "H Exhaustion / avoid",
}


def _pct(x, digits=1):
    return "n/a" if pd.isna(x) else f"{x:+.{digits}%}"


def market_overview(w, asof) -> pd.DataFrame:
    r, b = w.regime.loc[asof], w.market_breadth.loc[asof]
    spy = w.panel.close[w.design.MARKET]
    rows = [
        ("As-of session", str(asof.date())),
        ("Regime (deterministic rule)", r["regime"]),
        ("Breadth direction (21d change of sample % > SMA50)", f"{r['breadth_state']} ({r['breadth_delta21']:+.1f} pts)"),
        ("SPY close / SMA50 / SMA200", f"{spy.loc[asof]:.2f} / {r['sma50']:.2f} / {r['sma200']:.2f}"),
        ("SPY 21d / 63d / 126d return", " / ".join(_pct(spy.pct_change(h).loc[asof]) for h in (21, 63, 126))),
        ("SPY drawdown from 252d high", _pct(r["drawdown_252"])),
        ("Realised vol 21d (ann.) and its 504d percentile", f"{r['realised_vol21']:.1%} / {r['vol_pctile']:.0%}"),
        ("Sample stocks % above SMA20 / 50 / 200", f"{b['pct_above_sma20']:.0f}% / {b['pct_above_sma50']:.0f}% / {b['pct_above_sma200']:.0f}%"),
        ("Sample new 52w highs vs lows (% of sample)", f"{b['new_high_252']:.1f}% vs {b['new_low_252']:.1f}%"),
        ("Advancers / decliners (sample, last session)", f"{int(b['advancers'])} / {int(b['decliners'])}"),
        ("Cross-sectional return dispersion (21d mean)", f"{b['dispersion21']:.2%}"),
        ("RSP/SPY 63d change (equal- vs cap-weight)", _pct(r.get("rsp_spy_63d_change"))),
    ]
    if "vix" in r and pd.notna(r["vix"]):
        rows.append(("^VIX index level (not a tradable series)", f"{r['vix']:.1f}"))
    return pd.DataFrame(rows, columns=["metric", "value"])


def sector_table(w, asof) -> pd.DataFrame:
    d = w.design
    names = {k: v[0] for k, v in d.SECTOR_ETFS.items()}
    m, f = w.m_sec, w.f_sec
    ratio, mom = w.rrg_sec
    t = pd.DataFrame({
        "sector": pd.Series(names), "etf": pd.Series({k: k for k in names}),
        "ret_21": m["ret21"].loc[asof], "ret_63": m["ret63"].loc[asof], "ret_126": m["ret126"].loc[asof],
        "ex_spy_21": m["excess21"].loc[asof], "ex_spy_63": m["excess63"].loc[asof], "ex_spy_126": m["excess126"].loc[asof],
        "ex_spy_252": m["excess252"].loc[asof],
        "ex_rsp_63": w.m_sec_rsp["excess63"].loc[asof] if w.m_sec_rsp else np.nan,
        "ex_qqq_63": w.m_sec_qqq["excess63"].loc[asof] if w.m_sec_qqq else np.nan,
        "ex_peers_63": w.m_sec_vs_ew["excess63"].loc[asof],
        "rs_rank_21": m["rank21"].loc[asof], "rank_chg_21": m["rank_chg21"].loc[asof],
        "rs_slope63": m["slope63"].loc[asof] * 252, "rs_accel": m["accel"].loc[asof] * 252,
        "volnorm_mom": m["volmom"].loc[asof], "dd_252": f["dd252"].loc[asof], "persist63": f["persist63"].loc[asof],
        "breadth_sma50": w.part_sec.loc[asof], "vol_expansion": m["dv_ratio"].loc[asof], "atr_pct": f["atr_pct"].loc[asof],
        "rrg_ratio": ratio.loc[asof], "rrg_mom": mom.loc[asof],
        "score": w.score_sec.loc[asof],
    })
    t["state"] = [radar.quadrant(a, b) for a, b in zip(t["rrg_ratio"], t["rrg_mom"])]
    for k, v in w.c_sec.items():
        t[f"c_{k}"] = v.loc[asof]
    active = pd.DataFrame({k: v.loc[asof] for k, v in w.d_sec.items()})
    t["setups_active"] = active.apply(lambda r: ", ".join(SETUP_LABEL[k].split(" ", 1)[0] for k in r.index[r]), axis=1)
    t["narrow_leadership"] = list(_narrow(w, asof).reindex(t.index))
    t["vs_market_regime"] = np.where(t["ex_spy_63"] > 0, "outperforming", "lagging") + " in " + str(w.regime.loc[asof, "regime"]).split(" | ")[0]
    return t.sort_values("score", ascending=False)


def _narrow(w, asof) -> pd.Series:
    """Sector strong while only a minority of its industries beat SPY: 'one industry carries the sector'."""
    ex = w.m_ind["excess63"].loc[asof]
    ok = w.ind_active.loc[asof] >= w.min_active
    out = {}
    for etf in w.design.SECTOR_ETFS:
        inds = [i for i in ex.index if w.industry_sector.get(i) == etf and ok.get(i, False)]
        if len(inds) < 2:
            out[etf] = "n/a (<2 eligible industries)"
            continue
        share = float((ex[inds] > 0).mean())
        top = ex[inds].idxmax()
        label = "narrow: " if share <= 1 / 3 and w.m_sec["excess63"].at[asof, etf] > 0 else ""
        out[etf] = f"{label}{share:.0%} of {len(inds)} industries beat SPY; best {w.industry_name.get(top, top)} {ex[top]:+.1%}"
    return pd.Series(out)


def industry_table(w, asof) -> pd.DataFrame:
    d = w.design
    eligible_cov = (w.ind_active.loc[asof] >= w.min_active)
    cov = w.ind_ew.loc[:asof].iloc[-126:].notna().mean()
    m, ms, _f = w.m_ind, w.m_ind_sec, w.f_ind
    ratio, mom = w.rrg_ind
    ind = w.ind_ew.columns
    stock_ret21 = w.m_stk["ret21"].loc[asof]
    recent_break = w.d_stk["E_breakout"].iloc[-10:].any()
    dvr = w.m_stk["dv_ratio"].loc[asof]
    comp = w.score_stk.loc[asof]
    rows = []
    for i in ind:
        mem = w.members_i[i]
        rows.append({
            "industryKey": i, "industry": w.industry_name.get(i, i), "sector": d.SECTOR_ETFS[w.industry_sector[i]][0],
            "sector_etf": w.industry_sector[i], "members": len(mem), "active_today": int(w.ind_active.at[asof, i]),
            "coverage_126d": float(cov.get(i, np.nan)),
            "eligible": bool(eligible_cov.get(i, False) and cov.get(i, 0) >= d.UNIVERSE["min_industry_coverage"]),
            "ex_spy_21": m["excess21"].at[asof, i], "ex_spy_63": m["excess63"].at[asof, i], "ex_spy_126": m["excess126"].at[asof, i],
            "ex_sector_63": ms["excess63"].at[asof, i], "ex_sector_126": ms["excess126"].at[asof, i],
            "rs_slope63": m["slope63"].at[asof, i] * 252, "rs_accel": m["accel"].at[asof, i] * 252,
            "volnorm_mom": m["volmom"].at[asof, i], "rank_chg_21": m["rank_chg21"].at[asof, i],
            "breadth_sma20": w.b_ind["above20"].at[asof, i], "breadth_sma50": w.b_ind["above50"].at[asof, i],
            "breadth_sma200": w.b_ind["above200"].at[asof, i], "new_high_share": w.b_ind["new_high"].at[asof, i],
            "volume_participation": float(dvr.reindex(mem).median()),
            "dispersion_21d": float(stock_ret21.reindex(mem).std()),
            "top_weight_dvw": float(w.ind_top_dvw.at[asof, i]) if pd.notna(w.ind_top_dvw.at[asof, i]) else np.nan,
            "dvw_minus_ew_63d": float(w.m_ind_dvw["ret63"].at[asof, i] - m["ret63"].at[asof, i]) if i in w.m_ind_dvw["ret63"].columns else np.nan,
            "breakout_participation_10d": 100.0 * float(recent_break.reindex(mem).mean()),
            "score": w.score_ind.at[asof, i], "rrg_ratio": ratio.at[asof, i], "rrg_mom": mom.at[asof, i],
            "setups_active": ", ".join(SETUP_LABEL[k].split(" ", 1)[0] for k, v in w.d_ind.items() if v.at[asof, i]),
            "supporting_stocks": ", ".join(comp.reindex(mem).dropna().nlargest(3).index),
        })
    t = pd.DataFrame(rows)
    t["state"] = [radar.quadrant(a, b) for a, b in zip(t["rrg_ratio"], t["rrg_mom"])]
    el = t["eligible"]
    t["rank_market"] = t["score"].where(el).rank(ascending=False, method="min")
    t["rank_in_sector"] = t.where(el).groupby("sector_etf")["score"].rank(ascending=False, method="min")
    t["concentration_flag"] = np.where(t["top_weight_dvw"] > 0.35, "top stock >35% of dollar-volume weight", "")
    return t.sort_values(["eligible", "score"], ascending=[False, False]).reset_index(drop=True)


def stock_leadership(w, asof) -> pd.DataFrame:
    d = w.design
    st = w.stocks
    sec_pct63 = w.m_sec["excess63"].loc[asof].rank(pct=True)
    ind_pct63 = w.m_ind["excess63"].loc[asof].rank(pct=True)
    m, ms, mi, f = w.m_stk, w.m_stk_sec, w.m_stk_ind, w.f_stk
    spy = w.panel.close[d.MARKET]
    mk10 = spy.pct_change(10).loc[asof]
    t = pd.DataFrame(index=pd.Index(st, name="symbol"))
    t["name"] = w.universe["short_name"]
    t["sector"] = w.sector_of.map({k: v[0] for k, v in d.SECTOR_ETFS.items()})
    t["industry"] = w.industry_of.map(w.industry_name)
    t["industryKey"] = w.industry_of
    for h in (21, 63, 126, 252):
        t[f"ret_{h}"] = m[f"ret{h}"].loc[asof]
    t["ex_spy_63"], t["ex_spy_126"] = m["excess63"].loc[asof], m["excess126"].loc[asof]
    t["ex_sector_63"], t["ex_sector_126"] = ms["excess63"].loc[asof], ms["excess126"].loc[asof]
    t["ex_industry_63"], t["ex_industry_126"] = mi["excess63"].loc[asof], mi["excess126"].loc[asof]
    t["pct_spy_63"] = m["pct63"].loc[asof]
    t["pct_in_industry_63"] = m["excess63"].loc[asof].groupby(w.industry_of).rank(pct=True)
    t["rs_slope63"], t["rs_accel"] = m["slope63"].loc[asof] * 252, m["accel"].loc[asof] * 252
    t["near_52w_high"] = f["dd252"].loc[asof]
    c, e50, s200 = f["close"].loc[asof], f["ema50"].loc[asof], f["sma200"].loc[asof]
    t["trend_aligned"] = (c > e50) & (e50 > s200)
    t["atr_pct"] = f["atr_pct"].loc[asof]
    t["vol_contraction_pctile"] = f["atr_pctile"].loc[asof]
    t["rel_volume"] = f["volx"].loc[asof]
    t["dollar_volume_20d"] = m["dv20"].loc[asof]
    t["dist_ema50_atr"] = (c - e50) / f["atr"].loc[asof]
    t["score"] = w.score_stk.loc[asof]
    for k, v in w.c_stk.items():
        t[f"c_{k}"] = v.loc[asof]
    sp = w.sector_of.map(sec_pct63)
    ip = w.industry_of.map(ind_pct63)
    ret10 = f["ret10"].loc[asof]
    t["combo"] = ""
    def tag(mask, text):
        t.loc[mask.fillna(False), "combo"] += np.where(t.loc[mask.fillna(False), "combo"].eq(""), "", "; ") + text
    tag((t["pct_spy_63"] >= 0.7) & (ip >= 0.7) & (sp >= 0.7), "strong stock / strong industry / strong sector")
    tag(w.d_stk["A_emerging"].loc[asof] & (w.m_ind["slope21"].loc[asof].reindex(w.industry_of).set_axis(st) > 0), "emerging leader in improving industry")
    tag((t["pct_spy_63"] >= 0.8) & (ip < 0.5), "early leader before industry confirmation")
    tag((mk10 <= -0.02) & (ret10 > 0), "strong during market pullback")
    tag((sp >= 0.7) & (t["pct_spy_63"] <= 0.3), "weak stock despite strong sector")
    t["eligible"] = ~t["ex_spy_63"].isna() & (w.panel.close[st].loc[:asof].notna().sum() >= d.UNIVERSE["min_history_sessions"])
    return t.sort_values("score", ascending=False)


def opportunity_table(w, asof, status: dict[tuple[str, str], str], *, recent: int = 5) -> pd.DataFrame:
    """One row per (instrument, active setup) at the as-of session, with evidence for and against, levels and risk."""
    d = w.design
    out = []
    levels = {"sector": (w.d_sec, w.f_sec, w.m_sec, w.c_sec, w.score_sec), "industry": (w.d_ind, w.f_ind, w.m_ind, w.c_ind, w.score_ind),
              "stock": (w.d_stk, w.f_stk, w.m_stk, w.c_stk, w.score_stk)}
    for level, (det, f, m, comp, score) in levels.items():
        for name, flag in det.items():
            now = flag.loc[asof]
            if not now.any():
                continue
            rl = radar.run_length(flag.loc[:asof].iloc[-260:]).loc[asof]
            for sym in now.index[now]:
                r = {"level": level, "symbol": sym, "setup": SETUP_LABEL[name], "setup_id": name, "asof": asof.date(),
                     "state_since": flag.loc[:asof].index[-int(rl[sym])].date(), "age_days": int(rl[sym]),
                     "stage": f"NEW (<={recent}d)" if rl[sym] <= recent else "ACTIVE"}
                if level == "stock":
                    r.update(name=w.universe.at[sym, "short_name"], sector=d.SECTOR_ETFS[w.sector_of[sym]][0],
                             industry=w.industry_name.get(w.industry_of[sym], w.industry_of[sym]))
                elif level == "industry":
                    r.update(name=w.industry_name.get(sym, sym), sector=d.SECTOR_ETFS[w.industry_sector[sym]][0], industry=w.industry_name.get(sym, sym))
                else:
                    r.update(name=d.SECTOR_ETFS[sym][0], sector=d.SECTOR_ETFS[sym][0], industry="")
                r["score"] = score.at[asof, sym]
                r["rank_score"] = int(score.loc[asof].rank(ascending=False, method="min").get(sym, np.nan)) if pd.notna(score.at[asof, sym]) else np.nan
                r["rank_chg_21"] = m["rank_chg21"].at[asof, sym]
                for k, v in comp.items():
                    r[f"c_{k}"] = v.at[asof, sym]
                r.update(radar.setup_levels(f, asof, sym, name, d))
                r["atr_pct"] = f["atr_pct"].at[asof, sym]
                r["positive_evidence"], r["contradictory_evidence"] = _evidence(w, level, f, m, asof, sym)
                hist = f["close"][sym].loc[:asof]
                r["data_quality"] = f"{hist.notna().sum()} sessions; missing last 252d {hist.iloc[-252:].isna().mean():.0%}"
                r["historical_validation"] = status.get((level, name), "NOT VERIFIED")
                out.append(r)
    t = pd.DataFrame(out)
    return t.sort_values(["level", "setup_id", "score"], ascending=[True, True, False]).reset_index(drop=True) if len(t) else t


def _evidence(w, level, f, m, asof, sym):
    good, bad = [], []
    c = f["close"].at[asof, sym]
    ex63, p63 = m["excess63"].at[asof, sym], m["pct63"].at[asof, sym]
    if ex63 > 0:
        good.append(f"63d excess vs SPY {ex63:+.1%} (pct {p63:.0%})")
    else:
        bad.append(f"63d excess vs SPY {ex63:+.1%}")
    if c > f["ema50"].at[asof, sym] > f["sma200"].at[asof, sym]:
        good.append("close > EMA50 > SMA200")
    elif c < f["sma200"].at[asof, sym]:
        bad.append("below SMA200")
    elif c < f["sma50"].at[asof, sym]:
        bad.append("below SMA50")
    if m["slope21"].at[asof, sym] > 0:
        good.append("RS slope(21) rising")
    else:
        bad.append("RS slope(21) falling")
    if m["rel"].at[asof, sym] >= m["rel_hi63"].at[asof, sym] - np.log(1.02):
        good.append("RS line near 63d high")
    ext = (c - f["ema20"].at[asof, sym]) / f["atr"].at[asof, sym]
    if ext > 2.5:
        bad.append(f"extended {ext:.1f} ATR above EMA20")
    if f["rsi"].at[asof, sym] > 75:
        bad.append(f"RSI {f['rsi'].at[asof, sym]:.0f}")
    if "volx" in f and pd.notna(f["volx"].at[asof, sym]):
        v = f["volx"].at[asof, sym]
        if v >= 1.3:
            good.append(f"volume {v:.1f}x 20d avg")
        elif v < 0.6:
            bad.append(f"volume dry-up {v:.1f}x 20d avg")
    if f["atr_pct"].at[asof, sym] > 0.04:
        bad.append(f"high ATR% {f['atr_pct'].at[asof, sym]:.1%}")
    if level == "stock":
        ind = w.industry_of[sym]
        b = w.b_ind["above50"].at[asof, ind] if ind in w.b_ind["above50"].columns else np.nan
        if pd.notna(b) and b >= 55:
            good.append(f"industry breadth {b:.0f}% > SMA50")
        elif pd.notna(b) and b < 40:
            bad.append(f"industry breadth {b:.0f}% > SMA50")
        ie = w.m_ind["excess63"].at[asof, ind] if ind in w.m_ind["excess63"].columns else np.nan
        if pd.notna(ie):
            (good if ie > 0 else bad).append(f"industry 63d excess {ie:+.1%}")
    return "; ".join(good), "; ".join(bad)


def transition_events(w, asof, level: str, setups=("A_emerging", "B_continuation", "C_pullback", "E_breakout", "H_exhaustion")) -> pd.DataFrame:
    """Chronological state entries (first session of each run), run length and the state's own history (no outcomes)."""
    det = {"sector": w.d_sec, "industry": w.d_ind}[level]
    rows = []
    for name in setups:
        flag = det[name].loc[:asof]
        arr, ev = flag.to_numpy(), radar.edges(flag).to_numpy()
        for j, col in enumerate(flag.columns):
            for i in np.flatnonzero(ev[:, j]):
                run = 1
                while i + run < len(arr) and arr[i + run, j]:
                    run += 1
                rows.append({"level": level, "symbol": col, "setup": SETUP_LABEL[name], "entered": flag.index[i], "run_days": run,
                             "ongoing": bool(i + run == len(arr))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- timing statistics (descriptive / evaluation only)
def persistence_stats(w, asof, setups=("A_emerging", "B_continuation", "C_pullback", "D_contraction", "E_breakout", "H_exhaustion")) -> pd.DataFrame:
    """How long each state lasted once entered (completed runs only), by level. Descriptive history, not a forecast."""
    rows = []
    for level, det in (("sector", w.d_sec), ("industry", w.d_ind), ("stock", w.d_stk)):
        for name in setups:
            flag = det[name].loc[:asof]
            a = flag.to_numpy()
            runs = []
            for j in range(a.shape[1]):
                col = np.concatenate([[0], a[:, j].astype(np.int8), [0]])
                d = np.diff(col)
                runs.extend((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).tolist())
            r = np.asarray([x for x in runs if x > 0])
            rows.append({"level": level, "setup": SETUP_LABEL[name], "runs": len(r), "median_days": float(np.median(r)) if len(r) else np.nan,
                         "p75_days": float(np.percentile(r, 75)) if len(r) else np.nan, "p90_days": float(np.percentile(r, 90)) if len(r) else np.nan,
                         "share_one_day": float((r == 1).mean()) if len(r) else np.nan})
    return pd.DataFrame(rows)


def leader_conversion(w, last_date, horizon=63, top=0.75) -> pd.DataFrame:
    """EVALUATION ONLY: how often a group that entered 'A Emerging' ranked in the top quartile of 126d excess within ``horizon``
    sessions, against the same event for every eligible group-day. Reads the future by design; never a signal input."""
    rows = []
    for level, det, m in (("sector", w.d_sec, w.m_sec), ("industry", w.d_ind, w.m_ind)):
        pct = m["pct126"]
        led = (pct >= top).astype(float).where(pct.notna())
        fwd_any = led[::-1].rolling(horizon, min_periods=horizon).max()[::-1].shift(-1)       # any top-quartile day in (t, t+horizon]
        ev = radar.edges(det["A_emerging"]).loc[:last_date]
        elig = pct.loc[:last_date].notna() & (pct.loc[:last_date].shift(21).notna())
        valid = fwd_any.loc[:last_date].notna() & elig
        hit = fwd_any.loc[:last_date].where(ev & valid).stack().dropna()
        base = fwd_any.loc[:last_date].where(valid & ~(pct.loc[:last_date] >= top)).stack().dropna()
        rows.append({"level": level, "entries": len(hit), "became_top_quartile_within_63d": float(hit.mean()) if len(hit) else np.nan,
                     "same_for_all_eligible_non_leader_days": float(base.mean()) if len(base) else np.nan})
    return pd.DataFrame(rows)


def lead_lag(w, last_date, window=63) -> pd.DataFrame:
    """Does industry improvement precede sector improvement? Offsets (industry entry - sector entry, sessions) around sector 'A' entries."""
    ev_i = radar.edges(w.d_ind["A_emerging"]).loc[:last_date]
    ev_s = radar.edges(w.d_sec["A_emerging"]).loc[:last_date]
    pos = {d: n for n, d in enumerate(ev_s.index)}
    rows, offsets = [], []
    for etf in ev_s.columns:
        inds = [i for i in ev_i.columns if w.industry_sector.get(i) == etf]
        if not inds:
            continue
        dates_i = np.array([pos[d] for i in inds for d in ev_i.index[ev_i[i]]])
        for d in ev_s.index[ev_s[etf]]:
            p0 = pos[d]
            near = dates_i[(dates_i >= p0 - window) & (dates_i <= p0 + window)] - p0
            rows.append({"sector": etf, "date": d, "industry_entries_within_window": len(near), "any_before": bool((near < 0).any())})
            offsets.extend(near.tolist())
    t = pd.DataFrame(rows)
    # baseline: the same measurement on every date (how often an industry of that sector entered within the prior window by chance)
    base = []
    for etf in ev_s.columns:
        inds = [i for i in ev_i.columns if w.industry_sector.get(i) == etf]
        if inds:
            e = ev_i[inds].any(axis=1).astype(float)
            prior = e.rolling(window, min_periods=window).max().shift(1)
            base.append(prior.dropna())
    base = pd.concat(base) if base else pd.Series(dtype=float)
    return pd.DataFrame([{"sector_entries": len(t), "share_with_industry_entry_before_within_63d": float(t["any_before"].mean()) if len(t) else np.nan,
                          "baseline_share_any_day": float(base.mean()) if len(base) else np.nan,
                          "median_offset_sessions": float(np.median(offsets)) if offsets else np.nan,
                          "note": "negative offset = industry improved first; baseline = share of all days with an industry entry in the prior 63 sessions"}])


def stock_leaders_vs_participation(w, last_date, horizon=21) -> pd.DataFrame:
    """Do clusters of stock breakouts precede wider industry participation? Mean change of % above SMA50 over the next ``horizon`` sessions."""
    br = w.d_stk["E_breakout"].loc[:last_date].astype(float)
    cnt = br.T.groupby(w.industry_of).sum().T.reindex(columns=w.b_ind["above50"].columns)
    b = w.b_ind["above50"].loc[:last_date]
    chg = b.shift(-horizon) - b
    ok = chg.notna() & (w.ind_active.loc[:last_date] >= w.min_active)
    one = chg.where(ok & (cnt >= 1)).stack().dropna()
    two = chg.where(ok & (cnt >= 2)).stack().dropna()
    none = chg.where(ok & (cnt == 0)).stack().dropna()
    return pd.DataFrame([{"condition": "no stock breakout today", "industry_days": len(none), "mean_breadth_change_21d": float(none.mean())},
                         {"condition": ">=1 stock breakout today", "industry_days": len(one), "mean_breadth_change_21d": float(one.mean())},
                         {"condition": ">=2 stock breakouts today", "industry_days": len(two), "mean_breadth_change_21d": float(two.mean())}])


def validation_status(surv: pd.DataFrame) -> dict[tuple[str, str], str]:
    """(level, detector) -> plain-language validation status across forward horizons (validation segment, Holm)."""
    out = {}
    for (level, det), g in surv.groupby(["level", "detector"]):
        ok = g[g["survivor"]]
        if len(ok):
            hs = ",".join(f"{int(h)}d" for h in ok["horizon"])
            out[(level, det)] = f"EXPLORATORY SURVIVOR at {hs} (Holm p<0.05, net of 2x costs); not a validated edge"
        elif g["status"].eq("COMPUTED").any():
            best = g.loc[g["p_holm"].idxmin()] if g["p_holm"].notna().any() else None
            out[(level, det)] = "NO SURVIVOR" + (f" (best Holm p={best['p_holm']:.2f} at {int(best['horizon'])}d)" if best is not None else "")
        else:
            out[(level, det)] = "NOT COMPUTABLE (sample too small)"
    return out

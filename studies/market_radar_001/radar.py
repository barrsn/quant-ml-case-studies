"""market_radar_001 analytics: relative strength, groups, breadth, regime, detectors and the as-of opportunity table.

Descriptive layer (Track A) and detector definitions (Track B inputs). Every quantity at row ``t`` is a function of
bars with index <= t (rolling windows, ``shift`` for look-backs, no centred or future-filled values); the prefix and
future-perturbation tests in tests/fast/test_market_radar_001.py enforce it. ATR comes from the core volatility family.

Series naming: ``close`` is the dividend-adjusted close from ``algosoa.data.adjust`` (returns-correct, not a tradable
price level). Industry and sector "indices" are aggregates of CURRENT constituents: their history is survivor-biased and
the classification is a snapshot, so they are descriptive and are labelled as such wherever they are used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from algosoa.features.families.volatility import atr as core_atr


# --------------------------------------------------------------------------------------------- primitives
def ema(x: pd.DataFrame, span: int) -> pd.DataFrame:
    return x.ewm(span=span, adjust=False, min_periods=span).mean()


def sma(x: pd.DataFrame, window: int) -> pd.DataFrame:
    return x.rolling(window, min_periods=window).mean()


def rolling_slope(y: pd.DataFrame, window: int) -> pd.DataFrame:
    """OLS slope per session over the trailing ``window`` rows (NaN unless the whole window is finite)."""
    a = y.to_numpy(float)
    out = np.full(a.shape, np.nan)
    k = np.arange(window) - (window - 1) / 2.0
    k = (k / (k ** 2).sum())[::-1]
    ones = np.ones(window)
    for j in range(a.shape[1]):
        col = a[:, j]
        ok = np.isfinite(col)
        if ok.sum() < window:
            continue
        s = np.convolve(np.where(ok, col, 0.0), k, mode="valid")
        s[np.convolve(ok.astype(float), ones, mode="valid") < window - 0.5] = np.nan
        out[window - 1:, j] = s
    return pd.DataFrame(out, index=y.index, columns=y.columns)


def rsi(close: pd.DataFrame, window: int) -> pd.DataFrame:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def adx(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, window: int):
    up, dn = high.diff(), -low.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    pc = close.shift(1)
    tr = np.maximum(np.maximum(high - low, (high - pc).abs()), (low - pc).abs())
    w = {"alpha": 1 / window, "adjust": False, "min_periods": window}
    atr_w = tr.ewm(**w).mean()
    pdi = 100 * pdm.ewm(**w).mean() / atr_w
    mdi = 100 * mdm.ewm(**w).mean() / atr_w
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(**w).mean(), pdi, mdi


def core_atr_panel(high, low, close, window: int, method: str) -> pd.DataFrame:
    """The core ATR (named method) applied per column; the panel columns are the instruments."""
    out = {}
    for c in close.columns:
        frame = pd.DataFrame({"High": high[c], "Low": low[c], "Close": close[c]})
        out[c] = core_atr(frame, window=window, method=method) if frame["Close"].notna().sum() > window else np.nan
    return pd.DataFrame(out, index=close.index)[list(close.columns)]


def compound(close: pd.DataFrame, h: int) -> pd.DataFrame:
    return close / close.shift(h) - 1.0


def bcast(series: pd.Series, like: pd.DataFrame) -> pd.DataFrame:
    """Repeat a date-indexed Series across the columns of ``like``."""
    return pd.DataFrame(np.repeat(series.to_numpy()[:, None], like.shape[1], axis=1), index=like.index, columns=like.columns)


def edges(flag: pd.DataFrame) -> pd.DataFrame:
    """First session of every run of True: the state-entry event, known at that session's close."""
    f = flag.fillna(False).astype(bool)
    return f & ~f.shift(1, fill_value=False)


def run_length(flag: pd.DataFrame) -> pd.DataFrame:
    """Sessions the state has lasted up to and including each row (0 where it is off)."""
    a = flag.fillna(False).to_numpy(bool)
    out = np.zeros(a.shape, dtype=np.int64)
    for i in range(len(a)):
        out[i] = (out[i - 1] + 1) * a[i] if i else a[i].astype(np.int64)
    return pd.DataFrame(out, index=flag.index, columns=flag.columns)


# --------------------------------------------------------------------------------------------- groups
def group_index(returns: pd.DataFrame, members: dict[str, list[str]], *, min_active: int,
                weights: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate constituent daily returns into one index per group.

    Equal weight unless ``weights`` (date x symbol, already lagged) is given. A date with fewer than ``min_active``
    constituents returning data is NaN (no partial-coverage index). Returns (level, active_count, top_weight_share).
    """
    ret, active, top = {}, {}, {}
    for g, syms in members.items():
        r = returns.reindex(columns=[s for s in syms if s in returns.columns])
        valid = r.notna()
        n = valid.sum(axis=1)
        if weights is None:
            w = valid.astype(float)
        else:
            w = weights.reindex(index=r.index, columns=r.columns).where(valid).fillna(0.0)
            w = w.where(valid, 0.0)
        wsum = w.sum(axis=1).replace(0, np.nan)
        wn = w.div(wsum, axis=0)
        agg = (r.fillna(0.0) * wn).sum(axis=1).where(n >= min_active)
        ret[g], active[g], top[g] = agg, n, wn.max(axis=1).where(n >= min_active)
    ret = pd.DataFrame(ret)
    level = (1.0 + ret.fillna(0.0)).cumprod().where(ret.notna())     # NaN before the group is eligible
    # Re-base each group to 1.0 at its first eligible session; a hole stays a hole (no fill).
    level = level / level.apply(lambda c: c.dropna().iloc[0] if c.notna().any() else np.nan)
    return level, pd.DataFrame(active), pd.DataFrame(top)


def breadth_by_group(flags: dict[str, pd.DataFrame], members: dict[str, list[str]]) -> dict[str, pd.DataFrame]:
    """Share (0..100) of members with each boolean flag true, over members that have data that day."""
    out = {name: {} for name in flags}
    for g, syms in members.items():
        for name, f in flags.items():
            sub = f.reindex(columns=[s for s in syms if s in f.columns])
            valid = sub.notna()
            out[name][g] = (100.0 * sub.fillna(False).astype(float).sum(axis=1) / valid.sum(axis=1).replace(0, np.nan))
    return {k: pd.DataFrame(v) for k, v in out.items()}


# --------------------------------------------------------------------------------------------- features and relative strength
def price_features(open_, high, low, close, volume, design) -> dict[str, pd.DataFrame]:
    f = {"close": close, "high": high, "low": low}
    for w in design.SMA:
        f[f"sma{w}"] = sma(close, w)
    for w in design.EMA:
        f[f"ema{w}"] = ema(close, w)
    f["atr"] = core_atr_panel(high, low, close, design.ATR_WINDOW, design.ATR_METHOD)
    f["atr_pct"] = f["atr"] / close
    f["rsi"] = rsi(close, design.RSI_WINDOW)
    macd = ema(close, 12) - ema(close, 26)
    f["macd_hist"] = macd - macd.ewm(span=9, adjust=False, min_periods=9).mean()
    f["adx"], f["pdi"], f["mdi"] = adx(high, low, close, design.ADX_WINDOW)
    f["ret1"] = close.pct_change(fill_method=None)
    f["vol21"] = f["ret1"].rolling(21, min_periods=21).std()
    f["vol63"] = f["ret1"].rolling(63, min_periods=63).std()
    f["hi252"] = close.rolling(design.HIGH_WINDOW, min_periods=126).max()
    f["dd252"] = close / f["hi252"] - 1.0
    f["prior_high"] = close.shift(1).rolling(design.BREAKOUT_WINDOW, min_periods=design.BREAKOUT_WINDOW).max()
    f["hi20"] = high.rolling(20, min_periods=20).max()
    f["lo20"] = low.rolling(20, min_periods=20).min()
    f["range_atr"] = (f["hi20"] - f["lo20"]) / f["atr"]
    f["atr_pctile"] = f["atr_pct"].rolling(252, min_periods=126).rank(pct=True)
    f["persist63"] = (close > f["ema50"]).astype(float).where(f["ema50"].notna()).rolling(63, min_periods=63).mean()
    f["structure_up"] = ((high.rolling(20).max() > high.rolling(20).max().shift(20))
                         & (low.rolling(20).min() > low.rolling(20).min().shift(20)))
    if volume is not None:
        f["volx"] = volume / volume.rolling(design.VOLUME_WINDOW, min_periods=design.VOLUME_WINDOW).mean()
    for h in (5, 10, 21):
        f[f"ret{h}"] = compound(close, h)
    return f


def rs_metrics(close: pd.DataFrame, bench: pd.Series | pd.DataFrame, design, *, dollar_volume=None,
               ) -> dict[str, pd.DataFrame]:
    """Relative strength of every column of ``close`` against ``bench`` (a Series, or a frame with the same columns)."""
    b = bench if isinstance(bench, pd.DataFrame) else pd.DataFrame(dict.fromkeys(close.columns, bench))
    b = b.reindex(index=close.index, columns=close.columns)
    m: dict[str, pd.DataFrame] = {}
    log_rel = np.log(close / b)
    m["rel"] = log_rel
    ret1 = close.pct_change(fill_method=None)
    sd63 = ret1.rolling(63, min_periods=63).std()
    for h in design.HORIZONS:
        r, rb = compound(close, h), compound(b, h)
        m[f"ret{h}"] = r
        m[f"excess{h}"] = (1.0 + r) / (1.0 + rb) - 1.0
        m[f"pct{h}"] = m[f"excess{h}"].rank(axis=1, pct=True)               # cross-sectional percentile among peers
        m[f"volnorm{h}"] = r / (sd63 * np.sqrt(h))
    m["slope63"] = rolling_slope(log_rel, design.SLOPE_WINDOW)
    m["slope21"] = rolling_slope(log_rel, design.ACCEL_WINDOW)
    m["accel"] = m["slope21"] - m["slope63"]
    m["volmom"] = (m["volnorm21"] + m["volnorm63"] + m["volnorm126"]) / 3.0
    m["rank21"] = m["excess21"].rank(axis=1, ascending=False, method="min")
    m["rank_chg21"] = m["rank21"].shift(design.RANK_CHANGE) - m["rank21"]     # positive = moved up
    m["rel_hi63"] = log_rel.rolling(63, min_periods=63).max()
    m["rs_ts_pct"] = log_rel.rolling(252, min_periods=126).rank(pct=True)     # time-series percentile
    if dollar_volume is not None:
        dv = dollar_volume.reindex(index=close.index, columns=close.columns)
        m["dv20"] = dv.rolling(20, min_periods=15).mean()
        m["dv_ratio"] = m["dv20"] / dv.rolling(100, min_periods=60).mean()
    return m


def rrg(rel_log: pd.DataFrame, design) -> tuple[pd.DataFrame, pd.DataFrame]:
    """RRG-STYLE coordinates (explicitly NOT the proprietary JdK calculation).

    RS-ratio = 100 + 10 x z(EMA_s(log relative line)) over the trailing z_window;
    RS-momentum = 100 + 10 x z(ROC over mom_lag sessions of that RS-ratio line), same window.
    """
    p = design.RRG
    line = ema(rel_log, p["smooth"])
    z = lambda x: (x - x.rolling(p["z_window"], min_periods=126).mean()) / x.rolling(p["z_window"], min_periods=126).std()  # noqa: E731
    ratio = 100 + 10 * z(line)
    mom = 100 + 10 * z(ratio - ratio.shift(p["mom_lag"]))
    return ratio, mom


def quadrant(ratio: float, mom: float) -> str:
    if np.isnan(ratio) or np.isnan(mom):
        return "n/a"
    if ratio >= 100:
        return "Strong & strengthening" if mom >= 100 else "Strong but weakening"
    return "Weak but improving" if mom >= 100 else "Weak & deteriorating"


# --------------------------------------------------------------------------------------------- market regime
def sample_breadth(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame) -> pd.DataFrame:
    """Breadth of the SAMPLED stock universe (a screen result, not exchange-wide breadth)."""
    ret = close.pct_change(fill_method=None)
    valid = close.notna()
    n = valid.sum(axis=1).replace(0, np.nan)
    pct = lambda cond: 100.0 * cond.where(valid).sum(axis=1) / n  # noqa: E731
    adv, dec = (ret > 0).sum(axis=1), (ret < 0).sum(axis=1)
    out = pd.DataFrame({
        "n_stocks": valid.sum(axis=1),
        "pct_above_sma20": pct(close > sma(close, 20)), "pct_above_sma50": pct(close > sma(close, 50)),
        "pct_above_sma200": pct(close > sma(close, 200)),
        "advancers": adv, "decliners": dec, "ad_line": (adv - dec).cumsum(),
        "new_high_20": pct(close >= close.rolling(20, min_periods=20).max()),
        "new_low_20": pct(close <= close.rolling(20, min_periods=20).min()),
        "new_high_252": pct(close >= close.rolling(252, min_periods=126).max()),
        "new_low_252": pct(close <= close.rolling(252, min_periods=126).min()),
        "dispersion21": ret.std(axis=1).rolling(21, min_periods=15).mean(),
    })
    out["net_new_highs_252"] = out["new_high_252"] - out["new_low_252"]
    return out


def market_regime(market_close: pd.Series, breadth: pd.DataFrame, design, *, rsp: pd.Series | None = None,
                  vix: pd.Series | None = None) -> pd.DataFrame:
    """Deterministic regime flags and label from past observations only (rules documented in design.REGIME)."""
    R = design.REGIME
    c = market_close
    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
    rv = c.pct_change().rolling(21).std() * np.sqrt(252)
    rv_pct = rv.rolling(504, min_periods=252).rank(pct=True)
    dd = c / c.rolling(252, min_periods=126).max() - 1
    bdelta = breadth["pct_above_sma50"] - breadth["pct_above_sma50"].shift(21)
    out = pd.DataFrame({"close": c, "sma50": s50, "sma200": s200, "realised_vol21": rv, "vol_pctile": rv_pct,
                        "drawdown_252": dd, "breadth_sma50": breadth["pct_above_sma50"], "breadth_delta21": bdelta})
    out["bull"] = (c > s200) & (s50 > s200) & (s50 > s50.shift(21))
    out["bear"] = (c < s200) & (s50 < s200)
    out["high_vol"] = (rv_pct >= R["vol_pct"]) | (dd <= R["drawdown"])
    out["breadth_up"] = bdelta >= R["breadth_delta"]
    out["breadth_down"] = bdelta <= -R["breadth_delta"]
    base = np.where(out["bull"], "Bullish trend", np.where(out["bear"], "Bearish trend", "Range/consolidation"))
    mixed = (out["bull"] & out["breadth_down"]) | (out["bear"] & out["breadth_up"])
    label = np.where(mixed, "Mixed/uncertain", base)
    label = np.where(out["high_vol"] & ~mixed, pd.Series(label, index=c.index) + " | High-volatility risk", label)
    out["regime"] = pd.Series(label, index=c.index).where(s200.notna(), "n/a")
    out["breadth_state"] = np.where(out["breadth_up"], "Improving breadth", np.where(out["breadth_down"], "Deteriorating breadth", "Stable breadth"))
    if rsp is not None:
        out["rsp_spy_63d_change"] = (rsp / c).pct_change(63)
    if vix is not None:
        out["vix"] = vix.reindex(c.index)
    return out


# --------------------------------------------------------------------------------------------- detectors
def detectors(f: dict, m: dict, market_close: pd.Series, design, *, parent_breadth_delta: pd.DataFrame,
              parent_excess63: pd.DataFrame, has_volume: bool, group_level: bool) -> dict[str, pd.DataFrame]:
    """Boolean state panels A..H. NaN inputs make a condition False (never a pass)."""
    c, atr = f["close"], f["atr"]
    ex21, slope21 = m["excess21"], m["slope21"]
    mkt10 = market_close.pct_change(10)
    out: dict[str, pd.DataFrame] = {}
    out["A_emerging"] = ((ex21 > 0) & (slope21 > 0) & (m["pct126"].shift(21) <= 0.5) & (c > f["sma50"])
                         & (parent_breadth_delta > 0))
    out["B_continuation"] = ((c > f["ema50"]) & (f["ema50"] > f["sma200"]) & (m["pct63"] >= 0.7)
                             & (m["rel"] >= m["rel_hi63"] - np.log(1.02)) & (parent_excess63 > 0))
    out["C_pullback"] = ((c > f["sma200"]) & (f["ema50"] > f["ema50"].shift(5)) & (m["pct126"] >= 0.6)
                         & (c <= f["ema20"] + 0.25 * atr) & (c >= f["ema50"] - 0.5 * atr) & (f["ret5"] < 0))
    out["D_contraction"] = (f["atr_pctile"] <= 0.2) & (f["range_atr"] <= 6) & (c > f["sma200"])
    vol_ok = (f["volx"] >= 1.3) if has_volume else pd.DataFrame(True, index=c.index, columns=c.columns)
    breakout = (c > f["prior_high"]) & vol_ok
    level = f["prior_high"].where(breakout)
    level_ff = level.ffill(limit=design.RETEST_WINDOW)
    out["E_breakout"] = breakout
    out["E2_retest"] = ((f["low"] <= level_ff + 0.5 * atr) & (c > level_ff) & ~breakout & level_ff.notna())
    out["F_rs_divergence"] = bcast(mkt10.le(-0.02), c).astype(bool) & (f["ret10"] > bcast(mkt10, c) + 0.02)
    # G needs the group cross-section; at stock level it is not defined (always False, reported as such).
    if group_level:
        pct21 = ex21.rank(axis=1, pct=True)
        improved = (m["rank_chg21"] >= 3) & (pct21 >= 0.75) & (pct21.shift(21) < 0.75)
        old_top = m["rank21"].shift(63) <= 3
        fade = (pct21.where(old_top).mean(axis=1) < pct21.shift(63).where(old_top).mean(axis=1) - 0.10)
        out["G_rotation"] = improved & bcast(fade, c).astype(bool)
    else:
        out["G_rotation"] = pd.DataFrame(False, index=c.index, columns=c.columns)
    fail = (c < level_ff) & level_ff.notna()
    out["H_exhaustion"] = (((c > f["ema20"] + 3 * atr) | ((f["rsi"] >= 80) & (slope21 < 0)))
                           | ((c < f["sma200"]) & (m["pct63"] <= 0.3) & (slope21 < 0)) | fail)
    return {k: v.fillna(False).astype(bool) for k, v in out.items()}


# --------------------------------------------------------------------------------------------- scores
def component_scores(f: dict, m: dict, participation: pd.DataFrame, design) -> dict[str, pd.DataFrame]:
    c = f["close"]
    trend = ((c > f["sma50"]).astype(float) + (c > f["sma200"]) + (f["ema50"] > f["sma200"])
             + (f["sma50"] > f["sma50"].shift(21)) + f["structure_up"].astype(float)) / 5.0
    trend = trend.where(f["sma200"].notna())
    rank = lambda x: x.rank(axis=1, pct=True)  # noqa: E731
    comp = {
        "trend": trend,
        "rs_level": (m["pct63"] + m["pct126"]) / 2.0,
        "rs_trend": (rank(m["slope63"]) + rank(m["accel"])) / 2.0,
        "momentum": rank(m["volmom"]),
        "participation": participation / 100.0,
    }
    if "dv20" in m:
        comp["liquidity_risk"] = (rank(m["dv20"]) + (1.0 - rank(f["atr_pct"]))) / 2.0
    else:
        comp["liquidity_risk"] = 1.0 - rank(f["atr_pct"])
    return comp


def composite(comp: dict[str, pd.DataFrame], design) -> pd.DataFrame:
    w = design.COMPONENT_WEIGHTS
    total = sum(w[k] * comp[k] for k in w)
    return total / sum(w.values())


# --------------------------------------------------------------------------------------------- as-of tables
def snapshot(frames: dict[str, pd.DataFrame], asof: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame({k: v.loc[asof] for k, v in frames.items() if asof in v.index})


def setup_levels(f: dict, asof, sym: str, setup: str, design) -> dict:
    """Trigger / invalidation / reward-risk scenario for one active setup (all from data <= asof)."""
    c, atr = float(f["close"].at[asof, sym]), float(f["atr"].at[asof, sym])
    R = design.RISK
    if setup in ("B_continuation", "E_breakout", "E2_retest"):
        level = float(f["prior_high"].at[asof, sym])
        trigger, stop = f"hold above {level:.2f} (63d high)", c - R["stop_atr"] * atr
    elif setup == "C_pullback":
        trigger, stop = (f"close back above EMA20 {float(f['ema20'].at[asof, sym]):.2f}",
                         float(f["ema50"].at[asof, sym]) - R["pullback_stop_atr"] * atr)
    elif setup == "D_contraction":
        trigger, stop = f"close above 20d high {float(f['hi20'].at[asof, sym]):.2f}", float(f["lo20"].at[asof, sym])
    elif setup == "A_emerging":
        trigger, stop = (f"close above 21d high {float(f['high'][sym].rolling(21).max().at[asof]):.2f}",
                         float(f["sma50"].at[asof, sym]) - R["pullback_stop_atr"] * atr)
    else:
        trigger, stop = "n/a (avoid / monitor)", np.nan
    risk = c - stop if np.isfinite(stop) else np.nan
    hi = float(f["hi252"].at[asof, sym])
    rr_high = (hi - c) / risk if np.isfinite(risk) and risk > 0 and hi > c else np.nan
    return {"trigger": trigger, "invalidation": stop, "risk_pct": risk / c if np.isfinite(risk) else np.nan,
            "rr_to_52w_high": rr_high, "rr_scenario": R["target_r"] if np.isfinite(risk) else np.nan}


# --------------------------------------------------------------------------------------------- the whole descriptive world
def _to_columns(group_df: pd.DataFrame, group_of: pd.Series, columns) -> pd.DataFrame:
    """Map a group-level panel onto instrument columns (instrument -> its group's series)."""
    out = group_df.reindex(columns=group_of.reindex(columns).to_numpy())
    out.columns = list(columns)
    return out


class World:
    """Everything computed from one panel; plain attributes so the notebook can inspect any piece."""


def build_world(design, panel, universe: pd.DataFrame, taxonomy: pd.DataFrame, vix: pd.Series | None = None) -> World:
    w = World()
    w.design, w.panel = design, panel
    etfs = list(design.SECTOR_ETFS)
    spy = panel.close[design.MARKET]
    stocks = [s for s in universe["symbol"] if s in panel.close.columns]
    u = universe.set_index("symbol").loc[stocks]
    w.stocks, w.universe = stocks, u
    sector_of_key = {v[1]: k for k, v in design.SECTOR_ETFS.items()}
    w.sector_of = u["sectorKey"].map(sector_of_key)                         # stock -> sector ETF
    w.industry_of = u["industryKey"]
    names = taxonomy.drop_duplicates("industryKey").set_index("industryKey")["industry"]
    w.industry_name = names
    w.industry_sector = u.groupby("industryKey")["sectorKey"].first().map(sector_of_key)   # industry -> sector ETF

    sc, sh, sl, so, _sv = (panel.close[stocks], panel.high[stocks], panel.low[stocks], panel.open[stocks],
                          panel.volume[stocks])
    ret = sc.pct_change(fill_method=None)
    dv = panel.dollar_volume[stocks]
    w.min_active = design.UNIVERSE["min_industry_constituents"]
    members_i = {k: g.index.tolist() for k, g in u.groupby("industryKey")}
    members_s = {k: g.index.tolist() for k, g in w.sector_of.groupby(w.sector_of)}
    wts = dv.rolling(63, min_periods=20).mean().shift(1)                    # lagged: weights known at t-1
    w.ind_ew, w.ind_active, w.ind_top_ew = group_index(ret, members_i, min_active=w.min_active)
    w.ind_dvw, _, w.ind_top_dvw = group_index(ret, members_i, min_active=w.min_active, weights=wts)
    w.sec_internal, w.sec_active, _ = group_index(ret, members_s, min_active=w.min_active)
    w.members_i, w.members_s = members_i, members_s

    # breadth of stocks by group (percent of members with the flag, over members that have data)
    flags = {"above20": sc > sma(sc, 20), "above50": sc > sma(sc, 50), "above200": sc > sma(sc, 200),
             "new_high": sc >= sc.rolling(252, min_periods=126).max(),
             "ex21_pos": (compound(sc, 21) > compound(panel.close[design.MARKET], 21).to_numpy()[:, None])}
    valid = sc.notna()
    for k in flags:
        flags[k] = flags[k].where(valid)
    w.b_ind = breadth_by_group(flags, members_i)
    w.b_sec = breadth_by_group(flags, members_s)
    w.market_breadth = sample_breadth(sc, sh, sl)
    w.regime = market_regime(spy, w.market_breadth, design, rsp=panel.close.get("RSP"), vix=vix)
    mbd = w.market_breadth["pct_above_sma50"] - w.market_breadth["pct_above_sma50"].shift(21)

    # ---- sectors (the real ETFs)
    ec = panel.close[etfs]
    w.f_sec = price_features(panel.open[etfs], panel.high[etfs], panel.low[etfs], ec, panel.volume[etfs], design)
    w.m_sec = rs_metrics(ec, spy, design, dollar_volume=panel.dollar_volume[etfs])
    w.m_sec_rsp = rs_metrics(ec, panel.close["RSP"], design) if "RSP" in panel.close else None
    w.m_sec_qqq = rs_metrics(ec, panel.close["QQQ"], design) if "QQQ" in panel.close else None
    w.m_sec_vs_sectors = {}                                                  # excess vs the equal-weight mean of all sectors
    ew_sectors = (1 + ec.pct_change(fill_method=None).mean(axis=1)).cumprod()
    w.m_sec_vs_ew = rs_metrics(ec, ew_sectors, design)
    part_sec = w.b_sec["above50"].reindex(columns=etfs)
    w.part_sec = part_sec
    w.rrg_sec = rrg(w.m_sec["rel"], design)
    mkt_up = bcast(spy.pct_change(63), ec)
    w.d_sec = detectors(w.f_sec, w.m_sec, spy, design, parent_breadth_delta=bcast(mbd, ec), parent_excess63=mkt_up,
                        has_volume=True, group_level=True)
    w.c_sec = component_scores(w.f_sec, w.m_sec, part_sec.fillna(50.0), design)
    w.score_sec = composite(w.c_sec, design)

    # ---- industries (aggregates of current constituents; close-only)
    ic = w.ind_ew
    w.f_ind = price_features(ic, ic, ic, ic, None, design)
    sec_bench = _to_columns(ec, w.industry_sector, ic.columns)
    w.m_ind = rs_metrics(ic, spy, design)
    w.m_ind_sec = rs_metrics(ic, sec_bench, design)                          # vs the parent sector ETF
    part_ind = w.b_ind["above50"].reindex(columns=ic.columns)
    w.part_ind = part_ind
    par_bd_ind = _to_columns(part_sec - part_sec.shift(21), w.industry_sector, ic.columns)
    par_ex_ind = _to_columns(w.m_sec["excess63"], w.industry_sector, ic.columns)
    w.d_ind = detectors(w.f_ind, w.m_ind, spy, design, parent_breadth_delta=par_bd_ind, parent_excess63=par_ex_ind,
                        has_volume=False, group_level=True)
    w.c_ind = component_scores(w.f_ind, w.m_ind, part_ind.fillna(50.0), design)
    w.score_ind = composite(w.c_ind, design)
    w.rrg_ind = rrg(w.m_ind["rel"], design)
    # alternative aggregation: lagged-dollar-volume weighted
    dvc = w.ind_dvw
    w.m_ind_dvw = rs_metrics(dvc, spy, design)

    # ---- stocks
    w.f_stk = price_features(so, sh, sl, sc, panel.volume[stocks], design)
    w.m_stk = rs_metrics(sc, spy, design, dollar_volume=dv)
    w.m_stk_sec = rs_metrics(sc, _to_columns(ec, w.sector_of, stocks), design)
    ind_level = _to_columns(w.ind_ew, w.industry_of, stocks)
    w.m_stk_ind = rs_metrics(sc, ind_level, design)
    # parent = own industry when eligible that day, else the sector (flagged per stock-day in parent_basis)
    ind_ok = ind_level.notna()
    ind_breadth = _to_columns(part_ind, w.industry_of, stocks)
    sec_breadth = _to_columns(part_sec, w.sector_of, stocks)
    parent_breadth = ind_breadth.where(ind_ok, sec_breadth)
    ind_ex63 = _to_columns(w.m_ind["excess63"], w.industry_of, stocks)
    sec_ex63 = _to_columns(w.m_sec["excess63"], w.sector_of, stocks)
    w.parent_basis = ind_ok
    w.d_stk = detectors(w.f_stk, w.m_stk, spy, design, parent_breadth_delta=parent_breadth - parent_breadth.shift(21),
                        parent_excess63=ind_ex63.where(ind_ok, sec_ex63), has_volume=True, group_level=False)
    w.c_stk = component_scores(w.f_stk, w.m_stk, parent_breadth.fillna(50.0), design)
    w.score_stk = composite(w.c_stk, design)
    return w

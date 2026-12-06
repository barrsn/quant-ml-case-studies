"""market_radar_001 presentation layer: Plotly figures and self-contained sortable HTML tables.

Presentation only - nothing here computes a signal, a ranking or an outcome (radar.py / tables.py / outcomes.py own those).
Figures are returned, never shown here; the notebook decides what to display and what to save.
"""
from __future__ import annotations

import html
import json
import uuid

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import radar
from plotly.subplots import make_subplots

INK, MUTED, GRID = "#1b1b1a", "#6b6a66", "#e4e3dd"
BLUE, ORANGE, GREEN, RED, PURPLE, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#d64545", "#7a5ccf", "#a9a79f"
STATE_COLOR = {"Strong & strengthening": GREEN, "Strong but weakening": ORANGE, "Weak but improving": BLUE,
               "Weak & deteriorating": RED, "n/a": GRAY}
LAYOUT = {"template": "plotly_white", "font": {"family": "Inter, Arial, sans-serif", "size": 12, "color": INK},
              "margin": {"l": 60, "r": 20, "t": 60, "b": 40}, "hoverlabel": {"font_size": 12}}


def _base(fig, title, height=480, subtitle=None):
    text = f"<b>{title}</b>" + (f"<br><span style='font-size:11px;color:{MUTED}'>{subtitle}</span>" if subtitle else "")
    fig.update_layout(**LAYOUT, title={"text": text, "x": 0.01, "xanchor": "left"}, height=height)
    return fig


# --------------------------------------------------------------------------------------------- sortable tables
_SORT_JS = """
<script>
(function(){
  if (window.__radarSort) return; window.__radarSort = true;
  document.addEventListener('click', function(e){
    var th = e.target.closest('table.radar th'); if(!th) return;
    var table = th.closest('table'), idx = Array.prototype.indexOf.call(th.parentNode.children, th);
    var asc = th.getAttribute('data-asc') !== '1'; th.parentNode.querySelectorAll('th').forEach(function(x){x.removeAttribute('data-asc');});
    th.setAttribute('data-asc', asc ? '1' : '0');
    var rows = Array.prototype.slice.call(table.tBodies[0].rows);
    rows.sort(function(a,b){
      var x=a.cells[idx].getAttribute('data-v'), y=b.cells[idx].getAttribute('data-v');
      var nx=parseFloat(x), ny=parseFloat(y), num = !isNaN(nx) && !isNaN(ny);
      if(num){ return asc ? nx-ny : ny-nx; }
      return asc ? String(x).localeCompare(String(y)) : String(y).localeCompare(String(x));
    });
    rows.forEach(function(r){table.tBodies[0].appendChild(r);});
  });
})();
</script>
"""
_CSS = """
<style>
table.radar{border-collapse:collapse;font:12px/1.35 Inter,Arial,sans-serif;margin:6px 0 14px}
table.radar th{position:sticky;top:0;background:#f3f2ee;color:#1b1b1a;text-align:left;padding:5px 8px;border-bottom:1px solid #c9c8c0;cursor:pointer;white-space:nowrap}
table.radar th:hover{background:#e8e7e1}
table.radar td{padding:4px 8px;border-bottom:1px solid #eceae4;white-space:nowrap}
table.radar td.num{text-align:right;font-variant-numeric:tabular-nums}
table.radar tr:hover td{background:#f8f7f3}
.radar-wrap{max-height:520px;overflow:auto;border:1px solid #e4e3dd;border-radius:6px}
.radar-note{font:12px/1.4 Inter,Arial,sans-serif;color:#6b6a66;margin:2px 0 10px}
details.radar{margin:6px 0;border:1px solid #e4e3dd;border-radius:6px;padding:4px 10px}
details.radar summary{cursor:pointer;font:600 13px Inter,Arial,sans-serif;padding:4px 0}
</style>
"""


def _fmt(v, kind):
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT:
        return "", ""
    if kind == "pct":
        return f"{v:+.1%}", f"{v:.6f}"
    if kind == "pct0":
        return f"{v:.0%}", f"{v:.6f}"
    if kind == "n1":
        return f"{v:.1f}", f"{v:.6f}"
    if kind == "n2":
        return f"{v:.2f}", f"{v:.6f}"
    if kind == "n3":
        return f"{v:.3f}", f"{v:.6f}"
    if kind == "int":
        return f"{int(v)}", f"{int(v)}"
    return html.escape(str(v)), html.escape(str(v))


def sortable_html(df: pd.DataFrame, formats: dict | None = None, *, title: str | None = None, note: str | None = None,
                  max_rows: int = 400) -> str:
    """A self-contained click-to-sort table. ``formats`` maps column -> pct | pct0 | n1 | n2 | n3 | int."""
    formats = formats or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = []
    for _, row in df.head(max_rows).iterrows():
        cells = []
        for c in df.columns:
            kind = formats.get(c)
            if kind is None and isinstance(row[c], (float, np.floating)):
                kind = "n3"
            text, key = _fmt(row[c], kind)
            cls = ' class="num"' if kind else ""
            cells.append(f'<td{cls} data-v="{key}" title="{html.escape(str(c))}">{text}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    more = f"<div class='radar-note'>{len(df) - max_rows} more rows in the CSV artifact.</div>" if len(df) > max_rows else ""
    cap = f"<div class='radar-note'><b>{html.escape(title)}</b></div>" if title else ""
    nt = f"<div class='radar-note'>{html.escape(note)}</div>" if note else ""
    return (_CSS + _SORT_JS + cap + nt + f"<div class='radar-wrap'><table class='radar'><thead><tr>{head}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table></div>" + more)


def sector_industry_html(it: pd.DataFrame, sector_names: dict, cols: list[str], formats: dict, asof) -> str:
    """Expandable sector -> industry view: every sector is a <details> block holding its industries' sortable table."""
    parts = [_CSS + _SORT_JS, f"<div class='radar-note'>As of {asof.date()}. Click a sector to expand; click a header to sort.</div>"]
    for etf, g in it.groupby("sector_etf", sort=False):
        elig = g[g["eligible"]]
        label = f"{sector_names[etf]} ({etf}) - {len(elig)} eligible of {len(g)} industries"
        top = ""
        if len(elig):
            best = elig.sort_values("score", ascending=False).iloc[0]
            top = f" - best: {html.escape(str(best['industry']))} ({best['score']:.2f})"
        table = sortable_html(g[cols], formats, max_rows=60).replace(_CSS + _SORT_JS, "")
        parts.append(f"<details class='radar'><summary>{html.escape(label)}{top}</summary>{table}</details>")
    return "".join(parts)


# --------------------------------------------------------------------------------------------- Track A figures
def fig_regime(w, asof, years=3):
    r = w.regime.loc[:asof].iloc[-252 * years:]
    b = w.market_breadth.loc[r.index]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.38, 0.22, 0.2, 0.2],
                        subplot_titles=("SPY with SMA50 / SMA200", "Sample breadth: % of stocks above moving averages",
                                        "Realised-vol percentile and drawdown from 252d high", "Sample net new 52w highs (% of sample)"))
    fig.add_trace(go.Scatter(x=r.index, y=r["close"], name="SPY", line={"color": INK, "width": 1.6}), 1, 1)
    fig.add_trace(go.Scatter(x=r.index, y=r["sma50"], name="SMA50", line={"color": BLUE, "width": 1}), 1, 1)
    fig.add_trace(go.Scatter(x=r.index, y=r["sma200"], name="SMA200", line={"color": ORANGE, "width": 1}), 1, 1)
    for col, color in (("pct_above_sma20", GRAY), ("pct_above_sma50", BLUE), ("pct_above_sma200", ORANGE)):
        fig.add_trace(go.Scatter(x=b.index, y=b[col], name=col.replace("pct_above_", "> "), line={"color": color, "width": 1.2}), 2, 1)
    fig.add_trace(go.Scatter(x=r.index, y=r["vol_pctile"], name="vol percentile (504d)", line={"color": PURPLE, "width": 1.2}), 3, 1)
    fig.add_trace(go.Scatter(x=r.index, y=r["drawdown_252"], name="drawdown 252d", line={"color": RED, "width": 1.2}), 3, 1)
    fig.add_trace(go.Bar(x=b.index, y=b["net_new_highs_252"], name="new highs - new lows", marker_color=GREEN), 4, 1)
    fig.update_yaxes(title_text="%", row=2, col=1)
    fig.update_layout(showlegend=True, legend={"orientation": "h", "y": -0.06})
    return _base(fig, f"Market regime: {r['regime'].iloc[-1]}", 760,
                 f"{r['breadth_state'].iloc[-1]}. Breadth is measured on the sampled universe ({int(b['n_stocks'].iloc[-1])} stocks), not exchange-wide.")


def fig_sector_heatmap(st: pd.DataFrame, asof):
    cols = ["ret_21", "ret_63", "ret_126", "ex_spy_21", "ex_spy_63", "ex_spy_126", "ex_spy_252", "ex_rsp_63", "ex_qqq_63", "ex_peers_63"]
    z = st[cols].to_numpy(float)
    text = np.vectorize(lambda v: "" if np.isnan(v) else f"{v:+.1%}")(z)
    lim = np.nanpercentile(np.abs(z), 95)
    fig = go.Figure(go.Heatmap(z=z, x=cols, y=[f"{n} ({e})" for e, n in zip(st.index, st["sector"])], text=text, texttemplate="%{text}",
                               colorscale="RdBu", zmid=0, zmin=-lim, zmax=lim, colorbar={"title": "return"}, hoverongaps=False))
    fig.update_yaxes(autorange="reversed")
    return _base(fig, f"Sector performance heatmap, as of {asof.date()}", 470,
                 "ret_* are absolute; ex_* are compounded excess vs SPY / RSP / QQQ / the equal-weight mean of the sector ETFs.")


def fig_rank_change(w, asof, window=252):
    r = w.m_sec["rank21"].loc[:asof].iloc[-window:]
    fig = go.Figure()
    for etf in r.columns:
        fig.add_trace(go.Scatter(x=r.index, y=r[etf], name=etf, mode="lines", line={"width": 1.3}))
    fig.update_yaxes(autorange="reversed", title="rank of 21d excess vs SPY (1 = best)", dtick=1)
    return _base(fig, "Sector relative-strength rank through time", 440, "Rank 1 is the strongest 21-session excess return versus SPY.")


def fig_rrg(w, asof, trail=None, step=5, ratio_mom=None, title="Sector rotation (RRG-style)", names=None):
    d = w.design
    trail = trail or d.TRAIL_DAYS
    ratio, mom = ratio_mom or w.rrg_sec
    idx = ratio.loc[:asof].index[-trail:][::-1][::step][::-1]
    if idx[-1] != ratio.loc[:asof].index[-1]:
        idx = idx.append(ratio.loc[:asof].index[-1:])
    fig = go.Figure()
    lo, hi = 94, 106
    fig.add_shape(type="rect", x0=100, y0=100, x1=hi + 20, y1=hi + 20, fillcolor="rgba(27,175,122,0.07)", line_width=0, layer="below")
    fig.add_shape(type="rect", x0=lo - 20, y0=100, x1=100, y1=hi + 20, fillcolor="rgba(42,120,214,0.07)", line_width=0, layer="below")
    fig.add_shape(type="rect", x0=lo - 20, y0=lo - 20, x1=100, y1=100, fillcolor="rgba(214,69,69,0.07)", line_width=0, layer="below")
    fig.add_shape(type="rect", x0=100, y0=lo - 20, x1=hi + 20, y1=100, fillcolor="rgba(235,104,52,0.07)", line_width=0, layer="below")
    for etf in ratio.columns:
        x, y = ratio.loc[idx, etf], mom.loc[idx, etf]
        if x.isna().all():
            continue
        state = radar.quadrant(float(ratio.at[asof, etf]), float(mom.at[asof, etf]))
        color = STATE_COLOR[state]
        label = (names or {}).get(etf, etf)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", line={"color": color, "width": 1.2}, marker={"size": 4, "color": color},
                                 opacity=0.55, hovertext=[f"{label} {t.date()}" for t in idx], hoverinfo="text+x+y", showlegend=False))
        fig.add_trace(go.Scatter(x=[x.iloc[-1]], y=[y.iloc[-1]], mode="markers+text", text=[etf], textposition="top center",
                                 marker={"size": 12, "color": color, "line": {"color": "white", "width": 1}}, name=f"{etf} - {state}",
                                 hovertext=f"{label}: {state}", hoverinfo="text+x+y"))
    allx, ally = pd.concat([ratio.loc[idx]]).stack(), pd.concat([mom.loc[idx]]).stack()
    fig.update_xaxes(title="RS-ratio (z-scored smoothed relative line, 100 = own 252d mean)", range=[min(allx.min() - 1, 96), max(allx.max() + 1, 104)])
    fig.update_yaxes(title="RS-momentum (z-scored 10d change of RS-ratio)", range=[min(ally.min() - 1, 96), max(ally.max() + 1, 104)])
    fig.add_vline(x=100, line_color=GRAY, line_width=1)
    fig.add_hline(y=100, line_color=GRAY, line_width=1)
    return _base(fig, f"{title}, trail {trail} sessions to {asof.date()}", 620,
                 "RRG-STYLE: explicit z-score definitions in design.RRG, not the proprietary JdK RS-ratio. Clockwise movement: weak+improving -> strong+strengthening -> strong+weakening -> weak+deteriorating.")


def fig_breadth_sector(w, asof):
    etfs = list(w.design.SECTOR_ETFS)
    fig = go.Figure()
    for k, color, label in (("above20", GRAY, "% > SMA20"), ("above50", BLUE, "% > SMA50"), ("above200", ORANGE, "% > SMA200"),
                            ("new_high", GREEN, "% at 52w high")):
        fig.add_trace(go.Bar(x=etfs, y=w.b_sec[k].loc[asof].reindex(etfs), name=label, marker_color=color))
    fig.update_layout(barmode="group")
    return _base(fig, f"Sector participation among sampled stocks, as of {asof.date()}", 420, "Each bar is the share of that sector's sampled stocks with the flag.")


def fig_industry_heatmap(it: pd.DataFrame, asof, top=70):
    t = it[it["eligible"]].head(top)
    cols = ["ex_spy_21", "ex_spy_63", "ex_spy_126", "ex_sector_63", "ex_sector_126"]
    z = t[cols].to_numpy(float)
    lim = np.nanpercentile(np.abs(z), 95)
    fig = go.Figure(go.Heatmap(z=z, x=cols, y=[f"{a} | {b}" for a, b in zip(t["sector_etf"], t["industry"])], colorscale="RdBu", zmid=0,
                               zmin=-lim, zmax=lim, text=np.vectorize(lambda v: "" if np.isnan(v) else f"{v:+.0%}")(z), texttemplate="%{text}"))
    fig.update_yaxes(autorange="reversed", tickfont={"size": 10})
    return _base(fig, f"Industry relative-strength heatmap (top {len(t)} eligible by score), as of {asof.date()}", max(480, 18 * len(t) + 120),
                 "Equal-weight aggregates of current constituents. Survivor-biased history; classification is a current snapshot.")


def fig_industry_accel(it: pd.DataFrame, asof, n=15):
    t = it[it["eligible"]].dropna(subset=["rs_accel"]).sort_values("rs_accel")
    sel = pd.concat([t.head(n), t.tail(n)])
    fig = go.Figure(go.Bar(x=sel["rs_accel"], y=[f"{a} | {b}" for a, b in zip(sel["sector_etf"], sel["industry"])], orientation="h",
                           marker_color=[GREEN if v > 0 else RED for v in sel["rs_accel"]]))
    return _base(fig, f"Industry momentum acceleration, as of {asof.date()}", 700,
                 "annualised slope(21d) minus slope(63d) of the log relative strength vs SPY. Positive = improving faster than its 63d trend.")


def fig_industry_vs_sector(it: pd.DataFrame, asof):
    t = it[it["eligible"]]
    fig = go.Figure()
    for etf, g in t.groupby("sector_etf"):
        fig.add_trace(go.Scatter(x=g["ex_spy_63"], y=g["ex_sector_63"], mode="markers", name=etf,
                                 marker={"size": np.clip(g["members"] * 2.2, 6, 30), "opacity": 0.75},
                                 text=g["industry"], hovertemplate="%{text}<br>vs SPY %{x:+.1%}<br>vs sector %{y:+.1%}<extra>" + etf + "</extra>"))
    fig.add_hline(y=0, line_color=GRAY)
    fig.add_vline(x=0, line_color=GRAY)
    fig.update_xaxes(title="63d excess vs SPY", tickformat=".0%")
    fig.update_yaxes(title="63d excess vs parent sector ETF", tickformat=".0%")
    return _base(fig, f"Industries versus their parent sector, as of {asof.date()}", 560, "Marker size = sampled members. Upper right: beating both the market and its own sector.")


def fig_compare_groups(st: pd.DataFrame, it: pd.DataFrame, asof):
    t = it[it["eligible"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t["ex_spy_126"], y=t["rs_accel"], mode="markers", text=t["industry"], name="industries",
                             marker={"color": [STATE_COLOR.get(s, GRAY) for s in t["state"]], "size": 8, "opacity": 0.7},
                             hovertemplate="%{text}<br>126d excess %{x:+.1%}<br>acceleration %{y:.2f}<extra>industry</extra>"))
    fig.add_trace(go.Scatter(x=st["ex_spy_126"], y=st["rs_accel"], mode="markers+text", text=st.index, textposition="top center",
                             name="sectors", marker={"symbol": "diamond", "size": 14, "color": [STATE_COLOR.get(s, GRAY) for s in st["state"]],
                                                         "line": {"color": INK, "width": 1.2}}))
    fig.add_hline(y=0, line_color=GRAY)
    fig.add_vline(x=0, line_color=GRAY)
    fig.update_xaxes(title="126d excess vs SPY (level)", tickformat=".0%")
    fig.update_yaxes(title="RS acceleration (annualised slope21 - slope63)")
    return _base(fig, f"Leaders, emerging and weakening groups, as of {asof.date()}", 580,
                 "Colour = RRG-style state (green strong+strengthening, orange strong+weakening, blue weak+improving, red weak+deteriorating).")


def fig_timeline(w, asof, level="sector", years=4, top=None):
    det = {"sector": w.d_sec, "industry": w.d_ind}[level]
    order = ["H_exhaustion", "C_pullback", "E_breakout", "A_emerging", "B_continuation"]
    code = {k: i + 1 for i, k in enumerate(order)}
    cols = list(det["A_emerging"].columns)
    if top:
        cols = list(w.score_ind.loc[asof].dropna().sort_values(ascending=False).index[:top])
    n = 252 * years
    idx = det["A_emerging"].loc[:asof].index[-n:]
    z = pd.DataFrame(0.0, index=idx, columns=cols)
    for k in order:
        z = z.where(~det[k].loc[idx, cols], code[k])        # later entries in ``order`` take precedence
    names = {**{k: v[0] for k, v in w.design.SECTOR_ETFS.items()}, **w.industry_name.to_dict()}
    scale = [[0, "#f6f5f1"], [0.17, "#f6f5f1"], [0.17, RED], [0.34, RED], [0.34, ORANGE], [0.5, ORANGE], [0.5, PURPLE], [0.67, PURPLE],
             [0.67, BLUE], [0.84, BLUE], [0.84, GREEN], [1, GREEN]]
    fig = go.Figure(go.Heatmap(z=z.T.to_numpy(), x=idx, y=[names.get(c, c) for c in cols], colorscale=scale, zmin=0, zmax=5, showscale=False,
                               hovertemplate="%{y}<br>%{x|%Y-%m-%d}<br>state code %{z}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", tickfont={"size": 10})
    return _base(fig, f"{level.title()} opportunity-state timeline, {idx[0].date()} to {asof.date()}", max(380, 22 * len(cols) + 120),
                 "Green = B continuation, blue = A emerging, purple = E breakout, orange = C pullback, red = H exhaustion/avoid; "
                 "highest-numbered state shown when several are active. All states use data known at each date.")


def fig_coverage(panel, w, asof):
    c = panel.close
    stocks = w.stocks
    by_year = c[stocks].notna().groupby(c.index.year).mean()
    sector = w.sector_of.reindex(stocks)
    rows = {w.design.SECTOR_ETFS[e][0]: by_year[[s for s in stocks if sector[s] == e]].mean(axis=1) for e in w.design.SECTOR_ETFS
            if any(sector[s] == e for s in stocks)}
    z = pd.DataFrame(rows).T
    fig = go.Figure(go.Heatmap(z=z.to_numpy(), x=z.columns.astype(str), y=z.index, colorscale="Blues", zmin=0, zmax=1,
                               text=np.vectorize(lambda v: f"{v:.0%}")(z.to_numpy()), texttemplate="%{text}", colorbar={"title": "share"}))
    fig.update_yaxes(autorange="reversed")
    return _base(fig, "Data coverage: share of sampled stocks with a bar, by sector and year", 460,
                 "Lower early coverage = names that listed later. The universe is today's survivors; history is survivor-biased.")


# --------------------------------------------------------------------------------------------- candlestick selector (client-side)
def _lst(s: pd.Series, digits: int = 2) -> list:
    """JSON-safe list: NaN becomes null."""
    return [None if pd.isna(x) else round(float(x), digits) for x in s]


def _weekly(df: pd.DataFrame, asof) -> pd.DataFrame:
    w = df.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna(subset=["Close"])
    last_week_end = pd.Timestamp(asof) + pd.offsets.Week(weekday=4) if pd.Timestamp(asof).weekday() != 4 else pd.Timestamp(asof)
    return w[w.index <= asof] if pd.Timestamp(asof).weekday() == 4 else w[w.index < last_week_end]


def selector_html(w, symbols: list[str], asof, status_events: dict[str, list[dict]], *, daily_bars=260, weekly_bars=150) -> str:
    """Sector -> industry -> stock -> timeframe chart with EMA20/50, SMA200, volume, RS line and detected-setup markers.

    Series come from the dividend-adjusted panel (OHLC scaled by the causal adjustment). Weekly bars use COMPLETED weeks only.
    """
    d = w.design
    p = w.panel
    spy = p.close[d.MARKET]
    payload, tree = {}, {}
    for s in symbols:
        if s in d.SECTOR_ETFS:
            sector, industry, label = s, "(sector ETF)", d.SECTOR_ETFS[s][0]
        else:
            sector, industry, label = w.sector_of[s], w.industry_name.get(w.industry_of[s], w.industry_of[s]), w.universe.at[s, "short_name"]
        bars = pd.DataFrame({"Open": p.open[s], "High": p.high[s], "Low": p.low[s], "Close": p.close[s], "Volume": p.volume[s]}).loc[:asof].dropna(subset=["Close"])
        out = {}
        for tf, frame, n in (("D", bars, daily_bars), ("W", _weekly(bars, asof), weekly_bars)):
            f = frame.iloc[-n:]
            full = frame["Close"]
            e20, e50, s200 = full.ewm(span=20, adjust=False).mean().loc[f.index], full.ewm(span=50, adjust=False).mean().loc[f.index], full.rolling(200 if tf == "D" else 40).mean().loc[f.index]
            rel = (full / spy.reindex(full.index)).loc[f.index]
            out[tf] = {"x": [t.strftime("%Y-%m-%d") for t in f.index], "o": _lst(f["Open"]), "h": _lst(f["High"]), "l": _lst(f["Low"]),
                       "c": _lst(f["Close"]), "v": _lst(f["Volume"] / 1e6), "e20": _lst(e20), "e50": _lst(e50), "s200": _lst(s200),
                       "rs": _lst(rel / rel.dropna().iloc[0], 4)}
        out["events"] = [e for e in status_events.get(s, []) if e["date"] >= out["D"]["x"][0]]
        out["label"] = f"{s} - {label}"
        payload[s] = out
        tree.setdefault(d.SECTOR_ETFS[sector][0] if sector in d.SECTOR_ETFS else sector, {}).setdefault(industry, []).append(s)
    uid = "sel" + uuid.uuid4().hex[:8]
    data = json.dumps({"series": payload, "tree": tree}, separators=(",", ":"), allow_nan=False)
    return f"""
<div id="{uid}" style="font:12px Inter,Arial,sans-serif">
 <div style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:6px">
  <label>Sector <select id="{uid}s"></select></label><label>Industry <select id="{uid}i"></select></label>
  <label>Stock <select id="{uid}k"></select></label><label>Timeframe <select id="{uid}t"><option value="D">Daily</option><option value="W">Weekly (completed)</option></select></label>
 </div><div id="{uid}p" style="height:640px"></div>
 <div style="color:#6b6a66">As of {asof.date()}. Markers are setup entries detected causally at that bar's close; trading would be at the next open.</div>
</div>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<script>
(function(){{
 var D={data}; var T=D.tree, S=D.series; var $=function(id){{return document.getElementById("{uid}"+id);}};
 function fill(sel, keys){{ sel.innerHTML=""; keys.forEach(function(k){{var o=document.createElement("option"); o.value=k; o.text=k; sel.appendChild(o);}}); }}
 fill($("s"), Object.keys(T));
 function onSector(){{ fill($("i"), Object.keys(T[$("s").value])); onIndustry(); }}
 function onIndustry(){{ fill($("k"), T[$("s").value][$("i").value]); draw(); }}
 function draw(){{
  var s=S[$("k").value], tf=$("t").value, d=s[tf]; if(!window.Plotly) return;
  var tr=[{{type:"candlestick",x:d.x,open:d.o,high:d.h,low:d.l,close:d.c,name:"price",increasing:{{line:{{color:"#1baf7a"}}}},decreasing:{{line:{{color:"#d64545"}}}},xaxis:"x",yaxis:"y"}},
   {{type:"scatter",mode:"lines",x:d.x,y:d.e20,name:"EMA20",line:{{color:"#2a78d6",width:1}}}},
   {{type:"scatter",mode:"lines",x:d.x,y:d.e50,name:"EMA50",line:{{color:"#eb6834",width:1}}}},
   {{type:"scatter",mode:"lines",x:d.x,y:d.s200,name:tf=="D"?"SMA200":"SMA40w",line:{{color:"#7a5ccf",width:1,dash:"dot"}}}},
   {{type:"bar",x:d.x,y:d.v,name:"volume (M)",marker:{{color:"#a9a79f"}},yaxis:"y2"}},
   {{type:"scatter",mode:"lines",x:d.x,y:d.rs,name:"RS vs SPY (rebased)",line:{{color:"#1b1b1a",width:1.2}},yaxis:"y3"}}];
  if(tf=="D"){{ s.events.forEach(function(e){{ var i=d.x.indexOf(e.date); if(i<0) return;
    tr.push({{type:"scatter",mode:"markers+text",x:[e.date],y:[d.l[i]*0.985],text:[e.tag],textposition:"bottom center",showlegend:false,
      marker:{{symbol:"triangle-up",size:10,color:e.color}},hovertext:e.name,hoverinfo:"text+x"}}); }}); }}
  Plotly.react("{uid}p",tr,{{template:"plotly_white",title:s.label+" ("+(tf=="D"?"daily":"weekly")+")",xaxis:{{rangeslider:{{visible:false}},domain:[0,1]}},
    yaxis:{{domain:[0.38,1]}},yaxis2:{{domain:[0.2,0.35],title:"vol"}},yaxis3:{{domain:[0,0.17],title:"RS"}},margin:{{l:60,r:20,t:50,b:30}},legend:{{orientation:"h",y:1.08}}}},{{responsive:true}});
 }}
 $("s").onchange=onSector; $("i").onchange=onIndustry; $("k").onchange=draw; $("t").onchange=draw;
 var tries=0; (function wait(){{ if(window.Plotly||tries++>60){{onSector();}} else setTimeout(wait,250); }})();
}})();
</script>"""


def setup_events(w, symbols: list[str], asof, lookback=260) -> dict[str, list[dict]]:
    """Setup entries (first session of each run) for the chart markers: tag letter, colour, plain-language name."""
    pal = {"A_emerging": ("A", BLUE), "B_continuation": ("B", GREEN), "C_pullback": ("C", ORANGE), "E_breakout": ("E", PURPLE),
           "H_exhaustion": ("H", RED), "D_contraction": ("D", GRAY), "E2_retest": ("R", PURPLE)}
    out: dict[str, list[dict]] = {s: [] for s in symbols}
    for name, (tag, color) in pal.items():
        for _level, det in (("sector", w.d_sec), ("stock", w.d_stk)):
            ev = radar.edges(det[name].loc[:asof].iloc[-lookback:])
            for s in symbols:
                if s in ev.columns:
                    for dt in ev.index[ev[s]]:
                        out[s].append({"date": dt.strftime("%Y-%m-%d"), "tag": tag, "color": color, "name": name})
    return out


# --------------------------------------------------------------------------------------------- Track B figures
def fig_forward_distributions(tables: dict, rows: list[tuple], seg_filter, design, horizon=21):
    fig = go.Figure()
    for level, name, h in rows:
        t = tables.get((level, name, h))
        if t is None or t.empty:
            continue
        t = seg_filter(t)
        if len(t) < 5:
            continue
        net = (t["gross"] - t["baseline"]).to_numpy()
        fig.add_trace(go.Box(y=net, name=f"{level}|{name.split('_')[0]}|h{h}  (n={len(t)})", boxmean=True, boxpoints=False))
    fig.add_hline(y=0, line_color=GRAY)
    fig.update_yaxes(title=f"{horizon}d excess return minus same-date baseline (gross, validation)", tickformat=".0%")
    return _base(fig, "Forward-outcome distributions by detector (validation segment)", 520, "Boxes: quartiles; dotted line: mean. Gross of costs.")


def fig_equity(out: dict, names: list[str], seg_start, seg_end, title):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.05,
                        subplot_titles=("Growth of 1 (net of costs, log scale)", "Drawdown"))
    palette = [BLUE, ORANGE, INK, GREEN, PURPLE, RED, GRAY, "#8c6d31", "#17becf", "#e377c2"]
    for i, n in enumerate(names):
        r = out["daily"][n].loc[seg_start:seg_end]
        r = r.loc[r.ne(0).idxmax():] if r.ne(0).any() else r
        eq = (1 + r).cumprod()
        width = 2.4 if n in ("B0", "B1", "SPY") else 1.1
        fig.add_trace(go.Scatter(x=eq.index, y=eq, name=n, line={"color": palette[i % len(palette)], "width": width}), 1, 1)
        fig.add_trace(go.Scatter(x=eq.index, y=eq / eq.cummax() - 1, name=n, showlegend=False, line={"color": palette[i % len(palette)], "width": width}), 2, 1)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    return _base(fig, title, 640)


def fig_variant_heatmap(metrics: pd.DataFrame, value="sharpe_ann", title="Net Sharpe by variant and segment"):
    pv = metrics.pivot(index="variant", columns="segment", values=value).reindex(columns=["discovery", "validation", "post_dev_exposed"])
    z = pv.to_numpy(float)
    fig = go.Figure(go.Heatmap(z=z, x=pv.columns, y=pv.index, colorscale="RdBu", zmid=0, text=np.vectorize(lambda v: "" if np.isnan(v) else f"{v:.2f}")(z),
                               texttemplate="%{text}"))
    fig.update_yaxes(autorange="reversed")
    return _base(fig, title, 120 + 26 * len(pv))


def fig_calendar_years(out: dict, names: list[str]):
    fig = go.Figure()
    for n, color in zip(names, [BLUE, ORANGE, INK, GREEN]):
        r = out["daily"][n]
        r = r.loc[r.ne(0).idxmax():]
        yr = (1 + r).groupby(r.index.year).prod() - 1
        fig.add_trace(go.Bar(x=yr.index.astype(str), y=yr, name=n, marker_color=color))
    fig.update_yaxes(tickformat=".0%")
    return _base(fig, "Calendar-year net returns (walk-forward by construction: no parameter was fitted)", 420,
                 "The rules have no fitted parameters; each year is an out-of-fit period for the frozen definitions. 2024 and 2025-26 include exposed data.")

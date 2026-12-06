"""Yahoo Finance acquisition for market_radar_001: universe discovery, throttled fetch, snapshots and panel loading.

Every bar passes through the core ``fetch_yfinance`` + ``SnapshotStore`` (content-addressed bytes, per-symbol receipt).
Nothing here fabricates, interpolates or substitutes prices: a symbol that cannot be fetched or fails the quality gate is
listed with its exact reason and excluded.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from algosoa.contracts.specs import DataQualitySpec, InstrumentSpec
from algosoa.data.adjust import total_return_adjust
from algosoa.data.providers import SnapshotStore, fetch_yfinance
from algosoa.data.validate import run_quality_checks

NY = ZoneInfo("America/New_York")
_LOCK = threading.Lock()


# --------------------------------------------------------------------------------------------- generic retry
def retry(call, *, tries: int, backoff_s: float):
    """Run ``call`` with exponential backoff; re-raise the last error (structured reporting is the caller's job)."""
    last = None
    for attempt in range(tries):
        try:
            return call()
        except Exception as exc:
            last = exc
            time.sleep(backoff_s * (2 ** attempt))
    raise last


# --------------------------------------------------------------------------------------------- universe discovery
def sector_industries(design) -> pd.DataFrame:
    """Industries Yahoo lists under each sector (stable keys), from ``yf.Sector``."""
    import yfinance as yf
    rows = []
    for etf, (name, key, _screen) in design.SECTOR_ETFS.items():
        table = retry(lambda key=key: yf.Sector(key).industries, tries=design.FETCH["retries"],
                      backoff_s=design.FETCH["backoff_s"])
        for industry_key, row in table.iterrows():
            rows.append({"sector_etf": etf, "sector": name, "sectorKey": key, "industryKey": industry_key,
                         "industry": row.get("name"), "yahoo_market_weight": row.get("market weight")})
    return pd.DataFrame(rows)


def screen_sector(design, screen_sector_name: str, want: int) -> pd.DataFrame:
    """Liquid US equities of one Yahoo sector, largest market cap first (``yf.EquityQuery`` + ``yf.screen``)."""
    import yfinance as yf
    from yfinance import EquityQuery as EQ
    u = design.UNIVERSE
    query = EQ("and", [EQ("eq", ["region", u["region"]]), EQ("is-in", ["exchange", *u["exchanges"]]),
                       EQ("eq", ["sector", screen_sector_name]), EQ("gt", ["intradayprice", u["min_price"]]),
                       EQ("gt", ["avgdailyvol3m", u["min_avg_volume_3m"]])])
    rows, offset = [], 0
    while len(rows) < want:
        page = retry(lambda offset=offset: yf.screen(query, offset=offset, size=min(250, want - len(rows)),
                                                     sortField="intradaymarketcap", sortAsc=False),
                     tries=design.FETCH["retries"], backoff_s=design.FETCH["backoff_s"])
        quotes = page.get("quotes") or []
        if not quotes:
            break
        rows.extend(quotes)
        offset += len(quotes)
        if offset >= int(page.get("total") or 0):
            break
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    keep = {"symbol": "symbol", "shortName": "short_name", "longName": "long_name", "marketCap": "market_cap",
            "regularMarketPrice": "price", "averageDailyVolume3Month": "avg_volume_3m", "fullExchangeName": "exchange",
            "quoteType": "quote_type"}
    frame = frame.reindex(columns=list(keep)).rename(columns=keep)
    frame["screen_sector"] = screen_sector_name
    return frame


def ticker_info(design, symbols: list[str]) -> pd.DataFrame:
    """Sector / industry classification per symbol from ``Ticker.info`` (current snapshot, NOT point-in-time)."""
    import yfinance as yf
    fields = ("sector", "sectorKey", "industry", "industryKey", "longName", "marketCap", "quoteType", "exchange")

    def one(symbol: str) -> dict:
        try:
            info = retry(lambda: yf.Ticker(symbol).info, tries=design.FETCH["retries"], backoff_s=design.FETCH["backoff_s"])
            return {"symbol": symbol, **{k: info.get(k) for k in fields}, "info_error": None}
        except Exception as exc:
            return {"symbol": symbol, "info_error": f"{type(exc).__name__}: {str(exc)[:160]}"}

    # Yahoo rate-limits bursts: later passes re-ask only the failures, slower and with fewer workers.
    done: dict[str, dict] = {}
    pending, workers = list(symbols), design.FETCH["workers"]
    for _pass in range(4):
        with ThreadPoolExecutor(workers) as pool:
            for row in pool.map(one, pending):
                done[row["symbol"]] = row
        pending = [s for s, row in done.items() if row["info_error"]]
        if not pending:
            break
        workers, _ = max(1, workers // 2), time.sleep(20 * (_pass + 1))
    return pd.DataFrame([done[s] for s in symbols])


_CLASS = re.compile(r"\b(class|series)\s+[a-z]\b|\b(common|ordinary)\s+(stock|shares)\b|\b(inc|corp|corporation|plc|ltd|co|company|holdings|incorporated|the)\b\.?|[^a-z0-9 ]")


def company_key(name: str | None) -> str:
    text = name.lower() if isinstance(name, str) else ""
    return re.sub(r"\s+", " ", _CLASS.sub(" ", text)).strip()


def dedupe_share_classes(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the most liquid line per company name; return (kept, dropped with the kept sibling)."""
    work = frame.assign(_ck=frame["long_name"].fillna(frame["short_name"]).map(company_key))
    work = work.sort_values(["_ck", "avg_volume_3m"], ascending=[True, False])
    dup = work.duplicated("_ck", keep="first") & work["_ck"].ne("")
    kept = work.loc[~dup].drop(columns="_ck")
    first = work.loc[~dup].set_index("_ck")["symbol"]
    dropped = work.loc[dup].assign(kept_symbol=lambda f: f["_ck"].map(first)).drop(columns="_ck")
    return kept.reset_index(drop=True), dropped.reset_index(drop=True)


def build_universe(design) -> dict[str, pd.DataFrame]:
    """Screen every sector, classify by industry, dedupe share classes, record each exclusion with its reason."""
    u = design.UNIVERSE
    taxonomy = sector_industries(design)
    screened = pd.concat([screen_sector(design, screen, int(u["per_sector"] * 1.4)) for _e, (_n, _k, screen)
                          in design.SECTOR_ETFS.items()], ignore_index=True)
    screened = screened[screened["quote_type"].eq("EQUITY")].drop_duplicates("symbol")
    info = ticker_info(design, screened["symbol"].tolist())
    merged = screened.merge(info.drop(columns=["longName", "marketCap", "quoteType", "exchange"], errors="ignore"),
                            on="symbol", how="left")
    excluded = []

    def drop(mask: pd.Series, reason: str) -> None:
        if mask.any():
            excluded.append(merged.loc[mask, ["symbol", "short_name"]].assign(reason=reason))

    drop(merged["industryKey"].isna() | merged["sectorKey"].isna(), "classification missing from Yahoo info")
    merged = merged.loc[merged["industryKey"].notna() & merged["sectorKey"].notna()]
    wrong = merged["sectorKey"] != merged["screen_sector"].map({v[2]: v[1] for v in design.SECTOR_ETFS.values()})
    drop(wrong, "info sectorKey disagrees with the screener sector")
    merged = merged.loc[~wrong]
    kept, dup = dedupe_share_classes(merged)
    if u["dedupe_share_classes"] and len(dup):
        excluded.append(dup[["symbol", "short_name"]].assign(reason="duplicate share class of " + dup["kept_symbol"]))
        merged = kept
    merged = (merged.sort_values(["screen_sector", "market_cap"], ascending=[True, False])
              .groupby("screen_sector", sort=False).head(u["per_sector"]).reset_index(drop=True))
    cut = pd.concat(list(excluded), ignore_index=True) if excluded else pd.DataFrame(columns=["symbol", "short_name", "reason"])
    return {"taxonomy": taxonomy, "universe": merged, "excluded": cut, "info_errors": info[info["info_error"].notna()]}


# --------------------------------------------------------------------------------------------- throttled fetch
@dataclass
class FetchReport:
    ok: dict = field(default_factory=dict)
    failed: dict = field(default_factory=dict)


def fetch_all(design, symbols: list[str], root: Path, *, end: str, start: str | None = None,
              refresh: bool = False) -> FetchReport:
    """Download missing symbols into the snapshot store. Already-pinned symbols are reused unless ``refresh``."""
    root = Path(root)
    store = SnapshotStore(root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    cache_dir = root / "vendor-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    report = FetchReport()
    todo = [s for s in dict.fromkeys(symbols) if refresh or s not in manifest]
    report.ok.update({s: manifest[s] for s in symbols if s in manifest and s not in todo})
    F = design.FETCH

    def one(symbol: str):
        time.sleep(F["pause_s"])
        bars, actions, receipt = retry(lambda: fetch_yfinance(symbol, start or design.START, end, cache_dir=cache_dir),
                                       tries=F["retries"], backoff_s=F["backoff_s"])
        with _LOCK:
            store.save(bars, actions, receipt)
        return symbol, {"sha256": receipt.sha256, "rows": receipt.rows, "first_bar": receipt.first_bar,
                        "last_bar": receipt.last_bar, "fetched_at": receipt.fetched_at,
                        "price_basis": receipt.price_basis, "splits_since_start": receipt.splits_since_start,
                        "dividends_in_window": receipt.dividends_in_window, "end_requested": end}

    with ThreadPoolExecutor(F["workers"]) as pool:
        futures = {pool.submit(one, s): s for s in todo}
        for fut in as_completed(futures):
            symbol = futures[fut]
            try:
                _s, entry = fut.result()
                manifest[symbol] = entry
                report.ok[symbol] = entry
            except Exception as exc:
                report.failed[symbol] = f"{type(exc).__name__}: {str(exc)[:200]}"
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return report


# --------------------------------------------------------------------------------------------- loading and quality
def is_partial_last_bar(receipt_fetched_at: str, last_bar: pd.Timestamp) -> bool:
    """A daily bar dated the fetch day and fetched before 16:15 New York time is an unfinished session."""
    fetched = datetime.fromisoformat(receipt_fetched_at).astimezone(NY)
    return last_bar.date() == fetched.date() and (fetched.hour, fetched.minute) < (16, 15)


_SPEC = DataQualitySpec(duplicate_policy="DROP_EXACT", ohlc_policy="QUARANTINE", stale_run_bars=5, spike_sigma=None)


def quality(symbol: str, bars: pd.DataFrame, kind: str = "equity") -> tuple[pd.DataFrame, dict]:
    """Core declared quality checks plus the abnormal-jump / zero-volume / coverage facts the notebook reports."""
    inst = InstrumentSpec(instrument_id=symbol, kind=kind, currency="USD", tick_size=0.01, session_calendar="XNYS")
    clean, report = run_quality_checks(bars, _SPEC, inst)
    close = clean["Close"]
    ret = np.log(close).diff()
    gaps = clean.index.to_series().diff().dt.days
    return clean, {
        "symbol": symbol, "rows": len(clean), "first": clean.index[0], "last": clean.index[-1],
        "reject": report.has_reject, "quarantined": len(report.quarantined), "repairs": len(report.repairs),
        "flagged": ";".join(c.name for c in report.checks if c.outcome in ("FLAG", "REJECT")),
        "max_abs_log_ret": float(ret.abs().max()), "jumps_gt_25pct": int((ret.abs() > np.log(1.25)).sum()),
        "zero_volume_share": float((clean["Volume"] <= 0).mean()), "max_calendar_gap_days": int(gaps.max() or 0),
        "stale_close_runs_ge5": int((close.diff().eq(0).rolling(5).sum() >= 5).sum()),
    }


@dataclass
class Panel:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    dollar_volume: pd.DataFrame        # unadjusted Close x Volume: a liquidity measure, not a return input
    quality: pd.DataFrame
    receipts: pd.DataFrame
    dropped: pd.DataFrame
    actions_sha: dict
    last_complete: pd.Timestamp


def load_panel(design, root: Path, symbols: list[str], *, last_bar: str | None = None, kind: dict | None = None) -> Panel:
    """Load snapshots, run quality gates, total-return adjust and align on one common session calendar (no fills)."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    store = SnapshotStore(root)
    cols = {k: {} for k in ("open", "high", "low", "close", "volume", "dollar_volume")}
    qrows, rrows, drops, actions_sha = [], [], [], {}
    for symbol in symbols:
        entry = manifest.get(symbol)
        if entry is None:
            drops.append({"symbol": symbol, "reason": "not fetched"})
            continue
        bars, actions, receipt = store.load(entry["sha256"])
        if is_partial_last_bar(receipt.fetched_at, bars.index[-1]):
            bars, actions = bars.iloc[:-1], actions
        if last_bar:
            bars = bars.loc[:last_bar]
        clean, q = quality(symbol, bars, (kind or {}).get(symbol, "equity"))
        qrows.append(q)
        rrows.append({"symbol": symbol, **{k: entry[k] for k in ("sha256", "rows", "first_bar", "last_bar", "fetched_at",
                                                                 "price_basis", "splits_since_start", "dividends_in_window")}})
        if q["reject"] or len(clean) < design.UNIVERSE["min_history_sessions"] or q["max_abs_log_ret"] > np.log(2.5):
            why = ("core quality REJECT" if q["reject"] else
                   f"history {len(clean)} < {design.UNIVERSE['min_history_sessions']}" if len(clean) < design.UNIVERSE["min_history_sessions"]
                   else f"abnormal single-day move {np.expm1(q['max_abs_log_ret']):.0%} (possible unadjusted split or bad print)")
            drops.append({"symbol": symbol, "reason": why})
            continue
        actions_sha[symbol] = hashlib.sha256((store.root / entry["sha256"] / "actions.csv").read_bytes()).hexdigest()
        adj = total_return_adjust(clean, actions)
        cols["open"][symbol], cols["high"][symbol] = adj["Open"], adj["High"]
        cols["low"][symbol], cols["close"][symbol] = adj["Low"], adj["Close"]
        cols["volume"][symbol] = clean["Volume"]
        cols["dollar_volume"][symbol] = clean["Close"] * clean["Volume"]
    frames = {k: pd.DataFrame(v).sort_index() for k, v in cols.items()}
    calendar = frames["close"][design.MARKET].dropna().index          # SPY defines the session calendar
    frames = {k: f.reindex(calendar) for k, f in frames.items()}      # a missing session stays NaN (DATA_GAP), never filled
    return Panel(**frames, quality=pd.DataFrame(qrows), receipts=pd.DataFrame(rrows), dropped=pd.DataFrame(drops),
                 actions_sha=actions_sha, last_complete=calendar[-1])


def load_series(root: Path, symbol: str, column: str = "Close") -> pd.Series:
    """One column of a pinned snapshot (e.g. ^VIX Close), dropping a bar fetched before its session finished."""
    root = Path(root)
    entry = json.loads((root / "manifest.json").read_text())[symbol]
    bars, _actions, receipt = SnapshotStore(root).load(entry["sha256"])
    if is_partial_last_bar(receipt.fetched_at, bars.index[-1]):
        bars = bars.iloc[:-1]
    return bars[column]

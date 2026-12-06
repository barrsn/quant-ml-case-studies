"""Data acquisition (Polars RTH 15m/60m/1D loader) and synthetic positive/negative controls."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import polars as pl
from studies.portfolio_multimodal_setup.config import DATA_PACK_RAW, StudyConfig

from algosoa.contracts.specs import DataQualitySpec, InstrumentSpec
from algosoa.data.validate import run_quality_checks

# Source raw CSV files in var/market-data/pack-dc8c31b77f46/raw/ (EXPOSED development history)
RAW_FILE_MAP: dict[str, tuple[str, int]] = {
    "SPY": ("SPY_1min_5y.csv", 1),
    "QQQ": ("QQQ_3min_10y.csv", 3),
    "TSLA": ("TSLA_1min_10y.csv", 1),
    "META": ("META_5min_10y.csv", 5),
    "PLTR": ("PLTR_5min_5y.csv", 5),
}
BTC_FILE = ("BTCUSD_5min_5y.csv", 5)
VIX_FILE = "vix_daily.csv"


@dataclass
class AssetDataset:
    """Loaded causal 15m, 60m, and 1D bars plus metadata and exposure status."""

    symbol: str
    bars_15m: pd.DataFrame
    bars_60m: pd.DataFrame
    bars_1d: pd.DataFrame
    exposure_status: str
    source_file: str
    source_sha256_prefix: str
    quality_ok: bool
    n_raw_rows: int
    n_15m_rows: int
    cost_bps_per_side: float
    spread_bps: float
    slippage_bps: float


def _file_sha256_prefix(path: Path, n_chars: int = 12) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:n_chars]


def _polars_resample_ohlcv(
    df_pl: pl.DataFrame,
    *,
    source_minutes: int,
    bucket_minutes: int,
    rth_only: bool,
    min_fill: float = 0.75,
) -> pd.DataFrame:
    """Causally resample close-labeled UTC bars to bucket-open UTC OHLCV using Polars."""
    # Source bars carry their CLOSE timestamp (UTC). Shift back by source_minutes to get bar OPEN.
    df = df_pl.with_columns(
        (pl.col("ts_utc") - pl.duration(minutes=source_minutes)).alias("open_utc")
    )

    if rth_only:
        df = df.with_columns(
            pl.col("open_utc").dt.convert_time_zone("America/New_York").alias("open_ny"),
            pl.col("ts_utc").dt.convert_time_zone("America/New_York").alias("close_ny"),
        )
        df = df.with_columns(
            (pl.col("open_ny").dt.hour().cast(pl.Int32) * 60 + pl.col("open_ny").dt.minute().cast(pl.Int32)).alias("open_min"),
            (pl.col("close_ny").dt.hour().cast(pl.Int32) * 60 + pl.col("close_ny").dt.minute().cast(pl.Int32)).alias("close_min"),
            pl.col("open_ny").dt.date().alias("session_date"),
        )
        df = df.filter(
            (pl.col("open_min") >= 570)
            & (pl.col("close_min") <= 960)
            & (pl.col("close_ny").dt.date() == pl.col("open_ny").dt.date())
        )
        df = df.with_columns(
            ((pl.col("open_min") - 570) // bucket_minutes).cast(pl.Int32).alias("bucket_id")
        )
        agg = (
            df.sort("open_utc")
            .group_by(["session_date", "bucket_id"], maintain_order=True)
            .agg(
                pl.col("open_utc").first().alias("bar_open_utc"),
                pl.col("open").first().cast(pl.Float64).alias("Open"),
                pl.col("high").max().cast(pl.Float64).alias("High"),
                pl.col("low").min().cast(pl.Float64).alias("Low"),
                pl.col("close").last().cast(pl.Float64).alias("Close"),
                pl.col("volume").sum().cast(pl.Float64).alias("Volume"),
                pl.col("up_vol").sum().cast(pl.Float64).alias("UpVolume"),
                pl.col("down_vol").sum().cast(pl.Float64).alias("DownVolume"),
                pl.len().alias("n_src"),
            )
        )
        # Compute expected number of source bars in this RTH bucket (handling 15:30-16:00 half-hour for 60m)
        agg = agg.with_columns(
            pl.min_horizontal(
                pl.lit(bucket_minutes),
                pl.lit(390) - pl.col("bucket_id") * bucket_minutes,
            ).alias("span_min")
        ).with_columns(
            (pl.col("span_min") // source_minutes).cast(pl.Float64).alias("expected_src")
        )
        agg = agg.filter(
            (pl.col("expected_src") > 0)
            & ((pl.col("n_src") / pl.col("expected_src")) >= min_fill)
            & (pl.col("High") >= pl.col("Low"))
            & (pl.col("Close") > 0)
        )
        # Snap bar_open_utc cleanly to the NY bucket boundary converted to UTC
        agg = agg.with_columns(
            (
                pl.col("session_date").cast(pl.Datetime("us")).dt.replace_time_zone("America/New_York")
                + pl.duration(minutes=570)
                + pl.duration(minutes=bucket_minutes) * pl.col("bucket_id")
            )
            .dt.convert_time_zone("UTC")
            .alias("bar_open_utc"),
            pl.col("session_date").cast(pl.Utf8).alias("session"),
        ).sort("bar_open_utc")
    else:
        # 24/7 crypto resampling on UTC intervals
        dur = f"{bucket_minutes}m"
        agg = (
            df.sort("open_utc")
            .group_by_dynamic("open_utc", every=dur, closed="left", label="left")
            .agg(
                pl.col("open").first().cast(pl.Float64).alias("Open"),
                pl.col("high").max().cast(pl.Float64).alias("High"),
                pl.col("low").min().cast(pl.Float64).alias("Low"),
                pl.col("close").last().cast(pl.Float64).alias("Close"),
                pl.col("volume").sum().cast(pl.Float64).alias("Volume"),
                pl.col("up_vol").sum().cast(pl.Float64).alias("UpVolume"),
                pl.col("down_vol").sum().cast(pl.Float64).alias("DownVolume"),
                pl.len().alias("n_src"),
            )
            .rename({"open_utc": "bar_open_utc"})
        )
        expected = max(1, bucket_minutes // source_minutes)
        agg = agg.filter(
            (pl.col("n_src") >= max(1, int(expected * min_fill)))
            & (pl.col("High") >= pl.col("Low"))
            & (pl.col("Close") > 0)
        )
        agg = agg.with_columns(
            pl.col("bar_open_utc").dt.date().cast(pl.Utf8).alias("session")
        ).sort("bar_open_utc")

    pdf = agg.select(
        ["bar_open_utc", "Open", "High", "Low", "Close", "Volume", "UpVolume", "DownVolume", "session"]
    ).to_pandas()
    idx = pd.DatetimeIndex(pdf.pop("bar_open_utc"))
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    pdf.index = idx
    pdf.index.name = "timestamp"
    # Ensure exact OHLC envelope invariants
    pdf["High"] = np.maximum(pdf["High"], np.maximum(pdf["Open"], pdf["Close"]))
    pdf["Low"] = np.minimum(pdf["Low"], np.minimum(pdf["Open"], pdf["Close"]))
    # Explicit causal availability timestamp: bar close time
    pdf["available_at"] = pdf.index + pd.Timedelta(minutes=bucket_minutes)
    return pdf


def _build_daily_from_15m(bars_15m: pd.DataFrame) -> pd.DataFrame:
    """Build causal daily bars from RTH 15m bars; available_at is last 15m bar close of that session."""
    df = bars_15m.copy()
    g = df.groupby("session", sort=True)
    daily = g.agg(
        Open=("Open", "first"),
        High=("High", "max"),
        Low=("Low", "min"),
        Close=("Close", "last"),
        Volume=("Volume", "sum"),
        available_at=("available_at", "max"),
    )
    daily.index = pd.to_datetime(daily.index).tz_localize("UTC")
    daily.index.name = "session_date"
    return daily


def load_fdata_asset(
    symbol: str,
    csv_path: Path,
    source_minutes: int,
    *,
    rth_only: bool = True,
    cost_bps_per_side: float = 0.5,
    spread_bps: float = 2.0,
    slippage_bps: float = 1.0,
) -> AssetDataset:
    """Load an FDATA CSV with Polars, deduplicate identical timestamps, resample to 15m/60m/1D, and audit quality."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing real data file: {csv_path}")

    raw_pl = pl.read_csv(
        csv_path,
        columns=["open", "high", "low", "close", "TimeStamp", "volume", "DownVolume"],
        infer_schema_length=2000,
    )
    n_raw = raw_pl.height
    raw_pl = (
        raw_pl.with_columns(
            pl.col("TimeStamp")
            .str.slice(0, 19)
            .str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC")
            .alias("ts_utc"),
            pl.col("volume").cast(pl.Float64).alias("volume"),
            pl.col("DownVolume").cast(pl.Float64).fill_null(0.0).alias("down_vol"),
        )
        .with_columns(
            (pl.col("volume") - pl.col("down_vol")).clip(lower_bound=0.0).alias("up_vol")
        )
        .unique(subset=["ts_utc"], keep="first")
        .sort("ts_utc")
    )

    bars_15m = _polars_resample_ohlcv(
        raw_pl, source_minutes=source_minutes, bucket_minutes=15, rth_only=rth_only, min_fill=0.75
    )
    bars_60m = _polars_resample_ohlcv(
        raw_pl, source_minutes=source_minutes, bucket_minutes=60, rth_only=rth_only, min_fill=0.75
    )
    bars_1d = _build_daily_from_15m(bars_15m)

    # Validate bars_15m using CORE DataQualitySpec
    qspec = DataQualitySpec(
        duplicate_policy="REJECT",
        ohlc_policy="REJECT",
        missing_bar_policy="FLAG",
        session_policy="FLAG",
        max_flag_share=0.25,
    )
    inst = InstrumentSpec(
        instrument_id=symbol,
        kind="crypto" if not rth_only else ("etf" if symbol in ("SPY", "QQQ") else "equity"),
        currency="USD",
        tick_size=0.01,
        session_calendar="24/7" if not rth_only else "XNYS",
    )
    _, qreport = run_quality_checks(bars_15m[["Open", "High", "Low", "Close", "Volume"]], qspec, inst)
    quality_ok = not qreport.has_reject

    return AssetDataset(
        symbol=symbol,
        bars_15m=bars_15m,
        bars_60m=bars_60m,
        bars_1d=bars_1d,
        exposure_status="EXPOSED_DEVELOPMENT_AND_OOS_EXPLORATORY",
        source_file=csv_path.name,
        source_sha256_prefix=_file_sha256_prefix(csv_path),
        quality_ok=quality_ok,
        n_raw_rows=n_raw,
        n_15m_rows=len(bars_15m),
        cost_bps_per_side=cost_bps_per_side,
        spread_bps=spread_bps,
        slippage_bps=slippage_bps,
    )


def load_vix_daily(raw_dir: Path = DATA_PACK_RAW) -> pd.DataFrame:
    """Load daily VIX with explicit causal availability (prior session close -> next day RTH open)."""
    path = raw_dir / VIX_FILE
    if not path.exists():
        raise FileNotFoundError(f"Missing VIX file: {path}")
    vdf = pl.read_csv(path).sort("date").to_pandas()
    idx = pd.to_datetime(vdf["date"]).dt.tz_localize("UTC")
    out = pd.DataFrame(
        {
            "vix_close": vdf["close"].astype(float).to_numpy(),
            "vix_high": vdf["high"].astype(float).to_numpy(),
            "vix_low": vdf["low"].astype(float).to_numpy(),
        },
        index=idx,
    )
    # Prior-day VIX close becomes available at 21:00 UTC (16:00 ET close + buffer) of its own session date
    out["available_at"] = out.index + pd.Timedelta(hours=21)
    return out


def generate_synthetic_multimodal_market(
    kind: Literal["positive", "negative"],
    *,
    n_bars: int = 8000,
    seed: int = 42,
    symbol: str = "SYNTH_POS",
) -> AssetDataset:
    """Generate causal 15m OHLCV bars for multimodal positive/negative controls.

    In ``positive`` mode, a genuine 3-way causal alignment (visual rejection/compression,
    temporal contraction-then-volume-expansion trajectory, and HTF trend+VWAP context)
    drives strong post-entry drift so 4R/5R targets hit well above chance. Noise setups
    (where only 1 or 2 conditions align) do not get forward drift.
    In ``negative`` mode, forward returns are pure zero-edge noise (null control).
    """
    rng = np.random.default_rng(seed)
    # Build RTH 15m calendar (26 bars per weekday session starting 2020-01-02)
    n_sessions = int(np.ceil(n_bars / 26)) + 2
    dates = pd.bdate_range("2020-01-02", periods=n_sessions, tz="America/New_York")
    stamps_ny = []
    sess_labels = []
    for d in dates:
        s_str = d.strftime("%Y-%m-%d")
        for b in range(26):
            stamps_ny.append(d + pd.Timedelta(hours=9, minutes=30 + 15 * b))
            sess_labels.append(s_str)
            if len(stamps_ny) >= n_bars:
                break
        if len(stamps_ny) >= n_bars:
            break

    idx = pd.DatetimeIndex(stamps_ny).tz_convert("UTC")
    sess_arr = np.array(sess_labels[:n_bars])

    # Latent persistent HTF trend regime (+1 or -1) switching smoothly every ~200-380 bars
    regime = np.ones(n_bars, dtype=np.float64)
    cur = 1.0
    t = 0
    while t < n_bars:
        span = int(rng.integers(200, 380))
        regime[t : min(n_bars, t + span)] = cur
        cur = -cur
        t += span

    if kind == "negative":
        # Pure i.i.d. constant-volatility zero-drift geometric random walk (true null control)
        sigma = np.full(n_bars, 0.0022, dtype=np.float64)
    else:
        vol_phase = np.sin(np.linspace(0, 18.0 * np.pi, n_bars))
        sigma = 0.0020 * (1.0 + 0.30 * vol_phase)

    open_p = np.zeros(n_bars, dtype=np.float64)
    high_p = np.zeros(n_bars, dtype=np.float64)
    low_p = np.zeros(n_bars, dtype=np.float64)
    close_p = np.zeros(n_bars, dtype=np.float64)
    volume = np.zeros(n_bars, dtype=np.float64)

    # Scheduled forward drift buffer (strictly caused by bar <= t, applied to bars t+1 .. t+k)
    fwd_drift = np.zeros(n_bars, dtype=np.float64)
    price = 100.0

    # Candidate plant points spaced >= 28 bars apart for rich positive/decoy setup coverage (positive mode only)
    plant_sites = set(range(80, n_bars - 60, 28)) if kind == "positive" else set()

    # Strictly-causal forward loop: decide setup archetype at plant_start = s - 14
    plant_starts = {s - 14: s for s in plant_sites if s - 14 >= 60}
    vol_base = 1_000_000.0
    i = 0
    active_pre = None  # (target_bar, direction, m_seq, m_vis, is_true)
    while i < n_bars:
        if i in plant_starts:
            s_bar = plant_starts[i]
            htf_dir = float(regime[i])
            r_draw = rng.random()
            if r_draw < 0.42:
                # True 3-way multimodal signal (HTF aligned + seq buildup + crisp visual geometry)
                d = htf_dir
                active_pre = (s_bar, d, True, True, True)
            elif r_draw < 0.76:
                # Decoy A: identical seq + visual + volume, counter-HTF regime (pure nonlinear interaction!)
                d = -htf_dir
                active_pre = (s_bar, d, True, True, False)
            elif r_draw < 0.88:
                # Decoy B: HTF aligned + visual, NO compression/volume ramp
                d = htf_dir
                active_pre = (s_bar, d, False, True, False)
            else:
                # Decoy C: HTF aligned + seq + volume, poor/reversed visual candle
                d = htf_dir
                active_pre = (s_bar, d, True, False, False)

        # Determine bar parameters strictly from state at/before i
        loc_sig = sigma[i]
        # Clean HTF drift in background so 60m/1D EMA trends match `regime[i]`
        drift = (0.00036 * regime[i] if kind == "positive" else 0.0) + fwd_drift[i]
        v_mult = float(np.exp(rng.normal(0.0, 0.30)))

        if active_pre is not None:
            target_s, d, m_seq, m_vis, is_true = active_pre
            rem = target_s - i
            if 4 <= rem <= 13:
                if m_seq:
                    # Progressive ATR contraction & rising volume accumulation
                    loc_sig *= 0.36
                    v_mult *= 0.75 + 0.16 * (14 - rem)
                    drift = -0.00018 * d
                else:
                    loc_sig *= 1.45
                    v_mult *= 0.55
            elif 1 <= rem <= 3:
                # Tight 3-bar visual coil (m_vis) vs wide noisy chop
                if m_vis:
                    loc_sig *= 0.25
                    v_mult *= 1.35 if m_seq else 0.70
                    drift = 0.0
                else:
                    loc_sig *= 1.65
                    v_mult *= 0.80
            elif rem == 0:
                # Trigger bar at target_s
                if m_vis:
                    # Strong rejection wick + crisp directional breakout body (clear in 48x48 chart)
                    o = price
                    wick = 0.0085 * (1.0 + 0.2 * rng.random())
                    body = 0.0068 * (1.0 + 0.2 * rng.random())
                    c = o * (1.0 + d * body)
                    if d > 0:
                        lo = min(o, c) * (1.0 - wick)
                        hi = max(o, c) * (1.0 + 0.0005)
                    else:
                        hi = max(o, c) * (1.0 + wick)
                        lo = min(o, c) * (1.0 - 0.0005)
                    open_p[i], high_p[i], low_p[i], close_p[i] = o, hi, lo, c
                    volume[i] = vol_base * (3.0 if m_seq else 1.1)
                    price = c
                else:
                    # Sloppy opposing candle at trigger bar (visual decoy) with identical volume
                    o = price
                    c = o * (1.0 - d * 0.0045)
                    hi = max(o, c) * 1.0055
                    lo = min(o, c) * 0.9945
                    open_p[i], high_p[i], low_p[i], close_p[i] = o, hi, lo, c
                    volume[i] = vol_base * (3.0 if m_seq else 1.1)
                    price = c

                # Schedule forward bars [i+1 .. i+42] strictly in the future
                if kind == "positive":
                    if is_true:
                        # Strong persistent 5R+ move with low adverse excursion
                        end_k = min(n_bars, i + 42)
                        fwd_drift[i + 1 : end_k] += d * 0.0022
                    else:
                        # Mean-reverting whip that tends to stop out
                        end_k = min(n_bars, i + 18)
                        fwd_drift[i + 1 : end_k] -= d * 0.0012
                active_pre = None
                i += 1
                continue

        # Standard bar evolution
        gap = rng.normal(0.0, loc_sig * 0.20)
        o = price * (1.0 + gap)
        ret = drift + rng.normal(0.0, loc_sig)
        c = o * (1.0 + ret)
        spread = abs(rng.normal(0.0, loc_sig * 0.85)) + 0.0004
        hi = max(o, c) * (1.0 + spread * rng.uniform(0.3, 1.0))
        lo = min(o, c) * (1.0 - spread * rng.uniform(0.3, 1.0))
        open_p[i], high_p[i], low_p[i], close_p[i] = o, hi, lo, c
        volume[i] = vol_base * v_mult
        price = c
        i += 1

    # Add synthetic UpVolume/DownVolume consistent with candle direction + noise
    bull_frac = np.clip(0.5 + 0.35 * np.tanh((close_p - open_p) / (np.maximum(high_p - low_p, 1e-8))), 0.1, 0.9)
    up_vol = volume * bull_frac
    down_vol = volume - up_vol

    bars_15m = pd.DataFrame(
        {
            "Open": open_p,
            "High": high_p,
            "Low": low_p,
            "Close": close_p,
            "Volume": volume,
            "UpVolume": up_vol,
            "DownVolume": down_vol,
            "session": sess_arr,
            "available_at": idx + pd.Timedelta(minutes=15),
        },
        index=idx,
    )
    bars_15m.index.name = "timestamp"

    # Causal 60m & 1D resamples using Polars
    close_utc_us = (
        (idx + pd.Timedelta(minutes=15))
        .tz_convert("UTC")
        .tz_localize(None)
        .to_numpy()
        .astype("datetime64[us]")
    )
    tmp_pl = pl.DataFrame(
        {
            "ts_utc": pl.Series("ts_utc", close_utc_us, dtype=pl.Datetime("us", "UTC")),
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "close": close_p,
            "volume": volume,
            "up_vol": up_vol,
            "down_vol": down_vol,
        }
    )
    bars_60m = _polars_resample_ohlcv(tmp_pl, source_minutes=15, bucket_minutes=60, rth_only=True, min_fill=0.75)
    bars_1d = _build_daily_from_15m(bars_15m)

    return AssetDataset(
        symbol=symbol,
        bars_15m=bars_15m,
        bars_60m=bars_60m,
        bars_1d=bars_1d,
        exposure_status=f"SYNTHETIC_{kind.upper()}_CONTROL",
        source_file=f"synthetic_{kind}_seed{seed}",
        source_sha256_prefix=f"synth_{kind}_{seed}",
        quality_ok=True,
        n_raw_rows=n_bars,
        n_15m_rows=len(bars_15m),
        cost_bps_per_side=0.5,
        spread_bps=2.0,
        slippage_bps=1.0,
    )


def load_all_datasets(cfg: StudyConfig, *, raw_dir: Path = DATA_PACK_RAW) -> dict[str, Any]:
    """Load real datasets (in gpu_full mode) + synthetic positive & negative controls."""
    n_synth = 6500 if cfg.mode == "smoke" else 13000
    synth_pos = generate_synthetic_multimodal_market("positive", n_bars=n_synth, seed=cfg.seed, symbol="SYNTH_POS")
    synth_neg = generate_synthetic_multimodal_market("negative", n_bars=n_synth, seed=cfg.seed + 1, symbol="SYNTH_NEG")

    real_assets: dict[str, AssetDataset] = {}
    vix_df: pd.DataFrame | None = None
    if cfg.mode == "gpu_full":
        for sym in cfg.equity_symbols:
            fname, src_min = RAW_FILE_MAP[sym]
            real_assets[sym] = load_fdata_asset(
                sym,
                raw_dir / fname,
                src_min,
                rth_only=True,
                cost_bps_per_side=cfg.fee_bps_per_side,
                spread_bps=cfg.spread_bps,
                slippage_bps=cfg.slippage_bps_per_market_fill,
            )
        btc_name, btc_min = BTC_FILE
        real_assets[cfg.zero_shot_symbol] = load_fdata_asset(
            cfg.zero_shot_symbol,
            raw_dir / btc_name,
            btc_min,
            rth_only=False,
            cost_bps_per_side=cfg.btc_fee_bps_per_side,
            spread_bps=cfg.btc_spread_bps,
            slippage_bps=cfg.btc_slippage_bps,
        )
        vix_df = load_vix_daily(raw_dir)

    return {
        "synth_pos": synth_pos,
        "synth_neg": synth_neg,
        "real_assets": real_assets,
        "vix_daily": vix_df,
    }

"""CORE-024 market_radar_001: frozen design (written 2026-10-19 before any forward-outcome statistic was computed).

Two tracks, never mixed:

* Track A - current market intelligence. Descriptive as-of rankings of sectors, industries and stocks and a
  rule-based opportunity table. A ranking is NOT validated alpha and an opportunity score is NOT a probability.
* Track B - predictive research. The detector definitions below and the sector-rotation baselines B0 / B1 are fixed
  here, before outcomes. They are tested on the development window only (<= DEV_END), with discovery / validation
  halves, next-open execution, costs, date-block bootstrap, Holm and a counted trial ledger.

Every number a rule uses lives in this file (central CONFIG); nothing is tuned after reading an outcome.
"""
from __future__ import annotations

STUDY_ID = "market_radar_001"
TASK = "CORE-024"
ROOT_SEED = 20261019
DATA_ROOT = "var/market-data/yf-radar-001"
EXPOSURE_LEDGER = "var/exposure.jsonl"
OUTPUT_ROOT = "var/market-radar-001"

# --------------------------------------------------------------------------------------------- data window
START = "2010-01-01"
#: Windows (closed intervals, UTC dates). DEV_END is shared with CORE-021 / CORE-023 so the exposure registry lines up.
DEV_END = "2024-09-30"
DISCOVERY_END = "2019-12-31"                 # discovery <= 2019-12-31 < validation <= DEV_END
POST_DEV_NOTE = ("2024-10-01 .. last bar: NOT a holdout. Track A reads it, SPY/QQQ/IWM/^VIX were read through 2026-09 by "
                 "earlier studies, and CORE-021 reserved it LOCKED_OOS for 16 ETFs. Frozen definitions are reported on it "
                 "once as EXPOSED_DESCRIPTIVE; nothing is selected or tuned on it.")

# --------------------------------------------------------------------------------------------- instruments
BENCHMARKS = ("SPY", "QQQ", "IWM", "DIA", "RSP", "MDY", "IJR")
CONTEXT = ("TLT", "IEF", "HYG", "LQD", "UUP", "GLD", "USO", "VIXY")
VIX = "^VIX"                                 # an index level: label its limits, never trade or size on it
SECTOR_ETFS = {                              # etf -> (display name, yfinance sectorKey, Yahoo screener sector)
    "XLK": ("Technology", "technology", "Technology"),
    "XLF": ("Financials", "financial-services", "Financial Services"),
    "XLV": ("Healthcare", "healthcare", "Healthcare"),
    "XLY": ("Consumer Discretionary", "consumer-cyclical", "Consumer Cyclical"),
    "XLP": ("Consumer Staples", "consumer-defensive", "Consumer Defensive"),
    "XLI": ("Industrials", "industrials", "Industrials"),
    "XLE": ("Energy", "energy", "Energy"),
    "XLB": ("Materials", "basic-materials", "Basic Materials"),
    "XLU": ("Utilities", "utilities", "Utilities"),
    "XLRE": ("Real Estate", "real-estate", "Real Estate"),
    "XLC": ("Communication Services", "communication-services", "Communication Services"),
}
#: The registered nine-sector universe of the earlier momentum work; XLRE (2015-10) and XLC (2018-06) joined later.
NINE_SECTORS = ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY")
MARKET = "SPY"

# --------------------------------------------------------------------------------------------- stock universe
UNIVERSE = {
    "min_price": 5.0, "min_avg_volume_3m": 1_000_000, "exchanges": ("NMS", "NYQ"), "region": "us",
    "per_sector": 60,                         # top by market cap among liquid names; breadth per industry stays thin
    "min_history_sessions": 504,              # >= 2 years of bars to enter any stock ranking
    "min_industry_constituents": 4,           # an industry ranking needs this many stocks with data on the date
    "min_industry_coverage": 0.80,            # ... and this share of its members' history over the lookback
    "dedupe_share_classes": True,             # keep the most liquid line of a company (GOOG / GOOGL, BRK-A / BRK-B)
}
FETCH = {"workers": 6, "retries": 4, "backoff_s": 2.0, "pause_s": 0.15}

# --------------------------------------------------------------------------------------------- analytics
HORIZONS = (5, 10, 21, 63, 126, 252)         # trading-day return horizons for relative strength
FORWARD = (5, 10, 21, 63)                    # trading-day forward horizons for Track B outcomes
SMA = (20, 50, 100, 200)
EMA = (10, 20, 34, 50, 200)
ATR_WINDOW, ATR_METHOD = 14, "wilder"
RSI_WINDOW, ADX_WINDOW = 14, 14
SLOPE_WINDOW = 63                            # slope of log relative strength
ACCEL_WINDOW = 21
RANK_CHANGE = 21
HIGH_WINDOW = 252
BREAKOUT_WINDOW = 63                         # prior closes; the breakout bar is excluded from its own reference
RETEST_WINDOW = 10
VOLUME_WINDOW = 20
RRG = {"smooth": 10, "z_window": 252, "mom_lag": 10}   # RRG-STYLE (not JdK): z-scored smoothed relative line + its ROC
TRAIL_DAYS = 63

# --------------------------------------------------------------------------------------------- regime (deterministic)
REGIME = {
    "bull": "SPY > SMA200 and SMA50 > SMA200 and SMA50 rising (21d)",
    "bear": "SPY < SMA200 and SMA50 < SMA200",
    "high_vol": "21d realised vol percentile (504d) >= 0.80 or drawdown from 252d high <= -10%",
    "breadth_improving": "sample % above SMA50 higher than 21 sessions ago by >= 5 points",
    "breadth_deteriorating": "sample % above SMA50 lower than 21 sessions ago by >= 5 points",
    "vol_pct": 0.80, "drawdown": -0.10, "breadth_delta": 5.0,
}

# --------------------------------------------------------------------------------------------- opportunity detectors
#: Detector definitions (A..H). Each reads data with available_at <= t only (bar t's close is known at t's close; every
#: entry in Track B is executed at the NEXT session open). Thresholds are research assumptions, not optimal values.
DETECTORS = {
    "A_emerging": "excess_21 > 0 and log-RS slope(21) > 0 and cross-sectional excess_126 percentile 21 sessions ago <= 0.5 "
                  "and close > SMA50 and parent-breadth change(21) > 0",
    "B_continuation": "close > EMA50 > SMA200 and excess_63 percentile >= 0.7 and RS line within 2% of its 63d high "
                      "and parent excess_63 > 0",
    "C_pullback": "close > SMA200 and EMA50 rising and excess_126 percentile >= 0.6 and close <= EMA20 + 0.25 ATR "
                  "and close >= EMA50 - 0.5 ATR and 5d return < 0",
    "D_contraction": "ATR% 252d percentile <= 0.2 and 20d range / ATR <= 6 and close > SMA200",
    "E_breakout": "close > max(close[t-63..t-1]) and volume >= 1.3 x 20d average (volume rule skipped for index series)",
    "E2_retest": "within 10 sessions after E_breakout: low <= level + 0.5 ATR and close > level",
    "F_rs_divergence": "market 10d return <= -2% and group 10d return > market 10d return + 2 points",
    "G_rotation": "cross-sectional rank of excess_21 improved >= 3 ranks (21d) and enters top quartile "
                  "while the 63d-ago leader's rank falls (group level only)",
    "H_exhaustion": "close > EMA20 + 3 ATR or RSI14 >= 80 with log-RS slope(21) < 0; "
                    "or close < SMA200 and excess_63 percentile <= 0.3 and slope(21) < 0; "
                    "or breakout failure (close back below the level within 10 sessions)",
}
COMPONENT_WEIGHTS = {                          # research assumptions; component scores are always shown next to the composite
    "trend": 0.20, "rs_level": 0.25, "rs_trend": 0.20, "momentum": 0.15, "participation": 0.10, "liquidity_risk": 0.10,
}
RISK = {"stop_atr": 2.0, "target_r": 2.0, "pullback_stop_atr": 1.0}   # explicit scenarios behind the reward/risk column

# --------------------------------------------------------------------------------------------- Track B
COSTS_BPS = {                                 # per side, separate components (AGENTS.md); declared, not inherited
    "etf": {"fee": 0.0, "spread": 1.0, "slippage": 2.0, "source": "declared research assumption: liquid sector SPDRs"},
    "stock": {"fee": 0.0, "spread": 4.0, "slippage": 6.0, "source": "declared research assumption: liquid US equities"},
}
COST_STRESS = (1.0, 2.0, 3.0)
EXEC = "decision at close t, fill at the next session open (adjusted open; returns are dividend-adjusted)"
MIN_EVENTS = 30                               # sample-size gate per hypothesis and segment
MIN_EVENT_DATES = 20
COOLDOWN = "per asset, a new event is admitted only after the previous one's forward horizon elapsed (no overlap)"
BOOT_B = 9999                                 # p floor 1e-4: below ALPHA / (number of hypotheses)
BOOT_BLOCK = 21                               # event-date blocks (about a month) for the dependence-robust bootstrap
HURDLE = 0.0                                  # hit = net excess return versus the market > hurdle
ALPHA = 0.05
#: A hypothesis survives only if all hold on the VALIDATION segment: Holm-adjusted p < ALPHA, mean net excess > 0 under 2x
#: costs, a positive mean in the discovery segment, and >= MIN_EVENTS events on >= MIN_EVENT_DATES dates.
LEVELS = ("sector", "industry", "stock")
HYPOTHESIS_DETECTORS = ("A_emerging", "B_continuation", "C_pullback", "D_contraction", "E_breakout", "E2_retest",
                        "F_rs_divergence", "G_rotation", "H_exhaustion")

ROTATION = {                                  # B0 / B1 and the registered ablation set (all counted)
    "rebalance": "weekly: decision at the Friday (last session of ISO week) close, fill at the next open",
    "top_k": 3, "mom_horizons_b1": (21, 63, 126), "mom_horizon_b0": 126, "vol_window": 63, "trend_window": 200,
    "breadth_min": 0.5,
    "variants": (
        "B0", "B1",
        "A1_single_horizon_B1", "A2_raw_multi_horizon", "A3_equal_weight_B1", "A4_rank_change_B1",
        "A5_trend_filter_B1", "A6_breadth_confirmation_B1", "A7_industry_confirmation_B1", "A8_opportunity_state_B1",
        # parameter-stability neighbours of B1 (each counted as a trial)
        "S1_top2_B1", "S2_top4_B1", "S3_biweekly_B1", "S4_vol126_B1",
    ),
    "eleven_sector_variants": ("B0", "B1"),     # common valid period of all 11 ETFs (starts with XLC, 2018-06)
    "vs_b0_family": "every variant except B0 against B0, plus B0 and B1 against SPY buy-and-hold (validation segment, Holm)",
}

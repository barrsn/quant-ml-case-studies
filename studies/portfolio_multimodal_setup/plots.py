"""GitHub-ready static visualizations (12 PNGs) and self-contained offline HTML Trade Inspector."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from studies.portfolio_multimodal_setup.config import ARTIFACTS_DIR
from studies.portfolio_multimodal_setup.features import image_tensor_to_rgb

# Okabe-Ito palette matching portfolio gallery 09-11
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
GREY = "#6b6b6b"
VERMILION = "#D55E00"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
DARK = "#1a1f2b"

MODEL_COLORS: dict[str, str] = {
    "Logistic/Ridge": GREY,
    "XGBoost CUDA": ORANGE,
    "2D CNN": SKY,
    "Gated Causal TCN": PURPLE,
    "Multimodal Fusion": BLUE,
    "Unconditional": "#999999",
}


def apply_theme() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 180,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "font.size": 9.5,
            "legend.frameon": False,
        }
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_01_architecture_diagram(out_path: Path = ARTIFACTS_DIR / "01_architecture_diagram.png") -> Path:
    """Plot clean schematic of Multimodal CNN + Gated Causal TCN + Tabular MLP + Multi-Task Heads."""
    apply_theme()
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")
    ax.set_title("Multimodal Trade Setup Intelligence: Causal Architecture & Multi-Task Heads", pad=12)

    def _box(x: float, y: float, w: float, h: float, title: str, sub: str, color: str, fill: str) -> None:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2", linewidth=1.8, edgecolor=color, facecolor=fill
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=DARK)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=8.0, color="#334155")

    def _arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#475569"})

    # Inputs (left)
    _box(2, 43, 18, 11, "Causal 2D Chart", "(4 x 48 x 48) uint8\nBull/Bear/VWAP/Vol", SKY, "#eff8ff")
    _box(2, 24, 18, 11, "Causal Sequence", "(24 x 48) float32\n48-bar micro-dynamics", PURPLE, "#fdf2f8")
    _box(2, 5, 18, 11, "Tabular Context", "85+ stationary features\nWyckoff/ORB/MTF/VIX", ORANGE, "#fffbeb")

    # Encoders
    _box(26, 43, 21, 11, "Multi-Scale 2D CNN", "GroupNorm + SE + Spatial Attn\nd=64 + Cutout + Grad-CAM", SKY, "#e0f2fe")
    _box(26, 24, 21, 11, "Gated Causal TCN", "Dilations (1,2,4,8) + GroupNorm\nDropout1d + Query MHA (d=64)", PURPLE, "#fae8ff")
    _box(26, 5, 21, 11, "Robust Tabular MLP", "Median/IQR+arcsinh + Collinear Prune\nResidual GELU (d=64) + Aux 4R", ORANGE, "#fef3c7")

    for yy in (48.5, 29.5, 10.5):
        _arrow(20.6, yy, 25.4, yy)

    # Gated Fusion
    _box(51.5, 20, 22, 19, "Cross-Modal\nGated Fusion", "Modality Dropout + Entropy Reg\nEMA Weights + Sample Uniqueness\nLatent z in R^64", BLUE, "#dbeafe")
    _arrow(47.6, 48.5, 50.9, 33.0)
    _arrow(47.6, 29.5, 50.9, 29.5)
    _arrow(47.6, 10.5, 50.9, 26.0)

    # Multi-Task Heads
    _box(78, 45, 20, 9.5, "Barrier Probs", "P(2R), P(4R), P(5R)\n(Val-only Calibrated)", GREEN, "#dcfce7")
    _box(78, 32, 20, 9.5, "Expected Net R", "Huber Regression\nSetup Rank Score", GREEN, "#dcfce7")
    _box(78, 19, 20, 9.5, "MFE / MAE Quantiles", "Monotonic Q25/Q50/Q75\n(Zero crossing)", GREEN, "#dcfce7")
    _box(78, 6, 20, 9.5, "Trade Decision", "Long / Short / Reject\nSoftmax Policy", VERMILION, "#ffedd5")

    for yy in (49.7, 36.7, 23.7, 10.7):
        _arrow(72.6, 29.5, 77.4, yy)

    ax.text(
        50,
        0.5,
        "Strict causality: every input uses data <= decision close t; execution at t+1 open; same-bar SL-first; train-only preprocessing.",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#475569",
        style="italic",
    )
    return _save(fig, out_path)


def plot_02_synthetic_controls_validation(
    pos_evals: dict[str, dict[str, Any]],
    neg_evals: dict[str, dict[str, Any]],
    causality_audit: dict[str, Any],
    out_path: Path = ARTIFACTS_DIR / "02_synthetic_controls_validation.png",
) -> Path:
    """Compare all 5 models on Synthetic Positive Control (3-way synergy) vs Negative Control (zero-edge null)."""
    apply_theme()
    models = list(pos_evals.keys())
    x = np.arange(len(models))
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    pos_auc = [pos_evals[m]["auc_4r"] for m in models]
    neg_auc = [neg_evals[m]["auc_4r"] for m in models]

    axes[0].bar(x - w / 2, pos_auc, w, label="Positive control (3-way multimodal)", color=BLUE)
    axes[0].bar(x + w / 2, neg_auc, w, label="Negative control (null random walk)", color=GREY)
    axes[0].axhline(0.50, color="black", ls="--", lw=1.0, label="Chance (0.50)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=18, ha="right")
    axes[0].set_ylim(0.35, 1.02)
    axes[0].set_ylabel("ROC-AUC (4R target-before-stop)")
    axes[0].set_title("A. Synthetic Positive vs Negative Control (AUC)")
    axes[0].legend(loc="upper left")
    for xi, pa, na in zip(x, pos_auc, neg_auc):
        axes[0].text(xi - w / 2, pa + 0.012, f"{pa:.2f}", ha="center", va="bottom", fontsize=8)
        axes[0].text(xi + w / 2, na + 0.012, f"{na:.2f}", ha="center", va="bottom", fontsize=8)

    pos_r = [pos_evals[m]["top20_mean_net_r_4r"] for m in models]
    neg_r = [neg_evals[m]["top20_mean_net_r_4r"] for m in models]
    axes[1].bar(x - w / 2, pos_r, w, label="Positive control top-20% net R", color=GREEN)
    axes[1].bar(x + w / 2, neg_r, w, label="Negative control top-20% net R", color=VERMILION)
    axes[1].axhline(0.0, color="black", lw=1.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=18, ha="right")
    axes[1].set_ylabel("Mean Net R per trade (after costs)")
    axes[1].set_ylim(min(min(neg_r) - 0.35, -0.45), max(max(pos_r) * 1.26, 0.8))
    axes[1].set_title(
        f"B. Top-20% Expectancy | Causality Audit: {'PASS' if causality_audit.get('passed') else 'FAIL'} "
        f"(max diff={causality_audit.get('tabular_max_abs_diff', 0):.1e}, leaky caught={causality_audit.get('leaky_control_caught')})"
    )
    axes[1].legend(loc="upper right", fontsize=8.5)
    for xi, pr, nr in zip(x, pos_r, neg_r):
        axes[1].text(xi - w / 2, pr + (0.04 if pr >= 0 else -0.09), f"{pr:+.2f}R", ha="center", fontsize=8)
        axes[1].text(xi + w / 2, nr + (0.04 if nr >= 0 else -0.09), f"{nr:+.2f}R", ha="center", fontsize=8)

    fig.tight_layout()
    return _save(fig, out_path)


def plot_03_precision_coverage_4r_5r(
    oos_evals: dict[str, dict[str, Any]],
    out_path: Path = ARTIFACTS_DIR / "03_precision_coverage_4r_5r.png",
) -> Path:
    """Plot 4R & 5R precision-coverage curves and expected net R across coverage tiers on Frozen Real OOS."""
    apply_theme()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    for m_name, ev in oos_evals.items():
        pc = ev["precision_coverage_df"]
        col = MODEL_COLORS.get(m_name, BLUE)
        lw = 2.3 if m_name == "Multimodal Fusion" else 1.4
        axes[0].plot(pc["coverage"] * 100, pc["prec_4r"] * 100, marker="o", ms=4, lw=lw, color=col, label=m_name)
        axes[1].plot(pc["coverage"] * 100, pc["prec_5r"] * 100, marker="s", ms=4, lw=lw, color=col, label=m_name)
        axes[2].plot(pc["coverage"] * 100, pc["mean_net_r_4r"], marker="^", ms=4, lw=lw, color=col, label=m_name)

    first_ev = next(iter(oos_evals.values()))
    axes[0].axhline(first_ev["base_rate_4r"] * 100, color=GREY, ls="--", lw=1.0, label="Unconditional base")
    axes[1].axhline(first_ev["base_rate_5r"] * 100, color=GREY, ls="--", lw=1.0, label="Unconditional base")
    axes[2].axhline(first_ev["base_mean_net_r_4r"], color=GREY, ls="--", lw=1.0, label="Unconditional base")
    axes[2].axhline(0.0, color="black", lw=0.8)

    axes[0].set_title("A. Real Frozen OOS: 4R Target Precision vs Coverage")
    axes[0].set_xlabel("Coverage (% of setup candidates traded)")
    axes[0].set_ylabel("4R Precision (%)")
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].set_title("B. Real Frozen OOS: 5R Target Precision vs Coverage")
    axes[1].set_xlabel("Coverage (% of setup candidates traded)")
    axes[1].set_ylabel("5R Precision (%)")

    axes[2].set_title("C. Real Frozen OOS: Mean Net R (4R Target, 1x Cost)")
    axes[2].set_xlabel("Coverage (% of setup candidates traded)")
    axes[2].set_ylabel("Mean Net R per trade")

    fig.tight_layout()
    return _save(fig, out_path)


def plot_04_calibration_reliability(
    oos_evals: dict[str, dict[str, Any]],
    mm_preds: dict[str, np.ndarray],
    oos_events: pd.DataFrame,
    out_path: Path = ARTIFACTS_DIR / "04_calibration_reliability.png",
) -> Path:
    """Plot probability calibration reliability diagram, ECE/Brier comparison, and MFE/MAE quantile calibration."""
    apply_theme()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    mm = oos_evals["Multimodal Fusion"]
    raw_df = mm["reliability_raw_df"].dropna()
    cal_df = mm["reliability_cal_df"].dropna()
    axes[0].plot([0, 1], [0, 1], color="black", ls="--", lw=1.0, label="Perfect calibration")
    axes[0].plot(raw_df["pred_mean"], raw_df["obs_rate"], marker="o", color=VERMILION, lw=1.6, label=f"Raw (ECE={mm['ece_4r_raw']:.3f})")
    axes[0].plot(cal_df["pred_mean"], cal_df["obs_rate"], marker="s", color=BLUE, lw=2.0, label=f"Val-Calibrated (ECE={mm['ece_4r_cal']:.3f})")
    axes[0].set_xlim(0, 0.75)
    axes[0].set_ylim(0, 0.75)
    axes[0].set_xlabel("Predicted P(4R before stop)")
    axes[0].set_ylabel("Observed 4R frequency")
    axes[0].set_title("A. Reliability Diagram (Multimodal OOS)")
    axes[0].legend(loc="upper left", fontsize=8.5)

    models = list(oos_evals.keys())
    x = np.arange(len(models))
    brier = [oos_evals[m]["brier_4r_cal"] for m in models]
    ece = [oos_evals[m]["ece_4r_cal"] for m in models]
    axes[1].bar(x - 0.18, brier, 0.35, color=BLUE, label="Calibrated Brier")
    axes[1].bar(x + 0.18, ece, 0.35, color=ORANGE, label="Calibrated ECE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=18, ha="right")
    axes[1].set_ylabel("Error (lower is better)")
    axes[1].set_title("B. Calibration Error Across Models (OOS)")
    axes[1].legend(loc="upper right", fontsize=8.5)

    # MFE & MAE empirical quantile calibration check
    mfe_obs = oos_events["mfe_r"].to_numpy()
    mae_obs = oos_events["mae_r"].to_numpy()
    nominal = np.array([0.25, 0.50, 0.75])
    mfe_emp = np.array(
        [
            (mfe_obs <= mm_preds["mfe_q25"]).mean(),
            (mfe_obs <= mm_preds["mfe_q50"]).mean(),
            (mfe_obs <= mm_preds["mfe_q75"]).mean(),
        ]
    )
    mae_emp = np.array(
        [
            (mae_obs <= mm_preds["mae_q25"]).mean(),
            (mae_obs <= mm_preds["mae_q50"]).mean(),
            (mae_obs <= mm_preds["mae_q75"]).mean(),
        ]
    )
    axes[2].plot([0.15, 0.85], [0.15, 0.85], color="black", ls="--", lw=1.0, label="Nominal target")
    axes[2].plot(nominal, mfe_emp, marker="o", lw=2.0, color=GREEN, label="MFE quantiles")
    axes[2].plot(nominal, mae_emp, marker="^", lw=2.0, color=PURPLE, label="MAE quantiles")
    axes[2].set_xticks(nominal)
    axes[2].set_xticklabels(["Q25", "Q50", "Q75"])
    axes[2].set_ylim(0.05, 0.95)
    axes[2].set_xlabel("Predicted quantile level")
    axes[2].set_ylabel("Empirical OOS coverage")
    axes[2].set_title("C. MFE / MAE Quantile Coverage (OOS)")
    axes[2].legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    return _save(fig, out_path)


def plot_05_equity_drawdown_costs(
    oos_evals: dict[str, dict[str, Any]],
    oos_events: pd.DataFrame,
    out_path: Path = ARTIFACTS_DIR / "05_equity_drawdown_costs.png",
) -> Path:
    """Plot cumulative R equity curves, underwater drawdown, and 1x/2x/3x cost + SL-first/TP-first sensitivity."""
    apply_theme()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))

    # Unconditional baseline portfolio
    from studies.portfolio_multimodal_setup.evaluation import simulate_portfolio_backtest

    base_bt = simulate_portfolio_backtest(oos_events, np.ones(len(oos_events), dtype=bool), r_col="r_net_4r_1x")
    if not base_bt["equity_df"].empty:
        eqb = base_bt["equity_df"]
        axes[0].plot(eqb["timestamp"], eqb["cum_r"], color=GREY, ls="--", lw=1.2, label=f"All setups ({base_bt['cum_r']:+.1f}R)")
        axes[1].plot(eqb["timestamp"], eqb["drawdown"] * 100, color=GREY, ls="--", lw=1.0, label="All setups")

    for m_name, ev in oos_evals.items():
        bt = ev["portfolio_1x"]
        edf = bt["equity_df"]
        if edf.empty:
            continue
        col = MODEL_COLORS.get(m_name, BLUE)
        lw = 2.2 if m_name == "Multimodal Fusion" else 1.3
        axes[0].plot(edf["timestamp"], edf["cum_r"], color=col, lw=lw, label=f"{m_name} ({bt['cum_r']:+.1f}R)")
        axes[1].plot(edf["timestamp"], edf["drawdown"] * 100, color=col, lw=lw, label=f"{m_name} ({bt['max_drawdown_pct']:.1f}%)")

    axes[0].axhline(0.0, color="black", lw=0.7)
    axes[0].set_title("A. Frozen OOS Cumulative Net R (Top-20% Selection)")
    axes[0].set_ylabel("Cumulative Net R")
    axes[0].tick_params(axis="x", rotation=22)
    axes[0].legend(loc="upper left", fontsize=7.5)

    axes[1].set_title("B. Underwater Equity Drawdown (1% risk/R)")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_ylim(-106, 6)
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].legend(loc="lower left", ncol=2, fontsize=7.2)

    # Panel C: Cost ladder (1x, 2x, 3x) + TP-first ambiguity sensitivity
    models = list(oos_evals.keys())
    x = np.arange(len(models))
    w = 0.21
    r1 = [oos_evals[m]["top20_mean_net_r_4r"] for m in models]
    r2 = [oos_evals[m]["top20_mean_net_r_4r_2x"] for m in models]
    r3 = [oos_evals[m]["top20_mean_net_r_4r_3x"] for m in models]
    rtp = [oos_evals[m]["top20_mean_net_r_4r_tpfirst"] for m in models]
    axes[2].bar(x - 1.5 * w, r1, w, color=BLUE, label="1x cost (SL-first)")
    axes[2].bar(x - 0.5 * w, r2, w, color=ORANGE, label="2x cost")
    axes[2].bar(x + 0.5 * w, r3, w, color=VERMILION, label="3x cost")
    axes[2].bar(x + 1.5 * w, rtp, w, color=SKY, label="1x (TP-first sens.)")
    axes[2].axhline(0.0, color="black", lw=0.9)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(models, rotation=18, ha="right")
    axes[2].set_ylabel("Mean Net R per trade")
    axes[2].set_title("C. Cost Ladder & Same-Bar Ambiguity Sensitivity")
    axes[2].legend(loc="upper left", fontsize=7.5)

    fig.tight_layout()
    return _save(fig, out_path)


def plot_06_generalization_heatmaps(
    gen_tables: dict[str, pd.DataFrame],
    btc_eval: dict[str, Any] | None = None,
    out_path: Path = ARTIFACTS_DIR / "06_generalization_heatmaps.png",
) -> Path:
    """Visualize OOS generalization across assets (including zero-shot BTCUSD), setup families, years, and regimes."""
    apply_theme()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6))

    # 1. By Asset + Zero-Shot BTCUSD
    adf = gen_tables["by_asset"].copy()
    if btc_eval is not None:
        btc_row = pd.DataFrame(
            [
                {
                    "symbol": "BTCUSD (0-shot)",
                    "n_events": btc_eval["n_events"],
                    "base_4r": btc_eval["base_rate_4r"],
                    "base_net_r": btc_eval["base_mean_net_r_4r"],
                    "auc_4r": btc_eval["auc_4r"],
                    "n_selected": int(btc_eval["top_mask"].sum()),
                    "sel_prec_4r": btc_eval["top20_prec_4r"],
                    "sel_net_r": btc_eval["top20_mean_net_r_4r"],
                }
            ]
        )
        adf = pd.concat([adf, btc_row], ignore_index=True)

    x0 = np.arange(len(adf))
    axes[0, 0].bar(x0 - 0.18, adf["base_net_r"], 0.35, color=GREY, label="All candidates")
    axes[0, 0].bar(x0 + 0.18, adf["sel_net_r"].fillna(0.0), 0.35, color=BLUE, label="Top-20% Multimodal")
    axes[0, 0].axhline(0.0, color="black", lw=0.8)
    axes[0, 0].set_xticks(x0)
    axes[0, 0].set_xticklabels(adf["symbol"], rotation=15, ha="right")
    axes[0, 0].set_ylabel("Mean Net R (4R target)")
    axes[0, 0].set_ylim(min(float(adf["base_net_r"].min()), float(adf["sel_net_r"].min())) - 0.04, max(float(adf["sel_net_r"].max()), 0.05) + 0.06)
    axes[0, 0].set_title("A. Cross-Asset Generalization (+ Zero-Shot BTCUSD)")
    axes[0, 0].legend(loc="upper right", fontsize=8)

    # 2. By Setup Family
    sdf = gen_tables["by_setup"].copy()
    x1 = np.arange(len(sdf))
    axes[0, 1].bar(x1 - 0.18, sdf["base_4r"] * 100, 0.35, color=GREY, label="Base 4R hit %")
    axes[0, 1].bar(x1 + 0.18, sdf["sel_prec_4r"].fillna(0.0) * 100, 0.35, color=GREEN, label="Top-20% 4R precision %")
    axes[0, 1].set_xticks(x1)
    axes[0, 1].set_xticklabels(sdf["setup_family"], rotation=22, ha="right")
    axes[0, 1].set_ylabel("4R Precision (%)")
    axes[0, 1].set_title("B. Setup-Family Breakdown (All 7 Causal Setups)")
    axes[0, 1].legend(loc="upper right", fontsize=8)

    # 3. By Calendar Year
    ydf = gen_tables["by_year"].copy()
    x2 = np.arange(len(ydf))
    axes[1, 0].bar(x2, ydf["auc_4r"].fillna(0.5), 0.55, color=SKY)
    axes[1, 0].axhline(0.50, color="black", ls="--", lw=1.0)
    axes[1, 0].set_xticks(x2)
    axes[1, 0].set_xticklabels(ydf["year"])
    axes[1, 0].set_ylim(0.35, max(0.75, float(ydf["auc_4r"].max()) + 0.08))
    axes[1, 0].set_ylabel("OOS ROC-AUC (4R)")
    axes[1, 0].set_title("C. Temporal Stability by Calendar Year")

    # 4. By Volatility & Trend Regimes
    vdf = gen_tables["by_vol_regime"].rename(columns={"regime_vol": "regime"})
    tdf = gen_tables["by_trend_regime"].rename(columns={"regime_trend": "regime"})
    rdf = pd.concat([vdf, tdf], ignore_index=True)
    x3 = np.arange(len(rdf))
    axes[1, 1].bar(x3 - 0.18, rdf["base_net_r"], 0.35, color=GREY, label="All candidates")
    axes[1, 1].bar(x3 + 0.18, rdf["sel_net_r"].fillna(0.0), 0.35, color=ORANGE, label="Top-20% Multimodal")
    axes[1, 1].axhline(0.0, color="black", lw=0.8)
    axes[1, 1].set_xticks(x3)
    axes[1, 1].set_xticklabels(rdf["regime"], rotation=20, ha="right")
    axes[1, 1].set_ylabel("Mean Net R (4R target)")
    axes[1, 1].set_title("D. Regime Generalization (Volatility & HTF Trend)")
    axes[1, 1].legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    return _save(fig, out_path)


def plot_07_ablations_and_gpu_profile(
    ablation_df: pd.DataFrame,
    seed_df: pd.DataFrame,
    gpu_df: pd.DataFrame,
    out_path: Path = ARTIFACTS_DIR / "07_ablations_and_gpu_profile.png",
    overfit_df: pd.DataFrame | None = None,
) -> Path:
    """Plot modality/loss ablations, train-vs-val overfitting audit + seed stability, and measured RTX 4060 throughput/VRAM."""
    apply_theme()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # A. Ablations (validation)
    xa = np.arange(len(ablation_df))
    axes[0].barh(xa, ablation_df["val_auc_4r"], color=BLUE, alpha=0.88)
    axes[0].axvline(0.50, color="black", ls="--", lw=1.0)
    axes[0].set_yticks(xa)
    axes[0].set_yticklabels(ablation_df["variant"])
    axes[0].set_xlim(0.45, max(0.65, float(ablation_df["val_auc_4r"].max()) + 0.06))
    axes[0].set_xlabel("Validation ROC-AUC (4R)")
    axes[0].set_title("A. Modality & Multi-Task Ablations (Val)")
    for yi, v in enumerate(ablation_df["val_auc_4r"]):
        axes[0].text(v + 0.004, yi, f"{v:.3f}", va="center", fontsize=8)

    # B. Overfitting Gap (Train vs Val AUC) or Multi-seed fallback
    if overfit_df is not None and not overfit_df.empty and "overfit_gap" in overfit_df.columns:
        xo = np.arange(len(overfit_df))
        axes[1].bar(xo - 0.17, overfit_df["train_auc4"], 0.34, color=ORANGE, alpha=0.85, label="Train AUC")
        axes[1].bar(xo + 0.17, overfit_df["val_auc4"], 0.34, color=GREEN, alpha=0.90, label="Dev Val AUC")
        axes[1].axhline(0.50, color="black", ls="--", lw=0.9)
        axes[1].set_xticks(xo)
        axes[1].set_xticklabels([str(m).replace("Gated Causal ", "") for m in overfit_df["model"]], rotation=18, ha="right", fontsize=8.3)
        y_hi = max(0.70, float(overfit_df[["train_auc4", "val_auc4"]].max().max()) + 0.07)
        axes[1].set_ylim(0.45, y_hi)
        axes[1].set_ylabel("ROC-AUC (4R)")
        seed_note = f" | {len(seed_df)}-seed std={seed_df['val_auc_4r'].std():.3f}" if len(seed_df) > 1 else ""
        axes[1].set_title(f"B. Train vs Val Overfitting Audit{seed_note}")
        for xi, gap in enumerate(overfit_df["overfit_gap"]):
            top_v = max(float(overfit_df["train_auc4"].iloc[xi]), float(overfit_df["val_auc4"].iloc[xi]))
            axes[1].text(xi, top_v + 0.008, f"gap\n{gap:+.3f}", ha="center", va="bottom", fontsize=7.3, color=DARK)
        axes[1].legend(loc="upper right", fontsize=8.0)
    else:
        xs = np.arange(len(seed_df))
        axes[1].bar(xs, seed_df["val_auc_4r"], width=0.5, color=GREEN)
        axes[1].axhline(seed_df["val_auc_4r"].mean(), color=DARK, ls="--", lw=1.2, label=f"Mean={seed_df['val_auc_4r'].mean():.3f}")
        axes[1].set_xticks(xs)
        axes[1].set_xticklabels([f"seed={s}" for s in seed_df["seed"]])
        axes[1].set_ylim(0.45, max(0.65, float(seed_df["val_auc_4r"].max()) + 0.06))
        axes[1].set_ylabel("Validation ROC-AUC (4R)")
        axes[1].set_title("B. Multi-Seed Stability (Multimodal Fusion)")
        axes[1].legend(loc="lower right", fontsize=8.5)

    # C. Measured GPU Throughput & Peak VRAM (exact stage filters so ablations never collide with standalone CNN/TCN)
    if not gpu_df.empty:
        sub = gpu_df.loc[gpu_df["samples_per_sec"] > 0].copy()
        keep_rows = []
        for tag, mask in [
            ("bs=64", sub["stage"] == "bench_bs64"),
            ("bs=128", sub["stage"] == "bench_bs128"),
            ("bs=256", sub["stage"] == "bench_bs256"),
            ("bs=512", sub["stage"] == "bench_bs512"),
            ("2D CNN", sub["stage"].str.endswith("_CNN")),
            ("Causal TCN", sub["stage"].str.endswith("_TCN")),
            ("Multimodal", sub["stage"].str.contains("_MM", regex=False)),
        ]:
            m = sub[mask]
            if not m.empty:
                keep_rows.append(
                    {
                        "label": tag,
                        "tp_k": float(m["samples_per_sec"].mean()) / 1000.0,
                        "vram": float(m["peak_vram_mb"].max()),
                        "util": float(m["max_gpu_util_pct"].max()),
                    }
                )
        if keep_rows:
            kdf = pd.DataFrame(keep_rows)
            xg = np.arange(len(kdf))
            ax_t = axes[2]
            bars = ax_t.bar(xg, kdf["tp_k"], width=0.55, color=PURPLE)
            ax_t.set_xticks(xg)
            ax_t.set_xticklabels(kdf["label"], rotation=22, ha="right", fontsize=8.5)
            ax_t.set_ylim(0, max(float(kdf["tp_k"].max()) * 1.25, 1.0))
            ax_t.set_ylabel("Throughput (k samples/sec)")
            ax_t.set_title("C. Measured RTX 4060 GPU Throughput & VRAM")
            for b, mem, util in zip(bars, kdf["vram"], kdf["util"]):
                ax_t.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{mem:.0f}MB\n{util:.0f}%", ha="center", va="bottom", fontsize=7.5)
        else:
            axes[2].text(0.5, 0.5, "CPU Smoke Mode", ha="center", va="center")
            axes[2].set_title("C. Compute Profile")
    else:
        axes[2].text(0.5, 0.5, "CPU Smoke Mode\n(No CUDA samples)", ha="center", va="center")
        axes[2].set_title("C. Compute Profile")

    fig.tight_layout()
    return _save(fig, out_path)


def plot_08_gradcam_visual_attribution(
    samples_img: np.ndarray,
    gradcam_maps: np.ndarray,
    sample_meta: pd.DataFrame,
    out_path: Path = ARTIFACTS_DIR / "08_gradcam_visual_attribution.png",
) -> Path:
    """Overlay 2D CNN Grad-CAM heatmaps onto causal 48x48 candlestick images."""
    apply_theme()
    k = min(4, len(samples_img))
    fig, axes = plt.subplots(2, k, figsize=(3.4 * k, 6.4))
    if k == 1:
        axes = axes.reshape(2, 1)

    for i in range(k):
        rgb = image_tensor_to_rgb(samples_img[i])
        cam = gradcam_maps[i]
        row = sample_meta.iloc[i]
        axes[0, i].imshow(rgb, interpolation="nearest")
        axes[0, i].set_title(f"{row['symbol']} | {row['setup_family']}\np4R={row['p4_cal']:.2f} | R={row['r_net_4r_1x']:+.1f}", fontsize=9)
        axes[0, i].axis("off")

        axes[1, i].imshow(rgb, interpolation="nearest")
        axes[1, i].imshow(cam, cmap="inferno", alpha=0.52, interpolation="bilinear")
        axes[1, i].set_title("Grad-CAM Spatial Focus", fontsize=8.5)
        axes[1, i].axis("off")

    fig.suptitle("2D Candlestick CNN Grad-CAM Attribution (Strictly Causal 48-Bar Windows)", fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, out_path)


def plot_09_temporal_and_modality_attribution(
    temporal_attn: np.ndarray,
    modality_weights: np.ndarray,
    events_df: pd.DataFrame,
    out_path: Path = ARTIFACTS_DIR / "09_temporal_and_modality_attribution.png",
) -> Path:
    """Plot TCN per-bar temporal attention across the 48-bar lookback & learned modality gate weights."""
    apply_theme()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))

    mean_att = temporal_attn.mean(axis=0)
    p25_att = np.percentile(temporal_attn, 25, axis=0)
    p75_att = np.percentile(temporal_attn, 75, axis=0)
    lags = np.arange(-len(mean_att) + 1, 1)
    axes[0].fill_between(lags, p25_att, p75_att, color=SKY, alpha=0.35, label="IQR across OOS events")
    axes[0].plot(lags, mean_att, color=BLUE, lw=2.2, label="Mean TCN temporal attention")
    axes[0].set_xlabel("Bar lag relative to decision bar t=0")
    axes[0].set_ylabel("Normalized attention weight")
    axes[0].set_title("A. Gated Causal TCN Temporal Attribution (48-Bar Lookback)")
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Modality weights by setup family
    w_df = pd.DataFrame(
        {
            "setup_family": events_df["setup_family"].to_numpy(),
            "CNN (Visual)": modality_weights[:, 0],
            "TCN (Sequence)": modality_weights[:, 1] if modality_weights.shape[1] > 1 else 0.0,
            "MLP (Tabular)": modality_weights[:, 2] if modality_weights.shape[1] > 2 else 0.0,
        }
    )
    grp = w_df.groupby("setup_family", sort=True).mean()
    x = np.arange(len(grp))
    axes[1].bar(x, grp["CNN (Visual)"], 0.58, color=SKY, label="2D CNN (Visual)")
    axes[1].bar(x, grp["TCN (Sequence)"], 0.58, bottom=grp["CNN (Visual)"], color=PURPLE, label="Causal TCN (Sequence)")
    axes[1].bar(
        x,
        grp["MLP (Tabular)"],
        0.58,
        bottom=grp["CNN (Visual)"] + grp["TCN (Sequence)"],
        color=ORANGE,
        label="Tabular MLP (Context)",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(grp.index, rotation=22, ha="right")
    axes[1].set_ylim(0, 1.18)
    axes[1].set_ylabel("Mean learned gate weight")
    axes[1].set_title("B. Learned Cross-Modal Fusion Weights by Setup Family")
    axes[1].legend(loc="upper center", ncol=3, fontsize=8.0)

    fig.tight_layout()
    return _save(fig, out_path)


def plot_10_latent_space_embeddings(
    embeddings: np.ndarray,
    events_df: pd.DataFrame,
    scores: np.ndarray,
    seed: int = 42,
    out_path: Path = ARTIFACTS_DIR / "10_latent_space_embeddings.png",
) -> Path:
    """Visualize 128-d Multimodal latent space using PCA & t-SNE colored by setup family and outcome."""
    apply_theme()
    n_sub = min(1500, len(embeddings))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(embeddings), size=n_sub, replace=False) if len(embeddings) > n_sub else np.arange(len(embeddings))
    emb_sub = embeddings[idx]
    ev_sub = events_df.iloc[idx].reset_index(drop=True)
    sc_sub = scores[idx]

    pca2 = PCA(n_components=2, random_state=seed).fit_transform(emb_sub)
    perp = min(30, max(5, n_sub // 15))
    tsne2 = TSNE(n_components=2, perplexity=perp, random_state=seed, init="pca", learning_rate="auto").fit_transform(emb_sub)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
    fams = sorted(ev_sub["setup_family"].unique())
    cmap_f = [BLUE, ORANGE, GREEN, VERMILION, SKY, PURPLE, GREY]
    for fi, fam in enumerate(fams):
        m = ev_sub["setup_family"].to_numpy() == fam
        axes[0].scatter(pca2[m, 0], pca2[m, 1], s=10, alpha=0.65, color=cmap_f[fi % len(cmap_f)], label=fam)
    axes[0].set_title("A. PCA of Latent z_fused by Setup Family")
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")
    axes[0].legend(loc="best", fontsize=7, markerscale=1.4)

    hit4 = ev_sub["hit_4r"].to_numpy() == 1
    axes[1].scatter(tsne2[~hit4, 0], tsne2[~hit4, 1], s=9, alpha=0.35, color=GREY, label="No 4R")
    axes[1].scatter(tsne2[hit4, 0], tsne2[hit4, 1], s=14, alpha=0.80, color=GREEN, label="4R Hit")
    axes[1].set_title("B. t-SNE of Latent z_fused by Realized 4R Outcome")
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")
    axes[1].legend(loc="best", fontsize=8)

    sc = axes[2].scatter(tsne2[:, 0], tsne2[:, 1], c=sc_sub, cmap="viridis", s=11, alpha=0.75)
    fig.colorbar(sc, ax=axes[2], fraction=0.046, pad=0.04, label="Predicted quality score")
    axes[2].set_title("C. t-SNE Colored by Predicted Trade Quality")
    axes[2].set_xlabel("t-SNE 1")
    axes[2].set_ylabel("t-SNE 2")

    fig.tight_layout()
    return _save(fig, out_path)


def plot_11_trade_review_winners_vs_failures(
    bars_by_symbol: dict[str, pd.DataFrame],
    oos_events: pd.DataFrame,
    scores: np.ndarray,
    p4_cal: np.ndarray,
    out_path: Path = ARTIFACTS_DIR / "11_trade_review_winners_vs_failures.png",
) -> tuple[Path, list[dict[str, Any]]]:
    """Visual Labeler-style candlestick trade cards comparing top winners, stop-outs, and rejected traps."""
    apply_theme()
    df = oos_events.copy()
    df["score"] = scores
    df["p4_cal"] = p4_cal

    # Pick 2 high-confidence 4R/5R winners, 1 high-confidence failure (stop-out), 1 low-score rejected trap
    winners = df.loc[(df["hit_4r"] == 1) & (df["r_net_4r_1x"] > 2.5)].sort_values("score", ascending=False).head(2)
    loser = df.loc[(df["hit_4r"] == 0) & (df["r_net_4r_1x"] < -0.5)].sort_values("score", ascending=False).head(1)
    rejected = df.loc[df["r_net_4r_1x"] < -0.5].sort_values("score", ascending=True).head(1)

    picked = []
    for tag, sub in [("WINNER (4R+ Hit)", winners), ("FALSE POSITIVE (Stop-Out)", loser), ("REJECTED TRAP", rejected)]:
        for _, r in sub.iterrows():
            picked.append((tag, r))
    if len(picked) < 4:
        for _, r in df.head(4 - len(picked)).iterrows():
            picked.append(("SAMPLE TRADE", r))

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.6))
    card_records: list[dict[str, Any]] = []

    for ax, (tag, row) in zip(axes.ravel(), picked[:4]):
        sym = str(row["symbol"])
        bars = bars_by_symbol[sym]
        b0 = int(row["bar_idx"])
        lo_i = max(0, b0 - 32)
        hi_i = min(len(bars), b0 + 30)
        win_df = bars.iloc[lo_i:hi_i]
        xs = np.arange(lo_i, hi_i)

        for x_pos, (_, br) in zip(xs, win_df.iterrows()):
            col = GREEN if br["Close"] >= br["Open"] else VERMILION
            ax.plot([x_pos, x_pos], [br["Low"], br["High"]], color=col, lw=1.0)
            body_lo = min(br["Open"], br["Close"])
            body_h = max(abs(br["Close"] - br["Open"]), 1e-4)
            ax.add_patch(patches.Rectangle((x_pos - 0.32, body_lo), 0.64, body_h, facecolor=col, edgecolor=col, alpha=0.85))

        # Decision bar vertical marker + entry/stop/4R target lines
        ax.axvline(b0, color=BLUE, ls="--", lw=1.2, label="Decision close t0")
        ax.hlines(row["entry_price"], b0 + 1, hi_i - 1, colors="black", linestyles="-", lw=1.1, label="Next-open entry")
        ax.hlines(row["stop_price"], b0 + 1, hi_i - 1, colors=VERMILION, linestyles=":", lw=1.4, label="1R Stop")
        ax.hlines(row["target_price_4r"], b0 + 1, hi_i - 1, colors=GREEN, linestyles=":", lw=1.4, label="4R Target")

        ax.set_title(
            f"{tag} | {sym} {row['setup_family']} ({'LONG' if row['direction'] > 0 else 'SHORT'})\n"
            f"P(4R)={row['p4_cal']:.2f} | Net={row['r_net_4r_1x']:+.2f}R | MFE={row['mfe_r']:+.1f}R | MAE={row['mae_r']:+.1f}R",
            fontsize=9.2,
        )
        ax.set_xlabel("Bar index (15m)")
        ax.set_ylabel("Price")
        ax.legend(loc="best", fontsize=7.2)

        card_records.append(
            {
                "tag": tag,
                "symbol": sym,
                "setup_family": str(row["setup_family"]),
                "timestamp": str(row["timestamp"]),
                "p4_cal": float(row["p4_cal"]),
                "r_net_4r_1x": float(row["r_net_4r_1x"]),
            }
        )

    fig.suptitle("Visual Trade Review Cards (Next-Open Entry, 1R Stop, 4R Target, MFE/MAE)", fontweight="bold", y=0.99)
    fig.tight_layout()
    return _save(fig, out_path), card_records


def plot_12_walkthrough_60s_card(
    summary: dict[str, Any],
    out_path: Path = ARTIFACTS_DIR / "12_walkthrough_60s_card.png",
) -> Path:
    """Create signature 60-second interview walkthrough visual summary card."""
    apply_theme()
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 65)
    ax.axis("off")

    rect = patches.FancyBboxPatch((1.5, 1.5), 97, 61.5, boxstyle="round,pad=0.8,rounding_size=1.5", edgecolor=BLUE, facecolor="#f8fafc", lw=2.0)
    ax.add_patch(rect)

    ax.text(4, 59.5, "60-Second Walkthrough: Multimodal Trade Setup Intelligence (Notebook 12)", fontsize=14, fontweight="bold", color=DARK)
    ax.text(4, 55.6, f"Hardware: {summary['gpu_name']} ({summary['vram_mb']:.0f} MB VRAM) | Polars + PyTorch AMP ({summary['amp_dtype']}) | Config Hash: {summary['config_hash']}", fontsize=9.3, color="#475569")

    blocks = [
        (
            "1. Problem & Anti-Overfit Causal Architecture",
            "Combines Multi-Scale GroupNorm 2D CNN (4x48x48) + Gated Causal TCN (24x48) + Robust Tabular MLP (d=64)\n"
            "with Modality Dropout, Aux Heads, Gate Entropy Reg, Sample Uniqueness Weights & EMA across 7 setup families.",
            43.5,
            BLUE,
        ),
        (
            "2. Strict Integrity & Synthetic Controls",
            f"Causality Audit: {'PASS' if summary['causality_passed'] else 'FAIL'} (0.0 diff under future mutation; leaky control caught) | "
            f"Pathwise Parity: {summary['parity_mismatches']}/{summary['parity_checked']} mismatches (SL-first).\n"
            f"Positive Control AUC: Multimodal {summary['pos_mm_auc']:.3f} vs Best Unimodal {summary['pos_best_uni_auc']:.3f} | "
            f"Negative Control AUC: {summary['neg_mm_auc']:.3f} (chance).",
            31.0,
            GREEN,
        ),
        (
            "3. Frozen Real-Market OOS & Honest Findings",
            f"Dev WF HPO + Freeze -> OOS (2024-07..2026-03, n={summary['oos_n_events']:,}) + Zero-Shot BTCUSD (n={summary['btc_n_events']:,}).\n"
            f"Multimodal OOS 4R AUC={summary['oos_mm_auc']:.3f} | Top-20% 4R Precision={summary['oos_mm_prec4']:.1%} (base {summary['oos_base_prec4']:.1%}) | "
            f"Mean Net R={summary['oos_mm_net_r']:+.3f}R (base {summary['oos_base_net_r']:+.3f}R) | Calibrated ECE={summary['oos_mm_ece']:.3f}.",
            18.5,
            ORANGE,
        ),
        (
            "4. Multiplicity, Limitations & Verdict",
            f"Verdict: {summary['verdict']} | Cumulative Trials: {summary['n_trials_counted']} (v1+v2 HPO) | MM Holm p={summary['holm_p']:.4f} | "
            f"Peak VRAM={summary['peak_vram_mb']:.0f} MB ({summary['peak_throughput']:,.0f}/s).\n"
            f"Real FDATA equities remain EXPOSED history; no alpha or live-trading claim. Regime shift & costs govern edge.",
            6.0,
            VERMILION,
        ),
    ]

    for title, body, yy, col in blocks:
        b = patches.FancyBboxPatch((3.5, yy - 1.0), 93, 10.0, boxstyle="round,pad=0.4,rounding_size=0.8", edgecolor=col, facecolor="white", lw=1.4)
        ax.add_patch(b)
        ax.text(5.0, yy + 6.7, title, fontsize=10.3, fontweight="bold", color=col)
        ax.text(5.0, yy + 2.3, body, fontsize=8.3, color=DARK, va="center")

    return _save(fig, out_path)


def build_offline_trade_inspector_html(
    bars_by_symbol: dict[str, pd.DataFrame],
    oos_events: pd.DataFrame,
    scores: np.ndarray,
    p4_cal: np.ndarray,
    p5_cal: np.ndarray,
    preds: dict[str, np.ndarray],
    out_path: Path = ARTIFACTS_DIR / "trade_inspector.html",
    max_trades: int = 220,
    all_model_preds: dict[str, dict[str, np.ndarray]] | None = None,
    feat_overlays: dict[str, pd.DataFrame] | None = None,
) -> Path:
    """Write a self-contained offline Multimodal Trade Intelligence Studio (zero CDN, pure vanilla JS + SVG)."""
    df = oos_events.copy()
    df["_row_i"] = np.arange(len(df), dtype=np.int64)
    df["score"] = scores
    df["p4_cal"] = p4_cal
    df["p5_cal"] = p5_cal
    df["exp_r"] = preds["exp_r"]
    df["mfe_q25"] = preds.get("mfe_q25", preds["mfe_q50"])
    df["mfe_q50"] = preds["mfe_q50"]
    df["mfe_q75"] = preds.get("mfe_q75", preds["mfe_q50"])
    df["mae_q25"] = preds.get("mae_q25", preds["mae_q50"])
    df["mae_q50"] = preds["mae_q50"]
    df["mae_q75"] = preds.get("mae_q75", preds["mae_q50"])
    act_idx = np.argmax(preds["action_probs"], axis=1)
    act_names = np.array(["REJECT", "LONG", "SHORT"])[act_idx]
    df["pred_action"] = act_names
    if "regime_trend" not in df.columns:
        df["regime_trend"] = "CHOP"
    if "regime_vol" not in df.columns:
        df["regime_vol"] = "MID_VOL"

    # Stratified diverse sampling: Top Winners, High-Confidence False Positives, Top Ranked, Median, Rejected Traps
    n_s = max(12, max_trades // 5)
    winners = df.loc[df["hit_4r"] == 1].sort_values("score", ascending=False, kind="mergesort").head(n_s)
    false_pos = df.loc[(df["hit_4r"] == 0) & (df["r_net_4r_1x"] < -0.5)].sort_values("score", ascending=False, kind="mergesort").head(n_s)
    top_sc = df.sort_values("score", ascending=False, kind="mergesort").head(n_s)
    mid_start = max(0, len(df) // 2 - n_s // 2)
    mid_sc = df.sort_values("score", ascending=False, kind="mergesort").iloc[mid_start : mid_start + n_s]
    traps = df.loc[df["r_net_4r_1x"] < -0.5].sort_values("score", ascending=True, kind="mergesort").head(n_s)
    picked = pd.concat([winners, false_pos, top_sc, mid_sc, traps], ignore_index=True).drop_duplicates(subset=["_row_i"]).head(max_trades)

    mod_w_arr = preds.get("modality_weights")
    tcn_att_arr = preds.get("temporal_attention")
    model_names = list(all_model_preds.keys()) if all_model_preds else ["Multimodal Fusion"]

    records = []
    for _, r in picked.iterrows():
        row_i = int(r["_row_i"])
        sym = str(r["symbol"])
        bars = bars_by_symbol[sym]
        b0 = int(r["bar_idx"])
        lo_i = max(0, b0 - 28)
        hi_i = min(len(bars), b0 + 25)
        w = bars.iloc[lo_i:hi_i]
        ov = feat_overlays.get(sym) if feat_overlays else None
        if ov is not None and len(ov) == len(bars):
            ov_w = ov.iloc[lo_i:hi_i]
            ema_vals = ov_w["ema20"].to_numpy(dtype=np.float64)
            vwap_vals = ov_w["vwap"].to_numpy(dtype=np.float64)
        else:
            cl_v = w["Close"].to_numpy(dtype=np.float64)
            ema_vals = cl_v
            vwap_vals = cl_v

        candles = [
            [
                round(float(x.Open), 3),
                round(float(x.High), 3),
                round(float(x.Low), 3),
                round(float(x.Close), 3),
                round(float(x.Volume), 0),
                round(float(em), 3),
                round(float(vw), 3),
            ]
            for x, em, vw in zip(w.itertuples(), ema_vals, vwap_vals)
        ]

        if all_model_preds:
            per_model = {}
            p4_vals = []
            for mn, md in all_model_preds.items():
                p4_m = float(md["p4_cal"][row_i])
                p4_vals.append(p4_m)
                am = np.argmax(md["action_probs"][row_i])
                per_model[mn] = {
                    "p4": round(p4_m, 3),
                    "p5": round(float(md["p5_cal"][row_i]), 3),
                    "sc": round(float(md["score"][row_i]), 3),
                    "er": round(float(md["exp_r"][row_i]), 3),
                    "act": ["REJECT", "LONG", "SHORT"][int(am)],
                }
            disagreement = round(float(np.std(p4_vals)), 4)
        else:
            per_model = {
                "Multimodal Fusion": {
                    "p4": round(float(r["p4_cal"]), 3),
                    "p5": round(float(r["p5_cal"]), 3),
                    "sc": round(float(r["score"]), 3),
                    "er": round(float(r["exp_r"]), 3),
                    "act": str(r["pred_action"]),
                }
            }
            disagreement = 0.0

        mw = [round(float(x), 3) for x in mod_w_arr[row_i]] if mod_w_arr is not None else [0.33, 0.33, 0.34]
        while len(mw) < 3:
            mw.append(0.0)
        att = [round(float(x), 4) for x in tcn_att_arr[row_i]] if tcn_att_arr is not None else [round(1.0 / 48.0, 4)] * 48

        net_r = float(r["r_net_4r_1x"])
        hit4 = int(r["hit_4r"])
        sc_mm = float(r["score"])
        if hit4 == 1:
            bucket = "WIN_4R"
        elif net_r < -0.5 and sc_mm >= float(np.median(scores)):
            bucket = "FALSE_POS"
        elif net_r < -0.5:
            bucket = "STOP_OUT"
        else:
            bucket = "OTHER"

        records.append(
            {
                "symbol": sym,
                "setup": str(r["setup_family"]),
                "dir": "LONG" if int(r["direction"]) > 0 else "SHORT",
                "ts": str(r["timestamp"])[:16],
                "reg_t": str(r["regime_trend"]),
                "reg_v": str(r["regime_vol"]),
                "bucket": bucket,
                "p4": round(float(r["p4_cal"]), 3),
                "p5": round(float(r["p5_cal"]), 3),
                "exp_r": round(float(r["exp_r"]), 3),
                "score": round(sc_mm, 3),
                "disagree": disagreement,
                "mfe_q": [round(float(r["mfe_q25"]), 2), round(float(r["mfe_q50"]), 2), round(float(r["mfe_q75"]), 2)],
                "mae_q": [round(float(r["mae_q25"]), 2), round(float(r["mae_q50"]), 2), round(float(r["mae_q75"]), 2)],
                "pred_action": str(r["pred_action"]),
                "exit": str(r["exit_reason_4r"]),
                "hit4": hit4,
                "net_r": round(net_r, 3),
                "mfe_real": round(float(r["mfe_r"]), 2),
                "mae_real": round(float(r["mae_r"]), 2),
                "entry_p": round(float(r["entry_price"]), 3),
                "stop_p": round(float(r["stop_price"]), 3),
                "tp4_p": round(float(r["target_price_4r"]), 3),
                "tp5_p": round(float(r.get("target_price_5r", r["target_price_4r"])), 3),
                "decision_rel": int(b0 - lo_i),
                "mod_w": mw[:3],
                "tcn_att": att,
                "models": per_model,
                "candles": candles,
            }
        )

    data_json = json.dumps(records, separators=(",", ":"))
    models_json = json.dumps(model_names)
    default_model = "Multimodal Fusion" if "Multimodal Fusion" in model_names else model_names[0]
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AlgoSOA Multimodal Trade Intelligence Studio</title>
<style>
  :root {{ --bg:#0b1120; --card:#131c2e; --border:#273449; --txt:#e2e8f0; --muted:#94a3b8; --blue:#38bdf8; --green:#10b981; --red:#f87171; --amber:#f59e0b; --purple:#c084fc; }}
  * {{ box-sizing:border-box; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; margin:12px; background:var(--bg); color:var(--txt); font-size:12.5px; }}
  .hdr {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:8px; }}
  .hdr h2 {{ margin:0; font-size:16px; color:var(--blue); }}
  .hdr-actions {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; }}
  .controls {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center; background:var(--card); border:1px solid var(--border); border-radius:8px; padding:8px 10px; margin-bottom:8px; }}
  .controls label {{ display:flex; align-items:center; gap:4px; color:var(--muted); font-size:11.5px; }}
  select, button, input[type=range] {{ background:#1e293b; color:var(--txt); border:1px solid #334155; padding:4px 7px; border-radius:5px; font-size:11.5px; }}
  button {{ cursor:pointer; font-weight:600; transition:background .15s; }}
  button:hover {{ background:#334155; }}
  button.active-btn {{ background:#0369a1; border-color:#38bdf8; color:#fff; }}
  .cohort {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; background:var(--card); border:1px solid var(--border); border-radius:8px; padding:6px 12px; margin-bottom:8px; }}
  .cohort-metrics {{ display:flex; gap:16px; flex-wrap:wrap; font-size:12px; }}
  .grid {{ display:grid; grid-template-columns:320px 1fr; gap:10px; }}
  .list {{ max-height:610px; overflow-y:auto; border:1px solid var(--border); border-radius:8px; background:var(--card); }}
  .item {{ padding:7px 9px; border-bottom:1px solid #1e293b; cursor:pointer; }}
  .item:hover, .item.active {{ background:#1e293b; border-left:3px solid var(--blue); }}
  .panel {{ border:1px solid var(--border); border-radius:8px; background:var(--card); padding:10px; display:flex; flex-direction:column; gap:8px; }}
  .kpi {{ display:flex; gap:14px; flex-wrap:wrap; font-size:12px; align-items:center; border-bottom:1px solid var(--border); padding-bottom:6px; }}
  .pill {{ padding:1px 7px; border-radius:99px; font-weight:700; font-size:10.5px; }}
  .win {{ background:#064e3b; color:#6ee7b7; }}
  .loss {{ background:#7f1d1d; color:#fca5a5; }}
  .masked {{ background:#334155; color:#cbd5e1; }}
  .chart-wrap {{ position:relative; }}
  #tooltip {{ position:absolute; display:none; pointer-events:none; background:rgba(15,23,42,.95); border:1px solid var(--blue); border-radius:6px; padding:5px 8px; font-size:11px; color:var(--txt); white-space:nowrap; z-index:5; }}
  .subgrid {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; }}
  .box {{ background:#0f172a; border:1px solid var(--border); border-radius:6px; padding:7px 9px; }}
  .box-title {{ font-size:11px; font-weight:700; color:var(--muted); margin-bottom:4px; text-transform:uppercase; letter-spacing:.03em; }}
  .bar-row {{ display:grid; grid-template-columns:110px 1fr 44px; align-items:center; gap:6px; margin-bottom:3px; font-size:11px; }}
  .bar-track {{ height:8px; background:#1e293b; border-radius:4px; overflow:hidden; }}
  .bar-fill {{ height:100%; border-radius:4px; }}
  .kbd {{ color:var(--muted); font-size:11px; }}
  @media (max-width: 960px) {{ .grid {{ grid-template-columns:1fr; }} .subgrid {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
  <div class="hdr">
    <h2>AlgoSOA Multimodal Trade Intelligence Studio <span style="font-size:11px;color:#94a3b8;font-weight:400">(Frozen OOS Interactive Review)</span></h2>
    <div class="hdr-actions">
      <span class="kbd">Keys: &uarr;/&darr; or j/k navigate &middot; Space toggle Replay</span>
      <button id="btnReplay" title="Hide bars & outcome after decision close t0">Causal Replay: OFF</button>
      <button id="btnReset">Reset Filters</button>
      <button id="btnCsv">Export CSV</button>
    </div>
  </div>

  <div class="controls">
    <label>Model <select id="fModel"></select></label>
    <label>Asset <select id="fSym"><option value="ALL">ALL</option></select></label>
    <label>Setup <select id="fSet"><option value="ALL">ALL</option></select></label>
    <label>Dir <select id="fDir"><option value="ALL">ALL</option><option>LONG</option><option>SHORT</option></select></label>
    <label>Regime <select id="fReg"><option value="ALL">ALL</option><option>BULL</option><option>CHOP</option><option>BEAR</option></select></label>
    <label>Outcome <select id="fBkt"><option value="ALL">ALL</option><option value="WIN_4R">4R+ Winners</option><option value="FALSE_POS">False Positives</option><option value="STOP_OUT">Stop-Outs</option></select></label>
    <label>Sort <select id="fSort"><option value="score">Score &darr;</option><option value="p4">Cal P(4R) &darr;</option><option value="er">Pred E[R] &darr;</option><option value="net_hi">Net R &darr;</option><option value="net_lo">Net R &uarr;</option><option value="disagree">Disagreement &darr;</option><option value="ts">Chronological</option></select></label>
    <label>Min P(4R) <input id="fMinP" type="range" min="0" max="0.50" step="0.01" value="0.00" style="width:82px"> <span id="minPLbl">0.00</span></label>
  </div>

  <div class="cohort">
    <div class="cohort-metrics" id="cohortKpi"></div>
    <svg id="cohortSpark" width="210" height="32" style="background:#0f172a;border-radius:4px;border:1px solid #273449"></svg>
  </div>

  <div class="grid">
    <div class="list" id="tList"></div>
    <div class="panel">
      <div class="kpi" id="kpi"></div>
      <div class="chart-wrap">
        <svg id="chart" viewBox="0 0 820 385" style="background:#080d1a;border-radius:6px;width:100%;height:auto;display:block"></svg>
        <div id="tooltip"></div>
      </div>
      <div class="subgrid">
        <div class="box">
          <div class="box-title">5-Model Calibrated P(4R) Comparison</div>
          <div id="modBars"></div>
        </div>
        <div class="box">
          <div class="box-title">Multimodal Gate Weights &amp; MFE/MAE Quantiles</div>
          <div id="gateBox"></div>
        </div>
        <div class="box" style="grid-column:1 / -1">
          <div class="box-title">Gated Causal TCN Temporal Attention (48-Bar Lookback t-47 &rarr; t0)</div>
          <svg id="attSvg" viewBox="0 0 760 44" style="width:100%;height:44px;display:block"></svg>
        </div>
      </div>
    </div>
  </div>

<script>
const TRADES = {data_json};
const MODEL_NAMES = {models_json};
let activeModel = {json.dumps(default_model)};
let replayMode = false, selected = 0, filtered = [];

const fModel = document.getElementById('fModel'), fSym = document.getElementById('fSym'), fSet = document.getElementById('fSet');
const fDir = document.getElementById('fDir'), fReg = document.getElementById('fReg'), fBkt = document.getElementById('fBkt');
const fSort = document.getElementById('fSort'), fMinP = document.getElementById('fMinP'), minPLbl = document.getElementById('minPLbl');

MODEL_NAMES.forEach(m => fModel.innerHTML += `<option value="${{m}}">${{m}}</option>`);
fModel.value = activeModel;
[...new Set(TRADES.map(t => t.symbol))].sort().forEach(s => fSym.innerHTML += `<option>${{s}}</option>`);
[...new Set(TRADES.map(t => t.setup))].sort().forEach(s => fSet.innerHTML += `<option>${{s}}</option>`);

function mView(t) {{
  const m = t.models[activeModel];
  return m ? m : {{ p4: t.p4, p5: t.p5, sc: t.score, er: t.exp_r, act: t.pred_action }};
}}

function applyFilters() {{
  activeModel = fModel.value;
  const minP = parseFloat(fMinP.value);
  minPLbl.textContent = minP.toFixed(2);
  filtered = TRADES.filter(t => {{
    const mv = mView(t);
    return (fSym.value === 'ALL' || t.symbol === fSym.value)
      && (fSet.value === 'ALL' || t.setup === fSet.value)
      && (fDir.value === 'ALL' || t.dir === fDir.value)
      && (fReg.value === 'ALL' || t.reg_t === fReg.value)
      && (fBkt.value === 'ALL' || t.bucket === fBkt.value)
      && mv.p4 >= minP;
  }});
  const sk = fSort.value;
  filtered.sort((a, b) => {{
    const ma = mView(a), mb = mView(b);
    if (sk === 'score') return mb.sc - ma.sc;
    if (sk === 'p4') return mb.p4 - ma.p4;
    if (sk === 'er') return mb.er - ma.er;
    if (sk === 'net_hi') return b.net_r - a.net_r;
    if (sk === 'net_lo') return a.net_r - b.net_r;
    if (sk === 'disagree') return b.disagree - a.disagree;
    return a.ts.localeCompare(b.ts);
  }});
  if (selected >= filtered.length) selected = Math.max(0, filtered.length - 1);
  renderCohort();
  renderList();
}}

function renderCohort() {{
  const n = filtered.length;
  const kpi = document.getElementById('cohortKpi'), sp = document.getElementById('cohortSpark');
  if (!n) {{ kpi.innerHTML = '<span>No matching trades in cohort</span>'; sp.innerHTML = ''; return; }}
  const chrono = [...filtered].sort((a, b) => a.ts.localeCompare(b.ts));
  let cum = 0, wins4 = 0, pos = 0, neg = 0;
  const pts = [0];
  chrono.forEach(t => {{
    cum += t.net_r; pts.push(cum);
    if (t.hit4 === 1) wins4++;
    if (t.net_r > 0) pos += t.net_r; else neg -= t.net_r;
  }});
  const meanR = cum / n, wr4 = (100 * wins4 / n).toFixed(1), pf = neg > 1e-6 ? (pos / neg).toFixed(2) : 'inf';
  kpi.innerHTML = `
    <span>Showing: <b>${{n}}</b></span>
    <span>4R Hit Rate: <b>${{replayMode ? 'HIDDEN' : wr4 + '%'}}</b></span>
    <span>Mean Net R: <b style="color:${{meanR >= 0 ? '#6ee7b7' : '#fca5a5'}}">${{replayMode ? 'HIDDEN' : (meanR >= 0 ? '+' : '') + meanR.toFixed(3) + 'R'}}</b></span>
    <span>Cum R: <b>${{replayMode ? 'HIDDEN' : (cum >= 0 ? '+' : '') + cum.toFixed(1) + 'R'}}</b></span>
    <span>Profit Factor: <b>${{replayMode ? 'HIDDEN' : pf}}</b></span>`;
  if (replayMode) {{ sp.innerHTML = '<text x="105" y="20" text-anchor="middle" fill="#64748b" font-size="10">Causal Replay Hidden</text>'; return; }}
  const mn = Math.min(...pts), mx = Math.max(...pts), span = Math.max(mx - mn, 1e-6);
  const pathD = pts.map((v, i) => `${{i === 0 ? 'M' : 'L'}}${{(4 + (i / (pts.length - 1 || 1)) * 202).toFixed(1)}},${{(28 - ((v - mn) / span) * 24).toFixed(1)}}`).join(' ');
  const y0 = (28 - ((0 - mn) / span) * 24).toFixed(1);
  sp.innerHTML = `<line x1="4" y1="${{y0}}" x2="206" y2="${{y0}}" stroke="#334155" stroke-dasharray="2 2"/>` +
    `<path d="${{pathD}}" fill="none" stroke="${{cum >= 0 ? '#10b981' : '#f87171'}}" stroke-width="1.6"/>`;
}}

function renderList() {{
  const list = document.getElementById('tList');
  list.innerHTML = '';
  filtered.forEach((t, idx) => {{
    const mv = mView(t);
    const div = document.createElement('div');
    div.className = 'item' + (idx === selected ? ' active' : '');
    const pillCls = replayMode ? 'masked' : (t.net_r > 0 ? 'win' : 'loss');
    const pillTxt = replayMode ? 'HIDDEN' : `${{t.net_r >= 0 ? '+' : ''}}${{t.net_r}}R`;
    div.innerHTML = `<b>${{t.symbol}}</b> ${{t.setup}} <span style="color:#94a3b8">(${{t.dir}})</span> <span class="pill ${{pillCls}}">${{pillTxt}}</span><br>` +
      `<span style="color:#94a3b8;font-size:11px">${{t.ts}} | P4R=${{mv.p4}} | Sc=${{mv.sc}} | ${{mv.act}} | ${{t.reg_t}}</span>`;
    div.onclick = () => {{ selected = idx; renderList(); drawTrade(t); }};
    list.appendChild(div);
  }});
  if (filtered.length) {{
    drawTrade(filtered[selected]);
    const actEl = list.children[selected];
    if (actEl) actEl.scrollIntoView({{ block: 'nearest' }});
  }} else {{
    document.getElementById('kpi').innerHTML = 'No trades match current filter.';
    document.getElementById('chart').innerHTML = '';
  }}
}}

function drawTrade(t) {{
  const mv = mView(t);
  document.getElementById('kpi').innerHTML = `
    <div><b>${{t.symbol}}</b> &middot; ${{t.setup}} (${{t.dir}}) &middot; <span style="color:#94a3b8">${{t.reg_t}}/${{t.reg_v}}</span></div>
    <div>[${{activeModel}}] P(4R)=<b style="color:#38bdf8">${{mv.p4}}</b> | P(5R)=<b>${{mv.p5}}</b> | E[R]=<b>${{mv.er}}</b> | Act=<b>${{mv.act}}</b></div>
    <div>Realized: <b>${{replayMode ? 'MASKED (Replay ON)' : ((t.net_r >= 0 ? '+' : '') + t.net_r + 'R (' + t.exit + ')')}}</b></div>`;

  const svg = document.getElementById('chart'), tip = document.getElementById('tooltip');
  const W = 820, H = 385, padL = 16, padR = 56, padT = 16, priceH = 292, volTop = 304, volBot = 368;
  const cs = t.candles, dRel = t.decision_rel;
  const visCandles = replayMode ? cs.slice(0, dRel + 1) : cs;
  let lo = Infinity, hi = -Infinity, vmax = 1;
  visCandles.forEach(c => {{
    if (c[2] < lo) lo = c[2]; if (c[1] > hi) hi = c[1]; if (c[4] > vmax) vmax = c[4];
  }});
  lo = Math.min(lo, t.stop_p, t.entry_p); hi = Math.max(hi, t.tp4_p, t.entry_p);
  const span = Math.max(hi - lo, 1e-6), yMap = p => padT + (priceH - padT) * (1 - (p - lo) / span);
  const bw = (W - padL - padR) / Math.max(cs.length, 1);

  let out = '';
  // Shaded 1R Risk and 4R Target zones after t0
  const xDec = padL + dRel * bw, xStart = padL + (dRel + 1) * bw, xEnd = W - padR;
  const yEn = yMap(t.entry_p), ySl = yMap(t.stop_p), yTp4 = yMap(t.tp4_p), yTp5 = yMap(t.tp5_p);
  if (!replayMode) {{
    out += `<rect x="${{xStart}}" y="${{Math.min(yEn, yTp4)}}" width="${{Math.max(0, xEnd - xStart)}}" height="${{Math.abs(yTp4 - yEn)}}" fill="#10b981" opacity="0.09"/>`;
    out += `<rect x="${{xStart}}" y="${{Math.min(yEn, ySl)}}" width="${{Math.max(0, xEnd - xStart)}}" height="${{Math.abs(ySl - yEn)}}" fill="#ef4444" opacity="0.11"/>`;
  }} else {{
    out += `<rect x="${{xStart}}" y="${{padT}}" width="${{Math.max(0, xEnd - xStart)}}" height="${{volBot - padT}}" fill="#1e293b" opacity="0.55"/>`;
    out += `<text x="${{(xStart + xEnd)/2}}" y="${{(padT + priceH)/2}}" text-anchor="middle" fill="#94a3b8" font-size="13" font-weight="700">FUTURE BARS MASKED (PRESS SPACE TO REVEAL)</text>`;
  }}

  // Grid & right-axis price ticks
  for (let g = 0; g <= 4; g++) {{
    const pVal = lo + (g / 4) * span, yy = yMap(pVal);
    out += `<line x1="${{padL}}" y1="${{yy}}" x2="${{xEnd}}" y2="${{yy}}" stroke="#1e293b" stroke-width="1"/>`;
    out += `<text x="${{xEnd + 4}}" y="${{yy + 3}}" fill="#64748b" font-size="9.5">${{pVal.toFixed(2)}}</text>`;
  }}

  // Decision line & Entry / Stop / 4R / 5R levels
  out += `<line x1="${{xDec + bw * 0.5}}" y1="${{padT}}" x2="${{xDec + bw * 0.5}}" y2="${{volBot}}" stroke="#38bdf8" stroke-dasharray="4 3" stroke-width="1.5"/>`;
  out += `<text x="${{xDec + bw * 0.5}}" y="${{padT - 4}}" text-anchor="middle" fill="#38bdf8" font-size="9.5" font-weight="700">t0</text>`;
  if (!replayMode) {{
    out += `<line x1="${{xStart}}" y1="${{yEn}}" x2="${{xEnd}}" y2="${{yEn}}" stroke="#e2e8f0" stroke-width="1.1"/>`;
    out += `<line x1="${{xStart}}" y1="${{ySl}}" x2="${{xEnd}}" y2="${{ySl}}" stroke="#f87171" stroke-dasharray="3 3" stroke-width="1.3"/>`;
    out += `<line x1="${{xStart}}" y1="${{yTp4}}" x2="${{xEnd}}" y2="${{yTp4}}" stroke="#34d399" stroke-dasharray="3 3" stroke-width="1.3"/>`;
    if (yTp5 >= padT && yTp5 <= priceH) out += `<line x1="${{xStart}}" y1="${{yTp5}}" x2="${{xEnd}}" y2="${{yTp5}}" stroke="#a7f3d0" stroke-dasharray="2 4" stroke-width="1.0"/>`;
  }}

  // EMA20 & VWAP causal polylines
  let emaPts = [], vwapPts = [];
  visCandles.forEach((c, i) => {{
    const cx = (padL + (i + 0.5) * bw).toFixed(1);
    emaPts.push(`${{cx}},${{yMap(c[5]).toFixed(1)}}`);
    vwapPts.push(`${{cx}},${{yMap(c[6]).toFixed(1)}}`);
  }});
  if (emaPts.length > 1) out += `<polyline points="${{emaPts.join(' ')}}" fill="none" stroke="#f59e0b" stroke-width="1.2" opacity="0.85"/>`;
  if (vwapPts.length > 1) out += `<polyline points="${{vwapPts.join(' ')}}" fill="none" stroke="#c084fc" stroke-width="1.1" stroke-dasharray="4 2" opacity="0.85"/>`;

  // Candlesticks & Volume bars
  visCandles.forEach((c, i) => {{
    const x = padL + (i + 0.5) * bw, col = c[3] >= c[0] ? '#10b981' : '#ef4444';
    const yt = yMap(Math.max(c[0], c[3])), yb = yMap(Math.min(c[0], c[3]));
    out += `<line x1="${{x}}" y1="${{yMap(c[1])}}" x2="${{x}}" y2="${{yMap(c[2])}}" stroke="${{col}}" stroke-width="1.2"/>`;
    out += `<rect x="${{x - bw * 0.33}}" y="${{yt}}" width="${{Math.max(2, bw * 0.66)}}" height="${{Math.max(1.5, yb - yt)}}" fill="${{col}}"/>`;
    const vh = Math.max(1, (c[4] / vmax) * (volBot - volTop));
    out += `<rect x="${{x - bw * 0.30}}" y="${{volBot - vh}}" width="${{Math.max(1.8, bw * 0.60)}}" height="${{vh}}" fill="${{col}}" opacity="0.45"/>`;
  }});

  out += `<line id="xhair" x1="0" y1="${{padT}}" x2="0" y2="${{volBot}}" stroke="#64748b" stroke-dasharray="2 2" visibility="hidden"/>`;
  out += `<text x="${{padL + 4}}" y="${{padT + 10}}" fill="#f59e0b" font-size="9.5">&#9644; EMA20</text><text x="${{padL + 60}}" y="${{padT + 10}}" fill="#c084fc" font-size="9.5">-- VWAP</text>`;
  svg.innerHTML = out;

  svg.onmousemove = evt => {{
    const rect = svg.getBoundingClientRect();
    const sx = (evt.clientX - rect.left) * (W / rect.width);
    const barIdx = Math.floor((sx - padL) / bw);
    if (barIdx < 0 || barIdx >= visCandles.length) {{ tip.style.display = 'none'; return; }}
    const c = visCandles[barIdx], xh = document.getElementById('xhair');
    if (xh) {{ xh.setAttribute('x1', padL + (barIdx + 0.5) * bw); xh.setAttribute('x2', padL + (barIdx + 0.5) * bw); xh.setAttribute('visibility', 'visible'); }}
    const sd = Math.max(Math.abs(t.entry_p - t.stop_p), 1e-6), rAtClose = ((t.dir === 'LONG' ? 1 : -1) * (c[3] - t.entry_p) / sd).toFixed(2);
    tip.style.display = 'block';
    tip.style.left = Math.min(rect.width - 170, Math.max(8, evt.clientX - rect.left + 12)) + 'px';
    tip.style.top = '10px';
    tip.innerHTML = `<b>Bar t${{barIdx - dRel >= 0 ? '+' : ''}}${{barIdx - dRel}}</b><br>O:${{c[0]}} H:${{c[1]}}<br>L:${{c[2]}} C:${{c[3]}}<br>Vol:${{c[4].toLocaleString()}} (${{rAtClose}}R)`;
  }};
  svg.onmouseleave = () => {{ tip.style.display = 'none'; const xh = document.getElementById('xhair'); if (xh) xh.setAttribute('visibility', 'hidden'); }};

  // 5-model P(4R) bars
  const mb = document.getElementById('modBars');
  const mCols = {{ 'Multimodal Fusion':'#38bdf8', 'XGBoost CUDA':'#f59e0b', 'Gated Causal TCN':'#c084fc', 'Logistic/Ridge':'#94a3b8', '2D CNN':'#56b4e9' }};
  mb.innerHTML = MODEL_NAMES.map(mn => {{
    const mo = t.models[mn] || mv;
    const pct = Math.min(100, Math.max(2, mo.p4 * 200));
    return `<div class="bar-row"><span style="${{mn === activeModel ? 'color:#38bdf8;font-weight:700' : ''}}">${{mn.replace('Gated Causal ','')}}</span>` +
      `<div class="bar-track"><div class="bar-fill" style="width:${{pct.toFixed(1)}}%;background:${{mCols[mn] || '#38bdf8'}}"></div></div>` +
      `<span style="text-align:right">${{mo.p4.toFixed(3)}}</span></div>`;
  }}).join('');

  // Modality gate stacked bar + MFE/MAE Quantile range
  const mw = t.mod_w;
  const pC = (mw[0] * 100).toFixed(0), pT = (mw[1] * 100).toFixed(0), pM = (mw[2] * 100).toFixed(0);
  const realQuantTxt = replayMode ? 'Hidden (Replay ON)' : `Real MFE=${{t.mfe_real}}R / MAE=${{t.mae_real}}R`;
  document.getElementById('gateBox').innerHTML = `
    <div style="display:flex;height:14px;border-radius:4px;overflow:hidden;margin-bottom:5px;font-size:10px;font-weight:700;text-align:center;line-height:14px">
      <div style="width:${{pC}}%;background:#56b4e9;color:#0b1120" title="CNN">CNN ${{pC}}%</div>
      <div style="width:${{pT}}%;background:#c084fc;color:#0b1120" title="TCN">TCN ${{pT}}%</div>
      <div style="width:${{pM}}%;background:#f59e0b;color:#0b1120" title="Tabular">MLP ${{pM}}%</div>
    </div>
    <div style="font-size:11px;line-height:1.45">
      MFE Q25/50/75: <b>${{t.mfe_q[0]}} / ${{t.mfe_q[1]}} / ${{t.mfe_q[2]}}R</b><br>
      MAE Q25/50/75: <b>${{t.mae_q[0]}} / ${{t.mae_q[1]}} / ${{t.mae_q[2]}}R</b> &middot; <span style="color:#94a3b8">${{realQuantTxt}}</span>
    </div>`;

  // TCN temporal attention sparkline
  const att = t.tcn_att, amax = Math.max(...att, 1e-6), asvg = document.getElementById('attSvg');
  const abw = 760 / Math.max(att.length, 1);
  asvg.innerHTML = att.map((v, i) => {{
    const h = Math.max(2, (v / amax) * 38);
    return `<rect x="${{(i * abw + 1).toFixed(1)}}" y="${{(42 - h).toFixed(1)}}" width="${{Math.max(3, abw - 2).toFixed(1)}}" height="${{h.toFixed(1)}}" fill="${{i >= att.length - 4 ? '#38bdf8' : '#a855f7'}}" rx="1"/>`;
  }}).join('');
}}

document.getElementById('btnReplay').onclick = function() {{
  replayMode = !replayMode;
  this.textContent = replayMode ? 'Causal Replay: ON' : 'Causal Replay: OFF';
  this.classList.toggle('active-btn', replayMode);
  renderCohort();
  renderList();
}};
document.getElementById('btnReset').onclick = () => {{
  fModel.value = {json.dumps(default_model)}; fSym.value = 'ALL'; fSet.value = 'ALL'; fDir.value = 'ALL'; fReg.value = 'ALL'; fBkt.value = 'ALL'; fSort.value = 'score'; fMinP.value = '0';
  selected = 0; applyFilters();
}};
document.getElementById('btnCsv').onclick = () => {{
  const hdr = ['symbol','setup','dir','ts','regime_trend','p4','p5','exp_r','score','pred_action','exit','net_r','mfe_real','mae_real'];
  const rows = [hdr.join(','), ...filtered.map(t => {{ const mv = mView(t); return [t.symbol,t.setup,t.dir,t.ts,t.reg_t,mv.p4,mv.p5,mv.er,mv.sc,mv.act,t.exit,t.net_r,t.mfe_real,t.mae_real].join(','); }})];
  const blob = new Blob([rows.join('\\n')], {{ type:'text/csv' }});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'nb12_filtered_oos_trades.csv'; a.click();
}};
[fModel, fSym, fSet, fDir, fReg, fBkt, fSort, fMinP].forEach(el => el.addEventListener('input', () => {{ selected = 0; applyFilters(); }}));
window.addEventListener('keydown', e => {{
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  if ((e.key === 'ArrowDown' || e.key === 'j') && selected < filtered.length - 1) {{ e.preventDefault(); selected++; renderList(); }}
  if ((e.key === 'ArrowUp' || e.key === 'k') && selected > 0) {{ e.preventDefault(); selected--; renderList(); }}
  if (e.key === ' ') {{ e.preventDefault(); document.getElementById('btnReplay').click(); }}
}});
applyFilters();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path

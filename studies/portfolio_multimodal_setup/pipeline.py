"""Staged, dependency-gated pipeline runner (Stages 0-9) for Portfolio Notebook 12 (v2 Anti-Overfit)."""
from __future__ import annotations

import gc
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from studies.portfolio_multimodal_setup.config import (
    ARTIFACTS_DIR,
    VAR_DIR,
    GPUProfiler,
    StudyConfig,
    detect_hardware,
    set_all_seeds,
)
from studies.portfolio_multimodal_setup.data import AssetDataset, load_all_datasets
from studies.portfolio_multimodal_setup.evaluation import (
    SplitBundle,
    build_purged_splits,
    compute_generalization_tables,
    evaluate_model_predictions,
    run_null_and_multiplicity_checks,
)
from studies.portfolio_multimodal_setup.features import (
    ComputedFeatureBundle,
    compute_feature_bundle,
    extract_multimodal_tensors,
    run_future_mutation_audit,
    save_tensor_cache,
)
from studies.portfolio_multimodal_setup.models import (
    MultimodalSetupNet,
    ProbabilityCalibrator,
    TrainOnlyPreprocessor,
    apply_calibrated_quality_score,
    compute_gradcam,
    compute_sample_uniqueness_weights,
    fit_action_thresholds,
    fit_gbdt_model,
    fit_logistic_ridge_model,
    fit_optimal_score_blend,
    fit_predict_gbdt,
    fit_predict_logistic_ridge,
    predict_torch_model,
    train_torch_model,
)
from studies.portfolio_multimodal_setup.plots import (
    build_offline_trade_inspector_html,
    plot_01_architecture_diagram,
    plot_02_synthetic_controls_validation,
    plot_03_precision_coverage_4r_5r,
    plot_04_calibration_reliability,
    plot_05_equity_drawdown_costs,
    plot_06_generalization_heatmaps,
    plot_07_ablations_and_gpu_profile,
    plot_08_gradcam_visual_attribution,
    plot_09_temporal_and_modality_attribution,
    plot_10_latent_space_embeddings,
    plot_11_trade_review_winners_vs_failures,
    plot_12_walkthrough_60s_card,
)
from studies.portfolio_multimodal_setup.setups_labels import SETUP_FAMILIES, OutcomeCube, build_outcome_cube

from algosoa.evidence.ledger import TrialLedger

STAGE_ORDER: tuple[str, ...] = (
    "stage_0_setup",
    "stage_1_data",
    "stage_2_features_causality",
    "stage_3_setups_outcomes",
    "stage_4_purged_splits",
    "stage_5_synthetic_controls",
    "stage_6_baselines_gpu_bench",
    "stage_7_multimodal_ablations_cal",
    "stage_8_frozen_oos",
    "stage_9_visuals_walkthrough",
)

# Recorded v1 baseline (config_hash=d664d94eb1ce8f2d, 19 trials) for transparent v1 vs v2 delta tracking
V1_BASELINE_OOS: dict[str, dict[str, float]] = {
    "Logistic/Ridge": {
        "auc_4r": 0.5167,
        "ece_cal": 0.0130,
        "action_f1": 0.238,
        "top20_prec_4r": 0.2248,
        "net_r_1x": -0.0211,
        "net_r_2x": -0.1609,
        "bt_cum_r": 97.97,
        "bt_max_dd": -70.00,
        "holm_p": 0.9875,
    },
    "XGBoost CUDA": {
        "auc_4r": 0.5279,
        "ece_cal": 0.0157,
        "action_f1": 0.236,
        "top20_prec_4r": 0.2366,
        "net_r_1x": 0.0682,
        "net_r_2x": -0.0542,
        "bt_cum_r": 128.59,
        "bt_max_dd": -73.89,
        "holm_p": 0.1247,
    },
    "2D CNN": {
        "auc_4r": 0.4886,
        "ece_cal": 0.0043,
        "action_f1": 0.236,
        "top20_prec_4r": 0.2063,
        "net_r_1x": -0.1296,
        "net_r_2x": -0.2737,
        "bt_cum_r": -151.50,
        "bt_max_dd": -90.26,
        "holm_p": 0.9875,
    },
    "Gated Causal TCN": {
        "auc_4r": 0.5256,
        "ece_cal": 0.0096,
        "action_f1": 0.236,
        "top20_prec_4r": 0.2120,
        "net_r_1x": 0.0415,
        "net_r_2x": -0.0610,
        "bt_cum_r": 116.37,
        "bt_max_dd": -70.58,
        "holm_p": 0.2294,
    },
    "Multimodal Fusion": {
        "auc_4r": 0.5022,
        "ece_cal": 0.0178,
        "action_f1": 0.236,
        "top20_prec_4r": 0.2176,
        "net_r_1x": -0.0705,
        "net_r_2x": -0.2096,
        "bt_cum_r": -60.42,
        "bt_max_dd": -80.00,
        "holm_p": 0.9875,
    },
}


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("portfolio_nb12")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(fh)
    return logger


@dataclass
class AssetPrepared:
    asset: AssetDataset
    bundle: ComputedFeatureBundle
    cube: OutcomeCube
    x_tab: np.ndarray
    x_seq: np.ndarray
    x_img: np.ndarray


@dataclass
class MultiAssetCorpus:
    events_df: pd.DataFrame
    x_tab: np.ndarray
    x_seq: np.ndarray
    x_img: np.ndarray
    tabular_cols: list[str]
    bars_by_symbol: dict[str, pd.DataFrame]


def _assemble_corpus(prepared_list: list[AssetPrepared], symbol_vocab: tuple[str, ...]) -> MultiAssetCorpus:
    """Pool multiple assets chronologically, adding causal symbol & setup one-hot indicators + regime tags."""
    dfs: list[pd.DataFrame] = []
    tab_list: list[np.ndarray] = []
    seq_list: list[np.ndarray] = []
    img_list: list[np.ndarray] = []
    bars_by_symbol: dict[str, pd.DataFrame] = {}

    extra_names = [f"sym__{s}" for s in symbol_vocab] + [f"setup__{f}" for f in SETUP_FAMILIES] + ["dir_sign"]
    base_cols = prepared_list[0].bundle.tabular_cols

    for prep in prepared_list:
        ev = prep.cube.events_df.copy()
        if ev.empty:
            continue
        bars_by_symbol[prep.asset.symbol] = prep.asset.bars_15m
        idx_arr = ev["bar_idx"].to_numpy(dtype=np.int64)
        fdf = prep.bundle.feat_df.iloc[idx_arr]

        atr_rk = fdf["atr_pct_rank"].to_numpy()
        htf_t = fdf["htf1d_trend_z"].to_numpy()
        ev["regime_vol"] = np.where(atr_rk < 0.33, "LOW_VOL", np.where(atr_rk > 0.67, "HIGH_VOL", "MID_VOL"))
        ev["regime_trend"] = np.where(htf_t > 0.25, "BULL", np.where(htf_t < -0.25, "BEAR", "CHOP"))

        n = len(ev)
        extra = np.zeros((n, len(extra_names)), dtype=np.float32)
        if prep.asset.symbol in symbol_vocab:
            extra[:, symbol_vocab.index(prep.asset.symbol)] = 1.0
        s_off = len(symbol_vocab)
        fams = ev["setup_family"].to_numpy()
        for fi, fam in enumerate(SETUP_FAMILIES):
            extra[fams == fam, s_off + fi] = 1.0
        extra[:, -1] = ev["direction"].to_numpy(dtype=np.float32)

        dfs.append(ev)
        tab_list.append(np.hstack([prep.x_tab, extra]))
        seq_list.append(prep.x_seq)
        img_list.append(prep.x_img)

    pooled_df = pd.concat(dfs, ignore_index=True)
    order = np.argsort(pd.to_datetime(pooled_df["timestamp"], utc=True).to_numpy(), kind="stable")
    pooled_df = pooled_df.iloc[order].reset_index(drop=True)
    x_tab = np.vstack(tab_list)[order]
    x_seq = np.vstack(seq_list)[order]
    x_img = np.vstack(img_list)[order]

    return MultiAssetCorpus(
        events_df=pooled_df,
        x_tab=x_tab,
        x_seq=x_seq,
        x_img=x_img,
        tabular_cols=list(base_cols) + extra_names,
        bars_by_symbol=bars_by_symbol,
    )


def _targets_dict(df: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "hit_2r": df["hit_2r"].to_numpy(dtype=np.int64),
        "hit_4r": df["hit_4r"].to_numpy(dtype=np.int64),
        "hit_5r": df["hit_5r"].to_numpy(dtype=np.int64),
        "r_net_4r_1x": df["r_net_4r_1x"].to_numpy(dtype=np.float32),
        "mfe_r": df["mfe_r"].to_numpy(dtype=np.float32),
        "mae_r": df["mae_r"].to_numpy(dtype=np.float32),
        "action_label": df["action_label"].to_numpy(dtype=np.int64),
    }


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5


def _spearman_ic(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return 0.0
    ra = np.argsort(np.argsort(a, kind="mergesort"), kind="mergesort").astype(np.float64)
    rb = np.argsort(np.argsort(b, kind="mergesort"), kind="mergesort").astype(np.float64)
    c = float(np.corrcoef(ra, rb)[0, 1])
    return 0.0 if np.isnan(c) else c


def _wf_opt_score(fold_aucs: list[float], fold_gaps: list[float], fold_ics: list[float]) -> float:
    mean_auc = float(np.mean(fold_aucs))
    std_auc = float(np.std(fold_aucs))
    mean_gap = float(np.mean(fold_gaps))
    mean_ic = float(np.mean(fold_ics))
    return mean_auc - 0.20 * max(0.0, mean_gap - 0.03) - 0.15 * std_auc + 0.10 * mean_ic


@dataclass
class PipelineState:
    cfg: StudyConfig
    var_dir: Path = VAR_DIR
    artifacts_dir: Path = ARTIFACTS_DIR
    hardware: dict[str, Any] = field(default_factory=dict)
    profiler: GPUProfiler | None = None
    ledger: TrialLedger = field(default_factory=lambda: TrialLedger("portfolio_nb12_multimodal_v2"))
    logger: logging.Logger | None = None
    gates: dict[str, dict[str, Any]] = field(default_factory=dict)

    datasets: dict[str, Any] = field(default_factory=dict)
    bundles: dict[str, ComputedFeatureBundle] = field(default_factory=dict)
    causality_audit: dict[str, Any] = field(default_factory=dict)
    prepared: dict[str, AssetPrepared] = field(default_factory=dict)

    synth_pos_corpus: MultiAssetCorpus | None = None
    synth_neg_corpus: MultiAssetCorpus | None = None
    real_corpus: MultiAssetCorpus | None = None
    btc_corpus: MultiAssetCorpus | None = None

    synth_pos_split: SplitBundle | None = None
    synth_neg_split: SplitBundle | None = None
    real_split: SplitBundle | None = None

    synth_pos_evals: dict[str, dict[str, Any]] = field(default_factory=dict)
    synth_neg_evals: dict[str, dict[str, Any]] = field(default_factory=dict)

    real_wf_preds: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    real_wf_evals: dict[str, dict[str, Any]] = field(default_factory=dict)
    best_configs: dict[str, dict[str, Any]] = field(default_factory=dict)
    hpo_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    overfit_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    gpu_bench_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    ablation_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    seed_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    frozen_bundle: dict[str, Any] = field(default_factory=dict)

    oos_preds: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    oos_evals: dict[str, dict[str, Any]] = field(default_factory=dict)
    v1_vs_v2_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    btc_eval: dict[str, Any] | None = None
    null_report: dict[str, Any] = field(default_factory=dict)
    gen_tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    artifact_paths: dict[str, str] = field(default_factory=dict)
    final_summary: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.var_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.profiler = GPUProfiler(self.cfg.device)
        self.logger = _setup_logger(self.var_dir / "logs" / "run.log")

    def require_pass(self, stage_name: str) -> None:
        idx = STAGE_ORDER.index(stage_name)
        for prev in STAGE_ORDER[:idx]:
            gate = self.gates.get(prev)
            if not gate or gate.get("status") != "PASS":
                raise RuntimeError(f"Dependency gate failed: {stage_name} requires {prev} == PASS")

    def record_gate(self, stage_name: str, status: str, metrics: dict[str, Any], notes: list[str]) -> dict[str, Any]:
        payload = {
            "stage": stage_name,
            "status": status,
            "run_version": self.cfg.run_version,
            "config_hash": self.cfg.config_hash(),
            "mode": self.cfg.mode,
            "metrics": metrics,
            "notes": notes,
        }
        self.gates[stage_name] = payload
        gate_path = self.var_dir / f"{stage_name}_gate.json"
        gate_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        if self.logger is not None:
            self.logger.info("[%s] %s | %s", stage_name, status, json.dumps(metrics, default=str))
        if status != "PASS":
            raise RuntimeError(f"Stage {stage_name} FAILED gate: {notes}")
        return payload


def run_stage_0(st: PipelineState) -> dict[str, Any]:
    set_all_seeds(st.cfg.seed)
    st.hardware = detect_hardware()

    # Carry forward all 19 v1 baseline trials into cumulative TrialLedger before running any new HPO
    if len(st.ledger) == 0:
        for t_i in range(st.cfg.prior_v1_trials):
            st.ledger.record(
                parameters={"source_run": "v1_d664d94eb1ce8f2d", "prior_trial_idx": t_i + 1},
                objectives={"carried_over": 1},
                stage="prior_v1_baseline",
            )

    arch_png = plot_01_architecture_diagram(st.artifacts_dir / "01_architecture_diagram.png")
    st.artifact_paths["01_architecture_diagram"] = str(arch_png)
    ok = (st.cfg.mode == "smoke") or bool(st.hardware["cuda_available"])
    metrics = {
        "mode": st.cfg.mode,
        "run_version": st.cfg.run_version,
        "device": str(st.cfg.device),
        "amp_dtype": str(st.cfg.amp_dtype),
        "gpu_name": st.hardware["gpu_name"],
        "gpu_vram_mb": st.hardware["gpu_vram_mb"],
        "cpu_count": st.hardware["cpu_count"],
        "ram_gb": st.hardware["ram_gb"],
        "config_hash": st.cfg.config_hash(),
        "prior_v1_trials_seeded": len(st.ledger),
    }
    return st.record_gate("stage_0_setup", "PASS" if ok else "FAIL", metrics, ["Hardware probe, frozen config & cumulative v1 trial ledger"])


def run_stage_1(st: PipelineState) -> dict[str, Any]:
    st.require_pass("stage_1_data")
    assert st.profiler is not None
    with st.profiler.track("stage_1_polars_load"):
        st.datasets = load_all_datasets(st.cfg)

    all_assets: list[AssetDataset] = [st.datasets["synth_pos"], st.datasets["synth_neg"]] + list(
        st.datasets["real_assets"].values()
    )
    q_ok = all(a.quality_ok and len(a.bars_15m) > 200 for a in all_assets)
    summary = {
        a.symbol: {
            "n_15m": a.n_15m_rows,
            "exposure": a.exposure_status,
            "quality_ok": a.quality_ok,
            "zero_vol_share": round(float((a.bars_15m["Volume"] <= 0).mean()), 4),
        }
        for a in all_assets
    }
    return st.record_gate(
        "stage_1_data",
        "PASS" if q_ok else "FAIL",
        {"assets": summary, "ledger_checked": ["CORE-025", "CORE-021", "Exposure", "Known defects"]},
        ["Polars load & quality checks (DATA-001: BTCUSD zero-volume bar share disclosed explicitly)"],
    )


def run_stage_2(st: PipelineState) -> dict[str, Any]:
    st.require_pass("stage_2_features_causality")
    assert st.profiler is not None
    vix = st.datasets.get("vix_daily")

    with st.profiler.track("stage_2_features_audit"):
        st.causality_audit = run_future_mutation_audit(
            st.datasets["synth_pos"], lookback=st.cfg.lookback_bars, img_size=st.cfg.image_size
        )
        for key, asset in [("SYNTH_POS", st.datasets["synth_pos"]), ("SYNTH_NEG", st.datasets["synth_neg"])]:
            st.bundles[key] = compute_feature_bundle(asset, vix_daily=None, use_core_factory=True)
        for sym, asset in st.datasets["real_assets"].items():
            st.bundles[sym] = compute_feature_bundle(asset, vix_daily=(vix if sym != st.cfg.zero_shot_symbol else None), use_core_factory=True)

    passed = bool(st.causality_audit["passed"])
    return st.record_gate("stage_2_features_causality", "PASS" if passed else "FAIL", st.causality_audit, ["Future-mutation causality audit + leaky positive control"])


def run_stage_3(st: PipelineState) -> dict[str, Any]:
    st.require_pass("stage_3_setups_outcomes")
    assert st.profiler is not None
    all_parity_ok = True
    parity_summary: dict[str, Any] = {}

    with st.profiler.track("stage_3_setups_outcomes_rasterize"):
        assets_iter: list[tuple[str, AssetDataset]] = [
            ("SYNTH_POS", st.datasets["synth_pos"]),
            ("SYNTH_NEG", st.datasets["synth_neg"]),
        ] + list(st.datasets["real_assets"].items())

        for sym, asset in assets_iter:
            b = st.bundles[sym]
            cube = build_outcome_cube(asset, b, st.cfg, run_parity_check=True)
            xt, xs, xi = extract_multimodal_tensors(
                b, cube.bar_indices, lookback=st.cfg.lookback_bars, img_size=st.cfg.image_size
            )
            st.prepared[sym] = AssetPrepared(asset=asset, bundle=b, cube=cube, x_tab=xt, x_seq=xs, x_img=xi)
            all_parity_ok = all_parity_ok and cube.parity_ok
            parity_summary[sym] = {
                "n_events": len(cube.events_df),
                "hit_4r": round(float(cube.events_df["hit_4r"].mean()), 4) if len(cube.events_df) else 0.0,
                "hit_5r": round(float(cube.events_df["hit_5r"].mean()), 4) if len(cube.events_df) else 0.0,
                "parity_mismatches": cube.parity_mismatches,
                "parity_checked": cube.parity_checked,
            }

        st.synth_pos_corpus = _assemble_corpus([st.prepared["SYNTH_POS"]], ("SYNTH_POS",))
        st.synth_neg_corpus = _assemble_corpus([st.prepared["SYNTH_NEG"]], ("SYNTH_NEG",))
        save_tensor_cache(
            f"synth_pos_{st.cfg.config_hash()}",
            {"x_tab": st.synth_pos_corpus.x_tab[:64], "x_seq": st.synth_pos_corpus.x_seq[:64], "x_img": st.synth_pos_corpus.x_img[:64]},
            cache_dir=st.var_dir / "cache",
        )

        if st.cfg.mode == "gpu_full":
            eq_preps = [st.prepared[s] for s in st.cfg.equity_symbols]
            st.real_corpus = _assemble_corpus(eq_preps, st.cfg.equity_symbols)
            st.btc_corpus = _assemble_corpus([st.prepared[st.cfg.zero_shot_symbol]], st.cfg.equity_symbols)
            save_tensor_cache(
                f"real_meta_{st.cfg.config_hash()}",
                {"n_events": np.array([len(st.real_corpus.events_df)]), "bar_idx": st.real_corpus.events_df["bar_idx"].to_numpy()},
                cache_dir=st.var_dir / "cache",
            )
            # Release duplicate per-asset arrays & heavy Stage 1/2 intermediate DataFrames (keep parity counts + ema20/vwap overlays)
            for prep in st.prepared.values():
                prep.x_tab = np.empty((0, 0), dtype=np.float32)
                prep.x_seq = np.empty((0, 0, 0), dtype=np.float32)
                prep.x_img = np.empty((0, 0, 0, 0), dtype=np.uint8)
            for b in st.bundles.values():
                b.feat_df = b.feat_df[["ema20", "vwap"]].copy()
                b.seq_matrix = np.empty((0, 0), dtype=np.float32)
            st.datasets.clear()
            gc.collect()

    return st.record_gate("stage_3_setups_outcomes", "PASS" if all_parity_ok else "FAIL", parity_summary, ["7 setup detectors + 4R/5R pathwise cube + 200-row bar-walker parity"])


def run_stage_4(st: PipelineState) -> dict[str, Any]:
    st.require_pass("stage_4_purged_splits")
    assert st.synth_pos_corpus is not None and st.synth_neg_corpus is not None
    st.synth_pos_split = build_purged_splits(
        st.synth_pos_corpus.events_df,
        oos_start_ts=None,
        oos_fraction_fallback=0.35,
        n_wf_folds=3,
        embargo_bars=st.cfg.embargo_bars,
        min_train_events=60,
    )
    st.synth_neg_split = build_purged_splits(
        st.synth_neg_corpus.events_df,
        oos_start_ts=None,
        oos_fraction_fallback=0.35,
        n_wf_folds=3,
        embargo_bars=st.cfg.embargo_bars,
        min_train_events=60,
    )
    metrics: dict[str, Any] = {
        "synth_pos": st.synth_pos_split.integrity_report,
        "synth_neg": st.synth_neg_split.integrity_report,
    }
    if st.real_corpus is not None:
        st.real_split = build_purged_splits(
            st.real_corpus.events_df,
            oos_start_ts=pd.Timestamp(st.cfg.oos_start_date, tz="UTC"),
            n_wf_folds=st.cfg.n_wf_folds,
            embargo_bars=st.cfg.embargo_bars,
            min_train_events=500,
        )
        metrics["real_equities"] = st.real_split.integrity_report
    return st.record_gate("stage_4_purged_splits", "PASS", metrics, ["Chronological purged WF + 48-bar embargo + Frozen OOS verified"])


def _run_5_models_on_split(
    corpus: MultiAssetCorpus,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    *,
    cfg: StudyConfig,
    profiler: GPUProfiler | None,
    prefix: str,
    seed: int,
    max_epochs: int | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]], MultimodalSetupNet, TrainOnlyPreprocessor]:
    """Fit all 5 upgraded model families strictly on train, calibrate on val, evaluate on test."""
    prep = TrainOnlyPreprocessor(robust=True, drop_collinear=True).fit(corpus.x_tab[tr_idx], corpus.x_seq[tr_idx])
    xt_tr = prep.transform_tab(corpus.x_tab[tr_idx])
    xt_va = prep.transform_tab(corpus.x_tab[va_idx])
    xt_te = prep.transform_tab(corpus.x_tab[te_idx])
    xs_tr = prep.transform_seq(corpus.x_seq[tr_idx])
    xs_va = prep.transform_seq(corpus.x_seq[va_idx])
    xs_te = prep.transform_seq(corpus.x_seq[te_idx])
    xi_tr, xi_va, xi_te = corpus.x_img[tr_idx], corpus.x_img[va_idx], corpus.x_img[te_idx]

    y_tr = _targets_dict(corpus.events_df.iloc[tr_idx])
    y_va = _targets_dict(corpus.events_df.iloc[va_idx])
    df_va = corpus.events_df.iloc[va_idx].reset_index(drop=True)
    df_te = corpus.events_df.iloc[te_idx].reset_index(drop=True)

    eval_x_tab = {"val": xt_va, "test": xt_te}
    preds_te: dict[str, dict[str, np.ndarray]] = {}
    evals_te: dict[str, dict[str, Any]] = {}

    lr_out = fit_predict_logistic_ridge(xt_tr, y_tr, eval_x_tab, C=0.05, ridge_alpha=40.0, seed=seed)
    cal_lr4 = ProbabilityCalibrator.fit_best(lr_out["val"]["p_4r"], df_va["hit_4r"].to_numpy())
    cal_lr5 = ProbabilityCalibrator.fit_best(lr_out["val"]["p_5r"], df_va["hit_5r"].to_numpy())
    preds_te["Logistic/Ridge"] = lr_out["test"]
    evals_te["Logistic/Ridge"] = evaluate_model_predictions("Logistic/Ridge", lr_out["test"], df_te, calibrator_4r=cal_lr4, calibrator_5r=cal_lr5)

    gbdt_out, _ = fit_predict_gbdt(xt_tr, y_tr, xt_va, y_va, eval_x_tab, cfg=cfg, seed=seed)
    cal_gb4 = ProbabilityCalibrator.fit_best(gbdt_out["val"]["p_4r"], df_va["hit_4r"].to_numpy())
    cal_gb5 = ProbabilityCalibrator.fit_best(gbdt_out["val"]["p_5r"], df_va["hit_5r"].to_numpy())
    preds_te["XGBoost CUDA"] = gbdt_out["test"]
    evals_te["XGBoost CUDA"] = evaluate_model_predictions("XGBoost CUDA", gbdt_out["test"], df_te, calibrator_4r=cal_gb4, calibrator_5r=cal_gb5)

    neural_specs = [
        ("2D CNN", True, False, False),
        ("Gated Causal TCN", False, True, False),
        ("Multimodal Fusion", True, True, True),
    ]
    mm_model: MultimodalSetupNet | None = None
    for m_label, u_img, u_seq, u_tab in neural_specs:
        net, _ = train_torch_model(
            f"{prefix}_{m_label.replace(' ', '_')}",
            xt_tr, xs_tr, xi_tr, y_tr,
            xt_va, xs_va, xi_va, y_va,
            cfg=cfg,
            use_img=u_img,
            use_seq=u_seq,
            use_tab=u_tab,
            multitask=True,
            seed=seed,
            max_epochs=max_epochs,
            profiler=profiler,
        )
        p_va = predict_torch_model(net, xt_va, xs_va, xi_va, cfg=cfg, return_embeddings=False)
        p_te = predict_torch_model(net, xt_te, xs_te, xi_te, cfg=cfg, return_embeddings=(m_label == "Multimodal Fusion"))
        c4 = ProbabilityCalibrator.fit_best(p_va["p_4r"], df_va["hit_4r"].to_numpy())
        c5 = ProbabilityCalibrator.fit_best(p_va["p_5r"], df_va["hit_5r"].to_numpy())
        preds_te[m_label] = p_te
        evals_te[m_label] = evaluate_model_predictions(m_label, p_te, df_te, calibrator_4r=c4, calibrator_5r=c5)
        if m_label == "Multimodal Fusion":
            mm_model = net
        else:
            del net
            if cfg.device.type == "cuda":
                torch.cuda.empty_cache()

    assert mm_model is not None
    return preds_te, evals_te, mm_model, prep


def run_stage_5(st: PipelineState) -> dict[str, Any]:
    """Run Stage 5: Synthetic Positive & Negative Controls across all 5 upgraded model families."""
    st.require_pass("stage_5_synthetic_controls")
    assert st.synth_pos_corpus is not None and st.synth_pos_split is not None
    assert st.synth_neg_corpus is not None and st.synth_neg_split is not None

    def _dev_tr_va(sp: SplitBundle) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dev = sp.dev_indices
        cut = int(len(dev) * 0.75)
        return dev[: max(40, cut - 15)], dev[cut:], sp.oos_indices

    tr_p, va_p, te_p = _dev_tr_va(st.synth_pos_split)
    _, st.synth_pos_evals, mm_pos, _ = _run_5_models_on_split(
        st.synth_pos_corpus, tr_p, va_p, te_p, cfg=st.cfg, profiler=st.profiler, prefix="synth_pos", seed=st.cfg.seed
    )
    del mm_pos
    if st.cfg.device.type == "cuda":
        torch.cuda.empty_cache()

    tr_n, va_n, te_n = _dev_tr_va(st.synth_neg_split)
    _, st.synth_neg_evals, mm_neg, _ = _run_5_models_on_split(
        st.synth_neg_corpus, tr_n, va_n, te_n, cfg=st.cfg, profiler=st.profiler, prefix="synth_neg", seed=st.cfg.seed + 1
    )
    del mm_neg
    if st.cfg.device.type == "cuda":
        torch.cuda.empty_cache()

    fig2 = plot_02_synthetic_controls_validation(
        st.synth_pos_evals, st.synth_neg_evals, st.causality_audit, st.artifacts_dir / "02_synthetic_controls_validation.png"
    )
    st.artifact_paths["02_synthetic_controls_validation"] = str(fig2)

    pos_mm_auc = st.synth_pos_evals["Multimodal Fusion"]["auc_4r"]
    pos_mm_net = st.synth_pos_evals["Multimodal Fusion"]["top20_mean_net_r_4r"]
    pos_best_uni = max(
        st.synth_pos_evals[m]["auc_4r"] for m in ("Logistic/Ridge", "XGBoost CUDA", "2D CNN", "Gated Causal TCN")
    )
    neg_aucs = [st.synth_neg_evals[m]["auc_4r"] for m in st.synth_neg_evals]
    neg_mm_auc = st.synth_neg_evals["Multimodal Fusion"]["auc_4r"]

    tol = 0.085 if st.cfg.mode == "smoke" else 0.06
    pos_ok = (pos_mm_auc >= 0.72) and (pos_mm_auc >= pos_best_uni - 0.015) and (pos_mm_net > 0.25)
    neg_ok = all(abs(a - 0.50) <= tol for a in neg_aucs) and (abs(float(np.mean(neg_aucs)) - 0.50) <= 0.045) and (abs(neg_mm_auc - 0.50) <= 0.06)
    notes = []
    if not pos_ok:
        notes.append(f"Positive control gate failed: mm_auc={pos_mm_auc:.3f}, best_uni={pos_best_uni:.3f}, net_r={pos_mm_net:.3f}")
    if not neg_ok:
        notes.append(f"Negative control gate failed: neg_aucs={[round(a, 3) for a in neg_aucs]}")
    if pos_ok and neg_ok:
        notes.append("Positive control: Multimodal rivals/matches top unimodal baselines; Negative control near 0.50 chance")

    metrics = {
        "pos_auc_by_model": {k: round(v["auc_4r"], 4) for k, v in st.synth_pos_evals.items()},
        "pos_top20_net_r": {k: round(v["top20_mean_net_r_4r"], 4) for k, v in st.synth_pos_evals.items()},
        "neg_auc_by_model": {k: round(v["auc_4r"], 4) for k, v in st.synth_neg_evals.items()},
        "neg_mm_auc": round(neg_mm_auc, 4),
    }
    for m_name, ev in st.synth_pos_evals.items():
        st.ledger.record(
            parameters={"stage": "stage_5_synth_pos", "model": m_name, "seed": st.cfg.seed},
            objectives={"auc_4r": ev["auc_4r"], "top20_net_r": ev["top20_mean_net_r_4r"]},
            stage="stage_5",
        )
    return st.record_gate("stage_5_synthetic_controls", "PASS" if (pos_ok and neg_ok) else "FAIL", metrics, notes)


def _prepare_fold_tab_cache(
    corpus: MultiAssetCorpus,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[tuple[int, bool, bool], dict[str, Any]]:
    """Precompute light tabular TrainOnlyPreprocessor & sample uniqueness weights per (fold, robust, drop_sym).

    Sequence/image tensors are sliced lazily per fold during neural HPO to avoid duplicating GBs in RAM.
    """
    sym_mask = np.array([c.startswith("sym__") for c in corpus.tabular_cols], dtype=bool)
    empty_seq = np.empty((1, corpus.x_seq.shape[1], corpus.x_seq.shape[2]), dtype=np.float32)
    cache: dict[tuple[int, bool, bool], dict[str, Any]] = {}
    for f_i, (tr_idx, va_idx) in enumerate(folds):
        df_tr = corpus.events_df.iloc[tr_idx]
        df_va = corpus.events_df.iloc[va_idx].reset_index(drop=True)
        y_tr = _targets_dict(df_tr)
        y_va = _targets_dict(df_va)
        uniq_w = compute_sample_uniqueness_weights(df_tr)
        for robust in (True, False):
            for drop_sym in (True, False):
                if (not robust) and drop_sym:
                    continue
                prep = TrainOnlyPreprocessor(
                    robust=robust,
                    drop_collinear=True,
                    drop_cols_mask=(sym_mask if drop_sym else None),
                ).fit(corpus.x_tab[tr_idx], empty_seq)
                cache[(f_i, robust, drop_sym)] = {
                    "tr_idx": tr_idx,
                    "va_idx": va_idx,
                    "df_va": df_va,
                    "xt_tr": prep.transform_tab(corpus.x_tab[tr_idx]),
                    "xt_va": prep.transform_tab(corpus.x_tab[va_idx]),
                    "y_tr": y_tr,
                    "y_va": y_va,
                    "uniq_w": uniq_w,
                    "n_tab_kept": prep.n_tab_out,
                }
    return cache


def _slice_fold_seq(
    corpus: MultiAssetCorpus,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    *,
    robust: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    prep_seq = TrainOnlyPreprocessor(robust=robust, drop_collinear=False).fit(
        corpus.x_tab[tr_idx[:64]], corpus.x_seq[tr_idx]
    )
    return prep_seq.transform_seq(corpus.x_seq[tr_idx]), prep_seq.transform_seq(corpus.x_seq[va_idx])


def _merge_oof_preds(fold_idxs: list[np.ndarray], fold_preds: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = [k for k in fold_preds[0] if k in ("p_4r", "p_5r", "p_2r", "exp_r", "mfe_q25", "mfe_q50", "mfe_q75", "mae_q25", "mae_q50", "mae_q75", "action_probs", "quality_score")]
    return {k: np.concatenate([fp[k] for fp in fold_preds]) for k in keys}


def run_stage_6(st: PipelineState) -> dict[str, Any]:
    """Run Stage 6: Dev Purged WF Anti-Overfitting HPO for Baselines + RTX 4060 GPU Benchmark."""
    st.require_pass("stage_6_baselines_gpu_bench")
    if st.cfg.mode == "smoke":
        st.gpu_bench_df = pd.DataFrame([{"batch_size": 64, "elapsed_s": 0.1, "samples_per_sec": 500.0, "peak_vram_mb": 0.0, "max_gpu_util_pct": 0.0}])
        st.hpo_df = pd.DataFrame([{"model": "smoke", "opt_score": 0.85, "mean_wf_auc4": 0.85, "mean_gap": 0.02}])
        return st.record_gate("stage_6_baselines_gpu_bench", "PASS", {"smoke_skip_real": True}, ["Smoke mode uses synthetic controls only"])

    assert st.real_corpus is not None and st.real_split is not None and st.profiler is not None
    corpus = st.real_corpus
    folds = st.real_split.wf_folds

    # 1. GPU Batch-size throughput benchmark on Fold -1
    tr0, va0 = folds[-1]
    prep0 = TrainOnlyPreprocessor(robust=True, drop_collinear=True).fit(corpus.x_tab[tr0], corpus.x_seq[tr0])
    xt_b, xs_b, xi_b = prep0.transform_tab(corpus.x_tab[tr0[:4096]]), prep0.transform_seq(corpus.x_seq[tr0[:4096]]), corpus.x_img[tr0[:4096]]
    yb = _targets_dict(corpus.events_df.iloc[tr0[:4096]])
    xt_bv, xs_bv, xi_bv = prep0.transform_tab(corpus.x_tab[va0[:1024]]), prep0.transform_seq(corpus.x_seq[va0[:1024]]), corpus.x_img[va0[:1024]]
    ybv = _targets_dict(corpus.events_df.iloc[va0[:1024]])

    bench_rows = []
    for bs in (64, 128, 256, 512):
        net, _ = train_torch_model(
            f"bench_bs{bs}",
            xt_b, xs_b, xi_b, yb, xt_bv, xs_bv, xi_bv, ybv,
            cfg=st.cfg, use_img=True, use_seq=True, use_tab=True, seed=st.cfg.seed,
            batch_size=bs, max_epochs=3, profiler=st.profiler,
        )
        rec = st.profiler.records[-1]
        bench_rows.append(
            {
                "batch_size": bs,
                "elapsed_s": rec["elapsed_s"],
                "samples_per_sec": rec["samples_per_sec"],
                "peak_vram_mb": rec["peak_vram_mb"],
                "max_gpu_util_pct": rec["max_gpu_util_pct"],
            }
        )
        del net
        torch.cuda.empty_cache()
    st.gpu_bench_df = pd.DataFrame(bench_rows)

    # 2. Precompute light tabular fold views for disciplined Dev-only WF HPO
    fold_cache = _prepare_fold_tab_cache(corpus, folds)
    hpo_rows: list[dict[str, Any]] = []

    # 2a. Logistic/Ridge HPO (6 configs across all 4 Dev WF folds)
    lr_grid = [
        {"C": 0.003, "ridge_alpha": 100.0, "robust": True, "drop_sym": True, "use_uniq": True},
        {"C": 0.01, "ridge_alpha": 60.0, "robust": True, "drop_sym": True, "use_uniq": True},
        {"C": 0.01, "ridge_alpha": 60.0, "robust": True, "drop_sym": False, "use_uniq": True},
        {"C": 0.05, "ridge_alpha": 40.0, "robust": True, "drop_sym": True, "use_uniq": True},
        {"C": 0.05, "ridge_alpha": 40.0, "robust": False, "drop_sym": False, "use_uniq": False},
        {"C": 0.25, "ridge_alpha": 25.0, "robust": True, "drop_sym": True, "use_uniq": False},
    ]
    best_lr_score = -1e9
    best_lr_cfg: dict[str, Any] = lr_grid[0]
    best_lr_oof: dict[str, np.ndarray] = {}
    best_lr_df = pd.DataFrame()
    best_lr_gap = 0.0

    for ci, cand in enumerate(lr_grid):
        f_aucs, f_gaps, f_ics, f_preds, f_dfs = [], [], [], [], []
        for f_i in range(len(folds)):
            fv = fold_cache[(f_i, cand["robust"], cand["drop_sym"])]
            sw = fv["uniq_w"] if cand["use_uniq"] else None
            lr_m = fit_logistic_ridge_model(fv["xt_tr"], fv["y_tr"], C=cand["C"], ridge_alpha=cand["ridge_alpha"], sample_weight=sw, seed=st.cfg.seed)
            p_tr = lr_m.predict(fv["xt_tr"])
            p_va = lr_m.predict(fv["xt_va"])
            au_tr = _safe_auc(fv["y_tr"]["hit_4r"], p_tr["p_4r"])
            au_va = _safe_auc(fv["y_va"]["hit_4r"], p_va["p_4r"])
            f_aucs.append(au_va)
            f_gaps.append(au_tr - au_va)
            f_ics.append(_spearman_ic(p_va["quality_score"], fv["y_va"]["r_net_4r_1x"]))
            f_preds.append(p_va)
            f_dfs.append(fv["df_va"])
        sc = _wf_opt_score(f_aucs, f_gaps, f_ics)
        row = {"model": "Logistic/Ridge", "trial": ci, "config": json.dumps(cand), "opt_score": round(sc, 5), "mean_wf_auc4": round(float(np.mean(f_aucs)), 5), "std_wf_auc4": round(float(np.std(f_aucs)), 5), "mean_gap": round(float(np.mean(f_gaps)), 5), "mean_ic": round(float(np.mean(f_ics)), 5)}
        hpo_rows.append(row)
        st.ledger.record(parameters={"stage": "stage_6_hpo", "model": "Logistic/Ridge", **cand}, objectives={"opt_score": sc, "mean_wf_auc4": float(np.mean(f_aucs)), "mean_gap": float(np.mean(f_gaps))}, stage="stage_6")
        if sc > best_lr_score:
            best_lr_score = sc
            best_lr_cfg = cand
            best_lr_oof = _merge_oof_preds([], f_preds)
            best_lr_df = pd.concat(f_dfs, ignore_index=True)
            best_lr_gap = float(np.mean(f_gaps))

    st.best_configs["Logistic/Ridge"] = best_lr_cfg
    st.real_wf_preds["Logistic/Ridge"] = best_lr_oof
    st.real_wf_evals["Logistic/Ridge"] = evaluate_model_predictions("Logistic/Ridge", best_lr_oof, best_lr_df)

    # 2b. XGBoost CUDA HPO (6 anti-overfit configs across all 4 Dev WF folds)
    xgb_grid = [
        {"max_depth": 2, "min_child_weight": 120, "reg_lambda": 40.0, "reg_alpha": 4.0, "colsample_bytree": 0.45, "subsample": 0.70, "learning_rate": 0.025, "robust": True, "drop_sym": True, "use_uniq": True},
        {"max_depth": 2, "min_child_weight": 200, "reg_lambda": 80.0, "reg_alpha": 6.0, "colsample_bytree": 0.40, "subsample": 0.65, "learning_rate": 0.025, "robust": True, "drop_sym": True, "use_uniq": True},
        {"max_depth": 3, "min_child_weight": 80, "reg_lambda": 30.0, "reg_alpha": 3.0, "colsample_bytree": 0.50, "subsample": 0.70, "learning_rate": 0.030, "robust": True, "drop_sym": True, "use_uniq": True},
        {"max_depth": 3, "min_child_weight": 100, "reg_lambda": 50.0, "reg_alpha": 4.0, "colsample_bytree": 0.45, "subsample": 0.70, "learning_rate": 0.025, "robust": True, "drop_sym": False, "use_uniq": True},
        {"max_depth": 3, "min_child_weight": 40, "reg_lambda": 15.0, "reg_alpha": 1.5, "colsample_bytree": 0.60, "subsample": 0.80, "learning_rate": 0.035, "robust": True, "drop_sym": False, "use_uniq": True},
        {"max_depth": 4, "min_child_weight": 60, "reg_lambda": 20.0, "reg_alpha": 2.0, "colsample_bytree": 0.55, "subsample": 0.75, "learning_rate": 0.030, "robust": True, "drop_sym": True, "use_uniq": False},
    ]
    best_gb_score = -1e9
    best_gb_cfg: dict[str, Any] = xgb_grid[0]
    best_gb_oof: dict[str, np.ndarray] = {}
    best_gb_df = pd.DataFrame()
    best_gb_gap = 0.0
    last_xchk: dict[str, float] = {}

    for ci, cand in enumerate(xgb_grid):
        f_aucs, f_gaps, f_ics, f_preds, f_dfs = [], [], [], [], []
        xp = {k: cand[k] for k in ("max_depth", "min_child_weight", "reg_lambda", "reg_alpha", "colsample_bytree", "subsample", "learning_rate")}
        for f_i in range(len(folds)):
            fv = fold_cache[(f_i, cand["robust"], cand["drop_sym"])]
            sw = fv["uniq_w"] if cand["use_uniq"] else None
            gb_m, xchk = fit_gbdt_model(fv["xt_tr"], fv["y_tr"], fv["xt_va"], fv["y_va"], cfg=st.cfg, xgb_params=xp, sample_weight=sw, seed=st.cfg.seed)
            last_xchk = xchk
            p_tr = gb_m.predict(fv["xt_tr"][: min(len(fv["xt_tr"]), 8192)])
            p_va = gb_m.predict(fv["xt_va"])
            au_tr = _safe_auc(fv["y_tr"]["hit_4r"][: min(len(fv["xt_tr"]), 8192)], p_tr["p_4r"])
            au_va = _safe_auc(fv["y_va"]["hit_4r"], p_va["p_4r"])
            f_aucs.append(au_va)
            f_gaps.append(au_tr - au_va)
            f_ics.append(_spearman_ic(p_va["quality_score"], fv["y_va"]["r_net_4r_1x"]))
            f_preds.append(p_va)
            f_dfs.append(fv["df_va"])
        sc = _wf_opt_score(f_aucs, f_gaps, f_ics)
        row = {"model": "XGBoost CUDA", "trial": ci, "config": json.dumps(cand), "opt_score": round(sc, 5), "mean_wf_auc4": round(float(np.mean(f_aucs)), 5), "std_wf_auc4": round(float(np.std(f_aucs)), 5), "mean_gap": round(float(np.mean(f_gaps)), 5), "mean_ic": round(float(np.mean(f_ics)), 5)}
        hpo_rows.append(row)
        st.ledger.record(parameters={"stage": "stage_6_hpo", "model": "XGBoost CUDA", **cand}, objectives={"opt_score": sc, "mean_wf_auc4": float(np.mean(f_aucs)), "mean_gap": float(np.mean(f_gaps))}, stage="stage_6")
        if sc > best_gb_score:
            best_gb_score = sc
            best_gb_cfg = cand
            best_gb_oof = _merge_oof_preds([], f_preds)
            best_gb_df = pd.concat(f_dfs, ignore_index=True)
            best_gb_gap = float(np.mean(f_gaps))

    st.best_configs["XGBoost CUDA"] = best_gb_cfg
    st.real_wf_preds["XGBoost CUDA"] = best_gb_oof
    st.real_wf_evals["XGBoost CUDA"] = evaluate_model_predictions("XGBoost CUDA", best_gb_oof, best_gb_df)

    # 2c. 2D CNN HPO (3 configs across Dev WF folds)
    cnn_grid = [
        {"embed_dim": 64, "dropout": 0.20, "weight_decay": 1.5e-2, "lr": 7.0e-4, "use_uniq": True, "robust": True, "drop_sym": True},
        {"embed_dim": 64, "dropout": 0.30, "weight_decay": 3.0e-2, "lr": 5.0e-4, "use_uniq": True, "robust": True, "drop_sym": True},
        {"embed_dim": 96, "dropout": 0.25, "weight_decay": 2.0e-2, "lr": 8.0e-4, "use_uniq": True, "robust": True, "drop_sym": True},
    ]
    best_cnn_score = -1e9
    best_cnn_cfg: dict[str, Any] = cnn_grid[0]
    best_cnn_oof: dict[str, np.ndarray] = {}
    best_cnn_df = pd.DataFrame()
    best_cnn_gap = 0.0

    for ci, cand in enumerate(cnn_grid):
        f_aucs, f_gaps, f_ics, f_preds, f_dfs = [], [], [], [], []
        for f_i in range(len(folds)):
            fv = fold_cache[(f_i, True, True)]
            tr_i, va_i = fv["tr_idx"], fv["va_idx"]
            # Dummy small seq (use_seq=False ignores seq in forward pass)
            dummy_tr = np.zeros((len(tr_i), corpus.x_seq.shape[1], 1), dtype=np.float32)
            dummy_va = np.zeros((len(va_i), corpus.x_seq.shape[1], 1), dtype=np.float32)
            xi_tr, xi_va = corpus.x_img[tr_i], corpus.x_img[va_i]
            net, meta = train_torch_model(
                f"hpo_cnn{ci}_f{f_i}_CNN",
                fv["xt_tr"], dummy_tr, xi_tr, fv["y_tr"],
                fv["xt_va"], dummy_va, xi_va, fv["y_va"],
                cfg=st.cfg, use_img=True, use_seq=False, use_tab=False, seed=st.cfg.seed,
                embed_dim=cand["embed_dim"], dropout=cand["dropout"], weight_decay=cand["weight_decay"], lr=cand["lr"],
                sample_weight=(fv["uniq_w"] if cand["use_uniq"] else None),
                max_epochs=9, profiler=st.profiler,
            )
            pv = predict_torch_model(net, fv["xt_va"], dummy_va, xi_va, cfg=st.cfg, return_embeddings=False)
            f_aucs.append(float(meta["val_auc4"]))
            f_gaps.append(float(meta["overfit_gap"]))
            f_ics.append(_spearman_ic(pv["quality_score"], fv["y_va"]["r_net_4r_1x"]))
            f_preds.append(pv)
            f_dfs.append(fv["df_va"])
            del net, xi_tr, xi_va
            gc.collect()
            torch.cuda.empty_cache()
        sc = _wf_opt_score(f_aucs, f_gaps, f_ics)
        row = {"model": "2D CNN", "trial": ci, "config": json.dumps(cand), "opt_score": round(sc, 5), "mean_wf_auc4": round(float(np.mean(f_aucs)), 5), "std_wf_auc4": round(float(np.std(f_aucs)), 5), "mean_gap": round(float(np.mean(f_gaps)), 5), "mean_ic": round(float(np.mean(f_ics)), 5)}
        hpo_rows.append(row)
        st.ledger.record(parameters={"stage": "stage_6_hpo", "model": "2D CNN", **cand}, objectives={"opt_score": sc, "mean_wf_auc4": float(np.mean(f_aucs)), "mean_gap": float(np.mean(f_gaps))}, stage="stage_6")
        if sc > best_cnn_score:
            best_cnn_score = sc
            best_cnn_cfg = cand
            best_cnn_oof = _merge_oof_preds([], f_preds)
            best_cnn_df = pd.concat(f_dfs, ignore_index=True)
            best_cnn_gap = float(np.mean(f_gaps))

    st.best_configs["2D CNN"] = best_cnn_cfg
    st.real_wf_preds["2D CNN"] = best_cnn_oof
    st.real_wf_evals["2D CNN"] = evaluate_model_predictions("2D CNN", best_cnn_oof, best_cnn_df)

    # 2d. Gated Causal TCN HPO (3 configs across Dev WF folds)
    tcn_grid = [
        {"hidden_dim": 64, "embed_dim": 64, "dropout": 0.25, "weight_decay": 2.0e-2, "lr": 7.0e-4, "use_uniq": True, "robust": True, "drop_sym": True},
        {"hidden_dim": 64, "embed_dim": 64, "dropout": 0.35, "weight_decay": 4.0e-2, "lr": 5.0e-4, "use_uniq": True, "robust": True, "drop_sym": True},
        {"hidden_dim": 96, "embed_dim": 96, "dropout": 0.25, "weight_decay": 2.5e-2, "lr": 8.0e-4, "use_uniq": True, "robust": True, "drop_sym": True},
    ]
    best_tcn_score = -1e9
    best_tcn_cfg: dict[str, Any] = tcn_grid[0]
    best_tcn_oof: dict[str, np.ndarray] = {}
    best_tcn_df = pd.DataFrame()
    best_tcn_gap = 0.0

    for ci, cand in enumerate(tcn_grid):
        f_aucs, f_gaps, f_ics, f_preds, f_dfs = [], [], [], [], []
        for f_i in range(len(folds)):
            fv = fold_cache[(f_i, True, True)]
            tr_i, va_i = fv["tr_idx"], fv["va_idx"]
            xs_tr, xs_va = _slice_fold_seq(corpus, tr_i, va_i, robust=True)
            dummy_img_tr = np.zeros((len(tr_i), corpus.x_img.shape[1], 1, 1), dtype=np.uint8)
            dummy_img_va = np.zeros((len(va_i), corpus.x_img.shape[1], 1, 1), dtype=np.uint8)
            net, meta = train_torch_model(
                f"hpo_tcn{ci}_f{f_i}_TCN",
                fv["xt_tr"], xs_tr, dummy_img_tr, fv["y_tr"],
                fv["xt_va"], xs_va, dummy_img_va, fv["y_va"],
                cfg=st.cfg, use_img=False, use_seq=True, use_tab=False, seed=st.cfg.seed,
                embed_dim=cand["embed_dim"], tcn_hidden_dim=cand["hidden_dim"], dropout=cand["dropout"], weight_decay=cand["weight_decay"], lr=cand["lr"],
                sample_weight=(fv["uniq_w"] if cand["use_uniq"] else None),
                max_epochs=9, profiler=st.profiler,
            )
            pv = predict_torch_model(net, fv["xt_va"], xs_va, dummy_img_va, cfg=st.cfg, return_embeddings=False)
            f_aucs.append(float(meta["val_auc4"]))
            f_gaps.append(float(meta["overfit_gap"]))
            f_ics.append(_spearman_ic(pv["quality_score"], fv["y_va"]["r_net_4r_1x"]))
            f_preds.append(pv)
            f_dfs.append(fv["df_va"])
            del net, xs_tr, xs_va
            gc.collect()
            torch.cuda.empty_cache()
        sc = _wf_opt_score(f_aucs, f_gaps, f_ics)
        row = {"model": "Gated Causal TCN", "trial": ci, "config": json.dumps(cand), "opt_score": round(sc, 5), "mean_wf_auc4": round(float(np.mean(f_aucs)), 5), "std_wf_auc4": round(float(np.std(f_aucs)), 5), "mean_gap": round(float(np.mean(f_gaps)), 5), "mean_ic": round(float(np.mean(f_ics)), 5)}
        hpo_rows.append(row)
        st.ledger.record(parameters={"stage": "stage_6_hpo", "model": "Gated Causal TCN", **cand}, objectives={"opt_score": sc, "mean_wf_auc4": float(np.mean(f_aucs)), "mean_gap": float(np.mean(f_gaps))}, stage="stage_6")
        if sc > best_tcn_score:
            best_tcn_score = sc
            best_tcn_cfg = cand
            best_tcn_oof = _merge_oof_preds([], f_preds)
            best_tcn_df = pd.concat(f_dfs, ignore_index=True)
            best_tcn_gap = float(np.mean(f_gaps))

    st.best_configs["Gated Causal TCN"] = best_tcn_cfg
    st.real_wf_preds["Gated Causal TCN"] = best_tcn_oof
    st.real_wf_evals["Gated Causal TCN"] = evaluate_model_predictions("Gated Causal TCN", best_tcn_oof, best_tcn_df)

    st.hpo_df = pd.DataFrame(hpo_rows)
    st._fold_cache = fold_cache  # type: ignore[attr-defined]

    wf_models = ("Logistic/Ridge", "XGBoost CUDA", "2D CNN", "Gated Causal TCN")
    wf_gaps = {"Logistic/Ridge": best_lr_gap, "XGBoost CUDA": best_gb_gap, "2D CNN": best_cnn_gap, "Gated Causal TCN": best_tcn_gap}
    metrics = {
        "wf_auc_4r": {m: round(st.real_wf_evals[m]["auc_4r"], 4) for m in wf_models},
        "wf_top20_net_r": {m: round(st.real_wf_evals[m]["top20_mean_net_r_4r"], 4) for m in wf_models},
        "wf_mean_overfit_gap": {m: round(wf_gaps[m], 4) for m in wf_models},
        "best_configs": {m: st.best_configs[m] for m in wf_models},
        "xgb_vs_lgb_last_fold": last_xchk,
        "gpu_bench": bench_rows,
    }
    return st.record_gate("stage_6_baselines_gpu_bench", "PASS", metrics, ["Real Dev WF anti-overfitting HPO + RTX 4060 throughput profiling"])


def run_stage_7(st: PipelineState) -> dict[str, Any]:
    """Run Stage 7: Multimodal Dev WF HPO + Ablations + 5-Seed Ensemble + Validation-Only Calibration/Score-Blend Freeze."""
    st.require_pass("stage_7_multimodal_ablations_cal")
    if st.cfg.mode == "smoke":
        assert st.synth_pos_corpus is not None and st.synth_pos_split is not None
        dev = st.synth_pos_split.dev_indices
        cut = int(len(dev) * 0.75)
        tr_idx, va_idx = dev[: max(40, cut - 15)], dev[cut:]
        prep = TrainOnlyPreprocessor(robust=True, drop_collinear=True).fit(st.synth_pos_corpus.x_tab[tr_idx], st.synth_pos_corpus.x_seq[tr_idx])
        xt_tr, xt_va = prep.transform_tab(st.synth_pos_corpus.x_tab[tr_idx]), prep.transform_tab(st.synth_pos_corpus.x_tab[va_idx])
        xs_tr, xs_va = prep.transform_seq(st.synth_pos_corpus.x_seq[tr_idx]), prep.transform_seq(st.synth_pos_corpus.x_seq[va_idx])
        xi_tr, xi_va = st.synth_pos_corpus.x_img[tr_idx], st.synth_pos_corpus.x_img[va_idx]
        y_tr = _targets_dict(st.synth_pos_corpus.events_df.iloc[tr_idx])
        y_va = _targets_dict(st.synth_pos_corpus.events_df.iloc[va_idx])
        net, meta = train_torch_model(
            "smoke_mm", xt_tr, xs_tr, xi_tr, y_tr, xt_va, xs_va, xi_va, y_va,
            cfg=st.cfg, use_img=True, use_seq=True, use_tab=True, seed=st.cfg.seed, profiler=st.profiler,
        )
        p_va = predict_torch_model(net, xt_va, xs_va, xi_va, cfg=st.cfg, return_embeddings=False)
        st.ablation_df = pd.DataFrame([{"variant": "Multimodal Full", "val_auc_4r": st.synth_pos_evals["Multimodal Fusion"]["auc_4r"]}])
        st.seed_df = pd.DataFrame([{"seed": st.cfg.seed, "val_auc_4r": st.synth_pos_evals["Multimodal Fusion"]["auc_4r"]}])
        st.overfit_df = pd.DataFrame([{"model": "Multimodal Fusion", "train_auc4": meta["train_auc4"], "val_auc4": meta["val_auc4"], "overfit_gap": meta["overfit_gap"]}])
        c4 = ProbabilityCalibrator.fit_best(p_va["p_4r"], y_va["hit_4r"])
        c5 = ProbabilityCalibrator.fit_best(p_va["p_5r"], y_va["hit_5r"])
        blend_w = fit_optimal_score_blend(p_va, y_va["hit_4r"], y_va["r_net_4r_1x"], c4, c5)
        act_mult = fit_action_thresholds(p_va["action_probs"], y_va["action_label"])
        st.frozen_bundle = {
            "prep": prep,
            "prep_by_model": {"Multimodal Fusion": prep},
            "tr_idx": tr_idx,
            "va_idx": va_idx,
            "mm_models": [net],
            "cals": {"Multimodal Fusion": (c4, c5)},
            "score_blends": {"Multimodal Fusion": blend_w},
            "action_multipliers": {"Multimodal Fusion": act_mult},
            "freeze_hash": st.cfg.config_hash(),
        }
        return st.record_gate("stage_7_multimodal_ablations_cal", "PASS", {"smoke": True, "meta": meta}, ["Smoke freeze"])

    assert st.real_corpus is not None and st.real_split is not None and st.profiler is not None
    corpus = st.real_corpus
    folds = st.real_split.wf_folds
    fold_cache: dict[tuple[int, bool, bool], dict[str, Any]] = getattr(st, "_fold_cache", None) or _prepare_fold_tab_cache(corpus, folds)

    # 1. Multimodal Fusion Anti-Overfitting HPO across all 4 Dev WF folds
    mm_grid = [
        {"embed_dim": 64, "tcn_hidden_dim": 64, "dropout": 0.25, "modality_dropout": 0.20, "aux_branch_weight": 0.25, "gate_entropy_reg": 0.04, "weight_decay": 2.0e-2, "lr": 7.0e-4, "drop_sym": True, "use_uniq": True, "robust": True},
        {"embed_dim": 64, "tcn_hidden_dim": 64, "dropout": 0.30, "modality_dropout": 0.25, "aux_branch_weight": 0.30, "gate_entropy_reg": 0.05, "weight_decay": 3.5e-2, "lr": 5.5e-4, "drop_sym": True, "use_uniq": True, "robust": True},
        {"embed_dim": 96, "tcn_hidden_dim": 64, "dropout": 0.25, "modality_dropout": 0.15, "aux_branch_weight": 0.15, "gate_entropy_reg": 0.02, "weight_decay": 1.5e-2, "lr": 7.5e-4, "drop_sym": False, "use_uniq": True, "robust": True},
        {"embed_dim": 64, "tcn_hidden_dim": 64, "dropout": 0.20, "modality_dropout": 0.15, "aux_branch_weight": 0.20, "gate_entropy_reg": 0.03, "weight_decay": 2.5e-2, "lr": 6.5e-4, "drop_sym": True, "use_uniq": False, "robust": True},
    ]
    best_mm_score = -1e9
    best_mm_cfg: dict[str, Any] = mm_grid[0]
    best_mm_oof: dict[str, np.ndarray] = {}
    best_mm_df = pd.DataFrame()
    hpo_mm_rows = []

    for ci, cand in enumerate(mm_grid):
        f_aucs, f_gaps, f_ics, f_preds, f_dfs = [], [], [], [], []
        for f_i in range(len(folds)):
            fv = fold_cache[(f_i, cand["robust"], cand["drop_sym"])]
            tr_i, va_i = fv["tr_idx"], fv["va_idx"]
            xs_tr, xs_va = _slice_fold_seq(corpus, tr_i, va_i, robust=cand["robust"])
            xi_tr, xi_va = corpus.x_img[tr_i], corpus.x_img[va_i]
            net, meta = train_torch_model(
                f"hpo_mm{ci}_f{f_i}_MM",
                fv["xt_tr"], xs_tr, xi_tr, fv["y_tr"],
                fv["xt_va"], xs_va, xi_va, fv["y_va"],
                cfg=st.cfg, use_img=True, use_seq=True, use_tab=True, seed=st.cfg.seed,
                embed_dim=cand["embed_dim"], tcn_hidden_dim=cand["tcn_hidden_dim"], dropout=cand["dropout"],
                modality_dropout=cand["modality_dropout"], aux_branch_weight=cand["aux_branch_weight"],
                gate_entropy_reg=cand["gate_entropy_reg"], weight_decay=cand["weight_decay"], lr=cand["lr"],
                sample_weight=(fv["uniq_w"] if cand["use_uniq"] else None),
                max_epochs=10, profiler=st.profiler,
            )
            pv = predict_torch_model(net, fv["xt_va"], xs_va, xi_va, cfg=st.cfg, return_embeddings=False)
            f_aucs.append(float(meta["val_auc4"]))
            f_gaps.append(float(meta["overfit_gap"]))
            f_ics.append(_spearman_ic(pv["quality_score"], fv["y_va"]["r_net_4r_1x"]))
            f_preds.append(pv)
            f_dfs.append(fv["df_va"])
            del net, xs_tr, xs_va, xi_tr, xi_va
            gc.collect()
            torch.cuda.empty_cache()
        sc = _wf_opt_score(f_aucs, f_gaps, f_ics)
        hpo_mm_rows.append({"model": "Multimodal Fusion", "trial": ci, "config": json.dumps(cand), "opt_score": round(sc, 5), "mean_wf_auc4": round(float(np.mean(f_aucs)), 5), "std_wf_auc4": round(float(np.std(f_aucs)), 5), "mean_gap": round(float(np.mean(f_gaps)), 5), "mean_ic": round(float(np.mean(f_ics)), 5)})
        st.ledger.record(parameters={"stage": "stage_7_hpo", "model": "Multimodal Fusion", **cand}, objectives={"opt_score": sc, "mean_wf_auc4": float(np.mean(f_aucs)), "mean_gap": float(np.mean(f_gaps))}, stage="stage_7")
        if sc > best_mm_score:
            best_mm_score = sc
            best_mm_cfg = cand
            best_mm_oof = _merge_oof_preds([], f_preds)
            best_mm_df = pd.concat(f_dfs, ignore_index=True)

    if hasattr(st, "_fold_cache"):
        delattr(st, "_fold_cache")
    fold_cache.clear()
    gc.collect()

    st.best_configs["Multimodal Fusion"] = best_mm_cfg
    st.hpo_df = pd.concat([st.hpo_df, pd.DataFrame(hpo_mm_rows)], ignore_index=True)
    st.real_wf_preds["Multimodal Fusion"] = best_mm_oof
    st.real_wf_evals["Multimodal Fusion"] = evaluate_model_predictions("Multimodal Fusion", best_mm_oof, best_mm_df)

    # 2. Final Dev Fold -> Prepare clean per-model TrainOnlyPreprocessor on tr_final
    tr_final, va_final = folds[-1]
    sym_mask = np.array([c.startswith("sym__") for c in corpus.tabular_cols], dtype=bool)
    y_tr = _targets_dict(corpus.events_df.iloc[tr_final])
    y_va = _targets_dict(corpus.events_df.iloc[va_final])
    df_tr_f = corpus.events_df.iloc[tr_final].reset_index(drop=True)
    df_va_f = corpus.events_df.iloc[va_final].reset_index(drop=True)
    uniq_final = compute_sample_uniqueness_weights(df_tr_f)
    xi_tr, xi_va = corpus.x_img[tr_final], corpus.x_img[va_final]

    prep_by_model: dict[str, TrainOnlyPreprocessor] = {}
    xt_tr_map: dict[str, np.ndarray] = {}
    xt_va_map: dict[str, np.ndarray] = {}
    xs_tr_map: dict[str, np.ndarray] = {}
    xs_va_map: dict[str, np.ndarray] = {}

    for m_name in ("Logistic/Ridge", "XGBoost CUDA", "2D CNN", "Gated Causal TCN", "Multimodal Fusion"):
        mc = st.best_configs[m_name]
        rob = bool(mc.get("robust", True))
        dsym = bool(mc.get("drop_sym", True))
        p_m = TrainOnlyPreprocessor(robust=rob, drop_collinear=True, drop_cols_mask=(sym_mask if dsym else None)).fit(
            corpus.x_tab[tr_final], corpus.x_seq[tr_final]
        )
        prep_by_model[m_name] = p_m
        xt_tr_map[m_name] = p_m.transform_tab(corpus.x_tab[tr_final])
        xt_va_map[m_name] = p_m.transform_tab(corpus.x_tab[va_final])
        xs_tr_map[m_name] = p_m.transform_seq(corpus.x_seq[tr_final])
        xs_va_map[m_name] = p_m.transform_seq(corpus.x_seq[va_final])

    # 3. Modality & Loss Ablations strictly on Final Dev Fold using winning MM hyperparameters
    xt_mm_tr, xt_mm_va = xt_tr_map["Multimodal Fusion"], xt_va_map["Multimodal Fusion"]
    xs_mm_tr, xs_mm_va = xs_tr_map["Multimodal Fusion"], xs_va_map["Multimodal Fusion"]
    sw_mm = uniq_final if best_mm_cfg["use_uniq"] else None

    ablation_specs = [
        ("CNN only (Visual)", True, False, False, True),
        ("TCN only (Sequence)", False, True, False, True),
        ("MLP only (Tabular)", False, False, True, True),
        ("CNN + TCN (No Tab)", True, True, False, True),
        ("Single-Task MM (4R only)", True, True, True, False),
        ("Full Multi-Task MM", True, True, True, True),
    ]
    ab_rows = []
    for label, ui, us, ut, mt in ablation_specs:
        net, meta_ab = train_torch_model(
            f"ablate_{label[:12].replace(' ', '_')}",
            xt_mm_tr, xs_mm_tr, xi_tr, y_tr,
            xt_mm_va, xs_mm_va, xi_va, y_va,
            cfg=st.cfg, use_img=ui, use_seq=us, use_tab=ut, multitask=mt, seed=st.cfg.seed,
            embed_dim=best_mm_cfg["embed_dim"], tcn_hidden_dim=best_mm_cfg["tcn_hidden_dim"], dropout=best_mm_cfg["dropout"],
            modality_dropout=best_mm_cfg["modality_dropout"], aux_branch_weight=best_mm_cfg["aux_branch_weight"],
            gate_entropy_reg=best_mm_cfg["gate_entropy_reg"], weight_decay=best_mm_cfg["weight_decay"], lr=best_mm_cfg["lr"],
            sample_weight=sw_mm, max_epochs=10, profiler=st.profiler,
        )
        pv = predict_torch_model(net, xt_mm_va, xs_mm_va, xi_va, cfg=st.cfg, return_embeddings=False)
        ev = evaluate_model_predictions(label, pv, df_va_f)
        ab_rows.append(
            {
                "variant": label,
                "val_auc_4r": ev["auc_4r"],
                "val_top20_prec4": ev["top20_prec_4r"],
                "val_top20_net_r": ev["top20_mean_net_r_4r"],
                "val_ece_raw": ev["ece_4r_raw"],
                "overfit_gap": meta_ab["overfit_gap"],
            }
        )
        st.ledger.record(parameters={"stage": "stage_7_ablation", "variant": label}, objectives={"val_auc_4r": ev["auc_4r"], "val_net_r": ev["top20_mean_net_r_4r"]}, stage="stage_7")
        del net
        torch.cuda.empty_cache()
    st.ablation_df = pd.DataFrame(ab_rows)

    # 4. Train final frozen models on tr_final with winning HPO configs + record Overfitting Audit
    overfit_rows = []
    lr_cfg = st.best_configs["Logistic/Ridge"]
    lr_model = fit_logistic_ridge_model(
        xt_tr_map["Logistic/Ridge"], y_tr,
        C=lr_cfg["C"], ridge_alpha=lr_cfg["ridge_alpha"],
        sample_weight=(uniq_final if lr_cfg["use_uniq"] else None),
        seed=st.cfg.seed,
    )
    lr_tr_p = lr_model.predict(xt_tr_map["Logistic/Ridge"][: min(len(tr_final), 8192)])
    lr_va_p = lr_model.predict(xt_va_map["Logistic/Ridge"])
    tr_au_lr = _safe_auc(y_tr["hit_4r"][: min(len(tr_final), 8192)], lr_tr_p["p_4r"])
    va_au_lr = _safe_auc(y_va["hit_4r"], lr_va_p["p_4r"])
    overfit_rows.append({"model": "Logistic/Ridge", "train_auc4": round(tr_au_lr, 4), "val_auc4": round(va_au_lr, 4), "overfit_gap": round(tr_au_lr - va_au_lr, 4), "v1_gap": 0.0410})

    gb_cfg = st.best_configs["XGBoost CUDA"]
    xp_best = {k: gb_cfg[k] for k in ("max_depth", "min_child_weight", "reg_lambda", "reg_alpha", "colsample_bytree", "subsample", "learning_rate")}
    gb_model, _ = fit_gbdt_model(
        xt_tr_map["XGBoost CUDA"], y_tr, xt_va_map["XGBoost CUDA"], y_va,
        cfg=st.cfg, xgb_params=xp_best,
        sample_weight=(uniq_final if gb_cfg["use_uniq"] else None),
        seed=st.cfg.seed,
    )
    gb_tr_p = gb_model.predict(xt_tr_map["XGBoost CUDA"][: min(len(tr_final), 8192)])
    gb_va_p = gb_model.predict(xt_va_map["XGBoost CUDA"])
    tr_au_gb = _safe_auc(y_tr["hit_4r"][: min(len(tr_final), 8192)], gb_tr_p["p_4r"])
    va_au_gb = _safe_auc(y_va["hit_4r"], gb_va_p["p_4r"])
    overfit_rows.append({"model": "XGBoost CUDA", "train_auc4": round(tr_au_gb, 4), "val_auc4": round(va_au_gb, 4), "overfit_gap": round(tr_au_gb - va_au_gb, 4), "v1_gap": 0.0950})

    cnn_cfg = st.best_configs["2D CNN"]
    cnn_f, meta_cnn = train_torch_model(
        "final_CNN",
        xt_tr_map["2D CNN"], xs_tr_map["2D CNN"], xi_tr, y_tr,
        xt_va_map["2D CNN"], xs_va_map["2D CNN"], xi_va, y_va,
        cfg=st.cfg, use_img=True, use_seq=False, use_tab=False, seed=st.cfg.seed,
        embed_dim=cnn_cfg["embed_dim"], dropout=cnn_cfg["dropout"], weight_decay=cnn_cfg["weight_decay"], lr=cnn_cfg["lr"],
        sample_weight=(uniq_final if cnn_cfg["use_uniq"] else None),
        max_epochs=st.cfg.max_epochs, profiler=st.profiler,
    )
    overfit_rows.append({"model": "2D CNN", "train_auc4": round(meta_cnn["train_auc4"], 4), "val_auc4": round(meta_cnn["val_auc4"], 4), "overfit_gap": round(meta_cnn["overfit_gap"], 4), "v1_gap": 0.1450})

    tcn_cfg = st.best_configs["Gated Causal TCN"]
    tcn_f, meta_tcn = train_torch_model(
        "final_TCN",
        xt_tr_map["Gated Causal TCN"], xs_tr_map["Gated Causal TCN"], xi_tr, y_tr,
        xt_va_map["Gated Causal TCN"], xs_va_map["Gated Causal TCN"], xi_va, y_va,
        cfg=st.cfg, use_img=False, use_seq=True, use_tab=False, seed=st.cfg.seed,
        embed_dim=tcn_cfg["embed_dim"], tcn_hidden_dim=tcn_cfg["hidden_dim"], dropout=tcn_cfg["dropout"], weight_decay=tcn_cfg["weight_decay"], lr=tcn_cfg["lr"],
        sample_weight=(uniq_final if tcn_cfg["use_uniq"] else None),
        max_epochs=st.cfg.max_epochs, profiler=st.profiler,
    )
    overfit_rows.append({"model": "Gated Causal TCN", "train_auc4": round(meta_tcn["train_auc4"], 4), "val_auc4": round(meta_tcn["val_auc4"], 4), "overfit_gap": round(meta_tcn["overfit_gap"], 4), "v1_gap": 0.1280})

    mm_models: list[MultimodalSetupNet] = []
    seed_rows = []
    mm_va_preds_list = []
    mm_tr_aucs = []
    mm_va_aucs = []
    for s in st.cfg.n_seeds_run:
        mm_s, meta_s = train_torch_model(
            f"final_MM_seed{s}",
            xt_mm_tr, xs_mm_tr, xi_tr, y_tr,
            xt_mm_va, xs_mm_va, xi_va, y_va,
            cfg=st.cfg, use_img=True, use_seq=True, use_tab=True, multitask=True, seed=s,
            embed_dim=best_mm_cfg["embed_dim"], tcn_hidden_dim=best_mm_cfg["tcn_hidden_dim"], dropout=best_mm_cfg["dropout"],
            modality_dropout=best_mm_cfg["modality_dropout"], aux_branch_weight=best_mm_cfg["aux_branch_weight"],
            gate_entropy_reg=best_mm_cfg["gate_entropy_reg"], weight_decay=best_mm_cfg["weight_decay"], lr=best_mm_cfg["lr"],
            sample_weight=sw_mm, max_epochs=st.cfg.max_epochs, profiler=st.profiler,
        )
        pv_s = predict_torch_model(mm_s, xt_mm_va, xs_mm_va, xi_va, cfg=st.cfg, return_embeddings=True)
        ev_s = evaluate_model_predictions(f"MM_seed{s}", pv_s, df_va_f)
        seed_rows.append(
            {
                "seed": s,
                "train_auc_4r": meta_s["train_auc4"],
                "val_auc_4r": ev_s["auc_4r"],
                "overfit_gap": meta_s["overfit_gap"],
                "val_top20_net_r": ev_s["top20_mean_net_r_4r"],
                "best_epoch": meta_s["best_epoch"],
                "mod_w": meta_s["modality_mean_weights"],
            }
        )
        mm_models.append(mm_s)
        mm_va_preds_list.append(pv_s)
        mm_tr_aucs.append(float(meta_s["train_auc4"]))
        mm_va_aucs.append(float(ev_s["auc_4r"]))
        st.ledger.record(parameters={"stage": "stage_7_seed", "seed": s}, objectives={"val_auc_4r": ev_s["auc_4r"], "overfit_gap": meta_s["overfit_gap"]}, stage="stage_7")

    st.seed_df = pd.DataFrame(seed_rows)

    p_cnn_va = predict_torch_model(cnn_f, xt_va_map["2D CNN"], xs_va_map["2D CNN"], xi_va, cfg=st.cfg, return_embeddings=False)
    p_tcn_va = predict_torch_model(tcn_f, xt_va_map["Gated Causal TCN"], xs_va_map["Gated Causal TCN"], xi_va, cfg=st.cfg, return_embeddings=False)
    p_mm_va = {
        k: np.mean([d[k] for d in mm_va_preds_list], axis=0)
        for k in ("p_4r", "p_5r", "p_2r", "exp_r", "action_probs", "quality_score")
    }
    ens_va_auc = _safe_auc(y_va["hit_4r"], p_mm_va["p_4r"])
    mean_tr_mm = float(np.mean(mm_tr_aucs))
    overfit_rows.append({"model": "Multimodal Fusion", "train_auc4": round(mean_tr_mm, 4), "val_auc4": round(ens_va_auc, 4), "overfit_gap": round(mean_tr_mm - ens_va_auc, 4), "v1_gap": 0.1620})
    st.overfit_df = pd.DataFrame(overfit_rows)

    # 5. Strictly Dev-Val probability calibration, optimal score blend, action threshold multipliers & 80th pct freeze
    cals: dict[str, tuple[ProbabilityCalibrator, ProbabilityCalibrator]] = {}
    score_blends: dict[str, tuple[float, float, float]] = {}
    action_mults: dict[str, np.ndarray] = {}
    frozen_thresholds: dict[str, float] = {}

    for m_name, pv in [
        ("Logistic/Ridge", lr_va_p),
        ("XGBoost CUDA", gb_va_p),
        ("2D CNN", p_cnn_va),
        ("Gated Causal TCN", p_tcn_va),
        ("Multimodal Fusion", p_mm_va),
    ]:
        c4 = ProbabilityCalibrator.fit_best(pv["p_4r"], y_va["hit_4r"])
        c5 = ProbabilityCalibrator.fit_best(pv["p_5r"], y_va["hit_5r"])
        cals[m_name] = (c4, c5)
        bw = fit_optimal_score_blend(pv, y_va["hit_4r"], y_va["r_net_4r_1x"], c4, c5)
        score_blends[m_name] = bw
        action_mults[m_name] = fit_action_thresholds(pv["action_probs"], y_va["action_label"])
        cal_q = apply_calibrated_quality_score(pv, c4, c5, bw)
        frozen_thresholds[m_name] = float(np.quantile(cal_q, 0.80))

    freeze_hash = hashlib.sha256(
        json.dumps(
            {
                "cfg": st.cfg.config_hash(),
                "n_tr": len(tr_final),
                "n_va": len(va_final),
                "seeds": list(st.cfg.n_seeds_run),
                "best_configs": st.best_configs,
                "score_blends": score_blends,
            },
            sort_keys=True,
            default=str,
        ).encode()
    ).hexdigest()[:16]

    st.frozen_bundle = {
        "prep": prep_by_model["Multimodal Fusion"],
        "prep_by_model": prep_by_model,
        "tr_idx": tr_final,
        "va_idx": va_final,
        "lr_model": lr_model,
        "gb_model": gb_model,
        "cnn_model": cnn_f,
        "tcn_model": tcn_f,
        "mm_models": mm_models,
        "cals": cals,
        "score_blends": score_blends,
        "action_multipliers": action_mults,
        "frozen_thresholds": frozen_thresholds,
        "freeze_hash": freeze_hash,
    }
    return st.record_gate(
        "stage_7_multimodal_ablations_cal",
        "PASS",
        {
            "freeze_hash": freeze_hash,
            "wf_mm_auc_4r": round(st.real_wf_evals["Multimodal Fusion"]["auc_4r"], 4),
            "overfit_audit": overfit_rows,
            "ablations": ab_rows,
            "seeds": seed_rows,
            "cal_methods": {k: v[0].method for k, v in cals.items()},
            "score_blends": {k: list(v) for k, v in score_blends.items()},
            "action_multipliers": {k: [round(float(x), 2) for x in v] for k, v in action_mults.items()},
        },
        ["Multimodal Dev WF HPO + ablations + 5-seed EMA ensemble + val-only calibration, blend & action multipliers frozen"],
    )


def run_stage_8(st: PipelineState) -> dict[str, Any]:
    """Run Stage 8: Read-Once Frozen Final OOS Evaluation + Zero-Shot BTCUSD + Nulls/Holm/DSR + v1 vs v2."""
    st.require_pass("stage_8_frozen_oos")
    if st.cfg.mode == "smoke":
        assert st.synth_pos_corpus is not None and st.synth_pos_split is not None
        st.oos_evals = st.synth_pos_evals
        te_p = st.synth_pos_split.oos_indices
        prep = st.frozen_bundle["prep"]
        xt_te = prep.transform_tab(st.synth_pos_corpus.x_tab[te_p])
        xs_te = prep.transform_seq(st.synth_pos_corpus.x_seq[te_p])
        xi_te = st.synth_pos_corpus.x_img[te_p]
        mm_p = predict_torch_model(st.frozen_bundle["mm_models"][0], xt_te, xs_te, xi_te, cfg=st.cfg, return_embeddings=True)
        st.oos_preds = {"Multimodal Fusion": mm_p}
        df_te = st.synth_pos_corpus.events_df.iloc[te_p].reset_index(drop=True)
        st.null_report = run_null_and_multiplicity_checks(df_te, st.oos_evals, n_null_samples=150, seed=st.cfg.seed, total_trials_ledger=len(st.ledger))
        st.gen_tables = compute_generalization_tables(df_te, mm_p["quality_score"], st.oos_evals["Multimodal Fusion"]["p4_cal"])
        return st.record_gate("stage_8_frozen_oos", "PASS", {"smoke_oos_mm_auc": round(st.oos_evals["Multimodal Fusion"]["auc_4r"], 4)}, ["Smoke OOS evaluation"])

    assert st.real_corpus is not None and st.real_split is not None and st.btc_corpus is not None
    corpus = st.real_corpus
    oos_idx = st.real_split.oos_indices
    df_oos = corpus.events_df.iloc[oos_idx].reset_index(drop=True)
    xi_oos = corpus.x_img[oos_idx]

    preps: dict[str, TrainOnlyPreprocessor] = st.frozen_bundle["prep_by_model"]
    xt_oos_map = {m: preps[m].transform_tab(corpus.x_tab[oos_idx]) for m in preps}
    xs_oos_map = {m: preps[m].transform_seq(corpus.x_seq[oos_idx]) for m in preps}

    prep_mm = preps["Multimodal Fusion"]
    xt_btc = prep_mm.transform_tab(st.btc_corpus.x_tab)
    xs_btc = prep_mm.transform_seq(st.btc_corpus.x_seq)
    xi_btc = st.btc_corpus.x_img

    # Predict-only OOS across all 5 frozen models
    lr_oos = st.frozen_bundle["lr_model"].predict(xt_oos_map["Logistic/Ridge"])
    gb_oos = st.frozen_bundle["gb_model"].predict(xt_oos_map["XGBoost CUDA"])
    cnn_oos = predict_torch_model(st.frozen_bundle["cnn_model"], xt_oos_map["2D CNN"], xs_oos_map["2D CNN"], xi_oos, cfg=st.cfg, return_embeddings=False)
    tcn_oos = predict_torch_model(st.frozen_bundle["tcn_model"], xt_oos_map["Gated Causal TCN"], xs_oos_map["Gated Causal TCN"], xi_oos, cfg=st.cfg, return_embeddings=False)

    mm_oos_seeds = [
        predict_torch_model(m, xt_oos_map["Multimodal Fusion"], xs_oos_map["Multimodal Fusion"], xi_oos, cfg=st.cfg, return_embeddings=True)
        for m in st.frozen_bundle["mm_models"]
    ]
    mm_oos: dict[str, np.ndarray] = {k: np.mean([d[k] for d in mm_oos_seeds], axis=0) for k in mm_oos_seeds[0]}

    mm_btc_seeds = [
        predict_torch_model(m, xt_btc, xs_btc, xi_btc, cfg=st.cfg, return_embeddings=False)
        for m in st.frozen_bundle["mm_models"]
    ]
    mm_btc = {k: np.mean([d[k] for d in mm_btc_seeds], axis=0) for k in mm_btc_seeds[0]}
    del xt_btc, xs_btc, xi_btc, mm_btc_seeds
    gc.collect()

    st.oos_preds = {
        "Logistic/Ridge": lr_oos,
        "XGBoost CUDA": gb_oos,
        "2D CNN": cnn_oos,
        "Gated Causal TCN": tcn_oos,
        "Multimodal Fusion": mm_oos,
    }

    cals = st.frozen_bundle["cals"]
    score_blends = st.frozen_bundle["score_blends"]
    action_mults = st.frozen_bundle["action_multipliers"]
    frozen_thresholds = st.frozen_bundle["frozen_thresholds"]

    for m_name, p_dict in st.oos_preds.items():
        c4, c5 = cals[m_name]
        bw = score_blends[m_name]
        cal_q = apply_calibrated_quality_score(p_dict, c4, c5, bw)
        p_dict["cal_quality_score"] = cal_q
        st.oos_evals[m_name] = evaluate_model_predictions(
            m_name,
            p_dict,
            df_oos,
            frozen_score_threshold=frozen_thresholds.get(m_name),
            calibrator_4r=c4,
            calibrator_5r=c5,
            action_multipliers=action_mults.get(m_name),
            score_override=cal_q,
        )

    c4_mm, c5_mm = cals["Multimodal Fusion"]
    bw_mm = score_blends["Multimodal Fusion"]
    btc_q = apply_calibrated_quality_score(mm_btc, c4_mm, c5_mm, bw_mm)
    st.btc_eval = evaluate_model_predictions(
        "Multimodal Fusion (BTCUSD 0-shot)",
        mm_btc,
        st.btc_corpus.events_df,
        frozen_score_threshold=frozen_thresholds.get("Multimodal Fusion"),
        calibrator_4r=c4_mm,
        calibrator_5r=c5_mm,
        action_multipliers=action_mults.get("Multimodal Fusion"),
        score_override=btc_q,
    )

    st.null_report = run_null_and_multiplicity_checks(
        df_oos, st.oos_evals, n_null_samples=400, seed=st.cfg.seed, total_trials_ledger=len(st.ledger)
    )
    st.gen_tables = compute_generalization_tables(df_oos, mm_oos["cal_quality_score"], st.oos_evals["Multimodal Fusion"]["p4_cal"])

    # Transparent v1 vs v2 comparison table across all 5 models
    gap_map = dict(zip(st.overfit_df["model"], st.overfit_df["overfit_gap"])) if not st.overfit_df.empty else {}
    cmp_rows = []
    for m_name, ev in st.oos_evals.items():
        v1 = V1_BASELINE_OOS[m_name]
        bt = ev["portfolio_1x"]
        hp = st.null_report["null_by_model"][m_name]["holm_p"]
        cmp_rows.append(
            {
                "model": m_name,
                "v1_auc_4r": v1["auc_4r"],
                "v2_auc_4r": round(ev["auc_4r"], 4),
                "delta_auc": round(ev["auc_4r"] - v1["auc_4r"], 4),
                "v1_net_r_1x": v1["net_r_1x"],
                "v2_net_r_1x": round(ev["top20_mean_net_r_4r"], 4),
                "delta_net_r": round(ev["top20_mean_net_r_4r"] - v1["net_r_1x"], 4),
                "v1_ece": v1["ece_cal"],
                "v2_ece": round(ev["ece_4r_cal"], 4),
                "v1_action_f1": v1["action_f1"],
                "v2_action_f1": round(ev["action_macro_f1"], 3),
                "v1_bt_cum_r": v1["bt_cum_r"],
                "v2_bt_cum_r": round(bt["cum_r"], 2),
                "v2_overfit_gap": gap_map.get(m_name, np.nan),
                "v2_holm_p": round(hp, 4),
            }
        )
    st.v1_vs_v2_df = pd.DataFrame(cmp_rows)

    st.artifact_paths["03_precision_coverage_4r_5r"] = str(
        plot_03_precision_coverage_4r_5r(st.oos_evals, st.artifacts_dir / "03_precision_coverage_4r_5r.png")
    )
    st.artifact_paths["04_calibration_reliability"] = str(
        plot_04_calibration_reliability(st.oos_evals, mm_oos, df_oos, st.artifacts_dir / "04_calibration_reliability.png")
    )
    st.artifact_paths["05_equity_drawdown_costs"] = str(
        plot_05_equity_drawdown_costs(st.oos_evals, df_oos, st.artifacts_dir / "05_equity_drawdown_costs.png")
    )
    st.artifact_paths["06_generalization_heatmaps"] = str(
        plot_06_generalization_heatmaps(st.gen_tables, st.btc_eval, st.artifacts_dir / "06_generalization_heatmaps.png")
    )

    gpu_df = pd.DataFrame(st.profiler.records) if st.profiler is not None else pd.DataFrame()
    st.artifact_paths["07_ablations_and_gpu_profile"] = str(
        plot_07_ablations_and_gpu_profile(st.ablation_df, st.seed_df, gpu_df, st.artifacts_dir / "07_ablations_and_gpu_profile.png", overfit_df=st.overfit_df)
    )

    metrics = {
        "oos_n_events": len(df_oos),
        "btc_n_events": len(st.btc_corpus.events_df),
        "oos_auc_4r": {m: round(v["auc_4r"], 4) for m, v in st.oos_evals.items()},
        "oos_top20_prec_4r": {m: round(v["top20_prec_4r"], 4) for m, v in st.oos_evals.items()},
        "oos_top20_net_r": {m: round(v["top20_mean_net_r_4r"], 4) for m, v in st.oos_evals.items()},
        "btc_zero_shot_auc_4r": round(st.btc_eval["auc_4r"], 4),
        "null_report": st.null_report,
        "v1_vs_v2": cmp_rows,
    }
    return st.record_gate("stage_8_frozen_oos", "PASS", metrics, ["Read-once Frozen OOS (v2 post-audit) & zero-shot BTCUSD evaluated"])


def run_stage_9(st: PipelineState) -> dict[str, Any]:
    """Run Stage 9: Grad-CAM, TCN attention, PCA/t-SNE, Trade Cards, Upgraded 5-Model Trade Studio HTML & 60s Card."""
    st.require_pass("stage_9_visuals_walkthrough")
    if st.cfg.mode == "smoke":
        corpus = st.synth_pos_corpus
        assert corpus is not None and st.synth_pos_split is not None
        df_oos = corpus.events_df.iloc[st.synth_pos_split.oos_indices].reset_index(drop=True)
        prep = st.frozen_bundle["prep"]
        xt = prep.transform_tab(corpus.x_tab[st.synth_pos_split.oos_indices])
        xs = prep.transform_seq(corpus.x_seq[st.synth_pos_split.oos_indices])
        xi = corpus.x_img[st.synth_pos_split.oos_indices]
    else:
        assert st.real_corpus is not None and st.real_split is not None
        corpus = st.real_corpus
        oos_idx = st.real_split.oos_indices
        df_oos = corpus.events_df.iloc[oos_idx].reset_index(drop=True)
        prep = st.frozen_bundle["prep_by_model"]["Multimodal Fusion"]
        xt = prep.transform_tab(corpus.x_tab[oos_idx])
        xs = prep.transform_seq(corpus.x_seq[oos_idx])
        xi = corpus.x_img[oos_idx]

    mm_preds = st.oos_preds["Multimodal Fusion"]
    mm_eval = st.oos_evals["Multimodal Fusion"]
    mm_model = st.frozen_bundle["mm_models"][0]
    mm_scores = mm_eval["score_used"] if "score_used" in mm_eval else mm_preds["quality_score"]

    df_tmp = df_oos.copy()
    df_tmp["p4_cal"] = mm_eval["p4_cal"]
    df_tmp["score"] = mm_scores
    top_df = df_tmp.sort_values("score", ascending=False, kind="mergesort").drop_duplicates(subset=["setup_family"]).head(4)
    cam_pos = top_df.index.to_numpy(dtype=np.int64)
    cams = compute_gradcam(mm_model, xt[cam_pos], xs[cam_pos], xi[cam_pos], cfg=st.cfg, target_head="p_4r")

    st.artifact_paths["08_gradcam_visual_attribution"] = str(
        plot_08_gradcam_visual_attribution(xi[cam_pos], cams, top_df.reset_index(drop=True), st.artifacts_dir / "08_gradcam_visual_attribution.png")
    )
    st.artifact_paths["09_temporal_and_modality_attribution"] = str(
        plot_09_temporal_and_modality_attribution(
            mm_preds["temporal_attention"], mm_preds["modality_weights"], df_oos, st.artifacts_dir / "09_temporal_and_modality_attribution.png"
        )
    )
    st.artifact_paths["10_latent_space_embeddings"] = str(
        plot_10_latent_space_embeddings(mm_preds["embedding"], df_oos, mm_scores, seed=st.cfg.seed, out_path=st.artifacts_dir / "10_latent_space_embeddings.png")
    )
    p11, trade_cards = plot_11_trade_review_winners_vs_failures(
        corpus.bars_by_symbol, df_oos, mm_scores, mm_eval["p4_cal"], st.artifacts_dir / "11_trade_review_winners_vs_failures.png"
    )
    st.artifact_paths["11_trade_review_winners_vs_failures"] = str(p11)

    if st.cfg.mode == "smoke":
        st.artifact_paths["03_precision_coverage_4r_5r"] = str(plot_03_precision_coverage_4r_5r(st.oos_evals, st.artifacts_dir / "03_precision_coverage_4r_5r.png"))
        st.artifact_paths["04_calibration_reliability"] = str(plot_04_calibration_reliability(st.oos_evals, mm_preds, df_oos, st.artifacts_dir / "04_calibration_reliability.png"))
        st.artifact_paths["05_equity_drawdown_costs"] = str(plot_05_equity_drawdown_costs(st.oos_evals, df_oos, st.artifacts_dir / "05_equity_drawdown_costs.png"))
        st.artifact_paths["06_generalization_heatmaps"] = str(plot_06_generalization_heatmaps(st.gen_tables, None, st.artifacts_dir / "06_generalization_heatmaps.png"))
        gpu_df = pd.DataFrame(st.profiler.records) if st.profiler is not None else pd.DataFrame()
        st.artifact_paths["07_ablations_and_gpu_profile"] = str(plot_07_ablations_and_gpu_profile(st.ablation_df, st.seed_df, gpu_df, st.artifacts_dir / "07_ablations_and_gpu_profile.png", overfit_df=st.overfit_df))

    # Build rich 5-model Trade Intelligence Studio payload + EMA20/VWAP overlays
    all_model_payload: dict[str, dict[str, np.ndarray]] = {}
    for m_name, ev in st.oos_evals.items():
        if m_name not in st.oos_preds:
            continue
        mp = st.oos_preds[m_name]
        act_m = st.frozen_bundle.get("action_multipliers", {}).get(m_name)
        act_p = mp["action_probs"]
        if act_m is not None:
            scaled = act_p * act_m.reshape(1, -1)
            act_p = scaled / np.maximum(scaled.sum(axis=1, keepdims=True), 1e-8)
        all_model_payload[m_name] = {
            "p4_cal": ev["p4_cal"],
            "p5_cal": ev["p5_cal"],
            "score": ev.get("score_used", mp["quality_score"]),
            "exp_r": mp["exp_r"],
            "action_probs": act_p,
        }

    feat_overlays = {
        sym: b.feat_df[["ema20", "vwap"]]
        for sym, b in st.bundles.items()
        if sym in corpus.bars_by_symbol
    }
    html_path = build_offline_trade_inspector_html(
        corpus.bars_by_symbol,
        df_oos,
        mm_scores,
        mm_eval["p4_cal"],
        mm_eval["p5_cal"],
        mm_preds,
        st.artifacts_dir / "trade_inspector.html",
        max_trades=(60 if st.cfg.mode == "smoke" else 220),
        all_model_preds=all_model_payload,
        feat_overlays=feat_overlays,
    )
    st.artifact_paths["trade_inspector_html"] = str(html_path)

    gpu_recs = st.profiler.records if st.profiler is not None else []
    peak_vram = max((r["peak_vram_mb"] for r in gpu_recs), default=0.0)
    peak_tp = max((r["samples_per_sec"] for r in gpu_recs), default=0.0)
    pos_mm_auc = st.synth_pos_evals["Multimodal Fusion"]["auc_4r"]
    pos_best_uni = max(st.synth_pos_evals[m]["auc_4r"] for m in ("Logistic/Ridge", "XGBoost CUDA", "2D CNN", "Gated Causal TCN"))
    neg_mm_auc = st.synth_neg_evals["Multimodal Fusion"]["auc_4r"]

    mm_holm = float(st.null_report.get("null_by_model", {}).get("Multimodal Fusion", {}).get("holm_p", 1.0))
    survives_any = any(bool(v.get("survives_holm_05", False)) and st.oos_evals[m]["top20_mean_net_r_4r_2x"] > 0 for m, v in st.null_report.get("null_by_model", {}).items() if m in st.oos_evals)
    verdict = (
        "EXPLORATORY: POSITIVE_OOS_RANKING_SIGNAL (EXPOSED DATA)"
        if (survives_any and st.cfg.mode == "gpu_full")
        else ("SMOKE_PASS_ONLY" if st.cfg.mode == "smoke" else "EXPLORATORY: NO_VERIFIED_REAL_ALPHA")
    )

    summary = {
        "run_version": st.cfg.run_version,
        "gpu_name": st.hardware["gpu_name"],
        "vram_mb": st.hardware["gpu_vram_mb"],
        "amp_dtype": str(st.cfg.amp_dtype),
        "config_hash": st.cfg.config_hash(),
        "causality_passed": bool(st.causality_audit.get("passed", False)),
        "parity_mismatches": sum(p.cube.parity_mismatches for p in st.prepared.values()),
        "parity_checked": sum(p.cube.parity_checked for p in st.prepared.values()),
        "pos_mm_auc": float(pos_mm_auc),
        "pos_best_uni_auc": float(pos_best_uni),
        "neg_mm_auc": float(neg_mm_auc),
        "oos_n_events": len(df_oos),
        "btc_n_events": int(st.btc_eval["n_events"]) if st.btc_eval else 0,
        "oos_mm_auc": float(mm_eval["auc_4r"]),
        "oos_mm_prec4": float(mm_eval["top20_prec_4r"]),
        "oos_base_prec4": float(mm_eval["base_rate_4r"]),
        "oos_mm_net_r": float(mm_eval["top20_mean_net_r_4r"]),
        "oos_base_net_r": float(mm_eval["base_mean_net_r_4r"]),
        "oos_mm_ece": float(mm_eval["ece_4r_cal"]),
        "holm_p": mm_holm,
        "peak_vram_mb": float(peak_vram),
        "peak_throughput": float(peak_tp),
        "verdict": verdict,
        "n_trials_counted": len(st.ledger),
        "prior_v1_trials": st.cfg.prior_v1_trials,
        "trade_cards": trade_cards,
    }
    st.final_summary = summary
    st.artifact_paths["12_walkthrough_60s_card"] = str(plot_12_walkthrough_60s_card(summary, st.artifacts_dir / "12_walkthrough_60s_card.png"))

    report_path = st.var_dir / "final_report.json"
    report_payload = {
        "summary": summary,
        "hardware": st.hardware,
        "causality_audit": st.causality_audit,
        "gpu_profiler": gpu_recs,
        "gpu_batch_bench": st.gpu_bench_df.to_dict(orient="records"),
        "hpo_summary": st.hpo_df.to_dict(orient="records") if not st.hpo_df.empty else [],
        "best_configs": st.best_configs,
        "overfit_audit": st.overfit_df.to_dict(orient="records") if not st.overfit_df.empty else [],
        "v1_vs_v2": st.v1_vs_v2_df.to_dict(orient="records") if not st.v1_vs_v2_df.empty else [],
        "oos_exposure_note": "Local FDATA market history is exposed exploratory data; v2 re-evaluates on 2024-07..2026-03 with 19 prior v1 trials carried in cumulative TrialLedger.",
        "oos_metrics": {
            m: {
                k: v for k, v in ev.items()
                if k not in ("precision_coverage_df", "reliability_raw_df", "reliability_cal_df", "top_mask", "p4_cal", "p5_cal", "score_used", "act_pred", "portfolio_1x", "portfolio_2x", "portfolio_3x", "portfolio_tpfirst")
            } | {
                "portfolio_1x_summary": {pk: pv for pk, pv in ev["portfolio_1x"].items() if pk not in ("equity_df", "trade_r_series")},
                "portfolio_2x_cum_r": ev["portfolio_2x"]["cum_r"],
                "portfolio_3x_cum_r": ev["portfolio_3x"]["cum_r"],
                "portfolio_tpfirst_cum_r": ev["portfolio_tpfirst"]["cum_r"],
            }
            for m, ev in st.oos_evals.items()
        },
        "null_report": st.null_report,
        "artifacts": st.artifact_paths,
        "trial_ledger_head": st.ledger.head,
        "trial_count": len(st.ledger),
    }
    report_path.write_text(json.dumps(report_payload, indent=2, default=str), encoding="utf-8")
    return st.record_gate("stage_9_visuals_walkthrough", "PASS", {"artifacts_count": len(st.artifact_paths), "verdict": verdict}, ["All 12 figures + upgraded Trade Intelligence Studio HTML + v2 final report saved"])


def run_all_stages(mode: str | None = None) -> PipelineState:
    """Execute Stages 0-9 sequentially with strict stage gating."""
    cfg = StudyConfig() if mode is None else StudyConfig(mode=mode)  # type: ignore[arg-type]
    st = PipelineState(cfg)
    t0 = time.perf_counter()
    for fn in (run_stage_0, run_stage_1, run_stage_2, run_stage_3, run_stage_4, run_stage_5, run_stage_6, run_stage_7, run_stage_8, run_stage_9):
        fn(st)
    if st.logger is not None:
        st.logger.info("Completed full pipeline (%s) in %.2fs", cfg.mode, time.perf_counter() - t0)
    return st


if __name__ == "__main__":
    state = run_all_stages()
    print(json.dumps(state.final_summary, indent=2))

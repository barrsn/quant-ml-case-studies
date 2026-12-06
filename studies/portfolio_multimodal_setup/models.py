"""Model families: Logistic/Ridge, XGBoost CUDA + LightGBM, 2D Candlestick CNN + Grad-CAM, Gated Causal TCN + Attention, and Multimodal Gated Fusion Net."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from studies.portfolio_multimodal_setup.config import GPUProfiler, StudyConfig, set_all_seeds
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# Sample Uniqueness Weights (Lopez de Prado Inverse Average Concurrency)
# ---------------------------------------------------------------------------
def compute_sample_uniqueness_weights(
    events_df: pd.DataFrame,
    *,
    min_weight: float = 0.25,
    max_weight: float = 2.5,
) -> np.ndarray:
    """Compute O(N log N) inverse average concurrency weights strictly on passed training events."""
    n = len(events_df)
    if n == 0:
        return np.ones(0, dtype=np.float32)
    if n == 1:
        return np.ones(1, dtype=np.float32)

    s_ns = pd.to_datetime(events_df["timestamp"], utc=True).to_numpy(dtype="datetime64[ns]").view("int64")
    e_ns = pd.to_datetime(events_df["exit_ts_4r"], utc=True).to_numpy(dtype="datetime64[ns]").view("int64")
    e_ns = np.maximum(e_ns, s_ns + 1)

    grid = np.unique(np.concatenate([s_ns, e_ns]))
    if len(grid) < 2:
        return np.ones(n, dtype=np.float32)

    idx_s = np.searchsorted(grid, s_ns, side="left")
    idx_e = np.searchsorted(grid, e_ns, side="left")

    diff = np.zeros(len(grid), dtype=np.int64)
    np.add.at(diff, idx_s, 1)
    np.add.at(diff, idx_e, -1)
    conc = np.maximum(np.cumsum(diff)[:-1], 1).astype(np.float64)

    dt = np.diff(grid).astype(np.float64)
    cum_ct = np.empty(len(grid), dtype=np.float64)
    cum_ct[0] = 0.0
    np.cumsum(conc * dt, out=cum_ct[1:])

    span = np.maximum((e_ns - s_ns).astype(np.float64), 1.0)
    avg_conc = np.maximum((cum_ct[idx_e] - cum_ct[idx_s]) / span, 1.0)
    raw_w = 1.0 / avg_conc
    mean_w = float(np.mean(raw_w))
    if mean_w > 1e-12:
        raw_w = raw_w / mean_w
    clipped = np.clip(raw_w, min_weight, max_weight)
    return clipped.astype(np.float32)


# ---------------------------------------------------------------------------
# Causal / Train-Only Tabular & Sequence Preprocessor
# ---------------------------------------------------------------------------
class TrainOnlyPreprocessor:
    """Fit robust/standard scaling & train-only collinearity pruning on training rows only."""

    def __init__(
        self,
        robust: bool = True,
        drop_collinear: bool = True,
        drop_cols_mask: np.ndarray | None = None,
    ) -> None:
        self.robust = bool(robust)
        self.drop_collinear = bool(drop_collinear)
        self.drop_cols_mask = None if drop_cols_mask is None else np.asarray(drop_cols_mask, dtype=bool)
        self.tab_scaler = StandardScaler()
        self.keep_mask: np.ndarray | None = None
        self.tab_center: np.ndarray | None = None
        self.tab_scale: np.ndarray | None = None
        self.seq_mean: np.ndarray | None = None
        self.seq_std: np.ndarray | None = None
        self.n_tab_in: int = 0
        self.n_tab_out: int = 0

    def fit(self, x_tab: np.ndarray, x_seq: np.ndarray) -> TrainOnlyPreprocessor:
        clean_tab = np.nan_to_num(x_tab, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        n_rows, n_cols = clean_tab.shape
        self.n_tab_in = n_cols

        keep = np.ones(n_cols, dtype=bool)
        if self.drop_cols_mask is not None and len(self.drop_cols_mask) == n_cols:
            keep &= ~self.drop_cols_mask

        stds = clean_tab.std(axis=0)
        keep &= stds > 1e-6

        if self.drop_collinear and int(keep.sum()) > 2 and n_rows > 10:
            kept_idx = np.flatnonzero(keep)
            sub = clean_tab[:, kept_idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                corr = np.abs(np.corrcoef(sub, rowvar=False))
            corr = np.nan_to_num(corr, nan=0.0)
            drop_local = np.zeros(len(kept_idx), dtype=bool)
            for i in range(len(kept_idx)):
                if drop_local[i]:
                    continue
                dup = np.where(corr[i, i + 1 :] > 0.985)[0]
                if len(dup) > 0:
                    drop_local[i + 1 + dup] = True
            keep[kept_idx[drop_local]] = False

        if not np.any(keep):
            keep[0] = True
        self.keep_mask = keep
        self.n_tab_out = int(keep.sum())

        sub_tab = clean_tab[:, keep]
        if self.robust:
            med = np.median(sub_tab, axis=0)
            q25 = np.percentile(sub_tab, 25.0, axis=0)
            q75 = np.percentile(sub_tab, 75.0, axis=0)
            iqr = (q75 - q25) / 1.349
            std_k = sub_tab.std(axis=0)
            # Fall back to std on binary/sparse one-hot indicators where IQR == 0
            scale = np.where(iqr > 1e-4, iqr, np.maximum(std_k, 1e-4))
            self.tab_center = med.astype(np.float32)
            self.tab_scale = scale.astype(np.float32)
        else:
            self.tab_scaler.fit(sub_tab)

        clean_seq = np.nan_to_num(x_seq, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        if self.robust:
            s_med = np.median(clean_seq, axis=(0, 2), keepdims=True)
            s_q25 = np.percentile(clean_seq, 25.0, axis=(0, 2), keepdims=True)
            s_q75 = np.percentile(clean_seq, 75.0, axis=(0, 2), keepdims=True)
            s_iqr = (s_q75 - s_q25) / 1.349
            s_std = clean_seq.std(axis=(0, 2), keepdims=True)
            s_scale = np.where(s_iqr > 1e-4, s_iqr, np.maximum(s_std, 1e-4))
            self.seq_mean = s_med.astype(np.float32)
            self.seq_std = s_scale.astype(np.float32)
        else:
            self.seq_mean = clean_seq.mean(axis=(0, 2), keepdims=True).astype(np.float32)
            self.seq_std = np.maximum(clean_seq.std(axis=(0, 2), keepdims=True), 1e-4).astype(np.float32)
        return self

    def transform_tab(self, x_tab: np.ndarray) -> np.ndarray:
        assert self.keep_mask is not None
        clean = np.nan_to_num(x_tab, nan=0.0, posinf=0.0, neginf=0.0)[:, self.keep_mask]
        if self.robust:
            assert self.tab_center is not None and self.tab_scale is not None
            z = (clean - self.tab_center) / self.tab_scale
            z = np.arcsinh(z)
            return np.clip(z, -6.0, 6.0).astype(np.float32)
        z = self.tab_scaler.transform(clean)
        return np.clip(z, -8.0, 8.0).astype(np.float32)

    def transform_seq(self, x_seq: np.ndarray) -> np.ndarray:
        assert self.seq_mean is not None and self.seq_std is not None
        clean = np.nan_to_num(x_seq, nan=0.0, posinf=0.0, neginf=0.0)
        z = (clean - self.seq_mean) / self.seq_std
        if self.robust:
            z = np.arcsinh(z)
            return np.clip(z, -6.0, 6.0).astype(np.float32)
        return np.clip(z, -8.0, 8.0).astype(np.float32)


def _balanced_action_weights(y_act: np.ndarray, sample_weight: np.ndarray | None = None, cap: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Return class multipliers (length 3) and combined per-sample weights for 3-class action head."""
    counts = np.bincount(y_act.astype(np.int64), minlength=3).astype(np.float64)
    total = float(max(len(y_act), 1))
    cw = np.ones(3, dtype=np.float64)
    for c in range(3):
        if counts[c] > 0:
            cw[c] = min(cap, float(np.sqrt(total / (3.0 * counts[c]))))
        else:
            cw[c] = 1.0
    sw = np.ones(len(y_act), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64).copy()
    act_sw = sw * cw[y_act.astype(np.int64)]
    m = float(np.mean(act_sw)) if len(act_sw) > 0 else 1.0
    if m > 1e-12:
        act_sw = act_sw / m
    return cw.astype(np.float32), act_sw.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Logistic / Ridge Baseline & Frozen Tabular Predictor Wrapper
# ---------------------------------------------------------------------------
@dataclass
class FrozenTabularPredictor:
    """Frozen multi-head predictor for Logistic/Ridge or XGBoost models (predict-only in OOS)."""

    clf_4r: Any
    clf_5r: Any
    clf_2r: Any
    clf_act: Any
    reg_r: Any
    mfe_models: Any
    mae_models: Any
    kind: str  # "linear" | "gbdt"
    mfe_res_q: np.ndarray | None = None
    mae_res_q: np.ndarray | None = None
    score_weights: tuple[float, float, float] = (0.45, 0.25, 0.30)
    action_multipliers: np.ndarray | None = None

    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        p4 = self.clf_4r.predict_proba(x)[:, 1]
        p5 = self.clf_5r.predict_proba(x)[:, 1]
        p2 = self.clf_2r.predict_proba(x)[:, 1]
        er = self.reg_r.predict(x)
        if self.kind == "linear":
            assert self.mfe_res_q is not None and self.mae_res_q is not None
            mfe_hat = self.mfe_models.predict(x)
            mae_hat = self.mae_models.predict(x)
            mfe_25, mfe_50, mfe_75 = mfe_hat + self.mfe_res_q[0], mfe_hat + self.mfe_res_q[1], mfe_hat + self.mfe_res_q[2]
            mae_25, mae_50, mae_75 = mae_hat + self.mae_res_q[0], mae_hat + self.mae_res_q[1], mae_hat + self.mae_res_q[2]
        else:
            mfe_25, mfe_50, mfe_75 = [self.mfe_models[q].predict(x) for q in (0.25, 0.50, 0.75)]
            mfe_50 = np.maximum(mfe_50, mfe_25)
            mfe_75 = np.maximum(mfe_75, mfe_50)
            mae_25, mae_50, mae_75 = [self.mae_models[q].predict(x) for q in (0.25, 0.50, 0.75)]
            mae_50 = np.maximum(mae_50, mae_25)
            mae_75 = np.maximum(mae_75, mae_50)
        act_p = self.clf_act.predict_proba(x)
        if self.action_multipliers is not None:
            scaled = act_p * self.action_multipliers.reshape(1, -1)
            denom = np.maximum(scaled.sum(axis=1, keepdims=True), 1e-8)
            act_p = scaled / denom
        w0, w1, w2 = self.score_weights
        qual = w0 * p4 + w1 * p5 + w2 * (1.0 / (1.0 + np.exp(-np.clip(er, -5.0, 5.0))))
        return {
            "p_4r": p4,
            "p_5r": p5,
            "p_2r": p2,
            "exp_r": er,
            "mfe_q25": mfe_25,
            "mfe_q50": mfe_50,
            "mfe_q75": mfe_75,
            "mae_q25": mae_25,
            "mae_q50": mae_50,
            "mae_q75": mae_75,
            "action_probs": act_p,
            "quality_score": qual,
        }


def fit_logistic_ridge_model(
    x_tab_tr: np.ndarray,
    y_tr: dict[str, np.ndarray],
    *,
    C: float = 0.25,
    ridge_alpha: float = 25.0,
    sample_weight: np.ndarray | None = None,
    seed: int = 42,
) -> FrozenTabularPredictor:
    """Fit L2 Logistic Regression + Ridge models with balanced action weights and return frozen predictor."""
    clf_4r = LogisticRegression(C=C, max_iter=500, random_state=seed).fit(x_tab_tr, y_tr["hit_4r"], sample_weight=sample_weight)
    clf_5r = LogisticRegression(C=C, max_iter=500, random_state=seed).fit(x_tab_tr, y_tr["hit_5r"], sample_weight=sample_weight)
    clf_2r = LogisticRegression(C=C, max_iter=500, random_state=seed).fit(x_tab_tr, y_tr["hit_2r"], sample_weight=sample_weight)
    clf_act = LogisticRegression(C=C, max_iter=500, class_weight="balanced", random_state=seed).fit(
        x_tab_tr, y_tr["action_label"], sample_weight=sample_weight
    )
    reg_r = Ridge(alpha=ridge_alpha, random_state=seed).fit(x_tab_tr, y_tr["r_net_4r_1x"], sample_weight=sample_weight)
    reg_mfe = Ridge(alpha=ridge_alpha, random_state=seed).fit(x_tab_tr, y_tr["mfe_r"], sample_weight=sample_weight)
    reg_mae = Ridge(alpha=ridge_alpha, random_state=seed).fit(x_tab_tr, y_tr["mae_r"], sample_weight=sample_weight)
    mfe_res_q = np.quantile(y_tr["mfe_r"] - reg_mfe.predict(x_tab_tr), [0.25, 0.5, 0.75])
    mae_res_q = np.quantile(y_tr["mae_r"] - reg_mae.predict(x_tab_tr), [0.25, 0.5, 0.75])
    return FrozenTabularPredictor(
        clf_4r=clf_4r,
        clf_5r=clf_5r,
        clf_2r=clf_2r,
        clf_act=clf_act,
        reg_r=reg_r,
        mfe_models=reg_mfe,
        mae_models=reg_mae,
        kind="linear",
        mfe_res_q=mfe_res_q,
        mae_res_q=mae_res_q,
    )


def fit_predict_logistic_ridge(
    x_tab_tr: np.ndarray,
    y_tr: dict[str, np.ndarray],
    x_tab_eval: dict[str, np.ndarray],
    *,
    C: float = 0.25,
    ridge_alpha: float = 25.0,
    sample_weight: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, dict[str, np.ndarray]]:
    """Train L2 Logistic Regression + Ridge baselines on tabular features."""
    model = fit_logistic_ridge_model(x_tab_tr, y_tr, C=C, ridge_alpha=ridge_alpha, sample_weight=sample_weight, seed=seed)
    return {split_name: model.predict(x) for split_name, x in x_tab_eval.items()}


# ---------------------------------------------------------------------------
# 2. Gradient Boosting (XGBoost CUDA + LightGBM Cross-Check)
# ---------------------------------------------------------------------------
def fit_gbdt_model(
    x_tab_tr: np.ndarray,
    y_tr: dict[str, np.ndarray],
    x_tab_va: np.ndarray,
    y_va: dict[str, np.ndarray],
    *,
    cfg: StudyConfig,
    xgb_params: dict[str, Any] | None = None,
    sample_weight: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[FrozenTabularPredictor, dict[str, float]]:
    """Train regularized GPU-accelerated XGBoost multi-head predictors + LightGBM cross-check."""
    use_cuda = cfg.device.type == "cuda"
    xgb_dev = "cuda" if use_cuda else "cpu"
    n_est = 60 if cfg.mode == "smoke" else 280

    common: dict[str, Any] = {
        "n_estimators": n_est,
        "max_depth": 3,
        "learning_rate": 0.03,
        "subsample": 0.70,
        "colsample_bytree": 0.50,
        "reg_lambda": 25.0,
        "reg_alpha": 2.0,
        "min_child_weight": 60,
        "tree_method": "hist",
        "device": xgb_dev,
        "random_state": seed,
        "early_stopping_rounds": 30,
    }
    if xgb_params:
        common.update(xgb_params)

    def _fit_clf(target_key: str) -> xgb.XGBClassifier:
        m = xgb.XGBClassifier(**common, eval_metric="logloss")
        m.fit(
            x_tab_tr,
            y_tr[target_key],
            sample_weight=sample_weight,
            eval_set=[(x_tab_va, y_va[target_key])],
            verbose=False,
        )
        return m

    clf_4r = _fit_clf("hit_4r")
    clf_5r = _fit_clf("hit_5r")
    clf_2r = _fit_clf("hit_2r")

    _, act_sw = _balanced_action_weights(y_tr["action_label"], sample_weight=sample_weight, cap=3.0)
    clf_act = xgb.XGBClassifier(**common, objective="multi:softprob", num_class=3, eval_metric="mlogloss")
    clf_act.fit(
        x_tab_tr,
        y_tr["action_label"],
        sample_weight=act_sw,
        eval_set=[(x_tab_va, y_va["action_label"])],
        verbose=False,
    )

    reg_r = xgb.XGBRegressor(**common, objective="reg:pseudohubererror", eval_metric="mphe")
    reg_r.fit(
        x_tab_tr,
        y_tr["r_net_4r_1x"],
        sample_weight=sample_weight,
        eval_set=[(x_tab_va, y_va["r_net_4r_1x"])],
        verbose=False,
    )

    mfe_models = {}
    mae_models = {}
    for q in (0.25, 0.50, 0.75):
        qm_f = xgb.XGBRegressor(**common, objective="reg:quantileerror", quantile_alpha=q)
        qm_f.fit(x_tab_tr, y_tr["mfe_r"], sample_weight=sample_weight, eval_set=[(x_tab_va, y_va["mfe_r"])], verbose=False)
        mfe_models[q] = qm_f

        qm_a = xgb.XGBRegressor(**common, objective="reg:quantileerror", quantile_alpha=q)
        qm_a.fit(x_tab_tr, y_tr["mae_r"], sample_weight=sample_weight, eval_set=[(x_tab_va, y_va["mae_r"])], verbose=False)
        mae_models[q] = qm_a

    # LightGBM cross-check on validation 4R AUC
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=int(common["n_estimators"]),
        max_depth=int(common["max_depth"]),
        num_leaves=max(7, 2 ** int(common["max_depth"]) - 1),
        learning_rate=float(common["learning_rate"]),
        subsample=float(common["subsample"]),
        colsample_bytree=float(common["colsample_bytree"]),
        reg_lambda=float(common["reg_lambda"]),
        min_child_samples=max(25, int(common["min_child_weight"])),
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    lgb_clf.fit(
        x_tab_tr,
        y_tr["hit_4r"],
        sample_weight=sample_weight,
        eval_set=[(x_tab_va, y_va["hit_4r"])],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    lgb_va_p4 = lgb_clf.predict_proba(x_tab_va)[:, 1]
    xgb_va_p4 = clf_4r.predict_proba(x_tab_va)[:, 1]
    corr = (
        float(np.corrcoef(xgb_va_p4, lgb_va_p4)[0, 1])
        if (len(xgb_va_p4) > 2 and np.std(xgb_va_p4) > 1e-12 and np.std(lgb_va_p4) > 1e-12)
        else 0.0
    )
    crosscheck = {
        "xgb_val_auc_4r": float(roc_auc_score(y_va["hit_4r"], xgb_va_p4)) if len(np.unique(y_va["hit_4r"])) > 1 else 0.5,
        "lgb_val_auc_4r": float(roc_auc_score(y_va["hit_4r"], lgb_va_p4)) if len(np.unique(y_va["hit_4r"])) > 1 else 0.5,
        "xgb_lgb_rank_corr": corr,
    }
    model = FrozenTabularPredictor(
        clf_4r=clf_4r,
        clf_5r=clf_5r,
        clf_2r=clf_2r,
        clf_act=clf_act,
        reg_r=reg_r,
        mfe_models=mfe_models,
        mae_models=mae_models,
        kind="gbdt",
    )
    return model, crosscheck


def fit_predict_gbdt(
    x_tab_tr: np.ndarray,
    y_tr: dict[str, np.ndarray],
    x_tab_va: np.ndarray,
    y_va: dict[str, np.ndarray],
    x_tab_eval: dict[str, np.ndarray],
    *,
    cfg: StudyConfig,
    xgb_params: dict[str, Any] | None = None,
    sample_weight: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, float]]:
    """Train GPU-accelerated XGBoost multi-head predictors + LightGBM cross-check."""
    model, crosscheck = fit_gbdt_model(
        x_tab_tr, y_tr, x_tab_va, y_va, cfg=cfg, xgb_params=xgb_params, sample_weight=sample_weight, seed=seed
    )
    return {split_name: model.predict(x) for split_name, x in x_tab_eval.items()}, crosscheck


# ---------------------------------------------------------------------------
# 3. 2D Candlestick CNN Backbone + Multi-Scale Stem + GroupNorm + Spatial Attn
# ---------------------------------------------------------------------------
class SEBlock2D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


def _gn(channels: int) -> nn.GroupNorm:
    groups = 8
    while groups > 1 and (channels % groups != 0):
        groups //= 2
    return nn.GroupNorm(groups, channels)


class ResSEBlock2D(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1, dropout: float = 0.15) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = _gn(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = _gn(out_c)
        self.se = SEBlock2D(out_c)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), _gn(out_c))
            if stride != 1 or in_c != out_c
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = self.se(self.gn2(self.conv2(h)))
        return F.gelu(h + self.skip(x))


class CandlestickCNNBackbone(nn.Module):
    """Multi-scale ResNet-SE 2D CNN with GroupNorm & Spatial Attention over (B, 4, 48, 48) causal charts."""

    def __init__(self, in_channels: int = 4, out_dim: int = 64, dropout: float = 0.20) -> None:
        super().__init__()
        self.stem_3x3 = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_vert = nn.Conv2d(in_channels, 8, kernel_size=(5, 1), stride=1, padding=(2, 0), bias=False)
        self.stem_horiz = nn.Conv2d(in_channels, 8, kernel_size=(1, 5), stride=1, padding=(0, 2), bias=False)
        self.stem_norm = nn.Sequential(_gn(32), nn.GELU())

        mid_c = max(48, (out_dim // 4) * 3)
        self.stage1 = ResSEBlock2D(32, 48, stride=2, dropout=dropout * 0.5)     # 24x24
        self.stage2 = ResSEBlock2D(48, mid_c, stride=2, dropout=dropout * 0.8)  # 12x12
        self.stage3 = ResSEBlock2D(mid_c, out_dim, stride=2, dropout=dropout)   # 6x6 (Grad-CAM target)

        self.spatial_attn = nn.Conv2d(out_dim, 1, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)

    def _augment_train_images(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        bsz, _c, h, w = x.shape
        # Mild amplitude jitter on rendered non-zero glyphs + vectorized spatial cutout on 35% of batch
        noise = 1.0 + 0.06 * torch.randn((bsz, 1, 1, 1), device=x.device, dtype=x.dtype)
        x = torch.clamp(x * noise, 0.0, 1.0)
        do_cut = (torch.rand((bsz,), device=x.device) < 0.35)
        if torch.any(do_cut):
            yy = torch.arange(h, device=x.device).view(1, 1, h, 1)
            xx = torch.arange(w, device=x.device).view(1, 1, 1, w)
            cy = torch.randint(4, max(5, h - 4), (bsz, 1, 1, 1), device=x.device)
            cx = torch.randint(4, max(5, w - 4), (bsz, 1, 1, 1), device=x.device)
            half = 4
            patch_mask = (yy >= cy - half) & (yy < cy + half) & (xx >= cx - half) & (xx < cx + half)
            active_cut = do_cut.view(bsz, 1, 1, 1) & patch_mask
            x = x.masked_fill(active_cut, 0.0)
        return x

    def forward_features(self, x_img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x_img.dtype == torch.uint8:
            x = x_img.float() * (1.0 / 255.0)
        else:
            x = x_img.float()
        x = self._augment_train_images(x)
        stem = torch.cat([self.stem_3x3(x), self.stem_vert(x), self.stem_horiz(x)], dim=1)
        h = self.stem_norm(stem)
        h = self.stage1(h)
        h = self.stage2(h)
        fmap = self.stage3(h)  # (B, out_dim, 6, 6)

        bsz, ch, hh, ww = fmap.shape
        attn_logits = self.spatial_attn(fmap).view(bsz, 1, hh * ww)
        attn_w = torch.softmax(attn_logits, dim=-1)
        attn_pool = torch.bmm(fmap.view(bsz, ch, hh * ww), attn_w.transpose(1, 2)).squeeze(-1)
        avg_pool = self.pool(fmap).flatten(1)
        emb = self.norm(self.drop(0.5 * avg_pool + 0.5 * attn_pool))
        return emb, fmap

    def forward(self, x_img: torch.Tensor) -> torch.Tensor:
        emb, _ = self.forward_features(x_img)
        return emb


# ---------------------------------------------------------------------------
# 4. Gated Causal TCN + Temporal Attention Pooling + Query MHA
# ---------------------------------------------------------------------------
class CausalConv1d(nn.Module):
    """1D convolution with explicit left-only causal padding (zero future leakage)."""

    def __init__(self, in_c: int, out_c: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_c, out_c, kernel_size=kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class GatedCausalResBlock(nn.Module):
    """WaveNet-style gated dilated causal residual block: tanh(f) * sigmoid(g)."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.25) -> None:
        super().__init__()
        self.conv_f = CausalConv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.conv_g = CausalConv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.proj = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = _gn(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = torch.tanh(self.conv_f(x)) * torch.sigmoid(self.conv_g(x))
        out = self.drop(self.proj(gated))
        return self.norm(x + out)


class GatedCausalTCNBackbone(nn.Module):
    """Dilated Gated Causal TCN + Temporal Attention Pooling + Last-State Query MHA."""

    def __init__(self, in_features: int = 24, hidden_dim: int = 64, out_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.in_drop = nn.Dropout1d(0.10)
        self.stem = nn.Sequential(
            CausalConv1d(in_features, hidden_dim, kernel_size=1, dilation=1),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                GatedCausalResBlock(hidden_dim, kernel_size=3, dilation=d, dropout=dropout)
                for d in (1, 2, 4, 8)
            ]
        )
        self.attn_score = nn.Sequential(
            nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
            nn.Tanh(),
            nn.Linear(max(16, hidden_dim // 2), 1),
        )
        n_heads = 4 if hidden_dim % 4 == 0 else 2
        self.mha = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=n_heads, dropout=min(0.25, dropout), batch_first=True)
        self.gate = nn.Parameter(torch.tensor(0.5))
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward_with_attention(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Strictly causal point-wise input regularization during training only
        x = x_seq
        if self.training:
            x = self.in_drop(x) + 0.04 * torch.randn_like(x)
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        seq_h = h.transpose(1, 2)  # (B, L, H)
        scores = self.attn_score(seq_h).squeeze(-1)  # (B, L)
        attn_w = torch.softmax(scores, dim=-1)       # (B, L)
        pooled = torch.sum(seq_h * attn_w.unsqueeze(-1), dim=1)  # (B, H)

        last_state = seq_h[:, -1:, :]  # (B, 1, H)
        mha_out, _ = self.mha(last_state, seq_h, seq_h, need_weights=False)
        queried = seq_h[:, -1, :] + self.gate * mha_out.squeeze(1)

        emb = self.proj(torch.cat([pooled, queried], dim=-1))
        return emb, attn_w

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        emb, _ = self.forward_with_attention(x_seq)
        return emb


# ---------------------------------------------------------------------------
# 5. Multi-Task Heads & Anti-Overfit Multimodal Gated Fusion Network
# ---------------------------------------------------------------------------
class MultiTaskHeads(nn.Module):
    """Shared multi-task head predicting 2R/4R/5R probs, E[R], non-crossing MFE/MAE quantiles, and Long/Short/Reject."""

    def __init__(self, in_dim: int = 64, dropout: float = 0.25, multitask: bool = True) -> None:
        super().__init__()
        self.multitask = multitask
        hid = max(32, in_dim // 2)
        self.head_probs = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, 3),  # [logit_2r, logit_4r, logit_5r]
        )
        self.head_exp_r = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, 1),
        )
        self.head_mfe_q = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.GELU(),
            nn.Linear(hid, 3),
        )
        self.head_mae_q = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.GELU(),
            nn.Linear(hid, 3),
        )
        self.head_action = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, 3),  # [REJECT, LONG, SHORT]
        )

    @staticmethod
    def _monotonic_quantiles(raw: torch.Tensor) -> torch.Tensor:
        q25 = raw[:, 0:1]
        q50 = q25 + F.softplus(raw[:, 1:2])
        q75 = q50 + F.softplus(raw[:, 2:3])
        return torch.cat([q25, q50, q75], dim=-1)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        logits_probs = self.head_probs(z)
        exp_r = self.head_exp_r(z).squeeze(-1)
        mfe_q = self._monotonic_quantiles(self.head_mfe_q(z))
        mae_q = self._monotonic_quantiles(self.head_mae_q(z))
        logits_act = self.head_action(z)
        return {
            "logits_probs": logits_probs,
            "exp_r": exp_r,
            "mfe_q": mfe_q,
            "mae_q": mae_q,
            "logits_action": logits_act,
        }


class MultimodalSetupNet(nn.Module):
    """Anti-Overfit Multimodal Setup Intelligence Architecture (CNN + Gated Causal TCN + Tabular MLP)."""

    def __init__(
        self,
        in_tab_dim: int,
        in_seq_channels: int = 24,
        in_img_channels: int = 4,
        embed_dim: int = 64,
        *,
        tcn_hidden_dim: int = 64,
        dropout: float = 0.25,
        modality_dropout: float = 0.20,
        use_img: bool = True,
        use_seq: bool = True,
        use_tab: bool = True,
        multitask: bool = True,
    ) -> None:
        super().__init__()
        if not (use_img or use_seq or use_tab):
            raise ValueError("At least one modality must be enabled")
        self.use_img = use_img
        self.use_seq = use_seq
        self.use_tab = use_tab
        self.multitask = multitask
        self.embed_dim = embed_dim
        self.modality_dropout = float(modality_dropout)

        self.cnn = CandlestickCNNBackbone(in_img_channels, embed_dim, dropout=dropout) if use_img else None
        self.tcn = GatedCausalTCNBackbone(in_seq_channels, hidden_dim=tcn_hidden_dim, out_dim=embed_dim, dropout=dropout) if use_seq else None
        self.tab_mlp = (
            nn.Sequential(
                nn.Dropout(dropout * 0.5),
                nn.Linear(in_tab_dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
            )
            if use_tab
            else None
        )

        self.aux_img_head = nn.Linear(embed_dim, 1) if use_img else None
        self.aux_seq_head = nn.Linear(embed_dim, 1) if use_seq else None
        self.aux_tab_head = nn.Linear(embed_dim, 1) if use_tab else None

        n_active = int(use_img) + int(use_seq) + int(use_tab)
        self.n_active = n_active
        if n_active > 1:
            self.gate_net = nn.Sequential(
                nn.Linear(embed_dim * n_active, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, n_active),
            )
            self.fusion_res = nn.Sequential(
                nn.Linear(embed_dim * n_active, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.fusion_norm = nn.LayerNorm(embed_dim)
        else:
            self.gate_net = None
            self.fusion_res = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
            )
            self.fusion_norm = nn.Identity()

        self.heads = MultiTaskHeads(embed_dim, dropout=dropout, multitask=multitask)

    def forward(
        self,
        x_tab: torch.Tensor,
        x_seq: torch.Tensor,
        x_img: torch.Tensor,
        *,
        return_extras: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        embs: list[torch.Tensor] = []
        aux_logits: list[torch.Tensor] = []
        attn_w: torch.Tensor | None = None
        fmap: torch.Tensor | None = None

        if self.cnn is not None:
            e_img, fmap = self.cnn.forward_features(x_img)
            embs.append(e_img)
            if self.aux_img_head is not None:
                aux_logits.append(self.aux_img_head(e_img).squeeze(-1))
        if self.tcn is not None:
            e_seq, attn_w = self.tcn.forward_with_attention(x_seq)
            embs.append(e_seq)
            if self.aux_seq_head is not None:
                aux_logits.append(self.aux_seq_head(e_seq).squeeze(-1))
        if self.tab_mlp is not None:
            tab_in = x_tab
            if self.training:
                tab_in = tab_in + 0.04 * torch.randn_like(tab_in)
            e_tab = self.tab_mlp(tab_in)
            embs.append(e_tab)
            if self.aux_tab_head is not None:
                aux_logits.append(self.aux_tab_head(e_tab).squeeze(-1))

        if len(embs) == 1:
            z_fused = self.fusion_res(embs[0])
            mod_w = torch.ones((x_tab.size(0), 1), device=x_tab.device, dtype=z_fused.dtype)
        else:
            assert self.gate_net is not None
            bsz = x_tab.size(0)
            embs_d = list(embs)
            gate_mask = torch.ones((bsz, len(embs)), device=x_tab.device, dtype=torch.bool)
            if self.training and self.modality_dropout > 0.0:
                apply_drop = torch.rand((bsz,), device=x_tab.device) < self.modality_dropout
                drop_choice = torch.randint(0, len(embs), (bsz,), device=x_tab.device)
                for j in range(len(embs)):
                    drop_j = apply_drop & (drop_choice == j)
                    if torch.any(drop_j):
                        keep_f = (~drop_j).to(embs_d[j].dtype).unsqueeze(-1)
                        embs_d[j] = embs_d[j] * keep_f
                        gate_mask[:, j] = ~drop_j

            cat = torch.cat(embs_d, dim=-1)
            gate_logits = self.gate_net(cat)
            gate_logits = gate_logits.masked_fill(~gate_mask, -1e4)
            mod_w = torch.softmax(gate_logits, dim=-1)  # (B, n_active)
            weighted = sum(mod_w[:, i : i + 1] * embs_d[i] for i in range(len(embs_d)))
            res = self.fusion_res(cat)
            z_fused = self.fusion_norm(weighted + 0.35 * res)

        out: dict[str, Any] = self.heads(z_fused)
        out["modality_weights"] = mod_w
        if aux_logits:
            out["aux_logits_4r"] = aux_logits
        if return_extras:
            out["embedding"] = z_fused
            if attn_w is not None:
                out["temporal_attention"] = attn_w
            if fmap is not None:
                out["cnn_fmap"] = fmap
        return out


# ---------------------------------------------------------------------------
# Multi-Task Anti-Overfit Loss, EMA Weight Averaging & Training Loop
# ---------------------------------------------------------------------------
def _weighted_mean(vals: torch.Tensor, sample_w: torch.Tensor | None) -> torch.Tensor:
    if sample_w is None:
        return vals.mean()
    w = sample_w.to(vals.dtype)
    return (vals * w).sum() / torch.clamp(w.sum(), min=1e-6)


def _pinball_loss(
    pred_q: torch.Tensor,
    target: torch.Tensor,
    quantiles: tuple[float, ...] = (0.25, 0.50, 0.75),
    sample_w: torch.Tensor | None = None,
) -> torch.Tensor:
    loss = torch.zeros((), device=pred_q.device, dtype=pred_q.dtype)
    for j, q in enumerate(quantiles):
        err = target - pred_q[:, j]
        pin = torch.maximum(q * err, (q - 1.0) * err)
        loss = loss + _weighted_mean(pin, sample_w)
    return loss / float(len(quantiles))


def _compute_multitask_loss(
    out: dict[str, Any],
    b_y2: torch.Tensor,
    b_y4: torch.Tensor,
    b_y5: torch.Tensor,
    b_r: torch.Tensor,
    b_mfe: torch.Tensor,
    b_mae: torch.Tensor,
    b_act: torch.Tensor,
    *,
    multitask: bool,
    b_w: torch.Tensor | None = None,
    act_class_weights: torch.Tensor | None = None,
    label_smooth_eps: float = 0.02,
    aux_branch_weight: float = 0.20,
    gate_entropy_reg: float = 0.03,
) -> torch.Tensor:
    """Anti-overfit loss: unweighted smoothed BCE (calibrated!), uniqueness weighting, aux branch & gate entropy."""
    lp = out["logits_probs"]
    eps = float(label_smooth_eps)
    y4_s = b_y4 * (1.0 - eps) + 0.5 * eps
    bce_4r = _weighted_mean(F.binary_cross_entropy_with_logits(lp[:, 1], y4_s, reduction="none"), b_w)
    if not multitask:
        total = bce_4r
    else:
        y2_s = b_y2 * (1.0 - eps) + 0.5 * eps
        y5_s = b_y5 * (1.0 - eps) + 0.5 * eps
        bce_2r = _weighted_mean(F.binary_cross_entropy_with_logits(lp[:, 0], y2_s, reduction="none"), b_w)
        bce_5r = _weighted_mean(F.binary_cross_entropy_with_logits(lp[:, 2], y5_s, reduction="none"), b_w)
        loss_r = _weighted_mean(F.huber_loss(out["exp_r"], b_r, delta=1.25, reduction="none"), b_w)
        loss_mfe = _pinball_loss(out["mfe_q"], b_mfe, sample_w=b_w)
        loss_mae = _pinball_loss(out["mae_q"], b_mae, sample_w=b_w)
        cw = act_class_weights.to(lp.dtype) if act_class_weights is not None else None
        loss_act = _weighted_mean(
            F.cross_entropy(out["logits_action"], b_act, weight=cw, reduction="none"), b_w
        )
        total = (
            1.25 * bce_4r
            + 0.70 * bce_5r
            + 0.40 * bce_2r
            + 0.40 * loss_r
            + 0.20 * (loss_mfe + loss_mae)
            + 0.35 * loss_act
        )

    # Auxiliary per-modality 4R heads prevent CNN/TCN gradient starvation during fusion
    aux_list = out.get("aux_logits_4r")
    if aux_branch_weight > 0.0 and aux_list and len(aux_list) > 1:
        aux_loss = torch.zeros((), device=lp.device, dtype=lp.dtype)
        for alog in aux_list:
            aux_loss = aux_loss + _weighted_mean(
                F.binary_cross_entropy_with_logits(alog, y4_s, reduction="none"), b_w
            )
        total = total + float(aux_branch_weight) * (aux_loss / float(len(aux_list)))

    # Gate entropy regularization prevents trivial single-branch collapse
    mod_w = out.get("modality_weights")
    if gate_entropy_reg > 0.0 and mod_w is not None and mod_w.shape[1] > 1:
        mw = torch.clamp(mod_w.float(), min=1e-5)
        entropy = -(mw * torch.log(mw)).sum(dim=-1).mean()
        total = total - float(gate_entropy_reg) * entropy

    return total


@torch.no_grad()
def predict_torch_model(
    model: MultimodalSetupNet,
    x_tab: np.ndarray,
    x_seq: np.ndarray,
    x_img: np.ndarray,
    *,
    cfg: StudyConfig,
    batch_size: int | None = None,
    return_embeddings: bool = True,
    action_multipliers: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run batched mixed-precision inference returning unified numpy outputs."""
    model.eval()
    dev = cfg.device
    bs = batch_size or max(cfg.batch_size * 2, 256)
    ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(x_tab)),
        torch.from_numpy(np.ascontiguousarray(x_seq)),
        torch.from_numpy(np.ascontiguousarray(x_img)),
    )
    loader = DataLoader(ds, batch_size=bs, shuffle=False, pin_memory=(dev.type == "cuda"))

    p2_l, p4_l, p5_l, er_l = [], [], [], []
    mfe_l, mae_l, act_l = [], [], []
    emb_l, mod_l, att_l = [], [], []

    use_amp = dev.type == "cuda"
    for bt, bs_t, bi in loader:
        bt = bt.to(dev, non_blocking=True)
        bs_t = bs_t.to(dev, non_blocking=True)
        bi = bi.to(dev, non_blocking=True)
        with torch.amp.autocast(dev.type, dtype=cfg.amp_dtype, enabled=use_amp):
            out = model(bt, bs_t, bi, return_extras=return_embeddings)
        probs = torch.sigmoid(out["logits_probs"].float()).cpu().numpy()
        p2_l.append(probs[:, 0])
        p4_l.append(probs[:, 1])
        p5_l.append(probs[:, 2])
        er_l.append(out["exp_r"].float().cpu().numpy())
        mfe_l.append(out["mfe_q"].float().cpu().numpy())
        mae_l.append(out["mae_q"].float().cpu().numpy())
        act_l.append(torch.softmax(out["logits_action"].float(), dim=-1).cpu().numpy())
        if return_embeddings:
            emb_l.append(out["embedding"].float().cpu().numpy())
            mod_l.append(out["modality_weights"].float().cpu().numpy())
            if "temporal_attention" in out:
                att_l.append(out["temporal_attention"].float().cpu().numpy())

    p2 = np.concatenate(p2_l)
    p4 = np.concatenate(p4_l)
    p5 = np.concatenate(p5_l)
    er = np.concatenate(er_l)
    mfe = np.concatenate(mfe_l)
    mae = np.concatenate(mae_l)
    act = np.concatenate(act_l)
    if action_multipliers is not None:
        scaled = act * action_multipliers.reshape(1, -1)
        act = scaled / np.maximum(scaled.sum(axis=1, keepdims=True), 1e-8)
    qual = 0.45 * p4 + 0.25 * p5 + 0.30 * (1.0 / (1.0 + np.exp(-np.clip(er, -5.0, 5.0))))

    res: dict[str, np.ndarray] = {
        "p_4r": p4,
        "p_5r": p5,
        "p_2r": p2,
        "exp_r": er,
        "mfe_q25": mfe[:, 0],
        "mfe_q50": mfe[:, 1],
        "mfe_q75": mfe[:, 2],
        "mae_q25": mae[:, 0],
        "mae_q50": mae[:, 1],
        "mae_q75": mae[:, 2],
        "action_probs": act,
        "quality_score": qual,
    }
    if return_embeddings and emb_l:
        res["embedding"] = np.concatenate(emb_l)
        res["modality_weights"] = np.concatenate(mod_l)
        if att_l:
            res["temporal_attention"] = np.concatenate(att_l)
    return res


def _spearman_corr_fast(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return 0.0
    ra = np.argsort(np.argsort(a, kind="mergesort"), kind="mergesort").astype(np.float64)
    rb = np.argsort(np.argsort(b, kind="mergesort"), kind="mergesort").astype(np.float64)
    c = float(np.corrcoef(ra, rb)[0, 1])
    return 0.0 if np.isnan(c) else c


def train_torch_model(
    model_name: str,
    x_tab_tr: np.ndarray,
    x_seq_tr: np.ndarray,
    x_img_tr: np.ndarray,
    y_tr: dict[str, np.ndarray],
    x_tab_va: np.ndarray,
    x_seq_va: np.ndarray,
    x_img_va: np.ndarray,
    y_va: dict[str, np.ndarray],
    *,
    cfg: StudyConfig,
    use_img: bool,
    use_seq: bool,
    use_tab: bool,
    multitask: bool = True,
    seed: int = 42,
    embed_dim: int = 64,
    tcn_hidden_dim: int = 64,
    dropout: float = 0.25,
    modality_dropout: float = 0.20,
    lr: float = 7.0e-4,
    weight_decay: float = 2.0e-2,
    label_smooth_eps: float = 0.02,
    aux_branch_weight: float = 0.20,
    gate_entropy_reg: float = 0.03,
    ema_decay: float = 0.985,
    sample_weight: np.ndarray | None = None,
    batch_size: int | None = None,
    max_epochs: int | None = None,
    profiler: GPUProfiler | None = None,
) -> tuple[MultimodalSetupNet, dict[str, Any]]:
    """Train one PyTorch neural model with EMA weights, warmup+cosine LR, uniqueness weighting, and Dev-Val early stopping."""
    set_all_seeds(seed)
    dev = cfg.device
    bs = batch_size or cfg.batch_size
    epochs = max_epochs or cfg.max_epochs

    model = MultimodalSetupNet(
        in_tab_dim=x_tab_tr.shape[1],
        in_seq_channels=x_seq_tr.shape[1],
        in_img_channels=x_img_tr.shape[1],
        embed_dim=embed_dim,
        tcn_hidden_dim=tcn_hidden_dim,
        dropout=dropout,
        modality_dropout=modality_dropout,
        use_img=use_img,
        use_seq=use_seq,
        use_tab=use_tab,
        multitask=multitask,
    ).to(dev)

    act_cw_np, _ = _balanced_action_weights(y_tr["action_label"], sample_weight=None, cap=3.0)
    act_cw_t = torch.from_numpy(act_cw_np).to(dev)
    sw_np = np.ones(len(x_tab_tr), dtype=np.float32) if sample_weight is None else np.asarray(sample_weight, dtype=np.float32)

    ds_tr = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(x_tab_tr)),
        torch.from_numpy(np.ascontiguousarray(x_seq_tr)),
        torch.from_numpy(np.ascontiguousarray(x_img_tr)),
        torch.from_numpy(y_tr["hit_2r"].astype(np.float32)),
        torch.from_numpy(y_tr["hit_4r"].astype(np.float32)),
        torch.from_numpy(y_tr["hit_5r"].astype(np.float32)),
        torch.from_numpy(y_tr["r_net_4r_1x"].astype(np.float32)),
        torch.from_numpy(y_tr["mfe_r"].astype(np.float32)),
        torch.from_numpy(y_tr["mae_r"].astype(np.float32)),
        torch.from_numpy(y_tr["action_label"].astype(np.int64)),
        torch.from_numpy(sw_np),
    )
    train_loader = DataLoader(ds_tr, batch_size=bs, shuffle=True, pin_memory=(dev.type == "cuda"), drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup_ep = 2 if epochs >= 6 else 1

    def _lr_lambda(ep: int) -> float:
        if ep < warmup_ep:
            return float(ep + 1) / float(warmup_ep)
        denom = max(epochs - warmup_ep, 1)
        prog = float(ep - warmup_ep) / float(denom)
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * min(prog, 1.0))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_amp = dev.type == "cuda"
    use_scaler = use_amp and (cfg.amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # EMA shadow state dictionary on device (parameters only; buffers copied directly)
    ema_state: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    param_keys = {name for name, _ in model.named_parameters()}

    best_score = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    best_val_auc4 = 0.5
    patience = 6 if cfg.mode == "gpu_full" else 3
    no_improve = 0
    history: list[dict[str, float]] = []

    total_samples = len(ds_tr) * epochs
    ctx = profiler.track(model_name, n_samples=total_samples) if profiler is not None else None
    if ctx is not None:
        ctx.__enter__()

    try:
        epochs_run = 0
        for epoch in range(1, epochs + 1):
            epochs_run = epoch
            model.train()
            tr_loss_sum = 0.0
            n_seen = 0
            for bt, bs_t, bi, y2, y4, y5, yr, ymfe, ymae, yact, bw in train_loader:
                bt = bt.to(dev, non_blocking=True)
                bs_t = bs_t.to(dev, non_blocking=True)
                bi = bi.to(dev, non_blocking=True)
                y2 = y2.to(dev, non_blocking=True)
                y4 = y4.to(dev, non_blocking=True)
                y5 = y5.to(dev, non_blocking=True)
                yr = yr.to(dev, non_blocking=True)
                ymfe = ymfe.to(dev, non_blocking=True)
                ymae = ymae.to(dev, non_blocking=True)
                yact = yact.to(dev, non_blocking=True)
                bw = bw.to(dev, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(dev.type, dtype=cfg.amp_dtype, enabled=use_amp):
                    out = model(bt, bs_t, bi, return_extras=False)
                    loss = _compute_multitask_loss(
                        out,
                        y2,
                        y4,
                        y5,
                        yr,
                        ymfe,
                        ymae,
                        yact,
                        multitask=multitask,
                        b_w=bw,
                        act_class_weights=act_cw_t,
                        label_smooth_eps=label_smooth_eps,
                        aux_branch_weight=aux_branch_weight,
                        gate_entropy_reg=gate_entropy_reg,
                    )
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                with torch.no_grad():
                    cur_sd = model.state_dict()
                    for k, v in cur_sd.items():
                        if k in param_keys and v.is_floating_point():
                            ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                        else:
                            ema_state[k].copy_(v.detach())

                tr_loss_sum += float(loss.detach()) * bt.size(0)
                n_seen += bt.size(0)

            scheduler.step()

            # Evaluate validation strictly using smoothed EMA weights, then restore live weights if training continues
            live_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state, strict=True)
            va_preds = predict_torch_model(model, x_tab_va, x_seq_va, x_img_va, cfg=cfg, return_embeddings=False)
            y_va_4 = y_va["hit_4r"]
            auc4 = float(roc_auc_score(y_va_4, va_preds["p_4r"])) if len(np.unique(y_va_4)) > 1 else 0.5
            p_clip = np.clip(va_preds["p_4r"], 1e-5, 1.0 - 1e-5)
            val_bce = -float(np.mean(y_va_4 * np.log(p_clip) + (1.0 - y_va_4) * np.log(1.0 - p_clip)))
            r_va = y_va["r_net_4r_1x"]
            ic = _spearman_corr_fast(va_preds["quality_score"], r_va)
            val_score = 0.55 * auc4 - 0.35 * val_bce + 0.10 * ic
            history.append({"epoch": float(epoch), "train_loss": tr_loss_sum / max(n_seen, 1), "val_auc4": auc4, "val_bce": val_bce, "val_ic": ic})

            if val_score > best_score + 1e-4:
                best_score = val_score
                best_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}
                best_epoch = epoch
                best_val_auc4 = auc4
                no_improve = 0
            else:
                no_improve += 1

            model.load_state_dict(live_backup, strict=True)
            if no_improve >= patience and epoch >= 4:
                break

        if ctx is not None:
            ctx.set_samples(len(ds_tr) * epochs_run)
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)

    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    # Measure Train vs Val AUC gap on restored best EMA weights (subsample up to 8192 train rows for speed)
    cap_tr = min(len(x_tab_tr), 8192)
    tr_sub_p = predict_torch_model(
        model, x_tab_tr[:cap_tr], x_seq_tr[:cap_tr], x_img_tr[:cap_tr], cfg=cfg, return_embeddings=False
    )
    y_tr_sub = y_tr["hit_4r"][:cap_tr]
    train_auc4 = float(roc_auc_score(y_tr_sub, tr_sub_p["p_4r"])) if len(np.unique(y_tr_sub)) > 1 else 0.5

    va_final_p = predict_torch_model(model, x_tab_va, x_seq_va, x_img_va, cfg=cfg, return_embeddings=True)
    mod_means = (
        [round(float(x), 4) for x in va_final_p["modality_weights"].mean(axis=0)]
        if "modality_weights" in va_final_p
        else [1.0]
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    meta = {
        "model_name": model_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_score": round(best_score, 5),
        "train_auc4": round(train_auc4, 5),
        "val_auc4": round(best_val_auc4, 5),
        "overfit_gap": round(train_auc4 - best_val_auc4, 5),
        "modality_mean_weights": mod_means,
        "n_params": int(n_params),
        "history": history,
    }
    return model, meta


# ---------------------------------------------------------------------------
# Grad-CAM Visual Attribution for 2D Candlestick CNN
# ---------------------------------------------------------------------------
def compute_gradcam(
    model: MultimodalSetupNet,
    x_tab: np.ndarray,
    x_seq: np.ndarray,
    x_img: np.ndarray,
    *,
    cfg: StudyConfig,
    target_head: str = "p_4r",
) -> np.ndarray:
    """Compute (N, 48, 48) normalized Grad-CAM heatmaps over the causal candlestick images."""
    if model.cnn is None:
        raise ValueError("Model has no 2D CNN branch for Grad-CAM")
    model.eval()
    dev = cfg.device
    bt = torch.from_numpy(np.ascontiguousarray(x_tab)).to(dev)
    bs_t = torch.from_numpy(np.ascontiguousarray(x_seq)).to(dev)
    bi = torch.from_numpy(np.ascontiguousarray(x_img)).to(dev)

    out = model(bt, bs_t, bi, return_extras=True)
    fmap = out["cnn_fmap"]  # (B, C, 6, 6)
    fmap.retain_grad()

    if target_head == "p_4r":
        score = out["logits_probs"][:, 1].sum()
    elif target_head == "p_5r":
        score = out["logits_probs"][:, 2].sum()
    else:
        score = out["exp_r"].sum()

    model.zero_grad(set_to_none=True)
    score.backward()

    grads = fmap.grad
    assert grads is not None
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * fmap).sum(dim=1, keepdim=True))
    cam_up = F.interpolate(cam, size=(x_img.shape[2], x_img.shape[3]), mode="bilinear", align_corners=False)
    cam_np = cam_up.squeeze(1).detach().cpu().numpy()
    out_cams = np.zeros_like(cam_np, dtype=np.float32)
    for i in range(len(cam_np)):
        cmax = float(cam_np[i].max())
        cmin = float(cam_np[i].min())
        if cmax > cmin + 1e-8:
            out_cams[i] = (cam_np[i] - cmin) / (cmax - cmin)
    return out_cams


# ---------------------------------------------------------------------------
# Validation-Only Probability Calibrator, Score Blending & Action Thresholds
# ---------------------------------------------------------------------------
@dataclass
class ProbabilityCalibrator:
    """Fit calibration strictly on validation predictions and apply frozen to OOS."""

    method: str
    platt: LogisticRegression | None = None
    iso: IsotonicRegression | None = None
    val_brier_raw: float = 0.0
    val_brier_cal: float = 0.0

    @classmethod
    def fit_best(cls, p_val: np.ndarray, y_val: np.ndarray) -> ProbabilityCalibrator:
        p_clip = np.clip(p_val, 1e-5, 1.0 - 1e-5)
        y_bin = np.asarray(y_val, dtype=np.int64)
        brier_raw = float(brier_score_loss(y_bin, p_clip))
        if len(np.unique(y_bin)) < 2 or len(y_bin) < 40:
            return cls(method="identity", val_brier_raw=brier_raw, val_brier_cal=brier_raw)

        logits = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
        platt = LogisticRegression(C=10.0, max_iter=300)
        platt.fit(logits, y_bin)
        p_platt = platt.predict_proba(logits)[:, 1]
        brier_platt = float(brier_score_loss(y_bin, p_platt))

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_clip, y_bin)
        p_iso = iso.predict(p_clip)
        brier_iso = float(brier_score_loss(y_bin, p_iso))

        if brier_platt <= brier_iso + 0.001 and brier_platt <= brier_raw:
            return cls(method="platt", platt=platt, val_brier_raw=brier_raw, val_brier_cal=brier_platt)
        if brier_iso < brier_raw:
            return cls(method="isotonic", iso=iso, val_brier_raw=brier_raw, val_brier_cal=brier_iso)
        return cls(method="identity", val_brier_raw=brier_raw, val_brier_cal=brier_raw)

    def transform(self, p: np.ndarray) -> np.ndarray:
        p_clip = np.clip(p, 1e-5, 1.0 - 1e-5)
        if self.method == "platt" and self.platt is not None:
            logits = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
            return np.clip(self.platt.predict_proba(logits)[:, 1], 1e-5, 1.0 - 1e-5)
        if self.method == "isotonic" and self.iso is not None:
            return np.clip(self.iso.predict(p_clip), 1e-5, 1.0 - 1e-5)
        return p_clip


def apply_calibrated_quality_score(
    preds: dict[str, np.ndarray],
    cal4: ProbabilityCalibrator | None,
    cal5: ProbabilityCalibrator | None,
    blend_weights: tuple[float, float, float] = (0.45, 0.25, 0.30),
) -> np.ndarray:
    """Compute calibrated quality score from calibrated P(4R), P(5R), and sigmoid(E[R])."""
    p4_c = cal4.transform(preds["p_4r"]) if cal4 is not None else np.clip(preds["p_4r"], 1e-5, 1.0 - 1e-5)
    p5_c = cal5.transform(preds["p_5r"]) if cal5 is not None else np.clip(preds["p_5r"], 1e-5, 1.0 - 1e-5)
    sig_er = 1.0 / (1.0 + np.exp(-np.clip(preds["exp_r"], -4.0, 4.0)))
    w0, w1, w2 = blend_weights
    return (w0 * p4_c + w1 * p5_c + w2 * sig_er).astype(np.float64)


def fit_optimal_score_blend(
    preds_val: dict[str, np.ndarray],
    y_val_4r: np.ndarray,
    r_val_4r: np.ndarray,
    cal4: ProbabilityCalibrator | None,
    cal5: ProbabilityCalibrator | None,
) -> tuple[float, float, float]:
    """Grid-search simplex blend (w_p4, w_p5, w_er) strictly on Dev Val to maximize Rank IC + Top-20% Net R."""
    candidates: tuple[tuple[float, float, float], ...] = (
        (0.45, 0.25, 0.30),
        (1.00, 0.00, 0.00),
        (0.00, 1.00, 0.00),
        (0.00, 0.00, 1.00),
        (0.70, 0.30, 0.00),
        (0.70, 0.00, 0.30),
        (0.60, 0.20, 0.20),
        (0.50, 0.50, 0.00),
        (0.50, 0.00, 0.50),
        (0.35, 0.35, 0.30),
        (0.25, 0.50, 0.25),
        (0.20, 0.20, 0.60),
    )
    r_arr = np.asarray(r_val_4r, dtype=np.float64)
    n = len(r_arr)
    if n < 30:
        return (0.45, 0.25, 0.30)

    k_top = max(5, round(0.20 * n))
    best_w = (0.45, 0.25, 0.30)
    best_obj = -1e9
    for w in candidates:
        s = apply_calibrated_quality_score(preds_val, cal4, cal5, w)
        ic = _spearman_corr_fast(s, r_arr)
        top_idx = np.argsort(-s, kind="mergesort")[:k_top]
        top_net = float(np.mean(r_arr[top_idx]))
        # Tiny regularization bias toward balanced blend on ties
        prior_bonus = 1e-4 if w == (0.45, 0.25, 0.30) else 0.0
        obj = 0.60 * ic + 0.40 * top_net + prior_bonus
        if obj > best_obj:
            best_obj = obj
            best_w = w
    return best_w


def fit_action_thresholds(action_probs_val: np.ndarray, y_act_val: np.ndarray) -> np.ndarray:
    """Tune class multipliers [m_reject, m_long, m_short] strictly on Dev Val to maximize macro-F1."""
    if len(y_act_val) < 30 or len(np.unique(y_act_val)) < 2:
        return np.ones(3, dtype=np.float32)

    probs = np.asarray(action_probs_val, dtype=np.float64)
    y_true = np.asarray(y_act_val, dtype=np.int64)
    best_mult = np.ones(3, dtype=np.float64)
    best_f1 = float(f1_score(y_true, np.argmax(probs, axis=1), average="macro", zero_division=0))

    for m0 in (0.35, 0.50, 0.65, 0.80, 1.00):
        for m1 in (0.90, 1.00, 1.15):
            for m2 in (0.90, 1.00, 1.15):
                mult = np.array([m0, m1, m2], dtype=np.float64)
                pred = np.argmax(probs * mult.reshape(1, -1), axis=1)
                f1 = float(f1_score(y_true, pred, average="macro", zero_division=0))
                if f1 > best_f1 + 1e-4:
                    best_f1 = f1
                    best_mult = mult
    return best_mult.astype(np.float32)

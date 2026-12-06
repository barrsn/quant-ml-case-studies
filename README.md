# Quantitative ML, Deep Learning & Reinforcement Learning Case Studies

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](pyproject.toml)
[![Compute: PyTorch CUDA · XGBoost · Polars](https://img.shields.io/badge/Stack-PyTorch_CUDA_%C2%B7_XGBoost_%C2%B7_Polars-ee4c2c.svg)](#case-study-catalog-9-real-market-studies)
[![Engine: algosoa-core](https://img.shields.io/badge/Engine-algosoa--core-0ea5e9.svg)](https://github.com/barrsn/algosoa-core)

**Nine empirical, strictly causal machine learning, deep learning, reinforcement learning, and cross-sectional market-radar studies on real multi-asset histories.**

Every study in this portfolio is evaluated on **real market data** (`SPY`, `QQQ`, `IWM`, `TSLA`, `META`, `PLTR`, `BTCUSD`, E-mini S&P 500 `ES` futures, `VIX`, and the broad US sector/industry universe) on top of the [**`algosoa-core`**](https://github.com/barrsn/algosoa-core) research kernel: explicit `available_at` point-in-time timestamps, next-open fills with conservative same-bar stop-first ambiguity, purged/embargoed walk-forward splits, transaction-cost stress ladders, multiplicity accounting (`DSR`, `PBO`, Holm-Bonferroni), and **unfiltered reporting of both surviving ranking signals and negative/abstain verdicts**.

> **Live Interactive Browser Demos (GitHub Pages):**
> [**Interactive Lab Portal**](https://barrsn.github.io/quant-ml-case-studies/) ·
> [**Multimodal Trade Intelligence Studio (`Space` = Causal Replay)**](https://barrsn.github.io/quant-ml-case-studies/demos/trade_inspector.html) ·
> [**Market Regime Dashboard**](https://barrsn.github.io/quant-ml-case-studies/demos/market_radar/regime_dashboard.html) ·
> [**Sector Relative Rotation Graph (RRG)**](https://barrsn.github.io/quant-ml-case-studies/demos/market_radar/sector_rrg.html)

---

## Visual Highlights

<table>
  <tr>
    <td width="50%" align="center">
      <a href="notebooks/01_deep_learning/01_multimodal_trade_setup_intelligence.ipynb">
        <img src="assets/multimodal/01_architecture_diagram.png" alt="Multimodal 2D Candlestick CNN + Gated Causal TCN + MLP Fusion Architecture" />
      </a>
      <br /><sub><b>Study 01 · Multimodal Fusion Architecture</b> — 2D Causal Candlestick CNN + Gated Causal TCN + Tabular MLP + Multi-Task 4R/5R &amp; MFE/MAE Heads</sub>
    </td>
    <td width="50%" align="center">
      <a href="notebooks/01_deep_learning/01_multimodal_trade_setup_intelligence.ipynb">
        <img src="assets/multimodal/08_gradcam_visual_attribution.png" alt="Grad-CAM Visual Candlestick Attribution" />
      </a>
      <br /><sub><b>Study 01 · Grad-CAM Saliency on Intraday Setups</b> — Spatial CNN attribution over causal 48-bar candlestick rasters alongside modality gate weights</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="notebooks/04_market_radar/09_market_sector_industry_opportunities.ipynb">
        <img src="assets/market_radar/01_market_regime_dashboard.png" alt="Top-Down Market Regime and Breadth Dashboard" />
      </a>
      <br /><sub><b>Study 09 · Top-Down Market Regime &amp; Breadth</b> — Macro trend, volatility state, and constituent participation across US equities</sub>
    </td>
    <td width="50%" align="center">
      <a href="notebooks/04_market_radar/09_market_sector_industry_opportunities.ipynb">
        <img src="assets/market_radar/03_sector_relative_rotation_graph.png" alt="Sector Relative Rotation Graph" />
      </a>
      <br /><sub><b>Study 09 · Sector Relative Rotation Graph (RRG)</b> — Multi-horizon sector leadership vs. momentum acceleration</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="notebooks/02_reinforcement_learning/05_dueling_double_dqn_gru_es_futures.ipynb">
        <img src="assets/reinforcement_learning/02_dqn_gru_es_walkforward.png" alt="Dueling Double DQN + GRU Walk-Forward on ES Futures" />
      </a>
      <br /><sub><b>Study 05 · Dueling Double DQN + GRU Walk-Forward</b> — Pure PyTorch RL with Prioritized Experience Replay on 30m E-mini S&amp;P 500 futures</sub>
    </td>
    <td width="50%" align="center">
      <a href="notebooks/03_machine_learning/08_multi_model_regimes_moe_and_ensemble.ipynb">
        <img src="assets/machine_learning/02_multi_model_moe_dashboard.png" alt="15-Model Mixture-of-Experts and Stacking Dashboard" />
      </a>
      <br /><sub><b>Study 08 · 15-Model Mixture-of-Experts &amp; Stacking</b> — HMM regimes, GBDTs, GPU neural nets, calibration, and DSR/PBO audit</sub>
    </td>
  </tr>
</table>

---

## Case Study Catalog (9 Real-Market Studies)

### Track 1 · Deep Learning & Multimodal Intraday Intelligence (`notebooks/01_deep_learning/`)

| # | Notebook | Real Assets & Horizon | Architecture & Baselines | Key Empirical Finding |
|---|---|---|---|---|
| **01** | [**Multimodal Trade Setup Intelligence**](notebooks/01_deep_learning/01_multimodal_trade_setup_intelligence.ipynb) | `SPY` 1m, `QQQ` 3m, `TSLA` 1m, `META` 5m, `PLTR` 5m, `BTCUSD` 5m (`n = 34,528` OOS events) | **2D Candlestick CNN** (Grad-CAM) + **Gated Causal TCN** (Attention) + **Tabular MLP** + **Multimodal Gated Fusion** (`bfloat16` AMP, 5-seed EMA) vs. **XGBoost CUDA** & Logistic/Ridge | Anti-overfit regularization cut Dev train-val AUC gaps from `+0.162` to `+0.032`. On frozen OOS (unconditional base `-0.111R` net), `XGBoost CUDA` achieved Rank IC `+0.436` (`+0.134R` net at `1x` cost, Holm `p = 0.0125`) and `Multimodal Fusion` achieved Rank IC `+0.368` (`+0.071R` net, calibrated `ECE = 0.015`, balanced `[29% CNN, 35% TCN, 36% MLP]` gating, zero-shot `BTCUSD AUC = 0.531`). |
| **02** | [**Knowledge-Guided Neural Intraday**](notebooks/01_deep_learning/02_knowledge_guided_neural_intraday.ipynb) | `SPY`, `QQQ`, `TSLA`, `META`, `PLTR` resampled causally to 15m RTH bars | Domain structure/S&R/Wyckoff/ORB/VWAP features across Rules, Logistic/Ridge, LightGBM, **MLP**, **GRU**, **Causal TCN**, **Transformer**, and Multi-Task Action-Value heads + discovery-only Optuna | Full trial-ledger accounting over every model cell, ablation, and Optuna trial under purged walk-forward splits and `1x..3x` cost ladders; high-capacity sequence models do not clear multiplicity-adjusted nulls once friction is charged. |
| **03** | [**NeuralForecast + Filtered Regimes OOS**](notebooks/01_deep_learning/03_neuralforecast_regime_trading_oos.ipynb) | `SPY`, `IWM`, `ES` daily bars (`2015–2025`) + `VIX` regime state | **NeuralForecast** deep time-series models + filtered regime conditioning + per-input-set Optuna tuning vs. simple trend & linear baselines | **Honest negative verdict (`FAIL`):** strict prefix-invariance and embargoed walk-forward evaluation show deep forecasters fail to outperform simple baselines out of sample after transaction costs. |

---

### Track 2 · Reinforcement Learning & Policy Audit (`notebooks/02_reinforcement_learning/`)

| # | Notebook | Real Assets & Horizon | RL Formulation & Controls | Key Empirical Finding |
|---|---|---|---|---|
| **04** | [**Real SPY Governed Pipeline & RL Sizing**](notebooks/02_reinforcement_learning/04_real_spy_pipeline_and_rl_sizing.ipynb) | `SPY` with pinned exchange calendar & corporate-action receipts | Action-grid Policy-Gradient position sizing (**`SOFTMAX_PG`**) vs. regularized linear (**`RIDGE`**) & **`BEST_CONSTANT`** + matched-timing nulls | End-to-end [`algosoa-core`](https://github.com/barrsn/algosoa-core) verification on real SPY: next-open execution, explicit same-bar stop/target ambiguity bounds, sample-uniqueness weights, and `INSUFFICIENT_EVIDENCE` gate enforcement against over-claiming. |
| **05** | [**Dueling Double DQN + GRU Walk-Forward**](notebooks/02_reinforcement_learning/05_dueling_double_dqn_gru_es_futures.ipynb) | E-mini S&P 500 (`@ES` 30m) futures | From-scratch PyTorch **Dueling Double DQN** + **GRU sequence encoder** + **Prioritized Experience Replay (PER)** (zero black-box RL wrapper dependencies) | Transparent Bellman updates, target-network synchronization, action-distribution diagnostics, and walk-forward cost-adjusted equity comparison against passive and rule benchmarks. |
| **06** | [**Soft Actor-Critic (SAC) on Renko & P&F States**](notebooks/02_reinforcement_learning/06_sac_renko_pnf_alpha_weighting.ipynb) | Hourly `TSLA`, `META`, `QQQ` | Multi-scale causal **Renko** & **Point-and-Figure** state machines + continuous **Soft Actor-Critic (`SAC`)** dynamic alpha weighting vs. static IC weighting | Tested against 8 pre-declared institutional gates (`G1..G8`); demonstrates how non-time state compression behaves under realistic slippage and why dynamic RL weighting is rejected when net expectancy gates fail. |

---

### Track 3 · Counterfactual Distillation, Regimes & Ensemble ML (`notebooks/03_machine_learning/`)

| # | Notebook | Real Assets & Horizon | Modeling & Validation Design | Key Empirical Finding |
|---|---|---|---|---|
| **07** | [**Hindsight Oracle → Counterfactual Student Distillation**](notebooks/03_machine_learning/07_oracle_counterfactual_student_distillation.ipynb) | `SPY` 1m, `TSLA` 1m, `BTC` 5m (`HOCMS-V2`) | **Hindsight Oracle** ceiling → symmetric 10-arm **Counterfactual Action Cube** (`5 signal + 5 fade` + `NO_TRADE`) → **Causal Student Zoo** (`LightGBM`, `CatBoost`, `XGBoost`, `PyTorch CUDA`) | Decomposes exact performance decay from full-information hindsight to causal student observability across `0x..3x` cost stress matrices and single-shot `VIRGIN_OOS` evaluation. |
| **08** | [**15-Model Regimes, Mixture-of-Experts & Stacking**](notebooks/03_machine_learning/08_multi_model_regimes_moe_and_ensemble.ipynb) | Intraday equity benchmark + `SPY` 30m cross-asset transfer + frozen holdout | Markov/HMM & change-point regimes, PCA/volatility specialists, `CatBoost`/`LightGBM`/`XGBoost`, RTX 4060 neural nets, **Temporal Nested Stacking**, and **Mixture of Experts (`MoE`)** | Single-pass untouched holdout leaderboard across all 15 model families (`CatBoost` OOS `AUC = 0.5585`, `Optuna Ensemble AUC = 0.5572`) audited with `DSR`, `PBO`, Holm-Bonferroni, and white-noise placebo permutations. |

---

### Track 4 · Top-Down Market, Sector & Industry Radar (`notebooks/04_market_radar/`)

| # | Notebook | Real Assets & Horizon | Cross-Sectional Pipeline | Key Empirical Finding |
|---|---|---|---|---|
| **09** | [**Market → Sector → Industry → Stock → Setup → Timing**](notebooks/04_market_radar/09_market_sector_industry_opportunities.ipynb) | Broad US Equity Universe, Sector SPDRs, Rates/Credit/Gold (`TLT`, `IEF`, `HYG`, `LQD`, `GLD`) via Yahoo Finance | 18-stage hierarchical pipeline: data-quality & exposure gates → market breadth/regime → GICS sector RRG & multi-horizon heatmaps → industry acceleration → stock leadership → frozen event study on **Opportunity Detectors A–H** vs. sector-rotation baselines `B0/B1` | Combines point-in-time cross-sectional leadership ranking with a 108-hypothesis costed detector event study, state-persistence timelines, and explicit multiplicity/survivorship disclosures. Includes [8 interactive Plotly companions](https://barrsn.github.io/quant-ml-case-studies/). |

---

## Causal Research Architecture

All case studies follow the separation of concerns enforced by [**`algosoa-core`**](https://github.com/barrsn/algosoa-core):

```mermaid
flowchart LR
    A["Content-Addressed Snapshots & SHA-256 Receipts"] --> B["Point-in-Time available_at & Prefix-Invariance Audit"]
    B --> C["Causal Features, Non-Time Bars & Regime Filters"]
    C --> D["Next-Open Execution & Stop-First Intrabar Ambiguity"]
    D --> E["Purged / Embargoed Walk-Forward & Cost Stress (1x–3x)"]
    E --> F["Trial Ledger, DSR / PBO, Holm & Honest Verdict"]
```

1. **No-Lookahead By Construction:** Features, higher-timeframe context, Renko/P&F bricks, and regime filters use strictly completed bars (`available_at <= decision_time`) and are verified by prefix-truncation and future-mutation probes.
2. **Realistic Execution & Friction:** Signals decided at bar `t` close fill at bar `t + 1` open; gap-through stops fill at the adverse open; bars touching both stop and target resolve conservatively (`SL-first` or explicit ambiguity bounds); per-side fees and slippage are stressed up to `3x`.
3. **Separation of Engineering Pass vs. Alpha Claim:** Passing software/causality checks never implies trading edge. Studies on previously exposed workspace histories explicitly cap verdicts at `EXPLORATORY` or `INSUFFICIENT_EVIDENCE` unless validated on a pre-registered, never-read lockbox.

---

## Repository Layout

```text
quant-ml-case-studies/
├── notebooks/
│   ├── 01_deep_learning/          # Studies 01–03 (Multimodal CNN+TCN+MLP, Neural KG, NeuralForecast)
│   ├── 02_reinforcement_learning/ # Studies 04–06 (Policy-Gradient Sizing, Dueling DQN+GRU, SAC)
│   ├── 03_machine_learning/       # Studies 07–08 (Oracle->Counterfactual Distillation, 15-Model MoE)
│   └── 04_market_radar/           # Study 09 (Top-Down Market -> Sector -> Industry -> Setup Radar)
├── studies/
│   ├── portfolio_multimodal_setup/# Modular PyTorch/CUDA/Polars package backing Study 01
│   └── market_radar_001/          # Modular cross-sectional & event-study package backing Study 09
├── assets/                        # High-DPI static figures across all four research tracks
├── docs/                          # GitHub Pages interactive portal & zero-server HTML companions
│   ├── index.html
│   └── demos/
│       ├── trade_inspector.html   # Entry-indexed Multimodal Trade Intelligence Studio
│       └── market_radar/          # Interactive RRG, regime, sector & industry Plotly views
└── tools/
    └── publication_scan.mjs       # Automated CI privacy, path, secret & notebook-size gate
```

---

## Data Policy, Privacy & Reproducibility

- **Vendor Compliance:** Raw commercial/vendor OHLCV histories (`FDATA` intraday archives and local Yahoo Finance snapshots) are never redistributed in Git. Committed artifacts contain code, aggregate statistics, static figures, SHA-256 provenance receipts, and entry-indexed (`Entry = 100.0`) trade-inspection windows.
- **Automated Hygiene Gate:** Every commit is checked by [`tools/publication_scan.mjs`](tools/publication_scan.mjs) (and `.github/workflows/security-hygiene.yml`) to guarantee zero personal machine paths, zero credentials/tokens, zero raw `.parquet`/`.sqlite` dumps, and GitHub-renderable `< 9.5 MB` notebook sizes with inline static `image/png` figures.
- **Core Engine:** Install the underlying causal execution and validation engine from [**`barrsn/algosoa-core`**](https://github.com/barrsn/algosoa-core):
  ```bash
  pip install -e ".[engine,ml,dl,notebooks]"
  node tools/publication_scan.mjs .
  ```

---

## License & Disclaimer

Licensed under the [Apache License 2.0](LICENSE). All notebooks, models, and interactive dashboards are strictly for quantitative research and engineering demonstration — nothing in this repository constitutes financial or investment advice.

# portfolio_multimodal_setup

Study-local package for portfolio gallery notebook 12:
`notebooks/gallery/12_multimodal_trade_setup_intelligence.ipynb` (task `CORE-027`).

## Architecture & Module Map

- `config.py`: Hardware probe (RTX 4060 CUDA, BF16/FP16, CPU, RAM), frozen `StudyConfig` (`smoke` / `gpu_full`), and `GPUProfiler` (peak VRAM, `nvidia-smi` GPU utilization, samples/sec throughput).
- `data.py`: Polars multi-asset RTH `15m`/`60m`/`1D` loader (`SPY`, `QQQ`, `TSLA`, `META`, `PLTR`, zero-shot `BTCUSD`, prior-day `VIX`) plus causal synthetic positive & negative controls.
- `features.py`: Reuses `algosoa.features.factory.build_features` and `algosoa.features.mtf.join_causal`, adds causal Wyckoff/VSA, ORB, VWAP, BB-KC squeeze, and `k=3` causal swing structure; builds `(24, 48)` sequence tensors and `(4, 48, 48)` `uint8` causal candlestick charts via Numba; runs the future-mutation causality audit + leaky positive control.
- `setups_labels.py`: 7 causal setup detectors (`ORB`, `PULLBACK`, `TREND_CONT`, `SPRING_UPTHRUST`, `COMPRESSION_BO`, `VWAP_EVENT`, `VOLUME_CLIMAX`) + `algosoa.execution.path.label_pathwise` (`next_open`, `fill_at_open`, `sl_first`) + `algosoa.execution.costs.cost_components` + 200-row independent bar-walker parity check.
- `models.py`: Single coordinated GPU queue running `Logistic/Ridge`, `XGBoost CUDA` + `LightGBM` cross-check, `2D ResNet-SE CNN` + Grad-CAM, `Gated Causal TCN + Temporal/Query Attention`, and `MultimodalSetupNet` (cross-modal gated fusion + multi-task heads + non-crossing MFE/MAE quantiles + validation-only Platt/Isotonic calibration).
- `evaluation.py`: `ChronologicalPurgedCV` + 48-bar embargo + untouched Frozen OOS, Wilson CIs, ECE, precision-coverage, concurrent-capped portfolio backtest, cost ladder (`1x/2x/3x`), `tp_first` sensitivity, matched-timing nulls, Holm, DSR, and asset/setup/year/regime generalization tables.
- `plots.py`: 12 high-DPI static PNGs under `artifacts/` plus self-contained offline `artifacts/trade_inspector.html`.
- `pipeline.py`: Dependency-gated Stages 0–9 runner with `TrialLedger` and JSON gate receipts.
- `build_notebook.py`: Builds and optionally executes `notebooks/gallery/12_multimodal_trade_setup_intelligence.ipynb`.

## Reproduction

```bash
# Offline CPU smoke & unit tests (quant lane)
ALGOSOA_NB12_MODE=smoke PYTHONPYCACHEPREFIX=var/pycache-quant PYTHONPATH=src:tests/reference:. \
  <venv_quant>/bin/python -m pytest -q tests/fast/test_portfolio_multimodal_setup.py

# Full GPU pipeline & executed notebook on RTX 4060
PYTHONPYCACHEPREFIX=var/pycache-quant PYTHONPATH=src:. \
  <venv_quant>/bin/python studies/portfolio_multimodal_setup/build_notebook.py --execute --mode gpu_full
```

## Disclosures

- Real intraday FDATA datasets (`SPY`, `QQQ`, `TSLA`, `META`, `PLTR`, `BTCUSD`) are **exposed exploratory history**; `BTCUSD` is held strictly as a zero-shot cross-asset test.

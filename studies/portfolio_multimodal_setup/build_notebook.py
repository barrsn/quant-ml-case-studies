"""Build and optionally execute notebooks/gallery/12_multimodal_trade_setup_intelligence.ipynb."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT_DIR = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = ROOT_DIR / "notebooks" / "gallery" / "12_multimodal_trade_setup_intelligence.ipynb"


def build_notebook_object(mode: str = "gpu_full") -> nbformat.NotebookNode:
    """Construct the clean, stage-gated portfolio notebook 12."""
    cells = [
        new_markdown_cell(
            "# 12 · Multimodal Trade Setup Intelligence (2D Candlestick CNN + Gated Causal TCN + Tabular MLP)\n\n"
            "**Objective.** Can a GPU-accelerated multimodal neural architecture — combining **visual candlestick geometry** (2D ResNet-SE CNN), "
            "**multi-bar micro-dynamics** (Gated Causal TCN + Temporal/Query Attention), and **higher-timeframe/structural context** (Tabular MLP) — "
            "rank intraday trade setups for **4R and 5R targets**, calibrate target-before-stop probabilities, predict MFE/MAE quantiles, "
            "and filter Long/Short/Reject decisions under strict causality and realistic costs?\n\n"
            "### Design & Scientific Integrity Guarantees\n"
            "- **Strict Causality**: Decisions at close `t` read only data with `available_at <= t`. Execution fills at `t+1` open (`next_open`), "
            "overnight gaps fill at open (`fill_at_open`), and simultaneous target/stop bars resolve conservatively (`sl_first`).\n"
            "- **Anti-Overfitting Engineering (v2)**: `GroupNorm` + multi-scale CNN stem, `Dropout1d` + input noise, `Stochastic Modality Dropout`, "
            "auxiliary per-modality 4R heads, gate-entropy regularization, train-only median/IQR+`arcsinh` scaling & collinearity pruning (`|corr|>0.985`), "
            "Lopez-de-Prado sample uniqueness weights, label-smoothed calibration-preserving BCE, and EMA shadow weight averaging.\n"
            "- **Stage-Gated Progression**: Stages 0 through 9 execute sequentially; each stage writes a manifest gate and refuses to advance if the previous stage fails.\n"
            "- **Cumulative Multiplicity & Honest Exposure**: Carries forward all `19` prior v1 trials plus every v2 HPO candidate into `TrialLedger`. "
            "Local FDATA intraday equities (`SPY`, `QQQ`, `TSLA`, `META`, `PLTR`, `BTCUSD`) remain **exposed exploratory history** — no alpha or live-trading claim is made."
        ),
        new_code_cell(
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image, HTML, Markdown\n\n"
            "REPO_ROOT = Path.cwd().resolve()\n"
            "while not (REPO_ROOT / 'src' / 'algosoa').exists() and REPO_ROOT != REPO_ROOT.parent:\n"
            "    REPO_ROOT = REPO_ROOT.parent\n"
            "for p in (str(REPO_ROOT), str(REPO_ROOT / 'src')):\n"
            "    if p not in sys.path:\n"
            "        sys.path.insert(0, p)\n\n"
            "from studies.portfolio_multimodal_setup.config import StudyConfig\n"
            "from studies.portfolio_multimodal_setup import pipeline as pln\n\n"
            f"MODE = os.environ.get('ALGOSOA_NB12_MODE', {mode!r})\n"
            "cfg = StudyConfig(mode=MODE)\n"
            "st = pln.PipelineState(cfg)\n"
            "print(f'Mode={cfg.mode} | Device={cfg.device} | AMP={cfg.amp_dtype} | ConfigHash={cfg.config_hash()}')"
        ),
        new_markdown_cell(
            "## Stage 0 · Hardware Detection & Multimodal Architecture\n\n"
            "We probe the local WSL2 Ubuntu + PyTorch CUDA environment, freeze `StudyConfig`, and establish a single coordinated GPU training queue "
            "(streaming `uint8` image tensors from CPU to GPU via pinned memory and mixed precision `bfloat16`/`float16` to stay well inside 8 GiB VRAM)."
        ),
        new_code_cell(
            "g0 = pln.run_stage_0(st)\n"
            "hw_row = {k: v for k, v in st.hardware.items() if k != 'versions'}\n"
            "display(pd.DataFrame([hw_row]))\n"
            "display(pd.Series(st.hardware['versions'], name='version').to_frame())\n"
            "print('Stage 0 Gate:', g0['status'])\n"
            "display(Image(filename=st.artifact_paths['01_architecture_diagram'], width=940))"
        ),
        new_markdown_cell(
            "## Stage 1 · Polars Multi-Asset Ingestion & Synthetic Positive/Negative Controls\n\n"
            "Using **Polars**, we load local RTH 1m/3m/5m equity data (`SPY`, `QQQ`, `TSLA`, `META`, `PLTR`), 24/7 `BTCUSD` (kept strictly as a zero-shot transfer target), "
            "and prior-day `VIX`, resampling causally to `15min`, `60min`, and `1D` bars and validating OHLC invariants via `algosoa.data.validate`.\n\n"
            "Alongside real data, we generate two causal synthetic controls:\n"
            "1. **Positive Control (`SYNTH_POS`)**: 4R/5R continuation occurs *if and only if* visual rejection geometry (CNN), multi-bar compression/volume ramp (TCN), "
            "and HTF trend alignment (Tabular) co-occur; decoy setups fail.\n"
            "2. **Negative Control (`SYNTH_NEG`)**: Identical bar distribution & setup frequency, zero forward drift (must yield AUC $\\approx 0.50$)."
        ),
        new_code_cell(
            "g1 = pln.run_stage_1(st)\n"
            "display(pd.DataFrame(g1['metrics']['assets']).T)\n"
            "print('Stage 1 Gate:', g1['status'])"
        ),
        new_markdown_cell(
            "## Stage 2 · Causal Features, 2D Candlestick Rasterizer & Future-Mutation Causality Audit\n\n"
            "We combine canonical `algosoa.features.factory.build_features` families with causal Wyckoff/VSA effort-vs-result, climax volume, spring/upthrust probes, "
            "30-minute ORB, session VWAP, Bollinger-Keltner squeeze, causal swing highs/lows (`k=3` confirmed only at `p+3`), and `algosoa.features.mtf.join_causal` (`60m`, `1D`, `VIX`).\n\n"
            "For each decision bar `t`, we extract:\n"
            "- **Tabular vector** (`85+` stationary features + symbol/setup indicators)\n"
            "- **Causal sequence tensor** `(24, 48)` float32 over `[t-47 .. t]`\n"
            "- **2D Causal Candlestick Image** `(4, 48, 48)` uint8 (`Bull`, `Bear`, `EMA20/VWAP/Swings`, `Volume/Climax`), min-max scaled strictly within `[t-47 .. t]`.\n\n"
            "We then run a **Future-Mutation Causality Audit** (mutating all bars `> t_cut`) AND a **Deliberately Leaky Positive Control** (`rolling(center=True).shift(-1)`) to prove the audit catches lookahead."
        ),
        new_code_cell(
            "g2 = pln.run_stage_2(st)\n"
            "display(pd.Series(g2['metrics'], name='audit_result').to_frame())\n"
            "print('Stage 2 Gate:', g2['status'])"
        ),
        new_markdown_cell(
            "## Stage 3 · 7 Causal Setup Families & Pathwise 2R / 4R / 5R Outcome Cube\n\n"
            "Every candidate event across the 7 setup families (`ORB`, `PULLBACK`, `TREND_CONT`, `SPRING_UPTHRUST`, `COMPRESSION_BO`, `VWAP_EVENT`, `VOLUME_CLIMAX`) "
            "is labeled through `algosoa.execution.path.label_pathwise` (`next_open`, `fill_at_open`, `session_policy='carry'`, `horizon_bars=48`, `ambiguous_policy='sl_first'`) "
            "with exact per-trade costs via `algosoa.execution.costs.cost_components`. An independent pure-Python bar walker re-checks 200 random rows per asset (**0 mismatches required**)."
        ),
        new_code_cell(
            "g3 = pln.run_stage_3(st)\n"
            "display(pd.DataFrame(g3['metrics']).T)\n"
            "print('Stage 3 Gate:', g3['status'])"
        ),
        new_markdown_cell(
            "## Stage 4 · Chronological Purged Walk-Forward, Embargo & Frozen OOS Split\n\n"
            "Using `algosoa.validation.splits.ChronologicalPurgedCV`, every walk-forward fold purges training events whose `[entry_ts, exit_ts]` intervals overlap the validation fold, "
            "plus an explicit **48-bar embargo**. On real equities, `2016–2024-06` forms Development, while `2024-07-01 .. 2026-03-13` (plus `BTCUSD`) stays completely sealed until Stage 8."
        ),
        new_code_cell(
            "g4 = pln.run_stage_4(st)\n"
            "for k, rep in g4['metrics'].items():\n"
            "    print(f'=== {k} ===')\n"
            "    display(pd.Series({kk: vv for kk, vv in rep.items() if kk != 'fold_checks'}).to_frame('value'))\n"
            "print('Stage 4 Gate:', g4['status'])"
        ),
        new_markdown_cell(
            "## Stage 5 · Synthetic Positive & Negative Control Verification (All 5 Model Families)\n\n"
            "Before touching real market models, all 5 families (`Logistic/Ridge`, `XGBoost CUDA`, `2D CNN`, `Gated Causal TCN`, `Multimodal Fusion`) must pass both controls:\n"
            "- **Positive Control**: `Multimodal Fusion` must rival/match top unimodal baselines (`>= 0.72` AUC, beating 2D CNN) and earn strong positive net R after costs.\n"
            "- **Negative Control**: All 5 models must collapse to `AUC ~ 0.50` (chance)."
        ),
        new_code_cell(
            "g5 = pln.run_stage_5(st)\n"
            "ctrl_df = pd.DataFrame({\n"
            "    'pos_auc_4r': g5['metrics']['pos_auc_by_model'],\n"
            "    'pos_top20_net_r': g5['metrics']['pos_top20_net_r'],\n"
            "    'neg_auc_4r': g5['metrics']['neg_auc_by_model'],\n"
            "})\n"
            "display(ctrl_df)\n"
            "print('Stage 5 Gate:', g5['status'])\n"
            "display(Image(filename=st.artifact_paths['02_synthetic_controls_validation'], width=940))"
        ),
        new_markdown_cell(
            "## Stage 6 · Dev Purged Walk-Forward Anti-Overfitting HPO & RTX 4060 GPU Benchmark\n\n"
            "We benchmark GPU throughput across batch sizes `(64, 128, 256, 512)` on the RTX 4060 (measuring samples/sec, peak VRAM, and `nvidia-smi` utilization) "
            "and optimize regularization, symbol-encoding removal, sample uniqueness weights, and LR strictly inside Development purged walk-forward folds "
            "using a train-val gap penalized objective (zero OOS peeking)."
        ),
        new_code_cell(
            "g6 = pln.run_stage_6(st)\n"
            "if not st.gpu_bench_df.empty:\n"
            "    display(Markdown('### RTX 4060 Batch-Size Throughput Profile'))\n"
            "    display(st.gpu_bench_df)\n"
            "if not st.hpo_df.empty:\n"
            "    display(Markdown('### Dev Purged WF Anti-Overfitting HPO Leaderboard (Baselines)'))\n"
            "    display(st.hpo_df.sort_values(['model', 'opt_score'], ascending=[True, False]))\n"
            "if st.real_wf_evals:\n"
            "    wf_tbl = pd.DataFrame([\n"
            "        {'model': m, 'wf_auc_4r': round(ev['auc_4r'], 4), 'wf_top20_prec_4r': round(ev['top20_prec_4r'], 4), 'wf_top20_net_r': round(ev['top20_mean_net_r_4r'], 4)}\n"
            "        for m, ev in st.real_wf_evals.items()\n"
            "    ])\n"
            "    display(Markdown('### Selected Baseline Models · Dev Purged WF Summary'))\n"
            "    display(wf_tbl)\n"
            "print('Stage 6 Gate:', g6['status'])"
        ),
        new_markdown_cell(
            "## Stage 7 · Multimodal Dev WF HPO, Ablations, 5-Seed EMA Stability & Validation Freeze\n\n"
            "We tune the Multimodal Gated Fusion network on Dev WF folds, run modality/loss ablations on the final Dev fold, measure **5-seed stability `(42, 137, 2026, 777, 999)`**, "
            "audit **Train vs Dev-Val overfitting gaps** across all 5 model families, fit validation-only Platt/Isotonic calibrators, score blends, and action multipliers, and **freeze everything** before touching OOS."
        ),
        new_code_cell(
            "g7 = pln.run_stage_7(st)\n"
            "if not st.ablation_df.empty:\n"
            "    display(Markdown('### Modality & Multi-Task Ablations (Dev Validation Fold)'))\n"
            "    display(st.ablation_df)\n"
            "if not st.overfit_df.empty:\n"
            "    display(Markdown('### Train vs Dev-Val Overfitting Gap Audit (v2 vs v1 Gap)'))\n"
            "    display(st.overfit_df)\n"
            "if not st.seed_df.empty:\n"
            "    display(Markdown('### 5-Seed Stability & Learned Modality Gate Weights (Multimodal Fusion)'))\n"
            "    display(st.seed_df)\n"
            "print('Stage 7 Gate:', g7['status'])"
        ),
        new_markdown_cell(
            "## Stage 8 · Frozen Final OOS Evaluation (Read-Once) & Honest v1 vs v2 Comparison\n\n"
            "Every frozen model is evaluated **exactly once** on the untouched `2024-07-01 .. 2026-03-12` OOS equities block plus **zero-shot `BTCUSD`**.\n"
            "Because local FDATA history is already exposed and v2 re-evaluates after auditing v1 failures, we report cumulative trial accounting (`19` v1 + all v2 HPO trials), "
            "cumulative Deflated Sharpe Ratio, matched-timing Holm p-values, `1x/2x/3x` cost ladders, and a side-by-side **v1 vs v2 delta table**."
        ),
        new_code_cell(
            "g8 = pln.run_stage_8(st)\n"
            "oos_rows = []\n"
            "for m, ev in st.oos_evals.items():\n"
            "    bt = ev['portfolio_1x']\n"
            "    oos_rows.append({\n"
            "        'model': m,\n"
            "        'auc_4r': round(ev['auc_4r'], 4),\n"
            "        'auc_5r': round(ev['auc_5r'], 4),\n"
            "        'top20_prec_4r': round(ev['top20_prec_4r'], 4),\n"
            "        'top20_prec_5r': round(ev['top20_prec_5r'], 4),\n"
            "        'top20_net_r_1x': round(ev['top20_mean_net_r_4r'], 4),\n"
            "        'top20_net_r_2x': round(ev['top20_mean_net_r_4r_2x'], 4),\n"
            "        'ece_cal': round(ev['ece_4r_cal'], 4),\n"
            "        'bt_trades': bt['n_trades'],\n"
            "        'bt_cum_r': round(bt['cum_r'], 2),\n"
            "        'bt_max_dd_pct': round(bt['max_drawdown_pct'], 2),\n"
            "        'action_f1': round(ev['action_macro_f1'], 3),\n"
            "    })\n"
            "display(pd.DataFrame(oos_rows))\n"
            "if not st.v1_vs_v2_df.empty:\n"
            "    display(Markdown('### Honest v1 Baseline (`d664d94eb1ce8f2d`) vs v2 Anti-Overfit Comparison (Frozen OOS)'))\n"
            "    display(st.v1_vs_v2_df)\n"
            "if st.btc_eval is not None:\n"
            "    display(Markdown('### Zero-Shot Cross-Asset Transfer: BTCUSD (Never Seen in Training)'))\n"
            "    display(pd.Series({'n_events': st.btc_eval['n_events'], 'auc_4r': round(st.btc_eval['auc_4r'], 4), 'top20_prec_4r': round(st.btc_eval['top20_prec_4r'], 4), 'base_rate_4r': round(st.btc_eval['base_rate_4r'], 4), 'top20_net_r': round(st.btc_eval['top20_mean_net_r_4r'], 4), 'ece_cal': round(st.btc_eval['ece_4r_cal'], 4)}, name='BTCUSD_0shot').to_frame())\n"
            "display(Markdown('### Matched-Timing Nulls, Holm Adjustment & Cumulative Deflated Sharpe Ratio'))\n"
            "display(pd.DataFrame(st.null_report['null_by_model']).T)\n"
            "print(f\"Cumulative Trials={len(st.ledger)} | DSR(5 OOS)={st.null_report['dsr']} | DSR(Cumulative)={st.null_report.get('dsr_cumulative')}\")\n"
            "for fig_key in ('03_precision_coverage_4r_5r', '04_calibration_reliability', '05_equity_drawdown_costs', '06_generalization_heatmaps', '07_ablations_and_gpu_profile'):\n"
            "    if fig_key in st.artifact_paths:\n"
            "        display(Image(filename=st.artifact_paths[fig_key], width=940))"
        ),
        new_markdown_cell(
            "## Stage 9 · Interpretability, Visual Trade Reviews, Interactive Explorer & 60-Second Walkthrough\n\n"
            "We inspect **2D CNN Grad-CAM** heatmaps over causal candlestick windows, **Gated Causal TCN temporal attention** over the 48-bar lookback alongside learned modality gate weights, "
            "**PCA & t-SNE latent space embeddings**, and **Visual Labeler-style trade review cards** comparing 4R+ winners, stop-out false positives, and rejected traps."
        ),
        new_code_cell(
            "g9 = pln.run_stage_9(st)\n"
            "for fig_key in ('08_gradcam_visual_attribution', '09_temporal_and_modality_attribution', '10_latent_space_embeddings', '11_trade_review_winners_vs_failures', '12_walkthrough_60s_card'):\n"
            "    display(Image(filename=st.artifact_paths[fig_key], width=940))\n"
            "print('Final Verdict:', st.final_summary['verdict'])\n"
            "print('Offline Interactive HTML Trade Inspector:', st.artifact_paths['trade_inspector_html'])"
        ),
        new_markdown_cell(
            "### Interactive Trade Intelligence Studio (Inline Studio + Live Python Visual Explorer)\n\n"
            "Below are **two complementary interactive interfaces** directly inside the notebook:\n"
            "1. **Embedded Multimodal Trade Intelligence Studio** (`trade_inspector.html`, zero external CDN): filter 280 stratified OOS trades by **Model, Asset, Setup, Direction, Regime, Outcome**, "
            "adjust `Min P(4R)`, inspect live **Cohort Win Rate / Net R / Cumulative-R Sparkline**, hover bars with OHLCV + R-multiple crosshairs, toggle **Causal Replay Mode** (`Hide > t0` / `Space` to reveal), compare **5-model P(4R)**, **Modality Gate weights**, **TCN Temporal Attention**, and export filtered CSV.\n"
            "2. **Live `ipywidgets` 3-Panel Python Diagnostic Explorer**: interactively queries the full frozen OOS dataframe (`n = 9,764`) with real EMA20/VWAP candlestick plotting and 5-model diagnostics when running in Jupyter/VS Code."
        ),
        new_code_cell(
            "import html as _html\n"
            "studio_path = Path(st.artifact_paths['trade_inspector_html'])\n"
            "studio_html = studio_path.read_text(encoding='utf-8')\n"
            "print(f'Interactive Studio embedded inline ({len(studio_html)/1024:.1f} KiB) | Standalone file: {studio_path}')\n"
            "display(HTML(f'<iframe srcdoc=\"{_html.escape(studio_html, quote=True)}\" style=\"width:100%;height:860px;border:1px solid #334155;border-radius:10px;background:#0b1120\" sandbox=\"allow-scripts allow-downloads\"></iframe>'))"
        ),
        new_code_cell(
            "try:\n"
            "    import ipywidgets as widgets\n"
            "    import matplotlib.pyplot as plt\n"
            "    import matplotlib.patches as patches\n"
            "    import numpy as np\n\n"
            "    df_vis = (\n"
            "        st.real_corpus.events_df.iloc[st.real_split.oos_indices].reset_index(drop=True)\n"
            "        if st.real_corpus is not None\n"
            "        else st.synth_pos_corpus.events_df.iloc[st.synth_pos_split.oos_indices].reset_index(drop=True)\n"
            "    ).copy()\n"
            "    bars_map = st.real_corpus.bars_by_symbol if st.real_corpus is not None else st.synth_pos_corpus.bars_by_symbol\n"
            "    model_list = [m for m in st.oos_evals if m in st.oos_preds]\n"
            "    for mn in model_list:\n"
            "        df_vis[f'p4__{mn}'] = st.oos_evals[mn]['p4_cal']\n"
            "        df_vis[f'sc__{mn}'] = st.oos_evals[mn].get('score_used', st.oos_preds[mn]['quality_score'])\n"
            "    mm_p = st.oos_preds['Multimodal Fusion']\n"
            "    df_vis['_pos'] = np.arange(len(df_vis))\n\n"
            "    mod_w = widgets.Dropdown(options=model_list, value=('Multimodal Fusion' if 'Multimodal Fusion' in model_list else model_list[0]), description='Model:')\n"
            "    sym_w = widgets.Dropdown(options=['ALL'] + sorted(df_vis['symbol'].unique()), value='ALL', description='Asset:')\n"
            "    set_w = widgets.Dropdown(options=['ALL'] + sorted(df_vis['setup_family'].unique()), value='ALL', description='Setup:')\n"
            "    outc_w = widgets.Dropdown(options=['ALL', '4R+ Hit', 'Stop-Out'], value='ALL', description='Outcome:')\n"
            "    minp_w = widgets.FloatSlider(min=0.0, max=0.45, step=0.02, value=0.0, description='Min P(4R):')\n"
            "    idx_w = widgets.IntSlider(min=0, max=50, value=0, description='Rank #:')\n"
            "    rep_w = widgets.Checkbox(value=False, description='Causal Replay (Hide > t0)')\n\n"
            "    def _show(model_name, sym, setup, outcome, min_p4, rank_i, replay):\n"
            "        sub = df_vis[df_vis[f'p4__{model_name}'] >= min_p4].copy()\n"
            "        if sym != 'ALL': sub = sub[sub['symbol'] == sym]\n"
            "        if setup != 'ALL': sub = sub[sub['setup_family'] == setup]\n"
            "        if outcome == '4R+ Hit': sub = sub[sub['hit_4r'] == 1]\n"
            "        elif outcome == 'Stop-Out': sub = sub[sub['r_net_4r_1x'] < -0.5]\n"
            "        sub = sub.sort_values(f'sc__{model_name}', ascending=False, kind='mergesort').reset_index(drop=True)\n"
            "        if sub.empty:\n"
            "            print('No matching OOS trades for current filters.'); return\n"
            "        r = sub.iloc[min(rank_i, len(sub) - 1)]\n"
            "        rp = int(r['_pos'])\n"
            "        s_sym = str(r['symbol'])\n"
            "        b0 = int(r['bar_idx'])\n"
            "        bars = bars_map[s_sym]\n"
            "        lo_i = max(0, b0 - 28)\n"
            "        hi_i = (b0 + 1) if replay else min(len(bars), b0 + 25)\n"
            "        win = bars.iloc[lo_i:hi_i]\n"
            "        fig = plt.figure(figsize=(13.5, 4.4))\n"
            "        gs = fig.add_gridspec(1, 3, width_ratios=[2.1, 1.0, 1.1])\n"
            "        ax0, ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])\n"
            "        for x_pos, br in zip(range(lo_i, hi_i), win.itertuples()):\n"
            "            col = '#009E73' if br.Close >= br.Open else '#D55E00'\n"
            "            ax0.plot([x_pos, x_pos], [br.Low, br.High], color=col, lw=1.0)\n"
            "            ax0.add_patch(patches.Rectangle((x_pos - 0.32, min(br.Open, br.Close)), 0.64, max(abs(br.Close - br.Open), 1e-4), facecolor=col, edgecolor=col, alpha=0.85))\n"
            "        if s_sym in st.bundles and len(st.bundles[s_sym].feat_df) == len(bars):\n"
            "            ov = st.bundles[s_sym].feat_df.iloc[lo_i:hi_i]\n"
            "            ax0.plot(range(lo_i, hi_i), ov['ema20'], color='#E69F00', lw=1.3, label='EMA20')\n"
            "            ax0.plot(range(lo_i, hi_i), ov['vwap'], color='#CC79A7', ls='--', lw=1.2, label='VWAP')\n"
            "        ax0.axvline(b0, color='#0072B2', ls='--', lw=1.3)\n"
            "        if not replay:\n"
            "            ax0.hlines(r['entry_price'], b0 + 1, hi_i - 1, colors='black', lw=1.0)\n"
            "            ax0.hlines(r['stop_price'], b0 + 1, hi_i - 1, colors='#D55E00', ls=':', lw=1.3)\n"
            "            ax0.hlines(r['target_price_4r'], b0 + 1, hi_i - 1, colors='#009E73', ls=':', lw=1.3)\n"
            "        real_txt = 'MASKED' if replay else f\"{r['r_net_4r_1x']:+.2f}R ({r['exit_reason_4r']})\"\n"
            "        ax0.set_title(f\"{s_sym} {r['setup_family']} | P4R={r[f'p4__{model_name}']:.3f} | {real_txt} ({len(sub)} matches)\", fontsize=9.8)\n"
            "        ax0.legend(loc='upper left', fontsize=7.5)\n"
            "        p4_all = [float(st.oos_evals[m]['p4_cal'][rp]) for m in model_list]\n"
            "        ax1.barh(range(len(model_list)), p4_all, color='#0072B2', alpha=0.85)\n"
            "        ax1.set_yticks(range(len(model_list)))\n"
            "        ax1.set_yticklabels([m.replace('Gated Causal ', '') for m in model_list], fontsize=8)\n"
            "        ax1.set_title('5-Model Calibrated P(4R)', fontsize=9.5)\n"
            "        if 'temporal_attention' in mm_p:\n"
            "            att = mm_p['temporal_attention'][rp]\n"
            "            ax2.bar(range(-len(att) + 1, 1), att, color='#CC79A7', alpha=0.85)\n"
            "        mw = mm_p['modality_weights'][rp] if 'modality_weights' in mm_p else [1.0, 0.0, 0.0]\n"
            "        ax2.set_title(f'TCN Attn | Gate CNN/TCN/Tab={mw[0]:.0%}/{mw[1]:.0%}/{mw[2]:.0%}', fontsize=8.8)\n"
            "        fig.tight_layout()\n"
            "        plt.show()\n"
            "    out_w = widgets.interactive_output(_show, {'model_name': mod_w, 'sym': sym_w, 'setup': set_w, 'outcome': outc_w, 'min_p4': minp_w, 'rank_i': idx_w, 'replay': rep_w})\n"
            "    display(widgets.VBox([widgets.HBox([mod_w, sym_w, set_w, outc_w]), widgets.HBox([minp_w, idx_w, rep_w])]), out_w)\n"
            "except Exception as exc:\n"
            "    print('ipywidgets interactive explorer skipped in headless mode; use inline Studio above or open trade_inspector.html:', exc)"
        ),
        new_markdown_cell(
            "## 60-Second Interview Walkthrough & Honest Research Summary\n\n"
            "1. **Problem**: Standard single-modality trading models miss the joint interaction between **chart geometry** (wicks, compression, S/R), **multi-bar dynamics** (volume buildup, volatility contraction), and **regime context** (HTF trend, VIX, VWAP). I built a multimodal multi-task PyTorch architecture combining a 2D ResNet-SE CNN, a WaveNet-style Gated Causal TCN with attention, and a Tabular MLP via sample-conditioned gated fusion.\n"
            "2. **Engineering & Causality**: Every input (85+ tabular features, 24x48 sequence, 4x48x48 uint8 causal chart) is audited via a future-mutation test that also catches a deliberately leaky control. Outcomes use `algosoa.execution.path.label_pathwise` (`next_open`, `fill_at_open`, `sl_first`) verified to **0/200 mismatches** against an independent Python walker. Polars ingests 2.4M+ raw rows in ~3s; `uint8` batch streaming + AMP keeps RTX 4060 peak VRAM low.\n"
            "3. **Controls & Results**: On a causal 3-way synthetic positive control, Multimodal Fusion matches the top unimodal baselines (`~0.875` vs `~0.878` TCN, `+2.92R`) while beating 2D CNN (`~0.600`); on the negative control, all models collapse to chance (~0.50 AUC). On frozen real 15m data (`2024-07 .. 2026-03`) and zero-shot `BTCUSD`, we report exact 4R/5R precision-coverage, calibration ECE, net R after 1x/2x/3x costs, matched-timing Holm p-values, and honest failure modes (including modality-gate collapse onto tabular features) without cherry-picking."
        ),
    ]
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "quant (WSL GPU)",
        "language": "python",
        "name": "quant",
    }
    return nb


def _save_nb(nb: nbformat.NotebookNode, out_path: Path) -> None:
    text = nbformat.writes(nb)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text.replace("\r\n", "\n"))


def write_and_maybe_execute(mode: str, execute: bool, kernel_name: str, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook_object(mode=mode)
    if execute:
        os.environ["ALGOSOA_NB12_MODE"] = mode
        os.environ["PYTHONPATH"] = f"{ROOT_DIR}:{ROOT_DIR / 'src'}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")
        client = NotebookClient(nb, timeout=1800, kernel_name=kernel_name, resources={"metadata": {"path": str(ROOT_DIR)}})
        with client.setup_kernel():
            for idx, cell in enumerate(nb.cells):
                if cell.cell_type == "code":
                    client.execute_cell(cell, idx)
                    print(f"[nb12] Executed cell {idx + 1}/{len(nb.cells)}", flush=True)
            _save_nb(nb, out_path)
    else:
        _save_nb(nb, out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--mode", default="gpu_full", choices=["smoke", "gpu_full"])
    parser.add_argument("--kernel", default="quant")
    parser.add_argument("--output", default=str(NOTEBOOK_PATH))
    args = parser.parse_args()
    p = write_and_maybe_execute(args.mode, args.execute, args.kernel, Path(args.output))
    print(f"Wrote notebook: {p} ({p.stat().st_size / 1024:.1f} KiB) | execute={args.execute} | mode={args.mode}")


if __name__ == "__main__":
    main()

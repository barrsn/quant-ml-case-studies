"""Configuration, hardware detection, deterministic seeding, and GPU profiling."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = STUDY_DIR / "artifacts"
VAR_DIR = ROOT_DIR / "var" / "portfolio-multimodal-setup"
CACHE_DIR = VAR_DIR / "cache"
LOGS_DIR = VAR_DIR / "logs"
DATA_PACK_RAW = ROOT_DIR / "var" / "market-data" / "pack-dc8c31b77f46" / "raw"


def resolve_mode(mode: str | None = None) -> Literal["smoke", "gpu_full"]:
    """Resolve execution mode from explicit argument or ALGOSOA_NB12_MODE env var."""
    raw = (mode or os.environ.get("ALGOSOA_NB12_MODE", "")).strip().lower()
    if raw in ("smoke", "cpu_smoke"):
        return "smoke"
    if raw in ("gpu_full", "gpu", "full"):
        return "gpu_full"
    return "gpu_full" if torch.cuda.is_available() else "smoke"


def set_all_seeds(seed: int) -> None:
    """Set Python, NumPy, and PyTorch deterministic seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_hardware() -> dict[str, Any]:
    """Probe CPU, RAM, OS, Python, PyTorch, CUDA GPU, and Polars/XGBoost/LightGBM."""
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU-only"
    vram_mb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1)
        if cuda_ok
        else 0.0
    )
    bf16_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())
    ram_gb = 0.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    ram_gb = round(int(line.split()[1]) / (1024**2), 2)
                    break
    except OSError:
        ram_gb = 0.0

    versions: dict[str, str] = {"python": platform.python_version(), "torch": torch.__version__}
    for pkg in ("polars", "pandas", "numpy", "xgboost", "lightgbm", "sklearn", "numba", "plotly"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            versions[pkg] = "unavailable"

    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "ram_gb": ram_gb,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "gpu_vram_mb": vram_mb,
        "bf16_supported": bf16_ok,
        "versions": versions,
    }


@dataclass(frozen=True)
class StudyConfig:
    """Frozen configuration for Notebook 12 (CORE-027)."""

    mode: Literal["smoke", "gpu_full"] = field(default_factory=lambda: resolve_mode())
    run_version: str = "v2_anti_overfit"
    prior_v1_trials: int = 19
    seed: int = 42
    seeds: tuple[int, ...] = (42, 137, 2026, 777, 999)
    timeframe: str = "15min"
    lookback_bars: int = 48
    image_size: int = 48
    image_channels: int = 4
    horizon_bars: int = 48
    atr_window: int = 14
    stop_atr_mult: float = 1.0
    targets_r: tuple[float, ...] = (2.0, 4.0, 5.0)
    embargo_bars: int = 48
    n_wf_folds: int = 4
    dev_end_date: str = "2024-06-30"
    oos_start_date: str = "2024-07-01"
    equity_symbols: tuple[str, ...] = ("SPY", "QQQ", "TSLA", "META", "PLTR")
    zero_shot_symbol: str = "BTCUSD"
    # Declared equity costs (bps per side): 0.5 fee + 1.0 half-spread + 1.0 slippage = 2.5 bps/side
    fee_bps_per_side: float = 0.5
    spread_bps: float = 2.0
    slippage_bps_per_market_fill: float = 1.0
    btc_fee_bps_per_side: float = 1.0
    btc_spread_bps: float = 4.0
    btc_slippage_bps: float = 2.0

    @property
    def batch_size(self) -> int:
        return 64 if self.mode == "smoke" else 256

    @property
    def max_epochs(self) -> int:
        return 12 if self.mode == "smoke" else 24

    @property
    def n_seeds_run(self) -> tuple[int, ...]:
        return (self.seed,) if self.mode == "smoke" else self.seeds

    @property
    def device(self) -> torch.device:
        if self.mode == "smoke":
            return torch.device("cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def amp_dtype(self) -> torch.dtype:
        if self.device.type != "cuda":
            return torch.float32
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class GPUProfiler:
    """Measure stage wall time, peak VRAM, GPU utilization samples, and throughput."""

    def __init__(self, device: torch.device, sample_interval_s: float = 0.35) -> None:
        self.device = device
        self.sample_interval_s = sample_interval_s
        self.records: list[dict[str, Any]] = []

    @staticmethod
    def _query_nvidia_smi() -> tuple[float, float] | None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=1.5,
                stderr=subprocess.DEVNULL,
            ).strip()
            if not out:
                return None
            first = out.splitlines()[0].split(",")
            return float(first[0].strip()), float(first[1].strip())
        except Exception:
            return None

    def track(self, name: str, n_samples: int = 0) -> _ProfilerContext:
        return _ProfilerContext(self, name, n_samples)


class _ProfilerContext:
    def __init__(self, parent: GPUProfiler, name: str, n_samples: int) -> None:
        self.parent = parent
        self.name = name
        self.n_samples = n_samples
        self._stop = threading.Event()
        self._util_samples: list[float] = []
        self._mem_samples: list[float] = []
        self._thread: threading.Thread | None = None
        self._t0 = 0.0

    def _poll(self) -> None:
        while not self._stop.is_set():
            res = self.parent._query_nvidia_smi()
            if res is not None:
                self._util_samples.append(res[0])
                self._mem_samples.append(res[1])
            self._stop.wait(self.parent.sample_interval_s)

    def __enter__(self) -> _ProfilerContext:
        if self.parent.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(self.parent.device)
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        self._t0 = time.perf_counter()
        return self

    def set_samples(self, n_samples: int) -> None:
        self.n_samples = int(n_samples)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.parent.device.type == "cuda":
            torch.cuda.synchronize()
        dt = max(time.perf_counter() - self._t0, 1e-6)
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1.0)
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(self.parent.device) / (1024**2), 2)
            if self.parent.device.type == "cuda"
            else 0.0
        )
        mean_gpu_util = round(float(np.mean(self._util_samples)), 1) if self._util_samples else 0.0
        max_gpu_util = round(float(np.max(self._util_samples)), 1) if self._util_samples else 0.0
        mean_smi_mem = round(float(np.mean(self._mem_samples)), 1) if self._mem_samples else peak_vram_mb
        throughput = round(self.n_samples / dt, 1) if self.n_samples > 0 else 0.0
        self.parent.records.append(
            {
                "stage": self.name,
                "elapsed_s": round(dt, 3),
                "n_samples": int(self.n_samples),
                "samples_per_sec": throughput,
                "peak_vram_mb": peak_vram_mb,
                "mean_gpu_util_pct": mean_gpu_util,
                "max_gpu_util_pct": max_gpu_util,
                "mean_smi_mem_mb": mean_smi_mem,
            }
        )

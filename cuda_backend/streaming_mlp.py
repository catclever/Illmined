"""Weight-Space Dynamic Emptiness for PyTorch/CUDA (`streaming_mlp.py`).

Implements:
  - ``TorchWeightSparsityConfig`` + ``recommended_keep_ratio`` enforcing the
    Graveyard Law floor (``keep >= 0.75`` for coding/open_gen/reasoning,
    ``0.55`` for context-heavy QA/RAG/NIAH).
  - ``SafetensorsShardIndex`` for zero-conversion loading from standard
    HuggingFace single-file or sharded ``*.safetensors`` checkpoints.
  - ``HostExpertStore`` supporting both ``"pinned_cpu"`` (async CUDA stream H2D
    from pinned host RAM) and ``"disk_safetensors"`` (zero full-FFN CPU RAM
    retention, direct on-demand ``safe_open`` reads per layer).
  - ``ResidentSparseMLPTorch(nn.Module)`` holding ONLY physically sliced
    compact ``(gate_w [K, D], up_w [K, D], down_w [D, K])`` on target device
    with scalar ``alpha_l`` output-energy compensation and zero runtime routing
    overhead during Decode.
  - ``select_and_build_resident_mlp_torch`` reusing ``streaming_expert.clustering``
    as the Single Source of Truth for schedules, token weights, prior blending,
    multi-turn score merging, and online least-squares ``alpha_l``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from streaming_expert.clustering import (
    KeepPolicy,
    blend_multiturn_expert_scores_np,
    blend_prompt_and_prior_scores_np,
    compute_layer_keep_counts_np,
    compute_output_scale_alpha_np,
    compute_token_weights_np,
    should_use_dense_turn_prefill,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _TORCH_AVAILABLE = True
    _ModuleBase: type = nn.Module
except ImportError:  # pragma: no cover - guarded for pure-MLX envs
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False
    _ModuleBase = object

OffloadMode = Literal["pinned_cpu", "disk_safetensors"]
TaskType = Literal["context_qa", "rag", "icl", "niah", "open_gen", "coding", "reasoning"]

_CONTEXT_TASK_TYPES = frozenset({"context_qa", "rag", "icl", "niah"})
_PRECISION_TASK_TYPES = frozenset({"open_gen", "coding", "reasoning"})


def _require_torch() -> Any:
    if not _TORCH_AVAILABLE or torch is None:
        raise ImportError(
            "PyTorch is required for cuda_backend.streaming_mlp runtime operations. "
            "Install optional extra: `uv sync --extra cuda` or `pip install torch>=2.5.0`."
        )
    return torch


def recommended_keep_ratio(task_type: str = "context_qa") -> float:
    """Return task-adaptive FFN keep_ratio enforcing Illmined's Graveyard Law.

    Graveyard Anti-Pattern 2 (Weight-Space):
      - Zero-context coding, strict reasoning, and open-ended writing MUST keep
        at least ``0.75`` of streaming-layer FFN capacity (``keep=0.55`` causes
        Python syntax fractures and 4/6 open-gen repetition loops).
      - Context-heavy QA, RAG, Fictional ICL, and NIAH safely operate at
        ``keep=0.55`` with full 100% Dense Prefill.
    """
    key = str(task_type).strip().lower()
    if key in _CONTEXT_TASK_TYPES:
        return 0.55
    if key in _PRECISION_TASK_TYPES:
        return 0.75
    raise ValueError(
        f"Unsupported task_type {task_type!r}; expected one of "
        f"{sorted(_CONTEXT_TASK_TYPES | _PRECISION_TASK_TYPES)}"
    )


@dataclass
class TorchWeightSparsityConfig:
    """Configuration for PyTorch/CUDA weight-space dynamic emptiness."""

    keep_ratio: float = 0.55
    policy: KeepPolicy = "progressive"
    granularity: int = 1
    bos_weight: float = 4.0
    tail_window: int = 32
    tail_weight: float = 3.0
    enable_output_scale: bool = True
    min_alpha: float = 0.85
    max_alpha: float = 1.40
    min_prior_weight: float = 0.20
    short_prompt_prior_weight: float = 0.50
    short_prompt_tokens: int = 128
    dense_turn_token_threshold: int = 64
    multiturn_prev_decay: float = 0.75
    prefill_chunk_size: int = 512
    offload_mode: OffloadMode = "pinned_cpu"
    alpha_sample_tokens: int = 256
    min_keep_units: int = 4

    def __post_init__(self) -> None:
        if not (0.0 < float(self.keep_ratio) <= 1.0):
            raise ValueError(f"keep_ratio must be in (0.0, 1.0], got {self.keep_ratio}")
        if self.policy not in ("progressive", "uniform"):
            raise ValueError(
                f"Unsupported policy {self.policy!r}; expected 'progressive' or 'uniform'"
            )
        if int(self.granularity) < 1:
            raise ValueError(f"granularity must be >= 1, got {self.granularity}")
        if self.bos_weight <= 0.0 or self.tail_weight <= 0.0:
            raise ValueError("bos_weight and tail_weight must be > 0")
        if self.tail_window < 0:
            raise ValueError(f"tail_window must be >= 0, got {self.tail_window}")
        if self.min_alpha <= 0.0 or self.max_alpha < self.min_alpha:
            raise ValueError(
                f"Invalid alpha bounds [{self.min_alpha}, {self.max_alpha}]"
            )
        if not (0.0 <= float(self.min_prior_weight) <= 1.0):
            raise ValueError(
                f"min_prior_weight must be in [0, 1], got {self.min_prior_weight}"
            )
        if not (0.0 <= float(self.short_prompt_prior_weight) <= 1.0):
            raise ValueError(
                "short_prompt_prior_weight must be in [0, 1], "
                f"got {self.short_prompt_prior_weight}"
            )
        if not (0.0 <= float(self.multiturn_prev_decay) <= 1.0):
            raise ValueError(
                f"multiturn_prev_decay must be in [0, 1], got {self.multiturn_prev_decay}"
            )
        if int(self.prefill_chunk_size) < 1:
            raise ValueError(
                f"prefill_chunk_size must be >= 1, got {self.prefill_chunk_size}"
            )
        if self.offload_mode not in ("pinned_cpu", "disk_safetensors"):
            raise ValueError(
                f"Unsupported offload_mode {self.offload_mode!r}; "
                "expected 'pinned_cpu' or 'disk_safetensors'"
            )
        if int(self.alpha_sample_tokens) < 1:
            raise ValueError(
                f"alpha_sample_tokens must be >= 1, got {self.alpha_sample_tokens}"
            )
        if int(self.min_keep_units) < 1:
            raise ValueError(
                f"min_keep_units must be >= 1, got {self.min_keep_units}"
            )

    @staticmethod
    def recommended_keep_ratio(task_type: str = "context_qa") -> float:
        """Return Graveyard-Law-compliant keep_ratio for ``task_type``."""
        return recommended_keep_ratio(task_type)

    def resolve_layer_keep_units(
        self,
        num_layers: int,
        intermediate_size: int,
        *,
        protect_first: int = 4,
        protect_last: int = 1,
    ) -> list[int]:
        """Compute per-layer kept unit counts reusing ``compute_layer_keep_counts_np``."""
        inter = int(intermediate_size)
        gran = int(self.granularity)
        if inter % gran != 0:
            raise ValueError(
                f"intermediate_size ({inter}) must be divisible by granularity ({gran})"
            )
        num_units = inter // gran
        return compute_layer_keep_counts_np(
            num_layers=int(num_layers),
            num_experts=num_units,
            keep_ratio=float(self.keep_ratio),
            protect_first=int(protect_first),
            protect_last=int(protect_last),
            policy=self.policy,
            min_keep_experts=min(int(self.min_keep_units), num_units),
        )


# ---------------------------------------------------------------------------
# HuggingFace Safetensors Shard Index (Single-File or Sharded Checkpoints)
# ---------------------------------------------------------------------------


class SafetensorsShardIndex:
    """Lazy tensor-name -> shard-path resolver over HF ``*.safetensors`` checkpoints."""

    def __init__(self, model_path: str | Path) -> None:
        self.root = Path(model_path)
        self.weight_map: dict[str, Path] = {}
        self._build_index()

    def _build_index(self) -> None:
        from safetensors import safe_open

        if self.root.is_file() and self.root.suffix == ".safetensors":
            with safe_open(str(self.root), framework="pt", device="cpu") as f:
                for key in f.keys():
                    self.weight_map[key] = self.root
            return

        if not self.root.is_dir():
            raise FileNotFoundError(
                f"Safetensors model path does not exist: {self.root}"
            )

        index_json = self.root / "model.safetensors.index.json"
        if index_json.is_file():
            payload = json.loads(index_json.read_text(encoding="utf-8"))
            wmap = payload.get("weight_map", {})
            if not isinstance(wmap, dict) or not wmap:
                raise ValueError(
                    f"Invalid or empty weight_map in {index_json}"
                )
            for tensor_name, shard_rel in wmap.items():
                self.weight_map[str(tensor_name)] = self.root / str(shard_rel)
            return

        single_file = self.root / "model.safetensors"
        if single_file.is_file():
            with safe_open(str(single_file), framework="pt", device="cpu") as f:
                for key in f.keys():
                    self.weight_map[key] = single_file
            return

        shard_files = sorted(self.root.glob("*.safetensors"))
        if not shard_files:
            raise FileNotFoundError(
                f"No *.safetensors files found under {self.root}"
            )
        for shard in shard_files:
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                for key in f.keys():
                    self.weight_map[key] = shard

    def keys(self) -> list[str]:
        return list(self.weight_map.keys())

    def __contains__(self, name: str) -> bool:
        return name in self.weight_map

    def __len__(self) -> int:
        return len(self.weight_map)

    def get_tensor(
        self,
        name: str,
        *,
        device: str = "cpu",
        dtype: Any = None,
    ) -> Any:
        _require_torch()
        from safetensors import safe_open

        if name not in self.weight_map:
            raise KeyError(f"Tensor {name!r} not found in SafetensorsShardIndex({self.root})")
        shard_path = self.weight_map[name]
        with safe_open(str(shard_path), framework="pt", device=device) as f:
            tensor = f.get_tensor(name)
        if dtype is not None and tensor.dtype != dtype:
            tensor = tensor.to(dtype=dtype)
        return tensor

    def get_tensors(
        self,
        names: Sequence[str],
        *,
        device: str = "cpu",
        dtype: Any = None,
    ) -> dict[str, Any]:
        """Batch-load tensors grouped by shard file so each shard opens once."""
        _require_torch()
        from safetensors import safe_open

        by_shard: dict[Path, list[str]] = {}
        for name in names:
            if name not in self.weight_map:
                raise KeyError(
                    f"Tensor {name!r} not found in SafetensorsShardIndex({self.root})"
                )
            by_shard.setdefault(self.weight_map[name], []).append(name)

        loaded: dict[str, Any] = {}
        for shard_path, shard_names in by_shard.items():
            with safe_open(str(shard_path), framework="pt", device=device) as f:
                for name in shard_names:
                    t = f.get_tensor(name)
                    if dtype is not None and t.dtype != dtype:
                        t = t.to(dtype=dtype)
                    loaded[name] = t
        return loaded


# ---------------------------------------------------------------------------
# Tiered Host Expert Store (Pinned CPU RAM or Direct NVMe Safetensors)
# ---------------------------------------------------------------------------


def _compute_down_col_norm_sq_np(down_w: Any) -> np.ndarray:
    """Compute float32 squared L2 norm of each column ``j`` of ``down_w [D, I]``."""
    torch_mod = _require_torch()
    with torch_mod.no_grad():
        col_sq = down_w.to(dtype=torch_mod.float32).pow(2).sum(dim=0)
        return col_sq.detach().cpu().numpy().astype(np.float32, copy=False)


class HostExpertStore:
    """Cold-tier FFN weight store for streaming layers.

    Supports two discrete-GPU tiered storage modes:
      - ``"pinned_cpu"``: retains full streaming-layer ``(gate, up, down)``
        weights in host CPU RAM (pinned when target is CUDA) for fast async
        PCIe streaming with zero disk I/O during Prefill.
      - ``"disk_safetensors"``: retains ZERO full FFN tensors in CPU RAM;
        lazily reads one layer at a time from ``SafetensorsShardIndex`` via
        ``safe_open``, streams it to device, and immediately drops the CPU copy
        (essential for 72B BF16 ~140 GB models on bounded-RAM hosts).
    """

    def __init__(
        self,
        offload_mode: OffloadMode = "pinned_cpu",
        *,
        shard_index: SafetensorsShardIndex | None = None,
        target_is_cuda: bool = False,
        enable_pinned_staging: bool = True,
    ) -> None:
        if offload_mode not in ("pinned_cpu", "disk_safetensors"):
            raise ValueError(
                f"Unsupported offload_mode {offload_mode!r}; "
                "expected 'pinned_cpu' or 'disk_safetensors'"
            )
        if offload_mode == "disk_safetensors" and shard_index is None:
            raise ValueError(
                "shard_index is required when offload_mode='disk_safetensors'"
            )
        self.offload_mode: OffloadMode = offload_mode
        self.shard_index = shard_index
        self.target_is_cuda = bool(target_is_cuda)
        self.enable_pinned_staging = bool(enable_pinned_staging)

        # pinned_cpu storage: layer_idx -> (gate_w, up_w, down_w) on CPU
        self._cpu_layers: dict[int, tuple[Any, Any, Any]] = {}
        # disk_safetensors storage: layer_idx -> (gate_key, up_key, down_key)
        self._layer_keys: dict[int, tuple[str, str, str]] = {}
        # Lightweight [I] float32 column norm squared cache (~48 KB / layer for I=12288)
        self._down_col_norm_sq: dict[int, np.ndarray] = {}
        # Optional universal language/ChatML prior per layer
        self._base_priors: dict[int, np.ndarray] = {}

        # Reusable single-layer pinned CPU staging slot for disk_safetensors -> CUDA
        # Eliminates repeated cudaHostAlloc/Free and synchronous pageable H2D copies.
        self._staging_buffers: tuple[Any, Any, Any] | None = None
        self._staging_spec: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], Any] | None = None
        self._staging_ready_event: Any = None

        # I/O telemetry
        self.transfer_bytes_total: int = 0
        self.transfer_time_s_total: float = 0.0
        self.disk_read_bytes_total: int = 0
        self.disk_read_time_s_total: float = 0.0
        self.staging_copy_time_s_total: float = 0.0
        self.layers_loaded_count: int = 0

    @property
    def layer_indices(self) -> list[int]:
        if self.offload_mode == "pinned_cpu":
            return sorted(self._cpu_layers.keys())
        return sorted(self._layer_keys.keys())

    def __contains__(self, layer_idx: int) -> bool:
        idx = int(layer_idx)
        return idx in self._cpu_layers or idx in self._layer_keys

    def register_cpu_layer(
        self,
        layer_idx: int,
        gate_w: Any,
        up_w: Any,
        down_w: Any,
        *,
        down_col_norm_sq: np.ndarray | None = None,
    ) -> None:
        """Register full FFN tensors in CPU RAM (pinning when target is CUDA)."""
        _require_torch()
        if self.offload_mode != "pinned_cpu":
            raise RuntimeError(
                "register_cpu_layer is only valid when offload_mode='pinned_cpu'"
            )
        idx = int(layer_idx)
        g = gate_w.detach().to(device="cpu").contiguous()
        u = up_w.detach().to(device="cpu").contiguous()
        d = down_w.detach().to(device="cpu").contiguous()

        norm_sq = (
            np.asarray(down_col_norm_sq, dtype=np.float32).copy()
            if down_col_norm_sq is not None
            else _compute_down_col_norm_sq_np(d)
        )

        if self.target_is_cuda and torch is not None and torch.cuda.is_available():
            try:
                g = g.pin_memory()
                u = u.pin_memory()
                d = d.pin_memory()
            except RuntimeError:
                pass

        self._cpu_layers[idx] = (g, u, d)
        self._down_col_norm_sq[idx] = norm_sq

    def register_disk_layer(
        self,
        layer_idx: int,
        gate_key: str,
        up_key: str,
        down_key: str,
    ) -> None:
        """Register safetensors keys for a streaming layer without reading full weights."""
        if self.offload_mode != "disk_safetensors" or self.shard_index is None:
            raise RuntimeError(
                "register_disk_layer is only valid when offload_mode='disk_safetensors'"
            )
        for key in (gate_key, up_key, down_key):
            if key not in self.shard_index:
                raise KeyError(
                    f"Missing safetensors key {key!r} for layer {layer_idx}"
                )
        self._layer_keys[int(layer_idx)] = (gate_key, up_key, down_key)

    def set_base_prior(self, layer_idx: int, prior: np.ndarray) -> None:
        self._base_priors[int(layer_idx)] = np.asarray(prior, dtype=np.float32).copy()

    def get_base_prior(self, layer_idx: int) -> np.ndarray | None:
        return self._base_priors.get(int(layer_idx))

    def get_down_col_norm_sq(
        self,
        layer_idx: int,
        down_w_fallback: Any | None = None,
    ) -> np.ndarray:
        """Return cached ``[I]`` float32 squared column norms of ``down_proj``."""
        idx = int(layer_idx)
        cached = self._down_col_norm_sq.get(idx)
        if cached is not None:
            return cached
        if down_w_fallback is not None:
            arr = _compute_down_col_norm_sq_np(down_w_fallback)
            self._down_col_norm_sq[idx] = arr
            return arr
        raise KeyError(f"down_col_norm_sq not yet computed for layer {idx}")

    def staging_buffer_bytes(self) -> int:
        """Bytes held in the reusable single-layer pinned staging buffer."""
        if self._staging_buffers is None:
            return 0
        return int(
            sum(t.numel() * t.element_size() for t in self._staging_buffers)
        )

    def release_staging_buffers(self) -> None:
        """Synchronize pending DMA (if any) and free the pinned staging buffer."""
        if self._staging_ready_event is not None:
            self._staging_ready_event.synchronize()
            self._staging_ready_event = None
        self._staging_buffers = None
        self._staging_spec = None

    def _ensure_staging_buffers(
        self,
        g_shape: tuple[int, ...],
        u_shape: tuple[int, ...],
        d_shape: tuple[int, ...],
        dtype: Any,
        *,
        pin_memory: bool,
    ) -> tuple[Any, Any, Any]:
        torch_mod = _require_torch()
        spec = (tuple(g_shape), tuple(u_shape), tuple(d_shape), dtype)
        if self._staging_buffers is not None and self._staging_spec == spec:
            return self._staging_buffers
        g_buf = torch_mod.empty(g_shape, dtype=dtype, device="cpu", pin_memory=pin_memory)
        u_buf = torch_mod.empty(u_shape, dtype=dtype, device="cpu", pin_memory=pin_memory)
        d_buf = torch_mod.empty(d_shape, dtype=dtype, device="cpu", pin_memory=pin_memory)
        self._staging_buffers = (g_buf, u_buf, d_buf)
        self._staging_spec = spec
        return self._staging_buffers

    def host_weight_bytes(self) -> int:
        """Total bytes of full FFN weights currently resident in host CPU RAM.

        Guaranteed to be ``0`` in ``"disk_safetensors"`` mode.
        """
        total = 0
        for g, u, d in self._cpu_layers.values():
            total += g.numel() * g.element_size()
            total += u.numel() * u.element_size()
            total += d.numel() * d.element_size()
        return int(total)

    def reset_io_stats(self) -> None:
        self.transfer_bytes_total = 0
        self.transfer_time_s_total = 0.0
        self.disk_read_bytes_total = 0
        self.disk_read_time_s_total = 0.0
        self.staging_copy_time_s_total = 0.0
        self.layers_loaded_count = 0

    def io_stats(self) -> dict[str, Any]:
        return {
            "offload_mode": self.offload_mode,
            "layers_loaded_count": int(self.layers_loaded_count),
            "host_weight_bytes": self.host_weight_bytes(),
            "pinned_staging_bytes": self.staging_buffer_bytes(),
            "staging_enabled": bool(self.enable_pinned_staging),
            "transfer_bytes_total": int(self.transfer_bytes_total),
            "transfer_mb_total": self.transfer_bytes_total / (1024**2),
            "transfer_time_s_total": float(self.transfer_time_s_total),
            "transfer_ms_total": self.transfer_time_s_total * 1000.0,
            "disk_read_bytes_total": int(self.disk_read_bytes_total),
            "disk_read_mb_total": self.disk_read_bytes_total / (1024**2),
            "disk_read_time_s_total": float(self.disk_read_time_s_total),
            "disk_read_ms_total": self.disk_read_time_s_total * 1000.0,
            "staging_copy_time_s_total": float(self.staging_copy_time_s_total),
            "staging_copy_ms_total": self.staging_copy_time_s_total * 1000.0,
        }

    def load_layer_to_device(
        self,
        layer_idx: int,
        device: Any,
        dtype: Any,
        *,
        stream: Any | None = None,
    ) -> tuple[Any, Any, Any]:
        """Materialize full ``(gate_w, up_w, down_w)`` for ``layer_idx`` onto ``device``.

        When ``device.type == "cuda"`` and ``stream`` is supplied, transfers run
        asynchronously with ``non_blocking=True`` on ``stream`` to overlap PCIe
        H2D with compute on the previous layer.
        In ``"disk_safetensors"`` mode, reads directly from disk into temporary
        CPU tensors, transfers to ``device``, and immediately drops CPU copies.
        """
        torch_mod = _require_torch()
        idx = int(layer_idx)
        dev = torch_mod.device(device)

        if self.offload_mode == "pinned_cpu":
            if idx not in self._cpu_layers:
                raise KeyError(f"Layer {idx} not registered in HostExpertStore (pinned_cpu)")
            g_cpu, u_cpu, d_cpu = self._cpu_layers[idx]
            drop_cpu = False
        else:
            if idx not in self._layer_keys or self.shard_index is None:
                raise KeyError(
                    f"Layer {idx} not registered in HostExpertStore (disk_safetensors)"
                )
            gate_key, up_key, down_key = self._layer_keys[idx]
            t_disk0 = time.perf_counter()
            loaded = self.shard_index.get_tensors(
                (gate_key, up_key, down_key), device="cpu", dtype=None
            )
            t_disk1 = time.perf_counter()
            g_cpu = loaded[gate_key]
            u_cpu = loaded[up_key]
            d_cpu = loaded[down_key]
            disk_bytes = (
                g_cpu.numel() * g_cpu.element_size()
                + u_cpu.numel() * u_cpu.element_size()
                + d_cpu.numel() * d_cpu.element_size()
            )
            self.disk_read_bytes_total += int(disk_bytes)
            self.disk_read_time_s_total += float(t_disk1 - t_disk0)
            if idx not in self._down_col_norm_sq:
                self._down_col_norm_sq[idx] = _compute_down_col_norm_sq_np(d_cpu)
            drop_cpu = True

        t0 = time.perf_counter()
        if dev.type == "cuda" and drop_cpu and self.enable_pinned_staging:
            # Wait strictly for the prior layer's DMA to finish reading from the
            # single pinned staging slot before overwriting it with this layer.
            if self._staging_ready_event is not None:
                self._staging_ready_event.synchronize()
                self._staging_ready_event = None
            t_stage0 = time.perf_counter()
            g_pin, u_pin, d_pin = self._ensure_staging_buffers(
                tuple(g_cpu.shape),
                tuple(u_cpu.shape),
                tuple(d_cpu.shape),
                dtype,
                pin_memory=torch_mod.cuda.is_available(),
            )
            g_pin.copy_(g_cpu)
            u_pin.copy_(u_cpu)
            d_pin.copy_(d_cpu)
            del g_cpu, u_cpu, d_cpu
            drop_cpu = False
            self.staging_copy_time_s_total += float(time.perf_counter() - t_stage0)

            t_h2d0 = time.perf_counter()
            active_stream = (
                stream
                if stream is not None
                else torch_mod.cuda.current_stream(device=dev)
            )
            non_blocking = bool(g_pin.is_pinned())
            with torch_mod.cuda.stream(active_stream):
                g_dev = g_pin.to(device=dev, dtype=dtype, non_blocking=non_blocking)
                u_dev = u_pin.to(device=dev, dtype=dtype, non_blocking=non_blocking)
                d_dev = d_pin.to(device=dev, dtype=dtype, non_blocking=non_blocking)
            ready_ev = torch_mod.cuda.Event()
            ready_ev.record(active_stream)
            self._staging_ready_event = ready_ev
            t1 = time.perf_counter()
            t0 = t_h2d0
        elif dev.type == "cuda" and stream is not None:
            non_blocking = bool(g_cpu.is_pinned())
            with torch_mod.cuda.stream(stream):
                g_dev = g_cpu.to(device=dev, dtype=dtype, non_blocking=non_blocking)
                u_dev = u_cpu.to(device=dev, dtype=dtype, non_blocking=non_blocking)
                d_dev = d_cpu.to(device=dev, dtype=dtype, non_blocking=non_blocking)
            t1 = time.perf_counter()
        elif dev.type == "cuda":
            non_blocking = bool(g_cpu.is_pinned())
            g_dev = g_cpu.to(device=dev, dtype=dtype, non_blocking=non_blocking)
            u_dev = u_cpu.to(device=dev, dtype=dtype, non_blocking=non_blocking)
            d_dev = d_cpu.to(device=dev, dtype=dtype, non_blocking=non_blocking)
            t1 = time.perf_counter()
        else:
            # CPU / MPS: avoid aliasing pinned_cpu storage if same device & dtype
            # so caller `del` never mutates or surprises store buffers.
            if dev.type == "cpu" and not drop_cpu:
                g_dev = g_cpu.to(dtype=dtype) if g_cpu.dtype != dtype else g_cpu
                u_dev = u_cpu.to(dtype=dtype) if u_cpu.dtype != dtype else u_cpu
                d_dev = d_cpu.to(dtype=dtype) if d_cpu.dtype != dtype else d_cpu
            else:
                g_dev = g_cpu.to(device=dev, dtype=dtype)
                u_dev = u_cpu.to(device=dev, dtype=dtype)
                d_dev = d_cpu.to(device=dev, dtype=dtype)
            t1 = time.perf_counter()

        xfer_bytes = (
            g_dev.numel() * g_dev.element_size()
            + u_dev.numel() * u_dev.element_size()
            + d_dev.numel() * d_dev.element_size()
        )
        self.transfer_bytes_total += int(xfer_bytes)
        self.transfer_time_s_total += float(t1 - t0)
        self.layers_loaded_count += 1

        if drop_cpu:
            del g_cpu, u_cpu, d_cpu

        return g_dev, u_dev, d_dev


# ---------------------------------------------------------------------------
# Compact GPU-Resident Sparse SwiGLU MLP + Online Top-K Slicing & Alpha Scale
# ---------------------------------------------------------------------------


class ResidentSparseMLPTorch(_ModuleBase):
    """Physically compact GPU-resident SwiGLU MLP holding ONLY Top-K neurons.

    Zero runtime routing, gating, or masking overhead during Decode (L=1).
    """

    def __init__(
        self,
        gate_w: Any,
        up_w: Any,
        down_w: Any,
        *,
        output_scale: float = 1.0,
        kept_indices: np.ndarray | Sequence[int] | None = None,
        resident_scores: np.ndarray | None = None,
        intermediate_size: int | None = None,
    ) -> None:
        _require_torch()
        super().__init__()
        self.gate_w = nn.Parameter(gate_w.detach().contiguous(), requires_grad=False)
        self.up_w = nn.Parameter(up_w.detach().contiguous(), requires_grad=False)
        self.down_w = nn.Parameter(down_w.detach().contiguous(), requires_grad=False)
        self.output_scale: float = float(output_scale)
        self.kept_channels: int = int(self.gate_w.shape[0])
        self.intermediate_size: int = (
            int(intermediate_size)
            if intermediate_size is not None
            else self.kept_channels
        )
        self.kept_indices: np.ndarray = (
            np.asarray(kept_indices, dtype=np.int64).copy()
            if kept_indices is not None
            else np.arange(self.kept_channels, dtype=np.int64)
        )
        self.resident_scores: np.ndarray | None = (
            np.asarray(resident_scores, dtype=np.float32).copy()
            if resident_scores is not None
            else None
        )

    @property
    def nbytes(self) -> int:
        return int(
            self.gate_w.numel() * self.gate_w.element_size()
            + self.up_w.numel() * self.up_w.element_size()
            + self.down_w.numel() * self.down_w.element_size()
        )

    def forward(self, x: Any) -> Any:
        gate = F.linear(x, self.gate_w)
        up = F.linear(x, self.up_w)
        out = F.linear(F.silu(gate) * up, self.down_w)
        if abs(self.output_scale - 1.0) > 1e-4:
            out = out * self.output_scale
        return out


def select_and_build_resident_mlp_torch(
    gate_w: Any,
    up_w: Any,
    down_w: Any,
    weighted_act_sq: Any,
    down_col_norm_sq: Any,
    *,
    keep_units: int,
    prompt_len: int,
    cfg: TorchWeightSparsityConfig,
    sample_x: Any | None = None,
    sample_y_dense: Any | None = None,
    base_prior: np.ndarray | None = None,
    prev_scores: np.ndarray | None = None,
) -> ResidentSparseMLPTorch:
    """Select Top-K neurons/blocks, slice compact weights, and fit online ``alpha_l``.

    Args:
        gate_w: Full layer ``gate_proj`` weight ``[I, D]`` on target device.
        up_w: Full layer ``up_proj`` weight ``[I, D]`` on target device.
        down_w: Full layer ``down_proj`` weight ``[D, I]`` on target device.
        weighted_act_sq: BOS+tail weighted mean squared SwiGLU activation ``[I]``.
        down_col_norm_sq: Precomputed squared L2 norm per ``down_proj`` column ``[I]``.
        keep_units: Number of granularity-sized units to keep (``<= I // granularity``).
        prompt_len: Prompt sequence length for adaptive ``base_prior`` blending.
        cfg: ``TorchWeightSparsityConfig``.
        sample_x: Optional sampled layer-normed inputs ``[N_s, D]`` for ``alpha_l``.
        sample_y_dense: Optional corresponding full dense MLP outputs ``[N_s, D]``.
        base_prior: Optional universal language/ChatML prior scores ``[num_units]``.
        prev_scores: Optional previous-turn unit scores ``[num_units]`` for
            multi-turn ``max(new_norm, prev_decay * prev_norm)`` preservation.
    """
    torch_mod = _require_torch()

    inter_size = int(gate_w.shape[0])
    gran = int(cfg.granularity)
    if inter_size % gran != 0:
        raise ValueError(
            f"intermediate_size ({inter_size}) must be divisible by granularity ({gran})"
        )
    num_units = inter_size // gran
    k_units = max(1, min(int(keep_units), num_units))

    if torch_mod.is_tensor(weighted_act_sq):
        act_np = (
            weighted_act_sq.detach().to(device="cpu", dtype=torch_mod.float32).numpy()
        )
    else:
        act_np = np.asarray(weighted_act_sq, dtype=np.float32)

    if torch_mod.is_tensor(down_col_norm_sq):
        norm_np = (
            down_col_norm_sq.detach().to(device="cpu", dtype=torch_mod.float32).numpy()
        )
    else:
        norm_np = np.asarray(down_col_norm_sq, dtype=np.float32)

    chan_energy = (
        act_np.astype(np.float64).reshape(-1) * norm_np.astype(np.float64).reshape(-1)
    )
    if chan_energy.size != inter_size:
        raise ValueError(
            f"Channel score size ({chan_energy.size}) != intermediate_size ({inter_size})"
        )

    if gran > 1:
        unit_scores = np.sum(chan_energy.reshape(num_units, gran), axis=1).astype(
            np.float32
        )
    else:
        unit_scores = chan_energy.astype(np.float32)

    if base_prior is not None:
        unit_scores = blend_prompt_and_prior_scores_np(
            unit_scores,
            base_prior,
            prompt_len=int(prompt_len),
            min_prior_weight=cfg.min_prior_weight,
            short_prompt_prior_weight=cfg.short_prompt_prior_weight,
            short_prompt_tokens=cfg.short_prompt_tokens,
        )

    if prev_scores is not None:
        merged_scores = blend_multiturn_expert_scores_np(
            unit_scores,
            prev_scores,
            prev_decay=cfg.multiturn_prev_decay,
        )
    else:
        # Normalize unit scores to unit mean so multi-turn blending starts on a
        # consistent scale if a follow-up turn later merges against resident_scores.
        merged_scores = blend_multiturn_expert_scores_np(
            unit_scores,
            None,
            prev_decay=cfg.multiturn_prev_decay,
        )

    if k_units >= num_units:
        kept_units = np.arange(num_units, dtype=np.int64)
    else:
        part = np.argpartition(-merged_scores, k_units - 1)[:k_units]
        kept_units = np.sort(part.astype(np.int64))

    if gran == 1:
        kept_channels = kept_units
    else:
        offsets = np.arange(gran, dtype=np.int64)[None, :]
        kept_channels = (kept_units[:, None] * gran + offsets).reshape(-1)

    device = gate_w.device
    if k_units >= num_units:
        gate_k = gate_w.detach().contiguous()
        up_k = up_w.detach().contiguous()
        down_k = down_w.detach().contiguous()
    else:
        idx_t = torch_mod.from_numpy(kept_channels).to(device=device, dtype=torch_mod.long)
        gate_k = gate_w.index_select(0, idx_t).contiguous()
        up_k = up_w.index_select(0, idx_t).contiguous()
        down_k = down_w.index_select(1, idx_t).contiguous()

    alpha = 1.0
    if (
        cfg.enable_output_scale
        and k_units < num_units
        and sample_x is not None
        and sample_y_dense is not None
        and int(sample_x.shape[0]) > 0
    ):
        with torch_mod.no_grad():
            y_sparse = F.linear(
                F.silu(F.linear(sample_x, gate_k)) * F.linear(sample_x, up_k),
                down_k,
            )
            alpha = compute_output_scale_alpha_np(
                y_sparse.detach().to(device="cpu", dtype=torch_mod.float32).numpy(),
                sample_y_dense.detach().to(device="cpu", dtype=torch_mod.float32).numpy(),
                min_alpha=cfg.min_alpha,
                max_alpha=cfg.max_alpha,
            )

    return ResidentSparseMLPTorch(
        gate_k,
        up_k,
        down_k,
        output_scale=alpha,
        kept_indices=kept_channels,
        resident_scores=merged_scores,
        intermediate_size=inter_size,
    )


__all__ = [
    "OffloadMode",
    "TaskType",
    "TorchWeightSparsityConfig",
    "recommended_keep_ratio",
    "SafetensorsShardIndex",
    "HostExpertStore",
    "ResidentSparseMLPTorch",
    "select_and_build_resident_mlp_torch",
    "compute_token_weights_np",
    "should_use_dense_turn_prefill",
]

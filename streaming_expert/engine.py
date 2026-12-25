"""Streaming Dense Prefill + 64-Aligned 4-Bit Micro-Expert Residency & Hot-Swap Engine.

Architecture invariants:
  1. Strict lazy MLX imports: importing this module NEVER imports ``mlx`` so
     configs, helpers, and pure state utilities remain 100% CPU-testable.
  2. Cold-start VRAM never touches full-model size: streaming layers receive
     zero-weight ``PlaceholderStreamingMLP`` modules BEFORE ``nn.quantize`` and
     ``load_weights("base_resident.safetensors")``.
  3. 100% Dense Prefill (Asymmetric Sparsity Invariant): every streaming layer
     streams its full 4-bit FFN shard once (single ``os.pread`` with ``F_NOCACHE``),
     computes exact full Dense SwiGLU + BOS/tail-weighted output-norm expert
     scores, immediately slices Top-``K_l`` experts into a compact native 4-bit
     ``ResidentSparseMLP``, and releases the temporary full-layer buffer via
     ``mx.clear_cache()`` BEFORE advancing to the next layer.
  4. Prefill Logits Trap Guard: final hidden state is sliced to ``h[:, -1:, :]``
     BEFORE ``lm_head``, so full-sequence ``[1, L, V]`` logits are NEVER
     materialized in UMA memory.
  5. Multi-Turn Surgical Hot-Swap: same-topic turns incur 0 SSD I/O; topic-drift
     turns use resident FP16 centroids (<10 MB) to hot-fetch only newly awakened
     experts via targeted ``os.pread`` and evict the coldest residents while
     keeping resident expert count ``K_l`` constant.
  6. Dual-Emptiness Synergy & PLD: seamlessly composes with ``kv_sparsity``
     (layer-by-layer ``SparseKVCache`` eviction during Streaming Dense Prefill)
     and ``self_speculative`` lossless PLD (``min_ngram=4, max_draft_tokens=4``).
"""

from __future__ import annotations

import gc
import json
import os
import resource
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from self_speculative.ngram_drafter import NgramDraftProposal, SuffixNgramDrafter
from self_speculative.verifier import verify_greedy_token_ids
from structural_pruning.eval.metrics import inspect_model_footprint

from .clustering import (
    KeepPolicy,
    blend_multiturn_expert_scores_np,
    blend_prompt_and_prior_scores_np,
    compute_layer_keep_counts_np,
    compute_output_scale_alpha_np,
    compute_token_weights_np,
    plan_hot_swap_np,
    score_experts_from_act_sq_np,
    should_use_dense_turn_prefill,
)
from .store import ExpertShardReader, make_quantized_linear_from_tensors

RouterAgg = Literal["mean_max", "mean", "max"]


@dataclass
class StreamingConfig:
    """Runtime configuration for Streaming Dense Prefill & Micro-Expert Residency."""

    keep_ratio: float = 0.45
    policy: KeepPolicy = "progressive"
    min_keep_experts: int = 4
    bos_weight: float = 4.0
    tail_window: int = 32
    tail_weight: float = 3.0
    enable_output_scale: bool = True
    min_alpha: float = 0.85
    max_alpha: float = 1.40
    alpha_sample_tokens: int = 256
    min_prior_weight: float = 0.20
    short_prompt_prior_weight: float = 0.50
    short_prompt_tokens: int = 128
    drift_ratio: float = 1.25
    max_swap_frac: float = 0.25
    min_swap_count: int = 1
    dense_turn_token_threshold: int = 64
    dense_turn_drift_frac: float = 0.05
    multiturn_prev_decay: float = 0.75
    enable_hot_swap: bool = True
    force_full_stream_on_drift: bool = False
    prefill_chunk_size: int = 512
    use_f_nocache: bool = True
    router_agg: RouterAgg = "mean_max"
    router_ema_decay: float = 0.35
    pld_min_ngram: int = 4
    pld_max_ngram: int = 6
    pld_max_draft_tokens: int = 4

    def validate(self) -> None:
        if not (0.0 < float(self.keep_ratio) <= 1.0):
            raise ValueError(f"keep_ratio must be in (0.0, 1.0], got {self.keep_ratio}")
        if self.policy not in ("progressive", "uniform"):
            raise ValueError(f"Unsupported policy {self.policy!r}")
        if self.min_keep_experts < 1:
            raise ValueError(f"min_keep_experts must be >= 1, got {self.min_keep_experts}")
        if self.bos_weight <= 0.0:
            raise ValueError(f"bos_weight must be > 0, got {self.bos_weight}")
        if self.tail_window < 0:
            raise ValueError(f"tail_window must be >= 0, got {self.tail_window}")
        if self.tail_weight <= 0.0:
            raise ValueError(f"tail_weight must be > 0, got {self.tail_weight}")
        if self.min_alpha <= 0.0 or self.max_alpha < self.min_alpha:
            raise ValueError(f"Invalid alpha bounds [{self.min_alpha}, {self.max_alpha}]")
        if self.alpha_sample_tokens < 1:
            raise ValueError(f"alpha_sample_tokens must be >= 1, got {self.alpha_sample_tokens}")
        if not (0.0 <= float(self.min_prior_weight) <= 1.0):
            raise ValueError(f"min_prior_weight must be in [0, 1], got {self.min_prior_weight}")
        if not (0.0 <= float(self.short_prompt_prior_weight) <= 1.0):
            raise ValueError(
                f"short_prompt_prior_weight must be in [0, 1], got {self.short_prompt_prior_weight}"
            )
        if self.drift_ratio < 1.0:
            raise ValueError(f"drift_ratio must be >= 1.0, got {self.drift_ratio}")
        if not (0.0 <= float(self.max_swap_frac) <= 1.0):
            raise ValueError(f"max_swap_frac must be in [0.0, 1.0], got {self.max_swap_frac}")
        if self.min_swap_count < 0:
            raise ValueError(f"min_swap_count must be >= 0, got {self.min_swap_count}")
        if self.dense_turn_token_threshold < 0:
            raise ValueError(
                f"dense_turn_token_threshold must be >= 0, got {self.dense_turn_token_threshold}"
            )
        if not (0.0 <= float(self.dense_turn_drift_frac) <= 1.0):
            raise ValueError(
                f"dense_turn_drift_frac must be in [0.0, 1.0], got {self.dense_turn_drift_frac}"
            )
        if not (0.0 <= float(self.multiturn_prev_decay) <= 1.0):
            raise ValueError(
                f"multiturn_prev_decay must be in [0.0, 1.0], got {self.multiturn_prev_decay}"
            )
        if self.prefill_chunk_size < 1:
            raise ValueError(
                f"prefill_chunk_size must be >= 1, got {self.prefill_chunk_size}"
            )
        if self.router_agg not in ("mean_max", "mean", "max"):
            raise ValueError(f"Unsupported router_agg {self.router_agg!r}")
        if not (0.0 <= float(self.router_ema_decay) <= 1.0):
            raise ValueError(
                f"router_ema_decay must be in [0.0, 1.0], got {self.router_ema_decay}"
            )


@dataclass
class StreamingGenStats:
    """Comprehensive quality, speed, SSD I/O, and UMA memory telemetry for one turn."""

    prompt_tokens: int
    generated_tokens: int
    text: str
    emitted_token_ids: list[int]
    prefill_s: float
    decode_s: float
    prefill_tok_s: float
    decode_tok_s: float
    cold_active_bytes: int
    peak_active_bytes: int
    post_prefill_active_bytes: int
    peak_uma_bytes: int
    rss_bytes: int
    resident_weight_bytes: int
    io_read_bytes: int
    io_calls: int
    io_time_s: float
    total_swapped_experts: int = 0
    total_resident_experts: int = 0
    swapped_fraction: float = 0.0
    pld_enabled: bool = False
    pld_acceptance_rate: float = 0.0
    pld_mean_accepted: float = 0.0
    kv_bytes: int = 0
    peak_kv_bytes: int = 0
    per_layer_swaps: dict[int, dict[str, Any]] = field(default_factory=dict)


def get_process_rss_bytes() -> int:
    """Return current (or peak fallback) process resident set size in bytes."""
    if sys.platform == "darwin":
        try:
            import subprocess

            out = subprocess.check_output(
                ["ps", "-o", "rss=", "-p", str(os.getpid())],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
            ).strip()
            if out:
                return int(out) * 1024
        except Exception:
            pass
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On macOS ru_maxrss is already bytes; on Linux it is kilobytes.
    return int(usage) if sys.platform == "darwin" else int(usage) * 1024


def _get_mlx_memory_bytes() -> tuple[int, int]:
    import mlx.core as mx

    if hasattr(mx, "get_active_memory") and hasattr(mx, "get_peak_memory"):
        return int(mx.get_active_memory()), int(mx.get_peak_memory())
    return int(mx.metal.get_active_memory()), int(mx.metal.get_peak_memory())


def _reset_mlx_peak_memory() -> None:
    import mlx.core as mx

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "reset_peak_memory"):
        mx.metal.reset_peak_memory()


def _get_stop_token_ids(tokenizer: Any, stop_token_ids: set[int] | None) -> set[int]:
    if stop_token_ids is not None:
        return {int(tid) for tid in stop_token_ids}
    eos_ids: set[int] = set()
    if tokenizer is None:
        return eos_ids
    multi = getattr(tokenizer, "eos_token_ids", None)
    if multi is not None:
        for tid in multi:
            if tid is not None:
                eos_ids.add(int(tid))
    single = getattr(tokenizer, "eos_token_id", None)
    if isinstance(single, int):
        eos_ids.add(single)
    elif isinstance(single, (list, tuple, set)):
        for tid in single:
            if tid is not None:
                eos_ids.add(int(tid))
    return eos_ids


def _decode_tokens(tokenizer: Any, token_ids: Sequence[int]) -> str:
    if tokenizer is None or not token_ids:
        return ""
    ids_list = [int(t) for t in token_ids]
    try:
        return tokenizer.decode(ids_list, skip_special_tokens=True)
    except TypeError:
        return tokenizer.decode(ids_list)


def _eval_cache_entry(cache_entry: Any) -> None:
    import mlx.core as mx

    if cache_entry is None:
        return
    keys = getattr(cache_entry, "keys", None)
    values = getattr(cache_entry, "values", None)
    ema = getattr(cache_entry, "ema_scores", None)
    to_eval = [arr for arr in (keys, values, ema) if arr is not None]
    if to_eval:
        mx.eval(*to_eval)


def _cache_nbytes(cache: Sequence[Any]) -> int:
    return sum(int(getattr(c, "nbytes", 0)) for c in cache if c is not None)


def _cache_peak_nbytes(cache: Sequence[Any]) -> int:
    return sum(
        int(getattr(c, "peak_nbytes", getattr(c, "nbytes", 0)))
        for c in cache
        if c is not None
    )


# ---------------------------------------------------------------------------
# Lazy MLX nn.Module Subclasses (zero top-level mlx import!)
# ---------------------------------------------------------------------------


class PlaceholderStreamingMLP:
    """Zero-weight placeholder installed in streaming layers at cold start.

    Dynamically subclasses ``mlx.nn.Module`` upon instantiation so:
      - Importing ``streaming_expert.engine`` never imports ``mlx``.
      - ``model.parameters()`` and ``model.load_weights(..., strict=True)`` see
        0 parameters for streaming MLPs, guaranteeing cold-start VRAM stays at
        ``base_resident.safetensors`` size (~1.77 GB on Qwen3-8B Q4).
    """

    _mlx_cls: type | None = None

    # Bug Fix (mlx.nn.Module / dict C-type __new__ compatibility):
    #   1. Problem fixed: ``super().__new__(cls._mlx_cls)`` resolved to
    #      ``object.__new__`` on the non-dict base class, raising ``TypeError``
    #      because ``_MLXPlaceholderStreamingMLP`` subclasses ``mlx.nn.Module``
    #      (a C-builtin ``dict`` subclass).
    #   2. Resolution logic: Allocate via ``nn.Module.__new__(cls._mlx_cls)``
    #      so the underlying ``dict`` struct is properly initialized; because
    #      ``_MLXPlaceholderStreamingMLP`` subclasses ``PlaceholderStreamingMLP``,
    #      Python invokes ``__init__`` exactly once automatically.
    #   3. Caveat: Keep ``PlaceholderStreamingMLP`` before ``nn.Module`` in the
    #      dynamic subclass MRO so ``__init__``'s ``super().__init__()`` chains
    #      into ``nn.Module.__init__``.
    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        if cls is PlaceholderStreamingMLP:
            import mlx.nn as nn

            if cls._mlx_cls is None:
                class _MLXPlaceholderStreamingMLP(PlaceholderStreamingMLP, nn.Module):
                    pass

                cls._mlx_cls = _MLXPlaceholderStreamingMLP
            return nn.Module.__new__(cls._mlx_cls)
        return super().__new__(cls)

    def __init__(self, layer_idx: int = -1) -> None:
        super().__init__()
        object.__setattr__(self, "layer_idx", int(layer_idx))

    @property
    def nbytes(self) -> int:
        return 0

    def __call__(self, x: Any) -> Any:
        raise RuntimeError(
            f"Streaming layer {getattr(self, 'layer_idx', -1)} has no resident experts "
            "loaded yet; run streaming_prefill() before calling the model directly."
        )


class ResidentSparseMLP:
    """Compact native 4-bit MLP holding Top-``K`` resident micro-experts.

    Stores a single concatenated ``nn.QuantizedLinear`` triplet (``gate_proj``,
    ``up_proj``, ``down_proj``) so Decode executes standard native dense 4-bit
    GEMMs with zero routing or masking overhead.
    """

    _mlx_cls: type | None = None

    # Bug Fix (mlx.nn.Module / dict C-type __new__ compatibility):
    #   1. Problem fixed: ``super().__new__(cls._mlx_cls)`` resolved to
    #      ``object.__new__`` rather than ``nn.Module.__new__`` (``dict.__new__``),
    #      causing ``TypeError`` when instantiating ``ResidentSparseMLP`` at Metal runtime.
    #   2. Resolution logic: Allocate via ``nn.Module.__new__(cls._mlx_cls)`` so
    #      Python allocates the ``dict``-backed ``nn.Module`` instance and runs
    #      ``ResidentSparseMLP.__init__`` once.
    #   3. Caveat: Store all non-tensor metadata with ``object.__setattr__`` so
    #      ``nn.Module.__setattr__`` never registers Python lists into ``parameters()``.
    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        if cls is ResidentSparseMLP:
            import mlx.nn as nn

            if cls._mlx_cls is None:
                class _MLXResidentSparseMLP(ResidentSparseMLP, nn.Module):
                    pass

                cls._mlx_cls = _MLXResidentSparseMLP
            return nn.Module.__new__(cls._mlx_cls)
        return super().__new__(cls)

    def __init__(
        self,
        gate_proj: Any,
        up_proj: Any,
        down_proj: Any,
        *,
        resident_expert_ids: Sequence[int],
        resident_scores: np.ndarray,
        num_experts: int,
        expert_width: int,
        bits: int = 4,
        group_size: int = 64,
        resident_router_ema: np.ndarray | None = None,
        output_scale: float = 1.0,
        all_expert_scores: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        # Register quantized linear submodules in MLX's Module parameter dict.
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj

        # Store Python/NumPy metadata directly in __dict__ so Module.__setattr__
        # NEVER registers Python lists into model.parameters().
        object.__setattr__(
            self, "resident_expert_ids", [int(e) for e in resident_expert_ids]
        )
        object.__setattr__(
            self, "resident_scores", np.asarray(resident_scores, dtype=np.float32).copy()
        )
        object.__setattr__(self, "num_experts", int(num_experts))
        object.__setattr__(self, "expert_width", int(expert_width))
        object.__setattr__(self, "bits", int(bits))
        object.__setattr__(self, "group_size", int(group_size))
        object.__setattr__(self, "output_scale", float(output_scale))
        object.__setattr__(
            self,
            "resident_router_ema",
            (
                np.asarray(resident_router_ema, dtype=np.float32).copy()
                if resident_router_ema is not None
                else None
            ),
        )
        object.__setattr__(
            self,
            "all_expert_scores",
            (
                np.asarray(all_expert_scores, dtype=np.float32).copy()
                if all_expert_scores is not None
                else None
            ),
        )

    @property
    def num_resident(self) -> int:
        return len(self.resident_expert_ids)

    @property
    def nbytes(self) -> int:
        total = 0
        for proj in (self.gate_proj, self.up_proj, self.down_proj):
            total += int(proj.weight.nbytes) + int(proj.scales.nbytes)
            biases = getattr(proj, "biases", None)
            if biases is not None:
                total += int(biases.nbytes)
        return total

    def __call__(self, x: Any) -> Any:
        from mlx_lm.models.activations import swiglu

        out = self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
        scale = self.output_scale
        if abs(scale - 1.0) > 1e-4:
            out = out * scale
        return out


def _slice_experts_from_full_tensors_mlx(
    full_tensors: dict[str, Any],
    selected_ids: Sequence[int],
    *,
    num_experts: int,
    expert_width: int,
    bits: int,
    group_size: int,
) -> dict[str, Any]:
    """Slice Top-``K`` micro-experts natively in 4-bit from a full-layer tensor dict.

    Produces independent ``mx.contiguous`` allocations so ZERO view references
    remain to the full-layer temporary buffers.
    """
    import mlx.core as mx

    sel_idx = mx.array([int(e) for e in selected_ids], dtype=mx.int32)
    k = len(selected_ids)
    pack_factor = 32 // int(bits)
    w_packed_e = expert_width // pack_factor
    groups_e = expert_width // int(group_size)

    out: dict[str, Any] = {}
    for prefix in ("gate", "up"):
        w = full_tensors[f"{prefix}_w"]
        s = full_tensors[f"{prefix}_s"]
        b = full_tensors[f"{prefix}_b"]
        out[f"{prefix}_w"] = mx.contiguous(
            mx.take(w.reshape(num_experts, expert_width, -1), sel_idx, axis=0).reshape(
                k * expert_width, -1
            )
        )
        out[f"{prefix}_s"] = mx.contiguous(
            mx.take(s.reshape(num_experts, expert_width, -1), sel_idx, axis=0).reshape(
                k * expert_width, -1
            )
        )
        out[f"{prefix}_b"] = mx.contiguous(
            mx.take(b.reshape(num_experts, expert_width, -1), sel_idx, axis=0).reshape(
                k * expert_width, -1
            )
        )

    dw = full_tensors["down_w"]
    ds = full_tensors["down_s"]
    db = full_tensors["down_b"]
    d_out = int(dw.shape[0])
    out["down_w"] = mx.contiguous(
        mx.take(dw.reshape(d_out, num_experts, w_packed_e), sel_idx, axis=1).reshape(
            d_out, k * w_packed_e
        )
    )
    out["down_s"] = mx.contiguous(
        mx.take(ds.reshape(d_out, num_experts, groups_e), sel_idx, axis=1).reshape(
            d_out, k * groups_e
        )
    )
    out["down_b"] = mx.contiguous(
        mx.take(db.reshape(d_out, num_experts, groups_e), sel_idx, axis=1).reshape(
            d_out, k * groups_e
        )
    )
    return out


def _splice_resident_with_fetched_mlx(
    old_mlp: ResidentSparseMLP,
    surviving_ids: Sequence[int],
    fetched_ids: Sequence[int],
    fetched_tensors: dict[str, Any],
    *,
    new_resident_ids: Sequence[int],
) -> dict[str, Any]:
    """Splice surviving resident experts and newly fetched experts into sorted order."""
    import mlx.core as mx

    old_pos = {eid: idx for idx, eid in enumerate(old_mlp.resident_expert_ids)}
    surv_slots = mx.array([old_pos[int(e)] for e in surviving_ids], dtype=mx.int32)

    combined_ids = [int(e) for e in surviving_ids] + [int(e) for e in fetched_ids]
    order_map = {eid: pos for pos, eid in enumerate(combined_ids)}
    reorder_idx = mx.array(
        [order_map[int(e)] for e in new_resident_ids], dtype=mx.int32
    )

    k_old = len(old_mlp.resident_expert_ids)
    k_surv = len(surviving_ids)
    k_fetch = len(fetched_ids)
    k_new = len(new_resident_ids)
    ew = old_mlp.expert_width
    pack_factor = 32 // old_mlp.bits
    w_packed_e = ew // pack_factor
    groups_e = ew // old_mlp.group_size

    out: dict[str, Any] = {}
    for prefix, proj in (("gate", old_mlp.gate_proj), ("up", old_mlp.up_proj)):
        for suffix, old_arr in (
            ("w", proj.weight),
            ("s", proj.scales),
            ("b", proj.biases),
        ):
            key = f"{prefix}_{suffix}"
            f_arr = fetched_tensors[key].reshape(k_fetch, ew, -1)
            if k_surv > 0:
                s_arr = mx.take(old_arr.reshape(k_old, ew, -1), surv_slots, axis=0)
                cat = mx.concatenate([s_arr, f_arr], axis=0)
            else:
                cat = f_arr
            ordered = mx.take(cat, reorder_idx, axis=0).reshape(k_new * ew, -1)
            out[key] = mx.contiguous(ordered)

    d_proj = old_mlp.down_proj
    d_out = int(d_proj.weight.shape[0])
    for suffix, old_arr, unit_w in (
        ("w", d_proj.weight, w_packed_e),
        ("s", d_proj.scales, groups_e),
        ("b", d_proj.biases, groups_e),
    ):
        key = f"down_{suffix}"
        f_arr = fetched_tensors[key].reshape(d_out, k_fetch, unit_w)
        if k_surv > 0:
            s_arr = mx.take(old_arr.reshape(d_out, k_old, unit_w), surv_slots, axis=1)
            cat = mx.concatenate([s_arr, f_arr], axis=1)
        else:
            cat = f_arr
        ordered = mx.take(cat, reorder_idx, axis=1).reshape(d_out, k_new * unit_w)
        out[key] = mx.contiguous(ordered)

    return out


def _build_resident_mlp_from_tensors(
    tensors: dict[str, Any],
    *,
    resident_expert_ids: Sequence[int],
    resident_scores: np.ndarray,
    num_experts: int,
    expert_width: int,
    bits: int,
    group_size: int,
    resident_router_ema: np.ndarray | None = None,
    output_scale: float = 1.0,
    all_expert_scores: np.ndarray | None = None,
) -> ResidentSparseMLP:
    gate_proj = make_quantized_linear_from_tensors(
        tensors["gate_w"],
        tensors["gate_s"],
        tensors["gate_b"],
        group_size=group_size,
        bits=bits,
    )
    up_proj = make_quantized_linear_from_tensors(
        tensors["up_w"],
        tensors["up_s"],
        tensors["up_b"],
        group_size=group_size,
        bits=bits,
    )
    down_proj = make_quantized_linear_from_tensors(
        tensors["down_w"],
        tensors["down_s"],
        tensors["down_b"],
        group_size=group_size,
        bits=bits,
    )
    return ResidentSparseMLP(
        gate_proj,
        up_proj,
        down_proj,
        resident_expert_ids=resident_expert_ids,
        resident_scores=resident_scores,
        num_experts=num_experts,
        expert_width=expert_width,
        bits=bits,
        group_size=group_size,
        resident_router_ema=resident_router_ema,
        output_scale=output_scale,
        all_expert_scores=all_expert_scores,
    )


def _compute_router_scores_chunk_mlx(
    mlp_in: Any,
    centroids: Any,
) -> tuple[Any, Any, int]:
    """Compute ReLU-cosine sum and max over tokens in ``mlp_in`` (``[1, L_c, D]``)."""
    import mlx.core as mx

    x = mlp_in[0].astype(mx.float32)  # [L_c, D]
    norms = mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True) + 1e-8)
    x_norm = x / norms
    sims = mx.maximum(x_norm @ centroids.astype(mx.float32).T, 0.0)  # [L_c, E]
    return mx.sum(sims, axis=0), mx.max(sims, axis=0), int(x.shape[0])


def _finalize_router_scores_np(
    sum_sims: Any,
    max_sims: Any,
    total_tokens: int,
    router_agg: RouterAgg,
) -> np.ndarray:
    import mlx.core as mx

    mean_sims = sum_sims / float(max(total_tokens, 1))
    if router_agg == "mean":
        agg = mean_sims
    elif router_agg == "max":
        agg = max_sims
    else:
        agg = 0.5 * mean_sims + 0.5 * max_sims
    mx.eval(agg)
    return np.array(agg, dtype=np.float32, copy=True)


# ---------------------------------------------------------------------------
# StreamingExpertModel Runtime
# ---------------------------------------------------------------------------


class StreamingExpertModel:
    """Cold-start streaming Qwen3 engine with on-demand 4-bit micro-expert residency."""

    def __init__(
        self,
        *,
        store_dir: Path,
        manifest: dict[str, Any],
        model: Any,
        tokenizer: Any,
        reader: ExpertShardReader,
        router_centroids: dict[int, Any],
        down_col_norm_sq_np: dict[int, np.ndarray],
        base_priors_np: dict[int, np.ndarray] | None = None,
        config: StreamingConfig,
        cold_active_bytes: int,
    ) -> None:
        self.store_dir = store_dir
        self.manifest = manifest
        self.model = model
        self.tokenizer = tokenizer
        self.reader = reader
        self.router_centroids = router_centroids
        self.down_col_norm_sq_np = down_col_norm_sq_np
        self.base_priors_np: dict[int, np.ndarray] = dict(base_priors_np or {})
        self.config = config
        self.cold_active_bytes = int(cold_active_bytes)

        self.num_layers = int(manifest["num_layers"])
        self.num_experts = int(manifest["num_experts"])
        self.expert_width = int(manifest["expert_width"])
        self.bits = int(manifest["bits"])
        self.group_size = int(manifest["group_size"])
        self.protect_first = int(manifest["protect_first"])
        self.protect_last = int(manifest["protect_last"])
        self.protected_layers = [int(i) for i in manifest["protected_layers"]]
        self.streaming_layers = [int(i) for i in manifest["streaming_layers"]]
        self.protected_set = set(self.protected_layers)
        self.streaming_set = set(self.streaming_layers)
        self.tie_word_embeddings = bool(manifest.get("tie_word_embeddings", False))

    @classmethod
    def load(
        cls,
        store_dir: str | Path,
        config: StreamingConfig | None = None,
    ) -> StreamingExpertModel:
        """Cold-start load a ``streaming_expert`` store without ever touching full-model VRAM."""
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm.models.qwen3 import Model, ModelArgs
        from mlx_lm.tokenizer_utils import load as load_tokenizer
        from mlx_lm.utils import load_config

        cfg = config if config is not None else StreamingConfig()
        cfg.validate()

        path = Path(store_dir)
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in {path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        model_config = load_config(path)
        model_args = ModelArgs.from_dict(model_config)
        model = Model(model_args)

        streaming_layers = [int(i) for i in manifest["streaming_layers"]]
        # Install zero-weight placeholders BEFORE nn.quantize and load_weights
        # so full-size FFN weights are NEVER evaluated or allocated in Metal UMA.
        for idx in streaming_layers:
            model.model.layers[idx].mlp = PlaceholderStreamingMLP(layer_idx=idx)

        base_file = path / str(manifest.get("base_resident_file", "base_resident.safetensors"))
        if not base_file.is_file():
            raise FileNotFoundError(f"Missing base resident weights: {base_file}")

        all_weights = mx.load(str(base_file))
        model_weights: dict[str, Any] = {}
        router_centroids: dict[int, Any] = {}
        down_col_norm_sq_np: dict[int, np.ndarray] = {}
        base_priors_np: dict[int, np.ndarray] = {}

        for key, arr in all_weights.items():
            if key.startswith("streaming_meta.layers."):
                parts = key.split(".")
                layer_idx = int(parts[2])
                field_name = parts[3]
                if field_name == "router_centroids":
                    router_centroids[layer_idx] = arr
                elif field_name == "down_col_norm_sq":
                    mx.eval(arr)
                    down_col_norm_sq_np[layer_idx] = np.array(
                        arr.astype(mx.float32), dtype=np.float32, copy=True
                    ).reshape(-1)
                elif field_name == "base_prior":
                    mx.eval(arr)
                    base_priors_np[layer_idx] = np.array(
                        arr.astype(mx.float32), dtype=np.float32, copy=True
                    ).reshape(-1)
            elif key.startswith("meta.layer_") and key.endswith(".base_prior"):
                layer_idx = int(key.split(".")[1].split("_")[1])
                mx.eval(arr)
                base_priors_np[layer_idx] = np.array(
                    arr.astype(mx.float32), dtype=np.float32, copy=True
                ).reshape(-1)
            else:
                model_weights[key] = arr

        if hasattr(model, "sanitize"):
            model_weights = model.sanitize(model_weights)

        bits = int(manifest["bits"])
        group_size = int(manifest["group_size"])
        mode = str(manifest.get("mode", "affine"))

        def _class_predicate(module_path: str, module: Any) -> bool:
            if not hasattr(module, "to_quantized"):
                return False
            return f"{module_path}.scales" in model_weights

        nn.quantize(
            model,
            group_size=group_size,
            bits=bits,
            mode=mode,
            class_predicate=_class_predicate,
        )

        model.load_weights(list(model_weights.items()), strict=True)
        mx.eval(model.parameters(), *router_centroids.values())
        model.eval()

        del all_weights, model_weights
        gc.collect()
        mx.clear_cache()

        cold_active, _ = _get_mlx_memory_bytes()
        tokenizer = load_tokenizer(path, eos_token_ids=model_config.get("eos_token_id", None))
        reader = ExpertShardReader(path, manifest=manifest, use_f_nocache=cfg.use_f_nocache)

        return cls(
            store_dir=path,
            manifest=manifest,
            model=model,
            tokenizer=tokenizer,
            reader=reader,
            router_centroids=router_centroids,
            down_col_norm_sq_np=down_col_norm_sq_np,
            base_priors_np=base_priors_np,
            config=cfg,
            cold_active_bytes=cold_active,
        )

    def close(self) -> None:
        """Close shard file descriptors and release resident experts."""
        self.reset_to_cold()
        self.reader.close()

    def reset_to_cold(self) -> None:
        """Evict all resident streaming experts back to zero-weight placeholders."""
        import mlx.core as mx

        layers = self.model.model.layers
        for idx in self.streaming_layers:
            layers[idx].mlp = PlaceholderStreamingMLP(layer_idx=idx)
        gc.collect()
        mx.clear_cache()

    def has_resident_experts(self) -> bool:
        """Return True if all streaming layers currently hold a ``ResidentSparseMLP``."""
        layers = self.model.model.layers
        return all(isinstance(layers[idx].mlp, ResidentSparseMLP) for idx in self.streaming_layers)

    def resident_weight_bytes(self) -> int:
        """Return exact byte footprint of all currently resident model weights + router meta."""
        fp = inspect_model_footprint(self.model)
        meta_bytes = sum(int(v.nbytes) for v in self.router_centroids.values())
        return int(fp["weight_bytes"]) + meta_bytes

    def _compute_last_logits(self, h: Any) -> Any:
        """Project ONLY the final token ``h[:, -1:, :]`` to vocabulary logits.

        Prevents the MLX Prefill Logits Trap (260–600 MB wasted for full ``[1, L, V]``).
        """
        import mlx.core as mx

        inner = self.model.model
        h_last = inner.norm(h[:, -1:, :])
        if self.tie_word_embeddings:
            logits = inner.embed_tokens.as_linear(h_last)
        else:
            logits = self.model.lm_head(h_last)
        return mx.contiguous(logits)

    def _run_chunked_mlp(
        self,
        layer: Any,
        h: Any,
        mlp_fn: Any,
        chunk_size: int,
    ) -> Any:
        import mlx.core as mx

        seq_len = int(h.shape[1])
        if seq_len <= chunk_size:
            mlp_in = layer.post_attention_layernorm(h)
            out = h + mlp_fn(mlp_in)
            del mlp_in
            return out

        out_chunks: list[Any] = []
        for s in range(0, seq_len, chunk_size):
            e = min(s + chunk_size, seq_len)
            h_slice = h[:, s:e, :]
            mlp_in = layer.post_attention_layernorm(h_slice)
            chunk_out = h_slice + mlp_fn(mlp_in)
            mx.eval(chunk_out)
            out_chunks.append(chunk_out)
            del mlp_in, h_slice
        return mx.concatenate(out_chunks, axis=1)

    def _stream_single_layer_dense_and_select(
        self,
        idx: int,
        layer: Any,
        h: Any,
        token_weights_mx: Any,
        k_keep: int,
        cfg: StreamingConfig,
        *,
        prev_expert_scores: np.ndarray | None = None,
    ) -> tuple[Any, np.ndarray]:
        """Stream full layer ``idx`` from SSD, run 100% Dense SwiGLU, install Top-K MLP + ``alpha_l``, free full buffer."""
        import mlx.core as mx
        from mlx_lm.models.activations import swiglu

        full_tensors = self.reader.read_full_layer_mlx(idx)
        full_gate = make_quantized_linear_from_tensors(
            full_tensors["gate_w"],
            full_tensors["gate_s"],
            full_tensors["gate_b"],
            group_size=self.group_size,
            bits=self.bits,
        )
        full_up = make_quantized_linear_from_tensors(
            full_tensors["up_w"],
            full_tensors["up_s"],
            full_tensors["up_b"],
            group_size=self.group_size,
            bits=self.bits,
        )
        full_down = make_quantized_linear_from_tensors(
            full_tensors["down_w"],
            full_tensors["down_s"],
            full_tensors["down_b"],
            group_size=self.group_size,
            bits=self.bits,
        )

        seq_len = int(h.shape[1])
        chunk_size = int(cfg.prefill_chunk_size)
        centroids = self.router_centroids[idx]
        want_alpha = bool(cfg.enable_output_scale) and (k_keep < self.num_experts)
        sample_budget = int(cfg.alpha_sample_tokens)

        weighted_act_sq: Any = None
        sum_sims: Any = None
        max_sims: Any = None
        total_tok = 0
        mlp_in_sample: Any = None
        y_dense_sample: Any = None

        if seq_len <= chunk_size:
            mlp_in = layer.post_attention_layernorm(h)
            act = swiglu(full_gate(mlp_in), full_up(mlp_in))
            act_sq = act[0].astype(mx.float32) ** 2
            weighted_act_sq = mx.sum(act_sq * token_weights_mx[:, None], axis=0)
            sum_sims, max_sims, total_tok = _compute_router_scores_chunk_mlx(
                mlp_in, centroids
            )
            mlp_out = full_down(act)
            h_next = h + mlp_out
            if want_alpha:
                if seq_len <= sample_budget:
                    mlp_in_sample = mx.contiguous(mlp_in)
                    y_dense_sample = mx.contiguous(mlp_out)
                else:
                    # Include BOS pos 0 + trailing tokens (< 2 MB).
                    tail_n = max(1, sample_budget - 1)
                    mlp_in_sample = mx.contiguous(
                        mx.concatenate([mlp_in[:, :1, :], mlp_in[:, -tail_n:, :]], axis=1)
                    )
                    y_dense_sample = mx.contiguous(
                        mx.concatenate([mlp_out[:, :1, :], mlp_out[:, -tail_n:, :]], axis=1)
                    )
                mx.eval(h_next, weighted_act_sq, sum_sims, max_sims, mlp_in_sample, y_dense_sample)
            else:
                mx.eval(h_next, weighted_act_sq, sum_sims, max_sims)
            del mlp_in, act, act_sq, mlp_out
        else:
            out_chunks: list[Any] = []
            bos_in_sample: Any = None
            bos_out_sample: Any = None
            tail_in_sample: Any = None
            tail_out_sample: Any = None
            for s in range(0, seq_len, chunk_size):
                e = min(s + chunk_size, seq_len)
                h_slice = h[:, s:e, :]
                mlp_in = layer.post_attention_layernorm(h_slice)
                act = swiglu(full_gate(mlp_in), full_up(mlp_in))
                w_chunk = token_weights_mx[s:e]
                c_act_sq = mx.sum(
                    (act[0].astype(mx.float32) ** 2) * w_chunk[:, None], axis=0
                )
                weighted_act_sq = (
                    c_act_sq if weighted_act_sq is None else (weighted_act_sq + c_act_sq)
                )
                c_sum, c_max, c_n = _compute_router_scores_chunk_mlx(mlp_in, centroids)
                sum_sims = c_sum if sum_sims is None else (sum_sims + c_sum)
                max_sims = c_max if max_sims is None else mx.maximum(max_sims, c_max)
                total_tok += c_n

                mlp_out_c = full_down(act)
                chunk_out = h_slice + mlp_out_c
                if want_alpha:
                    if s == 0:
                        bos_in_sample = mx.contiguous(mlp_in[:, :1, :])
                        bos_out_sample = mx.contiguous(mlp_out_c[:, :1, :])
                    if e == seq_len:
                        tail_n = min(int(mlp_in.shape[1]), max(1, sample_budget - 1))
                        tail_in_sample = mx.contiguous(mlp_in[:, -tail_n:, :])
                        tail_out_sample = mx.contiguous(mlp_out_c[:, -tail_n:, :])
                mx.eval(chunk_out, weighted_act_sq, sum_sims, max_sims)
                out_chunks.append(chunk_out)
                del mlp_in, act, mlp_out_c, c_act_sq, c_sum, c_max, h_slice
            h_next = mx.concatenate(out_chunks, axis=1)
            del out_chunks
            if want_alpha and tail_in_sample is not None and tail_out_sample is not None:
                if bos_in_sample is not None and bos_out_sample is not None:
                    mlp_in_sample = mx.contiguous(
                        mx.concatenate([bos_in_sample, tail_in_sample], axis=1)
                    )
                    y_dense_sample = mx.contiguous(
                        mx.concatenate([bos_out_sample, tail_out_sample], axis=1)
                    )
                else:
                    mlp_in_sample = tail_in_sample
                    y_dense_sample = tail_out_sample
                mx.eval(mlp_in_sample, y_dense_sample)
            del bos_in_sample, bos_out_sample, tail_in_sample, tail_out_sample

        w_act_np = np.array(weighted_act_sq, dtype=np.float32, copy=True)
        router_scores_np = _finalize_router_scores_np(
            sum_sims, max_sims, total_tok, cfg.router_agg
        )
        prompt_expert_scores = score_experts_from_act_sq_np(
            w_act_np, self.down_col_norm_sq_np[idx], self.num_experts
        )
        blended_scores = blend_prompt_and_prior_scores_np(
            prompt_expert_scores,
            self.base_priors_np.get(idx),
            prompt_len=seq_len,
            min_prior_weight=cfg.min_prior_weight,
            short_prompt_prior_weight=cfg.short_prompt_prior_weight,
            short_prompt_tokens=cfg.short_prompt_tokens,
        )
        final_scores = blend_multiturn_expert_scores_np(
            blended_scores,
            prev_expert_scores,
            prev_decay=cfg.multiturn_prev_decay,
        )

        top_indices = np.argsort(-final_scores, kind="mergesort")[:k_keep]
        selected_ids = sorted(int(e) for e in top_indices.tolist())
        selected_scores = final_scores[np.asarray(selected_ids, dtype=np.int64)]
        selected_router_ema = router_scores_np[np.asarray(selected_ids, dtype=np.int64)]

        # Slice ONLY the Top-K experts directly from the in-flight full layer (zero 2nd SSD read).
        sparse_tensors = _slice_experts_from_full_tensors_mlx(
            full_tensors,
            selected_ids,
            num_experts=self.num_experts,
            expert_width=self.expert_width,
            bits=self.bits,
            group_size=self.group_size,
        )
        resident_mlp = _build_resident_mlp_from_tensors(
            sparse_tensors,
            resident_expert_ids=selected_ids,
            resident_scores=selected_scores,
            num_experts=self.num_experts,
            expert_width=self.expert_width,
            bits=self.bits,
            group_size=self.group_size,
            resident_router_ema=selected_router_ema,
            output_scale=1.0,
            all_expert_scores=final_scores,
        )

        # Online residual-projection scalar compensation (alpha_l): restores residual
        # stream energy lost by pruning 50-60% of micro-experts with zero extra VRAM.
        if want_alpha and mlp_in_sample is not None and y_dense_sample is not None:
            y_sparse_sample = resident_mlp(mlp_in_sample)
            mx.eval(y_sparse_sample)
            alpha_l = compute_output_scale_alpha_np(
                np.array(y_sparse_sample.astype(mx.float32), copy=False),
                np.array(y_dense_sample.astype(mx.float32), copy=False),
                min_alpha=cfg.min_alpha,
                max_alpha=cfg.max_alpha,
            )
            object.__setattr__(resident_mlp, "output_scale", float(alpha_l))
            del y_sparse_sample
        del mlp_in_sample, y_dense_sample

        layer.mlp = resident_mlp

        # Materialize h_next + compact resident MLP, then IMMEDIATELY drop the 80 MB full layer.
        mx.eval(h_next, resident_mlp.parameters())
        del (
            full_tensors,
            full_gate,
            full_up,
            full_down,
            sparse_tensors,
            weighted_act_sq,
            sum_sims,
            max_sims,
        )
        return h_next, final_scores

    def streaming_prefill(
        self,
        prompt_ids: Sequence[int],
        cache: list[Any] | None = None,
        *,
        config: StreamingConfig | None = None,
        kv_sparsity_config: Any | None = None,
    ) -> tuple[Any, list[Any], dict[str, Any]]:
        """Run layer-by-layer 100% Dense Streaming Prefill + Top-K Micro-Expert Residency.

        Optionally composes with ``kv_sparsity`` (``KVSparsityConfig``) so each
        layer immediately evicts its ``SparseKVCache`` right after Dense Attention
        and releases its full 4-bit FFN shard right after Dense SwiGLU — bounding
        BOTH weight VRAM and KV VRAM layer-by-layer simultaneously.
        """
        import contextlib
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask
        from mlx_lm.models.cache import make_prompt_cache

        cfg = config if config is not None else self.config
        cfg.validate()
        ids = [int(t) for t in prompt_ids]
        if not ids:
            raise ValueError("prompt_ids must be non-empty")

        self.reader.reset_io_stats()
        _reset_mlx_peak_memory()
        cold_active, _ = _get_mlx_memory_bytes()
        t0 = time.perf_counter()

        keep_counts = compute_layer_keep_counts_np(
            self.num_layers,
            self.num_experts,
            keep_ratio=cfg.keep_ratio,
            protect_first=self.protect_first,
            protect_last=self.protect_last,
            policy=cfg.policy,
            min_keep_experts=cfg.min_keep_experts,
        )

        use_kv_sparse = (
            kv_sparsity_config is not None
            and getattr(kv_sparsity_config, "mode", "full") != "full"
        )
        if cache is None:
            if use_kv_sparse:
                from kv_sparsity.engine import make_sparse_cache

                active_cache = make_sparse_cache(self.model, kv_sparsity_config)
            else:
                active_cache = make_prompt_cache(self.model)
        else:
            active_cache = cache

        existing_offset = (
            int(active_cache[0].offset)
            if active_cache and active_cache[0] is not None
            else 0
        )
        total_logical_len = existing_offset + len(ids)

        kv_ctx: Any = contextlib.nullcontext([])
        if use_kv_sparse:
            from kv_sparsity.cache import SparseKVCache
            from kv_sparsity.engine import attach_sparse_attention, resolve_layer_budgets

            sparse_indices = [
                i for i, c in enumerate(active_cache) if isinstance(c, SparseKVCache)
            ]
            budgets_list = resolve_layer_budgets(
                len(sparse_indices), total_logical_len, kv_sparsity_config
            )
            budgets_by_layer_idx = dict(zip(sparse_indices, budgets_list))
            kv_ctx = attach_sparse_attention(
                self.model, active_cache, budgets_by_layer_idx, kv_sparsity_config
            )

        token_weights_np = compute_token_weights_np(
            len(ids),
            bos_weight=cfg.bos_weight,
            tail_window=cfg.tail_window,
            tail_weight=cfg.tail_weight,
        )
        token_weights_mx = mx.array(token_weights_np, dtype=mx.float32)

        inner = self.model.model
        x = mx.array([ids], dtype=mx.int32)
        h = inner.embed_tokens(x)
        mx.eval(h)
        del x

        peak_active_bytes = cold_active
        total_resident_experts = 0

        with kv_ctx as kv_wrappers:
            for w in kv_wrappers:
                w.evict_armed = True
                w.use_chunk_obs = False

            for idx, (layer, c) in enumerate(zip(inner.layers, active_cache)):
                mask = create_attention_mask(h, c)
                attn_out = layer.self_attn(layer.input_layernorm(h), mask, c)
                h = h + attn_out
                del attn_out
                mx.eval(h)
                _eval_cache_entry(c)

                if idx in self.protected_set:
                    h = self._run_chunked_mlp(layer, h, layer.mlp, cfg.prefill_chunk_size)
                    mx.eval(h)
                else:
                    k_keep = int(keep_counts[idx])
                    h, _ = self._stream_single_layer_dense_and_select(
                        idx,
                        layer,
                        h,
                        token_weights_mx,
                        k_keep,
                        cfg,
                    )
                    total_resident_experts += k_keep
                    gc.collect()
                    mx.clear_cache()

                cur_active, _ = _get_mlx_memory_bytes()
                if cur_active > peak_active_bytes:
                    peak_active_bytes = cur_active

        # Slice final token BEFORE lm_head to prevent full-sequence [1, L, V] logits trap.
        last_logits = self._compute_last_logits(h)
        del h, token_weights_mx
        mx.eval(last_logits)
        gc.collect()
        mx.clear_cache()

        prefill_s = max(time.perf_counter() - t0, 1e-9)
        post_active, peak_uma = _get_mlx_memory_bytes()
        peak_active_bytes = max(peak_active_bytes, post_active)
        rss_bytes = get_process_rss_bytes()
        res_weight_bytes = self.resident_weight_bytes()
        io_stats = self.reader.get_io_stats()
        kv_bytes = _cache_nbytes(active_cache)
        peak_kv_bytes = _cache_peak_nbytes(active_cache)

        gb = float(1024**3)
        telemetry = {
            "prompt_tokens": len(ids),
            "prefill_s": prefill_s,
            "prefill_tok_s": float(len(ids)) / prefill_s,
            "cold_active_bytes": int(cold_active),
            "cold_active_gb": cold_active / gb,
            "peak_active_bytes": int(peak_active_bytes),
            "peak_active_gb": peak_active_bytes / gb,
            "post_prefill_active_bytes": int(post_active),
            "post_prefill_active_gb": post_active / gb,
            "peak_uma_bytes": int(peak_uma),
            "peak_uma_gb": peak_uma / gb,
            "rss_bytes": int(rss_bytes),
            "rss_gb": rss_bytes / gb,
            "resident_weight_bytes": int(res_weight_bytes),
            "resident_weight_gb": res_weight_bytes / gb,
            "io_read_bytes": int(io_stats["io_bytes_total"]),
            "io_read_mb": float(io_stats["io_mb_total"]),
            "io_calls": int(io_stats["io_calls_total"]),
            "io_time_s": float(io_stats["io_time_s_total"]),
            "keep_counts": keep_counts,
            "total_resident_experts": int(total_resident_experts),
            "total_swapped_experts": 0,
            "swapped_fraction": 0.0,
            "kv_bytes": int(kv_bytes),
            "peak_kv_bytes": int(peak_kv_bytes),
            "per_layer_swaps": {},
        }
        return last_logits, active_cache, telemetry

    def turn_prefill_with_hot_swap(
        self,
        new_token_ids: Sequence[int],
        cache: list[Any],
        *,
        config: StreamingConfig | None = None,
        kv_sparsity_config: Any | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Prefill a subsequent multi-turn input with centroid-routed surgical expert hot-swap.

        - Same-topic turn: 0 experts swapped, 0 SSD bytes read.
        - Topic-drift turn: reads ONLY newly awakened dormant experts via exact
          byte-range ``os.pread``, splices them into the compact ``ResidentSparseMLP``,
          and evicts the coldest residents while preserving exact resident count ``K_l``.
        - Optional ``config.force_full_stream_on_drift=True`` re-streams every
          streaming layer densely as an ablation reference.
        """
        import contextlib
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask

        cfg = config if config is not None else self.config
        cfg.validate()
        ids = [int(t) for t in new_token_ids]
        if not ids:
            raise ValueError("new_token_ids must be non-empty")

        if not self.has_resident_experts():
            last_logits, _, tel = self.streaming_prefill(
                ids, cache=cache, config=cfg, kv_sparsity_config=kv_sparsity_config
            )
            return last_logits, tel

        self.reader.reset_io_stats()
        _reset_mlx_peak_memory()
        start_active, _ = _get_mlx_memory_bytes()
        t0 = time.perf_counter()

        use_kv_sparse = (
            kv_sparsity_config is not None
            and getattr(kv_sparsity_config, "mode", "full") != "full"
        )
        existing_offset = int(cache[0].offset) if cache and cache[0] is not None else 0
        total_logical_len = existing_offset + len(ids)

        kv_ctx: Any = contextlib.nullcontext([])
        if use_kv_sparse:
            from kv_sparsity.cache import SparseKVCache
            from kv_sparsity.engine import attach_sparse_attention, resolve_layer_budgets

            sparse_indices = [
                i for i, c in enumerate(cache) if isinstance(c, SparseKVCache)
            ]
            budgets_list = resolve_layer_budgets(
                len(sparse_indices), total_logical_len, kv_sparsity_config
            )
            budgets_by_layer_idx = dict(zip(sparse_indices, budgets_list))
            kv_ctx = attach_sparse_attention(
                self.model, cache, budgets_by_layer_idx, kv_sparsity_config
            )

        use_dense_turn = should_use_dense_turn_prefill(
            len(ids),
            dense_turn_token_threshold=cfg.dense_turn_token_threshold,
            force_full_stream_on_drift=cfg.force_full_stream_on_drift,
        )
        token_weights_mx: Any = None
        if use_dense_turn:
            tw_np = compute_token_weights_np(
                len(ids),
                bos_weight=cfg.bos_weight,
                tail_window=cfg.tail_window,
                tail_weight=cfg.tail_weight,
            )
            token_weights_mx = mx.array(tw_np, dtype=mx.float32)

        inner = self.model.model
        x = mx.array([ids], dtype=mx.int32)
        h = inner.embed_tokens(x)
        mx.eval(h)
        del x

        peak_active_bytes = start_active
        total_swapped_experts = 0
        total_resident_experts = 0
        per_layer_swaps: dict[int, dict[str, Any]] = {}

        with kv_ctx as kv_wrappers:
            for w in kv_wrappers:
                w.evict_armed = True
                w.use_chunk_obs = False

            for idx, (layer, c) in enumerate(zip(inner.layers, cache)):
                mask = create_attention_mask(h, c)
                attn_out = layer.self_attn(layer.input_layernorm(h), mask, c)
                h = h + attn_out
                del attn_out
                mx.eval(h)
                _eval_cache_entry(c)

                if idx in self.protected_set:
                    h = self._run_chunked_mlp(layer, h, layer.mlp, cfg.prefill_chunk_size)
                    mx.eval(h)
                    continue

                old_mlp: ResidentSparseMLP = layer.mlp
                k_keep = old_mlp.num_resident
                total_resident_experts += k_keep

                # Bug Fix (Multi-Turn Prefill Amnesia / Graveyard Anti-Pattern 2):
                #   1. Problem fixed: Passing long new-knowledge turns (>= 64 tokens,
                #      such as a 365-token English archaeology passage on Turn 3) through
                #      the 50%-pruned ResidentSparseMLP corrupted newly encoded KV states,
                #      dropping Turn 2-5 recall from 100% to 0%.
                #   2. Resolution logic: When ``len(new_token_ids) >= dense_turn_token_threshold``
                #      (or ``force_full_stream_on_drift``), stream the full layer densely
                #      while appending cleanly to the existing KV cache, and blend new-turn
                #      expert scores with decayed previous-turn scores via ``max(new, 0.75*prev)``
                #      so both old-topic and new-topic experts co-exist under fixed K + fresh alpha_l.
                #   3. Caveat: Short follow-up turns (< dense_turn_token_threshold) still use
                #      zero-full-read centroid hot-swap while preserving ``output_scale``.
                if use_dense_turn:
                    prev_set = set(old_mlp.resident_expert_ids)
                    prev_all_scores = getattr(old_mlp, "all_expert_scores", None)
                    h, _ = self._stream_single_layer_dense_and_select(
                        idx,
                        layer,
                        h,
                        token_weights_mx,
                        k_keep,
                        cfg,
                        prev_expert_scores=prev_all_scores,
                    )
                    new_set = set(layer.mlp.resident_expert_ids)
                    swapped_now = len(new_set - prev_set)
                    total_swapped_experts += swapped_now
                    per_layer_swaps[idx] = {
                        "swapped": swapped_now,
                        "k_resident": k_keep,
                        "mode": "dense_stream_turn",
                        "output_scale": float(getattr(layer.mlp, "output_scale", 1.0)),
                    }
                    del old_mlp
                    gc.collect()
                    mx.clear_cache()
                else:
                    # Compute centroid router scores on short follow-up turn's MLP input.
                    centroids = self.router_centroids[idx]
                    seq_len = int(h.shape[1])
                    chunk_size = int(cfg.prefill_chunk_size)
                    sum_sims: Any = None
                    max_sims: Any = None
                    total_tok = 0

                    for s in range(0, seq_len, chunk_size):
                        e = min(s + chunk_size, seq_len)
                        mlp_in_c = layer.post_attention_layernorm(h[:, s:e, :])
                        c_sum, c_max, c_n = _compute_router_scores_chunk_mlx(
                            mlp_in_c, centroids
                        )
                        sum_sims = c_sum if sum_sims is None else (sum_sims + c_sum)
                        max_sims = c_max if max_sims is None else mx.maximum(max_sims, c_max)
                        total_tok += c_n
                        del mlp_in_c

                    router_scores_np = _finalize_router_scores_np(
                        sum_sims, max_sims, total_tok, cfg.router_agg
                    )
                    del sum_sims, max_sims

                    cur_ids = old_mlp.resident_expert_ids
                    cur_router = router_scores_np[np.asarray(cur_ids, dtype=np.int64)]
                    prev_ema = old_mlp.resident_router_ema
                    if prev_ema is not None and prev_ema.size == len(cur_ids):
                        res_scores_for_swap = np.maximum(
                            cur_router, float(cfg.router_ema_decay) * prev_ema
                        )
                    else:
                        res_scores_for_swap = cur_router

                    if cfg.enable_hot_swap:
                        new_ids, fetch_ids, evict_ids = plan_hot_swap_np(
                            cur_ids,
                            res_scores_for_swap,
                            router_scores_np,
                            drift_ratio=cfg.drift_ratio,
                            max_swap_frac=cfg.max_swap_frac,
                            min_swap_count=cfg.min_swap_count,
                        )
                    else:
                        new_ids, fetch_ids, evict_ids = cur_ids, [], []

                    if fetch_ids:
                        evict_set = set(evict_ids)
                        surviving_ids = [e for e in cur_ids if e not in evict_set]
                        fetched_tensors = self.reader.read_experts_mlx(idx, fetch_ids)
                        new_tensors = _splice_resident_with_fetched_mlx(
                            old_mlp,
                            surviving_ids,
                            fetch_ids,
                            fetched_tensors,
                            new_resident_ids=new_ids,
                        )
                        old_ema_map = {
                            eid: float(val)
                            for eid, val in zip(cur_ids, res_scores_for_swap.tolist())
                        }
                        new_ema = np.array(
                            [
                                old_ema_map[e] if e in old_ema_map else float(router_scores_np[e])
                                for e in new_ids
                            ],
                            dtype=np.float32,
                        )
                        new_mlp = _build_resident_mlp_from_tensors(
                            new_tensors,
                            resident_expert_ids=new_ids,
                            resident_scores=new_ema,
                            num_experts=self.num_experts,
                            expert_width=self.expert_width,
                            bits=self.bits,
                            group_size=self.group_size,
                            resident_router_ema=new_ema,
                            output_scale=float(getattr(old_mlp, "output_scale", 1.0)),
                            all_expert_scores=getattr(old_mlp, "all_expert_scores", None),
                        )
                        layer.mlp = new_mlp
                        mx.eval(new_mlp.parameters())
                        del old_mlp, fetched_tensors, new_tensors
                        mx.clear_cache()

                        total_swapped_experts += len(fetch_ids)
                        per_layer_swaps[idx] = {
                            "swapped": len(fetch_ids),
                            "k_resident": k_keep,
                            "fetch_ids": fetch_ids,
                            "evict_ids": evict_ids,
                            "mode": "hot_swap",
                        }
                    else:
                        object.__setattr__(
                            old_mlp,
                            "resident_router_ema",
                            np.asarray(res_scores_for_swap, dtype=np.float32).copy(),
                        )
                        per_layer_swaps[idx] = {
                            "swapped": 0,
                            "k_resident": k_keep,
                            "fetch_ids": [],
                            "evict_ids": [],
                            "mode": "resident_hit",
                        }

                    h = self._run_chunked_mlp(layer, h, layer.mlp, cfg.prefill_chunk_size)
                    mx.eval(h)

                cur_active, _ = _get_mlx_memory_bytes()
                if cur_active > peak_active_bytes:
                    peak_active_bytes = cur_active

        last_logits = self._compute_last_logits(h)
        del h
        if token_weights_mx is not None:
            del token_weights_mx
        mx.eval(last_logits)
        gc.collect()
        mx.clear_cache()

        prefill_s = max(time.perf_counter() - t0, 1e-9)
        post_active, peak_uma = _get_mlx_memory_bytes()
        peak_active_bytes = max(peak_active_bytes, post_active)
        rss_bytes = get_process_rss_bytes()
        res_weight_bytes = self.resident_weight_bytes()
        io_stats = self.reader.get_io_stats()
        kv_bytes = _cache_nbytes(cache)
        peak_kv_bytes = _cache_peak_nbytes(cache)

        gb = float(1024**3)
        telemetry = {
            "prompt_tokens": len(ids),
            "prefill_s": prefill_s,
            "prefill_tok_s": float(len(ids)) / prefill_s,
            "cold_active_bytes": int(self.cold_active_bytes),
            "cold_active_gb": self.cold_active_bytes / gb,
            "peak_active_bytes": int(peak_active_bytes),
            "peak_active_gb": peak_active_bytes / gb,
            "post_prefill_active_bytes": int(post_active),
            "post_prefill_active_gb": post_active / gb,
            "peak_uma_bytes": int(peak_uma),
            "peak_uma_gb": peak_uma / gb,
            "rss_bytes": int(rss_bytes),
            "rss_gb": rss_bytes / gb,
            "resident_weight_bytes": int(res_weight_bytes),
            "resident_weight_gb": res_weight_bytes / gb,
            "io_read_bytes": int(io_stats["io_bytes_total"]),
            "io_read_mb": float(io_stats["io_mb_total"]),
            "io_calls": int(io_stats["io_calls_total"]),
            "io_time_s": float(io_stats["io_time_s_total"]),
            "total_resident_experts": int(total_resident_experts),
            "total_swapped_experts": int(total_swapped_experts),
            "swapped_fraction": (
                float(total_swapped_experts) / float(total_resident_experts)
                if total_resident_experts > 0
                else 0.0
            ),
            "kv_bytes": int(kv_bytes),
            "peak_kv_bytes": int(peak_kv_bytes),
            "per_layer_swaps": per_layer_swaps,
        }
        return last_logits, telemetry

    def generate(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 128,
        cache: list[Any] | None = None,
        stop_token_ids: set[int] | None = None,
        enable_pld: bool = False,
        config: StreamingConfig | None = None,
        kv_sparsity_config: Any | None = None,
        history_ids_for_pld: Sequence[int] | None = None,
        return_state: bool = False,
    ) -> StreamingGenStats | tuple[StreamingGenStats, list[Any], list[int]]:
        """Run Streaming Prefill (or Multi-Turn Hot-Swap) followed by compact native 4-bit Decode."""
        import mlx.core as mx

        cfg = config if config is not None else self.config
        cfg.validate()
        if max_tokens < 0:
            raise ValueError(f"max_tokens must be >= 0, got {max_tokens}")
        ids = [int(t) for t in prompt_ids]
        if not ids:
            raise ValueError("prompt_ids must be non-empty")

        owns_cache = cache is None
        if cache is not None and self.has_resident_experts():
            active_cache = cache
            prefill_logits, pre_tel = self.turn_prefill_with_hot_swap(
                ids,
                active_cache,
                config=cfg,
                kv_sparsity_config=kv_sparsity_config,
            )
        else:
            prefill_logits, active_cache, pre_tel = self.streaming_prefill(
                ids,
                cache=cache,
                config=cfg,
                kv_sparsity_config=kv_sparsity_config,
            )

        effective_stops = _get_stop_token_ids(self.tokenizer, stop_token_ids)
        first_tok_arr = mx.argmax(prefill_logits[:, -1, :], axis=-1)
        mx.eval(first_tok_arr)
        first_id = int(first_tok_arr.item())
        del prefill_logits

        emitted: list[int] = []
        fed_tokens: list[int] = list(ids)
        total_draft_tokens = 0
        total_accepted_tokens = 0
        num_cycles = 0

        t_dec0 = time.perf_counter()
        if max_tokens > 0 and first_id not in effective_stops:
            emitted.append(first_id)

            if enable_pld:
                drafter = SuffixNgramDrafter(
                    min_ngram=cfg.pld_min_ngram,
                    max_ngram=cfg.pld_max_ngram,
                    max_draft_tokens=cfg.pld_max_draft_tokens,
                    adaptive_draft_len=True,
                    rejection_cooldown_steps=2,
                    index_generated=True,
                )
                pld_seed = (
                    [int(t) for t in history_ids_for_pld]
                    if history_ids_for_pld is not None
                    else ids
                )
                drafter.ingest(pld_seed, index=True)
                drafter.ingest_generated([first_id])

                cur_token = first_id
                cur_tok_arr = first_tok_arr

                while len(emitted) < max_tokens:
                    remaining = max_tokens - len(emitted)
                    k_budget = min(cfg.pld_max_draft_tokens, remaining - 1)
                    proposal = (
                        drafter.propose(k_budget)
                        if k_budget > 0
                        else NgramDraftProposal([], 0, None)
                    )
                    draft_tokens = proposal.draft_tokens
                    k_actual = len(draft_tokens)

                    if k_actual == 0:
                        step_logits = self.model(cur_tok_arr[:, None], cache=active_cache)
                        next_tok_arr = mx.argmax(step_logits[:, -1, :], axis=-1)
                        mx.eval(next_tok_arr)
                        fed_tokens.append(cur_token)
                        new_tokens = [int(next_tok_arr.item())]
                        num_accepted = 0
                        next_cur_arr: Any = next_tok_arr
                    else:
                        verify_seq = [cur_token, *draft_tokens]
                        verify_input = mx.array([verify_seq], dtype=mx.int32)
                        verify_logits = self.model(verify_input, cache=active_cache)
                        target_ids_arr = mx.argmax(verify_logits[0], axis=-1)
                        mx.eval(target_ids_arr)
                        target_ids = [int(x) for x in target_ids_arr.tolist()]
                        new_tokens, num_accepted = verify_greedy_token_ids(
                            draft_tokens, target_ids
                        )
                        post_trim = k_actual - num_accepted
                        if post_trim > 0:
                            for c in active_cache:
                                if c is not None:
                                    c.trim(post_trim)
                        fed_tokens.extend(verify_seq[: 1 + num_accepted])
                        next_cur_arr = None

                    drafter.observe_outcome(k_actual, num_accepted)
                    num_cycles += 1
                    total_draft_tokens += k_actual
                    total_accepted_tokens += num_accepted

                    accepted_emitted: list[int] = []
                    stopped = False
                    for tok in new_tokens:
                        if tok in effective_stops:
                            stopped = True
                            break
                        emitted.append(tok)
                        accepted_emitted.append(tok)
                        if len(emitted) >= max_tokens:
                            stopped = True
                            break
                    if stopped:
                        break

                    drafter.ingest_generated(accepted_emitted)
                    cur_token = new_tokens[-1]
                    cur_tok_arr = (
                        next_cur_arr
                        if next_cur_arr is not None
                        else mx.array([cur_token], dtype=mx.int32)
                    )
            else:
                next_tok = first_tok_arr
                cur_id = first_id
                while len(emitted) < max_tokens:
                    step_logits = self.model(next_tok[:, None], cache=active_cache)
                    next_tok = mx.argmax(step_logits[:, -1, :], axis=-1)
                    mx.eval(next_tok)
                    fed_tokens.append(cur_id)
                    num_cycles += 1
                    tok_id = int(next_tok.item())
                    if tok_id in effective_stops:
                        break
                    emitted.append(tok_id)
                    cur_id = tok_id

        decode_s = max(time.perf_counter() - t_dec0, 1e-9)
        _, peak_uma_end = _get_mlx_memory_bytes()
        end_kv_bytes = _cache_nbytes(active_cache)
        rss_bytes = get_process_rss_bytes()

        if owns_cache and not return_state:
            del active_cache
            mx.clear_cache()

        decode_tokens_measured = max(0, len(emitted) - 1)
        decode_tok_s = (
            float(decode_tokens_measured) / decode_s
            if decode_tokens_measured > 0
            else 0.0
        )

        stats = StreamingGenStats(
            prompt_tokens=len(ids),
            generated_tokens=len(emitted),
            text=_decode_tokens(self.tokenizer, emitted),
            emitted_token_ids=emitted,
            prefill_s=float(pre_tel["prefill_s"]),
            decode_s=decode_s,
            prefill_tok_s=float(pre_tel["prefill_tok_s"]),
            decode_tok_s=decode_tok_s,
            cold_active_bytes=int(pre_tel["cold_active_bytes"]),
            peak_active_bytes=int(pre_tel["peak_active_bytes"]),
            post_prefill_active_bytes=int(pre_tel["post_prefill_active_bytes"]),
            peak_uma_bytes=max(int(pre_tel["peak_uma_bytes"]), peak_uma_end),
            rss_bytes=max(int(pre_tel["rss_bytes"]), rss_bytes),
            resident_weight_bytes=int(pre_tel["resident_weight_bytes"]),
            io_read_bytes=int(pre_tel["io_read_bytes"]),
            io_calls=int(pre_tel["io_calls"]),
            io_time_s=float(pre_tel["io_time_s"]),
            total_swapped_experts=int(pre_tel["total_swapped_experts"]),
            total_resident_experts=int(pre_tel["total_resident_experts"]),
            swapped_fraction=float(pre_tel["swapped_fraction"]),
            pld_enabled=bool(enable_pld),
            pld_acceptance_rate=(
                float(total_accepted_tokens) / float(total_draft_tokens)
                if total_draft_tokens > 0
                else 0.0
            ),
            pld_mean_accepted=(
                float(total_accepted_tokens) / float(num_cycles) if num_cycles > 0 else 0.0
            ),
            kv_bytes=end_kv_bytes,
            peak_kv_bytes=int(pre_tel["peak_kv_bytes"]),
            per_layer_swaps=dict(pre_tel.get("per_layer_swaps", {})),
        )
        if return_state:
            return stats, active_cache, fed_tokens
        return stats

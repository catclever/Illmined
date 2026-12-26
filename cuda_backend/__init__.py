"""Lightweight PyTorch + CUDA Dual-Emptiness Backend (`cuda_backend/`).

Combines two orthogonal, training-free dynamic sparsity axes for NVIDIA CUDA
GPUs (and CPU / Apple MPS local testing):
  1. **Weight-Space Dynamic Emptiness (`streaming_mlp.py`)**:
     Cold-starts with only Attention, Norms, Embeddings, and protected boundary
     MLPs resident on GPU. Streaming middle layers' full FFN weights reside in
     either pinned Host CPU RAM (`offload_mode="pinned_cpu"`) or directly in
     HuggingFace ``*.safetensors`` shards on NVMe (`offload_mode="disk_safetensors"`).
     During Prefill (and substantial multi-turn segments >= 64 tokens), each
     layer executes 100% Dense SwiGLU, slices the top-K context-salient neurons
     (with online least-squares ``alpha_l`` residual-energy compensation), and
     immediately frees the full-layer GPU temporary buffer.
  2. **Memory-Space Dynamic Emptiness (`kv_cache.py`)**:
     ``TorchSparseKVCache`` decouples logical RoPE position (``offset``) from
     physical stored KV length (``size()``), performing zero-O(L^2) GQA
     observation-window scoring, 1D span pooling, BOS + recent pinning,
     Always-Score historical salience (``active_mean`` + ``max_decay=0.90``),
     and PyramidKV heterogeneous layer budgets.

All ``torch`` imports are strictly lazy/guarded so importing ``cuda_backend``
or inspecting configuration classes never fails in MLX-only environments.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

__all__ = [
    "is_torch_available",
    # KV Cache
    "TorchKVSparsityConfig",
    "TorchSparseKVCache",
    "make_torch_sparse_cache",
    "cache_nbytes",
    "cache_peak_nbytes",
    "pool_1d_torch",
    "compute_gqa_obs_scores_torch",
    "compute_gqa_causal_chunk_scores_torch",
    "normalize_salience_scores_torch",
    "blend_historical_scores_torch",
    "select_keep_indices_torch",
    # Streaming MLP
    "TorchWeightSparsityConfig",
    "recommended_keep_ratio",
    "SafetensorsShardIndex",
    "HostExpertStore",
    "ResidentSparseMLPTorch",
    "select_and_build_resident_mlp_torch",
    # Model & Sessions
    "TransformerArchConfig",
    "RMSNorm",
    "RotaryEmbedding",
    "DualAttention",
    "DenseSwiGLUMLP",
    "DualDecoderLayer",
    "DualEmptinessTorchModel",
    "MultiTurnTorchSession",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # kv_cache
    "TorchKVSparsityConfig": (".kv_cache", "TorchKVSparsityConfig"),
    "TorchSparseKVCache": (".kv_cache", "TorchSparseKVCache"),
    "make_torch_sparse_cache": (".kv_cache", "make_torch_sparse_cache"),
    "cache_nbytes": (".kv_cache", "cache_nbytes"),
    "cache_peak_nbytes": (".kv_cache", "cache_peak_nbytes"),
    "pool_1d_torch": (".kv_cache", "pool_1d_torch"),
    "compute_gqa_obs_scores_torch": (".kv_cache", "compute_gqa_obs_scores_torch"),
    "compute_gqa_causal_chunk_scores_torch": (
        ".kv_cache",
        "compute_gqa_causal_chunk_scores_torch",
    ),
    "normalize_salience_scores_torch": (".kv_cache", "normalize_salience_scores_torch"),
    "blend_historical_scores_torch": (".kv_cache", "blend_historical_scores_torch"),
    "select_keep_indices_torch": (".kv_cache", "select_keep_indices_torch"),
    # streaming_mlp
    "TorchWeightSparsityConfig": (".streaming_mlp", "TorchWeightSparsityConfig"),
    "recommended_keep_ratio": (".streaming_mlp", "recommended_keep_ratio"),
    "SafetensorsShardIndex": (".streaming_mlp", "SafetensorsShardIndex"),
    "HostExpertStore": (".streaming_mlp", "HostExpertStore"),
    "ResidentSparseMLPTorch": (".streaming_mlp", "ResidentSparseMLPTorch"),
    "select_and_build_resident_mlp_torch": (
        ".streaming_mlp",
        "select_and_build_resident_mlp_torch",
    ),
    # model
    "TransformerArchConfig": (".model", "TransformerArchConfig"),
    "RMSNorm": (".model", "RMSNorm"),
    "RotaryEmbedding": (".model", "RotaryEmbedding"),
    "DualAttention": (".model", "DualAttention"),
    "DenseSwiGLUMLP": (".model", "DenseSwiGLUMLP"),
    "DualDecoderLayer": (".model", "DualDecoderLayer"),
    "DualEmptinessTorchModel": (".model", "DualEmptinessTorchModel"),
    "MultiTurnTorchSession": (".model", "MultiTurnTorchSession"),
}


def is_torch_available() -> bool:
    """Return ``True`` if PyTorch is importable in the current environment."""
    return importlib.util.find_spec("torch") is not None


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name, package=__name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

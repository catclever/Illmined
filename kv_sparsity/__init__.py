"""Illmined Dynamic KV Cache Sparsity (`kv_sparsity`) — Memory-Space Dynamic Sparsity.

Training-free, zero-quantization, BOS-anchored dynamic KV cache eviction for
Apple Silicon MLX (PyramidKV & Uniform policies, Mode 1 post-prefill & multi-turn
eviction, Mode 2 chunked streaming eviction, and O(1) rollback-safe
``SafeRotatingKVCache``).
"""

from __future__ import annotations

from .cache import (
    SafeRotatingBufferStateNP,
    SafeRotatingKVCache,
    SparseKVBufferNP,
    SparseKVCache,
    create_causal_mask_np,
    safe_rotating_mask_spec,
    sparse_kv_mask_spec,
)
from .engine import (
    KVSparsityConfig,
    MultiTurnSparseSession,
    SparseAttnWrapper,
    SparseGenStats,
    attach_sparse_attention,
    cache_nbytes,
    cache_peak_nbytes,
    generate_with_sparse_kv,
    make_sparse_cache,
    plan_prefill_chunks,
    prefill_and_evict,
    resolve_layer_budgets,
)
from .scoring import (
    budgets_from_ratio_np,
    compute_gqa_obs_scores_mlx,
    compute_gqa_obs_scores_np,
    compute_layer_budgets_np,
    pool_1d_mlx,
    pool_1d_np,
    select_keep_indices_mlx,
    select_keep_indices_np,
)

__all__ = [
    "KVSparsityConfig",
    "MultiTurnSparseSession",
    "SafeRotatingBufferStateNP",
    "SafeRotatingKVCache",
    "SparseAttnWrapper",
    "SparseGenStats",
    "SparseKVBufferNP",
    "SparseKVCache",
    "attach_sparse_attention",
    "budgets_from_ratio_np",
    "cache_nbytes",
    "cache_peak_nbytes",
    "compute_gqa_obs_scores_mlx",
    "compute_gqa_obs_scores_np",
    "compute_layer_budgets_np",
    "create_causal_mask_np",
    "generate_with_sparse_kv",
    "make_sparse_cache",
    "plan_prefill_chunks",
    "pool_1d_mlx",
    "pool_1d_np",
    "prefill_and_evict",
    "resolve_layer_budgets",
    "safe_rotating_mask_spec",
    "select_keep_indices_mlx",
    "select_keep_indices_np",
    "sparse_kv_mask_spec",
]

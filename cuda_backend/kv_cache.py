"""PyTorch/CUDA Dynamic Sparse KV Cache and Zero-O(L^2) GQA Scoring Kernels.

Architectural invariants:
  1. Single Source of Truth: reuses ``compute_layer_budgets_np``,
     ``budgets_from_ratio_np``, and ``sample_chunk_obs_indices_np`` directly
     from ``kv_sparsity.scoring`` without duplicating scheduling math.
  2. Logical RoPE Position vs Physical Length Decoupling: ``TorchSparseKVCache``
     exposes ``offset`` (logical ``rope_offset``) separately from ``size()``
     (``_physical_len``). ``evict()`` compacts buffers into fresh contiguous
     tensors and NEVER modifies ``rope_offset``.
  3. Zero O(L^2) Attention Materialization: observation-window scoring chunks
     across KV heads in float32.
  4. Graveyard Anti-Pattern Protection:
     - Default ``mode="post_prefill"`` (never blind-evicts before reading the
       user query in single-turn NIAH/RAG).
     - Always-Score before budget + BOS-excluded ``active_mean`` normalization
       + ``max_decay=0.90`` historical salience blending so multi-turn factual
       anchors survive across long distractor turns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from kv_sparsity.scoring import (
    BlendMode,
    BudgetPolicy,
    NormMode,
    ObsAgg,
    PoolMode,
    budgets_from_ratio_np,
    compute_layer_budgets_np,
    sample_chunk_obs_indices_np,
)

KVMode = Literal["full", "post_prefill", "chunked_streaming"]


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for cuda_backend runtime operations. "
            "Install optional extra: `uv sync --extra cuda` or `pip install torch>=2.5.0`."
        ) from exc
    return torch


@dataclass
class TorchKVSparsityConfig:
    """Configuration for PyTorch/CUDA dynamic KV cache sparsity."""

    mode: KVMode = "post_prefill"
    policy: BudgetPolicy = "pyramid"
    budget: int | None = None
    keep_ratio: float | None = 0.20
    sink_size: int = 4
    recent_size: int = 64
    obs_window: int = 32
    chunk_obs_window: int = 64
    pool_kernel: int = 5
    pool_mode: PoolMode = "avg"
    obs_agg: ObsAgg = "mean"
    blend_mode: BlendMode = "max_decay"
    hist_decay: float = 0.90
    ema_alpha: float = 0.5
    norm_mode: NormMode = "active_mean"
    pyramid_beta: float = 20.0
    min_budget: int = 128
    kv_head_chunk: int = 2
    chunk_size: int = 2048

    def __post_init__(self) -> None:
        if self.mode not in ("full", "post_prefill", "chunked_streaming"):
            raise ValueError(
                f"Unsupported KV mode {self.mode!r}; expected 'full', "
                "'post_prefill', or 'chunked_streaming'"
            )
        if self.policy not in ("pyramid", "uniform"):
            raise ValueError(
                f"Unsupported policy {self.policy!r}; expected 'pyramid' or 'uniform'"
            )
        if self.keep_ratio is not None and not (0.0 < float(self.keep_ratio) <= 1.0):
            raise ValueError(f"keep_ratio must be in (0.0, 1.0], got {self.keep_ratio}")
        if self.budget is not None and int(self.budget) < 1:
            raise ValueError(f"budget must be >= 1, got {self.budget}")
        if self.sink_size < 0 or self.recent_size < 0:
            raise ValueError(
                f"sink_size ({self.sink_size}) and recent_size ({self.recent_size}) must be >= 0"
            )
        if self.obs_window < 1 or self.chunk_obs_window < 1:
            raise ValueError("obs_window and chunk_obs_window must be >= 1")
        if self.pool_kernel < 1:
            raise ValueError(f"pool_kernel must be >= 1, got {self.pool_kernel}")
        if self.pool_mode not in ("avg", "max"):
            raise ValueError(f"Unsupported pool_mode {self.pool_mode!r}")
        if self.obs_agg not in ("mean", "max", "sum"):
            raise ValueError(f"Unsupported obs_agg {self.obs_agg!r}")
        if self.blend_mode not in ("max_decay", "ema"):
            raise ValueError(f"Unsupported blend_mode {self.blend_mode!r}")
        if not (0.0 <= float(self.hist_decay) <= 1.0):
            raise ValueError(f"hist_decay must be in [0.0, 1.0], got {self.hist_decay}")
        if not (0.0 <= float(self.ema_alpha) <= 1.0):
            raise ValueError(f"ema_alpha must be in [0.0, 1.0], got {self.ema_alpha}")
        if self.norm_mode not in ("active_mean", "mean"):
            raise ValueError(f"Unsupported norm_mode {self.norm_mode!r}")
        if self.min_budget < 1:
            raise ValueError(f"min_budget must be >= 1, got {self.min_budget}")
        if self.kv_head_chunk < 1:
            raise ValueError(f"kv_head_chunk must be >= 1, got {self.kv_head_chunk}")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}")

    def resolve_layer_budgets(self, num_layers: int, seq_len: int) -> list[int]:
        """Compute per-layer token budgets reusing ``kv_sparsity.scoring``."""
        if num_layers <= 0:
            return []
        if self.mode == "full":
            return [max(int(seq_len), 1)] * int(num_layers)

        floor_budget = max(
            int(self.min_budget), int(self.sink_size) + int(self.recent_size) + 1
        )
        if self.keep_ratio is not None and self.budget is None:
            return budgets_from_ratio_np(
                num_layers=int(num_layers),
                seq_len=int(seq_len),
                keep_ratio=float(self.keep_ratio),
                policy=self.policy,
                pyramid_beta=self.pyramid_beta,
                min_budget=self.min_budget,
                sink_size=self.sink_size,
                recent_size=self.recent_size,
            )

        if self.budget is not None and self.keep_ratio is not None and seq_len > 0:
            ratio_mean = int(round(float(seq_len) * float(self.keep_ratio)))
            mean_budget = max(floor_budget, min(int(self.budget), ratio_mean))
        elif self.budget is not None:
            mean_budget = max(floor_budget, int(self.budget))
        else:
            mean_budget = max(floor_budget, 1024)

        return compute_layer_budgets_np(
            num_layers=int(num_layers),
            mean_budget=mean_budget,
            policy=self.policy,
            pyramid_beta=self.pyramid_beta,
            min_budget=self.min_budget,
            sink_size=self.sink_size,
            recent_size=self.recent_size,
        )


class TorchSparseKVCache:
    """PyTorch dynamic sparse KV cache decoupling logical RoPE offset from physical length.

    Layout matches standard GQA attention tensors: ``[B, H_kv, S, D]``.
    """

    step: int = 256

    def __init__(self, step: int = 256) -> None:
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}")
        self.step = int(step)
        self.keys: Any = None
        self.values: Any = None
        self._rope_offset: int = 0
        self._physical_len: int = 0
        self.ema_scores: Any = None
        self.eviction_count: int = 0
        self.total_evicted_tokens: int = 0
        self.peak_physical_len: int = 0
        self.peak_nbytes: int = 0

    @property
    def offset(self) -> int:
        """Logical RoPE token offset (NEVER decremented by ``evict()``)."""
        return self._rope_offset

    @offset.setter
    def offset(self, value: int) -> None:
        self._rope_offset = int(value)

    @property
    def rope_offset(self) -> int:
        return self._rope_offset

    @property
    def physical_len(self) -> int:
        return self._physical_len

    def size(self) -> int:
        """Physical number of retained KV slots currently stored in memory."""
        return self._physical_len

    def empty(self) -> bool:
        return self.keys is None or self._physical_len == 0

    @property
    def nbytes(self) -> int:
        """Total allocated bytes for active ``keys`` and ``values`` buffers."""
        if self.keys is None or self.values is None:
            return 0
        return int(
            self.keys.numel() * self.keys.element_size()
            + self.values.numel() * self.values.element_size()
        )

    def update_and_fetch(self, keys: Any, values: Any) -> tuple[Any, Any]:
        """Append ``keys, values`` (``[B, H_kv, S, D]``) and return active slices."""
        torch = _require_torch()

        if keys.ndim != 4 or values.ndim != 4:
            raise ValueError(
                f"keys and values must be 4D [B, H_kv, S, D], got {tuple(keys.shape)} and {tuple(values.shape)}"
            )
        prev = self._physical_len
        num_steps = int(keys.shape[2])

        if self.keys is None or (prev + num_steps) > int(self.keys.shape[2]):
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = int(values.shape[3])
            grow_steps = ((self.step + num_steps - 1) // self.step) * self.step
            new_cap = prev + grow_steps
            new_k = torch.empty(
                (B, n_kv_heads, new_cap, k_head_dim),
                dtype=keys.dtype,
                device=keys.device,
            )
            new_v = torch.empty(
                (B, n_kv_heads, new_cap, v_head_dim),
                dtype=values.dtype,
                device=values.device,
            )
            if self.keys is not None and self.values is not None and prev > 0:
                new_k[:, :, :prev, :].copy_(self.keys[:, :, :prev, :])
                new_v[:, :, :prev, :].copy_(self.values[:, :, :prev, :])
            self.keys = new_k
            self.values = new_v

        new_len = prev + num_steps
        self.keys[:, :, prev:new_len, :].copy_(keys)
        self.values[:, :, prev:new_len, :].copy_(values)
        self._physical_len = new_len
        self._rope_offset += num_steps

        if self.ema_scores is not None:
            B, H_kv = int(keys.shape[0]), int(keys.shape[1])
            pad = torch.zeros(
                (B, H_kv, num_steps),
                dtype=torch.float32,
                device=self.ema_scores.device,
            )
            self.ema_scores = torch.cat([self.ema_scores, pad], dim=-1)

        if self._physical_len > self.peak_physical_len:
            self.peak_physical_len = self._physical_len
        cur_bytes = self.nbytes
        if cur_bytes > self.peak_nbytes:
            self.peak_nbytes = cur_bytes

        return (
            self.keys[:, :, : self._physical_len, :],
            self.values[:, :, : self._physical_len, :],
        )

    def evict(
        self,
        keep_indices: Any,
        kept_scores: Any | None = None,
    ) -> int:
        """Compact KV buffers to ``keep_indices`` into fresh contiguous tensors.

        NEVER modifies ``self._rope_offset`` so future RoPE positions remain
        strictly continuous. Drops references to the old oversized buffers so
        PyTorch/CUDA allocators immediately reclaim freed memory.
        """
        torch = _require_torch()

        if self.keys is None or self.values is None or self._physical_len == 0:
            return 0

        device = self.keys.device
        if isinstance(keep_indices, np.ndarray):
            idx = torch.from_numpy(keep_indices).to(device=device, dtype=torch.long)
        elif torch.is_tensor(keep_indices):
            idx = keep_indices.to(device=device, dtype=torch.long)
        else:
            idx = torch.tensor(keep_indices, dtype=torch.long, device=device)

        prev_len = self._physical_len
        cur_k = self.keys[:, :, :prev_len, :]
        cur_v = self.values[:, :, :prev_len, :]

        if idx.ndim == 1:
            new_k = cur_k.index_select(2, idx).contiguous()
            new_v = cur_v.index_select(2, idx).contiguous()
        elif idx.ndim == 3:
            k_dim = int(cur_k.shape[3])
            v_dim = int(cur_v.shape[3])
            idx_k = idx.unsqueeze(-1).expand(-1, -1, -1, k_dim)
            idx_v = idx.unsqueeze(-1).expand(-1, -1, -1, v_dim)
            new_k = torch.gather(cur_k, dim=2, index=idx_k).contiguous()
            new_v = torch.gather(cur_v, dim=2, index=idx_v).contiguous()
        else:
            raise ValueError(
                f"keep_indices must be 1D [K] or 3D [B, H_kv, K], got shape {tuple(idx.shape)}"
            )

        if kept_scores is not None:
            if isinstance(kept_scores, np.ndarray):
                self.ema_scores = (
                    torch.from_numpy(kept_scores)
                    .to(device=device, dtype=torch.float32)
                    .contiguous()
                )
            else:
                self.ema_scores = kept_scores.to(
                    device=device, dtype=torch.float32
                ).contiguous()
        elif self.ema_scores is not None:
            if idx.ndim == 1:
                self.ema_scores = self.ema_scores.index_select(-1, idx).contiguous()
            else:
                self.ema_scores = torch.gather(
                    self.ema_scores, dim=-1, index=idx
                ).contiguous()

        # Drop old oversized buffer references explicitly.
        self.keys = new_k
        self.values = new_v
        self._physical_len = int(new_k.shape[2])

        evicted = max(0, prev_len - self._physical_len)
        self.eviction_count += 1
        self.total_evicted_tokens += evicted
        return evicted

    def trim(self, n: int) -> int:
        """Roll back trailing ``n`` tokens cleanly (both logical offset & physical len)."""
        n_req = max(0, int(n))
        n_trim = min(n_req, self._physical_len)
        if n_trim == 0:
            return 0
        self._physical_len -= n_trim
        self._rope_offset = max(0, self._rope_offset - n_trim)
        if self.ema_scores is not None:
            self.ema_scores = self.ema_scores[..., : self._physical_len].contiguous()
        return n_trim


def make_torch_sparse_cache(
    num_layers: int,
    step: int = 256,
) -> list[TorchSparseKVCache]:
    """Create a per-layer list of ``TorchSparseKVCache`` instances."""
    return [TorchSparseKVCache(step=step) for _ in range(int(num_layers))]


def cache_nbytes(cache: Sequence[TorchSparseKVCache | None]) -> int:
    """Return total currently allocated KV bytes across all layers."""
    return sum(int(c.nbytes) for c in cache if c is not None)


def cache_peak_nbytes(cache: Sequence[TorchSparseKVCache | None]) -> int:
    """Return sum of per-layer peak allocated KV bytes."""
    return sum(int(c.peak_nbytes) for c in cache if c is not None)


# ---------------------------------------------------------------------------
# PyTorch GQA Observation-Window Scoring, Pooling & Selection Kernels
# ---------------------------------------------------------------------------


def pool_1d_torch(
    scores: Any,
    kernel_size: int = 5,
    mode: PoolMode = "avg",
) -> Any:
    """Same-length 1D avg/max pooling with edge (replicate) padding.

    Matches ``kv_sparsity.scoring.pool_1d_np`` to float32 precision (<1e-6).
    """
    torch = _require_torch()
    import torch.nn.functional as F

    if mode not in ("avg", "max"):
        raise ValueError(f"Unsupported pool mode {mode!r}; expected 'avg' or 'max'")
    if kernel_size < 1:
        raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")

    arr = scores.to(dtype=torch.float32)
    if arr.ndim == 0:
        raise ValueError("scores must have at least 1 dimension")
    length = int(arr.shape[-1])
    if kernel_size == 1 or length <= 1:
        return arr.clone()

    pad_left = (int(kernel_size) - 1) // 2
    pad_right = int(kernel_size) - 1 - pad_left

    orig_shape = arr.shape
    flat = arr.reshape(-1, 1, length)
    padded = F.pad(flat, (pad_left, pad_right), mode="replicate")
    if mode == "avg":
        pooled = F.avg_pool1d(padded, kernel_size=int(kernel_size), stride=1)
    else:
        pooled = F.max_pool1d(padded, kernel_size=int(kernel_size), stride=1)
    return pooled.reshape(orig_shape)


def compute_gqa_obs_scores_torch(
    q_obs: Any,
    k_prefix: Any,
    scale: float,
    *,
    pool_kernel: int = 5,
    pool_mode: PoolMode = "avg",
    obs_agg: ObsAgg = "mean",
    kv_head_chunk: int = 2,
) -> Any:
    """Memory-light PyTorch GQA observation-window scoring (chunked across KV heads).

    Matches ``kv_sparsity.scoring.compute_gqa_obs_scores_np`` to <1e-5.
    """
    torch = _require_torch()

    if obs_agg not in ("mean", "max", "sum"):
        raise ValueError(
            f"Unsupported obs_agg {obs_agg!r}; expected 'mean', 'max', or 'sum'"
        )
    if q_obs.ndim != 4 or k_prefix.ndim != 4:
        raise ValueError(
            f"q_obs and k_prefix must be 4D, got {tuple(q_obs.shape)} and {tuple(k_prefix.shape)}"
        )

    B, H_q, W_obs, D_q = q_obs.shape
    B_k, H_kv, L_prefix, D_k = k_prefix.shape
    if B != B_k or D_q != D_k:
        raise ValueError(
            f"Shape mismatch: q_obs={tuple(q_obs.shape)}, k_prefix={tuple(k_prefix.shape)}"
        )
    if H_kv <= 0 or H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")

    if L_prefix == 0 or W_obs == 0:
        return torch.zeros(
            (B, H_kv, L_prefix), dtype=torch.float32, device=q_obs.device
        )

    n_rep = H_q // H_kv
    q_grouped = q_obs.reshape(B, H_kv, n_rep, W_obs, D_q)
    step = max(1, int(kv_head_chunk))

    group_scores = []
    for h0 in range(0, H_kv, step):
        h1 = min(H_kv, h0 + step)
        q_sub = q_grouped[:, h0:h1, :, :, :].to(dtype=torch.float32)
        k_sub = k_prefix[:, h0:h1, :, :].to(dtype=torch.float32).unsqueeze(2)
        logits = torch.matmul(q_sub, k_sub.transpose(-1, -2)) * float(scale)
        probs = torch.softmax(logits, dim=-1)
        if obs_agg == "mean":
            sc_sub = probs.mean(dim=(2, 3))
        elif obs_agg == "max":
            sc_sub = probs.amax(dim=(2, 3))
        else:
            sc_sub = probs.sum(dim=(2, 3))
        group_scores.append(sc_sub)

    scores = (
        group_scores[0]
        if len(group_scores) == 1
        else torch.cat(group_scores, dim=1)
    )
    if pool_kernel > 1 and L_prefix > 1:
        scores = pool_1d_torch(scores, kernel_size=pool_kernel, mode=pool_mode)
    return scores.to(dtype=torch.float32)


def compute_gqa_causal_chunk_scores_torch(
    q_chunk: Any,
    k_all: Any,
    scale: float,
    *,
    chunk_start: int,
    chunk_obs_window: int = 64,
    pool_kernel: int = 1,
    pool_mode: PoolMode = "avg",
    query_agg: Literal["max", "mean"] = "max",
    kv_head_chunk: int = 2,
) -> Any:
    """Stride-sampled unbiased causal chunk scoring matching ``compute_gqa_causal_chunk_scores_np``."""
    torch = _require_torch()

    if query_agg not in ("max", "mean"):
        raise ValueError(
            f"Unsupported query_agg {query_agg!r}; expected 'max' or 'mean'"
        )
    if q_chunk.ndim != 4 or k_all.ndim != 4:
        raise ValueError(
            f"q_chunk and k_all must be 4D, got {tuple(q_chunk.shape)} and {tuple(k_all.shape)}"
        )

    B, H_q, L_chunk, D_q = q_chunk.shape
    B_k, H_kv, L_keys, D_k = k_all.shape
    if B != B_k or D_q != D_k:
        raise ValueError(
            f"Shape mismatch: q_chunk={tuple(q_chunk.shape)}, k_all={tuple(k_all.shape)}"
        )
    if H_kv <= 0 or H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    if L_chunk == 0 or L_keys == 0:
        return torch.zeros(
            (B, H_kv, L_keys), dtype=torch.float32, device=q_chunk.device
        )

    device = q_chunk.device
    rel_idx_np = sample_chunk_obs_indices_np(int(L_chunk), int(chunk_obs_window))
    rel_idx = torch.from_numpy(rel_idx_np).to(device=device, dtype=torch.long)
    q_obs = q_chunk.index_select(2, rel_idx)  # [B, H_q, W, D]
    W = int(rel_idx_np.size)

    q_pos_np = np.int32(chunk_start) + rel_idx_np
    k_pos_np = np.arange(int(L_keys), dtype=np.int32)
    causal_mask_np = k_pos_np[None, :] <= q_pos_np[:, None]  # [W, L_keys]
    vis_len_np = np.maximum(causal_mask_np.sum(axis=-1), 1).astype(np.float32)
    key_cover_np = np.maximum(causal_mask_np.sum(axis=0), 1).astype(np.float32)

    causal_mask = (
        torch.from_numpy(causal_mask_np)
        .to(device=device, dtype=torch.bool)[None, None, None, :, :]
    )
    vis_len = (
        torch.from_numpy(vis_len_np)
        .to(device=device, dtype=torch.float32)[None, None, None, :, None]
    )
    inv_key_cover = (
        torch.from_numpy((1.0 / key_cover_np).astype(np.float32))
        .to(device=device, dtype=torch.float32)[None, None, :]
    )
    neg_inf_val = torch.tensor(-1e9, dtype=torch.float32, device=device)
    zero_val = torch.tensor(0.0, dtype=torch.float32, device=device)

    n_rep = H_q // H_kv
    q_grouped = q_obs.reshape(B, H_kv, n_rep, W, D_q)
    step = max(1, int(kv_head_chunk))

    group_scores = []
    for h0 in range(0, H_kv, step):
        h1 = min(H_kv, h0 + step)
        q_sub = q_grouped[:, h0:h1, :, :, :].to(dtype=torch.float32)
        k_sub = k_all[:, h0:h1, :, :].to(dtype=torch.float32).unsqueeze(2)
        logits = torch.matmul(q_sub, k_sub.transpose(-1, -2)) * float(scale)
        logits = torch.where(causal_mask, logits, neg_inf_val)
        probs = torch.softmax(logits, dim=-1)
        probs = torch.where(causal_mask, probs, zero_val)
        probs = probs / torch.clamp(probs.sum(dim=-1, keepdim=True), min=1e-12)
        lifted = probs * vis_len
        per_query = lifted.mean(dim=2)  # [B, c, W, L_keys]
        if query_agg == "max":
            sc_sub = per_query.amax(dim=2)
        else:
            sc_sub = per_query.sum(dim=2) * inv_key_cover
        group_scores.append(sc_sub)

    scores = (
        group_scores[0]
        if len(group_scores) == 1
        else torch.cat(group_scores, dim=1)
    )
    if pool_kernel > 1 and L_keys > 1:
        scores = pool_1d_torch(scores, kernel_size=pool_kernel, mode=pool_mode)
    return scores.to(dtype=torch.float32)


def normalize_salience_scores_torch(
    scores: Any,
    *,
    sink_size: int = 4,
    active_end: int | None = None,
    norm_mode: NormMode = "active_mean",
) -> Any:
    """BOS-excluded salience normalization matching ``normalize_salience_scores_np``."""
    torch = _require_torch()

    if norm_mode not in ("active_mean", "mean"):
        raise ValueError(f"Unsupported norm_mode {norm_mode!r}")
    sc = scores.to(dtype=torch.float32)
    if sc.ndim != 3:
        raise ValueError(f"scores must be 3D [B, H_kv, L], got {tuple(sc.shape)}")
    L = int(sc.shape[2])
    if L == 0:
        return sc.clone()

    end = L if active_end is None else min(L, max(0, int(active_end)))
    start = min(max(0, int(sink_size)), end)
    mid = sc[:, :, start:end] if end > start else sc

    if norm_mode == "active_mean":
        sum_s = mid.sum(dim=-1, keepdim=True)
        sum_s2 = (mid * mid).sum(dim=-1, keepdim=True)
        denom = sum_s2 / (sum_s + 1e-8)
    else:
        denom = mid.mean(dim=-1, keepdim=True)
    return sc / (denom + 1e-8)


def blend_historical_scores_torch(
    scores: Any,
    total_len: int,
    *,
    sink_size: int = 4,
    recent_size: int = 64,
    ema_scores: Any | None = None,
    ema_alpha: float = 0.5,
    blend_mode: BlendMode = "max_decay",
    hist_decay: float = 0.90,
    norm_mode: NormMode = "active_mean",
) -> Any:
    """Blend current salience with historical cache scores matching ``blend_historical_scores_np``."""
    torch = _require_torch()

    if blend_mode not in ("max_decay", "ema"):
        raise ValueError(
            f"Unsupported blend_mode {blend_mode!r}; expected 'max_decay' or 'ema'"
        )
    if not (0.0 <= float(ema_alpha) <= 1.0):
        raise ValueError(f"ema_alpha must be in [0.0, 1.0], got {ema_alpha}")
    if not (0.0 <= float(hist_decay) <= 1.0):
        raise ValueError(f"hist_decay must be in [0.0, 1.0], got {hist_decay}")

    sc = scores.to(dtype=torch.float32)
    if sc.ndim != 3:
        raise ValueError(f"scores must be 3D [B, H_kv, L], got {tuple(sc.shape)}")
    B, H_kv, score_len = sc.shape
    device = sc.device

    eff_recent = min(int(recent_size), int(total_len))
    prefix_len = int(total_len) - eff_recent
    if score_len not in (prefix_len, int(total_len)):
        raise ValueError(
            f"scores last dim ({score_len}) must equal prefix_len ({prefix_len}) "
            f"or total_len ({total_len})"
        )

    full_cur = torch.zeros(
        (B, H_kv, int(total_len)), dtype=torch.float32, device=device
    )
    if score_len > 0:
        if blend_mode == "max_decay":
            sc_norm = normalize_salience_scores_torch(
                sc,
                sink_size=sink_size,
                active_end=score_len,
                norm_mode=norm_mode,
            )
            full_cur[:, :, :score_len] = sc_norm
        else:
            full_cur[:, :, :score_len] = sc

    if ema_scores is None:
        return full_cur

    ema = ema_scores.to(device=device, dtype=torch.float32)
    if ema.ndim != 3 or ema.shape[:2] != (B, H_kv):
        raise ValueError(
            f"ema_scores shape {tuple(ema.shape)} incompatible with scores shape {tuple(sc.shape)}"
        )
    ema_len = int(ema.shape[2])
    if ema_len not in (prefix_len, int(total_len)):
        raise ValueError(
            f"ema_scores last dim ({ema_len}) must equal prefix_len ({prefix_len}) "
            f"or total_len ({total_len})"
        )
    full_ema = torch.zeros(
        (B, H_kv, int(total_len)), dtype=torch.float32, device=device
    )
    if ema_len > 0:
        full_ema[:, :, :ema_len] = ema

    if blend_mode == "max_decay":
        return torch.maximum(full_cur, float(hist_decay) * full_ema)

    if ema_alpha >= 1.0:
        return full_cur

    has_prev = full_ema > 0.0
    has_cur = torch.zeros(
        (B, H_kv, int(total_len)), dtype=torch.bool, device=device
    )
    if score_len > 0:
        has_cur[:, :, :score_len] = True
    return torch.where(
        has_prev & has_cur,
        float(ema_alpha) * full_cur + float(1.0 - ema_alpha) * full_ema,
        torch.where(has_cur, full_cur, full_ema),
    )


def select_keep_indices_torch(
    scores: Any,
    total_len: int,
    budget: int,
    *,
    sink_size: int = 4,
    recent_size: int = 64,
    pool_kernel: int = 5,
    pool_mode: PoolMode = "avg",
    ema_scores: Any | None = None,
    ema_alpha: float = 0.5,
    blend_mode: BlendMode = "max_decay",
    hist_decay: float = 0.90,
    norm_mode: NormMode = "active_mean",
) -> tuple[Any, Any]:
    """Select strictly ascending per-KV-head token indices under ``budget``.

    Matches ``kv_sparsity.scoring.select_keep_indices_np``:
      - BOS-excluded ``active_mean`` normalization + ``max_decay`` blending
      - Unconditional BOS ``[0:sink_size]`` & recent ``[-recent_size:]`` pinning
      - Independent per-KV-head Top-K sorted strictly ascending

    Returns:
        ``(keep_indices, kept_scores)`` where ``keep_indices`` is ``int64``
        ``[B, H_kv, K_keep]`` and ``kept_scores`` is ``float32`` ``[B, H_kv, K_keep]``.
    """
    torch = _require_torch()

    total_len = int(total_len)
    budget = int(budget)
    if total_len < 0:
        raise ValueError(f"total_len must be >= 0, got {total_len}")
    if budget < 0:
        raise ValueError(f"budget must be >= 0, got {budget}")
    if sink_size < 0 or recent_size < 0:
        raise ValueError(
            f"sink_size ({sink_size}) and recent_size ({recent_size}) must be >= 0"
        )

    full_blended = blend_historical_scores_torch(
        scores,
        total_len=total_len,
        sink_size=sink_size,
        recent_size=recent_size,
        ema_scores=ema_scores,
        ema_alpha=ema_alpha,
        blend_mode=blend_mode,
        hist_decay=hist_decay,
        norm_mode=norm_mode,
    )
    B, H_kv, _ = full_blended.shape
    device = full_blended.device
    eff_recent = min(int(recent_size), total_len)
    prefix_len = total_len - eff_recent

    if total_len <= budget:
        base_idx = torch.arange(total_len, dtype=torch.long, device=device)
        keep_indices = base_idx[None, None, :].expand(B, H_kv, total_len).contiguous()
        return keep_indices, full_blended.contiguous()

    eff_sink = min(int(sink_size), prefix_len)
    if eff_sink + eff_recent > budget:
        raise ValueError(
            f"budget ({budget}) is smaller than pinned sink_size ({eff_sink}) "
            f"+ recent_size ({eff_recent}) = {eff_sink + eff_recent}"
        )

    k_heavy = budget - eff_sink - eff_recent
    mid_start = eff_sink
    mid_end = prefix_len
    mid_len = mid_end - mid_start

    parts = []
    if eff_sink > 0:
        sink_idx = (
            torch.arange(eff_sink, dtype=torch.long, device=device)[None, None, :]
            .expand(B, H_kv, eff_sink)
            .contiguous()
        )
        parts.append(sink_idx)

    if k_heavy > 0 and mid_len > 0:
        mid_raw = full_blended[:, :, mid_start:mid_end]
        if pool_kernel > 1 and mid_len > 1:
            sel_scores = pool_1d_torch(mid_raw, kernel_size=pool_kernel, mode=pool_mode)
        else:
            sel_scores = mid_raw

        k_take = min(k_heavy, mid_len)
        if k_take == mid_len:
            heavy_rel = (
                torch.arange(mid_len, dtype=torch.long, device=device)[None, None, :]
                .expand(B, H_kv, mid_len)
                .contiguous()
            )
        else:
            topk_idx = torch.topk(
                sel_scores, k=k_take, dim=-1, largest=True, sorted=False
            ).indices
            heavy_rel = torch.sort(topk_idx, dim=-1).values
        parts.append(heavy_rel + mid_start)

    if eff_recent > 0:
        recent_idx = (
            torch.arange(
                total_len - eff_recent, total_len, dtype=torch.long, device=device
            )[None, None, :]
            .expand(B, H_kv, eff_recent)
            .contiguous()
        )
        parts.append(recent_idx)

    keep_indices = (
        torch.cat(parts, dim=-1)
        if parts
        else torch.empty((B, H_kv, 0), dtype=torch.long, device=device)
    )
    kept_scores = torch.gather(full_blended, dim=-1, index=keep_indices).contiguous()
    return keep_indices, kept_scores


def update_salience_and_maybe_evict_torch(
    queries: Any,
    keys_full: Any,
    cache: TorchSparseKVCache,
    *,
    budget: int,
    scale: float,
    config: TorchKVSparsityConfig,
    use_chunk_obs: bool = False,
) -> int:
    """Update historical salience (Always-Score) and evict ``cache`` if over ``budget``.

    Strictly enforces Graveyard Anti-Patterns 1 & 2:
      - Always-Score before hitting budget so early multi-turn / early-chunk
        factual anchors are never wiped out by later distractor turns.
      - Uses question-focused trailing ``obs_window`` in ``post_prefill`` mode
        and stride-sampled causal scoring in ``chunked_streaming`` mode.
    """
    total_len = cache.physical_len
    chunk_len = int(queries.shape[2])
    chunk_start = max(0, total_len - chunk_len)

    if total_len <= int(budget):
        if total_len > int(config.sink_size) and chunk_len > 0:
            raw_scores = compute_gqa_causal_chunk_scores_torch(
                queries,
                keys_full,
                scale=float(scale),
                chunk_start=chunk_start,
                chunk_obs_window=config.chunk_obs_window,
                pool_kernel=1,
                kv_head_chunk=config.kv_head_chunk,
            )
            blended = blend_historical_scores_torch(
                raw_scores,
                total_len=total_len,
                sink_size=config.sink_size,
                recent_size=0,
                ema_scores=cache.ema_scores,
                ema_alpha=config.ema_alpha,
                blend_mode=config.blend_mode,
                hist_decay=config.hist_decay,
                norm_mode=config.norm_mode,
            )
            cache.ema_scores = blended.contiguous()
        return 0

    eff_recent = min(int(config.recent_size), total_len)
    prefix_len = total_len - eff_recent
    if prefix_len <= int(config.sink_size):
        return 0

    if use_chunk_obs:
        raw_scores = compute_gqa_causal_chunk_scores_torch(
            queries,
            keys_full,
            scale=float(scale),
            chunk_start=chunk_start,
            chunk_obs_window=config.chunk_obs_window,
            pool_kernel=1,
            kv_head_chunk=config.kv_head_chunk,
        )
    else:
        w_obs = min(int(config.obs_window), chunk_len, max(1, eff_recent))
        q_obs = queries[:, :, -w_obs:, :]
        k_prefix = keys_full[:, :, :prefix_len, :]
        raw_scores = compute_gqa_obs_scores_torch(
            q_obs,
            k_prefix,
            scale=float(scale),
            pool_kernel=1,
            obs_agg=config.obs_agg,
            kv_head_chunk=config.kv_head_chunk,
        )

    keep_indices, kept_scores = select_keep_indices_torch(
        raw_scores,
        total_len=total_len,
        budget=int(budget),
        sink_size=config.sink_size,
        recent_size=eff_recent,
        pool_kernel=config.pool_kernel,
        pool_mode=config.pool_mode,
        ema_scores=cache.ema_scores,
        ema_alpha=config.ema_alpha,
        blend_mode=config.blend_mode,
        hist_decay=config.hist_decay,
        norm_mode=config.norm_mode,
    )
    return cache.evict(keep_indices, kept_scores=kept_scores)

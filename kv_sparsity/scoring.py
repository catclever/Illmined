"""Observation-window GQA scoring, 1D pooling, and PyramidKV budget allocation.

Architectural invariants:
  1. Strict lazy MLX imports ONLY — importing this module in CPU-only or
     sandboxed environments never loads ``mlx`` or ``mlx_lm``.
  2. Zero O(L^2) attention materialization — importance scores are computed
     strictly from a compact observation window ``Q_obs`` (length W_obs << L)
     against keys in float32, chunked per KV head in MLX.
  3. Hard BOS & Recent Window Pinning — positions ``[0 .. sink_size-1]`` and
     ``[total_len - recent_size .. total_len - 1]`` are unconditionally kept.
  4. Strict Chronological Order — per-KV-head Top-K selected indices are always
     sorted in strictly ascending order to preserve causal & RoPE monotonicity.
  5. Scale-Invariant Max-Preserving Historical Salience — normalizes per-head
     scores excluding BOS sinks using active-support weighting
     ``sum(s^2) / sum(s)`` so multi-turn and streaming factual anchors are never
     out-scaled by longer distractor turns or crushed by aggressive EMA decay.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

BudgetPolicy = Literal["pyramid", "uniform"]
PoolMode = Literal["avg", "max"]
ObsAgg = Literal["mean", "max", "sum"]
BlendMode = Literal["max_decay", "ema"]
NormMode = Literal["active_mean", "mean"]


def compute_layer_budgets_np(
    num_layers: int,
    mean_budget: int,
    *,
    policy: BudgetPolicy = "pyramid",
    pyramid_beta: float = 20.0,
    min_budget: int = 128,
    sink_size: int = 4,
    recent_size: int = 64,
    max_budget: int | None = None,
) -> list[int]:
    """Allocate per-layer KV token budgets summing to ``num_layers * mean_budget``.

    Args:
        num_layers: Number of global/sparse attention layers.
        mean_budget: Target mean token budget per layer.
        policy: ``"uniform"`` (equal per layer) or ``"pyramid"`` (wider shallow
            layers, narrower deep layers following a linear trapezoid).
        pyramid_beta: Controls shallow-vs-deep spread for ``"pyramid"``.
            At ``beta = 20.0``, spread fraction is ``20 / (20 + 30) = 0.40``,
            giving ``~1.40x`` mean budget at layer 0 and ``~0.60x`` at the
            deepest layer (clamped to ``[floor_budget, max_budget]``).
        min_budget: Minimum allowed budget per layer.
        sink_size: Number of pinned BOS sink tokens at index 0.
        recent_size: Number of pinned recent trailing tokens.
        max_budget: Optional upper cap per layer (e.g. current sequence length).

    Returns:
        List of length ``num_layers`` with integer token budgets whose sum
        equals ``num_layers * mean_budget`` and whose values are monotonically
        non-increasing (for ``"pyramid"``) and ``>= max(min_budget, sink_size + recent_size + 1)``.
    """
    if num_layers <= 0:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if sink_size < 0 or recent_size < 0:
        raise ValueError(
            f"sink_size ({sink_size}) and recent_size ({recent_size}) must be >= 0"
        )
    if policy not in ("uniform", "pyramid"):
        raise ValueError(f"Unsupported policy {policy!r}; expected 'pyramid' or 'uniform'")
    if pyramid_beta < 0.0:
        raise ValueError(f"pyramid_beta must be >= 0.0, got {pyramid_beta}")

    floor_budget = max(int(min_budget), int(sink_size) + int(recent_size) + 1)
    mean_b = int(mean_budget)
    if mean_b < floor_budget:
        raise ValueError(
            f"mean_budget ({mean_b}) must be >= max(min_budget, sink_size + recent_size + 1) "
            f"({floor_budget})"
        )
    if max_budget is not None and mean_b > int(max_budget):
        raise ValueError(
            f"mean_budget ({mean_b}) cannot exceed max_budget ({max_budget})"
        )

    if policy == "uniform" or num_layers == 1 or pyramid_beta == 0.0:
        return [mean_b] * num_layers

    # Linear trapezoid centered at mean_b:
    # spread_frac = beta / (beta + 30.0) -> 0.40 at beta=20.0 (1.4x .. 0.6x).
    spread_frac = float(pyramid_beta) / (float(pyramid_beta) + 30.0)
    max_half_spread = float(mean_b - floor_budget)
    if max_budget is not None:
        max_half_spread = min(max_half_spread, float(int(max_budget) - mean_b))
    half_spread = min(max_half_spread, float(mean_b) * spread_frac)

    if half_spread <= 0.0:
        return [mean_b] * num_layers

    t = np.linspace(1.0, -1.0, num_layers, dtype=np.float64)
    raw = float(mean_b) + half_spread * t

    floored = np.maximum(floor_budget, np.floor(raw).astype(np.int64))
    if max_budget is not None:
        floored = np.minimum(int(max_budget), floored)

    target_total = num_layers * mean_b
    diff = int(target_total - int(floored.sum()))
    if diff > 0:
        frac = raw - floored
        order = np.argsort(-frac, kind="stable")
        for idx in order:
            if diff == 0:
                break
            if max_budget is None or floored[idx] < int(max_budget):
                floored[idx] += 1
                diff -= 1
    elif diff < 0:
        frac = raw - floored
        order = np.argsort(frac, kind="stable")
        for idx in order:
            if diff == 0:
                break
            if floored[idx] > floor_budget:
                floored[idx] -= 1
                diff += 1

    budgets = sorted((int(x) for x in floored.tolist()), reverse=True)
    return budgets


def budgets_from_ratio_np(
    num_layers: int,
    seq_len: int,
    keep_ratio: float,
    *,
    policy: BudgetPolicy = "pyramid",
    pyramid_beta: float = 20.0,
    min_budget: int = 128,
    sink_size: int = 4,
    recent_size: int = 64,
) -> list[int]:
    """Compute per-layer token budgets from a sequence length and retention ratio."""
    if num_layers <= 0:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if seq_len < 0:
        raise ValueError(f"seq_len must be >= 0, got {seq_len}")
    if not (0.0 < keep_ratio <= 1.0):
        raise ValueError(f"keep_ratio must be in (0.0, 1.0], got {keep_ratio}")

    floor_budget = max(int(min_budget), int(sink_size) + int(recent_size) + 1)
    if seq_len <= floor_budget or keep_ratio >= 1.0:
        return [int(seq_len)] * num_layers

    raw_mean = int(round(float(seq_len) * float(keep_ratio)))
    mean_budget = max(floor_budget, min(int(seq_len), raw_mean))
    return compute_layer_budgets_np(
        num_layers=num_layers,
        mean_budget=mean_budget,
        policy=policy,
        pyramid_beta=pyramid_beta,
        min_budget=min_budget,
        sink_size=sink_size,
        recent_size=recent_size,
        max_budget=int(seq_len),
    )


def pool_1d_np(
    scores: np.ndarray,
    kernel_size: int = 5,
    mode: PoolMode = "avg",
) -> np.ndarray:
    """Same-length 1D average or max pooling along the last axis of ``scores``.

    Uses edge (replicate) padding so boundary tokens next to the BOS sink or
    recent window are not artificially attenuated. Preserves contiguous
    multi-token entity spans during Top-K KV selection.
    """
    if mode not in ("avg", "max"):
        raise ValueError(f"Unsupported pool mode {mode!r}; expected 'avg' or 'max'")
    if kernel_size < 1:
        raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")

    arr = np.asarray(scores, dtype=np.float32)
    if arr.ndim == 0:
        raise ValueError("scores must have at least 1 dimension")
    if kernel_size == 1 or arr.shape[-1] <= 1:
        return arr.copy()

    pad_left = (kernel_size - 1) // 2
    pad_right = kernel_size - 1 - pad_left
    pad_width = [(0, 0)] * (arr.ndim - 1) + [(pad_left, pad_right)]
    padded = np.pad(arr, pad_width, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel_size, axis=-1)
    if mode == "avg":
        return windows.mean(axis=-1, dtype=np.float32)
    return windows.max(axis=-1).astype(np.float32, copy=False)


def sample_chunk_obs_indices_np(chunk_len: int, num_samples: int) -> np.ndarray:
    """Deterministically stride-sample up to ``num_samples`` positions in ``[0, chunk_len)``.

    Always includes ``chunk_len - 1`` so every key in the cache is causally
    visible to at least one sampled query.
    """
    if chunk_len <= 0:
        raise ValueError(f"chunk_len must be >= 1, got {chunk_len}")
    if num_samples <= 0:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    if chunk_len <= num_samples:
        return np.arange(chunk_len, dtype=np.int32)
    if num_samples == 1:
        return np.array([chunk_len - 1], dtype=np.int32)
    idx = np.round(np.linspace(0, chunk_len - 1, num_samples)).astype(np.int32)
    idx[-1] = chunk_len - 1
    return np.unique(idx)


def compute_gqa_obs_scores_np(
    q_obs: np.ndarray,
    k_prefix: np.ndarray,
    scale: float,
    *,
    pool_kernel: int = 5,
    pool_mode: PoolMode = "avg",
    obs_agg: ObsAgg = "mean",
) -> np.ndarray:
    """Pure-NumPy GQA observation-window importance scoring (float32 softmax).

    Args:
        q_obs: Post-RoPE observation queries, shape ``[B, H_q, W_obs, D]``.
        k_prefix: Post-RoPE prefix keys, shape ``[B, H_kv, L_prefix, D]``.
        scale: Attention logit scaling factor (e.g. ``head_dim ** -0.5`` or ``1.0``).
        pool_kernel: 1D pooling kernel size along ``L_prefix`` (1 disables pooling).
        pool_mode: ``"avg"`` or ``"max"``.
        obs_agg: Reduction over ``(n_rep, W_obs)``: ``"mean"``, ``"max"``, or ``"sum"``.

    Returns:
        Per-KV-head importance scores of shape ``[B, H_kv, L_prefix]`` (float32).
    """
    if obs_agg not in ("mean", "max", "sum"):
        raise ValueError(f"Unsupported obs_agg {obs_agg!r}; expected 'mean', 'max', or 'sum'")

    q = np.asarray(q_obs, dtype=np.float32)
    k = np.asarray(k_prefix, dtype=np.float32)
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(
            f"q_obs and k_prefix must be 4D tensors, got {q.shape} and {k.shape}"
        )
    B, H_q, W_obs, D_q = q.shape
    B_k, H_kv, L_prefix, D_k = k.shape
    if B != B_k or D_q != D_k:
        raise ValueError(f"Shape mismatch: q_obs={q.shape}, k_prefix={k.shape}")
    if H_kv <= 0 or H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")

    if L_prefix == 0 or W_obs == 0:
        return np.zeros((B, H_kv, L_prefix), dtype=np.float32)

    n_rep = H_q // H_kv
    q_grouped = q.reshape(B, H_kv, n_rep, W_obs, D_q)
    logits = np.einsum("bhgwd,bhkd->bhgwk", q_grouped, k, optimize=True) * np.float32(scale)
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)

    if obs_agg == "mean":
        scores = probs.mean(axis=(2, 3), dtype=np.float32)
    elif obs_agg == "max":
        scores = probs.max(axis=(2, 3)).astype(np.float32, copy=False)
    else:
        scores = probs.sum(axis=(2, 3), dtype=np.float32)

    if pool_kernel > 1 and L_prefix > 1:
        scores = pool_1d_np(scores, kernel_size=pool_kernel, mode=pool_mode)
    return scores.astype(np.float32, copy=False)


def compute_gqa_causal_chunk_scores_np(
    q_chunk: np.ndarray,
    k_all: np.ndarray,
    scale: float,
    *,
    chunk_start: int,
    num_obs: int = 64,
    pool_kernel: int = 1,
    pool_mode: PoolMode = "avg",
    query_agg: Literal["max", "mean"] = "max",
) -> np.ndarray:
    """Pure-NumPy stride-sampled causal chunk scoring with zero positional length bias.

    Stride-samples up to ``num_obs`` queries evenly across ``q_chunk`` (always
    including the final token), evaluates exact causal softmax over ``k_all``
    (masking future keys ``k_pos > q_pos``), multiplies each query's attention
    distribution by its causal support length ``vis_len[w]`` (converting raw
    ``O(1/L)`` probabilities into position-invariant relative attention lift),
    and reduces across GQA heads (mean) and causal queries ``q_pos >= k_pos``
    (``"max"`` default so later unrelated filler inside the same chunk cannot
    dilute an early factual needle's local self-attention peak).
    """
    if query_agg not in ("max", "mean"):
        raise ValueError(f"Unsupported query_agg {query_agg!r}; expected 'max' or 'mean'")
    q = np.asarray(q_chunk, dtype=np.float32)
    k = np.asarray(k_all, dtype=np.float32)
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"q_chunk and k_all must be 4D, got {q.shape} and {k.shape}")
    B, H_q, L_chunk, D_q = q.shape
    B_k, H_kv, L_keys, D_k = k.shape
    if B != B_k or D_q != D_k:
        raise ValueError(f"Shape mismatch: q_chunk={q.shape}, k_all={k.shape}")
    if H_kv <= 0 or H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    if L_chunk == 0 or L_keys == 0:
        return np.zeros((B, H_kv, L_keys), dtype=np.float32)

    rel_idx = sample_chunk_obs_indices_np(L_chunk, num_obs)
    q_obs = q[:, :, rel_idx, :]  # [B, H_q, W, D]
    W = int(rel_idx.size)
    q_pos = np.int32(chunk_start) + rel_idx  # [W]
    k_pos = np.arange(L_keys, dtype=np.int32)  # [L_keys]

    causal_mask = k_pos[None, :] <= q_pos[:, None]  # [W, L_keys]
    vis_len = np.maximum(causal_mask.sum(axis=-1), 1).astype(np.float32)  # [W]
    key_cover = np.maximum(causal_mask.sum(axis=0), 1).astype(np.float32)  # [L_keys]

    n_rep = H_q // H_kv
    q_grouped = q_obs.reshape(B, H_kv, n_rep, W, D_q)
    logits = np.einsum("bhgwd,bhkd->bhgwk", q_grouped, k, optimize=True) * np.float32(scale)
    logits = np.where(causal_mask[None, None, None, :, :], logits, np.float32(-1e9))
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs = np.where(causal_mask[None, None, None, :, :], probs, np.float32(0.0))
    probs = probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), np.float32(1e-12))

    # Position-invariant causal lift: uniform attention yields exactly 1.0 at all positions.
    lifted = probs * vis_len[None, None, None, :, None]
    per_query = lifted.mean(axis=2, dtype=np.float32)  # [B, H_kv, W, L_keys]
    if query_agg == "max":
        scores = per_query.max(axis=2)
    else:
        scores = per_query.sum(axis=2, dtype=np.float32) / key_cover[None, None, :]

    if pool_kernel > 1 and L_keys > 1:
        scores = pool_1d_np(scores, kernel_size=pool_kernel, mode=pool_mode)
    return scores.astype(np.float32, copy=False)


def normalize_salience_scores_np(
    scores: np.ndarray,
    *,
    sink_size: int = 4,
    active_end: int | None = None,
    norm_mode: NormMode = "active_mean",
) -> np.ndarray:
    """Normalize per-head scores excluding BOS sinks for scale-invariant history blending.

    ``norm_mode="active_mean"`` uses the support-invariant weighted mean
    ``sum(mid^2) / (sum(mid) + 1e-8)`` so appending thousands of unrelated
    historical tokens (scoring near 0 in the current turn) never inflates new
    filler tokens relative to earlier turns' factual anchors.
    """
    if norm_mode not in ("active_mean", "mean"):
        raise ValueError(f"Unsupported norm_mode {norm_mode!r}")
    sc = np.asarray(scores, dtype=np.float32)
    if sc.ndim != 3:
        raise ValueError(f"scores must be 3D [B, H_kv, L], got {sc.shape}")
    L = sc.shape[2]
    if L == 0:
        return sc.copy()

    end = L if active_end is None else min(L, max(0, int(active_end)))
    start = min(max(0, int(sink_size)), end)
    mid = sc[:, :, start:end] if end > start else sc

    if norm_mode == "active_mean":
        sum_s = np.sum(mid, axis=-1, keepdims=True, dtype=np.float32)
        sum_s2 = np.sum(mid * mid, axis=-1, keepdims=True, dtype=np.float32)
        denom = sum_s2 / (sum_s + np.float32(1e-8))
    else:
        denom = np.mean(mid, axis=-1, keepdims=True, dtype=np.float32)
    return (sc / (denom + np.float32(1e-8))).astype(np.float32, copy=False)


def blend_historical_scores_np(
    scores: np.ndarray,
    total_len: int,
    *,
    sink_size: int = 4,
    recent_size: int = 64,
    ema_scores: np.ndarray | None = None,
    ema_alpha: float = 0.5,
    blend_mode: BlendMode = "max_decay",
    hist_decay: float = 0.90,
    norm_mode: NormMode = "active_mean",
) -> np.ndarray:
    """Blend current scores with historical cache salience into ``[B, H_kv, total_len]``.

    - ``blend_mode="max_decay"`` (default): normalizes ``scores`` excluding BOS
      sinks and combines via ``maximum(cur_norm, hist_decay * hist_norm)`` so
      strong early-turn/early-chunk factual anchors decay gently rather than
      being crushed by unrelated distractor turns.
    - ``blend_mode="ema"``: backward-compatible exponential moving average over
      raw scores without attenuating newly arrived tokens (``prev == 0``).
    """
    if blend_mode not in ("max_decay", "ema"):
        raise ValueError(f"Unsupported blend_mode {blend_mode!r}; expected 'max_decay' or 'ema'")
    if not (0.0 <= ema_alpha <= 1.0):
        raise ValueError(f"ema_alpha must be in [0.0, 1.0], got {ema_alpha}")
    if not (0.0 <= hist_decay <= 1.0):
        raise ValueError(f"hist_decay must be in [0.0, 1.0], got {hist_decay}")

    sc = np.asarray(scores, dtype=np.float32)
    if sc.ndim != 3:
        raise ValueError(f"scores must be 3D [B, H_kv, L], got shape {sc.shape}")
    B, H_kv, score_len = sc.shape

    eff_recent = min(int(recent_size), total_len)
    prefix_len = total_len - eff_recent
    if score_len not in (prefix_len, total_len):
        raise ValueError(
            f"scores last dim ({score_len}) must equal prefix_len ({prefix_len}) "
            f"or total_len ({total_len})"
        )

    full_cur = np.zeros((B, H_kv, total_len), dtype=np.float32)
    if score_len > 0:
        if blend_mode == "max_decay":
            sc_norm = normalize_salience_scores_np(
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

    ema = np.asarray(ema_scores, dtype=np.float32)
    if ema.ndim != 3 or ema.shape[:2] != (B, H_kv):
        raise ValueError(
            f"ema_scores shape {ema.shape} incompatible with scores shape {sc.shape}"
        )
    if ema.shape[2] not in (prefix_len, total_len):
        raise ValueError(
            f"ema_scores last dim ({ema.shape[2]}) must equal prefix_len ({prefix_len}) "
            f"or total_len ({total_len})"
        )
    full_ema = np.zeros((B, H_kv, total_len), dtype=np.float32)
    if ema.shape[2] > 0:
        full_ema[:, :, : ema.shape[2]] = ema

    if blend_mode == "max_decay":
        return np.maximum(full_cur, np.float32(hist_decay) * full_ema).astype(
            np.float32, copy=False
        )

    if ema_alpha >= 1.0:
        return full_cur

    has_prev = full_ema > 0.0
    has_cur = np.zeros((B, H_kv, total_len), dtype=bool)
    if score_len > 0:
        has_cur[:, :, :score_len] = True
    return np.where(
        has_prev & has_cur,
        np.float32(ema_alpha) * full_cur + np.float32(1.0 - ema_alpha) * full_ema,
        np.where(has_cur, full_cur, full_ema),
    ).astype(np.float32, copy=False)


def select_keep_indices_np(
    scores: np.ndarray,
    total_len: int,
    budget: int,
    *,
    sink_size: int = 4,
    recent_size: int = 64,
    pool_kernel: int = 5,
    pool_mode: PoolMode = "avg",
    ema_scores: np.ndarray | None = None,
    ema_alpha: float = 0.5,
    blend_mode: BlendMode = "max_decay",
    hist_decay: float = 0.90,
    norm_mode: NormMode = "active_mean",
) -> tuple[np.ndarray, np.ndarray]:
    """Select chronological per-KV-head token indices to retain under ``budget``.

    Hard guarantees:
      - Pins BOS attention sinks ``[0 .. sink_size - 1]``.
      - Pins trailing recent window ``[total_len - recent_size .. total_len - 1]``.
      - Independently picks Top-K heavy hitters per ``(b, h_kv)`` in the middle
        region ``[sink_size .. total_len - recent_size - 1]`` after historical
        salience blending and 1D span pooling.
      - Strictly sorts every head's retained indices in ascending chronological order.

    Returns:
        ``(keep_indices, kept_scores)`` where ``keep_indices`` has shape
        ``[B, H_kv, K_keep]`` (``int32``) and ``kept_scores`` has shape
        ``[B, H_kv, K_keep]`` (``float32``).
    """
    if total_len < 0:
        raise ValueError(f"total_len must be >= 0, got {total_len}")
    if budget < 0:
        raise ValueError(f"budget must be >= 0, got {budget}")
    if sink_size < 0 or recent_size < 0:
        raise ValueError(
            f"sink_size ({sink_size}) and recent_size ({recent_size}) must be >= 0"
        )

    full_blended = blend_historical_scores_np(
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
    eff_recent = min(int(recent_size), total_len)
    prefix_len = total_len - eff_recent

    if total_len <= budget:
        base_idx = np.arange(total_len, dtype=np.int32)
        keep_indices = np.broadcast_to(base_idx[None, None, :], (B, H_kv, total_len)).copy()
        return keep_indices, full_blended.copy()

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

    parts: list[np.ndarray] = []
    if eff_sink > 0:
        sink_idx = np.broadcast_to(
            np.arange(eff_sink, dtype=np.int32)[None, None, :],
            (B, H_kv, eff_sink),
        ).copy()
        parts.append(sink_idx)

    if k_heavy > 0 and mid_len > 0:
        mid_raw = full_blended[:, :, mid_start:mid_end]
        if pool_kernel > 1 and mid_len > 1:
            sel_scores = pool_1d_np(mid_raw, kernel_size=pool_kernel, mode=pool_mode)
        else:
            sel_scores = mid_raw

        k_take = min(k_heavy, mid_len)
        if k_take == mid_len:
            heavy_rel = np.broadcast_to(
                np.arange(mid_len, dtype=np.int32)[None, None, :],
                (B, H_kv, mid_len),
            ).copy()
        else:
            part_idx = np.argpartition(sel_scores, kth=mid_len - k_take, axis=-1)[
                :, :, mid_len - k_take :
            ]
            heavy_rel = np.sort(part_idx.astype(np.int32), axis=-1)
        parts.append(heavy_rel + np.int32(mid_start))

    if eff_recent > 0:
        recent_idx = np.broadcast_to(
            np.arange(total_len - eff_recent, total_len, dtype=np.int32)[None, None, :],
            (B, H_kv, eff_recent),
        ).copy()
        parts.append(recent_idx)

    keep_indices = (
        np.concatenate(parts, axis=-1)
        if parts
        else np.empty((B, H_kv, 0), dtype=np.int32)
    )
    kept_scores = np.take_along_axis(full_blended, keep_indices, axis=-1).astype(
        np.float32, copy=False
    )
    return keep_indices, kept_scores


# ---------------------------------------------------------------------------
# Lazy-MLX Accelerated Equivalents (zero top-level MLX import)
# ---------------------------------------------------------------------------


def pool_1d_mlx(
    scores: Any,
    kernel_size: int = 5,
    mode: PoolMode = "avg",
) -> Any:
    """MLX same-length 1D avg/max pooling matching ``pool_1d_np`` with edge padding."""
    import mlx.core as mx

    if mode not in ("avg", "max"):
        raise ValueError(f"Unsupported pool mode {mode!r}; expected 'avg' or 'max'")
    if kernel_size < 1:
        raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")

    arr = scores.astype(mx.float32)
    length = int(arr.shape[-1])
    if kernel_size == 1 or length <= 1:
        return arr

    pad_left = (kernel_size - 1) // 2
    pad_right = kernel_size - 1 - pad_left
    pieces = []
    if pad_left > 0:
        pieces.extend([arr[..., :1]] * pad_left)
    pieces.append(arr)
    if pad_right > 0:
        pieces.extend([arr[..., -1:]] * pad_right)
    padded = mx.concatenate(pieces, axis=-1)

    if mode == "avg":
        acc = padded[..., :length]
        for offset in range(1, kernel_size):
            acc = acc + padded[..., offset : offset + length]
        return acc * (1.0 / float(kernel_size))
    else:
        acc = padded[..., :length]
        for offset in range(1, kernel_size):
            acc = mx.maximum(acc, padded[..., offset : offset + length])
        return acc


def compute_gqa_obs_scores_mlx(
    q_obs: Any,
    k_prefix: Any,
    scale: float,
    *,
    pool_kernel: int = 5,
    pool_mode: PoolMode = "avg",
    obs_agg: ObsAgg = "mean",
    kv_head_chunk: int = 2,
) -> Any:
    """Memory-light MLX GQA observation-window scoring (chunked across KV heads)."""
    import mlx.core as mx

    if obs_agg not in ("mean", "max", "sum"):
        raise ValueError(f"Unsupported obs_agg {obs_agg!r}; expected 'mean', 'max', or 'sum'")

    B, H_q, W_obs, D_q = q_obs.shape
    B_k, H_kv, L_prefix, D_k = k_prefix.shape
    if B != B_k or D_q != D_k:
        raise ValueError(f"Shape mismatch: q_obs={q_obs.shape}, k_prefix={k_prefix.shape}")
    if H_kv <= 0 or H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")

    if L_prefix == 0 or W_obs == 0:
        return mx.zeros((B, H_kv, L_prefix), dtype=mx.float32)

    n_rep = H_q // H_kv
    q_grouped = q_obs.reshape(B, H_kv, n_rep, W_obs, D_q)
    step = max(1, int(kv_head_chunk))

    group_scores = []
    for h0 in range(0, H_kv, step):
        h1 = min(H_kv, h0 + step)
        q_sub = q_grouped[:, h0:h1, :, :, :].astype(mx.float32)
        k_sub = mx.expand_dims(k_prefix[:, h0:h1, :, :].astype(mx.float32), axis=2)
        logits = mx.matmul(q_sub, mx.swapaxes(k_sub, -1, -2)) * float(scale)
        probs = mx.softmax(logits, axis=-1, precise=True)
        if obs_agg == "mean":
            sc_sub = mx.mean(probs, axis=(2, 3))
        elif obs_agg == "max":
            sc_sub = mx.max(probs, axis=(2, 3))
        else:
            sc_sub = mx.sum(probs, axis=(2, 3))
        group_scores.append(sc_sub)

    scores = (
        group_scores[0]
        if len(group_scores) == 1
        else mx.concatenate(group_scores, axis=1)
    )
    if pool_kernel > 1 and L_prefix > 1:
        scores = pool_1d_mlx(scores, kernel_size=pool_kernel, mode=pool_mode)
    return scores.astype(mx.float32)


def compute_gqa_causal_chunk_scores_mlx(
    q_chunk: Any,
    k_all: Any,
    scale: float,
    *,
    chunk_start: int,
    num_obs: int = 64,
    pool_kernel: int = 1,
    pool_mode: PoolMode = "avg",
    query_agg: Literal["max", "mean"] = "max",
    kv_head_chunk: int = 2,
) -> Any:
    """Memory-light MLX stride-sampled causal chunk scoring matching ``compute_gqa_causal_chunk_scores_np``."""
    import mlx.core as mx

    if query_agg not in ("max", "mean"):
        raise ValueError(f"Unsupported query_agg {query_agg!r}; expected 'max' or 'mean'")
    B, H_q, L_chunk, D_q = q_chunk.shape
    B_k, H_kv, L_keys, D_k = k_all.shape
    if B != B_k or D_q != D_k:
        raise ValueError(f"Shape mismatch: q_chunk={q_chunk.shape}, k_all={k_all.shape}")
    if H_kv <= 0 or H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    if L_chunk == 0 or L_keys == 0:
        return mx.zeros((B, H_kv, L_keys), dtype=mx.float32)

    rel_idx_np = sample_chunk_obs_indices_np(int(L_chunk), int(num_obs))
    rel_idx = mx.array(rel_idx_np, dtype=mx.int32)
    q_obs = mx.take(q_chunk, rel_idx, axis=2)  # [B, H_q, W, D]
    W = int(rel_idx_np.size)

    q_pos_np = np.int32(chunk_start) + rel_idx_np
    k_pos_np = np.arange(int(L_keys), dtype=np.int32)
    causal_mask_np = k_pos_np[None, :] <= q_pos_np[:, None]  # [W, L_keys]
    vis_len_np = np.maximum(causal_mask_np.sum(axis=-1), 1).astype(np.float32)
    key_cover_np = np.maximum(causal_mask_np.sum(axis=0), 1).astype(np.float32)

    causal_mask = mx.array(causal_mask_np)[None, None, None, :, :]
    vis_len = mx.array(vis_len_np, dtype=mx.float32)[None, None, None, :, None]
    inv_key_cover = mx.array(1.0 / key_cover_np, dtype=mx.float32)[None, None, :]

    n_rep = H_q // H_kv
    q_grouped = q_obs.reshape(B, H_kv, n_rep, W, D_q)
    step = max(1, int(kv_head_chunk))

    group_scores = []
    for h0 in range(0, H_kv, step):
        h1 = min(H_kv, h0 + step)
        q_sub = q_grouped[:, h0:h1, :, :, :].astype(mx.float32)
        k_sub = mx.expand_dims(k_all[:, h0:h1, :, :].astype(mx.float32), axis=2)
        logits = mx.matmul(q_sub, mx.swapaxes(k_sub, -1, -2)) * float(scale)
        logits = mx.where(causal_mask, logits, -1e9)
        probs = mx.softmax(logits, axis=-1, precise=True)
        probs = mx.where(causal_mask, probs, 0.0)
        lifted = probs * vis_len
        per_query = mx.mean(lifted, axis=2)
        if query_agg == "max":
            sc_sub = mx.max(per_query, axis=2)
        else:
            sc_sub = mx.sum(per_query, axis=2) * inv_key_cover
        group_scores.append(sc_sub)

    scores = (
        group_scores[0]
        if len(group_scores) == 1
        else mx.concatenate(group_scores, axis=1)
    )
    if pool_kernel > 1 and L_keys > 1:
        scores = pool_1d_mlx(scores, kernel_size=pool_kernel, mode=pool_mode)
    return scores.astype(mx.float32)


def normalize_salience_scores_mlx(
    scores: Any,
    *,
    sink_size: int = 4,
    active_end: int | None = None,
    norm_mode: NormMode = "active_mean",
) -> Any:
    """MLX equivalent of ``normalize_salience_scores_np``."""
    import mlx.core as mx

    if norm_mode not in ("active_mean", "mean"):
        raise ValueError(f"Unsupported norm_mode {norm_mode!r}")
    sc = scores.astype(mx.float32)
    L = int(sc.shape[-1])
    if L == 0:
        return sc

    end = L if active_end is None else min(L, max(0, int(active_end)))
    start = min(max(0, int(sink_size)), end)
    mid = sc[:, :, start:end] if end > start else sc

    if norm_mode == "active_mean":
        sum_s = mx.sum(mid, axis=-1, keepdims=True)
        sum_s2 = mx.sum(mid * mid, axis=-1, keepdims=True)
        denom = sum_s2 / (sum_s + 1e-8)
    else:
        denom = mx.mean(mid, axis=-1, keepdims=True)
    return sc / (denom + 1e-8)


def blend_historical_scores_mlx(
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
    """MLX equivalent of ``blend_historical_scores_np``."""
    import mlx.core as mx

    if blend_mode not in ("max_decay", "ema"):
        raise ValueError(f"Unsupported blend_mode {blend_mode!r}; expected 'max_decay' or 'ema'")
    if not (0.0 <= ema_alpha <= 1.0):
        raise ValueError(f"ema_alpha must be in [0.0, 1.0], got {ema_alpha}")
    if not (0.0 <= hist_decay <= 1.0):
        raise ValueError(f"hist_decay must be in [0.0, 1.0], got {hist_decay}")

    sc = scores.astype(mx.float32)
    B, H_kv, score_len = sc.shape
    eff_recent = min(int(recent_size), total_len)
    prefix_len = total_len - eff_recent
    if score_len not in (prefix_len, total_len):
        raise ValueError(
            f"scores last dim ({score_len}) must equal prefix_len ({prefix_len}) "
            f"or total_len ({total_len})"
        )

    if score_len > 0 and blend_mode == "max_decay":
        sc_use = normalize_salience_scores_mlx(
            sc,
            sink_size=sink_size,
            active_end=score_len,
            norm_mode=norm_mode,
        )
    else:
        sc_use = sc

    if score_len == total_len:
        full_cur = sc_use
    elif eff_recent > 0:
        pad_recent = mx.zeros((B, H_kv, eff_recent), dtype=mx.float32)
        full_cur = mx.concatenate([sc_use, pad_recent], axis=-1) if score_len > 0 else pad_recent
    else:
        full_cur = sc_use

    if ema_scores is None:
        return full_cur

    ema = ema_scores.astype(mx.float32)
    ema_len = int(ema.shape[-1])
    if ema_len == total_len:
        full_ema = ema
    elif ema_len == prefix_len:
        pad_r = mx.zeros((B, H_kv, eff_recent), dtype=mx.float32)
        full_ema = mx.concatenate([ema, pad_r], axis=-1) if ema_len > 0 else pad_r
    else:
        raise ValueError(
            f"ema_scores last dim ({ema_len}) must equal prefix_len ({prefix_len}) "
            f"or total_len ({total_len})"
        )

    if blend_mode == "max_decay":
        return mx.maximum(full_cur, float(hist_decay) * full_ema)

    if ema_alpha >= 1.0:
        return full_cur

    has_prev = full_ema > 0.0
    if score_len == total_len:
        return mx.where(
            has_prev,
            float(ema_alpha) * full_cur + float(1.0 - ema_alpha) * full_ema,
            full_cur,
        )
    cur_mask = mx.arange(total_len) < score_len
    cur_mask = mx.broadcast_to(cur_mask[None, None, :], (B, H_kv, total_len))
    return mx.where(
        has_prev & cur_mask,
        float(ema_alpha) * full_cur + float(1.0 - ema_alpha) * full_ema,
        mx.where(cur_mask, full_cur, full_ema),
    )


def select_keep_indices_mlx(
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
    """MLX accelerated Top-K per-KV-head chronological index selection."""
    import mlx.core as mx

    if total_len < 0:
        raise ValueError(f"total_len must be >= 0, got {total_len}")
    if budget < 0:
        raise ValueError(f"budget must be >= 0, got {budget}")
    if sink_size < 0 or recent_size < 0:
        raise ValueError(
            f"sink_size ({sink_size}) and recent_size ({recent_size}) must be >= 0"
        )

    full_blended = blend_historical_scores_mlx(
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
    eff_recent = min(int(recent_size), total_len)
    prefix_len = total_len - eff_recent

    if total_len <= budget:
        base_idx = mx.broadcast_to(
            mx.arange(total_len, dtype=mx.int32)[None, None, :],
            (B, H_kv, total_len),
        )
        return mx.contiguous(base_idx), mx.contiguous(full_blended)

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
        sink_idx = mx.broadcast_to(
            mx.arange(eff_sink, dtype=mx.int32)[None, None, :],
            (B, H_kv, eff_sink),
        )
        parts.append(sink_idx)

    if k_heavy > 0 and mid_len > 0:
        mid_raw = full_blended[:, :, mid_start:mid_end]
        if pool_kernel > 1 and mid_len > 1:
            sel_scores = pool_1d_mlx(mid_raw, kernel_size=pool_kernel, mode=pool_mode)
        else:
            sel_scores = mid_raw

        k_take = min(k_heavy, mid_len)
        if k_take == mid_len:
            heavy_rel = mx.broadcast_to(
                mx.arange(mid_len, dtype=mx.int32)[None, None, :],
                (B, H_kv, mid_len),
            )
        else:
            part_idx = mx.argpartition(sel_scores, kth=mid_len - k_take, axis=-1)[
                :, :, mid_len - k_take :
            ]
            heavy_rel = mx.sort(part_idx.astype(mx.int32), axis=-1)
        parts.append(heavy_rel + mid_start)

    if eff_recent > 0:
        recent_idx = mx.broadcast_to(
            mx.arange(total_len - eff_recent, total_len, dtype=mx.int32)[None, None, :],
            (B, H_kv, eff_recent),
        )
        parts.append(recent_idx)

    keep_indices = (
        mx.concatenate(parts, axis=-1)
        if parts
        else mx.zeros((B, H_kv, 0), dtype=mx.int32)
    )
    kept_scores = mx.take_along_axis(full_blended, keep_indices, axis=-1).astype(
        mx.float32
    )
    return mx.contiguous(keep_indices), mx.contiguous(kept_scores)

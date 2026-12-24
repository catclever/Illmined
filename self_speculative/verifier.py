"""Pure-NumPy mathematically lossless verification and KV-cache rollback planners.

Implements:
  - ``softmax_with_temperature_np``: numerically stable float64 temperature + nucleus (top-p)
    distribution transform for 1D ``(V,)`` or 2D ``(N, V)`` logits.
  - ``verify_greedy_token_ids`` & ``verify_greedy_np``: bit-exact greedy speculative match.
  - ``verify_rejection_sampling_np``: exact Leviathan et al. (2023) rejection sampling with
    residual distribution ``norm(max(0, p - q))`` resampling on first rejection and bonus
    sampling from ``p[k]`` on full acceptance.
  - ``compute_cache_trim_plan``: exact O(1) pre-verify and post-verify shared-KVCache trim counts.

This module intentionally has ZERO ``mlx`` or ``mlx_lm`` imports.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _apply_top_p_row_np(probs: np.ndarray, top_p: float) -> np.ndarray:
    """Apply exact nucleus (top-p) filtering to a single 1D probability row."""
    order = np.argsort(-probs, kind="stable")
    sorted_probs = probs[order]
    cumsum = np.cumsum(sorted_probs)
    # Keep the smallest prefix whose cumulative mass reaches top_p, always keeping index 0.
    keep_sorted = (cumsum - sorted_probs) < top_p
    keep_sorted[0] = True

    filtered = np.zeros_like(probs, dtype=np.float64)
    kept_indices = order[keep_sorted]
    filtered[kept_indices] = probs[kept_indices]
    total = float(filtered.sum())
    if total <= 0.0 or not math.isfinite(total):
        filtered.fill(0.0)
        filtered[order[0]] = 1.0
        return filtered
    filtered /= total
    return filtered


def softmax_with_temperature_np(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> np.ndarray:
    """Convert 1D ``(V,)`` or 2D ``(N, V)`` logits into float64 probabilities.

    Args:
        logits: Raw logit array of shape ``(V,)`` or ``(N, V)``.
        temperature: Sampling temperature. Values ``<= 0.0`` return an exact
            one-hot argmax distribution.
        top_p: Nucleus probability cutoff in ``(0.0, 1.0]``. Ignored when
            ``temperature <= 0.0`` or ``top_p == 1.0``.

    Returns:
        Probability array of dtype ``float64`` with the same shape as ``logits``.
    """
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"logits must be 1D (V,) or 2D (N, V), got shape {arr.shape}")
    if arr.shape[-1] < 1:
        raise ValueError(f"vocab dimension must be >= 1, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits contain non-finite values")

    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
        raise TypeError(f"temperature must be float, got {temperature!r}")
    if not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite, got {temperature!r}")

    if not isinstance(top_p, (int, float)) or isinstance(top_p, bool):
        raise TypeError(f"top_p must be float in (0.0, 1.0], got {top_p!r}")
    if not math.isfinite(top_p) or not (0.0 < float(top_p) <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p!r}")

    temp = float(temperature)
    squeeze_1d = arr.ndim == 1
    logits_2d = arr[None, :] if squeeze_1d else arr
    n_rows, vocab_size = logits_2d.shape

    if temp <= 0.0:
        out = np.zeros((n_rows, vocab_size), dtype=np.float64)
        if n_rows > 0:
            argmax_ids = np.argmax(logits_2d, axis=-1)
            out[np.arange(n_rows), argmax_ids] = 1.0
        return out[0] if squeeze_1d else out

    if n_rows == 0:
        out = np.empty((0, vocab_size), dtype=np.float64)
        return out

    scaled = logits_2d / temp
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)

    p_cut = float(top_p)
    if p_cut < 1.0:
        probs = np.vstack([_apply_top_p_row_np(probs[i], p_cut) for i in range(n_rows)])

    return probs[0] if squeeze_1d else probs


def sample_from_probs_np(
    probs: np.ndarray,
    rng: np.random.Generator | None = None,
) -> int:
    """Sample a single token index from a 1D probability vector."""
    generator = rng if rng is not None else np.random.default_rng()
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError(f"probs must be a non-empty 1D array, got shape {p.shape}")
    p = np.clip(p, 0.0, None)
    total = float(p.sum())
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("Probability vector has non-positive or non-finite sum")
    p = p / total
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    u = float(generator.random())
    idx = int(np.searchsorted(cdf, u, side="right"))
    return min(idx, int(p.size) - 1)


def verify_greedy_token_ids(
    draft_tokens: Sequence[int],
    target_token_ids: Sequence[int],
) -> tuple[list[int], int]:
    """Compare ``k`` draft token IDs against ``k + 1`` target argmax token IDs.

    Returns ``(emitted_tokens, num_accepted)`` where ``len(emitted_tokens) == num_accepted + 1``.
    Works cleanly for ``k == 0`` (returns ``([target_token_ids[0]], 0)``).
    """
    draft = [int(t) for t in draft_tokens]
    targets = [int(t) for t in target_token_ids]
    k = len(draft)
    if len(targets) != k + 1:
        raise ValueError(
            f"Expected len(target_token_ids) == len(draft_tokens) + 1 ({k + 1}), "
            f"got {len(targets)}"
        )

    emitted: list[int] = []
    for i in range(k):
        if targets[i] == draft[i]:
            emitted.append(draft[i])
        else:
            emitted.append(targets[i])
            return emitted, i

    emitted.append(targets[k])
    return emitted, k


def verify_greedy_np(
    draft_tokens: Sequence[int],
    target_logits: np.ndarray,
) -> tuple[list[int], int]:
    """Exact greedy speculative verification against target logits of shape ``(k + 1, V)``.

    Args:
        draft_tokens: Sequence of ``k`` drafted token IDs.
        target_logits: 2D array of shape ``(k + 1, V)`` produced by verifying
            ``[cur_token, d_1, ..., d_k]`` through the full target model.

    Returns:
        ``(emitted_tokens, num_accepted)`` with ``len(emitted_tokens) == num_accepted + 1``.
    """
    draft = [int(t) for t in draft_tokens]
    k = len(draft)
    logits = np.asarray(target_logits)
    if logits.ndim != 2 or logits.shape[0] != k + 1 or logits.shape[1] < 1:
        raise ValueError(
            f"target_logits must have shape ({k + 1}, V) with V >= 1, got {logits.shape}"
        )
    target_ids = [int(x) for x in np.argmax(logits, axis=-1)]
    return verify_greedy_token_ids(draft, target_ids)


def verify_rejection_sampling_np(
    draft_tokens: Sequence[int],
    draft_probs: np.ndarray,
    target_probs: np.ndarray,
    rng: np.random.Generator | None = None,
) -> tuple[list[int], int]:
    """Exact Leviathan et al. (2023) lossless stochastic speculative verification.

    Args:
        draft_tokens: Sequence of ``k`` tokens sampled from ``draft_probs``.
        draft_probs: Array of shape ``(k, V)`` containing draft distributions ``q_i``.
            Ignored (may be empty ``(0, V)``) when ``k == 0``.
        target_probs: Array of shape ``(k + 1, V)`` containing exact target
            distributions ``p_0 .. p_k``.
        rng: Optional ``np.random.Generator`` for deterministic reproducibility.

    Returns:
        ``(emitted_tokens, num_accepted)`` where ``len(emitted_tokens) == num_accepted + 1``.
        The marginal distribution of every emitted token matches the target model
        exactly.
    """
    generator = rng if rng is not None else np.random.default_rng()
    draft = [int(t) for t in draft_tokens]
    k = len(draft)

    p_all = np.asarray(target_probs, dtype=np.float64)
    if p_all.ndim != 2 or p_all.shape[0] != k + 1 or p_all.shape[1] < 1:
        raise ValueError(
            f"target_probs must have shape ({k + 1}, V) with V >= 1, got {p_all.shape}"
        )
    vocab_size = int(p_all.shape[1])

    if k == 0:
        tok = sample_from_probs_np(p_all[0], rng=generator)
        return [tok], 0

    q_all = np.asarray(draft_probs, dtype=np.float64)
    if q_all.ndim != 2 or q_all.shape != (k, vocab_size):
        raise ValueError(
            f"draft_probs must have shape ({k}, {vocab_size}), got {q_all.shape}"
        )

    emitted: list[int] = []
    for i in range(k):
        d_i = draft[i]
        if not (0 <= d_i < vocab_size):
            raise ValueError(f"draft_tokens[{i}]={d_i} out of range [0, {vocab_size})")

        p_i = p_all[i]
        q_i = q_all[i]
        p_tok = float(p_i[d_i])
        q_tok = float(q_i[d_i])

        if q_tok <= 0.0:
            accept_prob = 1.0 if p_tok > 0.0 else 0.0
        else:
            accept_prob = min(1.0, p_tok / q_tok)

        if float(generator.random()) < accept_prob:
            emitted.append(d_i)
            continue

        # Rejected at step i: resample from normalized residual max(0, p_i - q_i).
        residual = np.maximum(0.0, p_i - q_i)
        res_sum = float(residual.sum())
        if res_sum > 1e-12:
            correction = sample_from_probs_np(residual / res_sum, rng=generator)
        else:
            # Numerical tie fallback when p_i == q_i up to floating-point rounding.
            correction = sample_from_probs_np(p_i, rng=generator)
        emitted.append(correction)
        return emitted, i

    # All k draft tokens accepted: sample bonus token from target_probs[k].
    bonus = sample_from_probs_np(p_all[k], rng=generator)
    emitted.append(bonus)
    return emitted, k


def compute_cache_trim_plan(k_actual: int, num_accepted: int) -> tuple[int, int]:
    """Compute O(1) shared-KVCache trim counts for one speculative cycle.

    Transaction invariants (starting from uniform ``base_offset`` across all layers):
      1. After ``k_actual`` draft steps: active attention layers sit at
         ``base_offset + k_actual``, skipped attention layers remain at ``base_offset``.
      2. Pre-verify trim: trim ``pre_verify_active_attn_trim = k_actual`` from ONLY
         active attention layers -> all layers reset to ``base_offset``.
      3. Full parallel target verify on ``[cur_token, d_1, ..., d_{k_actual}]``
         advances ALL layers to ``base_offset + k_actual + 1``.
      4. Post-verify trim: trim ``post_verify_all_layers_trim = k_actual - num_accepted``
         from ALL layers -> all layers land cleanly at ``base_offset + 1 + num_accepted``,
         leaving ``new_tokens[-1]`` ready as ``cur_token`` for the next cycle.

    Returns:
        ``(pre_verify_active_attn_trim, post_verify_all_layers_trim)``
    """
    if not _is_strict_int(k_actual) or k_actual < 0:
        raise ValueError(f"k_actual must be a non-negative int, got {k_actual!r}")
    if not _is_strict_int(num_accepted) or not (0 <= num_accepted <= k_actual):
        raise ValueError(
            f"num_accepted must satisfy 0 <= num_accepted <= k_actual ({k_actual}), "
            f"got {num_accepted!r}"
        )
    return (k_actual, k_actual - num_accepted)

"""Layer-wise FFN/GQA pruning schedules, GQA index expansion, and checkpoint schema validation.

This module is strictly pure Python/NumPy with zero top-level ``mlx`` imports so
it can be unit-tested and inspected without a Metal GPU device.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

SUPPORTED_FFN_SCHEDULES: tuple[str, ...] = (
    "gentle_middle",
    "uniform",
    "linear_deep",
    "sensitivity",
)

SUPPORTED_GQA_SCHEDULES: tuple[str, ...] = (
    "gentle_middle",
    "uniform",
    "linear_deep",
)


def _build_schedule_weights(num_layers: int, schedule: str) -> list[float]:
    """Return relative per-layer pruning weights (higher = prune more)."""
    if schedule == "sensitivity":
        raise ValueError(
            "Schedule 'sensitivity' requires measured per-layer normalized channel scores; "
            "call allocate_sensitivity_ffn_widths_np(layer_normalized_scores, ...) instead."
        )

    if schedule == "uniform":
        return [1.0] * num_layers

    if schedule == "linear_deep":
        if num_layers == 1:
            return [1.0]
        return [0.20 + 1.60 * (idx / (num_layers - 1)) for idx in range(num_layers)]

    if schedule == "gentle_middle":
        # Bug fix (Milestone 1 Step 2 Rounds 1 & 2 empirical Qwen3-1.7B runs):
        # 1. Problem fixed: (a) Initial weights 0.25:0.65:1.50:0.25 pushed deep
        #    layers to 53.1% pruning at 30% global prune; (b) Round 2 raising
        #    shallow/final weight to 0.45 doubled pruning on critical early
        #    BOS-sink layers L0-L4 (8.3% -> 14.6%).
        # 2. Method: Strongly protect shallow (~first 15%, e.g. L0-L3 on 28L)
        #    and final 2 layers with weight 0.15 (keeping <= 5% prune at 20%-25%
        #    global prune), gently prune middle layers (15%-55%) at 0.85, and
        #    concentrate pruning in mid-deep layers (55%-92%) at 1.35 while
        #    enforcing max_layer_prune_ratio=0.45 so no layer hits a 50%+ cliff.
        # 3. Caveat: Keep shallow/final layers heavily protected on Qwen3 models
        #    to preserve early BOS attention sinks and LM-head alignment.
        if num_layers <= 2:
            return [0.15] * num_layers
        if num_layers == 3:
            return [0.15, 1.0, 0.15]

        weights: list[float] = []
        shallow_end = max(1, int(round(0.15 * num_layers)))
        deep_end = num_layers - 2
        for idx in range(num_layers):
            frac = idx / num_layers
            if idx < shallow_end or idx >= deep_end:
                weights.append(0.15)
            elif frac < 0.55:
                weights.append(0.85)
            else:
                weights.append(1.35)
        return weights

    raise ValueError(
        f"Unsupported schedule '{schedule}'. Supported schedules: {SUPPORTED_FFN_SCHEDULES}."
    )


def _widths_for_alpha(
    weights: list[float],
    orig_intermediate: int,
    alpha: float,
    align: int,
    min_width: int,
    max_width: int,
) -> list[int]:
    widths: list[int] = []
    for w in weights:
        raw_keep = orig_intermediate * (1.0 - alpha * w)
        rounded = int(round(raw_keep / align)) * align
        clamped = max(min_width, min(max_width, rounded))
        widths.append(clamped)
    return widths


def compute_layer_ffn_widths(
    num_layers: int,
    orig_intermediate: int,
    target_prune_ratio: float,
    schedule: str = "gentle_middle",
    align: int = 64,
    min_keep_ratio: float = 0.35,
    max_layer_prune_ratio: float | None = 0.45,
) -> list[int]:
    """Compute 64-aligned surviving FFN intermediate widths per layer.

    Uses binary search over a global scale factor ``alpha`` so that after
    rounding each layer to a multiple of ``align`` and clamping to
    ``[min_width, max_width]``, the realized global FFN prune ratio
    ``1 - sum(widths) / (num_layers * orig_intermediate)`` matches
    ``target_prune_ratio`` as closely as possible.

    Args:
        num_layers: Number of transformer layers in the model.
        orig_intermediate: Original dense FFN ``intermediate_size``.
        target_prune_ratio: Desired global fraction of FFN channels to remove
            in ``[0.0, 1.0)``.
        schedule: Static layer allocation profile (``"gentle_middle"``,
            ``"uniform"``, or ``"linear_deep"``). Passing ``"sensitivity"``
            raises ``ValueError`` because data-driven allocation requires
            per-layer channel scores via ``allocate_sensitivity_ffn_widths_np``.
        align: Alignment granularity for surviving widths (default: ``64`` for
            zero-padding MLX 4-bit ``group_size=64`` quantization).
        min_keep_ratio: Minimum surviving fraction per layer in ``(0.0, 1.0]``.
        max_layer_prune_ratio: Optional hard cap on any single layer's prune
            fraction in ``(0.0, 1.0]`` (default: ``0.45``) to prevent deep-layer
            pruning cliffs. Effective floor is
            ``max(min_keep_ratio, 1.0 - max_layer_prune_ratio)``.

    Returns:
        List of ``num_layers`` integers, each divisible by ``align`` (except
        when ``target_prune_ratio == 0.0`` and ``orig_intermediate`` is not
        divisible by ``align``, in which case ``orig_intermediate`` is kept).
    """
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if align <= 0:
        raise ValueError(f"align must be positive, got {align}")
    if orig_intermediate < align:
        raise ValueError(
            f"orig_intermediate ({orig_intermediate}) must be >= align ({align})"
        )
    if not (0.0 <= target_prune_ratio < 1.0):
        raise ValueError(
            f"target_prune_ratio must be in [0.0, 1.0), got {target_prune_ratio}"
        )
    if not (0.0 < min_keep_ratio <= 1.0):
        raise ValueError(
            f"min_keep_ratio must be in (0.0, 1.0], got {min_keep_ratio}"
        )
    if max_layer_prune_ratio is not None and not (0.0 < max_layer_prune_ratio <= 1.0):
        raise ValueError(
            f"max_layer_prune_ratio must be in (0.0, 1.0] or None, got {max_layer_prune_ratio}"
        )

    weights = _build_schedule_weights(num_layers, schedule)

    if target_prune_ratio == 0.0:
        return [int(orig_intermediate)] * num_layers

    effective_min_keep = min_keep_ratio
    if max_layer_prune_ratio is not None:
        effective_min_keep = max(effective_min_keep, 1.0 - max_layer_prune_ratio)

    max_width = (orig_intermediate // align) * align
    min_width = max(
        align,
        int(math.ceil((orig_intermediate * effective_min_keep) / align)) * align,
    )
    min_width = min(min_width, max_width)

    total_orig = float(num_layers * orig_intermediate)
    max_possible_prune = 1.0 - (num_layers * min_width) / total_orig
    if target_prune_ratio >= max_possible_prune:
        return [min_width] * num_layers

    min_possible_prune = 1.0 - (num_layers * max_width) / total_orig
    if target_prune_ratio <= min_possible_prune:
        return [max_width] * num_layers

    min_w = min(weights)
    lo = 0.0
    hi = (1.0 / min_w) + 1.0

    best_widths = [max_width] * num_layers
    best_err = abs(min_possible_prune - target_prune_ratio)

    def _evaluate(alpha: float) -> tuple[list[int], float]:
        nonlocal best_widths, best_err
        candidate = _widths_for_alpha(
            weights=weights,
            orig_intermediate=orig_intermediate,
            alpha=alpha,
            align=align,
            min_width=min_width,
            max_width=max_width,
        )
        realized = 1.0 - sum(candidate) / total_orig
        err = abs(realized - target_prune_ratio)
        if err < best_err:
            best_err = err
            best_widths = candidate
        return candidate, realized

    _evaluate(lo)
    _evaluate(hi)

    for _ in range(64):
        mid = 0.5 * (lo + hi)
        _, realized = _evaluate(mid)
        if realized < target_prune_ratio:
            lo = mid
        else:
            hi = mid

    # Probe slightly around converged bracket to avoid missing an adjacent
    # discrete 64-aligned step on either side.
    _evaluate(lo)
    _evaluate(hi)

    return best_widths


# Bug fix (live Qwen/Qwen3-8B sensitivity FFN pruning verification):
# 1. Problem fixed: Without explicit shallow & final layer guardrails, any score
#    distortion from massive-activation BOS/outlier layers allowed the global
#    sensitivity threshold to amputate all 5 shallow layers (L00-L04) and both
#    final LM-head layers (L34-L35) by the maximum -45% (12288 -> 6784), spiking
#    PPL 11.8 -> 24.9 and dropping HellaSwag -9.8 pp.
# 2. Method: Added explicit backward-compatible shallow & final layer protection
#    guardrails (`protect_first_layers`, `protect_last_layers`,
#    `max_protected_prune_ratio=0.10`). On real models (`num_layers >= 8`),
#    defaults automatically protect the first `max(2, round(0.14 * num_layers))`
#    shallow layers (L00-L04 on 36L, L00-L03 on 28L) and final 2 layers, clamping
#    their per-layer minimum width to `ceil(orig * (1 - max_protected_prune_ratio) / align) * align`
#    while re-running binary search + greedy ±align adjustment so deep redundant
#    layers absorb the remaining global budget cleanly. On tiny synthetic models
#    (`num_layers < 8`), defaults are 0 unless explicitly passed.
# 3. Caveat: Keep `max_protected_prune_ratio <= 0.10` on Qwen3 models; when
#    requesting very aggressive global ratios (>37% on 28L / >38% on 36L) with
#    `max_layer_prune_ratio=0.45`, protection clamps saturate cleanly at the
#    maximum feasible global prune ratio.
def allocate_sensitivity_ffn_widths_np(
    layer_normalized_scores: Sequence[np.ndarray],
    target_prune_ratio: float,
    align: int = 64,
    min_keep_ratio: float = 0.35,
    max_layer_prune_ratio: float | None = 0.45,
    protect_first_layers: int | None = None,
    protect_last_layers: int | None = None,
    max_protected_prune_ratio: float = 0.10,
) -> list[int]:
    """Allocate 64-aligned per-layer FFN widths via a global channel-sensitivity threshold.

    Replaces hand-tuned static layer weights with measured residual-normalized
    channel perturbation scores::

        s_{l, j} = rms(z_{l, j}) * ||W_down_l[:, j]||_2 / max(median_t(||h_mid_l(t)||_2), 1e-8)

    Uses binary search over a single global threshold ``tau`` so each layer ``l``
    retains ``count(scores_l >= tau)`` rounded to ``align`` and clamped to
    ``[min_w_l, max_w_l]``, followed by a tiny greedy ``±align`` boundary
    adjustment to track ``target_prune_ratio`` with sub-0.5% precision.

    Args:
        layer_normalized_scores: Sequence of ``num_layers`` 1D arrays, each of
            shape ``(orig_inter_l,)`` with finite non-negative normalized scores.
        target_prune_ratio: Desired global fraction of FFN channels to remove
            in ``[0.0, 1.0)``.
        align: Alignment granularity for surviving widths (default: ``64``).
        min_keep_ratio: Minimum surviving fraction per layer in ``(0.0, 1.0]``.
        max_layer_prune_ratio: Optional hard cap on any single layer's prune
            fraction in ``(0.0, 1.0]`` (default: ``0.45``). Effective floor is
            ``max(min_keep_ratio, 1.0 - max_layer_prune_ratio)``.
        protect_first_layers: Number of initial shallow layers capped at
            ``max_protected_prune_ratio``. Defaults to
            ``max(2, round(0.14 * num_layers))`` when ``num_layers >= 8``, else ``0``.
        protect_last_layers: Number of final LM-head alignment layers capped at
            ``max_protected_prune_ratio``. Defaults to ``2`` when
            ``num_layers >= 8``, else ``0``.
        max_protected_prune_ratio: Maximum allowed FFN prune fraction in
            ``[0.0, 1.0]`` for protected shallow/final layers (default: ``0.10``).

    Returns:
        List of ``num_layers`` surviving widths, each divisible by ``align``
        (except when ``target_prune_ratio == 0.0``, which preserves original
        widths verbatim).
    """
    if not layer_normalized_scores:
        raise ValueError("layer_normalized_scores must be a non-empty sequence")
    if isinstance(align, bool) or align <= 0:
        raise ValueError(f"align must be positive, got {align}")
    if not (0.0 <= target_prune_ratio < 1.0):
        raise ValueError(
            f"target_prune_ratio must be in [0.0, 1.0), got {target_prune_ratio}"
        )
    if not (0.0 < min_keep_ratio <= 1.0):
        raise ValueError(
            f"min_keep_ratio must be in (0.0, 1.0], got {min_keep_ratio}"
        )
    if max_layer_prune_ratio is not None and not (0.0 < max_layer_prune_ratio <= 1.0):
        raise ValueError(
            f"max_layer_prune_ratio must be in (0.0, 1.0] or None, got {max_layer_prune_ratio}"
        )
    if isinstance(max_protected_prune_ratio, bool) or not (
        0.0 <= max_protected_prune_ratio <= 1.0
    ):
        raise ValueError(
            "max_protected_prune_ratio must be in [0.0, 1.0], "
            f"got {max_protected_prune_ratio}"
        )

    parsed_scores: list[np.ndarray] = []
    for layer_idx, raw_scores in enumerate(layer_normalized_scores):
        arr = np.asarray(raw_scores, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(
                f"layer_normalized_scores[{layer_idx}] must be a non-empty 1D array, "
                f"got shape {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                f"layer_normalized_scores[{layer_idx}] contains non-finite values"
            )
        if np.any(arr < 0.0):
            raise ValueError(
                f"layer_normalized_scores[{layer_idx}] must be non-negative"
            )
        if target_prune_ratio > 0.0 and arr.size < align:
            raise ValueError(
                f"layer_normalized_scores[{layer_idx}] length ({arr.size}) "
                f"must be >= align ({align})"
            )
        parsed_scores.append(arr)

    orig_widths = [int(arr.size) for arr in parsed_scores]
    num_layers = len(parsed_scores)

    if protect_first_layers is None:
        p_first = max(2, int(round(0.14 * num_layers))) if num_layers >= 8 else 0
    else:
        if (
            isinstance(protect_first_layers, bool)
            or not isinstance(protect_first_layers, int)
            or protect_first_layers < 0
        ):
            raise ValueError(
                "protect_first_layers must be a non-negative int or None, "
                f"got {protect_first_layers!r}"
            )
        p_first = protect_first_layers

    if protect_last_layers is None:
        p_last = 2 if num_layers >= 8 else 0
    else:
        if (
            isinstance(protect_last_layers, bool)
            or not isinstance(protect_last_layers, int)
            or protect_last_layers < 0
        ):
            raise ValueError(
                "protect_last_layers must be a non-negative int or None, "
                f"got {protect_last_layers!r}"
            )
        p_last = protect_last_layers

    if target_prune_ratio == 0.0:
        return orig_widths

    effective_min_keep = min_keep_ratio
    if max_layer_prune_ratio is not None:
        effective_min_keep = max(effective_min_keep, 1.0 - max_layer_prune_ratio)

    max_widths = [(orig // align) * align for orig in orig_widths]
    min_widths: list[int] = []
    for idx, (orig, max_w) in enumerate(zip(orig_widths, max_widths)):
        min_w = min(
            max_w,
            max(align, int(math.ceil((orig * effective_min_keep) / align)) * align),
        )
        is_protected = (idx < p_first) or (p_last > 0 and idx >= num_layers - p_last)
        if is_protected:
            prot_min_w = min(
                max_w,
                max(
                    align,
                    int(
                        math.ceil(
                            (orig * (1.0 - max_protected_prune_ratio)) / align
                        )
                    )
                    * align,
                ),
            )
            min_w = max(min_w, prot_min_w)
        min_widths.append(min_w)

    total_orig = float(sum(orig_widths))
    max_possible_prune = 1.0 - sum(min_widths) / total_orig
    if target_prune_ratio >= max_possible_prune:
        return list(min_widths)

    min_possible_prune = 1.0 - sum(max_widths) / total_orig
    if target_prune_ratio <= min_possible_prune:
        return list(max_widths)

    sorted_asc = [np.sort(arr) for arr in parsed_scores]
    sorted_desc = [s[::-1] for s in sorted_asc]

    def _widths_for_tau(tau: float) -> list[int]:
        widths_cand: list[int] = []
        for s_asc, orig_l, min_w, max_w in zip(
            sorted_asc, orig_widths, min_widths, max_widths
        ):
            kept = orig_l - int(np.searchsorted(s_asc, tau, side="left"))
            rounded = int(round(kept / align)) * align
            widths_cand.append(max(min_w, min(max_w, rounded)))
        return widths_cand

    lo = float(min(s[0] for s in sorted_asc))
    hi = float(max(s[-1] for s in sorted_asc))

    best_widths = list(max_widths)
    best_tau = lo
    best_err = abs(min_possible_prune - target_prune_ratio)

    def _evaluate(tau: float) -> tuple[list[int], float]:
        nonlocal best_widths, best_tau, best_err
        candidate = _widths_for_tau(tau)
        realized = 1.0 - sum(candidate) / total_orig
        err = abs(realized - target_prune_ratio)
        if err < best_err:
            best_err = err
            best_tau = tau
            best_widths = candidate
        return candidate, realized

    _evaluate(lo)
    _evaluate(hi)

    if hi > lo:
        search_lo, search_hi = lo, hi
        for _ in range(64):
            mid = 0.5 * (search_lo + search_hi)
            _, realized = _evaluate(mid)
            if realized < target_prune_ratio:
                search_lo = mid
            else:
                search_hi = mid
        _evaluate(search_lo)
        _evaluate(search_hi)

    # Greedy ±align boundary adjustment to eliminate small discrete rounding residual
    # while always selecting the eligible layer whose boundary channel score is closest to tau.
    widths = list(best_widths)
    while True:
        curr_sum = sum(widths)
        curr_realized = 1.0 - curr_sum / total_orig
        curr_err = abs(curr_realized - target_prune_ratio)

        if curr_realized < target_prune_ratio:
            cand_realized = 1.0 - (curr_sum - align) / total_orig
            if abs(cand_realized - target_prune_ratio) >= curr_err - 1e-12:
                break
            eligible = [
                l for l in range(num_layers) if widths[l] - align >= min_widths[l]
            ]
            if not eligible:
                break
            best_layer = min(
                eligible,
                key=lambda l: (
                    abs(
                        float(sorted_desc[l][min(max(widths[l] - 1, 0), orig_widths[l] - 1)])
                        - best_tau
                    ),
                    float(sorted_desc[l][min(max(widths[l] - 1, 0), orig_widths[l] - 1)]),
                    -l,
                ),
            )
            widths[best_layer] -= align
        elif curr_realized > target_prune_ratio:
            cand_realized = 1.0 - (curr_sum + align) / total_orig
            if abs(cand_realized - target_prune_ratio) >= curr_err - 1e-12:
                break
            eligible = [
                l for l in range(num_layers) if widths[l] + align <= max_widths[l]
            ]
            if not eligible:
                break
            best_layer = min(
                eligible,
                key=lambda l: (
                    abs(
                        float(sorted_desc[l][min(max(widths[l], 0), orig_widths[l] - 1)])
                        - best_tau
                    ),
                    -float(sorted_desc[l][min(max(widths[l], 0), orig_widths[l] - 1)]),
                    l,
                ),
            )
            widths[best_layer] += align
        else:
            break

    return widths


def _distribute_tier_removals(
    removals: list[int],
    tier_indices: list[int],
    budget: int,
    max_rem: int,
) -> int:
    """Round-robin integer KV-head removals over ``tier_indices`` (deeper first)."""
    if budget <= 0 or not tier_indices or max_rem <= 0:
        return budget

    tier_cap = sum(max(0, max_rem - removals[i]) for i in tier_indices)
    alloc = min(budget, tier_cap)
    if alloc <= 0:
        return budget

    ordered = list(reversed(tier_indices))
    remaining = alloc
    while remaining > 0:
        progressed = False
        for idx in ordered:
            if remaining <= 0:
                break
            if removals[idx] < max_rem:
                removals[idx] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    return budget - alloc


def compute_layer_kv_heads(
    num_layers: int,
    orig_kv_heads: int,
    target_kv_prune_ratio: float,
    schedule: str = "gentle_middle",
    min_kv_heads: int | None = None,
) -> list[int]:
    """Compute per-layer surviving GQA KV head counts.

    Args:
        num_layers: Number of transformer layers in the model.
        orig_kv_heads: Original dense ``num_key_value_heads`` per layer (e.g. ``8``).
        target_kv_prune_ratio: Desired global fraction of KV head groups to remove
            in ``[0.0, 1.0)``.
        schedule: Allocation profile (``"gentle_middle"``, ``"uniform"``, or
            ``"linear_deep"``).
        min_kv_heads: Hard floor on surviving KV heads in any layer. Defaults to
            ``max(2, orig_kv_heads // 2)`` (clamped to ``orig_kv_heads`` if
            ``orig_kv_heads < 2``), never removing >50% of KV heads in a layer.

    Returns:
        List of ``num_layers`` integers in ``[min_kv_heads, orig_kv_heads]``.
    """
    if isinstance(num_layers, bool) or num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if isinstance(orig_kv_heads, bool) or orig_kv_heads <= 0:
        raise ValueError(f"orig_kv_heads must be positive, got {orig_kv_heads}")
    if not (0.0 <= target_kv_prune_ratio < 1.0):
        raise ValueError(
            f"target_kv_prune_ratio must be in [0.0, 1.0), got {target_kv_prune_ratio}"
        )
    if schedule not in SUPPORTED_GQA_SCHEDULES:
        raise ValueError(
            f"Unsupported GQA schedule '{schedule}'. "
            f"Supported schedules: {SUPPORTED_GQA_SCHEDULES}."
        )

    if min_kv_heads is None:
        resolved_min_kv = min(orig_kv_heads, max(2, orig_kv_heads // 2))
    else:
        if (
            isinstance(min_kv_heads, bool)
            or not isinstance(min_kv_heads, int)
            or min_kv_heads < 1
            or min_kv_heads > orig_kv_heads
        ):
            raise ValueError(
                f"min_kv_heads must be an int in [1, {orig_kv_heads}], got {min_kv_heads!r}"
            )
        resolved_min_kv = min_kv_heads

    if target_kv_prune_ratio == 0.0:
        return [int(orig_kv_heads)] * num_layers

    max_rem = orig_kv_heads - resolved_min_kv
    total_orig = num_layers * orig_kv_heads
    target_removals = int(round(target_kv_prune_ratio * total_orig))
    if target_removals <= 0 or max_rem <= 0:
        return [int(orig_kv_heads)] * num_layers

    removals = [0] * num_layers

    if schedule == "gentle_middle":
        # Bug fix (Milestone 1 Step 3 live Qwen3-1.7B Joint GQA+FFN run):
        # 1. Problem fixed: Tier-1-first allocation drained all 11 mid-deep layers
        #    (L15-L25) down to 5 and 4 KV heads (37.5%-50% attention cut, GQA
        #    rel-MSE 0.45-0.57) before pruning even 1 KV head from middle layers
        #    (L06-L14). Double-hitting L15-L25 with both heavy attention and 30%
        #    FFN cuts spiked Joint PPL to 74.8 and dropped ICL to 91.3% (1 loop).
        # 2. Method: Replaced drain-first tiering with smooth proportional
        #    weight-based allocation over eligible layers (shallow ~first 20% and
        #    last 2 layers strictly protected at weight 0.0; middle ~20%-55% at
        #    weight 0.75; mid-deep ~55%-92% at weight 1.25), solving a capped
        #    water-filling scale alpha + largest-remainder integer rounding and
        #    monotonic sorting across the eligible band. At 15% global KV prune
        #    on 28L/8KV, max per-layer KV cut drops from 50% (8->4) to 25% (8->6).
        # 3. Caveat: Keep middle and mid-deep KV pruning balanced whenever
        #    composing GQA pruning with FFN pruning on the same layers so no
        #    single mid-deep block suffers simultaneous >35% attention + FFN cuts.
        if num_layers <= 2:
            return [int(orig_kv_heads)] * num_layers
        if num_layers == 3:
            _distribute_tier_removals(removals, [1], target_removals, max_rem)
            return [orig_kv_heads - r for r in removals]

        # Protect first ~20% shallow layers and final 2 layers at full orig_kv_heads.
        shallow_end = max(1, int(round(0.20 * num_layers)))
        deep_end = num_layers - 2
        if shallow_end >= deep_end:
            return [int(orig_kv_heads)] * num_layers

        mid_split = max(shallow_end, min(deep_end, int(round(0.55 * num_layers))))
        eligible = list(range(shallow_end, deep_end))
        eligible_weights = [
            0.75 if idx < mid_split else 1.25 for idx in eligible
        ]
        effective_target = min(target_removals, len(eligible) * max_rem)

        lo = 0.0
        hi = float(max_rem) / min(eligible_weights) + 1.0
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            s = sum(min(float(max_rem), mid * w) for w in eligible_weights)
            if s < effective_target:
                lo = mid
            else:
                hi = mid
        alpha = 0.5 * (lo + hi)

        raw = [min(float(max_rem), alpha * w) for w in eligible_weights]
        band_removals = [int(math.floor(x)) for x in raw]
        rem = effective_target - sum(band_removals)
        while rem > 0:
            candidates = [
                i for i in range(len(eligible)) if band_removals[i] < max_rem
            ]
            if not candidates:
                break
            candidates.sort(
                key=lambda i: (raw[i] - band_removals[i], i), reverse=True
            )
            step_alloc = candidates[:rem]
            for pos in step_alloc:
                band_removals[pos] += 1
            rem -= len(step_alloc)

        # Preserve exact budget while guaranteeing monotonic ramp across middle -> mid-deep.
        band_removals.sort()
        for idx, r in zip(eligible, band_removals):
            removals[idx] = r
        return [orig_kv_heads - r for r in removals]

    if schedule == "uniform":
        _distribute_tier_removals(
            removals, list(range(num_layers)), target_removals, max_rem
        )
        return [orig_kv_heads - r for r in removals]

    # schedule == "linear_deep"
    weights = _build_schedule_weights(num_layers, "linear_deep")
    effective_target = min(target_removals, num_layers * max_rem)

    lo = 0.0
    hi = float(max_rem) / min(weights) + 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        s = sum(min(float(max_rem), mid * w) for w in weights)
        if s < effective_target:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)

    raw = [min(float(max_rem), alpha * w) for w in weights]
    removals = [int(math.floor(x)) for x in raw]
    rem = effective_target - sum(removals)
    if rem > 0:
        candidates = [i for i in range(num_layers) if removals[i] < max_rem]
        candidates.sort(key=lambda i: (raw[i] - removals[i], i), reverse=True)
        for idx in candidates[:rem]:
            removals[idx] += 1

    # Preserve exact sum while guaranteeing monotonic non-increasing KV heads with depth.
    removals.sort()
    return [orig_kv_heads - r for r in removals]


def expand_gqa_keep_indices_np(
    keep_kv_indices: Sequence[int],
    heads_per_group: int,
    head_dim: int,
) -> dict[str, np.ndarray]:
    """Expand surviving GQA KV group indices into exact weight-slicing index arrays.

    In Qwen3 / MLX GQA attention, query heads ``[g*G .. (g+1)*G - 1]`` share
    KV head ``g`` (where ``G = heads_per_group = n_heads // n_kv_heads``).

    Args:
        keep_kv_indices: Strictly ascending non-negative surviving KV head indices.
        heads_per_group: Number of query heads sharing each KV head (``G >= 1``).
        head_dim: Per-head channel dimension (e.g. ``128`` for Qwen3).

    Returns:
        Dictionary with ascending ``np.int64`` 1D arrays:
          - ``"kv_rows"``: Row indices for ``k_proj.weight`` and ``v_proj.weight`` (axis 0).
          - ``"q_rows"``: Row indices for ``q_proj.weight`` (axis 0) and column
            indices for ``o_proj.weight`` (axis 1).
          - ``"q_heads"``: Surviving query head indices.
    """
    if isinstance(heads_per_group, bool) or heads_per_group <= 0:
        raise ValueError(f"heads_per_group must be positive, got {heads_per_group!r}")
    if isinstance(head_dim, bool) or head_dim <= 0:
        raise ValueError(f"head_dim must be positive, got {head_dim!r}")

    keep_list: list[int] = []
    prev = -1
    for raw_idx in keep_kv_indices:
        if isinstance(raw_idx, (bool, np.bool_)):
            raise ValueError(f"keep_kv_indices must contain ints, got {raw_idx!r}")
        idx = int(raw_idx)
        if idx != raw_idx or idx < 0:
            raise ValueError(f"keep_kv_indices must contain non-negative ints, got {raw_idx!r}")
        if idx <= prev:
            raise ValueError(
                f"keep_kv_indices must be strictly ascending with no duplicates, got {list(keep_kv_indices)}"
            )
        keep_list.append(idx)
        prev = idx

    if not keep_list:
        raise ValueError("keep_kv_indices must be non-empty")

    group_width = heads_per_group * head_dim
    kv_rows = np.concatenate(
        [np.arange(g * head_dim, (g + 1) * head_dim, dtype=np.int64) for g in keep_list]
    )
    q_rows = np.concatenate(
        [
            np.arange(g * group_width, (g + 1) * group_width, dtype=np.int64)
            for g in keep_list
        ]
    )
    q_heads = np.concatenate(
        [
            np.arange(g * heads_per_group, (g + 1) * heads_per_group, dtype=np.int64)
            for g in keep_list
        ]
    )
    return {
        "kv_rows": kv_rows,
        "q_rows": q_rows,
        "q_heads": q_heads,
    }


def validate_pruned_config(cfg: dict[str, Any]) -> None:
    """Validate an Illmined ``pruned_config.json`` dictionary.

    Raises:
        ValueError: If any required key is missing, malformed, or violates
            structural / quantization invariants.
    """
    if not isinstance(cfg, dict):
        raise ValueError(f"pruned_config must be a dict, got {type(cfg).__name__}")

    required_keys = (
        "schema_version",
        "base_model",
        "kept_layer_indices",
        "layer_intermediate_sizes",
        "layer_kv_heads",
        "layer_q_heads",
        "quantization",
    )
    missing = [k for k in required_keys if k not in cfg]
    if missing:
        raise ValueError(f"pruned_config missing required keys: {missing}")

    if not isinstance(cfg["schema_version"], str) or not cfg["schema_version"].strip():
        raise ValueError("pruned_config['schema_version'] must be a non-empty string")

    if not isinstance(cfg["base_model"], str) or not cfg["base_model"].strip():
        raise ValueError("pruned_config['base_model'] must be a non-empty string")

    kept = cfg["kept_layer_indices"]
    if not isinstance(kept, list) or len(kept) == 0:
        raise ValueError("pruned_config['kept_layer_indices'] must be a non-empty list")

    prev = -1
    for idx in kept:
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            raise ValueError(
                f"kept_layer_indices must contain non-negative ints, got {idx!r}"
            )
        if idx <= prev:
            raise ValueError(
                f"kept_layer_indices must be strictly increasing, got {kept}"
            )
        prev = idx

    num_layers = len(kept)
    if "num_layers" in cfg:
        if isinstance(cfg["num_layers"], bool) or cfg["num_layers"] != num_layers:
            raise ValueError(
                f"pruned_config['num_layers'] ({cfg['num_layers']!r}) does not match "
                f"len(kept_layer_indices) ({num_layers})"
            )

    for field in ("layer_intermediate_sizes", "layer_kv_heads", "layer_q_heads"):
        vals = cfg[field]
        if not isinstance(vals, list) or len(vals) != num_layers:
            raise ValueError(
                f"pruned_config['{field}'] must be a list of length {num_layers}"
            )
        for v in vals:
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(
                    f"pruned_config['{field}'] must contain positive ints, got {v!r}"
                )

    for layer_i, (n_q, n_kv) in enumerate(
        zip(cfg["layer_q_heads"], cfg["layer_kv_heads"])
    ):
        if n_q % n_kv != 0:
            raise ValueError(
                f"Layer {layer_i} violates GQA divisibility: "
                f"layer_q_heads={n_q} is not divisible by layer_kv_heads={n_kv}"
            )

    quant = cfg["quantization"]
    if quant is not None:
        if not isinstance(quant, dict):
            raise ValueError(
                "pruned_config['quantization'] must be None or a dict"
            )
        bits = quant.get("bits")
        group_size = quant.get("group_size")
        if isinstance(bits, bool) or not isinstance(bits, int) or bits not in (2, 3, 4, 6, 8):
            raise ValueError(
                f"pruned_config['quantization']['bits'] must be one of (2, 3, 4, 6, 8), got {bits!r}"
            )
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
            raise ValueError(
                f"pruned_config['quantization']['group_size'] must be a positive int, got {group_size!r}"
            )
        mode = quant.get("mode", "affine")
        if not isinstance(mode, str) or not mode.strip():
            raise ValueError("pruned_config['quantization']['mode'] must be a non-empty string")

        for layer_i, inter in enumerate(cfg["layer_intermediate_sizes"]):
            if inter % group_size != 0:
                raise ValueError(
                    f"Layer {layer_i} intermediate_size={inter} is not divisible by "
                    f"quantization group_size={group_size}"
                )

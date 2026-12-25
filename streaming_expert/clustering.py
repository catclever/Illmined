"""Pure-NumPy 64-aligned micro-expert clustering, keep schedules, and routing math.

This module intentionally contains ZERO ``mlx`` or ``mlx_lm`` imports so all
partitioning, scoring, progressive budget allocation, and topic-drift hot-swap
decisions are 100% deterministic and unit-testable in CPU-only environments.
"""

from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np

ClusterMode = Literal["weight_cosine", "norm", "coactivation"]
KeepPolicy = Literal["progressive", "uniform"]


def validate_expert_partition(
    intermediate_size: int,
    num_experts: int,
    group_size: int = 64,
) -> int:
    """Validate 64-aligned balanced micro-expert partitioning and return ``expert_width``.

    MLX 4-bit quantization (``group_size=64``) packs ``down_proj`` (shape ``[D, I]``)
    along the ``I`` dimension in independent 64-channel groups. Every micro-expert
    must therefore own an exact multiple of ``group_size`` channels so experts can
    be sliced, stored, and concatenated natively in 4-bit without dequantization.
    """
    inter = int(intermediate_size)
    n_exp = int(num_experts)
    gsize = int(group_size)

    if inter <= 0:
        raise ValueError(f"intermediate_size must be > 0, got {intermediate_size}")
    if n_exp <= 0:
        raise ValueError(f"num_experts must be > 0, got {num_experts}")
    if gsize <= 0:
        raise ValueError(f"group_size must be > 0, got {group_size}")
    if inter % n_exp != 0:
        raise ValueError(
            f"intermediate_size ({inter}) must be divisible by num_experts ({n_exp})"
        )
    expert_width = inter // n_exp
    if expert_width % gsize != 0:
        raise ValueError(
            f"expert_width ({expert_width} = {inter} // {n_exp}) must be divisible "
            f"by group_size ({gsize}) for native 4-bit group alignment"
        )
    return expert_width


def _l2_normalize_rows(mat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    out = arr / safe_norms
    zero_mask = (norms[:, 0] <= eps)
    if np.any(zero_mask):
        out[zero_mask] = 0.0
        out[zero_mask, 0] = 1.0
    return out


def _kmeans_pp_init_spherical(
    feat: np.ndarray,
    num_experts: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Deterministic spherical k-means++ seeding on L2-normalized rows ``feat``."""
    n_rows, dim = feat.shape
    centroids = np.empty((num_experts, dim), dtype=np.float32)
    first_idx = int(rng.integers(0, n_rows))
    centroids[0] = feat[first_idx]
    # Track max cosine similarity to any chosen centroid; distance = 1 - max_sim.
    max_sim = feat @ centroids[0]

    for c in range(1, num_experts):
        dist = np.clip(1.0 - max_sim, 0.0, 2.0)
        probs = dist * dist
        total = float(np.sum(probs))
        if total <= 1e-12 or not np.isfinite(total):
            idx = int(rng.integers(0, n_rows))
        else:
            probs /= total
            idx = int(rng.choice(n_rows, p=probs))
        centroids[c] = feat[idx]
        sim_c = feat @ centroids[c]
        np.maximum(max_sim, sim_c, out=max_sim)

    return centroids


def _balanced_assign_from_sims(
    sims: np.ndarray,
    expert_width: int,
) -> np.ndarray:
    """Assign every row in ``sims`` (shape ``[I, E]``) to an expert with exact capacity.

    Uses margin-prioritized greedy assignment (rows with the sharpest preference
    between top-1 and top-2 experts choose first) with fast overflow resolution so
    ``I = 12288, E = 64`` completes in a few milliseconds in pure NumPy/Python.
    """
    n_rows, n_exp = sims.shape
    if n_exp == 1:
        return np.zeros(n_rows, dtype=np.int32)

    # Top-2 per row via O(E) argpartition.
    top2_idx = np.argpartition(-sims, 1, axis=1)[:, :2]
    row_arange = np.arange(n_rows)
    s0 = sims[row_arange, top2_idx[:, 0]]
    s1 = sims[row_arange, top2_idx[:, 1]]
    swap = s1 > s0
    best_c = np.where(swap, top2_idx[:, 1], top2_idx[:, 0])
    margin = np.abs(s0 - s1)

    order = np.argsort(-margin, kind="mergesort")
    labels = np.full(n_rows, -1, dtype=np.int32)
    counts = [0] * n_exp
    overflow: list[int] = []

    best_c_list = best_c.tolist()
    for idx in order.tolist():
        c = best_c_list[idx]
        if counts[c] < expert_width:
            labels[idx] = c
            counts[c] += 1
        else:
            overflow.append(idx)

    if overflow:
        overflow_arr = np.asarray(overflow, dtype=np.int32)
        open_clusters = [c for c in range(n_exp) if counts[c] < expert_width]
        open_arr = np.asarray(open_clusters, dtype=np.int32)
        sub_sims = sims[overflow_arr][:, open_arr]
        ranked_local = np.argsort(-sub_sims, axis=1, kind="mergesort")

        open_list = open_clusters
        for pos, row_idx in enumerate(overflow):
            for local_col in ranked_local[pos].tolist():
                c = open_list[local_col]
                if counts[c] < expert_width:
                    labels[row_idx] = c
                    counts[c] += 1
                    break

    return labels


def _compute_expert_centroids_from_gate(
    gate_norm: np.ndarray,
    permutation: np.ndarray,
    num_experts: int,
    expert_width: int,
) -> np.ndarray:
    """Compute L2-normalized per-expert centroids from ``gate_norm`` in grouped order."""
    grouped = gate_norm[permutation].reshape(num_experts, expert_width, -1)
    means = np.mean(grouped, axis=1, dtype=np.float32)
    return _l2_normalize_rows(means)


def cluster_ffn_neurons_np(
    gate_weight: np.ndarray,
    up_weight: np.ndarray | None = None,
    *,
    num_experts: int = 64,
    group_size: int = 64,
    mode: ClusterMode = "weight_cosine",
    coact_features: np.ndarray | None = None,
    seed: int = 42,
    max_iters: int = 15,
) -> dict[str, np.ndarray]:
    """Partition ``I`` FFN neurons into ``E`` 64-aligned balanced micro-experts.

    Args:
        gate_weight: 2D array of shape ``(I, D)`` (used both for weight-space
            clustering and for computing runtime drift-router centroids ``[E, D]``).
        up_weight: Optional 2D array of shape ``(I, D)`` to concatenate with
            ``gate_weight`` when clustering in ``weight_cosine`` mode.
        num_experts: Number of micro-experts ``E``.
        group_size: Native MLX quantization group size (default 64).
        mode: One of ``"weight_cosine"`` (balanced spherical K-means on weights),
            ``"norm"`` (balanced L2-norm bucketing), or ``"coactivation"``
            (balanced spherical K-means on ``coact_features`` ``[I, M]`` so
            co-firing neurons share the same 64-channel micro-expert).
        coact_features: Optional 2D array of shape ``(I, M)`` containing
            calibration activation signatures per neuron for ``"coactivation"`` mode.
        seed: Deterministic PRNG seed.
        max_iters: Maximum spherical K-means iterations (>= 1).

    Returns:
        Dictionary with:
          - ``"permutation"``: ``(I,)`` ``int32`` bijective index permutation in
            grouped expert order ``[e * expert_width .. (e+1) * expert_width)``.
          - ``"centroids"``: ``(E, D)`` ``float32`` L2-normalized mean of
            ``gate_weight`` rows for each expert (used for runtime drift routing).
    """
    gate_arr = np.asarray(gate_weight, dtype=np.float32)
    if gate_arr.ndim != 2:
        raise ValueError(f"gate_weight must be 2D (I, D), got shape {gate_arr.shape}")
    inter_size, hidden_dim = gate_arr.shape
    expert_width = validate_expert_partition(inter_size, num_experts, group_size)

    if up_weight is not None:
        up_arr = np.asarray(up_weight, dtype=np.float32)
        if up_arr.shape != gate_arr.shape:
            raise ValueError(
                f"up_weight shape {up_arr.shape} must match gate_weight shape {gate_arr.shape}"
            )
    else:
        up_arr = None

    if mode not in ("weight_cosine", "norm", "coactivation"):
        raise ValueError(f"Unsupported cluster mode {mode!r}")
    if max_iters < 1:
        raise ValueError(f"max_iters must be >= 1, got {max_iters}")

    gate_norm = _l2_normalize_rows(gate_arr)

    if mode == "norm":
        if up_arr is not None:
            norms = np.sqrt(
                np.sum(gate_arr * gate_arr, axis=1) + np.sum(up_arr * up_arr, axis=1)
            )
        else:
            norms = np.linalg.norm(gate_arr, axis=1)
        permutation = np.argsort(-norms, kind="mergesort").astype(np.int32)
        centroids = _compute_expert_centroids_from_gate(
            gate_norm, permutation, num_experts, expert_width
        )
        return {"permutation": permutation, "centroids": centroids}

    # Spherical balanced K-means ("weight_cosine" or "coactivation").
    if mode == "coactivation" and coact_features is not None:
        coact_arr = np.asarray(coact_features, dtype=np.float32)
        if coact_arr.ndim != 2 or coact_arr.shape[0] != inter_size or coact_arr.shape[1] < 1:
            raise ValueError(
                f"coact_features must be 2D ({inter_size}, M>=1), got shape {coact_arr.shape}"
            )
        feat = _l2_normalize_rows(coact_arr)
    elif up_arr is not None and mode == "weight_cosine":
        up_norm = _l2_normalize_rows(up_arr)
        feat = np.concatenate([gate_norm, up_norm], axis=1) * np.float32(0.70710678)
    else:
        feat = gate_norm

    rng = np.random.default_rng(int(seed))
    if num_experts == 1:
        permutation = np.arange(inter_size, dtype=np.int32)
        centroids = _compute_expert_centroids_from_gate(
            gate_norm, permutation, num_experts, expert_width
        )
        return {"permutation": permutation, "centroids": centroids}

    feat_centroids = _kmeans_pp_init_spherical(feat, num_experts, rng)

    # Run fast soft-balanced spherical K-means iterations using vectorized dual
    # potentials, followed by exact capacity-constrained balanced assignment.
    dual_bias = np.zeros(num_experts, dtype=np.float32)
    prev_labels: np.ndarray | None = None

    for it in range(max_iters):
        sims = feat @ feat_centroids.T  # (I, E)
        if it == max_iters - 1:
            labels = _balanced_assign_from_sims(sims, expert_width)
        else:
            # Fast dual-potential balancing step so centroids stay well-spread
            # without starving any expert capacity.
            adj = sims + dual_bias[None, :]
            labels = np.argmax(adj, axis=1).astype(np.int32)
            counts = np.bincount(labels, minlength=num_experts).astype(np.float32)
            rel_err = (float(expert_width) - counts) / float(expert_width)
            dual_bias = np.clip(dual_bias + 0.08 * rel_err, -0.5, 0.5)

            # Reseed any empty cluster from the least-well-represented row.
            empty_ids = np.flatnonzero(counts == 0)
            if empty_ids.size > 0:
                best_sim = sims[np.arange(inter_size), labels]
                worst_rows = np.argsort(best_sim)[: empty_ids.size]
                for c_id, r_id in zip(empty_ids.tolist(), worst_rows.tolist()):
                    labels[r_id] = c_id

            if prev_labels is not None and np.array_equal(labels, prev_labels):
                # Converged early; finalize with exact balanced assignment.
                labels = _balanced_assign_from_sims(sims, expert_width)
                break
            prev_labels = labels

        # Recompute normalized centroids via BLAS matmul (orders of magnitude faster
        # than unbuffered np.add.at for Qwen3-8B's 12288 x 4096 matrices).
        one_hot = np.zeros((num_experts, inter_size), dtype=np.float32)
        one_hot[labels, np.arange(inter_size)] = 1.0
        new_centroids = one_hot @ feat
        feat_centroids = _l2_normalize_rows(new_centroids)

    # Final exact-capacity safety guard if loop exited via early convergence.
    final_counts = np.bincount(labels, minlength=num_experts)
    if not np.all(final_counts == expert_width):
        sims = feat @ feat_centroids.T
        labels = _balanced_assign_from_sims(sims, expert_width)

    # Build deterministic grouped permutation: stable sort by cluster ID preserves
    # ascending original neuron indices within each expert.
    permutation = np.argsort(labels, kind="mergesort").astype(np.int32)
    centroids = _compute_expert_centroids_from_gate(
        gate_norm, permutation, num_experts, expert_width
    )
    return {
        "permutation": permutation,
        "centroids": centroids,
    }


def compute_layer_keep_counts_np(
    num_layers: int,
    num_experts: int,
    *,
    keep_ratio: float = 0.45,
    protect_first: int = 4,
    protect_last: int = 1,
    policy: KeepPolicy = "progressive",
    min_keep_experts: int = 4,
) -> list[int]:
    """Compute exact per-layer resident micro-expert counts ``K_l``.

    Protected boundary layers (``i < protect_first`` or
    ``i >= num_layers - protect_last``) always retain all ``num_experts``.
    Streaming middle layers follow either ``"uniform"`` or ``"progressive"``
    (shallow-middle ~1.2x wider, deep-middle ~0.8x sparser, monotonically
    non-increasing) while conserving total kept experts across streaming layers
    to match ``round(num_streaming * num_experts * keep_ratio)``.
    """
    n_layers = int(num_layers)
    n_exp = int(num_experts)
    p_first = int(protect_first)
    p_last = int(protect_last)
    min_k = int(min_keep_experts)

    if n_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if n_exp < 1:
        raise ValueError(f"num_experts must be >= 1, got {num_experts}")
    if not (0.0 < float(keep_ratio) <= 1.0):
        raise ValueError(f"keep_ratio must be in (0.0, 1.0], got {keep_ratio}")
    if p_first < 0 or p_last < 0:
        raise ValueError(
            f"protect_first ({protect_first}) and protect_last ({protect_last}) must be >= 0"
        )
    if min_k < 1:
        raise ValueError(f"min_keep_experts must be >= 1, got {min_keep_experts}")
    if policy not in ("progressive", "uniform"):
        raise ValueError(f"Unsupported policy {policy!r}; expected 'progressive' or 'uniform'")

    streaming_indices = [
        i for i in range(n_layers) if i >= p_first and i < n_layers - p_last
    ]
    counts = [n_exp] * n_layers
    m = len(streaming_indices)
    if m == 0:
        return counts

    eff_min = min(min_k, n_exp)
    target_total = int(round(m * n_exp * float(keep_ratio)))
    target_total = max(m * eff_min, min(m * n_exp, target_total))

    if policy == "uniform":
        base = target_total // m
        rem = target_total % m
        stream_counts = [base + (1 if j < rem else 0) for j in range(m)]
    else:
        # Progressive shallow-wider (~1.2x) to deep-sparser (~0.8x) profile.
        if m == 1:
            raw_weights = np.array([1.0], dtype=np.float64)
        else:
            t = np.linspace(0.0, 1.0, m, dtype=np.float64)
            raw_weights = 1.2 - 0.4 * t

        # Bisection water-filling so clipped continuous allocations sum exactly to target_total.
        lo, hi = 0.0, float(n_exp) * 4.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            alloc = np.clip(raw_weights * mid, float(eff_min), float(n_exp))
            if float(np.sum(alloc)) < float(target_total):
                lo = mid
            else:
                hi = mid
        alloc = np.clip(raw_weights * 0.5 * (lo + hi), float(eff_min), float(n_exp))

        floors = np.floor(alloc).astype(np.int64)
        floors = np.clip(floors, eff_min, n_exp)
        deficit = int(target_total - int(np.sum(floors)))

        if deficit > 0:
            frac = alloc - floors
            order = np.argsort(-frac, kind="mergesort")
            for idx in order.tolist():
                if deficit <= 0:
                    break
                if floors[idx] < n_exp:
                    floors[idx] += 1
                    deficit -= 1
        elif deficit < 0:
            frac = alloc - floors
            order = np.argsort(frac, kind="mergesort")
            for idx in order.tolist():
                if deficit >= 0:
                    break
                if floors[idx] > eff_min:
                    floors[idx] -= 1
                    deficit += 1

        # Sorting descending guarantees exact sum, exact [eff_min, n_exp] bounds,
        # and strict shallow-to-deep non-increasing monotonicity.
        stream_counts = sorted((int(x) for x in floors.tolist()), reverse=True)

    for layer_idx, k in zip(streaming_indices, stream_counts):
        counts[layer_idx] = int(k)
    return counts


def compute_token_weights_np(
    seq_len: int,
    *,
    bos_weight: float = 4.0,
    tail_window: int = 32,
    tail_weight: float = 3.0,
) -> np.ndarray:
    """Compute normalized token importance weights with BOS sink + tail question boost.

    Position 0 receives ``bos_weight`` (honoring Qwen3's BOS attention-sink law),
    the trailing ``tail_window`` tokens receive ``tail_weight`` (anchoring the
    user's query & generation boundary), and interior tokens receive ``1.0``.
    Normalized to sum to ``1.0``.
    """
    n = int(seq_len)
    if n < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if bos_weight <= 0.0:
        raise ValueError(f"bos_weight must be > 0, got {bos_weight}")
    if tail_window < 0:
        raise ValueError(f"tail_window must be >= 0, got {tail_window}")
    if tail_weight <= 0.0:
        raise ValueError(f"tail_weight must be > 0, got {tail_weight}")

    w = np.ones(n, dtype=np.float32)
    if tail_window > 0:
        tail_start = max(0, n - int(tail_window))
        w[tail_start:] = np.float32(tail_weight)
    w[0] = np.float32(max(float(bos_weight), float(w[0])))
    w /= np.sum(w, dtype=np.float64).astype(np.float32)
    return w


def score_experts_from_act_sq_np(
    weighted_act_sq: np.ndarray,
    down_col_norm_sq: np.ndarray,
    num_experts: int,
) -> np.ndarray:
    """Compute exact output-norm contribution score per micro-expert.

    For each expert ``e`` covering channels ``j in e``:
        ``score[e] = sum_{j in e} weighted_act_sq[j] * ||W_down[:, j]||_2^2``
    """
    n_exp = int(num_experts)
    if n_exp < 1:
        raise ValueError(f"num_experts must be >= 1, got {num_experts}")

    act = np.asarray(weighted_act_sq, dtype=np.float64).reshape(-1)
    norms = np.asarray(down_col_norm_sq, dtype=np.float64).reshape(-1)
    if act.size != norms.size:
        raise ValueError(
            f"weighted_act_sq size ({act.size}) must match down_col_norm_sq size ({norms.size})"
        )
    if act.size == 0 or act.size % n_exp != 0:
        raise ValueError(
            f"Channel count ({act.size}) must be positive and divisible by num_experts ({n_exp})"
        )

    contrib = (act * norms).reshape(n_exp, -1)
    return np.sum(contrib, axis=1).astype(np.float32)


def plan_hot_swap_np(
    resident_ids: Sequence[int],
    resident_scores: Sequence[float] | np.ndarray | None,
    router_scores: Sequence[float] | np.ndarray,
    *,
    drift_ratio: float = 1.25,
    max_swap_frac: float = 0.25,
    min_swap_count: int = 1,
) -> tuple[list[int], list[int], list[int]]:
    """Plan surgical dormant-to-resident expert hot-swap while keeping count ``K`` fixed.

    Compares the hottest dormant experts' ``router_scores`` against the coldest
    resident experts' ``resident_scores``. A swap pair ``(cold -> hot)`` triggers
    only when ``hot_score > max(cold_score, 0.0) * drift_ratio`` and
    ``hot_score > 0.0``. When fewer than ``min_swap_count`` pairs qualify, returns
    empty ``fetch_ids`` and ``evict_ids`` (guaranteeing zero SSD I/O on
    same-topic turns).

    Returns:
        ``(new_resident_ids_sorted, fetch_ids_sorted, evict_ids_sorted)``
    """
    r_scores = np.asarray(router_scores, dtype=np.float64).reshape(-1)
    num_experts = int(r_scores.size)
    if num_experts < 1:
        raise ValueError("router_scores must be non-empty")
    if drift_ratio < 1.0:
        raise ValueError(f"drift_ratio must be >= 1.0, got {drift_ratio}")
    if max_swap_frac < 0.0 or max_swap_frac > 1.0:
        raise ValueError(f"max_swap_frac must be in [0.0, 1.0], got {max_swap_frac}")
    if min_swap_count < 0:
        raise ValueError(f"min_swap_count must be >= 0, got {min_swap_count}")

    res_list = [int(eid) for eid in resident_ids]
    k = len(res_list)
    if len(set(res_list)) != k:
        raise ValueError("resident_ids must contain distinct expert IDs")
    for eid in res_list:
        if eid < 0 or eid >= num_experts:
            raise ValueError(f"resident expert ID {eid} out of bounds [0, {num_experts})")

    sorted_cur = sorted(res_list)
    if k == 0 or k >= num_experts or max_swap_frac == 0.0:
        return sorted_cur, [], []

    if resident_scores is None:
        res_score_arr = r_scores[np.asarray(res_list, dtype=np.int64)]
    else:
        res_score_arr = np.asarray(resident_scores, dtype=np.float64).reshape(-1)
        if res_score_arr.size != k:
            raise ValueError(
                f"resident_scores length ({res_score_arr.size}) must match "
                f"resident_ids length ({k})"
            )

    resident_set = set(res_list)
    dormant_pairs = [
        (float(r_scores[eid]), eid) for eid in range(num_experts) if eid not in resident_set
    ]
    # Hottest dormant first (tie-break by smaller ID for determinism).
    dormant_pairs.sort(key=lambda pair: (-pair[0], pair[1]))

    # Coldest resident first (tie-break by smaller ID for determinism).
    resident_pairs = [
        (float(score), eid) for eid, score in zip(res_list, res_score_arr.tolist())
    ]
    resident_pairs.sort(key=lambda pair: (pair[0], pair[1]))

    max_swaps = min(
        max(1, int(math.floor(k * float(max_swap_frac)))),
        k,
        len(dormant_pairs),
    )

    fetch_ids: list[int] = []
    evict_ids: list[int] = []
    for p in range(max_swaps):
        cold_score, cold_id = resident_pairs[p]
        hot_score, hot_id = dormant_pairs[p]
        threshold = max(cold_score, 0.0) * float(drift_ratio)
        if hot_score > 0.0 and hot_score > threshold:
            fetch_ids.append(hot_id)
            evict_ids.append(cold_id)
        else:
            break

    if len(fetch_ids) < int(min_swap_count) or not fetch_ids:
        return sorted_cur, [], []

    new_resident = sorted((resident_set - set(evict_ids)) | set(fetch_ids))
    return new_resident, sorted(fetch_ids), sorted(evict_ids)


def compute_output_scale_alpha_np(
    y_sparse: np.ndarray,
    y_dense: np.ndarray,
    *,
    min_alpha: float = 0.85,
    max_alpha: float = 1.40,
) -> float:
    """Compute optimal least-squares residual-energy compensation scalar ``alpha_l``.

    Finds ``alpha = argmin_a ||a * y_sparse - y_dense||_2^2 = <y_sparse, y_dense> / (||y_sparse||_2^2 + 1e-8)``
    clipped to ``[min_alpha, max_alpha]`` so pruning 50–60% of FFN micro-experts
    does not systematically attenuate residual stream variance across 24–36 layers.
    """
    if min_alpha <= 0.0 or max_alpha < min_alpha:
        raise ValueError(f"Invalid alpha bounds [{min_alpha}, {max_alpha}]")

    ys = np.asarray(y_sparse, dtype=np.float64).reshape(-1)
    yd = np.asarray(y_dense, dtype=np.float64).reshape(-1)
    if ys.size != yd.size:
        raise ValueError(
            f"y_sparse size ({ys.size}) must match y_dense size ({yd.size})"
        )
    if ys.size == 0:
        return 1.0

    denom = float(np.dot(ys, ys))
    if denom <= 1e-12 or not math.isfinite(denom):
        return 1.0
    numer = float(np.dot(ys, yd))
    if not math.isfinite(numer):
        return 1.0

    alpha = numer / (denom + 1e-8)
    return float(min(float(max_alpha), max(float(min_alpha), alpha)))


def _unit_mean_normalize_nonneg(arr: np.ndarray) -> np.ndarray:
    x = np.maximum(np.asarray(arr, dtype=np.float64).reshape(-1), 0.0)
    mean_val = float(np.mean(x)) if x.size > 0 else 0.0
    if mean_val <= 1e-12 or not math.isfinite(mean_val):
        return np.ones_like(x)
    return x / mean_val


def blend_prompt_and_prior_scores_np(
    prompt_scores: np.ndarray,
    base_prior: np.ndarray | None,
    prompt_len: int,
    *,
    min_prior_weight: float = 0.20,
    short_prompt_prior_weight: float = 0.50,
    short_prompt_tokens: int = 128,
) -> np.ndarray:
    """Blend prompt-specific expert scores with universal bilingual/ChatML ``base_prior``.

    Linearly interpolates the prior weight from ``short_prompt_prior_weight``
    (for short prompts ``<= 32`` tokens like MT-Bench Q81, protecting universal
    grammar and ChatML anti-loop experts) down to ``min_prior_weight`` (for long
    prompts ``>= short_prompt_tokens``, letting context-specific factual experts
    dominate).
    """
    p = np.asarray(prompt_scores, dtype=np.float64).reshape(-1)
    if p.size == 0:
        raise ValueError("prompt_scores must be non-empty")
    if base_prior is None:
        return p.astype(np.float32)

    b = np.asarray(base_prior, dtype=np.float64).reshape(-1)
    if b.size != p.size:
        raise ValueError(
            f"base_prior size ({b.size}) must match prompt_scores size ({p.size})"
        )
    if not (0.0 <= float(min_prior_weight) <= 1.0):
        raise ValueError(f"min_prior_weight must be in [0, 1], got {min_prior_weight}")
    if not (0.0 <= float(short_prompt_prior_weight) <= 1.0):
        raise ValueError(
            f"short_prompt_prior_weight must be in [0, 1], got {short_prompt_prior_weight}"
        )

    lo_len = 32.0
    hi_len = float(max(33, int(short_prompt_tokens)))
    plen = float(max(1, int(prompt_len)))
    if plen <= lo_len:
        prior_w = float(short_prompt_prior_weight)
    elif plen >= hi_len:
        prior_w = float(min_prior_weight)
    else:
        t = (plen - lo_len) / (hi_len - lo_len)
        prior_w = float(short_prompt_prior_weight) + t * (
            float(min_prior_weight) - float(short_prompt_prior_weight)
        )

    p_norm = _unit_mean_normalize_nonneg(p)
    b_norm = _unit_mean_normalize_nonneg(b)
    blended = (1.0 - prior_w) * p_norm + prior_w * b_norm
    return blended.astype(np.float32)


def blend_multiturn_expert_scores_np(
    new_scores: np.ndarray,
    prev_scores: np.ndarray | None,
    *,
    prev_decay: float = 0.75,
) -> np.ndarray:
    """Blend new-turn expert scores with decayed previous-turn scores via ``max``.

    Preserves both old-topic and new-topic salient micro-experts under the exact
    same bounded resident count ``K`` across multi-turn topic drifts.
    """
    if not (0.0 <= float(prev_decay) <= 1.0):
        raise ValueError(f"prev_decay must be in [0, 1], got {prev_decay}")
    new_norm = _unit_mean_normalize_nonneg(new_scores)
    if prev_scores is None:
        return new_norm.astype(np.float32)
    prev_arr = np.asarray(prev_scores, dtype=np.float64).reshape(-1)
    if prev_arr.size != new_norm.size:
        raise ValueError(
            f"prev_scores size ({prev_arr.size}) must match new_scores size ({new_norm.size})"
        )
    prev_norm = _unit_mean_normalize_nonneg(prev_arr)
    return np.maximum(new_norm, float(prev_decay) * prev_norm).astype(np.float32)


def should_use_dense_turn_prefill(
    new_token_count: int,
    *,
    dense_turn_token_threshold: int = 64,
    force_full_stream_on_drift: bool = False,
) -> bool:
    """Decide whether a follow-up turn requires 100% Dense Streaming Prefill.

    Honors Graveyard Anti-Pattern 2 (never run substantial new-knowledge Prefill
    through a 50%-pruned MLP): follow-up turns with ``>= dense_turn_token_threshold``
    new tokens run layer-by-layer 100% Dense Streaming Prefill while preserving
    the existing KV cache; short follow-up turns use zero-full-read centroid
    hot-swapping.
    """
    if force_full_stream_on_drift:
        return True
    if int(dense_turn_token_threshold) <= 0:
        return True
    return int(new_token_count) >= int(dense_turn_token_threshold)


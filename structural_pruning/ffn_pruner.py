"""Dimension 1: Qwen3 64-aligned FFN structured width pruning + reconstruction.

Combines:
1. Magnitude x Activation RMS channel importance scoring (``rank_ffn_channels_np``)
   and single-pass robust residual-normalized per-layer sensitivity profiling
   (``profile_qwen3_ffn_sensitivity``).
2. ``Putri`` sequential closed-form Ridge regression update for ``down_proj``
   (``solve_ridge_update_np``), aligning each pruned layer's output directly to
   the original dense trajectory ``H_dense_next`` to compensate both current-layer
   pruning error and upstream drift (can be disabled via ``use_ridge=False`` for
   clean 3-tier ablation studies).
3. Optional ``Free-Lunch`` single-block local ``AdamW`` reconstruction (default
   disabled ``recon_steps=0`` per empirical 3-tier ablation showing Tier-2
   Residual Putri Ridge generalizes strictly better under fast calibration
   budgets; can be enabled via ``recon_steps > 0``).

All pure-NumPy/SciPy math solvers sit at top level with ZERO ``mlx`` imports so
unit tests can run cleanly without a Metal GPU.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
from scipy import linalg as scipy_linalg


def rank_ffn_channels_np(
    rms_act: np.ndarray,
    down_col_norms: np.ndarray,
    keep_k: int,
) -> np.ndarray:
    """Select top ``keep_k`` surviving FFN channels by ``rms_act * down_col_norms``.

    Args:
        rms_act: 1D array of shape ``(D_inter,)`` containing per-channel RMS
            post-SwiGLU activations ``sqrt(mean(z^2))``.
        down_col_norms: 1D array of shape ``(D_inter,)`` containing L2 norms of
            ``down_proj.weight`` columns.
        keep_k: Number of channels to retain (``1 <= keep_k <= D_inter``).

    Returns:
        1D ``np.int64`` array of length ``keep_k`` sorted in ascending index order
        (preserving memory locality when slicing weight matrices).
    """
    rms = np.asarray(rms_act, dtype=np.float64)
    norms = np.asarray(down_col_norms, dtype=np.float64)

    if rms.ndim != 1 or norms.ndim != 1:
        raise ValueError(
            f"rms_act and down_col_norms must be 1D, got shapes {rms.shape} and {norms.shape}"
        )
    if rms.shape != norms.shape:
        raise ValueError(
            f"Shape mismatch between rms_act {rms.shape} and down_col_norms {norms.shape}"
        )

    total_channels = rms.shape[0]
    if keep_k <= 0 or keep_k > total_channels:
        raise ValueError(
            f"keep_k must be in [1, {total_channels}], got {keep_k}"
        )

    if keep_k == total_channels:
        return np.arange(total_channels, dtype=np.int64)

    importance = rms * norms
    importance = np.nan_to_num(
        importance,
        nan=-np.inf,
        posinf=np.finfo(np.float64).max,
        neginf=-np.inf,
    )

    # Stable descending sort so ties break deterministically by lower index.
    top_indices = np.argsort(-importance, kind="mergesort")[:keep_k]
    return np.sort(top_indices).astype(np.int64)


# Bug fix (Milestone 1 Step 2 empirical Qwen3-1.7B smoke test):
# 1. Problem fixed: Zero-centered Ridge `(X^T X + damp*I) W^T = X^T Y` blew up
#    Layer 02 MSE 10x (0.00543 -> 0.05605) because massive BOS/attention-sink
#    activations inflated `mean(diag(X^T X))`, causing heavy shrinkage of W
#    toward 0 instead of toward the sliced pretrained weights W_0.
# 2. Method: Added Residual Ridge (Putri delta form) when `w0` is provided:
#    solve `(X_P^T X_P + damp*I) dW^T = X_P^T Y - (X_P^T X_P) W_0^T` in float64
#    and return `W_0 + dW`. As damping grows, `dW -> 0` and W stays anchored
#    near W_0 rather than collapsing to zero. Backward-compatible when `w0=None`.
# 3. Caveat: Always pass the sliced pretrained weight `w0` of shape `(D_out, P)`
#    in live pruning passes, and include token position 0 when forming `xtx`/`xty`.
def solve_ridge_update_np(
    xtx: np.ndarray,
    xty: np.ndarray,
    rel_lambda: float = 1e-3,
    w0: np.ndarray | None = None,
) -> np.ndarray:
    """Solve the closed-form Ridge normal equation for ``down_proj.weight``.

    When ``w0`` (shape ``(D_out, P)``) is provided, solves the Residual Ridge
    (Putri delta) system::

        (X_P^T X_P + damp * I) dW^T = X_P^T Y - (X_P^T X_P) W_0^T

    and returns ``W_0 + dW`` so high regularization smoothly shrinks ``dW -> 0``
    instead of shrinking ``W -> 0``. When ``w0 is None``, solves the classic
    zero-centered Ridge system ``(X_P^T X_P + damp * I) W^T = X_P^T Y``.

    Args:
        xtx: Gram matrix ``X_P^T X_P`` of shape ``(P, P)``.
        xty: Cross-covariance ``X_P^T Y`` of shape ``(P, D_out)``.
        rel_lambda: Relative diagonal regularization strength (default: ``1e-3``).
        w0: Optional baseline sliced weight matrix of shape ``(D_out, P)``.

    Returns:
        Updated ``down_proj`` weight matrix of shape ``(D_out, P)`` in ``float64``.
    """
    g = np.asarray(xtx, dtype=np.float64)
    rhs = np.asarray(xty, dtype=np.float64)

    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError(f"xtx must be a square 2D matrix, got shape {g.shape}")
    if rhs.ndim != 2 or rhs.shape[0] != g.shape[0]:
        raise ValueError(
            f"xty must have shape ({g.shape[0]}, D_out), got {rhs.shape}"
        )
    if rel_lambda < 0.0:
        raise ValueError(f"rel_lambda must be >= 0, got {rel_lambda}")

    p, d_out = rhs.shape
    w0_f64: np.ndarray | None = None
    if w0 is not None:
        w0_f64 = np.asarray(w0, dtype=np.float64)
        if w0_f64.shape != (d_out, p):
            raise ValueError(
                f"w0 must have shape ({d_out}, {p}), got {w0_f64.shape}"
            )

    # Symmetrize to guard against minor floating-point asymmetry from accumulation.
    g_sym = 0.5 * (g + g.T)
    diag = np.diag(g_sym)
    mean_diag = float(np.mean(diag)) if p > 0 else 0.0
    damp = max(float(rel_lambda) * max(mean_diag, 0.0), 1e-6)

    a = g_sym.copy()
    a[np.diag_indices(p)] += damp

    effective_rhs = rhs if w0_f64 is None else (rhs - g_sym @ w0_f64.T)

    sol_t: np.ndarray | None = None
    try:
        candidate = scipy_linalg.solve(a, effective_rhs, assume_a="pos")
        if np.all(np.isfinite(candidate)):
            sol_t = candidate
    except (scipy_linalg.LinAlgError, ValueError):
        sol_t = None

    if sol_t is None:
        # Fallback for numerically indefinite/nearly-singular systems.
        sol_t, _, _, _ = np.linalg.lstsq(a, effective_rhs, rcond=None)

    if w0_f64 is not None:
        return np.ascontiguousarray(w0_f64 + sol_t.T)
    return np.ascontiguousarray(sol_t.T)


def _chunk_token_batches(
    token_batches: Sequence[Sequence[int]],
    batch_size: int,
) -> list[list[list[int]]]:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    chunks: list[list[list[int]]] = []
    for start in range(0, len(token_batches), batch_size):
        chunks.append([list(seq) for seq in token_batches[start : start + batch_size]])
    return chunks


# Bug fix (live Qwen/Qwen3-8B sensitivity FFN pruning verification):
# 1. Problem fixed: Normalizing per-layer channel scores by `y_rms = sqrt(mean(mlp_out^2))`
#    was severely distorted on Qwen3-8B because 1-2 massive-activation BOS/outlier channels
#    in shallow layers (L00-L04, L06, L16) and final layers (L34-L35) inflated `y_rms` by
#    ~50-100x, crushing normal channels' normalized scores to near zero and causing
#    `allocate_sensitivity_ffn_widths_np` to amputate L00-L04 & L34-L35 by the max -45%
#    (PPL 11.8 -> 24.9, HellaSwag -9.8 pp).
# 2. Method: Replaced the outlier-sensitive `y_rms` denominator with the outlier-resistant
#    median token L2 norm of the pre-MLP residual stream `h_mid`:
#    `robust_scale = median_t(||h_mid(t)||_2)` (fallback `1.0` if `<= 1e-8` or non-finite),
#    while preserving full-sequence (pos 0 INCLUDED) `sq_sum` in the numerator so BOS
#    attention-sink neurons still receive huge importance and are never pruned.
# 3. Caveat: Never exclude token position 0 from numerator `sq_sum` on Qwen3 models, and
#    keep `allocate_sensitivity_ffn_widths_np` shallow/final protection guardrails active.
def profile_qwen3_ffn_sensitivity(
    model: Any,
    token_batches: Sequence[Sequence[int]],
    batch_size: int = 4,
    verbose: bool = True,
) -> list[np.ndarray]:
    """Profile residual-normalized per-channel FFN sensitivity in a single forward pass.

    Streams ``token_batches`` through ``model.model.layers`` once with O(1)
    hidden-state memory (in model dtype, typically ``bfloat16``) and FULL
    sequences (including token position 0 / BOS attention sinks).

    For each layer ``l`` and intermediate channel ``j``, computes::

        s_{l, j} = rms(z_{l, j}) * ||W_down_l[:, j]||_2 / max(median_t(||h_mid_l(t)||_2), 1e-8)

    where ``h_mid_l = h + self_attn(input_layernorm(h))`` and
    ``z_l = swiglu(gate_proj(mlp_in), up_proj(mlp_in))``.

    Args:
        model: Unquantized ``mlx_lm.models.qwen3.Model`` instance.
        token_batches: Uniform-length calibration token sequences.
        batch_size: Mini-batch size for streaming calibration sequences.
        verbose: Print per-layer sensitivity profiling progress.

    Returns:
        List of ``num_layers`` ``float64`` 1D NumPy arrays of shape ``(D_inter_l,)``.
    """
    import mlx.core as mx
    from mlx_lm.models.activations import swiglu
    from mlx_lm.models.base import create_attention_mask

    if not token_batches:
        raise ValueError("token_batches must be non-empty")

    seq_lens = {len(seq) for seq in token_batches}
    if len(seq_lens) != 1:
        raise ValueError(
            f"All calibration token sequences must have uniform length, got {sorted(seq_lens)}"
        )

    layers = model.model.layers
    num_layers = len(layers)
    mini_batches = _chunk_token_batches(token_batches, batch_size=batch_size)
    t_start = time.perf_counter()

    if verbose:
        print(
            f"[Illmined Sensitivity Profiler] Single-pass FFN sensitivity profiling: "
            f"{num_layers} layers, {len(token_batches)} calib seqs (L={next(iter(seq_lens))}), "
            f"batch_size={batch_size} (pos 0 / BOS included, median ||h_mid||_2 scale)",
            flush=True,
        )

    # Initial embeddings kept compact in model dtype (O(1) layer activations in memory).
    h_list: list[Any] = []
    for mb in mini_batches:
        emb = model.model.embed_tokens(mx.array(mb, dtype=mx.int32))
        mx.eval(emb)
        h_list.append(emb)

    mask = create_attention_mask(h_list[0], None)
    layer_scores: list[np.ndarray] = []

    for layer_idx, layer in enumerate(layers):
        t_layer = time.perf_counter()
        orig_inter = int(layer.mlp.gate_proj.weight.shape[0])

        sq_sum = mx.zeros((orig_inter,), dtype=mx.float32)
        total_tokens = 0
        h_mid_norm_chunks: list[np.ndarray] = []
        h_next_list: list[Any] = []

        for h in h_list:
            # Full sequence (pos 0 included) so BOS attention-sink neurons are scored accurately.
            h_mid = h + layer.self_attn(layer.input_layernorm(h), mask)
            h_mid_f32 = h_mid.astype(mx.float32)
            tok_norms = mx.sqrt(mx.sum(h_mid_f32 * h_mid_f32, axis=-1))

            mlp_in = layer.post_attention_layernorm(h_mid)
            z = swiglu(layer.mlp.gate_proj(mlp_in), layer.mlp.up_proj(mlp_in))
            z_f32 = z.astype(mx.float32)
            sq_sum = sq_sum + mx.sum(z_f32 * z_f32, axis=(0, 1))

            mlp_out = layer.mlp.down_proj(z)
            h_next = h_mid + mlp_out

            mx.eval(h_next, sq_sum, tok_norms)
            total_tokens += int(z.shape[0] * z.shape[1])
            h_mid_norm_chunks.append(np.array(tok_norms, dtype=np.float64).ravel())
            h_next_list.append(h_next)

        rms_act_np = np.sqrt(np.array(sq_sum, dtype=np.float64) / max(total_tokens, 1))
        all_h_mid_norms = (
            np.concatenate(h_mid_norm_chunks)
            if h_mid_norm_chunks
            else np.empty((0,), dtype=np.float64)
        )
        med_norm = float(np.median(all_h_mid_norms)) if all_h_mid_norms.size > 0 else 1.0
        robust_scale = (
            med_norm if (np.isfinite(med_norm) and med_norm > 1e-8) else 1.0
        )

        down_w_f32 = layer.mlp.down_proj.weight.astype(mx.float32)
        down_col_norms = mx.sqrt(mx.sum(down_w_f32 * down_w_f32, axis=0))
        mx.eval(down_col_norms)
        down_col_norms_np = np.array(down_col_norms, dtype=np.float64)

        norm_scores = (rms_act_np * down_col_norms_np) / max(robust_scale, 1e-8)
        norm_scores = np.nan_to_num(
            norm_scores,
            nan=0.0,
            posinf=np.finfo(np.float64).max,
            neginf=0.0,
        )
        norm_scores = np.maximum(norm_scores, 0.0).astype(np.float64, copy=False)
        layer_scores.append(norm_scores)

        h_list = h_next_list
        del h_next_list, sq_sum, down_w_f32, down_col_norms, h_mid_norm_chunks, all_h_mid_norms
        mx.clear_cache()

        if verbose:
            elapsed_l = time.perf_counter() - t_layer
            p25, med, p75 = np.percentile(norm_scores, [25.0, 50.0, 75.0])
            print(
                f"  [Profile L{layer_idx:02d}/{num_layers - 1:02d}] "
                f"D={orig_inter} | med_h_mid={robust_scale:.4f} | "
                f"score p25={p25:.5f}, med={med:.5f}, p75={p75:.5f} ({elapsed_l:.2f}s)",
                flush=True,
            )

    del h_list
    mx.clear_cache()
    if verbose:
        print(
            f"[Illmined Sensitivity Profiler] Finished {num_layers} layers in "
            f"{time.perf_counter() - t_start:.1f}s.",
            flush=True,
        )
    return layer_scores


# Bug fix (Milestone 1 Step 2 Round 2 empirical Qwen3-1.7B verification):
# 1. Problem fixed: Excluding token position 0 (BOS / attention sink) from Pass 1
#    channel scoring, Pass 2 Gram matrices, and MSE caused catastrophic pruning of
#    Qwen3's dedicated BOS massive-activation sink neurons in Layers 0-2, collapsing
#    ICL (95.7% -> 0.0%) and exploding Layers 5-25 MSE 4x (37 -> 144). Also,
#    recon_lr=5e-4 overshot the Ridge optimum on 24/28 layers.
# 2. Method: Restored full-sequence (pos 0 INCLUDED) scoring, Gram accumulation,
#    target_energy, MSE evaluation, and AdamW loss while KEEPING Residual Ridge
#    (`w0=naive_down_np`) + strict monotonic Ridge guard (which prevent Layer 02
#    damping blowup without deleting BOS sink neurons) and lowering default
#    `recon_lr` back to `1e-4` (cosine decay 1e-4 -> 1e-5) on target_energy-
#    normalized MSE.
# 3. Caveat: NEVER mask out pos-0 activations when scoring or reconstructing FFN
#    channels in Qwen3/attention-sink transformers; rely on Residual Ridge +
#    monotonic MSE guard instead to handle pos-0 conditioning safely.
def _eval_mlp_mse(
    mlp_module: Any,
    mlp_inputs: Sequence[Any],
    y_targets: Sequence[Any],
) -> float:
    import mlx.core as mx

    total_sq_err = 0.0
    total_elems = 0
    for m_in, y_tgt in zip(mlp_inputs, y_targets):
        pred = mlp_module(m_in).astype(mx.float32)
        diff = pred - y_tgt.astype(mx.float32)
        sq = mx.sum(diff * diff)
        mx.eval(sq)
        total_sq_err += float(sq.item())
        total_elems += int(diff.size)
    return total_sq_err / max(total_elems, 1)


def _run_local_adamw_reconstruction(
    new_mlp: Any,
    mlp_inputs: Sequence[Any],
    y_targets: Sequence[Any],
    weight_dtype: Any,
    baseline_mse: float,
    target_energy: float,
    recon_steps: int,
    recon_lr: float,
) -> tuple[float, bool]:
    """Run Free-Lunch single-block local AdamW reconstruction on ``new_mlp``.

    Casts master weights to ``float32`` during optimization to avoid ``bfloat16``
    mantissa stalling at small learning rates, normalizes full-sequence MSE by
    ``target_energy``, uses cosine LR decay (``recon_lr -> 0.1 * recon_lr``),
    and keeps the best ``weight_dtype`` weights so MSE is monotonically
    non-increasing.
    """
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map

    # Snapshot baseline weights in original weight_dtype before any gradient step.
    best_weights = tree_map(lambda w: w, new_mlp.parameters())
    best_mse = baseline_mse
    accepted = False

    # Promote new_mlp to float32 for accurate AdamW micro-updates.
    new_mlp.update(tree_map(lambda w: w.astype(mx.float32), new_mlp.parameters()))
    mx.eval(new_mlp.parameters())

    lr_schedule = optim.cosine_decay(
        init=recon_lr,
        decay_steps=max(recon_steps, 1),
        end=recon_lr * 0.1,
    )
    optimizer = optim.AdamW(
        learning_rate=lr_schedule,
        weight_decay=0.0,
        bias_correction=True,
    )

    energy_scale = mx.array(max(float(target_energy), 1e-12), dtype=mx.float32)

    def loss_fn(x_f32: mx.array, y_f32: mx.array) -> mx.array:
        pred = new_mlp(x_f32)
        diff = pred - y_f32
        return mx.mean(diff * diff) / energy_scale

    loss_and_grad = nn.value_and_grad(new_mlp, loss_fn)
    num_batches = len(mlp_inputs)
    check_steps = {recon_steps - 1}
    if recon_steps >= 10:
        check_steps.add(recon_steps // 2)
    if recon_steps >= 20:
        check_steps.add((3 * recon_steps) // 4)

    for step in range(recon_steps):
        b_idx = step % num_batches
        x_f32 = mlp_inputs[b_idx].astype(mx.float32)
        y_f32 = y_targets[b_idx].astype(mx.float32)

        _, grads = loss_and_grad(x_f32, y_f32)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(new_mlp, grads)
        mx.eval(new_mlp.parameters(), optimizer.state)

        if step in check_steps:
            # Evaluate candidate in target weight_dtype to verify real post-cast gain.
            cand_cast = tree_map(lambda w: w.astype(weight_dtype), new_mlp.parameters())
            mx.eval(cand_cast)
            saved_f32 = tree_map(lambda w: w, new_mlp.parameters())
            new_mlp.update(cand_cast)
            cand_mse = _eval_mlp_mse(new_mlp, mlp_inputs, y_targets)
            if cand_mse < best_mse:
                best_mse = cand_mse
                best_weights = cand_cast
                accepted = True
            if step < recon_steps - 1:
                new_mlp.update(saved_f32)

    # Restore the best weight_dtype snapshot (either best recon or baseline).
    new_mlp.update(best_weights)
    mx.eval(new_mlp.parameters())
    return best_mse, accepted


def prune_single_layer_ffn(
    layer: Any,
    h_mid_curr_list: Sequence[Any],
    h_dense_next_list: Sequence[Any],
    target_w: int,
    ridge_lambda: float = 0.05,
    recon_steps: int = 0,
    recon_lr: float = 5e-5,
    use_ridge: bool = True,
) -> tuple[dict[str, Any], list[Any]]:
    """Prune a single Qwen3 layer's FFN in-place and return ``(stats, h_curr_next)``.

    Aligns ``h_mid_curr + new_mlp(post_attention_layernorm(h_mid_curr))`` directly
    to ``h_dense_next``, automatically absorbing both current FFN pruning error
    and any upstream (or same-layer GQA) drift. All scoring, Gram matrices, MSE
    evaluations, and AdamW updates include token position 0 (BOS attention-sink
    preservation law).

    When ``use_ridge=False``, Pass 2 Gram matrix accumulation and closed-form
    Ridge solving are skipped completely (``mse_ridge = mse_naive``,
    ``ridge_accepted = False``) for clean 3-tier ablation studies.
    """
    import mlx.core as mx
    from mlx_lm.models.activations import swiglu
    from mlx_lm.models.qwen3 import MLP

    t_layer = time.perf_counter()
    orig_inter = int(layer.mlp.gate_proj.weight.shape[0])
    dim = int(layer.mlp.gate_proj.weight.shape[1])
    weight_dtype = layer.mlp.down_proj.weight.dtype

    if target_w >= orig_inter:
        h_curr_next: list[Any] = []
        for h_mid in h_mid_curr_list:
            h_next = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
            mx.eval(h_next)
            h_curr_next.append(h_next)
        elapsed_l = time.perf_counter() - t_layer
        return (
            {
                "orig_width": orig_inter,
                "new_width": orig_inter,
                "pruned": False,
                "use_ridge": use_ridge,
                "target_energy": 0.0,
                "mse_naive": 0.0,
                "mse_ridge": 0.0,
                "mse_recon": 0.0,
                "rel_mse_naive": 0.0,
                "rel_mse_ridge": 0.0,
                "rel_mse_recon": 0.0,
                "ridge_accepted": False,
                "recon_accepted": False,
                "elapsed_s": elapsed_l,
            },
            h_curr_next,
        )

    mlp_in_list: list[Any] = []
    y_target_list: list[Any] = []
    target_sq_sum = 0.0
    target_elems = 0

    for h_mid, h_dn in zip(h_mid_curr_list, h_dense_next_list):
        mlp_in = layer.post_attention_layernorm(h_mid)
        y_tgt = h_dn - h_mid
        # Include full sequence (pos 0 included) so BOS attention-sink energy is preserved.
        y_f32 = y_tgt.astype(mx.float32)
        t_sq = mx.sum(y_f32 * y_f32)
        mx.eval(mlp_in, y_tgt, t_sq)

        mlp_in_list.append(mlp_in)
        y_target_list.append(y_tgt)
        target_sq_sum += float(t_sq.item())
        target_elems += int(y_f32.size)

    target_energy = max(target_sq_sum / max(target_elems, 1), 1e-12)

    # Pass 1: Stream full-sequence post-SwiGLU activations (pos 0 included)
    # for channel importance scoring so BOS attention-sink neurons survive.
    sq_sum = mx.zeros((orig_inter,), dtype=mx.float32)
    total_tokens = 0
    for m_in in mlp_in_list:
        z = swiglu(layer.mlp.gate_proj(m_in), layer.mlp.up_proj(m_in)).astype(
            mx.float32
        )
        sq_sum = sq_sum + mx.sum(z * z, axis=(0, 1))
        total_tokens += int(z.shape[0] * z.shape[1])
        mx.eval(sq_sum)

    rms_act_np = np.sqrt(np.array(sq_sum, dtype=np.float64) / max(total_tokens, 1))
    down_w_f32 = layer.mlp.down_proj.weight.astype(mx.float32)
    down_col_norms = mx.sqrt(mx.sum(down_w_f32 * down_w_f32, axis=0))
    mx.eval(down_col_norms)
    down_col_norms_np = np.array(down_col_norms, dtype=np.float64)

    keep_idx_np = rank_ffn_channels_np(rms_act_np, down_col_norms_np, target_w)
    keep_idx_mx = mx.array(keep_idx_np, dtype=mx.int32)

    # Pass 2: Physical slice + optional Putri Residual Ridge update for down_proj
    # (full sequence including pos 0) with strict monotonic MSE guard.
    new_mlp = MLP(dim, target_w)
    new_mlp.gate_proj.weight = mx.take(layer.mlp.gate_proj.weight, keep_idx_mx, axis=0)
    new_mlp.up_proj.weight = mx.take(layer.mlp.up_proj.weight, keep_idx_mx, axis=0)
    new_mlp.down_proj.weight = mx.take(layer.mlp.down_proj.weight, keep_idx_mx, axis=1)
    mx.eval(new_mlp.parameters())

    mse_naive = _eval_mlp_mse(new_mlp, mlp_in_list, y_target_list)

    if use_ridge:
        naive_down_weight = new_mlp.down_proj.weight
        naive_down_np = np.array(naive_down_weight.astype(mx.float32), dtype=np.float64)

        xtx = mx.zeros((target_w, target_w), dtype=mx.float32)
        xty = mx.zeros((target_w, dim), dtype=mx.float32)
        for m_in, y_tgt in zip(mlp_in_list, y_target_list):
            x_p = swiglu(new_mlp.gate_proj(m_in), new_mlp.up_proj(m_in)).astype(
                mx.float32
            )
            x_flat = x_p.reshape(-1, target_w)
            y_flat = y_tgt.astype(mx.float32).reshape(-1, dim)
            xtx = xtx + (x_flat.T @ x_flat)
            xty = xty + (x_flat.T @ y_flat)
            mx.eval(xtx, xty)

        xtx_np = np.array(xtx, dtype=np.float64)
        xty_np = np.array(xty, dtype=np.float64)
        del xtx, xty

        w_down_np = solve_ridge_update_np(
            xtx_np,
            xty_np,
            rel_lambda=ridge_lambda,
            w0=naive_down_np,
        )
        new_mlp.down_proj.weight = mx.array(w_down_np, dtype=mx.float32).astype(
            weight_dtype
        )
        mx.eval(new_mlp.down_proj.weight)
        del xtx_np, xty_np, w_down_np, naive_down_np

        cand_mse_ridge = _eval_mlp_mse(new_mlp, mlp_in_list, y_target_list)
        if cand_mse_ridge < mse_naive:
            mse_ridge = cand_mse_ridge
            ridge_accepted = True
        else:
            # Strict monotonic guard: never accept a Ridge update worse than naive slicing.
            new_mlp.down_proj.weight = naive_down_weight
            mx.eval(new_mlp.down_proj.weight)
            mse_ridge = mse_naive
            ridge_accepted = False
        del naive_down_weight
    else:
        mse_ridge = mse_naive
        ridge_accepted = False

    # Pass 3: Optional Free-Lunch single-block local AdamW reconstruction.
    if recon_steps > 0:
        mse_recon, recon_accepted = _run_local_adamw_reconstruction(
            new_mlp=new_mlp,
            mlp_inputs=mlp_in_list,
            y_targets=y_target_list,
            weight_dtype=weight_dtype,
            baseline_mse=mse_ridge,
            target_energy=target_energy,
            recon_steps=recon_steps,
            recon_lr=recon_lr,
        )
    else:
        mse_recon = mse_ridge
        recon_accepted = False

    # Swap in pruned MLP, propagate h_curr_next, and reclaim memory immediately.
    old_mlp = layer.mlp
    layer.mlp = new_mlp
    del old_mlp

    h_curr_next = []
    for h_mid, m_in in zip(h_mid_curr_list, mlp_in_list):
        h_next = h_mid + new_mlp(m_in)
        mx.eval(h_next)
        h_curr_next.append(h_next)

    del mlp_in_list, y_target_list
    mx.clear_cache()

    elapsed_l = time.perf_counter() - t_layer
    rel_naive = mse_naive / target_energy
    rel_ridge = mse_ridge / target_energy
    rel_recon = mse_recon / target_energy

    stats = {
        "orig_width": orig_inter,
        "new_width": target_w,
        "pruned": True,
        "use_ridge": use_ridge,
        "target_energy": target_energy,
        "mse_naive": mse_naive,
        "mse_ridge": mse_ridge,
        "mse_recon": mse_recon,
        "rel_mse_naive": rel_naive,
        "rel_mse_ridge": rel_ridge,
        "rel_mse_recon": rel_recon,
        "ridge_accepted": ridge_accepted,
        "recon_accepted": recon_accepted,
        "elapsed_s": elapsed_l,
    }
    return stats, h_curr_next


def prune_qwen3_ffn(
    model: Any,
    token_batches: Sequence[Sequence[int]],
    target_widths: Sequence[int],
    ridge_lambda: float = 0.05,
    recon_steps: int = 0,
    recon_lr: float = 5e-5,
    batch_size: int = 4,
    verbose: bool = True,
    use_ridge: bool = True,
) -> dict[str, Any]:
    """Sequentially prune Qwen3 FFN layers with Putri Residual Ridge (+ optional AdamW).

    Args:
        model: Unquantized ``mlx_lm.models.qwen3.Model`` instance.
        token_batches: Uniform-length calibration token sequences (list of lists of ints).
        target_widths: Per-layer surviving FFN intermediate widths (length == num_layers).
        ridge_lambda: Relative diagonal damping for closed-form Ridge ``down_proj`` solve.
        recon_steps: Number of single-block local ``AdamW`` steps per pruned layer (default: ``0``).
        recon_lr: Initial learning rate for local ``AdamW`` reconstruction.
        batch_size: Mini-batch size for calibration forward/backward passes.
        verbose: Print per-layer progress and MSE diagnostics.
        use_ridge: Enable Pass 2 closed-form Putri Residual Ridge update (set ``False`` for ablation).

    Returns:
        Dictionary summarizing per-layer and global pruning statistics.
    """
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask

    from .eval.metrics import inspect_model_footprint

    layers = model.model.layers
    num_layers = len(layers)
    if len(target_widths) != num_layers:
        raise ValueError(
            f"target_widths length ({len(target_widths)}) must equal num_layers ({num_layers})"
        )
    if not token_batches:
        raise ValueError("token_batches must be non-empty")

    seq_lens = {len(seq) for seq in token_batches}
    if len(seq_lens) != 1:
        raise ValueError(
            f"All calibration token sequences must have uniform length, got {sorted(seq_lens)}"
        )

    t_start = time.perf_counter()
    fp_before = inspect_model_footprint(model)
    orig_widths = list(fp_before["layer_intermediate_sizes"])
    params_before = int(fp_before["logical_params"])

    mini_batches = _chunk_token_batches(token_batches, batch_size=batch_size)
    if verbose:
        print(
            f"[Illmined FFN Pruner] Starting sequential pruning: "
            f"{num_layers} layers, {len(token_batches)} calib seqs (L={next(iter(seq_lens))}), "
            f"batch_size={batch_size}, use_ridge={use_ridge}, ridge_lambda={ridge_lambda}, "
            f"recon_steps={recon_steps}, recon_lr={recon_lr}",
            flush=True,
        )

    # Initial embeddings (kept compact in model dtype, typically bfloat16)
    h_dense: list[Any] = []
    for mb in mini_batches:
        emb = model.model.embed_tokens(mx.array(mb, dtype=mx.int32))
        mx.eval(emb)
        h_dense.append(emb)

    mask = create_attention_mask(h_dense[0], None)
    h_curr: list[Any] = h_dense
    diverged = False

    layer_reports: list[dict[str, Any]] = []

    for layer_idx, layer in enumerate(layers):
        t_layer = time.perf_counter()
        orig_inter = int(layer.mlp.gate_proj.weight.shape[0])
        target_w = int(target_widths[layer_idx])

        # 1. Propagate reference dense trajectory through the untouched layer.
        h_dense_next: list[Any] = []
        for h_d in h_dense:
            out_d = layer(h_d, mask)
            mx.eval(out_d)
            h_dense_next.append(out_d)

        # 2. Skip pruning if layer width is unchanged.
        if target_w >= orig_inter:
            if diverged:
                h_curr_next: list[Any] = []
                for h_c in h_curr:
                    out_c = layer(h_c, mask)
                    mx.eval(out_c)
                    h_curr_next.append(out_c)
                h_curr = h_curr_next
            else:
                h_curr = h_dense_next
            h_dense = h_dense_next

            elapsed_l = time.perf_counter() - t_layer
            layer_reports.append(
                {
                    "layer_idx": layer_idx,
                    "orig_width": orig_inter,
                    "new_width": orig_inter,
                    "pruned": False,
                    "use_ridge": use_ridge,
                    "target_energy": 0.0,
                    "mse_naive": 0.0,
                    "mse_ridge": 0.0,
                    "mse_recon": 0.0,
                    "rel_mse_naive": 0.0,
                    "rel_mse_ridge": 0.0,
                    "rel_mse_recon": 0.0,
                    "ridge_accepted": False,
                    "recon_accepted": False,
                    "elapsed_s": elapsed_l,
                }
            )
            if verbose:
                print(
                    f"  [Layer {layer_idx:02d}/{num_layers - 1:02d}] "
                    f"width {orig_inter} -> {orig_inter} (skipped, {elapsed_l:.2f}s)",
                    flush=True,
                )
            continue

        # 3. Run self-attention on current trajectory, then prune FFN in-place.
        h_mid_list: list[Any] = []
        for h_c in h_curr:
            h_mid = h_c + layer.self_attn(layer.input_layernorm(h_c), mask)
            mx.eval(h_mid)
            h_mid_list.append(h_mid)

        stats, h_curr_next = prune_single_layer_ffn(
            layer=layer,
            h_mid_curr_list=h_mid_list,
            h_dense_next_list=h_dense_next,
            target_w=target_w,
            ridge_lambda=ridge_lambda,
            recon_steps=recon_steps,
            recon_lr=recon_lr,
            use_ridge=use_ridge,
        )
        del h_mid_list

        h_curr = h_curr_next
        h_dense = h_dense_next
        diverged = True

        elapsed_l = time.perf_counter() - t_layer
        layer_report = {"layer_idx": layer_idx, **stats, "elapsed_s": elapsed_l}
        layer_reports.append(layer_report)

        if verbose:
            print(
                f"  [Layer {layer_idx:02d}/{num_layers - 1:02d}] "
                f"width {orig_inter} -> {target_w} ({100.0 * (1.0 - target_w / orig_inter):4.1f}% pruned) | "
                f"MSE naive={stats['mse_naive']:.5f} -> ridge={stats['mse_ridge']:.5f} -> recon={stats['mse_recon']:.5f} "
                f"(rel {stats['rel_mse_naive']:.3f}->{stats['rel_mse_ridge']:.3f}->{stats['rel_mse_recon']:.3f}, {elapsed_l:.2f}s)",
                flush=True,
            )

    fp_after = inspect_model_footprint(model)
    params_after = int(fp_after["logical_params"])
    new_widths = list(fp_after["layer_intermediate_sizes"])
    total_orig_ffn = sum(orig_widths)
    total_new_ffn = sum(new_widths)
    ffn_prune_realized = (
        1.0 - (total_new_ffn / total_orig_ffn) if total_orig_ffn > 0 else 0.0
    )
    param_reduction = (
        1.0 - (params_after / params_before) if params_before > 0 else 0.0
    )
    total_elapsed = time.perf_counter() - t_start

    pruned_layers = [r for r in layer_reports if r["pruned"]]
    mean_rel_naive = (
        float(np.mean([r["rel_mse_naive"] for r in pruned_layers]))
        if pruned_layers
        else 0.0
    )
    mean_rel_ridge = (
        float(np.mean([r["rel_mse_ridge"] for r in pruned_layers]))
        if pruned_layers
        else 0.0
    )
    mean_rel_recon = (
        float(np.mean([r["rel_mse_recon"] for r in pruned_layers]))
        if pruned_layers
        else 0.0
    )

    if verbose:
        print(
            f"[Illmined FFN Pruner] Done in {total_elapsed:.1f}s | "
            f"FFN pruned={100.0 * ffn_prune_realized:.2f}% | "
            f"Total params: {params_before / 1e9:.3f}B -> {params_after / 1e9:.3f}B "
            f"(-{100.0 * param_reduction:.2f}%) | "
            f"Mean rel-MSE: naive={mean_rel_naive:.4f} -> ridge={mean_rel_ridge:.4f} -> recon={mean_rel_recon:.4f}",
            flush=True,
        )

    return {
        "num_layers": num_layers,
        "orig_intermediate_sizes": orig_widths,
        "target_widths": new_widths,
        "ffn_prune_ratio_realized": ffn_prune_realized,
        "params_before": params_before,
        "params_after": params_after,
        "param_reduction_ratio": param_reduction,
        "use_ridge": use_ridge,
        "ridge_lambda": ridge_lambda,
        "recon_steps": recon_steps,
        "recon_lr": recon_lr,
        "mean_rel_mse_naive": mean_rel_naive,
        "mean_rel_mse_ridge": mean_rel_ridge,
        "mean_rel_mse_recon": mean_rel_recon,
        "total_elapsed_s": total_elapsed,
        "layers": layer_reports,
    }

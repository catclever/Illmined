"""Dimension 3: Qwen3 iterative deep redundant layer pruning + Prune&Comp compensation.

Combines:
1. Iterative per-layer Block Influence (BI = 1 - mean_tokens(cos(h_in, h_out)))
   scoring on full calibration sequences (including token position 0 for BOS
   attention-sink preservation).
2. Strict shallow + middle ICL core + final-2 LM-head layer protection band
   (default ``protect_first = max(4, round(0.45 * orig_num_layers))`` and
   ``protect_last = 2``), restricting removal strictly to redundant deep layers,
   plus a contiguous-drop guardrail (default ``max_consecutive_drops = 2``)
   preventing 3+ adjacent layers from being removed back-to-back.
3. Zero-runtime-overhead ``Prune&Comp`` offline residual magnitude compensation:
   solves the closed-form optimal scalar ``alpha`` aligning the surviving
   adjacent layer's residual update to the two-layer dense target, folds
   ``alpha`` directly into ``o_proj.weight`` and ``down_proj.weight`` (100%
   compatible with MLX 4-bit quantization and zero extra inference ops), and
   guards against regression via a strict monotonic MSE check.
4. Adjacent-block local ``AdamW`` reconstruction on the surviving following
   layer's MLP in ``float32`` master weights with ``target_energy``-normalized
   MSE, cosine LR decay, gradient clipping, and strict monotonic best-MSE guard.

All pure-NumPy/math helpers sit at top level with ZERO ``mlx`` imports so unit
tests execute cleanly without a Metal GPU device.
"""

from __future__ import annotations

import math
import time
from typing import Any, Sequence


def compute_block_influence_np(cos_sim_sum: float, total_tokens: int) -> float:
    """Compute Block Influence ``BI = 1.0 - (cos_sim_sum / max(total_tokens, 1))``.

    Lower BI indicates higher input-output directional similarity (greater
    layer redundancy):
      - Identity layer (``cos_sim == 1``): ``BI == 0.0``
      - Orthogonal layer (``cos_sim == 0``): ``BI == 1.0``
      - Antipodal layer (``cos_sim == -1``): ``BI == 2.0``

    The result is clamped cleanly to ``[0.0, 2.0]``.
    """
    denom = max(int(total_tokens), 1)
    val = float(cos_sim_sum)
    if not math.isfinite(val):
        if math.isnan(val):
            return 1.0
        return 0.0 if val > 0.0 else 2.0
    bi = 1.0 - (val / float(denom))
    return float(min(2.0, max(0.0, bi)))


def _max_run_with(dropped_set: set[int], cand_orig: int) -> int:
    """Compute contiguous dropped-layer run length containing ``cand_orig``."""
    left = 0
    cur = cand_orig - 1
    while cur in dropped_set:
        left += 1
        cur -= 1
    right = 0
    cur = cand_orig + 1
    while cur in dropped_set:
        right += 1
        cur += 1
    return 1 + left + right


# Bug fix (live Qwen/Qwen3-8B 3D pruning verification):
# 1. Problem fixed: `select_layer_to_drop_np` had no guard against dropping 3+
#    consecutive deep layers (on Qwen3-8B 3D pruning, L30, L31, and L32 were all
#    dropped consecutively), creating a large residual skip gap that destabilized
#    generation.
# 2. Method: Added `max_consecutive_drops: int | None = 2`. Computes the set of
#    already-dropped original layer indices `dropped_orig = set(range(orig_num_layers)) - set(original_indices)`
#    and prefers eligible candidates whose contiguous dropped run length
#    `_max_run_with(dropped_orig, orig_idx) <= max_consecutive_drops`, falling
#    back to unconstrained eligible candidates only when every eligible layer
#    would violate the constraint.
# 3. Caveat: Keep `max_consecutive_drops=2` (or `1` for ultra-conservative drops)
#    when dropping >=3 layers in 3D pruning so residual transitions stay smooth.
def select_layer_to_drop_np(
    bi_scores: Sequence[float],
    original_indices: Sequence[int],
    orig_num_layers: int,
    protect_first: int | None = None,
    protect_last: int = 2,
    max_consecutive_drops: int | None = 2,
) -> int:
    """Select the current position ``pos`` of the most redundant eligible layer to drop.

    Protects shallow + middle core layers (``orig_idx < protect_first``) and
    final LM-head alignment layers (``orig_idx >= orig_num_layers - protect_last``).
    Among eligible positions, prefers candidates that do not create a contiguous
    run of more than ``max_consecutive_drops`` dropped original layers, then
    picks the minimum ``bi_scores[pos]`` with deterministic tie-breaking by
    deeper original layer index first.

    Args:
        bi_scores: Block Influence scores aligned with the current surviving layers.
        original_indices: Original layer indices corresponding to each current position.
        orig_num_layers: Total number of layers in the unpruned base model.
        protect_first: Number of initial layers protected from dropping. Defaults to
            ``max(4, int(round(0.45 * orig_num_layers)))``.
        protect_last: Number of final layers protected from dropping (default: ``2``).
        max_consecutive_drops: Soft-hard upper bound on contiguous dropped original
            layers (default: ``2``; ``None`` disables). Only relaxed if every
            eligible candidate violates it.

    Returns:
        Integer index ``pos`` into ``bi_scores`` / ``original_indices`` to remove.

    Raises:
        ValueError: On malformed arguments or when no eligible layers remain.
    """
    if len(bi_scores) == 0 or len(bi_scores) != len(original_indices):
        raise ValueError(
            f"bi_scores (len={len(bi_scores)}) and original_indices "
            f"(len={len(original_indices)}) must be non-empty and equal length"
        )
    if isinstance(orig_num_layers, bool) or orig_num_layers <= 0:
        raise ValueError(f"orig_num_layers must be positive, got {orig_num_layers!r}")

    if protect_first is None:
        resolved_protect_first = max(4, int(round(0.45 * orig_num_layers)))
    else:
        if isinstance(protect_first, bool) or protect_first < 0:
            raise ValueError(
                f"protect_first must be a non-negative int or None, got {protect_first!r}"
            )
        resolved_protect_first = int(protect_first)

    if isinstance(protect_last, bool) or protect_last < 0:
        raise ValueError(
            f"protect_last must be a non-negative int, got {protect_last!r}"
        )

    if max_consecutive_drops is not None and (
        isinstance(max_consecutive_drops, bool)
        or not isinstance(max_consecutive_drops, int)
        or max_consecutive_drops < 1
    ):
        raise ValueError(
            "max_consecutive_drops must be a positive int or None, "
            f"got {max_consecutive_drops!r}"
        )

    upper_bound = orig_num_layers - int(protect_last)
    eligible: list[int] = []
    for pos, raw_orig_idx in enumerate(original_indices):
        orig_idx = int(raw_orig_idx)
        if resolved_protect_first <= orig_idx < upper_bound:
            eligible.append(pos)

    if not eligible:
        raise ValueError(
            f"No eligible layers remain to drop "
            f"(protect_first={resolved_protect_first}, protect_last={protect_last}, "
            f"orig_num_layers={orig_num_layers}, original_indices={list(original_indices)})."
        )

    candidate_pool = eligible
    if max_consecutive_drops is not None:
        dropped_orig = set(range(orig_num_layers)) - {
            int(idx) for idx in original_indices
        }
        non_consecutive_eligible = [
            pos
            for pos in eligible
            if _max_run_with(dropped_orig, int(original_indices[pos]))
            <= max_consecutive_drops
        ]
        if non_consecutive_eligible:
            candidate_pool = non_consecutive_eligible

    def _sort_key(pos: int) -> tuple[float, int]:
        score = float(bi_scores[pos])
        if math.isnan(score):
            score = float("inf")
        # Lowest BI first; tie-break deterministically by deeper original index first.
        return (score, -int(original_indices[pos]))

    return min(candidate_pool, key=_sort_key)


def compute_prune_and_comp_scale_np(
    delta_dot_target_diff: float,
    delta_sq_sum: float,
    min_scale: float = 0.75,
    max_scale: float = 1.50,
) -> float:
    """Compute the closed-form ``Prune&Comp`` residual magnitude scaling scalar ``alpha``.

    Given ``delta = f_next(h_in)`` and ``target_diff = h_target - h_in``,
    minimizing ``||h_in + alpha * delta - h_target||_2^2`` yields::

        alpha = <delta, target_diff> / max(<delta, delta>, 1e-12)

    Clamped to ``[min_scale, max_scale]``; falls back to ``1.0`` if either
    inner product is non-finite or ``delta_sq_sum <= 1e-12``.
    """
    if min_scale > max_scale:
        raise ValueError(
            f"min_scale ({min_scale}) must be <= max_scale ({max_scale})"
        )
    dot_val = float(delta_dot_target_diff)
    sq_val = float(delta_sq_sum)
    if (not math.isfinite(dot_val)) or (not math.isfinite(sq_val)) or sq_val <= 1e-12:
        return 1.0

    alpha = dot_val / max(sq_val, 1e-12)
    if not math.isfinite(alpha):
        return 1.0
    return float(min(max_scale, max(min_scale, alpha)))


def _eval_block_mse(
    layer: Any,
    inputs: Sequence[Any],
    targets: Sequence[Any],
    mask: Any,
) -> float:
    import mlx.core as mx

    total_sq_err = 0.0
    total_elems = 0
    for h_in, h_tgt in zip(inputs, targets):
        pred = layer(h_in, mask).astype(mx.float32)
        diff = pred - h_tgt.astype(mx.float32)
        sq = mx.sum(diff * diff)
        mx.eval(sq)
        total_sq_err += float(sq.item())
        total_elems += int(diff.size)
    return total_sq_err / max(total_elems, 1)


def prune_qwen3_layers(
    model: Any,
    token_batches: Sequence[Sequence[int]],
    num_drop_layers: int,
    protect_first: int | None = None,
    protect_last: int = 2,
    apply_magnitude_comp: bool = True,
    layer_recon_steps: int = 15,
    recon_lr: float = 5e-5,
    batch_size: int = 4,
    verbose: bool = True,
    initial_kept_layer_indices: Sequence[int] | None = None,
    orig_num_layers: int | None = None,
    max_consecutive_drops: int | None = 2,
) -> dict[str, Any]:
    """Iteratively drop redundant deep Qwen3 layers via BI + Prune&Comp + adjacent recon.

    Args:
        model: Unquantized ``mlx_lm.models.qwen3.Model`` instance.
        token_batches: Uniform-length calibration token sequences (pos 0 included).
        num_drop_layers: Number of deep layers to remove iteratively.
        protect_first: Number of initial shallow+middle layers protected from
            dropping (defaults to ``max(4, round(0.45 * orig_num_layers))``).
        protect_last: Number of final LM-head alignment layers protected (default: ``2``).
        apply_magnitude_comp: Apply ``Prune&Comp`` offline residual magnitude
            rescaling to the surviving following layer's ``o_proj`` and
            ``down_proj`` with a strict monotonic MSE guard.
        layer_recon_steps: Number of adjacent-block local ``AdamW`` steps on the
            surviving following layer's MLP (``0`` disables).
        recon_lr: Initial learning rate for adjacent-block local ``AdamW``.
        batch_size: Mini-batch size for calibration streaming.
        verbose: Print per-drop diagnostics.
        initial_kept_layer_indices: Optional existing original layer index map
            (used when chaining on an already layer-pruned checkpoint).
        orig_num_layers: Optional original base layer count for protection bounds.
        max_consecutive_drops: Maximum contiguous dropped original layers allowed
            before relaxing to fallback candidates (default: ``2``; ``None`` disables).

    Returns:
        Dictionary containing ``kept_layer_indices``, ``dropped_original_layers``,
        ``drop_steps``, parameter and KV-cache reduction metrics, and timing.
    """
    import mlx.core as mx
    from mlx.utils import tree_map
    from mlx_lm.models.base import create_attention_mask

    from .eval.metrics import estimate_kv_cache_bytes, inspect_model_footprint
    from .ffn_pruner import (
        _chunk_token_batches,
        _eval_mlp_mse,
        _run_local_adamw_reconstruction,
    )
    from .io import extract_qwen3_layer_specs

    if isinstance(num_drop_layers, bool) or num_drop_layers < 0:
        raise ValueError(
            f"num_drop_layers must be a non-negative int, got {num_drop_layers!r}"
        )
    if max_consecutive_drops is not None and (
        isinstance(max_consecutive_drops, bool)
        or not isinstance(max_consecutive_drops, int)
        or max_consecutive_drops < 1
    ):
        raise ValueError(
            "max_consecutive_drops must be a positive int or None, "
            f"got {max_consecutive_drops!r}"
        )

    t_start = time.perf_counter()
    num_layers_before = len(model.model.layers)

    if initial_kept_layer_indices is not None:
        kept_layer_indices = [int(x) for x in initial_kept_layer_indices]
        if len(kept_layer_indices) != num_layers_before:
            raise ValueError(
                f"initial_kept_layer_indices length ({len(kept_layer_indices)}) "
                f"must equal current model layers ({num_layers_before})"
            )
    else:
        kept_layer_indices = list(range(num_layers_before))

    if orig_num_layers is not None:
        resolved_orig_num_layers = int(orig_num_layers)
    else:
        resolved_orig_num_layers = max(
            num_layers_before,
            (max(kept_layer_indices) + 1) if kept_layer_indices else 0,
        )

    resolved_protect_first = (
        max(4, int(round(0.45 * resolved_orig_num_layers)))
        if protect_first is None
        else int(protect_first)
    )

    fp_before = inspect_model_footprint(model)
    specs_before = extract_qwen3_layer_specs(model)
    params_before = int(fp_before["logical_params"])
    head_dim = int(fp_before["head_dim"])
    kv_bytes_before = estimate_kv_cache_bytes(
        specs_before["layer_kv_heads"], head_dim, seq_len=2048
    )

    if num_drop_layers == 0:
        return {
            "orig_num_layers": resolved_orig_num_layers,
            "num_layers_before": num_layers_before,
            "num_layers_after": num_layers_before,
            "num_dropped": 0,
            "kept_layer_indices": list(kept_layer_indices),
            "dropped_original_layers": [],
            "drop_steps": [],
            "params_before": params_before,
            "params_after": params_before,
            "param_reduction_ratio": 0.0,
            "kv_cache_bytes_2048_before": kv_bytes_before,
            "kv_cache_bytes_2048_after": kv_bytes_before,
            "kv_reduction_ratio": 0.0,
            "kv_cache_reduction_ratio": 0.0,
            "protect_first": resolved_protect_first,
            "protect_last": protect_last,
            "max_consecutive_drops": max_consecutive_drops,
            "apply_magnitude_comp": apply_magnitude_comp,
            "layer_recon_steps": layer_recon_steps,
            "recon_lr": recon_lr,
            "total_elapsed_s": time.perf_counter() - t_start,
        }

    if not token_batches:
        raise ValueError("token_batches must be non-empty when num_drop_layers > 0")
    seq_lens = {len(seq) for seq in token_batches}
    if len(seq_lens) != 1:
        raise ValueError(
            f"All calibration token sequences must have uniform length, got {sorted(seq_lens)}"
        )

    mini_batches = _chunk_token_batches(token_batches, batch_size=batch_size)
    if verbose:
        print(
            f"[Illmined Layer Pruner] Starting iterative deep layer pruning: "
            f"drop={num_drop_layers} / {num_layers_before}L "
            f"(protect_first={resolved_protect_first}, protect_last={protect_last}, "
            f"max_consecutive_drops={max_consecutive_drops}, "
            f"eligible orig=[{resolved_protect_first}..{resolved_orig_num_layers - protect_last - 1}]), "
            f"{len(token_batches)} calib seqs (L={next(iter(seq_lens))}), "
            f"magnitude_comp={apply_magnitude_comp}, layer_recon_steps={layer_recon_steps}",
            flush=True,
        )

    # Precompute compact embeddings (in model native dtype, e.g. bfloat16) and causal mask once.
    h_embed: list[Any] = []
    for mb in mini_batches:
        emb = model.model.embed_tokens(mx.array(mb, dtype=mx.int32))
        mx.eval(emb)
        h_embed.append(emb)
    mask = create_attention_mask(h_embed[0], None)

    dropped_original_layers: list[int] = []
    drop_steps: list[dict[str, Any]] = []

    for drop_iter in range(num_drop_layers):
        t_step = time.perf_counter()
        cur_layers = model.model.layers
        cur_num_layers = len(cur_layers)

        # 1. Stream h_embed through all surviving layers and compute per-layer Block Influence
        #    over FULL sequences (pos 0 included for BOS attention-sink preservation).
        bi_scores: list[float] = []
        h_curr: list[Any] = h_embed
        for pos, layer in enumerate(cur_layers):
            cos_sim_sum = 0.0
            total_tokens = 0
            h_next: list[Any] = []
            for h_in in h_curr:
                h_out = layer(h_in, mask)
                x_f32 = h_in.astype(mx.float32)
                y_f32 = h_out.astype(mx.float32)
                dot = mx.sum(x_f32 * y_f32, axis=-1)
                norm_x = mx.sqrt(mx.sum(x_f32 * x_f32, axis=-1))
                norm_y = mx.sqrt(mx.sum(y_f32 * y_f32, axis=-1))
                cos_b = mx.sum(dot / (norm_x * norm_y + 1e-8))
                mx.eval(h_out, cos_b)
                cos_sim_sum += float(cos_b.item())
                total_tokens += int(h_in.shape[0] * h_in.shape[1])
                h_next.append(h_out)
            bi_scores.append(compute_block_influence_np(cos_sim_sum, total_tokens))
            h_curr = h_next
        del h_curr

        # 2. Pick lowest-BI eligible deep layer (respecting max_consecutive_drops guard).
        drop_pos = select_layer_to_drop_np(
            bi_scores=bi_scores,
            original_indices=kept_layer_indices,
            orig_num_layers=resolved_orig_num_layers,
            protect_first=resolved_protect_first,
            protect_last=protect_last,
            max_consecutive_drops=max_consecutive_drops,
        )
        dropped_orig_idx = kept_layer_indices[drop_pos]
        dropped_bi = bi_scores[drop_pos]

        # 3. Capture calibration boundary hidden states BEFORE removing drop_pos:
        #    - h_before_drop: input entering drop_pos
        #    - h_after_next_dense: output of (drop_pos + 1) while drop_pos is still present
        has_next_layer = (drop_pos + 1) < cur_num_layers
        compensated_orig_idx = (
            kept_layer_indices[drop_pos + 1] if has_next_layer else None
        )

        h_before_drop: list[Any] = []
        h_after_next_dense: list[Any] = []
        if has_next_layer:
            h_stream: list[Any] = h_embed
            for pos in range(drop_pos):
                layer_p = cur_layers[pos]
                h_next_s: list[Any] = []
                for h_b in h_stream:
                    out_p = layer_p(h_b, mask)
                    mx.eval(out_p)
                    h_next_s.append(out_p)
                h_stream = h_next_s
            h_before_drop = list(h_stream)

            drop_layer = cur_layers[drop_pos]
            surviving_next = cur_layers[drop_pos + 1]
            for h_b in h_before_drop:
                h_d1 = drop_layer(h_b, mask)
                h_d2 = surviving_next(h_d1, mask)
                mx.eval(h_d2)
                h_after_next_dense.append(h_d2)

        # 4. Physically drop the selected layer and synchronize model layer counts.
        removed_layer = model.model.layers.pop(drop_pos)
        del removed_layer
        kept_layer_indices.pop(drop_pos)
        dropped_original_layers.append(dropped_orig_idx)

        new_num_layers = len(model.model.layers)
        model.model.num_hidden_layers = new_num_layers
        if hasattr(model, "args") and hasattr(model.args, "num_hidden_layers"):
            model.args.num_hidden_layers = new_num_layers
        if hasattr(model.model, "args") and hasattr(model.model.args, "num_hidden_layers"):
            model.model.args.num_hidden_layers = new_num_layers

        alpha_raw = 1.0
        alpha_applied = 1.0
        comp_accepted = False
        mse_before_comp = 0.0
        mse_after_comp = 0.0
        mse_after_recon = 0.0
        recon_accepted = False

        if has_next_layer:
            next_layer = model.model.layers[drop_pos]

            # 5. Prune&Comp offline residual magnitude compensation (full sequence incl. pos 0).
            sq_err_sum = 0.0
            total_elems = 0
            delta_dot_target_diff = 0.0
            delta_sq_sum = 0.0
            for h_b, h_tgt in zip(h_before_drop, h_after_next_dense):
                pred = next_layer(h_b, mask).astype(mx.float32)
                h_b_f32 = h_b.astype(mx.float32)
                h_tgt_f32 = h_tgt.astype(mx.float32)
                diff = pred - h_tgt_f32
                delta = pred - h_b_f32
                target_diff = h_tgt_f32 - h_b_f32

                sq_b = mx.sum(diff * diff)
                dot_b = mx.sum(delta * target_diff)
                dsq_b = mx.sum(delta * delta)
                mx.eval(sq_b, dot_b, dsq_b)

                sq_err_sum += float(sq_b.item())
                delta_dot_target_diff += float(dot_b.item())
                delta_sq_sum += float(dsq_b.item())
                total_elems += int(diff.size)

            mse_before_comp = sq_err_sum / max(total_elems, 1)
            mse_after_comp = mse_before_comp

            if apply_magnitude_comp:
                alpha_raw = compute_prune_and_comp_scale_np(
                    delta_dot_target_diff=delta_dot_target_diff,
                    delta_sq_sum=delta_sq_sum,
                )
                orig_o_w = next_layer.self_attn.o_proj.weight
                orig_down_w = next_layer.mlp.down_proj.weight
                o_dtype = orig_o_w.dtype
                down_dtype = orig_down_w.dtype

                alpha_mx = mx.array(alpha_raw, dtype=mx.float32)
                next_layer.self_attn.o_proj.weight = (
                    orig_o_w.astype(mx.float32) * alpha_mx
                ).astype(o_dtype)
                next_layer.mlp.down_proj.weight = (
                    orig_down_w.astype(mx.float32) * alpha_mx
                ).astype(down_dtype)
                mx.eval(
                    next_layer.self_attn.o_proj.weight,
                    next_layer.mlp.down_proj.weight,
                )

                cand_mse = _eval_block_mse(
                    next_layer, h_before_drop, h_after_next_dense, mask
                )
                if cand_mse < mse_before_comp:
                    mse_after_comp = cand_mse
                    alpha_applied = alpha_raw
                    comp_accepted = True
                else:
                    # Strict monotonic guard: revert rescaling if MSE did not improve.
                    next_layer.self_attn.o_proj.weight = orig_o_w
                    next_layer.mlp.down_proj.weight = orig_down_w
                    mx.eval(
                        next_layer.self_attn.o_proj.weight,
                        next_layer.mlp.down_proj.weight,
                    )
                    mse_after_comp = mse_before_comp
                    alpha_applied = 1.0
                    comp_accepted = False
                del orig_o_w, orig_down_w

            # 6. Adjacent-block local AdamW reconstruction on next_layer.mlp
            #    (aligning h_mid_after_drop + next_layer.mlp(ln2(h_mid_after_drop))
            #     directly to h_after_next_dense over full sequence including pos 0).
            mse_after_recon = mse_after_comp
            if layer_recon_steps > 0:
                mlp_in_list: list[Any] = []
                y_target_list: list[Any] = []
                target_sq_sum = 0.0
                target_elems = 0

                for h_b, h_tgt in zip(h_before_drop, h_after_next_dense):
                    h_mid = h_b + next_layer.self_attn(
                        next_layer.input_layernorm(h_b), mask
                    )
                    mlp_in = next_layer.post_attention_layernorm(h_mid)
                    y_tgt = h_tgt - h_mid
                    y_f32 = y_tgt.astype(mx.float32)
                    t_sq = mx.sum(y_f32 * y_f32)
                    mx.eval(mlp_in, y_tgt, t_sq)

                    mlp_in_list.append(mlp_in)
                    y_target_list.append(y_tgt)
                    target_sq_sum += float(t_sq.item())
                    target_elems += int(y_f32.size)

                target_energy = max(target_sq_sum / max(target_elems, 1), 1e-12)
                weight_dtype = next_layer.mlp.down_proj.weight.dtype
                pre_recon_mlp_weights = tree_map(
                    lambda w: w, next_layer.mlp.parameters()
                )
                baseline_mlp_mse = _eval_mlp_mse(
                    next_layer.mlp, mlp_in_list, y_target_list
                )

                _, mlp_recon_accepted = _run_local_adamw_reconstruction(
                    new_mlp=next_layer.mlp,
                    mlp_inputs=mlp_in_list,
                    y_targets=y_target_list,
                    weight_dtype=weight_dtype,
                    baseline_mse=baseline_mlp_mse,
                    target_energy=target_energy,
                    recon_steps=layer_recon_steps,
                    recon_lr=recon_lr,
                )
                if mlp_recon_accepted:
                    cand_block_mse = _eval_block_mse(
                        next_layer, h_before_drop, h_after_next_dense, mask
                    )
                    if cand_block_mse < mse_after_comp:
                        mse_after_recon = cand_block_mse
                        recon_accepted = True
                    else:
                        next_layer.mlp.update(pre_recon_mlp_weights)
                        mx.eval(next_layer.mlp.parameters())
                        mse_after_recon = mse_after_comp
                        recon_accepted = False
                del mlp_in_list, y_target_list, pre_recon_mlp_weights

        # 7. Free temporary boundary tensors and reclaim Metal memory immediately.
        del h_before_drop, h_after_next_dense
        mx.clear_cache()

        step_elapsed = time.perf_counter() - t_step
        step_record = {
            "drop_iter": drop_iter + 1,
            "drop_pos": drop_pos,
            "dropped_original_layer": dropped_orig_idx,
            "block_influence": dropped_bi,
            "compensated_original_layer": compensated_orig_idx,
            "alpha_raw": alpha_raw,
            "alpha_applied": alpha_applied,
            "comp_accepted": comp_accepted,
            "mse_before_comp": mse_before_comp,
            "mse_after_comp": mse_after_comp,
            "mse_after_recon": mse_after_recon,
            "recon_accepted": recon_accepted,
            "elapsed_s": step_elapsed,
        }
        drop_steps.append(step_record)

        if verbose:
            print(
                f"  [Drop {drop_iter + 1}/{num_drop_layers}] "
                f"dropped orig Layer {dropped_orig_idx:02d} (BI={dropped_bi:.4f}) | "
                f"comp Layer {compensated_orig_idx if compensated_orig_idx is not None else -1:02d} "
                f"alpha={alpha_applied:.4f} (raw={alpha_raw:.4f}, ok={comp_accepted}) | "
                f"MSE {mse_before_comp:.5f}->{mse_after_comp:.5f}->{mse_after_recon:.5f} "
                f"(recon_ok={recon_accepted}, {step_elapsed:.2f}s)",
                flush=True,
            )

    del h_embed, mask
    mx.clear_cache()

    fp_after = inspect_model_footprint(model)
    specs_after = extract_qwen3_layer_specs(model)
    params_after = int(fp_after["logical_params"])
    kv_bytes_after = estimate_kv_cache_bytes(
        specs_after["layer_kv_heads"], head_dim, seq_len=2048
    )
    param_reduction = (
        1.0 - (params_after / params_before) if params_before > 0 else 0.0
    )
    kv_reduction = (
        1.0 - (kv_bytes_after / kv_bytes_before) if kv_bytes_before > 0 else 0.0
    )
    total_elapsed = time.perf_counter() - t_start

    if verbose:
        print(
            f"[Illmined Layer Pruner] Done in {total_elapsed:.1f}s | "
            f"Layers: {num_layers_before} -> {len(model.model.layers)} "
            f"(dropped orig={dropped_original_layers}) | "
            f"Params: {params_before / 1e9:.3f}B -> {params_after / 1e9:.3f}B "
            f"(-{100.0 * param_reduction:.2f}%) | "
            f"KV cache -{100.0 * kv_reduction:.2f}%",
            flush=True,
        )

    return {
        "orig_num_layers": resolved_orig_num_layers,
        "num_layers_before": num_layers_before,
        "num_layers_after": len(model.model.layers),
        "num_dropped": len(dropped_original_layers),
        "kept_layer_indices": list(kept_layer_indices),
        "dropped_original_layers": dropped_original_layers,
        "drop_steps": drop_steps,
        "params_before": params_before,
        "params_after": params_after,
        "param_reduction_ratio": param_reduction,
        "kv_cache_bytes_2048_before": kv_bytes_before,
        "kv_cache_bytes_2048_after": kv_bytes_after,
        "kv_reduction_ratio": kv_reduction,
        "kv_cache_reduction_ratio": kv_reduction,
        "protect_first": resolved_protect_first,
        "protect_last": protect_last,
        "max_consecutive_drops": max_consecutive_drops,
        "apply_magnitude_comp": apply_magnitude_comp,
        "layer_recon_steps": layer_recon_steps,
        "recon_lr": recon_lr,
        "total_elapsed_s": total_elapsed,
    }

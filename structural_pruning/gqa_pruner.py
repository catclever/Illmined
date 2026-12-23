"""Dimension 2: Qwen3 GQA whole-group attention head pruning + joint GQA/FFN pipeline.

Combines:
1. Exact per-group output-perturbation scoring (``rank_gqa_groups_np``) over full
   calibration sequences (including token position 0 for BOS attention sinks).
2. Whole-group physical slicing of ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``
   (preserving ``q_norm`` / ``k_norm`` directly and guaranteeing 64-alignment
   since Qwen3 ``head_dim=128``).
3. ``Putri`` closed-form Residual Ridge update on ``o_proj`` anchored at the
   sliced pretrained weights ``w0`` with strict monotonic MSE guard (can be
   disabled via ``use_ridge=False`` for clean 3-tier ablation studies).
4. ``Free-Lunch`` single-attention local ``AdamW`` reconstruction (optimizing
   ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj`` in float32 master weights with
   ``q_norm``/``k_norm`` frozen and monotonic best-MSE guard).
5. Seamless joint sequential composition (``prune_qwen3_joint``) where same-layer
   FFN Ridge + AdamW automatically absorbs any tiny residual drift from GQA pruning.

All pure-NumPy math helpers sit at top level with ZERO ``mlx`` imports so unit
tests execute cleanly without a Metal GPU device.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Sequence

import numpy as np

from .ffn_pruner import (
    _chunk_token_batches,
    prune_single_layer_ffn,
    solve_ridge_update_np,
)
from .schedules import expand_gqa_keep_indices_np


def rank_gqa_groups_np(
    group_output_sq_sums: np.ndarray,
    keep_kv: int,
) -> np.ndarray:
    """Rank GQA KV head groups by exact output perturbation norm ``sqrt(sq_sum)``.

    Args:
        group_output_sq_sums: 1D array of shape ``(orig_kv,)`` containing
            accumulated squared output norms ``sum(||A_g W_{O,g}^T||_F^2)``
            across all calibration tokens (including position 0).
        keep_kv: Number of GQA KV groups to retain (``1 <= keep_kv <= orig_kv``).

    Returns:
        1D ``np.int64`` array of length ``keep_kv`` sorted in ascending index order.
    """
    sq_sums = np.asarray(group_output_sq_sums, dtype=np.float64)
    if sq_sums.ndim != 1:
        raise ValueError(
            f"group_output_sq_sums must be 1D, got shape {sq_sums.shape}"
        )

    total_groups = sq_sums.shape[0]
    if isinstance(keep_kv, bool) or keep_kv <= 0 or keep_kv > total_groups:
        raise ValueError(
            f"keep_kv must be in [1, {total_groups}], got {keep_kv}"
        )

    if keep_kv == total_groups:
        return np.arange(total_groups, dtype=np.int64)

    cleaned = np.where(np.isnan(sq_sums), -np.inf, sq_sums)
    scores = np.where(
        np.isposinf(cleaned),
        np.finfo(np.float64).max,
        np.where(cleaned < 0.0, -np.inf, np.sqrt(np.maximum(cleaned, 0.0))),
    )

    # Stable descending sort so ties break deterministically by lower group index.
    top_indices = np.argsort(-scores, kind="mergesort")[:keep_kv]
    return np.sort(top_indices).astype(np.int64)


def _compute_pre_oproj_attention(attn_module: Any, x: Any, mask: Any) -> Any:
    """Run Qwen3 Attention up to (and excluding) ``o_proj``.

    Returns tensor of shape ``(B, L, n_heads * head_dim)`` matching the exact
    input to ``attn_module.o_proj`` in ``mlx_lm.models.qwen3.Attention.__call__``.
    """
    from mlx_lm.models.base import scaled_dot_product_attention

    B, L, _ = x.shape
    queries = attn_module.q_proj(x)
    keys = attn_module.k_proj(x)
    values = attn_module.v_proj(x)

    queries = attn_module.q_norm(
        queries.reshape(B, L, attn_module.n_heads, -1)
    ).transpose(0, 2, 1, 3)
    keys = attn_module.k_norm(
        keys.reshape(B, L, attn_module.n_kv_heads, -1)
    ).transpose(0, 2, 1, 3)
    values = values.reshape(B, L, attn_module.n_kv_heads, -1).transpose(0, 2, 1, 3)

    queries = attn_module.rope(queries)
    keys = attn_module.rope(keys)

    output = scaled_dot_product_attention(
        queries, keys, values, cache=None, scale=attn_module.scale, mask=mask
    )
    return output.transpose(0, 2, 1, 3).reshape(B, L, -1)


def _eval_attn_mse(
    attn_module: Any,
    attn_inputs: Sequence[Any],
    y_targets: Sequence[Any],
    mask: Any,
) -> float:
    import mlx.core as mx

    total_sq_err = 0.0
    total_elems = 0
    for a_in, y_tgt in zip(attn_inputs, y_targets):
        pred = attn_module(a_in, mask).astype(mx.float32)
        diff = pred - y_tgt.astype(mx.float32)
        sq = mx.sum(diff * diff)
        mx.eval(sq)
        total_sq_err += float(sq.item())
        total_elems += int(diff.size)
    return total_sq_err / max(total_elems, 1)


def _run_local_attn_adamw_reconstruction(
    new_attn: Any,
    attn_inputs: Sequence[Any],
    y_targets: Sequence[Any],
    mask: Any,
    weight_dtype: Any,
    baseline_mse: float,
    target_energy: float,
    recon_steps: int,
    recon_lr: float,
) -> tuple[float, bool]:
    """Run Free-Lunch single-attention local AdamW reconstruction on ``new_attn``.

    Optimizes the four linear projections (``q_proj``, ``k_proj``, ``v_proj``,
    ``o_proj``) in ``float32`` master weights while keeping ``q_norm`` and
    ``k_norm`` frozen, normalizes full-sequence MSE (including pos 0) by
    ``target_energy``, uses cosine LR decay + gradient norm clipping ``1.0``,
    and enforces a strict monotonic best-MSE guard in ``weight_dtype``.
    """
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map

    best_weights = tree_map(lambda w: w, new_attn.parameters())
    best_mse = baseline_mse
    accepted = False

    # Promote full module parameters to float32 for accurate micro-updates,
    # keeping q_norm/k_norm frozen so only the 4 linear projections update.
    new_attn.update(tree_map(lambda w: w.astype(mx.float32), new_attn.parameters()))
    new_attn.freeze(recurse=True)
    new_attn.q_proj.unfreeze()
    new_attn.k_proj.unfreeze()
    new_attn.v_proj.unfreeze()
    new_attn.o_proj.unfreeze()
    mx.eval(new_attn.parameters())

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
    mask_f32 = (
        mask.astype(mx.float32)
        if (mask is not None and not isinstance(mask, str) and mask.dtype != mx.bool_)
        else mask
    )

    def loss_fn(x_f32: mx.array, y_f32: mx.array) -> mx.array:
        pred = new_attn(x_f32, mask_f32)
        diff = pred - y_f32
        return mx.mean(diff * diff) / energy_scale

    loss_and_grad = nn.value_and_grad(new_attn, loss_fn)
    num_batches = len(attn_inputs)
    check_steps = {recon_steps - 1}
    if recon_steps >= 10:
        check_steps.add(recon_steps // 2)
    if recon_steps >= 20:
        check_steps.add((3 * recon_steps) // 4)

    for step in range(recon_steps):
        b_idx = step % num_batches
        x_f32 = attn_inputs[b_idx].astype(mx.float32)
        y_f32 = y_targets[b_idx].astype(mx.float32)

        _, grads = loss_and_grad(x_f32, y_f32)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(new_attn, grads)
        mx.eval(new_attn.parameters(), optimizer.state)

        if step in check_steps:
            cand_cast = tree_map(lambda w: w.astype(weight_dtype), new_attn.parameters())
            mx.eval(cand_cast)
            saved_f32 = tree_map(lambda w: w, new_attn.parameters())
            new_attn.update(cand_cast)
            cand_mse = _eval_attn_mse(new_attn, attn_inputs, y_targets, mask)
            if cand_mse < best_mse:
                best_mse = cand_mse
                best_weights = cand_cast
                accepted = True
            if step < recon_steps - 1:
                new_attn.update(saved_f32)

    new_attn.unfreeze(recurse=True)
    new_attn.update(best_weights)
    mx.eval(new_attn.parameters())
    return best_mse, accepted


def prune_single_layer_gqa(
    layer: Any,
    h_curr_list: Sequence[Any],
    h_mid_dense_list: Sequence[Any],
    mask: Any,
    target_kv: int,
    ridge_lambda: float = 0.05,
    recon_steps: int = 15,
    recon_lr: float = 5e-5,
    use_ridge: bool = True,
) -> dict[str, Any]:
    """Prune a single Qwen3 layer's GQA attention block in-place.

    Aligns ``h_curr + new_attn(input_layernorm(h_curr), mask)`` to
    ``h_mid_dense`` on full calibration sequences (including token position 0
    for BOS attention-sink preservation).

    When ``use_ridge=False``, Pass 2 Gram matrix accumulation and closed-form
    Ridge solving are skipped completely (``mse_ridge = mse_naive``,
    ``ridge_accepted = False``) for clean 3-tier ablation studies.

    Returns:
        Dictionary with per-layer GQA pruning diagnostics and MSE metrics.
    """
    import mlx.core as mx
    from mlx_lm.models.qwen3 import Attention

    t_layer = time.perf_counter()
    orig_kv = int(layer.self_attn.n_kv_heads)
    orig_q = int(layer.self_attn.n_heads)
    if orig_q % orig_kv != 0:
        raise ValueError(
            f"Layer attention violates GQA divisibility: n_heads={orig_q}, n_kv_heads={orig_kv}"
        )
    heads_per_group = orig_q // orig_kv
    head_dim = int(layer.self_attn.q_norm.weight.shape[0])
    dim = int(layer.self_attn.o_proj.weight.shape[0])
    weight_dtype = layer.self_attn.o_proj.weight.dtype

    if target_kv <= 0:
        raise ValueError(f"target_kv must be positive, got {target_kv}")

    if target_kv >= orig_kv:
        elapsed_l = time.perf_counter() - t_layer
        return {
            "orig_kv": orig_kv,
            "new_kv": orig_kv,
            "orig_q": orig_q,
            "new_q": orig_q,
            "pruned": False,
            "use_ridge": use_ridge,
            "keep_kv_indices": list(range(orig_kv)),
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

    # Prepare layer-normalized attention inputs and dense residual targets
    # (full sequence including pos 0 to preserve BOS attention sinks).
    attn_in_list: list[Any] = []
    y_attn_target_list: list[Any] = []
    target_sq_sum = 0.0
    target_elems = 0

    for h_c, h_md in zip(h_curr_list, h_mid_dense_list):
        a_in = layer.input_layernorm(h_c)
        y_tgt = h_md - h_c
        y_f32 = y_tgt.astype(mx.float32)
        t_sq = mx.sum(y_f32 * y_f32)
        mx.eval(a_in, y_tgt, t_sq)

        attn_in_list.append(a_in)
        y_attn_target_list.append(y_tgt)
        target_sq_sum += float(t_sq.item())
        target_elems += int(y_f32.size)

    target_energy = max(target_sq_sum / max(target_elems, 1), 1e-12)

    # Pass 1: Exact GQA group output-perturbation scoring across ALL tokens (pos 0 included).
    # Cache pre-o_proj attn_concat in model dtype when use_ridge=True so Pass 2 avoids redundant SDPA.
    group_width = heads_per_group * head_dim
    o_weight_f32 = layer.self_attn.o_proj.weight.astype(mx.float32)
    mx.eval(o_weight_f32)

    group_sq_sum = np.zeros((orig_kv,), dtype=np.float64)
    attn_concat_list: list[Any] = []

    for a_in in attn_in_list:
        attn_concat = _compute_pre_oproj_attention(layer.self_attn, a_in, mask)
        sq_batch: list[Any] = []
        for g in range(orig_kv):
            c0 = g * group_width
            c1 = (g + 1) * group_width
            a_g = attn_concat[..., c0:c1].astype(mx.float32)
            w_og = o_weight_f32[:, c0:c1]
            contrib_g = a_g @ w_og.T
            sq_batch.append(mx.sum(contrib_g * contrib_g))
        if use_ridge:
            mx.eval(attn_concat, *sq_batch)
            attn_concat_list.append(attn_concat)
        else:
            mx.eval(*sq_batch)
        for g, sq_val in enumerate(sq_batch):
            group_sq_sum[g] += float(sq_val.item())

    del o_weight_f32

    keep_kv_idx = rank_gqa_groups_np(group_sq_sum, target_kv)
    idx_map = expand_gqa_keep_indices_np(
        keep_kv_indices=keep_kv_idx,
        heads_per_group=heads_per_group,
        head_dim=head_dim,
    )
    kv_rows_mx = mx.array(idx_map["kv_rows"], dtype=mx.int32)
    q_rows_mx = mx.array(idx_map["q_rows"], dtype=mx.int32)

    # Pass 2: Physical whole-group slice + optional Putri Residual Ridge on o_proj + monotonic guard.
    target_q = target_kv * heads_per_group
    target_q_dim = target_q * head_dim

    new_layer_args = copy.copy(layer.args)
    new_layer_args.num_key_value_heads = target_kv
    new_layer_args.num_attention_heads = target_q

    new_attn = Attention(new_layer_args)
    new_attn.q_proj.weight = mx.take(layer.self_attn.q_proj.weight, q_rows_mx, axis=0)
    new_attn.k_proj.weight = mx.take(layer.self_attn.k_proj.weight, kv_rows_mx, axis=0)
    new_attn.v_proj.weight = mx.take(layer.self_attn.v_proj.weight, kv_rows_mx, axis=0)
    new_attn.o_proj.weight = mx.take(layer.self_attn.o_proj.weight, q_rows_mx, axis=1)
    # q_norm and k_norm are per-head RMSNorm(head_dim=128), invariant to head count.
    new_attn.q_norm.weight = layer.self_attn.q_norm.weight
    new_attn.k_norm.weight = layer.self_attn.k_norm.weight
    mx.eval(new_attn.parameters())

    mse_naive = _eval_attn_mse(new_attn, attn_in_list, y_attn_target_list, mask)

    if use_ridge:
        naive_o_weight = new_attn.o_proj.weight
        naive_o_np = np.array(naive_o_weight.astype(mx.float32), dtype=np.float64)

        # Stream surviving pre-o_proj activations directly from cached attn_concat (exact match).
        xtx = mx.zeros((target_q_dim, target_q_dim), dtype=mx.float32)
        xty = mx.zeros((target_q_dim, dim), dtype=mx.float32)
        for attn_concat, y_tgt in zip(attn_concat_list, y_attn_target_list):
            a_p = mx.take(attn_concat, q_rows_mx, axis=-1).astype(mx.float32)
            a_flat = a_p.reshape(-1, target_q_dim)
            y_flat = y_tgt.astype(mx.float32).reshape(-1, dim)
            xtx = xtx + (a_flat.T @ a_flat)
            xty = xty + (a_flat.T @ y_flat)
            mx.eval(xtx, xty)

        del attn_concat_list

        xtx_np = np.array(xtx, dtype=np.float64)
        xty_np = np.array(xty, dtype=np.float64)
        del xtx, xty

        w_o_np = solve_ridge_update_np(
            xtx_np,
            xty_np,
            rel_lambda=ridge_lambda,
            w0=naive_o_np,
        )
        new_attn.o_proj.weight = mx.array(w_o_np, dtype=mx.float32).astype(weight_dtype)
        mx.eval(new_attn.o_proj.weight)
        del xtx_np, xty_np, w_o_np, naive_o_np

        cand_mse_ridge = _eval_attn_mse(new_attn, attn_in_list, y_attn_target_list, mask)
        if cand_mse_ridge < mse_naive:
            mse_ridge = cand_mse_ridge
            ridge_accepted = True
        else:
            # Strict monotonic guard: revert to sliced pretrained o_proj if Ridge regresses.
            new_attn.o_proj.weight = naive_o_weight
            mx.eval(new_attn.o_proj.weight)
            mse_ridge = mse_naive
            ridge_accepted = False
        del naive_o_weight
    else:
        del attn_concat_list
        mse_ridge = mse_naive
        ridge_accepted = False

    # Pass 3: Optional Free-Lunch single-attention local AdamW reconstruction.
    if recon_steps > 0:
        mse_recon, recon_accepted = _run_local_attn_adamw_reconstruction(
            new_attn=new_attn,
            attn_inputs=attn_in_list,
            y_targets=y_attn_target_list,
            mask=mask,
            weight_dtype=weight_dtype,
            baseline_mse=mse_ridge,
            target_energy=target_energy,
            recon_steps=recon_steps,
            recon_lr=recon_lr,
        )
    else:
        mse_recon = mse_ridge
        recon_accepted = False

    # Commit pruned attention block and update TransformerBlock metadata.
    old_attn = layer.self_attn
    layer.self_attn = new_attn
    layer.num_attention_heads = target_q
    layer.args = new_layer_args
    del old_attn, attn_in_list, y_attn_target_list
    mx.clear_cache()

    elapsed_l = time.perf_counter() - t_layer
    return {
        "orig_kv": orig_kv,
        "new_kv": target_kv,
        "orig_q": orig_q,
        "new_q": target_q,
        "pruned": True,
        "use_ridge": use_ridge,
        "keep_kv_indices": [int(x) for x in keep_kv_idx],
        "target_energy": target_energy,
        "mse_naive": mse_naive,
        "mse_ridge": mse_ridge,
        "mse_recon": mse_recon,
        "rel_mse_naive": mse_naive / target_energy,
        "rel_mse_ridge": mse_ridge / target_energy,
        "rel_mse_recon": mse_recon / target_energy,
        "ridge_accepted": ridge_accepted,
        "recon_accepted": recon_accepted,
        "elapsed_s": elapsed_l,
    }


def prune_qwen3_joint(
    model: Any,
    token_batches: Sequence[Sequence[int]],
    target_widths: Sequence[int] | None = None,
    target_kv_heads: Sequence[int] | None = None,
    ridge_lambda: float = 0.05,
    ffn_recon_steps: int = 25,
    gqa_recon_steps: int = 15,
    recon_lr: float = 5e-5,
    batch_size: int = 4,
    verbose: bool = True,
    use_ridge: bool = True,
) -> dict[str, Any]:
    """Sequentially prune Qwen3 GQA attention groups and/or FFN widths layer by layer.

    Within each layer ``l``:
    1. Computes the reference dense sub-block states ``h_mid_dense`` and ``h_dense_next``.
    2. If ``target_kv_heads[l] < orig_kv``, prunes GQA attention via
       ``prune_single_layer_gqa`` to align ``h_curr + new_attn(ln1(h_curr))`` to
       ``h_mid_dense``.
    3. Propagates ``h_mid_curr`` and (if ``target_widths[l] < orig_inter``) prunes
       FFN via ``prune_single_layer_ffn`` to align ``h_mid_curr + new_mlp(ln2(h_mid_curr))``
       to ``h_dense_next``, automatically absorbing any tiny residual drift from
       same-layer GQA pruning.
    """
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask

    from .eval.metrics import estimate_kv_cache_bytes, inspect_model_footprint
    from .io import extract_qwen3_layer_specs

    layers = model.model.layers
    num_layers = len(layers)
    if not token_batches:
        raise ValueError("token_batches must be non-empty")

    seq_lens = {len(seq) for seq in token_batches}
    if len(seq_lens) != 1:
        raise ValueError(
            f"All calibration token sequences must have uniform length, got {sorted(seq_lens)}"
        )

    t_start = time.perf_counter()
    fp_before = inspect_model_footprint(model)
    specs_before = extract_qwen3_layer_specs(model)
    orig_widths = list(specs_before["layer_intermediate_sizes"])
    orig_kv_heads = list(specs_before["layer_kv_heads"])
    orig_q_heads = list(specs_before["layer_q_heads"])
    params_before = int(fp_before["logical_params"])
    head_dim = int(fp_before["head_dim"])

    resolved_widths = (
        list(orig_widths) if target_widths is None else [int(w) for w in target_widths]
    )
    resolved_kv_heads = (
        list(orig_kv_heads)
        if target_kv_heads is None
        else [int(k) for k in target_kv_heads]
    )

    if len(resolved_widths) != num_layers:
        raise ValueError(
            f"target_widths length ({len(resolved_widths)}) must equal num_layers ({num_layers})"
        )
    if len(resolved_kv_heads) != num_layers:
        raise ValueError(
            f"target_kv_heads length ({len(resolved_kv_heads)}) must equal num_layers ({num_layers})"
        )

    mini_batches = _chunk_token_batches(token_batches, batch_size=batch_size)
    if verbose:
        print(
            f"[Illmined Joint Pruner] Starting sequential pruning: "
            f"{num_layers} layers, {len(token_batches)} calib seqs (L={next(iter(seq_lens))}), "
            f"batch_size={batch_size}, use_ridge={use_ridge}, ridge_lambda={ridge_lambda}, "
            f"gqa_recon_steps={gqa_recon_steps}, ffn_recon_steps={ffn_recon_steps}, "
            f"recon_lr={recon_lr}",
            flush=True,
        )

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
        orig_kv = int(layer.self_attn.n_kv_heads)
        orig_q = int(layer.self_attn.n_heads)
        target_w = int(resolved_widths[layer_idx])
        target_kv = int(resolved_kv_heads[layer_idx])

        do_gqa = target_kv < orig_kv
        do_ffn = target_w < orig_inter

        # 1. Propagate dense reference trajectory through untouched layer first.
        h_mid_dense_list: list[Any] = []
        h_dense_next_list: list[Any] = []
        if do_gqa:
            for h_d in h_dense:
                h_md = h_d + layer.self_attn(layer.input_layernorm(h_d), mask)
                h_dn = h_md + layer.mlp(layer.post_attention_layernorm(h_md))
                mx.eval(h_md, h_dn)
                h_mid_dense_list.append(h_md)
                h_dense_next_list.append(h_dn)
        else:
            for h_d in h_dense:
                h_dn = layer(h_d, mask)
                mx.eval(h_dn)
                h_dense_next_list.append(h_dn)

        # 2. Fast skip when neither GQA nor FFN is pruned on this layer.
        if not do_gqa and not do_ffn:
            if diverged:
                h_curr_next: list[Any] = []
                for h_c in h_curr:
                    out_c = layer(h_c, mask)
                    mx.eval(out_c)
                    h_curr_next.append(out_c)
                h_curr = h_curr_next
            else:
                h_curr = h_dense_next_list
            h_dense = h_dense_next_list

            elapsed_l = time.perf_counter() - t_layer
            gqa_stats = {
                "orig_kv": orig_kv,
                "new_kv": orig_kv,
                "orig_q": orig_q,
                "new_q": orig_q,
                "pruned": False,
                "use_ridge": use_ridge,
                "keep_kv_indices": list(range(orig_kv)),
                "target_energy": 0.0,
                "mse_naive": 0.0,
                "mse_ridge": 0.0,
                "mse_recon": 0.0,
                "rel_mse_naive": 0.0,
                "rel_mse_ridge": 0.0,
                "rel_mse_recon": 0.0,
                "ridge_accepted": False,
                "recon_accepted": False,
                "elapsed_s": 0.0,
            }
            ffn_stats = {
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
                "elapsed_s": 0.0,
            }
            layer_reports.append(
                {
                    "layer_idx": layer_idx,
                    "orig_kv": orig_kv,
                    "new_kv": orig_kv,
                    "orig_q": orig_q,
                    "new_q": orig_q,
                    "orig_width": orig_inter,
                    "new_width": orig_inter,
                    "gqa": gqa_stats,
                    "ffn": ffn_stats,
                    "elapsed_s": elapsed_l,
                }
            )
            if verbose:
                print(
                    f"  [Layer {layer_idx:02d}/{num_layers - 1:02d}] "
                    f"kv {orig_kv}->{orig_kv}, ffn {orig_inter}->{orig_inter} "
                    f"(skipped, {elapsed_l:.2f}s)",
                    flush=True,
                )
            continue

        # 3. Dimension 2: GQA whole-group head pruning (if scheduled for this layer).
        if do_gqa:
            gqa_stats = prune_single_layer_gqa(
                layer=layer,
                h_curr_list=h_curr,
                h_mid_dense_list=h_mid_dense_list,
                mask=mask,
                target_kv=target_kv,
                ridge_lambda=ridge_lambda,
                recon_steps=gqa_recon_steps,
                recon_lr=recon_lr,
                use_ridge=use_ridge,
            )
            del h_mid_dense_list
            diverged = True
        else:
            gqa_stats = {
                "orig_kv": orig_kv,
                "new_kv": orig_kv,
                "orig_q": orig_q,
                "new_q": orig_q,
                "pruned": False,
                "use_ridge": use_ridge,
                "keep_kv_indices": list(range(orig_kv)),
                "target_energy": 0.0,
                "mse_naive": 0.0,
                "mse_ridge": 0.0,
                "mse_recon": 0.0,
                "rel_mse_naive": 0.0,
                "rel_mse_ridge": 0.0,
                "rel_mse_recon": 0.0,
                "ridge_accepted": False,
                "recon_accepted": False,
                "elapsed_s": 0.0,
            }

        # Propagate post-attention state using (possibly newly pruned) self_attn.
        h_mid_curr_list: list[Any] = []
        for h_c in h_curr:
            h_mc = h_c + layer.self_attn(layer.input_layernorm(h_c), mask)
            mx.eval(h_mc)
            h_mid_curr_list.append(h_mc)

        # 4. Dimension 1: FFN pruning (or passthrough if FFN unchanged on this layer).
        ffn_stats, h_curr_next = prune_single_layer_ffn(
            layer=layer,
            h_mid_curr_list=h_mid_curr_list,
            h_dense_next_list=h_dense_next_list,
            target_w=target_w,
            ridge_lambda=ridge_lambda,
            recon_steps=ffn_recon_steps,
            recon_lr=recon_lr,
            use_ridge=use_ridge,
        )
        if do_ffn:
            diverged = True

        del h_mid_curr_list
        h_curr = h_curr_next
        h_dense = h_dense_next_list
        mx.clear_cache()

        elapsed_l = time.perf_counter() - t_layer
        layer_reports.append(
            {
                "layer_idx": layer_idx,
                "orig_kv": gqa_stats["orig_kv"],
                "new_kv": gqa_stats["new_kv"],
                "orig_q": gqa_stats["orig_q"],
                "new_q": gqa_stats["new_q"],
                "orig_width": ffn_stats["orig_width"],
                "new_width": ffn_stats["new_width"],
                "gqa": gqa_stats,
                "ffn": ffn_stats,
                "elapsed_s": elapsed_l,
            }
        )

        if verbose:
            parts = [f"  [Layer {layer_idx:02d}/{num_layers - 1:02d}]"]
            if do_gqa:
                parts.append(
                    f"GQA kv {gqa_stats['orig_kv']}->{gqa_stats['new_kv']} "
                    f"(q {gqa_stats['orig_q']}->{gqa_stats['new_q']}, "
                    f"rel {gqa_stats['rel_mse_naive']:.3f}->"
                    f"{gqa_stats['rel_mse_ridge']:.3f}->{gqa_stats['rel_mse_recon']:.3f})"
                )
            else:
                parts.append(f"GQA kv {orig_kv}->{orig_kv}")
            if do_ffn:
                parts.append(
                    f"FFN {ffn_stats['orig_width']}->{ffn_stats['new_width']} "
                    f"(rel {ffn_stats['rel_mse_naive']:.3f}->"
                    f"{ffn_stats['rel_mse_ridge']:.3f}->{ffn_stats['rel_mse_recon']:.3f})"
                )
            else:
                parts.append(f"FFN {orig_inter}->{orig_inter}")
            parts.append(f"({elapsed_l:.2f}s)")
            print(" | ".join(parts), flush=True)

    fp_after = inspect_model_footprint(model)
    specs_after = extract_qwen3_layer_specs(model)
    params_after = int(fp_after["logical_params"])
    new_widths = list(specs_after["layer_intermediate_sizes"])
    new_kv_heads = list(specs_after["layer_kv_heads"])
    new_q_heads = list(specs_after["layer_q_heads"])

    total_orig_ffn = sum(orig_widths)
    total_new_ffn = sum(new_widths)
    ffn_prune_realized = (
        1.0 - (total_new_ffn / total_orig_ffn) if total_orig_ffn > 0 else 0.0
    )

    total_orig_kv = sum(orig_kv_heads)
    total_new_kv = sum(new_kv_heads)
    gqa_kv_prune_realized = (
        1.0 - (total_new_kv / total_orig_kv) if total_orig_kv > 0 else 0.0
    )

    kv_bytes_before = estimate_kv_cache_bytes(orig_kv_heads, head_dim, seq_len=2048)
    kv_bytes_after = estimate_kv_cache_bytes(new_kv_heads, head_dim, seq_len=2048)
    kv_cache_reduction = (
        1.0 - (kv_bytes_after / kv_bytes_before) if kv_bytes_before > 0 else 0.0
    )

    param_reduction = (
        1.0 - (params_after / params_before) if params_before > 0 else 0.0
    )
    total_elapsed = time.perf_counter() - t_start

    pruned_gqa = [r["gqa"] for r in layer_reports if r["gqa"]["pruned"]]
    pruned_ffn = [r["ffn"] for r in layer_reports if r["ffn"]["pruned"]]

    mean_gqa_rel_naive = (
        float(np.mean([r["rel_mse_naive"] for r in pruned_gqa])) if pruned_gqa else 0.0
    )
    mean_gqa_rel_ridge = (
        float(np.mean([r["rel_mse_ridge"] for r in pruned_gqa])) if pruned_gqa else 0.0
    )
    mean_gqa_rel_recon = (
        float(np.mean([r["rel_mse_recon"] for r in pruned_gqa])) if pruned_gqa else 0.0
    )

    mean_ffn_rel_naive = (
        float(np.mean([r["rel_mse_naive"] for r in pruned_ffn])) if pruned_ffn else 0.0
    )
    mean_ffn_rel_ridge = (
        float(np.mean([r["rel_mse_ridge"] for r in pruned_ffn])) if pruned_ffn else 0.0
    )
    mean_ffn_rel_recon = (
        float(np.mean([r["rel_mse_recon"] for r in pruned_ffn])) if pruned_ffn else 0.0
    )

    if verbose:
        print(
            f"[Illmined Joint Pruner] Done in {total_elapsed:.1f}s | "
            f"GQA KV pruned={100.0 * gqa_kv_prune_realized:.2f}% "
            f"(KV cache -{100.0 * kv_cache_reduction:.2f}%) | "
            f"FFN pruned={100.0 * ffn_prune_realized:.2f}% | "
            f"Total params: {params_before / 1e9:.3f}B -> {params_after / 1e9:.3f}B "
            f"(-{100.0 * param_reduction:.2f}%) | "
            f"Mean GQA rel-MSE: {mean_gqa_rel_naive:.4f}->{mean_gqa_rel_ridge:.4f}->{mean_gqa_rel_recon:.4f} | "
            f"Mean FFN rel-MSE: {mean_ffn_rel_naive:.4f}->{mean_ffn_rel_ridge:.4f}->{mean_ffn_rel_recon:.4f}",
            flush=True,
        )

    return {
        "num_layers": num_layers,
        "orig_intermediate_sizes": orig_widths,
        "target_widths": new_widths,
        "ffn_prune_ratio_realized": ffn_prune_realized,
        "orig_kv_heads": orig_kv_heads,
        "target_kv_heads": new_kv_heads,
        "orig_q_heads": orig_q_heads,
        "target_q_heads": new_q_heads,
        "gqa_kv_prune_ratio_realized": gqa_kv_prune_realized,
        "kv_cache_bytes_2048_before": kv_bytes_before,
        "kv_cache_bytes_2048_after": kv_bytes_after,
        "kv_cache_reduction_ratio": kv_cache_reduction,
        "params_before": params_before,
        "params_after": params_after,
        "param_reduction_ratio": param_reduction,
        "use_ridge": use_ridge,
        "ridge_lambda": ridge_lambda,
        "ffn_recon_steps": ffn_recon_steps,
        "gqa_recon_steps": gqa_recon_steps,
        "recon_lr": recon_lr,
        "mean_gqa_rel_mse_naive": mean_gqa_rel_naive,
        "mean_gqa_rel_mse_ridge": mean_gqa_rel_ridge,
        "mean_gqa_rel_mse_recon": mean_gqa_rel_recon,
        "mean_ffn_rel_mse_naive": mean_ffn_rel_naive,
        "mean_ffn_rel_mse_ridge": mean_ffn_rel_ridge,
        "mean_ffn_rel_mse_recon": mean_ffn_rel_recon,
        "total_elapsed_s": total_elapsed,
        "layers": layer_reports,
    }


def prune_qwen3_gqa(
    model: Any,
    token_batches: Sequence[Sequence[int]],
    target_kv_heads: Sequence[int],
    ridge_lambda: float = 0.05,
    recon_steps: int = 15,
    recon_lr: float = 5e-5,
    batch_size: int = 4,
    verbose: bool = True,
    use_ridge: bool = True,
) -> dict[str, Any]:
    """Standalone Dimension 2 GQA whole-group attention head pruning wrapper."""
    return prune_qwen3_joint(
        model=model,
        token_batches=token_batches,
        target_widths=None,
        target_kv_heads=target_kv_heads,
        ridge_lambda=ridge_lambda,
        ffn_recon_steps=0,
        gqa_recon_steps=recon_steps,
        recon_lr=recon_lr,
        batch_size=batch_size,
        verbose=verbose,
        use_ridge=use_ridge,
    )

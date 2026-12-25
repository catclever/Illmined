"""Cross-architecture FFN structured width pruning + 5D eval for Gemma-4-E4B-it (MLX).

Reuses the pure-NumPy math solvers (``rank_ffn_channels_np``, ``solve_ridge_update_np``)
and empirical pruning laws established on Qwen3:
  1. Strictly include token position 0 (BOS ``token_id=2``) in every calibration
     sequence, sensitivity score, and Gram matrix accumulation (attention sink law).
  2. Residual Putri Ridge regression anchored at sliced pretrained weights ``W_0``
     with ``rel_lambda=0.05`` and strict monotonic fallback (``mse_ridge >= mse_naive``).
  3. Gemma-4-specific forward invariants:
       - ``embed_tokens(x) * embed_scale``
       - Per-Layer Embeddings (PLE) gating & projection
       - Hybrid ``sliding_attention`` (window=512) / ``full_attention`` masks
       - ``num_kv_shared_layers=18`` via ``previous_kvs`` index map
       - ``geglu(gate, up) = nn.gelu_approx(gate) * up``
       - ``pre_feedforward_layernorm`` / ``post_feedforward_layernorm`` / ``layer_scalar``
  4. 64-aligned surviving FFN widths (``P % 64 == 0``) compatible with native
     MLX 4-bit g64 quantization.

All ``mlx`` / ``mlx_lm`` imports remain lazy inside runtime functions.
"""

from __future__ import annotations

import argparse
import datetime
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .calibration import load_calibration_texts, tokenize_calibration_batches
from .eval.benchmarks import (
    run_fictional_icl,
    run_hellaswag,
    run_open_generation,
    run_wikitext_ppl,
)
from .eval.paired_speed import summarize_paired_trials_np
from .ffn_pruner import rank_ffn_channels_np, solve_ridge_update_np


def load_gemma4_text_model(model_path: str) -> tuple[Any, Any]:
    """Load local Gemma-4-E4B-it in MLX with KV-shared dummy weight stripping."""
    from huggingface_hub import snapshot_download
    from mlx_lm.utils import load_model, load_tokenizer

    path_obj = Path(model_path)
    resolved = (
        path_obj
        if path_obj.is_dir()
        else Path(snapshot_download(model_path, local_files_only=True))
    )
    model, _ = load_model(resolved, strict=False)
    tokenizer = load_tokenizer(resolved)
    model.eval()
    return model, tokenizer


def quantize_gemma4_safe(model: Any, bits: int = 4, group_size: int = 64) -> Any:
    """Apply MLX quantization while skipping non-quantizable modules (e.g., RMSNorm)."""
    import mlx.core as mx
    import mlx.nn as nn

    base_pred = getattr(model, "quant_predicate", None)

    def _pred(path: str, module: Any) -> Any:
        if not hasattr(module, "to_quantized"):
            return False
        return base_pred(path, module) if base_pred is not None else True

    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=_pred)
    mx.eval(model.parameters())
    mx.clear_cache()
    return model


def compute_gemma4_weight_nbytes(model: Any) -> int:
    """Compute exact byte size of all array leaves in an MLX model."""
    from mlx.utils import tree_flatten

    return int(sum(v.nbytes for _, v in tree_flatten(model.parameters())))


def compute_gemma4_logical_params(model: Any) -> int:
    """Count logical parameter elements (unquantized equivalent for linears)."""
    from mlx.utils import tree_flatten

    total = 0
    for _, v in tree_flatten(model.parameters()):
        total += int(v.size)
    return total


def align_width_64(width: int, orig_width: int, min_width: int = 64) -> int:
    """Round width to nearest multiple of 64 within ``[min_width, orig_width]``."""
    aligned = int(round(width / 64.0) * 64)
    aligned = max(min_width, min(orig_width, aligned))
    if aligned % 64 != 0:
        aligned = max(min_width, (aligned // 64) * 64)
    return aligned


def build_gemma4_ffn_target_widths(
    orig_widths: Sequence[int],
    drop_ratio: float,
    protect_first: int = 6,
    protect_last: int = 2,
) -> list[int]:
    """Compute 64-aligned surviving FFN widths with shallow & deep layer protection."""
    num_layers = len(orig_widths)
    if drop_ratio <= 0.0:
        return [int(w) for w in orig_widths]

    # Allocate higher pruning to middle/upper-middle layers while protecting BOS/output layers.
    weights = np.ones(num_layers, dtype=np.float64)
    for i in range(num_layers):
        if i < protect_first:
            weights[i] = 0.0
        elif i >= num_layers - protect_last:
            weights[i] = 0.0

    active_total = float(sum(w for i, w in enumerate(orig_widths) if weights[i] > 0.0))
    total_orig = float(sum(orig_widths))
    target_drop_total = total_orig * float(drop_ratio)
    if active_total <= 0.0:
        return [int(w) for w in orig_widths]

    # Uniform active-layer ratio scaled to hit overall drop_ratio target.
    active_ratio = min(0.65, target_drop_total / active_total)
    out: list[int] = []
    for i, w in enumerate(orig_widths):
        if weights[i] == 0.0:
            out.append(int(w))
        else:
            keep = int(round(w * (1.0 - active_ratio)))
            out.append(align_width_64(keep, int(w), min_width=max(64, int(w) // 4)))
    return out


def ensure_bos_token_batches(
    token_batches: Sequence[Sequence[int]],
    bos_token_id: int | None,
) -> list[list[int]]:
    """Guarantee every calibration sequence begins with ``bos_token_id`` (pos-0 sink)."""
    if bos_token_id is None:
        return [list(seq) for seq in token_batches]
    fixed: list[list[int]] = []
    for seq in token_batches:
        seq_list = [int(t) for t in seq]
        if not seq_list:
            continue
        if seq_list[0] != int(bos_token_id):
            seq_list = [int(bos_token_id)] + seq_list[:-1]
        fixed.append(seq_list)
    return fixed


def _chunk_batches(batches: Sequence[Sequence[int]], batch_size: int) -> list[list[list[int]]]:
    return [
        [list(s) for s in batches[i : i + batch_size]]
        for i in range(0, len(batches), max(1, int(batch_size)))
    ]


def _gemma4_attn_and_ffn_step(
    layer: Any,
    h: Any,
    mask: Any,
    shared_kv: Any,
    offset: Any,
    per_layer_input: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Run one Gemma-4 DecoderLayer returning (h_mid, mlp_in, mlp_out, h_out, (new_kv, new_off))."""
    import mlx.core as mx
    import mlx.nn as nn

    residual = h
    attn_in = layer.input_layernorm(h)
    attn_out, new_kv, new_off = layer.self_attn(
        attn_in, mask, None, shared_kv=shared_kv, offset=offset
    )
    h_mid = residual + layer.post_attention_layernorm(attn_out)

    mlp_in = layer.pre_feedforward_layernorm(h_mid)
    z = nn.gelu_approx(layer.mlp.gate_proj(mlp_in)) * layer.mlp.up_proj(mlp_in)
    mlp_out = layer.mlp.down_proj(z)
    h_after = h_mid + layer.post_feedforward_layernorm(mlp_out)

    if (
        layer.per_layer_input_gate is not None
        and layer.per_layer_projection is not None
        and layer.post_per_layer_input_norm is not None
        and per_layer_input is not None
    ):
        res_ple = h_after
        gate = nn.gelu_approx(layer.per_layer_input_gate(h_after))
        gate = mx.multiply(gate, per_layer_input)
        gate = layer.per_layer_projection(gate)
        gate = layer.post_per_layer_input_norm(gate)
        h_after = res_ple + gate

    if layer.layer_scalar is not None:
        h_after = h_after * layer.layer_scalar

    return h_mid, mlp_in, mlp_out, h_after, (new_kv, new_off)


def prune_gemma4_ffn_sequential(
    model: Any,
    token_batches: Sequence[Sequence[int]],
    target_widths: Sequence[int],
    ridge_lambda: float = 0.05,
    batch_size: int = 4,
    verbose: bool = True,
) -> dict[str, Any]:
    """Sequentially prune Gemma-4-E4B-it GeGLU FFN layers with Residual Putri Ridge.

    Note on memory efficiency: only the active layer's ``shared_kv`` intermediates
    needed by downstream KV-shared layers (layers 24..41) are retained in RAM, and
    the pruning uses the dense layer's exact ``mlp_out`` as the linear target ``Y``
    for the Residual Putri Ridge solve anchored at sliced ``W_0``.
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.base import create_attention_mask

    inner = model.language_model.model
    layers = inner.layers
    num_layers = len(layers)
    if len(target_widths) != num_layers:
        raise ValueError(
            f"target_widths len ({len(target_widths)}) != num_layers ({num_layers})"
        )

    t_start = time.perf_counter()
    mini_batches = _chunk_batches(token_batches, batch_size=batch_size)
    num_mb = len(mini_batches)

    # Identify which layer outputs must be cached as shared_kv for later layers.
    needed_kv_sources: dict[int, int] = {}
    for consumer_idx in range(num_layers):
        src_idx = inner.previous_kvs[consumer_idx]
        if src_idx != consumer_idx:
            needed_kv_sources[src_idx] = max(needed_kv_sources.get(src_idx, -1), consumer_idx)

    # Build initial embeddings and per-layer inputs once per mini-batch.
    h_curr: list[Any] = []
    ple_per_mb: list[Any] = []
    for mb in mini_batches:
        inp = mx.array(mb, dtype=mx.int32)
        emb = inner.embed_tokens(inp)
        h0 = emb * inner.embed_scale
        ple = None
        if inner.hidden_size_per_layer_input:
            ple_raw = inner._get_per_layer_inputs(inp, emb)
            ple = inner._project_per_layer_inputs(h0, ple_raw)
        mx.eval(h0)
        if ple is not None:
            mx.eval(ple)
        h_curr.append(h0)
        ple_per_mb.append(ple)

    masks = {
        "full_attention": create_attention_mask(h_curr[0], None),
        "sliding_attention": create_attention_mask(
            h_curr[0], None, window_size=inner.window_size
        ),
    }

    kv_cache_by_src: dict[int, list[tuple[Any, Any]]] = {}
    orig_widths = [int(layer.mlp.gate_proj.weight.shape[0]) for layer in layers]
    layer_reports: list[dict[str, Any]] = []

    if verbose:
        print(
            f"[Gemma-4 FFN Pruner] Pruning {num_layers} layers | "
            f"{len(token_batches)} calib seqs (L={len(token_batches[0])}) | "
            f"batch_size={batch_size} | ridge_lambda={ridge_lambda}",
            flush=True,
        )

    for layer_idx, layer in enumerate(layers):
        t_layer = time.perf_counter()
        orig_w = orig_widths[layer_idx]
        target_w = int(target_widths[layer_idx])
        mask = masks[layer.layer_type]
        src_idx = inner.previous_kvs[layer_idx]
        use_shared = src_idx != layer_idx

        # Pass 1: forward all mini-batches to collect RMS activation scores (if pruning)
        # and save shared_kv if this layer is a KV source for layers >= 24.
        if target_w >= orig_w:
            h_next_list: list[Any] = []
            saved_kv: list[tuple[Any, Any]] = []
            for mb_i, h in enumerate(h_curr):
                ple_i = ple_per_mb[mb_i][:, :, layer_idx, :] if ple_per_mb[mb_i] is not None else None
                skv, soff = kv_cache_by_src[src_idx][mb_i] if use_shared else (None, None)
                _, _, _, h_out, (nkv, noff) = _gemma4_attn_and_ffn_step(
                    layer, h, mask, skv, soff, ple_i
                )
                mx.eval(h_out)
                h_next_list.append(h_out)
                if layer_idx in needed_kv_sources:
                    mx.eval(nkv)
                    saved_kv.append((nkv, noff))
            if layer_idx in needed_kv_sources:
                kv_cache_by_src[layer_idx] = saved_kv
            h_curr = h_next_list
            elapsed = time.perf_counter() - t_layer
            layer_reports.append(
                {
                    "layer_idx": layer_idx,
                    "orig_width": orig_w,
                    "new_width": orig_w,
                    "pruned": False,
                    "mse_naive": 0.0,
                    "mse_ridge": 0.0,
                    "ridge_accepted": False,
                    "elapsed_s": elapsed,
                }
            )
            if verbose:
                print(
                    f"  [L{layer_idx:02d}/{num_layers - 1:02d}] {orig_w} -> {orig_w} (protected, {elapsed:.2f}s)",
                    flush=True,
                )
            continue

        sq_sum = mx.zeros((orig_w,), dtype=mx.float32)
        total_tokens = 0
        h_mid_list: list[Any] = []
        saved_kv = []
        for mb_i, h in enumerate(h_curr):
            skv, soff = kv_cache_by_src[src_idx][mb_i] if use_shared else (None, None)
            residual = h
            attn_out, nkv, noff = layer.self_attn(
                layer.input_layernorm(h), mask, None, shared_kv=skv, offset=soff
            )
            h_mid = residual + layer.post_attention_layernorm(attn_out)
            mlp_in = layer.pre_feedforward_layernorm(h_mid)
            z = nn.gelu_approx(layer.mlp.gate_proj(mlp_in)) * layer.mlp.up_proj(mlp_in)
            z_f32 = z.astype(mx.float32)
            sq_sum = sq_sum + mx.sum(z_f32 * z_f32, axis=(0, 1))
            mx.eval(h_mid, sq_sum)
            total_tokens += int(z.shape[0] * z.shape[1])
            h_mid_list.append(h_mid)
            if layer_idx in needed_kv_sources:
                mx.eval(nkv)
                saved_kv.append((nkv, noff))

        if layer_idx in needed_kv_sources:
            kv_cache_by_src[layer_idx] = saved_kv

        rms_act = np.sqrt(np.array(sq_sum, dtype=np.float64) / max(total_tokens, 1))
        down_w_np = np.array(layer.mlp.down_proj.weight.astype(mx.float32), dtype=np.float64)
        down_col_norms = np.linalg.norm(down_w_np, axis=0)
        keep_idx = rank_ffn_channels_np(rms_act, down_col_norms, keep_k=target_w)
        keep_mx = mx.array(keep_idx, dtype=mx.int32)

        # Slice gate/up/down weights to surviving indices (W_0 anchor).
        w_gate_new = layer.mlp.gate_proj.weight[keep_mx, :]
        w_up_new = layer.mlp.up_proj.weight[keep_mx, :]
        w_down_orig = layer.mlp.down_proj.weight
        w_down_0 = w_down_orig[:, keep_mx]
        mx.eval(w_gate_new, w_up_new, w_down_0)

        # Pass 2: accumulate Gram matrix X_P^T X_P and cross-covariance X_P^T Y_dense
        # plus baseline MSE_naive against the untouched layer's dense mlp_out.
        hidden_dim = int(w_down_orig.shape[0])
        xtx = mx.zeros((target_w, target_w), dtype=mx.float32)
        xty = mx.zeros((target_w, hidden_dim), dtype=mx.float32)
        err_naive_sum = 0.0
        target_energy_sum = 0.0

        for h_mid in h_mid_list:
            mlp_in = layer.pre_feedforward_layernorm(h_mid)
            z_full = nn.gelu_approx(layer.mlp.gate_proj(mlp_in)) * layer.mlp.up_proj(mlp_in)
            y_dense = layer.mlp.down_proj(z_full)
            z_p = z_full[:, :, keep_mx]
            y_naive = z_p @ w_down_0.T

            z_p_2d = z_p.reshape(-1, target_w).astype(mx.float32)
            y_d_2d = y_dense.reshape(-1, hidden_dim).astype(mx.float32)
            xtx = xtx + (z_p_2d.T @ z_p_2d)
            xty = xty + (z_p_2d.T @ y_d_2d)

            diff_n = (y_naive.astype(mx.float32) - y_dense.astype(mx.float32))
            err_naive_sum += float(mx.sum(diff_n * diff_n).item())
            target_energy_sum += float(mx.sum(y_d_2d * y_d_2d).item())
            mx.eval(xtx, xty)

        mse_naive = err_naive_sum / max(total_tokens * hidden_dim, 1)

        # Closed-form Residual Putri Ridge solve anchored at W_0.
        xtx_np = np.array(xtx, dtype=np.float64)
        xty_np = np.array(xty, dtype=np.float64)
        w0_np = np.array(w_down_0.astype(mx.float32), dtype=np.float64)
        w_ridge_np = solve_ridge_update_np(xtx_np, xty_np, rel_lambda=ridge_lambda, w0=w0_np)
        w_ridge_mx = mx.array(w_ridge_np.astype(np.float32)).astype(w_down_orig.dtype)
        mx.eval(w_ridge_mx)

        # Verify monotonic improvement before accepting Residual Ridge update.
        err_ridge_sum = 0.0
        for h_mid in h_mid_list:
            mlp_in = layer.pre_feedforward_layernorm(h_mid)
            z_full = nn.gelu_approx(layer.mlp.gate_proj(mlp_in)) * layer.mlp.up_proj(mlp_in)
            y_dense = layer.mlp.down_proj(z_full)
            y_ridge = z_full[:, :, keep_mx] @ w_ridge_mx.T
            diff_r = y_ridge.astype(mx.float32) - y_dense.astype(mx.float32)
            err_ridge_sum += float(mx.sum(diff_r * diff_r).item())

        mse_ridge = err_ridge_sum / max(total_tokens * hidden_dim, 1)
        ridge_accepted = mse_ridge < mse_naive
        w_final_down = w_ridge_mx if ridge_accepted else w_down_0

        # Commit physically sliced Linear modules to layer.mlp.
        new_gate = nn.Linear(hidden_dim, target_w, bias=False)
        new_up = nn.Linear(hidden_dim, target_w, bias=False)
        new_down = nn.Linear(target_w, hidden_dim, bias=False)
        new_gate.weight = w_gate_new
        new_up.weight = w_up_new
        new_down.weight = w_final_down
        layer.mlp.gate_proj = new_gate
        layer.mlp.up_proj = new_up
        layer.mlp.down_proj = new_down

        # Propagate pruned h_curr to next layer.
        h_next_list = []
        for mb_i, h_mid in enumerate(h_mid_list):
            mlp_in = layer.pre_feedforward_layernorm(h_mid)
            z_new = nn.gelu_approx(layer.mlp.gate_proj(mlp_in)) * layer.mlp.up_proj(mlp_in)
            mlp_out_new = layer.mlp.down_proj(z_new)
            h_after = h_mid + layer.post_feedforward_layernorm(mlp_out_new)
            ple_i = ple_per_mb[mb_i][:, :, layer_idx, :] if ple_per_mb[mb_i] is not None else None
            if (
                layer.per_layer_input_gate is not None
                and layer.per_layer_projection is not None
                and layer.post_per_layer_input_norm is not None
                and ple_i is not None
            ):
                res_ple = h_after
                gate = nn.gelu_approx(layer.per_layer_input_gate(h_after))
                gate = mx.multiply(gate, ple_i)
                gate = layer.per_layer_projection(gate)
                gate = layer.post_per_layer_input_norm(gate)
                h_after = res_ple + gate
            if layer.layer_scalar is not None:
                h_after = h_after * layer.layer_scalar
            mx.eval(h_after)
            h_next_list.append(h_after)

        h_curr = h_next_list
        # Free any shared KV sources that are no longer needed by later layers.
        for s_k in list(kv_cache_by_src.keys()):
            if needed_kv_sources[s_k] <= layer_idx:
                del kv_cache_by_src[s_k]
        mx.clear_cache()

        elapsed = time.perf_counter() - t_layer
        layer_reports.append(
            {
                "layer_idx": layer_idx,
                "orig_width": orig_w,
                "new_width": target_w,
                "pruned": True,
                "mse_naive": mse_naive,
                "mse_ridge": mse_ridge,
                "ridge_accepted": ridge_accepted,
                "elapsed_s": elapsed,
            }
        )
        if verbose:
            rel_gain = (mse_naive - mse_ridge) / max(mse_naive, 1e-12) * 100.0
            print(
                f"  [L{layer_idx:02d}/{num_layers - 1:02d}] {orig_w} -> {target_w} | "
                f"mse_naive={mse_naive:.5f} -> mse_ridge={mse_ridge:.5f} "
                f"({'ACCEPT' if ridge_accepted else 'FALLBACK'}, {rel_gain:+.1f}%) | {elapsed:.2f}s",
                flush=True,
            )

    total_elapsed = time.perf_counter() - t_start
    return {
        "orig_widths": orig_widths,
        "new_widths": [int(layer.mlp.gate_proj.weight.shape[0]) for layer in layers],
        "num_pruned_layers": sum(1 for r in layer_reports if r["pruned"]),
        "num_ridge_accepted": sum(1 for r in layer_reports if r["ridge_accepted"]),
        "elapsed_s": total_elapsed,
        "layers": layer_reports,
    }


def _measure_gemma4_speed(
    model: Any,
    tokenizer: Any,
    prefill_len: int = 512,
    gen_tokens: int = 128,
    repeats: int = 5,
) -> tuple[list[float], list[float]]:
    """Measure prefill & decode tok/s series for ABBA paired speed comparison."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    bos = getattr(tokenizer, "bos_token_id", None)
    base_ids = [int(bos)] if bos is not None else []
    body = tokenizer.encode(
        "Explain the key architectural trade-offs between sliding window attention and full causal attention in modern transformers. " * 20,
        add_special_tokens=False,
    )
    prompt_ids = (base_ids + body)[:prefill_len]
    prompt_mx = mx.array([prompt_ids], dtype=mx.int32)

    # Warmup
    c_w = make_prompt_cache(model)
    out = model(prompt_mx, cache=c_w)
    tok = mx.argmax(out[:, -1, :], axis=-1)
    mx.eval(tok)
    for _ in range(8):
        out = model(tok[:, None], cache=c_w)
        tok = mx.argmax(out[:, -1, :], axis=-1)
        mx.eval(tok)

    prefill_tok_s: list[float] = []
    decode_tok_s: list[float] = []
    for _ in range(repeats):
        cache = make_prompt_cache(model)
        t0 = time.perf_counter()
        out = model(prompt_mx, cache=cache)
        tok = mx.argmax(out[:, -1, :], axis=-1)
        mx.eval(tok)
        t1 = time.perf_counter()
        prefill_tok_s.append(len(prompt_ids) / max(t1 - t0, 1e-6))

        t_d0 = time.perf_counter()
        for _ in range(gen_tokens):
            out = model(tok[:, None], cache=cache)
            tok = mx.argmax(out[:, -1, :], axis=-1)
            mx.eval(tok)
        t_d1 = time.perf_counter()
        decode_tok_s.append(gen_tokens / max(t_d1 - t_d0, 1e-6))

    return prefill_tok_s, decode_tok_s


def _eval_gemma4_wikitext_ppl(
    model: Any,
    tokenizer: Any,
    data_path: str = "data/wikitext2_test.txt",
    window_size: int = 512,
    stride: int = 512,
    max_tokens: int = 16384,
) -> dict[str, Any]:
    """Compute WikiText-2 PPL with mandatory BOS token at position 0 of every window."""
    import math

    import mlx.core as mx
    import mlx.nn as nn

    from .eval.benchmarks import DEFAULT_WIKITEXT_PATH
    from .eval.metrics import compute_sliding_window_spans

    path = Path(data_path) if Path(data_path).exists() else DEFAULT_WIKITEXT_PATH
    text = path.read_text(encoding="utf-8")
    tokens = list(tokenizer.encode(text, add_special_tokens=False))
    if max_tokens is not None and len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]

    bos = getattr(tokenizer, "bos_token_id", None)
    spans = compute_sliding_window_spans(len(tokens), window_size=window_size, stride=stride)
    total_nll = 0.0
    total_scored = 0

    for start, end, score_offset in spans:
        chunk = tokens[start:end]
        if bos is not None:
            chunk = [int(bos)] + chunk
            # Shift score_offset by 1 only when predicting past the BOS token itself.
            eff_offset = score_offset
        else:
            eff_offset = score_offset
        x = mx.array([chunk[:-1]], dtype=mx.int32)
        y = mx.array([chunk[1:]], dtype=mx.int32)

        logits = model(x)
        scored_logits = logits[:, eff_offset:, :].astype(mx.float32)
        scored_y = y[:, eff_offset:]
        loss = nn.losses.cross_entropy(scored_logits, scored_y, reduction="sum")
        mx.eval(loss)
        total_nll += float(loss.item())
        total_scored += int(scored_y.size)
        del logits, scored_logits, scored_y, loss, x, y
        mx.clear_cache()

    avg_nll = total_nll / max(total_scored, 1)
    return {
        "ppl": math.exp(min(avg_nll, 80.0)),
        "avg_nll": avg_nll,
        "scored_tokens": total_scored,
        "num_windows": len(spans),
        "bos_prepended": bos is not None,
    }


def _eval_gemma4_hellaswag(
    model: Any,
    tokenizer: Any,
    num_samples: int = 500,
    offset: int = 100,
) -> dict[str, Any]:
    """Compute HellaSwag accuracy with mandatory BOS token at position 0."""
    import mlx.core as mx
    import mlx.nn as nn

    from .eval.benchmarks import DEFAULT_HELLASWAG_PATH

    raw = DEFAULT_HELLASWAG_PATH.read_text(encoding="utf-8").splitlines()
    samples = [json.loads(line) for line in raw[offset : offset + num_samples] if line.strip()]
    bos = getattr(tokenizer, "bos_token_id", None)

    correct = 0
    for s in samples:
        ctx = s["ctx"]
        endings = s["endings"]
        label = int(s["label"])
        ctx_ids = list(tokenizer.encode(ctx, add_special_tokens=False))
        prefix = [int(bos)] + ctx_ids if bos is not None else ctx_ids

        scores: list[float] = []
        for end_text in endings:
            end_ids = list(tokenizer.encode(" " + end_text.lstrip(), add_special_tokens=False))
            if not end_ids:
                scores.append(-1e9)
                continue
            full = prefix + end_ids
            x = mx.array([full[:-1]], dtype=mx.int32)
            y = mx.array([full[len(prefix) :]], dtype=mx.int32)
            logits = model(x)
            end_logits = logits[:, len(prefix) - 1 :, :].astype(mx.float32)
            nll = nn.losses.cross_entropy(end_logits, y, reduction="mean")
            mx.eval(nll)
            scores.append(-float(nll.item()))
        if int(np.argmax(scores)) == label:
            correct += 1

    n = len(samples)
    return {
        "accuracy": correct / max(n, 1),
        "correct": correct,
        "total": n,
        "bos_prepended": bos is not None,
    }


def evaluate_gemma4_5d(
    model: Any,
    tokenizer: Any,
    label: str,
    ppl_tokens: int = 16384,
    hellaswag_samples: int = 500,
) -> dict[str, Any]:
    """Run strict 5D quality & footprint evaluation on Gemma-4-E4B-it."""
    print(f"\n[5D Eval] === {label} ===", flush=True)
    weight_gb = compute_gemma4_weight_nbytes(model) / (1024**3)
    print(f"  Weight footprint: {weight_gb:.3f} GB", flush=True)

    ppl_res = _eval_gemma4_wikitext_ppl(
        model, tokenizer, max_tokens=ppl_tokens, window_size=512, stride=512
    )
    print(f"  WikiText-2 PPL ({ppl_tokens} tok, BOS=True): {ppl_res['ppl']:.3f}", flush=True)

    hs_res = _eval_gemma4_hellaswag(model, tokenizer, num_samples=hellaswag_samples)
    print(
        f"  HellaSwag-{hellaswag_samples} (BOS=True): {hs_res['accuracy']*100:.2f}% "
        f"({hs_res['correct']}/{hs_res['total']})",
        flush=True,
    )

    icl_res = run_fictional_icl(model, tokenizer, max_tokens=160)
    dev_recall = float(icl_res.get("dev_fact_recall") or 0.0)
    hold_recall = float(icl_res.get("holdout_fact_recall") or 0.0)
    print(
        f"  ICL Dev: {dev_recall*100:.1f}% ({icl_res['dev_matched_facts']}/{icl_res['dev_total_facts']}) | "
        f"Holdout: {hold_recall*100:.1f}% ({icl_res['holdout_matched_facts']}/{icl_res['holdout_total_facts']}) | "
        f"loops={icl_res['loop_count']}",
        flush=True,
    )

    open_res = run_open_generation(model, tokenizer, max_prompts=6, max_tokens=128)
    loop_rate = float(open_res.get("loop_rate", open_res.get("repetition_rate", 0.0)))
    print(f"  Open Gen loop rate: {loop_rate*100:.1f}%", flush=True)

    return {
        "label": label,
        "weight_gb": weight_gb,
        "ppl": ppl_res,
        "hellaswag": hs_res,
        "icl": icl_res,
        "icl_dev_recall": dev_recall,
        "icl_holdout_recall": hold_recall,
        "open_gen": open_res,
        "loop_rate": loop_rate,
    }


def _render_markdown_summary(report: dict[str, Any]) -> str:
    b = report["baseline_5d"]
    p = report["pruned_5d"]
    sp = report["paired_speed"]
    pr = report["pruning_stats"]

    lines = [
        "# Gemma-4-E4B-it Cross-Architecture FFN Pruning Report",
        "",
        f"- **Timestamp (UTC)**: {report['timestamp_utc']}",
        f"- **Base Model**: `{report['model_path']}` (4-bit g64, 42 layers, GeGLU, 18 KV-shared layers)",
        f"- **Target FFN Drop Ratio**: `{report['drop_ratio']:.2%}` ({pr['num_pruned_layers']} layers pruned, {pr['num_ridge_accepted']} Residual Putri Ridge accepted)",
        f"- **Pruning Wall Time**: `{pr['elapsed_s']:.1f}s`",
        "",
        "## Strict 5D Evaluation Comparison",
        "",
        "| Model | Weight GB | PPL (↓) | HellaSwag-500 (↑) | ICL Dev | ICL Holdout | Loop Rate | Prefill Δ% | Decode Δ% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| Gemma-4-E4B-it Q4 Dense | {b['weight_gb']:.3f} | {b['ppl']['ppl']:.3f} | "
            f"{b['hellaswag']['accuracy']*100:.2f}% | {b['icl_dev_recall']*100:.1f}% | "
            f"{b['icl_holdout_recall']*100:.1f}% | {b['loop_rate']*100:.1f}% | — | — |"
        ),
        (
            f"| Gemma-4-E4B-it FFN25% Q4 | {p['weight_gb']:.3f} | {p['ppl']['ppl']:.3f} | "
            f"{p['hellaswag']['accuracy']*100:.2f}% | {p['icl_dev_recall']*100:.1f}% | "
            f"{p['icl_holdout_recall']*100:.1f}% | {p['loop_rate']*100:.1f}% | "
            f"{sp['prefill_delta_pct']:+.2f}% | {sp['decode_delta_pct']:+.2f}% |"
        ),
        "",
        (
            f"- **Paired Speed Summary**: Prefill median "
            f"`{sp['baseline_prefill_median']:.1f} -> {sp['candidate_prefill_median']:.1f} tok/s` "
            f"({sp['median_prefill_speedup']:.3f}×), Decode median "
            f"`{sp['baseline_decode_median']:.1f} -> {sp['candidate_decode_median']:.1f} tok/s` "
            f"({sp['median_decode_speedup']:.3f}×)."
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Gemma-4-E4B-it FFN structured pruning & 5D eval")
    parser.add_argument("--model", type=str, default="google/gemma-4-E4B-it")
    parser.add_argument("--drop-ratio", type=float, default=0.25)
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--calib-seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--ridge-lambda", type=float, default=0.05)
    parser.add_argument("--ppl-tokens", type=int, default=16384)
    parser.add_argument("--hellaswag-samples", type=int, default=500)
    parser.add_argument("--speed-repeats", type=int, default=5)
    parser.add_argument("--skip-5d", action="store_true", help="Skip 5D quality evals (speed + PLD only).")
    parser.add_argument("--output-dir", type=str, default="structural_pruning/outputs/gemma4_e4b")
    args = parser.parse_args(argv)

    import mlx.core as mx

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading baseline {args.model} (BF16 -> Q4 eval)...", flush=True)
    model_base, tokenizer = load_gemma4_text_model(args.model)
    quantize_gemma4_safe(model_base, bits=4, group_size=64)

    baseline_5d = (
        {"label": "skipped", "weight_gb": compute_gemma4_weight_nbytes(model_base) / (1024**3)}
        if args.skip_5d
        else evaluate_gemma4_5d(
            model_base,
            tokenizer,
            label="Gemma-4-E4B-it Q4 g64 Dense Baseline",
            ppl_tokens=args.ppl_tokens,
            hellaswag_samples=args.hellaswag_samples,
        )
    )
    base_prefill, base_decode = _measure_gemma4_speed(
        model_base, tokenizer, repeats=args.speed_repeats
    )
    del model_base
    mx.clear_cache()

    print(f"\n[2/4] Loading fresh BF16 {args.model} & building calibration batches...", flush=True)
    model_pruned, tokenizer = load_gemma4_text_model(args.model)
    calib_texts = load_calibration_texts(
        num_samples=args.calib_samples,
        tokenizer=tokenizer,
    )
    raw_batches = tokenize_calibration_batches(
        tokenizer=tokenizer,
        texts=calib_texts,
        seq_len=args.calib_seq_len,
        max_samples=args.calib_samples,
    )
    calib_batches = ensure_bos_token_batches(raw_batches, getattr(tokenizer, "bos_token_id", 2))

    orig_widths = [int(l.mlp.gate_proj.weight.shape[0]) for l in model_pruned.layers]
    target_widths = build_gemma4_ffn_target_widths(
        orig_widths, drop_ratio=args.drop_ratio, protect_first=6, protect_last=2
    )

    print(f"\n[3/4] Running sequential GeGLU FFN pruning (drop_ratio={args.drop_ratio})...", flush=True)
    pruning_stats = prune_gemma4_ffn_sequential(
        model=model_pruned,
        token_batches=calib_batches,
        target_widths=target_widths,
        ridge_lambda=args.ridge_lambda,
        batch_size=args.batch_size,
        verbose=True,
    )
    quantize_gemma4_safe(model_pruned, bits=4, group_size=64)

    print("\n[4/4] Evaluating pruned Q4 g64 model (5D + paired speed)...", flush=True)
    pruned_5d = (
        {"label": "skipped", "weight_gb": compute_gemma4_weight_nbytes(model_pruned) / (1024**3)}
        if args.skip_5d
        else evaluate_gemma4_5d(
            model_pruned,
            tokenizer,
            label=f"Gemma-4-E4B-it FFN-{int(args.drop_ratio*100)}% Q4 g64",
            ppl_tokens=args.ppl_tokens,
            hellaswag_samples=args.hellaswag_samples,
        )
    )
    pruned_prefill, pruned_decode = _measure_gemma4_speed(
        model_pruned, tokenizer, repeats=args.speed_repeats
    )

    paired_speed = summarize_paired_trials_np(
        base_prefill_tok_s=base_prefill,
        cand_prefill_tok_s=pruned_prefill,
        base_decode_tok_s=base_decode,
        cand_decode_tok_s=pruned_decode,
    )
    print(
        f"  Paired Prefill: {paired_speed['baseline_prefill_median']:.1f} -> "
        f"{paired_speed['candidate_prefill_median']:.1f} tok/s "
        f"({paired_speed['prefill_delta_pct']:+.2f}%, {paired_speed['median_prefill_speedup']:.3f}x)",
        flush=True,
    )
    print(
        f"  Paired Decode : {paired_speed['baseline_decode_median']:.1f} -> "
        f"{paired_speed['candidate_decode_median']:.1f} tok/s "
        f"({paired_speed['decode_delta_pct']:+.2f}%, {paired_speed['median_decode_speedup']:.3f}x)",
        flush=True,
    )

    # Also test Stage A + B "Two-Stage Rocket" PLD speedup on the pruned Gemma-4 model!
    print("\n[Bonus] Running Stage A+B PLD ABBA on pruned Gemma-4-E4B-it...", flush=True)
    from self_speculative.benchmark import render_abba_benchmark_markdown, run_abba_ngram_benchmark

    pld_report = run_abba_ngram_benchmark(
        model=model_pruned,
        tokenizer=tokenizer,
        model_metadata={
            "model_path": str(args.model),
            "model_label": f"Gemma-4-E4B-it FFN-{int(args.drop_ratio*100)}% Q4 g64",
            "is_pruned_checkpoint": True,
            "num_layers": len(model_pruned.layers),
            "quantize_bits": 4,
            "group_size": 64,
        },
        min_ngram=4,
        max_ngram=6,
        max_draft_tokens=4,
        trials=2,
        max_tokens=160,
        verify_cache_invariant=True,
    )
    pld_dir = out_dir / "pld_abba"
    pld_dir.mkdir(parents=True, exist_ok=True)
    (pld_dir / "abba_pld_gemma4_e4b_ffn25_q4_n4_k4.json").write_text(
        json.dumps(pld_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (pld_dir / "abba_pld_gemma4_e4b_ffn25_q4_n4_k4.md").write_text(
        render_abba_benchmark_markdown(pld_report), encoding="utf-8"
    )

    report = {
        "schema_version": "1.0",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "model_path": args.model,
        "drop_ratio": args.drop_ratio,
        "pruning_stats": pruning_stats,
        "baseline_5d": baseline_5d,
        "pruned_5d": pruned_5d,
        "paired_speed": paired_speed,
        "pld_abba_summary": pld_report.get("summary", {}),
    }

    stem = "gemma4_e4b_ffn25_speed_pld" if args.skip_5d else "gemma4_e4b_ffn25_report"
    json_path = out_dir / f"{stem}.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.skip_5d:
        md_path = out_dir / f"{stem}.md"
        md_path.write_text(_render_markdown_summary(report), encoding="utf-8")
        print(f"\n[DONE] Saved report -> {md_path}", flush=True)
    else:
        print(f"\n[DONE] Saved speed+PLD report -> {json_path}", flush=True)
    return report


if __name__ == "__main__":
    main()

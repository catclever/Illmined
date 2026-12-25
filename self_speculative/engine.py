"""MLX runtime engine for lossless Self-Speculative Block-Skip Decoding on Qwen3.

Key architectural invariants:
  1. Lazy MLX imports ONLY — importing this module in CPU-only / sandboxed
     environments never imports ``mlx`` or ``mlx_lm``.
  2. Asymmetric Sparsity — Prefill (``L > 1``) and parallel verification
     ALWAYS execute the full, unmodified target model (``skip_spec=None``).
  3. Zero extra weights & zero duplicate KV cache — a single ``target_cache``
     is shared across draft and verify passes via O(1) ``KVCache.trim()``
     transactions.
  4. Full compatibility with both standard ``mlx_lm`` Qwen3 models (BF16 or
     4-bit quantized) and Milestone 1 heterogeneous pruned checkpoints loaded
     via ``structural_pruning.io.load_pruned_model``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .ngram_drafter import NgramDraftProposal, SuffixNgramDrafter
from .skip_spec import SkipSpec
from .verifier import (
    compute_cache_trim_plan,
    sample_from_probs_np,
    softmax_with_temperature_np,
    verify_greedy_token_ids,
    verify_rejection_sampling_np,
)


@dataclass
class GenerationStats:
    """Detailed timing, acceptance, and output statistics for one generation run."""

    prompt_tokens: int
    generated_tokens: int
    prefill_s: float
    decode_s: float
    prefill_tok_s: float
    decode_tok_s: float
    num_cycles: int
    total_draft_tokens: int
    total_accepted_tokens: int
    mean_accepted_per_cycle: float
    acceptance_rate: float
    mean_draft_len: float
    early_stop_count: int
    emitted_token_ids: list[int]
    text: str
    draft_hit_cycles: int = 0
    draft_miss_cycles: int = 0
    cpu_draft_s: float = 0.0


def _get_stop_token_ids(tokenizer: Any, stop_token_ids: set[int] | None) -> set[int]:
    if stop_token_ids is not None:
        return {int(tid) for tid in stop_token_ids}

    eos_ids: set[int] = set()
    if tokenizer is None:
        return eos_ids

    multi = getattr(tokenizer, "eos_token_ids", None)
    if multi is not None:
        for tid in multi:
            if tid is not None:
                eos_ids.add(int(tid))

    single = getattr(tokenizer, "eos_token_id", None)
    if isinstance(single, int):
        eos_ids.add(single)
    elif isinstance(single, (list, tuple, set)):
        for tid in single:
            if tid is not None:
                eos_ids.add(int(tid))
    return eos_ids


def _decode_tokens(tokenizer: Any, token_ids: Sequence[int]) -> str:
    if tokenizer is None or not token_ids:
        return ""
    ids_list = [int(t) for t in token_ids]
    try:
        return tokenizer.decode(ids_list, skip_special_tokens=True)
    except TypeError:
        return tokenizer.decode(ids_list)


def _assert_uniform_cache_offset(cache: Sequence[Any], expected_offset: int, stage: str) -> None:
    for idx, layer_cache in enumerate(cache):
        actual = int(layer_cache.offset)
        if actual != expected_offset:
            raise AssertionError(
                f"KVCache invariant violated at {stage}: layer {idx} has offset={actual}, "
                f"expected={expected_offset}"
            )


def _assert_post_draft_cache_offsets(
    cache: Sequence[Any],
    skip_spec: SkipSpec,
    base_offset: int,
    k_actual: int,
) -> None:
    for idx, layer_cache in enumerate(cache):
        expected = base_offset if skip_spec.skip_attn[idx] else base_offset + k_actual
        actual = int(layer_cache.offset)
        if actual != expected:
            raise AssertionError(
                f"Post-draft KVCache invariant violated at layer {idx} "
                f"(skip_attn={skip_spec.skip_attn[idx]}): offset={actual}, expected={expected}"
            )


def forward_qwen3_with_skip(
    model: Any,
    inputs: Any,
    cache: Sequence[Any] | None = None,
    skip_spec: SkipSpec | None = None,
) -> Any:
    """Execute a forward pass with optional per-layer Attn/MLP block skipping.

    When ``skip_spec is None``, delegates directly to ``model(inputs, cache=cache)``
    so any ``mlx_lm`` architecture (Qwen3, Gemma-4 hybrid sliding/full + KV-shared
    + PLE, MoE, etc.) runs natively with exact masks, softcapping, and caching.
    When ``skip_spec`` is provided, executes the Qwen3 layer loop skipping any
    layer's ``self_attn`` (leaving its ``cache[idx]`` untouched) and/or ``mlp``.
    """
    if skip_spec is None:
        return model(inputs, cache=cache)

    from mlx_lm.models.base import create_attention_mask

    inner = model.model
    layers = inner.layers
    num_layers = len(layers)

    if cache is None:
        layer_caches: Sequence[Any] = [None] * num_layers
    else:
        if len(cache) != num_layers:
            raise ValueError(
                f"Cache length ({len(cache)}) does not match model layers ({num_layers})."
            )
        layer_caches = cache

    h = inner.embed_tokens(inputs)

    if skip_spec.num_layers != num_layers:
        raise ValueError(
            f"SkipSpec.num_layers ({skip_spec.num_layers}) does not match "
            f"model layers ({num_layers})."
        )
    skip_attn = skip_spec.skip_attn
    skip_mlp = skip_spec.skip_mlp
    active_attn = skip_spec.active_attn_layers
    mask_cache = layer_caches[active_attn[0]] if active_attn else None
    mask = create_attention_mask(h, mask_cache)
    for idx, (layer, c) in enumerate(zip(layers, layer_caches)):
        if not skip_attn[idx]:
            h = h + layer.self_attn(layer.input_layernorm(h), mask, c)
        if not skip_mlp[idx]:
            h = h + layer.mlp(layer.post_attention_layernorm(h))

    h = inner.norm(h)
    if getattr(model.args, "tie_word_embeddings", False):
        return inner.embed_tokens.as_linear(h)
    return model.lm_head(h)


def _prefill_full_model(
    model: Any,
    prompt_ids: Sequence[int],
    cache: Sequence[Any],
    prefill_step_size: int = 512,
) -> Any:
    """Chunked full-model prefill returning logits from the final chunk."""
    import mlx.core as mx

    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")

    ids = [int(t) for t in prompt_ids]
    pos = 0
    logits = None
    while pos < len(ids):
        chunk = ids[pos : pos + prefill_step_size]
        x = mx.array([chunk], dtype=mx.int32)
        logits = forward_qwen3_with_skip(model, x, cache=cache, skip_spec=None)
        pos += len(chunk)
        if pos < len(ids):
            mx.eval(logits)
    assert logits is not None
    return logits


def generate_standard_greedy(
    model: Any,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    max_tokens: int = 128,
    stop_token_ids: set[int] | None = None,
    prefill_step_size: int = 512,
) -> GenerationStats:
    """Exact baseline greedy generator sharing the identical prefill & KVCache path."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    if max_tokens < 0:
        raise ValueError(f"max_tokens must be >= 0, got {max_tokens}")

    ids = [int(t) for t in prompt_ids]
    if not ids:
        raise ValueError("prompt_ids must be non-empty")

    effective_stops = _get_stop_token_ids(tokenizer, stop_token_ids)
    cache = make_prompt_cache(model)

    t_prefill_start = time.perf_counter()
    prefill_logits = _prefill_full_model(
        model, ids, cache=cache, prefill_step_size=prefill_step_size
    )
    next_tok = mx.argmax(prefill_logits[:, -1, :], axis=-1)
    mx.eval(next_tok)
    prefill_s = time.perf_counter() - t_prefill_start

    emitted: list[int] = []
    num_cycles = 0

    t_decode_start = time.perf_counter()
    if max_tokens > 0:
        first_id = int(next_tok.item())
        if first_id not in effective_stops:
            emitted.append(first_id)
            while len(emitted) < max_tokens:
                step_logits = forward_qwen3_with_skip(
                    model, next_tok[:, None], cache=cache, skip_spec=None
                )
                next_tok = mx.argmax(step_logits[:, -1, :], axis=-1)
                mx.eval(next_tok)
                num_cycles += 1
                tok_id = int(next_tok.item())
                if tok_id in effective_stops:
                    break
                emitted.append(tok_id)
    decode_s = time.perf_counter() - t_decode_start

    del cache, prefill_logits
    mx.clear_cache()

    prompt_len = len(ids)
    gen_len = len(emitted)
    decode_tokens_measured = max(0, gen_len - 1)
    prefill_tok_s = float(prompt_len) / prefill_s if prefill_s > 0.0 else 0.0
    decode_tok_s = (
        float(decode_tokens_measured) / decode_s
        if decode_s > 0.0 and decode_tokens_measured > 0
        else 0.0
    )

    return GenerationStats(
        prompt_tokens=prompt_len,
        generated_tokens=gen_len,
        prefill_s=prefill_s,
        decode_s=decode_s,
        prefill_tok_s=prefill_tok_s,
        decode_tok_s=decode_tok_s,
        num_cycles=num_cycles,
        total_draft_tokens=0,
        total_accepted_tokens=0,
        mean_accepted_per_cycle=0.0,
        acceptance_rate=0.0,
        mean_draft_len=0.0,
        early_stop_count=0,
        emitted_token_ids=emitted,
        text=_decode_tokens(tokenizer, emitted),
    )


def generate_self_speculative(
    model: Any,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    skip_spec: SkipSpec,
    *,
    num_draft_tokens: int = 4,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    confidence_threshold: float = 0.0,
    stop_token_ids: set[int] | None = None,
    rng_seed: int | None = None,
    verify_cache_invariant: bool = False,
    prefill_step_size: int = 512,
) -> GenerationStats:
    """Lossless self-speculative generation sharing a single target KVCache.

    Protocol per cycle (starting at uniform cache ``offset == base_offset``):
      1. Draft up to ``k_budget = min(num_draft_tokens, remaining - 1)`` tokens
         via ``forward_qwen3_with_skip(..., skip_spec=skip_spec)`` (L=1 steps),
         with optional confidence early-stopping ``p_max < confidence_threshold``.
      2. O(1) pre-verify rewind: trim ``k_actual`` from ONLY
         ``skip_spec.active_attn_layers``, restoring uniform ``base_offset``.
      3. Full parallel verification of ``[cur_token, d_1, ..., d_{k_actual}]``
         (``skip_spec=None``) in a single forward pass.
      4. Lossless verification (exact GPU-argmax greedy match when
         ``temperature <= 0``, or exact Leviathan et al. rejection sampling when
         ``temperature > 0``), emitting ``num_accepted + 1`` guaranteed tokens.
      5. O(1) post-verify trim: trim ``k_actual - num_accepted`` from ALL layers.
    """
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    skip_spec.validate()
    if num_draft_tokens < 0:
        raise ValueError(f"num_draft_tokens must be >= 0, got {num_draft_tokens}")
    if max_tokens < 0:
        raise ValueError(f"max_tokens must be >= 0, got {max_tokens}")
    if not (0.0 <= confidence_threshold <= 1.0):
        raise ValueError(
            f"confidence_threshold must be in [0.0, 1.0], got {confidence_threshold}"
        )
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}")

    ids = [int(t) for t in prompt_ids]
    if not ids:
        raise ValueError("prompt_ids must be non-empty")

    num_layers = len(model.model.layers)
    if skip_spec.num_layers != num_layers:
        raise ValueError(
            f"SkipSpec.num_layers ({skip_spec.num_layers}) does not match "
            f"model layers ({num_layers})."
        )

    effective_stops = _get_stop_token_ids(tokenizer, stop_token_ids)
    active_attn_layers = skip_spec.active_attn_layers
    rng = np.random.default_rng(rng_seed) if temperature > 0.0 else None
    target_cache = make_prompt_cache(model)

    # 1. Full unmodified Prefill (Asymmetric Sparsity Invariant: never prune L > 1).
    t_prefill_start = time.perf_counter()
    prefill_logits = _prefill_full_model(
        model, ids, cache=target_cache, prefill_step_size=prefill_step_size
    )
    if temperature <= 0.0:
        first_tok_arr = mx.argmax(prefill_logits[:, -1, :], axis=-1)
        mx.eval(first_tok_arr)
        first_id = int(first_tok_arr.item())
    else:
        last_logits = prefill_logits[0, -1, :].astype(mx.float32)
        mx.eval(last_logits)
        first_probs = softmax_with_temperature_np(
            np.array(last_logits, copy=False),
            temperature=temperature,
            top_p=top_p,
        )
        first_id = sample_from_probs_np(first_probs, rng=rng)
    prefill_s = time.perf_counter() - t_prefill_start

    base_offset = len(ids)
    if verify_cache_invariant:
        _assert_uniform_cache_offset(target_cache, base_offset, stage="post-prefill")

    emitted: list[int] = []
    num_cycles = 0
    total_draft_tokens = 0
    total_accepted_tokens = 0
    early_stop_count = 0

    # 2. Speculative decode loop.
    t_decode_start = time.perf_counter()
    if max_tokens > 0 and first_id not in effective_stops:
        emitted.append(first_id)
        cur_token = first_id
        cur_tok_arr = mx.array([cur_token], dtype=mx.int32)

        while len(emitted) < max_tokens:
            remaining = max_tokens - len(emitted)
            # If remaining == 1, k_budget == 0 skips drafting and runs 1 direct target step.
            k_budget = min(num_draft_tokens, remaining - 1)

            if temperature <= 0.0:
                if k_budget == 0:
                    k_actual = 0
                    verify_logits = forward_qwen3_with_skip(
                        model, cur_tok_arr[:, None], cache=target_cache, skip_spec=None
                    )
                    target_id_arr = mx.argmax(verify_logits[0, -1, :], axis=-1)
                    mx.eval(target_id_arr)
                    new_tokens = [int(target_id_arr.item())]
                    num_accepted = 0
                elif confidence_threshold <= 0.0:
                    # Fast async greedy draft path: zero CPU sync between draft steps,
                    # single GPU->CPU transfer of (k + 1) int token IDs per cycle.
                    draft_input = cur_tok_arr[:, None]
                    draft_tok_arrays: list[Any] = []
                    for _ in range(k_budget):
                        d_logits = forward_qwen3_with_skip(
                            model, draft_input, cache=target_cache, skip_spec=skip_spec
                        )
                        d_tok = mx.argmax(d_logits[:, -1, :], axis=-1)
                        mx.async_eval(d_tok)
                        draft_tok_arrays.append(d_tok)
                        draft_input = d_tok[:, None]

                    k_actual = k_budget
                    if verify_cache_invariant:
                        _assert_post_draft_cache_offsets(
                            target_cache, skip_spec, base_offset, k_actual
                        )

                    # Pre-verify O(1) rewind of active attention layers.
                    for idx in active_attn_layers:
                        target_cache[idx].trim(k_actual)
                    if verify_cache_invariant:
                        _assert_uniform_cache_offset(
                            target_cache, base_offset, stage="pre-verify"
                        )

                    verify_input = mx.concatenate(
                        [cur_tok_arr[:, None], *[t[:, None] for t in draft_tok_arrays]],
                        axis=1,
                    )
                    verify_logits = forward_qwen3_with_skip(
                        model, verify_input, cache=target_cache, skip_spec=None
                    )
                    if verify_cache_invariant:
                        _assert_uniform_cache_offset(
                            target_cache, base_offset + k_actual + 1, stage="post-verify"
                        )

                    target_ids_arr = mx.argmax(verify_logits[0], axis=-1)
                    draft_ids_arr = mx.concatenate(draft_tok_arrays, axis=0)
                    mx.eval(target_ids_arr, draft_ids_arr)
                    draft_tokens = [int(x) for x in draft_ids_arr.tolist()]
                    target_ids = [int(x) for x in target_ids_arr.tolist()]
                    new_tokens, num_accepted = verify_greedy_token_ids(
                        draft_tokens, target_ids
                    )
                else:
                    # Confidence-gated greedy draft path: evaluate scalar (d_tok, p_max)
                    # on GPU without copying full vocab logits to CPU.
                    draft_input = cur_tok_arr[:, None]
                    draft_tokens = []
                    for _ in range(k_budget):
                        d_logits = forward_qwen3_with_skip(
                            model, draft_input, cache=target_cache, skip_spec=skip_spec
                        )
                        step_logits = d_logits[0, -1, :].astype(mx.float32)
                        d_tok = mx.argmax(step_logits, axis=-1)
                        p_max_arr = mx.exp(mx.max(step_logits) - mx.logsumexp(step_logits))
                        mx.eval(d_tok, p_max_arr)
                        d_id = int(d_tok.item())
                        draft_tokens.append(d_id)
                        if float(p_max_arr.item()) < confidence_threshold:
                            early_stop_count += 1
                            break
                        draft_input = mx.array([[d_id]], dtype=mx.int32)

                    k_actual = len(draft_tokens)
                    if verify_cache_invariant:
                        _assert_post_draft_cache_offsets(
                            target_cache, skip_spec, base_offset, k_actual
                        )

                    for idx in active_attn_layers:
                        target_cache[idx].trim(k_actual)
                    if verify_cache_invariant:
                        _assert_uniform_cache_offset(
                            target_cache, base_offset, stage="pre-verify"
                        )

                    verify_input = mx.array([[cur_token, *draft_tokens]], dtype=mx.int32)
                    verify_logits = forward_qwen3_with_skip(
                        model, verify_input, cache=target_cache, skip_spec=None
                    )
                    if verify_cache_invariant:
                        _assert_uniform_cache_offset(
                            target_cache, base_offset + k_actual + 1, stage="post-verify"
                        )

                    target_ids_arr = mx.argmax(verify_logits[0], axis=-1)
                    mx.eval(target_ids_arr)
                    target_ids = [int(x) for x in target_ids_arr.tolist()]
                    new_tokens, num_accepted = verify_greedy_token_ids(
                        draft_tokens, target_ids
                    )
            else:
                # Stochastic lossless rejection-sampling path (temperature > 0.0).
                draft_tokens = []
                draft_probs_list: list[np.ndarray] = []
                draft_input = cur_tok_arr[:, None]

                for _ in range(k_budget):
                    d_logits = forward_qwen3_with_skip(
                        model, draft_input, cache=target_cache, skip_spec=skip_spec
                    )
                    step_logits = d_logits[0, -1, :].astype(mx.float32)
                    mx.eval(step_logits)
                    q_i = softmax_with_temperature_np(
                        np.array(step_logits, copy=False),
                        temperature=temperature,
                        top_p=top_p,
                    )
                    d_id = sample_from_probs_np(q_i, rng=rng)
                    draft_tokens.append(d_id)
                    draft_probs_list.append(q_i)
                    if confidence_threshold > 0.0 and float(np.max(q_i)) < confidence_threshold:
                        early_stop_count += 1
                        break
                    draft_input = mx.array([[d_id]], dtype=mx.int32)

                k_actual = len(draft_tokens)
                if verify_cache_invariant and k_actual > 0:
                    _assert_post_draft_cache_offsets(
                        target_cache, skip_spec, base_offset, k_actual
                    )

                if k_actual > 0:
                    for idx in active_attn_layers:
                        target_cache[idx].trim(k_actual)
                if verify_cache_invariant:
                    _assert_uniform_cache_offset(
                        target_cache, base_offset, stage="pre-verify"
                    )

                verify_input = mx.array([[cur_token, *draft_tokens]], dtype=mx.int32)
                verify_logits = forward_qwen3_with_skip(
                    model, verify_input, cache=target_cache, skip_spec=None
                )
                if verify_cache_invariant:
                    _assert_uniform_cache_offset(
                        target_cache, base_offset + k_actual + 1, stage="post-verify"
                    )

                verify_logits_f32 = verify_logits[0].astype(mx.float32)
                mx.eval(verify_logits_f32)
                target_probs = softmax_with_temperature_np(
                    np.array(verify_logits_f32, copy=False),
                    temperature=temperature,
                    top_p=top_p,
                )
                vocab_size = int(target_probs.shape[1])
                draft_probs_arr = (
                    np.stack(draft_probs_list, axis=0)
                    if k_actual > 0
                    else np.empty((0, vocab_size), dtype=np.float64)
                )
                new_tokens, num_accepted = verify_rejection_sampling_np(
                    draft_tokens, draft_probs_arr, target_probs, rng=rng
                )

            # Post-verify O(1) trim across ALL layers.
            _, post_trim = compute_cache_trim_plan(k_actual, num_accepted)
            if post_trim > 0:
                for c in target_cache:
                    c.trim(post_trim)

            base_offset += 1 + num_accepted
            if verify_cache_invariant:
                _assert_uniform_cache_offset(
                    target_cache, base_offset, stage="post-trim"
                )

            num_cycles += 1
            total_draft_tokens += k_actual
            total_accepted_tokens += num_accepted

            stopped = False
            for tok in new_tokens:
                if tok in effective_stops:
                    stopped = True
                    break
                emitted.append(tok)
                if len(emitted) >= max_tokens:
                    stopped = True
                    break
            if stopped:
                break

            cur_token = new_tokens[-1]
            cur_tok_arr = mx.array([cur_token], dtype=mx.int32)

    decode_s = time.perf_counter() - t_decode_start

    del target_cache, prefill_logits
    mx.clear_cache()

    prompt_len = len(ids)
    gen_len = len(emitted)
    decode_tokens_measured = max(0, gen_len - 1)
    prefill_tok_s = float(prompt_len) / prefill_s if prefill_s > 0.0 else 0.0
    decode_tok_s = (
        float(decode_tokens_measured) / decode_s
        if decode_s > 0.0 and decode_tokens_measured > 0
        else 0.0
    )
    mean_accepted_per_cycle = (
        float(total_accepted_tokens) / float(num_cycles) if num_cycles > 0 else 0.0
    )
    acceptance_rate = (
        float(total_accepted_tokens) / float(total_draft_tokens)
        if total_draft_tokens > 0
        else 0.0
    )
    mean_draft_len = (
        float(total_draft_tokens) / float(num_cycles) if num_cycles > 0 else 0.0
    )

    return GenerationStats(
        prompt_tokens=prompt_len,
        generated_tokens=gen_len,
        prefill_s=prefill_s,
        decode_s=decode_s,
        prefill_tok_s=prefill_tok_s,
        decode_tok_s=decode_tok_s,
        num_cycles=num_cycles,
        total_draft_tokens=total_draft_tokens,
        total_accepted_tokens=total_accepted_tokens,
        mean_accepted_per_cycle=mean_accepted_per_cycle,
        acceptance_rate=acceptance_rate,
        mean_draft_len=mean_draft_len,
        early_stop_count=early_stop_count,
        emitted_token_ids=emitted,
        text=_decode_tokens(tokenizer, emitted),
    )


# Bug Fix (Milestone 4 Direction 2 — SafeRotatingKVCache O(1) Speculative Rollback):
#   1. Problem fixed: Previously, ``_make_speculative_cache`` worked around MLX's
#      ``RotatingKVCache.trim(n)`` circular-buffer wrap corruption by replacing
#      every ``RotatingKVCache`` with an unbounded plain ``KVCache()``. While
#      that prevented stale rejected draft tokens from polluting Gemma-4's
#      sliding-window attention, it turned O(1)-memory sliding layers into O(L)
#      unbounded allocations (leaking ~670 MB+ at 32K tokens on Gemma-4-E4B).
#   2. Resolution logic: Replace each ``RotatingKVCache`` with
#      ``kv_sparsity.cache.SafeRotatingKVCache(max_size=c.max_size, keep=c.keep,
#      max_rollback=max(16, max_rollback))``, which keeps tokens in strict
#      chronological order inside an O(1)-bounded buffer
#      (``max_size + max_rollback + step``), returns exact ``visible_prev + N``
#      slices matching ``RotatingKVCache`` bit-for-bit, and executes exact O(1)
#      ``trim(n)`` rollbacks with zero stale draft leakage at any offset.
#   3. Caveats for subsequent development: ``max_rollback`` must always be
#      ``>= max_draft_tokens`` (default 16 safely covers all MLX PLD draft
#      lengths L <= 5); do not import ``SafeRotatingKVCache`` at module top
#      level if any future change introduces top-level MLX dependencies.
def _make_speculative_cache(model: Any, max_rollback: int = 16) -> list[Any]:
    """Create a rollback-safe prompt cache bounding sliding-window layers to O(1).

    Replaces ``RotatingKVCache`` entries with ``SafeRotatingKVCache`` so
    sliding-window models (such as Gemma-4) retain O(1) memory footprint at
    32K+ context lengths while remaining 100% bit-exact under speculative
    ``trim(n)`` rollbacks.
    """
    from mlx_lm.models.cache import RotatingKVCache, make_prompt_cache

    from kv_sparsity.cache import SafeRotatingKVCache

    caches = make_prompt_cache(model)
    safe_rollback = max(16, int(max_rollback))
    return [
        SafeRotatingKVCache(
            max_size=c.max_size,
            keep=c.keep,
            max_rollback=safe_rollback,
        )
        if isinstance(c, RotatingKVCache)
        else c
        for c in caches
    ]


def generate_ngram_speculative(
    model: Any,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    *,
    min_ngram: int = 4,
    max_ngram: int = 6,
    max_draft_tokens: int = 4,
    adaptive_draft_len: bool = True,
    rejection_cooldown_steps: int = 2,
    index_generated: bool = True,
    max_tokens: int = 128,
    stop_token_ids: set[int] | None = None,
    verify_cache_invariant: bool = False,
    prefill_step_size: int = 512,
) -> GenerationStats:
    """Lossless zero-GPU-draft Suffix N-gram Prompt-Lookup Speculative Decoding.

    Shares the exact full-model Prefill, ``forward_qwen3_with_skip(..., skip_spec=None)``
    kernel, and single ``KVCache`` with ``generate_standard_greedy``:
      - Zero extra model weights, zero duplicate KV cache, zero GPU draft passes.
      - On n-gram miss (``k_actual == 0``): executes the exact single-token
        ``L=1`` fast path (zero verify overhead, guaranteeing >= 1.00x on
        low-reuse prompts).
      - On n-gram hit (``k_actual >= 1``): runs one parallel full-model verify
        on ``[cur_token, *draft_tokens]``, accepts exact greedy matches, and
        applies an O(1) ``KVCache.trim(k_actual - num_accepted)`` rollback.
      - Guarantees 100% bit-identical token sequences to ``generate_standard_greedy``.
    """
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    if max_tokens < 0:
        raise ValueError(f"max_tokens must be >= 0, got {max_tokens}")

    ids = [int(t) for t in prompt_ids]
    if not ids:
        raise ValueError("prompt_ids must be non-empty")

    drafter = SuffixNgramDrafter(
        min_ngram=min_ngram,
        max_ngram=max_ngram,
        max_draft_tokens=max_draft_tokens,
        adaptive_draft_len=adaptive_draft_len,
        rejection_cooldown_steps=rejection_cooldown_steps,
        index_generated=index_generated,
    )

    effective_stops = _get_stop_token_ids(tokenizer, stop_token_ids)
    target_cache = _make_speculative_cache(
        model, max_rollback=max(16, int(max_draft_tokens) + 4)
    )

    # 1. Full unmodified Prefill (Asymmetric Sparsity Invariant: never prune L > 1).
    t_prefill_start = time.perf_counter()
    prefill_logits = _prefill_full_model(
        model, ids, cache=target_cache, prefill_step_size=prefill_step_size
    )
    first_tok_arr = mx.argmax(prefill_logits[:, -1, :], axis=-1)
    mx.eval(first_tok_arr)
    prefill_s = time.perf_counter() - t_prefill_start

    base_offset = len(ids)
    if verify_cache_invariant:
        _assert_uniform_cache_offset(target_cache, base_offset, stage="post-prefill")

    emitted: list[int] = []
    num_cycles = 0
    total_draft_tokens = 0
    total_accepted_tokens = 0
    draft_hit_cycles = 0
    draft_miss_cycles = 0
    cpu_draft_s = 0.0

    # 2. Zero-cost CPU suffix n-gram speculative decode loop.
    t_decode_start = time.perf_counter()
    t_d0 = time.perf_counter()
    drafter.ingest(ids, index=True)
    cpu_draft_s += time.perf_counter() - t_d0

    first_id = int(first_tok_arr.item())
    if max_tokens > 0 and first_id not in effective_stops:
        emitted.append(first_id)
        t_d0 = time.perf_counter()
        drafter.ingest_generated([first_id])
        cpu_draft_s += time.perf_counter() - t_d0

        cur_token = first_id
        cur_tok_arr = first_tok_arr

        while len(emitted) < max_tokens:
            remaining = max_tokens - len(emitted)
            k_budget = min(max_draft_tokens, remaining - 1)

            t_d0 = time.perf_counter()
            proposal = (
                drafter.propose(k_budget)
                if k_budget > 0
                else NgramDraftProposal([], 0, None)
            )
            cpu_draft_s += time.perf_counter() - t_d0

            draft_tokens = proposal.draft_tokens
            k_actual = len(draft_tokens)

            if k_actual == 0:
                # Zero-slowdown L=1 fast path identical to generate_standard_greedy.
                draft_miss_cycles += 1
                verify_logits = forward_qwen3_with_skip(
                    model, cur_tok_arr[:, None], cache=target_cache, skip_spec=None
                )
                next_tok_arr = mx.argmax(verify_logits[:, -1, :], axis=-1)
                mx.eval(next_tok_arr)
                new_tokens = [int(next_tok_arr.item())]
                num_accepted = 0
                next_cur_arr: Any = next_tok_arr
            else:
                # Zero GPU draft passes & zero pre-verify trim: parallel target verify directly.
                draft_hit_cycles += 1
                verify_input = mx.array([[cur_token, *draft_tokens]], dtype=mx.int32)
                verify_logits = forward_qwen3_with_skip(
                    model, verify_input, cache=target_cache, skip_spec=None
                )
                if verify_cache_invariant:
                    _assert_uniform_cache_offset(
                        target_cache, base_offset + k_actual + 1, stage="post-verify"
                    )

                target_ids_arr = mx.argmax(verify_logits[0], axis=-1)
                mx.eval(target_ids_arr)
                target_ids = [int(x) for x in target_ids_arr.tolist()]
                new_tokens, num_accepted = verify_greedy_token_ids(
                    draft_tokens, target_ids
                )

                post_trim = k_actual - num_accepted
                if post_trim > 0:
                    for c in target_cache:
                        c.trim(post_trim)
                next_cur_arr = None

            t_d0 = time.perf_counter()
            drafter.observe_outcome(k_actual, num_accepted)
            cpu_draft_s += time.perf_counter() - t_d0

            base_offset += 1 + num_accepted
            if verify_cache_invariant:
                _assert_uniform_cache_offset(
                    target_cache, base_offset, stage="post-trim"
                )

            num_cycles += 1
            total_draft_tokens += k_actual
            total_accepted_tokens += num_accepted

            accepted_emitted: list[int] = []
            stopped = False
            for tok in new_tokens:
                if tok in effective_stops:
                    stopped = True
                    break
                emitted.append(tok)
                accepted_emitted.append(tok)
                if len(emitted) >= max_tokens:
                    stopped = True
                    break
            if stopped:
                break

            t_d0 = time.perf_counter()
            drafter.ingest_generated(accepted_emitted)
            cpu_draft_s += time.perf_counter() - t_d0

            cur_token = new_tokens[-1]
            cur_tok_arr = (
                next_cur_arr
                if next_cur_arr is not None
                else mx.array([cur_token], dtype=mx.int32)
            )

    decode_s = time.perf_counter() - t_decode_start

    del target_cache, prefill_logits
    mx.clear_cache()

    prompt_len = len(ids)
    gen_len = len(emitted)
    decode_tokens_measured = max(0, gen_len - 1)
    prefill_tok_s = float(prompt_len) / prefill_s if prefill_s > 0.0 else 0.0
    decode_tok_s = (
        float(decode_tokens_measured) / decode_s
        if decode_s > 0.0 and decode_tokens_measured > 0
        else 0.0
    )
    mean_accepted_per_cycle = (
        float(total_accepted_tokens) / float(num_cycles) if num_cycles > 0 else 0.0
    )
    acceptance_rate = (
        float(total_accepted_tokens) / float(total_draft_tokens)
        if total_draft_tokens > 0
        else 0.0
    )
    mean_draft_len = (
        float(total_draft_tokens) / float(num_cycles) if num_cycles > 0 else 0.0
    )

    return GenerationStats(
        prompt_tokens=prompt_len,
        generated_tokens=gen_len,
        prefill_s=prefill_s,
        decode_s=decode_s,
        prefill_tok_s=prefill_tok_s,
        decode_tok_s=decode_tok_s,
        num_cycles=num_cycles,
        total_draft_tokens=total_draft_tokens,
        total_accepted_tokens=total_accepted_tokens,
        mean_accepted_per_cycle=mean_accepted_per_cycle,
        acceptance_rate=acceptance_rate,
        mean_draft_len=mean_draft_len,
        early_stop_count=0,
        emitted_token_ids=emitted,
        text=_decode_tokens(tokenizer, emitted),
        draft_hit_cycles=draft_hit_cycles,
        draft_miss_cycles=draft_miss_cycles,
        cpu_draft_s=cpu_draft_s,
    )


def _model_has_quantized_layers(model: Any) -> bool:
    import mlx.nn as nn

    for _, module in model.named_modules():
        if isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            return True
    return False


def load_qwen3_for_speculative(
    model_path: str,
    quantize_bits: int | None = 4,
    group_size: int = 64,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load a standard MLX/HF Qwen3 model or Milestone 1 heterogeneous pruned checkpoint.

    Automatically detects ``pruned_config.json`` inside ``model_path`` and
    delegates to ``structural_pruning.io.load_pruned_model``. Avoids double
    quantization when the model or checkpoint is already quantized.

    Returns:
        ``(model, tokenizer, metadata)``
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load

    from structural_pruning.io import PRUNED_CONFIG_FILENAME, load_pruned_model

    path_obj = Path(model_path)
    is_pruned_ckpt = (path_obj / PRUNED_CONFIG_FILENAME).is_file()

    if is_pruned_ckpt:
        model, tokenizer, pruned_config = load_pruned_model(model_path)
        saved_quant = pruned_config.get("quantization")
        metadata: dict[str, Any] = {
            "model_path": model_path,
            "is_pruned_checkpoint": True,
            "num_layers": len(model.model.layers),
            "pruned_config": pruned_config,
        }
        if saved_quant is not None:
            saved_bits = int(saved_quant["bits"])
            saved_gs = int(saved_quant["group_size"])
            metadata["quantize_bits"] = saved_bits
            metadata["group_size"] = saved_gs
            metadata["model_label"] = f"{model_path} (pruned {saved_bits}-bit g{saved_gs})"
        elif quantize_bits is not None:
            nn.quantize(model, group_size=group_size, bits=quantize_bits)
            mx.eval(model.parameters())
            mx.clear_cache()
            metadata["quantize_bits"] = int(quantize_bits)
            metadata["group_size"] = int(group_size)
            metadata["model_label"] = (
                f"{model_path} (pruned {quantize_bits}-bit g{group_size})"
            )
        else:
            metadata["quantize_bits"] = None
            metadata["group_size"] = None
            metadata["model_label"] = f"{model_path} (pruned bf16)"
        return model, tokenizer, metadata

    try:
        model, tokenizer = load(model_path)
    except ValueError as exc:
        # Gemma-4 E4B checkpoints include dummy k_norm/k_proj/v_proj weights on
        # KV-shared layers that mlx_lm.models.gemma4 intentionally drops.
        if "Received " in str(exc) and "parameters not in model" in str(exc):
            from huggingface_hub import snapshot_download
            from mlx_lm.utils import load_model, load_tokenizer

            resolved = (
                Path(model_path)
                if Path(model_path).is_dir()
                else Path(snapshot_download(model_path, local_files_only=True))
            )
            model, _ = load_model(resolved, strict=False)
            tokenizer = load_tokenizer(resolved)
        else:
            raise
    model.eval()
    already_quantized = _model_has_quantized_layers(model)

    if quantize_bits is not None and not already_quantized:
        base_pred = getattr(model, "quant_predicate", None)

        def _safe_quant_predicate(path: str, module: Any) -> Any:
            if not hasattr(module, "to_quantized"):
                return False
            return base_pred(path, module) if base_pred is not None else True

        nn.quantize(
            model,
            group_size=group_size,
            bits=quantize_bits,
            class_predicate=_safe_quant_predicate,
        )
        mx.eval(model.parameters())
        mx.clear_cache()
        effective_bits: int | None = int(quantize_bits)
        effective_gs: int | None = int(group_size)
        model_label = f"{model_path} ({quantize_bits}-bit g{group_size})"
    elif already_quantized:
        effective_bits = int(quantize_bits) if quantize_bits is not None else None
        effective_gs = int(group_size) if quantize_bits is not None else None
        model_label = f"{model_path} (pre-quantized)"
    else:
        effective_bits = None
        effective_gs = None
        model_label = f"{model_path} (bf16)"

    num_layers = (
        len(model.layers)
        if hasattr(model, "layers")
        else len(model.model.layers)
    )
    metadata = {
        "model_path": model_path,
        "model_label": model_label,
        "is_pruned_checkpoint": False,
        "num_layers": num_layers,
        "quantize_bits": effective_bits,
        "group_size": effective_gs,
    }
    return model, tokenizer, metadata

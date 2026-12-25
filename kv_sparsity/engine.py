"""Non-invasive Dynamic KV Cache Sparsity inference engine for Apple Silicon MLX.

Supports:
  - **Mode 1 (``post_prefill``)**: 100% full-context Dense Prefill followed by
    observation-window GQA Top-K eviction (PyramidKV or Uniform) and real UMA
    memory release (``mx.clear_cache()``). In multi-turn sessions, triggers
    dynamic eviction at the end of each user turn when physical length exceeds
    budget, carrying forward EMA importance scores.
  - **Mode 2 (``chunked_streaming``)**: Chunked streaming prefill (e.g.,
    ``chunk_size=2048``) that evicts after every chunk using chunk-tail
    observation queries blended with historical EMA scores, bounding Peak KV
    VRAM during 16K–32K+ prefill.
  - **Baseline (``full``)**: Native full-KV path sharing identical prefill,
    decode, and timing instrumentation for apples-to-apples comparisons.
  - **Cross-Architecture**: Qwen3 (all layers sparse) and Gemma-4 (global
    layers sparse + sliding layers using O(1) rollback-safe
    ``SafeRotatingKVCache``).
  - **PLD Composability**: Optional ``enable_pld=True`` stacks lossless Suffix
    N-gram Prompt-Lookup Speculative Decoding directly on top of compressed
    ``SparseKVCache`` + ``SafeRotatingKVCache``.

Strict lazy MLX imports ONLY — importing this module never imports ``mlx``.
"""

from __future__ import annotations

import contextlib
import gc
import time
from dataclasses import dataclass, field
from typing import Any, Iterator, Literal, Sequence

from self_speculative.ngram_drafter import NgramDraftProposal, SuffixNgramDrafter
from self_speculative.verifier import verify_greedy_token_ids
from structural_pruning.eval.fictional_icl import (
    apply_chat_template_safe,
    strip_thinking_block,
)

from .cache import SafeRotatingKVCache, SparseKVCache
from .scoring import (
    BlendMode,
    BudgetPolicy,
    NormMode,
    ObsAgg,
    PoolMode,
    blend_historical_scores_mlx,
    budgets_from_ratio_np,
    compute_gqa_causal_chunk_scores_mlx,
    compute_gqa_obs_scores_mlx,
    compute_layer_budgets_np,
    select_keep_indices_mlx,
)

SparsityMode = Literal["post_prefill", "chunked_streaming", "full"]


@dataclass
class KVSparsityConfig:
    """Configuration for BOS-anchored dynamic KV cache eviction."""

    mode: SparsityMode = "post_prefill"
    policy: BudgetPolicy = "pyramid"
    budget: int | None = None
    keep_ratio: float | None = None
    sink_size: int = 4
    recent_size: int = 64
    obs_window: int = 32
    pool_kernel: int = 5
    pool_mode: PoolMode = "avg"
    obs_agg: ObsAgg = "mean"
    ema_alpha: float = 0.5
    blend_mode: BlendMode = "max_decay"
    hist_decay: float = 0.90
    norm_mode: NormMode = "active_mean"
    chunk_obs_window: int = 64
    chunk_size: int = 2048
    pyramid_beta: float = 20.0
    min_budget: int = 128
    enable_pld: bool = False
    pld_min_ngram: int = 4
    pld_max_ngram: int = 6
    pld_max_draft_tokens: int = 4
    eval_on_evict: bool = True

    def validate(self) -> None:
        if self.mode not in ("post_prefill", "chunked_streaming", "full"):
            raise ValueError(f"Unsupported mode {self.mode!r}")
        if self.policy not in ("pyramid", "uniform"):
            raise ValueError(f"Unsupported policy {self.policy!r}")
        if self.sink_size < 0 or self.recent_size < 0:
            raise ValueError("sink_size and recent_size must be >= 0")
        if self.obs_window < 1:
            raise ValueError(f"obs_window must be >= 1, got {self.obs_window}")
        if self.pool_kernel < 1:
            raise ValueError(f"pool_kernel must be >= 1, got {self.pool_kernel}")
        if self.pool_mode not in ("avg", "max"):
            raise ValueError(f"Unsupported pool_mode {self.pool_mode!r}")
        if self.obs_agg not in ("mean", "max", "sum"):
            raise ValueError(f"Unsupported obs_agg {self.obs_agg!r}")
        if not (0.0 <= self.ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in [0.0, 1.0], got {self.ema_alpha}")
        if self.blend_mode not in ("max_decay", "ema"):
            raise ValueError(f"Unsupported blend_mode {self.blend_mode!r}")
        if not (0.0 <= self.hist_decay <= 1.0):
            raise ValueError(f"hist_decay must be in [0.0, 1.0], got {self.hist_decay}")
        if self.norm_mode not in ("active_mean", "mean"):
            raise ValueError(f"Unsupported norm_mode {self.norm_mode!r}")
        if self.chunk_obs_window < 1:
            raise ValueError(
                f"chunk_obs_window must be >= 1, got {self.chunk_obs_window}"
            )
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}")
        if self.pyramid_beta < 0.0:
            raise ValueError(f"pyramid_beta must be >= 0.0, got {self.pyramid_beta}")
        if self.keep_ratio is not None and not (0.0 < self.keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0.0, 1.0], got {self.keep_ratio}")
        if self.budget is not None and self.budget < 1:
            raise ValueError(f"budget must be >= 1, got {self.budget}")


@dataclass
class SparseGenStats:
    """Comprehensive quality, speed, and UMA memory telemetry for one run."""

    prompt_tokens: int
    generated_tokens: int
    logical_tokens_end: int
    physical_kv_tokens_mean: float
    physical_kv_tokens_per_layer: list[int]
    prefill_s: float
    decode_s: float
    prefill_tok_s: float
    decode_tok_s: float
    peak_kv_bytes: int
    post_evict_kv_bytes: int
    end_kv_bytes: int
    peak_active_mem_bytes: int
    post_evict_active_mem_bytes: int
    peak_uma_mem_bytes: int
    emitted_token_ids: list[int]
    text: str
    pld_enabled: bool = False
    pld_acceptance_rate: float = 0.0
    pld_mean_accepted: float = 0.0
    pld_draft_hit_cycles: int = 0
    pld_draft_miss_cycles: int = 0
    eviction_events: int = 0


# ---------------------------------------------------------------------------
# Pure-Python Planning & Telemetry Helpers (100% CPU-testable)
# ---------------------------------------------------------------------------


def plan_prefill_chunks(
    total_len: int,
    chunk_size: int,
    min_last_chunk: int = 1,
) -> list[tuple[int, int]]:
    """Partition ``[0, total_len)`` into prefill chunks ensuring a full tail window.

    Guarantees that the final chunk has length at least
    ``min(total_len, chunk_size, max(1, min_last_chunk))`` so Mode 1
    ``post_prefill`` always observes a complete ``W_obs`` query window at the
    end of the prompt (never stranding a 1–2 token remainder chunk).
    """
    if total_len <= 0:
        raise ValueError(f"total_len must be >= 1, got {total_len}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    eff_min_last = min(total_len, chunk_size, max(1, int(min_last_chunk)))
    if total_len <= chunk_size:
        return [(0, total_len)]

    rem = total_len % chunk_size
    if rem == 0 or rem >= eff_min_last:
        return [(s, min(s + chunk_size, total_len)) for s in range(0, total_len, chunk_size)]

    prefix_end = total_len - eff_min_last
    chunks = [
        (s, min(s + chunk_size, prefix_end)) for s in range(0, prefix_end, chunk_size)
    ]
    chunks.append((prefix_end, total_len))
    return chunks


def resolve_layer_budgets(
    num_sparse_layers: int,
    seq_len: int,
    config: KVSparsityConfig,
) -> list[int]:
    """Resolve per-layer token budgets for ``num_sparse_layers`` sparse layers."""
    config.validate()
    if num_sparse_layers <= 0:
        return []
    if config.mode == "full":
        return [max(int(seq_len), 1)] * num_sparse_layers

    floor_budget = max(int(config.min_budget), int(config.sink_size) + int(config.recent_size) + 1)

    if config.keep_ratio is not None and config.budget is None:
        return budgets_from_ratio_np(
            num_layers=num_sparse_layers,
            seq_len=int(seq_len),
            keep_ratio=float(config.keep_ratio),
            policy=config.policy,
            pyramid_beta=config.pyramid_beta,
            min_budget=config.min_budget,
            sink_size=config.sink_size,
            recent_size=config.recent_size,
        )

    if config.budget is not None and config.keep_ratio is not None and seq_len > 0:
        ratio_mean = int(round(float(seq_len) * float(config.keep_ratio)))
        mean_budget = max(floor_budget, min(int(config.budget), ratio_mean))
    elif config.budget is not None:
        mean_budget = max(floor_budget, int(config.budget))
    else:
        mean_budget = max(floor_budget, 1024)

    return compute_layer_budgets_np(
        num_layers=num_sparse_layers,
        mean_budget=mean_budget,
        policy=config.policy,
        pyramid_beta=config.pyramid_beta,
        min_budget=config.min_budget,
        sink_size=config.sink_size,
        recent_size=config.recent_size,
    )


def longest_common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    """Return length of the longest identical prefix between token sequences ``a`` and ``b``."""
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and int(a[idx]) == int(b[idx]):
        idx += 1
    return idx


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


def encode_prompt_safe(tokenizer: Any, text: str) -> list[int]:
    """Encode ``text`` while respecting BOS-token deduplication (Gemma-4 / Qwen3 safe)."""
    bos_token = getattr(tokenizer, "bos_token", None)
    add_special = bos_token is None or not text.startswith(bos_token)
    try:
        ids = tokenizer.encode(text, add_special_tokens=add_special)
    except TypeError:
        ids = tokenizer.encode(text)
    return [int(t) for t in ids]


def get_mlx_memory_bytes() -> tuple[int, int]:
    """Return ``(active_bytes, peak_bytes)`` from MLX UMA allocator."""
    import mlx.core as mx

    if hasattr(mx, "get_active_memory") and hasattr(mx, "get_peak_memory"):
        return int(mx.get_active_memory()), int(mx.get_peak_memory())
    return int(mx.metal.get_active_memory()), int(mx.metal.get_peak_memory())


def reset_mlx_peak_memory() -> None:
    import mlx.core as mx

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "reset_peak_memory"):
        mx.metal.reset_peak_memory()


def cache_nbytes(cache: Sequence[Any]) -> int:
    return sum(int(c.nbytes) for c in cache if c is not None)


def cache_peak_nbytes(cache: Sequence[Any]) -> int:
    return sum(int(getattr(c, "peak_nbytes", c.nbytes)) for c in cache if c is not None)


def _get_model_layers(model: Any) -> Sequence[Any]:
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError(f"Cannot locate transformer layers on model {type(model).__name__}")


# ---------------------------------------------------------------------------
# Non-Invasive Sparse Attention Wrapper (Qwen3 + Gemma-4 Global Layers)
# ---------------------------------------------------------------------------


class SparseAttnWrapper:
    """Non-invasive wrapper around ``layer.self_attn`` for post-Dense KV eviction.

    Invariants:
      1. When ``self.evict_armed`` is ``False`` (e.g., all L=1 decode steps or
         intermediate Mode 1 prefill chunks), immediately forwards to
         ``self.attn(...)`` with zero extra allocations.
      2. When ``self.evict_armed`` is ``True``, executes 100% unmodified Dense
         ``scaled_dot_product_attention`` first (strictly honoring the
         Asymmetric Sparsity Invariant), then scores prefix keys using the
         post-RoPE trailing ``W_obs`` queries and evicts ``cache`` in-place.
      3. For Gemma-4 KV-shared global layers, returns the un-evicted
         ``(keys_full, values_full)`` for downstream KV-shared layers within
         the same prefill pass while compacting ``cache`` for subsequent steps.
    """

    def __init__(
        self,
        attn: Any,
        *,
        layer_idx: int,
        budget: int,
        config: KVSparsityConfig,
        evict_armed: bool = False,
    ) -> None:
        self.attn = attn
        self.layer_idx = int(layer_idx)
        self.budget = int(budget)
        self.config = config
        self.evict_armed = bool(evict_armed)
        self.use_chunk_obs = False
        self.last_evicted: int = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.attn, name)

    def _is_gemma4_attn(self) -> bool:
        return hasattr(self.attn, "has_kv") or hasattr(self.attn, "v_norm")

    def _update_salience_and_maybe_evict(
        self,
        queries: Any,
        keys_full: Any,
        cache: SparseKVCache,
        *,
        scale: float,
        extra_eval: Any = None,
    ) -> int:
        import mlx.core as mx

        cfg = self.config
        total_len = cache.physical_len
        chunk_len = int(queries.shape[2])
        chunk_start = max(0, total_len - chunk_len)

        # Always-Score-Before-Budget: record normalized causal salience anchors
        # even while total_len <= budget so early multi-turn facts and Chunk 1
        # streaming needles are already anchored before distractor turns/chunks
        # trigger the first eviction.
        if total_len <= self.budget:
            if total_len > int(cfg.sink_size) and chunk_len > 0:
                raw_scores = compute_gqa_causal_chunk_scores_mlx(
                    queries,
                    keys_full,
                    scale=float(scale),
                    chunk_start=chunk_start,
                    num_obs=cfg.chunk_obs_window,
                    pool_kernel=1,
                )
                blended = blend_historical_scores_mlx(
                    raw_scores,
                    total_len=total_len,
                    sink_size=cfg.sink_size,
                    recent_size=0,
                    ema_scores=cache.ema_scores,
                    ema_alpha=cfg.ema_alpha,
                    blend_mode=cfg.blend_mode,
                    hist_decay=cfg.hist_decay,
                    norm_mode=cfg.norm_mode,
                )
                cache.ema_scores = mx.contiguous(blended)
            self.last_evicted = 0
            return 0

        eff_recent = min(int(cfg.recent_size), total_len)
        prefix_len = total_len - eff_recent
        if prefix_len <= int(cfg.sink_size):
            self.last_evicted = 0
            return 0

        if self.use_chunk_obs:
            # Question-agnostic streaming chunk: stride-sample causal queries across
            # the entire new chunk and score all total_len keys (including recent
            # tokens so their salience carries forward on the next chunk).
            raw_scores = compute_gqa_causal_chunk_scores_mlx(
                queries,
                keys_full,
                scale=float(scale),
                chunk_start=chunk_start,
                num_obs=cfg.chunk_obs_window,
                pool_kernel=1,
            )
        else:
            # Question-focused eviction (Mode 1 post_prefill / Mode 2 final chunk /
            # multi-turn prompt): trailing W_obs queries strictly follow k_prefix.
            w_obs = min(int(cfg.obs_window), chunk_len, max(1, eff_recent))
            q_obs = queries[:, :, -w_obs:, :]
            k_prefix = keys_full[:, :, :prefix_len, :]
            raw_scores = compute_gqa_obs_scores_mlx(
                q_obs,
                k_prefix,
                scale=float(scale),
                pool_kernel=1,
                obs_agg=cfg.obs_agg,
            )

        keep_indices, kept_scores = select_keep_indices_mlx(
            raw_scores,
            total_len=total_len,
            budget=self.budget,
            sink_size=cfg.sink_size,
            recent_size=eff_recent,
            pool_kernel=cfg.pool_kernel,
            pool_mode=cfg.pool_mode,
            ema_scores=cache.ema_scores,
            ema_alpha=cfg.ema_alpha,
            blend_mode=cfg.blend_mode,
            hist_decay=cfg.hist_decay,
            norm_mode=cfg.norm_mode,
        )
        evicted = cache.evict(
            keep_indices,
            kept_scores=kept_scores,
            evaluate=False,
        )
        if cfg.eval_on_evict:
            to_eval = [cache.keys, cache.values]
            if cache.ema_scores is not None:
                to_eval.append(cache.ema_scores)
            if extra_eval is not None:
                to_eval.append(extra_eval)
            mx.eval(*to_eval)
        self.last_evicted = evicted
        return evicted

    def _call_qwen3_sparse(self, x: Any, mask: Any, cache: SparseKVCache) -> Any:
        from mlx_lm.models.base import scaled_dot_product_attention

        attn = self.attn
        B, L, _ = x.shape

        queries = attn.q_proj(x)
        keys = attn.k_proj(x)
        values = attn.v_proj(x)

        queries = queries.reshape(B, L, attn.n_heads, -1)
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            queries = attn.q_norm(queries)
        queries = queries.transpose(0, 2, 1, 3)

        keys = keys.reshape(B, L, attn.n_kv_heads, -1)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            keys = attn.k_norm(keys)
        keys = keys.transpose(0, 2, 1, 3)

        values = values.reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

        queries = attn.rope(queries, offset=cache.offset)
        keys = attn.rope(keys, offset=cache.offset)
        keys_full, values_full = cache.update_and_fetch(keys, values)

        output = scaled_dot_product_attention(
            queries,
            keys_full,
            values_full,
            cache=cache,
            scale=attn.scale,
            mask=mask,
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        proj_out = attn.o_proj(output)

        self._update_salience_and_maybe_evict(
            queries,
            keys_full,
            cache,
            scale=attn.scale,
            extra_eval=proj_out,
        )
        return proj_out

    def _call_gemma4_sparse(
        self,
        x: Any,
        mask: Any,
        cache: SparseKVCache,
        shared_kv: Any = None,
        offset: Any = None,
    ) -> tuple[Any, tuple[Any, Any], Any]:
        import mlx.core as mx
        from mlx_lm.models.base import scaled_dot_product_attention

        attn = self.attn
        B, L, _ = x.shape

        queries = attn.q_proj(x).reshape(B, L, attn.n_heads, attn.head_dim)
        queries = attn.q_norm(queries)

        if shared_kv is not None:
            keys, values = shared_kv
        elif not attn.has_kv:
            raise ValueError(
                f"Layer {attn.layer_idx} is a KV-shared layer but received no shared_kv"
            )
        else:
            keys = attn.k_proj(x).reshape(B, L, attn.n_kv_heads, attn.head_dim)
            values = keys
            if not attn.use_k_eq_v:
                values = attn.v_proj(x).reshape(B, L, attn.n_kv_heads, attn.head_dim)

            offset = mx.array(cache.offset) if cache is not None else 0
            keys = attn.k_norm(keys).transpose(0, 2, 1, 3)
            keys = attn.rope(keys, offset=offset)
            values = attn.v_norm(values).transpose(0, 2, 1, 3)

        queries = queries.transpose(0, 2, 1, 3)
        queries = attn.rope(queries, offset=offset)

        keys_full, values_full = cache.update_and_fetch(keys, values)

        output = scaled_dot_product_attention(
            queries,
            keys_full,
            values_full,
            cache=cache,
            scale=attn.scale,
            mask=mask,
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        proj_out = attn.o_proj(output)

        # Keep keys_full/values_full intact for any downstream KV-shared layers in
        # this forward pass while compacting cache for subsequent steps.
        self._update_salience_and_maybe_evict(
            queries,
            keys_full,
            cache,
            scale=attn.scale,
            extra_eval=None,
        )
        return proj_out, (keys_full, values_full), offset

    def __call__(
        self,
        x: Any,
        mask: Any = None,
        cache: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if not self.evict_armed or not isinstance(cache, SparseKVCache):
            return self.attn(x, mask, cache, *args, **kwargs)
        if self._is_gemma4_attn():
            return self._call_gemma4_sparse(x, mask, cache, *args, **kwargs)
        return self._call_qwen3_sparse(x, mask, cache)


@contextlib.contextmanager
def attach_sparse_attention(
    model: Any,
    cache: Sequence[Any],
    budgets_by_layer_idx: dict[int, int],
    config: KVSparsityConfig,
) -> Iterator[list[SparseAttnWrapper]]:
    """Temporarily wrap sparse layers' ``self_attn`` and always restore on exit."""
    layers = _get_model_layers(model)
    wrappers: list[SparseAttnWrapper] = []
    originals: list[tuple[Any, Any]] = []
    try:
        for idx, (layer, c) in enumerate(zip(layers, cache)):
            if isinstance(c, SparseKVCache) and idx in budgets_by_layer_idx:
                orig_attn = layer.self_attn
                wrapper = SparseAttnWrapper(
                    orig_attn,
                    layer_idx=idx,
                    budget=budgets_by_layer_idx[idx],
                    config=config,
                    evict_armed=False,
                )
                layer.self_attn = wrapper
                originals.append((layer, orig_attn))
                wrappers.append(wrapper)
        yield wrappers
    finally:
        for layer, orig_attn in originals:
            layer.self_attn = orig_attn


# ---------------------------------------------------------------------------
# Cache Construction, Prefill+Evict, Single-Turn & Multi-Turn APIs
# ---------------------------------------------------------------------------


def make_sparse_cache(
    model: Any,
    config: KVSparsityConfig,
    *,
    max_rollback: int = 16,
) -> list[Any]:
    """Construct per-layer caches tailored to ``model`` and ``config``.

    - On Qwen3/Llama: ``SparseKVCache`` for all layers (or ``KVCache`` in ``full`` mode).
    - On Gemma-4: ``SparseKVCache`` for global ``full_attention`` layers and
      rollback-safe O(1) ``SafeRotatingKVCache`` for sliding layers.
    """
    from mlx_lm.models.cache import KVCache, RotatingKVCache, make_prompt_cache

    config.validate()
    base_caches = make_prompt_cache(model)
    out: list[Any] = []
    for c in base_caches:
        if isinstance(c, RotatingKVCache):
            out.append(
                SafeRotatingKVCache(
                    max_size=c.max_size,
                    keep=c.keep,
                    max_rollback=max(int(max_rollback), config.pld_max_draft_tokens + 4),
                )
            )
        elif isinstance(c, KVCache) and config.mode != "full":
            out.append(SparseKVCache())
        else:
            out.append(c)
    return out


def _sparse_layer_indices(cache: Sequence[Any]) -> list[int]:
    return [idx for idx, c in enumerate(cache) if isinstance(c, SparseKVCache)]


def prefill_and_evict(
    model: Any,
    prompt_ids: Sequence[int],
    cache: Sequence[Any],
    config: KVSparsityConfig,
    *,
    clear_cache: bool = True,
    target_seq_len: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Run Prefill (``full``, ``post_prefill``, or ``chunked_streaming``) with telemetry.

    Args:
        model: Loaded MLX language model.
        prompt_ids: Token IDs to prefill (new tokens to append to ``cache``).
        cache: Cache list from ``make_sparse_cache(model, config)``.
        config: ``KVSparsityConfig`` controlling mode, policy, and budget.
        clear_cache: Call ``mx.clear_cache()`` after eviction to free UMA memory.
        target_seq_len: Optional logical sequence length override for resolving
            ``keep_ratio`` budgets (defaults to ``existing_offset + len(prompt_ids)``).

    Returns:
        ``(final_logits, telemetry_dict)``
    """
    import mlx.core as mx

    config.validate()
    ids = [int(t) for t in prompt_ids]
    if not ids:
        raise ValueError("prompt_ids must be non-empty")

    existing_offset = int(cache[0].offset) if cache and cache[0] is not None else 0
    total_logical_len = (
        int(target_seq_len) if target_seq_len is not None else existing_offset + len(ids)
    )

    sparse_indices = _sparse_layer_indices(cache)
    budgets_list = resolve_layer_budgets(len(sparse_indices), total_logical_len, config)
    budgets_by_layer_idx = dict(zip(sparse_indices, budgets_list))

    # Plan prefill chunks ensuring final chunk has >= obs_window tokens (when possible).
    min_last = config.obs_window if config.mode != "full" else 1
    chunks = plan_prefill_chunks(len(ids), config.chunk_size, min_last_chunk=min_last)

    reset_mlx_peak_memory()
    t0 = time.perf_counter()

    # Bug Fix (UMA Active-Memory Accounting & Logits View Release):
    #   1. Problem fixed: Returning full-chunk ``logits`` of shape ``[B, chunk_len, V]``
    #      from ``prefill_and_evict`` retained 300–622 MB of unused prefill logits
    #      (and kept slice views/lazy graph edges alive across calls), causing
    #      ``mx.get_active_memory()`` after eviction to look higher than baseline.
    #   2. Resolution logic: Immediately materialize only the final token's logits
    #      via ``mx.contiguous(chunk_logits[:, -1:, :])`` (~0.3 MB), delete
    #      ``chunk_logits``/temporary lists, evaluate compacted cache tensors, and
    #      invoke ``gc.collect(); mx.clear_cache()`` after exiting the wrapper
    #      context so every pre-eviction KV buffer and chunk-logit buffer is freed
    #      before sampling ``post_evict_active_mem_bytes``.
    #   3. Caveat: ``prefill_and_evict`` returns ``[B, 1, V]`` logits for the last
    #      prompt token only (sufficient for decode/PPL continuation); callers
    #      must not index earlier prompt positions in the returned logits tensor.
    last_logits: Any = None
    peak_active_mem = 0
    peak_kv_bytes_seen = cache_peak_nbytes(cache)
    eviction_events = 0

    if config.mode == "full" or not sparse_indices:
        for chunk_idx, (s, e) in enumerate(chunks):
            x = mx.array([ids[s:e]], dtype=mx.int32)
            chunk_logits = model(x, cache=cache)
            last_logits = mx.contiguous(chunk_logits[:, -1:, :])
            del chunk_logits, x
            mx.eval(last_logits)
            cur_active, _ = get_mlx_memory_bytes()
            peak_active_mem = max(peak_active_mem, cur_active)
            peak_kv_bytes_seen = max(peak_kv_bytes_seen, cache_nbytes(cache))
    else:
        with attach_sparse_attention(model, cache, budgets_by_layer_idx, config) as wrappers:
            for chunk_idx, (s, e) in enumerate(chunks):
                is_last = chunk_idx == len(chunks) - 1
                arm_now = (config.mode == "chunked_streaming") or (
                    config.mode == "post_prefill" and is_last
                )
                use_chunk_obs = (config.mode == "chunked_streaming") and (not is_last)
                for w in wrappers:
                    w.evict_armed = arm_now
                    w.use_chunk_obs = use_chunk_obs

                x = mx.array([ids[s:e]], dtype=mx.int32)
                chunk_logits = model(x, cache=cache)
                last_logits = mx.contiguous(chunk_logits[:, -1:, :])
                del chunk_logits, x

                # Materialize final-token logits and compacted cache tensors so old
                # pre-eviction buffers and full-chunk logits are released immediately.
                to_eval = [last_logits]
                if arm_now:
                    for idx in sparse_indices:
                        c = cache[idx]
                        if c.keys is not None:
                            to_eval.append(c.keys)
                            to_eval.append(c.values)
                        if c.ema_scores is not None:
                            to_eval.append(c.ema_scores)
                mx.eval(*to_eval)
                del to_eval

                if arm_now:
                    eviction_events += sum(1 for w in wrappers if w.last_evicted > 0)

                cur_active_pre_clear, _ = get_mlx_memory_bytes()
                peak_active_mem = max(peak_active_mem, cur_active_pre_clear)
                peak_kv_bytes_seen = max(peak_kv_bytes_seen, cache_peak_nbytes(cache))

                if arm_now and clear_cache:
                    gc.collect()
                    mx.clear_cache()

    assert last_logits is not None
    mx.eval(last_logits)
    if clear_cache:
        gc.collect()
        mx.clear_cache()

    prefill_s = max(time.perf_counter() - t0, 1e-9)
    post_active, peak_uma = get_mlx_memory_bytes()
    post_kv = cache_nbytes(cache)
    peak_kv_bytes_seen = max(peak_kv_bytes_seen, cache_peak_nbytes(cache), post_kv)
    peak_active_mem = max(peak_active_mem, post_active)

    phys_lens = [
        int(c.size()) for c in cache if c is not None
    ]
    sparse_phys_lens = [int(cache[idx].size()) for idx in sparse_indices]

    telemetry = {
        "mode": config.mode,
        "policy": config.policy,
        "prompt_tokens": len(ids),
        "logical_tokens": int(cache[0].offset) if cache and cache[0] is not None else len(ids),
        "num_chunks": len(chunks),
        "prefill_s": prefill_s,
        "prefill_tok_s": float(len(ids)) / prefill_s,
        "peak_kv_bytes": peak_kv_bytes_seen,
        "post_evict_kv_bytes": post_kv,
        "peak_active_mem_bytes": peak_active_mem,
        "post_evict_active_mem_bytes": post_active,
        "peak_uma_mem_bytes": peak_uma,
        "eviction_events": eviction_events,
        "layer_budgets": budgets_list,
        "physical_kv_tokens_per_layer": phys_lens,
        "sparse_physical_kv_tokens": sparse_phys_lens,
        "physical_kv_tokens_mean": (
            float(sum(sparse_phys_lens)) / float(len(sparse_phys_lens))
            if sparse_phys_lens
            else (float(sum(phys_lens)) / float(len(phys_lens)) if phys_lens else 0.0)
        ),
    }
    return last_logits, telemetry


def generate_with_sparse_kv(
    model: Any,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    config: KVSparsityConfig,
    *,
    max_tokens: int = 128,
    cache: list[Any] | None = None,
    stop_token_ids: set[int] | None = None,
    history_ids_for_pld: Sequence[int] | None = None,
    return_fed_tokens: bool = False,
) -> SparseGenStats | tuple[SparseGenStats, list[int]]:
    """Run Prefill + Eviction + Decode (standard greedy or lossless PLD).

    Supports both single-turn generation (creating a fresh cache when
    ``cache is None``) and continuing an existing multi-turn ``cache``.
    """
    import mlx.core as mx

    config.validate()
    if max_tokens < 0:
        raise ValueError(f"max_tokens must be >= 0, got {max_tokens}")
    ids = [int(t) for t in prompt_ids]
    if not ids:
        raise ValueError("prompt_ids must be non-empty")

    owns_cache = cache is None
    active_cache = make_sparse_cache(model, config) if owns_cache else cache
    assert active_cache is not None

    effective_stops = _get_stop_token_ids(tokenizer, stop_token_ids)

    prefill_logits, pre_tel = prefill_and_evict(
        model,
        ids,
        active_cache,
        config,
        clear_cache=True,
    )
    first_tok_arr = mx.argmax(prefill_logits[:, -1, :], axis=-1)
    mx.eval(first_tok_arr)
    first_id = int(first_tok_arr.item())
    del prefill_logits

    emitted: list[int] = []
    fed_tokens: list[int] = list(ids)

    total_draft_tokens = 0
    total_accepted_tokens = 0
    draft_hit_cycles = 0
    draft_miss_cycles = 0
    num_cycles = 0

    t_dec0 = time.perf_counter()
    if max_tokens > 0 and first_id not in effective_stops:
        emitted.append(first_id)

        if config.enable_pld:
            drafter = SuffixNgramDrafter(
                min_ngram=config.pld_min_ngram,
                max_ngram=config.pld_max_ngram,
                max_draft_tokens=config.pld_max_draft_tokens,
                adaptive_draft_len=True,
                rejection_cooldown_steps=2,
                index_generated=True,
            )
            pld_seed = (
                [int(t) for t in history_ids_for_pld]
                if history_ids_for_pld is not None
                else ids
            )
            drafter.ingest(pld_seed, index=True)
            drafter.ingest_generated([first_id])

            cur_token = first_id
            cur_tok_arr = first_tok_arr

            while len(emitted) < max_tokens:
                remaining = max_tokens - len(emitted)
                k_budget = min(config.pld_max_draft_tokens, remaining - 1)
                proposal = (
                    drafter.propose(k_budget)
                    if k_budget > 0
                    else NgramDraftProposal([], 0, None)
                )
                draft_tokens = proposal.draft_tokens
                k_actual = len(draft_tokens)

                if k_actual == 0:
                    draft_miss_cycles += 1
                    verify_logits = model(cur_tok_arr[:, None], cache=active_cache)
                    next_tok_arr = mx.argmax(verify_logits[:, -1, :], axis=-1)
                    mx.eval(next_tok_arr)
                    fed_tokens.append(cur_token)
                    new_tokens = [int(next_tok_arr.item())]
                    num_accepted = 0
                    next_cur_arr: Any = next_tok_arr
                else:
                    draft_hit_cycles += 1
                    verify_seq = [cur_token, *draft_tokens]
                    verify_input = mx.array([verify_seq], dtype=mx.int32)
                    verify_logits = model(verify_input, cache=active_cache)
                    target_ids_arr = mx.argmax(verify_logits[0], axis=-1)
                    mx.eval(target_ids_arr)
                    target_ids = [int(x) for x in target_ids_arr.tolist()]
                    new_tokens, num_accepted = verify_greedy_token_ids(
                        draft_tokens, target_ids
                    )
                    post_trim = k_actual - num_accepted
                    if post_trim > 0:
                        for c in active_cache:
                            if c is not None:
                                c.trim(post_trim)
                    fed_tokens.extend(verify_seq[: 1 + num_accepted])
                    next_cur_arr = None

                drafter.observe_outcome(k_actual, num_accepted)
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

                drafter.ingest_generated(accepted_emitted)
                cur_token = new_tokens[-1]
                cur_tok_arr = (
                    next_cur_arr
                    if next_cur_arr is not None
                    else mx.array([cur_token], dtype=mx.int32)
                )
        else:
            next_tok = first_tok_arr
            cur_id = first_id
            while len(emitted) < max_tokens:
                step_logits = model(next_tok[:, None], cache=active_cache)
                next_tok = mx.argmax(step_logits[:, -1, :], axis=-1)
                mx.eval(next_tok)
                fed_tokens.append(cur_id)
                num_cycles += 1
                tok_id = int(next_tok.item())
                if tok_id in effective_stops:
                    break
                emitted.append(tok_id)
                cur_id = tok_id

    decode_s = max(time.perf_counter() - t_dec0, 1e-9)
    end_kv_bytes = cache_nbytes(active_cache)
    _, peak_uma_end = get_mlx_memory_bytes()

    logical_end = (
        int(active_cache[0].offset)
        if active_cache and active_cache[0] is not None
        else len(fed_tokens)
    )
    phys_per_layer = [int(c.size()) for c in active_cache if c is not None]
    sparse_indices = _sparse_layer_indices(active_cache)
    sparse_phys = [int(active_cache[i].size()) for i in sparse_indices]
    phys_mean = (
        float(sum(sparse_phys)) / float(len(sparse_phys))
        if sparse_phys
        else (float(sum(phys_per_layer)) / float(len(phys_per_layer)) if phys_per_layer else 0.0)
    )

    if owns_cache:
        del active_cache
        mx.clear_cache()

    decode_tokens_measured = max(0, len(emitted) - 1)
    decode_tok_s = (
        float(decode_tokens_measured) / decode_s
        if decode_tokens_measured > 0 and decode_s > 0.0
        else 0.0
    )

    stats = SparseGenStats(
        prompt_tokens=len(ids),
        generated_tokens=len(emitted),
        logical_tokens_end=logical_end,
        physical_kv_tokens_mean=phys_mean,
        physical_kv_tokens_per_layer=phys_per_layer,
        prefill_s=float(pre_tel["prefill_s"]),
        decode_s=decode_s,
        prefill_tok_s=float(pre_tel["prefill_tok_s"]),
        decode_tok_s=decode_tok_s,
        peak_kv_bytes=int(pre_tel["peak_kv_bytes"]),
        post_evict_kv_bytes=int(pre_tel["post_evict_kv_bytes"]),
        end_kv_bytes=end_kv_bytes,
        peak_active_mem_bytes=int(pre_tel["peak_active_mem_bytes"]),
        post_evict_active_mem_bytes=int(pre_tel["post_evict_active_mem_bytes"]),
        peak_uma_mem_bytes=max(int(pre_tel["peak_uma_mem_bytes"]), peak_uma_end),
        emitted_token_ids=emitted,
        text=_decode_tokens(tokenizer, emitted),
        pld_enabled=bool(config.enable_pld),
        pld_acceptance_rate=(
            float(total_accepted_tokens) / float(total_draft_tokens)
            if total_draft_tokens > 0
            else 0.0
        ),
        pld_mean_accepted=(
            float(total_accepted_tokens) / float(num_cycles) if num_cycles > 0 else 0.0
        ),
        pld_draft_hit_cycles=draft_hit_cycles,
        pld_draft_miss_cycles=draft_miss_cycles,
        eviction_events=int(pre_tel["eviction_events"]),
    )
    if return_fed_tokens:
        return stats, fed_tokens
    return stats


class MultiTurnSparseSession:
    """Stateful multi-turn chat runner with dynamic per-turn KV eviction & telemetry."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        config: KVSparsityConfig,
        *,
        system_prompt: str | None = None,
        stop_token_ids: set[int] | None = None,
    ) -> None:
        config.validate()
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.stop_token_ids = stop_token_ids
        self.cache: list[Any] = make_sparse_cache(model, config)
        self.messages: list[dict[str, str]] = []
        if system_prompt:
            self.messages.append({"role": "system", "content": system_prompt})
        self._cached_token_ids: list[int] = []
        self.turn_logs: list[dict[str, Any]] = []

    def step(self, user_message: str, *, max_tokens: int = 128) -> dict[str, Any]:
        """Append ``user_message``, prefill+evict delta tokens, generate & log metrics."""
        self.messages.append({"role": "user", "content": user_message})
        prompt_text = apply_chat_template_safe(
            self.tokenizer,
            self.messages,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_ids = encode_prompt_safe(self.tokenizer, prompt_text)

        common = longest_common_prefix_len(self._cached_token_ids, full_ids)
        if common < len(self._cached_token_ids):
            to_trim = len(self._cached_token_ids) - common
            for c in self.cache:
                if c is not None:
                    c.trim(to_trim)
            self._cached_token_ids = self._cached_token_ids[:common]

        delta_ids = full_ids[len(self._cached_token_ids) :]
        if not delta_ids:
            # Guard against degenerate empty delta by rolling back 1 token if possible.
            if self._cached_token_ids:
                for c in self.cache:
                    if c is not None:
                        c.trim(1)
                delta_ids = [self._cached_token_ids.pop()]

        result = generate_with_sparse_kv(
            self.model,
            self.tokenizer,
            delta_ids,
            self.config,
            max_tokens=max_tokens,
            cache=self.cache,
            stop_token_ids=self.stop_token_ids,
            history_ids_for_pld=full_ids,
            return_fed_tokens=True,
        )
        assert isinstance(result, tuple)
        stats, fed_tokens = result
        self._cached_token_ids.extend(fed_tokens)

        clean_reply = strip_thinking_block(stats.text)
        self.messages.append({"role": "assistant", "content": clean_reply})

        active_bytes, peak_bytes = get_mlx_memory_bytes()
        turn_idx = len(self.turn_logs) + 1
        record: dict[str, Any] = {
            "turn_idx": turn_idx,
            "delta_prompt_tokens": len(delta_ids),
            "generated_tokens": stats.generated_tokens,
            "logical_tokens": stats.logical_tokens_end,
            "physical_kv_tokens": stats.physical_kv_tokens_mean,
            "kv_mb": stats.end_kv_bytes / (1024.0 * 1024.0),
            "peak_kv_mb": stats.peak_kv_bytes / (1024.0 * 1024.0),
            "active_gb": active_bytes / (1024.0**3),
            "peak_gb": max(stats.peak_uma_mem_bytes, peak_bytes) / (1024.0**3),
            "prefill_s": stats.prefill_s,
            "decode_s": stats.decode_s,
            "prefill_tok_s": stats.prefill_tok_s,
            "decode_tok_s": stats.decode_tok_s,
            "eviction_events": stats.eviction_events,
            "assistant_text": clean_reply,
        }
        self.turn_logs.append(record)
        return record

    def close(self) -> None:
        """Release all KV cache buffers and reclaim UMA memory."""
        import mlx.core as mx

        self.cache = []
        self._cached_token_ids = []
        mx.clear_cache()

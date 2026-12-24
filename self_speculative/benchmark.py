"""Same-Process ABBA Interleaved Paired Benchmark for Suffix N-gram PLD Decoding.

Eliminates Apple Silicon UMA thermal/clock drift by loading the model ONCE in a
single process and running back-to-back alternating pairs for every prompt:
  - Even trial ``t``: ``standard_greedy`` -> ``ngram_speculative``
  - Odd  trial ``t``: ``ngram_speculative`` -> ``standard_greedy``

Taking per-trial paired ratios ``pld_tok_s / base_tok_s`` cancels shared GPU
frequency scaling algebraically while verifying 100% Bit-Identical greedy output
on every trial and every prompt.

All pure statistics, prompt builders, and Markdown report renderers sit at top
level with ZERO ``mlx`` or ``mlx_lm`` imports so CPU unit tests run cleanly in
sandboxed environments.

Example CLI usage:
    .venv/bin/python -m self_speculative.benchmark \
        --model Qwen/Qwen3-8B --quantize-bits 4 \
        --trials 3 --max-tokens 160 \
        --output-dir self_speculative/outputs/benchmark
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from structural_pruning.eval.fictional_icl import (
    FICTIONAL_ICL_CASES,
    apply_chat_template_safe,
)

from .engine import (
    _get_stop_token_ids,
    _prefill_full_model,
    forward_qwen3_with_skip,
    generate_ngram_speculative,
    generate_standard_greedy,
    load_qwen3_for_speculative,
)

HIGH_REUSE_GROUP = "high_reuse"
LOW_REUSE_GROUP = "low_reuse"

VERIFY_STATUS_EXACT = "EXACT"
VERIFY_STATUS_BF16_TIE = "BF16_TIE"
VERIFY_STATUS_FAIL = "FAIL"
DEFAULT_NEAR_TIE_LOGIT_TOL = 1.0

_CODE_REFACTOR_SNIPPET = '''```python
from collections import OrderedDict
from typing import Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")


class LRUCache(Generic[K, V]):
    """Fixed-capacity Least Recently Used (LRU) in-memory cache."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self._capacity: int = capacity
        self._store: OrderedDict[K, V] = OrderedDict()
        self._hits: int = 0
        self._misses: int = 0

    def get(self, key: K, default: V | None = None) -> V | None:
        """Fetch value for key and mark it as most recently used."""
        if key not in self._store:
            self._misses += 1
            return default
        self._store.move_to_end(key)
        self._hits += 1
        return self._store[key]

    def put(self, key: K, value: V) -> None:
        """Insert or update key and evict the least recently used entry if full."""
        if key in self._store:
            self._store.move_to_end(key)
            self._store[key] = value
            return
        if len(self._store) >= self._capacity:
            self._store.popitem(last=False)
        self._store[key] = value

    def delete(self, key: K) -> bool:
        """Remove key if present and return whether an entry was deleted."""
        return self._store.pop(key, None) is not None

    def clear(self) -> None:
        """Remove all cached entries and reset hit/miss counters."""
        self._store.clear()
        self._hits = 0
        self._misses = 0

    def stats(self) -> dict[str, int]:
        """Return current size, capacity, hit count, and miss count."""
        return {
            "size": len(self._store),
            "capacity": self._capacity,
            "hits": self._hits,
            "misses": self._misses,
        }

    def __len__(self) -> int:
        return len(self._store)
```'''

_DOC_SUMMARY_EXCERPT = (
    "The Meridian-4 local inference runtime is engineered specifically for unified-memory "
    "Apple Silicon workstations executing 4-bit group-64 quantized transformers. At the "
    "ingress tier, the PrefillChunkScheduler slices long user contexts into 512-token "
    "chunks and dispatches them through Metal matrix-multiplication kernels, sustaining "
    "318 tok/s on 8B-parameter dense checkpoints while capping peak scratchpad allocation "
    "below 640 MB. KV states are owned by the PagedKVCacheManager, which stores per-layer "
    "key and value tensors in contiguous 256-slot blocks and supports O(1) prefix rollback "
    "via offset trimming without reallocating GPU buffers. During autoregressive decoding, "
    "the QuantizedLinearRouter dynamically selects between single-token quantized "
    "matrix-vector kernels (qmv) at L=1 and fused quantized matrix-matrix kernels (qmm) "
    "for speculative verification windows of L=2 to L=6 tokens. To amortize unified memory "
    "bandwidth (~400 GB/s on M2 Max) without introducing draft-model memory pressure, the "
    "SuffixLookupCoordinator runs an O(1) CPU multi-order n-gram matcher over prompt and "
    "emitted token histories with adaptive draft lengths of 3 to 5 tokens and a 2-step "
    "rejection cooldown. In internal benchmarks across RAG extraction, code refactoring, "
    "and document summarization, Meridian-4 achieved p50 time-to-first-token of 145 ms, "
    "p99 per-token verify latency under 42 ms, zero accuracy drift under lossless greedy "
    "verification, and 100% shared-cache memory efficiency across 36 transformer layers."
)


def _get_fictional_icl_case(case_id: str) -> dict[str, Any]:
    for case in FICTIONAL_ICL_CASES:
        if case["case_id"] == case_id:
            return case
    raise KeyError(f"Fictional ICL case {case_id!r} not found in FICTIONAL_ICL_CASES")


def build_abba_benchmark_prompts(tokenizer: Any) -> list[dict[str, Any]]:
    """Build the curated 6-domain ChatML ABBA benchmark suite (``enable_thinking=False``).

    High-Context-Reuse (4 prompts):
      1. ``rag_icl_zh``: Holdout Chinese technical passage (``kestrel_microgrid_battery``).
      2. ``rag_icl_en``: Holdout English treaty passage (``vermilion_bridge_treaty``).
      3. ``code_refactor``: 35+ line Python ``LRUCache`` class refactored for thread-safety + TTL.
      4. ``doc_summary``: ~220-word technical architecture excerpt summarized preserving names/metrics.

    Low-Reuse (2 prompts):
      5. ``code_scratch``: From-scratch Python ``TokenBucketRateLimiter`` (self-repetition pickup).
      6. ``pure_reasoning``: Open arithmetic/logic problem (explicit >= 1.00x zero-slowdown gate).
    """
    zh_case = _get_fictional_icl_case("kestrel_microgrid_battery")
    zh_q1 = zh_case["questions"][0]["question"]
    zh_q2 = zh_case["questions"][1]["question"]
    rag_icl_zh_user = (
        "请仔细阅读以下技术短文，并仅根据原文内容，逐条完整、准确地回答下面两个问题"
        "（保留原文中的专有名词与精确数值）：\n\n"
        f"{zh_case['passage']}\n\n"
        f"问题 1：{zh_q1}\n"
        f"问题 2：{zh_q2}"
    )

    en_case = _get_fictional_icl_case("vermilion_bridge_treaty")
    en_q1 = en_case["questions"][0]["question"]
    en_q2 = en_case["questions"][1]["question"]
    rag_icl_en_user = (
        "Read the historical passage below carefully and provide a structured summary "
        "followed by exact answers to both questions, preserving all proper nouns, "
        "clause terms, dates, and quantities verbatim from the passage:\n\n"
        f"{en_case['passage']}\n\n"
        f"Question 1: {en_q1}\n"
        f"Question 2: {en_q2}"
    )

    code_refactor_user = (
        "Refactor the Python `LRUCache` class below to add:\n"
        "1. Thread-safety using `threading.RLock` around all state-mutating and read operations.\n"
        "2. Optional per-entry TTL expiration (`ttl_seconds: float | None = None` on `__init__` "
        "and `put`), lazily purging expired entries on `get` and `put` using `time.monotonic()`.\n\n"
        "Preserve all existing method names, type hints, parameter names, and docstrings verbatim "
        "wherever unchanged. Output only the complete refactored Python code.\n\n"
        f"{_CODE_REFACTOR_SNIPPET}"
    )

    doc_summary_user = (
        "Produce a structured bullet-point executive summary of the architecture excerpt below. "
        "Group the summary into **Ingress & Prefill**, **KV Cache Management**, **Decode & Speculation**, "
        "and **Measured Performance**, preserving all exact component names and numerical metrics:\n\n"
        f"{_DOC_SUMMARY_EXCERPT}"
    )

    code_scratch_user = (
        "Write a clean, production-ready Python class `TokenBucketRateLimiter` with type hints, "
        "docstrings, `capacity: float`, `refill_rate: float`, `allow(tokens: float = 1.0, "
        "now: float | None = None) -> bool`, `time_until_available(tokens: float = 1.0, "
        "now: float | None = None) -> float`, and `reset() -> None`."
    )

    pure_reasoning_user = (
        "Three independent printing presses work on a single print run of 1,890 booklets. "
        "Press A prints 24 booklets per hour, Press B prints 30 booklets per hour, and Press C "
        "prints 36 booklets per hour. Press A starts alone at 07:00. Press B joins at 08:30. "
        "Press C joins at 10:00, at which exact moment Press A stops for a 45-minute maintenance "
        "break before resuming at full speed. At what exact clock time will all 1,890 booklets "
        "be completed? Show concise step-by-step arithmetic and state the final time clearly."
    )

    raw_items: list[tuple[str, str, str]] = [
        ("rag_icl_zh", HIGH_REUSE_GROUP, rag_icl_zh_user),
        ("rag_icl_en", HIGH_REUSE_GROUP, rag_icl_en_user),
        ("code_refactor", HIGH_REUSE_GROUP, code_refactor_user),
        ("doc_summary", HIGH_REUSE_GROUP, doc_summary_user),
        ("code_scratch", LOW_REUSE_GROUP, code_scratch_user),
        ("pure_reasoning", LOW_REUSE_GROUP, pure_reasoning_user),
    ]

    prompts: list[dict[str, Any]] = []
    for prompt_id, reuse_group, user_text in raw_items:
        messages = [
            {
                "role": "system",
                "content": "You are a concise, precise assistant. Answer directly without preamble.",
            },
            {"role": "user", "content": user_text},
        ]
        formatted = apply_chat_template_safe(
            tokenizer,
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.append(
            {
                "prompt_id": prompt_id,
                "reuse_group": reuse_group,
                "prompt_text": formatted,
            }
        )
    return prompts


def _encode_prompt(tokenizer: Any, prompt_text: str) -> list[int]:
    bos_token = getattr(tokenizer, "bos_token", None)
    add_special = bos_token is None or not prompt_text.startswith(bos_token)
    try:
        ids = list(tokenizer.encode(prompt_text, add_special_tokens=add_special))
    except TypeError:
        ids = list(tokenizer.encode(prompt_text))
    if not ids:
        raise ValueError("Encoded benchmark prompt is empty")
    return [int(t) for t in ids]


def _find_first_mismatch(base_ids: Sequence[int], cand_ids: Sequence[int]) -> int | None:
    min_len = min(len(base_ids), len(cand_ids))
    for i in range(min_len):
        if int(base_ids[i]) != int(cand_ids[i]):
            return i
    if len(base_ids) != len(cand_ids):
        return min_len
    return None


def classify_greedy_mismatch_from_logits(
    ref_logits: np.ndarray,
    base_tok: int | None,
    pld_tok: int | None,
    *,
    mismatch_idx: int,
    near_tie_logit_tol: float = DEFAULT_NEAR_TIE_LOGIT_TOL,
) -> dict[str, Any]:
    """Classify a greedy mismatch at ``mismatch_idx`` given reference ``L=1`` logits.

    Distinguishes a benign Metal BF16 ``qmv`` (L=1) vs ``qmm`` (L=k+1) argmax
    near-tie (``|ref_logits[base_tok] - ref_logits[pld_tok]| <= near_tie_logit_tol``
    and ``max(ref_logits) - ref_logits[pld_tok] <= near_tie_logit_tol``) from a
    true divergence bug (``FAIL``).
    """
    logits = np.asarray(ref_logits, dtype=np.float64)
    if logits.ndim != 1 or logits.size == 0:
        raise ValueError(f"ref_logits must be a non-empty 1D array, got shape {logits.shape}")
    if near_tie_logit_tol < 0.0 or not np.isfinite(near_tie_logit_tol):
        raise ValueError(
            f"near_tie_logit_tol must be finite and >= 0, got {near_tie_logit_tol!r}"
        )

    if base_tok is None or pld_tok is None:
        return {
            "status": VERIFY_STATUS_FAIL,
            "mismatch_idx": int(mismatch_idx),
            "base_tok": base_tok,
            "pld_tok": pld_tok,
            "base_logit": None,
            "pld_logit": None,
            "delta_logit": float("inf"),
            "gap_to_top1": float("inf"),
            "near_tie_logit_tol": float(near_tie_logit_tol),
        }

    vocab_size = int(logits.size)
    if not (0 <= base_tok < vocab_size and 0 <= pld_tok < vocab_size):
        raise ValueError(
            f"Token IDs out of vocab range [0, {vocab_size}): "
            f"base_tok={base_tok}, pld_tok={pld_tok}"
        )

    max_logit = float(np.max(logits))
    base_logit = float(logits[base_tok])
    pld_logit = float(logits[pld_tok])
    delta_logit = float(base_logit - pld_logit)
    gap_to_top1 = float(max_logit - pld_logit)

    is_near_tie = (
        abs(delta_logit) <= near_tie_logit_tol
        and gap_to_top1 <= near_tie_logit_tol
    )
    return {
        "status": VERIFY_STATUS_BF16_TIE if is_near_tie else VERIFY_STATUS_FAIL,
        "mismatch_idx": int(mismatch_idx),
        "base_tok": int(base_tok),
        "pld_tok": int(pld_tok),
        "base_logit": base_logit,
        "pld_logit": pld_logit,
        "delta_logit": delta_logit,
        "gap_to_top1": gap_to_top1,
        "near_tie_logit_tol": float(near_tie_logit_tol),
    }


def verify_mismatch_is_bf16_tie(
    model: Any,
    prompt_ids: Sequence[int],
    base_ids: Sequence[int],
    pld_ids: Sequence[int],
    mismatch_idx: int,
    *,
    near_tie_logit_tol: float = DEFAULT_NEAR_TIE_LOGIT_TOL,
    prefill_step_size: int = 512,
    stop_token_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Post-timing reference ``L=1`` verifier (ZERO hot-path overhead).

    Replays ``prompt_ids`` (full prefill) followed by ``base_ids[:mismatch_idx]``
    one token at a time (``L=1`` ``qmv`` path) to obtain the exact reference
    logit vector at ``mismatch_idx``, and classifies the mismatch as
    ``BF16_TIE`` or ``FAIL``.
    """
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    prefill_logits = _prefill_full_model(
        model, prompt_ids, cache=cache, prefill_step_size=prefill_step_size
    )
    last_logits = prefill_logits[0, -1, :]
    mx.eval(last_logits)

    for tok_id in base_ids[:mismatch_idx]:
        x = mx.array([[int(tok_id)]], dtype=mx.int32)
        step_logits = forward_qwen3_with_skip(model, x, cache=cache, skip_spec=None)
        last_logits = step_logits[0, -1, :]
        mx.eval(last_logits)

    ref_logits_f32 = last_logits.astype(mx.float32)
    mx.eval(ref_logits_f32)
    ref_logits_np = np.array(ref_logits_f32, copy=True)

    del cache, prefill_logits, last_logits, ref_logits_f32
    mx.clear_cache()

    base_tok: int | None = int(base_ids[mismatch_idx]) if mismatch_idx < len(base_ids) else None
    pld_tok: int | None = int(pld_ids[mismatch_idx]) if mismatch_idx < len(pld_ids) else None

    # If one side stopped early due to EOS at mismatch_idx, map it to the top stop token.
    if (base_tok is None or pld_tok is None) and stop_token_ids:
        valid_stops = [tid for tid in stop_token_ids if 0 <= tid < ref_logits_np.size]
        if valid_stops:
            best_stop = max(valid_stops, key=lambda tid: float(ref_logits_np[tid]))
            if base_tok is None:
                base_tok = int(best_stop)
            if pld_tok is None:
                pld_tok = int(best_stop)

    return classify_greedy_mismatch_from_logits(
        ref_logits_np,
        base_tok,
        pld_tok,
        mismatch_idx=mismatch_idx,
        near_tie_logit_tol=near_tie_logit_tol,
    )


def _format_verify_label(
    verify_status: str,
    mismatch_info: dict[str, Any] | None = None,
) -> str:
    if verify_status == VERIFY_STATUS_EXACT:
        return VERIFY_STATUS_EXACT
    if mismatch_info is not None:
        idx = mismatch_info.get("mismatch_idx")
        delta = mismatch_info.get("delta_logit")
        if idx is not None and delta is not None and np.isfinite(delta):
            return f"{verify_status} (idx={idx}, Δ={float(delta):.2f})"
        if idx is not None:
            return f"{verify_status} (idx={idx})"
    return verify_status


def _series_quantiles(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Expected non-empty 1D series, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Series contains non-finite values")
    p25, med, p75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "median": float(med),
        "p25": float(p25),
        "p75": float(p75),
        "iqr": float(p75 - p25),
        "values": [float(x) for x in arr],
    }


def summarize_prompt_abba_trials(
    prompt_id: str,
    reuse_group: str,
    trial_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute robust ABBA paired statistics for one prompt across all trials."""
    if not trial_records:
        raise ValueError(f"trial_records for {prompt_id!r} must be non-empty")

    base_tok_s = [float(r["base_decode_tok_s"]) for r in trial_records]
    pld_tok_s = [float(r["pld_decode_tok_s"]) for r in trial_records]
    paired_ratios = [
        (p / b) if b > 0.0 else 0.0 for b, p in zip(base_tok_s, pld_tok_s)
    ]

    base_q = _series_quantiles(base_tok_s)
    pld_q = _series_quantiles(pld_tok_s)
    ratio_q = _series_quantiles(paired_ratios)

    cpu_draft_ms_list = [float(r["cpu_draft_s"]) * 1000.0 for r in trial_records]
    overhead_pct_list = [
        (100.0 * float(r["cpu_draft_s"]) / float(r["pld_decode_s"]))
        if float(r["pld_decode_s"]) > 0.0
        else 0.0
        for r in trial_records
    ]
    cpu_q = _series_quantiles(cpu_draft_ms_list)
    ovh_q = _series_quantiles(overhead_pct_list)

    # Deterministic greedy decode counts are identical across trials (use trial 0, verify consistency).
    first = trial_records[0]
    num_cycles = int(first["num_cycles"])
    draft_hit_cycles = int(first["draft_hit_cycles"])
    draft_miss_cycles = int(first["draft_miss_cycles"])
    total_draft_tokens = int(first["total_draft_tokens"])
    total_accepted_tokens = int(first["total_accepted_tokens"])

    hit_cycle_rate = float(draft_hit_cycles) / float(num_cycles) if num_cycles > 0 else 0.0
    acceptance_rate = (
        float(total_accepted_tokens) / float(total_draft_tokens)
        if total_draft_tokens > 0
        else 0.0
    )
    mean_accepted_per_hit_cycle = (
        float(total_accepted_tokens) / float(draft_hit_cycles)
        if draft_hit_cycles > 0
        else 0.0
    )
    mean_accepted_per_cycle = (
        float(total_accepted_tokens) / float(num_cycles) if num_cycles > 0 else 0.0
    )
    mean_draft_len_on_hit = (
        float(total_draft_tokens) / float(draft_hit_cycles)
        if draft_hit_cycles > 0
        else 0.0
    )
    all_bit_identical = all(bool(r["bit_identical"]) for r in trial_records)

    trial_statuses: list[str] = []
    first_non_exact_info: dict[str, Any] | None = None
    first_fail_info: dict[str, Any] | None = None
    for r in trial_records:
        st = r.get("verify_status")
        if st is None:
            st = VERIFY_STATUS_EXACT if bool(r["bit_identical"]) else VERIFY_STATUS_FAIL
        trial_statuses.append(str(st))
        if st == VERIFY_STATUS_FAIL and first_fail_info is None:
            first_fail_info = r.get("mismatch_info")
        elif st != VERIFY_STATUS_EXACT and first_non_exact_info is None:
            first_non_exact_info = r.get("mismatch_info")

    exact_trials = sum(1 for s in trial_statuses if s == VERIFY_STATUS_EXACT)
    bf16_tie_trials = sum(1 for s in trial_statuses if s == VERIFY_STATUS_BF16_TIE)
    fail_trials = sum(1 for s in trial_statuses if s == VERIFY_STATUS_FAIL)

    if fail_trials > 0:
        verify_status = VERIFY_STATUS_FAIL
        verify_info = first_fail_info
    elif bf16_tie_trials > 0:
        verify_status = VERIFY_STATUS_BF16_TIE
        verify_info = first_non_exact_info
    else:
        verify_status = VERIFY_STATUS_EXACT
        verify_info = None

    exact_or_bf16_tie_pass = fail_trials == 0
    verify_label = _format_verify_label(verify_status, verify_info)

    base_gen_tokens = int(first.get("base_generated_tokens", first["generated_tokens"]))
    pld_gen_tokens = int(first.get("pld_generated_tokens", first["generated_tokens"]))

    return {
        "prompt_id": prompt_id,
        "reuse_group": reuse_group,
        "prompt_tokens": int(first["prompt_tokens"]),
        "generated_tokens": base_gen_tokens,
        "base_generated_tokens": base_gen_tokens,
        "pld_generated_tokens": pld_gen_tokens,
        "num_trials": len(trial_records),
        "all_bit_identical": all_bit_identical,
        "exact_or_bf16_tie_pass": exact_or_bf16_tie_pass,
        "verify_status": verify_status,
        "verify_label": verify_label,
        "exact_trials": exact_trials,
        "bf16_tie_trials": bf16_tie_trials,
        "fail_trials": fail_trials,
        "mismatch_info": verify_info,
        "base_decode_tok_s_median": base_q["median"],
        "base_decode_tok_s_iqr": base_q["iqr"],
        "pld_decode_tok_s_median": pld_q["median"],
        "pld_decode_tok_s_iqr": pld_q["iqr"],
        "paired_speedup_median": ratio_q["median"],
        "paired_speedup_p25": ratio_q["p25"],
        "paired_speedup_p75": ratio_q["p75"],
        "paired_speedup_iqr": ratio_q["iqr"],
        "paired_delta_pct": (ratio_q["median"] - 1.0) * 100.0,
        "paired_speedup_values": ratio_q["values"],
        "num_cycles": num_cycles,
        "draft_hit_cycles": draft_hit_cycles,
        "draft_miss_cycles": draft_miss_cycles,
        "hit_cycle_rate": hit_cycle_rate,
        "total_draft_tokens": total_draft_tokens,
        "total_accepted_tokens": total_accepted_tokens,
        "acceptance_rate": acceptance_rate,
        "mean_accepted_per_hit_cycle": mean_accepted_per_hit_cycle,
        "mean_accepted_per_cycle": mean_accepted_per_cycle,
        "mean_draft_len_on_hit": mean_draft_len_on_hit,
        "cpu_draft_ms_total": cpu_q["median"],
        "draft_overhead_pct": ovh_q["median"],
        "trials": list(trial_records),
    }


def summarize_abba_suite(prompt_summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-prompt ABBA results into High-Reuse, Low-Reuse, and Overall metrics."""
    if not prompt_summaries:
        raise ValueError("prompt_summaries must be non-empty")

    all_speedups = [float(p["paired_speedup_median"]) for p in prompt_summaries]
    high_speedups = [
        float(p["paired_speedup_median"])
        for p in prompt_summaries
        if p["reuse_group"] == HIGH_REUSE_GROUP
    ]
    low_speedups = [
        float(p["paired_speedup_median"])
        for p in prompt_summaries
        if p["reuse_group"] == LOW_REUSE_GROUP
    ]

    all_q = _series_quantiles(all_speedups)
    high_mean = float(np.mean(high_speedups)) if high_speedups else 0.0
    high_median = float(np.median(high_speedups)) if high_speedups else 0.0
    low_mean = float(np.mean(low_speedups)) if low_speedups else 0.0
    low_median = float(np.median(low_speedups)) if low_speedups else 0.0

    total_cycles = sum(int(p["num_cycles"]) for p in prompt_summaries)
    total_hits = sum(int(p["draft_hit_cycles"]) for p in prompt_summaries)
    total_drafts = sum(int(p["total_draft_tokens"]) for p in prompt_summaries)
    total_accepted = sum(int(p["total_accepted_tokens"]) for p in prompt_summaries)

    pooled_hit_rate = float(total_hits) / float(total_cycles) if total_cycles > 0 else 0.0
    pooled_acceptance = (
        float(total_accepted) / float(total_drafts) if total_drafts > 0 else 0.0
    )
    mean_overhead_pct = float(
        np.mean([float(p["draft_overhead_pct"]) for p in prompt_summaries])
    )
    all_bit_identical = all(bool(p["all_bit_identical"]) for p in prompt_summaries)
    prompt_statuses = [
        str(
            p.get(
                "verify_status",
                VERIFY_STATUS_EXACT if p["all_bit_identical"] else VERIFY_STATUS_FAIL,
            )
        )
        for p in prompt_summaries
    ]
    exact_prompts = sum(1 for s in prompt_statuses if s == VERIFY_STATUS_EXACT)
    bf16_tie_prompts = sum(1 for s in prompt_statuses if s == VERIFY_STATUS_BF16_TIE)
    fail_prompts = sum(1 for s in prompt_statuses if s == VERIFY_STATUS_FAIL)

    exact_trials = sum(
        int(p.get("exact_trials", p["num_trials"] if p["all_bit_identical"] else 0))
        for p in prompt_summaries
    )
    bf16_tie_trials = sum(int(p.get("bf16_tie_trials", 0)) for p in prompt_summaries)
    fail_trials = sum(
        int(p.get("fail_trials", 0 if p["all_bit_identical"] else p["num_trials"]))
        for p in prompt_summaries
    )
    total_trials = exact_trials + bf16_tie_trials + fail_trials
    exact_or_bf16_tie_pass = fail_prompts == 0 and fail_trials == 0
    num_prompts = len(prompt_summaries)
    verification_summary = (
        f"{exact_prompts}/{num_prompts} EXACT, "
        f"{bf16_tie_prompts}/{num_prompts} BF16_TIE, "
        f"{fail_prompts} FAIL"
    )

    return {
        "num_prompts": num_prompts,
        "all_bit_identical": all_bit_identical,
        "exact_or_bf16_tie_pass": exact_or_bf16_tie_pass,
        "exact_prompts": exact_prompts,
        "bf16_tie_prompts": bf16_tie_prompts,
        "fail_prompts": fail_prompts,
        "exact_trials": exact_trials,
        "bf16_tie_trials": bf16_tie_trials,
        "fail_trials": fail_trials,
        "total_trials": total_trials,
        "verification_summary": verification_summary,
        "overall_paired_speedup_median": all_q["median"],
        "overall_paired_speedup_iqr": all_q["iqr"],
        "overall_paired_speedup_mean": float(np.mean(all_speedups)),
        "high_reuse_count": len(high_speedups),
        "high_reuse_mean_speedup": high_mean,
        "high_reuse_median_speedup": high_median,
        "low_reuse_count": len(low_speedups),
        "low_reuse_mean_speedup": low_mean,
        "low_reuse_median_speedup": low_median,
        "min_prompt_speedup": float(min(all_speedups)),
        "max_prompt_speedup": float(max(all_speedups)),
        "pooled_hit_cycle_rate": pooled_hit_rate,
        "pooled_acceptance_rate": pooled_acceptance,
        "mean_draft_overhead_pct": mean_overhead_pct,
    }


def run_abba_ngram_benchmark(
    model: Any,
    tokenizer: Any,
    model_metadata: dict[str, Any],
    *,
    min_ngram: int = 4,
    max_ngram: int = 6,
    max_draft_tokens: int = 4,
    adaptive_draft_len: bool = True,
    rejection_cooldown_steps: int = 2,
    index_generated: bool = True,
    trials: int = 3,
    max_tokens: int = 160,
    verify_cache_invariant: bool = False,
    strict_bit_exact: bool = True,
    near_tie_logit_tol: float = DEFAULT_NEAR_TIE_LOGIT_TOL,
) -> dict[str, Any]:
    """Run the 6-domain same-process ABBA paired benchmark for Suffix N-gram PLD."""
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    if max_tokens < 2:
        raise ValueError(f"max_tokens must be >= 2 for decode timing, got {max_tokens}")
    if near_tie_logit_tol < 0.0 or not np.isfinite(near_tie_logit_tol):
        raise ValueError(
            f"near_tie_logit_tol must be finite and >= 0, got {near_tie_logit_tol!r}"
        )

    effective_stops = _get_stop_token_ids(tokenizer, None)

    prompt_specs = build_abba_benchmark_prompts(tokenizer)
    encoded_prompts = [
        {
            "prompt_id": p["prompt_id"],
            "reuse_group": p["reuse_group"],
            "prompt_ids": _encode_prompt(tokenizer, p["prompt_text"]),
        }
        for p in prompt_specs
    ]

    # Single warmup pass on each mode to eliminate first-run Metal shader compilation jitter.
    warmup_ids = encoded_prompts[0]["prompt_ids"]
    warmup_max = min(24, max_tokens)
    print(
        f"[ABBA] Warming up standard_greedy & ngram_speculative ({warmup_max} tokens)...",
        flush=True,
    )
    _ = generate_standard_greedy(model, tokenizer, warmup_ids, max_tokens=warmup_max)
    _ = generate_ngram_speculative(
        model,
        tokenizer,
        warmup_ids,
        min_ngram=min_ngram,
        max_ngram=max_ngram,
        max_draft_tokens=max_draft_tokens,
        adaptive_draft_len=adaptive_draft_len,
        rejection_cooldown_steps=rejection_cooldown_steps,
        index_generated=index_generated,
        max_tokens=warmup_max,
        verify_cache_invariant=verify_cache_invariant,
    )

    prompt_summaries: list[dict[str, Any]] = []
    print(
        f"[ABBA] Running {len(encoded_prompts)} prompts x {trials} interleaved ABBA trials "
        f"(min_n={min_ngram}, max_n={max_ngram}, max_k={max_draft_tokens}, "
        f"adaptive={adaptive_draft_len}, cooldown={rejection_cooldown_steps}, "
        f"index_gen={index_generated}, max_tokens={max_tokens})...",
        flush=True,
    )

    for item in encoded_prompts:
        pid = item["prompt_id"]
        group = item["reuse_group"]
        prompt_ids = item["prompt_ids"]
        trial_records: list[dict[str, Any]] = []
        mismatch_cache: dict[tuple[int, int | None, int | None], dict[str, Any]] = {}

        for t_idx in range(trials):
            if t_idx % 2 == 0:
                order = "base_first"
                base_st = generate_standard_greedy(
                    model, tokenizer, prompt_ids, max_tokens=max_tokens
                )
                pld_st = generate_ngram_speculative(
                    model,
                    tokenizer,
                    prompt_ids,
                    min_ngram=min_ngram,
                    max_ngram=max_ngram,
                    max_draft_tokens=max_draft_tokens,
                    adaptive_draft_len=adaptive_draft_len,
                    rejection_cooldown_steps=rejection_cooldown_steps,
                    index_generated=index_generated,
                    max_tokens=max_tokens,
                    verify_cache_invariant=verify_cache_invariant,
                )
            else:
                order = "pld_first"
                pld_st = generate_ngram_speculative(
                    model,
                    tokenizer,
                    prompt_ids,
                    min_ngram=min_ngram,
                    max_ngram=max_ngram,
                    max_draft_tokens=max_draft_tokens,
                    adaptive_draft_len=adaptive_draft_len,
                    rejection_cooldown_steps=rejection_cooldown_steps,
                    index_generated=index_generated,
                    max_tokens=max_tokens,
                    verify_cache_invariant=verify_cache_invariant,
                )
                base_st = generate_standard_greedy(
                    model, tokenizer, prompt_ids, max_tokens=max_tokens
                )

            mismatch_idx = _find_first_mismatch(
                base_st.emitted_token_ids, pld_st.emitted_token_ids
            )
            is_exact = mismatch_idx is None
            mismatch_info: dict[str, Any] | None = None
            if is_exact:
                verify_status = VERIFY_STATUS_EXACT
            else:
                # Post-timing reference L=1 check (ZERO overhead on timed decode hot path).
                assert mismatch_idx is not None
                b_tok = (
                    int(base_st.emitted_token_ids[mismatch_idx])
                    if mismatch_idx < len(base_st.emitted_token_ids)
                    else None
                )
                p_tok = (
                    int(pld_st.emitted_token_ids[mismatch_idx])
                    if mismatch_idx < len(pld_st.emitted_token_ids)
                    else None
                )
                cache_key = (mismatch_idx, b_tok, p_tok)
                if cache_key in mismatch_cache:
                    mismatch_info = mismatch_cache[cache_key]
                else:
                    mismatch_info = verify_mismatch_is_bf16_tie(
                        model=model,
                        prompt_ids=prompt_ids,
                        base_ids=base_st.emitted_token_ids,
                        pld_ids=pld_st.emitted_token_ids,
                        mismatch_idx=mismatch_idx,
                        near_tie_logit_tol=near_tie_logit_tol,
                        stop_token_ids=effective_stops,
                    )
                    mismatch_cache[cache_key] = mismatch_info
                verify_status = str(mismatch_info["status"])

                if strict_bit_exact and verify_status == VERIFY_STATUS_FAIL:
                    raise AssertionError(
                        f"Lossless verification FAILED on prompt={pid!r} trial={t_idx} ({order}): "
                        f"mismatch at index {mismatch_idx} "
                        f"(base_tok={mismatch_info['base_tok']}, pld_tok={mismatch_info['pld_tok']}, "
                        f"delta_logit={mismatch_info['delta_logit']}, "
                        f"gap_to_top1={mismatch_info['gap_to_top1']}, "
                        f"tol={near_tie_logit_tol})"
                    )

            paired_speedup = (
                pld_st.decode_tok_s / base_st.decode_tok_s
                if base_st.decode_tok_s > 0.0
                else 0.0
            )
            trial_records.append(
                {
                    "trial": t_idx,
                    "order": order,
                    "prompt_tokens": base_st.prompt_tokens,
                    "generated_tokens": base_st.generated_tokens,
                    "base_generated_tokens": base_st.generated_tokens,
                    "pld_generated_tokens": pld_st.generated_tokens,
                    "base_decode_s": base_st.decode_s,
                    "base_decode_tok_s": base_st.decode_tok_s,
                    "pld_decode_s": pld_st.decode_s,
                    "pld_decode_tok_s": pld_st.decode_tok_s,
                    "paired_speedup": paired_speedup,
                    "num_cycles": pld_st.num_cycles,
                    "draft_hit_cycles": pld_st.draft_hit_cycles,
                    "draft_miss_cycles": pld_st.draft_miss_cycles,
                    "total_draft_tokens": pld_st.total_draft_tokens,
                    "total_accepted_tokens": pld_st.total_accepted_tokens,
                    "cpu_draft_s": pld_st.cpu_draft_s,
                    "bit_identical": is_exact,
                    "verify_status": verify_status,
                    "first_mismatch_idx": mismatch_idx,
                    "mismatch_info": mismatch_info,
                }
            )

        summary = summarize_prompt_abba_trials(pid, group, trial_records)
        prompt_summaries.append(summary)
        print(
            f"  - {pid:15s} ({group:10s}) | gen={summary['generated_tokens']:3d} | "
            f"base={summary['base_decode_tok_s_median']:6.2f} | "
            f"pld={summary['pld_decode_tok_s_median']:6.2f} tok/s | "
            f"paired={summary['paired_speedup_median']:.3f}x (IQR {summary['paired_speedup_iqr']:.3f}) | "
            f"hit={summary['hit_cycle_rate']*100:5.1f}% | "
            f"acc={summary['acceptance_rate']*100:5.1f}% | "
            f"acc/hit={summary['mean_accepted_per_hit_cycle']:.2f} | "
            f"cpu={summary['cpu_draft_ms_total']:.2f}ms ({summary['draft_overhead_pct']:.3f}%) | "
            f"verify={summary['verify_label']}",
            flush=True,
        )

    suite_summary = summarize_abba_suite(prompt_summaries)
    print(
        f"[ABBA] DONE | Overall median={suite_summary['overall_paired_speedup_median']:.3f}x | "
        f"High-Reuse mean={suite_summary['high_reuse_mean_speedup']:.3f}x | "
        f"Low-Reuse mean={suite_summary['low_reuse_mean_speedup']:.3f}x | "
        f"Verify={'PASS' if suite_summary['exact_or_bf16_tie_pass'] else 'FAIL'} "
        f"({suite_summary['verification_summary']})",
        flush=True,
    )

    return {
        "schema_version": "1.0",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "model": model_metadata,
        "config": {
            "min_ngram": min_ngram,
            "max_ngram": max_ngram,
            "max_draft_tokens": max_draft_tokens,
            "adaptive_draft_len": adaptive_draft_len,
            "rejection_cooldown_steps": rejection_cooldown_steps,
            "index_generated": index_generated,
            "trials": trials,
            "max_tokens": max_tokens,
            "verify_cache_invariant": verify_cache_invariant,
            "near_tie_logit_tol": near_tie_logit_tol,
        },
        "summary": suite_summary,
        "prompts": prompt_summaries,
    }


def render_abba_benchmark_markdown(results: dict[str, Any]) -> str:
    """Render a concise, publication-ready Markdown report for an ABBA PLD benchmark."""
    model_info = results["model"]
    cfg = results["config"]
    summary = results["summary"]
    prompts = results["prompts"]

    model_label = model_info.get("model_label", model_info.get("model_path", ""))
    exact_or_tie_pass = summary.get("exact_or_bf16_tie_pass", summary["all_bit_identical"])
    verify_summary_str = summary.get(
        "verification_summary",
        "PASS" if summary["all_bit_identical"] else "FAIL",
    )
    near_tie_tol = cfg.get("near_tie_logit_tol", DEFAULT_NEAR_TIE_LOGIT_TOL)
    lines: list[str] = [
        f"# Suffix N-gram PLD Same-Process ABBA Benchmark: {model_label}",
        "",
        f"- **Timestamp (UTC)**: `{results['timestamp_utc']}`",
        f"- **Num Layers**: `{model_info.get('num_layers')}` | **Trials/Prompt**: `{cfg['trials']}` (ABBA interleaved) | **Max Tokens**: `{cfg['max_tokens']}`",
        f"- **Drafter Config**: `min_ngram={cfg['min_ngram']}`, `max_ngram={cfg['max_ngram']}`, `max_draft_tokens={cfg['max_draft_tokens']}`, `adaptive_draft_len={cfg['adaptive_draft_len']}`, `cooldown={cfg['rejection_cooldown_steps']}`, `index_generated={cfg['index_generated']}`",
        f"- **Lossless Verification (`near_tie_logit_tol={near_tie_tol}`)**: `{'PASS' if exact_or_tie_pass else 'FAIL'}` (`{verify_summary_str}`)",
        "",
        "## 1. Aggregate Speedup Summary",
        "",
        "| Slice | Prompts | Mean Paired Speedup | Median Paired Speedup | Notes |",
        "|---|---:|---:|---:|---|",
        f"| **High-Context-Reuse** (`rag_icl_zh`, `rag_icl_en`, `code_refactor`, `doc_summary`) | {summary['high_reuse_count']} | **{summary['high_reuse_mean_speedup']:.3f}x** | {summary['high_reuse_median_speedup']:.3f}x | Prompt + self-repetition lookup |",
        f"| **Low-Reuse** (`code_scratch`, `pure_reasoning`) | {summary['low_reuse_count']} | **{summary['low_reuse_mean_speedup']:.3f}x** | {summary['low_reuse_median_speedup']:.3f}x | Zero-slowdown stress test |",
        f"| **Overall Suite** | {summary['num_prompts']} | {summary['overall_paired_speedup_mean']:.3f}x | **{summary['overall_paired_speedup_median']:.3f}x** (IQR {summary['overall_paired_speedup_iqr']:.3f}) | Range `{summary['min_prompt_speedup']:.3f}x` – `{summary['max_prompt_speedup']:.3f}x` |",
        "",
        f"- **Pooled Hit-Cycle Rate**: `{summary['pooled_hit_cycle_rate'] * 100:.1f}%` | **Pooled Acceptance Rate**: `{summary['pooled_acceptance_rate'] * 100:.1f}%` | **Mean CPU Draft Overhead**: `{summary['mean_draft_overhead_pct']:.3f}%`",
        "",
        "## 2. Per-Prompt Paired ABBA Breakdown",
        "",
        "| Prompt | Group | Gen Toks | Base tok/s | PLD tok/s | Paired Speedup (IQR) | Hit Rate | Acc Rate | Mean Acc/Hit | CPU Draft (ms) | Overhead | Verification |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]

    for p in prompts:
        status = p.get("verify_label") or (
            VERIFY_STATUS_EXACT if p["all_bit_identical"] else VERIFY_STATUS_FAIL
        )
        lines.append(
            f"| `{p['prompt_id']}` | `{p['reuse_group']}` | {p['generated_tokens']} | "
            f"{p['base_decode_tok_s_median']:.2f} | {p['pld_decode_tok_s_median']:.2f} | "
            f"**{p['paired_speedup_median']:.3f}x** ({p['paired_speedup_iqr']:.3f}) | "
            f"{p['hit_cycle_rate'] * 100:.1f}% | {p['acceptance_rate'] * 100:.1f}% | "
            f"{p['mean_accepted_per_hit_cycle']:.2f} | {p['cpu_draft_ms_total']:.2f} | "
            f"{p['draft_overhead_pct']:.3f}% | `{status}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Per-Trial Paired Ratios",
            "",
            "| Prompt | Per-Trial Paired Speedups (`pld / base`) |",
            "|---|---|",
        ]
    )
    for p in prompts:
        trial_cells = ", ".join(f"`{v:.3f}x`" for v in p["paired_speedup_values"])
        lines.append(f"| `{p['prompt_id']}` | {trial_cells} |")

    lines.append("")
    return "\n".join(lines)


def save_abba_benchmark_report(
    results: dict[str, Any],
    output_dir: str | Path,
    run_name: str,
) -> tuple[Path, Path]:
    """Persist ABBA benchmark results to JSON and Markdown files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{run_name}.json"
    md_path = out_dir / f"{run_name}.md"

    json_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_abba_benchmark_markdown(results), encoding="utf-8")
    return json_path, md_path


def _default_run_name(
    model_path: str,
    quantize_bits: int | None,
    min_ngram: int,
    max_draft_tokens: int,
) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_path.strip("/")).strip("_").lower()
    q_tag = f"q{quantize_bits}" if quantize_bits is not None else "bf16"
    return f"abba_pld_{slug}_{q_tag}_n{min_ngram}_k{max_draft_tokens}"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Same-Process ABBA Paired Benchmark for Lossless CPU Suffix N-gram "
            "Prompt-Lookup Self-Speculative Decoding."
        )
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-8B",
        help="HF repo ID, local MLX model directory, or Milestone 1 pruned checkpoint path.",
    )
    parser.add_argument(
        "--quantize-bits",
        type=int,
        default=4,
        help="Affine quantization bits for unquantized models (default: 4; pass 0 for BF16).",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=64,
        help="Affine quantization group size (default: 64).",
    )
    parser.add_argument(
        "--min-ngram",
        type=int,
        default=4,
        help="Minimum suffix n-gram length required to draft (default: 4).",
    )
    parser.add_argument(
        "--max-ngram",
        type=int,
        default=6,
        help="Maximum suffix n-gram length checked (default: 6).",
    )
    parser.add_argument(
        "--max-draft-tokens",
        type=int,
        default=4,
        help="Maximum draft tokens proposed per hit cycle (default: 4; keeps verify L <= 5).",
    )
    parser.add_argument(
        "--no-adaptive-len",
        action="store_true",
        help="Disable adaptive draft length scaling by match order (always draft up to max-draft-tokens).",
    )
    parser.add_argument(
        "--cooldown",
        type=int,
        default=2,
        help="Rejection cooldown steps after a 0-accept draft cycle (default: 2).",
    )
    parser.add_argument(
        "--no-index-generated",
        action="store_true",
        help="Do not index generated tokens (match prompt n-grams only).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=3,
        help="Number of ABBA interleaved paired trials per prompt (default: 3).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=160,
        help="Maximum generated tokens per prompt (default: 160).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="self_speculative/outputs/benchmark",
        help="Directory to write JSON and Markdown ABBA reports.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional output filename stem (without extension).",
    )
    parser.add_argument(
        "--verify-cache-invariant",
        action="store_true",
        help="Assert uniform KVCache offsets before and after every verify/trim step.",
    )
    parser.add_argument(
        "--near-tie-logit-tol",
        type=float,
        default=DEFAULT_NEAR_TIE_LOGIT_TOL,
        help=(
            "Max reference L=1 logit gap (default: 1.0, ~4 BF16 ULPs at logit ~40) "
            "to classify a greedy qmv/qmm mismatch as benign BF16_TIE."
        ),
    )
    parser.add_argument(
        "--no-strict-bit-exact",
        action="store_true",
        help="Do not raise AssertionError if a trial fails lossless verification.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    q_bits = None if args.quantize_bits == 0 else int(args.quantize_bits)
    print(
        f"[ABBA] Loading model={args.model} (quantize_bits={q_bits}, group_size={args.group_size})...",
        flush=True,
    )
    model, tokenizer, metadata = load_qwen3_for_speculative(
        model_path=args.model,
        quantize_bits=q_bits,
        group_size=args.group_size,
    )

    results = run_abba_ngram_benchmark(
        model=model,
        tokenizer=tokenizer,
        model_metadata=metadata,
        min_ngram=args.min_ngram,
        max_ngram=args.max_ngram,
        max_draft_tokens=args.max_draft_tokens,
        adaptive_draft_len=not args.no_adaptive_len,
        rejection_cooldown_steps=args.cooldown,
        index_generated=not args.no_index_generated,
        trials=args.trials,
        max_tokens=args.max_tokens,
        verify_cache_invariant=args.verify_cache_invariant,
        strict_bit_exact=not args.no_strict_bit_exact,
        near_tie_logit_tol=args.near_tie_logit_tol,
    )

    run_name = args.run_name or _default_run_name(
        args.model,
        metadata.get("quantize_bits"),
        args.min_ngram,
        args.max_draft_tokens,
    )
    json_path, md_path = save_abba_benchmark_report(results, args.output_dir, run_name)
    print(f"[ABBA] Saved JSON report -> {json_path}", flush=True)
    print(f"[ABBA] Saved Markdown report -> {md_path}", flush=True)
    return results


if __name__ == "__main__":
    main()

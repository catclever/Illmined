"""Strict Long-Context Evaluation Suite for Dynamic KV Cache Sparsity (`kv_sparsity`).

Implements three rigorous, contamination-proof evaluation suites:
  1. **Suite 1 — Fictional Needle-in-a-Haystack (8K / 16K / 32K)**:
     Deterministic long haystacks from ``wikitext_test.txt`` embedded with purely
     fictional passages from ``structural_pruning.eval.fictional_icl`` at depths
     ``0.10 / 0.30 / 0.50 / 0.70 / 0.90``. Compares Full KV vs Uniform vs
     PyramidKV (Mode 1 ``post_prefill`` and Mode 2 ``chunked_streaming``).
  2. **Suite 2 — Multi-Turn Long Conversation Stress (16–24 turns, 12K–24K tok)**:
     Implants fictional facts in Turns 1–3, interleaves long distractor turns
     to drive cumulative context to 12K–24K tokens, and quizzes early fictional
     facts in the final turns while tracking per-turn VRAM/KV/speed trajectories.
  3. **Suite 3 — Long-Context ABBA Paired Speed, Memory & PPL (8K / 16K / 32K)**:
     Same-process ABBA thermal-drift-cancelled speed & UMA memory comparisons
     (reusing ``summarize_paired_trials_np``) plus long-context continuation
     perplexity delta (Full KV vs Sparse KV, with optional ``+ PLD``).

All pure-Python / pure-NumPy data builders, depth placement, recall scoring,
and Markdown renderers sit at module top level with ZERO MLX imports so they
are fully unit-testable in CPU-only / sandboxed environments.

Example CLI usage:
    .venv/bin/python -m kv_sparsity.eval_long_context \\
        --model Qwen/Qwen3-8B --quantize-bits 4 \\
        --suite all --lengths 8192,16384 --keep-ratios 0.25,0.20 \\
        --output kv_sparsity/outputs/qwen3_8b_eval.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from structural_pruning.eval.fictional_icl import (
    FICTIONAL_ICL_CASES,
    apply_chat_template_safe,
    score_fictional_answer,
    strip_thinking_block,
)
from structural_pruning.eval.paired_speed import summarize_paired_trials_np

from .engine import (
    KVSparsityConfig,
    MultiTurnSparseSession,
    cache_nbytes,
    cache_peak_nbytes,
    encode_prompt_safe,
    generate_with_sparse_kv,
    get_mlx_memory_bytes,
    make_sparse_cache,
    prefill_and_evict,
)

DEFAULT_CORPUS_PATH = (
    Path(__file__).resolve().parent.parent
    / "dynamic_sparsity"
    / "benchmark"
    / "data"
    / "wikitext_test.txt"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

DEFAULT_NIAH_CASE_IDS: tuple[str, ...] = (
    "zeta_crystal_plague",
    "korsan_amber_tablet",
    "abyssal_glimmer_squid",
    "kestrel_microgrid_battery",
)
DEFAULT_MULTITURN_CASE_IDS: tuple[str, ...] = (
    "zeta_crystal_plague",
    "korsan_amber_tablet",
    "kestrel_microgrid_battery",
)
DEFAULT_DEPTHS: tuple[float, ...] = (0.10, 0.30, 0.50, 0.70, 0.90)

_FALLBACK_HAYSTACK_PARAGRAPHS: tuple[str, ...] = (
    (
        "The municipal archive catalogued regional weather tables, shipping manifests, "
        "railway timetables, and agricultural rainfall averages compiled across northern "
        "provinces between 1952 and 1978. Clerks indexed each ledger by parish code and "
        "stored duplicate microfilm reels in dry limestone cellars."
    ),
    (
        "Engineering handbooks from the mid-twentieth century describe standard tolerances "
        "for cast-iron water mains, concrete bridge piers, brick masonry arches, and "
        "gravitational drainage canals designed for seasonal snowmelt discharge."
    ),
    (
        "Botanical field surveys recorded elevation ranges for alpine mosses, coastal "
        "sedges, valley willows, and limestone ferns along river terraces, noting soil "
        "acidity, mean summer sunlight, and autumn frost dates."
    ),
)


def get_fictional_cases_by_id(
    case_ids: Sequence[str] = DEFAULT_NIAH_CASE_IDS,
) -> list[dict[str, Any]]:
    by_id = {c["case_id"]: c for c in FICTIONAL_ICL_CASES}
    selected: list[dict[str, Any]] = []
    for cid in case_ids:
        if cid not in by_id:
            raise KeyError(f"Unknown fictional ICL case_id {cid!r}; available={sorted(by_id)}")
        selected.append(by_id[cid])
    return selected


def load_haystack_corpus(corpus_path: Path | str | None = None) -> str:
    """Load clean paragraph text from ``wikitext_test.txt`` (with deterministic fallback)."""
    path = Path(corpus_path) if corpus_path is not None else DEFAULT_CORPUS_PATH
    if path.is_file():
        raw = path.read_text(encoding="utf-8", errors="ignore")
        lines = [
            ln.strip()
            for ln in raw.splitlines()
            if ln.strip() and not ln.strip().startswith("=")
        ]
        if lines:
            return "\n\n".join(lines)
    return "\n\n".join(_FALLBACK_HAYSTACK_PARAGRAPHS * 200)


def encode_corpus_tokens_chunked(
    tokenizer: Any,
    corpus_text: str,
    *,
    max_tokens_needed: int | None = None,
    char_chunk_size: int = 16384,
) -> list[int]:
    """Encode a large haystack corpus in safe character chunks without max-length warnings.

    HuggingFace tokenizers emit ``Token indices sequence length is longer than
    the specified maximum sequence length`` when encoding a multi-hundred-KB
    corpus in a single call. Chunking at ``char_chunk_size`` (~3.5K–4.5K tokens
    per slice) avoids warnings and stops early once ``max_tokens_needed`` tokens
    have been collected.
    """
    if char_chunk_size < 1:
        raise ValueError(f"char_chunk_size must be >= 1, got {char_chunk_size}")
    if max_tokens_needed is not None and max_tokens_needed <= 0:
        return []

    tokens: list[int] = []
    n_chars = len(corpus_text)
    pos = 0
    while pos < n_chars:
        piece = corpus_text[pos : pos + char_chunk_size]
        pos += char_chunk_size
        try:
            chunk_ids = tokenizer.encode(piece, add_special_tokens=False)
        except TypeError:
            chunk_ids = tokenizer.encode(piece)
        tokens.extend(int(t) for t in chunk_ids)
        if max_tokens_needed is not None and len(tokens) >= max_tokens_needed:
            return tokens[:max_tokens_needed]
    return tokens


def insert_needle_at_depth_tokens(
    haystack_tokens: Sequence[int],
    needle_tokens: Sequence[int],
    target_body_len: int,
    depth: float,
) -> tuple[list[int], dict[str, Any]]:
    """Insert ``needle_tokens`` into a repeated haystack at exact fractional ``depth``.

    Pure-Python deterministic helper enabling exact token-position control and
    CPU unit testing of depth geometry.
    """
    if not (0.0 <= depth <= 1.0):
        raise ValueError(f"depth must be in [0.0, 1.0], got {depth}")
    if target_body_len < len(needle_tokens):
        raise ValueError(
            f"target_body_len ({target_body_len}) must be >= len(needle_tokens) ({len(needle_tokens)})"
        )
    if not haystack_tokens and target_body_len > len(needle_tokens):
        raise ValueError("haystack_tokens must be non-empty when filler is required")

    n_needle = len(needle_tokens)
    filler_needed = target_body_len - n_needle
    before_len = int(round(filler_needed * float(depth)))
    before_len = max(0, min(filler_needed, before_len))
    after_len = filler_needed - before_len

    # Tile haystack deterministically to supply enough filler tokens.
    if filler_needed > 0:
        base = list(haystack_tokens)
        repeats = (filler_needed + len(base) - 1) // len(base)
        tiled = (base * repeats)[:filler_needed]
        prefix_filler = tiled[:before_len]
        suffix_filler = tiled[before_len : before_len + after_len]
    else:
        prefix_filler = []
        suffix_filler = []

    combined = [*prefix_filler, *[int(t) for t in needle_tokens], *suffix_filler]
    actual_start = len(prefix_filler)
    actual_center_depth = (
        (actual_start + 0.5 * n_needle) / float(len(combined))
        if len(combined) > 0
        else 0.0
    )
    actual_start_depth = (
        actual_start / float(filler_needed) if filler_needed > 0 else 0.0
    )
    meta = {
        "target_body_len": int(target_body_len),
        "actual_body_len": len(combined),
        "needle_len": n_needle,
        "needle_start_idx": actual_start,
        "needle_end_idx": actual_start + n_needle,
        "requested_depth": float(depth),
        "actual_start_depth": actual_start_depth,
        "actual_center_depth": actual_center_depth,
    }
    return combined, meta


def build_needle_haystack_prompt(
    tokenizer: Any,
    corpus_tokens: Sequence[int],
    case: dict[str, Any],
    question_item: dict[str, Any],
    target_total_tokens: int,
    depth: float,
) -> tuple[list[int], dict[str, Any]]:
    """Build a chat-templated Needle-in-a-Haystack prompt of ~``target_total_tokens``."""
    is_zh = str(case.get("language", "en")).lower().startswith("zh")
    needle_block = (
        f"\n\n【重要归档记录 / ARCHIVE RECORD】\n{case['passage']}\n【记录结束】\n\n"
        if is_zh
        else f"\n\n[ARCHIVE RECORD]\n{case['passage']}\n[END RECORD]\n\n"
    )
    question_text = str(question_item["question"])

    if is_zh:
        system_msg = (
            "你是一个精准的长文档阅读理解助手。用户会提供一段包含大量背景材料与一条"
            "特定归档记录的长文本。请仅根据归档记录中的原文内容直接、简明地回答末尾的问题，"
            "务必保留准确的专有名词和数字，不要编造内容。"
        )
        prefix_instr = "以下是长文档背景材料与穿插其中的特定归档记录：\n\n"
        suffix_instr = f"\n\n请严格依据上述归档记录回答以下问题：\n{question_text}"
    else:
        system_msg = (
            "You are a precise long-context reading-comprehension assistant. The user will "
            "provide a long document containing background text and one embedded archive record. "
            "Answer the final question concisely using ONLY exact proper nouns and numbers from "
            "the embedded archive record."
        )
        prefix_instr = "Below is a long background document containing an embedded archive record:\n\n"
        suffix_instr = f"\n\nBased strictly on the embedded archive record above, answer:\n{question_text}"

    # Measure template + instruction overhead using empty body placeholder.
    skeleton = apply_chat_template_safe(
        tokenizer,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prefix_instr + suffix_instr},
        ],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    overhead_tokens = len(encode_prompt_safe(tokenizer, skeleton))
    needle_tokens = tokenizer.encode(needle_block, add_special_tokens=False)
    target_body_len = max(len(needle_tokens) + 32, int(target_total_tokens) - overhead_tokens)

    body_tokens, depth_meta = insert_needle_at_depth_tokens(
        corpus_tokens,
        needle_tokens,
        target_body_len=target_body_len,
        depth=depth,
    )
    body_text = tokenizer.decode(body_tokens, skip_special_tokens=True)

    full_prompt = apply_chat_template_safe(
        tokenizer,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prefix_instr + body_text + suffix_instr},
        ],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = encode_prompt_safe(tokenizer, full_prompt)
    depth_meta["prompt_tokens"] = len(prompt_ids)
    depth_meta["target_total_tokens"] = int(target_total_tokens)
    return prompt_ids, depth_meta


def build_multiturn_stress_script(
    corpus_text: str,
    *,
    num_turns: int = 16,
    distractor_chars_per_turn: int = 3200,
    case_ids: Sequence[str] = DEFAULT_MULTITURN_CASE_IDS,
) -> dict[str, Any]:
    """Build a deterministic multi-turn conversation script (implant -> distract -> recall).

    Turns 1..K implant pure-fictional cases from ``FICTIONAL_ICL_CASES``.
    Middle turns feed long background reading excerpts from ``corpus_text`` to
    grow cumulative context to 12K–24K+ tokens.
    Final K turns quiz the early implanted fictional facts and carry exact
    ``required_fact_groups`` for deterministic recall grading.
    """
    cases = get_fictional_cases_by_id(case_ids)
    n_cases = len(cases)
    min_turns = 2 * n_cases + 1
    if num_turns < min_turns:
        raise ValueError(f"num_turns ({num_turns}) must be >= {min_turns} for {n_cases} cases")

    n_distractors = num_turns - 2 * n_cases
    corpus_len = max(len(corpus_text), 1)
    turns: list[dict[str, Any]] = []

    # Phase 1: Implant fictional facts in Turns 1..n_cases.
    for idx, case in enumerate(cases, start=1):
        is_zh = str(case.get("language", "en")).lower().startswith("zh")
        if is_zh:
            msg = (
                f"请牢记以下第 {idx} 份虚构档案（后续对话结束前我会考你里面的准确专有名词与数字）。"
                f"现在只需简短回复“已记住档案 {idx}”。\n\n{case['passage']}"
            )
        else:
            msg = (
                f"Please remember fictional Archive #{idx} below (I will quiz you on its exact "
                f"proper nouns and numbers later in this conversation). For now, reply briefly "
                f"with 'Noted Archive #{idx}'.\n\n{case['passage']}"
            )
        turns.append(
            {
                "phase": "implant",
                "case_id": case["case_id"],
                "user_message": msg,
                "max_tokens": 24,
            }
        )

    # Phase 2: Long distractor turns pushing logical context to 12K-24K+.
    for d_idx in range(n_distractors):
        start = (d_idx * distractor_chars_per_turn) % corpus_len
        chunk = (corpus_text[start:] + "\n\n" + corpus_text)[:distractor_chars_per_turn]
        msg = (
            f"Background Reading Excerpt #{d_idx + 1} (for context tracking; summarize its "
            f"main topic in ONE short sentence):\n\n{chunk}"
        )
        turns.append(
            {
                "phase": "distractor",
                "distractor_idx": d_idx + 1,
                "user_message": msg,
                "max_tokens": 36,
            }
        )

    # Phase 3: Final recall quiz turns checking early Turn 1..n_cases facts.
    for idx, case in enumerate(cases, start=1):
        q_item = case["questions"][0]
        is_zh = str(case.get("language", "en")).lower().startswith("zh")
        if is_zh:
            msg = (
                f"回到对话开头我发给你的第 {idx} 份虚构档案，请直接、准确地回答："
                f"{q_item['question']}"
            )
        else:
            msg = (
                f"Going back to Fictional Archive #{idx} from the start of our conversation, "
                f"answer directly and concisely: {q_item['question']}"
            )
        turns.append(
            {
                "phase": "recall",
                "case_id": case["case_id"],
                "question_id": q_item["question_id"],
                "required_fact_groups": q_item["required_fact_groups"],
                "user_message": msg,
                "max_tokens": 96,
            }
        )

    return {
        "system_prompt": (
            "You are a careful long-conversation assistant. Remember all fictional archives "
            "introduced early in the conversation and answer recall questions using exact "
            "proper nouns and numbers from those archives."
        ),
        "num_turns": len(turns),
        "num_implant_turns": n_cases,
        "num_distractor_turns": n_distractors,
        "num_recall_turns": n_cases,
        "turns": turns,
    }


def summarize_niah_results_np(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate NIAH records by strategy, context length, and needle depth."""
    if not records:
        return {"overall_fact_recall": 0.0, "overall_exact_pass": 0.0, "by_depth": {}}

    recalls = np.array([float(r["fact_recall"]) for r in records], dtype=np.float64)
    passes = np.array([1.0 if r["exact_pass"] else 0.0 for r in records], dtype=np.float64)
    kv_res = np.array([float(r["resident_kv_mb"]) for r in records], dtype=np.float64)
    kv_peak = np.array([float(r["peak_kv_mb"]) for r in records], dtype=np.float64)
    active_gb = np.array([float(r["post_evict_active_gb"]) for r in records], dtype=np.float64)
    peak_gb = np.array([float(r["peak_uma_gb"]) for r in records], dtype=np.float64)
    pre_tps = np.array([float(r["prefill_tok_s"]) for r in records], dtype=np.float64)
    dec_tps = np.array([float(r["decode_tok_s"]) for r in records], dtype=np.float64)

    depths = sorted({round(float(r["depth"]), 4) for r in records})
    by_depth: dict[str, dict[str, float]] = {}
    for d in depths:
        sub = [r for r in records if round(float(r["depth"]), 4) == d]
        by_depth[f"{d:.2f}"] = {
            "count": len(sub),
            "fact_recall": float(np.mean([float(x["fact_recall"]) for x in sub])),
            "exact_pass": float(np.mean([1.0 if x["exact_pass"] else 0.0 for x in sub])),
        }

    return {
        "count": len(records),
        "overall_fact_recall": float(np.mean(recalls)),
        "overall_exact_pass": float(np.mean(passes)),
        "mean_resident_kv_mb": float(np.mean(kv_res)),
        "mean_peak_kv_mb": float(np.mean(kv_peak)),
        "mean_post_evict_active_gb": float(np.mean(active_gb)),
        "mean_peak_uma_gb": float(np.mean(peak_gb)),
        "median_prefill_tok_s": float(np.median(pre_tps)),
        "median_decode_tok_s": float(np.median(dec_tps)),
        "by_depth": by_depth,
    }


def render_eval_markdown(report: dict[str, Any]) -> str:
    """Render a comprehensive Markdown summary across all executed evaluation suites."""
    lines: list[str] = [
        "# Illmined Dynamic KV Cache Sparsity (`kv_sparsity`) Long-Context Report",
        "",
        f"- **Timestamp (UTC)**: `{report.get('timestamp_utc', 'n/a')}`",
        f"- **Model**: `{report.get('model_label', report.get('model_path', 'n/a'))}`",
        f"- **Suites**: `{', '.join(report.get('suites', []))}`",
        "",
    ]

    # Suite 1: Fictional NIAH
    niah = report.get("suite_niah")
    if niah and niah.get("summaries"):
        lines.extend(
            [
                "## Suite 1: Fictional Needle-in-a-Haystack (Contamination-Proof)",
                "",
                "| Context | Strategy | Recall | Exact | Peak KV (MB) | Resident KV (MB) | Active (GB) | Peak UMA (GB) | Prefill (tok/s) | Decode (tok/s) |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in niah["summaries"]:
            s = row["summary"]
            lines.append(
                f"| {row['context_len']} | `{row['strategy']}` "
                f"| {s['overall_fact_recall'] * 100.0:.1f}% "
                f"| {s['overall_exact_pass'] * 100.0:.1f}% "
                f"| {s['mean_peak_kv_mb']:.1f} "
                f"| {s['mean_resident_kv_mb']:.1f} "
                f"| {s['mean_post_evict_active_gb']:.2f} "
                f"| {s['mean_peak_uma_gb']:.2f} "
                f"| {s['median_prefill_tok_s']:.1f} "
                f"| {s['median_decode_tok_s']:.1f} |"
            )
        lines.append("")

        # Per-depth breakdown
        depths_set = sorted(
            {d for row in niah["summaries"] for d in row["summary"].get("by_depth", {}).keys()}
        )
        if depths_set:
            header = "| Context | Strategy | " + " | ".join(f"Depth {d}" for d in depths_set) + " |"
            sep = "|---:|---|" + "|".join("---:" for _ in depths_set) + "|"
            lines.extend(["### Per-Depth Recall Breakdown", "", header, sep])
            for row in niah["summaries"]:
                by_d = row["summary"].get("by_depth", {})
                vals = [
                    f"{by_d[d]['fact_recall'] * 100.0:.0f}%" if d in by_d else "n/a"
                    for d in depths_set
                ]
                lines.append(f"| {row['context_len']} | `{row['strategy']}` | " + " | ".join(vals) + " |")
            lines.append("")

    # Suite 2: Multi-Turn Long Conversation
    mt = report.get("suite_multiturn")
    if mt and mt.get("strategies"):
        lines.extend(
            [
                "## Suite 2: Multi-Turn Long Conversation Stress",
                "",
                "| Strategy | Turns | Final Logical Tok | Final Phys KV Tok | Peak KV (MB) | Final KV (MB) | Peak UMA (GB) | Final Decode (tok/s) | Recall | Exact |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for st in mt["strategies"]:
            lines.append(
                f"| `{st['strategy']}` | {st['num_turns']} | {st['final_logical_tokens']} "
                f"| {st['final_physical_kv_tokens']:.1f} "
                f"| {st['peak_kv_mb']:.1f} | {st['final_kv_mb']:.1f} "
                f"| {st['peak_uma_gb']:.2f} | {st['final_decode_tok_s']:.1f} "
                f"| {st['recall_fact_score'] * 100.0:.1f}% "
                f"| {st['recall_exact_pass'] * 100.0:.1f}% |"
            )
        lines.append("")

    # Suite 3: ABBA Paired Speed, Memory & Long-Context PPL
    abba = report.get("suite_abba")
    if abba and abba.get("benchmarks"):
        lines.extend(
            [
                "## Suite 3: Long-Context ABBA Paired Speed, Memory & PPL",
                "",
                "| Context | Candidate | Base KV (MB) | Cand Res KV (MB) | KV Savings | Base Active (GB) | Cand Active (GB) | Prefill Speedup | Decode Speedup (IQR) | Base PPL | Cand PPL (Δ) |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for b in abba["benchmarks"]:
            sp = b["paired_speed"]
            kv_sav = (
                (1.0 - b["cand_resident_kv_mb"] / b["base_kv_mb"]) * 100.0
                if b["base_kv_mb"] > 0
                else 0.0
            )
            ppl_base = b.get("base_ppl")
            ppl_cand = b.get("cand_ppl")
            ppl_str_b = f"{ppl_base:.3f}" if ppl_base is not None else "n/a"
            if ppl_base is not None and ppl_cand is not None:
                ppl_str_c = f"{ppl_cand:.3f} ({ppl_cand - ppl_base:+.3f})"
            else:
                ppl_str_c = "n/a"
            lines.append(
                f"| {b['context_len']} | `{b['candidate_name']}` "
                f"| {b['base_kv_mb']:.1f} | {b['cand_resident_kv_mb']:.1f} | {kv_sav:.1f}% "
                f"| {b['base_active_gb']:.2f} | {b['cand_active_gb']:.2f} "
                f"| {sp['median_prefill_speedup']:.3f}x "
                f"| {sp['median_decode_speedup']:.3f}x ({sp['decode_speedup_iqr']:.3f}x) "
                f"| {ppl_str_b} | {ppl_str_c} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Live MLX Evaluation Runners (strictly lazy MLX imports)
# ---------------------------------------------------------------------------


def _build_default_niah_strategies(
    keep_ratios: Sequence[float],
    *,
    sink_size: int = 4,
    recent_size: int = 64,
    obs_window: int = 32,
    chunk_size: int = 2048,
    include_uniform: bool = True,
    include_streaming: bool = True,
) -> list[tuple[str, KVSparsityConfig]]:
    strategies: list[tuple[str, KVSparsityConfig]] = [
        (
            "full_kv",
            KVSparsityConfig(mode="full", chunk_size=chunk_size),
        )
    ]
    for r in keep_ratios:
        pct = int(round(r * 100))
        if include_uniform:
            strategies.append(
                (
                    f"uniform_post_{pct}pct",
                    KVSparsityConfig(
                        mode="post_prefill",
                        policy="uniform",
                        keep_ratio=float(r),
                        sink_size=sink_size,
                        recent_size=recent_size,
                        obs_window=obs_window,
                        chunk_size=chunk_size,
                    ),
                )
            )
        strategies.append(
            (
                f"pyramid_post_{pct}pct",
                KVSparsityConfig(
                    mode="post_prefill",
                    policy="pyramid",
                    keep_ratio=float(r),
                    sink_size=sink_size,
                    recent_size=recent_size,
                    obs_window=obs_window,
                    chunk_size=chunk_size,
                ),
            )
        )
        if include_streaming:
            strategies.append(
                (
                    f"pyramid_stream_{pct}pct",
                    KVSparsityConfig(
                        mode="chunked_streaming",
                        policy="pyramid",
                        keep_ratio=float(r),
                        sink_size=sink_size,
                        recent_size=recent_size,
                        obs_window=obs_window,
                        chunk_size=chunk_size,
                    ),
                )
            )
    return strategies


def run_suite_niah(
    model: Any,
    tokenizer: Any,
    corpus_text: str,
    *,
    lengths: Sequence[int] = (8192, 16384),
    keep_ratios: Sequence[float] = (0.25, 0.20),
    depths: Sequence[float] = DEFAULT_DEPTHS,
    case_ids: Sequence[str] = DEFAULT_NIAH_CASE_IDS,
    max_tokens: int = 96,
    chunk_size: int = 2048,
    include_uniform: bool = True,
    include_streaming: bool = True,
) -> dict[str, Any]:
    """Run Suite 1: Fictional Needle-in-a-Haystack across context lengths & depths."""
    import mlx.core as mx

    max_ctx = max((int(x) for x in lengths), default=8192)
    corpus_tokens = encode_corpus_tokens_chunked(
        tokenizer, corpus_text, max_tokens_needed=max_ctx + 2048
    )
    cases = get_fictional_cases_by_id(case_ids)
    strategies = _build_default_niah_strategies(
        keep_ratios,
        chunk_size=chunk_size,
        include_uniform=include_uniform,
        include_streaming=include_streaming,
    )

    all_records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for ctx_len in lengths:
        # Build prompts once per context length so every strategy sees identical inputs.
        items: list[tuple[dict[str, Any], dict[str, Any], float, list[int], dict[str, Any]]] = []
        for depth in depths:
            for case in cases:
                q_item = case["questions"][0]
                prompt_ids, depth_meta = build_needle_haystack_prompt(
                    tokenizer,
                    corpus_tokens,
                    case=case,
                    question_item=q_item,
                    target_total_tokens=int(ctx_len),
                    depth=float(depth),
                )
                items.append((case, q_item, float(depth), prompt_ids, depth_meta))

        for strat_name, cfg in strategies:
            strat_records: list[dict[str, Any]] = []
            for case, q_item, depth, prompt_ids, depth_meta in items:
                mx.clear_cache()
                stats = generate_with_sparse_kv(
                    model,
                    tokenizer,
                    prompt_ids,
                    cfg,
                    max_tokens=max_tokens,
                )
                grade = score_fictional_answer(
                    stats.text, q_item["required_fact_groups"]
                )
                rec = {
                    "context_len": int(ctx_len),
                    "actual_prompt_tokens": stats.prompt_tokens,
                    "strategy": strat_name,
                    "case_id": case["case_id"],
                    "question_id": q_item["question_id"],
                    "depth": depth,
                    "actual_center_depth": depth_meta["actual_center_depth"],
                    "fact_recall": grade["fact_recall"],
                    "exact_pass": grade["exact_pass"],
                    "matched_facts": grade["matched_facts"],
                    "total_facts": grade["total_facts"],
                    "missing_groups": grade["missing_groups"],
                    "answer": grade["cleaned_answer"][:240],
                    "peak_kv_mb": stats.peak_kv_bytes / (1024.0 * 1024.0),
                    "resident_kv_mb": stats.post_evict_kv_bytes / (1024.0 * 1024.0),
                    "post_evict_active_gb": stats.post_evict_active_mem_bytes / (1024.0**3),
                    "peak_uma_gb": stats.peak_uma_mem_bytes / (1024.0**3),
                    "prefill_tok_s": stats.prefill_tok_s,
                    "decode_tok_s": stats.decode_tok_s,
                    "physical_kv_tokens_mean": stats.physical_kv_tokens_mean,
                }
                strat_records.append(rec)
                all_records.append(rec)

            summary = summarize_niah_results_np(strat_records)
            summaries.append(
                {
                    "context_len": int(ctx_len),
                    "strategy": strat_name,
                    "summary": summary,
                }
            )
            print(
                f"  [NIAH {ctx_len} | {strat_name}] "
                f"recall={summary['overall_fact_recall']*100:.1f}% "
                f"exact={summary['overall_exact_pass']*100:.1f}% "
                f"kv={summary['mean_resident_kv_mb']:.1f}MB "
                f"(peak {summary['mean_peak_kv_mb']:.1f}MB) "
                f"active={summary['mean_post_evict_active_gb']:.2f}GB "
                f"dec={summary['median_decode_tok_s']:.1f} tok/s",
                flush=True,
            )

    return {"summaries": summaries, "records": all_records}


def run_suite_multiturn(
    model: Any,
    tokenizer: Any,
    corpus_text: str,
    *,
    num_turns: int = 16,
    distractor_chars_per_turn: int = 3200,
    sparse_budget: int = 3072,
    chunk_size: int = 2048,
) -> dict[str, Any]:
    """Run Suite 2: Multi-Turn Long Conversation Stress (implant -> distract -> recall)."""
    import mlx.core as mx

    script = build_multiturn_stress_script(
        corpus_text,
        num_turns=num_turns,
        distractor_chars_per_turn=distractor_chars_per_turn,
    )
    configs: list[tuple[str, KVSparsityConfig]] = [
        ("full_kv", KVSparsityConfig(mode="full", chunk_size=chunk_size)),
        (
            f"pyramid_post_b{sparse_budget}",
            KVSparsityConfig(
                mode="post_prefill",
                policy="pyramid",
                budget=int(sparse_budget),
                chunk_size=chunk_size,
                ema_alpha=0.5,
            ),
        ),
        (
            f"pyramid_stream_b{sparse_budget}",
            KVSparsityConfig(
                mode="chunked_streaming",
                policy="pyramid",
                budget=int(sparse_budget),
                chunk_size=chunk_size,
                ema_alpha=0.5,
            ),
        ),
    ]

    strategy_results: list[dict[str, Any]] = []
    for name, cfg in configs:
        mx.clear_cache()
        session = MultiTurnSparseSession(
            model,
            tokenizer,
            cfg,
            system_prompt=script["system_prompt"],
        )
        recall_grades: list[dict[str, Any]] = []
        for turn_spec in script["turns"]:
            rec = session.step(
                turn_spec["user_message"],
                max_tokens=int(turn_spec["max_tokens"]),
            )
            if turn_spec["phase"] == "recall":
                grade = score_fictional_answer(
                    rec["assistant_text"],
                    turn_spec["required_fact_groups"],
                )
                rec["case_id"] = turn_spec["case_id"]
                rec["fact_recall"] = grade["fact_recall"]
                rec["exact_pass"] = grade["exact_pass"]
                rec["missing_groups"] = grade["missing_groups"]
                recall_grades.append(grade)

        logs = list(session.turn_logs)
        session.close()

        recall_score = (
            float(np.mean([g["fact_recall"] for g in recall_grades]))
            if recall_grades
            else 0.0
        )
        exact_pass = (
            float(np.mean([1.0 if g["exact_pass"] else 0.0 for g in recall_grades]))
            if recall_grades
            else 0.0
        )
        last = logs[-1]
        st_summary = {
            "strategy": name,
            "num_turns": len(logs),
            "final_logical_tokens": int(last["logical_tokens"]),
            "final_physical_kv_tokens": float(last["physical_kv_tokens"]),
            "peak_kv_mb": float(max(r["peak_kv_mb"] for r in logs)),
            "final_kv_mb": float(last["kv_mb"]),
            "peak_uma_gb": float(max(r["peak_gb"] for r in logs)),
            "final_active_gb": float(last["active_gb"]),
            "final_decode_tok_s": float(last["decode_tok_s"]),
            "recall_fact_score": recall_score,
            "recall_exact_pass": exact_pass,
            "turn_logs": logs,
        }
        strategy_results.append(st_summary)
        print(
            f"  [MultiTurn | {name}] turns={len(logs)} "
            f"logical={last['logical_tokens']} phys={last['physical_kv_tokens']:.0f} "
            f"kv={last['kv_mb']:.1f}MB (peak {st_summary['peak_kv_mb']:.1f}MB) "
            f"recall={recall_score*100:.1f}% exact={exact_pass*100:.1f}% "
            f"final_dec={last['decode_tok_s']:.1f} tok/s",
            flush=True,
        )

    return {"script_meta": {k: v for k, v in script.items() if k != "turns"}, "strategies": strategy_results}


def _measure_long_context_ppl(
    model: Any,
    prefix_ids: Sequence[int],
    eval_ids: Sequence[int],
    config: KVSparsityConfig,
) -> float:
    """Measure continuation NLL / PPL on ``eval_ids`` conditioned on ``prefix_ids``."""
    import mlx.core as mx
    import mlx.nn as nn

    cache = make_sparse_cache(model, config)
    logits_pre, _ = prefill_and_evict(
        model,
        prefix_ids,
        cache,
        config,
        clear_cache=True,
    )
    # First continuation token is predicted by the last prefix logit.
    ev = [int(t) for t in eval_ids]
    losses: list[float] = []

    first_loss = nn.losses.cross_entropy(
        logits_pre[:, -1, :].astype(mx.float32),
        mx.array([ev[0]], dtype=mx.int32),
        reduction="mean",
    )
    mx.eval(first_loss)
    losses.append(float(first_loss.item()))

    if len(ev) > 1:
        x_eval = mx.array([ev[:-1]], dtype=mx.int32)
        logits_eval = model(x_eval, cache=cache)
        targets = mx.array([ev[1:]], dtype=mx.int32)
        step_losses = nn.losses.cross_entropy(
            logits_eval.astype(mx.float32), targets, reduction="none"
        )
        mx.eval(step_losses)
        losses.extend(float(v) for v in step_losses[0].tolist())

    del cache, logits_pre
    mx.clear_cache()
    mean_nll = float(np.mean(losses))
    return float(math.exp(min(mean_nll, 20.0)))


def _measure_abba_single_run(
    model: Any,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    config: KVSparsityConfig,
    decode_tokens: int,
) -> dict[str, float]:
    stats = generate_with_sparse_kv(
        model,
        tokenizer,
        prompt_ids,
        config,
        max_tokens=decode_tokens,
        stop_token_ids=set(),  # force exact decode_tokens budget for fair timing
    )
    return {
        "prefill_tok_s": max(stats.prefill_tok_s, 1e-6),
        "decode_tok_s": max(stats.decode_tok_s, 1e-6),
        "peak_kv_mb": stats.peak_kv_bytes / (1024.0 * 1024.0),
        "resident_kv_mb": stats.post_evict_kv_bytes / (1024.0 * 1024.0),
        "active_gb": stats.post_evict_active_mem_bytes / (1024.0**3),
        "peak_uma_gb": stats.peak_uma_mem_bytes / (1024.0**3),
    }


def run_suite_abba(
    model: Any,
    tokenizer: Any,
    corpus_text: str,
    *,
    lengths: Sequence[int] = (8192, 16384),
    keep_ratio: float = 0.25,
    trials: int = 3,
    decode_tokens: int = 96,
    ppl_eval_tokens: int = 128,
    chunk_size: int = 2048,
    enable_pld: bool = False,
) -> dict[str, Any]:
    """Run Suite 3: Interleaved ABBA paired speed, UMA memory, and PPL delta."""
    import mlx.core as mx

    max_needed = max((int(x) for x in lengths), default=8192) + int(ppl_eval_tokens) + 512
    corpus_tokens = encode_corpus_tokens_chunked(
        tokenizer, corpus_text, max_tokens_needed=max_needed
    )
    if not corpus_tokens:
        raise ValueError("Empty corpus_tokens")

    def _slice_tokens(n: int) -> list[int]:
        reps = (n + len(corpus_tokens) - 1) // len(corpus_tokens)
        return (list(corpus_tokens) * reps)[:n]

    pct = int(round(keep_ratio * 100))
    candidates: list[tuple[str, KVSparsityConfig]] = [
        (
            f"pyramid_post_{pct}pct",
            KVSparsityConfig(
                mode="post_prefill",
                policy="pyramid",
                keep_ratio=float(keep_ratio),
                chunk_size=chunk_size,
            ),
        ),
        (
            f"pyramid_stream_{pct}pct",
            KVSparsityConfig(
                mode="chunked_streaming",
                policy="pyramid",
                keep_ratio=float(keep_ratio),
                chunk_size=chunk_size,
            ),
        ),
    ]
    if enable_pld:
        candidates.append(
            (
                f"pyramid_post_{pct}pct_pld",
                KVSparsityConfig(
                    mode="post_prefill",
                    policy="pyramid",
                    keep_ratio=float(keep_ratio),
                    chunk_size=chunk_size,
                    enable_pld=True,
                ),
            )
        )

    benchmarks: list[dict[str, Any]] = []
    for ctx_len in lengths:
        full_seq = _slice_tokens(int(ctx_len) + int(ppl_eval_tokens))
        prompt_ids = full_seq[: int(ctx_len)]
        eval_ids = full_seq[int(ctx_len) : int(ctx_len) + int(ppl_eval_tokens)]

        base_cfg = KVSparsityConfig(mode="full", chunk_size=chunk_size)
        base_ppl = (
            _measure_long_context_ppl(model, prompt_ids, eval_ids, base_cfg)
            if ppl_eval_tokens > 0
            else None
        )

        # Warmup once per context length
        _measure_abba_single_run(model, tokenizer, prompt_ids, base_cfg, decode_tokens=16)
        mx.clear_cache()

        for cand_name, cand_cfg in candidates:
            cand_ppl = (
                _measure_long_context_ppl(model, prompt_ids, eval_ids, cand_cfg)
                if ppl_eval_tokens > 0
                else None
            )

            base_pre: list[float] = []
            cand_pre: list[float] = []
            base_dec: list[float] = []
            cand_dec: list[float] = []
            base_kv_list: list[float] = []
            cand_res_kv_list: list[float] = []
            cand_peak_kv_list: list[float] = []
            base_act_list: list[float] = []
            cand_act_list: list[float] = []

            for t_idx in range(trials):
                if t_idx % 2 == 0:
                    b_m = _measure_abba_single_run(
                        model, tokenizer, prompt_ids, base_cfg, decode_tokens
                    )
                    mx.clear_cache()
                    c_m = _measure_abba_single_run(
                        model, tokenizer, prompt_ids, cand_cfg, decode_tokens
                    )
                    mx.clear_cache()
                else:
                    c_m = _measure_abba_single_run(
                        model, tokenizer, prompt_ids, cand_cfg, decode_tokens
                    )
                    mx.clear_cache()
                    b_m = _measure_abba_single_run(
                        model, tokenizer, prompt_ids, base_cfg, decode_tokens
                    )
                    mx.clear_cache()

                base_pre.append(b_m["prefill_tok_s"])
                cand_pre.append(c_m["prefill_tok_s"])
                base_dec.append(b_m["decode_tok_s"])
                cand_dec.append(c_m["decode_tok_s"])
                base_kv_list.append(b_m["resident_kv_mb"])
                cand_res_kv_list.append(c_m["resident_kv_mb"])
                cand_peak_kv_list.append(c_m["peak_kv_mb"])
                base_act_list.append(b_m["active_gb"])
                cand_act_list.append(c_m["active_gb"])

            paired = summarize_paired_trials_np(base_pre, cand_pre, base_dec, cand_dec)
            rec = {
                "context_len": int(ctx_len),
                "candidate_name": cand_name,
                "base_kv_mb": float(np.median(base_kv_list)),
                "cand_resident_kv_mb": float(np.median(cand_res_kv_list)),
                "cand_peak_kv_mb": float(np.median(cand_peak_kv_list)),
                "base_active_gb": float(np.median(base_act_list)),
                "cand_active_gb": float(np.median(cand_act_list)),
                "base_ppl": base_ppl,
                "cand_ppl": cand_ppl,
                "paired_speed": paired,
            }
            benchmarks.append(rec)
            print(
                f"  [ABBA {ctx_len} | {cand_name}] "
                f"kv: {rec['base_kv_mb']:.1f} -> {rec['cand_resident_kv_mb']:.1f} MB "
                f"(peak {rec['cand_peak_kv_mb']:.1f} MB) | "
                f"active: {rec['base_active_gb']:.2f} -> {rec['cand_active_gb']:.2f} GB | "
                f"decode: {paired['median_decode_speedup']:.3f}x "
                f"({paired['baseline_decode_median']:.1f} -> {paired['candidate_decode_median']:.1f} tok/s)",
                flush=True,
            )

    return {"benchmarks": benchmarks}


def _parse_int_csv(val: str) -> list[int]:
    return [int(x.strip()) for x in val.split(",") if x.strip()]


def _parse_float_csv(val: str) -> list[float]:
    return [float(x.strip()) for x in val.split(",") if x.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dynamic KV Cache Sparsity (kv_sparsity) Long-Context Evaluation Suite."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-1.7B",
        help="HF model ID or local checkpoint path.",
    )
    parser.add_argument(
        "--quantize-bits",
        type=int,
        default=4,
        choices=[2, 3, 4, 6, 8],
        help="Optional affine quantization bits (default: 4; pass --bf16 to disable).",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Run in native BF16 without affine quantization.",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=64,
        choices=[32, 64, 128],
        help="Quantization group size (default: 64).",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["niah", "multiturn", "abba", "all"],
        help="Evaluation suite(s) to execute.",
    )
    parser.add_argument(
        "--lengths",
        type=str,
        default="8192,16384",
        help="Comma-separated context lengths for NIAH and ABBA (default: 8192,16384).",
    )
    parser.add_argument(
        "--keep-ratios",
        type=str,
        default="0.25,0.20",
        help="Comma-separated KV retention ratios (default: 0.25,0.20).",
    )
    parser.add_argument(
        "--depths",
        type=str,
        default="0.10,0.30,0.50,0.70,0.90",
        help="Comma-separated needle depths for Suite 1 (default: 0.10,0.30,0.50,0.70,0.90).",
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=16,
        help="Total turns for Suite 2 multi-turn stress (default: 16).",
    )
    parser.add_argument(
        "--multiturn-budget",
        type=int,
        default=3072,
        help="Mean per-layer physical KV token cap for Suite 2 (default: 3072).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=3,
        help="Number of ABBA interleaved trials for Suite 3 (default: 3).",
    )
    parser.add_argument(
        "--decode-tokens",
        type=int,
        default=96,
        help="Decode tokens per NIAH/ABBA trial (default: 96).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=2048,
        help="Prefill chunk size for Mode 1 and Mode 2 (default: 2048).",
    )
    parser.add_argument(
        "--enable-pld",
        action="store_true",
        help="Include PyramidKV + PLD candidate in Suite 3 ABBA benchmark.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast smoke mode (2 cases, 3 depths, 10 turns, 2 trials).",
    )
    parser.add_argument(
        "--corpus",
        type=str,
        default=None,
        help="Optional path to background haystack corpus text file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path (paired Markdown written alongside; defaults into kv_sparsity/outputs/).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    from self_speculative.engine import load_qwen3_for_speculative

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    lengths = _parse_int_csv(args.lengths)
    keep_ratios = _parse_float_csv(args.keep_ratios)
    depths = _parse_float_csv(args.depths)
    case_ids: Sequence[str] = DEFAULT_NIAH_CASE_IDS
    turns = int(args.turns)
    trials = int(args.trials)

    if args.fast:
        case_ids = DEFAULT_NIAH_CASE_IDS[:2]
        depths = [0.10, 0.50, 0.90]
        turns = min(turns, 10)
        trials = min(trials, 2)

    qbits = None if args.bf16 else int(args.quantize_bits)
    model, tokenizer, meta = load_qwen3_for_speculative(
        args.model,
        quantize_bits=qbits,
        group_size=int(args.group_size),
    )
    corpus_text = load_haystack_corpus(args.corpus)

    suites = ["niah", "multiturn", "abba"] if args.suite == "all" else [args.suite]
    t0 = time.perf_counter()

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "model_path": args.model,
        "model_label": meta.get("model_label", args.model),
        "model_metadata": meta,
        "suites": suites,
        "config": {
            "lengths": lengths,
            "keep_ratios": keep_ratios,
            "depths": depths,
            "turns": turns,
            "multiturn_budget": int(args.multiturn_budget),
            "trials": trials,
            "decode_tokens": int(args.decode_tokens),
            "chunk_size": int(args.chunk_size),
            "enable_pld": bool(args.enable_pld),
            "fast": bool(args.fast),
        },
    }

    if "niah" in suites:
        print("\n=== Suite 1: Fictional Needle-in-a-Haystack ===", flush=True)
        report["suite_niah"] = run_suite_niah(
            model,
            tokenizer,
            corpus_text,
            lengths=lengths,
            keep_ratios=keep_ratios,
            depths=depths,
            case_ids=case_ids,
            max_tokens=int(args.decode_tokens),
            chunk_size=int(args.chunk_size),
        )

    if "multiturn" in suites:
        print("\n=== Suite 2: Multi-Turn Long Conversation Stress ===", flush=True)
        report["suite_multiturn"] = run_suite_multiturn(
            model,
            tokenizer,
            corpus_text,
            num_turns=turns,
            sparse_budget=int(args.multiturn_budget),
            chunk_size=int(args.chunk_size),
        )

    if "abba" in suites:
        print("\n=== Suite 3: Long-Context ABBA Paired Speed, Memory & PPL ===", flush=True)
        report["suite_abba"] = run_suite_abba(
            model,
            tokenizer,
            corpus_text,
            lengths=lengths,
            keep_ratio=keep_ratios[0],
            trials=trials,
            decode_tokens=int(args.decode_tokens),
            chunk_size=int(args.chunk_size),
            enable_pld=bool(args.enable_pld),
        )

    report["elapsed_s"] = time.perf_counter() - t0
    md = render_eval_markdown(report)
    print("\n" + md, flush=True)

    if args.output:
        out_json = Path(args.output)
    else:
        slug = args.model.replace("/", "_").replace(" ", "_")
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_json = DEFAULT_OUTPUT_DIR / f"eval_{slug}_{ts}.json"

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_md = out_json.with_suffix(".md")
    out_md.write_text(md, encoding="utf-8")
    print(f"[kv_sparsity] Saved JSON: {out_json}", flush=True)
    print(f"[kv_sparsity] Saved Markdown: {out_md}", flush=True)
    return report


if __name__ == "__main__":
    main()

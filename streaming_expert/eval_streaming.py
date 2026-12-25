"""Five-suite evaluation harness for ``streaming_expert/`` on Apple Silicon MLX.

Suites:
  1. ``memory``  : Cold-start Active/Peak UMA, OS RSS, weight footprint, SSD I/O,
                   and Decode speed vs Full Q4 baseline.
  2. ``icl``     : 6-case (3 Dev + 3 Holdout, 44 facts) Fictional ICL Blind Test.
  3. ``opengen`` : 6 MT-Bench prompts (Q81–Q83 writing, Q101–Q103 reasoning) for
                   Distinct-2/3 and anti-loop verification (including Q81 check).
  4. ``drift``   : Multi-turn same-topic vs topic-drift hot-swap benchmark
                   (ZH sci-fi -> ZH follow-up -> EN archaeology -> coding/reasoning
                   -> cross-turn recall).
  5. ``dual``    : Dual-Emptiness Synergy (``streaming_expert`` + ``kv_sparsity``
                   PyramidKV at 8K context, with optional lossless PLD).

All ``mlx`` / ``mlx_lm`` imports are strictly lazy so helper and Markdown report
functions remain testable in CPU-only environments.

Example CLI usage:
    HF_HUB_OFFLINE=1 .venv/bin/python -m streaming_expert.eval_streaming \
        --store streaming_expert/outputs/stores/qwen3_8b_e64_q4 \
        --base-model Qwen/Qwen3-8B \
        --keep-ratios 0.50,0.40 \
        --suite all
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import gc
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from kv_sparsity.engine import KVSparsityConfig, encode_prompt_safe, longest_common_prefix_len
from kv_sparsity.eval_long_context import (
    build_needle_haystack_prompt,
    encode_corpus_tokens_chunked,
    load_haystack_corpus,
)
from structural_pruning.eval.fictional_icl import (
    FICTIONAL_ICL_CASES,
    apply_chat_template_safe,
    format_fictional_prompt,
    score_fictional_answer,
    strip_thinking_block,
)
from structural_pruning.eval.metrics import (
    compute_repetition_metrics,
    inspect_model_footprint,
)

from .engine import (
    StreamingConfig,
    StreamingExpertModel,
    _get_mlx_memory_bytes,
    _reset_mlx_peak_memory,
    get_process_rss_bytes,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS_PATH = _REPO_ROOT / "dynamic_sparsity" / "benchmark" / "question.jsonl"
DEFAULT_OUTPUT_DIR = _REPO_ROOT / "streaming_expert" / "outputs"

OPENGEN_QUESTION_IDS: tuple[int, ...] = (81, 82, 83, 101, 102, 103)

_FALLBACK_OPENGEN_PROMPTS: list[dict[str, Any]] = [
    {
        "question_id": 81,
        "category": "writing",
        "prompt": (
            "Compose an engaging travel blog post about a recent trip to Hawaii, "
            "highlighting cultural experiences and must-see attractions."
        ),
    },
    {
        "question_id": 82,
        "category": "writing",
        "prompt": (
            "Draft a professional email seeking your supervisor's feedback on the "
            "'Quarterly Financial Report' you prepared. Ask specifically about the "
            "data analysis, presentation style, and the clarity of conclusions drawn. "
            "Keep the email short and to the point."
        ),
    },
    {
        "question_id": 83,
        "category": "writing",
        "prompt": (
            "Imagine you are writing a blog post comparing two popular smartphone models. "
            "Develop an outline for the blog post, including key points and subheadings "
            "to effectively compare and contrast the features, performance, and user "
            "experience of the two models. Please answer in fewer than 200 words."
        ),
    },
    {
        "question_id": 101,
        "category": "reasoning",
        "prompt": (
            "Imagine you are participating in a race with a group of people. If you have "
            "just overtaken the second person, what's your current position? Where is the "
            "person you just overtook?"
        ),
    },
    {
        "question_id": 102,
        "category": "reasoning",
        "prompt": (
            "You can see a beautiful red house to your left and a hypnotic greenhouse to "
            "your right, an attractive heated pink place in the front. So, where is the "
            "White House?"
        ),
    },
    {
        "question_id": 103,
        "category": "reasoning",
        "prompt": (
            "Thomas is very healthy, but he has to go to the hospital every day. "
            "What could be the reasons?"
        ),
    },
]

_HAYSTACK_FILLER_EN = (
    "In coastal meteorology, seasonal barometric gradients govern surface wind corridors "
    "across archipelagos and continental shelves. Observatories record hourly sea-level "
    "pressure, dew-point spreads, and mixed-layer depth along standard shipping lanes. "
    "Archival tide tables complement buoy telemetry by documenting long-period harmonic "
    "constituents without altering regional hydrological baselines. "
)

_HAYSTACK_FILLER_ZH = (
    "在近代港口物流与航运调度记录中，常态化的潮汐时刻表、气象风速观测与泊位周转台账构成了"
    "基础运行档案。岸基监测站按固定周期校核气压曲线、能见度分级以及锚地水深数据，以确保"
    "日常通航秩序与设备维护计划平稳衔接，不涉及任何特殊事件或异常报告。"
)


def load_opengen_prompts(
    question_ids: Sequence[int] = OPENGEN_QUESTION_IDS,
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
) -> list[dict[str, Any]]:
    """Load target MT-Bench prompts (default Q81–Q83 writing + Q101–Q103 reasoning)."""
    wanted = [int(q) for q in question_ids]
    found: dict[int, dict[str, Any]] = {}
    if questions_path.is_file():
        for line in questions_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            qid = int(item["question_id"])
            if qid in wanted:
                found[qid] = {
                    "question_id": qid,
                    "category": str(item.get("category", "unknown")),
                    "prompt": str(item["turns"][0]),
                }
    if len(found) == len(wanted):
        return [found[qid] for qid in wanted]

    fallback_map = {int(x["question_id"]): x for x in _FALLBACK_OPENGEN_PROMPTS}
    return [found[qid] if qid in found else fallback_map[qid] for qid in wanted if qid in found or qid in fallback_map]


def build_fixed_length_prompt_ids(tokenizer: Any, target_len: int) -> list[int]:
    """Build a deterministic prompt of exact token length ``target_len``."""
    seed_ids = encode_prompt_safe(tokenizer, _HAYSTACK_FILLER_EN)
    if not seed_ids:
        raise ValueError("Tokenizer produced empty seed IDs")
    out: list[int] = []
    while len(out) < target_len:
        out.extend(seed_ids)
    return out[:target_len]


def build_dual_needle_prompt_ids(
    tokenizer: Any,
    *,
    target_tokens: int = 8192,
    depth: float = 0.5,
) -> tuple[list[int], dict[str, Any]]:
    """Build a diverse Fictional Needle-in-a-Haystack prompt reaching ``target_tokens``.

    Reuses ``kv_sparsity.eval_long_context.build_needle_haystack_prompt`` with
    diverse WikiText-2 haystack prose and ``apply_chat_template_safe(..., enable_thinking=False)``
    so prompts hit the exact requested length without repetitive filler loops.
    """
    case = FICTIONAL_ICL_CASES[0]  # zeta_crystal_plague
    combined_question = (
        "请根据归档记录中的虚构材料回答：1) 晶体瘟疫的源头和披露机构是什么？"
        "2) 艾琳博士研发的防御协议叫什么名字、采用什么物理机制？"
        "3) 部署了多长时间、挽救了多少比例的核心主控服务器？"
    )
    required_fact_groups: list[list[str]] = []
    for qa in case["questions"]:
        required_fact_groups.extend(qa["required_fact_groups"])

    corpus_text = load_haystack_corpus()
    corpus_tokens = encode_corpus_tokens_chunked(
        tokenizer,
        corpus_text,
        max_tokens_needed=int(target_tokens) + 512,
    )
    ids, depth_meta = build_needle_haystack_prompt(
        tokenizer,
        corpus_tokens,
        case=case,
        question_item={"question": combined_question},
        target_total_tokens=int(target_tokens),
        depth=float(depth),
    )
    meta = {
        "case_id": case["case_id"],
        "target_tokens": int(target_tokens),
        "actual_tokens": len(ids),
        "depth": float(depth),
        "actual_center_depth": float(depth_meta.get("actual_center_depth", depth)),
        "required_fact_groups": required_fact_groups,
    }
    return ids, meta


def _measure_full_q4_baseline(
    base_model_path: str,
    prompt_ids: Sequence[int],
    *,
    bits: int = 4,
    group_size: int = 64,
    decode_tokens: int = 128,
) -> dict[str, Any]:
    """Load full Q4 baseline cleanly and measure Active/Peak UMA, RSS, and speed."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load as mlx_load
    from mlx_lm.models.cache import make_prompt_cache

    gc.collect()
    mx.clear_cache()
    _reset_mlx_peak_memory()

    model, _ = mlx_load(base_model_path)
    fp_pre = inspect_model_footprint(model)
    if not fp_pre.get("is_quantized", False):
        nn.quantize(model, group_size=group_size, bits=bits)
        mx.eval(model.parameters())
    gc.collect()
    mx.clear_cache()

    fp = inspect_model_footprint(model)
    cold_active, _ = _get_mlx_memory_bytes()
    _reset_mlx_peak_memory()

    cache = make_prompt_cache(model)
    x = mx.array([list(prompt_ids)], dtype=mx.int32)
    t_pre0 = time.perf_counter()
    logits = model(x, cache=cache)
    last_logits = mx.contiguous(logits[:, -1:, :])
    del logits, x
    next_tok = mx.argmax(last_logits[:, -1, :], axis=-1)
    mx.eval(next_tok)
    del last_logits
    gc.collect()
    mx.clear_cache()
    prefill_s = max(time.perf_counter() - t_pre0, 1e-9)
    post_prefill_active, peak_uma_pre = _get_mlx_memory_bytes()

    t_dec0 = time.perf_counter()
    for _ in range(decode_tokens):
        step_logits = model(next_tok[:, None], cache=cache)
        next_tok = mx.argmax(step_logits[:, -1, :], axis=-1)
        mx.eval(next_tok)
    decode_s = max(time.perf_counter() - t_dec0, 1e-9)
    _, peak_uma_end = _get_mlx_memory_bytes()
    rss_bytes = get_process_rss_bytes()

    del cache, next_tok, model
    gc.collect()
    mx.clear_cache()

    gb = float(1024**3)
    peak_uma = max(peak_uma_pre, peak_uma_end)
    return {
        "base_model": base_model_path,
        "bits": int(bits),
        "group_size": int(group_size),
        "weight_gb": float(fp["weight_gb"]),
        "cold_active_gb": cold_active / gb,
        "post_prefill_active_gb": post_prefill_active / gb,
        "peak_uma_gb": peak_uma / gb,
        "rss_gb": rss_bytes / gb,
        "prefill_s": prefill_s,
        "prefill_tok_s": float(len(prompt_ids)) / prefill_s,
        "decode_s": decode_s,
        "decode_tok_s": float(decode_tokens) / decode_s,
    }


def run_memory_suite(
    streaming_model: StreamingExpertModel,
    keep_ratios: Sequence[float],
    base_cfg: StreamingConfig,
    *,
    prefill_tokens: int = 512,
    decode_tokens: int = 128,
) -> dict[str, Any]:
    """Suite 1: Cold-start Active/Peak UMA, OS RSS, SSD I/O, and Decode speed."""
    prompt_ids = build_fixed_length_prompt_ids(streaming_model.tokenizer, prefill_tokens)
    gb = float(1024**3)
    results: list[dict[str, Any]] = []

    for kr in keep_ratios:
        streaming_model.reset_to_cold()
        cfg = dataclasses.replace(base_cfg, keep_ratio=float(kr))
        # Warmup once on first ratio so Metal kernels are compiled cleanly before measurement.
        stats = streaming_model.generate(
            prompt_ids,
            max_tokens=decode_tokens,
            stop_token_ids=set(),  # Force exact decode_tokens budget for timing.
            config=cfg,
        )
        rec = {
            "keep_ratio": float(kr),
            "cold_active_gb": stats.cold_active_bytes / gb,
            "peak_active_gb": stats.peak_active_bytes / gb,
            "post_prefill_active_gb": stats.post_prefill_active_bytes / gb,
            "peak_uma_gb": stats.peak_uma_bytes / gb,
            "rss_gb": stats.rss_bytes / gb,
            "resident_weight_gb": stats.resident_weight_bytes / gb,
            "io_read_mb": stats.io_read_bytes / (1024.0 * 1024.0),
            "io_calls": stats.io_calls,
            "io_time_ms": stats.io_time_s * 1000.0,
            "prefill_s": stats.prefill_s,
            "prefill_tok_s": stats.prefill_tok_s,
            "decode_s": stats.decode_s,
            "decode_tok_s": stats.decode_tok_s,
            "generated_tokens": stats.generated_tokens,
        }
        results.append(rec)
        print(
            f"[Memory | keep={kr:.2f}] cold={rec['cold_active_gb']:.3f}GB, "
            f"active={rec['post_prefill_active_gb']:.3f}GB, peak_uma={rec['peak_uma_gb']:.3f}GB, "
            f"wt={rec['resident_weight_gb']:.3f}GB, io={rec['io_read_mb']:.0f}MB/{rec['io_time_ms']:.0f}ms, "
            f"decode={rec['decode_tok_s']:.1f} tok/s",
            flush=True,
        )

    return {
        "prefill_tokens": int(prefill_tokens),
        "decode_tokens": int(decode_tokens),
        "cold_start_active_gb": streaming_model.cold_active_bytes / gb,
        "streaming_runs": results,
    }


def run_icl_suite(
    streaming_model: StreamingExpertModel,
    keep_ratios: Sequence[float],
    base_cfg: StreamingConfig,
    *,
    max_tokens: int = 160,
    fast: bool = False,
) -> dict[str, Any]:
    """Suite 2: Multi-passage Fictional ICL Blind Test (3 Dev + 3 Holdout, 44 facts)."""
    cases = (
        [c for c in FICTIONAL_ICL_CASES if c["split"] == "dev"]
        if fast
        else list(FICTIONAL_ICL_CASES)
    )
    gb = float(1024**3)
    by_ratio: list[dict[str, Any]] = []

    for kr in keep_ratios:
        cfg = dataclasses.replace(base_cfg, keep_ratio=float(kr))

        total_matched = 0
        total_facts = 0
        dev_matched = 0
        dev_total = 0
        holdout_matched = 0
        holdout_total = 0
        passed_q = 0
        total_q = 0
        loop_count = 0

        active_gbs: list[float] = []
        peak_gbs: list[float] = []
        io_mbs: list[float] = []
        io_ms_list: list[float] = []
        decode_tps_list: list[float] = []
        case_records: list[dict[str, Any]] = []

        for case in cases:
            split = str(case["split"])
            c_matched = 0
            c_facts = 0
            q_recs: list[dict[str, Any]] = []

            for qa in case["questions"]:
                streaming_model.reset_to_cold()
                prompt = format_fictional_prompt(
                    passage=case["passage"],
                    question=qa["question"],
                    tokenizer=streaming_model.tokenizer,
                    language=case.get("language", "auto"),
                )
                prompt_ids = encode_prompt_safe(streaming_model.tokenizer, prompt)
                stats = streaming_model.generate(
                    prompt_ids,
                    max_tokens=max_tokens,
                    config=cfg,
                )
                score = score_fictional_answer(stats.text, qa["required_fact_groups"])
                rep = compute_repetition_metrics(
                    score["cleaned_answer"], token_ids=stats.emitted_token_ids
                )

                c_matched += score["matched_facts"]
                c_facts += score["total_facts"]
                total_q += 1
                if score["exact_pass"]:
                    passed_q += 1
                if rep["is_degenerate_loop"]:
                    loop_count += 1

                active_gbs.append(stats.post_prefill_active_bytes / gb)
                peak_gbs.append(stats.peak_uma_bytes / gb)
                io_mbs.append(stats.io_read_bytes / (1024.0 * 1024.0))
                io_ms_list.append(stats.io_time_s * 1000.0)
                if stats.decode_tok_s > 0.0:
                    decode_tps_list.append(stats.decode_tok_s)

                q_recs.append(
                    {
                        "question_id": qa["question_id"],
                        "matched_facts": score["matched_facts"],
                        "total_facts": score["total_facts"],
                        "fact_recall": score["fact_recall"],
                        "exact_pass": score["exact_pass"],
                        "missing_groups": score["missing_groups"],
                        "is_degenerate_loop": rep["is_degenerate_loop"],
                        "decode_tok_s": stats.decode_tok_s,
                        "cleaned_answer": score["cleaned_answer"],
                    }
                )

            total_matched += c_matched
            total_facts += c_facts
            if split == "holdout":
                holdout_matched += c_matched
                holdout_total += c_facts
            else:
                dev_matched += c_matched
                dev_total += c_facts

            case_records.append(
                {
                    "case_id": case["case_id"],
                    "split": split,
                    "matched_facts": c_matched,
                    "total_facts": c_facts,
                    "fact_recall": (c_matched / c_facts) if c_facts > 0 else 1.0,
                    "questions": q_recs,
                }
            )

        rec = {
            "keep_ratio": float(kr),
            "matched_facts": total_matched,
            "total_facts": total_facts,
            "overall_fact_recall": (total_matched / total_facts) if total_facts > 0 else 1.0,
            "dev_fact_recall": (dev_matched / dev_total) if dev_total > 0 else 1.0,
            "holdout_fact_recall": (holdout_matched / holdout_total) if holdout_total > 0 else None,
            "exact_question_pass_rate": (passed_q / total_q) if total_q > 0 else 1.0,
            "passed_questions": passed_q,
            "total_questions": total_q,
            "loop_count": loop_count,
            "mean_active_gb": float(np.mean(active_gbs)) if active_gbs else 0.0,
            "max_peak_uma_gb": float(np.max(peak_gbs)) if peak_gbs else 0.0,
            "mean_io_mb": float(np.mean(io_mbs)) if io_mbs else 0.0,
            "mean_io_ms": float(np.mean(io_ms_list)) if io_ms_list else 0.0,
            "median_decode_tok_s": float(np.median(decode_tps_list)) if decode_tps_list else 0.0,
            "cases": case_records,
        }
        by_ratio.append(rec)
        ho_str = f"{rec['holdout_fact_recall'] * 100:.1f}%" if rec["holdout_fact_recall"] is not None else "n/a"
        print(
            f"[ICL | keep={kr:.2f}] recall={rec['overall_fact_recall']*100:.1f}% "
            f"({total_matched}/{total_facts}, dev={rec['dev_fact_recall']*100:.1f}%, holdout={ho_str}), "
            f"exact={passed_q}/{total_q}, loops={loop_count}, "
            f"active={rec['mean_active_gb']:.3f}GB, peak={rec['max_peak_uma_gb']:.3f}GB, "
            f"decode={rec['median_decode_tok_s']:.1f} tok/s",
            flush=True,
        )

    return {"by_keep_ratio": by_ratio}


def run_opengen_suite(
    streaming_model: StreamingExpertModel,
    keep_ratios: Sequence[float],
    base_cfg: StreamingConfig,
    *,
    max_tokens: int = 256,
    fast: bool = False,
) -> dict[str, Any]:
    """Suite 3: MT-Bench Q81–Q83 (writing) + Q101–Q103 (reasoning) anti-loop check."""
    qids = (81, 101) if fast else OPENGEN_QUESTION_IDS
    prompts = load_opengen_prompts(qids)
    eff_max_tokens = min(128, max_tokens) if fast else max_tokens
    by_ratio: list[dict[str, Any]] = []

    for kr in keep_ratios:
        cfg = dataclasses.replace(base_cfg, keep_ratio=float(kr))
        items: list[dict[str, Any]] = []
        d2_list: list[float] = []
        d3_list: list[float] = []
        decode_list: list[float] = []
        loops = 0
        q81_loop = False

        for p in prompts:
            streaming_model.reset_to_cold()
            rendered = apply_chat_template_safe(
                streaming_model.tokenizer,
                [{"role": "user", "content": p["prompt"]}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompt_ids = encode_prompt_safe(streaming_model.tokenizer, rendered)
            stats = streaming_model.generate(
                prompt_ids,
                max_tokens=eff_max_tokens,
                config=cfg,
            )
            cleaned = strip_thinking_block(stats.text)
            rep = compute_repetition_metrics(cleaned, token_ids=stats.emitted_token_ids)
            if rep["is_degenerate_loop"]:
                loops += 1
                if int(p["question_id"]) == 81:
                    q81_loop = True
            d2_list.append(float(rep["distinct_2"]))
            d3_list.append(float(rep["distinct_3"]))
            if stats.decode_tok_s > 0.0:
                decode_list.append(stats.decode_tok_s)

            items.append(
                {
                    "question_id": p["question_id"],
                    "category": p["category"],
                    "distinct_2": rep["distinct_2"],
                    "distinct_3": rep["distinct_3"],
                    "is_degenerate_loop": rep["is_degenerate_loop"],
                    "generated_tokens": stats.generated_tokens,
                    "decode_tok_s": stats.decode_tok_s,
                    "preview": cleaned[:240],
                }
            )

        rec = {
            "keep_ratio": float(kr),
            "num_prompts": len(items),
            "loop_count": loops,
            "loop_rate": (loops / len(items)) if items else 0.0,
            "q81_is_loop": q81_loop,
            "mean_distinct_2": float(np.mean(d2_list)) if d2_list else 0.0,
            "mean_distinct_3": float(np.mean(d3_list)) if d3_list else 0.0,
            "median_decode_tok_s": float(np.median(decode_list)) if decode_list else 0.0,
            "items": items,
        }
        by_ratio.append(rec)
        print(
            f"[OpenGen | keep={kr:.2f}] loops={loops}/{len(items)} (Q81_loop={q81_loop}), "
            f"D2={rec['mean_distinct_2']:.3f}, D3={rec['mean_distinct_3']:.3f}, "
            f"decode={rec['median_decode_tok_s']:.1f} tok/s",
            flush=True,
        )

    return {"by_keep_ratio": by_ratio}


def run_drift_suite(
    streaming_model: StreamingExpertModel,
    keep_ratio: float,
    base_cfg: StreamingConfig,
    *,
    max_tokens: int = 160,
) -> dict[str, Any]:
    """Suite 4: Multi-turn same-topic vs topic-drift surgical hot-swap benchmark."""
    streaming_model.reset_to_cold()
    cfg = dataclasses.replace(base_cfg, keep_ratio=float(keep_ratio), enable_hot_swap=True)

    zeta = FICTIONAL_ICL_CASES[0]
    korsan = FICTIONAL_ICL_CASES[1]

    turn_specs = [
        {
            "turn_name": "turn1_zh_scifi_cold",
            "expected_regime": "cold_prefill",
            "user_message": (
                f"请阅读以下完全虚构的中文科幻材料并回答问题：\n\n{zeta['passage']}\n\n"
                f"问题：{zeta['questions'][0]['question']} 另外，{zeta['questions'][1]['question']}"
            ),
            "required_fact_groups": (
                zeta["questions"][0]["required_fact_groups"]
                + zeta["questions"][1]["required_fact_groups"]
            ),
        },
        {
            "turn_name": "turn2_zh_scifi_same_topic",
            "expected_regime": "same_topic",
            "user_message": f"继续基于刚才关于泽塔星的材料回答：{zeta['questions'][2]['question']}",
            "required_fact_groups": zeta["questions"][2]["required_fact_groups"],
        },
        {
            "turn_name": "turn3_en_archaeology_drift",
            "expected_regime": "topic_drift",
            "user_message": (
                "Now let us switch completely to an English fictional archaeology passage. "
                f"Read carefully and answer concisely:\n\n{korsan['passage']}\n\n"
                f"Questions: {korsan['questions'][0]['question']} "
                f"{korsan['questions'][1]['question']}"
            ),
            "required_fact_groups": (
                korsan["questions"][0]["required_fact_groups"]
                + korsan["questions"][1]["required_fact_groups"]
            ),
        },
        {
            "turn_name": "turn4_coding_reasoning_drift",
            "expected_regime": "topic_drift",
            "user_message": (
                "Switch topic again to logic and Python coding: "
                "1) In a race, if you overtake the second person, what is your new position? "
                "2) Write a concise Python function `two_sum(nums, target)` using a dictionary "
                "that returns the pair of indices summing to `target`."
            ),
            "required_fact_groups": [
                ["second", "2nd", "第二"],
                ["def two_sum"],
                ["return"],
            ],
        },
        {
            "turn_name": "turn5_cross_turn_recall",
            "expected_regime": "cross_topic_recall",
            "user_message": (
                "Final cross-topic memory check: without inventing facts, recall "
                "(a) the defense protocol name and percentage of servers saved on Zeta Star from Turn 1, and "
                "(b) the archaeologist's name, forging date, and glyph system name from Turn 3."
            ),
            "required_fact_groups": [
                ["光流盾"],
                ["85%"],
                ["Maren Halvorsen", "Halvorsen"],
                ["417 BCE", "417 B.C.", "417 BC"],
                ["Tidal Ledger"],
            ],
        },
    ]

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a precise bilingual assistant. Answer concisely and preserve exact "
                "proper nouns, numbers, and code syntax."
            ),
        }
    ]
    cache: list[Any] | None = None
    cached_ids: list[int] = []
    turn_logs: list[dict[str, Any]] = []
    gb = float(1024**3)

    for idx, spec in enumerate(turn_specs, start=1):
        messages.append({"role": "user", "content": spec["user_message"]})
        rendered = apply_chat_template_safe(
            streaming_model.tokenizer,
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_ids = encode_prompt_safe(streaming_model.tokenizer, rendered)

        if cache is not None:
            common = longest_common_prefix_len(cached_ids, full_ids)
            if common < len(cached_ids):
                to_trim = len(cached_ids) - common
                for c in cache:
                    if c is not None and hasattr(c, "trim"):
                        c.trim(to_trim)
                cached_ids = cached_ids[:common]
            delta_ids = full_ids[len(cached_ids) :]
            if not delta_ids and cached_ids:
                for c in cache:
                    if c is not None and hasattr(c, "trim"):
                        c.trim(1)
                delta_ids = [cached_ids.pop()]
        else:
            delta_ids = full_ids

        res = streaming_model.generate(
            delta_ids,
            max_tokens=max_tokens,
            cache=cache,
            config=cfg,
            return_state=True,
        )
        assert isinstance(res, tuple)
        stats, cache, fed_tokens = res
        cached_ids.extend(fed_tokens)

        clean_reply = strip_thinking_block(stats.text)
        messages.append({"role": "assistant", "content": clean_reply})

        score = score_fictional_answer(clean_reply, spec["required_fact_groups"])
        rep = compute_repetition_metrics(clean_reply, token_ids=stats.emitted_token_ids)

        log = {
            "turn_idx": idx,
            "turn_name": spec["turn_name"],
            "expected_regime": spec["expected_regime"],
            "delta_tokens": len(delta_ids),
            "generated_tokens": stats.generated_tokens,
            "active_gb": stats.post_prefill_active_bytes / gb,
            "peak_uma_gb": stats.peak_uma_bytes / gb,
            "resident_weight_gb": stats.resident_weight_bytes / gb,
            "swapped_experts": stats.total_swapped_experts,
            "resident_experts": stats.total_resident_experts,
            "swapped_pct": stats.swapped_fraction * 100.0,
            "io_read_mb": stats.io_read_bytes / (1024.0 * 1024.0),
            "io_time_ms": stats.io_time_s * 1000.0,
            "decode_tok_s": stats.decode_tok_s,
            "matched_facts": score["matched_facts"],
            "total_facts": score["total_facts"],
            "fact_recall": score["fact_recall"],
            "missing_groups": score["missing_groups"],
            "is_degenerate_loop": rep["is_degenerate_loop"],
            "reply_preview": clean_reply[:240],
        }
        turn_logs.append(log)
        print(
            f"[Drift T{idx} {spec['turn_name']}] recall={log['fact_recall']*100:.1f}% "
            f"({log['matched_facts']}/{log['total_facts']}), swap={log['swapped_pct']:.1f}% "
            f"({log['swapped_experts']}/{log['resident_experts']}), "
            f"io={log['io_read_mb']:.1f}MB/{log['io_time_ms']:.1f}ms, "
            f"active={log['active_gb']:.3f}GB, peak={log['peak_uma_gb']:.3f}GB, "
            f"decode={log['decode_tok_s']:.1f} tok/s",
            flush=True,
        )

    del cache
    gc.collect()

    total_matched = sum(t["matched_facts"] for t in turn_logs)
    total_facts = sum(t["total_facts"] for t in turn_logs)
    return {
        "keep_ratio": float(keep_ratio),
        "drift_ratio": float(cfg.drift_ratio),
        "max_swap_frac": float(cfg.max_swap_frac),
        "overall_fact_recall": (total_matched / total_facts) if total_facts > 0 else 1.0,
        "matched_facts": total_matched,
        "total_facts": total_facts,
        "max_peak_uma_gb": max(t["peak_uma_gb"] for t in turn_logs) if turn_logs else 0.0,
        "turns": turn_logs,
    }


def run_dual_emptiness_suite(
    streaming_model: StreamingExpertModel,
    keep_ratio: float,
    base_cfg: StreamingConfig,
    *,
    context_len: int = 8192,
    kv_keep_ratio: float = 0.20,
    max_tokens: int = 128,
    enable_pld: bool = False,
) -> dict[str, Any]:
    """Suite 5: Dual-Emptiness Synergy (``streaming_expert`` + ``kv_sparsity`` at 8K context)."""
    prompt_ids, needle_meta = build_dual_needle_prompt_ids(
        streaming_model.tokenizer,
        target_tokens=context_len,
        depth=0.5,
    )
    cfg = dataclasses.replace(base_cfg, keep_ratio=float(keep_ratio))
    kv_cfg = KVSparsityConfig(
        mode="post_prefill",
        policy="pyramid",
        keep_ratio=float(kv_keep_ratio),
        sink_size=4,
        recent_size=64,
        obs_window=32,
        enable_pld=bool(enable_pld),
    )

    gb = float(1024**3)
    mb = 1024.0 * 1024.0

    # 1. Streaming Expert ONLY (Full KV at 8K).
    streaming_model.reset_to_cold()
    st_only = streaming_model.generate(
        prompt_ids,
        max_tokens=max_tokens,
        config=cfg,
        kv_sparsity_config=None,
        enable_pld=False,
    )
    sc_only = score_fictional_answer(st_only.text, needle_meta["required_fact_groups"])
    rep_only = compute_repetition_metrics(
        sc_only["cleaned_answer"], token_ids=st_only.emitted_token_ids
    )

    # 2. Dual-Emptiness (Streaming Expert + KV Sparsity PyramidKV + optional PLD).
    streaming_model.reset_to_cold()
    st_dual = streaming_model.generate(
        prompt_ids,
        max_tokens=max_tokens,
        config=cfg,
        kv_sparsity_config=kv_cfg,
        enable_pld=bool(enable_pld),
    )
    sc_dual = score_fictional_answer(st_dual.text, needle_meta["required_fact_groups"])
    rep_dual = compute_repetition_metrics(
        sc_dual["cleaned_answer"], token_ids=st_dual.emitted_token_ids
    )

    kv_reduction_pct = (
        (1.0 - (st_dual.kv_bytes / float(st_only.kv_bytes))) * 100.0
        if st_only.kv_bytes > 0
        else 0.0
    )

    out = {
        "context_tokens": needle_meta["actual_tokens"],
        "weight_keep_ratio": float(keep_ratio),
        "kv_keep_ratio": float(kv_keep_ratio),
        "pld_enabled": bool(enable_pld),
        "streaming_only": {
            "resident_weight_gb": st_only.resident_weight_bytes / gb,
            "kv_mb": st_only.kv_bytes / mb,
            "active_gb": st_only.post_prefill_active_bytes / gb,
            "peak_uma_gb": st_only.peak_uma_bytes / gb,
            "prefill_s": st_only.prefill_s,
            "decode_tok_s": st_only.decode_tok_s,
            "fact_recall": sc_only["fact_recall"],
            "matched_facts": sc_only["matched_facts"],
            "total_facts": sc_only["total_facts"],
            "is_degenerate_loop": rep_only["is_degenerate_loop"],
        },
        "dual_emptiness": {
            "resident_weight_gb": st_dual.resident_weight_bytes / gb,
            "kv_mb": st_dual.kv_bytes / mb,
            "kv_reduction_pct": kv_reduction_pct,
            "active_gb": st_dual.post_prefill_active_bytes / gb,
            "peak_uma_gb": st_dual.peak_uma_bytes / gb,
            "prefill_s": st_dual.prefill_s,
            "decode_tok_s": st_dual.decode_tok_s,
            "decode_speedup_vs_stream_only": (
                st_dual.decode_tok_s / st_only.decode_tok_s
                if st_only.decode_tok_s > 0.0
                else 0.0
            ),
            "fact_recall": sc_dual["fact_recall"],
            "matched_facts": sc_dual["matched_facts"],
            "total_facts": sc_dual["total_facts"],
            "is_degenerate_loop": rep_dual["is_degenerate_loop"],
            "pld_acceptance_rate": st_dual.pld_acceptance_rate,
        },
    }
    print(
        f"[Dual-Emptiness | L={needle_meta['actual_tokens']}] "
        f"stream_only: active={out['streaming_only']['active_gb']:.3f}GB, "
        f"kv={out['streaming_only']['kv_mb']:.0f}MB, recall={sc_only['fact_recall']*100:.1f}%, "
        f"dec={st_only.decode_tok_s:.1f} tok/s | "
        f"dual: active={out['dual_emptiness']['active_gb']:.3f}GB, "
        f"kv={out['dual_emptiness']['kv_mb']:.0f}MB (-{kv_reduction_pct:.1f}%), "
        f"recall={sc_dual['fact_recall']*100:.1f}%, dec={st_dual.decode_tok_s:.1f} tok/s",
        flush=True,
    )
    return out


def render_eval_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown report for ``eval_streaming`` results."""
    lines = [
        "# Illmined Streaming Contextual Expert Residency Evaluation",
        "",
        f"- **Timestamp (UTC)**: `{report.get('timestamp_utc', 'n/a')}`",
        f"- **Store**: `{report.get('store_dir', 'n/a')}`",
        f"- **Base Model**: `{report.get('base_model', 'n/a')}`",
        f"- **Keep Ratios**: `{report.get('keep_ratios', [])}` | **Policy**: `{report.get('policy', 'progressive')}`",
        "",
    ]

    mem = report.get("memory")
    if mem:
        lines.extend(
            [
                "## Suite 1: Memory & Speed vs Full Q4 Baseline",
                "",
                "| Mode | Weight (GB) | Cold Active (GB) | Post-Prefill Active (GB) | Peak UMA (GB) | RSS (GB) | SSD I/O (MB / ms) | Decode (tok/s) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        base = report.get("baseline_q4")
        if base:
            lines.append(
                f"| Full Q4 Baseline | {base['weight_gb']:.3f} | {base['cold_active_gb']:.3f} "
                f"| {base['post_prefill_active_gb']:.3f} | {base['peak_uma_gb']:.3f} "
                f"| {base['rss_gb']:.3f} | 0 / 0 | {base['decode_tok_s']:.1f} |"
            )
        for r in mem.get("streaming_runs", []):
            lines.append(
                f"| Streaming keep={r['keep_ratio']:.2f} | {r['resident_weight_gb']:.3f} "
                f"| {r['cold_active_gb']:.3f} | {r['post_prefill_active_gb']:.3f} "
                f"| {r['peak_uma_gb']:.3f} | {r['rss_gb']:.3f} "
                f"| {r['io_read_mb']:.0f} / {r['io_time_ms']:.0f} | {r['decode_tok_s']:.1f} |"
            )
        lines.append("")

    icl = report.get("icl")
    if icl:
        lines.extend(
            [
                "## Suite 2: Fictional ICL Blind Test",
                "",
                "| Keep Ratio | Overall Recall | Dev Recall | Holdout Recall | Exact Pass | Loops | Active (GB) | Peak UMA (GB) | Decode (tok/s) |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in icl.get("by_keep_ratio", []):
            ho = f"{r['holdout_fact_recall']*100:.1f}%" if r["holdout_fact_recall"] is not None else "n/a"
            lines.append(
                f"| {r['keep_ratio']:.2f} | {r['overall_fact_recall']*100:.1f}% ({r['matched_facts']}/{r['total_facts']}) "
                f"| {r['dev_fact_recall']*100:.1f}% | {ho} "
                f"| {r['passed_questions']}/{r['total_questions']} | {r['loop_count']} "
                f"| {r['mean_active_gb']:.3f} | {r['max_peak_uma_gb']:.3f} | {r['median_decode_tok_s']:.1f} |"
            )
        lines.append("")

    og = report.get("opengen")
    if og:
        lines.extend(
            [
                "## Suite 3: Open-Gen Anti-Loop (MT-Bench Q81–Q83, Q101–Q103)",
                "",
                "| Keep Ratio | Loops | Q81 Loop? | Mean Distinct-2 | Mean Distinct-3 | Decode (tok/s) |",
                "|---:|---:|---|---:|---:|---:|",
            ]
        )
        for r in og.get("by_keep_ratio", []):
            lines.append(
                f"| {r['keep_ratio']:.2f} | {r['loop_count']}/{r['num_prompts']} "
                f"| {r['q81_is_loop']} | {r['mean_distinct_2']:.3f} | {r['mean_distinct_3']:.3f} "
                f"| {r['median_decode_tok_s']:.1f} |"
            )
        lines.append("")

    drift = report.get("drift")
    if drift:
        lines.extend(
            [
                f"## Suite 4: Multi-Turn Topic-Drift Hot-Swap (keep={drift['keep_ratio']:.2f})",
                "",
                "| Turn | Regime | Recall | Swapped % | SSD I/O (MB / ms) | Active (GB) | Peak UMA (GB) | Decode (tok/s) |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for t in drift.get("turns", []):
            lines.append(
                f"| T{t['turn_idx']} `{t['turn_name']}` | `{t['expected_regime']}` "
                f"| {t['fact_recall']*100:.1f}% ({t['matched_facts']}/{t['total_facts']}) "
                f"| {t['swapped_pct']:.1f}% | {t['io_read_mb']:.1f} / {t['io_time_ms']:.1f} "
                f"| {t['active_gb']:.3f} | {t['peak_uma_gb']:.3f} | {t['decode_tok_s']:.1f} |"
            )
        lines.append("")

    dual = report.get("dual")
    if dual:
        so = dual["streaming_only"]
        du = dual["dual_emptiness"]
        lines.extend(
            [
                f"## Suite 5: Dual-Emptiness Synergy (L={dual['context_tokens']}, weight_keep={dual['weight_keep_ratio']:.2f}, kv_keep={dual['kv_keep_ratio']:.2f})",
                "",
                "| Mode | Weight (GB) | KV (MB) | Active (GB) | Peak UMA (GB) | Recall | Decode (tok/s) |",
                "|---|---:|---:|---:|---:|---:|---:|",
                f"| Streaming Expert Only | {so['resident_weight_gb']:.3f} | {so['kv_mb']:.1f} | {so['active_gb']:.3f} | {so['peak_uma_gb']:.3f} | {so['fact_recall']*100:.1f}% ({so['matched_facts']}/{so['total_facts']}) | {so['decode_tok_s']:.1f} |",
                f"| Dual-Emptiness (+KV Sparsity) | {du['resident_weight_gb']:.3f} | {du['kv_mb']:.1f} (-{du['kv_reduction_pct']:.1f}%) | {du['active_gb']:.3f} | {du['peak_uma_gb']:.3f} | {du['fact_recall']*100:.1f}% ({du['matched_facts']}/{du['total_facts']}) | {du['decode_tok_s']:.1f} ({du['decode_speedup_vs_stream_only']:.2f}x) |",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate streaming_expert on Memory, Fictional ICL, Open-Gen, Topic Drift, and Dual-Emptiness."
    )
    parser.add_argument("--store", type=str, required=True, help="Exported streaming_expert store dir.")
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Optional HF ID / local path for Full Q4 baseline comparison in memory suite.",
    )
    parser.add_argument(
        "--keep-ratios",
        type=str,
        default="0.50,0.40",
        help="Comma-separated streaming keep ratios (default: 0.50,0.40).",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["memory", "icl", "opengen", "drift", "dual", "all"],
        help="Evaluation suite to run (default: all).",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default="progressive",
        choices=["progressive", "uniform"],
        help="Layer keep-count policy (default: progressive).",
    )
    parser.add_argument("--max-tokens", type=int, default=160, help="Max generated tokens per prompt.")
    parser.add_argument("--drift-ratio", type=float, default=1.25, help="Hot-swap drift ratio.")
    parser.add_argument("--max-swap-frac", type=float, default=0.25, help="Max fraction swapped per turn.")
    parser.add_argument(
        "--dual-context-len",
        type=int,
        default=8192,
        help="Target context length for Dual-Emptiness suite (default: 8192).",
    )
    parser.add_argument(
        "--kv-keep-ratio",
        type=float,
        default=0.20,
        help="PyramidKV keep ratio for Dual-Emptiness suite (default: 0.20).",
    )
    parser.add_argument("--enable-pld", action="store_true", help="Enable PLD in Dual-Emptiness suite.")
    parser.add_argument(
        "--no-output-scale",
        action="store_true",
        help="Disable online residual-projection scalar compensation (alpha_l) for ablation.",
    )
    parser.add_argument(
        "--dense-turn-threshold",
        type=int,
        default=64,
        help="New-token threshold triggering Dense Streaming Prefill on follow-up turns (default: 64).",
    )
    parser.add_argument("--fast", action="store_true", help="Fast smoke subset (dev ICL, 2 opengen).")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional explicit JSON output path (defaults into streaming_expert/outputs/).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    keep_ratios = [float(x.strip()) for x in args.keep_ratios.split(",") if x.strip()]
    if not keep_ratios:
        raise ValueError("--keep-ratios must specify at least one float")

    base_cfg = StreamingConfig(
        keep_ratio=keep_ratios[0],
        policy=args.policy,
        drift_ratio=args.drift_ratio,
        max_swap_frac=args.max_swap_frac,
        enable_output_scale=not args.no_output_scale,
        dense_turn_token_threshold=args.dense_turn_threshold,
    )

    streaming_model = StreamingExpertModel.load(args.store, config=base_cfg)
    base_model_id = args.base_model or str(streaming_model.manifest.get("base_model", ""))
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "timestamp_utc": ts,
        "store_dir": str(args.store),
        "base_model": base_model_id,
        "keep_ratios": keep_ratios,
        "policy": args.policy,
        "suite": args.suite,
        "manifest_footprint": streaming_model.manifest.get("footprint", {}),
    }

    suites = (
        ["memory", "icl", "opengen", "drift", "dual"]
        if args.suite == "all"
        else [args.suite]
    )

    mem_prompt_ids: list[int] | None = None
    if "memory" in suites:
        mem_prompt_ids = build_fixed_length_prompt_ids(streaming_model.tokenizer, 512)
        report["memory"] = run_memory_suite(
            streaming_model,
            keep_ratios,
            base_cfg,
            prefill_tokens=512,
            decode_tokens=128,
        )

    if "icl" in suites:
        report["icl"] = run_icl_suite(
            streaming_model,
            keep_ratios,
            base_cfg,
            max_tokens=args.max_tokens,
            fast=args.fast,
        )

    if "opengen" in suites:
        report["opengen"] = run_opengen_suite(
            streaming_model,
            keep_ratios,
            base_cfg,
            max_tokens=max(args.max_tokens, 256),
            fast=args.fast,
        )

    if "drift" in suites:
        report["drift"] = run_drift_suite(
            streaming_model,
            keep_ratio=keep_ratios[0],
            base_cfg=base_cfg,
            max_tokens=args.max_tokens,
        )

    if "dual" in suites:
        report["dual"] = run_dual_emptiness_suite(
            streaming_model,
            keep_ratio=keep_ratios[0],
            base_cfg=base_cfg,
            context_len=int(args.dual_context_len),
            kv_keep_ratio=args.kv_keep_ratio,
            max_tokens=min(args.max_tokens, 128),
            enable_pld=args.enable_pld,
        )

    # Release streaming model BEFORE loading Full Q4 baseline so memory measurements stay isolated.
    bits = streaming_model.bits
    group_size = streaming_model.group_size
    streaming_model.close()
    del streaming_model
    gc.collect()

    if "memory" in suites and base_model_id and mem_prompt_ids is not None:
        report["baseline_q4"] = _measure_full_q4_baseline(
            base_model_id,
            mem_prompt_ids,
            bits=bits,
            group_size=group_size,
            decode_tokens=128,
        )

    markdown = render_eval_markdown(report)
    print("\n" + markdown, flush=True)

    out_json = (
        Path(args.output)
        if args.output
        else DEFAULT_OUTPUT_DIR / f"eval_streaming_{args.suite}_{ts}.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    out_md = out_json.with_suffix(".md")
    out_md.write_text(markdown, encoding="utf-8")
    print(f"[eval_streaming] Saved JSON: {out_json}", flush=True)
    print(f"[eval_streaming] Saved Markdown: {out_md}", flush=True)
    return report


if __name__ == "__main__":
    main()

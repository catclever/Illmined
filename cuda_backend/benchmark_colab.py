"""Colab G4 / Local Mac Evaluation CLI for PyTorch+CUDA Dual-Emptiness (`cuda_backend/`).

Runnable locally on CPU/MPS (e.g., ``Qwen/Qwen3-1.7B --fast``) and drop-in ready
for NVIDIA Colab G4 (96 GB RTX PRO 6000 Blackwell) with ``Qwen3-32B`` BF16
(``--offload-mode pinned_cpu``) or ``Qwen2.5-72B-Instruct`` BF16
(``--offload-mode disk_safetensors``).

Reuses Illmined's contamination-proof Fictional ICL, NIAH, Multi-Turn, and
Repetition evaluation suites directly as Single Source of Truth.

Example usage:
    .venv/bin/python -m cuda_backend.benchmark_colab \\
        --model Qwen/Qwen3-1.7B --device auto --dtype auto \\
        --offload-mode pinned_cpu --weight-keep 0.55 --kv-keep 0.20 \\
        --suite all --fast
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
from pathlib import Path
from typing import Any, Sequence

from kv_sparsity.eval_long_context import (
    build_multiturn_stress_script,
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
from structural_pruning.eval.metrics import compute_repetition_metrics

from .hybrid_factory import load_dual_emptiness_model
from .kv_cache import TorchKVSparsityConfig
from .model import (
    DualEmptinessTorchModel,
    MultiTurnTorchSession,
    _encode_prompt_safe,
    resolve_torch_device,
    resolve_torch_dtype,
)
from .streaming_mlp import TorchWeightSparsityConfig, recommended_keep_ratio

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

_OPENGEN_PROMPTS: list[dict[str, Any]] = [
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
            "'Quarterly Financial Report' you prepared. Keep it short and clear."
        ),
    },
    {
        "question_id": 83,
        "category": "writing",
        "prompt": (
            "Develop a concise outline comparing two popular smartphone models "
            "across features, performance, and user experience in under 180 words."
        ),
    },
    {
        "question_id": 101,
        "category": "reasoning",
        "prompt": (
            "Imagine you are participating in a race with a group of people. If you "
            "have just overtaken the second person, what's your current position? "
            "Where is the person you just overtook?"
        ),
    },
    {
        "question_id": 102,
        "category": "reasoning",
        "prompt": (
            "You can see a beautiful red house to your left and a greenhouse to your "
            "right, and a pink house in front. Where is the White House?"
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


def _slugify_model(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name).strip("_") or "model"


def _decode_safe(tokenizer: Any, token_ids: Sequence[int]) -> str:
    if not token_ids:
        return ""
    try:
        return tokenizer.decode(list(token_ids), skip_special_tokens=True)
    except TypeError:
        return tokenizer.decode(list(token_ids))


def _collect_stop_ids(tokenizer: Any) -> set[int]:
    stop_ids: set[int] = set()
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        stop_ids.add(eos)
    elif isinstance(eos, (list, tuple, set)):
        stop_ids |= {int(x) for x in eos if x is not None}
    return stop_ids


def run_memory_suite(
    model: DualEmptinessTorchModel,
    tokenizer: Any,
    weight_cfg: TorchWeightSparsityConfig,
    kv_cfg: TorchKVSparsityConfig,
    *,
    fast: bool = False,
    max_tokens: int = 64,
) -> dict[str, Any]:
    """Measure cold-start footprint, Prefill peak/resident/I/O, and Decode speed."""
    corpus = load_haystack_corpus()
    target_len = 256 if fast else 2048
    seed_tokens = encode_corpus_tokens_chunked(
        tokenizer, corpus, max_tokens_needed=target_len + 64
    )
    prompt_ids = seed_tokens[:target_len]
    if not prompt_ids:
        prompt_ids = _encode_prompt_safe(tokenizer, "Summarize modern computing architecture.")

    gen_tokens = min(32 if fast else max_tokens, max_tokens)
    model.clear_streaming_mlps()
    out = model.generate(
        prompt_ids,
        max_tokens=gen_tokens,
        stop_token_ids=_collect_stop_ids(tokenizer),
        weight_cfg=weight_cfg,
        kv_cfg=kv_cfg,
    )
    tel = out["telemetry"]
    return {
        "prompt_tokens": int(tel["prompt_tokens"]),
        "generated_tokens": int(tel["generated_tokens"]),
        "cold_weight_gb": tel["cold_weight_bytes"] / (1024**3),
        "cold_device_gb": tel["cold_device_bytes"] / (1024**3),
        "resident_weight_gb": tel["resident_weight_bytes"] / (1024**3),
        "streaming_mlp_gb": tel["streaming_mlp_bytes"] / (1024**3),
        "post_prefill_device_gb": tel["post_prefill_device_bytes"] / (1024**3),
        "peak_device_gb": tel["peak_device_bytes"] / (1024**3),
        "kv_mb": tel["kv_bytes"] / (1024**2),
        "peak_kv_mb": tel["peak_kv_bytes"] / (1024**2),
        "host_rss_gb": tel["host_rss_bytes"] / (1024**3),
        "host_store_weight_gb": tel["host_store_weight_bytes"] / (1024**3),
        "pinned_staging_gb": tel.get("pinned_staging_bytes", 0) / (1024**3),
        "transfer_mb": float(tel["transfer_mb"]),
        "transfer_ms": float(tel["transfer_ms"]),
        "staging_copy_ms": float(tel.get("staging_copy_ms", 0.0)),
        "disk_read_mb": float(tel["disk_read_mb"]),
        "disk_read_ms": float(tel["disk_read_ms"]),
        "prefill_s": float(tel["prefill_s"]),
        "prefill_tok_s": float(tel["prefill_tok_s"]),
        "decode_tok_s": float(tel["decode_tok_s"]),
        "mean_alpha": float(tel["mean_alpha"]),
    }


def run_icl_suite(
    model: DualEmptinessTorchModel,
    tokenizer: Any,
    weight_cfg: TorchWeightSparsityConfig,
    kv_cfg: TorchKVSparsityConfig,
    *,
    fast: bool = False,
    max_tokens: int = 96,
) -> dict[str, Any]:
    """Run contamination-proof Fictional ICL Blind Test (Dev + Holdout)."""
    cases = [c for c in FICTIONAL_ICL_CASES if (not fast or c["split"] == "dev")]
    if fast:
        cases = cases[:2]

    stop_ids = _collect_stop_ids(tokenizer)
    records: list[dict[str, Any]] = []
    matched_total = 0
    facts_total = 0
    exact_total = 0
    loops_total = 0

    for case in cases:
        questions = case["questions"][:1] if fast else case["questions"]
        for q_item in questions:
            prompt_str = format_fictional_prompt(
                case["passage"],
                q_item["question"],
                tokenizer=tokenizer,
                language=case["language"],
            )
            prompt_ids = _encode_prompt_safe(tokenizer, prompt_str)
            out = model.generate(
                prompt_ids,
                max_tokens=max_tokens,
                stop_token_ids=stop_ids,
                weight_cfg=weight_cfg,
                kv_cfg=kv_cfg,
            )
            raw_text = _decode_safe(tokenizer, out["token_ids"])
            score = score_fictional_answer(raw_text, q_item["required_fact_groups"])
            rep = compute_repetition_metrics(score["cleaned_answer"], out["token_ids"])

            matched_total += int(score["matched_facts"])
            facts_total += int(score["total_facts"])
            exact_total += int(bool(score["exact_pass"]))
            loops_total += int(bool(rep["is_degenerate_loop"]))

            records.append(
                {
                    "case_id": case["case_id"],
                    "split": case["split"],
                    "question_id": q_item["question_id"],
                    "matched_facts": score["matched_facts"],
                    "total_facts": score["total_facts"],
                    "fact_recall": score["fact_recall"],
                    "exact_pass": score["exact_pass"],
                    "is_degenerate_loop": rep["is_degenerate_loop"],
                    "distinct_2": rep["distinct_2"],
                    "distinct_3": rep["distinct_3"],
                    "decode_tok_s": out["telemetry"]["decode_tok_s"],
                    "answer": score["cleaned_answer"][:400],
                }
            )

    return {
        "num_questions": len(records),
        "matched_facts": matched_total,
        "total_facts": facts_total,
        "fact_recall": (matched_total / facts_total) if facts_total > 0 else 0.0,
        "exact_pass_count": exact_total,
        "exact_pass_rate": (exact_total / len(records)) if records else 0.0,
        "degenerate_loops": loops_total,
        "records": records,
    }


def run_niah_suite(
    model: DualEmptinessTorchModel,
    tokenizer: Any,
    weight_cfg: TorchWeightSparsityConfig,
    kv_cfg: TorchKVSparsityConfig,
    *,
    target_length: int = 8192,
    fast: bool = False,
    max_tokens: int = 96,
) -> dict[str, Any]:
    """Run Fictional Needle-in-a-Haystack under Dual-Emptiness (post_prefill default)."""
    corpus = load_haystack_corpus()
    eff_len = min(target_length, 1024) if fast else int(target_length)
    corpus_tokens = encode_corpus_tokens_chunked(
        tokenizer, corpus, max_tokens_needed=eff_len + 512
    )
    cases = FICTIONAL_ICL_CASES[:1] if fast else FICTIONAL_ICL_CASES[:2]
    depths = (0.50,) if fast else (0.10, 0.50, 0.90)
    stop_ids = _collect_stop_ids(tokenizer)

    records: list[dict[str, Any]] = []
    matched_total = 0
    facts_total = 0
    exact_total = 0

    for case in cases:
        q_item = case["questions"][0]
        for depth in depths:
            prompt_ids, depth_meta = build_needle_haystack_prompt(
                tokenizer,
                corpus_tokens,
                case,
                q_item,
                target_total_tokens=eff_len,
                depth=depth,
            )
            out = model.generate(
                prompt_ids,
                max_tokens=max_tokens,
                stop_token_ids=stop_ids,
                weight_cfg=weight_cfg,
                kv_cfg=kv_cfg,
            )
            raw_text = _decode_safe(tokenizer, out["token_ids"])
            score = score_fictional_answer(raw_text, q_item["required_fact_groups"])
            tel = out["telemetry"]

            matched_total += int(score["matched_facts"])
            facts_total += int(score["total_facts"])
            exact_total += int(bool(score["exact_pass"]))

            records.append(
                {
                    "case_id": case["case_id"],
                    "depth": float(depth),
                    "prompt_tokens": int(depth_meta["prompt_tokens"]),
                    "matched_facts": score["matched_facts"],
                    "total_facts": score["total_facts"],
                    "fact_recall": score["fact_recall"],
                    "exact_pass": score["exact_pass"],
                    "kv_mb": tel["kv_bytes"] / (1024**2),
                    "peak_kv_mb": tel["peak_kv_bytes"] / (1024**2),
                    "decode_tok_s": tel["decode_tok_s"],
                    "answer": score["cleaned_answer"][:300],
                }
            )

    return {
        "target_length": eff_len,
        "num_trials": len(records),
        "matched_facts": matched_total,
        "total_facts": facts_total,
        "fact_recall": (matched_total / facts_total) if facts_total > 0 else 0.0,
        "exact_pass_rate": (exact_total / len(records)) if records else 0.0,
        "records": records,
    }


def run_opengen_suite(
    model: DualEmptinessTorchModel,
    tokenizer: Any,
    weight_cfg: TorchWeightSparsityConfig,
    kv_cfg: TorchKVSparsityConfig,
    *,
    fast: bool = False,
    max_tokens: int = 128,
    enforce_floor: bool = True,
) -> dict[str, Any]:
    """Run MT-Bench open-gen writing & reasoning with Graveyard-Law keep>=0.75 guard."""
    floor = recommended_keep_ratio("open_gen")
    eff_keep = max(float(weight_cfg.keep_ratio), floor) if enforce_floor else float(weight_cfg.keep_ratio)
    opengen_w_cfg = TorchWeightSparsityConfig(
        keep_ratio=eff_keep,
        policy=weight_cfg.policy,
        granularity=weight_cfg.granularity,
        bos_weight=weight_cfg.bos_weight,
        tail_window=weight_cfg.tail_window,
        tail_weight=weight_cfg.tail_weight,
        enable_output_scale=weight_cfg.enable_output_scale,
        min_alpha=weight_cfg.min_alpha,
        max_alpha=weight_cfg.max_alpha,
        offload_mode=weight_cfg.offload_mode,
        prefill_chunk_size=weight_cfg.prefill_chunk_size,
    )

    prompts = _OPENGEN_PROMPTS[:2] if fast else _OPENGEN_PROMPTS
    stop_ids = _collect_stop_ids(tokenizer)
    records: list[dict[str, Any]] = []
    loops = 0

    for item in prompts:
        rendered = apply_chat_template_safe(
            tokenizer,
            [{"role": "user", "content": item["prompt"]}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = _encode_prompt_safe(tokenizer, rendered)
        out = model.generate(
            prompt_ids,
            max_tokens=min(64, max_tokens) if fast else max_tokens,
            stop_token_ids=stop_ids,
            weight_cfg=opengen_w_cfg,
            kv_cfg=kv_cfg,
        )
        raw_text = strip_thinking_block(_decode_safe(tokenizer, out["token_ids"]))
        rep = compute_repetition_metrics(raw_text, out["token_ids"])
        loops += int(bool(rep["is_degenerate_loop"]))
        records.append(
            {
                "question_id": item["question_id"],
                "category": item["category"],
                "distinct_2": rep["distinct_2"],
                "distinct_3": rep["distinct_3"],
                "is_degenerate_loop": rep["is_degenerate_loop"],
                "decode_tok_s": out["telemetry"]["decode_tok_s"],
                "output_preview": raw_text[:400],
            }
        )

    n = max(1, len(records))
    return {
        "effective_weight_keep": eff_keep,
        "num_prompts": len(records),
        "degenerate_loops": loops,
        "mean_distinct_2": sum(r["distinct_2"] for r in records) / n,
        "mean_distinct_3": sum(r["distinct_3"] for r in records) / n,
        "records": records,
    }


def run_multiturn_suite(
    model: DualEmptinessTorchModel,
    tokenizer: Any,
    weight_cfg: TorchWeightSparsityConfig,
    kv_cfg: TorchKVSparsityConfig,
    *,
    fast: bool = False,
) -> dict[str, Any]:
    """Run multi-turn stress conversation (implant -> distractors -> early recall)."""
    corpus = load_haystack_corpus()
    if fast:
        script = build_multiturn_stress_script(
            corpus,
            num_turns=5,
            distractor_chars_per_turn=400,
            case_ids=("zeta_crystal_plague", "korsan_amber_tablet"),
        )
    else:
        script = build_multiturn_stress_script(
            corpus,
            num_turns=12,
            distractor_chars_per_turn=2000,
        )

    mt_kv_cfg = TorchKVSparsityConfig(
        mode=kv_cfg.mode,
        policy=kv_cfg.policy,
        budget=kv_cfg.budget if kv_cfg.budget is not None else (512 if fast else 2048),
        keep_ratio=None if kv_cfg.mode != "full" else 1.0,
        sink_size=kv_cfg.sink_size,
        recent_size=kv_cfg.recent_size,
        obs_window=kv_cfg.obs_window,
        chunk_obs_window=kv_cfg.chunk_obs_window,
        pool_kernel=kv_cfg.pool_kernel,
        pool_mode=kv_cfg.pool_mode,
        blend_mode="max_decay",
        hist_decay=0.90,
        norm_mode="active_mean",
    )

    session = MultiTurnTorchSession(
        model,
        tokenizer=tokenizer,
        weight_cfg=weight_cfg,
        kv_cfg=mt_kv_cfg,
        system_prompt=script["system_prompt"],
    )

    turn_records: list[dict[str, Any]] = []
    matched_total = 0
    facts_total = 0
    exact_total = 0
    recall_count = 0

    for turn in script["turns"]:
        out = session.chat_turn(
            turn["user_message"],
            max_tokens=int(turn.get("max_tokens", 64)),
            use_chunk_obs_for_kv=False,
        )
        tel = out["telemetry"]
        rec: dict[str, Any] = {
            "turn_index": tel["turn_index"],
            "phase": turn["phase"],
            "used_dense_prefill": tel["used_dense_prefill"],
            "prompt_tokens": tel["prompt_tokens"],
            "logical_offset": tel["final_logical_offset"],
            "mean_physical_kv_len": tel["mean_physical_kv_len"],
            "kv_mb": tel["final_kv_bytes"] / (1024**2),
            "transfer_mb": tel["transfer_mb"],
            "decode_tok_s": tel["decode_tok_s"],
        }
        if turn["phase"] == "recall":
            score = score_fictional_answer(out["text"], turn["required_fact_groups"])
            matched_total += int(score["matched_facts"])
            facts_total += int(score["total_facts"])
            exact_total += int(bool(score["exact_pass"]))
            recall_count += 1
            rec.update(
                {
                    "case_id": turn["case_id"],
                    "fact_recall": score["fact_recall"],
                    "exact_pass": score["exact_pass"],
                    "answer": score["cleaned_answer"][:300],
                }
            )
        turn_records.append(rec)

    return {
        "num_turns": len(turn_records),
        "recall_turns": recall_count,
        "matched_facts": matched_total,
        "total_facts": facts_total,
        "fact_recall": (matched_total / facts_total) if facts_total > 0 else 0.0,
        "exact_pass_rate": (exact_total / recall_count) if recall_count > 0 else 0.0,
        "final_logical_offset": turn_records[-1]["logical_offset"] if turn_records else 0,
        "final_kv_mb": turn_records[-1]["kv_mb"] if turn_records else 0.0,
        "turns": turn_records,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a structured JSON benchmark report into clean Markdown."""
    meta = report["meta"]
    lines = [
        f"# Dual-Emptiness PyTorch/CUDA Benchmark: `{meta['model']}`",
        "",
        f"- **Timestamp**: `{meta['timestamp']}`",
        f"- **Device / Dtype**: `{meta['device']}` / `{meta['dtype']}`",
        f"- **Offload Mode**: `{meta['offload_mode']}`",
        f"- **Weight Keep / KV Keep (Mode)**: `{meta['weight_keep']}` / `{meta['kv_keep']}` (`{meta['kv_mode']}`)",
        f"- **Protected Boundary Layers**: `first={meta['protect_first']}, last={meta['protect_last']}`",
        "",
    ]

    suites = report.get("suites", {})
    if "memory" in suites:
        m = suites["memory"]
        lines.extend(
            [
                "## 1. Memory, I/O & Speed",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Cold Weight / Device | {m['cold_weight_gb']:.3f} GB / {m['cold_device_gb']:.3f} GB |",
                f"| Post-Prefill Resident Weight / Device | {m['resident_weight_gb']:.3f} GB / {m['post_prefill_device_gb']:.3f} GB |",
                f"| Peak Device Memory | {m['peak_device_gb']:.3f} GB |",
                f"| Resident KV / Peak KV | {m['kv_mb']:.2f} MB / {m['peak_kv_mb']:.2f} MB |",
                f"| Host Store RAM / Process RSS | {m['host_store_weight_gb']:.3f} GB / {m['host_rss_gb']:.3f} GB |",
                f"| H2D Transfer / Disk Read | {m['transfer_mb']:.1f} MB ({m['transfer_ms']:.1f} ms) / {m['disk_read_mb']:.1f} MB ({m['disk_read_ms']:.1f} ms) |",
                f"| Prefill / Decode Speed | {m['prefill_tok_s']:.1f} tok/s / {m['decode_tok_s']:.1f} tok/s |",
                f"| Mean Output Scale `alpha_l` | {m['mean_alpha']:.4f} |",
                "",
            ]
        )

    if "icl" in suites:
        s = suites["icl"]
        lines.extend(
            [
                "## 2. Fictional ICL Blind Test",
                "",
                f"- **Fact Recall**: `{s['matched_facts']}/{s['total_facts']}` (`{s['fact_recall']*100:.1f}%`)",
                f"- **Exact Pass**: `{s['exact_pass_count']}/{s['num_questions']}` (`{s['exact_pass_rate']*100:.1f}%`)",
                f"- **Degenerate Loops**: `{s['degenerate_loops']}`",
                "",
            ]
        )

    if "niah" in suites:
        s = suites["niah"]
        lines.extend(
            [
                f"## 3. Fictional NIAH (`L={s['target_length']}`)",
                "",
                f"- **Fact Recall**: `{s['matched_facts']}/{s['total_facts']}` (`{s['fact_recall']*100:.1f}%`)",
                f"- **Exact Pass Rate**: `{s['exact_pass_rate']*100:.1f}%`",
                "",
            ]
        )

    if "opengen" in suites:
        s = suites["opengen"]
        lines.extend(
            [
                f"## 4. Open-Gen Quality (`effective_keep={s['effective_weight_keep']:.2f}`)",
                "",
                f"- **Degenerate Loops**: `{s['degenerate_loops']}/{s['num_prompts']}`",
                f"- **Mean Distinct-2 / Distinct-3**: `{s['mean_distinct_2']:.3f}` / `{s['mean_distinct_3']:.3f}`",
                "",
            ]
        )

    if "multiturn" in suites:
        s = suites["multiturn"]
        lines.extend(
            [
                f"## 5. Multi-Turn Stress (`{s['num_turns']}` Turns)",
                "",
                f"- **Final Logical Context / Resident KV**: `{s['final_logical_offset']}` tokens / `{s['final_kv_mb']:.2f} MB`",
                f"- **Early-Fact Recall**: `{s['matched_facts']}/{s['total_facts']}` (`{s['fact_recall']*100:.1f}%`), Exact `{s['exact_pass_rate']*100:.1f}%`",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PyTorch + CUDA Dual-Emptiness Evaluation CLI (Local Mac & Colab G4)"
    )
    parser.add_argument("--model", type=str, required=True, help="HF repo ID or local model directory")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=("auto", "bf16", "fp16", "fp32"),
    )
    parser.add_argument(
        "--offload-mode",
        type=str,
        default="pinned_cpu",
        choices=("pinned_cpu", "disk_safetensors"),
    )
    parser.add_argument("--weight-keep", type=float, default=0.55)
    parser.add_argument("--kv-keep", type=float, default=0.20)
    parser.add_argument(
        "--kv-mode",
        type=str,
        default="auto",
        choices=("auto", "full", "post_prefill", "chunked_streaming"),
    )
    parser.add_argument("--protect-first", type=int, default=4)
    parser.add_argument("--protect-last", type=int, default=1)
    parser.add_argument("--granularity", type=int, default=1)
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=("memory", "icl", "niah", "opengen", "multiturn", "all"),
    )
    parser.add_argument("--niah-length", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    from transformers import AutoTokenizer

    dev = resolve_torch_device(args.device)
    dt = resolve_torch_dtype(args.dtype, dev)
    kv_mode = (
        ("full" if args.kv_keep >= 1.0 else "post_prefill")
        if args.kv_mode == "auto"
        else args.kv_mode
    )

    weight_cfg = TorchWeightSparsityConfig(
        keep_ratio=float(args.weight_keep),
        granularity=int(args.granularity),
        offload_mode=args.offload_mode,
    )
    kv_cfg = TorchKVSparsityConfig(
        mode=kv_mode,
        keep_ratio=float(args.kv_keep),
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=args.local_files_only
    )
    model = load_dual_emptiness_model(
        args.model,
        device=dev,
        dtype=dt,
        offload_mode=args.offload_mode,
        protect_first=args.protect_first,
        protect_last=args.protect_last,
        weight_cfg=weight_cfg,
        kv_cfg=kv_cfg,
        local_files_only=args.local_files_only,
    )

    suites_to_run = (
        ("memory", "icl", "niah", "opengen", "multiturn")
        if args.suite == "all"
        else (args.suite,)
    )
    results: dict[str, Any] = {}
    for name in suites_to_run:
        if name == "memory":
            results["memory"] = run_memory_suite(
                model, tokenizer, weight_cfg, kv_cfg, fast=args.fast, max_tokens=args.max_tokens
            )
        elif name == "icl":
            results["icl"] = run_icl_suite(
                model, tokenizer, weight_cfg, kv_cfg, fast=args.fast, max_tokens=args.max_tokens
            )
        elif name == "niah":
            results["niah"] = run_niah_suite(
                model,
                tokenizer,
                weight_cfg,
                kv_cfg,
                target_length=args.niah_length,
                fast=args.fast,
                max_tokens=args.max_tokens,
            )
        elif name == "opengen":
            results["opengen"] = run_opengen_suite(
                model, tokenizer, weight_cfg, kv_cfg, fast=args.fast, max_tokens=args.max_tokens
            )
        elif name == "multiturn":
            results["multiturn"] = run_multiturn_suite(
                model, tokenizer, weight_cfg, kv_cfg, fast=args.fast
            )

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report: dict[str, Any] = {
        "meta": {
            "model": args.model,
            "timestamp": ts,
            "device": str(dev),
            "dtype": str(dt),
            "offload_mode": args.offload_mode,
            "weight_keep": float(args.weight_keep),
            "kv_keep": float(args.kv_keep),
            "kv_mode": kv_mode,
            "protect_first": int(args.protect_first),
            "protect_last": int(args.protect_last),
            "granularity": int(args.granularity),
            "fast": bool(args.fast),
        },
        "suites": results,
    }

    out_path = (
        Path(args.output)
        if args.output
        else DEFAULT_OUTPUT_DIR / f"{_slugify_model(args.model)}_{ts}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path = out_path.with_suffix(".md")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"[cuda_backend] Wrote JSON -> {out_path}")
    print(f"[cuda_backend] Wrote Markdown -> {md_path}")
    return report


if __name__ == "__main__":
    main()

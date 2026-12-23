"""Unified evaluation runner (Python API + CLI) for Illmined Milestone 1+.

Example CLI usage:
    .venv/bin/python -m structural_pruning.eval.runner \
        --model Qwen/Qwen3-1.7B --suite all --fast \
        --output-dir structural_pruning/outputs/eval \
        --run-name qwen3_1.7b_bf16_fast

    .venv/bin/python -m structural_pruning.eval.runner \
        --model Qwen/Qwen3-1.7B --suite all --quantize-bits 4 --group-size 64 \
        --compare structural_pruning/outputs/eval/qwen3_1.7b_bf16.json
"""

from __future__ import annotations

import argparse
import datetime
import re
import time
from pathlib import Path
from typing import Any, Sequence

from .benchmarks import (
    DEFAULT_HELLASWAG_PATH,
    DEFAULT_QUESTIONS_PATH,
    DEFAULT_WIKITEXT_PATH,
    run_fictional_icl,
    run_hellaswag,
    run_open_generation,
    run_speed_and_memory,
    run_wikitext_ppl,
)
from .fictional_icl import DEV_ICL_CASE_IDS, FICTIONAL_ICL_CASES
from .metrics import inspect_model_footprint
from .report import evaluate_icl_gate, render_markdown_report, save_eval_report

ALL_SUITES: tuple[str, ...] = (
    "speed_memory",
    "fictional_icl",
    "wikitext_ppl",
    "hellaswag",
    "open_gen",
)

FAST_ICL_CASE_IDS: tuple[str, ...] = DEV_ICL_CASE_IDS

SUPPORTED_QUANTIZE_BITS: tuple[int, ...] = (2, 3, 4, 6, 8)
SUPPORTED_GROUP_SIZES: tuple[int, ...] = (32, 64, 128)

DEFAULT_FULL_HELLASWAG_SAMPLES = 500
DEFAULT_FAST_HELLASWAG_SAMPLES = 20
DEFAULT_FULL_PPL_MAX_TOKENS = 16384
DEFAULT_FAST_PPL_MAX_TOKENS = 2048
DEFAULT_FULL_OPEN_GEN_PROMPTS = 6
DEFAULT_FAST_OPEN_GEN_PROMPTS = 2


def resolve_suites(suites: Sequence[str]) -> list[str]:
    """Normalize CLI or API suite specifications (supporting ``all`` and commas)."""
    tokens: list[str] = []
    for item in suites:
        for part in item.split(","):
            part = part.strip().lower()
            if part:
                tokens.append(part)

    if not tokens or "all" in tokens:
        return list(ALL_SUITES)

    resolved: list[str] = []
    for name in tokens:
        if name not in ALL_SUITES:
            raise ValueError(f"Unknown eval suite '{name}'. Valid choices: {ALL_SUITES} or 'all'.")
        if name not in resolved:
            resolved.append(name)
    return resolved


def _resolve_data_file(data_dir: str | None, filename: str, default_path: Path) -> Path:
    if not data_dir:
        return default_path
    base = Path(data_dir)
    for candidate in (base / filename, base / "data" / filename):
        if candidate.exists():
            return candidate
    return base / filename


def evaluate_model(
    model: Any,
    tokenizer: Any,
    model_label: str,
    suites: Sequence[str] = ALL_SUITES,
    fast: bool = False,
    data_dir: str | None = None,
    metadata: dict[str, Any] | None = None,
    hellaswag_samples: int | None = None,
    ppl_max_tokens: int | None = None,
    open_gen_prompts: int | None = None,
) -> dict[str, Any]:
    """Run selected evaluation suites on an already-loaded MLX model.

    Rigorous non-fast defaults:
      - ``hellaswag_samples = 500`` (``offset = 100``, leak-free samples 100..599)
      - ``ppl_max_tokens = 16384`` (``window_size = 512, stride = 512``, 32 windows)
      - ``fictional_icl``: all 6 cases (3 dev + 3 holdout)
      - ``open_gen_prompts = 6`` across ``("writing", "reasoning")``
    """
    resolved_suites = resolve_suites(suites)
    resolved_hs_samples = (
        int(hellaswag_samples)
        if hellaswag_samples is not None
        else (DEFAULT_FAST_HELLASWAG_SAMPLES if fast else DEFAULT_FULL_HELLASWAG_SAMPLES)
    )
    resolved_ppl_tokens = (
        int(ppl_max_tokens)
        if ppl_max_tokens is not None
        else (DEFAULT_FAST_PPL_MAX_TOKENS if fast else DEFAULT_FULL_PPL_MAX_TOKENS)
    )
    resolved_og_prompts = (
        int(open_gen_prompts)
        if open_gen_prompts is not None
        else (DEFAULT_FAST_OPEN_GEN_PROMPTS if fast else DEFAULT_FULL_OPEN_GEN_PROMPTS)
    )
    if resolved_hs_samples <= 0:
        raise ValueError(f"hellaswag_samples must be positive, got {resolved_hs_samples}")
    if resolved_ppl_tokens < 2:
        raise ValueError(f"ppl_max_tokens must be >= 2, got {resolved_ppl_tokens}")
    if resolved_og_prompts <= 0:
        raise ValueError(f"open_gen_prompts must be positive, got {resolved_og_prompts}")

    t_total = time.perf_counter()

    eval_meta = dict(metadata) if metadata else {}
    eval_meta["eval_budget"] = {
        "fast": fast,
        "hellaswag_samples": resolved_hs_samples,
        "hellaswag_offset": 100,
        "ppl_max_tokens": resolved_ppl_tokens,
        "open_gen_prompts": resolved_og_prompts,
    }

    results: dict[str, Any] = {
        "schema_version": "1.0",
        "model_label": model_label,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fast_mode": fast,
        "suites_requested": resolved_suites,
        "metadata": eval_meta,
        "footprint": inspect_model_footprint(model),
    }

    if "speed_memory" in resolved_suites:
        results["speed_memory"] = run_speed_and_memory(
            model=model,
            tokenizer=tokenizer,
            prefill_tokens=256 if fast else 512,
            decode_tokens=64 if fast else 128,
            kv_eval_seq_len=2048,
            warmup_tokens=4 if fast else 8,
        )

    if "fictional_icl" in resolved_suites:
        case_ids = list(FAST_ICL_CASE_IDS) if fast else [c["case_id"] for c in FICTIONAL_ICL_CASES]
        results["fictional_icl"] = run_fictional_icl(
            model=model,
            tokenizer=tokenizer,
            max_tokens=128 if fast else 160,
            case_ids=case_ids,
        )

    if "wikitext_ppl" in resolved_suites:
        wiki_path = _resolve_data_file(data_dir, "wikitext_test.txt", DEFAULT_WIKITEXT_PATH)
        results["wikitext_ppl"] = run_wikitext_ppl(
            model=model,
            tokenizer=tokenizer,
            data_path=wiki_path,
            window_size=512,
            stride=512,
            max_tokens=resolved_ppl_tokens,
        )

    if "hellaswag" in resolved_suites:
        hs_path = _resolve_data_file(data_dir, "hellaswag_val.jsonl", DEFAULT_HELLASWAG_PATH)
        results["hellaswag"] = run_hellaswag(
            model=model,
            tokenizer=tokenizer,
            data_path=hs_path,
            offset=100,
            num_samples=resolved_hs_samples,
        )

    if "open_gen" in resolved_suites:
        q_path = _resolve_data_file(data_dir, "question.jsonl", DEFAULT_QUESTIONS_PATH)
        results["open_gen"] = run_open_generation(
            model=model,
            tokenizer=tokenizer,
            data_path=q_path,
            categories=("writing", "reasoning"),
            max_prompts=resolved_og_prompts,
            max_tokens=128 if fast else 200,
        )

    results["icl_gate"] = evaluate_icl_gate(results)
    results["total_elapsed_s"] = time.perf_counter() - t_total
    return results


def _default_run_name(
    model_id: str,
    quantize_bits: int | None,
    fast: bool,
    group_size: int | None = None,
) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id).strip("_").lower()
    parts = [slug]
    if quantize_bits is not None:
        if group_size is not None and group_size != 64:
            parts.append(f"q{quantize_bits}_g{group_size}")
        else:
            parts.append(f"q{quantize_bits}")
    else:
        parts.append("bf16")
    if fast:
        parts.append("fast")
    return "_".join(parts)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Illmined's unified 5-dimensional evaluation suite."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-1.7B",
        help="HuggingFace model ID or local MLX model path.",
    )
    parser.add_argument(
        "--suite",
        nargs="+",
        default=["all"],
        help=f"Evaluation suites to run: 'all' or subset of {list(ALL_SUITES)} (comma or space separated).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Run a quick smoke-test budget (fewer tokens/samples/cases).",
    )
    parser.add_argument(
        "--hellaswag-samples",
        type=int,
        default=None,
        help=(
            "Override number of leak-free HellaSwag validation samples starting at offset=100 "
            f"(default: {DEFAULT_FULL_HELLASWAG_SAMPLES} in full mode, {DEFAULT_FAST_HELLASWAG_SAMPLES} in --fast)."
        ),
    )
    parser.add_argument(
        "--ppl-max-tokens",
        type=int,
        default=None,
        help=(
            "Override WikiText-2 token budget for sliding-window PPL "
            f"(default: {DEFAULT_FULL_PPL_MAX_TOKENS} in full mode, {DEFAULT_FAST_PPL_MAX_TOKENS} in --fast)."
        ),
    )
    parser.add_argument(
        "--open-gen-prompts",
        type=int,
        default=None,
        help=(
            "Override number of MT-Bench open-generation prompts across writing/reasoning "
            f"(default: {DEFAULT_FULL_OPEN_GEN_PROMPTS} in full mode, {DEFAULT_FAST_OPEN_GEN_PROMPTS} in --fast)."
        ),
    )
    parser.add_argument(
        "--quantize-bits",
        type=int,
        choices=list(SUPPORTED_QUANTIZE_BITS),
        default=None,
        help="Optional post-load affine weight quantization bit-width (2, 3, 4, 6, or 8).",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        choices=list(SUPPORTED_GROUP_SIZES),
        default=64,
        help="Quantization group size when --quantize-bits is set (32, 64, or 128; default: 64).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Optional override directory containing benchmark datasets.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="structural_pruning/outputs/eval",
        help="Directory to write JSON and Markdown evaluation reports.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Base filename (without extension) for saved report artifacts.",
    )
    parser.add_argument(
        "--compare",
        type=str,
        default=None,
        help="Optional path to a baseline JSON report for delta comparison.",
    )
    return parser


def load_model_and_tokenizer(
    model_path: str,
    quantize_bits: int | None = None,
    group_size: int = 64,
) -> tuple[Any, Any, str, dict[str, Any]]:
    """Load either a standard MLX/HF model or an Illmined pruned checkpoint.

    Automatically detects ``pruned_config.json`` inside ``model_path`` and
    delegates to ``structural_pruning.io.load_pruned_model``. Skips redundant
    re-quantization if the pruned checkpoint is already quantized.
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load

    from ..io import PRUNED_CONFIG_FILENAME, load_pruned_model

    path_obj = Path(model_path)
    is_pruned_ckpt = (path_obj / PRUNED_CONFIG_FILENAME).is_file()

    if is_pruned_ckpt:
        print(
            f"[Illmined Eval] Detected {PRUNED_CONFIG_FILENAME}; loading pruned checkpoint: {model_path}",
            flush=True,
        )
        model, tokenizer, pruned_config = load_pruned_model(model_path)
        saved_quant = pruned_config.get("quantization")
        metadata: dict[str, Any] = {
            "model_path": model_path,
            "is_pruned_checkpoint": True,
            "pruned_config": pruned_config,
        }

        if saved_quant is not None:
            saved_bits = int(saved_quant["bits"])
            saved_gs = int(saved_quant["group_size"])
            if quantize_bits is not None:
                print(
                    f"[Illmined Eval] Checkpoint is already quantized "
                    f"({saved_bits}-bit g{saved_gs}); skipping --quantize-bits {quantize_bits}.",
                    flush=True,
                )
            metadata["quantize_bits"] = saved_bits
            metadata["group_size"] = saved_gs
            model_label = f"{model_path} (pruned {saved_bits}-bit g{saved_gs})"
        elif quantize_bits is not None:
            print(
                f"[Illmined Eval] Applying affine quantization to BF16 pruned checkpoint: "
                f"bits={quantize_bits}, group_size={group_size}",
                flush=True,
            )
            nn.quantize(model, group_size=group_size, bits=quantize_bits)
            mx.eval(model.parameters())
            mx.clear_cache()
            metadata["quantize_bits"] = quantize_bits
            metadata["group_size"] = group_size
            model_label = f"{model_path} (pruned {quantize_bits}-bit g{group_size})"
        else:
            metadata["quantize_bits"] = None
            metadata["group_size"] = None
            model_label = f"{model_path} (pruned bf16)"

        return model, tokenizer, model_label, metadata

    print(f"[Illmined Eval] Loading model: {model_path}", flush=True)
    model, tokenizer = load(model_path)
    model.eval()

    model_label = model_path
    metadata = {
        "model_path": model_path,
        "is_pruned_checkpoint": False,
        "quantize_bits": quantize_bits,
        "group_size": group_size if quantize_bits is not None else None,
    }

    if quantize_bits is not None:
        print(
            f"[Illmined Eval] Applying affine quantization: bits={quantize_bits}, group_size={group_size}",
            flush=True,
        )
        nn.quantize(model, group_size=group_size, bits=quantize_bits)
        mx.eval(model.parameters())
        mx.clear_cache()
        model_label = f"{model_path} ({quantize_bits}-bit g{group_size})"

    return model, tokenizer, model_label, metadata


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    suites = resolve_suites(args.suite)

    model, tokenizer, model_label, metadata = load_model_and_tokenizer(
        model_path=args.model,
        quantize_bits=args.quantize_bits,
        group_size=args.group_size,
    )

    print(
        f"[Illmined Eval] Running suites={suites} (fast={args.fast})...",
        flush=True,
    )
    results = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        model_label=model_label,
        suites=suites,
        fast=args.fast,
        data_dir=args.data_dir,
        metadata=metadata,
        hellaswag_samples=args.hellaswag_samples,
        ppl_max_tokens=args.ppl_max_tokens,
        open_gen_prompts=args.open_gen_prompts,
    )

    effective_qbits = metadata.get("quantize_bits")
    effective_gs = metadata.get("group_size")
    run_name = args.run_name or _default_run_name(
        args.model, effective_qbits, args.fast, group_size=effective_gs
    )
    json_path, md_path = save_eval_report(
        results=results,
        output_dir=args.output_dir,
        run_name=run_name,
        baseline_path=args.compare,
    )

    print(Path(md_path).read_text(encoding="utf-8"), flush=True)
    print(f"[Illmined Eval] Saved JSON report: {json_path}", flush=True)
    print(f"[Illmined Eval] Saved Markdown report: {md_path}", flush=True)
    return results


if __name__ == "__main__":
    main()

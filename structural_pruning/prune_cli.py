"""CLI entry point for Illmined 3D (Layer + GQA + FFN) structural pruning & export.

Example usage (Layer-only):
    .venv/bin/python -m structural_pruning.prune_cli \
        --model Qwen/Qwen3-1.7B \
        --drop-layers 2 --layer-recon-steps 15 \
        --calib-samples 128 --calib-seq-len 256 \
        --quantize-bits 4 --group-size 64 \
        --output-dir structural_pruning/outputs/pruned/qwen3_1.7b_drop2l_q4 \
        --eval-after --eval-fast \
        --compare structural_pruning/outputs/eval/qwen3_1.7b_q4_fast.json

Example usage (Full 3D: Layer -> GQA -> FFN):
    .venv/bin/python -m structural_pruning.prune_cli \
        --model Qwen/Qwen3-1.7B \
        --drop-layers 2 --layer-recon-steps 15 \
        --gqa-prune-ratio 0.10 --gqa-schedule gentle_middle --gqa-recon-steps 15 \
        --ffn-prune-ratio 0.15 --schedule gentle_middle --recon-steps 25 \
        --calib-samples 128 --calib-seq-len 256 \
        --ridge-lambda 0.05 --recon-lr 5e-5 \
        --quantize-bits 4 --group-size 64 \
        --output-dir structural_pruning/outputs/pruned/qwen3_1.7b_3d_drop2_gqa10_ffn15_q4 \
        --eval-after --eval-fast \
        --compare structural_pruning/outputs/eval/qwen3_1.7b_q4_fast.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
from pathlib import Path
from typing import Any, Sequence

from .calibration import load_calibration_texts, tokenize_calibration_batches
from .eval.metrics import estimate_kv_cache_bytes, inspect_model_footprint
from .eval.runner import SUPPORTED_GROUP_SIZES, SUPPORTED_QUANTIZE_BITS
from .ffn_pruner import profile_qwen3_ffn_sensitivity, prune_qwen3_ffn
from .gqa_pruner import prune_qwen3_joint
from .io import (
    PRUNED_CONFIG_FILENAME,
    build_pruned_config,
    extract_qwen3_layer_specs,
    load_pruned_model,
    save_pruned_checkpoint,
)
from .layer_pruner import prune_qwen3_layers
from .schedules import (
    SUPPORTED_FFN_SCHEDULES,
    SUPPORTED_GQA_SCHEDULES,
    allocate_sensitivity_ffn_widths_np,
    compute_layer_ffn_widths,
    compute_layer_kv_heads,
)


def _default_output_dir(
    model_id: str,
    ffn_prune_ratio: float,
    schedule: str,
    quantize_bits: int | None,
    gqa_prune_ratio: float = 0.0,
    gqa_schedule: str = "gentle_middle",
    drop_layers: int = 0,
) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id).strip("_").lower()
    ffn_pct = int(round(ffn_prune_ratio * 100))
    gqa_pct = int(round(gqa_prune_ratio * 100))
    q_tag = f"q{quantize_bits}" if quantize_bits is not None else "bf16"
    if drop_layers > 0:
        layer_tag = f"drop{drop_layers}l"
        if gqa_prune_ratio > 0.0 and ffn_prune_ratio > 0.0:
            return f"structural_pruning/outputs/pruned/{slug}_{layer_tag}_gqa{gqa_pct}_ffn{ffn_pct}_{schedule}_{q_tag}"
        if gqa_prune_ratio > 0.0:
            return f"structural_pruning/outputs/pruned/{slug}_{layer_tag}_gqa{gqa_pct}_{gqa_schedule}_{q_tag}"
        if ffn_prune_ratio > 0.0:
            return f"structural_pruning/outputs/pruned/{slug}_{layer_tag}_ffn{ffn_pct}_{schedule}_{q_tag}"
        return f"structural_pruning/outputs/pruned/{slug}_{layer_tag}_{q_tag}"
    if gqa_prune_ratio > 0.0 and ffn_prune_ratio > 0.0:
        return f"structural_pruning/outputs/pruned/{slug}_gqa{gqa_pct}_ffn{ffn_pct}_{schedule}_{q_tag}"
    if gqa_prune_ratio > 0.0:
        return f"structural_pruning/outputs/pruned/{slug}_gqa{gqa_pct}_{gqa_schedule}_{q_tag}"
    return f"structural_pruning/outputs/pruned/{slug}_ffn{ffn_pct}_{schedule}_{q_tag}"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Illmined 3D (Layer + GQA + FFN) structured pruning: iterative Block Influence "
            "layer dropping + Prune&Comp + Putri Residual Ridge + Free-Lunch local AdamW."
        )
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-1.7B",
        help="HuggingFace model ID or local path (standard or previously pruned).",
    )
    parser.add_argument(
        "--drop-layers",
        type=int,
        default=0,
        help="Number of redundant deep transformer layers to drop iteratively (default: 0).",
    )
    parser.add_argument(
        "--layer-protect-first",
        type=int,
        default=None,
        help="Number of shallow+middle layers protected from dropping (default: max(4, round(0.45 * L))).",
    )
    parser.add_argument(
        "--layer-protect-last",
        type=int,
        default=2,
        help="Number of final LM-head alignment layers protected from dropping (default: 2).",
    )
    parser.add_argument(
        "--no-magnitude-comp",
        action="store_true",
        help="Disable Prune&Comp offline residual magnitude compensation after layer dropping.",
    )
    parser.add_argument(
        "--layer-recon-steps",
        type=int,
        default=15,
        help="Number of adjacent-block local AdamW reconstruction steps per dropped layer (default: 15; 0 disables).",
    )
    parser.add_argument(
        "--ffn-prune-ratio",
        type=float,
        default=0.0,
        help="Target global fraction of FFN channels to prune in [0.0, 1.0) (default: 0.0).",
    )
    parser.add_argument(
        "--schedule",
        type=str,
        choices=list(SUPPORTED_FFN_SCHEDULES),
        default="gentle_middle",
        help="Layer-wise FFN pruning allocation schedule (default: gentle_middle).",
    )
    parser.add_argument(
        "--gqa-prune-ratio",
        type=float,
        default=0.0,
        help="Target global fraction of GQA KV head groups to prune in [0.0, 1.0) (default: 0.0).",
    )
    parser.add_argument(
        "--gqa-schedule",
        type=str,
        choices=list(SUPPORTED_GQA_SCHEDULES),
        default="gentle_middle",
        help="Layer-wise GQA KV head pruning allocation schedule (default: gentle_middle).",
    )
    parser.add_argument(
        "--min-kv-heads",
        type=int,
        default=None,
        help="Minimum surviving KV heads per layer (default: max(2, orig_kv_heads // 2)).",
    )
    parser.add_argument(
        "--gqa-recon-steps",
        type=int,
        default=0,
        help="Number of Free-Lunch single-attention local AdamW steps per GQA-pruned layer (default: 0; >0 enables local AdamW).",
    )
    parser.add_argument(
        "--min-keep-ratio",
        type=float,
        default=0.35,
        help="Minimum surviving FFN width fraction per layer (default: 0.35).",
    )
    parser.add_argument(
        "--max-layer-prune-ratio",
        type=float,
        default=0.45,
        help="Hard cap on any single layer's FFN prune ratio (default: 0.45).",
    )
    parser.add_argument(
        "--align",
        type=int,
        default=64,
        help="Channel alignment granularity (default: 64 for native MLX 4-bit quantization).",
    )
    parser.add_argument(
        "--calib-path",
        type=str,
        default="data/calibration_corpus_3k_omni.jsonl",
        help="Path to JSONL calibration corpus.",
    )
    parser.add_argument(
        "--calib-samples",
        type=int,
        default=128,
        help="Number of calibration sequences (default: 128).",
    )
    parser.add_argument(
        "--calib-seq-len",
        type=int,
        default=256,
        help="Uniform token length per calibration sequence (default: 256).",
    )
    parser.add_argument(
        "--calib-seed",
        type=int,
        default=42,
        help="Deterministic random seed for calibration sampling (default: 42).",
    )
    parser.add_argument(
        "--no-english-anchors",
        action="store_true",
        help="Disable built-in English prose calibration anchors.",
    )
    parser.add_argument(
        "--chat-mix-ratio",
        type=float,
        default=0.25,
        help="Fraction of ChatML-formatted instruction Q&A samples in calibration (default: 0.25).",
    )
    parser.add_argument(
        "--no-ridge",
        action="store_true",
        help="Disable Pass 2 Putri Residual Ridge closed-form update for clean 3-tier ablation.",
    )
    parser.add_argument(
        "--ridge-lambda",
        type=float,
        default=0.05,
        help="Relative diagonal damping lambda for Putri Residual Ridge solve (default: 0.05).",
    )
    parser.add_argument(
        "--recon-steps",
        type=int,
        default=0,
        help="Number of Free-Lunch single-block local AdamW steps per layer (default: 0; >0 enables local AdamW).",
    )
    parser.add_argument(
        "--recon-lr",
        type=float,
        default=5e-5,
        help="Initial learning rate for normalized local AdamW reconstruction (default: 5e-5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Mini-batch size during calibration streaming and local reconstruction (default: 4).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Destination directory for exported pruned checkpoint.",
    )
    parser.add_argument(
        "--save-bf16",
        action="store_true",
        help=(
            "Save a BF16 pruned checkpoint. When combined with --quantize-bits, "
            "exports BF16 to '<output-dir>_bf16' before quantizing and exporting to '--output-dir'."
        ),
    )
    parser.add_argument(
        "--quantize-bits",
        type=int,
        choices=list(SUPPORTED_QUANTIZE_BITS),
        default=None,
        help="Optional native MLX affine quantization bit-width on export (2, 3, 4, 6, or 8).",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        choices=list(SUPPORTED_GROUP_SIZES),
        default=64,
        help="Quantization group size when --quantize-bits is set (32, 64, or 128; default: 64).",
    )
    parser.add_argument(
        "--eval-after",
        action="store_true",
        help="Reload exported checkpoint via load_pruned_model and run the 5D evaluation suite.",
    )
    parser.add_argument(
        "--eval-suite",
        nargs="+",
        default=["all"],
        help="Evaluation suites to run when --eval-after is set (default: all).",
    )
    parser.add_argument(
        "--eval-fast",
        action="store_true",
        help="Use fast smoke-test budget when --eval-after is set.",
    )
    parser.add_argument(
        "--eval-output-dir",
        type=str,
        default="structural_pruning/outputs/eval",
        help="Directory to write evaluation JSON/Markdown reports when --eval-after is set.",
    )
    parser.add_argument(
        "--eval-run-name",
        type=str,
        default=None,
        help="Optional report filename stem when --eval-after is set.",
    )
    parser.add_argument(
        "--compare",
        type=str,
        default=None,
        help="Optional baseline evaluation JSON report for delta comparison when --eval-after is set.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.drop_layers < 0:
        raise ValueError(f"--drop-layers must be >= 0, got {args.drop_layers}")
    if (
        args.drop_layers <= 0
        and args.ffn_prune_ratio <= 0.0
        and args.gqa_prune_ratio <= 0.0
    ):
        raise ValueError(
            "At least one of --drop-layers, --ffn-prune-ratio, or --gqa-prune-ratio must be > 0."
        )

    import mlx.core as mx
    from mlx_lm import load

    output_dir = args.output_dir or _default_output_dir(
        args.model,
        args.ffn_prune_ratio,
        args.schedule,
        args.quantize_bits,
        gqa_prune_ratio=args.gqa_prune_ratio,
        gqa_schedule=args.gqa_schedule,
        drop_layers=args.drop_layers,
    )

    model_path = Path(args.model)
    prev_pruned_cfg: dict[str, Any] | None = None
    if (model_path / PRUNED_CONFIG_FILENAME).is_file():
        print(f"[Illmined Prune CLI] Loading existing pruned checkpoint: {args.model}", flush=True)
        model, tokenizer, prev_pruned_cfg = load_pruned_model(args.model)
        if prev_pruned_cfg.get("quantization") is not None:
            raise ValueError(
                "Cannot prune an already-quantized checkpoint. Please pass an unquantized (BF16) model."
            )
    else:
        print(f"[Illmined Prune CLI] Loading base model: {args.model}", flush=True)
        model, tokenizer = load(args.model)
    model.eval()

    fp_initial = inspect_model_footprint(model)
    arch_initial = extract_qwen3_layer_specs(model)
    params_initial = int(fp_initial["logical_params"])
    head_dim = int(fp_initial["head_dim"])
    kv_bytes_initial = estimate_kv_cache_bytes(
        arch_initial["layer_kv_heads"], head_dim, seq_len=2048
    )
    num_layers_initial = len(arch_initial["layer_intermediate_sizes"])
    kept_layer_indices = (
        list(prev_pruned_cfg["kept_layer_indices"])
        if prev_pruned_cfg is not None
        else list(range(num_layers_initial))
    )
    orig_num_layers = max(
        num_layers_initial,
        (max(kept_layer_indices) + 1) if kept_layer_indices else 0,
    )

    align = args.align
    if args.quantize_bits is not None and align % args.group_size != 0:
        raise ValueError(
            f"--align ({align}) must be a multiple of --group-size ({args.group_size}) "
            "when --quantize-bits is set."
        )

    calib_texts = load_calibration_texts(
        path=args.calib_path,
        num_samples=args.calib_samples,
        seed=args.calib_seed,
        include_english_anchors=not args.no_english_anchors,
        tokenizer=tokenizer,
        chat_mix_ratio=args.chat_mix_ratio,
    )
    token_batches = tokenize_calibration_batches(
        tokenizer=tokenizer,
        texts=calib_texts,
        seq_len=args.calib_seq_len,
        max_samples=args.calib_samples,
    )
    print(
        f"[Illmined Prune CLI] Prepared {len(token_batches)} calibration sequences "
        f"of length {args.calib_seq_len}.",
        flush=True,
    )

    # Stage 1 (Dimension 3): Deep redundant layer dropping FIRST so surviving
    # layers immediately shrink before GQA and FFN pruning.
    layer_report: dict[str, Any] | None = None
    if args.drop_layers > 0:
        layer_report = prune_qwen3_layers(
            model=model,
            token_batches=token_batches,
            num_drop_layers=args.drop_layers,
            protect_first=args.layer_protect_first,
            protect_last=args.layer_protect_last,
            apply_magnitude_comp=not args.no_magnitude_comp,
            layer_recon_steps=args.layer_recon_steps,
            recon_lr=args.recon_lr,
            batch_size=args.batch_size,
            verbose=True,
            initial_kept_layer_indices=kept_layer_indices,
            orig_num_layers=orig_num_layers,
        )
        kept_layer_indices = list(layer_report["kept_layer_indices"])

    # Stage 2 (Dimensions 2 & 1): GQA + FFN pruning on the surviving layers.
    arch_post_drop = extract_qwen3_layer_specs(model)
    surviving_layers = len(arch_post_drop["layer_intermediate_sizes"])
    orig_intermediate = max(arch_post_drop["layer_intermediate_sizes"])
    orig_kv_heads = max(arch_post_drop["layer_kv_heads"])

    use_ridge = not args.no_ridge
    joint_or_ffn_report: dict[str, Any] | None = None
    if args.ffn_prune_ratio > 0.0 or args.gqa_prune_ratio > 0.0:
        if args.ffn_prune_ratio <= 0.0:
            target_widths = list(arch_post_drop["layer_intermediate_sizes"])
        elif args.schedule == "sensitivity":
            sensitivity_scores = profile_qwen3_ffn_sensitivity(
                model=model,
                token_batches=token_batches,
                batch_size=args.batch_size,
                verbose=True,
            )
            target_widths = allocate_sensitivity_ffn_widths_np(
                layer_normalized_scores=sensitivity_scores,
                target_prune_ratio=args.ffn_prune_ratio,
                align=align,
                min_keep_ratio=args.min_keep_ratio,
                max_layer_prune_ratio=args.max_layer_prune_ratio,
            )
        else:
            target_widths = compute_layer_ffn_widths(
                num_layers=surviving_layers,
                orig_intermediate=orig_intermediate,
                target_prune_ratio=args.ffn_prune_ratio,
                schedule=args.schedule,
                align=align,
                min_keep_ratio=args.min_keep_ratio,
                max_layer_prune_ratio=args.max_layer_prune_ratio,
            )
        # Never expand a layer beyond its current width (relevant if chaining on a pruned model).
        target_widths = [
            min(tw, cur_w)
            for tw, cur_w in zip(
                target_widths, arch_post_drop["layer_intermediate_sizes"]
            )
        ]

        target_kv_heads = compute_layer_kv_heads(
            num_layers=surviving_layers,
            orig_kv_heads=orig_kv_heads,
            target_kv_prune_ratio=args.gqa_prune_ratio,
            schedule=args.gqa_schedule,
            min_kv_heads=args.min_kv_heads,
        )
        target_kv_heads = [
            min(tkv, cur_kv)
            for tkv, cur_kv in zip(target_kv_heads, arch_post_drop["layer_kv_heads"])
        ]

        if args.ffn_prune_ratio > 0.0:
            planned_ffn_prune = 1.0 - (
                sum(target_widths) / sum(arch_post_drop["layer_intermediate_sizes"])
            )
            print(
                f"[Illmined Prune CLI] Planned FFN widths on {surviving_layers}L "
                f"({args.schedule}, align={align}): "
                f"min={min(target_widths)}, max={max(target_widths)}, "
                f"realized_ffn_prune={100.0 * planned_ffn_prune:.2f}% "
                f"(target={100.0 * args.ffn_prune_ratio:.2f}%) | "
                f"per-layer={target_widths}",
                flush=True,
            )

        if args.gqa_prune_ratio > 0.0:
            planned_gqa_prune = 1.0 - (
                sum(target_kv_heads) / sum(arch_post_drop["layer_kv_heads"])
            )
            print(
                f"[Illmined Prune CLI] Planned GQA KV heads on {surviving_layers}L "
                f"({args.gqa_schedule}): "
                f"min={min(target_kv_heads)}, max={max(target_kv_heads)}, "
                f"realized_kv_prune={100.0 * planned_gqa_prune:.2f}% "
                f"(target={100.0 * args.gqa_prune_ratio:.2f}%) | "
                f"per-layer={target_kv_heads}",
                flush=True,
            )

        if args.gqa_prune_ratio > 0.0 or args.drop_layers > 0:
            joint_or_ffn_report = prune_qwen3_joint(
                model=model,
                token_batches=token_batches,
                target_widths=target_widths if args.ffn_prune_ratio > 0.0 else None,
                target_kv_heads=target_kv_heads if args.gqa_prune_ratio > 0.0 else None,
                ridge_lambda=args.ridge_lambda,
                ffn_recon_steps=args.recon_steps if args.ffn_prune_ratio > 0.0 else 0,
                gqa_recon_steps=args.gqa_recon_steps if args.gqa_prune_ratio > 0.0 else 0,
                recon_lr=args.recon_lr,
                batch_size=args.batch_size,
                verbose=True,
                use_ridge=use_ridge,
            )
        else:
            joint_or_ffn_report = prune_qwen3_ffn(
                model=model,
                token_batches=token_batches,
                target_widths=target_widths,
                ridge_lambda=args.ridge_lambda,
                recon_steps=args.recon_steps,
                recon_lr=args.recon_lr,
                batch_size=args.batch_size,
                verbose=True,
                use_ridge=use_ridge,
            )

    fp_after = inspect_model_footprint(model)
    arch_after = extract_qwen3_layer_specs(model)
    params_after = int(fp_after["logical_params"])
    overall_param_reduction = (
        1.0 - (params_after / params_initial) if params_initial > 0 else 0.0
    )
    kv_bytes_after = estimate_kv_cache_bytes(
        arch_after["layer_kv_heads"], head_dim, seq_len=2048
    )
    overall_kv_reduction = (
        1.0 - (kv_bytes_after / kv_bytes_initial) if kv_bytes_initial > 0 else 0.0
    )

    if layer_report is not None and joint_or_ffn_report is not None:
        pruning_report: dict[str, Any] = {
            "num_layers_before": num_layers_initial,
            "num_layers_after": len(kept_layer_indices),
            "kept_layer_indices": list(kept_layer_indices),
            "dropped_original_layers": list(layer_report["dropped_original_layers"]),
            "params_before": params_initial,
            "params_after": params_after,
            "param_reduction_ratio": overall_param_reduction,
            "kv_cache_bytes_2048_before": kv_bytes_initial,
            "kv_cache_bytes_2048_after": kv_bytes_after,
            "kv_cache_reduction_ratio": overall_kv_reduction,
            "ffn_prune_ratio_realized": joint_or_ffn_report.get(
                "ffn_prune_ratio_realized", 0.0
            ),
            "gqa_kv_prune_ratio_realized": joint_or_ffn_report.get(
                "gqa_kv_prune_ratio_realized", 0.0
            ),
            "use_ridge": use_ridge,
            "total_elapsed_s": (
                float(layer_report.get("total_elapsed_s", 0.0))
                + float(joint_or_ffn_report.get("total_elapsed_s", 0.0))
            ),
            "layer_pruning": layer_report,
            "joint_pruning": joint_or_ffn_report,
        }
    elif layer_report is not None:
        pruning_report = layer_report
    else:
        assert joint_or_ffn_report is not None
        pruning_report = joint_or_ffn_report

    base_model_name = (
        str(prev_pruned_cfg["base_model"])
        if prev_pruned_cfg is not None
        else str(args.model)
    )
    active_dims = [
        name
        for name, enabled in (
            ("layer", args.drop_layers > 0),
            ("gqa", args.gqa_prune_ratio > 0.0),
            ("ffn", args.ffn_prune_ratio > 0.0),
        )
        if enabled
    ]
    if active_dims == ["layer", "gqa", "ffn"]:
        method_name = "3d_layer_gqa_ffn_bi_prunecomp_putri_freelunch"
    elif active_dims == ["layer"]:
        method_name = "layer_bi_prunecomp_adjacent_recon"
    elif active_dims == ["layer", "gqa"]:
        method_name = "layer_gqa_bi_prunecomp_putri_freelunch"
    elif active_dims == ["layer", "ffn"]:
        method_name = "layer_ffn_bi_prunecomp_putri_freelunch"
    elif active_dims == ["gqa", "ffn"]:
        method_name = "joint_gqa_ffn_putri_ridge_freelunch_adamw"
    elif active_dims == ["gqa"]:
        method_name = "gqa_head_group_putri_ridge_freelunch_adamw"
    else:
        method_name = "ffn_width_putri_ridge_freelunch_adamw"

    pruning_metadata = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "method": method_name,
        "drop_layers": args.drop_layers,
        "dropped_original_layers": (
            list(layer_report["dropped_original_layers"]) if layer_report else []
        ),
        "layer_protect_first": args.layer_protect_first,
        "layer_protect_last": args.layer_protect_last,
        "apply_magnitude_comp": not args.no_magnitude_comp,
        "layer_recon_steps": args.layer_recon_steps,
        "schedule": args.schedule,
        "ffn_schedule": args.schedule,
        "gqa_schedule": args.gqa_schedule,
        "min_kv_heads": args.min_kv_heads,
        "max_layer_prune_ratio": args.max_layer_prune_ratio,
        "target_ffn_prune_ratio": args.ffn_prune_ratio,
        "realized_ffn_prune_ratio": pruning_report.get("ffn_prune_ratio_realized", 0.0),
        "target_gqa_prune_ratio": args.gqa_prune_ratio,
        "realized_gqa_prune_ratio": pruning_report.get("gqa_kv_prune_ratio_realized", 0.0),
        "kv_cache_reduction_ratio": overall_kv_reduction,
        "params_before": params_initial,
        "params_after": params_after,
        "param_reduction_ratio": overall_param_reduction,
        "use_ridge": use_ridge,
        "ridge_lambda": args.ridge_lambda,
        "recon_steps": args.recon_steps,
        "gqa_recon_steps": args.gqa_recon_steps,
        "recon_lr": args.recon_lr,
        "calib_samples": len(token_batches),
        "calib_seq_len": args.calib_seq_len,
        "chat_mix_ratio": args.chat_mix_ratio,
    }

    pruned_cfg_bf16 = build_pruned_config(
        base_model=base_model_name,
        kept_layer_indices=kept_layer_indices,
        layer_intermediate_sizes=arch_after["layer_intermediate_sizes"],
        layer_kv_heads=arch_after["layer_kv_heads"],
        layer_q_heads=arch_after["layer_q_heads"],
        quantization=None,
        pruning_metadata=pruning_metadata,
    )

    saved_paths: dict[str, str] = {}

    if args.quantize_bits is not None and args.save_bf16:
        bf16_dir = f"{output_dir.rstrip('/')}_bf16"
        print(f"[Illmined Prune CLI] Saving BF16 pruned checkpoint -> {bf16_dir}", flush=True)
        saved_paths["bf16"] = save_pruned_checkpoint(
            model=model,
            tokenizer=tokenizer,
            output_dir=bf16_dir,
            pruned_config=pruned_cfg_bf16,
            source_model_path=args.model,
            quantize_bits=None,
        )
        (Path(bf16_dir) / "pruning_report.json").write_text(
            json.dumps(pruning_report, indent=2) + "\n", encoding="utf-8"
        )

    if args.quantize_bits is not None:
        print(
            f"[Illmined Prune CLI] Quantizing ({args.quantize_bits}-bit g{args.group_size}) "
            f"& saving checkpoint -> {output_dir}",
            flush=True,
        )
        saved_paths["primary"] = save_pruned_checkpoint(
            model=model,
            tokenizer=tokenizer,
            output_dir=output_dir,
            pruned_config=pruned_cfg_bf16,
            source_model_path=args.model,
            quantize_bits=args.quantize_bits,
            group_size=args.group_size,
        )
    else:
        print(f"[Illmined Prune CLI] Saving BF16 pruned checkpoint -> {output_dir}", flush=True)
        saved_paths["primary"] = save_pruned_checkpoint(
            model=model,
            tokenizer=tokenizer,
            output_dir=output_dir,
            pruned_config=pruned_cfg_bf16,
            source_model_path=args.model,
            quantize_bits=None,
        )

    report_path = Path(output_dir) / "pruning_report.json"
    report_path.write_text(json.dumps(pruning_report, indent=2) + "\n", encoding="utf-8")
    print(f"[Illmined Prune CLI] Saved pruning report: {report_path}", flush=True)

    eval_results: dict[str, Any] | None = None
    if args.eval_after:
        from .eval.report import save_eval_report
        from .eval.runner import evaluate_model, load_model_and_tokenizer, resolve_suites

        # Release pruning model before reloading checkpoint from disk to verify
        # round-trip integrity and keep UMA memory measurement clean.
        del model
        mx.clear_cache()

        print(
            f"[Illmined Prune CLI] Reloading exported checkpoint for 5D evaluation: {output_dir}",
            flush=True,
        )
        eval_model, eval_tok, model_label, metadata = load_model_and_tokenizer(
            model_path=output_dir,
            quantize_bits=None,
            group_size=args.group_size,
        )
        suites = resolve_suites(args.eval_suite)
        eval_results = evaluate_model(
            model=eval_model,
            tokenizer=eval_tok,
            model_label=model_label,
            suites=suites,
            fast=args.eval_fast,
            metadata=metadata,
        )
        run_name = args.eval_run_name or Path(output_dir).name
        if args.eval_fast and not run_name.endswith("_fast"):
            run_name = f"{run_name}_fast"
        json_path, md_path = save_eval_report(
            results=eval_results,
            output_dir=args.eval_output_dir,
            run_name=run_name,
            baseline_path=args.compare,
        )
        print(Path(md_path).read_text(encoding="utf-8"), flush=True)
        print(f"[Illmined Prune CLI] Saved eval JSON: {json_path}", flush=True)
        print(f"[Illmined Prune CLI] Saved eval Markdown: {md_path}", flush=True)

    return {
        "saved_paths": saved_paths,
        "pruning_report": pruning_report,
        "eval_results": eval_results,
    }


if __name__ == "__main__":
    main()

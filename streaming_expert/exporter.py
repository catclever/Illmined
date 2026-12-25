"""Offline 64-aligned 4-bit micro-expert store exporter for Qwen3 / MLX.

Converts a BF16 (or quantized) Qwen3 checkpoint into a self-contained
``streaming_expert`` store directory:
  - ``base_resident.safetensors``: quantized embeddings/head/attention/norms,
    protected boundary layers' full 4-bit MLPs, and compact FP16 streaming
    metadata (``router_centroids`` + ``down_col_norm_sq``, <10 MB total).
  - ``experts/layer_{idx:02d}.bin``: 64-aligned 4-bit micro-expert binary shards
    for every streaming layer, ready for zero-dequantization ``os.pread``.
  - ``manifest.json``, ``config.json``, and tokenizer files.

Strictly lazy ``mlx`` / ``mlx_lm`` imports so pure helpers remain CPU-testable.

Example CLI usage:
    HF_HUB_OFFLINE=1 .venv/bin/python -m streaming_expert.exporter \
        --model Qwen/Qwen3-8B \
        --output streaming_expert/outputs/stores/qwen3_8b_e64_q4
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .clustering import (
    ClusterMode,
    cluster_ffn_neurons_np,
    score_experts_from_act_sq_np,
    validate_expert_partition,
)
from .store import mlx_array_to_raw_np, pack_layer_experts_bin

MANIFEST_SCHEMA_VERSION = "1.0"
_FP16_MAX = 65504.0


def choose_num_experts(
    intermediate_size: int,
    *,
    num_experts: int | None = None,
    expert_width: int = 64,
    group_size: int = 64,
) -> tuple[int, int]:
    """Resolve valid 64-aligned ``(num_experts, expert_width)`` for ``intermediate_size``.

    If ``num_experts`` is explicitly provided, validates it directly. Otherwise
    checks ``expert_width`` first (default 64 -> 96 experts on Qwen3-1.7B 6144,
    192 experts on Qwen3-8B 12288), then falls back to ``[64, 128, 192, 256]``.
    """
    inter = int(intermediate_size)
    gsize = int(group_size)
    if num_experts is not None:
        w = validate_expert_partition(inter, int(num_experts), gsize)
        return int(num_experts), w

    candidates: list[int] = []
    if expert_width is not None and int(expert_width) > 0:
        candidates.append(int(expert_width))
    for w in (64, 128, 192, 256):
        if w not in candidates:
            candidates.append(w)

    for w in candidates:
        if w % gsize == 0 and inter % w == 0:
            n_exp = inter // w
            validate_expert_partition(inter, n_exp, gsize)
            return n_exp, w

    raise ValueError(
        f"Cannot partition intermediate_size={inter} into group_size={gsize}-aligned "
        f"experts with candidate widths {candidates}"
    )


def _resolve_source_model_dir(model_path: str) -> Path | None:
    local = Path(model_path)
    if local.is_dir():
        return local
    try:
        from mlx_lm.utils import hf_repo_to_path

        resolved = hf_repo_to_path(model_path)
        if resolved.is_dir():
            return resolved
    except Exception:
        pass
    try:
        from mlx_lm.utils import _download

        resolved = _download(
            model_path,
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "tokenizer*",
                "vocab*",
                "merges*",
                "special_tokens*",
                "*.jinja",
            ],
        )
        if resolved.is_dir():
            return resolved
    except Exception:
        pass
    return None


def _copy_tokenizer_files(src_dir: Path | None, dst_dir: Path, tokenizer: Any) -> None:
    saved = False
    if tokenizer is not None:
        raw_tok = getattr(tokenizer, "_tokenizer", tokenizer)
        if hasattr(raw_tok, "save_pretrained"):
            try:
                raw_tok.save_pretrained(str(dst_dir))
                saved = True
            except Exception:
                saved = False
    if src_dir is not None:
        gen_cfg = src_dir / "generation_config.json"
        if gen_cfg.is_file():
            shutil.copy2(gen_cfg, dst_dir / "generation_config.json")
        if not saved:
            patterns = (
                "tokenizer*.json",
                "tokenizer.model",
                "vocab*",
                "merges*",
                "special_tokens*",
                "added_tokens*",
                "chat_template*",
                "*.jinja",
                "*.tiktoken",
            )
            for pat in patterns:
                for file_path in src_dir.glob(pat):
                    if file_path.is_file():
                        shutil.copy2(file_path, dst_dir / file_path.name)


def _extract_dense_weight_mlx(linear_or_emb: Any) -> Any:
    """Return dense MLX weight tensor, dequantizing if the module is already quantized."""
    import mlx.core as mx

    if hasattr(linear_or_emb, "scales") and hasattr(linear_or_emb, "bits"):
        return mx.dequantize(
            linear_or_emb.weight,
            scales=linear_or_emb.scales,
            biases=getattr(linear_or_emb, "biases", None),
            group_size=int(linear_or_emb.group_size),
            bits=int(linear_or_emb.bits),
            mode=str(getattr(linear_or_emb, "mode", "affine")),
        )
    return linear_or_emb.weight


def _quantize_module_into_dict(
    mod: Any,
    prefix: str,
    target_dict: dict[str, Any],
    *,
    group_size: int,
    bits: int,
    mode: str = "affine",
) -> None:
    """Quantize a Linear or Embedding module into ``target_dict`` under ``prefix``."""
    import mlx.core as mx

    if (
        hasattr(mod, "scales")
        and hasattr(mod, "bits")
        and int(mod.bits) == int(bits)
        and int(mod.group_size) == int(group_size)
        and str(getattr(mod, "mode", "affine")) == mode
    ):
        w, s = mod.weight, mod.scales
        b = getattr(mod, "biases", None)
    else:
        dense_w = _extract_dense_weight_mlx(mod)
        q_out = mx.quantize(dense_w, group_size=group_size, bits=bits, mode=mode)
        w, s = q_out[0], q_out[1]
        b = q_out[2] if len(q_out) > 2 else None

    target_dict[f"{prefix}.weight"] = w
    target_dict[f"{prefix}.scales"] = s
    if b is not None:
        target_dict[f"{prefix}.biases"] = b
    if hasattr(mod, "bias") and getattr(mod, "bias", None) is not None:
        target_dict[f"{prefix}.bias"] = mod.bias


def export_streaming_expert_store(
    model_path: str,
    output_dir: str | Path,
    *,
    num_experts: int | None = None,
    expert_width: int = 64,
    bits: int = 4,
    group_size: int = 64,
    protect_first: int = 4,
    protect_last: int = 1,
    cluster_mode: ClusterMode | None = None,
    calib_samples: int = 32,
    calib_seq_len: int = 256,
    calib_path: str = "data/calibration_corpus_3k_omni.jsonl",
    seed: int = 42,
) -> dict[str, Any]:
    """Export a Qwen3 model into a 64-aligned 4-bit streaming micro-expert store.

    When ``calib_samples > 0`` (default ``32``), runs a fast layer-by-layer
    calibration pass using Illmined's bilingual + ChatML calibration mix to:
      1. Pack co-firing neurons into 64-channel micro-experts via
         ``"coactivation"`` balanced spherical K-means (default mode).
      2. Compute a lightweight universal language/ChatML ``base_prior``
         (``float16``, <1 KB/layer) stored in ``base_resident.safetensors`` to
         prevent short-prompt grammar/anti-loop collapse.

    Processes transformer layers sequentially and releases each layer's BF16
    weights immediately after packing its binary shard so peak export RAM stays
    strictly bounded.
    """
    import mlx.core as mx
    from mlx_lm import load as mlx_load
    from mlx_lm.models.activations import swiglu
    from mlx_lm.models.base import create_attention_mask

    if bits not in (2, 3, 4, 6, 8):
        raise ValueError(f"Unsupported bits={bits}; expected one of 2, 3, 4, 6, 8")
    if 32 % bits != 0:
        raise ValueError(f"bits={bits} must divide 32 for packed uint32 expert slicing")
    if calib_samples < 0:
        raise ValueError(f"calib_samples must be >= 0, got {calib_samples}")

    eff_cluster_mode: ClusterMode
    if cluster_mode is None:
        eff_cluster_mode = "coactivation" if calib_samples > 0 else "weight_cosine"
    else:
        eff_cluster_mode = cluster_mode
        if eff_cluster_mode == "coactivation" and calib_samples == 0:
            eff_cluster_mode = "weight_cosine"

    t_start = time.perf_counter()
    out_path = Path(output_dir)
    experts_dir = out_path / "experts"
    experts_dir.mkdir(parents=True, exist_ok=True)

    print(f"[streaming_expert.exporter] Loading base model: {model_path}", flush=True)
    model, tokenizer = mlx_load(model_path)

    src_dir = _resolve_source_model_dir(model_path)
    if src_dir is not None and (src_dir / "config.json").is_file():
        model_config = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    elif hasattr(model, "args") and dataclasses.is_dataclass(model.args):
        model_config = dataclasses.asdict(model.args)
    else:
        raise ValueError(f"Could not locate config.json for {model_path}")

    inner = model.model
    layers = inner.layers
    num_layers = len(layers)
    hidden_size = int(model_config["hidden_size"])
    intermediate_size = int(model_config["intermediate_size"])
    tie_word_embeddings = bool(model_config.get("tie_word_embeddings", False))

    n_exp, exp_width = choose_num_experts(
        intermediate_size,
        num_experts=num_experts,
        expert_width=expert_width,
        group_size=group_size,
    )
    pack_factor = 32 // int(bits)
    w_packed_per_exp = exp_width // pack_factor
    groups_per_exp = exp_width // int(group_size)

    protected_layers = [
        i for i in range(num_layers) if i < int(protect_first) or i >= num_layers - int(protect_last)
    ]
    protected_set = set(protected_layers)
    streaming_layers = [i for i in range(num_layers) if i not in protected_set]

    # Optional bilingual + ChatML calibration hidden states for co-activation clustering & base_prior.
    calib_h: Any = None
    calib_mask: Any = None
    num_calib_actual = 0
    calib_batch_size = 8
    if calib_samples > 0:
        from structural_pruning.calibration import (
            load_calibration_texts,
            tokenize_calibration_batches,
        )

        calib_texts = load_calibration_texts(
            path=calib_path,
            num_samples=int(calib_samples),
            seed=int(seed),
            include_english_anchors=True,
            tokenizer=tokenizer,
            chat_mix_ratio=0.25,
        )
        calib_batches = tokenize_calibration_batches(
            tokenizer,
            calib_texts,
            seq_len=int(calib_seq_len),
            max_samples=int(calib_samples),
        )
        if calib_batches:
            num_calib_actual = len(calib_batches)
            calib_ids = mx.array(calib_batches, dtype=mx.int32)
            calib_h = inner.embed_tokens(calib_ids)
            calib_mask = create_attention_mask(calib_h)
            mx.eval(calib_h)
            del calib_ids
        else:
            eff_cluster_mode = "weight_cosine"

    print(
        f"[streaming_expert.exporter] layers={num_layers} (protected={protected_layers}, "
        f"streaming={len(streaming_layers)}), I={intermediate_size} -> {n_exp} experts x "
        f"{exp_width}ch ({bits}-bit g{group_size}, mode={eff_cluster_mode}, "
        f"calib={num_calib_actual}x{calib_seq_len})",
        flush=True,
    )

    base_weights: dict[str, Any] = {}

    # 1. Embeddings, final norm, and optional untied lm_head.
    _quantize_module_into_dict(
        inner.embed_tokens,
        "model.embed_tokens",
        base_weights,
        group_size=group_size,
        bits=bits,
    )
    base_weights["model.norm.weight"] = inner.norm.weight
    if not tie_word_embeddings and hasattr(model, "lm_head"):
        _quantize_module_into_dict(
            model.lm_head,
            "lm_head",
            base_weights,
            group_size=group_size,
            bits=bits,
        )
    mx.eval(*base_weights.values())

    # 2. Process transformer layers one by one.
    manifest_layers: dict[str, Any] = {}
    total_experts_disk_bytes = 0
    streaming_meta_bytes = 0
    has_base_prior = False

    for idx in range(num_layers):
        layer = layers[idx]
        prefix = f"model.layers.{idx}"

        # Propagate calibration hidden states through attention BEFORE discarding layer.
        coact_np: np.ndarray | None = None
        calib_act_sq_np: np.ndarray | None = None
        if calib_h is not None:
            attn_chunks: list[Any] = []
            for b0 in range(0, num_calib_actual, calib_batch_size):
                hb = calib_h[b0 : b0 + calib_batch_size]
                rb = layer.self_attn(layer.input_layernorm(hb), calib_mask, cache=None)
                hb_after = hb + rb
                mx.eval(hb_after)
                attn_chunks.append(hb_after)
                del hb, rb
            calib_h = mx.concatenate(attn_chunks, axis=0)
            del attn_chunks

        # LayerNorms and Qwen3 QK-Norms.
        base_weights[f"{prefix}.input_layernorm.weight"] = layer.input_layernorm.weight
        base_weights[f"{prefix}.post_attention_layernorm.weight"] = (
            layer.post_attention_layernorm.weight
        )
        attn = layer.self_attn
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            base_weights[f"{prefix}.self_attn.q_norm.weight"] = attn.q_norm.weight
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            base_weights[f"{prefix}.self_attn.k_norm.weight"] = attn.k_norm.weight

        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            _quantize_module_into_dict(
                getattr(attn, proj_name),
                f"{prefix}.self_attn.{proj_name}",
                base_weights,
                group_size=group_size,
                bits=bits,
            )

        if idx in protected_set:
            if calib_h is not None:
                mlp_chunks: list[Any] = []
                for b0 in range(0, num_calib_actual, calib_batch_size):
                    hb = calib_h[b0 : b0 + calib_batch_size]
                    rb = layer.mlp(layer.post_attention_layernorm(hb))
                    hb_next = hb + rb
                    mx.eval(hb_next)
                    mlp_chunks.append(hb_next)
                    del hb, rb
                calib_h = mx.concatenate(mlp_chunks, axis=0)
                del mlp_chunks

            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                _quantize_module_into_dict(
                    getattr(layer.mlp, proj_name),
                    f"{prefix}.mlp.{proj_name}",
                    base_weights,
                    group_size=group_size,
                    bits=bits,
                )
            mx.eval(
                *[
                    v
                    for k, v in base_weights.items()
                    if k.startswith(f"{prefix}.")
                ]
            )
            print(
                f"  [Layer {idx:02d}/{num_layers - 1:02d}] PROTECTED (resident 100% Q{bits})",
                flush=True,
            )
        else:
            t_l0 = time.perf_counter()
            if calib_h is not None:
                # Propagate calibration hidden states through full BF16 MLP while
                # collecting per-sample RMS co-activation profiles + universal channel energy
                # (including BOS position 0 per Qwen3 Structural Pruning Law #1).
                mlp_chunks = []
                rms_cols: list[np.ndarray] = []
                act_sq_accum: Any = None
                total_calib_tokens = 0
                for b0 in range(0, num_calib_actual, calib_batch_size):
                    hb = calib_h[b0 : b0 + calib_batch_size]
                    mlp_in = layer.post_attention_layernorm(hb)
                    act = swiglu(layer.mlp.gate_proj(mlp_in), layer.mlp.up_proj(mlp_in))
                    act_sq = act.astype(mx.float32) ** 2
                    sample_rms = mx.sqrt(mx.mean(act_sq, axis=1) + 1e-12)  # [B_mb, I]
                    batch_sq = mx.sum(act_sq, axis=(0, 1))  # [I]
                    act_sq_accum = batch_sq if act_sq_accum is None else (act_sq_accum + batch_sq)
                    total_calib_tokens += int(hb.shape[0]) * int(hb.shape[1])
                    hb_next = hb + layer.mlp.down_proj(act)
                    mx.eval(hb_next, sample_rms, act_sq_accum)
                    rms_cols.append(np.array(sample_rms, dtype=np.float32, copy=True).T)
                    mlp_chunks.append(hb_next)
                    del hb, mlp_in, act, act_sq, sample_rms, batch_sq
                calib_h = mx.concatenate(mlp_chunks, axis=0)
                coact_np = np.concatenate(rms_cols, axis=1)  # [I, num_calib_actual]
                calib_act_sq_np = (
                    np.array(act_sq_accum, dtype=np.float32, copy=True)
                    / float(max(total_calib_tokens, 1))
                )
                del mlp_chunks, rms_cols, act_sq_accum

            gate_dense = _extract_dense_weight_mlx(layer.mlp.gate_proj)
            up_dense = _extract_dense_weight_mlx(layer.mlp.up_proj)
            down_dense = _extract_dense_weight_mlx(layer.mlp.down_proj)
            mx.eval(gate_dense, up_dense, down_dense)

            gate_f32_np = np.array(gate_dense.astype(mx.float32), copy=False)
            cluster_res = cluster_ffn_neurons_np(
                gate_f32_np,
                num_experts=n_exp,
                group_size=group_size,
                mode=eff_cluster_mode,
                coact_features=coact_np if eff_cluster_mode == "coactivation" else None,
                seed=int(seed) + idx,
            )
            del gate_f32_np, coact_np

            perm_np = cluster_res["permutation"]
            centroids_np = cluster_res["centroids"]
            perm_mx = mx.array(perm_np, dtype=mx.int32)

            # Mathematically equivalent neuron permutation in original BF16/FP16 dtype.
            gate_perm = mx.take(gate_dense, perm_mx, axis=0)
            up_perm = mx.take(up_dense, perm_mx, axis=0)
            down_perm = mx.take(down_dense, perm_mx, axis=1)
            del gate_dense, up_dense, down_dense, perm_mx

            # Exact output-norm squared per down_proj column (grouped [E, W_e] in FP16).
            down_col_norm_sq_f32 = mx.sum(down_perm.astype(mx.float32) ** 2, axis=0)
            down_col_norm_sq_mx = mx.clip(down_col_norm_sq_f32, 0.0, _FP16_MAX).reshape(
                n_exp, exp_width
            ).astype(mx.float16)
            centroids_mx = mx.array(centroids_np, dtype=mx.float16)

            base_weights[f"streaming_meta.layers.{idx}.router_centroids"] = centroids_mx
            base_weights[f"streaming_meta.layers.{idx}.down_col_norm_sq"] = (
                down_col_norm_sq_mx
            )
            streaming_meta_bytes += int(centroids_mx.nbytes) + int(
                down_col_norm_sq_mx.nbytes
            )

            if calib_act_sq_np is not None:
                mx.eval(down_col_norm_sq_f32)
                down_norm_np = np.array(down_col_norm_sq_f32, dtype=np.float32, copy=False)
                calib_act_perm = calib_act_sq_np[perm_np]
                prior_raw = score_experts_from_act_sq_np(
                    calib_act_perm, down_norm_np, n_exp
                )
                prior_mean = float(np.mean(prior_raw))
                prior_norm = (
                    prior_raw / prior_mean if prior_mean > 1e-12 else np.ones(n_exp, dtype=np.float32)
                )
                prior_mx = mx.array(np.clip(prior_norm, 0.0, _FP16_MAX), dtype=mx.float16)
                base_weights[f"streaming_meta.layers.{idx}.base_prior"] = prior_mx
                streaming_meta_bytes += int(prior_mx.nbytes)
                has_base_prior = True
                del calib_act_sq_np, down_norm_np, calib_act_perm, prior_raw, prior_norm, prior_mx
            del down_col_norm_sq_f32

            # Native 4-bit g64 quantization of the permuted full layer.
            gate_w, gate_s, gate_b = mx.quantize(
                gate_perm, group_size=group_size, bits=bits, mode="affine"
            )
            up_w, up_s, up_b = mx.quantize(
                up_perm, group_size=group_size, bits=bits, mode="affine"
            )
            down_w, down_s, down_b = mx.quantize(
                down_perm, group_size=group_size, bits=bits, mode="affine"
            )
            mx.eval(
                gate_w, gate_s, gate_b,
                up_w, up_s, up_b,
                down_w, down_s, down_b,
                centroids_mx, down_col_norm_sq_mx,
            )
            del gate_perm, up_perm, down_perm

            # Convert to raw bit-exact NumPy arrays (BF16 -> uint16 view) once per layer.
            raw_tensors: dict[str, np.ndarray] = {}
            dtype_tags: dict[str, str] = {}
            for tname, tarr in (
                ("gate_w", gate_w),
                ("gate_s", gate_s),
                ("gate_b", gate_b),
                ("up_w", up_w),
                ("up_s", up_s),
                ("up_b", up_b),
                ("down_w", down_w),
                ("down_s", down_s),
                ("down_b", down_b),
            ):
                raw_np, tag = mlx_array_to_raw_np(tarr)
                raw_tensors[tname] = raw_np
                dtype_tags[tname] = tag

            del gate_w, gate_s, gate_b, up_w, up_s, up_b, down_w, down_s, down_b

            # Slice into E 64-aligned micro-experts and pack contiguously to disk.
            experts_np_list: list[dict[str, np.ndarray]] = []
            for e in range(n_exp):
                r0 = e * exp_width
                r1 = r0 + exp_width
                dw0 = e * w_packed_per_exp
                dw1 = dw0 + w_packed_per_exp
                dg0 = e * groups_per_exp
                dg1 = dg0 + groups_per_exp
                experts_np_list.append(
                    {
                        "gate_w": raw_tensors["gate_w"][r0:r1, :],
                        "gate_s": raw_tensors["gate_s"][r0:r1, :],
                        "gate_b": raw_tensors["gate_b"][r0:r1, :],
                        "up_w": raw_tensors["up_w"][r0:r1, :],
                        "up_s": raw_tensors["up_s"][r0:r1, :],
                        "up_b": raw_tensors["up_b"][r0:r1, :],
                        "down_w": raw_tensors["down_w"][:, dw0:dw1],
                        "down_s": raw_tensors["down_s"][:, dg0:dg1],
                        "down_b": raw_tensors["down_b"][:, dg0:dg1],
                    }
                )

            rel_file = f"experts/layer_{idx:02d}.bin"
            layer_entry = pack_layer_experts_bin(
                out_path / rel_file,
                experts_np_list,
                dtype_tags=dtype_tags,
                rel_file=rel_file,
            )
            manifest_layers[str(idx)] = layer_entry
            total_experts_disk_bytes += int(layer_entry["total_bytes"])
            del experts_np_list, raw_tensors

            dt_l = time.perf_counter() - t_l0
            print(
                f"  [Layer {idx:02d}/{num_layers - 1:02d}] STREAMING shard packed -> {rel_file} "
                f"({layer_entry['total_bytes'] / (1024**2):.1f} MB, {dt_l:.2f}s)",
                flush=True,
            )

        # Immediately release source layer weights from RAM.
        layers[idx] = None  # type: ignore[assignment]
        gc.collect()
        mx.clear_cache()

    del calib_h, calib_mask, model, inner, layers
    gc.collect()
    mx.clear_cache()

    # 3. Save base_resident.safetensors.
    mx.eval(*base_weights.values())
    base_resident_bytes = sum(int(v.nbytes) for v in base_weights.values())
    base_safetensors_path = out_path / "base_resident.safetensors"
    mx.save_safetensors(
        str(base_safetensors_path),
        base_weights,
        metadata={"format": "mlx"},
    )
    del base_weights
    gc.collect()
    mx.clear_cache()

    # 4. Save self-contained config.json, tokenizer, and manifest.json.
    quant_cfg = {"bits": int(bits), "group_size": int(group_size), "mode": "affine"}
    out_model_cfg = copy.deepcopy(model_config)
    out_model_cfg["quantization"] = copy.deepcopy(quant_cfg)
    out_model_cfg["quantization_config"] = copy.deepcopy(quant_cfg)
    (out_path / "config.json").write_text(
        json.dumps(out_model_cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _copy_tokenizer_files(src_dir, out_path, tokenizer)

    gb = float(1024**3)
    full_q4_equiv_bytes = base_resident_bytes - streaming_meta_bytes + total_experts_disk_bytes
    expected_res_45_bytes = base_resident_bytes + int(round(total_experts_disk_bytes * 0.45))
    expected_res_35_bytes = base_resident_bytes + int(round(total_experts_disk_bytes * 0.35))

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "base_model": str(model_path),
        "model_type": str(model_config.get("model_type", "qwen3")),
        "num_layers": int(num_layers),
        "hidden_size": int(hidden_size),
        "intermediate_size": int(intermediate_size),
        "tie_word_embeddings": bool(tie_word_embeddings),
        "bits": int(bits),
        "group_size": int(group_size),
        "mode": "affine",
        "cluster_mode": str(eff_cluster_mode),
        "has_base_prior": bool(has_base_prior),
        "calib_samples": int(num_calib_actual),
        "calib_seq_len": int(calib_seq_len) if num_calib_actual > 0 else 0,
        "seed": int(seed),
        "protect_first": int(protect_first),
        "protect_last": int(protect_last),
        "protected_layers": protected_layers,
        "streaming_layers": streaming_layers,
        "num_experts": int(n_exp),
        "expert_width": int(exp_width),
        "base_resident_file": "base_resident.safetensors",
        "footprint": {
            "base_resident_bytes": int(base_resident_bytes),
            "base_resident_gb": base_resident_bytes / gb,
            "streaming_meta_bytes": int(streaming_meta_bytes),
            "streaming_meta_mb": streaming_meta_bytes / (1024.0 * 1024.0),
            "total_experts_disk_bytes": int(total_experts_disk_bytes),
            "total_experts_disk_gb": total_experts_disk_bytes / gb,
            "full_q4_equiv_bytes": int(full_q4_equiv_bytes),
            "full_q4_equiv_gb": full_q4_equiv_bytes / gb,
            "expected_resident_gb_at_045": expected_res_45_bytes / gb,
            "expected_resident_gb_at_035": expected_res_35_bytes / gb,
        },
        "layers": manifest_layers,
    }
    (out_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    elapsed_s = time.perf_counter() - t_start
    fp = manifest["footprint"]
    print("\n[streaming_expert.exporter] Export complete!", flush=True)
    print(f"  Output dir                 : {out_path}", flush=True)
    print(f"  base_resident_gb           : {fp['base_resident_gb']:.3f} GB "
          f"(incl. {fp['streaming_meta_mb']:.2f} MB router/norm meta)", flush=True)
    print(f"  total_experts_disk_gb      : {fp['total_experts_disk_gb']:.3f} GB", flush=True)
    print(f"  full_q4_equiv_gb           : {fp['full_q4_equiv_gb']:.3f} GB", flush=True)
    print(
        f"  expected resident @ 0.45   : {fp['expected_resident_gb_at_045']:.3f} GB "
        f"({(1.0 - fp['expected_resident_gb_at_045'] / fp['full_q4_equiv_gb']) * 100.0:.1f}% savings)",
        flush=True,
    )
    print(
        f"  expected resident @ 0.35   : {fp['expected_resident_gb_at_035']:.3f} GB "
        f"({(1.0 - fp['expected_resident_gb_at_035'] / fp['full_q4_equiv_gb']) * 100.0:.1f}% savings)",
        flush=True,
    )
    print(f"  Elapsed                    : {elapsed_s:.1f}s", flush=True)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a Qwen3 model into a 64-aligned 4-bit streaming micro-expert store."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HF model ID or local checkpoint path (e.g., Qwen/Qwen3-8B or Qwen/Qwen3-1.7B).",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output store directory (will be created if missing).",
    )
    parser.add_argument(
        "--num-experts",
        type=int,
        default=None,
        help="Explicit number of micro-experts per streaming layer (must yield width % group_size == 0).",
    )
    parser.add_argument(
        "--expert-width",
        type=int,
        default=64,
        help="Target expert width when --num-experts is omitted (default: 64).",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=4,
        choices=[2, 4, 8],
        help="Quantization bit width (default: 4).",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=64,
        choices=[32, 64, 128],
        help="Quantization group size (default: 64).",
    )
    parser.add_argument(
        "--protect-first",
        type=int,
        default=4,
        help="Number of leading layers kept 100%% resident (default: 4).",
    )
    parser.add_argument(
        "--protect-last",
        type=int,
        default=1,
        help="Number of trailing layers kept 100%% resident (default: 1).",
    )
    parser.add_argument(
        "--cluster-mode",
        type=str,
        default="auto",
        choices=["auto", "coactivation", "weight_cosine", "norm"],
        help="Offline neuron clustering strategy (default: auto -> coactivation when calib-samples > 0).",
    )
    parser.add_argument(
        "--calib-samples",
        type=int,
        default=32,
        help="Number of bilingual+ChatML calibration sequences for co-activation clustering & base_prior (0 disables; default: 32).",
    )
    parser.add_argument(
        "--calib-seq-len",
        type=int,
        default=256,
        help="Token length per calibration sequence (default: 256).",
    )
    parser.add_argument(
        "--calib-path",
        type=str,
        default="data/calibration_corpus_3k_omni.jsonl",
        help="Path to calibration JSONL corpus (falls back to built-in bilingual+ChatML mix).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic clustering PRNG seed (default: 42).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    resolved_mode: ClusterMode | None = (
        None if args.cluster_mode == "auto" else args.cluster_mode
    )
    return export_streaming_expert_store(
        model_path=args.model,
        output_dir=args.output,
        num_experts=args.num_experts,
        expert_width=args.expert_width,
        bits=args.bits,
        group_size=args.group_size,
        protect_first=args.protect_first,
        protect_last=args.protect_last,
        cluster_mode=resolved_mode,
        calib_samples=args.calib_samples,
        calib_seq_len=args.calib_seq_len,
        calib_path=args.calib_path,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

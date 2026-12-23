"""Heterogeneous pruned checkpoint serialization and loader for Qwen3 / MLX.

Supports non-uniform per-layer FFN intermediate widths, GQA attention/KV head
counts, pruned layer indices, and both BF16 and native MLX 4-bit quantized
checkpoints (including automatic sharding for large >4.5 GB BF16 checkpoints).

All ``mlx`` / ``mlx_lm`` imports are strictly lazy (inside runtime functions)
so pure config/schema helpers can run in non-Metal environments.
"""

from __future__ import annotations

import copy
import dataclasses
import glob
import json
import shutil
from pathlib import Path
from typing import Any

from .eval.metrics import inspect_model_footprint
from .schedules import validate_pruned_config

PRUNED_CONFIG_FILENAME = "pruned_config.json"
PRUNED_CONFIG_SCHEMA_VERSION = "1.0"
MAX_SHARD_SIZE_BYTES = int(4.5 * (1024**3))


def build_pruned_config(
    base_model: str,
    kept_layer_indices: list[int],
    layer_intermediate_sizes: list[int],
    layer_kv_heads: list[int],
    layer_q_heads: list[int],
    quantization: dict[str, Any] | None = None,
    pruning_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct and validate a canonical ``pruned_config.json`` dictionary."""
    cfg: dict[str, Any] = {
        "schema_version": PRUNED_CONFIG_SCHEMA_VERSION,
        "base_model": str(base_model),
        "num_layers": len(kept_layer_indices),
        "kept_layer_indices": [int(x) for x in kept_layer_indices],
        "layer_intermediate_sizes": [int(x) for x in layer_intermediate_sizes],
        "layer_kv_heads": [int(x) for x in layer_kv_heads],
        "layer_q_heads": [int(x) for x in layer_q_heads],
        "quantization": copy.deepcopy(quantization) if quantization is not None else None,
        "pruning_metadata": (
            copy.deepcopy(pruning_metadata) if pruning_metadata is not None else {}
        ),
    }
    validate_pruned_config(cfg)
    return cfg


def extract_qwen3_layer_specs(model: Any) -> dict[str, list[int]]:
    """Inspect a live Qwen3 model and return per-layer structural dimensions."""
    fp = inspect_model_footprint(model)
    layers = getattr(model, "layers", None)
    if layers is None and hasattr(model, "model"):
        layers = getattr(model.model, "layers", [])
    layers = list(layers or [])

    head_dim = int(fp.get("head_dim", 0))
    layer_q_heads: list[int] = []
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        n_q = None
        if attn is not None:
            for attr in ("n_heads", "num_attention_heads", "num_heads"):
                val = getattr(attn, attr, None)
                if val is not None:
                    n_q = int(val)
                    break
            if n_q is None and head_dim > 0 and getattr(attn, "q_proj", None) is not None:
                n_q = int(attn.q_proj.weight.shape[0]) // head_dim
        if n_q is None:
            n_q = int(getattr(layer, "num_attention_heads", 0))
        layer_q_heads.append(n_q)

    return {
        "kept_layer_indices": list(range(len(layers))),
        "layer_intermediate_sizes": [int(x) for x in fp["layer_intermediate_sizes"]],
        "layer_kv_heads": [int(x) for x in fp["layer_kv_heads"]],
        "layer_q_heads": layer_q_heads,
    }


def rebuild_qwen3_architecture(model: Any, pruned_config: dict[str, Any]) -> Any:
    """Resize a Qwen3 model's layers, MLPs, and Attention blocks to match ``pruned_config``.

    Intended to be called on an unquantized Qwen3 model immediately after
    instantiation (before applying ``nn.quantize`` and ``load_weights``).
    """
    validate_pruned_config(pruned_config)

    from mlx_lm.models.qwen3 import Attention, MLP

    target_num_layers = len(pruned_config["kept_layer_indices"])
    current_layers = model.model.layers

    if len(current_layers) < target_num_layers:
        raise ValueError(
            f"Model has only {len(current_layers)} layers, cannot rebuild "
            f"{target_num_layers} layers from pruned_config."
        )
    if len(current_layers) > target_num_layers:
        model.model.layers = current_layers[:target_num_layers]

    model.model.num_hidden_layers = target_num_layers
    if hasattr(model, "args") and hasattr(model.args, "num_hidden_layers"):
        model.args.num_hidden_layers = target_num_layers
    if hasattr(model.model, "args") and hasattr(model.model.args, "num_hidden_layers"):
        model.model.args.num_hidden_layers = target_num_layers

    inter_sizes = pruned_config["layer_intermediate_sizes"]
    kv_heads_list = pruned_config["layer_kv_heads"]
    q_heads_list = pruned_config["layer_q_heads"]

    for idx, layer in enumerate(model.model.layers):
        target_inter = int(inter_sizes[idx])
        target_kv = int(kv_heads_list[idx])
        target_q = int(q_heads_list[idx])

        cur_inter = int(layer.mlp.gate_proj.weight.shape[0])
        if cur_inter != target_inter:
            layer.mlp = MLP(layer.hidden_size, target_inter)

        cur_q = int(layer.self_attn.n_heads)
        cur_kv = int(layer.self_attn.n_kv_heads)
        if cur_q != target_q or cur_kv != target_kv:
            layer_args = copy.copy(layer.args)
            layer_args.num_attention_heads = target_q
            layer_args.num_key_value_heads = target_kv
            layer.self_attn = Attention(layer_args)
            layer.num_attention_heads = target_q
            layer.args = layer_args

    return model


def _resolve_source_model_dir(source_model_path: str | None) -> Path | None:
    if not source_model_path:
        return None
    local = Path(source_model_path)
    if local.is_dir():
        return local

    try:
        from mlx_lm.utils import hf_repo_to_path

        resolved = hf_repo_to_path(source_model_path)
        if resolved.is_dir():
            return resolved
    except Exception:
        pass

    try:
        from mlx_lm.utils import _download

        resolved = _download(
            source_model_path,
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


def _is_model_quantized(model: Any) -> bool:
    fp = inspect_model_footprint(model)
    return bool(fp.get("is_quantized", False))


def _partition_weight_shards(
    weights: dict[str, Any],
    max_shard_bytes: int = MAX_SHARD_SIZE_BYTES,
) -> list[dict[str, Any]]:
    shards: list[dict[str, Any]] = []
    cur_shard: dict[str, Any] = {}
    cur_bytes = 0
    for key, arr in weights.items():
        nbytes = int(arr.nbytes)
        if cur_shard and (cur_bytes + nbytes > max_shard_bytes):
            shards.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[key] = arr
        cur_bytes += nbytes
    if cur_shard or not shards:
        shards.append(cur_shard)
    return shards


def _copy_tokenizer_fallback(src_dir: Path, dst_dir: Path) -> None:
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


def save_pruned_checkpoint(
    model: Any,
    tokenizer: Any,
    output_dir: str,
    pruned_config: dict[str, Any],
    source_model_path: str | None = None,
    quantize_bits: int | None = None,
    group_size: int = 64,
) -> str:
    """Save a pruned (BF16 or quantized) Qwen3 checkpoint to ``output_dir``.

    Preserves ``tie_word_embeddings=True`` cleanly via ``tree_flatten(model.parameters())``,
    shards checkpoints exceeding 4.5 GB automatically, writes updated ``config.json``
    and ``pruned_config.json``, and exports tokenizer artifacts.
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    cfg_to_save = copy.deepcopy(pruned_config)
    validate_pruned_config(cfg_to_save)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    already_quantized = _is_model_quantized(model)
    if quantize_bits is not None:
        if not already_quantized:
            nn.quantize(model, group_size=group_size, bits=quantize_bits)
            mx.eval(model.parameters())
            mx.clear_cache()
        cfg_to_save["quantization"] = {
            "bits": int(quantize_bits),
            "group_size": int(group_size),
            "mode": "affine",
        }
        validate_pruned_config(cfg_to_save)
    elif already_quantized and cfg_to_save.get("quantization") is None:
        fp = inspect_model_footprint(model)
        bits_list = fp.get("quantization_bits") or [4]
        cfg_to_save["quantization"] = {
            "bits": int(bits_list[0]),
            "group_size": int(group_size),
            "mode": "affine",
        }
        validate_pruned_config(cfg_to_save)

    # Resolve base config.json
    src_dir = _resolve_source_model_dir(source_model_path or cfg_to_save.get("base_model"))
    base_config: dict[str, Any] = {}
    if src_dir is not None and (src_dir / "config.json").is_file():
        base_config = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
        gen_cfg = src_dir / "generation_config.json"
        if gen_cfg.is_file():
            shutil.copy2(gen_cfg, out_path / "generation_config.json")
    elif hasattr(model, "args") and dataclasses.is_dataclass(model.args):
        base_config = dataclasses.asdict(model.args)
    else:
        raise ValueError(
            "Unable to locate base config.json; pass a valid source_model_path."
        )

    base_config["num_hidden_layers"] = len(cfg_to_save["kept_layer_indices"])
    if cfg_to_save.get("quantization") is not None:
        base_config["quantization"] = copy.deepcopy(cfg_to_save["quantization"])
        base_config["quantization_config"] = copy.deepcopy(cfg_to_save["quantization"])
    else:
        base_config.pop("quantization", None)
        base_config.pop("quantization_config", None)

    (out_path / "config.json").write_text(
        json.dumps(base_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_path / PRUNED_CONFIG_FILENAME).write_text(
        json.dumps(cfg_to_save, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Remove stale weight shards if overwriting an existing output directory.
    for stale in out_path.glob("model*.safetensors*"):
        stale.unlink()

    weights = dict(tree_flatten(model.parameters()))
    mx.eval(*weights.values())

    shards = _partition_weight_shards(weights, max_shard_bytes=MAX_SHARD_SIZE_BYTES)
    total_size = sum(int(v.nbytes) for v in weights.values())
    shards_count = len(shards)

    if shards_count == 1:
        mx.save_safetensors(
            str(out_path / "model.safetensors"),
            shards[0],
            metadata={"format": "mlx"},
        )
    else:
        index_data: dict[str, Any] = {
            "metadata": {"total_size": total_size},
            "weight_map": {},
        }
        for idx, shard in enumerate(shards, start=1):
            shard_name = f"model-{idx:05d}-of-{shards_count:05d}.safetensors"
            mx.save_safetensors(
                str(out_path / shard_name),
                shard,
                metadata={"format": "mlx"},
            )
            for key in shard.keys():
                index_data["weight_map"][key] = shard_name

        index_data["weight_map"] = {
            k: index_data["weight_map"][k] for k in sorted(index_data["weight_map"])
        }
        (out_path / "model.safetensors.index.json").write_text(
            json.dumps(index_data, indent=2) + "\n",
            encoding="utf-8",
        )

    # Export tokenizer artifacts
    tokenizer_saved = False
    if tokenizer is not None:
        raw_tok = getattr(tokenizer, "_tokenizer", tokenizer)
        if hasattr(raw_tok, "save_pretrained"):
            try:
                raw_tok.save_pretrained(str(out_path))
                tokenizer_saved = True
            except Exception:
                tokenizer_saved = False

    if not tokenizer_saved and src_dir is not None:
        _copy_tokenizer_fallback(src_dir, out_path)

    return str(out_path)


def load_pruned_model(model_dir: str) -> tuple[Any, Any, dict[str, Any]]:
    """Load an Illmined heterogeneous pruned Qwen3 checkpoint (BF16 or quantized).

    Returns:
        ``(model, tokenizer, pruned_config)``
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.qwen3 import Model, ModelArgs
    from mlx_lm.tokenizer_utils import load as load_tokenizer
    from mlx_lm.utils import load_config

    path = Path(model_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Pruned checkpoint directory not found: {path}")

    pruned_cfg_path = path / PRUNED_CONFIG_FILENAME
    if not pruned_cfg_path.is_file():
        raise FileNotFoundError(f"Missing {PRUNED_CONFIG_FILENAME} in {path}")

    config = load_config(path)
    pruned_config = json.loads(pruned_cfg_path.read_text(encoding="utf-8"))
    validate_pruned_config(pruned_config)

    config["num_hidden_layers"] = len(pruned_config["kept_layer_indices"])
    model_args = ModelArgs.from_dict(config)
    model = Model(model_args)
    rebuild_qwen3_architecture(model, pruned_config)

    weight_files = sorted(glob.glob(str(path / "model*.safetensors")))
    if not weight_files:
        raise FileNotFoundError(f"No model*.safetensors files found in {path}")

    weights: dict[str, Any] = {}
    for wf in weight_files:
        weights.update(mx.load(wf))

    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)

    quant = pruned_config.get("quantization")
    if quant is not None:
        group_size = int(quant["group_size"])
        bits = int(quant["bits"])
        mode = str(quant.get("mode", "affine"))

        def _class_predicate(module_path: str, module: Any) -> bool:
            if not hasattr(module, "to_quantized"):
                return False
            return f"{module_path}.scales" in weights

        nn.quantize(
            model,
            group_size=group_size,
            bits=bits,
            mode=mode,
            class_predicate=_class_predicate,
        )

    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    model.eval()

    tokenizer = load_tokenizer(path, eos_token_ids=config.get("eos_token_id", None))
    return model, tokenizer, pruned_config

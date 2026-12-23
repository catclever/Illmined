"""Pure NumPy/stdlib metric, sliding-window, repetition, and model footprint utilities.

This module MUST stay free of top-level ``mlx`` imports so that unit tests and
report tools can execute cleanly without a Metal GPU device.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Sequence

_UNIT_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s\w]")


def compute_sliding_window_spans(
    total_len: int,
    window_size: int,
    stride: int,
) -> list[tuple[int, int, int]]:
    """Compute sliding-window causal LM evaluation spans ``(start, end, score_offset)``.

    For each span ``(start, end, score_offset)`` applied to a token sequence
    ``tokens``:
      - Input tokens are ``x = tokens[start : end - 1]``
      - Target tokens are ``y = tokens[start + 1 : end]``
      - Scored targets are ``y[score_offset:]`` (token indices
        ``[start + 1 + score_offset, end)``)

    Guarantees:
      - Every token index is scored at most once (zero double-scoring).
      - When ``stride < window_size``, every token ``1 .. total_len - 1`` is
        scored exactly once with full available left context up to
        ``window_size - 1``.
      - When ``stride == window_size``, chunks advance without overlapping
        scored regions (except the final tail window which shifts back to
        preserve left context while scoring only unseen tail tokens).
    """
    if window_size < 2:
        raise ValueError(f"window_size must be >= 2, got {window_size}")
    if stride < 1 or stride > window_size:
        raise ValueError(f"stride must satisfy 1 <= stride <= window_size, got {stride}")
    if total_len < 2:
        return []

    spans: list[tuple[int, int, int]] = []
    prev_end = 0
    end = min(window_size, total_len)

    while True:
        start = max(0, end - window_size)
        first_new_target_idx = max(start + 1, prev_end)
        if first_new_target_idx < end:
            score_offset = first_new_target_idx - (start + 1)
            spans.append((start, end, score_offset))
        prev_end = end
        if end >= total_len:
            break
        end = min(end + stride, total_len)

    return spans


def compute_ppl_from_nll(total_nll: float, total_tokens: int) -> float:
    """Compute perplexity ``exp(total_nll / total_tokens)`` with overflow guard."""
    if total_tokens <= 0:
        raise ValueError(f"total_tokens must be positive, got {total_tokens}")
    avg_nll = float(total_nll) / float(total_tokens)
    if avg_nll > 700.0:
        return float("inf")
    return math.exp(avg_nll)


def _extract_repetition_units(
    text: str,
    token_ids: Sequence[int] | None = None,
) -> list[Any]:
    if token_ids is not None and len(token_ids) > 0:
        return list(token_ids)
    return _UNIT_TOKEN_RE.findall(text.lower())


def _distinct_n(units: Sequence[Any], n: int) -> float:
    if len(units) < n:
        return 1.0
    total = len(units) - n + 1
    ngrams = {tuple(units[i : i + n]) for i in range(total)}
    return len(ngrams) / total


def _max_ngram_repeat(units: Sequence[Any], n: int) -> int:
    if len(units) < n:
        return 0
    counts = Counter(tuple(units[i : i + n]) for i in range(len(units) - n + 1))
    return max(counts.values()) if counts else 0


def _repeated_char_window_ratio(text: str, window: int = 16) -> float:
    cleaned = text.strip()
    if len(cleaned) < window:
        return 0.0
    total_windows = len(cleaned) - window + 1
    unique_windows = len({cleaned[i : i + window] for i in range(total_windows)})
    return 1.0 - (unique_windows / total_windows)


def compute_repetition_metrics(
    text: str,
    token_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Compute n-gram diversity and degenerate repetition-loop diagnostics.

    Designed to catch real pruning collapse patterns (e.g., repeating markdown
    headings like ``**Introduction**`` x30, stuck sentence loops, or character
    floods like ``000000...``) without false-positiving on coherent prose.
    """
    cleaned = (text or "").strip()
    units = _extract_repetition_units(cleaned, token_ids=token_ids)

    distinct_2 = _distinct_n(units, 2)
    distinct_3 = _distinct_n(units, 3)
    max_4gram_repeat = _max_ngram_repeat(units, 4)
    max_8gram_repeat = _max_ngram_repeat(units, 8)
    char_window_ratio = _repeated_char_window_ratio(cleaned, window=16)

    is_degenerate_loop = bool(
        max_8gram_repeat >= 4
        or max_4gram_repeat >= 8
        or (len(cleaned) >= 48 and char_window_ratio >= 0.45)
        or (len(units) >= 30 and distinct_3 < 0.25)
    )

    return {
        "distinct_2": distinct_2,
        "distinct_3": distinct_3,
        "max_4gram_repeat": max_4gram_repeat,
        "max_8gram_repeat": max_8gram_repeat,
        "repeated_char_window_ratio": char_window_ratio,
        "is_degenerate_loop": is_degenerate_loop,
        "num_units": len(units),
        "char_len": len(cleaned),
    }


def estimate_kv_cache_bytes(
    layer_kv_heads: Sequence[int],
    head_dim: int,
    seq_len: int,
    dtype_bytes: int = 2,
    batch_size: int = 1,
) -> int:
    """Estimate total KV-cache footprint in bytes across potentially heterogeneous layers.

    Formula:
        ``2 * batch_size * seq_len * head_dim * dtype_bytes * sum(layer_kv_heads)``
    """
    if head_dim < 0:
        raise ValueError(f"head_dim must be >= 0, got {head_dim}")
    if seq_len < 0:
        raise ValueError(f"seq_len must be >= 0, got {seq_len}")
    if dtype_bytes <= 0:
        raise ValueError(f"dtype_bytes must be > 0, got {dtype_bytes}")
    if batch_size < 0:
        raise ValueError(f"batch_size must be >= 0, got {batch_size}")

    total_kv_heads = 0
    for h in layer_kv_heads:
        hi = int(h)
        if hi < 0:
            raise ValueError(f"KV head count must be >= 0, got {hi}")
        total_kv_heads += hi

    return 2 * int(batch_size) * int(seq_len) * int(head_dim) * int(dtype_bytes) * total_kv_heads


def _is_array_like(obj: Any) -> bool:
    if obj is None or isinstance(obj, (int, float, bool, str, bytes, dict, list, tuple, set)):
        return False
    return (
        hasattr(obj, "shape")
        and hasattr(obj, "size")
        and hasattr(obj, "itemsize")
        and not callable(getattr(obj, "size", None))
    )


def _array_nbytes(arr: Any) -> int:
    if hasattr(arr, "nbytes") and not callable(arr.nbytes):
        return int(arr.nbytes)
    return int(arr.size) * int(arr.itemsize)


def _is_quantized_module(mod: Any) -> bool:
    return (
        hasattr(mod, "bits")
        and hasattr(mod, "group_size")
        and _is_array_like(getattr(mod, "weight", None))
        and _is_array_like(getattr(mod, "scales", None))
    )


def _iter_direct_members(obj: Any) -> list[tuple[str, Any]]:
    members: list[tuple[str, Any]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not (isinstance(k, str) and k.startswith("_")):
                members.append((str(k), v))
    if hasattr(obj, "__dict__"):
        seen_keys = {k for k, _ in members}
        for k, v in vars(obj).items():
            if not k.startswith("_") and k not in seen_keys:
                members.append((k, v))
    return members


def _iter_modules_duck(model: Any) -> list[tuple[str, Any]]:
    """Yield ``(name, module)`` pairs for MLX models or duck-typed mock trees."""
    if hasattr(model, "named_modules") and callable(model.named_modules):
        return list(model.named_modules())

    collected: list[tuple[str, Any]] = []
    visited: set[int] = set()

    def _walk(prefix: str, node: Any) -> None:
        if node is None or isinstance(node, (int, float, bool, str, bytes)) or _is_array_like(node):
            return
        nid = id(node)
        if nid in visited:
            return
        visited.add(nid)

        if isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                child_prefix = f"{prefix}.{idx}" if prefix else str(idx)
                _walk(child_prefix, item)
            return

        if isinstance(node, dict) and type(node) is dict:
            for k, v in node.items():
                child_prefix = f"{prefix}.{k}" if prefix else str(k)
                _walk(child_prefix, v)
            return

        collected.append((prefix, node))
        for k, v in _iter_direct_members(node):
            child_prefix = f"{prefix}.{k}" if prefix else k
            _walk(child_prefix, v)

    _walk("", model)
    return collected


def _extract_layers(model: Any) -> list[Any]:
    layers = getattr(model, "layers", None)
    if isinstance(layers, (list, tuple)):
        return list(layers)
    inner = getattr(model, "model", None)
    if inner is not None:
        inner_layers = getattr(inner, "layers", None)
        if isinstance(inner_layers, (list, tuple)):
            return list(inner_layers)
    return []


def _infer_head_dim(model: Any, layers: Sequence[Any]) -> int:
    args = getattr(model, "args", None)
    if args is not None and getattr(args, "head_dim", None):
        return int(args.head_dim)

    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        if getattr(attn, "head_dim", None):
            return int(attn.head_dim)
        q_norm = getattr(attn, "q_norm", None)
        if q_norm is not None and _is_array_like(getattr(q_norm, "weight", None)):
            return int(q_norm.weight.shape[0])
        k_norm = getattr(attn, "k_norm", None)
        if k_norm is not None and _is_array_like(getattr(k_norm, "weight", None)):
            return int(k_norm.weight.shape[0])
        n_heads = getattr(attn, "n_heads", None) or getattr(attn, "num_heads", None)
        q_proj = getattr(attn, "q_proj", None)
        if n_heads and q_proj is not None and _is_array_like(getattr(q_proj, "weight", None)):
            return int(q_proj.weight.shape[0]) // int(n_heads)

    if args is not None and getattr(args, "hidden_size", None) and getattr(args, "num_attention_heads", None):
        return int(args.hidden_size) // int(args.num_attention_heads)
    return 0


def _infer_layer_kv_heads(layer: Any, head_dim: int) -> int:
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        return 0
    for attr in ("n_kv_heads", "num_key_value_heads", "n_key_value_heads"):
        val = getattr(attn, attr, None)
        if val is not None:
            return int(val)
    k_proj = getattr(attn, "k_proj", None)
    if head_dim > 0 and k_proj is not None and _is_array_like(getattr(k_proj, "weight", None)):
        return int(k_proj.weight.shape[0]) // head_dim
    return 0


def _infer_layer_intermediate_size(layer: Any) -> int:
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return 0
    for proj_name in ("gate_proj", "up_proj"):
        proj = getattr(mlp, proj_name, None)
        if proj is not None and _is_array_like(getattr(proj, "weight", None)):
            return int(proj.weight.shape[0])
    down_proj = getattr(mlp, "down_proj", None)
    if down_proj is not None and _is_array_like(getattr(down_proj, "weight", None)):
        w = down_proj.weight
        if _is_quantized_module(down_proj):
            pack_bits = int(w.itemsize) * 8
            return (int(w.shape[1]) * pack_bits) // int(down_proj.bits)
        return int(w.shape[1])
    return 0


def inspect_model_footprint(model: Any) -> dict[str, Any]:
    """Inspect a live MLX model (or duck-typed mock) for structural & memory footprint.

    Accurately accounts for both dense ``Linear``/``Embedding`` weights and
    quantized ``QuantizedLinear``/``QuantizedEmbedding`` modules (packed
    ``uint32`` weights + ``scales`` + optional ``biases`` + optional ``bias``).
    """
    logical_params = 0
    weight_bytes = 0
    is_quantized = False
    quant_bits_set: set[int] = set()
    seen_array_ids: set[int] = set()

    for _, mod in _iter_modules_duck(model):
        if _is_quantized_module(mod):
            is_quantized = True
            bits = int(mod.bits)
            quant_bits_set.add(bits)

            w = mod.weight
            if id(w) not in seen_array_ids:
                seen_array_ids.add(id(w))
                pack_bits = int(w.itemsize) * 8
                logical_params += (int(w.size) * pack_bits) // bits
                weight_bytes += _array_nbytes(w)

            scales = mod.scales
            if id(scales) not in seen_array_ids:
                seen_array_ids.add(id(scales))
                weight_bytes += _array_nbytes(scales)

            q_biases = getattr(mod, "biases", None)
            if _is_array_like(q_biases) and id(q_biases) not in seen_array_ids:
                seen_array_ids.add(id(q_biases))
                weight_bytes += _array_nbytes(q_biases)

            out_bias = getattr(mod, "bias", None)
            if _is_array_like(out_bias) and id(out_bias) not in seen_array_ids:
                seen_array_ids.add(id(out_bias))
                logical_params += int(out_bias.size)
                weight_bytes += _array_nbytes(out_bias)
            continue

        for _, member in _iter_direct_members(mod):
            if _is_array_like(member) and id(member) not in seen_array_ids:
                seen_array_ids.add(id(member))
                logical_params += int(member.size)
                weight_bytes += _array_nbytes(member)

    layers = _extract_layers(model)
    head_dim = _infer_head_dim(model, layers)
    layer_kv_heads = [_infer_layer_kv_heads(layer, head_dim) for layer in layers]
    layer_intermediate_sizes = [_infer_layer_intermediate_size(layer) for layer in layers]

    return {
        "logical_params": logical_params,
        "weight_bytes": weight_bytes,
        "weight_gb": weight_bytes / (1024**3),
        "num_layers": len(layers),
        "head_dim": head_dim,
        "layer_kv_heads": layer_kv_heads,
        "layer_intermediate_sizes": layer_intermediate_sizes,
        "is_quantized": is_quantized,
        "quantization_bits": sorted(quant_bits_set),
    }

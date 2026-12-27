"""Native PyTorch/CUDA Dual-Emptiness Adapter for Gemma-4 (`google/gemma-4-31B`).

Supports standard HuggingFace ``config.json`` (both nested ``text_config`` from
multimodal ``Gemma4ForConditionalGeneration`` and flat ``Gemma4TextConfig``) and
loads weights directly from ``*.safetensors`` shards with either
``model.language_model.*`` or ``model.*`` key prefixes.

Key Gemma-4 architectural parity details (verified against ``transformers 5.22.2``):
  - Scaled word embeddings: ``embed_tokens(ids) * sqrt(hidden_size)``.
  - ``Gemma4RMSNorm``: fp32 variance with ``pow(-0.5)``, optional ``with_scale``
    (``v_norm`` has ``with_scale=False``).
  - Sandwich RMSNorm in every decoder layer:
    ``input_layernorm``, ``post_attention_layernorm``,
    ``pre_feedforward_layernorm``, ``post_feedforward_layernorm``,
    plus optional ``layer_scalar`` multiplier at layer exit.
  - Hybrid ``layer_types`` (``sliding_attention`` vs ``full_attention``):
    heterogeneous ``head_dim`` vs ``global_head_dim``,
    ``num_global_key_value_heads``, ``attention_k_eq_v`` (global layers reuse
    raw ``k_proj`` as ``v`` before ``v_norm``), ``scaling = 1.0``, and
    optional ``num_kv_shared_layers`` KV sharing.
  - Per-layer-type RoPE (``default`` for sliding, ``proportional`` partial RoPE
    for full attention where denominator is ``head_dim`` and tail ``inv_freq=0``).
  - GeGLU MLP (``F.gelu(gate, approximate="tanh") * up``) streamed through
    ``HostExpertStore`` (``pinned_cpu`` / ``disk_safetensors``) with online
    Top-K neuron slicing and least-squares ``alpha_l`` output-energy scaling.
  - Hybrid KV management:
    - ``full_attention`` layers use ``TorchSparseKVCache`` with dynamic salience
      eviction.
    - ``sliding_attention`` layers use ``SlidingWindowKVCache`` bounded to
      ``<= sliding_window`` tokens with decoupled logical ``rope_offset``.
  - Prefill Logits Law: ``lm_head`` ONLY on ``h[:, -1:, :]`` -> ``[1, 1, V]``,
    followed by optional ``final_logit_softcapping``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from streaming_expert.clustering import (
    blend_multiturn_expert_scores_np,
    blend_prompt_and_prior_scores_np,
    compute_output_scale_alpha_np,
    compute_token_weights_np,
    should_use_dense_turn_prefill,
)

from .kv_cache import (
    TorchKVSparsityConfig,
    TorchSparseKVCache,
    cache_nbytes,
    cache_peak_nbytes,
    update_salience_and_maybe_evict_torch,
)
from .model import (
    _select_alpha_sample_positions,
    get_device_memory_bytes,
    get_host_rss_bytes,
    reset_device_peak_memory,
    resolve_torch_device,
    resolve_torch_dtype,
    sync_device,
)
from .streaming_mlp import (
    HostExpertStore,
    OffloadMode,
    SafetensorsShardIndex,
    TorchWeightSparsityConfig,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _TORCH_AVAILABLE = True
    _ModuleBase: type = nn.Module
except ImportError:  # pragma: no cover - guarded for pure-MLX envs
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False
    _ModuleBase = object


def _require_torch() -> Any:
    if not _TORCH_AVAILABLE or torch is None:
        raise ImportError(
            "PyTorch is required for cuda_backend.gemma4_adapter runtime operations. "
            "Install optional extra: `uv sync --extra cuda` or `pip install torch>=2.5.0`."
        )
    return torch


def _detect_key_prefix(keys_source: Any) -> str:
    """Detect ``model.language_model.`` (multimodal) vs ``model.`` (text-only) prefix."""
    for candidate in ("model.language_model.", "model."):
        if f"{candidate}embed_tokens.weight" in keys_source:
            return candidate
    raise KeyError(
        "Could not locate embed_tokens.weight under 'model.language_model.' or 'model.' prefix"
    )


# ---------------------------------------------------------------------------
# Architecture Configuration
# ---------------------------------------------------------------------------


@dataclass
class Gemma4TextArchConfig:
    """Text-backbone architecture config parsed from Gemma-4 HF ``config.json``."""

    model_type: str = "gemma4_text"
    vocab_size: int = 262_144
    hidden_size: int = 5376
    intermediate_size: int = 21504
    num_hidden_layers: int = 60
    num_attention_heads: int = 32
    num_key_value_heads: int = 16
    num_global_key_value_heads: int | None = None
    head_dim: int = 256
    global_head_dim: int = 512
    hidden_activation: str = "gelu_pytorch_tanh"
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 262_144
    sliding_window: int = 1024
    layer_types: tuple[str, ...] = ()
    rope_parameters: dict[str, dict[str, Any]] = field(default_factory=dict)
    attention_bias: bool = False
    attention_k_eq_v: bool = False
    num_kv_shared_layers: int = 0
    tie_word_embeddings: bool = True
    final_logit_softcapping: float | None = None
    pad_token_id: int | None = 0
    bos_token_id: int | None = 2
    eos_token_ids: tuple[int, ...] = (1,)
    hidden_size_per_layer_input: int = 0
    enable_moe_block: bool = False

    def __post_init__(self) -> None:
        if not self.layer_types:
            pattern = 6  # default 5:1 sliding:full
            self.layer_types = tuple(
                "sliding_attention" if bool((i + 1) % pattern) else "full_attention"
                for i in range(int(self.num_hidden_layers))
            )
        if not self.rope_parameters:
            self.rope_parameters = {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
                "full_attention": {
                    "rope_type": "proportional",
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1_000_000.0,
                },
            }

    @property
    def first_kv_shared_layer_idx(self) -> int:
        return int(self.num_hidden_layers) - int(self.num_kv_shared_layers)

    def layer_type(self, layer_idx: int) -> str:
        return self.layer_types[int(layer_idx)]

    def layer_head_dim(self, layer_idx: int) -> int:
        return (
            int(self.head_dim)
            if self.layer_type(layer_idx) == "sliding_attention"
            else int(self.global_head_dim)
        )

    def layer_num_kv_heads(self, layer_idx: int) -> int:
        if (
            self.layer_type(layer_idx) == "full_attention"
            and self.attention_k_eq_v
            and self.num_global_key_value_heads is not None
        ):
            return int(self.num_global_key_value_heads)
        return int(self.num_key_value_heads)

    def is_kv_shared_layer(self, layer_idx: int) -> bool:
        return (
            self.num_kv_shared_layers > 0
            and int(layer_idx) >= self.first_kv_shared_layer_idx
        )

    def is_full_attention(self, layer_idx: int) -> bool:
        return self.layer_type(layer_idx) == "full_attention"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Gemma4TextArchConfig:
        # Unwrap nested `text_config` when given top-level multimodal config.json
        outer_tie = data.get("tie_word_embeddings")
        if "text_config" in data and isinstance(data["text_config"], Mapping):
            raw = dict(data["text_config"])
        else:
            raw = dict(data)

        num_layers = int(raw.get("num_hidden_layers", 30))
        layer_types_raw = raw.get("layer_types")
        if layer_types_raw is None:
            layer_types = tuple(
                "sliding_attention" if bool((i + 1) % 6) else "full_attention"
                for i in range(num_layers)
            )
        else:
            layer_types = tuple(str(x) for x in layer_types_raw)
        if layer_types and layer_types[-1] != "full_attention":
            layer_types = layer_types[:-1] + ("full_attention",)

        attention_k_eq_v = bool(raw.get("attention_k_eq_v", False))
        head_dim = int(raw.get("head_dim", 256))
        global_head_dim = int(raw.get("global_head_dim", head_dim))
        num_kv_heads = int(raw.get("num_key_value_heads", raw.get("num_attention_heads", 8)))
        num_global_kv_raw = raw.get("num_global_key_value_heads")
        num_global_kv_heads = (
            int(num_global_kv_raw) if num_global_kv_raw is not None else None
        )

        # Also check per_layer_config overrides if serialized from transformers >= 5.22
        # (note: transformers 5.22 zero-pads numeric keys as e.g. '05', '11'!)
        plc = raw.get("per_layer_config")
        if isinstance(plc, Mapping):
            plc_by_idx: dict[int, Mapping[str, Any]] = {}
            for k, v in plc.items():
                if not isinstance(v, Mapping):
                    continue
                try:
                    plc_by_idx[int(k)] = v
                except (TypeError, ValueError):
                    continue
            for idx, ltype in enumerate(layer_types):
                if ltype == "full_attention":
                    entry = plc_by_idx.get(idx)
                    if entry is not None:
                        if "head_dim" in entry and "global_head_dim" not in raw:
                            global_head_dim = int(entry["head_dim"])
                        if (
                            "num_key_value_heads" in entry
                            and num_global_kv_heads is None
                            and attention_k_eq_v
                        ):
                            num_global_kv_heads = int(entry["num_key_value_heads"])
                        break

        rope_raw = raw.get("rope_parameters")
        if isinstance(rope_raw, Mapping) and (
            "sliding_attention" in rope_raw or "full_attention" in rope_raw
        ):
            rope_parameters = {
                str(k): dict(v) for k, v in rope_raw.items() if isinstance(v, Mapping)
            }
        else:
            rope_parameters = {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
                "full_attention": {
                    "rope_type": "proportional",
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1_000_000.0,
                },
            }

        eos_raw = raw.get("eos_token_id", data.get("eos_token_id", 1))
        if isinstance(eos_raw, int):
            eos_ids: tuple[int, ...] = (int(eos_raw),)
        elif isinstance(eos_raw, (list, tuple)):
            eos_ids = tuple(int(x) for x in eos_raw if x is not None)
        else:
            eos_ids = ()

        tie_emb = raw.get("tie_word_embeddings", outer_tie)
        tie_word_embeddings = True if tie_emb is None else bool(tie_emb)

        softcap_raw = raw.get("final_logit_softcapping")
        final_softcap = float(softcap_raw) if softcap_raw is not None else None

        return cls(
            model_type=str(raw.get("model_type", "gemma4_text")),
            vocab_size=int(raw.get("vocab_size", 262_144)),
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=num_layers,
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=num_kv_heads,
            num_global_key_value_heads=num_global_kv_heads,
            head_dim=head_dim,
            global_head_dim=global_head_dim,
            hidden_activation=str(raw.get("hidden_activation", "gelu_pytorch_tanh")),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 262_144)),
            sliding_window=int(raw.get("sliding_window", 1024)),
            layer_types=layer_types,
            rope_parameters=rope_parameters,
            attention_bias=bool(raw.get("attention_bias", False)),
            attention_k_eq_v=attention_k_eq_v,
            num_kv_shared_layers=int(raw.get("num_kv_shared_layers", 0)),
            tie_word_embeddings=tie_word_embeddings,
            final_logit_softcapping=final_softcap,
            pad_token_id=raw.get("pad_token_id", 0),
            bos_token_id=raw.get("bos_token_id", 2),
            eos_token_ids=eos_ids,
            hidden_size_per_layer_input=int(raw.get("hidden_size_per_layer_input", 0)),
            enable_moe_block=bool(raw.get("enable_moe_block", False)),
        )

    @classmethod
    def from_json(cls, config_path: str | Path) -> Gemma4TextArchConfig:
        payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)


# ---------------------------------------------------------------------------
# Sliding-Window KV Cache (bounded <= sliding_window, decoupled rope_offset)
# ---------------------------------------------------------------------------


class SlidingWindowKVCache:
    """Bounded FIFO sliding-window KV cache for Gemma-4 ``sliding_attention`` layers.

    Tracks logical ``offset`` (``_rope_offset``) independently of physical stored
    length (``size() <= max_window``).  During multi-token prefill, ``update_and_fetch``
    returns the full ``[prev, new]`` concatenated window so causal sliding masks
    compute exact outputs; ``compact_to_window()`` then trims older tokens down
    to at most ``max_window`` entries.
    """

    def __init__(self, max_window: int) -> None:
        if max_window < 1:
            raise ValueError(f"max_window must be >= 1, got {max_window}")
        self.max_window = int(max_window)
        self.keys: Any = None
        self.values: Any = None
        self._rope_offset: int = 0
        self._physical_len: int = 0
        self.peak_physical_len: int = 0
        self.peak_nbytes: int = 0
        self.eviction_count: int = 0
        self.total_evicted_tokens: int = 0

    @property
    def offset(self) -> int:
        return self._rope_offset

    @offset.setter
    def offset(self, value: int) -> None:
        self._rope_offset = int(value)

    @property
    def rope_offset(self) -> int:
        return self._rope_offset

    @property
    def physical_len(self) -> int:
        return self._physical_len

    def size(self) -> int:
        return self._physical_len

    def empty(self) -> bool:
        return self.keys is None or self._physical_len == 0

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return int(
            self.keys.numel() * self.keys.element_size()
            + self.values.numel() * self.values.element_size()
        )

    def update_and_fetch(self, keys: Any, values: Any) -> tuple[Any, Any]:
        """Append ``keys, values`` ``[B, H_kv, S, D]`` and return concatenated KV."""
        torch_mod = _require_torch()
        num_steps = int(keys.shape[2])
        if self.keys is None or self._physical_len == 0:
            k_all = keys.contiguous()
            v_all = values.contiguous()
        else:
            k_all = torch_mod.cat([self.keys[:, :, : self._physical_len, :], keys], dim=2).contiguous()
            v_all = torch_mod.cat([self.values[:, :, : self._physical_len, :], values], dim=2).contiguous()

        self.keys = k_all
        self.values = v_all
        self._physical_len = int(k_all.shape[2])
        self._rope_offset += num_steps

        if self._physical_len > self.peak_physical_len:
            self.peak_physical_len = self._physical_len
        cur_b = self.nbytes
        if cur_b > self.peak_nbytes:
            self.peak_nbytes = cur_b
        return self.keys, self.values

    def compact_to_window(self) -> int:
        """Trim stored KV down to at most ``max_window`` most-recent tokens."""
        if self.keys is None or self._physical_len <= self.max_window:
            return 0
        evicted = self._physical_len - self.max_window
        self.keys = self.keys[:, :, -self.max_window :, :].contiguous()
        self.values = self.values[:, :, -self.max_window :, :].contiguous()
        self._physical_len = int(self.keys.shape[2])
        self.eviction_count += 1
        self.total_evicted_tokens += evicted
        return evicted

    def trim(self, n: int) -> int:
        n_trim = min(max(0, int(n)), self._physical_len)
        if n_trim == 0:
            return 0
        self._physical_len -= n_trim
        self._rope_offset = max(0, self._rope_offset - n_trim)
        if self._physical_len == 0:
            self.keys = None
            self.values = None
        else:
            self.keys = self.keys[:, :, : self._physical_len, :].contiguous()
            self.values = self.values[:, :, : self._physical_len, :].contiguous()
        return n_trim


def make_gemma4_cache(
    arch: Gemma4TextArchConfig,
    *,
    step: int = 256,
) -> list[TorchSparseKVCache | SlidingWindowKVCache | None]:
    """Allocate per-layer cache: sparse global, bounded sliding local, ``None`` if KV-shared."""
    caches: list[TorchSparseKVCache | SlidingWindowKVCache | None] = []
    for i in range(arch.num_hidden_layers):
        if arch.is_kv_shared_layer(i):
            caches.append(None)
        elif arch.is_full_attention(i):
            caches.append(TorchSparseKVCache(step=step))
        else:
            caches.append(SlidingWindowKVCache(max_window=arch.sliding_window))
    return caches


# ---------------------------------------------------------------------------
# Exact Gemma-4 Sub-Modules
# ---------------------------------------------------------------------------


class Gemma4RMSNorm(_ModuleBase):
    """Exact ``transformers.models.gemma4.modeling_gemma4.Gemma4RMSNorm``."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        *,
        with_scale: bool = True,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        torch_mod = _require_torch()
        super().__init__()
        self.eps = float(eps)
        self.with_scale = bool(with_scale)
        if self.with_scale:
            self.weight = nn.Parameter(
                torch_mod.ones(int(dim), device=device, dtype=dtype),
                requires_grad=False,
            )
        else:
            self.weight = None

    def forward(self, hidden_states: Any) -> Any:
        torch_mod = _require_torch()
        in_dtype = hidden_states.dtype
        h_f32 = hidden_states.to(dtype=torch_mod.float32)
        mean_sq = h_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps
        normed = h_f32 * torch.pow(mean_sq, -0.5)
        if self.with_scale and self.weight is not None:
            normed = normed * self.weight.to(dtype=torch_mod.float32)
        return normed.to(dtype=in_dtype)


def _rotate_half(x: Any) -> Any:
    torch_mod = _require_torch()
    half = x.shape[-1] // 2
    return torch_mod.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_gemma4(x: Any, cos: Any, sin: Any) -> Any:
    # x: [B, S, H, D], cos/sin: [B, S, D] -> unsqueeze dim=2
    c = cos.unsqueeze(2)
    s = sin.unsqueeze(2)
    return (x * c) + (_rotate_half(x) * s)


class Gemma4RotaryEmbedding(_ModuleBase):
    """Per-layer-type RoPE supporting ``default`` and ``proportional`` partial RoPE."""

    def __init__(self, arch: Gemma4TextArchConfig, *, device: Any = None) -> None:
        torch_mod = _require_torch()
        super().__init__()
        self.inv_freqs: dict[str, Any] = {}
        self.attention_scalings: dict[str, float] = {}

        for layer_type in sorted(set(arch.layer_types)):
            params = arch.rope_parameters.get(layer_type, {})
            rope_type = str(params.get("rope_type", "default")).lower()
            base = float(params.get("rope_theta", 10_000.0))
            factor = float(params.get("factor", 1.0))
            head_dim = (
                int(arch.head_dim)
                if layer_type == "sliding_attention"
                else int(arch.global_head_dim)
            )
            if rope_type == "proportional":
                proportion = float(params.get("partial_rotary_factor", 1.0))
                rope_angles = int(proportion * head_dim // 2)
                inv_rot = 1.0 / (
                    base
                    ** (
                        torch_mod.arange(0, 2 * rope_angles, 2, dtype=torch_mod.int64).to(
                            dtype=torch_mod.float32
                        )
                        / float(head_dim)
                    )
                )
                nope_angles = head_dim // 2 - rope_angles
                if nope_angles > 0:
                    inv_freq = torch_mod.cat(
                        [inv_rot, torch_mod.zeros(nope_angles, dtype=torch_mod.float32)],
                        dim=0,
                    )
                else:
                    inv_freq = inv_rot
                inv_freq = inv_freq / factor
            else:
                inv_freq = 1.0 / (
                    base
                    ** (
                        torch_mod.arange(0, head_dim, 2, dtype=torch_mod.float32)
                        / float(head_dim)
                    )
                )
                if factor != 1.0:
                    inv_freq = inv_freq / factor

            buf_name = f"{layer_type}_inv_freq"
            self.register_buffer(
                buf_name,
                inv_freq.to(device=device) if device is not None else inv_freq,
                persistent=False,
            )
            self.attention_scalings[layer_type] = 1.0

    def forward(
        self, position_ids: Any, layer_type: str, dtype: Any
    ) -> tuple[Any, Any]:
        torch_mod = _require_torch()
        inv_freq = getattr(self, f"{layer_type}_inv_freq")
        attn_scale = self.attention_scalings[layer_type]
        pos = position_ids.to(device=inv_freq.device, dtype=torch_mod.float32)
        if pos.ndim == 1:
            pos = pos.unsqueeze(0)  # [1, S]
        freqs = pos.unsqueeze(-1) * inv_freq[None, None, :]  # [B, S, D/2]
        emb = torch_mod.cat((freqs, freqs), dim=-1)  # [B, S, D]
        cos = (emb.cos() * attn_scale).to(dtype=dtype)
        sin = (emb.sin() * attn_scale).to(dtype=dtype)
        return cos, sin


def _gemma4_sdpa_gqa(
    q: Any,
    k: Any,
    v: Any,
    *,
    attn_mask: Any = None,
    is_causal: bool = False,
    n_rep: int = 1,
) -> Any:
    """SDPA with Gemma-4 ``scale=1.0`` and safe GQA fallback."""
    if n_rep == 1:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal, scale=1.0
        )
    try:
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=1.0,
            enable_gqa=True,
        )
    except (TypeError, RuntimeError):
        k_exp = k.repeat_interleave(n_rep, dim=1)
        v_exp = v.repeat_interleave(n_rep, dim=1)
        return F.scaled_dot_product_attention(
            q,
            k_exp,
            v_exp,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=1.0,
        )


class Gemma4HybridAttention(_ModuleBase):
    """Exact Gemma-4 hybrid attention (sliding / global, k_eq_v, q/k/v norms, kv sharing)."""

    def __init__(
        self,
        arch: Gemma4TextArchConfig,
        layer_idx: int,
        *,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        _require_torch()
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.layer_type = arch.layer_type(layer_idx)
        self.is_sliding = self.layer_type == "sliding_attention"
        self.sliding_window = int(arch.sliding_window) if self.is_sliding else None
        self.head_dim = arch.layer_head_dim(layer_idx)
        self.num_heads = int(arch.num_attention_heads)
        self.num_kv_heads = arch.layer_num_kv_heads(layer_idx)
        self.n_rep = self.num_heads // self.num_kv_heads
        self.scaling = 1.0
        self.use_k_eq_v = bool(arch.attention_k_eq_v) and not self.is_sliding

        self.is_kv_shared_layer = arch.is_kv_shared_layer(layer_idx)
        first_shared = arch.first_kv_shared_layer_idx
        prev_types = list(arch.layer_types[:first_shared])
        self.store_full_length_kv = (
            arch.num_kv_shared_layers > 0
            and not self.is_kv_shared_layer
            and self.layer_type in prev_types
            and self.layer_idx == len(prev_types) - 1 - prev_types[::-1].index(self.layer_type)
        )

        self.q_proj = nn.Linear(
            arch.hidden_size,
            self.num_heads * self.head_dim,
            bias=arch.attention_bias,
            device=device,
            dtype=dtype,
        )
        self.q_norm = Gemma4RMSNorm(
            self.head_dim, eps=arch.rms_norm_eps, with_scale=True, device=device, dtype=dtype
        )

        if not self.is_kv_shared_layer:
            self.k_norm: Gemma4RMSNorm | None = Gemma4RMSNorm(
                self.head_dim, eps=arch.rms_norm_eps, with_scale=True, device=device, dtype=dtype
            )
            self.v_norm: Gemma4RMSNorm | None = Gemma4RMSNorm(
                self.head_dim, eps=arch.rms_norm_eps, with_scale=False, device=device, dtype=dtype
            )
            self.k_proj: nn.Linear | None = nn.Linear(
                arch.hidden_size,
                self.num_kv_heads * self.head_dim,
                bias=arch.attention_bias,
                device=device,
                dtype=dtype,
            )
            self.v_proj: nn.Linear | None = (
                nn.Linear(
                    arch.hidden_size,
                    self.num_kv_heads * self.head_dim,
                    bias=arch.attention_bias,
                    device=device,
                    dtype=dtype,
                )
                if not self.use_k_eq_v
                else None
            )
        else:
            self.k_norm = None
            self.v_norm = None
            self.k_proj = None
            self.v_proj = None

        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            arch.hidden_size,
            bias=arch.attention_bias,
            device=device,
            dtype=dtype,
        )
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(
        self,
        hidden_states: Any,
        rotary_emb: Gemma4RotaryEmbedding,
        cache_layer: TorchSparseKVCache | SlidingWindowKVCache | None,
        shared_kv_states: dict[str, tuple[Any, Any]],
        *,
        kv_cfg: TorchKVSparsityConfig | None = None,
        layer_budget: int | None = None,
        use_chunk_obs: bool = False,
        fallback_rope_offset: int = 0,
    ) -> Any:
        torch_mod = _require_torch()
        B, S, _ = hidden_states.shape

        rope_offset = (
            cache_layer.offset
            if cache_layer is not None
            else int(fallback_rope_offset)
        )
        position_ids = torch_mod.arange(
            rope_offset, rope_offset + S, device=hidden_states.device, dtype=torch_mod.long
        )
        cos, sin = rotary_emb(position_ids, self.layer_type, dtype=hidden_states.dtype)

        q = self.q_proj(hidden_states).view(B, S, self.num_heads, self.head_dim)
        q = self.q_norm(q)
        q = _apply_rope_gemma4(q, cos, sin).transpose(1, 2)  # [B, H_q, S, D]

        if self.is_kv_shared_layer:
            k_all, v_all = shared_kv_states[self.layer_type]
            k_all = k_all.to(device=q.device, dtype=q.dtype)
            v_all = v_all.to(device=q.device, dtype=q.dtype)
            prev_phys = max(0, int(k_all.shape[2]) - S)
        else:
            assert self.k_proj is not None and self.k_norm is not None and self.v_norm is not None
            k_raw = self.k_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim)
            v_raw = (
                self.v_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim)
                if self.v_proj is not None
                else k_raw
            )
            k = self.k_norm(k_raw)
            k = _apply_rope_gemma4(k, cos, sin).transpose(1, 2)
            v = self.v_norm(v_raw).transpose(1, 2)

            if cache_layer is not None:
                prev_phys = cache_layer.size()
                k_all, v_all = cache_layer.update_and_fetch(k, v)
            else:
                prev_phys = 0
                k_all, v_all = k, v

            if self.store_full_length_kv:
                # Clone/hold reference before sliding compaction trims cache buffer.
                shared_kv_states[self.layer_type] = (k_all, v_all)

        total_k = int(k_all.shape[2])

        if self.is_sliding and self.sliding_window is not None:
            if S == 1:
                # During single-token decode, cache is already trimmed to <= sliding_window
                if total_k > self.sliding_window:
                    k_use = k_all[:, :, -self.sliding_window :, :]
                    v_use = v_all[:, :, -self.sliding_window :, :]
                else:
                    k_use, v_use = k_all, v_all
                attn_out = _gemma4_sdpa_gqa(
                    q, k_use, v_use, attn_mask=None, is_causal=False, n_rep=self.n_rep
                )
            else:
                # Exact causal sliding window mask: 0 <= q_pos - k_pos < sliding_window
                if self.is_kv_shared_layer:
                    q_pos = torch_mod.arange(
                        total_k - S, total_k, device=q.device
                    )[:, None]
                else:
                    q_pos = torch_mod.arange(
                        prev_phys, prev_phys + S, device=q.device
                    )[:, None]
                k_pos = torch_mod.arange(total_k, device=q.device)[None, :]
                dist = q_pos - k_pos
                mask = (dist >= 0) & (dist < self.sliding_window)
                attn_out = _gemma4_sdpa_gqa(
                    q, k_all, v_all, attn_mask=mask, is_causal=False, n_rep=self.n_rep
                )
        else:
            if S == 1:
                attn_out = _gemma4_sdpa_gqa(
                    q, k_all, v_all, attn_mask=None, is_causal=False, n_rep=self.n_rep
                )
            elif prev_phys == 0 and not self.is_kv_shared_layer:
                attn_out = _gemma4_sdpa_gqa(
                    q, k_all, v_all, attn_mask=None, is_causal=True, n_rep=self.n_rep
                )
            else:
                diag = max(0, total_k - S)
                mask = torch_mod.tril(
                    torch_mod.ones((S, total_k), dtype=torch_mod.bool, device=q.device),
                    diagonal=diag,
                )
                attn_out = _gemma4_sdpa_gqa(
                    q, k_all, v_all, attn_mask=mask, is_causal=False, n_rep=self.n_rep
                )

        out = attn_out.transpose(1, 2).contiguous().view(B, S, self.num_heads * self.head_dim)
        out = self.o_proj(out)

        # Post-Dense cache management (ONLY non-shared layers own a cache)
        if cache_layer is not None:
            if isinstance(cache_layer, SlidingWindowKVCache):
                cache_layer.compact_to_window()
            elif (
                isinstance(cache_layer, TorchSparseKVCache)
                and kv_cfg is not None
                and kv_cfg.mode != "full"
                and layer_budget is not None
                and S > 0
            ):
                update_salience_and_maybe_evict_torch(
                    q,
                    k_all,
                    cache_layer,
                    budget=int(layer_budget),
                    scale=self.scaling,
                    config=kv_cfg,
                    use_chunk_obs=use_chunk_obs,
                )

        return out


def _gelu_tanh(x: Any) -> Any:
    return F.gelu(x, approximate="tanh")


class DenseGeGLUMLP(_ModuleBase):
    """Full dense GeGLU MLP for Gemma-4 protected boundary layers."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        _require_torch()
        super().__init__()
        self.gate_proj = nn.Linear(
            int(hidden_size), int(intermediate_size), bias=False, device=device, dtype=dtype
        )
        self.up_proj = nn.Linear(
            int(hidden_size), int(intermediate_size), bias=False, device=device, dtype=dtype
        )
        self.down_proj = nn.Linear(
            int(intermediate_size), int(hidden_size), bias=False, device=device, dtype=dtype
        )
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: Any) -> Any:
        return self.down_proj(_gelu_tanh(self.gate_proj(x)) * self.up_proj(x))


class ResidentGeGLUMLPTorch(_ModuleBase):
    """Physically compact GPU-resident GeGLU MLP holding ONLY Top-K neurons."""

    def __init__(
        self,
        gate_w: Any,
        up_w: Any,
        down_w: Any,
        *,
        output_scale: float = 1.0,
        kept_indices: np.ndarray | Sequence[int] | None = None,
        resident_scores: np.ndarray | None = None,
        intermediate_size: int | None = None,
    ) -> None:
        _require_torch()
        super().__init__()
        self.gate_w = nn.Parameter(gate_w.detach().contiguous(), requires_grad=False)
        self.up_w = nn.Parameter(up_w.detach().contiguous(), requires_grad=False)
        self.down_w = nn.Parameter(down_w.detach().contiguous(), requires_grad=False)
        self.output_scale: float = float(output_scale)
        self.kept_channels: int = int(self.gate_w.shape[0])
        self.intermediate_size: int = (
            int(intermediate_size)
            if intermediate_size is not None
            else self.kept_channels
        )
        self.kept_indices: np.ndarray = (
            np.asarray(kept_indices, dtype=np.int64).copy()
            if kept_indices is not None
            else np.arange(self.kept_channels, dtype=np.int64)
        )
        self.resident_scores: np.ndarray | None = (
            np.asarray(resident_scores, dtype=np.float32).copy()
            if resident_scores is not None
            else None
        )

    @property
    def nbytes(self) -> int:
        return int(
            self.gate_w.numel() * self.gate_w.element_size()
            + self.up_w.numel() * self.up_w.element_size()
            + self.down_w.numel() * self.down_w.element_size()
        )

    def forward(self, x: Any) -> Any:
        gate = F.linear(x, self.gate_w)
        up = F.linear(x, self.up_w)
        out = F.linear(_gelu_tanh(gate) * up, self.down_w)
        if abs(self.output_scale - 1.0) > 1e-4:
            out = out * self.output_scale
        return out


def select_and_build_resident_geglu_mlp_torch(
    gate_w: Any,
    up_w: Any,
    down_w: Any,
    weighted_act_sq: Any,
    down_col_norm_sq: Any,
    *,
    keep_units: int,
    prompt_len: int,
    cfg: TorchWeightSparsityConfig,
    sample_x: Any | None = None,
    sample_y_dense: Any | None = None,
    base_prior: np.ndarray | None = None,
    prev_scores: np.ndarray | None = None,
) -> ResidentGeGLUMLPTorch:
    """Select Top-K GeGLU neurons, slice compact weights, and fit online ``alpha_l``."""
    torch_mod = _require_torch()
    inter_size = int(gate_w.shape[0])
    gran = int(cfg.granularity)
    if inter_size % gran != 0:
        raise ValueError(
            f"intermediate_size ({inter_size}) must be divisible by granularity ({gran})"
        )
    num_units = inter_size // gran
    k_units = max(1, min(int(keep_units), num_units))

    act_np = (
        weighted_act_sq.detach().to(device="cpu", dtype=torch_mod.float32).numpy()
        if torch_mod.is_tensor(weighted_act_sq)
        else np.asarray(weighted_act_sq, dtype=np.float32)
    )
    norm_np = (
        down_col_norm_sq.detach().to(device="cpu", dtype=torch_mod.float32).numpy()
        if torch_mod.is_tensor(down_col_norm_sq)
        else np.asarray(down_col_norm_sq, dtype=np.float32)
    )
    chan_energy = (
        act_np.astype(np.float64).reshape(-1) * norm_np.astype(np.float64).reshape(-1)
    )
    unit_scores = (
        np.sum(chan_energy.reshape(num_units, gran), axis=1).astype(np.float32)
        if gran > 1
        else chan_energy.astype(np.float32)
    )

    if base_prior is not None:
        unit_scores = blend_prompt_and_prior_scores_np(
            unit_scores,
            base_prior,
            prompt_len=int(prompt_len),
            min_prior_weight=cfg.min_prior_weight,
            short_prompt_prior_weight=cfg.short_prompt_prior_weight,
            short_prompt_tokens=cfg.short_prompt_tokens,
        )
    merged_scores = blend_multiturn_expert_scores_np(
        unit_scores,
        prev_scores,
        prev_decay=cfg.multiturn_prev_decay,
    )

    if k_units >= num_units:
        kept_units = np.arange(num_units, dtype=np.int64)
    else:
        part = np.argpartition(-merged_scores, k_units - 1)[:k_units]
        kept_units = np.sort(part.astype(np.int64))

    if gran == 1:
        kept_channels = kept_units
    else:
        offsets = np.arange(gran, dtype=np.int64)[None, :]
        kept_channels = (kept_units[:, None] * gran + offsets).reshape(-1)

    if k_units >= num_units:
        gate_k = gate_w.detach().contiguous()
        up_k = up_w.detach().contiguous()
        down_k = down_w.detach().contiguous()
    else:
        idx_t = torch_mod.from_numpy(kept_channels).to(
            device=gate_w.device, dtype=torch_mod.long
        )
        gate_k = gate_w.index_select(0, idx_t).contiguous()
        up_k = up_w.index_select(0, idx_t).contiguous()
        down_k = down_w.index_select(1, idx_t).contiguous()

    alpha = 1.0
    if (
        cfg.enable_output_scale
        and k_units < num_units
        and sample_x is not None
        and sample_y_dense is not None
        and int(sample_x.shape[0]) > 0
    ):
        with torch_mod.no_grad():
            y_sparse = F.linear(
                _gelu_tanh(F.linear(sample_x, gate_k)) * F.linear(sample_x, up_k),
                down_k,
            )
            alpha = compute_output_scale_alpha_np(
                y_sparse.detach().to(device="cpu", dtype=torch_mod.float32).numpy(),
                sample_y_dense.detach().to(device="cpu", dtype=torch_mod.float32).numpy(),
                min_alpha=cfg.min_alpha,
                max_alpha=cfg.max_alpha,
            )

    return ResidentGeGLUMLPTorch(
        gate_k,
        up_k,
        down_k,
        output_scale=alpha,
        kept_indices=kept_channels,
        resident_scores=merged_scores,
        intermediate_size=inter_size,
    )


class Gemma4DualDecoderLayer(_ModuleBase):
    """Gemma-4 decoder layer with sandwich RMSNorm, optional ``layer_scalar``, and streaming GeGLU."""

    def __init__(
        self,
        arch: Gemma4TextArchConfig,
        layer_idx: int,
        *,
        is_streaming: bool,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        torch_mod = _require_torch()
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_streaming = bool(is_streaming)
        self.input_layernorm = Gemma4RMSNorm(
            arch.hidden_size, eps=arch.rms_norm_eps, device=device, dtype=dtype
        )
        self.self_attn = Gemma4HybridAttention(
            arch, layer_idx, device=device, dtype=dtype
        )
        self.post_attention_layernorm = Gemma4RMSNorm(
            arch.hidden_size, eps=arch.rms_norm_eps, device=device, dtype=dtype
        )
        self.pre_feedforward_layernorm = Gemma4RMSNorm(
            arch.hidden_size, eps=arch.rms_norm_eps, device=device, dtype=dtype
        )
        self.post_feedforward_layernorm = Gemma4RMSNorm(
            arch.hidden_size, eps=arch.rms_norm_eps, device=device, dtype=dtype
        )
        self.register_buffer(
            "layer_scalar",
            torch_mod.ones(1, device=device, dtype=torch_mod.float32),
            persistent=True,
        )
        if not is_streaming:
            self.mlp: Any = DenseGeGLUMLP(
                arch.hidden_size, arch.intermediate_size, device=device, dtype=dtype
            )
        else:
            self.mlp = None


# ---------------------------------------------------------------------------
# DualEmptinessGemma4Model
# ---------------------------------------------------------------------------


class DualEmptinessGemma4Model(_ModuleBase):
    """PyTorch/CUDA Gemma-4 text model with Dual-Emptiness streaming GeGLU + hybrid KV."""

    def __init__(
        self,
        arch: Gemma4TextArchConfig,
        *,
        device: Any,
        dtype: Any,
        host_store: HostExpertStore,
        protect_first: int = 4,
        protect_last: int = 1,
        weight_cfg: TorchWeightSparsityConfig | None = None,
        kv_cfg: TorchKVSparsityConfig | None = None,
    ) -> None:
        torch_mod = _require_torch()
        super().__init__()
        if arch.hidden_size_per_layer_input > 0:
            raise NotImplementedError(
                "Gemma-4 Per-Layer Embeddings (PLE) are not yet supported in "
                "DualEmptinessGemma4Model (targeted at google/gemma-4-31B)."
            )
        if arch.enable_moe_block:
            raise NotImplementedError(
                "Gemma-4 MoE blocks are not yet supported in DualEmptinessGemma4Model."
            )

        self.arch = arch
        self.device = torch_mod.device(device)
        self.dtype = dtype
        self.host_store = host_store
        self.protect_first = int(protect_first)
        self.protect_last = int(protect_last)
        self.default_weight_cfg = weight_cfg or TorchWeightSparsityConfig(
            offload_mode=host_store.offload_mode
        )
        self.default_kv_cfg = kv_cfg or TorchKVSparsityConfig()
        self.embed_scale = float(arch.hidden_size) ** 0.5

        n_layers = arch.num_hidden_layers
        self.streaming_layer_ids: list[int] = [
            i
            for i in range(n_layers)
            if i >= self.protect_first and i < n_layers - self.protect_last
        ]
        self._streaming_set: set[int] = set(self.streaming_layer_ids)
        self.protected_layer_ids: list[int] = [
            i for i in range(n_layers) if i not in self._streaming_set
        ]
        self.full_attn_layer_ids: list[int] = [
            i for i in range(n_layers) if arch.is_full_attention(i) and not arch.is_kv_shared_layer(i)
        ]

        self.embed_tokens = nn.Embedding(
            arch.vocab_size, arch.hidden_size, device=self.device, dtype=self.dtype
        )
        self.embed_tokens.weight.requires_grad_(False)

        self.layers = nn.ModuleList(
            [
                Gemma4DualDecoderLayer(
                    arch,
                    i,
                    is_streaming=(i in self._streaming_set),
                    device=self.device,
                    dtype=self.dtype,
                )
                for i in range(n_layers)
            ]
        )
        self.norm = Gemma4RMSNorm(
            arch.hidden_size, eps=arch.rms_norm_eps, device=self.device, dtype=self.dtype
        )
        self.lm_head = nn.Linear(
            arch.hidden_size, arch.vocab_size, bias=False, device=self.device, dtype=self.dtype
        )
        self.lm_head.weight.requires_grad_(False)
        if arch.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.rotary_emb = Gemma4RotaryEmbedding(arch, device=self.device)
        self.cold_weight_bytes: int = 0
        self.cold_device_bytes: int = 0

    def resident_weight_bytes(self) -> int:
        seen_ptrs: set[int] = set()
        total = 0
        for p in self.parameters():
            ptr = int(p.data_ptr())
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                total += int(p.numel() * p.element_size())
        return total

    def streaming_resident_mlp_bytes(self) -> int:
        total = 0
        for idx in self.streaming_layer_ids:
            mlp = self.layers[idx].mlp
            if mlp is not None:
                total += int(mlp.nbytes)
        return total

    def clear_streaming_mlps(self) -> None:
        for idx in self.streaming_layer_ids:
            self.layers[idx].mlp = None
        if self.device.type == "cuda" and torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    @classmethod
    def from_state_dict(
        cls,
        arch: Gemma4TextArchConfig,
        state_dict: Mapping[str, Any],
        *,
        device: str | Any = "auto",
        dtype: str | Any = "auto",
        offload_mode: OffloadMode = "pinned_cpu",
        protect_first: int = 4,
        protect_last: int = 1,
        weight_cfg: TorchWeightSparsityConfig | None = None,
        kv_cfg: TorchKVSparsityConfig | None = None,
        shard_index: SafetensorsShardIndex | None = None,
    ) -> DualEmptinessGemma4Model:
        torch_mod = _require_torch()
        dev = resolve_torch_device(device)
        dt = resolve_torch_dtype(dtype, dev)

        keys_source: Any = shard_index if shard_index is not None else state_dict
        key_prefix = _detect_key_prefix(keys_source)
        if "lm_head.weight" not in keys_source:
            arch.tie_word_embeddings = True

        host_store = HostExpertStore(
            offload_mode=offload_mode,
            shard_index=shard_index,
            target_is_cuda=(dev.type == "cuda"),
        )
        model = cls(
            arch,
            device=dev,
            dtype=dt,
            host_store=host_store,
            protect_first=protect_first,
            protect_last=protect_last,
            weight_cfg=weight_cfg,
            kv_cfg=kv_cfg,
        )

        def _fetch_dev(key: str, target_dtype: Any = dt) -> Any:
            if shard_index is not None and key not in state_dict:
                t = shard_index.get_tensor(key, device="cpu", dtype=target_dtype)
            else:
                t = state_dict[key]
            return t.detach().to(device=dev, dtype=target_dtype).contiguous()

        with torch_mod.no_grad():
            model.embed_tokens.weight.copy_(_fetch_dev(f"{key_prefix}embed_tokens.weight"))
            model.norm.weight.copy_(_fetch_dev(f"{key_prefix}norm.weight"))
            if arch.tie_word_embeddings:
                model.lm_head.weight = model.embed_tokens.weight
            else:
                model.lm_head.weight.copy_(_fetch_dev("lm_head.weight"))

            for idx in range(arch.num_hidden_layers):
                lp = f"{key_prefix}layers.{idx}"
                layer = model.layers[idx]
                layer.input_layernorm.weight.copy_(
                    _fetch_dev(f"{lp}.input_layernorm.weight")
                )
                layer.post_attention_layernorm.weight.copy_(
                    _fetch_dev(f"{lp}.post_attention_layernorm.weight")
                )
                layer.pre_feedforward_layernorm.weight.copy_(
                    _fetch_dev(f"{lp}.pre_feedforward_layernorm.weight")
                )
                layer.post_feedforward_layernorm.weight.copy_(
                    _fetch_dev(f"{lp}.post_feedforward_layernorm.weight")
                )
                scalar_key = f"{lp}.layer_scalar"
                if scalar_key in keys_source:
                    layer.layer_scalar.copy_(_fetch_dev(scalar_key, target_dtype=torch_mod.float32).reshape(1))

                attn = layer.self_attn
                attn.q_proj.weight.copy_(_fetch_dev(f"{lp}.self_attn.q_proj.weight"))
                attn.q_norm.weight.copy_(_fetch_dev(f"{lp}.self_attn.q_norm.weight"))
                attn.o_proj.weight.copy_(_fetch_dev(f"{lp}.self_attn.o_proj.weight"))
                if not attn.is_kv_shared_layer:
                    assert attn.k_proj is not None and attn.k_norm is not None
                    attn.k_proj.weight.copy_(_fetch_dev(f"{lp}.self_attn.k_proj.weight"))
                    attn.k_norm.weight.copy_(_fetch_dev(f"{lp}.self_attn.k_norm.weight"))
                    if attn.v_proj is not None:
                        attn.v_proj.weight.copy_(_fetch_dev(f"{lp}.self_attn.v_proj.weight"))

                gate_key = f"{lp}.mlp.gate_proj.weight"
                up_key = f"{lp}.mlp.up_proj.weight"
                down_key = f"{lp}.mlp.down_proj.weight"
                if idx not in model._streaming_set:
                    layer.mlp.gate_proj.weight.copy_(_fetch_dev(gate_key))
                    layer.mlp.up_proj.weight.copy_(_fetch_dev(up_key))
                    layer.mlp.down_proj.weight.copy_(_fetch_dev(down_key))
                else:
                    if offload_mode == "pinned_cpu":
                        if shard_index is not None and gate_key not in state_dict:
                            loaded = shard_index.get_tensors(
                                (gate_key, up_key, down_key), device="cpu", dtype=dt
                            )
                            g_cpu, u_cpu, d_cpu = (
                                loaded[gate_key],
                                loaded[up_key],
                                loaded[down_key],
                            )
                        else:
                            g_cpu = state_dict[gate_key].detach().to(device="cpu", dtype=dt)
                            u_cpu = state_dict[up_key].detach().to(device="cpu", dtype=dt)
                            d_cpu = state_dict[down_key].detach().to(device="cpu", dtype=dt)
                        host_store.register_cpu_layer(idx, g_cpu, u_cpu, d_cpu)
                    else:
                        host_store.register_disk_layer(idx, gate_key, up_key, down_key)

        model.cold_weight_bytes = model.resident_weight_bytes()
        dev_alloc, _ = get_device_memory_bytes(dev)
        model.cold_device_bytes = dev_alloc if dev_alloc > 0 else model.cold_weight_bytes
        return model

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        device: str | Any = "auto",
        dtype: str | Any = "auto",
        offload_mode: OffloadMode = "pinned_cpu",
        protect_first: int = 4,
        protect_last: int = 1,
        weight_cfg: TorchWeightSparsityConfig | None = None,
        kv_cfg: TorchKVSparsityConfig | None = None,
        local_files_only: bool = False,
    ) -> DualEmptinessGemma4Model:
        _require_torch()
        path_obj = Path(model_path)
        if path_obj.is_dir():
            resolved_dir = path_obj
        else:
            from huggingface_hub import snapshot_download

            resolved_dir = Path(
                snapshot_download(
                    repo_id=str(model_path),
                    local_files_only=local_files_only,
                )
            )
        config_path = resolved_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"config.json not found in {resolved_dir}")
        arch = Gemma4TextArchConfig.from_json(config_path)
        shard_index = SafetensorsShardIndex(resolved_dir)
        return cls.from_state_dict(
            arch,
            state_dict={},
            device=device,
            dtype=dtype,
            offload_mode=offload_mode,
            protect_first=protect_first,
            protect_last=protect_last,
            weight_cfg=weight_cfg,
            kv_cfg=kv_cfg,
            shard_index=shard_index,
        )

    def _normalize_token_ids(self, token_ids: Sequence[int] | Any) -> Any:
        torch_mod = _require_torch()
        if torch_mod.is_tensor(token_ids):
            t = token_ids.to(device=self.device, dtype=torch_mod.long)
            return t.unsqueeze(0) if t.ndim == 1 else t
        return torch_mod.tensor(
            [int(x) for x in token_ids], dtype=torch_mod.long, device=self.device
        ).unsqueeze(0)

    def _embed(self, ids_t: Any) -> Any:
        torch_mod = _require_torch()
        scale = torch_mod.tensor(self.embed_scale, dtype=self.dtype, device=self.device)
        return self.embed_tokens(ids_t) * scale

    def _apply_final_head(self, last_h: Any) -> Any:
        logits = self.lm_head(self.norm(last_h)).contiguous()
        if self.arch.final_logit_softcapping is not None:
            cap = float(self.arch.final_logit_softcapping)
            logits = torch.tanh(logits / cap) * cap
        return logits

    def _cache_offset(self, cache: Sequence[Any]) -> int:
        for c in cache:
            if c is not None:
                return int(c.offset)
        return 0

    def _resolve_global_budgets(
        self, kv_cfg: TorchKVSparsityConfig, total_logical: int
    ) -> dict[int, int]:
        n_full = len(self.full_attn_layer_ids)
        if n_full == 0:
            return {}
        budgets = kv_cfg.resolve_layer_budgets(n_full, total_logical)
        return {lid: int(b) for lid, b in zip(self.full_attn_layer_ids, budgets)}

    def _prefill_dense_streaming(
        self,
        prompt_ids: Sequence[int] | Any,
        cache: list[Any] | None,
        *,
        weight_cfg: TorchWeightSparsityConfig,
        kv_cfg: TorchKVSparsityConfig,
        merge_prev_scores: bool = False,
        use_chunk_obs_for_kv: bool = False,
    ) -> tuple[Any, list[Any], dict[str, Any]]:
        torch_mod = _require_torch()
        if cache is None:
            cache = make_gemma4_cache(self.arch)

        ids_t = self._normalize_token_ids(prompt_ids)
        B, L = int(ids_t.shape[0]), int(ids_t.shape[1])
        if B != 1:
            raise ValueError(f"DualEmptinessGemma4Model supports batch_size=1, got {B}")
        if L < 1:
            raise ValueError("prompt_ids must be non-empty")

        prev_logical = self._cache_offset(cache)
        total_logical = prev_logical + L
        global_budgets = self._resolve_global_budgets(kv_cfg, total_logical)
        layer_keep_units = weight_cfg.resolve_layer_keep_units(
            self.arch.num_hidden_layers,
            self.arch.intermediate_size,
            protect_first=self.protect_first,
            protect_last=self.protect_last,
        )

        tok_w_np = compute_token_weights_np(
            L,
            bos_weight=weight_cfg.bos_weight,
            tail_window=weight_cfg.tail_window,
            tail_weight=weight_cfg.tail_weight,
        )
        tok_w_t = torch_mod.from_numpy(tok_w_np).to(
            device=self.device, dtype=torch_mod.float32
        )
        sample_pos_np = _select_alpha_sample_positions(L, weight_cfg.alpha_sample_tokens)

        self.host_store.reset_io_stats()
        reset_device_peak_memory(self.device)
        sync_device(self.device)
        t_start = time.perf_counter()

        use_cuda_stream = (
            self.device.type == "cuda"
            and torch_mod.cuda.is_available()
            and len(self.streaming_layer_ids) > 0
        )
        prefetch_stream = (
            torch_mod.cuda.Stream(device=self.device) if use_cuda_stream else None
        )
        compute_stream = (
            torch_mod.cuda.current_stream(device=self.device) if use_cuda_stream else None
        )
        stream_pos_map = {lid: pos for pos, lid in enumerate(self.streaming_layer_ids)}
        prefetched: dict[int, tuple[Any, Any, Any]] = {}
        if use_cuda_stream and self.streaming_layer_ids:
            first_s = self.streaming_layer_ids[0]
            prefetched[first_s] = self.host_store.load_layer_to_device(
                first_s, self.device, self.dtype, stream=prefetch_stream
            )

        alphas: dict[int, float] = {}
        shared_kv_states: dict[str, tuple[Any, Any]] = {}

        with torch_mod.inference_mode():
            h = self._embed(ids_t)
            for layer_idx, layer in enumerate(self.layers):
                # 1. Sandwich-normed Hybrid Attention
                normed = layer.input_layernorm(h)
                attn_out = layer.self_attn(
                    normed,
                    self.rotary_emb,
                    cache_layer=cache[layer_idx],
                    shared_kv_states=shared_kv_states,
                    kv_cfg=kv_cfg,
                    layer_budget=global_budgets.get(layer_idx),
                    use_chunk_obs=use_chunk_obs_for_kv,
                    fallback_rope_offset=prev_logical,
                )
                h = h + layer.post_attention_layernorm(attn_out)

                # 2. Sandwich-normed 100% Dense GeGLU MLP (chunked along seq)
                chunk_sz = int(weight_cfg.prefill_chunk_size)
                if layer_idx not in self._streaming_set:
                    if L <= chunk_sz:
                        mlp_out = layer.mlp(layer.pre_feedforward_layernorm(h))
                        h = h + layer.post_feedforward_layernorm(mlp_out)
                    else:
                        out_chunks = []
                        for s in range(0, L, chunk_sz):
                            e = min(L, s + chunk_sz)
                            h_sl = h[:, s:e, :]
                            mlp_out = layer.mlp(layer.pre_feedforward_layernorm(h_sl))
                            out_chunks.append(h_sl + layer.post_feedforward_layernorm(mlp_out))
                        h = torch_mod.cat(out_chunks, dim=1)
                else:
                    if use_cuda_stream and layer_idx in prefetched:
                        assert compute_stream is not None and prefetch_stream is not None
                        compute_stream.wait_stream(prefetch_stream)
                        gate_w, up_w, down_w = prefetched.pop(layer_idx)
                        gate_w.record_stream(compute_stream)
                        up_w.record_stream(compute_stream)
                        down_w.record_stream(compute_stream)
                        s_pos = stream_pos_map[layer_idx]
                        if s_pos + 1 < len(self.streaming_layer_ids):
                            next_s = self.streaming_layer_ids[s_pos + 1]
                            prefetched[next_s] = self.host_store.load_layer_to_device(
                                next_s, self.device, self.dtype, stream=prefetch_stream
                            )
                    else:
                        gate_w, up_w, down_w = self.host_store.load_layer_to_device(
                            layer_idx, self.device, self.dtype
                        )

                    weighted_act_sq = torch_mod.zeros(
                        self.arch.intermediate_size,
                        dtype=torch_mod.float32,
                        device=self.device,
                    )
                    sample_x_list = []
                    sample_y_list = []
                    out_chunks = []
                    for s in range(0, L, chunk_sz):
                        e = min(L, s + chunk_sz)
                        h_sl = h[:, s:e, :]
                        h_norm = layer.pre_feedforward_layernorm(h_sl)
                        act = _gelu_tanh(F.linear(h_norm, gate_w)) * F.linear(h_norm, up_w)
                        w_sl = tok_w_t[s:e]
                        weighted_act_sq.add_(
                            (act.to(dtype=torch_mod.float32).pow(2) * w_sl[None, :, None]).sum(
                                dim=(0, 1)
                            )
                        )
                        mlp_out = F.linear(act, down_w)

                        lo_p = int(np.searchsorted(sample_pos_np, s, side="left"))
                        hi_p = int(np.searchsorted(sample_pos_np, e, side="left"))
                        if hi_p > lo_p:
                            rel = torch_mod.from_numpy(sample_pos_np[lo_p:hi_p] - s).to(
                                device=self.device, dtype=torch_mod.long
                            )
                            sample_x_list.append(h_norm[0].index_select(0, rel))
                            sample_y_list.append(mlp_out[0].index_select(0, rel))

                        out_chunks.append(h_sl + layer.post_feedforward_layernorm(mlp_out))
                        del h_norm, act, mlp_out

                    h = out_chunks[0] if len(out_chunks) == 1 else torch_mod.cat(out_chunks, dim=1)
                    del out_chunks

                    sample_x = torch_mod.cat(sample_x_list, dim=0) if sample_x_list else None
                    sample_y = torch_mod.cat(sample_y_list, dim=0) if sample_y_list else None
                    prev_scores = (
                        layer.mlp.resident_scores
                        if (merge_prev_scores and isinstance(layer.mlp, ResidentGeGLUMLPTorch))
                        else None
                    )
                    down_col_norm_sq = self.host_store.get_down_col_norm_sq(
                        layer_idx, down_w_fallback=down_w
                    )
                    base_prior = self.host_store.get_base_prior(layer_idx)

                    resident_mlp = select_and_build_resident_geglu_mlp_torch(
                        gate_w,
                        up_w,
                        down_w,
                        weighted_act_sq,
                        down_col_norm_sq,
                        keep_units=layer_keep_units[layer_idx],
                        prompt_len=L,
                        cfg=weight_cfg,
                        sample_x=sample_x,
                        sample_y_dense=sample_y,
                        base_prior=base_prior,
                        prev_scores=prev_scores,
                    )
                    alphas[layer_idx] = float(resident_mlp.output_scale)
                    layer.mlp = resident_mlp
                    del gate_w, up_w, down_w, weighted_act_sq, sample_x, sample_y

                # Layer scalar multiplier
                h = h * layer.layer_scalar.to(dtype=h.dtype)

            # Prefill Logits Law: lm_head ONLY on final token
            last_logits = self._apply_final_head(h[:, -1:, :])
            del h

        sync_device(self.device)
        t_end = time.perf_counter()

        dev_alloc, dev_peak = get_device_memory_bytes(self.device)
        res_weight_b = self.resident_weight_bytes()
        kv_b = cache_nbytes(cache)
        peak_kv_b = cache_peak_nbytes(cache)
        io_stats = self.host_store.io_stats()
        phys_lens = [int(c.size()) for c in cache if c is not None]

        telemetry = {
            "used_dense_prefill": True,
            "prompt_tokens": L,
            "logical_offset": self._cache_offset(cache),
            "physical_kv_lens": phys_lens,
            "mean_physical_kv_len": float(np.mean(phys_lens)) if phys_lens else 0.0,
            "cold_weight_bytes": int(self.cold_weight_bytes),
            "cold_device_bytes": int(self.cold_device_bytes),
            "resident_weight_bytes": int(res_weight_b),
            "streaming_mlp_bytes": int(self.streaming_resident_mlp_bytes()),
            "post_prefill_device_bytes": int(dev_alloc if dev_alloc > 0 else res_weight_b + kv_b),
            "peak_device_bytes": int(dev_peak if dev_peak > 0 else res_weight_b + peak_kv_b),
            "kv_bytes": int(kv_b),
            "peak_kv_bytes": int(peak_kv_b),
            "host_rss_bytes": int(get_host_rss_bytes()),
            "host_store_weight_bytes": int(io_stats["host_weight_bytes"]),
            "pinned_staging_bytes": int(io_stats["pinned_staging_bytes"]),
            "transfer_bytes": int(io_stats["transfer_bytes_total"]),
            "transfer_mb": float(io_stats["transfer_mb_total"]),
            "transfer_ms": float(io_stats["transfer_ms_total"]),
            "disk_read_bytes": int(io_stats["disk_read_bytes_total"]),
            "disk_read_mb": float(io_stats["disk_read_mb_total"]),
            "disk_read_ms": float(io_stats["disk_read_ms_total"]),
            "prefill_s": float(t_end - t_start),
            "prefill_tok_s": float(L / max(t_end - t_start, 1e-9)),
            "mean_alpha": float(np.mean(list(alphas.values()))) if alphas else 1.0,
            "layer_alphas": alphas,
        }
        return last_logits, cache, telemetry

    def _prefill_resident_short_turn(
        self,
        new_token_ids: Sequence[int] | Any,
        cache: list[Any],
        *,
        kv_cfg: TorchKVSparsityConfig,
        use_chunk_obs_for_kv: bool = False,
    ) -> tuple[Any, list[Any], dict[str, Any]]:
        torch_mod = _require_torch()
        ids_t = self._normalize_token_ids(new_token_ids)
        L = int(ids_t.shape[1])
        prev_logical = self._cache_offset(cache)
        global_budgets = self._resolve_global_budgets(kv_cfg, prev_logical + L)

        self.host_store.reset_io_stats()
        reset_device_peak_memory(self.device)
        sync_device(self.device)
        t_start = time.perf_counter()
        shared_kv_states: dict[str, tuple[Any, Any]] = {}

        with torch_mod.inference_mode():
            h = self._embed(ids_t)
            for layer_idx, layer in enumerate(self.layers):
                normed = layer.input_layernorm(h)
                attn_out = layer.self_attn(
                    normed,
                    self.rotary_emb,
                    cache_layer=cache[layer_idx],
                    shared_kv_states=shared_kv_states,
                    kv_cfg=kv_cfg,
                    layer_budget=global_budgets.get(layer_idx),
                    use_chunk_obs=use_chunk_obs_for_kv,
                    fallback_rope_offset=prev_logical,
                )
                h = h + layer.post_attention_layernorm(attn_out)
                if layer.mlp is None:
                    raise RuntimeError(
                        f"Streaming layer {layer_idx} has no resident MLP; call prefill() first."
                    )
                mlp_out = layer.mlp(layer.pre_feedforward_layernorm(h))
                h = h + layer.post_feedforward_layernorm(mlp_out)
                h = h * layer.layer_scalar.to(dtype=h.dtype)

            last_logits = self._apply_final_head(h[:, -1:, :])
            del h

        sync_device(self.device)
        t_end = time.perf_counter()
        dev_alloc, dev_peak = get_device_memory_bytes(self.device)
        res_weight_b = self.resident_weight_bytes()
        kv_b = cache_nbytes(cache)
        peak_kv_b = cache_peak_nbytes(cache)
        phys_lens = [int(c.size()) for c in cache if c is not None]

        telemetry = {
            "used_dense_prefill": False,
            "prompt_tokens": L,
            "logical_offset": self._cache_offset(cache),
            "physical_kv_lens": phys_lens,
            "mean_physical_kv_len": float(np.mean(phys_lens)) if phys_lens else 0.0,
            "cold_weight_bytes": int(self.cold_weight_bytes),
            "cold_device_bytes": int(self.cold_device_bytes),
            "resident_weight_bytes": int(res_weight_b),
            "streaming_mlp_bytes": int(self.streaming_resident_mlp_bytes()),
            "post_prefill_device_bytes": int(dev_alloc if dev_alloc > 0 else res_weight_b + kv_b),
            "peak_device_bytes": int(dev_peak if dev_peak > 0 else res_weight_b + peak_kv_b),
            "kv_bytes": int(kv_b),
            "peak_kv_bytes": int(peak_kv_b),
            "host_rss_bytes": int(get_host_rss_bytes()),
            "host_store_weight_bytes": int(self.host_store.host_weight_bytes()),
            "transfer_bytes": 0,
            "transfer_mb": 0.0,
            "transfer_ms": 0.0,
            "disk_read_bytes": 0,
            "disk_read_mb": 0.0,
            "disk_read_ms": 0.0,
            "prefill_s": float(t_end - t_start),
            "prefill_tok_s": float(L / max(t_end - t_start, 1e-9)),
            "mean_alpha": float(
                np.mean(
                    [
                        float(self.layers[i].mlp.output_scale)
                        for i in self.streaming_layer_ids
                        if isinstance(self.layers[i].mlp, ResidentGeGLUMLPTorch)
                    ]
                )
            )
            if self.streaming_layer_ids
            else 1.0,
        }
        return last_logits, cache, telemetry

    def prefill(
        self,
        prompt_ids: Sequence[int] | Any,
        cache: list[Any] | None = None,
        *,
        weight_cfg: TorchWeightSparsityConfig | None = None,
        kv_cfg: TorchKVSparsityConfig | None = None,
    ) -> tuple[Any, list[Any], dict[str, Any]]:
        w_cfg = weight_cfg or self.default_weight_cfg
        k_cfg = kv_cfg or self.default_kv_cfg
        return self._prefill_dense_streaming(
            prompt_ids,
            cache=cache,
            weight_cfg=w_cfg,
            kv_cfg=k_cfg,
            merge_prev_scores=False,
            use_chunk_obs_for_kv=False,
        )

    def turn_prefill(
        self,
        new_token_ids: Sequence[int] | Any,
        cache: list[Any],
        *,
        weight_cfg: TorchWeightSparsityConfig | None = None,
        kv_cfg: TorchKVSparsityConfig | None = None,
        force_dense: bool = False,
        use_chunk_obs_for_kv: bool = False,
    ) -> tuple[Any, list[Any], dict[str, Any]]:
        w_cfg = weight_cfg or self.default_weight_cfg
        k_cfg = kv_cfg or self.default_kv_cfg
        ids_t = self._normalize_token_ids(new_token_ids)
        n_new = int(ids_t.shape[1])
        needs_init = any(self.layers[i].mlp is None for i in self.streaming_layer_ids)
        use_dense = needs_init or should_use_dense_turn_prefill(
            n_new,
            dense_turn_token_threshold=w_cfg.dense_turn_token_threshold,
            force_full_stream_on_drift=force_dense,
        )
        if use_dense:
            return self._prefill_dense_streaming(
                ids_t,
                cache=cache,
                weight_cfg=w_cfg,
                kv_cfg=k_cfg,
                merge_prev_scores=(not needs_init),
                use_chunk_obs_for_kv=use_chunk_obs_for_kv,
            )
        return self._prefill_resident_short_turn(
            ids_t,
            cache=cache,
            kv_cfg=k_cfg,
            use_chunk_obs_for_kv=use_chunk_obs_for_kv,
        )

    def decode_step(
        self,
        token_id: int | Any,
        cache: list[Any],
    ) -> Any:
        torch_mod = _require_torch()
        if torch_mod.is_tensor(token_id):
            tok_t = token_id.to(device=self.device, dtype=torch_mod.long).view(1, 1)
        else:
            tok_t = torch_mod.tensor(
                [[int(token_id)]], dtype=torch_mod.long, device=self.device
            )
        prev_logical = self._cache_offset(cache)
        shared_kv_states: dict[str, tuple[Any, Any]] = {}

        with torch_mod.inference_mode():
            h = self._embed(tok_t)
            for layer_idx, layer in enumerate(self.layers):
                normed = layer.input_layernorm(h)
                attn_out = layer.self_attn(
                    normed,
                    self.rotary_emb,
                    cache_layer=cache[layer_idx],
                    shared_kv_states=shared_kv_states,
                    kv_cfg=None,
                    layer_budget=None,
                    fallback_rope_offset=prev_logical,
                )
                h = h + layer.post_attention_layernorm(attn_out)
                if layer.mlp is None:
                    raise RuntimeError(
                        f"Streaming layer {layer_idx} has no resident MLP; run prefill() before decode_step()."
                    )
                mlp_out = layer.mlp(layer.pre_feedforward_layernorm(h))
                h = h + layer.post_feedforward_layernorm(mlp_out)
                h = h * layer.layer_scalar.to(dtype=h.dtype)
            return self._apply_final_head(h)

    def _sample_next_token(self, logits: Any, temperature: float = 0.0) -> int:
        torch_mod = _require_torch()
        vec = logits[0, -1, :]
        if temperature <= 0.0:
            return int(torch_mod.argmax(vec).item())
        probs = torch_mod.softmax(vec.float() / float(temperature), dim=-1)
        return int(torch_mod.multinomial(probs, num_samples=1).item())

    def generate(
        self,
        prompt_ids: Sequence[int] | Any,
        *,
        max_tokens: int = 128,
        cache: list[Any] | None = None,
        stop_token_ids: Sequence[int] | set[int] | None = None,
        weight_cfg: TorchWeightSparsityConfig | None = None,
        kv_cfg: TorchKVSparsityConfig | None = None,
        temperature: float = 0.0,
        return_state: bool = False,
    ) -> dict[str, Any]:
        stop_set: set[int] = set(self.arch.eos_token_ids)
        if stop_token_ids is not None:
            stop_set |= {int(t) for t in stop_token_ids}

        if cache is not None and len(cache) > 0 and self._cache_offset(cache) > 0:
            last_logits, cache, prefill_telemetry = self.turn_prefill(
                prompt_ids, cache=cache, weight_cfg=weight_cfg, kv_cfg=kv_cfg
            )
        else:
            last_logits, cache, prefill_telemetry = self.prefill(
                prompt_ids, cache=cache, weight_cfg=weight_cfg, kv_cfg=kv_cfg
            )

        generated: list[int] = []
        decode_steps = 0
        sync_device(self.device)
        t_dec0 = time.perf_counter()

        if max_tokens > 0:
            next_tok = self._sample_next_token(last_logits, temperature=temperature)
            if next_tok not in stop_set:
                generated.append(next_tok)
                for _ in range(int(max_tokens) - 1):
                    step_logits = self.decode_step(next_tok, cache)
                    decode_steps += 1
                    next_tok = self._sample_next_token(step_logits, temperature=temperature)
                    if next_tok in stop_set:
                        break
                    generated.append(next_tok)

        sync_device(self.device)
        t_dec1 = time.perf_counter()
        decode_s = float(t_dec1 - t_dec0)
        decode_tok_s = (
            float(decode_steps / decode_s)
            if (decode_steps > 0 and decode_s > 0.0)
            else 0.0
        )

        telemetry = dict(prefill_telemetry)
        telemetry.update(
            {
                "generated_tokens": len(generated),
                "decode_steps": decode_steps,
                "decode_s": decode_s,
                "decode_tok_s": decode_tok_s,
                "final_logical_offset": self._cache_offset(cache),
                "final_kv_bytes": int(cache_nbytes(cache)),
                "final_peak_kv_bytes": int(cache_peak_nbytes(cache)),
            }
        )
        result: dict[str, Any] = {"token_ids": generated, "telemetry": telemetry}
        if return_state:
            result["cache"] = cache
            result["last_logits"] = last_logits
        return result


__all__ = [
    "Gemma4TextArchConfig",
    "SlidingWindowKVCache",
    "make_gemma4_cache",
    "Gemma4RMSNorm",
    "Gemma4RotaryEmbedding",
    "Gemma4HybridAttention",
    "DenseGeGLUMLP",
    "ResidentGeGLUMLPTorch",
    "select_and_build_resident_geglu_mlp_torch",
    "Gemma4DualDecoderLayer",
    "DualEmptinessGemma4Model",
]

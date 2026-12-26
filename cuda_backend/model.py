"""Lightweight Native PyTorch/CUDA Dual-Emptiness Transformer (`model.py`).

Zero dependency on unstable ``transformers.models.*.modeling_*`` internals:
parses standard HuggingFace ``config.json`` directly and streams weights from
``*.safetensors`` shards (supporting ``Qwen3``, ``Qwen2`` / ``Qwen2.5``, and
``Llama`` / ``Llama-3.1``).

Enforces ALL Illmined Architectural & Graveyard Laws:
  1. Asymmetric Sparsity Invariant: 100% Dense Attention & 100% Dense SwiGLU
     during Prefill (and multi-turn segments >= 64 tokens).
  2. Zero Cold-Start Full-FFN VRAM Allocation: streaming middle layers stay
     exclusively in ``HostExpertStore`` (``pinned_cpu`` or ``disk_safetensors``)
     and are streamed layer-by-layer (with dual-stream async CUDA H2D prefetch)
     and immediately freed after Top-K neuron slicing + online ``alpha_l``.
  3. Zero Prefill ``[1, L, V]`` Logits Trap: ``lm_head`` is applied ONLY to
     the final hidden state ``h[:, -1:, :]`` -> strictly ``[1, 1, V]``.
  4. Multi-Turn Graveyard Guard: ``len(new_tokens) >= 64`` runs 100% Dense
     Streaming Prefill appending cleanly to existing ``TorchSparseKVCache``
     while merging ``max(new_norm, 0.75 * prev_norm)``; short follow-ups run
     directly on GPU resident MLPs with 0 PCIe/disk transfer.
"""

from __future__ import annotations

import gc
import json
import math
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from streaming_expert.clustering import (
    compute_token_weights_np,
    should_use_dense_turn_prefill,
)
from structural_pruning.eval.fictional_icl import apply_chat_template_safe

from .kv_cache import (
    TorchKVSparsityConfig,
    TorchSparseKVCache,
    cache_nbytes,
    cache_peak_nbytes,
    make_torch_sparse_cache,
    update_salience_and_maybe_evict_torch,
)
from .streaming_mlp import (
    HostExpertStore,
    OffloadMode,
    ResidentSparseMLPTorch,
    SafetensorsShardIndex,
    TorchWeightSparsityConfig,
    select_and_build_resident_mlp_torch,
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
            "PyTorch is required for cuda_backend.model runtime operations. "
            "Install optional extra: `uv sync --extra cuda` or `pip install torch>=2.5.0`."
        )
    return torch


def resolve_torch_device(device: str | Any = "auto") -> Any:
    """Resolve ``'auto'`` -> CUDA -> MPS -> CPU, or explicit ``torch.device``."""
    torch_mod = _require_torch()
    if isinstance(device, torch_mod.device):
        return device
    spec = str(device).strip().lower()
    if spec == "auto":
        if torch_mod.cuda.is_available():
            return torch_mod.device("cuda")
        if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
            return torch_mod.device("mps")
        return torch_mod.device("cpu")
    return torch_mod.device(spec)


def resolve_torch_dtype(dtype: str | Any = "auto", device: Any = None) -> Any:
    """Resolve ``'auto'`` / ``'bf16'`` / ``'fp16'`` / ``'fp32'`` to ``torch.dtype``."""
    torch_mod = _require_torch()
    if isinstance(dtype, torch_mod.dtype):
        return dtype
    spec = str(dtype).strip().lower()
    if spec in ("bf16", "bfloat16"):
        return torch_mod.bfloat16
    if spec in ("fp16", "float16", "half"):
        return torch_mod.float16
    if spec in ("fp32", "float32", "float"):
        return torch_mod.float32
    if spec == "auto":
        dev = resolve_torch_device(device) if device is not None else resolve_torch_device("auto")
        if dev.type == "cuda":
            if hasattr(torch_mod.cuda, "is_bf16_supported") and torch_mod.cuda.is_bf16_supported():
                return torch_mod.bfloat16
            return torch_mod.float16
        if dev.type == "mps":
            return torch_mod.bfloat16
        return torch_mod.float32
    raise ValueError(f"Unsupported dtype specification: {dtype!r}")


def get_host_rss_bytes() -> int:
    """Return process peak RSS in bytes (handles macOS bytes vs Linux KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(ru)
    return int(ru) * 1024


def get_device_memory_bytes(device: Any) -> tuple[int, int]:
    """Return ``(current_allocated_bytes, peak_allocated_bytes)`` for ``device``."""
    torch_mod = _require_torch()
    dev = torch_mod.device(device)
    if dev.type == "cuda" and torch_mod.cuda.is_available():
        return (
            int(torch_mod.cuda.memory_allocated(dev)),
            int(torch_mod.cuda.max_memory_allocated(dev)),
        )
    if dev.type == "mps" and hasattr(torch_mod, "mps"):
        cur = int(torch_mod.mps.current_allocated_memory())
        drv = int(getattr(torch_mod.mps, "driver_allocated_memory", lambda: cur)())
        return cur, max(cur, drv)
    return 0, 0


def reset_device_peak_memory(device: Any) -> None:
    torch_mod = _require_torch()
    dev = torch_mod.device(device)
    if dev.type == "cuda" and torch_mod.cuda.is_available():
        torch_mod.cuda.reset_peak_memory_stats(dev)


def sync_device(device: Any) -> None:
    torch_mod = _require_torch()
    dev = torch_mod.device(device)
    if dev.type == "cuda" and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize(dev)
    elif dev.type == "mps" and hasattr(torch_mod, "mps"):
        torch_mod.mps.synchronize()


def _longest_common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and int(a[idx]) == int(b[idx]):
        idx += 1
    return idx


def _encode_prompt_safe(tokenizer: Any, text: str) -> list[int]:
    bos_token = getattr(tokenizer, "bos_token", None)
    add_special = bos_token is None or not text.startswith(bos_token)
    try:
        ids = tokenizer.encode(text, add_special_tokens=add_special)
    except TypeError:
        ids = tokenizer.encode(text)
    return [int(t) for t in ids]


# ---------------------------------------------------------------------------
# Architecture Configuration (HF config.json -> Qwen3 / Qwen2 / Llama)
# ---------------------------------------------------------------------------


@dataclass
class TransformerArchConfig:
    """Architecture metadata parsed from standard HuggingFace ``config.json``."""

    model_type: str = "qwen3"
    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 32768
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    o_proj_bias: bool = False
    qk_norm: bool = True
    rope_scaling: dict[str, Any] | None = None
    eos_token_ids: tuple[int, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TransformerArchConfig:
        raw_type = str(data.get("model_type", "qwen3")).strip().lower()
        if raw_type not in ("qwen3", "qwen2", "llama", "seed_oss"):
            # Normalize aliases like qwen2_5 / llama3 / seed_oss if encountered
            if raw_type.startswith("qwen3"):
                model_type = "qwen3"
            elif raw_type.startswith("qwen2"):
                model_type = "qwen2"
            elif raw_type.startswith("llama"):
                model_type = "llama"
            elif raw_type.startswith("seed_oss"):
                model_type = "seed_oss"
            else:
                raise ValueError(
                    f"Unsupported model_type {raw_type!r}; "
                    "expected 'qwen3', 'qwen2', 'llama', or 'seed_oss'"
                )
        else:
            model_type = raw_type

        hidden_size = int(data["hidden_size"])
        num_attention_heads = int(data["num_attention_heads"])
        num_key_value_heads = int(data.get("num_key_value_heads", num_attention_heads))
        head_dim = int(data.get("head_dim") or (hidden_size // num_attention_heads))

        rope_params = data.get("rope_parameters") or {}
        rope_theta_raw = data.get("rope_theta", rope_params.get("rope_theta", None))
        if rope_theta_raw is None:
            rope_theta = 1_000_000.0 if model_type.startswith("qwen") else 500_000.0
        else:
            rope_theta = float(rope_theta_raw)

        rope_scaling = data.get("rope_scaling")
        if rope_scaling is None and isinstance(rope_params, dict):
            rp_type = rope_params.get("rope_type") or rope_params.get("type")
            if rp_type and rp_type != "default":
                rope_scaling = dict(rope_params)

        # Architecture-specific defaults for attention_bias & qk_norm
        default_attn_bias = model_type in ("qwen2", "seed_oss")
        default_qk_norm = model_type == "qwen3"

        attention_bias = bool(data.get("attention_bias", default_attn_bias))
        o_proj_bias = bool(
            data.get("o_proj_bias", data.get("attention_out_bias", False))
        )
        qk_norm = bool(data.get("qk_norm", default_qk_norm))

        eos_raw = data.get("eos_token_id")
        if isinstance(eos_raw, int):
            eos_ids: tuple[int, ...] = (int(eos_raw),)
        elif isinstance(eos_raw, (list, tuple)):
            eos_ids = tuple(int(x) for x in eos_raw if x is not None)
        else:
            eos_ids = ()

        return cls(
            model_type=model_type,
            vocab_size=int(data["vocab_size"]),
            hidden_size=hidden_size,
            intermediate_size=int(data["intermediate_size"]),
            num_hidden_layers=int(data["num_hidden_layers"]),
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            max_position_embeddings=int(data.get("max_position_embeddings", 32768)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", False)),
            attention_bias=attention_bias,
            o_proj_bias=o_proj_bias,
            qk_norm=qk_norm,
            rope_scaling=dict(rope_scaling) if isinstance(rope_scaling, dict) else None,
            eos_token_ids=eos_ids,
        )

    @classmethod
    def from_json(cls, config_path: str | Path) -> TransformerArchConfig:
        payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)


# ---------------------------------------------------------------------------
# Core Transformer Sub-Modules (Exact HF Qwen3 / Qwen2 / Llama Parity)
# ---------------------------------------------------------------------------


class RMSNorm(_ModuleBase):
    """Exact HuggingFace Qwen2/Qwen3/Llama RMSNorm (float32 variance)."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        *,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        torch_mod = _require_torch()
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(
            torch_mod.ones(int(hidden_size), device=device, dtype=dtype),
            requires_grad=False,
        )

    def forward(self, x: Any) -> Any:
        torch_mod = _require_torch()
        in_dtype = x.dtype
        x_f32 = x.to(dtype=torch_mod.float32)
        variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x_f32 * torch_mod.rsqrt(variance + self.eps)
        return self.weight * x_norm.to(dtype=in_dtype)


def _rotate_half(x: Any) -> Any:
    torch_mod = _require_torch()
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch_mod.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: Any, k: Any, cos: Any, sin: Any) -> tuple[Any, Any]:
    """Apply HF rotate-half RoPE to ``q [B, H_q, S, D]`` and ``k [B, H_kv, S, D]``."""
    # cos, sin: [1, 1, S, D] or [B, 1, S, D]
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class RotaryEmbedding(_ModuleBase):
    """Exact HF RotaryEmbedding supporting default, linear, llama3, and yarn RoPE."""

    def __init__(
        self,
        head_dim: int,
        *,
        rope_theta: float = 1_000_000.0,
        max_position_embeddings: int = 32768,
        rope_scaling: dict[str, Any] | None = None,
        device: Any = None,
    ) -> None:
        torch_mod = _require_torch()
        super().__init__()
        self.head_dim = int(head_dim)
        self.rope_theta = float(rope_theta)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_scaling = dict(rope_scaling) if rope_scaling is not None else None
        self.attention_scaling = 1.0

        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch_mod.arange(0, self.head_dim, 2, dtype=torch_mod.float32)
                / float(self.head_dim)
            )
        )

        if self.rope_scaling:
            rope_type = str(
                self.rope_scaling.get("rope_type")
                or self.rope_scaling.get("type")
                or "default"
            ).lower()
            if rope_type == "linear":
                factor = float(self.rope_scaling.get("factor", 1.0))
                inv_freq = inv_freq / factor
            elif rope_type == "llama3":
                factor = float(self.rope_scaling["factor"])
                low_freq_factor = float(self.rope_scaling["low_freq_factor"])
                high_freq_factor = float(self.rope_scaling["high_freq_factor"])
                old_context_len = float(
                    self.rope_scaling["original_max_position_embeddings"]
                )
                low_freq_wavelen = old_context_len / low_freq_factor
                high_freq_wavelen = old_context_len / high_freq_factor
                wavelen = 2.0 * math.pi / inv_freq
                inv_freq_llama = torch_mod.where(
                    wavelen > low_freq_wavelen, inv_freq / factor, inv_freq
                )
                smooth_factor = (
                    old_context_len / wavelen - low_freq_factor
                ) / (high_freq_factor - low_freq_factor)
                smoothed_inv_freq = (
                    (1.0 - smooth_factor) * inv_freq_llama / factor
                    + smooth_factor * inv_freq_llama
                )
                is_medium = (~(wavelen < high_freq_wavelen)) & (
                    ~(wavelen > low_freq_wavelen)
                )
                inv_freq = torch_mod.where(is_medium, smoothed_inv_freq, inv_freq_llama)
            elif rope_type == "yarn":
                factor = float(self.rope_scaling.get("factor", 1.0))
                orig_max = float(
                    self.rope_scaling.get(
                        "original_max_position_embeddings", max_position_embeddings
                    )
                )
                beta_fast = float(self.rope_scaling.get("beta_fast", 32.0))
                beta_slow = float(self.rope_scaling.get("beta_slow", 1.0))

                def _find_correction_dim(num_rotations: float) -> float:
                    return (
                        self.head_dim
                        * math.log(orig_max / (num_rotations * 2.0 * math.pi))
                    ) / (2.0 * math.log(self.rope_theta))

                low = max(math.floor(_find_correction_dim(beta_fast)), 0)
                high = min(
                    math.ceil(_find_correction_dim(beta_slow)), self.head_dim - 1
                )
                dim_idx = torch_mod.arange(
                    self.head_dim // 2, dtype=torch_mod.float32
                )
                if low == high:
                    high_f = float(high) + 0.001
                else:
                    high_f = float(high)
                ramp = torch_mod.clamp((dim_idx - float(low)) / (high_f - float(low)), 0.0, 1.0)
                extrapolation_factor = 1.0 - ramp
                inv_freq_extrap = inv_freq
                inv_freq_interp = inv_freq / factor
                inv_freq = (
                    inv_freq_interp * (1.0 - extrapolation_factor)
                    + inv_freq_extrap * extrapolation_factor
                )
                attn_factor = self.rope_scaling.get("attention_factor")
                if attn_factor is not None:
                    self.attention_scaling = float(attn_factor)
                elif factor > 1.0:
                    mscale = float(self.rope_scaling.get("mscale", 1.0))
                    self.attention_scaling = 0.1 * mscale * math.log(factor) + 1.0

        self.register_buffer(
            "inv_freq",
            inv_freq.to(device=device) if device is not None else inv_freq,
            persistent=False,
        )

    def forward(self, position_ids: Any, dtype: Any) -> tuple[Any, Any]:
        """Compute ``(cos, sin)`` broadcastable to ``[B, 1, S, D]``."""
        torch_mod = _require_torch()
        pos = position_ids.to(device=self.inv_freq.device, dtype=torch_mod.float32)
        if pos.ndim == 1:
            pos = pos.unsqueeze(0)  # [1, S]
        # [B, S, D/2]
        freqs = pos.unsqueeze(-1) * self.inv_freq[None, None, :]
        emb = torch_mod.cat((freqs, freqs), dim=-1)  # [B, S, D]
        cos = (emb.cos() * self.attention_scaling).unsqueeze(1).to(dtype=dtype)
        sin = (emb.sin() * self.attention_scaling).unsqueeze(1).to(dtype=dtype)
        return cos, sin


def _scaled_dot_product_attention_gqa(
    q: Any,
    k: Any,
    v: Any,
    *,
    attn_mask: Any = None,
    is_causal: bool = False,
    scale: float,
    n_rep: int,
) -> Any:
    """Run Flash/SDPA with native ``enable_gqa=True`` and safe repeat fallback."""
    if n_rep == 1:
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=scale,
        )
    try:
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=scale,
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
            scale=scale,
        )


class DualAttention(_ModuleBase):
    """GQA Self-Attention with optional QKV biases (Qwen2), QK-Norm (Qwen3), and Sparse KV."""

    def __init__(
        self,
        arch: TransformerArchConfig,
        *,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        _require_torch()
        super().__init__()
        self.hidden_size = int(arch.hidden_size)
        self.num_heads = int(arch.num_attention_heads)
        self.num_kv_heads = int(arch.num_key_value_heads)
        self.head_dim = int(arch.head_dim)
        self.n_rep = self.num_heads // self.num_kv_heads
        self.scale = float(self.head_dim) ** -0.5

        self.q_proj = nn.Linear(
            self.hidden_size,
            self.num_heads * self.head_dim,
            bias=arch.attention_bias,
            device=device,
            dtype=dtype,
        )
        self.k_proj = nn.Linear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=arch.attention_bias,
            device=device,
            dtype=dtype,
        )
        self.v_proj = nn.Linear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=arch.attention_bias,
            device=device,
            dtype=dtype,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            self.hidden_size,
            bias=arch.o_proj_bias,
            device=device,
            dtype=dtype,
        )
        for p in self.parameters():
            p.requires_grad_(False)

        if arch.qk_norm:
            self.q_norm: RMSNorm | None = RMSNorm(
                self.head_dim, eps=arch.rms_norm_eps, device=device, dtype=dtype
            )
            self.k_norm: RMSNorm | None = RMSNorm(
                self.head_dim, eps=arch.rms_norm_eps, device=device, dtype=dtype
            )
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(
        self,
        x: Any,
        rotary_emb: RotaryEmbedding,
        cache_layer: TorchSparseKVCache | None = None,
        *,
        kv_cfg: TorchKVSparsityConfig | None = None,
        layer_budget: int | None = None,
        use_chunk_obs: bool = False,
    ) -> Any:
        torch_mod = _require_torch()
        B, S, _ = x.shape

        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        q = q.transpose(1, 2)  # [B, H_q, S, D]
        k = k.transpose(1, 2)  # [B, H_kv, S, D]
        v = v.transpose(1, 2)  # [B, H_kv, S, D]

        # Logical RoPE position ALWAYS tracks cache_layer.offset (NEVER physical_len!).
        rope_offset = cache_layer.offset if cache_layer is not None else 0
        position_ids = torch_mod.arange(
            rope_offset, rope_offset + S, device=x.device, dtype=torch_mod.long
        )
        cos, sin = rotary_emb(position_ids, dtype=q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if cache_layer is not None:
            prev_phys = cache_layer.size()
            k_all, v_all = cache_layer.update_and_fetch(k, v)
        else:
            prev_phys = 0
            k_all, v_all = k, v

        if S == 1:
            attn_out = _scaled_dot_product_attention_gqa(
                q, k_all, v_all, attn_mask=None, is_causal=False, scale=self.scale, n_rep=self.n_rep
            )
        elif prev_phys == 0:
            attn_out = _scaled_dot_product_attention_gqa(
                q, k_all, v_all, attn_mask=None, is_causal=True, scale=self.scale, n_rep=self.n_rep
            )
        else:
            total_k = prev_phys + S
            causal_mask = torch_mod.tril(
                torch_mod.ones((S, total_k), dtype=torch_mod.bool, device=x.device),
                diagonal=prev_phys,
            )
            attn_out = _scaled_dot_product_attention_gqa(
                q,
                k_all,
                v_all,
                attn_mask=causal_mask,
                is_causal=False,
                scale=self.scale,
                n_rep=self.n_rep,
            )

        out = attn_out.transpose(1, 2).contiguous().view(B, S, self.num_heads * self.head_dim)
        out = self.o_proj(out)

        # Post-Dense Attention KV scoring & eviction (zero O(L^2), Always-Score protected).
        if (
            cache_layer is not None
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
                scale=self.scale,
                config=kv_cfg,
                use_chunk_obs=use_chunk_obs,
            )

        return out


class DenseSwiGLUMLP(_ModuleBase):
    """Full dense SwiGLU MLP used for protected boundary layers."""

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
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DualDecoderLayer(_ModuleBase):
    """Transformer decoder layer supporting either Dense boundary MLP or ResidentSparseMLPTorch."""

    def __init__(
        self,
        arch: TransformerArchConfig,
        layer_idx: int,
        *,
        is_streaming: bool,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        _require_torch()
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_streaming = bool(is_streaming)
        self.input_layernorm = RMSNorm(
            arch.hidden_size, eps=arch.rms_norm_eps, device=device, dtype=dtype
        )
        self.self_attn = DualAttention(arch, device=device, dtype=dtype)
        self.post_attention_layernorm = RMSNorm(
            arch.hidden_size, eps=arch.rms_norm_eps, device=device, dtype=dtype
        )
        if not is_streaming:
            self.mlp: Any = DenseSwiGLUMLP(
                arch.hidden_size, arch.intermediate_size, device=device, dtype=dtype
            )
        else:
            self.mlp = None


# ---------------------------------------------------------------------------
# DualEmptinessTorchModel & MultiTurnTorchSession
# ---------------------------------------------------------------------------


def _select_alpha_sample_positions(seq_len: int, max_samples: int) -> np.ndarray:
    """Deterministically select up to ``max_samples`` token positions in ``[0, seq_len)``."""
    n = int(seq_len)
    m = int(max_samples)
    if n <= m:
        return np.arange(n, dtype=np.int64)
    if m <= 1:
        return np.array([n - 1], dtype=np.int64)
    idx = np.round(np.linspace(0, n - 1, m)).astype(np.int64)
    idx[0] = 0
    idx[-1] = n - 1
    return np.unique(idx)


class DualEmptinessTorchModel(_ModuleBase):
    """PyTorch/CUDA Transformer implementing Weight-Space + Memory-Space Dual Emptiness."""

    def __init__(
        self,
        arch: TransformerArchConfig,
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

        n_layers = arch.num_hidden_layers
        self.streaming_layer_ids: list[int] = [
            i for i in range(n_layers) if i >= self.protect_first and i < n_layers - self.protect_last
        ]
        self._streaming_set: set[int] = set(self.streaming_layer_ids)
        self.protected_layer_ids: list[int] = [
            i for i in range(n_layers) if i not in self._streaming_set
        ]

        self.embed_tokens = nn.Embedding(
            arch.vocab_size, arch.hidden_size, device=self.device, dtype=self.dtype
        )
        self.embed_tokens.weight.requires_grad_(False)

        self.layers = nn.ModuleList(
            [
                DualDecoderLayer(
                    arch,
                    i,
                    is_streaming=(i in self._streaming_set),
                    device=self.device,
                    dtype=self.dtype,
                )
                for i in range(n_layers)
            ]
        )
        self.norm = RMSNorm(
            arch.hidden_size, eps=arch.rms_norm_eps, device=self.device, dtype=self.dtype
        )
        self.lm_head = nn.Linear(
            arch.hidden_size, arch.vocab_size, bias=False, device=self.device, dtype=self.dtype
        )
        self.lm_head.weight.requires_grad_(False)
        if arch.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.rotary_emb = RotaryEmbedding(
            arch.head_dim,
            rope_theta=arch.rope_theta,
            max_position_embeddings=arch.max_position_embeddings,
            rope_scaling=arch.rope_scaling,
            device=self.device,
        )

        self.cold_weight_bytes: int = 0
        self.cold_device_bytes: int = 0

    def resident_weight_bytes(self) -> int:
        """Exact deduplicated bytes of all parameters currently resident on ``self.device``."""
        seen_ptrs: set[int] = set()
        total = 0
        for p in self.parameters():
            ptr = int(p.data_ptr())
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                total += int(p.numel() * p.element_size())
        return total

    def streaming_resident_mlp_bytes(self) -> int:
        """Exact bytes of GPU-resident sparse MLPs across all streaming layers."""
        total = 0
        for idx in self.streaming_layer_ids:
            mlp = self.layers[idx].mlp
            if mlp is not None:
                total += int(mlp.nbytes)
        return total

    def clear_streaming_mlps(self) -> None:
        """Drop all resident sparse MLPs on streaming layers (back to cold state)."""
        for idx in self.streaming_layer_ids:
            self.layers[idx].mlp = None
        if self.device.type == "cuda" and torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    @classmethod
    def from_state_dict(
        cls,
        arch: TransformerArchConfig,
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
    ) -> DualEmptinessTorchModel:
        """Construct a ``DualEmptinessTorchModel`` from an in-memory ``state_dict`` (or shard index)."""
        torch_mod = _require_torch()
        dev = resolve_torch_device(device)
        dt = resolve_torch_dtype(dtype, dev)

        # Auto-detect qk_norm / attention_bias / o_proj_bias from keys
        keys_source: Any = shard_index if shard_index is not None else state_dict
        if "model.layers.0.self_attn.q_norm.weight" in keys_source:
            arch.qk_norm = True
        elif "model.layers.0.self_attn.q_proj.weight" in keys_source:
            arch.qk_norm = False
        if "model.layers.0.self_attn.q_proj.bias" in keys_source:
            arch.attention_bias = True
        elif "model.layers.0.self_attn.q_proj.weight" in keys_source:
            arch.attention_bias = False
        if "model.layers.0.self_attn.o_proj.bias" in keys_source:
            arch.o_proj_bias = True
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

        def _fetch_dev(key: str) -> Any:
            if shard_index is not None and key not in state_dict:
                t = shard_index.get_tensor(key, device="cpu", dtype=dt)
            else:
                t = state_dict[key]
            return t.detach().to(device=dev, dtype=dt).contiguous()

        with torch_mod.no_grad():
            model.embed_tokens.weight.copy_(_fetch_dev("model.embed_tokens.weight"))
            model.norm.weight.copy_(_fetch_dev("model.norm.weight"))
            if arch.tie_word_embeddings:
                model.lm_head.weight = model.embed_tokens.weight
            else:
                model.lm_head.weight.copy_(_fetch_dev("lm_head.weight"))

            for idx in range(arch.num_hidden_layers):
                prefix = f"model.layers.{idx}"
                layer = model.layers[idx]
                layer.input_layernorm.weight.copy_(
                    _fetch_dev(f"{prefix}.input_layernorm.weight")
                )
                layer.post_attention_layernorm.weight.copy_(
                    _fetch_dev(f"{prefix}.post_attention_layernorm.weight")
                )

                attn = layer.self_attn
                attn.q_proj.weight.copy_(_fetch_dev(f"{prefix}.self_attn.q_proj.weight"))
                attn.k_proj.weight.copy_(_fetch_dev(f"{prefix}.self_attn.k_proj.weight"))
                attn.v_proj.weight.copy_(_fetch_dev(f"{prefix}.self_attn.v_proj.weight"))
                attn.o_proj.weight.copy_(_fetch_dev(f"{prefix}.self_attn.o_proj.weight"))

                if arch.attention_bias:
                    attn.q_proj.bias.copy_(_fetch_dev(f"{prefix}.self_attn.q_proj.bias"))
                    attn.k_proj.bias.copy_(_fetch_dev(f"{prefix}.self_attn.k_proj.bias"))
                    attn.v_proj.bias.copy_(_fetch_dev(f"{prefix}.self_attn.v_proj.bias"))
                if arch.o_proj_bias:
                    attn.o_proj.bias.copy_(_fetch_dev(f"{prefix}.self_attn.o_proj.bias"))
                if arch.qk_norm and attn.q_norm is not None and attn.k_norm is not None:
                    attn.q_norm.weight.copy_(_fetch_dev(f"{prefix}.self_attn.q_norm.weight"))
                    attn.k_norm.weight.copy_(_fetch_dev(f"{prefix}.self_attn.k_norm.weight"))

                gate_key = f"{prefix}.mlp.gate_proj.weight"
                up_key = f"{prefix}.mlp.up_proj.weight"
                down_key = f"{prefix}.mlp.down_proj.weight"

                if idx not in model._streaming_set:
                    # Protected boundary layer -> stays resident on device.
                    layer.mlp.gate_proj.weight.copy_(_fetch_dev(gate_key))
                    layer.mlp.up_proj.weight.copy_(_fetch_dev(up_key))
                    layer.mlp.down_proj.weight.copy_(_fetch_dev(down_key))
                else:
                    # Streaming layer -> NEVER placed on GPU at cold start!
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
    ) -> DualEmptinessTorchModel:
        """Load directly from a HuggingFace local directory or cached Hub repo."""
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

        arch = TransformerArchConfig.from_json(config_path)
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
            if t.ndim == 1:
                t = t.unsqueeze(0)
            return t
        return torch_mod.tensor(
            [int(x) for x in token_ids], dtype=torch_mod.long, device=self.device
        ).unsqueeze(0)

    def _run_layer_attention(
        self,
        layer: DualDecoderLayer,
        h: Any,
        cache_layer: TorchSparseKVCache,
        *,
        kv_cfg: TorchKVSparsityConfig,
        layer_budget: int,
        use_chunk_obs_default: bool = False,
    ) -> Any:
        L = int(h.shape[1])
        if kv_cfg.mode == "chunked_streaming" and L > kv_cfg.chunk_size:
            out_chunks = []
            for s in range(0, L, kv_cfg.chunk_size):
                e = min(L, s + kv_cfg.chunk_size)
                is_last = e >= L
                h_chunk = h[:, s:e, :]
                normed = layer.input_layernorm(h_chunk)
                attn_out = layer.self_attn(
                    normed,
                    self.rotary_emb,
                    cache_layer=cache_layer,
                    kv_cfg=kv_cfg,
                    layer_budget=layer_budget,
                    use_chunk_obs=(not is_last) or use_chunk_obs_default,
                )
                out_chunks.append(h_chunk + attn_out)
            return torch.cat(out_chunks, dim=1)

        normed = layer.input_layernorm(h)
        attn_out = layer.self_attn(
            normed,
            self.rotary_emb,
            cache_layer=cache_layer,
            kv_cfg=kv_cfg,
            layer_budget=layer_budget,
            use_chunk_obs=use_chunk_obs_default,
        )
        return h + attn_out

    def _prefill_dense_streaming(
        self,
        prompt_ids: Sequence[int] | Any,
        cache: list[TorchSparseKVCache] | None,
        *,
        weight_cfg: TorchWeightSparsityConfig,
        kv_cfg: TorchKVSparsityConfig,
        merge_prev_scores: bool = False,
        use_chunk_obs_for_kv: bool = False,
    ) -> tuple[Any, list[TorchSparseKVCache], dict[str, Any]]:
        torch_mod = _require_torch()
        n_layers = self.arch.num_hidden_layers
        if cache is None:
            cache = make_torch_sparse_cache(n_layers)

        ids_t = self._normalize_token_ids(prompt_ids)
        B, L = int(ids_t.shape[0]), int(ids_t.shape[1])
        if B != 1:
            raise ValueError(f"DualEmptinessTorchModel supports batch_size=1, got {B}")
        if L < 1:
            raise ValueError("prompt_ids must be non-empty")

        prev_logical = cache[0].offset if cache else 0
        total_logical = prev_logical + L
        layer_kv_budgets = kv_cfg.resolve_layer_budgets(n_layers, total_logical)
        layer_keep_units = weight_cfg.resolve_layer_keep_units(
            n_layers,
            self.arch.intermediate_size,
            protect_first=self.protect_first,
            protect_last=self.protect_last,
        )

        # BOS + tail token weighting (reused from streaming_expert.clustering)
        tok_w_np = compute_token_weights_np(
            L,
            bos_weight=weight_cfg.bos_weight,
            tail_window=weight_cfg.tail_window,
            tail_weight=weight_cfg.tail_weight,
        )
        tok_w_t = torch_mod.from_numpy(tok_w_np).to(
            device=self.device, dtype=torch_mod.float32
        )

        # Deterministic sample positions for online least-squares alpha_l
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
            torch_mod.cuda.current_stream(device=self.device)
            if use_cuda_stream
            else None
        )

        stream_pos_map = {
            lid: pos for pos, lid in enumerate(self.streaming_layer_ids)
        }
        prefetched: dict[int, tuple[Any, Any, Any]] = {}

        if use_cuda_stream and self.streaming_layer_ids:
            first_s = self.streaming_layer_ids[0]
            prefetched[first_s] = self.host_store.load_layer_to_device(
                first_s, self.device, self.dtype, stream=prefetch_stream
            )

        alphas: dict[int, float] = {}

        with torch_mod.inference_mode():
            h = self.embed_tokens(ids_t)  # [1, L, D]

            for layer_idx, layer in enumerate(self.layers):
                # 1. 100% Dense Attention + Optional Post-Dense Sparse KV Eviction
                h = self._run_layer_attention(
                    layer,
                    h,
                    cache[layer_idx],
                    kv_cfg=kv_cfg,
                    layer_budget=layer_kv_budgets[layer_idx],
                    use_chunk_obs_default=use_chunk_obs_for_kv,
                )

                # 2. 100% Dense MLP (chunked along sequence dim to bound activation VRAM)
                chunk_sz = int(weight_cfg.prefill_chunk_size)
                if layer_idx not in self._streaming_set:
                    if L <= chunk_sz:
                        h = h + layer.mlp(layer.post_attention_layernorm(h))
                    else:
                        out_chunks = []
                        for s in range(0, L, chunk_sz):
                            e = min(L, s + chunk_sz)
                            h_sl = h[:, s:e, :]
                            out_chunks.append(
                                h_sl + layer.mlp(layer.post_attention_layernorm(h_sl))
                            )
                        h = torch_mod.cat(out_chunks, dim=1)
                else:
                    if use_cuda_stream and layer_idx in prefetched:
                        assert compute_stream is not None and prefetch_stream is not None
                        compute_stream.wait_stream(prefetch_stream)
                        gate_w, up_w, down_w = prefetched.pop(layer_idx)
                        gate_w.record_stream(compute_stream)
                        up_w.record_stream(compute_stream)
                        down_w.record_stream(compute_stream)

                        # Enqueue async H2D prefetch for next streaming layer immediately
                        s_pos = stream_pos_map[layer_idx]
                        if s_pos + 1 < len(self.streaming_layer_ids):
                            next_s = self.streaming_layer_ids[s_pos + 1]
                            prefetched[next_s] = self.host_store.load_layer_to_device(
                                next_s,
                                self.device,
                                self.dtype,
                                stream=prefetch_stream,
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
                        h_norm = layer.post_attention_layernorm(h_sl)
                        act = F.silu(F.linear(h_norm, gate_w)) * F.linear(h_norm, up_w)
                        w_sl = tok_w_t[s:e]  # [c]
                        weighted_act_sq.add_(
                            (act.to(dtype=torch_mod.float32).pow(2) * w_sl[None, :, None]).sum(
                                dim=(0, 1)
                            )
                        )
                        mlp_out = F.linear(act, down_w)

                        # Collect sampled (x, y_dense) rows falling inside [s, e)
                        lo_p = int(np.searchsorted(sample_pos_np, s, side="left"))
                        hi_p = int(np.searchsorted(sample_pos_np, e, side="left"))
                        if hi_p > lo_p:
                            rel = torch_mod.from_numpy(
                                sample_pos_np[lo_p:hi_p] - s
                            ).to(device=self.device, dtype=torch_mod.long)
                            sample_x_list.append(h_norm[0].index_select(0, rel))
                            sample_y_list.append(mlp_out[0].index_select(0, rel))

                        out_chunks.append(h_sl + mlp_out)
                        del h_norm, act, mlp_out

                    h = out_chunks[0] if len(out_chunks) == 1 else torch_mod.cat(out_chunks, dim=1)
                    del out_chunks

                    sample_x = (
                        torch_mod.cat(sample_x_list, dim=0)
                        if sample_x_list
                        else None
                    )
                    sample_y = (
                        torch_mod.cat(sample_y_list, dim=0)
                        if sample_y_list
                        else None
                    )

                    prev_scores = (
                        layer.mlp.resident_scores
                        if (merge_prev_scores and isinstance(layer.mlp, ResidentSparseMLPTorch))
                        else None
                    )
                    down_col_norm_sq = self.host_store.get_down_col_norm_sq(
                        layer_idx, down_w_fallback=down_w
                    )
                    base_prior = self.host_store.get_base_prior(layer_idx)

                    resident_mlp = select_and_build_resident_mlp_torch(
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

                    # Immediately free temporary full-layer GPU tensors before moving on!
                    del gate_w, up_w, down_w, weighted_act_sq, sample_x, sample_y

            # Graveyard Law (KV Anti-Pattern 3): NEVER materialize [1, L, V] logits!
            last_h = self.norm(h[:, -1:, :])
            last_logits = self.lm_head(last_h).contiguous()
            del h, last_h

        sync_device(self.device)
        t_end = time.perf_counter()

        dev_alloc, dev_peak = get_device_memory_bytes(self.device)
        res_weight_b = self.resident_weight_bytes()
        kv_b = cache_nbytes(cache)
        peak_kv_b = cache_peak_nbytes(cache)
        io_stats = self.host_store.io_stats()

        telemetry = {
            "used_dense_prefill": True,
            "prompt_tokens": L,
            "logical_offset": int(cache[0].offset),
            "physical_kv_lens": [int(c.size()) for c in cache],
            "mean_physical_kv_len": float(np.mean([c.size() for c in cache])),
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
            "staging_copy_ms": float(io_stats["staging_copy_ms_total"]),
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
        cache: list[TorchSparseKVCache],
        *,
        kv_cfg: TorchKVSparsityConfig,
        use_chunk_obs_for_kv: bool = False,
    ) -> tuple[Any, list[TorchSparseKVCache], dict[str, Any]]:
        """Fast zero-transfer prefill on GPU-resident sparse MLPs for short (<64 tok) turns."""
        torch_mod = _require_torch()
        n_layers = self.arch.num_hidden_layers
        ids_t = self._normalize_token_ids(new_token_ids)
        L = int(ids_t.shape[1])

        total_logical = cache[0].offset + L
        layer_kv_budgets = kv_cfg.resolve_layer_budgets(n_layers, total_logical)

        self.host_store.reset_io_stats()
        reset_device_peak_memory(self.device)
        sync_device(self.device)
        t_start = time.perf_counter()

        with torch_mod.inference_mode():
            h = self.embed_tokens(ids_t)
            for layer_idx, layer in enumerate(self.layers):
                h = self._run_layer_attention(
                    layer,
                    h,
                    cache[layer_idx],
                    kv_cfg=kv_cfg,
                    layer_budget=layer_kv_budgets[layer_idx],
                    use_chunk_obs_default=use_chunk_obs_for_kv,
                )
                if layer.mlp is None:
                    raise RuntimeError(
                        f"Streaming layer {layer_idx} has no resident MLP; call prefill() first."
                    )
                h = h + layer.mlp(layer.post_attention_layernorm(h))

            last_h = self.norm(h[:, -1:, :])
            last_logits = self.lm_head(last_h).contiguous()
            del h, last_h

        sync_device(self.device)
        t_end = time.perf_counter()

        dev_alloc, dev_peak = get_device_memory_bytes(self.device)
        res_weight_b = self.resident_weight_bytes()
        kv_b = cache_nbytes(cache)
        peak_kv_b = cache_peak_nbytes(cache)

        telemetry = {
            "used_dense_prefill": False,
            "prompt_tokens": L,
            "logical_offset": int(cache[0].offset),
            "physical_kv_lens": [int(c.size()) for c in cache],
            "mean_physical_kv_len": float(np.mean([c.size() for c in cache])),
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
                        if isinstance(self.layers[i].mlp, ResidentSparseMLPTorch)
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
        cache: list[TorchSparseKVCache] | None = None,
        *,
        weight_cfg: TorchWeightSparsityConfig | None = None,
        kv_cfg: TorchKVSparsityConfig | None = None,
    ) -> tuple[Any, list[TorchSparseKVCache], dict[str, Any]]:
        """Execute 100% Dense Streaming Prefill + Sparse MLP residency + Sparse KV eviction."""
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
        cache: list[TorchSparseKVCache],
        *,
        weight_cfg: TorchWeightSparsityConfig | None = None,
        kv_cfg: TorchKVSparsityConfig | None = None,
        force_dense: bool = False,
        use_chunk_obs_for_kv: bool = False,
    ) -> tuple[Any, list[TorchSparseKVCache], dict[str, Any]]:
        """Multi-turn incremental Prefill obeying the Graveyard Anti-Pattern 1 Law.

        - If ``len(new_token_ids) >= weight_cfg.dense_turn_token_threshold`` (64)
          or any streaming layer has not been initialized: runs 100% Dense
          Streaming Prefill appending cleanly to ``cache`` and merging neuron
          salience via ``max(new_norm, 0.75 * prev_norm)``.
        - Otherwise (< 64 tokens): runs directly on GPU resident MLPs (0 host/disk I/O).
        """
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
        cache: list[TorchSparseKVCache],
    ) -> Any:
        """Single-token Decode (L=1) running 100% on GPU-resident sparse MLPs & sparse KV."""
        torch_mod = _require_torch()
        if torch_mod.is_tensor(token_id):
            tok_t = token_id.to(device=self.device, dtype=torch_mod.long).view(1, 1)
        else:
            tok_t = torch_mod.tensor(
                [[int(token_id)]], dtype=torch_mod.long, device=self.device
            )

        with torch_mod.inference_mode():
            h = self.embed_tokens(tok_t)  # [1, 1, D]
            for layer_idx, layer in enumerate(self.layers):
                normed = layer.input_layernorm(h)
                attn_out = layer.self_attn(
                    normed,
                    self.rotary_emb,
                    cache_layer=cache[layer_idx],
                    kv_cfg=None,
                    layer_budget=None,
                )
                h = h + attn_out
                if layer.mlp is None:
                    raise RuntimeError(
                        f"Streaming layer {layer_idx} has no resident MLP; run prefill() before decode_step()."
                    )
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            logits = self.lm_head(self.norm(h)).contiguous()  # [1, 1, V]
        return logits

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
        cache: list[TorchSparseKVCache] | None = None,
        stop_token_ids: Sequence[int] | set[int] | None = None,
        weight_cfg: TorchWeightSparsityConfig | None = None,
        kv_cfg: TorchKVSparsityConfig | None = None,
        temperature: float = 0.0,
        return_state: bool = False,
    ) -> dict[str, Any]:
        """End-to-end Prefill (or turn_prefill) + Greedy/Sampled Decode with full telemetry."""
        stop_set: set[int] = set(self.arch.eos_token_ids)
        if stop_token_ids is not None:
            stop_set |= {int(t) for t in stop_token_ids}

        if cache is not None and len(cache) > 0 and cache[0].offset > 0:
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
                "final_logical_offset": int(cache[0].offset),
                "final_kv_bytes": int(cache_nbytes(cache)),
                "final_peak_kv_bytes": int(cache_peak_nbytes(cache)),
            }
        )

        result: dict[str, Any] = {
            "token_ids": generated,
            "telemetry": telemetry,
        }
        if return_state:
            result["cache"] = cache
            result["last_logits"] = last_logits
        return result


class MultiTurnTorchSession:
    """Stateful multi-turn Dual-Emptiness conversation runner.

    Maintains persistent ``TorchSparseKVCache`` across turns, enforces
    ``>= 64`` token 100% Dense Streaming Prefill with ``max(new, 0.75 * prev)``
    neuron-score merging, and runs short follow-up turns with zero host/disk I/O.
    """

    def __init__(
        self,
        model: DualEmptinessTorchModel,
        *,
        tokenizer: Any | None = None,
        weight_cfg: TorchWeightSparsityConfig | None = None,
        kv_cfg: TorchKVSparsityConfig | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.weight_cfg = weight_cfg or model.default_weight_cfg
        self.kv_cfg = kv_cfg or model.default_kv_cfg
        self.cache: list[TorchSparseKVCache] = make_torch_sparse_cache(
            model.arch.num_hidden_layers
        )
        self.messages: list[dict[str, str]] = []
        if system_prompt:
            self.messages.append({"role": "system", "content": str(system_prompt)})
        self.history_token_ids: list[int] = []
        self.turn_stats: list[dict[str, Any]] = []

    def step_tokens(
        self,
        new_token_ids: Sequence[int],
        *,
        max_tokens: int = 64,
        stop_token_ids: Sequence[int] | set[int] | None = None,
        temperature: float = 0.0,
        use_chunk_obs_for_kv: bool = False,
    ) -> dict[str, Any]:
        """Run one raw token-ID turn (works with or without a HF tokenizer)."""
        stop_set: set[int] = set(self.model.arch.eos_token_ids)
        if stop_token_ids is not None:
            stop_set |= {int(t) for t in stop_token_ids}
        if self.tokenizer is not None:
            eos_single = getattr(self.tokenizer, "eos_token_id", None)
            if isinstance(eos_single, int):
                stop_set.add(eos_single)
            elif isinstance(eos_single, (list, tuple, set)):
                stop_set |= {int(x) for x in eos_single if x is not None}

        if self.cache[0].offset == 0:
            last_logits, self.cache, telemetry = self.model.prefill(
                new_token_ids,
                cache=self.cache,
                weight_cfg=self.weight_cfg,
                kv_cfg=self.kv_cfg,
            )
        else:
            last_logits, self.cache, telemetry = self.model.turn_prefill(
                new_token_ids,
                cache=self.cache,
                weight_cfg=self.weight_cfg,
                kv_cfg=self.kv_cfg,
                use_chunk_obs_for_kv=use_chunk_obs_for_kv,
            )

        generated: list[int] = []
        fed_to_cache: list[int] = []
        sync_device(self.model.device)
        t_dec0 = time.perf_counter()

        if max_tokens > 0:
            next_tok = self.model._sample_next_token(last_logits, temperature=temperature)
            if next_tok not in stop_set:
                generated.append(next_tok)
                for _ in range(int(max_tokens) - 1):
                    step_logits = self.model.decode_step(next_tok, self.cache)
                    fed_to_cache.append(next_tok)
                    next_tok = self.model._sample_next_token(
                        step_logits, temperature=temperature
                    )
                    if next_tok in stop_set:
                        break
                    generated.append(next_tok)

        sync_device(self.model.device)
        t_dec1 = time.perf_counter()
        decode_s = float(t_dec1 - t_dec0)
        decode_steps = len(fed_to_cache)
        decode_tok_s = (
            float(decode_steps / decode_s)
            if (decode_steps > 0 and decode_s > 0.0)
            else 0.0
        )

        record = dict(telemetry)
        record.update(
            {
                "turn_index": len(self.turn_stats) + 1,
                "generated_tokens": len(generated),
                "decode_steps": decode_steps,
                "decode_s": decode_s,
                "decode_tok_s": decode_tok_s,
                "final_logical_offset": int(self.cache[0].offset),
                "final_kv_bytes": int(cache_nbytes(self.cache)),
                "final_peak_kv_bytes": int(cache_peak_nbytes(self.cache)),
            }
        )
        self.turn_stats.append(record)
        return {
            "token_ids": generated,
            "fed_to_cache": fed_to_cache,
            "telemetry": record,
        }

    def chat_turn(
        self,
        user_message: str,
        *,
        max_tokens: int = 128,
        stop_token_ids: Sequence[int] | set[int] | None = None,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        use_chunk_obs_for_kv: bool = False,
    ) -> dict[str, Any]:
        """Append a chat user turn, incrementally prefill delta tokens, and decode reply."""
        if self.tokenizer is None:
            raise RuntimeError("chat_turn requires a tokenizer on MultiTurnTorchSession")

        self.messages.append({"role": "user", "content": str(user_message)})
        rendered = apply_chat_template_safe(
            self.tokenizer,
            self.messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        full_ids = _encode_prompt_safe(self.tokenizer, rendered)

        lcp = _longest_common_prefix_len(self.history_token_ids, full_ids)
        excess = len(self.history_token_ids) - lcp
        if excess > 0:
            for c in self.cache:
                c.trim(excess)

        delta_ids = full_ids[lcp:]
        if not delta_ids:
            delta_ids = full_ids[-1:]
            for c in self.cache:
                c.trim(1)

        out = self.step_tokens(
            delta_ids,
            max_tokens=max_tokens,
            stop_token_ids=stop_token_ids,
            temperature=temperature,
            use_chunk_obs_for_kv=use_chunk_obs_for_kv,
        )
        gen_ids = out["token_ids"]
        try:
            reply_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        except TypeError:
            reply_text = self.tokenizer.decode(gen_ids)

        self.messages.append({"role": "assistant", "content": reply_text})
        # Track exact tokens present in KV cache across both EOS and max_tokens paths.
        self.history_token_ids = list(full_ids) + list(out["fed_to_cache"])
        out["text"] = reply_text
        return out


def unload_torch_model(model: Any) -> None:
    """Best-effort cleanup helper for benchmarks switching configurations."""
    del model
    gc.collect()
    if _TORCH_AVAILABLE and torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()

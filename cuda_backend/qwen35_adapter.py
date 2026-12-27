"""Native PyTorch/CUDA Dual-Emptiness Adapter for Qwen3.5 / Qwen3.8 (`Qwen3.5-27B` / `Qwen3.8-27B`).

Supports standard HuggingFace ``config.json`` (both nested ``text_config`` from
multimodal ``Qwen3_5ForConditionalGeneration`` and flat ``Qwen3_5TextConfig``;
``model_type`` in ``{"qwen3_5", "qwen3_5_text", "qwen3_8", "qwen3_8_text"}``)
and loads weights directly from ``*.safetensors`` shards with either
``model.language_model.*`` or ``model.*`` key prefixes.

Key Qwen3.5/3.8 architectural parity details (verified against ``transformers 5.22.2``):
  - ``Qwen3_5RMSNorm``: **zero-centered ``(1.0 + weight)``** scaling in fp32!
  - ``Qwen3_5RMSNormGated``: standard ``weight`` (NOT ``1 + weight``) multiplied
    by ``F.silu(gate.float())``.
  - Hybrid ``layer_types`` (``linear_attention`` vs ``full_attention``, 3:1 ratio):
    - **``linear_attention`` (``GatedDeltaNet``)**:
      ``in_proj_qkv``, ``in_proj_z``, ``in_proj_b``, ``in_proj_a``, depthwise
      causal ``conv1d`` with rolling ``conv_state``, ``A_log``, ``dt_bias``,
      L2-normed ``q, k``, exact chunked gated delta rule (prefill) and
      recurrent gated delta rule (decode), ``norm`` (gated RMSNorm), ``out_proj``.
      Maintains **O(1)** constant state (``S [B, H_v, D_k, D_v]`` + ``conv_state``)
      regardless of context length!
    - **``full_attention`` (``Qwen3_5GatedAttention``)**:
      doubled ``q_proj`` split into ``(q, gate)``, zero-centered ``q_norm`` /
      ``k_norm``, partial RoPE (``partial_rotary_factor=0.25`` default, text-only
      1D mRoPE equivalent), and output sigmoid gating ``attn_out * sigmoid(gate)``.
      Uses ``TorchSparseKVCache`` with dynamic salience eviction (ONLY 1/4 of layers!).
  - Standard SwiGLU MLP streamed via ``HostExpertStore`` (``pinned_cpu`` /
    ``disk_safetensors``) across middle layers (BOTH linear and full layers!),
    reusing ``select_and_build_resident_mlp_torch`` directly.
  - Prefill Logits Law: ``lm_head`` ONLY on ``h[:, -1:, :]`` -> ``[1, 1, V]``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from streaming_expert.clustering import (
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
    DenseSwiGLUMLP,
    _scaled_dot_product_attention_gqa,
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

SUPPORTED_QWEN35_MODEL_TYPES = frozenset(
    {"qwen3_5", "qwen3_5_text", "qwen3_8", "qwen3_8_text"}
)


def _require_torch() -> Any:
    if not _TORCH_AVAILABLE or torch is None:
        raise ImportError(
            "PyTorch is required for cuda_backend.qwen35_adapter runtime operations. "
            "Install optional extra: `uv sync --extra cuda` or `pip install torch>=2.5.0`."
        )
    return torch


def _detect_key_prefix(keys_source: Any) -> str:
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
class Qwen35TextArchConfig:
    """Text-backbone architecture config parsed from Qwen3.5 / Qwen3.8 ``config.json``."""

    model_type: str = "qwen3_5_text"
    vocab_size: int = 248_320
    hidden_size: int = 5120
    intermediate_size: int = 17408
    num_hidden_layers: int = 64
    num_attention_heads: int = 24
    num_key_value_heads: int = 4
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 262_144
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    rope_parameters: dict[str, Any] = field(default_factory=dict)
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    layer_types: tuple[str, ...] = ()
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.layer_types:
            self.layer_types = tuple(
                "linear_attention" if bool((i + 1) % 4) else "full_attention"
                for i in range(int(self.num_hidden_layers))
            )

    def layer_type(self, layer_idx: int) -> str:
        return self.layer_types[int(layer_idx)]

    def is_full_attention(self, layer_idx: int) -> bool:
        return self.layer_type(layer_idx) == "full_attention"

    def is_linear_attention(self, layer_idx: int) -> bool:
        return self.layer_type(layer_idx) == "linear_attention"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Qwen35TextArchConfig:
        outer_tie = data.get("tie_word_embeddings")
        if "text_config" in data and isinstance(data["text_config"], Mapping):
            raw = dict(data["text_config"])
        else:
            raw = dict(data)

        raw_type = str(raw.get("model_type", data.get("model_type", "qwen3_5_text"))).strip().lower()
        if raw_type not in SUPPORTED_QWEN35_MODEL_TYPES:
            raise ValueError(
                f"Unsupported Qwen3.5/3.8 model_type {raw_type!r}; "
                f"expected one of {sorted(SUPPORTED_QWEN35_MODEL_TYPES)}"
            )

        hidden_size = int(raw["hidden_size"])
        num_layers = int(raw["num_hidden_layers"])
        num_heads = int(raw["num_attention_heads"])
        num_kv_heads = int(raw.get("num_key_value_heads", num_heads))
        head_dim = int(raw.get("head_dim") or (hidden_size // num_heads))

        layer_types_raw = raw.get("layer_types")
        if layer_types_raw is None:
            interval = int(raw.get("full_attention_interval", 4))
            layer_types = tuple(
                "linear_attention" if bool((i + 1) % interval) else "full_attention"
                for i in range(num_layers)
            )
        else:
            layer_types = tuple(str(x) for x in layer_types_raw)

        rope_params_raw = raw.get("rope_parameters") or {}
        rope_params = dict(rope_params_raw) if isinstance(rope_params_raw, Mapping) else {}
        rope_theta = float(raw.get("rope_theta", rope_params.get("rope_theta", 10_000_000.0)))
        partial_rotary_factor = float(
            raw.get("partial_rotary_factor", rope_params.get("partial_rotary_factor", 0.25))
        )

        eos_raw = raw.get("eos_token_id", data.get("eos_token_id"))
        if isinstance(eos_raw, int):
            eos_ids: tuple[int, ...] = (int(eos_raw),)
        elif isinstance(eos_raw, (list, tuple)):
            eos_ids = tuple(int(x) for x in eos_raw if x is not None)
        else:
            eos_ids = ()

        tie_emb = raw.get("tie_word_embeddings", outer_tie)
        tie_word_embeddings = False if tie_emb is None else bool(tie_emb)

        return cls(
            model_type=raw_type,
            vocab_size=int(raw.get("vocab_size", 248_320)),
            hidden_size=hidden_size,
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 262_144)),
            attention_bias=bool(raw.get("attention_bias", False)),
            tie_word_embeddings=tie_word_embeddings,
            rope_theta=rope_theta,
            partial_rotary_factor=partial_rotary_factor,
            rope_parameters=rope_params,
            linear_conv_kernel_dim=int(raw.get("linear_conv_kernel_dim", 4)),
            linear_key_head_dim=int(raw.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(raw.get("linear_value_head_dim", 128)),
            linear_num_key_heads=int(raw.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(raw.get("linear_num_value_heads", 32)),
            layer_types=layer_types,
            pad_token_id=raw.get("pad_token_id"),
            bos_token_id=raw.get("bos_token_id"),
            eos_token_ids=eos_ids,
        )

    @classmethod
    def from_json(cls, config_path: str | Path) -> Qwen35TextArchConfig:
        payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)


# ---------------------------------------------------------------------------
# Constant O(1) Recurrent State Cache for Linear-Attention Layers
# ---------------------------------------------------------------------------


class GatedDeltaNetState:
    """O(1) constant-memory state for a ``Qwen3_5GatedDeltaNet`` layer.

    Stores:
      - ``conv_state``: ``[B, conv_dim, conv_kernel_size]``
      - ``recurrent_state``: ``[B, num_v_heads, head_k_dim, head_v_dim]`` (fp32)
    Never grows with context length!
    """

    def __init__(self) -> None:
        self.conv_state: Any = None
        self.recurrent_state: Any = None
        self._rope_offset: int = 0
        self.peak_nbytes: int = 0

    @property
    def offset(self) -> int:
        return self._rope_offset

    @offset.setter
    def offset(self, value: int) -> None:
        self._rope_offset = int(value)

    def size(self) -> int:
        # Linear attention stores zero KV tokens.
        return 0

    @property
    def nbytes(self) -> int:
        total = 0
        if self.conv_state is not None:
            total += int(self.conv_state.numel() * self.conv_state.element_size())
        if self.recurrent_state is not None:
            total += int(
                self.recurrent_state.numel() * self.recurrent_state.element_size()
            )
        return total

    def record_bytes(self) -> None:
        cur = self.nbytes
        if cur > self.peak_nbytes:
            self.peak_nbytes = cur

    def trim(self, n: int) -> int:
        # Recurrent state cannot be exact-rolled back without re-prefill; only adjust offset.
        n_trim = min(max(0, int(n)), self._rope_offset)
        self._rope_offset -= n_trim
        return n_trim


def make_qwen35_cache(
    arch: Qwen35TextArchConfig,
    *,
    step: int = 256,
) -> list[TorchSparseKVCache | GatedDeltaNetState]:
    """Allocate per-layer cache: sparse KV for ``full_attention``, O(1) state for ``linear_attention``."""
    return [
        TorchSparseKVCache(step=step)
        if arch.is_full_attention(i)
        else GatedDeltaNetState()
        for i in range(arch.num_hidden_layers)
    ]


# ---------------------------------------------------------------------------
# Exact Qwen3.5 / Qwen3.8 Sub-Modules
# ---------------------------------------------------------------------------


class Qwen35RMSNorm(_ModuleBase):
    """Exact zero-centered ``Qwen3_5RMSNorm``: ``norm(x.float()) * (1.0 + weight.float())``."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        *,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        torch_mod = _require_torch()
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(
            torch_mod.zeros(int(dim), device=device, dtype=dtype),
            requires_grad=False,
        )

    def forward(self, x: Any) -> Any:
        torch_mod = _require_torch()
        in_dtype = x.dtype
        x_f32 = x.to(dtype=torch_mod.float32)
        out = x_f32 * torch_mod.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = out * (1.0 + self.weight.to(dtype=torch_mod.float32))
        return out.to(dtype=in_dtype)


class Qwen35RMSNormGated(_ModuleBase):
    """Exact ``Qwen3_5RMSNormGated``: ``(weight * norm(x)) * silu(gate)``."""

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

    def forward(self, hidden_states: Any, gate: Any) -> Any:
        torch_mod = _require_torch()
        in_dtype = hidden_states.dtype
        h = hidden_states.to(dtype=torch_mod.float32)
        var = h.pow(2).mean(dim=-1, keepdim=True)
        h = h * torch_mod.rsqrt(var + self.eps)
        h = self.weight * h.to(dtype=in_dtype)
        h = h * F.silu(gate.to(dtype=torch_mod.float32))
        return h.to(dtype=in_dtype)


def _l2norm(x: Any, dim: int = -1, eps: float = 1e-6) -> Any:
    torch_mod = _require_torch()
    return x * torch_mod.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _causal_conv1d_fn(hidden_states: Any, weight_2d: Any) -> Any:
    """Exact depthwise causal conv1d matching ``modeling_qwen3_5.causal_conv1d_fn`` (silu)."""
    _, hidden_size, seq_len = hidden_states.shape
    padding = int(weight_2d.shape[-1]) - 1
    out = F.conv1d(
        hidden_states.to(dtype=weight_2d.dtype),
        weight=weight_2d.unsqueeze(1),
        bias=None,
        padding=padding,
        groups=hidden_size,
    )[:, :, :seq_len]
    return F.silu(out).to(dtype=hidden_states.dtype)


def _causal_conv1d_update(hidden_states: Any, conv_state: Any, weight_2d: Any) -> Any:
    """Exact rolling causal conv1d update matching ``modeling_qwen3_5.causal_conv1d_update``."""
    torch_mod = _require_torch()
    _, hidden_size, seq_len = hidden_states.shape
    state_len = int(conv_state.shape[-1])
    h_new = torch_mod.cat([conv_state, hidden_states], dim=-1).to(dtype=weight_2d.dtype)
    conv_state.copy_(h_new[:, :, -state_len:])
    out = F.conv1d(h_new, weight_2d.unsqueeze(1), bias=None, padding=0, groups=hidden_size)
    out = out[:, :, -seq_len:]
    return F.silu(out).to(dtype=hidden_states.dtype)


def _chunk_gated_delta_rule(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    *,
    chunk_size: int = 64,
    initial_state: Any | None = None,
) -> tuple[Any, Any]:
    """Exact ``torch_chunk_gated_delta_rule`` (with ``use_qk_l2norm_in_kernel=True``)."""
    torch_mod = _require_torch()
    initial_dtype = query.dtype
    batch_size, sequence_length, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)

    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch_mod.float32, memory_format=torch_mod.contiguous_format)
        for x in (query, key, value, beta, g)
    ]
    query = _l2norm(query, dim=-1, eps=1e-6)
    key = _l2norm(key, dim=-1, eps=1e-6)
    query = query * (float(query.shape[-1]) ** -0.5)

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size > 0:
        query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
        beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))

    num_chunks = (sequence_length + pad_size) // chunk_size
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], num_chunks, chunk_size, x.shape[-1])
        for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], num_chunks, chunk_size)

    strictly_upper = torch_mod.ones(
        (chunk_size, chunk_size), dtype=torch_mod.bool, device=query.device
    ).triu(1)
    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper, float("-inf")).exp()

    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    new_values = torch_mod.linalg.solve_triangular(
        ut_system, v_beta, upper=False, unitriangular=True
    )
    k_cumdecay = torch_mod.linalg.solve_triangular(
        ut_system, decayed_k_beta, upper=False, unitriangular=True
    )

    if initial_state is None:
        last_state = torch_mod.zeros(
            recurrent_state_shape, dtype=new_values.dtype, device=new_values.device
        )
    else:
        last_state = initial_state.to(dtype=new_values.dtype, device=new_values.device)
    core_attn_out = torch_mod.zeros_like(new_values)

    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_state
        inter_chunk = query[:, :, i] @ last_state
        core_attn_out[:, :, i] = inter_chunk + intra_chunk_attn[:, :, i] @ v_new
        last_state = last_state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new

    core_attn_out = core_attn_out.reshape(batch_size, num_v_heads, -1, v_head_dim)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).to(
        initial_dtype, memory_format=torch_mod.contiguous_format
    )
    return core_attn_out, last_state


def _recurrent_gated_delta_rule(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    *,
    initial_state: Any | None = None,
) -> tuple[Any, Any]:
    """Exact ``torch_recurrent_gated_delta_rule`` (with ``use_qk_l2norm_in_kernel=True``)."""
    torch_mod = _require_torch()
    initial_dtype = query.dtype
    batch_size, sequence_length, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]

    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch_mod.float32, memory_format=torch_mod.contiguous_format)
        for x in (query, key, value, beta, g)
    ]
    query = _l2norm(query, dim=-1, eps=1e-6)
    key = _l2norm(key, dim=-1, eps=1e-6)
    query = query / (float(query.shape[-1]) ** 0.5)

    if initial_state is None:
        last_state = torch_mod.zeros(
            (batch_size, num_v_heads, k_head_dim, v_head_dim),
            dtype=value.dtype,
            device=value.device,
        )
    else:
        last_state = initial_state.to(dtype=value.dtype, device=value.device)
    core_attn_out = torch_mod.zeros_like(value)

    for i in range(sequence_length):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        decay_t = decay[:, :, i].exp()[..., None, None]
        last_state = last_state * decay_t
        beta_t = beta[:, :, i].unsqueeze(-1)
        kv_mem = (last_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_state = last_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_state * q_t.unsqueeze(-1)).sum(dim=-2)

    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(dtype=initial_dtype)
    return core_attn_out, last_state


class Qwen35GatedDeltaNet(_ModuleBase):
    """Exact ``Qwen3_5GatedDeltaNet`` linear-attention block with O(1) recurrent cache."""

    def __init__(
        self,
        arch: Qwen35TextArchConfig,
        layer_idx: int,
        *,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        torch_mod = _require_torch()
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(arch.hidden_size)
        self.num_v_heads = int(arch.linear_num_value_heads)
        self.num_k_heads = int(arch.linear_num_key_heads)
        self.head_k_dim = int(arch.linear_key_head_dim)
        self.head_v_dim = int(arch.linear_value_head_dim)
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = int(arch.linear_conv_kernel_dim)
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
            device=device,
            dtype=dtype,
        )
        self.dt_bias = nn.Parameter(
            torch_mod.ones(self.num_v_heads, device=device, dtype=dtype),
            requires_grad=False,
        )
        self.A_log = nn.Parameter(
            torch_mod.zeros(self.num_v_heads, device=device, dtype=dtype),
            requires_grad=False,
        )
        self.norm = Qwen35RMSNormGated(
            self.head_v_dim, eps=arch.rms_norm_eps, device=device, dtype=dtype
        )
        self.out_proj = nn.Linear(
            self.value_dim, self.hidden_size, bias=False, device=device, dtype=dtype
        )
        self.in_proj_qkv = nn.Linear(
            self.hidden_size, self.conv_dim, bias=False, device=device, dtype=dtype
        )
        self.in_proj_z = nn.Linear(
            self.hidden_size, self.value_dim, bias=False, device=device, dtype=dtype
        )
        self.in_proj_b = nn.Linear(
            self.hidden_size, self.num_v_heads, bias=False, device=device, dtype=dtype
        )
        self.in_proj_a = nn.Linear(
            self.hidden_size, self.num_v_heads, bias=False, device=device, dtype=dtype
        )
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(
        self,
        hidden_states: Any,
        state: GatedDeltaNetState,
    ) -> Any:
        torch_mod = _require_torch()
        batch_size, seq_len, _ = hidden_states.shape

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)  # [B, conv_dim, L]
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        w_conv = self.conv1d.weight.squeeze(1)
        if state.conv_state is not None and seq_len == 1:
            mixed_qkv = _causal_conv1d_update(mixed_qkv, state.conv_state, w_conv)
        elif state.conv_state is None:
            # Initialize rolling conv_state with left-padding if seq_len < kernel_size
            pad_len = max(0, self.conv_kernel_size - seq_len)
            state.conv_state = F.pad(mixed_qkv, (pad_len, 0))[:, :, -self.conv_kernel_size :].contiguous()
            mixed_qkv = _causal_conv1d_fn(mixed_qkv, w_conv)
        else:
            # Multi-token incremental turn prefill with existing conv_state
            mixed_qkv_cat = torch_mod.cat([state.conv_state, mixed_qkv], dim=-1)
            state.conv_state = mixed_qkv_cat[:, :, -self.conv_kernel_size :].contiguous()
            mixed_qkv = _causal_conv1d_fn(mixed_qkv_cat, w_conv)[:, :, -seq_len:]

        mixed_qkv = mixed_qkv.transpose(1, 2)  # [B, L, conv_dim]
        query, key, value = torch_mod.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())

        n_rep = self.num_v_heads // self.num_k_heads
        if n_rep > 1:
            query = query.repeat_interleave(n_rep, dim=2)
            key = key.repeat_interleave(n_rep, dim=2)

        if state.recurrent_state is not None and seq_len == 1:
            core_attn_out, last_state = _recurrent_gated_delta_rule(
                query, key, value, g=g, beta=beta, initial_state=state.recurrent_state
            )
        else:
            core_attn_out, last_state = _chunk_gated_delta_rule(
                query, key, value, g=g, beta=beta, initial_state=state.recurrent_state
            )

        state.recurrent_state = last_state
        state.offset += seq_len
        state.record_bytes()

        core_attn_out = self.norm(
            core_attn_out.reshape(-1, self.head_v_dim),
            z.reshape(-1, self.head_v_dim),
        ).reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)


class Qwen35PartialRotaryEmbedding(_ModuleBase):
    """Exact text-only 1D partial RoPE matching ``Qwen3_5TextRotaryEmbedding``."""

    def __init__(self, arch: Qwen35TextArchConfig, *, device: Any = None) -> None:
        torch_mod = _require_torch()
        super().__init__()
        rot_dim = int(arch.head_dim * arch.partial_rotary_factor)
        inv_freq = 1.0 / (
            float(arch.rope_theta)
            ** (torch_mod.arange(0, rot_dim, 2, dtype=torch_mod.float32) / float(rot_dim))
        )
        self.rot_dim = rot_dim
        self.register_buffer(
            "inv_freq",
            inv_freq.to(device=device) if device is not None else inv_freq,
            persistent=False,
        )

    def forward(self, position_ids: Any, dtype: Any) -> tuple[Any, Any]:
        torch_mod = _require_torch()
        pos = position_ids.to(device=self.inv_freq.device, dtype=torch_mod.float32)
        if pos.ndim == 1:
            pos = pos.unsqueeze(0)  # [1, S]
        freqs = pos.unsqueeze(-1) * self.inv_freq[None, None, :]  # [B, S, rot_dim/2]
        emb = torch_mod.cat((freqs, freqs), dim=-1)  # [B, S, rot_dim]
        cos = emb.cos().unsqueeze(1).to(dtype=dtype)  # [B, 1, S, rot_dim]
        sin = emb.sin().unsqueeze(1).to(dtype=dtype)
        return cos, sin


def _rotate_half(x: Any) -> Any:
    torch_mod = _require_torch()
    half = x.shape[-1] // 2
    return torch_mod.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_partial_rope(q: Any, k: Any, cos: Any, sin: Any) -> tuple[Any, Any]:
    torch_mod = _require_torch()
    rot_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
    q_embed = torch_mod.cat([(q_rot * cos) + (_rotate_half(q_rot) * sin), q_pass], dim=-1)
    k_embed = torch_mod.cat([(k_rot * cos) + (_rotate_half(k_rot) * sin), k_pass], dim=-1)
    return q_embed, k_embed


class Qwen35GatedAttention(_ModuleBase):
    """Exact ``Qwen3_5Attention`` with ``q_proj`` output gating, zero-centered QK-norm, and sparse KV."""

    def __init__(
        self,
        arch: Qwen35TextArchConfig,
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
            self.num_heads * self.head_dim * 2,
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
            bias=arch.attention_bias,
            device=device,
            dtype=dtype,
        )
        self.q_norm = Qwen35RMSNorm(
            self.head_dim, eps=arch.rms_norm_eps, device=device, dtype=dtype
        )
        self.k_norm = Qwen35RMSNorm(
            self.head_dim, eps=arch.rms_norm_eps, device=device, dtype=dtype
        )
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(
        self,
        hidden_states: Any,
        rotary_emb: Qwen35PartialRotaryEmbedding,
        cache_layer: TorchSparseKVCache,
        *,
        kv_cfg: TorchKVSparsityConfig | None = None,
        layer_budget: int | None = None,
        use_chunk_obs: bool = False,
    ) -> Any:
        torch_mod = _require_torch()
        B, S, _ = hidden_states.shape

        q, gate = torch_mod.chunk(
            self.q_proj(hidden_states).view(B, S, self.num_heads, self.head_dim * 2),
            2,
            dim=-1,
        )
        gate = gate.reshape(B, S, self.num_heads * self.head_dim)

        q = self.q_norm(q).transpose(1, 2)  # [B, H_q, S, D]
        k = self.k_norm(
            self.k_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        rope_offset = cache_layer.offset
        position_ids = torch_mod.arange(
            rope_offset, rope_offset + S, device=hidden_states.device, dtype=torch_mod.long
        )
        cos, sin = rotary_emb(position_ids, dtype=q.dtype)
        q, k = _apply_partial_rope(q, k, cos, sin)

        prev_phys = cache_layer.size()
        k_all, v_all = cache_layer.update_and_fetch(k, v)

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
                torch_mod.ones((S, total_k), dtype=torch_mod.bool, device=q.device),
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
        out = out * torch_mod.sigmoid(gate)
        out = self.o_proj(out)

        if kv_cfg is not None and kv_cfg.mode != "full" and layer_budget is not None and S > 0:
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


class Qwen35DualDecoderLayer(_ModuleBase):
    """Qwen3.5/3.8 decoder layer: ``linear_attn`` or ``self_attn`` + streaming SwiGLU MLP."""

    def __init__(
        self,
        arch: Qwen35TextArchConfig,
        layer_idx: int,
        *,
        is_streaming: bool,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        _require_torch()
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.block_type = arch.layer_type(layer_idx)
        self.is_streaming = bool(is_streaming)
        self.input_layernorm = Qwen35RMSNorm(
            arch.hidden_size, eps=arch.rms_norm_eps, device=device, dtype=dtype
        )
        if self.block_type == "linear_attention":
            self.linear_attn: Qwen35GatedDeltaNet | None = Qwen35GatedDeltaNet(
                arch, layer_idx, device=device, dtype=dtype
            )
            self.self_attn: Qwen35GatedAttention | None = None
        else:
            self.linear_attn = None
            self.self_attn = Qwen35GatedAttention(arch, device=device, dtype=dtype)
        self.post_attention_layernorm = Qwen35RMSNorm(
            arch.hidden_size, eps=arch.rms_norm_eps, device=device, dtype=dtype
        )
        if not is_streaming:
            self.mlp: Any = DenseSwiGLUMLP(
                arch.hidden_size, arch.intermediate_size, device=device, dtype=dtype
            )
        else:
            self.mlp = None


# ---------------------------------------------------------------------------
# DualEmptinessQwen35Model
# ---------------------------------------------------------------------------


class DualEmptinessQwen35Model(_ModuleBase):
    """PyTorch/CUDA Qwen3.5/3.8 model with Dual-Emptiness streaming SwiGLU + hybrid DeltaNet/KV."""

    def __init__(
        self,
        arch: Qwen35TextArchConfig,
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
            i
            for i in range(n_layers)
            if i >= self.protect_first and i < n_layers - self.protect_last
        ]
        self._streaming_set: set[int] = set(self.streaming_layer_ids)
        self.protected_layer_ids: list[int] = [
            i for i in range(n_layers) if i not in self._streaming_set
        ]
        self.full_attn_layer_ids: list[int] = [
            i for i in range(n_layers) if arch.is_full_attention(i)
        ]
        self.linear_attn_layer_ids: list[int] = [
            i for i in range(n_layers) if arch.is_linear_attention(i)
        ]

        self.embed_tokens = nn.Embedding(
            arch.vocab_size, arch.hidden_size, device=self.device, dtype=self.dtype
        )
        self.embed_tokens.weight.requires_grad_(False)
        self.layers = nn.ModuleList(
            [
                Qwen35DualDecoderLayer(
                    arch,
                    i,
                    is_streaming=(i in self._streaming_set),
                    device=self.device,
                    dtype=self.dtype,
                )
                for i in range(n_layers)
            ]
        )
        self.norm = Qwen35RMSNorm(
            arch.hidden_size, eps=arch.rms_norm_eps, device=self.device, dtype=self.dtype
        )
        self.lm_head = nn.Linear(
            arch.hidden_size, arch.vocab_size, bias=False, device=self.device, dtype=self.dtype
        )
        self.lm_head.weight.requires_grad_(False)
        if arch.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.rotary_emb = Qwen35PartialRotaryEmbedding(arch, device=self.device)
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
        arch: Qwen35TextArchConfig,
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
    ) -> DualEmptinessQwen35Model:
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

        def _fetch_dev(key: str) -> Any:
            if shard_index is not None and key not in state_dict:
                t = shard_index.get_tensor(key, device="cpu", dtype=dt)
            else:
                t = state_dict[key]
            return t.detach().to(device=dev, dtype=dt).contiguous()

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

                if layer.block_type == "linear_attention":
                    la = layer.linear_attn
                    assert la is not None
                    la.in_proj_qkv.weight.copy_(_fetch_dev(f"{lp}.linear_attn.in_proj_qkv.weight"))
                    la.in_proj_z.weight.copy_(_fetch_dev(f"{lp}.linear_attn.in_proj_z.weight"))
                    la.in_proj_b.weight.copy_(_fetch_dev(f"{lp}.linear_attn.in_proj_b.weight"))
                    la.in_proj_a.weight.copy_(_fetch_dev(f"{lp}.linear_attn.in_proj_a.weight"))
                    la.conv1d.weight.copy_(_fetch_dev(f"{lp}.linear_attn.conv1d.weight"))
                    la.dt_bias.copy_(_fetch_dev(f"{lp}.linear_attn.dt_bias"))
                    la.A_log.copy_(_fetch_dev(f"{lp}.linear_attn.A_log"))
                    la.norm.weight.copy_(_fetch_dev(f"{lp}.linear_attn.norm.weight"))
                    la.out_proj.weight.copy_(_fetch_dev(f"{lp}.linear_attn.out_proj.weight"))
                else:
                    sa = layer.self_attn
                    assert sa is not None
                    sa.q_proj.weight.copy_(_fetch_dev(f"{lp}.self_attn.q_proj.weight"))
                    sa.k_proj.weight.copy_(_fetch_dev(f"{lp}.self_attn.k_proj.weight"))
                    sa.v_proj.weight.copy_(_fetch_dev(f"{lp}.self_attn.v_proj.weight"))
                    sa.o_proj.weight.copy_(_fetch_dev(f"{lp}.self_attn.o_proj.weight"))
                    sa.q_norm.weight.copy_(_fetch_dev(f"{lp}.self_attn.q_norm.weight"))
                    sa.k_norm.weight.copy_(_fetch_dev(f"{lp}.self_attn.k_norm.weight"))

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
    ) -> DualEmptinessQwen35Model:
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
        arch = Qwen35TextArchConfig.from_json(config_path)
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

    def _resolve_full_budgets(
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
            cache = make_qwen35_cache(self.arch)

        ids_t = self._normalize_token_ids(prompt_ids)
        B, L = int(ids_t.shape[0]), int(ids_t.shape[1])
        if B != 1:
            raise ValueError(f"DualEmptinessQwen35Model supports batch_size=1, got {B}")
        if L < 1:
            raise ValueError("prompt_ids must be non-empty")

        prev_logical = int(cache[0].offset) if cache else 0
        full_budgets = self._resolve_full_budgets(kv_cfg, prev_logical + L)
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

        with torch_mod.inference_mode():
            h = self.embed_tokens(ids_t)
            for layer_idx, layer in enumerate(self.layers):
                # 1. Token mixer (GatedDeltaNet or Gated Full Attention)
                normed = layer.input_layernorm(h)
                if layer.block_type == "linear_attention":
                    assert layer.linear_attn is not None
                    mixer_out = layer.linear_attn(normed, cache[layer_idx])
                else:
                    assert layer.self_attn is not None
                    mixer_out = layer.self_attn(
                        normed,
                        self.rotary_emb,
                        cache[layer_idx],
                        kv_cfg=kv_cfg,
                        layer_budget=full_budgets.get(layer_idx),
                        use_chunk_obs=use_chunk_obs_for_kv,
                    )
                h = h + mixer_out

                # 2. 100% Dense SwiGLU MLP (reusing streaming_mlp.py!)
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
                        h_norm = layer.post_attention_layernorm(h_sl)
                        act = F.silu(F.linear(h_norm, gate_w)) * F.linear(h_norm, up_w)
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

                        out_chunks.append(h_sl + mlp_out)
                        del h_norm, act, mlp_out

                    h = out_chunks[0] if len(out_chunks) == 1 else torch_mod.cat(out_chunks, dim=1)
                    del out_chunks

                    sample_x = torch_mod.cat(sample_x_list, dim=0) if sample_x_list else None
                    sample_y = torch_mod.cat(sample_y_list, dim=0) if sample_y_list else None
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
                    del gate_w, up_w, down_w, weighted_act_sq, sample_x, sample_y

            # Prefill Logits Law: lm_head ONLY on final token
            last_logits = self.lm_head(self.norm(h[:, -1:, :])).contiguous()
            del h

        sync_device(self.device)
        t_end = time.perf_counter()

        dev_alloc, dev_peak = get_device_memory_bytes(self.device)
        res_weight_b = self.resident_weight_bytes()
        kv_b = cache_nbytes(cache)
        peak_kv_b = cache_peak_nbytes(cache)
        io_stats = self.host_store.io_stats()
        full_kv_lens = [int(cache[i].size()) for i in self.full_attn_layer_ids]
        linear_state_bytes = sum(int(cache[i].nbytes) for i in self.linear_attn_layer_ids)

        telemetry = {
            "used_dense_prefill": True,
            "prompt_tokens": L,
            "logical_offset": int(cache[0].offset),
            "physical_kv_lens": full_kv_lens,
            "mean_physical_kv_len": float(np.mean(full_kv_lens)) if full_kv_lens else 0.0,
            "linear_state_bytes": int(linear_state_bytes),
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
        full_budgets = self._resolve_full_budgets(kv_cfg, int(cache[0].offset) + L)

        self.host_store.reset_io_stats()
        reset_device_peak_memory(self.device)
        sync_device(self.device)
        t_start = time.perf_counter()

        with torch_mod.inference_mode():
            h = self.embed_tokens(ids_t)
            for layer_idx, layer in enumerate(self.layers):
                normed = layer.input_layernorm(h)
                if layer.block_type == "linear_attention":
                    assert layer.linear_attn is not None
                    mixer_out = layer.linear_attn(normed, cache[layer_idx])
                else:
                    assert layer.self_attn is not None
                    mixer_out = layer.self_attn(
                        normed,
                        self.rotary_emb,
                        cache[layer_idx],
                        kv_cfg=kv_cfg,
                        layer_budget=full_budgets.get(layer_idx),
                        use_chunk_obs=use_chunk_obs_for_kv,
                    )
                h = h + mixer_out
                if layer.mlp is None:
                    raise RuntimeError(
                        f"Streaming layer {layer_idx} has no resident MLP; call prefill() first."
                    )
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            last_logits = self.lm_head(self.norm(h[:, -1:, :])).contiguous()
            del h

        sync_device(self.device)
        t_end = time.perf_counter()
        dev_alloc, dev_peak = get_device_memory_bytes(self.device)
        res_weight_b = self.resident_weight_bytes()
        kv_b = cache_nbytes(cache)
        peak_kv_b = cache_peak_nbytes(cache)
        full_kv_lens = [int(cache[i].size()) for i in self.full_attn_layer_ids]
        linear_state_bytes = sum(int(cache[i].nbytes) for i in self.linear_attn_layer_ids)

        telemetry = {
            "used_dense_prefill": False,
            "prompt_tokens": L,
            "logical_offset": int(cache[0].offset),
            "physical_kv_lens": full_kv_lens,
            "mean_physical_kv_len": float(np.mean(full_kv_lens)) if full_kv_lens else 0.0,
            "linear_state_bytes": int(linear_state_bytes),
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

        with torch_mod.inference_mode():
            h = self.embed_tokens(tok_t)
            for layer_idx, layer in enumerate(self.layers):
                normed = layer.input_layernorm(h)
                if layer.block_type == "linear_attention":
                    assert layer.linear_attn is not None
                    mixer_out = layer.linear_attn(normed, cache[layer_idx])
                else:
                    assert layer.self_attn is not None
                    mixer_out = layer.self_attn(
                        normed,
                        self.rotary_emb,
                        cache[layer_idx],
                        kv_cfg=None,
                        layer_budget=None,
                    )
                h = h + mixer_out
                if layer.mlp is None:
                    raise RuntimeError(
                        f"Streaming layer {layer_idx} has no resident MLP; run prefill() before decode_step()."
                    )
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            return self.lm_head(self.norm(h)).contiguous()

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
        result: dict[str, Any] = {"token_ids": generated, "telemetry": telemetry}
        if return_state:
            result["cache"] = cache
            result["last_logits"] = last_logits
        return result


__all__ = [
    "SUPPORTED_QWEN35_MODEL_TYPES",
    "Qwen35TextArchConfig",
    "GatedDeltaNetState",
    "make_qwen35_cache",
    "Qwen35RMSNorm",
    "Qwen35RMSNormGated",
    "Qwen35GatedDeltaNet",
    "Qwen35PartialRotaryEmbedding",
    "Qwen35GatedAttention",
    "Qwen35DualDecoderLayer",
    "DualEmptinessQwen35Model",
]

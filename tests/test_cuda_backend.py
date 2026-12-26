"""Comprehensive PyTorch unit test suite for ``cuda_backend/`` (Dual Emptiness).

Verifies:
  1. PyTorch KV scoring & selection kernels match ``kv_sparsity.scoring`` NumPy
     reference to ``< 1e-5``, RoPE logical offset vs physical length decoupling,
     PyramidKV heterogeneous budgets, ``trim(n)`` rollback, and Always-Score
     multi-turn anchor survival across 8 distractor turns.
  2. ``HostExpertStore`` in both ``pinned_cpu`` and ``disk_safetensors`` modes
     (using real sharded ``*.safetensors`` files in a temp directory) with exact
     tensor parity and strictly 0 bytes of full-FFN CPU RAM in ``disk_safetensors``.
  3. Synthetic tiny ``Qwen3`` (``q_norm``/``k_norm``, no QKV bias), ``Qwen2``
     (``attention_bias=True``, no QK-norm), and ``Llama`` (``llama3`` RoPE scaling):
       - ``keep=1.0, kv=full`` matches a naive dense reference forward pass to
         ``< 1e-4`` across Prefill AND multi-step Decode.
       - ``keep=0.5`` physically cuts streaming MLP bytes by 50% and fits
         online ``alpha_l``.
       - Prefill & turn_prefill strictly return ``[1, 1, V]`` logits (enforcing
         Graveyard Anti-Pattern 3).
       - Dual-Emptiness (``weight_keep=0.5 + kv_keep=0.25``) runs end-to-end
         Prefill, Decode, and ``MultiTurnTorchSession`` (enforcing ``>= 64``
         dense streaming turn vs ``< 64`` zero-I/O resident turn).
  4. Graveyard Law ``recommended_keep_ratio`` floor (``>= 0.75`` for coding &
     open_gen, ``0.55`` for context_qa).
  5. Optional live-checkpoint smoke test guarded by ``ILLMINED_TORCH_SMOKE_MODEL``.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

import cuda_backend
from cuda_backend.benchmark_colab import render_markdown_report
from cuda_backend.kv_cache import (
    TorchKVSparsityConfig,
    TorchSparseKVCache,
    cache_nbytes,
    cache_peak_nbytes,
    compute_gqa_causal_chunk_scores_torch,
    compute_gqa_obs_scores_torch,
    make_torch_sparse_cache,
    pool_1d_torch,
    select_keep_indices_torch,
    update_salience_and_maybe_evict_torch,
)
from cuda_backend.model import (
    DualEmptinessTorchModel,
    MultiTurnTorchSession,
    RotaryEmbedding,
    TransformerArchConfig,
    apply_rotary_pos_emb,
)
from cuda_backend.streaming_mlp import (
    HostExpertStore,
    ResidentSparseMLPTorch,
    SafetensorsShardIndex,
    TorchWeightSparsityConfig,
    recommended_keep_ratio,
)
from kv_sparsity.scoring import (
    compute_gqa_causal_chunk_scores_np,
    compute_gqa_obs_scores_np,
    pool_1d_np,
    select_keep_indices_np,
)


# ---------------------------------------------------------------------------
# Synthetic Tiny Model & Naive Full-Dense Reference Helpers
# ---------------------------------------------------------------------------


def _make_synthetic_state_dict(
    arch: TransformerArchConfig,
    seed: int = 1234,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}

    def _randn(shape: tuple[int, ...], scale: float = 0.08) -> torch.Tensor:
        return torch.randn(shape, generator=g, dtype=torch.float32) * scale

    sd["model.embed_tokens.weight"] = _randn((arch.vocab_size, arch.hidden_size), 0.15)
    sd["model.norm.weight"] = torch.ones((arch.hidden_size,), dtype=torch.float32) + _randn(
        (arch.hidden_size,), 0.05
    )
    if not arch.tie_word_embeddings:
        sd["lm_head.weight"] = _randn((arch.vocab_size, arch.hidden_size), 0.12)

    q_dim = arch.num_attention_heads * arch.head_dim
    kv_dim = arch.num_key_value_heads * arch.head_dim

    for i in range(arch.num_hidden_layers):
        p = f"model.layers.{i}"
        sd[f"{p}.input_layernorm.weight"] = torch.ones(arch.hidden_size) + _randn(
            (arch.hidden_size,), 0.05
        )
        sd[f"{p}.post_attention_layernorm.weight"] = torch.ones(arch.hidden_size) + _randn(
            (arch.hidden_size,), 0.05
        )
        sd[f"{p}.self_attn.q_proj.weight"] = _randn((q_dim, arch.hidden_size))
        sd[f"{p}.self_attn.k_proj.weight"] = _randn((kv_dim, arch.hidden_size))
        sd[f"{p}.self_attn.v_proj.weight"] = _randn((kv_dim, arch.hidden_size))
        sd[f"{p}.self_attn.o_proj.weight"] = _randn((arch.hidden_size, q_dim))

        if arch.attention_bias:
            sd[f"{p}.self_attn.q_proj.bias"] = _randn((q_dim,), 0.03)
            sd[f"{p}.self_attn.k_proj.bias"] = _randn((kv_dim,), 0.03)
            sd[f"{p}.self_attn.v_proj.bias"] = _randn((kv_dim,), 0.03)
        if arch.qk_norm:
            sd[f"{p}.self_attn.q_norm.weight"] = torch.ones(arch.head_dim) + _randn(
                (arch.head_dim,), 0.05
            )
            sd[f"{p}.self_attn.k_norm.weight"] = torch.ones(arch.head_dim) + _randn(
                (arch.head_dim,), 0.05
            )

        sd[f"{p}.mlp.gate_proj.weight"] = _randn((arch.intermediate_size, arch.hidden_size))
        sd[f"{p}.mlp.up_proj.weight"] = _randn((arch.intermediate_size, arch.hidden_size))
        sd[f"{p}.mlp.down_proj.weight"] = _randn((arch.hidden_size, arch.intermediate_size))

    return sd


def _naive_dense_forward_all_logits(
    arch: TransformerArchConfig,
    sd: dict[str, torch.Tensor],
    token_ids: list[int],
) -> torch.Tensor:
    """Independent reference full-sequence dense forward (no KV cache, explicit math)."""
    def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + arch.rms_norm_eps)).to(x.dtype) * w

    rotary = RotaryEmbedding(
        arch.head_dim,
        rope_theta=arch.rope_theta,
        max_position_embeddings=arch.max_position_embeddings,
        rope_scaling=arch.rope_scaling,
    )
    ids = torch.tensor([token_ids], dtype=torch.long)
    B, S = ids.shape
    h = F.embedding(ids, sd["model.embed_tokens.weight"])
    pos = torch.arange(S, dtype=torch.long)
    cos, sin = rotary(pos, dtype=h.dtype)

    n_rep = arch.num_attention_heads // arch.num_key_value_heads
    scale = arch.head_dim ** -0.5
    causal = torch.tril(torch.ones((S, S), dtype=torch.bool))

    for i in range(arch.num_hidden_layers):
        p = f"model.layers.{i}"
        xn = _rms(h, sd[f"{p}.input_layernorm.weight"])

        q = F.linear(
            xn,
            sd[f"{p}.self_attn.q_proj.weight"],
            sd.get(f"{p}.self_attn.q_proj.bias"),
        ).view(B, S, arch.num_attention_heads, arch.head_dim)
        k = F.linear(
            xn,
            sd[f"{p}.self_attn.k_proj.weight"],
            sd.get(f"{p}.self_attn.k_proj.bias"),
        ).view(B, S, arch.num_key_value_heads, arch.head_dim)
        v = F.linear(
            xn,
            sd[f"{p}.self_attn.v_proj.weight"],
            sd.get(f"{p}.self_attn.v_proj.bias"),
        ).view(B, S, arch.num_key_value_heads, arch.head_dim)

        if arch.qk_norm:
            q = _rms(q, sd[f"{p}.self_attn.q_norm.weight"])
            k = _rms(k, sd[f"{p}.self_attn.k_norm.weight"])

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        k_exp = k.repeat_interleave(n_rep, dim=1)
        v_exp = v.repeat_interleave(n_rep, dim=1)
        scores = torch.matmul(q, k_exp.transpose(-1, -2)) * scale
        scores = scores.masked_fill(~causal[None, None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v_exp)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, -1)
        h = h + F.linear(attn_out, sd[f"{p}.self_attn.o_proj.weight"])

        hn = _rms(h, sd[f"{p}.post_attention_layernorm.weight"])
        act = F.silu(F.linear(hn, sd[f"{p}.mlp.gate_proj.weight"])) * F.linear(
            hn, sd[f"{p}.mlp.up_proj.weight"]
        )
        h = h + F.linear(act, sd[f"{p}.mlp.down_proj.weight"])

    h = _rms(h, sd["model.norm.weight"])
    lm_w = sd["model.embed_tokens.weight"] if arch.tie_word_embeddings else sd["lm_head.weight"]
    return F.linear(h, lm_w)


def _save_sharded_checkpoint(
    root: Path,
    arch: TransformerArchConfig,
    sd: dict[str, torch.Tensor],
) -> None:
    """Write a real 2-shard HF safetensors checkpoint + config.json + index.json."""
    cfg_payload: dict[str, Any] = {
        "model_type": arch.model_type,
        "vocab_size": arch.vocab_size,
        "hidden_size": arch.hidden_size,
        "intermediate_size": arch.intermediate_size,
        "num_hidden_layers": arch.num_hidden_layers,
        "num_attention_heads": arch.num_attention_heads,
        "num_key_value_heads": arch.num_key_value_heads,
        "head_dim": arch.head_dim,
        "rms_norm_eps": arch.rms_norm_eps,
        "rope_theta": arch.rope_theta,
        "max_position_embeddings": arch.max_position_embeddings,
        "tie_word_embeddings": arch.tie_word_embeddings,
        "attention_bias": arch.attention_bias,
        "qk_norm": arch.qk_norm,
    }
    if arch.rope_scaling is not None:
        cfg_payload["rope_scaling"] = arch.rope_scaling
    (root / "config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    keys = sorted(sd.keys())
    mid = len(keys) // 2
    shard1 = {k: sd[k] for k in keys[:mid]}
    shard2 = {k: sd[k] for k in keys[mid:]}
    f1 = "model-00001-of-00002.safetensors"
    f2 = "model-00002-of-00002.safetensors"
    save_file(shard1, str(root / f1))
    save_file(shard2, str(root / f2))

    weight_map = {k: f1 for k in shard1}
    weight_map.update({k: f2 for k in shard2})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Test Suite 1: Configs, Graveyard Laws, and PyTorch KV Scoring Parity
# ---------------------------------------------------------------------------


class TestTorchKVCacheAndScoring(unittest.TestCase):
    def test_lazy_package_and_graveyard_keep_ratio_floor(self) -> None:
        self.assertTrue(cuda_backend.is_torch_available())
        self.assertGreaterEqual(recommended_keep_ratio("coding"), 0.75)
        self.assertGreaterEqual(recommended_keep_ratio("open_gen"), 0.75)
        self.assertGreaterEqual(recommended_keep_ratio("reasoning"), 0.75)
        self.assertEqual(recommended_keep_ratio("context_qa"), 0.55)
        self.assertEqual(TorchWeightSparsityConfig.recommended_keep_ratio("coding"), 0.75)
        with self.assertRaises(ValueError):
            recommended_keep_ratio("invalid_task_xyz")

    def test_pool_1d_parity_with_numpy(self) -> None:
        rng = np.random.default_rng(7)
        arr = rng.normal(size=(2, 4, 37)).astype(np.float32)
        t = torch.from_numpy(arr)
        for mode in ("avg", "max"):
            for k in (1, 3, 4, 5, 7):
                ref = pool_1d_np(arr, kernel_size=k, mode=mode)
                got = pool_1d_torch(t, kernel_size=k, mode=mode).numpy()
                max_diff = float(np.max(np.abs(ref - got)))
                self.assertLess(max_diff, 1e-6, f"pool_1d mismatch mode={mode} k={k}")

    def test_gqa_obs_scores_parity_with_numpy(self) -> None:
        rng = np.random.default_rng(11)
        q_np = rng.normal(size=(1, 8, 12, 32)).astype(np.float32)
        k_np = rng.normal(size=(1, 2, 96, 32)).astype(np.float32)
        scale = 32.0 ** -0.5
        q_t = torch.from_numpy(q_np)
        k_t = torch.from_numpy(k_np)

        for obs_agg in ("mean", "max", "sum"):
            for pool_mode in ("avg", "max"):
                ref = compute_gqa_obs_scores_np(
                    q_np, k_np, scale, pool_kernel=5, pool_mode=pool_mode, obs_agg=obs_agg
                )
                got = compute_gqa_obs_scores_torch(
                    q_t, k_t, scale, pool_kernel=5, pool_mode=pool_mode, obs_agg=obs_agg
                ).numpy()
                max_diff = float(np.max(np.abs(ref - got)))
                self.assertLess(
                    max_diff, 1e-5, f"obs_scores mismatch agg={obs_agg} pool={pool_mode}"
                )

    def test_gqa_causal_chunk_scores_parity_with_numpy(self) -> None:
        rng = np.random.default_rng(19)
        q_np = rng.normal(size=(1, 8, 40, 24)).astype(np.float32)
        k_np = rng.normal(size=(1, 2, 104, 24)).astype(np.float32)
        scale = 24.0 ** -0.5
        q_t = torch.from_numpy(q_np)
        k_t = torch.from_numpy(k_np)

        for query_agg in ("max", "mean"):
            ref = compute_gqa_causal_chunk_scores_np(
                q_np,
                k_np,
                scale,
                chunk_start=64,
                num_obs=16,
                pool_kernel=3,
                query_agg=query_agg,
            )
            got = compute_gqa_causal_chunk_scores_torch(
                q_t,
                k_t,
                scale,
                chunk_start=64,
                chunk_obs_window=16,
                pool_kernel=3,
                query_agg=query_agg,
            ).numpy()
            max_diff = float(np.max(np.abs(ref - got)))
            self.assertLess(max_diff, 1e-5, f"causal_chunk mismatch query_agg={query_agg}")

    def test_select_keep_indices_parity_and_invariants(self) -> None:
        rng = np.random.default_rng(23)
        total_len = 160
        budget = 48
        sink_size = 4
        recent_size = 16
        scores_np = np.abs(rng.normal(size=(1, 4, total_len))).astype(np.float32) + 1e-3
        ema_np = np.abs(rng.normal(size=(1, 4, total_len))).astype(np.float32) + 1e-3

        for blend_mode in ("max_decay", "ema"):
            ref_idx, ref_sc = select_keep_indices_np(
                scores_np,
                total_len=total_len,
                budget=budget,
                sink_size=sink_size,
                recent_size=recent_size,
                pool_kernel=5,
                ema_scores=ema_np,
                blend_mode=blend_mode,
                hist_decay=0.90,
                norm_mode="active_mean",
            )
            got_idx_t, got_sc_t = select_keep_indices_torch(
                torch.from_numpy(scores_np),
                total_len=total_len,
                budget=budget,
                sink_size=sink_size,
                recent_size=recent_size,
                pool_kernel=5,
                ema_scores=torch.from_numpy(ema_np),
                blend_mode=blend_mode,
                hist_decay=0.90,
                norm_mode="active_mean",
            )
            got_idx = got_idx_t.numpy()
            got_sc = got_sc_t.numpy()
            np.testing.assert_array_equal(got_idx, ref_idx)
            self.assertLess(float(np.max(np.abs(got_sc - ref_sc))), 1e-5)

            # Verify BOS pinning, recent pinning, and strict ascending order per head
            for h in range(4):
                row = got_idx[0, h]
                self.assertEqual(len(row), budget)
                self.assertEqual(row[:sink_size].tolist(), list(range(sink_size)))
                self.assertEqual(
                    row[-recent_size:].tolist(),
                    list(range(total_len - recent_size, total_len)),
                )
                self.assertTrue(np.all(np.diff(row) > 0))

    def test_sparse_kv_cache_rope_decoupling_evict_and_trim(self) -> None:
        cache = TorchSparseKVCache(step=32)
        k1 = torch.randn(1, 2, 60, 16)
        v1 = torch.randn(1, 2, 60, 16)
        k_out, v_out = cache.update_and_fetch(k1, v1)
        self.assertEqual(k_out.shape, (1, 2, 60, 16))
        self.assertEqual(cache.offset, 60)
        self.assertEqual(cache.size(), 60)
        pre_bytes = cache.nbytes
        self.assertGreater(pre_bytes, 0)

        # Evict down to 20 tokens — logical offset MUST stay 60!
        keep = torch.tensor(
            [[list(range(4)) + list(range(20, 28)) + list(range(52, 60))] * 2],
            dtype=torch.long,
        )
        kept_scores = torch.ones((1, 2, 20), dtype=torch.float32)
        evicted = cache.evict(keep, kept_scores=kept_scores)
        self.assertEqual(evicted, 40)
        self.assertEqual(cache.size(), 20)
        self.assertEqual(cache.offset, 60)  # RoPE offset NEVER decremented by evict!
        self.assertLess(cache.nbytes, pre_bytes)
        self.assertEqual(cache.peak_nbytes, pre_bytes)
        self.assertTrue(cache.keys.is_contiguous())

        # Append 5 new tokens: logical offset 65, physical len 25
        k2 = torch.randn(1, 2, 5, 16)
        v2 = torch.randn(1, 2, 5, 16)
        k_all, _ = cache.update_and_fetch(k2, v2)
        self.assertEqual(k_all.shape, (1, 2, 25, 16))
        self.assertEqual(cache.offset, 65)
        self.assertEqual(cache.size(), 25)
        self.assertEqual(cache.ema_scores.shape, (1, 2, 25))

        # Trim trailing 3 tokens: rolls back both logical offset and physical len
        trimmed = cache.trim(3)
        self.assertEqual(trimmed, 3)
        self.assertEqual(cache.offset, 62)
        self.assertEqual(cache.size(), 22)
        self.assertEqual(cache.ema_scores.shape, (1, 2, 22))

    def test_pyramid_heterogeneous_budgets_and_always_score_multiturn_survival(self) -> None:
        cfg = TorchKVSparsityConfig(
            mode="post_prefill",
            policy="pyramid",
            budget=64,
            keep_ratio=None,
            sink_size=4,
            recent_size=12,
            min_budget=24,
            pool_kernel=3,
            blend_mode="max_decay",
            hist_decay=0.90,
            norm_mode="active_mean",
        )
        budgets = cfg.resolve_layer_budgets(num_layers=6, seq_len=400)
        self.assertEqual(sum(budgets), 6 * 64)
        self.assertGreater(budgets[0], budgets[-1])
        self.assertTrue(all(budgets[i] >= budgets[i + 1] for i in range(5)))

        # Simulate 9 turns: Turn 1 implants a factual anchor at pos 6..9 (with realistic
        # background + anchor contrast), then Turns 2..9 append 8 distractor turns whose
        # queries focus on BOS + their own trailing recent tokens (ignoring Turn 1).
        torch.manual_seed(42)
        cache = TorchSparseKVCache(step=32)
        budget = 48
        mt_cfg = TorchKVSparsityConfig(
            mode="post_prefill",
            policy="uniform",
            budget=budget,
            keep_ratio=None,
            sink_size=4,
            recent_size=10,
            obs_window=8,
            chunk_obs_window=16,
            pool_kernel=3,
            min_budget=24,
            blend_mode="max_decay",
            hist_decay=0.90,
            norm_mode="active_mean",
        )
        D = 32
        anchor_vec = torch.zeros(D)
        anchor_vec[0] = 4.0  # Turn-1 factual anchor direction
        bos_vec = torch.zeros(D)
        bos_vec[1] = 5.0  # Strong BOS sink direction

        # Turn 1 (24 tokens < budget=48 -> triggers Always-Score pre-budget recording!)
        k1 = torch.randn(1, 2, 24, D) * 0.25
        k1[:, :, :4, :] = bos_vec
        k1[:, :, 6:10, :] = anchor_vec
        v1 = torch.arange(24, dtype=torch.float32).view(1, 1, 24, 1).expand(1, 2, 24, D).clone()
        q1 = torch.randn(1, 4, 24, D) * 0.25
        # Half of Turn-1 queries attend to anchors [6..9], others distribute over context
        q1[:, :, 12:18, :] = anchor_vec
        k_all, _ = cache.update_and_fetch(k1, v1)
        ev1 = update_salience_and_maybe_evict_torch(
            q1, k_all, cache, budget=budget, scale=D**-0.5, config=mt_cfg, use_chunk_obs=True
        )
        self.assertEqual(ev1, 0)
        self.assertIsNotNone(cache.ema_scores)

        # Turns 2..9: 8 distractor turns (16 tokens each, zero attention to Turn-1 anchor).
        # Each distractor turn has 2 salient local-topic tokens (dim 2 + turn) plus 14
        # background filler tokens, pushing total logical length to 152 (> 3x budget=48)
        # while testing that Turn-1 anchors survive 7 consecutive evictions.
        for turn in range(8):
            k_d = torch.randn(1, 2, 16, D) * 0.15
            k_d[..., 0] = 0.0  # Orthogonal to Turn-1 anchor
            local_dim = 2 + (turn % (D - 2))
            k_d[:, :, 2:4, local_dim] = 4.5  # 2 salient local tokens in this distractor
            v_d = torch.full((1, 2, 16, D), float(1000 + turn))
            q_d = torch.randn(1, 4, 16, D) * 0.15
            q_d[..., 0] = 0.0
            q_d[:, :, :, 1] = 2.0  # Moderate BOS sink attention
            q_d[:, :, 6:, local_dim] = 4.5  # Distractor queries focus on its local topic
            k_all, _ = cache.update_and_fetch(k_d, v_d)
            update_salience_and_maybe_evict_torch(
                q_d, k_all, cache, budget=budget, scale=D**-0.5, config=mt_cfg, use_chunk_obs=False
            )

        self.assertEqual(cache.offset, 24 + 8 * 16)
        self.assertEqual(cache.size(), budget)
        surviving_v0 = cache.values[0, 0, :, 0].tolist()
        survived_anchors = [pos for pos in (6.0, 7.0, 8.0, 9.0) if pos in surviving_v0]
        self.assertGreaterEqual(
            len(survived_anchors),
            3,
            f"Expected Turn-1 anchors to survive 8 distractor turns, got {survived_anchors}",
        )


# ---------------------------------------------------------------------------
# Test Suite 2: HostExpertStore (pinned_cpu & disk_safetensors)
# ---------------------------------------------------------------------------


class TestHostExpertStoreAndSafetensors(unittest.TestCase):
    def test_sharded_and_single_safetensors_and_zero_ram_disk_mode(self) -> None:
        arch = TransformerArchConfig(
            model_type="qwen3",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            qk_norm=True,
            attention_bias=False,
        )
        sd = _make_synthetic_state_dict(arch, seed=77)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _save_sharded_checkpoint(root, arch, sd)

            # 1. Verify SafetensorsShardIndex reads all sharded keys accurately
            shard_idx = SafetensorsShardIndex(root)
            self.assertEqual(len(shard_idx), len(sd))
            torch.testing.assert_close(
                shard_idx.get_tensor("model.layers.1.mlp.gate_proj.weight"),
                sd["model.layers.1.mlp.gate_proj.weight"],
            )

            # 2. pinned_cpu vs disk_safetensors exact parity + zero CPU RAM retention
            store_cpu = HostExpertStore(offload_mode="pinned_cpu", target_is_cuda=False)
            store_disk = HostExpertStore(
                offload_mode="disk_safetensors", shard_index=shard_idx, target_is_cuda=False
            )

            for lid in (1, 2):
                g_k = f"model.layers.{lid}.mlp.gate_proj.weight"
                u_k = f"model.layers.{lid}.mlp.up_proj.weight"
                d_k = f"model.layers.{lid}.mlp.down_proj.weight"
                store_cpu.register_cpu_layer(lid, sd[g_k], sd[u_k], sd[d_k])
                store_disk.register_disk_layer(lid, g_k, u_k, d_k)

            self.assertGreater(store_cpu.host_weight_bytes(), 0)
            self.assertEqual(store_disk.host_weight_bytes(), 0)

            for lid in (1, 2):
                g_c, u_c, d_c = store_cpu.load_layer_to_device(lid, "cpu", torch.float32)
                g_d, u_d, d_d = store_disk.load_layer_to_device(lid, "cpu", torch.float32)
                torch.testing.assert_close(g_c, g_d)
                torch.testing.assert_close(u_c, u_d)
                torch.testing.assert_close(d_c, d_d)
                np.testing.assert_allclose(
                    store_cpu.get_down_col_norm_sq(lid),
                    store_disk.get_down_col_norm_sq(lid),
                    rtol=1e-5,
                    atol=1e-6,
                )

            # Disk mode MUST still retain strictly 0 bytes of full FFN tensors in CPU RAM
            self.assertEqual(store_disk.host_weight_bytes(), 0)
            self.assertGreater(store_disk.disk_read_bytes_total, 0)
            self.assertEqual(store_cpu.disk_read_bytes_total, 0)

            # 3. Single-file model.safetensors also resolves cleanly
            single_dir = root / "single"
            single_dir.mkdir()
            save_file(sd, str(single_dir / "model.safetensors"))
            single_idx = SafetensorsShardIndex(single_dir)
            self.assertEqual(len(single_idx), len(sd))


# ---------------------------------------------------------------------------
# Test Suite 3: DualEmptinessTorchModel (Qwen3, Qwen2, Llama) End-to-End
# ---------------------------------------------------------------------------


class TestDualEmptinessTorchModel(unittest.TestCase):
    def _assert_dense_parity(
        self,
        arch: TransformerArchConfig,
        offload_mode: str = "pinned_cpu",
        use_pretrained_disk: bool = False,
    ) -> None:
        sd = _make_synthetic_state_dict(arch, seed=2026)
        prompt = [1, 5, 12, 3, 27, 9, 14, 2, 18, 7, 21, 11]
        full_cfg_w = TorchWeightSparsityConfig(
            keep_ratio=1.0,
            policy="uniform",
            granularity=1,
            enable_output_scale=True,
            offload_mode=offload_mode,  # type: ignore[arg-type]
        )
        full_cfg_kv = TorchKVSparsityConfig(mode="full")

        if use_pretrained_disk:
            with tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                _save_sharded_checkpoint(root, arch, sd)
                model = DualEmptinessTorchModel.from_pretrained(
                    root,
                    device="cpu",
                    dtype=torch.float32,
                    offload_mode=offload_mode,  # type: ignore[arg-type]
                    protect_first=1,
                    protect_last=1,
                    weight_cfg=full_cfg_w,
                    kv_cfg=full_cfg_kv,
                )
                self._check_parity_against_ref(model, arch, sd, prompt)
        else:
            model = DualEmptinessTorchModel.from_state_dict(
                arch,
                sd,
                device="cpu",
                dtype=torch.float32,
                offload_mode=offload_mode,  # type: ignore[arg-type]
                protect_first=1,
                protect_last=1,
                weight_cfg=full_cfg_w,
                kv_cfg=full_cfg_kv,
            )
            self._check_parity_against_ref(model, arch, sd, prompt)

    def _check_parity_against_ref(
        self,
        model: DualEmptinessTorchModel,
        arch: TransformerArchConfig,
        sd: dict[str, torch.Tensor],
        prompt: list[int],
    ) -> None:
        # Cold start: streaming layers must have mlp=None (zero GPU FFN bloat)
        for lid in model.streaming_layer_ids:
            self.assertIsNone(model.layers[lid].mlp)

        last_logits, cache, tel = model.prefill(prompt)
        # Graveyard Law: prefill logits MUST strictly be [1, 1, V]
        self.assertEqual(tuple(last_logits.shape), (1, 1, arch.vocab_size))
        self.assertTrue(tel["used_dense_prefill"])

        ref_all = _naive_dense_forward_all_logits(arch, sd, prompt)
        diff_prefill = float((last_logits - ref_all[:, -1:, :]).abs().max().item())
        self.assertLess(
            diff_prefill,
            1e-4,
            f"Prefill dense parity failed for {arch.model_type}: max_abs_diff={diff_prefill}",
        )

        # Multi-step decode parity against full-sequence naive dense reference
        seq = list(prompt)
        next_tok = int(torch.argmax(last_logits[0, -1]).item())
        for step in range(4):
            seq.append(next_tok)
            step_logits = model.decode_step(next_tok, cache)
            self.assertEqual(tuple(step_logits.shape), (1, 1, arch.vocab_size))
            ref_step = _naive_dense_forward_all_logits(arch, sd, seq)[:, -1:, :]
            diff_step = float((step_logits - ref_step).abs().max().item())
            self.assertLess(
                diff_step,
                1e-4,
                f"Decode step {step} parity failed for {arch.model_type}: max_abs_diff={diff_step}",
            )
            next_tok = int(torch.argmax(step_logits[0, -1]).item())

    def test_qwen3_dense_parity_pinned_and_disk_safetensors(self) -> None:
        qwen3_arch = TransformerArchConfig(
            model_type="qwen3",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            qk_norm=True,
            attention_bias=False,
            tie_word_embeddings=True,
        )
        self._assert_dense_parity(qwen3_arch, offload_mode="pinned_cpu")
        self._assert_dense_parity(
            qwen3_arch, offload_mode="disk_safetensors", use_pretrained_disk=True
        )

    def test_qwen2_attention_bias_dense_parity(self) -> None:
        qwen2_arch = TransformerArchConfig(
            model_type="qwen2",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            qk_norm=False,
            attention_bias=True,
            tie_word_embeddings=False,
        )
        self._assert_dense_parity(qwen2_arch, offload_mode="pinned_cpu")

    def test_llama3_rope_scaling_dense_parity(self) -> None:
        llama_arch = TransformerArchConfig.from_dict(
            {
                "model_type": "llama",
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "rope_theta": 500000.0,
                "rope_scaling": {
                    "rope_type": "llama3",
                    "factor": 8.0,
                    "low_freq_factor": 1.0,
                    "high_freq_factor": 4.0,
                    "original_max_position_embeddings": 8192,
                },
            }
        )
        self.assertFalse(llama_arch.qk_norm)
        self.assertFalse(llama_arch.attention_bias)
        self._assert_dense_parity(llama_arch, offload_mode="pinned_cpu")

    def test_physical_weight_reduction_alpha_and_block_granularity(self) -> None:
        arch = TransformerArchConfig(
            model_type="qwen3",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=128,
            num_hidden_layers=5,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            qk_norm=True,
            attention_bias=False,
        )
        sd = _make_synthetic_state_dict(arch, seed=33)
        prompt = list(range(1, 33))

        for gran in (1, 8):
            w_full = TorchWeightSparsityConfig(
                keep_ratio=1.0, policy="uniform", granularity=gran
            )
            w_half = TorchWeightSparsityConfig(
                keep_ratio=0.5, policy="uniform", granularity=gran, enable_output_scale=True
            )
            kv_full = TorchKVSparsityConfig(mode="full")

            m_full = DualEmptinessTorchModel.from_state_dict(
                arch, sd, device="cpu", dtype=torch.float32, protect_first=1, protect_last=1
            )
            m_half = DualEmptinessTorchModel.from_state_dict(
                arch, sd, device="cpu", dtype=torch.float32, protect_first=1, protect_last=1
            )
            m_full.prefill(prompt, weight_cfg=w_full, kv_cfg=kv_full)
            _, _, tel_half = m_half.prefill(prompt, weight_cfg=w_half, kv_cfg=kv_full)

            full_mlp_bytes = m_full.streaming_resident_mlp_bytes()
            half_mlp_bytes = m_half.streaming_resident_mlp_bytes()
            self.assertEqual(
                half_mlp_bytes * 2,
                full_mlp_bytes,
                f"Expected exact 50% physical streaming MLP cut for gran={gran}",
            )
            self.assertLess(m_half.cold_weight_bytes, m_full.resident_weight_bytes())
            for lid in m_half.streaming_layer_ids:
                mlp = m_half.layers[lid].mlp
                self.assertIsInstance(mlp, ResidentSparseMLPTorch)
                self.assertEqual(mlp.kept_channels, 64)
                self.assertGreaterEqual(mlp.output_scale, w_half.min_alpha)
                self.assertLessEqual(mlp.output_scale, w_half.max_alpha)
            self.assertTrue(math.isfinite(tel_half["mean_alpha"]))

    def test_dual_emptiness_and_multiturn_session_graveyard_rules(self) -> None:
        arch = TransformerArchConfig(
            model_type="qwen3",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=5,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            qk_norm=True,
            attention_bias=False,
        )
        sd = _make_synthetic_state_dict(arch, seed=99)
        w_cfg = TorchWeightSparsityConfig(
            keep_ratio=0.50,
            policy="progressive",
            granularity=1,
            dense_turn_token_threshold=64,
            multiturn_prev_decay=0.75,
            prefill_chunk_size=32,
        )
        kv_cfg = TorchKVSparsityConfig(
            mode="post_prefill",
            policy="pyramid",
            keep_ratio=0.25,
            budget=None,
            sink_size=4,
            recent_size=8,
            obs_window=8,
            chunk_obs_window=16,
            pool_kernel=3,
            min_budget=20,
        )
        model = DualEmptinessTorchModel.from_state_dict(
            arch,
            sd,
            device="cpu",
            dtype=torch.float32,
            protect_first=1,
            protect_last=1,
            weight_cfg=w_cfg,
            kv_cfg=kv_cfg,
        )

        # Verify prefill logits shape [1, 1, V] for L=128
        logits_128, cache_128, tel_128 = model.prefill([i % 63 + 1 for i in range(128)])
        self.assertEqual(tuple(logits_128.shape), (1, 1, arch.vocab_size))
        self.assertTrue(torch.isfinite(logits_128).all())
        self.assertEqual(cache_128[0].offset, 128)
        self.assertLess(cache_128[0].size(), 128)
        self.assertGreater(cache_128[0].size(), cache_128[-1].size())  # PyramidKV
        self.assertLess(cache_nbytes(cache_128), cache_peak_nbytes(cache_128))
        self.assertGreater(tel_128["transfer_bytes"], 0)

        # MultiTurnTorchSession:
        #   Turn 1: cold prefill (96 tokens) -> Dense Streaming Prefill
        #   Turn 2: short follow-up (16 < 64 tokens) -> Resident MLP, 0 transfer!
        #   Turn 3: long new-knowledge turn (80 >= 64 tokens) -> Dense Streaming Prefill + score merge!
        session = MultiTurnTorchSession(
            model,
            weight_cfg=w_cfg,
            kv_cfg=TorchKVSparsityConfig(
                mode="post_prefill",
                policy="pyramid",
                budget=48,
                keep_ratio=None,
                sink_size=4,
                recent_size=8,
                obs_window=8,
                chunk_obs_window=16,
                pool_kernel=3,
                min_budget=20,
            ),
        )

        t1 = session.step_tokens([i % 60 + 1 for i in range(96)], max_tokens=6)
        self.assertTrue(t1["telemetry"]["used_dense_prefill"])
        self.assertGreater(t1["telemetry"]["transfer_bytes"], 0)
        self.assertEqual(len(t1["token_ids"]), 6)
        self.assertEqual(session.cache[0].offset, 96 + t1["telemetry"]["decode_steps"])

        # Turn 2: Short (<64 tokens) -> MUST NOT trigger host transfer!
        t2 = session.step_tokens([3, 7, 11, 15, 19, 23, 27, 31, 35, 39], max_tokens=5)
        self.assertFalse(t2["telemetry"]["used_dense_prefill"])
        self.assertEqual(t2["telemetry"]["transfer_bytes"], 0)
        self.assertEqual(len(t2["token_ids"]), 5)

        prev_scores_l1 = model.layers[1].mlp.resident_scores.copy()

        # Turn 3: Substantial (>=64 tokens) -> MUST trigger 100% Dense Streaming Prefill!
        t3 = session.step_tokens([((i * 7) % 60) + 1 for i in range(80)], max_tokens=5)
        self.assertTrue(t3["telemetry"]["used_dense_prefill"])
        self.assertGreater(t3["telemetry"]["transfer_bytes"], 0)
        self.assertEqual(len(t3["token_ids"]), 5)
        new_scores_l1 = model.layers[1].mlp.resident_scores
        self.assertEqual(new_scores_l1.shape, prev_scores_l1.shape)
        # Merged scores must preserve at least 0.75 * normalized prev_scores elementwise
        prev_norm = prev_scores_l1 / np.mean(prev_scores_l1)
        self.assertTrue(
            np.all(new_scores_l1 + 1e-5 >= 0.75 * prev_norm),
            "Multi-turn merged scores violated max(new_norm, 0.75 * prev_norm) invariant",
        )

    def test_markdown_report_renderer(self) -> None:
        sample_report = {
            "meta": {
                "model": "Qwen/Qwen3-32B",
                "timestamp": "20261225T000000Z",
                "device": "cuda:0",
                "dtype": "torch.bfloat16",
                "offload_mode": "pinned_cpu",
                "weight_keep": 0.55,
                "kv_keep": 0.20,
                "kv_mode": "post_prefill",
                "protect_first": 4,
                "protect_last": 1,
            },
            "suites": {
                "memory": {
                    "cold_weight_gb": 12.1,
                    "cold_device_gb": 12.2,
                    "resident_weight_gb": 36.4,
                    "post_prefill_device_gb": 37.0,
                    "peak_device_gb": 39.2,
                    "kv_mb": 128.0,
                    "peak_kv_mb": 512.0,
                    "host_store_weight_gb": 48.0,
                    "host_rss_gb": 50.1,
                    "transfer_mb": 49152.0,
                    "transfer_ms": 1800.0,
                    "disk_read_mb": 0.0,
                    "disk_read_ms": 0.0,
                    "prefill_tok_s": 850.0,
                    "decode_tok_s": 42.5,
                    "mean_alpha": 1.08,
                },
                "icl": {
                    "matched_facts": 43,
                    "total_facts": 44,
                    "fact_recall": 43 / 44,
                    "exact_pass_count": 13,
                    "num_questions": 14,
                    "exact_pass_rate": 13 / 14,
                    "degenerate_loops": 0,
                },
            },
        }
        md = render_markdown_report(sample_report)
        self.assertIn("Qwen/Qwen3-32B", md)
        self.assertIn("1. Memory, I/O & Speed", md)
        self.assertIn("2. Fictional ICL Blind Test", md)

    def test_seed_oss_arch_config_and_forward(self) -> None:
        arch = TransformerArchConfig.from_dict(
            {
                "model_type": "seed_oss",
                "vocab_size": 128,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "attention_bias": True,
                "attention_out_bias": False,
                "rms_norm_eps": 1e-6,
            }
        )
        self.assertEqual(arch.model_type, "seed_oss")
        self.assertTrue(arch.attention_bias)
        self.assertFalse(arch.o_proj_bias)
        self.assertFalse(arch.qk_norm)
        sd = _make_synthetic_state_dict(arch, seed=77)
        model = DualEmptinessTorchModel.from_state_dict(
            arch,
            state_dict=sd,
            device="cpu",
            dtype=torch.float32,
            offload_mode="pinned_cpu",
            protect_first=1,
            protect_last=1,
        )
        out = model.generate([1, 5, 9, 12], max_tokens=4)
        self.assertEqual(len(out["token_ids"]), 4)
        self.assertEqual(out["telemetry"]["final_logical_offset"], 7)

    def test_host_expert_store_staging_buffer_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shard_path = Path(tmp) / "model.safetensors"
            save_file(
                {
                    "model.layers.0.mlp.gate_proj.weight": torch.randn(16, 8),
                    "model.layers.0.mlp.up_proj.weight": torch.randn(16, 8),
                    "model.layers.0.mlp.down_proj.weight": torch.randn(8, 16),
                },
                str(shard_path),
            )
            idx = SafetensorsShardIndex(tmp)
            store = HostExpertStore(
                offload_mode="disk_safetensors",
                shard_index=idx,
                enable_pinned_staging=True,
            )
            store.register_disk_layer(
                0,
                "model.layers.0.mlp.gate_proj.weight",
                "model.layers.0.mlp.up_proj.weight",
                "model.layers.0.mlp.down_proj.weight",
            )
            g, u, d = store._ensure_staging_buffers(
                (16, 8), (16, 8), (8, 16), torch.float32, pin_memory=False
            )
            self.assertIs(
                store._ensure_staging_buffers(
                    (16, 8), (16, 8), (8, 16), torch.float32, pin_memory=False
                )[0],
                g,
            )
            self.assertEqual(store.staging_buffer_bytes(), (16 * 8 * 3) * 4)
            self.assertEqual(store.host_weight_bytes(), 0)
            stats = store.io_stats()
            self.assertIn("pinned_staging_bytes", stats)
            self.assertIn("staging_copy_ms_total", stats)
            self.assertTrue(stats["staging_enabled"])
            store.release_staging_buffers()
            self.assertEqual(store.staging_buffer_bytes(), 0)
            del u, d

    @unittest.skipUnless(
        os.environ.get("ILLMINED_TORCH_SMOKE_MODEL"),
        "Set ILLMINED_TORCH_SMOKE_MODEL (e.g. Qwen/Qwen3-1.7B) to run live HF checkpoint smoke test.",
    )
    def test_live_hf_checkpoint_smoke(self) -> None:
        from transformers import AutoTokenizer

        model_id = os.environ["ILLMINED_TORCH_SMOKE_MODEL"]
        offload = os.environ.get("ILLMINED_TORCH_OFFLOAD", "pinned_cpu")
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = DualEmptinessTorchModel.from_pretrained(
            model_id,
            device="auto",
            dtype="auto",
            offload_mode=offload,  # type: ignore[arg-type]
            protect_first=2,
            protect_last=1,
            weight_cfg=TorchWeightSparsityConfig(keep_ratio=0.55, offload_mode=offload),  # type: ignore[arg-type]
            kv_cfg=TorchKVSparsityConfig(mode="post_prefill", keep_ratio=0.25),
            local_files_only=True,
        )
        prompt_ids = tokenizer.encode("Explain what a star is in one short sentence:")
        out = model.generate(prompt_ids, max_tokens=24)
        self.assertGreater(len(out["token_ids"]), 0)
        text = tokenizer.decode(out["token_ids"], skip_special_tokens=True)
        self.assertTrue(len(text.strip()) > 0)


if __name__ == "__main__":
    unittest.main()

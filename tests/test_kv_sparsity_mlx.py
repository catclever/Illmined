"""Live Metal GPU integration tests for Dynamic KV Cache Sparsity (`kv_sparsity`).

Automatically skipped in non-Metal / sandboxed environments via a subprocess
Metal probe (so discovering this module never leaks ``mlx`` into ``sys.modules``).

Run on host Apple Silicon Metal GPU:
    .venv/bin/python -m unittest discover -s tests -p "test_kv_sparsity_mlx.py" -v
"""

from __future__ import annotations

import gc
import subprocess
import sys
import unittest

import numpy as np

from kv_sparsity import (
    KVSparsityConfig,
    MultiTurnSparseSession,
    SafeRotatingKVCache,
    SparseKVCache,
    cache_nbytes,
    compute_gqa_obs_scores_mlx,
    compute_gqa_obs_scores_np,
    generate_with_sparse_kv,
    make_sparse_cache,
    prefill_and_evict,
    select_keep_indices_mlx,
    select_keep_indices_np,
)
from kv_sparsity.eval_long_context import (
    build_needle_haystack_prompt,
    encode_corpus_tokens_chunked,
    get_fictional_cases_by_id,
    load_haystack_corpus,
)
from self_speculative.engine import load_qwen3_for_speculative
from structural_pruning.eval.fictional_icl import score_fictional_answer


def _has_metal_device() -> bool:
    """Return True iff an active MLX Metal GPU device is usable."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", "import mlx.core as mx; mx.eval(mx.zeros((1,)))"],
            capture_output=True,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


@unittest.skipUnless(_has_metal_device(), "Requires Metal GPU (skipped in sandbox)")
class TestKVSparsityKernelsAndCachesMLX(unittest.TestCase):
    def test_mlx_scoring_and_selection_matches_numpy_reference(self) -> None:
        import mlx.core as mx

        rng = np.random.default_rng(1234)
        B, H_q, H_kv, W_obs, L_prefix, D = 1, 16, 4, 12, 160, 32
        recent_size = 32
        total_len = L_prefix + recent_size
        budget = 64
        scale = D ** -0.5

        q_np = rng.standard_normal((B, H_q, W_obs, D)).astype(np.float32)
        k_np = rng.standard_normal((B, H_kv, L_prefix, D)).astype(np.float32)
        ema_np = rng.random((B, H_kv, total_len)).astype(np.float32) * 0.05

        sc_np = compute_gqa_obs_scores_np(q_np, k_np, scale, pool_kernel=1, obs_agg="mean")
        sc_mx = compute_gqa_obs_scores_mlx(
            mx.array(q_np), mx.array(k_np), scale, pool_kernel=1, obs_agg="mean"
        )
        mx.eval(sc_mx)
        np.testing.assert_allclose(np.array(sc_mx), sc_np, atol=1e-5, rtol=1e-5)

        idx_np, kept_np = select_keep_indices_np(
            sc_np,
            total_len=total_len,
            budget=budget,
            sink_size=4,
            recent_size=recent_size,
            pool_kernel=5,
            pool_mode="avg",
            ema_scores=ema_np,
            ema_alpha=0.5,
        )
        idx_mx, kept_mx = select_keep_indices_mlx(
            sc_mx,
            total_len=total_len,
            budget=budget,
            sink_size=4,
            recent_size=recent_size,
            pool_kernel=5,
            pool_mode="avg",
            ema_scores=mx.array(ema_np),
            ema_alpha=0.5,
        )
        mx.eval(idx_mx, kept_mx)
        np.testing.assert_array_equal(np.array(idx_mx), idx_np)
        np.testing.assert_allclose(np.array(kept_mx), kept_np, atol=1e-5, rtol=1e-5)

    def test_safe_rotating_kv_cache_equivalence_and_bit_exact_trim_mlx(self) -> None:
        import mlx.core as mx
        from mlx_lm.models.cache import RotatingKVCache

        rng = np.random.default_rng(99)
        max_size = 32
        dim = 16
        ref = RotatingKVCache(max_size=max_size, keep=0)
        safe = SafeRotatingKVCache(max_size=max_size, keep=0, max_rollback=16, step=16)

        # 1. Normal stream crossing max_size (no trim): verify exact equivalence vs RotatingKVCache
        for step_len in (20, 20, 1, 1, 5, 1, 1, 1, 4, 1):
            k_arr = mx.array(rng.standard_normal((1, 2, step_len, dim)).astype(np.float32))
            v_arr = mx.array(rng.standard_normal((1, 2, step_len, dim)).astype(np.float32))
            ref_mask = ref.make_mask(step_len, window_size=max_size)
            safe_mask = safe.make_mask(step_len, window_size=max_size)
            ref_k, ref_v = ref.update_and_fetch(k_arr, v_arr)
            safe_k, safe_v = safe.update_and_fetch(k_arr, v_arr)
            mx.eval(ref_k, ref_v, safe_k, safe_v)
            self.assertEqual(safe.offset, ref.offset)
            self.assertEqual(safe_k.shape, ref_k.shape)
            # For N=1, RotatingKVCache returns ring-ordered keys while SafeRotatingKVCache
            # returns temporal-ordered keys (identical set of vectors, so sum/SDPA matches!).
            q = mx.array(rng.standard_normal((1, 4, step_len, dim)).astype(np.float32))
            out_ref = mx.fast.scaled_dot_product_attention(
                q, ref_k, ref_v, scale=dim**-0.5, mask=ref_mask
            )
            out_safe = mx.fast.scaled_dot_product_attention(
                q, safe_k, safe_v, scale=dim**-0.5, mask=safe_mask
            )
            mx.eval(out_ref, out_safe)
            np.testing.assert_allclose(np.array(out_safe), np.array(out_ref), atol=1e-4)

        # 2. Speculative verify + trim(3) well past max_size: must match clean committed path 100%!
        safe_spec = SafeRotatingKVCache(max_size=max_size, keep=0, max_rollback=16, step=16)
        safe_clean = SafeRotatingKVCache(max_size=max_size, keep=0, max_rollback=16, step=16)

        # Prefill 60 tokens (> max_size=32)
        k_pre = mx.array(rng.standard_normal((1, 2, 60, dim)).astype(np.float32))
        v_pre = mx.array(rng.standard_normal((1, 2, 60, dim)).astype(np.float32))
        safe_spec.update_and_fetch(k_pre, v_pre)
        safe_clean.update_and_fetch(k_pre, v_pre)

        # Verify 5 tokens (2 accepted + 3 poisoned drafts), trim 3
        k_acc = mx.array(rng.standard_normal((1, 2, 2, dim)).astype(np.float32))
        v_acc = mx.array(rng.standard_normal((1, 2, 2, dim)).astype(np.float32))
        k_bad = mx.full((1, 2, 3, dim), 999.0, dtype=mx.float32)
        v_bad = mx.full((1, 2, 3, dim), -999.0, dtype=mx.float32)

        safe_spec.update_and_fetch(mx.concatenate([k_acc, k_bad], axis=2), mx.concatenate([v_acc, v_bad], axis=2))
        safe_spec.trim(3)
        safe_clean.update_and_fetch(k_acc, v_acc)

        # Next L=1 step must produce identical K, V, and SDPA output!
        k_next = mx.array(rng.standard_normal((1, 2, 1, dim)).astype(np.float32))
        v_next = mx.array(rng.standard_normal((1, 2, 1, dim)).astype(np.float32))
        ks, vs = safe_spec.update_and_fetch(k_next, v_next)
        kc, vc = safe_clean.update_and_fetch(k_next, v_next)
        mx.eval(ks, vs, kc, vc)
        np.testing.assert_allclose(np.array(ks), np.array(kc), atol=1e-6)
        np.testing.assert_allclose(np.array(vs), np.array(vc), atol=1e-6)


@unittest.skipUnless(_has_metal_device(), "Requires Metal GPU (skipped in sandbox)")
class TestKVSparsityQwen3MLX(unittest.TestCase):
    model = None
    tokenizer = None
    corpus_text: str = ""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model, cls.tokenizer, _ = load_qwen3_for_speculative(
            "Qwen/Qwen3-1.7B",
            quantize_bits=4,
            group_size=64,
        )
        cls.corpus_text = load_haystack_corpus()

    def test_eviction_reduces_kv_nbytes_and_active_uma_memory_preserving_rope(self) -> None:
        import mlx.core as mx

        assert self.model is not None and self.tokenizer is not None
        corpus_tokens = encode_corpus_tokens_chunked(
            self.tokenizer, self.corpus_text, max_tokens_needed=4096
        )
        case = get_fictional_cases_by_id(["zeta_crystal_plague"])[0]
        q_item = case["questions"][0]
        prompt_ids, _ = build_needle_haystack_prompt(
            self.tokenizer,
            corpus_tokens,
            case=case,
            question_item=q_item,
            target_total_tokens=2048,
            depth=0.30,
        )

        # Baseline full KV prefill
        gc.collect()
        mx.clear_cache()
        cfg_full = KVSparsityConfig(mode="full", chunk_size=1024)
        full_cache = make_sparse_cache(self.model, cfg_full)
        full_logits, full_tel = prefill_and_evict(self.model, prompt_ids, full_cache, cfg_full)
        self.assertEqual(int(full_logits.shape[1]), 1)
        full_kv = full_tel["post_evict_kv_bytes"]
        full_active = full_tel["post_evict_active_mem_bytes"]
        del full_logits, full_cache
        gc.collect()
        mx.clear_cache()

        # Mode 1 PyramidKV at 25% budget
        cfg_sparse = KVSparsityConfig(
            mode="post_prefill",
            policy="pyramid",
            keep_ratio=0.25,
            chunk_size=1024,
        )
        sparse_cache = make_sparse_cache(self.model, cfg_sparse)
        sp_logits, sp_tel = prefill_and_evict(self.model, prompt_ids, sparse_cache, cfg_sparse)
        self.assertEqual(int(sp_logits.shape[1]), 1)

        # 1. Logical rope_offset MUST still equal exact prompt length!
        self.assertEqual(sparse_cache[0].offset, len(prompt_ids))
        # 2. Physical KV bytes & UMA active memory MUST genuinely drop!
        self.assertLess(
            sp_tel["post_evict_kv_bytes"],
            full_kv * 0.40,
            msg=(
                f"Expected KV bytes drop >60%: full={full_kv / 1e6:.1f} MB, "
                f"sparse={sp_tel['post_evict_kv_bytes'] / 1e6:.1f} MB"
            ),
        )
        self.assertLess(
            sp_tel["post_evict_active_mem_bytes"],
            full_active,
            msg=(
                f"Expected UMA active memory drop: full={full_active / 1e6:.1f} MB, "
                f"sparse={sp_tel['post_evict_active_mem_bytes'] / 1e6:.1f} MB "
                f"(KV: {full_kv / 1e6:.1f} -> {sp_tel['post_evict_kv_bytes'] / 1e6:.1f} MB)"
            ),
        )
        # 3. PyramidKV shallow layer L0 must hold strictly more tokens than deepest layer!
        self.assertGreater(sparse_cache[0].size(), sparse_cache[-1].size())

        del sp_logits, sparse_cache
        gc.collect()
        mx.clear_cache()

        # 4. End-to-end fictional needle recall + PLD composability on Mode 1 & Mode 2
        cfg_pld = KVSparsityConfig(
            mode="post_prefill",
            policy="pyramid",
            keep_ratio=0.30,
            chunk_size=1024,
            enable_pld=True,
        )
        stats_pld = generate_with_sparse_kv(
            self.model, self.tokenizer, prompt_ids, cfg_pld, max_tokens=96
        )
        grade = score_fictional_answer(stats_pld.text, q_item["required_fact_groups"])
        self.assertGreaterEqual(
            grade["fact_recall"],
            0.5,
            msg=f"Expected fictional recall >= 0.5 on 2K NIAH, got {grade}",
        )

        # 5. Multi-turn sparse session smoke test
        session = MultiTurnSparseSession(
            self.model,
            self.tokenizer,
            KVSparsityConfig(mode="post_prefill", policy="pyramid", budget=512, chunk_size=512),
            system_prompt="You are a concise assistant.",
        )
        try:
            r1 = session.step(f"记住这段材料：{case['passage']}\n回复收到即可。", max_tokens=20)
            r2 = session.step("背景资料：" + self.corpus_text[:2500] + "\n用一句话总结。", max_tokens=32)
            r3 = session.step(q_item["question"], max_tokens=64)
            self.assertGreater(r3["logical_tokens"], r2["logical_tokens"])
            self.assertGreater(r2["logical_tokens"], r1["logical_tokens"])
            self.assertLessEqual(r3["physical_kv_tokens"], 600.0)
        finally:
            session.close()


if __name__ == "__main__":
    unittest.main()

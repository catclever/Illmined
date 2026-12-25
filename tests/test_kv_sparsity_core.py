"""Pure-CPU unit tests for Dynamic KV Cache Sparsity (`kv_sparsity`) core.

Zero Metal / MLX dependency — runs 100% inside sandboxed CPU environments.

Covers:
  - Strict lazy-import purity (no mlx / mlx_lm loaded when importing kv_sparsity
    or self_speculative.engine_dynamic_kv_cache_sparsity)
  - PyramidKV & Uniform layer budget allocation (sum conservation, monotonicity,
    min_budget & max_budget guards, ratio-based budgets)
  - GQA observation-window scoring (float32 softmax, grouping, 1D span pooling)
  - Per-KV-head chronological Top-K selection (BOS sink pinning, recent window
    pinning, strict ascending sort, EMA carry-over, no-op path)
  - SafeRotatingKVCache core state machine (bit-exact equivalence to sliding
    window oracle, O(1) memory cap, 100-cycle PLD verify+trim stress across
    pre-full, boundary, and post-full offsets with keep=0 and keep=4)
  - SparseKVCache core state machine (rope_offset vs _physical_len decoupling,
    make_mask semantics, eviction memory reduction, PLD trim(n) rollback)
  - Prefill chunk planner, haystack needle depth insertion, fictional recall
    scoring, multi-turn script builder, and Markdown report rendering
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from kv_sparsity import (
    KVSparsityConfig,
    SafeRotatingBufferStateNP,
    SparseKVBufferNP,
    budgets_from_ratio_np,
    compute_gqa_obs_scores_np,
    compute_layer_budgets_np,
    create_causal_mask_np,
    plan_prefill_chunks,
    pool_1d_np,
    resolve_layer_budgets,
    safe_rotating_mask_spec,
    select_keep_indices_np,
    sparse_kv_mask_spec,
)
from kv_sparsity.engine import longest_common_prefix_len
from kv_sparsity.scoring import (
    blend_historical_scores_np,
    compute_gqa_causal_chunk_scores_np,
    normalize_salience_scores_np,
    sample_chunk_obs_indices_np,
)
from kv_sparsity.eval_long_context import (
    DEFAULT_DEPTHS,
    DEFAULT_NIAH_CASE_IDS,
    build_arg_parser,
    build_multiturn_stress_script,
    encode_corpus_tokens_chunked,
    get_fictional_cases_by_id,
    insert_needle_at_depth_tokens,
    load_haystack_corpus,
    render_eval_markdown,
    summarize_niah_results_np,
)
from structural_pruning.eval.fictional_icl import score_fictional_answer


class TestLazyImportPurity(unittest.TestCase):
    def test_importing_kv_sparsity_does_not_import_mlx(self) -> None:
        code = (
            "import sys\n"
            "import kv_sparsity\n"
            "import kv_sparsity.scoring\n"
            "import kv_sparsity.cache\n"
            "import kv_sparsity.engine\n"
            "import kv_sparsity.eval_long_context\n"
            "import self_speculative.engine\n"
            "loaded = [m for m in sys.modules if m == 'mlx' or m.startswith('mlx.') "
            "or m == 'mlx_lm' or m.startswith('mlx_lm.')]\n"
            "assert not loaded, f'Unexpected MLX imports: {loaded}'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"Lazy-import purity check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}",
        )


class TestLayerBudgetAllocation(unittest.TestCase):
    def test_uniform_and_pyramid_sum_conservation_and_monotonicity(self) -> None:
        for num_layers in (1, 4, 28, 36, 42):
            for mean_budget in (256, 513, 1024, 2048):
                u = compute_layer_budgets_np(num_layers, mean_budget, policy="uniform")
                self.assertEqual(len(u), num_layers)
                self.assertEqual(sum(u), num_layers * mean_budget)
                self.assertTrue(all(x == mean_budget for x in u))

                p = compute_layer_budgets_np(
                    num_layers,
                    mean_budget,
                    policy="pyramid",
                    pyramid_beta=20.0,
                    min_budget=128,
                    sink_size=4,
                    recent_size=64,
                )
                self.assertEqual(len(p), num_layers)
                self.assertEqual(sum(p), num_layers * mean_budget)
                self.assertGreaterEqual(min(p), 128)
                # Monotonically non-increasing from shallowest to deepest
                for i in range(num_layers - 1):
                    self.assertGreaterEqual(p[i], p[i + 1])
                if num_layers > 1:
                    self.assertGreater(p[0], p[-1])

    def test_pyramid_beta_20_spread_matches_design_spec(self) -> None:
        # At beta=20.0, shallow layer L0 is ~1.4x mean and deep layer L35 is ~0.6x mean
        p = compute_layer_budgets_np(36, 1000, policy="pyramid", pyramid_beta=20.0)
        self.assertEqual(sum(p), 36_000)
        self.assertAlmostEqual(p[0] / 1000.0, 1.4, delta=0.02)
        self.assertAlmostEqual(p[-1] / 1000.0, 0.6, delta=0.02)

    def test_budgets_from_ratio_and_guards(self) -> None:
        # High keep_ratio=0.90 must never exceed seq_len on L0 while conserving total sum
        b_high = budgets_from_ratio_np(36, 1000, 0.90, policy="pyramid")
        self.assertEqual(sum(b_high), 36 * 900)
        self.assertLessEqual(max(b_high), 1000)
        self.assertGreaterEqual(min(b_high), 128)

        # Short seq_len <= min_budget returns [seq_len] * num_layers (no-op)
        b_short = budgets_from_ratio_np(12, 100, 0.25, min_budget=128)
        self.assertEqual(b_short, [100] * 12)

        # Invalid mean_budget below floor raises ValueError
        with self.assertRaises(ValueError):
            compute_layer_budgets_np(8, 50, min_budget=128, sink_size=4, recent_size=64)
        with self.assertRaises(ValueError):
            compute_layer_budgets_np(8, 68, min_budget=32, sink_size=4, recent_size=64)
        with self.assertRaises(ValueError):
            compute_layer_budgets_np(8, 256, policy="invalid")  # type: ignore[arg-type]


class TestGQAObservationScoringAndPooling(unittest.TestCase):
    def test_gqa_grouping_and_softmax_normalization(self) -> None:
        rng = np.random.default_rng(42)
        B, H_q, H_kv, W_obs, L_prefix, D = 2, 16, 4, 8, 64, 32
        q_obs = rng.standard_normal((B, H_q, W_obs, D)).astype(np.float32)
        k_prefix = rng.standard_normal((B, H_kv, L_prefix, D)).astype(np.float32)
        scale = D ** -0.5

        scores_mean = compute_gqa_obs_scores_np(
            q_obs, k_prefix, scale, pool_kernel=1, obs_agg="mean"
        )
        self.assertEqual(scores_mean.shape, (B, H_kv, L_prefix))
        self.assertEqual(scores_mean.dtype, np.float32)
        # Since each (n_rep, W_obs) row is a softmax distribution summing to 1,
        # the mean across (n_rep, W_obs) must sum to 1.0 along L_prefix!
        np.testing.assert_allclose(
            scores_mean.sum(axis=-1), np.ones((B, H_kv), dtype=np.float32), atol=1e-5
        )

        # Verify against manual per-group reference calculation
        n_rep = H_q // H_kv
        for b in range(B):
            for h in range(H_kv):
                q_g = q_obs[b, h * n_rep : (h + 1) * n_rep]  # [n_rep, W_obs, D]
                k_h = k_prefix[b, h]  # [L_prefix, D]
                logits = np.einsum("gwd,kd->gwk", q_g, k_h) * scale
                logits -= logits.max(axis=-1, keepdims=True)
                probs = np.exp(logits)
                probs /= probs.sum(axis=-1, keepdims=True)
                ref = probs.mean(axis=(0, 1))
                np.testing.assert_allclose(scores_mean[b, h], ref, atol=1e-5)

        # Also test Gemma-4 style H_kv=1 (MQA: n_rep=8)
        q_mqa = rng.standard_normal((1, 8, 4, 16)).astype(np.float32)
        k_mqa = rng.standard_normal((1, 1, 32, 16)).astype(np.float32)
        sc_mqa = compute_gqa_obs_scores_np(q_mqa, k_mqa, scale=1.0, pool_kernel=1)
        self.assertEqual(sc_mqa.shape, (1, 1, 32))
        np.testing.assert_allclose(sc_mqa.sum(axis=-1), [[1.0]], atol=1e-5)

    def test_1d_pooling_preserves_multi_token_entity_spans(self) -> None:
        # Construct a 1D score track with:
        #   - An isolated single-token spike of height 1.0 at index 10
        #   - A contiguous 4-token proper-noun entity span of height 0.6 at indices 30..33
        scores = np.zeros((1, 1, 50), dtype=np.float32)
        scores[0, 0, 10] = 1.0
        scores[0, 0, 30:34] = 0.6

        pooled_avg = pool_1d_np(scores, kernel_size=5, mode="avg")
        self.assertEqual(pooled_avg.shape, scores.shape)
        # Under avg pooling (k=5): isolated spike averages to 0.20,
        # while contiguous entity center averages to 4*0.6/5 = 0.48 > 0.20!
        self.assertGreater(float(pooled_avg[0, 0, 31]), float(pooled_avg[0, 0, 10]))
        self.assertAlmostEqual(float(pooled_avg[0, 0, 10]), 0.20, places=5)
        self.assertAlmostEqual(float(pooled_avg[0, 0, 31]), 0.48, places=5)

        pooled_max = pool_1d_np(scores, kernel_size=5, mode="max")
        self.assertAlmostEqual(float(pooled_max[0, 0, 30]), 0.6, places=5)
        self.assertAlmostEqual(float(pooled_max[0, 0, 12]), 1.0, places=5)


class TestSelectKeepIndices(unittest.TestCase):
    def test_bos_recent_pinning_per_head_selection_and_chronological_sort(self) -> None:
        B, H_kv, total_len = 1, 4, 120
        sink_size, recent_size, budget = 4, 20, 34  # k_heavy = 10
        prefix_len = total_len - recent_size  # 100

        scores = np.full((B, H_kv, prefix_len), 1e-4, dtype=np.float32)
        # Deliberately set BOS sink scores to 0.0 -> MUST STILL BE PINNED!
        scores[:, :, :sink_size] = 0.0

        # Give each KV head a completely distinct set of 10 heavy-hitter positions
        expected_heavy = {
            0: list(range(10, 20)),
            1: list(range(30, 40)),
            2: list(range(50, 60)),
            3: list(range(80, 90)),
        }
        for h, idxs in expected_heavy.items():
            scores[0, h, idxs] = 5.0

        keep_idx, kept_sc = select_keep_indices_np(
            scores,
            total_len=total_len,
            budget=budget,
            sink_size=sink_size,
            recent_size=recent_size,
            pool_kernel=3,
            pool_mode="avg",
        )
        self.assertEqual(keep_idx.shape, (B, H_kv, budget))
        self.assertEqual(kept_sc.shape, (B, H_kv, budget))
        self.assertEqual(keep_idx.dtype, np.int32)
        self.assertEqual(kept_sc.dtype, np.float32)

        for h in range(H_kv):
            row = keep_idx[0, h].tolist()
            # 1. Strictly ascending chronological order
            self.assertTrue(all(row[i] < row[i + 1] for i in range(len(row) - 1)))
            # 2. BOS sinks pinned at [0, 1, 2, 3]
            self.assertEqual(row[:sink_size], [0, 1, 2, 3])
            # 3. Recent window pinned at [100..119]
            self.assertEqual(row[-recent_size:], list(range(100, 120)))
            # 4. Each head independently picked its own heavy span
            self.assertEqual(row[sink_size : budget - recent_size], expected_heavy[h])

    def test_ema_carryover_preserves_early_facts_without_attenuating_new_tokens(self) -> None:
        B, H_kv, total_len = 1, 2, 60
        sink_size, recent_size, budget = 4, 10, 20  # k_heavy = 6
        prefix_len = total_len - recent_size  # 50

        # Previous EMA remembers strong early-turn facts at indices [10, 11, 12]
        # while indices [30..49] are newly arrived (prev_ema == 0.0).
        ema_prev = np.zeros((B, H_kv, total_len), dtype=np.float32)
        ema_prev[:, :, 10:13] = 2.0
        ema_prev[:, :, 4:30] = np.maximum(ema_prev[:, :, 4:30], 0.01)

        # Current distractor turn gives low score to [10, 11, 12], moderate score to new [35, 36, 37]
        cur_scores = np.full((B, H_kv, prefix_len), 0.02, dtype=np.float32)
        cur_scores[:, :, 35:38] = 0.8

        keep_idx, kept_sc = select_keep_indices_np(
            cur_scores,
            total_len=total_len,
            budget=budget,
            sink_size=sink_size,
            recent_size=recent_size,
            pool_kernel=1,
            ema_scores=ema_prev,
            ema_alpha=0.5,
            blend_mode="ema",
        )
        row = keep_idx[0, 0].tolist()
        # Early facts [10, 11, 12] have blended score 0.5*0.02 + 0.5*2.0 = 1.01 -> KEPT!
        for pos in (10, 11, 12):
            self.assertIn(pos, row)
        # Newly arrived [35, 36, 37] have prev_ema==0 so blended score stays full 0.8 (not 0.4) -> KEPT!
        for pos in (35, 36, 37):
            self.assertIn(pos, row)
        # Verify unattenuated kept_sc for new token 35
        idx35 = row.index(35)
        self.assertAlmostEqual(float(kept_sc[0, 0, idx35]), 0.8, places=5)

    def test_stride_sampled_causal_chunk_scoring_unbiased_and_catches_early_needle(self) -> None:
        # 1. Index sampling guarantees uniqueness, ascending order, and inclusion of chunk_len - 1.
        idx = sample_chunk_obs_indices_np(2048, 64)
        self.assertEqual(len(idx), 64)
        self.assertEqual(int(idx[0]), 0)
        self.assertEqual(int(idx[-1]), 2047)
        self.assertTrue(np.all(np.diff(idx) > 0))

        # 2. Zero positional length bias: on zero/uniform logits, every key from 0..L-1
        #    must score EXACTLY 1.0 regardless of distance from end of chunk!
        B, H_q, H_kv, L, D = 1, 8, 2, 256, 16
        q_zero = np.zeros((B, H_q, L, D), dtype=np.float32)
        k_zero = np.zeros((B, H_kv, L, D), dtype=np.float32)
        sc_flat = compute_gqa_causal_chunk_scores_np(
            q_zero, k_zero, scale=D**-0.5, chunk_start=0, num_obs=32
        )
        self.assertEqual(sc_flat.shape, (B, H_kv, L))
        np.testing.assert_allclose(sc_flat, np.ones((B, H_kv, L), dtype=np.float32), atol=1e-5)

        # 3. Depth-10% needle in Chunk 1: queries around pos 24..40 attend strongly to
        #    needle keys at pos 20..24, while trailing queries (pos 224..255) ignore it.
        #    Stride-sampled causal chunk scoring MUST detect pos 20..24 >> background!
        q_c = np.zeros((1, 4, L, D), dtype=np.float32)
        k_c = np.zeros((1, 1, L, D), dtype=np.float32)
        k_c[0, 0, 20:25, 0] = 6.0  # needle keys at ~10% depth
        q_c[0, :, 25:55, 0] = 6.0  # local queries right after needle attend to needle
        sc_chunk = compute_gqa_causal_chunk_scores_np(
            q_c, k_c, scale=1.0, chunk_start=0, num_obs=64
        )
        needle_mean = float(sc_chunk[0, 0, 20:25].mean())
        bg_mean = float(sc_chunk[0, 0, 100:180].mean())
        self.assertGreater(needle_mean, bg_mean * 3.0)

    def test_max_decay_scale_invariant_normalization_and_pre_budget_anchor_survival(self) -> None:
        # 1. Scale invariance across Turn 1 (L=100) vs Turn 10 (L=1000 with 900 old zeros)
        #    AND BOS sink immunity (huge BOS score 50.0 must NOT squash middle scores!).
        sc_turn1 = np.full((1, 1, 100), 1.0, dtype=np.float32)
        sc_turn1[0, 0, :4] = 50.0  # BOS sink mass
        sc_turn1[0, 0, 20:25] = 5.0  # Turn 1 factual anchor
        norm1 = normalize_salience_scores_np(sc_turn1, sink_size=4, norm_mode="active_mean")

        sc_turn10 = np.zeros((1, 1, 1000), dtype=np.float32)
        sc_turn10[0, 0, :4] = 50.0
        sc_turn10[0, 0, 904:1000] = 1.0  # Exact same 96 active tokens as Turn 1 (4..100)
        sc_turn10[0, 0, 920:925] = 5.0  # Turn 10 local anchor
        norm10 = normalize_salience_scores_np(sc_turn10, sink_size=4, norm_mode="active_mean")

        # Active-mean normalization gives IDENTICAL anchor & filler scale despite 10x length!
        self.assertAlmostEqual(float(norm1[0, 0, 22]), float(norm10[0, 0, 922]), places=4)
        self.assertAlmostEqual(float(norm1[0, 0, 50]), float(norm10[0, 0, 950]), places=4)

        # 2. Simulate pre-budget Turn 1 anchor recording followed by 8 distractor turns
        #    that push total_len past budget and trigger eviction under max_decay (0.90).
        cache = SparseKVBufferNP(step=32)
        rng = np.random.default_rng(11)
        B, H_kv, D = 1, 2, 8

        # Turn 1 (60 tokens <= budget 80): record pre-budget salience into cache.ema_scores
        k1 = rng.standard_normal((B, H_kv, 60, D)).astype(np.float32)
        v1 = rng.standard_normal((B, H_kv, 60, D)).astype(np.float32)
        cache.update_and_fetch(k1, v1)
        sc1 = np.full((B, H_kv, 60), 0.1, dtype=np.float32)
        sc1[:, :, :4] = 10.0  # BOS
        sc1[:, :, 12:17] = 1.0  # Turn 1 fictional anchors (10x background)
        cache.ema_scores = blend_historical_scores_np(
            sc1,
            total_len=60,
            sink_size=4,
            recent_size=0,
            ema_scores=cache.ema_scores,
            blend_mode="max_decay",
            hist_decay=0.90,
        )
        anchor_k_ref = k1[:, :, 12:17, :].copy()

        # Turns 2..9: 8 distractor turns of 16 tokens each pushing past budget=80
        budget = 80
        for _turn in range(8):
            k_d = rng.standard_normal((B, H_kv, 16, D)).astype(np.float32)
            v_d = rng.standard_normal((B, H_kv, 16, D)).astype(np.float32)
            cache.update_and_fetch(k_d, v_d)
            tot = cache.size()
            # Distractor turn attends ONLY to its own recent filler, giving near-zero to Turn 1!
            sc_d = np.full((B, H_kv, tot - 16), 0.001, dtype=np.float32)
            sc_d[:, :, :4] = 10.0
            sc_d[:, :, -16:] = 0.2
            if tot > budget:
                keep_idx, kept_sc = select_keep_indices_np(
                    sc_d,
                    total_len=tot,
                    budget=budget,
                    sink_size=4,
                    recent_size=16,
                    pool_kernel=3,
                    ema_scores=cache.ema_scores,
                    blend_mode="max_decay",
                    hist_decay=0.90,
                )
                cache.evict(keep_idx, kept_scores=kept_sc)
            else:
                cache.ema_scores = blend_historical_scores_np(
                    sc_d,
                    total_len=tot,
                    sink_size=4,
                    recent_size=16,
                    ema_scores=cache.ema_scores,
                    blend_mode="max_decay",
                    hist_decay=0.90,
                )

        # Verify ALL 5 Turn-1 factual anchor vectors SURVIVED 8 consecutive distractor evictions!
        assert cache.keys is not None
        for pos_i in range(5):
            diffs = np.linalg.norm(
                cache.keys[0, 0, : cache.size(), :] - anchor_k_ref[0, 0, pos_i : pos_i + 1, :],
                axis=-1,
            )
            self.assertLess(
                float(diffs.min()),
                1e-5,
                msg=f"Turn 1 anchor token {pos_i} was evicted during distractor turns!",
            )

    def test_noop_when_total_len_within_budget(self) -> None:
        scores = np.ones((1, 2, 20), dtype=np.float32)
        keep_idx, kept_sc = select_keep_indices_np(
            scores, total_len=30, budget=64, sink_size=4, recent_size=10
        )
        self.assertEqual(keep_idx.shape, (1, 2, 30))
        np.testing.assert_array_equal(keep_idx[0, 0], np.arange(30, dtype=np.int32))
        self.assertEqual(kept_sc.shape, (1, 2, 30))


class TestSafeRotatingKVCacheCore(unittest.TestCase):
    @staticmethod
    def _make_kv_tokens(token_ids: list[int], dim: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """Encode integer token_ids unambiguously into K/V tensors [1, 1, N, dim]."""
        arr = np.array(token_ids, dtype=np.float32)[:, None] * np.ones((1, dim), dtype=np.float32)
        k = arr[None, None, :, :]
        v = (-arr - 0.5)[None, None, :, :]
        return k, v

    @staticmethod
    def _oracle_expected_visible(
        committed_history: list[int],
        new_tokens: list[int],
        max_size: int,
        keep: int,
    ) -> list[int]:
        """Exact ground-truth tokens visible to a sliding window of size ``max_size``."""
        prev_len = len(committed_history)
        if prev_len <= max_size - 1:
            return [*committed_history, *new_tokens]
        if keep == 0:
            return [*committed_history[-(max_size - 1) :], *new_tokens]
        tail_prev = max_size - 1 - keep
        return [*committed_history[:keep], *committed_history[-tail_prev:], *new_tokens]

    def _assert_sliding_step_exact(
        self,
        cache: SafeRotatingBufferStateNP,
        committed_history: list[int],
        new_tokens: list[int],
        window_size: int | None = None,
    ) -> None:
        N = len(new_tokens)
        eff_win = window_size if window_size is not None else cache.max_size
        mask = cache.make_mask(N, window_size=window_size)
        k_in, v_in = self._make_kv_tokens(new_tokens)
        k_ret, v_ret = cache.update_and_fetch(k_in, v_in)

        expected_ids = self._oracle_expected_visible(
            committed_history, new_tokens, cache.max_size, cache.keep
        )
        actual_ids = [int(round(float(x))) for x in k_ret[0, 0, :, 0]]
        self.assertEqual(
            actual_ids,
            expected_ids,
            msg=(
                f"Visible KV tokens mismatch at offset={cache.offset}, N={N}, "
                f"max_size={cache.max_size}, keep={cache.keep}"
            ),
        )
        # Values must match keys 1-to-1
        np.testing.assert_allclose(v_ret[0, 0, :, 0], -np.array(expected_ids) - 0.5, atol=1e-6)

        # Verify mask geometry matches k_ret length AND exact causal window per query!
        L_ret = len(expected_ids)
        if N == 1:
            if window_size is not None and L_ret > window_size:
                self.assertIsInstance(mask, np.ndarray)
                self.assertEqual(mask.shape, (L_ret,))
                attended = [expected_ids[j] for j in range(L_ret) if bool(mask[j])]
                self.assertEqual(attended, expected_ids[-window_size:])
            else:
                self.assertIsNone(mask)
        else:
            if isinstance(mask, str):
                self.assertEqual(mask, "causal")
                self.assertLessEqual(L_ret, eff_win)
            else:
                self.assertIsInstance(mask, np.ndarray)
                self.assertEqual(mask.shape, (N, L_ret))
                # Check every query i attends to exact causal window ending at new_tokens[i]
                full_stream = [*committed_history, *new_tokens]
                for i in range(N):
                    attended = [expected_ids[j] for j in range(L_ret) if bool(mask[i, j])]
                    q_global_pos = len(committed_history) + i
                    if cache.keep == 0:
                        win_start = max(0, q_global_pos - eff_win + 1)
                        expected_attended = full_stream[win_start : q_global_pos + 1]
                        self.assertEqual(attended, expected_attended)
                    else:
                        self.assertEqual(attended[-1], new_tokens[i])
                        self.assertLessEqual(len(attended), eff_win)

    def test_sliding_equivalence_and_speculative_trim_stress_keep0(self) -> None:
        """Stress-test SafeRotatingKVCache across pre-full, boundary, and deep post-full PLD cycles."""
        rng = np.random.default_rng(20261225)
        max_size = 16
        max_rollback = 8
        step = 12
        cache = SafeRotatingBufferStateNP(
            max_size=max_size, keep=0, max_rollback=max_rollback, step=step
        )
        max_allowed_bytes = 2 * (max_size + max_rollback + step) * 4 * 4  # K+V, dim=4, float32

        committed: list[int] = []
        next_tok_id = 1000

        # 1. Prefill chunks crossing max_size (N=10, then N=10 -> offset=20 > max_size=16)
        for pre_n in (10, 10):
            chunk = list(range(next_tok_id, next_tok_id + pre_n))
            next_tok_id += pre_n
            self._assert_sliding_step_exact(cache, committed, chunk, window_size=max_size)
            committed.extend(chunk)
            self.assertEqual(cache.offset, len(committed))
            self.assertLessEqual(cache.nbytes, max_allowed_bytes)

        # 2. 120 mixed cycles: S=1 misses + S=5 speculative verify + trim(0..4)
        for cycle in range(120):
            if cycle % 3 == 0:
                # L=1 decode step (n-gram miss)
                tok = [next_tok_id]
                next_tok_id += 1
                self._assert_sliding_step_exact(cache, committed, tok, window_size=max_size)
                committed.extend(tok)
            else:
                # L=5 speculative verify (cur_token + 4 draft tokens; rejected drafts use
                # poisoned negative IDs so ANY wrap-around leakage fails loudly!)
                k_draft = int(rng.integers(1, 5))
                num_accepted = int(rng.integers(0, k_draft + 1))
                accepted_part = list(range(next_tok_id, next_tok_id + 1 + num_accepted))
                next_tok_id += 1 + num_accepted
                rejected_part = [-(90000 + cycle * 10 + j) for j in range(k_draft - num_accepted)]
                verify_seq = [*accepted_part, *rejected_part]

                self._assert_sliding_step_exact(
                    cache, committed, verify_seq, window_size=max_size
                )
                post_trim = k_draft - num_accepted
                trimmed = cache.trim(post_trim)
                self.assertEqual(trimmed, post_trim)
                committed.extend(accepted_part)

            self.assertEqual(cache.offset, len(committed))
            self.assertEqual(cache.size(), min(len(committed), max_size))
            # Strict O(1) memory bound regardless of sequence length!
            self.assertLessEqual(cache.nbytes, max_allowed_bytes)

            # Verify ZERO poisoned rejected draft tokens remain anywhere in valid buffer!
            assert cache.keys is not None
            valid_vals = cache.keys[0, 0, : cache._buf_len, 0]
            self.assertTrue(
                np.all(valid_vals > 0),
                msg=f"Rejected draft token leaked into buffer at cycle {cycle}: {valid_vals}",
            )

    def test_boundary_exact_max_size_and_keep_prefix_and_subwindow_mask(self) -> None:
        # Test exact pre-full -> exact boundary -> post-full with keep=4
        cache_keep = SafeRotatingBufferStateNP(max_size=12, keep=4, max_rollback=6, step=8)
        committed: list[int] = []
        # Step right up to offset=12 (exact boundary), then verify+trim, then push to 50
        for batch in ([1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]):
            self._assert_sliding_step_exact(cache_keep, committed, batch, window_size=12)
            committed.extend(batch)
        self.assertEqual(cache_keep.offset, 12)

        # Speculative verify of 5 tokens right at boundary offset=12, reject 3
        verify_toks = [13, 14, -1, -2, -3]
        self._assert_sliding_step_exact(cache_keep, committed, verify_toks, window_size=12)
        cache_keep.trim(3)
        committed.extend([13, 14])
        self.assertEqual(cache_keep.offset, 14)

        # Push 40 more single tokens and verify pinned keep=[1,2,3,4] always stay at front!
        for t in range(15, 55):
            self._assert_sliding_step_exact(cache_keep, committed, [t], window_size=12)
            committed.append(t)

        # Test window_size < max_size for N=1 (1D boolean mask without circular roll)
        cache_sub = SafeRotatingBufferStateNP(max_size=16, keep=0, max_rollback=4, step=8)
        sub_committed: list[int] = []
        for t in range(1, 25):
            self._assert_sliding_step_exact(cache_sub, sub_committed, [t], window_size=8)
            sub_committed.append(t)


class TestSparseKVCacheCore(unittest.TestCase):
    def test_rope_decoupling_eviction_mask_and_pld_trim(self) -> None:
        rng = np.random.default_rng(7)
        B, H_kv, D = 1, 4, 16
        cache = SparseKVBufferNP(step=32)

        # 1. Prefill 100 tokens
        k0 = rng.standard_normal((B, H_kv, 100, D)).astype(np.float32)
        v0 = rng.standard_normal((B, H_kv, 100, D)).astype(np.float32)
        k_out, v_out = cache.update_and_fetch(k0, v0)
        self.assertEqual(k_out.shape, (B, H_kv, 100, D))
        self.assertEqual(cache.offset, 100)
        self.assertEqual(cache.rope_offset, 100)
        self.assertEqual(cache.size(), 100)
        pre_bytes = cache.nbytes

        # 2. Evict down to 28 tokens per head independently
        scores = rng.random((B, H_kv, 84)).astype(np.float32)
        keep_idx, kept_sc = select_keep_indices_np(
            scores, total_len=100, budget=28, sink_size=4, recent_size=16, pool_kernel=3
        )
        evicted = cache.evict(keep_idx, kept_scores=kept_sc)
        self.assertEqual(evicted, 72)
        # Critical invariant: rope_offset stays 100 while physical_len drops to 28!
        self.assertEqual(cache.offset, 100)
        self.assertEqual(cache.size(), 28)
        self.assertLess(cache.nbytes, pre_bytes)
        self.assertEqual(cache.peak_physical_len, 100)
        self.assertEqual(cache.peak_nbytes, pre_bytes)
        assert cache.ema_scores is not None
        self.assertEqual(cache.ema_scores.shape, (B, H_kv, 28))

        # Check exact values gathered per KV head
        assert cache.keys is not None and cache.values is not None
        for h in range(H_kv):
            np.testing.assert_allclose(cache.keys[0, h], k0[0, h, keep_idx[0, h]], atol=1e-6)
            np.testing.assert_allclose(cache.values[0, h], v0[0, h, keep_idx[0, h]], atol=1e-6)

        # 3. Mask invariants after eviction:
        #    - N=1 -> None
        #    - N=5 (PLD verify) -> "causal"
        #    - return_array=True -> shape (5, 28 + 5) using physical_len=28 (NOT rope_offset=100!)
        self.assertIsNone(cache.make_mask(1))
        self.assertEqual(cache.make_mask(5), "causal")
        arr_mask = cache.make_mask(5, return_array=True)
        self.assertEqual(arr_mask.shape, (5, 33))

        # 4. PLD verify step (N=5) + rollback trim(3)
        k_ver = rng.standard_normal((B, H_kv, 5, D)).astype(np.float32)
        v_ver = rng.standard_normal((B, H_kv, 5, D)).astype(np.float32)
        k_vout, _ = cache.update_and_fetch(k_ver, v_ver)
        self.assertEqual(k_vout.shape, (B, H_kv, 33, D))
        self.assertEqual(cache.offset, 105)
        self.assertEqual(cache.size(), 33)
        self.assertEqual(cache.ema_scores.shape, (B, H_kv, 33))

        trimmed = cache.trim(3)
        self.assertEqual(trimmed, 3)
        self.assertEqual(cache.offset, 102)
        self.assertEqual(cache.size(), 30)
        self.assertEqual(cache.ema_scores.shape, (B, H_kv, 30))


class TestEngineAndEvalPureHelpers(unittest.TestCase):
    def test_plan_prefill_chunks_guarantees_obs_window_tail(self) -> None:
        # Awkward remainder 2050 % 2048 == 2 < 32 -> shifts boundary so last chunk is 32
        chunks = plan_prefill_chunks(2050, chunk_size=2048, min_last_chunk=32)
        self.assertEqual(chunks, [(0, 2018), (2018, 2050)])

        chunks2 = plan_prefill_chunks(4098, chunk_size=2048, min_last_chunk=32)
        self.assertEqual(chunks2, [(0, 2048), (2048, 4066), (4066, 4098)])

        chunks_short = plan_prefill_chunks(120, chunk_size=2048, min_last_chunk=32)
        self.assertEqual(chunks_short, [(0, 120)])

        # Exact multiple needs no shift
        chunks_exact = plan_prefill_chunks(4096, chunk_size=2048, min_last_chunk=32)
        self.assertEqual(chunks_exact, [(0, 2048), (2048, 4096)])

    def test_resolve_layer_budgets_and_lcp(self) -> None:
        cfg_ratio = KVSparsityConfig(mode="post_prefill", policy="pyramid", keep_ratio=0.25)
        b = resolve_layer_budgets(36, 8192, cfg_ratio)
        self.assertEqual(len(b), 36)
        self.assertEqual(sum(b), 36 * 2048)
        self.assertGreater(b[0], b[-1])

        cfg_fixed = KVSparsityConfig(mode="chunked_streaming", policy="uniform", budget=1536)
        self.assertEqual(resolve_layer_budgets(8, 16384, cfg_fixed), [1536] * 8)

        cfg_full = KVSparsityConfig(mode="full")
        self.assertEqual(resolve_layer_budgets(8, 4096, cfg_full), [4096] * 8)

        self.assertEqual(longest_common_prefix_len([1, 2, 3, 4], [1, 2, 9]), 2)
        self.assertEqual(longest_common_prefix_len([1, 2], [1, 2, 3]), 2)

    def test_haystack_needle_depth_insertion_and_fictional_scoring(self) -> None:
        haystack = list(range(100, 300))
        needle = [9991, 9992, 9993, 9994, 9995, 9996, 9997, 9998, 9999, 10000]
        target_len = 1000

        for depth in DEFAULT_DEPTHS:
            combined, meta = insert_needle_at_depth_tokens(
                haystack, needle, target_body_len=target_len, depth=depth
            )
            self.assertEqual(len(combined), target_len)
            s = meta["needle_start_idx"]
            e = meta["needle_end_idx"]
            self.assertEqual(combined[s:e], needle)
            self.assertAlmostEqual(meta["actual_start_depth"], depth, delta=0.005)
            self.assertAlmostEqual(meta["actual_center_depth"], depth, delta=0.015)

        # Verify fictional cases & scoring integration
        cases = get_fictional_cases_by_id(DEFAULT_NIAH_CASE_IDS)
        self.assertEqual(len(cases), 4)
        zeta = cases[0]
        q1 = zeta["questions"][0]
        grade_pass = score_fictional_answer(
            "源头是暗影之手，由星际调查局（FIB）解密报告披露。", q1["required_fact_groups"]
        )
        self.assertTrue(grade_pass["exact_pass"])
        self.assertEqual(grade_pass["fact_recall"], 1.0)

        grade_partial = score_fictional_answer(
            "<think>先想一下</think>报告由FIB公布。", q1["required_fact_groups"]
        )
        self.assertFalse(grade_partial["exact_pass"])
        self.assertAlmostEqual(grade_partial["fact_recall"], 0.5)

    def test_multiturn_script_and_markdown_rendering(self) -> None:
        corpus = load_haystack_corpus()
        self.assertGreater(len(corpus), 1000)

        script = build_multiturn_stress_script(corpus, num_turns=16, distractor_chars_per_turn=500)
        self.assertEqual(script["num_turns"], 16)
        self.assertEqual(script["num_implant_turns"], 3)
        self.assertEqual(script["num_distractor_turns"], 10)
        self.assertEqual(script["num_recall_turns"], 3)
        phases = [t["phase"] for t in script["turns"]]
        self.assertEqual(phases[:3], ["implant"] * 3)
        self.assertEqual(phases[-3:], ["recall"] * 3)

        # Summarize NIAH + render Markdown across all 3 suites
        dummy_records = [
            {
                "depth": 0.10,
                "fact_recall": 1.0,
                "exact_pass": True,
                "resident_kv_mb": 250.0,
                "peak_kv_mb": 1000.0,
                "post_evict_active_gb": 4.8,
                "peak_uma_gb": 5.9,
                "prefill_tok_s": 850.0,
                "decode_tok_s": 42.0,
            },
            {
                "depth": 0.90,
                "fact_recall": 0.5,
                "exact_pass": False,
                "resident_kv_mb": 250.0,
                "peak_kv_mb": 1000.0,
                "post_evict_active_gb": 4.8,
                "peak_uma_gb": 5.9,
                "prefill_tok_s": 860.0,
                "decode_tok_s": 44.0,
            },
        ]
        summary = summarize_niah_results_np(dummy_records)
        self.assertAlmostEqual(summary["overall_fact_recall"], 0.75)
        self.assertAlmostEqual(summary["overall_exact_pass"], 0.50)
        self.assertIn("0.10", summary["by_depth"])
        self.assertIn("0.90", summary["by_depth"])

        fake_report = {
            "timestamp_utc": "2026-12-25T00:00:00Z",
            "model_label": "Qwen/Qwen3-8B (4-bit g64)",
            "suites": ["niah", "multiturn", "abba"],
            "suite_niah": {
                "summaries": [
                    {"context_len": 8192, "strategy": "pyramid_post_25pct", "summary": summary}
                ]
            },
            "suite_multiturn": {
                "strategies": [
                    {
                        "strategy": "pyramid_post_b3072",
                        "num_turns": 16,
                        "final_logical_tokens": 14000,
                        "final_physical_kv_tokens": 3072.0,
                        "peak_kv_mb": 480.0,
                        "final_kv_mb": 432.0,
                        "peak_uma_gb": 5.4,
                        "final_decode_tok_s": 41.2,
                        "recall_fact_score": 1.0,
                        "recall_exact_pass": 1.0,
                    }
                ]
            },
            "suite_abba": {
                "benchmarks": [
                    {
                        "context_len": 16384,
                        "candidate_name": "pyramid_post_25pct",
                        "base_kv_mb": 2304.0,
                        "cand_resident_kv_mb": 576.0,
                        "base_active_gb": 6.6,
                        "cand_active_gb": 4.9,
                        "base_ppl": 8.21,
                        "cand_ppl": 8.35,
                        "paired_speed": {
                            "median_prefill_speedup": 0.99,
                            "median_decode_speedup": 1.24,
                            "decode_speedup_iqr": 0.02,
                        },
                    }
                ]
            },
        }
        md = render_eval_markdown(fake_report)
        self.assertIn("Suite 1: Fictional Needle-in-a-Haystack", md)
        self.assertIn("Suite 2: Multi-Turn Long Conversation Stress", md)
        self.assertIn("Suite 3: Long-Context ABBA Paired Speed", md)
        self.assertIn("75.0%", md)

        # CLI parser smoke check
        parsed = build_arg_parser().parse_args(["--fast", "--suite", "niah", "--enable-pld"])
        self.assertTrue(parsed.fast)
        self.assertEqual(parsed.suite, "niah")
        self.assertTrue(parsed.enable_pld)

    def test_encode_corpus_tokens_chunked_respects_chunk_size_and_cap(self) -> None:
        calls: list[int] = []

        class _MockTok:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                calls.append(len(text))
                return [ord(c) for c in text]

        toks = encode_corpus_tokens_chunked(
            _MockTok(), "a" * 100, max_tokens_needed=35, char_chunk_size=16
        )
        self.assertEqual(len(toks), 35)
        self.assertEqual(calls, [16, 16, 16])  # Stopped after 3rd chunk (48 >= 35), never encoded all 100!


if __name__ == "__main__":
    unittest.main()

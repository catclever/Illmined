"""Pure-CPU unit tests for self_speculative core (zero Metal / MLX dependency).

Covers:
  - Strict lazy-import purity (no mlx / mlx_lm loaded at import time)
  - SkipSpec validation, factory constructors, deep-layer bias, JSON round-trip
  - Throughput formulas (expected_tokens_per_cycle, predicted_speedup)
  - softmax_with_temperature_np (1D/2D, greedy temp<=0, stability, exact top-p)
  - verify_greedy_np & verify_greedy_token_ids (all/partial/zero/k=0)
  - verify_rejection_sampling_np (unit + 30,000-trial Monte Carlo distribution proof)
  - compute_cache_trim_plan + multi-cycle shared-KVCache offset & slot integrity
  - Pure-Python probe helpers (candidate builder, prompt builder, Markdown renderer)
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from self_speculative import (
    NgramDraftProposal,
    SkipSpec,
    SuffixNgramDrafter,
    compute_cache_trim_plan,
    expected_tokens_per_cycle,
    predicted_speedup,
    sample_from_probs_np,
    softmax_with_temperature_np,
    verify_greedy_np,
    verify_greedy_token_ids,
    verify_rejection_sampling_np,
)
from self_speculative.benchmark import (
    HIGH_REUSE_GROUP,
    LOW_REUSE_GROUP,
    VERIFY_STATUS_BF16_TIE,
    VERIFY_STATUS_EXACT,
    VERIFY_STATUS_FAIL,
    build_abba_benchmark_prompts,
    build_arg_parser,
    classify_greedy_mismatch_from_logits,
    render_abba_benchmark_markdown,
    save_abba_benchmark_report,
    summarize_abba_suite,
    summarize_prompt_abba_trials,
)
from self_speculative.engine import GenerationStats
from self_speculative.probe import (
    build_default_probe_candidates,
    build_probe_prompts,
    render_probe_markdown,
)


class TestLazyImportPurity(unittest.TestCase):
    def test_importing_package_does_not_import_mlx(self) -> None:
        code = (
            "import sys\n"
            "import self_speculative\n"
            "import self_speculative.skip_spec\n"
            "import self_speculative.ngram_drafter\n"
            "import self_speculative.verifier\n"
            "import self_speculative.engine\n"
            "import self_speculative.probe\n"
            "import self_speculative.benchmark\n"
            "loaded = [m for m in sys.modules if m == 'mlx' or m.startswith('mlx.') or m == 'mlx_lm' or m.startswith('mlx_lm.')]\n"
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


class TestSkipSpec(unittest.TestCase):
    def test_full_model_and_properties(self) -> None:
        spec = SkipSpec.full_model(36, model_name="Qwen/Qwen3-8B")
        self.assertEqual(spec.num_layers, 36)
        self.assertEqual(spec.active_attn_layers, list(range(36)))
        self.assertEqual(spec.active_mlp_layers, list(range(36)))
        self.assertEqual(spec.attn_skip_ratio, 0.0)
        self.assertEqual(spec.mlp_skip_ratio, 0.0)
        self.assertEqual(spec.estimated_weight_skip_ratio(), 0.0)

    def test_from_layer_indices_and_weight_estimate(self) -> None:
        spec = SkipSpec.from_layer_indices(
            num_layers=10,
            skip_attn_layers=[2, 5],
            skip_mlp_layers=[2, 4, 6, 8],
            model_name="toy",
            metadata={"tag": "unit"},
        )
        self.assertEqual(spec.active_attn_layers, [0, 1, 3, 4, 6, 7, 8, 9])
        self.assertEqual(spec.active_mlp_layers, [0, 1, 3, 5, 7, 9])
        self.assertAlmostEqual(spec.attn_skip_ratio, 0.2)
        self.assertAlmostEqual(spec.mlp_skip_ratio, 0.4)
        self.assertAlmostEqual(
            spec.estimated_weight_skip_ratio(0.217, 0.783),
            0.217 * 0.2 + 0.783 * 0.4,
            places=12,
        )

    def test_validation_rejects_invalid_specs(self) -> None:
        with self.assertRaises(ValueError):
            SkipSpec(num_layers=0, skip_attn=[], skip_mlp=[])
        with self.assertRaises(ValueError):
            SkipSpec(num_layers=4, skip_attn=[False, False], skip_mlp=[False] * 4)
        with self.assertRaises(ValueError):
            SkipSpec(num_layers=4, skip_attn=[False] * 4, skip_mlp=[False] * 3)
        with self.assertRaises(TypeError):
            SkipSpec(num_layers=2, skip_attn=[0, 1], skip_mlp=[False, False])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            # All Attn and MLP skipped across the entire model is forbidden.
            SkipSpec(num_layers=2, skip_attn=[True, True], skip_mlp=[True, True])
        with self.assertRaises(ValueError):
            SkipSpec.from_layer_indices(4, skip_mlp_layers=[4])
        with self.assertRaises(ValueError):
            SkipSpec.from_layer_indices(4, skip_attn_layers=[-1])

    def test_uniform_middle_mlp_skip(self) -> None:
        spec = SkipSpec.uniform_middle_mlp_skip(36, 0.50, protect_first=4, protect_last=2)
        self.assertEqual(spec.attn_skip_ratio, 0.0)
        self.assertEqual(sum(spec.skip_mlp), 18)
        # Protected first 4 and last 2 layers must stay active.
        for idx in (0, 1, 2, 3, 34, 35):
            self.assertFalse(spec.skip_mlp[idx])

    def test_uniform_middle_layer_skip(self) -> None:
        spec = SkipSpec.uniform_middle_layer_skip(36, 0.40, protect_first=4, protect_last=2)
        self.assertEqual(spec.skip_attn, spec.skip_mlp)
        self.assertEqual(sum(spec.skip_attn), 14)
        for idx in (0, 1, 2, 3, 34, 35):
            self.assertFalse(spec.skip_attn[idx])
            self.assertFalse(spec.skip_mlp[idx])

    def test_deep_middle_mlp_skip_biases_deeper_than_uniform(self) -> None:
        uniform = SkipSpec.uniform_middle_mlp_skip(36, 0.45, protect_first=6, protect_last=2)
        deep = SkipSpec.deep_middle_mlp_skip(36, 0.45, protect_first=6, protect_last=2)
        self.assertEqual(deep.attn_skip_ratio, 0.0)
        self.assertEqual(sum(deep.skip_mlp), sum(uniform.skip_mlp))
        for idx in (0, 1, 2, 3, 4, 5, 34, 35):
            self.assertFalse(deep.skip_mlp[idx])

        uniform_skipped = [i for i, s in enumerate(uniform.skip_mlp) if s]
        deep_skipped = [i for i, s in enumerate(deep.skip_mlp) if s]
        self.assertGreater(np.mean(deep_skipped), np.mean(uniform_skipped))
        # Majority of skipped MLPs should sit in mid-deep layers L15..L33.
        mid_deep_hits = sum(1 for i in deep_skipped if 15 <= i <= 33)
        self.assertGreater(mid_deep_hits, len(deep_skipped) * 0.65)

    def test_json_round_trip(self) -> None:
        original = SkipSpec.deep_middle_mlp_skip(
            36, 0.50, protect_first=6, protect_last=2, model_name="Qwen/Qwen3-8B"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nested" / "skip_spec.json"
            original.save_json(path)
            loaded = SkipSpec.load_json(path)

        self.assertEqual(loaded, original)
        self.assertEqual(SkipSpec.from_dict(original.to_dict()), original)


class TestThroughputFormulas(unittest.TestCase):
    def test_expected_tokens_per_cycle_edge_cases(self) -> None:
        self.assertEqual(expected_tokens_per_cycle(0.0, 0), 1.0)
        self.assertEqual(expected_tokens_per_cycle(0.8, 0), 1.0)
        self.assertEqual(expected_tokens_per_cycle(0.0, 4), 1.0)
        self.assertEqual(expected_tokens_per_cycle(1.0, 4), 5.0)
        self.assertAlmostEqual(expected_tokens_per_cycle(1.0 - 1e-13, 4), 5.0, places=9)
        self.assertAlmostEqual(expected_tokens_per_cycle(0.5, 3), 1.0 + 0.5 + 0.25 + 0.125, places=12)

    def test_predicted_speedup(self) -> None:
        # k=0, beta=1.0 -> speedup = 1.0
        self.assertAlmostEqual(predicted_speedup(0.7, 0, 0.4, 1.0), 1.0, places=12)
        # alpha=0.8, k=4, c_draft=0.4, beta_k=1.1
        e_tok = (1.0 - 0.8**5) / (1.0 - 0.8)
        expected = e_tok / (4 * 0.4 + 1.1)
        self.assertAlmostEqual(predicted_speedup(0.8, 4, 0.4, 1.1), expected, places=12)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            expected_tokens_per_cycle(-0.1, 4)
        with self.assertRaises(ValueError):
            expected_tokens_per_cycle(1.1, 4)
        with self.assertRaises(ValueError):
            expected_tokens_per_cycle(0.5, -1)
        with self.assertRaises(ValueError):
            predicted_speedup(0.5, 4, -0.1, 1.0)
        with self.assertRaises(ValueError):
            predicted_speedup(0.5, 4, 0.3, 0.0)


class TestSoftmaxAndGreedyVerifier(unittest.TestCase):
    def test_softmax_1d_and_2d_stability(self) -> None:
        logits_1d = np.array([10000.0, 10001.0, 9999.0], dtype=np.float32)
        p1 = softmax_with_temperature_np(logits_1d, temperature=1.0)
        self.assertEqual(p1.shape, (3,))
        self.assertEqual(p1.dtype, np.float64)
        self.assertAlmostEqual(float(p1.sum()), 1.0, places=12)
        self.assertEqual(int(np.argmax(p1)), 1)

        logits_2d = np.array([[0.0, 2.0, -1.0], [5.0, 5.0, 0.0]], dtype=np.float32)
        p2 = softmax_with_temperature_np(logits_2d, temperature=0.5)
        self.assertEqual(p2.shape, (2, 3))
        np.testing.assert_allclose(p2.sum(axis=-1), [1.0, 1.0], atol=1e-12)
        self.assertAlmostEqual(float(p2[1, 0]), float(p2[1, 1]), places=12)

    def test_softmax_temperature_zero_returns_onehot(self) -> None:
        logits = np.array([[-1.0, 3.5, 2.0], [4.0, 4.0, 1.0]])
        p = softmax_with_temperature_np(logits, temperature=0.0, top_p=0.5)
        np.testing.assert_array_equal(p, np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]))

        p1 = softmax_with_temperature_np(np.array([0.1, 0.9, 0.2]), temperature=-1.0)
        np.testing.assert_array_equal(p1, np.array([0.0, 1.0, 0.0]))

    def test_softmax_top_p_cutoff(self) -> None:
        # Choose logits giving exact probs [0.6, 0.3, 0.1]
        base_probs = np.array([0.6, 0.3, 0.1], dtype=np.float64)
        logits = np.log(base_probs)

        # top_p=0.8 keeps 0.6 + 0.3 = 0.9 (drops 0.1) and renormalizes.
        p80 = softmax_with_temperature_np(logits, temperature=1.0, top_p=0.8)
        np.testing.assert_allclose(p80, [0.6 / 0.9, 0.3 / 0.9, 0.0], atol=1e-12)

        # top_p=0.2 still keeps at least the top-1 token.
        p20 = softmax_with_temperature_np(logits, temperature=1.0, top_p=0.2)
        np.testing.assert_allclose(p20, [1.0, 0.0, 0.0], atol=1e-12)

    def test_verify_greedy_cases(self) -> None:
        def _onehot_logits(ids: list[int], vocab: int = 8) -> np.ndarray:
            arr = np.full((len(ids), vocab), -5.0, dtype=np.float32)
            for row, tid in enumerate(ids):
                arr[row, tid] = 5.0
            return arr

        # All accepted (k=4 -> emit 5 tokens)
        emitted, n_acc = verify_greedy_np([1, 2, 3, 4], _onehot_logits([1, 2, 3, 4, 7]))
        self.assertEqual(emitted, [1, 2, 3, 4, 7])
        self.assertEqual(n_acc, 4)

        # Partial accept (first 2 match, 3rd mismatches -> emit 3 tokens)
        emitted, n_acc = verify_greedy_np([1, 2, 3, 4], _onehot_logits([1, 2, 6, 4, 7]))
        self.assertEqual(emitted, [1, 2, 6])
        self.assertEqual(n_acc, 2)

        # Zero accept (first mismatches -> emit 1 correction token)
        emitted, n_acc = verify_greedy_np([1, 2, 3], _onehot_logits([5, 2, 3, 7]))
        self.assertEqual(emitted, [5])
        self.assertEqual(n_acc, 0)

        # k == 0 -> directly emit target_logits[0]
        emitted, n_acc = verify_greedy_np([], _onehot_logits([6]))
        self.assertEqual(emitted, [6])
        self.assertEqual(n_acc, 0)

        # Direct token-ID helper matches exactly
        self.assertEqual(verify_greedy_token_ids([1, 2], [1, 4, 5]), ([1, 4], 1))

        with self.assertRaises(ValueError):
            verify_greedy_np([1, 2], _onehot_logits([1, 2]))


class TestRejectionSamplingLosslessness(unittest.TestCase):
    def test_unit_edge_cases(self) -> None:
        rng = np.random.default_rng(123)
        p = np.array(
            [
                [0.5, 0.3, 0.2],
                [0.1, 0.8, 0.1],
                [0.2, 0.2, 0.6],
            ],
            dtype=np.float64,
        )
        # Identical q == p must always accept all k draft tokens!
        emitted, n_acc = verify_rejection_sampling_np([0, 1], p[:2], p, rng=rng)
        self.assertEqual(n_acc, 2)
        self.assertEqual(emitted[:2], [0, 1])
        self.assertEqual(len(emitted), 3)

        # Disjoint support on step 0: q puts mass on token 0, p puts 0 mass on token 0 -> always reject
        q_disjoint = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
        p_disjoint = np.array([[0.0, 0.4, 0.6], [0.5, 0.5, 0.0]], dtype=np.float64)
        for _ in range(50):
            emitted, n_acc = verify_rejection_sampling_np([0], q_disjoint, p_disjoint, rng=rng)
            self.assertEqual(n_acc, 0)
            self.assertEqual(len(emitted), 1)
            self.assertIn(emitted[0], (1, 2))

        # k == 0 cleanly samples from target_probs[0]
        emitted, n_acc = verify_rejection_sampling_np([], np.empty((0, 3)), p[:1], rng=rng)
        self.assertEqual(n_acc, 0)
        self.assertEqual(len(emitted), 1)

    def test_monte_carlo_statistical_distribution_equivalence(self) -> None:
        """Prove Leviathan et al. (2023) losslessness empirically over 30,000 trials.

        Even when the draft distribution q is strongly skewed and mismatched
        relative to target distribution p, the empirical distribution of tokens
        emitted by ``verify_rejection_sampling_np`` must converge to exact ``p``.
        """
        rng = np.random.default_rng(20261223)
        # Skewed 6-token target p vs deliberately mismatched draft q
        p = np.array([0.42, 0.23, 0.15, 0.10, 0.07, 0.03], dtype=np.float64)
        q = np.array([0.12, 0.38, 0.05, 0.25, 0.05, 0.15], dtype=np.float64)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=12)
        self.assertAlmostEqual(float(q.sum()), 1.0, places=12)

        num_trials = 30_000
        counts_step0 = np.zeros(len(p), dtype=np.int64)
        counts_step1 = np.zeros(len(p), dtype=np.int64)

        p_step1 = np.array([0.05, 0.15, 0.45, 0.20, 0.10, 0.05], dtype=np.float64)
        q_step1 = np.array([0.30, 0.10, 0.20, 0.10, 0.20, 0.10], dtype=np.float64)
        p_bonus = np.array([0.20, 0.20, 0.20, 0.20, 0.10, 0.10], dtype=np.float64)

        q_mat = np.stack([q, q_step1], axis=0)
        p_mat = np.stack([p, p_step1, p_bonus], axis=0)

        for _ in range(num_trials):
            d0 = sample_from_probs_np(q, rng=rng)
            d1 = sample_from_probs_np(q_step1, rng=rng)
            emitted, _ = verify_rejection_sampling_np([d0, d1], q_mat, p_mat, rng=rng)
            counts_step0[emitted[0]] += 1
            if len(emitted) >= 2:
                counts_step1[emitted[1]] += 1

        empirical_p0 = counts_step0 / float(num_trials)
        max_abs_err_0 = float(np.max(np.abs(empirical_p0 - p)))
        # Standard error at p=0.5, N=30,000 is ~0.0029; 4.5-sigma bound is ~0.013.
        self.assertLess(
            max_abs_err_0,
            0.012,
            msg=f"Step-0 empirical distribution {empirical_p0} diverged from target {p}",
        )

        # Conditional on accepting step 0 (which is independent of step 1's i.i.d. draw here),
        # step 1's emitted token must ALSO match p_step1!
        n_step1 = int(counts_step1.sum())
        self.assertGreater(n_step1, 10_000)
        empirical_p1 = counts_step1 / float(n_step1)
        max_abs_err_1 = float(np.max(np.abs(empirical_p1 - p_step1)))
        self.assertLess(
            max_abs_err_1,
            0.016,
            msg=f"Step-1 empirical distribution {empirical_p1} diverged from target {p_step1}",
        )


class _MockKVCache:
    """Minimal faithful replica of mlx_lm.models.cache.KVCache offset & slot semantics."""

    def __init__(self) -> None:
        self.slots: list[str] = []
        self.offset: int = 0

    def update(self, tokens: list[str]) -> list[str]:
        start = self.offset
        end = start + len(tokens)
        if end > len(self.slots):
            self.slots.extend([""] * (end - len(self.slots)))
        for idx, tok in enumerate(tokens):
            self.slots[start + idx] = tok
        self.offset = end
        return self.slots[: self.offset]

    def trim(self, n: int) -> int:
        n = min(self.offset, n)
        self.offset -= n
        return n

    def visible_history(self) -> list[str]:
        return list(self.slots[: self.offset])


class TestSharedKVCacheTransaction(unittest.TestCase):
    def test_compute_cache_trim_plan_validation(self) -> None:
        self.assertEqual(compute_cache_trim_plan(4, 4), (4, 0))
        self.assertEqual(compute_cache_trim_plan(4, 2), (4, 2))
        self.assertEqual(compute_cache_trim_plan(4, 0), (4, 4))
        self.assertEqual(compute_cache_trim_plan(0, 0), (0, 0))
        with self.assertRaises(ValueError):
            compute_cache_trim_plan(-1, 0)
        with self.assertRaises(ValueError):
            compute_cache_trim_plan(4, 5)
        with self.assertRaises(ValueError):
            compute_cache_trim_plan(4, -1)

    def test_multi_cycle_shared_kv_cache_transaction_integrity(self) -> None:
        """Simulate 12 cycles with uneven skip_attn, early stopping, and all accept outcomes."""
        spec = SkipSpec.uniform_middle_layer_skip(36, 0.40, protect_first=4, protect_last=2)
        caches = [_MockKVCache() for _ in range(spec.num_layers)]

        # 1. Full Prefill of 12 prompt tokens
        prompt = [f"P{i}" for i in range(12)]
        for c in caches:
            c.update(prompt)
        base_offset = len(prompt)
        expected_exact_history = list(prompt)
        cur_token = "Y0"

        # Cycle scenarios: (k_actual, num_accepted) covering full, partial, zero, early-stop, k=0
        scenarios = [
            (4, 4),  # full accept
            (4, 2),  # partial accept
            (4, 0),  # zero accept
            (2, 1),  # confidence early-stop + partial accept
            (1, 0),  # early-stop at step 1 + reject
            (3, 3),  # early-stop at step 3 + full accept
            (4, 1),  # partial accept
            (0, 0),  # direct target step (remaining == 1)
            (4, 3),  # partial accept
            (2, 2),  # early-stop + full accept
            (4, 0),  # zero accept
            (4, 4),  # full accept
        ]

        token_counter = 1
        for cycle_idx, (k_actual, num_accepted) in enumerate(scenarios):
            # Draft phase: ONLY active attention layers advance by k_actual with temporary draft KVs
            draft_tokens = [f"D_c{cycle_idx}_{j}" for j in range(1, k_actual + 1)]
            draft_inputs = [cur_token, *draft_tokens[:-1]] if k_actual > 0 else []

            for step_tok in draft_inputs:
                for layer_idx, c in enumerate(caches):
                    if not spec.skip_attn[layer_idx]:
                        c.update([f"DRAFT({step_tok})"])

            # Verify post-draft offset split
            for layer_idx, c in enumerate(caches):
                expected_off = base_offset if spec.skip_attn[layer_idx] else base_offset + k_actual
                self.assertEqual(c.offset, expected_off)

            pre_trim, post_trim = compute_cache_trim_plan(k_actual, num_accepted)
            self.assertEqual(pre_trim, k_actual)
            self.assertEqual(post_trim, k_actual - num_accepted)

            # Pre-verify O(1) rewind ONLY on active attention layers
            if pre_trim > 0:
                for layer_idx in spec.active_attn_layers:
                    caches[layer_idx].trim(pre_trim)

            # Every layer must be back at exact base_offset with zero draft leakage
            for c in caches:
                self.assertEqual(c.offset, base_offset)
                self.assertEqual(c.visible_history(), expected_exact_history)

            # Parallel target verify on [cur_token, d_1, ..., d_k] across ALL 36 layers
            verify_inputs = [cur_token, *draft_tokens]
            for c in caches:
                c.update([f"TARGET({t})" for t in verify_inputs])
                self.assertEqual(c.offset, base_offset + k_actual + 1)

            # Post-verify O(1) trim on ALL 36 layers
            if post_trim > 0:
                for c in caches:
                    c.trim(post_trim)

            # Accepted target inputs kept in KV cache are cur_token + accepted drafts
            kept_inputs = verify_inputs[: 1 + num_accepted]
            expected_exact_history.extend([f"TARGET({t})" for t in kept_inputs])
            base_offset += 1 + num_accepted

            for c in caches:
                self.assertEqual(c.offset, base_offset)
                self.assertEqual(c.visible_history(), expected_exact_history)

            # Next cur_token is the newly verified correction/bonus token (not yet in KV cache)
            cur_token = f"Y{token_counter}"
            token_counter += 1


class TestProbePureHelpers(unittest.TestCase):
    def test_candidates_prompts_and_markdown_render(self) -> None:
        cands = build_default_probe_candidates(36, model_name="Qwen/Qwen3-8B")
        names = [name for name, _ in cands]
        self.assertEqual(len(cands), 9)
        self.assertIn("mlp_skip_45", names)
        self.assertIn("deep_mlp_skip_60", names)
        self.assertIn("layer_skip_40", names)

        prompts = build_probe_prompts(tokenizer=None)
        self.assertEqual(
            [p["prompt_id"] for p in prompts],
            ["python_code", "tech_writing", "reasoning", "fictional_icl"],
        )
        for p in prompts:
            self.assertTrue(len(p["prompt_text"]) > 40)

        fake_results = {
            "schema_version": "1.0",
            "timestamp_utc": "2026-12-23T00:00:00Z",
            "model": {"model_label": "Qwen/Qwen3-8B (4-bit g64)", "num_layers": 36},
            "probe_config": {
                "num_draft_tokens": 4,
                "max_tokens": 96,
                "prefill_len": 256,
                "repeats": 9,
                "confidence_threshold": 0.0,
                "prompts": ["python_code", "tech_writing"],
            },
            "verify_latency_curve": {
                "t1_median_ms": 21.5,
                "curve": [
                    {"L": 1, "K": 0, "median_ms": 21.5, "iqr_ms": 0.2, "beta": 1.0},
                    {"L": 5, "K": 4, "median_ms": 24.0, "iqr_ms": 0.3, "beta": 1.116},
                ],
            },
            "baseline": {"decode_tok_s": 46.5},
            "all_bit_identical": True,
            "candidates": [
                {
                    "name": "mlp_skip_45",
                    "attn_skip_ratio": 0.0,
                    "mlp_skip_ratio": 0.444,
                    "est_weight_skip_ratio": 0.348,
                    "c_draft": 0.65,
                    "alpha": 0.72,
                    "mean_accepted": 2.1,
                    "predicted_speedup": 0.85,
                    "measured_decode_tok_s": 40.0,
                    "measured_speedup": 0.86,
                    "bit_identical_all": True,
                    "per_prompt": [
                        {"prompt_id": "python_code", "speedup_vs_baseline": 0.90, "alpha": 0.78},
                        {"prompt_id": "tech_writing", "speedup_vs_baseline": 0.82, "alpha": 0.66},
                    ],
                }
            ],
        }
        md = render_probe_markdown(fake_results)
        self.assertIn("Parallel Verify Latency Curve", md)
        self.assertIn("mlp_skip_45", md)
        self.assertIn("PASS", md)


class TestSuffixNgramDrafter(unittest.TestCase):
    def test_apple_silicon_optimal_defaults(self) -> None:
        drafter = SuffixNgramDrafter()
        self.assertEqual(drafter.min_ngram, 4)
        self.assertEqual(drafter.max_ngram, 6)
        self.assertEqual(drafter.max_draft_tokens, 4)
        self.assertTrue(drafter.adaptive_draft_len)
        self.assertEqual(drafter.rejection_cooldown_steps, 2)
        self.assertTrue(drafter.index_generated)

        cli_args = build_arg_parser().parse_args([])
        self.assertEqual(cli_args.min_ngram, 4)
        self.assertEqual(cli_args.max_ngram, 6)
        self.assertEqual(cli_args.max_draft_tokens, 4)

    def test_validation_rejects_invalid_args(self) -> None:
        with self.assertRaises(ValueError):
            SuffixNgramDrafter(min_ngram=0)
        with self.assertRaises(ValueError):
            SuffixNgramDrafter(min_ngram=4, max_ngram=3)
        with self.assertRaises(ValueError):
            SuffixNgramDrafter(max_draft_tokens=-1)
        with self.assertRaises(ValueError):
            SuffixNgramDrafter(rejection_cooldown_steps=-1)
        with self.assertRaises(TypeError):
            SuffixNgramDrafter(adaptive_draft_len=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SuffixNgramDrafter(index_generated=1)  # type: ignore[arg-type]

        drafter = SuffixNgramDrafter()
        with self.assertRaises(ValueError):
            drafter.propose(-1)
        with self.assertRaises(ValueError):
            drafter.observe_outcome(-1, 0)
        with self.assertRaises(ValueError):
            drafter.observe_outcome(2, 3)

    def test_no_self_overlap_and_min_ngram_gating(self) -> None:
        drafter = SuffixNgramDrafter(min_ngram=3, max_ngram=6, max_draft_tokens=5)
        # Unique tail: no historical match yet -> must NOT match itself.
        drafter.ingest([10, 20, 30])
        self.assertEqual(drafter.propose(5), NgramDraftProposal([], 0, None))

        # Only a 2-gram [20, 30] repeats -> must be gated out by min_ngram=3.
        drafter.ingest([40, 50, 20, 30])
        self.assertEqual(drafter.propose(5), NgramDraftProposal([], 0, None))

        # Exact prompt-spec invariant example: [10, 20, 30, 40, 50, 10, 20, 30]
        drafter.reset()
        drafter.ingest([10, 20, 30, 40, 50, 10, 20, 30])
        prop = drafter.propose(5)
        # Adaptive len for matched_ngram=3 is min(3, 5) == 3.
        self.assertEqual(prop.matched_ngram, 3)
        self.assertEqual(prop.match_pos, 3)
        self.assertEqual(prop.draft_tokens, [40, 50, 10])

    def test_longest_match_first_and_most_recent_priority(self) -> None:
        # 5-gram match [1, 2, 3, 4, 5] -> [500, 501, 502, 503, 504] appears earlier,
        # while 3-gram [3, 4, 5] -> [999, 998] appears more recently.
        # Longest-match-first MUST prefer the 5-gram over the more recent 3-gram!
        drafter = SuffixNgramDrafter(min_ngram=3, max_ngram=6, max_draft_tokens=5)
        drafter.ingest(
            [1, 2, 3, 4, 5, 500, 501, 502, 503, 504, 90, 3, 4, 5, 999, 998, 1, 2, 3, 4, 5]
        )
        prop = drafter.propose(5)
        self.assertEqual(prop.matched_ngram, 5)
        self.assertEqual(prop.match_pos, 5)
        self.assertEqual(prop.draft_tokens, [500, 501, 502, 503, 504])

        # Within the same n-gram order (3-gram), most-recent occurrence MUST win!
        drafter.reset()
        drafter.ingest([1, 2, 3, 11, 12, 13, 1, 2, 3, 21, 22, 23, 1, 2, 3])
        prop2 = drafter.propose(5)
        self.assertEqual(prop2.matched_ngram, 3)
        self.assertEqual(prop2.match_pos, 9)
        self.assertEqual(prop2.draft_tokens, [21, 22, 23])

    def test_adaptive_draft_len_vs_fixed(self) -> None:
        # 3-gram match
        d_adapt = SuffixNgramDrafter(
            min_ngram=3, max_ngram=6, max_draft_tokens=5, adaptive_draft_len=True
        )
        d_adapt.ingest([1, 2, 3, 10, 11, 12, 13, 14, 99, 1, 2, 3])
        p3 = d_adapt.propose(5)
        self.assertEqual(p3.matched_ngram, 3)
        self.assertEqual(p3.draft_tokens, [10, 11, 12])

        # Same sequence with adaptive_draft_len=False drafts full 5 tokens
        d_fixed = SuffixNgramDrafter(
            min_ngram=3, max_ngram=6, max_draft_tokens=5, adaptive_draft_len=False
        )
        d_fixed.ingest([1, 2, 3, 10, 11, 12, 13, 14, 99, 1, 2, 3])
        p3_fixed = d_fixed.propose(5)
        self.assertEqual(p3_fixed.matched_ngram, 3)
        self.assertEqual(p3_fixed.draft_tokens, [10, 11, 12, 13, 14])

        # 4-gram match -> 4 tokens under adaptive_draft_len=True
        d_adapt.reset()
        d_adapt.ingest([1, 2, 3, 4, 10, 11, 12, 13, 14, 99, 1, 2, 3, 4])
        p4 = d_adapt.propose(5)
        self.assertEqual(p4.matched_ngram, 4)
        self.assertEqual(p4.draft_tokens, [10, 11, 12, 13])

        # 5-gram match -> 5 tokens under adaptive_draft_len=True, capped by k_budget
        d_adapt.reset()
        d_adapt.ingest([1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 99, 1, 2, 3, 4, 5])
        p5 = d_adapt.propose(5)
        self.assertEqual(p5.matched_ngram, 5)
        self.assertEqual(p5.draft_tokens, [10, 11, 12, 13, 14])
        self.assertEqual(d_adapt.propose(2).draft_tokens, [10, 11])
        self.assertEqual(d_adapt.propose(0), NgramDraftProposal([], 0, None))

    def test_rejection_cooldown_backoff_and_immediate_reset_on_accept(self) -> None:
        drafter = SuffixNgramDrafter(
            min_ngram=3,
            max_ngram=6,
            max_draft_tokens=5,
            rejection_cooldown_steps=2,
        )
        # History has a 3-gram [1, 2, 3] -> [10, 11, 12] and a 4-gram [4, 5, 6, 7] -> [20, 21, 22, 23]
        drafter.ingest([1, 2, 3, 10, 11, 12, 4, 5, 6, 7, 20, 21, 22, 23, 99, 1, 2, 3])
        self.assertEqual(drafter.propose(5).matched_ngram, 3)

        # Zero accepted triggers 2-step cooldown (effective_min_ngram becomes 4)
        drafter.observe_outcome(3, 0)
        self.assertEqual(drafter.get_stats()["cooldown_remaining"], 2)

        # Cooldown step 1: 3-gram suffix is skipped!
        self.assertEqual(drafter.propose(5), NgramDraftProposal([], 0, None))
        self.assertEqual(drafter.get_stats()["cooldown_skips"], 1)
        self.assertEqual(drafter.get_stats()["cooldown_remaining"], 1)
        # Observing k_drafted=0 does not reset or re-arm cooldown
        drafter.observe_outcome(0, 0)
        self.assertEqual(drafter.get_stats()["cooldown_remaining"], 1)

        # Cooldown step 2: 3-gram still skipped!
        self.assertEqual(drafter.propose(5), NgramDraftProposal([], 0, None))
        self.assertEqual(drafter.get_stats()["cooldown_skips"], 2)
        self.assertEqual(drafter.get_stats()["cooldown_remaining"], 0)

        # Cooldown expired: 3-gram matches again!
        self.assertEqual(drafter.propose(5).matched_ngram, 3)

        # Re-arm cooldown with 3 steps, then match a 4-gram and accept 1 token -> immediate reset!
        drafter_fast_reset = SuffixNgramDrafter(
            min_ngram=3,
            max_ngram=6,
            max_draft_tokens=5,
            rejection_cooldown_steps=3,
        )
        drafter_fast_reset.ingest(
            [1, 2, 3, 10, 11, 12, 4, 5, 6, 7, 20, 21, 22, 23, 99, 4, 5, 6, 7]
        )
        drafter_fast_reset.observe_outcome(3, 0)
        self.assertEqual(drafter_fast_reset.get_stats()["cooldown_remaining"], 3)
        # 4-gram matches even during cooldown
        p4 = drafter_fast_reset.propose(5)
        self.assertEqual(p4.matched_ngram, 4)
        self.assertEqual(p4.draft_tokens, [20, 21, 22, 23])
        # Accepting >= 1 token clears remaining cooldown immediately to 0!
        drafter_fast_reset.observe_outcome(4, 1)
        self.assertEqual(drafter_fast_reset.get_stats()["cooldown_remaining"], 0)

        # Immediately matches a 3-gram on the next call
        drafter_fast_reset.ingest([88, 1, 2, 3])
        self.assertEqual(drafter_fast_reset.propose(5).matched_ngram, 3)

    def test_index_generated_false_still_matches_prompt_ngrams(self) -> None:
        drafter = SuffixNgramDrafter(
            min_ngram=3, max_ngram=6, max_draft_tokens=5, index_generated=False
        )
        # Prompt tokens ARE indexed.
        drafter.ingest([10, 20, 30, 40, 50, 60])
        # Generated tokens repeat [70, 80, 90] twice -> must NOT match because index_generated=False.
        drafter.ingest_generated([70, 80, 90, 91, 92, 70, 80, 90])
        self.assertEqual(drafter.propose(5), NgramDraftProposal([], 0, None))

        # Generated suffix ending with prompt 3-gram [10, 20, 30] MUST still match prompt!
        drafter.ingest_generated([10, 20, 30])
        prop = drafter.propose(5)
        self.assertEqual(prop.matched_ngram, 3)
        self.assertEqual(prop.match_pos, 3)
        self.assertEqual(prop.draft_tokens, [40, 50, 60])

        # Prompt-tail match must NOT spill into generated tokens [70, 80, ...].
        drafter.ingest_generated([30, 40, 50])
        tail_prop = drafter.propose(5)
        self.assertEqual(tail_prop.matched_ngram, 3)
        self.assertEqual(tail_prop.match_pos, 5)
        self.assertEqual(tail_prop.draft_tokens, [60])

    def test_o1_performance_micro_check_2000_tokens(self) -> None:
        drafter = SuffixNgramDrafter(min_ngram=3, max_ngram=6, max_draft_tokens=5)
        tokens = [(i * 37) % 128 for i in range(2000)]

        t0 = time.perf_counter()
        for tok in tokens:
            drafter.ingest([tok])
            _ = drafter.propose(5)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(
            elapsed_ms,
            50.0,
            msg=f"2000-token ingest+propose took {elapsed_ms:.2f} ms (expected < 50 ms)",
        )


class TestBenchmarkPureHelpers(unittest.TestCase):
    def test_generation_stats_backward_compatible_defaults(self) -> None:
        st = GenerationStats(
            prompt_tokens=10,
            generated_tokens=5,
            prefill_s=0.1,
            decode_s=0.2,
            prefill_tok_s=100.0,
            decode_tok_s=20.0,
            num_cycles=4,
            total_draft_tokens=0,
            total_accepted_tokens=0,
            mean_accepted_per_cycle=0.0,
            acceptance_rate=0.0,
            mean_draft_len=0.0,
            early_stop_count=0,
            emitted_token_ids=[1, 2, 3, 4, 5],
            text="ok",
        )
        self.assertEqual(st.draft_hit_cycles, 0)
        self.assertEqual(st.draft_miss_cycles, 0)
        self.assertEqual(st.cpu_draft_s, 0.0)

    def test_abba_prompts_summary_and_markdown_rendering(self) -> None:
        prompts = build_abba_benchmark_prompts(tokenizer=None)
        self.assertEqual(
            [p["prompt_id"] for p in prompts],
            [
                "rag_icl_zh",
                "rag_icl_en",
                "code_refactor",
                "doc_summary",
                "code_scratch",
                "pure_reasoning",
            ],
        )
        high_ids = [p["prompt_id"] for p in prompts if p["reuse_group"] == HIGH_REUSE_GROUP]
        low_ids = [p["prompt_id"] for p in prompts if p["reuse_group"] == LOW_REUSE_GROUP]
        self.assertEqual(len(high_ids), 4)
        self.assertEqual(len(low_ids), 2)
        for p in prompts:
            self.assertGreater(len(p["prompt_text"]), 120)

        p1_trials = [
            {
                "trial": 0,
                "order": "base_first",
                "prompt_tokens": 180,
                "generated_tokens": 120,
                "base_decode_s": 8.0,
                "base_decode_tok_s": 15.0,
                "pld_decode_s": 6.0,
                "pld_decode_tok_s": 20.0,
                "paired_speedup": 20.0 / 15.0,
                "num_cycles": 60,
                "draft_hit_cycles": 30,
                "draft_miss_cycles": 30,
                "total_draft_tokens": 120,
                "total_accepted_tokens": 60,
                "cpu_draft_s": 0.003,
                "bit_identical": True,
                "first_mismatch_idx": None,
            },
            {
                "trial": 1,
                "order": "pld_first",
                "prompt_tokens": 180,
                "generated_tokens": 120,
                "base_decode_s": 7.5,
                "base_decode_tok_s": 16.0,
                "pld_decode_s": 5.0,
                "pld_decode_tok_s": 24.0,
                "paired_speedup": 24.0 / 16.0,
                "num_cycles": 60,
                "draft_hit_cycles": 30,
                "draft_miss_cycles": 30,
                "total_draft_tokens": 120,
                "total_accepted_tokens": 60,
                "cpu_draft_s": 0.0025,
                "bit_identical": True,
                "first_mismatch_idx": None,
            },
            {
                "trial": 2,
                "order": "base_first",
                "prompt_tokens": 180,
                "generated_tokens": 120,
                "base_decode_s": 8.0,
                "base_decode_tok_s": 15.0,
                "pld_decode_s": 5.7142857,
                "pld_decode_tok_s": 21.0,
                "paired_speedup": 21.0 / 15.0,
                "num_cycles": 60,
                "draft_hit_cycles": 30,
                "draft_miss_cycles": 30,
                "total_draft_tokens": 120,
                "total_accepted_tokens": 60,
                "cpu_draft_s": 0.0028,
                "bit_identical": True,
                "first_mismatch_idx": None,
            },
        ]
        p2_trials = [
            {
                "trial": 0,
                "order": "base_first",
                "prompt_tokens": 90,
                "generated_tokens": 100,
                "base_decode_s": 6.25,
                "base_decode_tok_s": 16.0,
                "pld_decode_s": 6.25,
                "pld_decode_tok_s": 16.0,
                "paired_speedup": 1.0,
                "num_cycles": 99,
                "draft_hit_cycles": 0,
                "draft_miss_cycles": 99,
                "total_draft_tokens": 0,
                "total_accepted_tokens": 0,
                "cpu_draft_s": 0.001,
                "bit_identical": True,
                "first_mismatch_idx": None,
            },
        ]

        s1 = summarize_prompt_abba_trials("rag_icl_zh", HIGH_REUSE_GROUP, p1_trials)
        s2 = summarize_prompt_abba_trials("pure_reasoning", LOW_REUSE_GROUP, p2_trials)
        self.assertAlmostEqual(s1["paired_speedup_median"], 1.4, places=6)
        self.assertAlmostEqual(s1["hit_cycle_rate"], 0.5, places=6)
        self.assertAlmostEqual(s1["acceptance_rate"], 0.5, places=6)
        self.assertAlmostEqual(s1["mean_accepted_per_hit_cycle"], 2.0, places=6)
        self.assertAlmostEqual(s2["paired_speedup_median"], 1.0, places=6)
        self.assertEqual(s2["mean_accepted_per_hit_cycle"], 0.0)

        suite = summarize_abba_suite([s1, s2])
        self.assertTrue(suite["all_bit_identical"])
        self.assertAlmostEqual(suite["high_reuse_mean_speedup"], 1.4, places=6)
        self.assertAlmostEqual(suite["low_reuse_mean_speedup"], 1.0, places=6)
        self.assertAlmostEqual(suite["overall_paired_speedup_median"], 1.2, places=6)

        fake_results = {
            "schema_version": "1.0",
            "timestamp_utc": "2026-12-23T14:30:00Z",
            "model": {"model_label": "Qwen/Qwen3-8B (4-bit g64)", "num_layers": 36},
            "config": {
                "min_ngram": 3,
                "max_ngram": 6,
                "max_draft_tokens": 5,
                "adaptive_draft_len": True,
                "rejection_cooldown_steps": 2,
                "index_generated": True,
                "trials": 3,
                "max_tokens": 160,
            },
            "summary": suite,
            "prompts": [s1, s2],
        }
        md = render_abba_benchmark_markdown(fake_results)
        self.assertIn("High-Context-Reuse", md)
        self.assertIn("Low-Reuse", md)
        self.assertIn("rag_icl_zh", md)
        self.assertIn("pure_reasoning", md)
        self.assertIn("PASS", md)

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path, md_path = save_abba_benchmark_report(
                fake_results, tmpdir, "unit_abba"
            )
            self.assertTrue(json_path.is_file())
            self.assertTrue(md_path.is_file())
            self.assertIn("rag_icl_zh", json_path.read_text(encoding="utf-8"))
            self.assertIn("1.400x", md_path.read_text(encoding="utf-8"))

    def test_bf16_tie_vs_fail_classification_and_suite_rendering(self) -> None:
        # Mirror live doc_summary idx=71: top1=43.25 vs top2=42.75 (margin=0.50 <= 1.0 -> BF16_TIE)
        logits = np.array([10.0, 42.75, 43.25, 39.0, 20.0, 19.8], dtype=np.float32)

        tie_res = classify_greedy_mismatch_from_logits(
            logits, base_tok=2, pld_tok=1, mismatch_idx=71, near_tie_logit_tol=1.0
        )
        self.assertEqual(tie_res["status"], VERIFY_STATUS_BF16_TIE)
        self.assertEqual(tie_res["mismatch_idx"], 71)
        self.assertAlmostEqual(tie_res["delta_logit"], 0.50, places=6)
        self.assertAlmostEqual(tie_res["gap_to_top1"], 0.50, places=6)

        # True divergence: 43.25 vs 39.0 (delta=4.25 > 1.0 -> FAIL)
        fail_res = classify_greedy_mismatch_from_logits(
            logits, base_tok=2, pld_tok=3, mismatch_idx=71, near_tie_logit_tol=1.0
        )
        self.assertEqual(fail_res["status"], VERIFY_STATUS_FAIL)
        self.assertAlmostEqual(fail_res["delta_logit"], 4.25, places=6)

        # Two suboptimal tokens close to each other (20.0 vs 19.8) still FAIL via gap_to_top1!
        subopt_res = classify_greedy_mismatch_from_logits(
            logits, base_tok=4, pld_tok=5, mismatch_idx=12, near_tie_logit_tol=1.0
        )
        self.assertEqual(subopt_res["status"], VERIFY_STATUS_FAIL)
        self.assertGreater(subopt_res["gap_to_top1"], 20.0)

        # Missing token (unmatched EOS without stop mapping) -> FAIL
        none_res = classify_greedy_mismatch_from_logits(
            logits, base_tok=2, pld_tok=None, mismatch_idx=80, near_tie_logit_tol=1.0
        )
        self.assertEqual(none_res["status"], VERIFY_STATUS_FAIL)

        with self.assertRaises(ValueError):
            classify_greedy_mismatch_from_logits(
                logits, base_tok=2, pld_tok=1, mismatch_idx=0, near_tie_logit_tol=-0.1
            )

        # Build mixed suite: 1 EXACT prompt + 1 BF16_TIE prompt (different gen lens tolerated)
        def _trial(
            *,
            bit_identical: bool,
            verify_status: str,
            mismatch_info: dict | None,
            base_gen: int = 160,
            pld_gen: int = 160,
        ) -> dict:
            return {
                "trial": 0,
                "order": "base_first",
                "prompt_tokens": 120,
                "generated_tokens": base_gen,
                "base_generated_tokens": base_gen,
                "pld_generated_tokens": pld_gen,
                "base_decode_s": 10.0,
                "base_decode_tok_s": 15.9,
                "pld_decode_s": 8.0,
                "pld_decode_tok_s": 19.875,
                "paired_speedup": 1.25,
                "num_cycles": 80,
                "draft_hit_cycles": 40,
                "draft_miss_cycles": 40,
                "total_draft_tokens": 160,
                "total_accepted_tokens": 80,
                "cpu_draft_s": 0.002,
                "bit_identical": bit_identical,
                "verify_status": verify_status,
                "first_mismatch_idx": None if mismatch_info is None else mismatch_info["mismatch_idx"],
                "mismatch_info": mismatch_info,
            }

        p_exact = summarize_prompt_abba_trials(
            "code_refactor",
            HIGH_REUSE_GROUP,
            [_trial(bit_identical=True, verify_status=VERIFY_STATUS_EXACT, mismatch_info=None)],
        )
        p_tie = summarize_prompt_abba_trials(
            "doc_summary",
            HIGH_REUSE_GROUP,
            [
                _trial(
                    bit_identical=False,
                    verify_status=VERIFY_STATUS_BF16_TIE,
                    mismatch_info=tie_res,
                    base_gen=160,
                    pld_gen=152,
                )
            ],
        )
        self.assertEqual(p_exact["verify_label"], VERIFY_STATUS_EXACT)
        self.assertEqual(p_tie["verify_label"], "BF16_TIE (idx=71, Δ=0.50)")
        self.assertTrue(p_tie["exact_or_bf16_tie_pass"])
        self.assertEqual(p_tie["base_generated_tokens"], 160)
        self.assertEqual(p_tie["pld_generated_tokens"], 152)

        suite_ok = summarize_abba_suite([p_exact, p_tie])
        self.assertFalse(suite_ok["all_bit_identical"])
        self.assertTrue(suite_ok["exact_or_bf16_tie_pass"])
        self.assertEqual(suite_ok["verification_summary"], "1/2 EXACT, 1/2 BF16_TIE, 0 FAIL")

        md_ok = render_abba_benchmark_markdown(
            {
                "schema_version": "1.0",
                "timestamp_utc": "2026-12-23T14:30:00Z",
                "model": {"model_label": "Qwen/Qwen3-8B (4-bit g64)", "num_layers": 36},
                "config": {
                    "min_ngram": 3,
                    "max_ngram": 6,
                    "max_draft_tokens": 5,
                    "adaptive_draft_len": True,
                    "rejection_cooldown_steps": 2,
                    "index_generated": True,
                    "trials": 1,
                    "max_tokens": 160,
                    "near_tie_logit_tol": 1.0,
                },
                "summary": suite_ok,
                "prompts": [p_exact, p_tie],
            }
        )
        self.assertIn("1/2 EXACT, 1/2 BF16_TIE, 0 FAIL", md_ok)
        self.assertIn("BF16_TIE (idx=71, Δ=0.50)", md_ok)
        self.assertIn("`EXACT`", md_ok)

        # Suite with a real FAIL trial must report exact_or_bf16_tie_pass == False
        p_fail = summarize_prompt_abba_trials(
            "broken_prompt",
            LOW_REUSE_GROUP,
            [_trial(bit_identical=False, verify_status=VERIFY_STATUS_FAIL, mismatch_info=fail_res)],
        )
        suite_fail = summarize_abba_suite([p_exact, p_fail])
        self.assertFalse(suite_fail["exact_or_bf16_tie_pass"])
        self.assertEqual(suite_fail["verification_summary"], "1/2 EXACT, 0/2 BF16_TIE, 1 FAIL")
        self.assertEqual(p_fail["verify_label"], "FAIL (idx=71, Δ=4.25)")


if __name__ == "__main__":
    unittest.main()

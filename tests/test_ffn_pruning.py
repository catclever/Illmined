"""Sandboxed pure-Python/NumPy unit tests for Dimension 1 FFN pruning & I/O.

Runs completely without a Metal GPU device (verifying zero top-level ``mlx``
imports across all pure math, schedule, calibration, I/O, and CLI modules).
"""

from __future__ import annotations

import json
import py_compile
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from structural_pruning.calibration import (
    BUILTIN_CHATML_QA_PAIRS,
    BUILTIN_ENGLISH_CALIBRATION_ANCHORS,
    format_chatml_calibration_samples,
    load_calibration_texts,
    tokenize_calibration_batches,
)
from structural_pruning.eval.runner import build_arg_parser as build_eval_arg_parser
from structural_pruning.ffn_pruner import (
    profile_qwen3_ffn_sensitivity,
    rank_ffn_channels_np,
    solve_ridge_update_np,
)
from structural_pruning.io import (
    PRUNED_CONFIG_FILENAME,
    _partition_weight_shards,
    build_pruned_config,
    extract_qwen3_layer_specs,
)
from structural_pruning.prune_cli import build_arg_parser as build_prune_arg_parser
from structural_pruning.schedules import (
    SUPPORTED_FFN_SCHEDULES,
    allocate_sensitivity_ffn_widths_np,
    compute_layer_ffn_widths,
    validate_pruned_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestFFNSchedules(unittest.TestCase):
    def test_qwen3_1p7b_and_8b_all_schedules_alignment_and_ratio(self) -> None:
        configs = [
            ("Qwen3-1.7B", 28, 6144),
            ("Qwen3-8B", 36, 12288),
        ]
        ratios = [0.15, 0.25, 0.30, 0.35, 0.45]

        self.assertIn("sensitivity", SUPPORTED_FFN_SCHEDULES)
        static_schedules = [s for s in SUPPORTED_FFN_SCHEDULES if s != "sensitivity"]

        for name, num_layers, orig_inter in configs:
            for schedule in static_schedules:
                for target_ratio in ratios:
                    with self.subTest(model=name, schedule=schedule, ratio=target_ratio):
                        widths = compute_layer_ffn_widths(
                            num_layers=num_layers,
                            orig_intermediate=orig_inter,
                            target_prune_ratio=target_ratio,
                            schedule=schedule,
                            align=64,
                            min_keep_ratio=0.35,
                        )
                        self.assertEqual(len(widths), num_layers)
                        for w in widths:
                            self.assertEqual(w % 64, 0, f"width {w} is not 64-aligned")
                            self.assertGreaterEqual(w, int(orig_inter * 0.35))
                            self.assertLessEqual(w, orig_inter)

                        realized = 1.0 - sum(widths) / (num_layers * orig_inter)
                        self.assertLess(
                            abs(realized - target_ratio),
                            0.02,
                            f"{name} {schedule} target={target_ratio} realized={realized:.4f}",
                        )

    def test_gentle_middle_protection_invariants(self) -> None:
        for num_layers, orig_inter in ((28, 6144), (36, 12288)):
            widths = compute_layer_ffn_widths(
                num_layers=num_layers,
                orig_intermediate=orig_inter,
                target_prune_ratio=0.30,
                schedule="gentle_middle",
                align=64,
                min_keep_ratio=0.35,
            )
            mid_idx = num_layers // 3
            deep_idx = int(num_layers * 0.75)

            # Shallow L0 and final 2 layers protected > middle > mid-deep
            self.assertGreater(widths[0], widths[mid_idx])
            self.assertGreater(widths[-1], widths[mid_idx])
            self.assertGreater(widths[-2], widths[mid_idx])
            self.assertGreater(widths[mid_idx], widths[deep_idx])
            self.assertEqual(widths[0], widths[-1])

            # Deep layers must never hit a >45% pruning cliff at 30% global prune
            for w in widths:
                layer_prune = 1.0 - (w / orig_inter)
                self.assertLessEqual(layer_prune, 0.45 + 1e-9)

            deep_prune = 1.0 - (widths[deep_idx] / orig_inter)
            self.assertGreaterEqual(deep_prune, 0.35)
            self.assertLessEqual(deep_prune, 0.45)

            # At 25% global prune, shallow & final layers must stay <= 5.5% pruned
            widths_25 = compute_layer_ffn_widths(
                num_layers=num_layers,
                orig_intermediate=orig_inter,
                target_prune_ratio=0.25,
                schedule="gentle_middle",
                align=64,
                min_keep_ratio=0.35,
            )
            shallow_prune_25 = 1.0 - (widths_25[0] / orig_inter)
            final_prune_25 = 1.0 - (widths_25[-1] / orig_inter)
            self.assertLessEqual(shallow_prune_25, 0.055)
            self.assertLessEqual(final_prune_25, 0.055)

    def test_linear_deep_monotonic_non_increasing(self) -> None:
        widths = compute_layer_ffn_widths(
            num_layers=28,
            orig_intermediate=6144,
            target_prune_ratio=0.30,
            schedule="linear_deep",
            align=64,
            min_keep_ratio=0.35,
        )
        for i in range(len(widths) - 1):
            self.assertGreaterEqual(widths[i], widths[i + 1])
        self.assertGreater(widths[0], widths[-1])

    def test_min_keep_ratio_floor_and_zero_ratio(self) -> None:
        # With default max_layer_prune_ratio=0.45 -> effective min keep is 0.55 -> ceil(6144*0.55/64)*64 = 3392
        widths_capped = compute_layer_ffn_widths(
            num_layers=28,
            orig_intermediate=6144,
            target_prune_ratio=0.85,
            schedule="gentle_middle",
            align=64,
            min_keep_ratio=0.35,
            max_layer_prune_ratio=0.45,
        )
        self.assertEqual(widths_capped, [3392] * 28)

        # Without max_layer_prune_ratio cap -> min_keep_ratio=0.35 -> ceil(6144*0.35/64)*64 = 2176
        widths_floor = compute_layer_ffn_widths(
            num_layers=28,
            orig_intermediate=6144,
            target_prune_ratio=0.85,
            schedule="gentle_middle",
            align=64,
            min_keep_ratio=0.35,
            max_layer_prune_ratio=None,
        )
        self.assertEqual(widths_floor, [2176] * 28)

        widths_zero = compute_layer_ffn_widths(
            num_layers=28,
            orig_intermediate=6144,
            target_prune_ratio=0.0,
            schedule="gentle_middle",
            align=64,
        )
        self.assertEqual(widths_zero, [6144] * 28)

    def test_invalid_schedule_inputs(self) -> None:
        with self.assertRaises(ValueError):
            compute_layer_ffn_widths(0, 6144, 0.3)
        with self.assertRaises(ValueError):
            compute_layer_ffn_widths(28, 6144, 1.0)
        with self.assertRaises(ValueError):
            compute_layer_ffn_widths(28, 6144, -0.1)
        with self.assertRaises(ValueError):
            compute_layer_ffn_widths(28, 6144, 0.3, schedule="unknown_sched")
        with self.assertRaises(ValueError):
            compute_layer_ffn_widths(28, 6144, 0.3, min_keep_ratio=0.0)
        with self.assertRaises(ValueError):
            compute_layer_ffn_widths(28, 6144, 0.3, max_layer_prune_ratio=0.0)
        with self.assertRaisesRegex(ValueError, "allocate_sensitivity_ffn_widths_np"):
            compute_layer_ffn_widths(28, 6144, 0.3, schedule="sensitivity")

    def test_allocate_sensitivity_ffn_widths_alignment_bounds_and_precision(self) -> None:
        rng = np.random.default_rng(20261223)
        configs = [
            ("Qwen3-1.7B", 28, 6144),
            ("Qwen3-8B", 36, 12288),
        ]
        # Under default shallow+final <=10% protection and 45% per-layer cap,
        # feasible global prune ratios cover up to ~37% (28L) / ~38% (36L).
        ratios = [0.15, 0.25, 0.30, 0.35]

        for name, num_layers, orig_inter in configs:
            # Diverse log-normal channel importance distributions across layers
            layer_scales = np.linspace(1.6, 0.6, num_layers)
            scores = [
                rng.lognormal(mean=0.0, sigma=0.6, size=orig_inter) * layer_scales[l]
                for l in range(num_layers)
            ]

            # Zero target ratio preserves original widths verbatim
            self.assertEqual(
                allocate_sensitivity_ffn_widths_np(scores, target_prune_ratio=0.0, align=64),
                [orig_inter] * num_layers,
            )

            min_expected = int(np.ceil((orig_inter * 0.55) / 64) * 64)
            prot_min_expected = int(np.ceil((orig_inter * 0.90) / 64) * 64)
            p_first = max(2, int(round(0.14 * num_layers)))

            for target_ratio in ratios:
                with self.subTest(model=name, ratio=target_ratio):
                    widths = allocate_sensitivity_ffn_widths_np(
                        layer_normalized_scores=scores,
                        target_prune_ratio=target_ratio,
                        align=64,
                        min_keep_ratio=0.35,
                        max_layer_prune_ratio=0.45,
                    )
                    self.assertEqual(len(widths), num_layers)
                    for idx, w in enumerate(widths):
                        self.assertEqual(w % 64, 0, f"width {w} is not 64-aligned")
                        self.assertGreaterEqual(w, min_expected)
                        self.assertLessEqual(w, orig_inter)
                        if idx < p_first or idx >= num_layers - 2:
                            self.assertGreaterEqual(w, prot_min_expected)

                    realized = 1.0 - sum(widths) / (num_layers * orig_inter)
                    self.assertLess(
                        abs(realized - target_ratio),
                        0.005,
                        f"{name} sensitivity target={target_ratio} realized={realized:.5f}",
                    )

            # Unprotected high-ratio (0.40) also tracks target with <0.5% precision
            widths_40 = allocate_sensitivity_ffn_widths_np(
                layer_normalized_scores=scores,
                target_prune_ratio=0.40,
                align=64,
                min_keep_ratio=0.35,
                max_layer_prune_ratio=0.45,
                protect_first_layers=0,
                protect_last_layers=0,
            )
            realized_40 = 1.0 - sum(widths_40) / (num_layers * orig_inter)
            self.assertLess(abs(realized_40 - 0.40), 0.005)

    def test_allocate_sensitivity_protects_shallow_and_final_under_outlier_collapse(self) -> None:
        rng = np.random.default_rng(8888)
        num_layers = 36
        orig_inter = 12288

        # Simulate live Qwen3-8B outlier-crushed scores on L00..L04 and L34..L35 (1e-5)
        # while deep middle/late layers L05..L33 carry normal varied sensitivity distributions.
        scores: list[np.ndarray] = []
        for idx in range(num_layers):
            if idx < 5 or idx >= num_layers - 2:
                scores.append(np.full(orig_inter, 1e-5, dtype=np.float64))
            else:
                # Deeper layers slightly more redundant than middle layers
                scale = 1.3 - 0.6 * ((idx - 5) / 28.0)
                scores.append(
                    rng.lognormal(mean=0.0, sigma=0.5, size=orig_inter) * scale
                )

        widths = allocate_sensitivity_ffn_widths_np(
            layer_normalized_scores=scores,
            target_prune_ratio=0.25,
            align=64,
            min_keep_ratio=0.35,
            max_layer_prune_ratio=0.45,
        )
        self.assertEqual(len(widths), num_layers)

        min_unprotected = int(np.ceil((orig_inter * 0.55) / 64) * 64)  # 6784 (-44.8%)
        protected_indices = list(range(5)) + [34, 35]

        for idx, w in enumerate(widths):
            self.assertEqual(w % 64, 0, f"Layer {idx} width {w} not 64-aligned")
            self.assertGreaterEqual(w, min_unprotected)
            self.assertLessEqual(w, orig_inter)

        # ALL shallow (L00-L04) and final (L34-L35) layers must stay <= 10.5% pruned
        # and NEVER collapse to -45% (6784) despite 1e-5 scores.
        for idx in protected_indices:
            layer_prune = 1.0 - (widths[idx] / orig_inter)
            self.assertLessEqual(
                layer_prune,
                0.105,
                f"Protected Layer {idx} over-pruned: {100.0 * layer_prune:.2f}% (w={widths[idx]})",
            )
            self.assertGreater(widths[idx], min_unprotected + 4000)

        # Deep redundant layers absorb the remaining global budget cleanly.
        unprotected_prunes = [
            1.0 - (widths[idx] / orig_inter)
            for idx in range(5, 34)
        ]
        self.assertGreater(float(np.mean(unprotected_prunes)), 0.25)

        realized = 1.0 - sum(widths) / (num_layers * orig_inter)
        self.assertLess(
            abs(realized - 0.25),
            0.01,
            f"Global realized prune {realized:.5f} drifted from target 0.25",
        )

    def test_allocate_sensitivity_prunes_redundant_layers_much_more_than_sensitive(self) -> None:
        rng = np.random.default_rng(77)
        orig_inter = 6144
        # 6 synthetic layers:
        #   L0, L5: high-sensitivity (scores ~ 1.0..2.0)
        #   L1, L4: medium-sensitivity (scores ~ 0.3..0.9)
        #   L2, L3: redundant (scores ~ 0.02..0.20)
        scores = [
            rng.uniform(1.0, 2.0, size=orig_inter),   # L0 high
            rng.uniform(0.3, 0.9, size=orig_inter),   # L1 medium
            rng.uniform(0.02, 0.20, size=orig_inter), # L2 redundant
            rng.uniform(0.02, 0.20, size=orig_inter), # L3 redundant
            rng.uniform(0.3, 0.9, size=orig_inter),   # L4 medium
            rng.uniform(1.0, 2.0, size=orig_inter),   # L5 high
        ]
        widths = allocate_sensitivity_ffn_widths_np(
            layer_normalized_scores=scores,
            target_prune_ratio=0.25,
            align=64,
            min_keep_ratio=0.35,
            max_layer_prune_ratio=0.45,
        )
        # All 64-aligned and respecting max_layer_prune_ratio=0.45 floor (3392)
        for w in widths:
            self.assertEqual(w % 64, 0)
            self.assertGreaterEqual(w, 3392)
            self.assertLessEqual(w, orig_inter)

        # Redundant layers (L2, L3) pruned MUCH more than high-sensitivity layers (L0, L5)
        self.assertEqual(widths[0], orig_inter)
        self.assertEqual(widths[5], orig_inter)
        self.assertLess(widths[2], widths[1])
        self.assertLess(widths[3], widths[4])
        self.assertLess(widths[2], widths[0] - 2000)
        self.assertLess(widths[3], widths[5] - 2000)

        realized = 1.0 - sum(widths) / (6 * orig_inter)
        self.assertLess(abs(realized - 0.25), 0.005)

    def test_allocate_sensitivity_edge_cases_and_validation(self) -> None:
        # Constant identical scores across layers still hit target via greedy ±align step
        const_scores = [np.ones(1024, dtype=np.float64) for _ in range(4)]
        widths_const = allocate_sensitivity_ffn_widths_np(
            const_scores, target_prune_ratio=0.25, align=64, max_layer_prune_ratio=0.45
        )
        self.assertTrue(all(w % 64 == 0 for w in widths_const))
        realized = 1.0 - sum(widths_const) / (4 * 1024)
        self.assertLess(abs(realized - 0.25), 0.01)

        # Extreme ratio saturates cleanly at floor
        widths_floor = allocate_sensitivity_ffn_widths_np(
            const_scores, target_prune_ratio=0.90, align=64, min_keep_ratio=0.35, max_layer_prune_ratio=0.45
        )
        expected_floor = int(np.ceil((1024 * 0.55) / 64) * 64)
        self.assertEqual(widths_floor, [expected_floor] * 4)

        # Validation errors
        with self.assertRaises(ValueError):
            allocate_sensitivity_ffn_widths_np([], target_prune_ratio=0.25)
        with self.assertRaises(ValueError):
            allocate_sensitivity_ffn_widths_np([np.ones((4, 4))], target_prune_ratio=0.25)
        with self.assertRaises(ValueError):
            allocate_sensitivity_ffn_widths_np([np.array([1.0, -0.5] * 64)], target_prune_ratio=0.25)
        with self.assertRaises(ValueError):
            allocate_sensitivity_ffn_widths_np([np.array([1.0, np.nan] * 64)], target_prune_ratio=0.25)
        with self.assertRaises(ValueError):
            allocate_sensitivity_ffn_widths_np([np.ones(32)], target_prune_ratio=0.25, align=64)
        with self.assertRaises(ValueError):
            allocate_sensitivity_ffn_widths_np(const_scores, target_prune_ratio=0.25, protect_first_layers=-1)
        with self.assertRaises(ValueError):
            allocate_sensitivity_ffn_widths_np(const_scores, target_prune_ratio=0.25, protect_last_layers=-1)
        with self.assertRaises(ValueError):
            allocate_sensitivity_ffn_widths_np(const_scores, target_prune_ratio=0.25, max_protected_prune_ratio=1.5)


class TestChannelRankingAndRidgeSolver(unittest.TestCase):
    def test_rank_ffn_channels_exact_and_sorted(self) -> None:
        # Products: [0.5, 6.0, 2.0, 8.0, 1.5, 4.0] -> top 3 indices are {3, 1, 5} -> sorted [1, 3, 5]
        rms = np.array([0.5, 3.0, 1.0, 4.0, 1.5, 2.0])
        norms = np.array([1.0, 2.0, 2.0, 2.0, 1.0, 2.0])
        keep = rank_ffn_channels_np(rms, norms, keep_k=3)
        self.assertEqual(keep.dtype, np.int64)
        np.testing.assert_array_equal(keep, np.array([1, 3, 5], dtype=np.int64))

        # Keep all returns full ascending range
        keep_all = rank_ffn_channels_np(rms, norms, keep_k=6)
        np.testing.assert_array_equal(keep_all, np.arange(6, dtype=np.int64))

        # Tie-breaking is deterministic (lower indices win) and NaNs are demoted
        rms_nan = np.array([1.0, np.nan, 1.0, 1.0])
        norms_nan = np.array([1.0, 10.0, 1.0, 1.0])
        keep_nan = rank_ffn_channels_np(rms_nan, norms_nan, keep_k=2)
        np.testing.assert_array_equal(keep_nan, np.array([0, 2], dtype=np.int64))

    def test_rank_ffn_channels_validation(self) -> None:
        with self.assertRaises(ValueError):
            rank_ffn_channels_np(np.ones(4), np.ones(5), keep_k=2)
        with self.assertRaises(ValueError):
            rank_ffn_channels_np(np.ones(4), np.ones(4), keep_k=0)
        with self.assertRaises(ValueError):
            rank_ffn_channels_np(np.ones(4), np.ones(4), keep_k=5)

    def test_solve_ridge_full_rank_reduces_mse_dramatically(self) -> None:
        rng = np.random.default_rng(123)
        n_tokens = 400
        d_inter = 128
        d_out = 64
        keep_k = 80

        # Correlated intermediate activations (so surviving channels can absorb pruned ones)
        latent = rng.standard_normal((n_tokens, 48))
        mixing = rng.standard_normal((48, d_inter))
        x_full = latent @ mixing + 0.15 * rng.standard_normal((n_tokens, d_inter))

        # Original down_proj weight (D_out, D_inter)
        w_down = rng.standard_normal((d_out, d_inter)) * 0.1
        y_true = x_full @ w_down.T

        rms_act = np.sqrt(np.mean(x_full**2, axis=0))
        col_norms = np.linalg.norm(w_down, axis=0)
        keep_idx = rank_ffn_channels_np(rms_act, col_norms, keep_k)

        x_p = x_full[:, keep_idx]
        w_naive = w_down[:, keep_idx]
        mse_naive = float(np.mean((x_p @ w_naive.T - y_true) ** 2))

        xtx = x_p.T @ x_p
        xty = x_p.T @ y_true
        w_ridge = solve_ridge_update_np(xtx, xty, rel_lambda=1e-3)

        self.assertEqual(w_ridge.shape, (d_out, keep_k))
        self.assertTrue(np.all(np.isfinite(w_ridge)))

        mse_ridge = float(np.mean((x_p @ w_ridge.T - y_true) ** 2))
        self.assertLess(mse_ridge, mse_naive * 0.25)

    def test_solve_ridge_collinear_rank_deficient_matrix(self) -> None:
        rng = np.random.default_rng(999)
        n_tokens = 256
        p = 64
        d_out = 32

        # Strictly rank-deficient features (rank = 16 out of 64)
        base = rng.standard_normal((n_tokens, 16))
        x_p = np.hstack([base, base * 2.0, -base * 0.5, base + 0.0])
        self.assertEqual(x_p.shape, (n_tokens, p))

        # Target depends on a noisy linear combination + pruned residual correlated with base
        w_orig = rng.standard_normal((d_out, p)) * 0.1
        extra_corr = base @ rng.standard_normal((16, d_out)) * 0.5
        y_true = x_p @ w_orig.T + extra_corr

        mse_naive = float(np.mean((x_p @ w_orig.T - y_true) ** 2))

        xtx = x_p.T @ x_p
        xty = x_p.T @ y_true
        w_ridge = solve_ridge_update_np(xtx, xty, rel_lambda=1e-3)

        self.assertEqual(w_ridge.shape, (d_out, p))
        self.assertTrue(np.all(np.isfinite(w_ridge)))

        mse_ridge = float(np.mean((x_p @ w_ridge.T - y_true) ** 2))
        self.assertLess(mse_ridge, mse_naive * 0.05)

    def test_solve_ridge_zero_matrix_safe(self) -> None:
        w = solve_ridge_update_np(np.zeros((16, 16)), np.zeros((16, 8)), rel_lambda=1e-3)
        self.assertEqual(w.shape, (8, 16))
        self.assertTrue(np.all(np.isfinite(w)))
        np.testing.assert_allclose(w, 0.0)

    def test_solve_residual_ridge_beats_naive_and_safe_under_huge_damping(self) -> None:
        rng = np.random.default_rng(2026)
        n_tokens = 320
        d_inter = 96
        d_out = 48
        keep_k = 64

        latent = rng.standard_normal((n_tokens, 36))
        x_full = latent @ rng.standard_normal((36, d_inter)) + 0.1 * rng.standard_normal(
            (n_tokens, d_inter)
        )
        w_down = rng.standard_normal((d_out, d_inter)) * 0.2
        y_true = x_full @ w_down.T

        rms_act = np.sqrt(np.mean(x_full**2, axis=0))
        col_norms = np.linalg.norm(w_down, axis=0)
        keep_idx = rank_ffn_channels_np(rms_act, col_norms, keep_k)

        x_p = x_full[:, keep_idx]
        w0 = w_down[:, keep_idx]
        mse_naive = float(np.mean((x_p @ w0.T - y_true) ** 2))

        xtx = x_p.T @ x_p
        xty = x_p.T @ y_true

        # 1. Normal damping: Residual Ridge strictly and dramatically beats naive slicing.
        w_res = solve_ridge_update_np(xtx, xty, rel_lambda=1e-3, w0=w0)
        self.assertEqual(w_res.shape, (d_out, keep_k))
        self.assertTrue(np.all(np.isfinite(w_res)))
        mse_res = float(np.mean((x_p @ w_res.T - y_true) ** 2))
        self.assertLess(mse_res, mse_naive * 0.25)

        # 2. Extreme damping (simulating massive BOS outlier damping):
        #    Residual Ridge smoothly approaches w0 (never blows up), whereas
        #    zero-centered Ridge shrinks toward 0 and blows up MSE!
        w_res_huge = solve_ridge_update_np(xtx, xty, rel_lambda=1e6, w0=w0)
        mse_res_huge = float(np.mean((x_p @ w_res_huge.T - y_true) ** 2))
        np.testing.assert_allclose(w_res_huge, w0, atol=1e-3)
        self.assertLessEqual(mse_res_huge, mse_naive + 1e-12)

        w_zero_huge = solve_ridge_update_np(xtx, xty, rel_lambda=1e6, w0=None)
        mse_zero_huge = float(np.mean((x_p @ w_zero_huge.T - y_true) ** 2))
        self.assertGreater(mse_zero_huge, mse_naive * 2.0)

        # 3. Shape mismatch on w0 raises ValueError
        with self.assertRaises(ValueError):
            solve_ridge_update_np(xtx, xty, rel_lambda=1e-3, w0=np.zeros((d_out + 1, keep_k)))


class TestPrunedConfigAndIOHelpers(unittest.TestCase):
    def test_build_and_validate_roundtrip_bf16_and_q4(self) -> None:
        widths = compute_layer_ffn_widths(28, 6144, 0.30, schedule="gentle_middle", align=64)
        cfg_bf16 = build_pruned_config(
            base_model="Qwen/Qwen3-1.7B",
            kept_layer_indices=list(range(28)),
            layer_intermediate_sizes=widths,
            layer_kv_heads=[8] * 28,
            layer_q_heads=[16] * 28,
            quantization=None,
            pruning_metadata={"schedule": "gentle_middle"},
        )
        roundtrip_bf16 = json.loads(json.dumps(cfg_bf16))
        validate_pruned_config(roundtrip_bf16)
        self.assertEqual(roundtrip_bf16["num_layers"], 28)
        self.assertIsNone(roundtrip_bf16["quantization"])

        cfg_q4 = build_pruned_config(
            base_model="Qwen/Qwen3-8B",
            kept_layer_indices=[0, 1, 2, 4, 5],
            layer_intermediate_sizes=[12288, 10240, 8192, 8192, 12288],
            layer_kv_heads=[8, 8, 6, 4, 8],
            layer_q_heads=[32, 32, 24, 16, 32],
            quantization={"bits": 4, "group_size": 64, "mode": "affine"},
        )
        roundtrip_q4 = json.loads(json.dumps(cfg_q4))
        validate_pruned_config(roundtrip_q4)
        self.assertEqual(PRUNED_CONFIG_FILENAME, "pruned_config.json")

    def test_validate_pruned_config_rejects_invalid_schemas(self) -> None:
        base = build_pruned_config(
            base_model="Qwen/Qwen3-1.7B",
            kept_layer_indices=[0, 1, 2],
            layer_intermediate_sizes=[4096, 3072, 4096],
            layer_kv_heads=[8, 8, 8],
            layer_q_heads=[16, 16, 16],
            quantization={"bits": 4, "group_size": 64},
        )

        # Missing required key
        bad_missing = dict(base)
        bad_missing.pop("layer_kv_heads")
        with self.assertRaises(ValueError):
            validate_pruned_config(bad_missing)

        # Non-increasing kept_layer_indices
        bad_order = dict(base, kept_layer_indices=[0, 2, 1])
        with self.assertRaises(ValueError):
            validate_pruned_config(bad_order)

        # GQA divisibility violation (16 not divisible by 6)
        bad_gqa = dict(base, layer_kv_heads=[8, 6, 8])
        with self.assertRaises(ValueError):
            validate_pruned_config(bad_gqa)

        # Unaligned intermediate_size for group_size=64
        bad_align = dict(base, layer_intermediate_sizes=[4096, 3070, 4096])
        with self.assertRaises(ValueError):
            validate_pruned_config(bad_align)

        # Invalid bit-width
        bad_bits = dict(base, quantization={"bits": 5, "group_size": 64})
        with self.assertRaises(ValueError):
            validate_pruned_config(bad_bits)

    def test_extract_qwen3_layer_specs_duck_typed(self) -> None:
        def make_layer(inter: int, n_q: int, n_kv: int) -> types.SimpleNamespace:
            return types.SimpleNamespace(
                self_attn=types.SimpleNamespace(
                    n_heads=n_q,
                    n_kv_heads=n_kv,
                    q_proj=types.SimpleNamespace(weight=np.zeros((n_q * 128, 2048), dtype=np.float16)),
                    k_proj=types.SimpleNamespace(weight=np.zeros((n_kv * 128, 2048), dtype=np.float16)),
                ),
                mlp=types.SimpleNamespace(
                    gate_proj=types.SimpleNamespace(weight=np.zeros((inter, 2048), dtype=np.float16)),
                    up_proj=types.SimpleNamespace(weight=np.zeros((inter, 2048), dtype=np.float16)),
                    down_proj=types.SimpleNamespace(weight=np.zeros((2048, inter), dtype=np.float16)),
                ),
            )

        mock_model = types.SimpleNamespace(
            args=types.SimpleNamespace(head_dim=128),
            layers=[make_layer(5760, 16, 8), make_layer(3840, 12, 6)],
        )
        specs = extract_qwen3_layer_specs(mock_model)
        self.assertEqual(specs["kept_layer_indices"], [0, 1])
        self.assertEqual(specs["layer_intermediate_sizes"], [5760, 3840])
        self.assertEqual(specs["layer_kv_heads"], [8, 6])
        self.assertEqual(specs["layer_q_heads"], [16, 12])

    def test_partition_weight_shards(self) -> None:
        weights = {
            "a": np.zeros((100,), dtype=np.uint8),
            "b": np.zeros((100,), dtype=np.uint8),
            "c": np.zeros((100,), dtype=np.uint8),
        }
        shards = _partition_weight_shards(weights, max_shard_bytes=220)
        self.assertEqual(len(shards), 2)
        self.assertEqual(set(shards[0].keys()) | set(shards[1].keys()), {"a", "b", "c"})


class TestCalibrationLoaderAndTokenizer(unittest.TestCase):
    def test_fallback_and_deterministic_shuffling(self) -> None:
        missing = "/tmp/nonexistent_illmined_calib_file_xyz.jsonl"
        texts_a = load_calibration_texts(path=missing, num_samples=20, seed=42)
        texts_b = load_calibration_texts(path=missing, num_samples=20, seed=42)
        texts_c = load_calibration_texts(path=missing, num_samples=20, seed=99)

        self.assertEqual(len(texts_a), 20)
        self.assertEqual(texts_a, texts_b)
        self.assertNotEqual(texts_a, texts_c)
        self.assertTrue(all(isinstance(t, str) and len(t) > 20 for t in texts_a))

    def test_jsonl_loading_with_english_anchors_and_hygiene_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            calib_file = Path(tmpdir) / "custom_calib.jsonl"
            records = [{"text": f"中文校准语料段落编号 {i} " * 20} for i in range(50)]
            calib_file.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )
            sampled = load_calibration_texts(
                path=str(calib_file),
                num_samples=20,
                seed=7,
                include_english_anchors=True,
            )
            self.assertEqual(len(sampled), 20)
            anchor_set = set(BUILTIN_ENGLISH_CALIBRATION_ANCHORS)
            self.assertGreaterEqual(len(anchor_set), 24)
            n_anchors = sum(1 for t in sampled if t in anchor_set)
            self.assertEqual(n_anchors, 7)  # ~35% of 20

            sampled_64 = load_calibration_texts(
                path=str(calib_file),
                num_samples=64,
                seed=42,
                include_english_anchors=True,
            )
            n_anchors_64 = sum(1 for t in sampled_64 if t in anchor_set)
            self.assertEqual(n_anchors_64, 22)  # round(64 * 0.35) = 22

            # Hygiene guard must reject eval benchmark files
            for forbidden in ("wikitext_test.txt", "hellaswag_val.jsonl", "question.jsonl"):
                with self.assertRaises(ValueError):
                    load_calibration_texts(path=str(Path(tmpdir) / forbidden), num_samples=4)

    def test_chatml_calibration_formatting_and_balanced_mix(self) -> None:
        class _Qwen3MockTokenizer:
            eos_token = "<|im_end|>"

            def apply_chat_template(
                self,
                messages: list[dict[str, str]],
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                enable_thinking: bool = True,
            ) -> str:
                assert not tokenize
                assert add_generation_prompt
                assert enable_thinking is False
                user_msg = messages[0]["content"]
                return (
                    f"<|im_start|>user\n{user_msg}<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )

        mock_tok = _Qwen3MockTokenizer()
        chat_samples = format_chatml_calibration_samples(mock_tok)
        self.assertGreaterEqual(len(BUILTIN_CHATML_QA_PAIRS), 16)
        self.assertEqual(len(chat_samples), len(BUILTIN_CHATML_QA_PAIRS))
        for sample, (u, a) in zip(chat_samples, BUILTIN_CHATML_QA_PAIRS):
            self.assertIn("<|im_start|>assistant\n<think>\n\n</think>\n\n", sample)
            self.assertIn(u, sample)
            self.assertIn(a.strip(), sample)
            self.assertTrue(sample.endswith("<|im_end|>"))

        # Fallback when tokenizer has no apply_chat_template
        minimal_samples = format_chatml_calibration_samples(
            types.SimpleNamespace(), pairs=[("Hi", "Hello there.")]
        )
        self.assertEqual(
            minimal_samples[0],
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello there.<|im_end|>",
        )

        # Verify ~25% ChatML + ~25% English prose + ~50% Chinese corpus split
        with tempfile.TemporaryDirectory() as tmpdir:
            calib_file = Path(tmpdir) / "zh_calib.jsonl"
            records = [{"text": f"中文校准文档编号 {i} " * 25} for i in range(100)]
            calib_file.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )
            mixed = load_calibration_texts(
                path=str(calib_file),
                num_samples=128,
                seed=42,
                include_english_anchors=True,
                tokenizer=mock_tok,
                chat_mix_ratio=0.25,
            )
            self.assertEqual(len(mixed), 128)
            anchor_set = set(BUILTIN_ENGLISH_CALIBRATION_ANCHORS)
            n_chat = sum(
                1 for t in mixed if "<|im_start|>assistant\n<think>\n\n</think>\n\n" in t
            )
            n_en = sum(1 for t in mixed if t in anchor_set)
            n_zh = sum(1 for t in mixed if t.startswith("中文校准文档编号"))
            self.assertEqual(n_chat, 32)  # 25%
            self.assertEqual(n_en, 32)  # 25%
            self.assertEqual(n_zh, 64)  # 50%

    def test_tokenize_calibration_batches_uniform_length(self) -> None:
        class _CharTokenizer:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [ord(ch) % 256 for ch in text]

        tok = _CharTokenizer()
        texts = load_calibration_texts(
            path="/tmp/nonexistent_illmined_calib_file_xyz.jsonl",
            num_samples=16,
            seed=42,
        )
        batches = tokenize_calibration_batches(tok, texts, seq_len=64, max_samples=12)
        self.assertEqual(len(batches), 12)
        for seq in batches:
            self.assertEqual(len(seq), 64)
            self.assertTrue(all(isinstance(x, int) for x in seq))

        # Tiny text fallback still produces valid uniform seq_len without crashing
        tiny = tokenize_calibration_batches(tok, ["hello world"], seq_len=32, max_samples=4)
        self.assertEqual(len(tiny), 1)
        self.assertEqual(len(tiny[0]), 32)


class TestCLIAndSyntaxCompilation(unittest.TestCase):
    def test_cli_parsers_zero_mlx(self) -> None:
        prune_args = build_prune_arg_parser().parse_args(
            [
                "--model",
                "Qwen/Qwen3-1.7B",
                "--ffn-prune-ratio",
                "0.30",
                "--schedule",
                "gentle_middle",
                "--quantize-bits",
                "4",
                "--group-size",
                "64",
                "--eval-after",
                "--eval-fast",
            ]
        )
        self.assertEqual(prune_args.ffn_prune_ratio, 0.30)
        self.assertEqual(prune_args.schedule, "gentle_middle")
        self.assertEqual(prune_args.quantize_bits, 4)
        self.assertEqual(prune_args.ridge_lambda, 0.05)
        self.assertEqual(prune_args.calib_samples, 128)
        self.assertEqual(prune_args.recon_steps, 0)
        self.assertEqual(prune_args.gqa_recon_steps, 0)
        self.assertEqual(prune_args.layer_recon_steps, 15)
        self.assertEqual(prune_args.recon_lr, 5e-5)
        self.assertEqual(prune_args.chat_mix_ratio, 0.25)
        self.assertTrue(prune_args.eval_after)

        sens_args = build_prune_arg_parser().parse_args(
            [
                "--model",
                "Qwen/Qwen3-8B",
                "--ffn-prune-ratio",
                "0.25",
                "--schedule",
                "sensitivity",
            ]
        )
        self.assertEqual(sens_args.schedule, "sensitivity")
        self.assertEqual(sens_args.recon_steps, 0)
        self.assertEqual(sens_args.gqa_recon_steps, 0)
        self.assertEqual(sens_args.layer_recon_steps, 15)
        self.assertTrue(callable(profile_qwen3_ffn_sensitivity))

        eval_args = build_eval_arg_parser().parse_args(["--model", "tmp/pruned_ckpt", "--fast"])
        self.assertEqual(eval_args.model, "tmp/pruned_ckpt")
        self.assertTrue(eval_args.fast)

    def test_py_compile_all_structural_pruning_modules(self) -> None:
        py_files = sorted((REPO_ROOT / "structural_pruning").rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 6)
        for py_file in py_files:
            py_compile.compile(str(py_file), doraise=True)


if __name__ == "__main__":
    unittest.main()

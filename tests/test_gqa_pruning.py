"""Sandboxed pure-Python/NumPy unit tests for Dimension 2 GQA pruning & joint GQA+FFN CLI.

Runs completely without a Metal GPU device (verifying zero top-level ``mlx``
imports across all schedule, index-slicing, ranking, Ridge, KV-cache, and CLI modules).
"""

from __future__ import annotations

import py_compile
import sys
import unittest
from pathlib import Path

import numpy as np

from structural_pruning.eval.metrics import estimate_kv_cache_bytes
from structural_pruning.ffn_pruner import solve_ridge_update_np
from structural_pruning.gqa_pruner import rank_gqa_groups_np
from structural_pruning.io import build_pruned_config
from structural_pruning.prune_cli import _default_output_dir, build_arg_parser
from structural_pruning.schedules import (
    SUPPORTED_GQA_SCHEDULES,
    compute_layer_ffn_widths,
    compute_layer_kv_heads,
    expand_gqa_keep_indices_np,
    validate_pruned_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestGQASchedules(unittest.TestCase):
    def test_gentle_middle_qwen3_1p7b_and_8b_exact_budget_and_protection(self) -> None:
        configs = [
            ("Qwen3-1.7B", 28, 8, 6, 15, 26),
            ("Qwen3-8B", 36, 8, 7, 20, 34),
        ]
        for name, num_layers, orig_kv, shallow_end, mid_split, deep_end in configs:
            for ratio in (0.0, 0.15, 0.25):
                with self.subTest(model=name, ratio=ratio):
                    kv_heads = compute_layer_kv_heads(
                        num_layers=num_layers,
                        orig_kv_heads=orig_kv,
                        target_kv_prune_ratio=ratio,
                        schedule="gentle_middle",
                    )
                    self.assertEqual(len(kv_heads), num_layers)
                    if ratio == 0.0:
                        self.assertEqual(kv_heads, [orig_kv] * num_layers)
                        continue

                    # Default min_kv_heads = max(2, 8 // 2) = 4
                    self.assertGreaterEqual(min(kv_heads), 4)
                    self.assertLessEqual(max(kv_heads), orig_kv)

                    # Shallow ~20% and last 2 layers MUST stay completely untouched
                    self.assertEqual(kv_heads[:shallow_end], [orig_kv] * shallow_end)
                    self.assertEqual(kv_heads[deep_end:], [orig_kv] * 2)

                    # Exact integer removal budget match
                    total_removed = num_layers * orig_kv - sum(kv_heads)
                    expected_removed = int(round(ratio * num_layers * orig_kv))
                    self.assertEqual(total_removed, expected_removed)

                    # Mid-deep (~55%..92%) pruned more heavily than middle (~20%..55%)
                    mean_mid = float(np.mean(kv_heads[shallow_end:mid_split]))
                    mean_mid_deep = float(np.mean(kv_heads[mid_split:deep_end]))
                    self.assertGreater(mean_mid, mean_mid_deep)

                    # Monotonic non-increasing ramp across the eligible band (middle -> mid-deep)
                    for i in range(shallow_end, deep_end - 1):
                        self.assertGreaterEqual(kv_heads[i], kv_heads[i + 1])

                    # At 15% global KV prune, smooth weighted spread keeps max per-layer
                    # cut <= 25% (min_kv >= 6, NEVER 4 or 5) and engages middle layers gently.
                    if ratio == 0.15:
                        self.assertGreaterEqual(min(kv_heads), 6)
                        self.assertLess(
                            min(kv_heads[shallow_end:mid_split]),
                            orig_kv,
                        )
                        self.assertEqual(
                            kv_heads[mid_split:deep_end],
                            [6] * (deep_end - mid_split),
                        )

    def test_uniform_and_linear_deep_schedules(self) -> None:
        for num_layers, orig_kv in ((28, 8), (36, 8)):
            for ratio in (0.15, 0.25, 0.35):
                expected_removed = int(round(ratio * num_layers * orig_kv))

                uni = compute_layer_kv_heads(
                    num_layers=num_layers,
                    orig_kv_heads=orig_kv,
                    target_kv_prune_ratio=ratio,
                    schedule="uniform",
                )
                self.assertEqual(num_layers * orig_kv - sum(uni), expected_removed)
                self.assertLessEqual(max(uni) - min(uni), 1)
                self.assertGreaterEqual(min(uni), 4)

                lin = compute_layer_kv_heads(
                    num_layers=num_layers,
                    orig_kv_heads=orig_kv,
                    target_kv_prune_ratio=ratio,
                    schedule="linear_deep",
                )
                self.assertEqual(num_layers * orig_kv - sum(lin), expected_removed)
                self.assertGreaterEqual(min(lin), 4)
                # Monotonic non-increasing KV heads with depth
                for i in range(num_layers - 1):
                    self.assertGreaterEqual(lin[i], lin[i + 1])
                self.assertGreater(lin[0], lin[-1])

    def test_custom_min_kv_heads_and_edge_cases(self) -> None:
        # Custom floor min_kv_heads=6 limits max removals per eligible layer to 2
        kv_floor6 = compute_layer_kv_heads(
            num_layers=28,
            orig_kv_heads=8,
            target_kv_prune_ratio=0.30,
            schedule="gentle_middle",
            min_kv_heads=6,
        )
        self.assertGreaterEqual(min(kv_floor6), 6)
        self.assertEqual(kv_floor6[:6], [8] * 6)
        self.assertEqual(kv_floor6[-2:], [8, 8])

        # Small layer counts
        self.assertEqual(compute_layer_kv_heads(2, 8, 0.25, "gentle_middle"), [8, 8])
        kv_3l = compute_layer_kv_heads(3, 8, 0.15, "gentle_middle")
        self.assertEqual(kv_3l[0], 8)
        self.assertEqual(kv_3l[2], 8)
        self.assertLess(kv_3l[1], 8)

        # Validation errors
        for bad_kwargs in (
            dict(num_layers=0, orig_kv_heads=8, target_kv_prune_ratio=0.15),
            dict(num_layers=28, orig_kv_heads=0, target_kv_prune_ratio=0.15),
            dict(num_layers=28, orig_kv_heads=8, target_kv_prune_ratio=-0.05),
            dict(num_layers=28, orig_kv_heads=8, target_kv_prune_ratio=1.0),
            dict(num_layers=28, orig_kv_heads=8, target_kv_prune_ratio=0.15, schedule="bad"),
            dict(num_layers=28, orig_kv_heads=8, target_kv_prune_ratio=0.15, min_kv_heads=0),
            dict(num_layers=28, orig_kv_heads=8, target_kv_prune_ratio=0.15, min_kv_heads=9),
        ):
            with self.assertRaises(ValueError):
                compute_layer_kv_heads(**bad_kwargs)


class TestExpandGQAIndicesAndRanking(unittest.TestCase):
    def test_expand_gqa_keep_indices_1p7b_and_8b(self) -> None:
        # Qwen3-1.7B: G=2 (16Q / 8KV), head_dim=128
        keep_kv_1p7 = [0, 2, 5, 7]
        res_1p7 = expand_gqa_keep_indices_np(keep_kv_1p7, heads_per_group=2, head_dim=128)
        self.assertEqual(set(res_1p7.keys()), {"kv_rows", "q_rows", "q_heads"})
        for arr in res_1p7.values():
            self.assertEqual(arr.dtype, np.int64)
            self.assertTrue(np.all(np.diff(arr) > 0))

        self.assertEqual(len(res_1p7["kv_rows"]), 4 * 128)
        self.assertEqual(len(res_1p7["q_rows"]), 4 * 2 * 128)
        self.assertEqual(len(res_1p7["q_heads"]), 4 * 2)
        self.assertEqual(len(res_1p7["kv_rows"]) % 64, 0)
        self.assertEqual(len(res_1p7["q_rows"]) % 64, 0)
        np.testing.assert_array_equal(
            res_1p7["q_heads"], np.array([0, 1, 4, 5, 10, 11, 14, 15], dtype=np.int64)
        )
        # Check exact boundary slices for group 2 -> kv [256..383], q [512..767]
        np.testing.assert_array_equal(
            res_1p7["kv_rows"][128:256], np.arange(256, 384, dtype=np.int64)
        )
        np.testing.assert_array_equal(
            res_1p7["q_rows"][256:512], np.arange(512, 768, dtype=np.int64)
        )

        # Qwen3-8B: G=4 (32Q / 8KV), head_dim=128
        keep_kv_8b = [1, 3, 6]
        res_8b = expand_gqa_keep_indices_np(keep_kv_8b, heads_per_group=4, head_dim=128)
        self.assertEqual(len(res_8b["kv_rows"]), 3 * 128)
        self.assertEqual(len(res_8b["q_rows"]), 3 * 4 * 128)
        self.assertEqual(len(res_8b["kv_rows"]) % 64, 0)
        self.assertEqual(len(res_8b["q_rows"]) % 64, 0)
        np.testing.assert_array_equal(
            res_8b["q_heads"],
            np.array([4, 5, 6, 7, 12, 13, 14, 15, 24, 25, 26, 27], dtype=np.int64),
        )
        # Group 3 -> kv [384..511], q [1536..2047]
        np.testing.assert_array_equal(
            res_8b["kv_rows"][128:256], np.arange(384, 512, dtype=np.int64)
        )
        np.testing.assert_array_equal(
            res_8b["q_rows"][512:1024], np.arange(1536, 2048, dtype=np.int64)
        )

    def test_expand_gqa_keep_indices_validation(self) -> None:
        with self.assertRaises(ValueError):
            expand_gqa_keep_indices_np([], heads_per_group=2, head_dim=128)
        with self.assertRaises(ValueError):
            expand_gqa_keep_indices_np([2, 1], heads_per_group=2, head_dim=128)
        with self.assertRaises(ValueError):
            expand_gqa_keep_indices_np([1, 1], heads_per_group=2, head_dim=128)
        with self.assertRaises(ValueError):
            expand_gqa_keep_indices_np([-1, 2], heads_per_group=2, head_dim=128)
        with self.assertRaises(ValueError):
            expand_gqa_keep_indices_np([0, 1], heads_per_group=0, head_dim=128)
        with self.assertRaises(ValueError):
            expand_gqa_keep_indices_np([0, 1], heads_per_group=2, head_dim=0)

    def test_rank_gqa_groups_exact_and_sorted(self) -> None:
        # Sq sums: [4, 25, 1, 64, 9, 49, 16, 36] -> top 4 are groups {3, 5, 7, 1} -> sorted [1, 3, 5, 7]
        sq_sums = np.array([4.0, 25.0, 1.0, 64.0, 9.0, 49.0, 16.0, 36.0])
        keep = rank_gqa_groups_np(sq_sums, keep_kv=4)
        self.assertEqual(keep.dtype, np.int64)
        np.testing.assert_array_equal(keep, np.array([1, 3, 5, 7], dtype=np.int64))

        # Keep all returns full ascending range
        np.testing.assert_array_equal(
            rank_gqa_groups_np(sq_sums, keep_kv=8), np.arange(8, dtype=np.int64)
        )

        # NaNs demoted and ties broken deterministically by lower group index
        sq_ties = np.array([10.0, np.nan, 10.0, 10.0])
        np.testing.assert_array_equal(
            rank_gqa_groups_np(sq_ties, keep_kv=2), np.array([0, 2], dtype=np.int64)
        )

        with self.assertRaises(ValueError):
            rank_gqa_groups_np(np.ones((2, 4)), keep_kv=2)
        with self.assertRaises(ValueError):
            rank_gqa_groups_np(sq_sums, keep_kv=0)
        with self.assertRaises(ValueError):
            rank_gqa_groups_np(sq_sums, keep_kv=9)


class TestSyntheticGQASlicingAndResidualRidge(unittest.TestCase):
    def test_end_to_end_numpy_gqa_slicing_and_residual_ridge_beats_naive(self) -> None:
        rng = np.random.default_rng(202612)
        n_tokens = 384
        orig_kv = 8
        heads_per_group = 2  # Qwen3-1.7B GQA ratio
        head_dim = 16
        group_width = heads_per_group * head_dim  # 32
        q_dim = orig_kv * group_width  # 256
        d_model = 96
        keep_kv = 5

        # Construct correlated pre-o_proj attention activations across GQA groups so
        # surviving groups can linearly compensate pruned groups via o_proj Ridge.
        latent = rng.standard_normal((n_tokens, 64))
        group_scales = np.array([1.2, 0.3, 1.5, 0.25, 1.8, 0.35, 1.1, 1.4])
        attn_concat = np.zeros((n_tokens, q_dim), dtype=np.float64)
        for g in range(orig_kv):
            proj_g = rng.standard_normal((64, group_width))
            c0, c1 = g * group_width, (g + 1) * group_width
            attn_concat[:, c0:c1] = group_scales[g] * (
                latent @ proj_g + 0.1 * rng.standard_normal((n_tokens, group_width))
            )

        w_o = rng.standard_normal((d_model, q_dim)) * 0.1
        y_attn_true = attn_concat @ w_o.T

        # Pass 1: exact group output-perturbation squared norm scoring
        group_sq_sums = np.zeros((orig_kv,), dtype=np.float64)
        for g in range(orig_kv):
            c0, c1 = g * group_width, (g + 1) * group_width
            contrib_g = attn_concat[:, c0:c1] @ w_o[:, c0:c1].T
            group_sq_sums[g] = float(np.sum(contrib_g * contrib_g))

        keep_kv_idx = rank_gqa_groups_np(group_sq_sums, keep_kv=keep_kv)
        # Weak groups {1, 3, 5} should be pruned; strong groups {0, 2, 4, 6, 7} kept
        np.testing.assert_array_equal(keep_kv_idx, np.array([0, 2, 4, 6, 7], dtype=np.int64))

        idx_map = expand_gqa_keep_indices_np(
            keep_kv_idx, heads_per_group=heads_per_group, head_dim=head_dim
        )
        q_rows = idx_map["q_rows"]

        # Pass 2: naive slice vs Putri Residual Ridge on o_proj
        a_p = attn_concat[:, q_rows]
        w_o_naive = w_o[:, q_rows]
        mse_naive = float(np.mean((a_p @ w_o_naive.T - y_attn_true) ** 2))

        xtx = a_p.T @ a_p
        xty = a_p.T @ y_attn_true
        w_o_ridge = solve_ridge_update_np(xtx, xty, rel_lambda=0.05, w0=w_o_naive)
        self.assertEqual(w_o_ridge.shape, (d_model, keep_kv * group_width))
        self.assertTrue(np.all(np.isfinite(w_o_ridge)))

        mse_ridge = float(np.mean((a_p @ w_o_ridge.T - y_attn_true) ** 2))
        self.assertLess(mse_ridge, mse_naive * 0.25)

        # Residual Ridge stability under extreme damping (anchored at w_o_naive)
        w_o_damped = solve_ridge_update_np(xtx, xty, rel_lambda=1e6, w0=w_o_naive)
        mse_damped = float(np.mean((a_p @ w_o_damped.T - y_attn_true) ** 2))
        np.testing.assert_allclose(w_o_damped, w_o_naive, atol=1e-3)
        self.assertLessEqual(mse_damped, mse_naive + 1e-12)


class TestKVCacheAndConfigIntegration(unittest.TestCase):
    def test_kv_cache_bytes_reduction_matches_gqa_schedule(self) -> None:
        for num_layers, orig_kv, G in ((28, 8, 2), (36, 8, 4)):
            orig_kv_list = [orig_kv] * num_layers
            base_bytes = estimate_kv_cache_bytes(
                orig_kv_list, head_dim=128, seq_len=4096, dtype_bytes=2
            )
            for ratio in (0.15, 0.25):
                pruned_kv_list = compute_layer_kv_heads(
                    num_layers=num_layers,
                    orig_kv_heads=orig_kv,
                    target_kv_prune_ratio=ratio,
                    schedule="gentle_middle",
                )
                pruned_bytes = estimate_kv_cache_bytes(
                    pruned_kv_list, head_dim=128, seq_len=4096, dtype_bytes=2
                )
                realized_kv_reduction = 1.0 - (pruned_bytes / base_bytes)
                expected_kv_reduction = 1.0 - (sum(pruned_kv_list) / sum(orig_kv_list))
                self.assertAlmostEqual(realized_kv_reduction, expected_kv_reduction, places=12)
                self.assertLess(abs(realized_kv_reduction - ratio), 0.01)

                # Heterogeneous joint GQA+FFN pruned_config validates cleanly for 4-bit g64
                widths = compute_layer_ffn_widths(
                    num_layers=num_layers,
                    orig_intermediate=6144 if num_layers == 28 else 12288,
                    target_prune_ratio=0.20,
                    schedule="gentle_middle",
                    align=64,
                )
                cfg = build_pruned_config(
                    base_model="Qwen/Qwen3-1.7B" if num_layers == 28 else "Qwen/Qwen3-8B",
                    kept_layer_indices=list(range(num_layers)),
                    layer_intermediate_sizes=widths,
                    layer_kv_heads=pruned_kv_list,
                    layer_q_heads=[kv * G for kv in pruned_kv_list],
                    quantization={"bits": 4, "group_size": 64, "mode": "affine"},
                )
                validate_pruned_config(cfg)


class TestGQACLIParsingAndSyntax(unittest.TestCase):
    def test_cli_gqa_only_and_joint_flags_zero_mlx(self) -> None:
        parser = build_arg_parser()

        # GQA-only flags (explicit --ffn-prune-ratio 0.0 and omitted)
        gqa_only = parser.parse_args(
            [
                "--model",
                "Qwen/Qwen3-1.7B",
                "--gqa-prune-ratio",
                "0.15",
                "--gqa-schedule",
                "gentle_middle",
                "--gqa-recon-steps",
                "15",
                "--quantize-bits",
                "4",
            ]
        )
        self.assertEqual(gqa_only.ffn_prune_ratio, 0.0)
        self.assertEqual(gqa_only.gqa_prune_ratio, 0.15)
        self.assertEqual(gqa_only.gqa_schedule, "gentle_middle")
        self.assertIsNone(gqa_only.min_kv_heads)
        self.assertEqual(gqa_only.gqa_recon_steps, 15)
        self.assertEqual(gqa_only.ridge_lambda, 0.05)
        self.assertEqual(gqa_only.calib_samples, 128)
        self.assertEqual(gqa_only.chat_mix_ratio, 0.25)

        # Joint GQA + FFN flags
        joint = parser.parse_args(
            [
                "--model",
                "Qwen/Qwen3-1.7B",
                "--gqa-prune-ratio",
                "0.15",
                "--gqa-schedule",
                "linear_deep",
                "--min-kv-heads",
                "4",
                "--gqa-recon-steps",
                "10",
                "--ffn-prune-ratio",
                "0.20",
                "--schedule",
                "gentle_middle",
                "--recon-steps",
                "25",
                "--quantize-bits",
                "4",
                "--eval-after",
                "--eval-fast",
            ]
        )
        self.assertEqual(joint.gqa_prune_ratio, 0.15)
        self.assertEqual(joint.gqa_schedule, "linear_deep")
        self.assertEqual(joint.min_kv_heads, 4)
        self.assertEqual(joint.gqa_recon_steps, 10)
        self.assertEqual(joint.ffn_prune_ratio, 0.20)
        self.assertEqual(joint.recon_steps, 25)
        self.assertTrue(joint.eval_after)

        # Default output directory naming for GQA-only, FFN-only, and Joint
        self.assertIn(
            "_gqa15_gentle_middle_q4",
            _default_output_dir("Qwen/Qwen3-1.7B", 0.0, "gentle_middle", 4, 0.15, "gentle_middle"),
        )
        self.assertIn(
            "_gqa15_ffn20_gentle_middle_q4",
            _default_output_dir("Qwen/Qwen3-1.7B", 0.20, "gentle_middle", 4, 0.15, "gentle_middle"),
        )
        self.assertIn(
            "_ffn25_gentle_middle_bf16",
            _default_output_dir("Qwen/Qwen3-1.7B", 0.25, "gentle_middle", None, 0.0, "gentle_middle"),
        )

        # Verify zero top-level mlx import across all pure modules
        self.assertNotIn("mlx", sys.modules)
        self.assertEqual(SUPPORTED_GQA_SCHEDULES, ("gentle_middle", "uniform", "linear_deep"))

    def test_py_compile_all_gqa_and_pruning_files(self) -> None:
        targets = [
            REPO_ROOT / "structural_pruning" / "__init__.py",
            REPO_ROOT / "structural_pruning" / "schedules.py",
            REPO_ROOT / "structural_pruning" / "ffn_pruner.py",
            REPO_ROOT / "structural_pruning" / "gqa_pruner.py",
            REPO_ROOT / "structural_pruning" / "prune_cli.py",
            REPO_ROOT / "tests" / "test_gqa_pruning.py",
        ]
        for path in targets:
            self.assertTrue(path.is_file(), f"Missing file: {path}")
            py_compile.compile(str(path), doraise=True)


if __name__ == "__main__":
    unittest.main()

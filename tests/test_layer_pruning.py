"""Sandboxed pure-Python/NumPy unit tests for Dimension 3 deep layer pruning & 3D CLI.

Runs completely without a Metal GPU device (verifying zero top-level ``mlx``
imports across ``layer_pruner``, ``prune_cli``, ``io``, ``schedules``, and ``eval.metrics``).
"""

from __future__ import annotations

import py_compile
import sys
import unittest
from pathlib import Path

import numpy as np

from structural_pruning.eval.metrics import estimate_kv_cache_bytes
from structural_pruning.io import build_pruned_config
from structural_pruning.layer_pruner import (
    compute_block_influence_np,
    compute_prune_and_comp_scale_np,
    select_layer_to_drop_np,
)
from structural_pruning.prune_cli import (
    _default_output_dir,
    build_arg_parser,
    main as prune_cli_main,
)
from structural_pruning.schedules import (
    compute_layer_ffn_widths,
    compute_layer_kv_heads,
    validate_pruned_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestBlockInfluence(unittest.TestCase):
    def test_identity_orthogonal_antipodal_and_clamping(self) -> None:
        # Identity transformation: cos_sim == 1.0 for every token -> BI == 0.0
        self.assertAlmostEqual(compute_block_influence_np(256.0, 256), 0.0, places=12)

        # Orthogonal transformation: cos_sim == 0.0 -> BI == 1.0
        self.assertAlmostEqual(compute_block_influence_np(0.0, 256), 1.0, places=12)

        # Antipodal transformation: cos_sim == -1.0 -> BI == 2.0
        self.assertAlmostEqual(compute_block_influence_np(-256.0, 256), 2.0, places=12)

        # Intermediate value: mean cos_sim = 0.85 -> BI = 0.15
        self.assertAlmostEqual(compute_block_influence_np(0.85 * 100, 100), 0.15, places=12)

        # Clamping slight float overshoots cleanly to [0.0, 2.0]
        self.assertEqual(compute_block_influence_np(100.0 + 1e-4, 100), 0.0)
        self.assertEqual(compute_block_influence_np(-100.0 - 1e-4, 100), 2.0)

        # Zero-token & non-finite safety
        self.assertEqual(compute_block_influence_np(0.0, 0), 1.0)
        self.assertEqual(compute_block_influence_np(float("nan"), 128), 1.0)
        self.assertEqual(compute_block_influence_np(float("inf"), 128), 0.0)
        self.assertEqual(compute_block_influence_np(float("-inf"), 128), 2.0)

    def test_synthetic_token_vectors_match_analytical_bi(self) -> None:
        rng = np.random.default_rng(7)
        h_in = rng.standard_normal((4, 32, 64))
        total_tokens = h_in.shape[0] * h_in.shape[1]

        def _cos_sum(x: np.ndarray, y: np.ndarray) -> float:
            dot = np.sum(x * y, axis=-1)
            nx = np.linalg.norm(x, axis=-1)
            ny = np.linalg.norm(y, axis=-1)
            return float(np.sum(dot / (nx * ny + 1e-8)))

        # Identity: h_out = 2.5 * h_in (positive rescaling preserves direction -> BI == 0)
        self.assertAlmostEqual(
            compute_block_influence_np(_cos_sum(h_in, 2.5 * h_in), total_tokens),
            0.0,
            places=6,
        )

        # Antipodal: h_out = -h_in -> BI == 2.0
        self.assertAlmostEqual(
            compute_block_influence_np(_cos_sum(h_in, -h_in), total_tokens),
            2.0,
            places=6,
        )

        # Exact orthogonal shift: construct u orthogonal to h_in per token
        u = rng.standard_normal(h_in.shape)
        proj = (
            np.sum(u * h_in, axis=-1, keepdims=True)
            / np.sum(h_in * h_in, axis=-1, keepdims=True)
        ) * h_in
        u_orth = u - proj
        self.assertAlmostEqual(
            compute_block_influence_np(_cos_sum(h_in, u_orth), total_tokens),
            1.0,
            places=6,
        )


class TestLayerSelectionAndIterativeShrinking(unittest.TestCase):
    def test_protection_bands_on_28l_and_36l(self) -> None:
        # Qwen3-1.7B (28L): default protect_first = max(4, round(0.45 * 28)) = 13 -> L0..L12 protected
        # default protect_last = 2 -> L26..L27 protected; eligible = L13..L25
        orig_28 = list(range(28))
        bi_28 = [0.50] * 28
        # Put artificially tiny BI=0.001 in protected shallow, middle, and final-2 layers
        for p in list(range(0, 13)) + [26, 27]:
            bi_28[p] = 0.001
        bi_28[22] = 0.08  # lowest inside eligible band [13..25]
        bi_28[20] = 0.12

        pos = select_layer_to_drop_np(bi_28, orig_28, orig_num_layers=28)
        self.assertEqual(pos, 22)
        self.assertEqual(orig_28[pos], 22)

        # Qwen3-8B (36L): default protect_first = max(4, round(0.45 * 36)) = 16 -> L0..L15 protected
        # default protect_last = 2 -> L34..L35 protected; eligible = L16..L33
        orig_36 = list(range(36))
        bi_36 = [0.40] * 36
        for p in list(range(0, 16)) + [34, 35]:
            bi_36[p] = 0.0
        bi_36[29] = 0.07
        pos36 = select_layer_to_drop_np(bi_36, orig_36, orig_num_layers=36)
        self.assertEqual(pos36, 29)
        self.assertEqual(orig_36[pos36], 29)

    def test_deterministic_tie_breaking_prefers_deeper_original_layer(self) -> None:
        orig_indices = list(range(28))
        bi = [0.5] * 28
        bi[15] = 0.10
        bi[21] = 0.10
        bi[24] = 0.10
        pos = select_layer_to_drop_np(bi, orig_indices, orig_num_layers=28)
        self.assertEqual(pos, 24)
        self.assertEqual(orig_indices[pos], 24)

    def test_sequential_iterative_shrinking_preserves_original_indices(self) -> None:
        orig_num_layers = 28
        kept = list(range(orig_num_layers))
        # Assign distinct BI per original layer so we know exact drop order: 23, 21, 24, 19
        bi_by_orig = {i: 0.50 for i in range(orig_num_layers)}
        for i in list(range(13)) + [26, 27]:
            bi_by_orig[i] = 0.001  # protected -> must never be selected
        bi_by_orig[23] = 0.05
        bi_by_orig[21] = 0.06
        bi_by_orig[24] = 0.07
        bi_by_orig[19] = 0.08

        dropped: list[int] = []
        for expected_orig in (23, 21, 24, 19):
            cur_bi = [bi_by_orig[orig_idx] for orig_idx in kept]
            drop_pos = select_layer_to_drop_np(
                bi_scores=cur_bi,
                original_indices=kept,
                orig_num_layers=orig_num_layers,
            )
            dropped_orig = kept.pop(drop_pos)
            dropped.append(dropped_orig)
            self.assertEqual(dropped_orig, expected_orig)

        self.assertEqual(dropped, [23, 21, 24, 19])
        self.assertEqual(len(kept), 24)
        # Protected shallow+middle L0..L12 and final L26..L27 remain completely intact
        self.assertEqual(kept[:13], list(range(13)))
        self.assertEqual(kept[-2:], [26, 27])
        self.assertTrue(all(kept[i] < kept[i + 1] for i in range(len(kept) - 1)))

    def test_max_consecutive_drops_prevents_three_adjacent_layers(self) -> None:
        # Qwen3-8B (36L): orig 30 and orig 31 are already dropped.
        # Even though orig 32 has the lowest BI (0.01) and orig 29 has 0.02,
        # default max_consecutive_drops=2 MUST skip both 32 and 29 and pick 27!
        orig_num_layers = 36
        kept = [i for i in range(orig_num_layers) if i not in {30, 31}]
        bi_by_orig = {i: 0.50 for i in kept}
        bi_by_orig[32] = 0.01
        bi_by_orig[29] = 0.02
        bi_by_orig[27] = 0.08
        cur_bi = [bi_by_orig[i] for i in kept]

        pos = select_layer_to_drop_np(
            bi_scores=cur_bi,
            original_indices=kept,
            orig_num_layers=orig_num_layers,
        )
        self.assertEqual(kept[pos], 27)

        # Bridging case: orig 28 and orig 30 already dropped -> orig 29 would
        # form a 3-consecutive run [28, 29, 30] and must be skipped.
        kept_bridge = [i for i in range(orig_num_layers) if i not in {28, 30}]
        bi_bridge = {i: 0.50 for i in kept_bridge}
        bi_bridge[29] = 0.01
        bi_bridge[25] = 0.09
        pos_bridge = select_layer_to_drop_np(
            bi_scores=[bi_bridge[i] for i in kept_bridge],
            original_indices=kept_bridge,
            orig_num_layers=orig_num_layers,
        )
        self.assertEqual(kept_bridge[pos_bridge], 25)

        # Graceful fallback when EVERY remaining eligible layer violates max_consecutive_drops
        kept_fallback = [0, 1, 2, 3, 4, 7]  # 8L with 5 and 6 already dropped, only 4 eligible
        pos_fallback = select_layer_to_drop_np(
            bi_scores=[0.5, 0.5, 0.5, 0.5, 0.05, 0.5],
            original_indices=kept_fallback,
            orig_num_layers=8,
            protect_first=4,
            protect_last=1,
            max_consecutive_drops=2,
        )
        self.assertEqual(kept_fallback[pos_fallback], 4)

    def test_exhausted_budget_and_validation_errors(self) -> None:
        # 8-layer model with protect_first=4, protect_last=2 -> only [4, 5] eligible
        kept = list(range(8))
        for _ in range(2):
            pos = select_layer_to_drop_np([0.2] * len(kept), kept, orig_num_layers=8)
            kept.pop(pos)
        self.assertEqual(kept, [0, 1, 2, 3, 6, 7])

        # Next drop has zero eligible layers -> MUST raise ValueError
        with self.assertRaises(ValueError):
            select_layer_to_drop_np([0.2] * len(kept), kept, orig_num_layers=8)

        # Malformed inputs
        with self.assertRaises(ValueError):
            select_layer_to_drop_np([], [], orig_num_layers=28)
        with self.assertRaises(ValueError):
            select_layer_to_drop_np([0.1, 0.2], [0], orig_num_layers=28)
        with self.assertRaises(ValueError):
            select_layer_to_drop_np([0.1], [0], orig_num_layers=0)
        with self.assertRaises(ValueError):
            select_layer_to_drop_np([0.1], [0], orig_num_layers=28, protect_first=-1)
        with self.assertRaises(ValueError):
            select_layer_to_drop_np([0.1], [0], orig_num_layers=28, protect_last=-1)
        with self.assertRaises(ValueError):
            select_layer_to_drop_np(
                [0.1] * 28, list(range(28)), orig_num_layers=28, max_consecutive_drops=0
            )
        with self.assertRaises(ValueError):
            select_layer_to_drop_np(
                [0.1] * 28, list(range(28)), orig_num_layers=28, max_consecutive_drops=True
            )


class TestPruneAndCompScale(unittest.TestCase):
    def test_exact_closed_form_mse_minimization_on_synthetic_vectors(self) -> None:
        rng = np.random.default_rng(20261223)
        h_in = rng.standard_normal((8, 64, 128))
        delta = rng.standard_normal((8, 64, 128)) * 0.2
        true_alpha = 1.27
        noise = rng.standard_normal((8, 64, 128)) * 0.02
        h_target = h_in + true_alpha * delta + noise

        target_diff = h_target - h_in
        dot_val = float(np.sum(delta * target_diff))
        sq_val = float(np.sum(delta * delta))

        alpha = compute_prune_and_comp_scale_np(dot_val, sq_val)
        self.assertAlmostEqual(alpha, true_alpha, delta=0.01)

        mse_unscaled = float(np.mean((h_in + 1.0 * delta - h_target) ** 2))
        mse_comp = float(np.mean((h_in + alpha * delta - h_target) ** 2))
        self.assertLess(mse_comp, mse_unscaled * 0.2)

        # Verify closed-form alpha beats every nearby point on a fine grid
        for cand in np.linspace(0.75, 1.50, 151):
            mse_cand = float(np.mean((h_in + cand * delta - h_target) ** 2))
            self.assertLessEqual(mse_comp, mse_cand + 1e-12)

    def test_clamping_and_zero_norm_safety(self) -> None:
        # Clamped to upper bound 1.50
        self.assertEqual(compute_prune_and_comp_scale_np(25.0, 10.0), 1.50)
        # Clamped to lower bound 0.75
        self.assertEqual(compute_prune_and_comp_scale_np(2.0, 10.0), 0.75)
        self.assertEqual(compute_prune_and_comp_scale_np(-5.0, 10.0), 0.75)
        # Custom bounds
        self.assertAlmostEqual(
            compute_prune_and_comp_scale_np(18.0, 10.0, min_scale=0.5, max_scale=2.0),
            1.8,
            places=12,
        )
        # Zero-norm and non-finite fallbacks return 1.0
        self.assertEqual(compute_prune_and_comp_scale_np(1.0, 0.0), 1.0)
        self.assertEqual(compute_prune_and_comp_scale_np(1.0, 1e-15), 1.0)
        self.assertEqual(compute_prune_and_comp_scale_np(float("nan"), 10.0), 1.0)
        self.assertEqual(compute_prune_and_comp_scale_np(10.0, float("inf")), 1.0)
        with self.assertRaises(ValueError):
            compute_prune_and_comp_scale_np(10.0, 10.0, min_scale=1.6, max_scale=1.2)


class Test3DConfigAndCompoundKVCacheReduction(unittest.TestCase):
    def test_non_contiguous_kept_layers_3d_config_and_compound_kv_reduction(self) -> None:
        # Simulate Qwen3-1.7B: 28L -> drop L22 & L23 (26 surviving layers)
        # + 10% GQA pruning on surviving 26L + 15% 64-aligned FFN pruning + 4-bit g64
        orig_layers = 28
        orig_kv = 8
        gqa_ratio_g = 2
        head_dim = 128
        orig_inter = 6144

        dropped = {22, 23}
        kept_indices = [i for i in range(orig_layers) if i not in dropped]
        self.assertEqual(len(kept_indices), 26)

        surviving_kv_heads = compute_layer_kv_heads(
            num_layers=len(kept_indices),
            orig_kv_heads=orig_kv,
            target_kv_prune_ratio=0.10,
            schedule="gentle_middle",
        )
        surviving_q_heads = [kv * gqa_ratio_g for kv in surviving_kv_heads]
        surviving_widths = compute_layer_ffn_widths(
            num_layers=len(kept_indices),
            orig_intermediate=orig_inter,
            target_prune_ratio=0.15,
            schedule="gentle_middle",
            align=64,
        )

        cfg = build_pruned_config(
            base_model="Qwen/Qwen3-1.7B",
            kept_layer_indices=kept_indices,
            layer_intermediate_sizes=surviving_widths,
            layer_kv_heads=surviving_kv_heads,
            layer_q_heads=surviving_q_heads,
            quantization={"bits": 4, "group_size": 64, "mode": "affine"},
            pruning_metadata={
                "drop_layers": 2,
                "dropped_original_layers": sorted(dropped),
            },
        )
        validate_pruned_config(cfg)
        self.assertEqual(cfg["num_layers"], 26)
        self.assertEqual(cfg["kept_layer_indices"], kept_indices)
        self.assertNotIn(22, cfg["kept_layer_indices"])
        self.assertNotIn(23, cfg["kept_layer_indices"])

        # Compound KV cache reduction: Layer Drop + GQA Head Pruning
        kv_bytes_orig = estimate_kv_cache_bytes(
            [orig_kv] * orig_layers, head_dim=head_dim, seq_len=4096, dtype_bytes=2
        )
        kv_bytes_after_layer = estimate_kv_cache_bytes(
            [orig_kv] * len(kept_indices), head_dim=head_dim, seq_len=4096, dtype_bytes=2
        )
        kv_bytes_3d = estimate_kv_cache_bytes(
            surviving_kv_heads, head_dim=head_dim, seq_len=4096, dtype_bytes=2
        )

        layer_kv_red = 1.0 - (kv_bytes_after_layer / kv_bytes_orig)
        gqa_kv_red = 1.0 - (kv_bytes_3d / kv_bytes_after_layer)
        total_kv_red = 1.0 - (kv_bytes_3d / kv_bytes_orig)
        expected_compound = 1.0 - (1.0 - layer_kv_red) * (1.0 - gqa_kv_red)

        self.assertAlmostEqual(layer_kv_red, 2.0 / 28.0, places=12)
        self.assertAlmostEqual(total_kv_red, expected_compound, places=12)
        self.assertGreater(total_kv_red, layer_kv_red)
        self.assertGreater(total_kv_red, gqa_kv_red)


class Test3DCLIFlagsAndZeroMLXImport(unittest.TestCase):
    def test_layer_only_and_full_3d_cli_flags(self) -> None:
        parser = build_arg_parser()

        # Layer-only flags
        layer_only = parser.parse_args(
            [
                "--model",
                "Qwen/Qwen3-1.7B",
                "--drop-layers",
                "2",
                "--quantize-bits",
                "4",
            ]
        )
        self.assertEqual(layer_only.drop_layers, 2)
        self.assertIsNone(layer_only.layer_protect_first)
        self.assertEqual(layer_only.layer_protect_last, 2)
        self.assertFalse(layer_only.no_magnitude_comp)
        self.assertEqual(layer_only.layer_recon_steps, 15)
        self.assertEqual(layer_only.gqa_prune_ratio, 0.0)
        self.assertEqual(layer_only.ffn_prune_ratio, 0.0)

        # Full 3D flags with custom protection and --no-magnitude-comp
        full_3d = parser.parse_args(
            [
                "--model",
                "Qwen/Qwen3-1.7B",
                "--drop-layers",
                "2",
                "--layer-protect-first",
                "14",
                "--layer-protect-last",
                "3",
                "--no-magnitude-comp",
                "--layer-recon-steps",
                "10",
                "--gqa-prune-ratio",
                "0.10",
                "--gqa-schedule",
                "gentle_middle",
                "--gqa-recon-steps",
                "15",
                "--ffn-prune-ratio",
                "0.15",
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
        self.assertEqual(full_3d.drop_layers, 2)
        self.assertEqual(full_3d.layer_protect_first, 14)
        self.assertEqual(full_3d.layer_protect_last, 3)
        self.assertTrue(full_3d.no_magnitude_comp)
        self.assertEqual(full_3d.layer_recon_steps, 10)
        self.assertEqual(full_3d.gqa_prune_ratio, 0.10)
        self.assertEqual(full_3d.ffn_prune_ratio, 0.15)
        self.assertTrue(full_3d.eval_after)

        # Default output directory naming for Layer-only & Full 3D
        self.assertIn(
            "_drop2l_q4",
            _default_output_dir(
                "Qwen/Qwen3-1.7B", 0.0, "gentle_middle", 4, 0.0, "gentle_middle", drop_layers=2
            ),
        )
        self.assertIn(
            "_drop2l_gqa10_ffn15_gentle_middle_q4",
            _default_output_dir(
                "Qwen/Qwen3-1.7B", 0.15, "gentle_middle", 4, 0.10, "gentle_middle", drop_layers=2
            ),
        )

        # Validation rejects empty pruning spec and negative --drop-layers before importing mlx
        with self.assertRaises(ValueError):
            prune_cli_main(["--drop-layers", "0", "--gqa-prune-ratio", "0", "--ffn-prune-ratio", "0"])
        with self.assertRaises(ValueError):
            prune_cli_main(["--drop-layers", "-1"])

        # Strict zero top-level mlx import check
        self.assertNotIn("mlx", sys.modules)
        self.assertNotIn("mlx_lm", sys.modules)

    def test_py_compile_all_layer_and_3d_files(self) -> None:
        targets = [
            REPO_ROOT / "structural_pruning" / "__init__.py",
            REPO_ROOT / "structural_pruning" / "io.py",
            REPO_ROOT / "structural_pruning" / "layer_pruner.py",
            REPO_ROOT / "structural_pruning" / "prune_cli.py",
            REPO_ROOT / "tests" / "test_layer_pruning.py",
        ]
        for path in targets:
            self.assertTrue(path.is_file(), f"Missing file: {path}")
            py_compile.compile(str(path), doraise=True)


if __name__ == "__main__":
    unittest.main()

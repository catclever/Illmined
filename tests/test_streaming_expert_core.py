"""Pure-CPU unit tests for ``streaming_expert`` (zero Metal GPU dependency)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from streaming_expert.clustering import (
    blend_multiturn_expert_scores_np,
    blend_prompt_and_prior_scores_np,
    cluster_ffn_neurons_np,
    compute_layer_keep_counts_np,
    compute_output_scale_alpha_np,
    compute_token_weights_np,
    plan_hot_swap_np,
    score_experts_from_act_sq_np,
    should_use_dense_turn_prefill,
    validate_expert_partition,
)
from streaming_expert.engine import StreamingConfig
from streaming_expert.eval_streaming import load_opengen_prompts, render_eval_markdown
from streaming_expert.exporter import choose_num_experts
from streaming_expert.store import (
    EXPERT_TENSOR_NAMES,
    ExpertShardReader,
    pack_layer_experts_bin,
)


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


class TestLazyImportPurity(unittest.TestCase):
    def test_zero_top_level_mlx_imports(self) -> None:
        code = (
            "import sys; "
            "import streaming_expert; "
            "import streaming_expert.clustering; "
            "import streaming_expert.store; "
            "import streaming_expert.exporter; "
            "import streaming_expert.engine; "
            "import streaming_expert.eval_streaming; "
            "loaded = [m for m in sys.modules if m == 'mlx' or m.startswith('mlx.') or m == 'mlx_lm' or m.startswith('mlx_lm.')]; "
            "assert not loaded, f'Unexpected MLX imports: {loaded}'"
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
            msg=f"Lazy import purity failed:\nstdout={proc.stdout}\nstderr={proc.stderr}",
        )


class TestClusteringAndPartitioning(unittest.TestCase):
    def test_validate_and_choose_expert_partition(self) -> None:
        self.assertEqual(validate_expert_partition(12288, 64, group_size=64), 192)
        self.assertEqual(validate_expert_partition(6144, 48, group_size=64), 128)
        self.assertEqual(choose_num_experts(6144, group_size=64), (96, 64))
        self.assertEqual(choose_num_experts(12288, group_size=64), (192, 64))
        self.assertEqual(choose_num_experts(6144, expert_width=192, group_size=64), (32, 192))
        self.assertEqual(choose_num_experts(12288, expert_width=192, group_size=64), (64, 192))
        self.assertEqual(choose_num_experts(6144, num_experts=48, group_size=64), (48, 128))

        with self.assertRaises(ValueError):
            validate_expert_partition(6144, 100, group_size=64)  # not divisible
        with self.assertRaises(ValueError):
            validate_expert_partition(6144, 64, group_size=64)  # width=96 not % 64

    def test_weight_cosine_clustering_bijection_swiglu_identity_and_centroids(self) -> None:
        rng = np.random.default_rng(123)
        inter_size, hidden_dim, num_experts, group_size = 512, 64, 8, 64
        scale = float(1.0 / np.sqrt(hidden_dim))
        gate = rng.standard_normal((inter_size, hidden_dim)).astype(np.float32) * scale
        up = rng.standard_normal((inter_size, hidden_dim)).astype(np.float32) * scale
        down = rng.standard_normal((hidden_dim, inter_size)).astype(np.float32) * scale
        x = rng.standard_normal((4, hidden_dim)).astype(np.float32)

        for mode, use_up in (("weight_cosine", False), ("weight_cosine", True), ("norm", False)):
            res = cluster_ffn_neurons_np(
                gate,
                up_weight=up if use_up else None,
                num_experts=num_experts,
                group_size=group_size,
                mode=mode,
                seed=42,
                max_iters=10,
            )
            perm = res["permutation"]
            centroids = res["centroids"]

            # 1. Exact bijective permutation of [0..I-1].
            self.assertEqual(perm.shape, (inter_size,))
            self.assertEqual(perm.dtype, np.int32)
            self.assertEqual(sorted(perm.tolist()), list(range(inter_size)))

            # 2. Unit-normalized centroids of shape (E, D).
            self.assertEqual(centroids.shape, (num_experts, hidden_dim))
            norms = np.linalg.norm(centroids, axis=1)
            np.testing.assert_allclose(norms, np.ones(num_experts, dtype=np.float32), atol=1e-5)

            # 3. Exact mathematical SwiGLU invariance under simultaneous row/col permutation.
            ref_out = (_silu_np(x @ gate.T) * (x @ up.T)) @ down.T
            gate_p = gate[perm, :]
            up_p = up[perm, :]
            down_p = down[:, perm]
            perm_out = (_silu_np(x @ gate_p.T) * (x @ up_p.T)) @ down_p.T
            max_diff = float(np.max(np.abs(ref_out - perm_out)))
            self.assertLess(max_diff, 1e-5, msg=f"SwiGLU identity mismatch for {mode} (up={use_up})")

            # Verify machine-precision exactness in float64 as well.
            x64 = x.astype(np.float64)
            ref64 = (_silu_np(x64 @ gate.astype(np.float64).T) * (x64 @ up.astype(np.float64).T)) @ down.astype(np.float64).T
            perm64 = (_silu_np(x64 @ gate_p.astype(np.float64).T) * (x64 @ up_p.astype(np.float64).T)) @ down_p.astype(np.float64).T
            self.assertLess(float(np.max(np.abs(ref64 - perm64))), 1e-12)

    def test_weight_cosine_recovers_structured_clusters(self) -> None:
        rng = np.random.default_rng(7)
        num_experts, expert_width, dim = 4, 64, 32
        bases = np.eye(num_experts, dim, dtype=np.float32)
        rows = []
        true_labels = []
        for e in range(num_experts):
            noise = rng.standard_normal((expert_width, dim)).astype(np.float32) * 0.05
            rows.append(bases[e : e + 1] + noise)
            true_labels.extend([e] * expert_width)
        gate = np.concatenate(rows, axis=0)
        shuffle = rng.permutation(num_experts * expert_width)
        gate_shuf = gate[shuffle]
        true_shuf = np.asarray(true_labels)[shuffle]

        res = cluster_ffn_neurons_np(
            gate_shuf,
            num_experts=num_experts,
            group_size=64,
            mode="weight_cosine",
            seed=99,
            max_iters=15,
        )
        perm = res["permutation"]
        # Every expert bucket should have high purity (>95% from one true cluster).
        purities = []
        for e in range(num_experts):
            bucket_true = true_shuf[perm[e * expert_width : (e + 1) * expert_width]]
            _, counts = np.unique(bucket_true, return_counts=True)
            purities.append(float(np.max(counts)) / float(expert_width))
        self.assertGreater(min(purities), 0.95)

    def test_coactivation_clustering_with_coact_features(self) -> None:
        rng = np.random.default_rng(17)
        num_experts, expert_width, hidden_dim, num_calib = 4, 64, 48, 16
        inter_size = num_experts * expert_width
        gate_w = rng.standard_normal((inter_size, hidden_dim)).astype(np.float32) * 0.1

        # Build structured co-activation profiles across 16 calibration samples (4 samples per domain).
        coact_rows = []
        true_labels = []
        for e in range(num_experts):
            sig = np.zeros((1, num_calib), dtype=np.float32)
            sig[0, e * 4 : (e + 1) * 4] = 1.0
            noise = np.abs(rng.standard_normal((expert_width, num_calib)).astype(np.float32)) * 0.05
            coact_rows.append(sig + noise)
            true_labels.extend([e] * expert_width)
        coact = np.concatenate(coact_rows, axis=0)
        shuf = rng.permutation(inter_size)
        coact_shuf = coact[shuf]
        gate_shuf = gate_w[shuf]
        true_shuf = np.asarray(true_labels)[shuf]

        res = cluster_ffn_neurons_np(
            gate_shuf,
            num_experts=num_experts,
            group_size=64,
            mode="coactivation",
            coact_features=coact_shuf,
            seed=42,
            max_iters=15,
        )
        perm = res["permutation"]
        centroids = res["centroids"]
        # Centroids MUST match hidden_dim (from gate_weight), NOT num_calib!
        self.assertEqual(centroids.shape, (num_experts, hidden_dim))
        np.testing.assert_allclose(np.linalg.norm(centroids, axis=1), np.ones(num_experts), atol=1e-5)

        purities = []
        for e in range(num_experts):
            bucket_true = true_shuf[perm[e * expert_width : (e + 1) * expert_width]]
            _, counts = np.unique(bucket_true, return_counts=True)
            purities.append(float(np.max(counts)) / float(expert_width))
        self.assertGreater(min(purities), 0.95)


class TestSchedulesAndScoring(unittest.TestCase):
    def test_compute_layer_keep_counts_progressive_and_uniform(self) -> None:
        num_layers, num_experts = 36, 64
        protect_first, protect_last = 4, 1
        keep_ratio = 0.45

        prog = compute_layer_keep_counts_np(
            num_layers,
            num_experts,
            keep_ratio=keep_ratio,
            protect_first=protect_first,
            protect_last=protect_last,
            policy="progressive",
            min_keep_experts=4,
        )
        self.assertEqual(len(prog), num_layers)
        # Boundary layers 100% protected.
        for i in range(protect_first):
            self.assertEqual(prog[i], num_experts)
        self.assertEqual(prog[-1], num_experts)

        stream = prog[protect_first : num_layers - protect_last]
        expected_total = int(round(len(stream) * num_experts * keep_ratio))
        self.assertEqual(sum(stream), expected_total)
        # Strict shallow-wider monotonicity.
        for a, b in zip(stream, stream[1:]):
            self.assertGreaterEqual(a, b)
        self.assertGreater(stream[0], stream[-1])

        unif = compute_layer_keep_counts_np(
            num_layers,
            num_experts,
            keep_ratio=keep_ratio,
            protect_first=protect_first,
            protect_last=protect_last,
            policy="uniform",
            min_keep_experts=4,
        )
        stream_u = unif[protect_first : num_layers - protect_last]
        self.assertEqual(sum(stream_u), expected_total)
        self.assertLessEqual(max(stream_u) - min(stream_u), 1)

    def test_token_weights_bos_and_tail_protection(self) -> None:
        w = compute_token_weights_np(100, bos_weight=4.0, tail_window=32, tail_weight=3.0)
        self.assertEqual(w.shape, (100,))
        self.assertAlmostEqual(float(np.sum(w)), 1.0, places=6)
        self.assertAlmostEqual(float(w[0] / w[10]), 4.0, places=5)
        self.assertAlmostEqual(float(w[-1] / w[10]), 3.0, places=5)
        self.assertAlmostEqual(float(w[68] / w[67]), 3.0, places=5)

        # Short sequence where seq_len <= tail_window still protects BOS >= tail.
        w_short = compute_token_weights_np(8, bos_weight=4.0, tail_window=32, tail_weight=3.0)
        self.assertAlmostEqual(float(np.sum(w_short)), 1.0, places=6)
        self.assertGreater(float(w_short[0]), float(w_short[-1]))

    def test_score_experts_from_act_sq_exact_ranking(self) -> None:
        num_experts, ew = 4, 64
        act_sq = np.ones(num_experts * ew, dtype=np.float32)
        down_norm_sq = np.zeros((num_experts, ew), dtype=np.float32)
        down_norm_sq[0] = 1.0
        down_norm_sq[1] = 5.0
        down_norm_sq[2] = 2.0
        down_norm_sq[3] = 10.0

        scores = score_experts_from_act_sq_np(act_sq, down_norm_sq, num_experts)
        np.testing.assert_allclose(scores, np.array([64.0, 320.0, 128.0, 640.0], dtype=np.float32))
        self.assertEqual(np.argsort(-scores).tolist(), [3, 1, 2, 0])

    def test_output_scale_alpha_and_prior_blending(self) -> None:
        rng = np.random.default_rng(5)
        y_dense = rng.standard_normal((1, 16, 64)).astype(np.float32)

        # Exact recovery: y_sparse == 0.8 * y_dense -> alpha == 1.25.
        a1 = compute_output_scale_alpha_np(0.8 * y_dense, y_dense)
        self.assertAlmostEqual(a1, 1.25, places=4)

        # Exact identity -> alpha == 1.0.
        self.assertAlmostEqual(compute_output_scale_alpha_np(y_dense, y_dense), 1.0, places=5)

        # Clipping guards.
        self.assertAlmostEqual(
            compute_output_scale_alpha_np(0.3 * y_dense, y_dense, min_alpha=0.85, max_alpha=1.40),
            1.40,
            places=5,
        )
        self.assertAlmostEqual(
            compute_output_scale_alpha_np(2.0 * y_dense, y_dense, min_alpha=0.85, max_alpha=1.40),
            0.85,
            places=5,
        )
        # Zero-vector safe fallback.
        self.assertEqual(compute_output_scale_alpha_np(np.zeros_like(y_dense), y_dense), 1.0)

        # Universal base_prior blending: short prompts give 50% prior weight, long prompts 20%.
        prompt_s = np.array([10.0, 0.0, 0.0, 0.0], dtype=np.float32)  # unit-mean -> [4, 0, 0, 0]
        prior_s = np.array([0.0, 100.0, 0.0, 0.0], dtype=np.float32)  # unit-mean -> [0, 4, 0, 0]
        short_blend = blend_prompt_and_prior_scores_np(
            prompt_s, prior_s, prompt_len=25, min_prior_weight=0.20, short_prompt_prior_weight=0.50, short_prompt_tokens=128
        )
        np.testing.assert_allclose(short_blend, np.array([2.0, 2.0, 0.0, 0.0], dtype=np.float32), atol=1e-5)

        long_blend = blend_prompt_and_prior_scores_np(
            prompt_s, prior_s, prompt_len=512, min_prior_weight=0.20, short_prompt_prior_weight=0.50, short_prompt_tokens=128
        )
        np.testing.assert_allclose(long_blend, np.array([3.2, 0.8, 0.0, 0.0], dtype=np.float32), atol=1e-5)

        # Midpoint interpolation at prompt_len=80 (halfway between 32 and 128 -> prior_w=0.35).
        mid_blend = blend_prompt_and_prior_scores_np(
            prompt_s, prior_s, prompt_len=80, min_prior_weight=0.20, short_prompt_prior_weight=0.50, short_prompt_tokens=128
        )
        np.testing.assert_allclose(mid_blend, np.array([2.6, 1.4, 0.0, 0.0], dtype=np.float32), atol=1e-5)

        # None prior returns prompt_scores unchanged.
        np.testing.assert_allclose(blend_prompt_and_prior_scores_np(prompt_s, None, prompt_len=25), prompt_s)

    def test_dense_turn_threshold_and_multiturn_score_blending(self) -> None:
        self.assertFalse(should_use_dense_turn_prefill(24, dense_turn_token_threshold=64))
        self.assertFalse(should_use_dense_turn_prefill(63, dense_turn_token_threshold=64))
        self.assertTrue(should_use_dense_turn_prefill(64, dense_turn_token_threshold=64))
        self.assertTrue(should_use_dense_turn_prefill(365, dense_turn_token_threshold=64))
        self.assertTrue(
            should_use_dense_turn_prefill(12, dense_turn_token_threshold=64, force_full_stream_on_drift=True)
        )

        # Multi-turn max(new_norm, 0.75 * prev_norm) preserves BOTH old-topic and new-topic peaks.
        prev_s = np.array([4.0, 0.0, 0.0, 0.0], dtype=np.float32)  # old topic expert 0
        new_s = np.array([0.0, 4.0, 0.0, 0.0], dtype=np.float32)   # new topic expert 1
        blended = blend_multiturn_expert_scores_np(new_s, prev_s, prev_decay=0.75)
        np.testing.assert_allclose(blended, np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32), atol=1e-5)
        self.assertEqual(np.argsort(-blended)[:2].tolist(), [1, 0])


class TestHotSwapPlanner(unittest.TestCase):
    def test_zero_io_on_same_topic(self) -> None:
        resident_ids = [0, 2, 5, 7]
        router_scores = np.array([0.80, 0.50, 0.75, 0.40, 0.30, 0.70, 0.60, 0.65], dtype=np.float32)
        resident_scores = router_scores[resident_ids]
        # Highest dormant is 0.60, coldest resident is 0.65 -> no swap!
        new_res, fetch, evict = plan_hot_swap_np(
            resident_ids, resident_scores, router_scores, drift_ratio=1.25, max_swap_frac=0.5
        )
        self.assertEqual(new_res, [0, 2, 5, 7])
        self.assertEqual(fetch, [])
        self.assertEqual(evict, [])

        # Dormant slightly higher (0.72 vs 0.65 = 1.107x < 1.25x) -> still zero I/O hysteresis!
        router_scores[6] = 0.72
        new_res, fetch, evict = plan_hot_swap_np(
            resident_ids, resident_scores, router_scores, drift_ratio=1.25, max_swap_frac=0.5
        )
        self.assertEqual(fetch, [])
        self.assertEqual(evict, [])
        self.assertEqual(new_res, [0, 2, 5, 7])

    def test_surgical_swap_on_topic_drift_preserves_k(self) -> None:
        resident_ids = [1, 3, 5, 7, 9, 11, 13, 15]  # K = 8, max_swap_frac=0.25 -> max 2 swaps
        router_scores = np.full(16, 0.20, dtype=np.float32)
        # Current residents: 1, 3 are very cold (0.10, 0.12); others are warm (0.60).
        for eid in resident_ids:
            router_scores[eid] = 0.60
        router_scores[1] = 0.10
        router_scores[3] = 0.12
        # Three dormant experts spike strongly on new topic: 0 (0.95), 4 (0.85), 6 (0.80).
        router_scores[0] = 0.95
        router_scores[4] = 0.85
        router_scores[6] = 0.80

        res_scores = router_scores[resident_ids]
        new_res, fetch, evict = plan_hot_swap_np(
            resident_ids, res_scores, router_scores, drift_ratio=1.25, max_swap_frac=0.25
        )
        self.assertEqual(len(new_res), len(resident_ids))
        self.assertEqual(new_res, sorted(new_res))
        self.assertEqual(fetch, [0, 4])  # Top-2 hottest dormant, capped at 25% of K=8
        self.assertEqual(evict, [1, 3])  # Top-2 coldest residents
        self.assertEqual(new_res, [0, 4, 5, 7, 9, 11, 13, 15])

    def test_min_swap_count_hysteresis(self) -> None:
        resident_ids = [0, 1, 2, 3]
        router_scores = np.array([0.10, 0.70, 0.75, 0.80, 0.90, 0.20, 0.15, 0.10], dtype=np.float32)
        res_scores = router_scores[resident_ids]
        # Only 1 pair qualifies (4 vs 0), but min_swap_count=2 suppresses swap.
        new_res, fetch, evict = plan_hot_swap_np(
            resident_ids, res_scores, router_scores, drift_ratio=1.25, max_swap_frac=0.5, min_swap_count=2
        )
        self.assertEqual(fetch, [])
        self.assertEqual(evict, [])
        self.assertEqual(new_res, [0, 1, 2, 3])


class TestBinaryShardStoreAndPread(unittest.TestCase):
    def test_pack_and_pread_full_and_targeted_roundtrip(self) -> None:
        rng = np.random.default_rng(2026)
        num_experts = 8
        ew, d_in = 64, 128
        pack_factor = 8  # 4-bit
        group_size = 64

        experts_orig: list[dict[str, np.ndarray]] = []
        for _ in range(num_experts):
            experts_orig.append(
                {
                    "gate_w": rng.integers(0, 2**32 - 1, size=(ew, d_in // pack_factor), dtype=np.uint32),
                    "gate_s": rng.integers(0, 65535, size=(ew, d_in // group_size), dtype=np.uint16),
                    "gate_b": rng.integers(0, 65535, size=(ew, d_in // group_size), dtype=np.uint16),
                    "up_w": rng.integers(0, 2**32 - 1, size=(ew, d_in // pack_factor), dtype=np.uint32),
                    "up_s": rng.integers(0, 65535, size=(ew, d_in // group_size), dtype=np.uint16),
                    "up_b": rng.integers(0, 65535, size=(ew, d_in // group_size), dtype=np.uint16),
                    "down_w": rng.integers(0, 2**32 - 1, size=(d_in, ew // pack_factor), dtype=np.uint32),
                    "down_s": rng.integers(0, 65535, size=(d_in, ew // group_size), dtype=np.uint16),
                    "down_b": rng.integers(0, 65535, size=(d_in, ew // group_size), dtype=np.uint16),
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp)
            shard_rel = "experts/layer_04.bin"
            layer_meta = pack_layer_experts_bin(
                store_dir / shard_rel,
                experts_orig,
                rel_file=shard_rel,
            )
            manifest = {
                "schema_version": "1.0",
                "bits": 4,
                "group_size": 64,
                "num_experts": num_experts,
                "expert_width": ew,
                "layers": {"4": layer_meta},
            }
            (store_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            with ExpertShardReader(store_dir, use_f_nocache=True) as reader:
                # 1. Full-layer single contiguous os.pread.
                full_loaded = reader.read_full_layer_np(4)
                self.assertEqual(len(full_loaded), num_experts)
                self.assertEqual(reader.io_calls_total, 1)
                self.assertEqual(reader.io_bytes_total, layer_meta["total_bytes"])
                for e in range(num_experts):
                    for name in EXPERT_TENSOR_NAMES:
                        np.testing.assert_array_equal(full_loaded[e][name], experts_orig[e][name])

                # 2. Targeted coalesced read of contiguous experts [2, 3, 4] -> 1 pread call!
                reader.reset_io_stats()
                self.assertEqual(reader.io_bytes_total, 0)
                self.assertEqual(reader.io_calls_total, 0)
                contig = reader.read_experts_np(4, [2, 3, 4])
                self.assertEqual(sorted(contig.keys()), [2, 3, 4])
                self.assertEqual(reader.io_calls_total, 1)
                self.assertEqual(reader.io_bytes_total, 3 * layer_meta["expert_byte_len"])
                for eid in (2, 3, 4):
                    for name in EXPERT_TENSOR_NAMES:
                        np.testing.assert_array_equal(contig[eid][name], experts_orig[eid][name])

                # 3. Targeted read of non-contiguous experts [0, 5, 7] -> 3 pread calls, exact bytes!
                reader.reset_io_stats()
                scattered = reader.read_experts_np(4, [7, 0, 5])
                self.assertEqual(sorted(scattered.keys()), [0, 5, 7])
                self.assertEqual(reader.io_calls_total, 3)
                self.assertEqual(reader.io_bytes_total, 3 * layer_meta["expert_byte_len"])
                for eid in (0, 5, 7):
                    for name in EXPERT_TENSOR_NAMES:
                        np.testing.assert_array_equal(scattered[eid][name], experts_orig[eid][name])


class TestConfigAndEvalHelpers(unittest.TestCase):
    def test_streaming_config_validation(self) -> None:
        StreamingConfig().validate()
        with self.assertRaises(ValueError):
            StreamingConfig(keep_ratio=0.0).validate()
        with self.assertRaises(ValueError):
            StreamingConfig(drift_ratio=0.9).validate()

    def test_dict_backed_mlx_module_new_instantiation(self) -> None:
        """Verify PlaceholderStreamingMLP, ResidentSparseMLP, and make_quantized_linear_from_tensors
        instantiate cleanly against a C-builtin ``dict``-subclassed ``mlx.nn.Module`` mock."""
        import types
        from unittest import mock

        from streaming_expert.engine import PlaceholderStreamingMLP, ResidentSparseMLP
        from streaming_expert.store import make_quantized_linear_from_tensors

        init_calls: list[str] = []

        class FakeModule(dict):
            def __init__(self) -> None:
                init_calls.append(type(self).__name__)
                self._no_grad: set[str] = set()
                self._training = True

            def __setattr__(self, key: str, val: object) -> None:
                if isinstance(val, (dict, list, tuple, np.ndarray)):
                    self[key] = val
                else:
                    super().__setattr__(key, val)
                    self.pop(key, None)

            def __getattr__(self, key: str) -> object:
                if key in self:
                    return self[key]
                raise AttributeError(key)

            def freeze(self) -> None:
                self._no_grad.update(self.keys())

        class FakeQuantizedLinear(FakeModule):
            def __init__(self, *args: object, **kwargs: object) -> None:
                raise AssertionError("QuantizedLinear.__init__ should be bypassed")

        fake_nn = types.SimpleNamespace(Module=FakeModule, QuantizedLinear=FakeQuantizedLinear)
        fake_mlx = types.SimpleNamespace(nn=fake_nn)

        orig_ph_cls = PlaceholderStreamingMLP._mlx_cls
        orig_res_cls = ResidentSparseMLP._mlx_cls
        PlaceholderStreamingMLP._mlx_cls = None
        ResidentSparseMLP._mlx_cls = None
        try:
            with mock.patch.dict(sys.modules, {"mlx": fake_mlx, "mlx.nn": fake_nn}):
                ph = PlaceholderStreamingMLP(layer_idx=7)
                self.assertIsInstance(ph, PlaceholderStreamingMLP)
                self.assertIsInstance(ph, FakeModule)
                self.assertIsInstance(ph, dict)
                self.assertEqual(ph.layer_idx, 7)
                self.assertEqual(len(ph), 0)  # 0 dict parameters!

                w = np.zeros((4, 2), dtype=np.uint32)
                s = np.ones((4, 1), dtype=np.float16)
                b = np.zeros((4, 1), dtype=np.float16)
                ql_gate = make_quantized_linear_from_tensors(w, s, b, group_size=64, bits=4)
                ql_up = make_quantized_linear_from_tensors(w, s, b, group_size=64, bits=4)
                ql_down = make_quantized_linear_from_tensors(w, s, b, group_size=64, bits=4)
                self.assertIsInstance(ql_gate, FakeQuantizedLinear)
                self.assertEqual(ql_gate.group_size, 64)
                self.assertEqual(ql_gate.bits, 4)
                self.assertEqual(ql_gate.mode, "affine")
                self.assertIn("weight", ql_gate)
                self.assertIn("scales", ql_gate)
                self.assertIn("biases", ql_gate)

                res = ResidentSparseMLP(
                    ql_gate,
                    ql_up,
                    ql_down,
                    resident_expert_ids=[1, 3],
                    resident_scores=np.array([1.0, 2.0], dtype=np.float32),
                    num_experts=8,
                    expert_width=64,
                )
                self.assertIsInstance(res, ResidentSparseMLP)
                self.assertIsInstance(res, FakeModule)
                self.assertEqual(sorted(res.keys()), ["down_proj", "gate_proj", "up_proj"])
                self.assertEqual(res.resident_expert_ids, [1, 3])
                self.assertEqual(res.num_resident, 2)
                # Ensure each module __init__ ran exactly once (1 ph + 3 ql + 1 res = 5).
                self.assertEqual(len(init_calls), 5)
        finally:
            PlaceholderStreamingMLP._mlx_cls = orig_ph_cls
            ResidentSparseMLP._mlx_cls = orig_res_cls

    def test_opengen_loader_and_markdown_renderer(self) -> None:
        prompts = load_opengen_prompts()
        self.assertEqual([p["question_id"] for p in prompts], [81, 82, 83, 101, 102, 103])
        md = render_eval_markdown(
            {
                "timestamp_utc": "2026-12-25T00:00:00Z",
                "store_dir": "/tmp/store",
                "base_model": "Qwen/Qwen3-8B",
                "keep_ratios": [0.5, 0.4],
                "policy": "progressive",
                "memory": {
                    "streaming_runs": [
                        {
                            "keep_ratio": 0.45,
                            "resident_weight_gb": 2.75,
                            "cold_active_gb": 1.77,
                            "post_prefill_active_gb": 2.81,
                            "peak_uma_gb": 2.95,
                            "rss_gb": 3.01,
                            "io_read_mb": 2400.0,
                            "io_time_ms": 420.0,
                            "decode_tok_s": 42.5,
                        }
                    ]
                },
            }
        )
        self.assertIn("Suite 1: Memory & Speed", md)
        self.assertIn("2.950", md)


if __name__ == "__main__":
    unittest.main()

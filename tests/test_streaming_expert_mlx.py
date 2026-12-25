"""Live Apple Silicon Metal integration tests for ``streaming_expert``.

Auto-skips cleanly in non-Metal / sandboxed CPU environments.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np


def _has_metal_mlx() -> bool:
    try:
        import mlx.core as mx

        x = mx.array([1.0], dtype=mx.float32)
        mx.eval(x)
        return True
    except Exception:
        return False


HAS_METAL_MLX = _has_metal_mlx()


@unittest.skipUnless(HAS_METAL_MLX, "Requires live Apple Silicon MLX Metal runtime")
class TestStreamingExpertMLXSynthetic(unittest.TestCase):
    def test_4bit_shard_roundtrip_and_splice_bit_exact(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from mlx_lm.models.activations import swiglu

        from streaming_expert.clustering import cluster_ffn_neurons_np
        from streaming_expert.engine import (
            PlaceholderStreamingMLP,
            ResidentSparseMLP,
            _build_resident_mlp_from_tensors,
            _slice_experts_from_full_tensors_mlx,
            _splice_resident_with_fetched_mlx,
        )
        from streaming_expert.store import (
            ExpertShardReader,
            make_quantized_linear_from_tensors,
            mlx_array_to_raw_np,
            pack_layer_experts_bin,
        )

        mx.random.seed(42)
        dim, inter_size, num_experts, ew = 128, 256, 4, 64
        bits, group_size = 4, 64
        pack_factor = 32 // bits

        gate_bf16 = mx.random.normal((inter_size, dim)).astype(mx.bfloat16) * 0.1
        up_bf16 = mx.random.normal((inter_size, dim)).astype(mx.bfloat16) * 0.1
        down_bf16 = mx.random.normal((dim, inter_size)).astype(mx.bfloat16) * 0.1
        x = mx.random.normal((1, 5, dim)).astype(mx.bfloat16)
        mx.eval(gate_bf16, up_bf16, down_bf16, x)

        # Cluster & permute.
        res = cluster_ffn_neurons_np(
            np.array(gate_bf16.astype(mx.float32), copy=False),
            num_experts=num_experts,
            group_size=group_size,
            mode="weight_cosine",
            seed=42,
        )
        perm_mx = mx.array(res["permutation"], dtype=mx.int32)
        gate_p = mx.take(gate_bf16, perm_mx, axis=0)
        up_p = mx.take(up_bf16, perm_mx, axis=0)
        down_p = mx.take(down_bf16, perm_mx, axis=1)

        # Quantize full permuted layer (reference Q4 dense MLP).
        gw, gs, gb = mx.quantize(gate_p, group_size=group_size, bits=bits)
        uw, us, ub = mx.quantize(up_p, group_size=group_size, bits=bits)
        dw, ds, db = mx.quantize(down_p, group_size=group_size, bits=bits)
        mx.eval(gw, gs, gb, uw, us, ub, dw, ds, db)

        ref_gate = make_quantized_linear_from_tensors(gw, gs, gb, group_size=group_size, bits=bits)
        ref_up = make_quantized_linear_from_tensors(uw, us, ub, group_size=group_size, bits=bits)
        ref_down = make_quantized_linear_from_tensors(dw, ds, db, group_size=group_size, bits=bits)
        ref_out = ref_down(swiglu(ref_gate(x), ref_up(x)))
        mx.eval(ref_out)

        # Pack into binary shard using bit-exact uint16 BF16 view.
        raw_map = {}
        tags = {}
        for name, arr in (
            ("gate_w", gw), ("gate_s", gs), ("gate_b", gb),
            ("up_w", uw), ("up_s", us), ("up_b", ub),
            ("down_w", dw), ("down_s", ds), ("down_b", db),
        ):
            raw_map[name], tags[name] = mlx_array_to_raw_np(arr)

        w_pack_e = ew // pack_factor
        g_e = ew // group_size
        experts_np = []
        for e in range(num_experts):
            experts_np.append(
                {
                    "gate_w": raw_map["gate_w"][e * ew : (e + 1) * ew, :],
                    "gate_s": raw_map["gate_s"][e * ew : (e + 1) * ew, :],
                    "gate_b": raw_map["gate_b"][e * ew : (e + 1) * ew, :],
                    "up_w": raw_map["up_w"][e * ew : (e + 1) * ew, :],
                    "up_s": raw_map["up_s"][e * ew : (e + 1) * ew, :],
                    "up_b": raw_map["up_b"][e * ew : (e + 1) * ew, :],
                    "down_w": raw_map["down_w"][:, e * w_pack_e : (e + 1) * w_pack_e],
                    "down_s": raw_map["down_s"][:, e * g_e : (e + 1) * g_e],
                    "down_b": raw_map["down_b"][:, e * g_e : (e + 1) * g_e],
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp)
            layer_meta = pack_layer_experts_bin(
                store_dir / "experts/layer_00.bin",
                experts_np,
                dtype_tags=tags,
                rel_file="experts/layer_00.bin",
            )
            manifest = {
                "schema_version": "1.0",
                "bits": bits,
                "group_size": group_size,
                "num_experts": num_experts,
                "expert_width": ew,
                "layers": {"0": layer_meta},
            }
            (store_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            with ExpertShardReader(store_dir, use_f_nocache=True) as reader:
                # 1. Full-layer streamed MLP matches reference Q4 dense MLP bit-for-bit!
                full_t = reader.read_full_layer_mlx(0)
                st_gate = make_quantized_linear_from_tensors(
                    full_t["gate_w"], full_t["gate_s"], full_t["gate_b"], group_size=group_size, bits=bits
                )
                st_up = make_quantized_linear_from_tensors(
                    full_t["up_w"], full_t["up_s"], full_t["up_b"], group_size=group_size, bits=bits
                )
                st_down = make_quantized_linear_from_tensors(
                    full_t["down_w"], full_t["down_s"], full_t["down_b"], group_size=group_size, bits=bits
                )
                st_out = st_down(swiglu(st_gate(x), st_up(x)))
                mx.eval(st_out)
                max_diff = float(mx.max(mx.abs(ref_out.astype(mx.float32) - st_out.astype(mx.float32))).item())
                self.assertEqual(max_diff, 0.0)

                # 2. ResidentSparseMLP + PlaceholderStreamingMLP nn.Module purity.
                ph = PlaceholderStreamingMLP(layer_idx=0)
                self.assertIsInstance(ph, PlaceholderStreamingMLP)
                self.assertIsInstance(ph, nn.Module)
                self.assertEqual(tree_flatten(ph.parameters()), [])

                sliced_02 = _slice_experts_from_full_tensors_mlx(
                    full_t, [0, 2], num_experts=num_experts, expert_width=ew, bits=bits, group_size=group_size
                )
                res_mlp = _build_resident_mlp_from_tensors(
                    sliced_02,
                    resident_expert_ids=[0, 2],
                    resident_scores=np.array([1.0, 2.0], dtype=np.float32),
                    num_experts=num_experts,
                    expert_width=ew,
                    bits=bits,
                    group_size=group_size,
                )
                self.assertIsInstance(res_mlp, ResidentSparseMLP)
                self.assertIsInstance(res_mlp, nn.Module)
                param_keys = sorted(k for k, _ in tree_flatten(res_mlp.parameters()))
                self.assertEqual(
                    param_keys,
                    [
                        "down_proj.biases", "down_proj.scales", "down_proj.weight",
                        "gate_proj.biases", "gate_proj.scales", "gate_proj.weight",
                        "up_proj.biases", "up_proj.scales", "up_proj.weight",
                    ],
                )

                # 3. Surgical splice: evict 0, fetch 3 -> new_resident [2, 3] matches direct disk read [2, 3]!
                fetched_3 = reader.read_experts_mlx(0, [3])
                spliced_23 = _splice_resident_with_fetched_mlx(
                    res_mlp,
                    surviving_ids=[2],
                    fetched_ids=[3],
                    fetched_tensors=fetched_3,
                    new_resident_ids=[2, 3],
                )
                direct_23 = reader.read_experts_mlx(0, [2, 3])
                mlp_spliced = _build_resident_mlp_from_tensors(
                    spliced_23,
                    resident_expert_ids=[2, 3],
                    resident_scores=np.array([2.0, 3.0], dtype=np.float32),
                    num_experts=num_experts,
                    expert_width=ew,
                    bits=bits,
                    group_size=group_size,
                )
                mlp_direct = _build_resident_mlp_from_tensors(
                    direct_23,
                    resident_expert_ids=[2, 3],
                    resident_scores=np.array([2.0, 3.0], dtype=np.float32),
                    num_experts=num_experts,
                    expert_width=ew,
                    bits=bits,
                    group_size=group_size,
                )
                out_spliced = mlp_spliced(x)
                out_direct = mlp_direct(x)
                mx.eval(out_spliced, out_direct)
                splice_diff = float(
                    mx.max(mx.abs(out_spliced.astype(mx.float32) - out_direct.astype(mx.float32))).item()
                )
                self.assertEqual(splice_diff, 0.0)


@unittest.skipUnless(HAS_METAL_MLX, "Requires live Apple Silicon MLX Metal runtime")
class TestStreamingExpertMLXLiveStore(unittest.TestCase):
    def test_exported_qwen3_1_7b_store_memory_and_hotswap(self) -> None:
        store_env = os.environ.get(
            "STREAMING_EXPERT_TEST_STORE",
            "streaming_expert/outputs/stores/qwen3_1_7b_e48_q4",
        )
        store_path = Path(store_env)
        if not (store_path / "manifest.json").is_file():
            self.skipTest(
                f"Exported store not found at {store_path}; export Qwen3-1.7B first to run live test."
            )

        from kv_sparsity.engine import encode_prompt_safe
        from streaming_expert.engine import StreamingConfig, StreamingExpertModel

        cfg = StreamingConfig(keep_ratio=0.45, drift_ratio=1.15, max_swap_frac=0.25)
        sm = StreamingExpertModel.load(store_path, config=cfg)
        try:
            full_q4_gb = float(sm.manifest["footprint"]["full_q4_equiv_gb"])
            cold_gb = sm.cold_active_bytes / float(1024**3)
            self.assertLess(cold_gb, full_q4_gb * 0.75)

            prompt1 = encode_prompt_safe(
                sm.tokenizer,
                "In 2142 on Zeta Star, Dr. Irene invented the Lightflow Shield saving 85% of servers. "
                "What percentage of servers were saved?",
            )
            stats1, cache, _ = sm.generate(prompt1, max_tokens=24, config=cfg, return_state=True)
            self.assertGreater(stats1.generated_tokens, 0)
            self.assertLess(stats1.peak_uma_bytes / float(1024**3), full_q4_gb * 1.15)
            self.assertLess(stats1.resident_weight_bytes / float(1024**3), full_q4_gb * 0.85)

            prompt2 = encode_prompt_safe(
                sm.tokenizer,
                "\nNow write a Python function `def fib(n):` to compute Fibonacci numbers.",
            )
            stats2, _, _ = sm.generate(
                prompt2, max_tokens=24, cache=cache, config=cfg, return_state=True
            )
            self.assertGreater(stats2.generated_tokens, 0)
        finally:
            sm.close()


if __name__ == "__main__":
    unittest.main()

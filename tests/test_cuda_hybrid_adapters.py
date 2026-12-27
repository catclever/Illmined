"""Unit tests for Gemma-4 and Qwen3.5/3.8 hybrid-attention Dual-Emptiness adapters.

Verifies exact numerical parity (< 1e-4) against local ``transformers`` reference
modules across BOTH Prefill and multi-step Decode on CPU, plus Dual-Emptiness
physical byte reduction, bounded sliding-window / O(1) DeltaNet states,
``disk_safetensors`` zero host RAM retention, and lazy-import invariants.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from cuda_backend.gemma4_adapter import (
    DualEmptinessGemma4Model,
    Gemma4TextArchConfig,
    SlidingWindowKVCache,
)
from cuda_backend.hybrid_factory import detect_model_family, load_dual_emptiness_model
from cuda_backend.kv_cache import TorchKVSparsityConfig, TorchSparseKVCache
from cuda_backend.qwen35_adapter import (
    DualEmptinessQwen35Model,
    GatedDeltaNetState,
    Qwen35TextArchConfig,
)
from cuda_backend.streaming_mlp import (
    SafetensorsShardIndex,
    TorchWeightSparsityConfig,
)


def _make_gemma4_tiny_ref(
    *,
    num_layers: int = 6,
    num_kv_shared_layers: int = 0,
    sliding_window: int = 8,
    seed: int = 42,
) -> tuple[Gemma4TextConfig, Gemma4ForCausalLM]:
    torch.manual_seed(seed)
    cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        sliding_window=sliding_window,
        attention_k_eq_v=True,
        num_kv_shared_layers=num_kv_shared_layers,
        hidden_size_per_layer_input=0,
        final_logit_softcapping=30.0,
        tie_word_embeddings=True,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
            "full_attention": {
                "rope_type": "proportional",
                "partial_rotary_factor": 0.5,
                "rope_theta": 1_000_000.0,
            },
        },
    )
    cfg._attn_implementation = "eager"
    ref = Gemma4ForCausalLM(cfg).eval().to(torch.float32)
    # Give non-trivial layer_scalar values so scalar scaling is actively tested
    with torch.no_grad():
        for i, layer in enumerate(ref.model.layers):
            layer.layer_scalar.fill_(0.95 + 0.02 * i)
            layer.input_layernorm.weight.add_(0.05 * torch.randn_like(layer.input_layernorm.weight))
            layer.post_attention_layernorm.weight.add_(
                0.05 * torch.randn_like(layer.post_attention_layernorm.weight)
            )
            layer.pre_feedforward_layernorm.weight.add_(
                0.05 * torch.randn_like(layer.pre_feedforward_layernorm.weight)
            )
            layer.post_feedforward_layernorm.weight.add_(
                0.05 * torch.randn_like(layer.post_feedforward_layernorm.weight)
            )
    return cfg, ref


def _make_qwen35_tiny_ref(
    *,
    num_layers: int = 4,
    seed: int = 123,
) -> tuple[Qwen3_5TextConfig, Qwen3_5TextModel, torch.nn.Linear]:
    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        tie_word_embeddings=False,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
        },
    )
    cfg._attn_implementation = "eager"
    ref_body = Qwen3_5TextModel(cfg).eval().to(torch.float32)
    lm_head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False).eval().to(torch.float32)
    # Perturb zero-centered RMSNorm weights so (1 + weight) vs weight is strictly tested
    with torch.no_grad():
        ref_body.norm.weight.copy_(0.1 * torch.randn_like(ref_body.norm.weight))
        for layer in ref_body.layers:
            layer.input_layernorm.weight.copy_(0.1 * torch.randn_like(layer.input_layernorm.weight))
            layer.post_attention_layernorm.weight.copy_(
                0.1 * torch.randn_like(layer.post_attention_layernorm.weight)
            )
            if layer.block_type == "full_attention":
                layer.self_attn.q_norm.weight.copy_(
                    0.1 * torch.randn_like(layer.self_attn.q_norm.weight)
                )
                layer.self_attn.k_norm.weight.copy_(
                    0.1 * torch.randn_like(layer.self_attn.k_norm.weight)
                )
            else:
                layer.linear_attn.norm.weight.copy_(
                    1.0 + 0.1 * torch.randn_like(layer.linear_attn.norm.weight)
                )
    return cfg, ref_body, lm_head


class TestLazyImportAndFactory(unittest.TestCase):
    def test_lazy_import_no_torch(self) -> None:
        code = (
            "import sys; import cuda_backend; import cuda_backend.hybrid_factory; "
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_detect_model_family(self) -> None:
        self.assertEqual(detect_model_family({"model_type": "gemma4"}), "gemma4")
        self.assertEqual(
            detect_model_family({"text_config": {"model_type": "gemma4_text"}}), "gemma4"
        )
        self.assertEqual(detect_model_family({"model_type": "qwen3_5"}), "qwen3_5")
        self.assertEqual(
            detect_model_family({"text_config": {"model_type": "qwen3_8_text"}}), "qwen3_5"
        )
        self.assertEqual(detect_model_family({"model_type": "qwen3"}), "standard")


class TestGemma4Adapter(unittest.TestCase):
    def test_dense_parity_prefill_and_decode(self) -> None:
        cfg, ref = _make_gemma4_tiny_ref(num_layers=6, num_kv_shared_layers=0, sliding_window=8)
        sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
        arch = Gemma4TextArchConfig.from_dict(cfg.to_dict())

        model = DualEmptinessGemma4Model.from_state_dict(
            arch,
            sd,
            device="cpu",
            dtype="fp32",
            offload_mode="pinned_cpu",
            protect_first=1,
            protect_last=1,
        )

        # Prompt longer than sliding_window=8 to exercise bounded sliding cache + causal mask
        prompt = [2, 11, 23, 37, 5, 19, 41, 7, 53, 29, 61, 13, 17, 3]
        gen_tokens = [44, 72, 9, 101, 25]

        w_dense = TorchWeightSparsityConfig(keep_ratio=1.0, enable_output_scale=False)
        k_full = TorchKVSparsityConfig(mode="full")

        # Prefill parity
        with torch.inference_mode():
            ref_out = ref(input_ids=torch.tensor([prompt]), use_cache=True)
            ref_logits = ref_out.logits[:, -1:, :]
            past = ref_out.past_key_values

        logits, cache, tel = model.prefill(prompt, weight_cfg=w_dense, kv_cfg=k_full)
        self.assertEqual(tuple(logits.shape), (1, 1, cfg.vocab_size))
        prefill_diff = float((logits - ref_logits).abs().max().item())
        self.assertLess(prefill_diff, 1e-4, f"Gemma-4 prefill max diff={prefill_diff}")

        # Sliding caches must be compacted to <= sliding_window
        for i in range(arch.num_hidden_layers):
            if arch.is_full_attention(i):
                self.assertIsInstance(cache[i], TorchSparseKVCache)
                self.assertEqual(cache[i].size(), len(prompt))
            else:
                self.assertIsInstance(cache[i], SlidingWindowKVCache)
                self.assertLessEqual(cache[i].size(), arch.sliding_window)

        # Multi-step Decode parity
        max_dec_diff = 0.0
        for tok in gen_tokens:
            with torch.inference_mode():
                ref_step = ref(
                    input_ids=torch.tensor([[tok]]),
                    past_key_values=past,
                    use_cache=True,
                )
                ref_step_logits = ref_step.logits[:, -1:, :]
                past = ref_step.past_key_values
            step_logits = model.decode_step(tok, cache)
            self.assertEqual(tuple(step_logits.shape), (1, 1, cfg.vocab_size))
            diff = float((step_logits - ref_step_logits).abs().max().item())
            max_dec_diff = max(max_dec_diff, diff)

        self.assertLess(max_dec_diff, 1e-4, f"Gemma-4 decode max diff={max_dec_diff}")
        self.assertEqual(tel["logical_offset"], len(prompt))
        self.assertEqual(cache[0].offset, len(prompt) + len(gen_tokens))

    def test_kv_shared_layers_and_multimodal_prefix(self) -> None:
        cfg, ref = _make_gemma4_tiny_ref(
            num_layers=12, num_kv_shared_layers=2, sliding_window=8, seed=99
        )
        # Repack keys under multimodal `model.language_model.*` prefix
        sd = {}
        for k, v in ref.state_dict().items():
            if k.startswith("model."):
                sd["model.language_model." + k[len("model.") :]] = v.detach().clone()
            else:
                sd[k] = v.detach().clone()
        wrapped_cfg = {"model_type": "gemma4", "text_config": cfg.to_dict()}
        arch = Gemma4TextArchConfig.from_dict(wrapped_cfg)

        model = DualEmptinessGemma4Model.from_state_dict(
            arch, sd, device="cpu", dtype="fp32", protect_first=1, protect_last=1
        )
        prompt = [2, 15, 31, 47, 63, 79, 95, 11, 27, 43, 59, 75]
        w_dense = TorchWeightSparsityConfig(keep_ratio=1.0, enable_output_scale=False)
        k_full = TorchKVSparsityConfig(mode="full")

        with torch.inference_mode():
            ref_logits = ref(input_ids=torch.tensor([prompt]), use_cache=True).logits[:, -1:, :]
        logits, cache, _ = model.prefill(prompt, weight_cfg=w_dense, kv_cfg=k_full)
        diff = float((logits - ref_logits).abs().max().item())
        self.assertLess(diff, 1e-4, f"Gemma-4 KV-shared prefill max diff={diff}")
        self.assertIsNone(cache[10])
        self.assertIsNone(cache[11])

    def test_dual_emptiness_and_disk_safetensors(self) -> None:
        cfg, ref = _make_gemma4_tiny_ref(num_layers=6, sliding_window=8, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_dict = {"model_type": "gemma4", "text_config": cfg.to_dict()}
            (tmp_path / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
            sd = {
                k: v.detach().contiguous()
                for k, v in ref.state_dict().items()
                if k != "lm_head.weight"
            }
            save_file(sd, str(tmp_path / "model.safetensors"))

            model = load_dual_emptiness_model(
                tmp_path,
                device="cpu",
                dtype="fp32",
                offload_mode="disk_safetensors",
                protect_first=1,
                protect_last=1,
            )
            self.assertIsInstance(model, DualEmptinessGemma4Model)
            self.assertEqual(model.host_store.host_weight_bytes(), 0)

            prompt = [2] + [(i * 7 + 3) % 120 + 1 for i in range(47)]
            w_cfg = TorchWeightSparsityConfig(
                keep_ratio=0.5, policy="uniform", offload_mode="disk_safetensors"
            )
            k_cfg = TorchKVSparsityConfig(
                mode="post_prefill",
                policy="uniform",
                keep_ratio=0.5,
                min_budget=16,
                sink_size=2,
                recent_size=8,
                obs_window=8,
            )
            logits, cache, tel = model.prefill(prompt, weight_cfg=w_cfg, kv_cfg=k_cfg)
            self.assertEqual(tuple(logits.shape), (1, 1, cfg.vocab_size))
            self.assertEqual(model.host_store.host_weight_bytes(), 0)
            self.assertGreater(tel["disk_read_bytes"], 0)
            self.assertGreater(tel["streaming_mlp_bytes"], 0)

            # Check ~50% GeGLU streaming MLP byte cut vs dense middle layers
            dense_mid_bytes = (
                len(model.streaming_layer_ids)
                * 3
                * cfg.hidden_size
                * cfg.intermediate_size
                * 4
            )
            ratio = tel["streaming_mlp_bytes"] / dense_mid_bytes
            self.assertGreaterEqual(ratio, 0.45)
            self.assertLessEqual(ratio, 0.55)

            # Global full_attention KV evicted; local sliding bounded <= sliding_window
            for i in range(model.arch.num_hidden_layers):
                if model.arch.is_full_attention(i):
                    self.assertLess(cache[i].size(), len(prompt))
                else:
                    self.assertLessEqual(cache[i].size(), cfg.sliding_window)

            # Decode step runs cleanly after eviction
            dec_logits = model.decode_step(17, cache)
            self.assertEqual(tuple(dec_logits.shape), (1, 1, cfg.vocab_size))


class TestQwen35Adapter(unittest.TestCase):
    def test_dense_parity_prefill_and_decode(self) -> None:
        cfg, ref_body, lm_head = _make_qwen35_tiny_ref(num_layers=4, seed=123)
        sd = {f"model.{k}": v.detach().clone() for k, v in ref_body.state_dict().items()}
        sd["lm_head.weight"] = lm_head.weight.detach().clone()
        arch = Qwen35TextArchConfig.from_dict(cfg.to_dict())

        model = DualEmptinessQwen35Model.from_state_dict(
            arch,
            sd,
            device="cpu",
            dtype="fp32",
            offload_mode="pinned_cpu",
            protect_first=1,
            protect_last=0,
        )

        # Prompt length 20 (exercises chunk padding in GatedDeltaNet) + 5 decode steps
        prompt = [1, 13, 27, 41, 55, 69, 83, 97, 11, 25, 39, 53, 67, 81, 95, 7, 21, 35, 49, 63]
        gen_tokens = [42, 88, 5, 119, 31]

        w_dense = TorchWeightSparsityConfig(keep_ratio=1.0, enable_output_scale=False)
        k_full = TorchKVSparsityConfig(mode="full")

        with torch.inference_mode():
            ref_out = ref_body(input_ids=torch.tensor([prompt]), use_cache=True)
            ref_logits = lm_head(ref_out.last_hidden_state[:, -1:, :])
            past = ref_out.past_key_values

        logits, cache, tel = model.prefill(prompt, weight_cfg=w_dense, kv_cfg=k_full)
        self.assertEqual(tuple(logits.shape), (1, 1, cfg.vocab_size))
        prefill_diff = float((logits - ref_logits).abs().max().item())
        self.assertLess(prefill_diff, 1e-4, f"Qwen3.5 prefill max diff={prefill_diff}")

        # Verify linear layers use O(1) GatedDeltaNetState and full layer uses TorchSparseKVCache
        for i in range(cfg.num_hidden_layers):
            if arch.is_linear_attention(i):
                self.assertIsInstance(cache[i], GatedDeltaNetState)
                self.assertEqual(cache[i].size(), 0)
            else:
                self.assertIsInstance(cache[i], TorchSparseKVCache)
                self.assertEqual(cache[i].size(), len(prompt))

        init_linear_bytes = tel["linear_state_bytes"]
        self.assertGreater(init_linear_bytes, 0)

        max_dec_diff = 0.0
        for tok in gen_tokens:
            with torch.inference_mode():
                ref_step = ref_body(
                    input_ids=torch.tensor([[tok]]),
                    past_key_values=past,
                    use_cache=True,
                )
                ref_step_logits = lm_head(ref_step.last_hidden_state[:, -1:, :])
                past = ref_step.past_key_values
            step_logits = model.decode_step(tok, cache)
            self.assertEqual(tuple(step_logits.shape), (1, 1, cfg.vocab_size))
            diff = float((step_logits - ref_step_logits).abs().max().item())
            max_dec_diff = max(max_dec_diff, diff)

        self.assertLess(max_dec_diff, 1e-4, f"Qwen3.5 decode max diff={max_dec_diff}")
        # O(1) invariant: linear_state_bytes must stay strictly identical after decode steps!
        final_linear_bytes = sum(
            int(cache[i].nbytes) for i in model.linear_attn_layer_ids
        )
        self.assertEqual(final_linear_bytes, init_linear_bytes)

    def test_dual_emptiness_and_disk_safetensors_multimodal_prefix(self) -> None:
        cfg, ref_body, lm_head = _make_qwen35_tiny_ref(num_layers=4, seed=321)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_dict = {"model_type": "qwen3_8", "text_config": cfg.to_dict()}
            cfg_dict["text_config"]["model_type"] = "qwen3_8_text"
            (tmp_path / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")

            sd = {
                f"model.language_model.{k}": v.detach().contiguous()
                for k, v in ref_body.state_dict().items()
            }
            sd["lm_head.weight"] = lm_head.weight.detach().contiguous()
            save_file(sd, str(tmp_path / "model.safetensors"))

            model = load_dual_emptiness_model(
                tmp_path,
                device="cpu",
                dtype="fp32",
                offload_mode="disk_safetensors",
                protect_first=1,
                protect_last=0,
            )
            self.assertIsInstance(model, DualEmptinessQwen35Model)
            self.assertEqual(model.host_store.host_weight_bytes(), 0)

            prompt = [(i * 11 + 5) % 120 + 1 for i in range(48)]
            w_cfg = TorchWeightSparsityConfig(
                keep_ratio=0.5, policy="uniform", offload_mode="disk_safetensors"
            )
            k_cfg = TorchKVSparsityConfig(
                mode="post_prefill",
                policy="uniform",
                keep_ratio=0.5,
                min_budget=16,
                sink_size=2,
                recent_size=8,
                obs_window=8,
            )
            logits, cache, tel = model.prefill(prompt, weight_cfg=w_cfg, kv_cfg=k_cfg)
            self.assertEqual(tuple(logits.shape), (1, 1, cfg.vocab_size))
            self.assertEqual(model.host_store.host_weight_bytes(), 0)
            self.assertGreater(tel["disk_read_bytes"], 0)

            dense_mid_bytes = (
                len(model.streaming_layer_ids)
                * 3
                * cfg.hidden_size
                * cfg.intermediate_size
                * 4
            )
            ratio = tel["streaming_mlp_bytes"] / dense_mid_bytes
            self.assertGreaterEqual(ratio, 0.45)
            self.assertLessEqual(ratio, 0.55)

            # Full attention layer (index 3) evicted; linear layers (0, 1, 2) hold O(1) state
            self.assertLess(cache[3].size(), len(prompt))
            for i in (0, 1, 2):
                self.assertEqual(cache[i].size(), 0)
                self.assertGreater(cache[i].nbytes, 0)

            # Decode step runs cleanly and keeps linear_state_bytes constant
            before_lin = sum(int(cache[i].nbytes) for i in (0, 1, 2))
            dec_logits = model.decode_step(9, cache)
            after_lin = sum(int(cache[i].nbytes) for i in (0, 1, 2))
            self.assertEqual(tuple(dec_logits.shape), (1, 1, cfg.vocab_size))
            self.assertEqual(after_lin, before_lin)


if __name__ == "__main__":
    unittest.main()

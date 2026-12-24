"""Live Metal GPU integration tests for lossless Self-Speculative Block-Skip Decoding.

Automatically skipped in non-Metal / sandboxed environments via a subprocess
Metal probe (so discovering this module never leaks ``mlx`` into ``sys.modules``).

Run on host Apple Silicon Metal GPU:
    .venv/bin/pytest tests/test_self_spec_mlx.py -v
"""

from __future__ import annotations

import subprocess
import sys
import unittest

from self_speculative import SkipSpec
from self_speculative.benchmark import build_abba_benchmark_prompts
from self_speculative.engine import (
    generate_ngram_speculative,
    generate_self_speculative,
    generate_standard_greedy,
    load_qwen3_for_speculative,
)
from structural_pruning.eval.fictional_icl import apply_chat_template_safe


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
class TestSelfSpeculativeQwen3MLX(unittest.TestCase):
    model = None
    tokenizer = None
    metadata = None
    prompt_ids: list[int] = []

    @classmethod
    def setUpClass(cls) -> None:
        cls.model, cls.tokenizer, cls.metadata = load_qwen3_for_speculative(
            "Qwen/Qwen3-1.7B",
            quantize_bits=4,
            group_size=64,
        )
        messages = [
            {
                "role": "system",
                "content": "You are a concise, precise assistant.",
            },
            {
                "role": "user",
                "content": (
                    "Write a Python function `binary_search(nums: list[int], target: int) -> int` "
                    "that returns the index of target or -1 if absent, with a brief docstring."
                ),
            },
        ]
        prompt_text = apply_chat_template_safe(
            cls.tokenizer,
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        bos_token = getattr(cls.tokenizer, "bos_token", None)
        add_special = bos_token is None or not prompt_text.startswith(bos_token)
        cls.prompt_ids = list(
            cls.tokenizer.encode(prompt_text, add_special_tokens=add_special)
        )

    def test_bit_identical_mlp_skip_and_layer_skip_with_confidence_gate(self) -> None:
        assert self.model is not None and self.tokenizer is not None
        num_layers = len(self.model.model.layers)
        max_tokens = 64

        baseline = generate_standard_greedy(
            self.model,
            self.tokenizer,
            self.prompt_ids,
            max_tokens=max_tokens,
        )
        self.assertGreater(len(baseline.emitted_token_ids), 10)

        # 1. MLP skip 50%, K=4, confidence_threshold=0.0 (fast async greedy path)
        mlp_spec = SkipSpec.uniform_middle_mlp_skip(
            num_layers=num_layers,
            skip_ratio=0.50,
            protect_first=4,
            protect_last=2,
            model_name="Qwen/Qwen3-1.7B",
        )
        mlp_res = generate_self_speculative(
            self.model,
            self.tokenizer,
            self.prompt_ids,
            mlp_spec,
            num_draft_tokens=4,
            max_tokens=max_tokens,
            temperature=0.0,
            confidence_threshold=0.0,
            verify_cache_invariant=True,
        )
        self.assertEqual(
            mlp_res.emitted_token_ids,
            baseline.emitted_token_ids,
            msg="MLP-skip 50% self-speculative decode diverged from standard greedy!",
        )
        self.assertGreater(mlp_res.num_cycles, 0)
        self.assertGreater(mlp_res.total_draft_tokens, 0)
        self.assertGreaterEqual(mlp_res.acceptance_rate, 0.0)
        self.assertLessEqual(mlp_res.acceptance_rate, 1.0)

        # 2. Layer skip 40%, K=4, confidence_threshold=0.6 (confidence-gated greedy path)
        layer_spec = SkipSpec.uniform_middle_layer_skip(
            num_layers=num_layers,
            skip_ratio=0.40,
            protect_first=4,
            protect_last=2,
            model_name="Qwen/Qwen3-1.7B",
        )
        layer_res = generate_self_speculative(
            self.model,
            self.tokenizer,
            self.prompt_ids,
            layer_spec,
            num_draft_tokens=4,
            max_tokens=max_tokens,
            temperature=0.0,
            confidence_threshold=0.6,
            verify_cache_invariant=True,
        )
        self.assertEqual(
            layer_res.emitted_token_ids,
            baseline.emitted_token_ids,
            msg="Layer-skip 40% (tau=0.6) self-speculative decode diverged from standard greedy!",
        )
        self.assertGreater(layer_res.num_cycles, 0)

    def test_stochastic_rejection_sampling_reproducibility_and_kv_invariant(self) -> None:
        assert self.model is not None and self.tokenizer is not None
        num_layers = len(self.model.model.layers)
        spec = SkipSpec.uniform_middle_mlp_skip(
            num_layers=num_layers,
            skip_ratio=0.45,
            protect_first=4,
            protect_last=2,
            model_name="Qwen/Qwen3-1.7B",
        )

        res_a = generate_self_speculative(
            self.model,
            self.tokenizer,
            self.prompt_ids,
            spec,
            num_draft_tokens=3,
            max_tokens=32,
            temperature=0.7,
            top_p=0.9,
            confidence_threshold=0.3,
            rng_seed=42,
            verify_cache_invariant=True,
        )
        res_b = generate_self_speculative(
            self.model,
            self.tokenizer,
            self.prompt_ids,
            spec,
            num_draft_tokens=3,
            max_tokens=32,
            temperature=0.7,
            top_p=0.9,
            confidence_threshold=0.3,
            rng_seed=42,
            verify_cache_invariant=True,
        )
        self.assertEqual(res_a.emitted_token_ids, res_b.emitted_token_ids)
        self.assertGreater(len(res_a.emitted_token_ids), 0)

    def test_ngram_speculative_bit_identical_high_reuse_and_pure_reasoning(self) -> None:
        assert self.model is not None and self.tokenizer is not None
        prompts_by_id = {
            p["prompt_id"]: p["prompt_text"]
            for p in build_abba_benchmark_prompts(self.tokenizer)
        }
        bos_token = getattr(self.tokenizer, "bos_token", None)

        def _encode(text: str) -> list[int]:
            add_special = bos_token is None or not text.startswith(bos_token)
            return list(self.tokenizer.encode(text, add_special_tokens=add_special))

        # 1. High-overlap prompt (code_refactor): must match 100% bit-identically AND trigger real hits/accepts!
        high_reuse_ids = _encode(prompts_by_id["code_refactor"])
        base_high = generate_standard_greedy(
            self.model,
            self.tokenizer,
            high_reuse_ids,
            max_tokens=96,
        )
        pld_high = generate_ngram_speculative(
            self.model,
            self.tokenizer,
            high_reuse_ids,
            min_ngram=4,
            max_ngram=6,
            max_draft_tokens=4,
            adaptive_draft_len=True,
            rejection_cooldown_steps=2,
            index_generated=True,
            max_tokens=96,
            verify_cache_invariant=True,
        )
        self.assertEqual(
            pld_high.emitted_token_ids,
            base_high.emitted_token_ids,
            msg="N-gram PLD diverged from standard greedy on high-overlap code_refactor prompt!",
        )
        self.assertGreater(pld_high.draft_hit_cycles, 0)
        self.assertGreater(pld_high.total_accepted_tokens, 0)
        self.assertGreater(pld_high.cpu_draft_s, 0.0)

        # 2. Pure reasoning prompt (zero copyable text): must also be 100% bit-identical!
        reasoning_ids = _encode(prompts_by_id["pure_reasoning"])
        base_reason = generate_standard_greedy(
            self.model,
            self.tokenizer,
            reasoning_ids,
            max_tokens=96,
        )
        pld_reason = generate_ngram_speculative(
            self.model,
            self.tokenizer,
            reasoning_ids,
            min_ngram=4,
            max_ngram=6,
            max_draft_tokens=4,
            adaptive_draft_len=True,
            rejection_cooldown_steps=2,
            index_generated=True,
            max_tokens=96,
            verify_cache_invariant=True,
        )
        self.assertEqual(
            pld_reason.emitted_token_ids,
            base_reason.emitted_token_ids,
            msg="N-gram PLD diverged from standard greedy on pure_reasoning prompt!",
        )
        self.assertGreater(pld_reason.num_cycles, 0)


if __name__ == "__main__":
    unittest.main()

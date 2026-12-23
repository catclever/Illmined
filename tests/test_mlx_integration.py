"""End-to-end MLX GPU integration test on a tiny random Qwen3 model.

Automatically skipped in non-Metal / sandboxed environments via
``@unittest.skipUnless(_has_metal_device(), ...)``. Uses a subprocess probe
inside ``_has_metal_device()`` so discovering this test module never leaks
``mlx`` into ``sys.modules`` or triggers Metal atexit errors in sandboxed runs.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from structural_pruning.eval.metrics import inspect_model_footprint
from structural_pruning.gqa_pruner import prune_qwen3_joint
from structural_pruning.io import (
    build_pruned_config,
    extract_qwen3_layer_specs,
    load_pruned_model,
    save_pruned_checkpoint,
)
from structural_pruning.layer_pruner import prune_qwen3_layers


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


def _build_tiny_offline_tokenizer(vocab_size: int = 512):
    """Build a self-contained offline HuggingFace tokenizer for round-trip I/O."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2}
    for idx in range(3, vocab_size):
        vocab[f"tok_{idx}"] = idx

    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
    )


def _build_tiny_random_qwen3():
    """Instantiate a tiny random 4-layer Qwen3 model with tie_word_embeddings=True."""
    import mlx.core as mx
    from mlx_lm.models.qwen3 import Model, ModelArgs

    mx.random.seed(42)
    args = ModelArgs(
        model_type="qwen3",
        hidden_size=256,
        num_hidden_layers=4,
        intermediate_size=512,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=512,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rope_theta=1000000.0,
        head_dim=64,
        tie_word_embeddings=True,
    )
    model = Model(args)
    mx.eval(model.parameters())
    model.eval()
    return model, args


@unittest.skipUnless(_has_metal_device(), "Requires Metal GPU (skipped in sandbox)")
class TestTinyQwen3MLXIntegration(unittest.TestCase):
    def test_3d_prune_quantize_save_reload_and_forward(self) -> None:
        import mlx.core as mx

        model, args = _build_tiny_random_qwen3()
        tokenizer = _build_tiny_offline_tokenizer(vocab_size=args.vocab_size)

        # Deterministic synthetic calibration token batches (4 seqs x 16 tokens)
        token_batches = [
            [1] + [3 + ((seq_i * 19 + tok_i * 7) % (args.vocab_size - 3)) for tok_i in range(15)]
            for seq_i in range(4)
        ]

        # 1. Dimension 3: Drop 1 middle-deep layer (4L -> 3L)
        layer_report = prune_qwen3_layers(
            model=model,
            token_batches=token_batches,
            num_drop_layers=1,
            protect_first=1,
            protect_last=1,
            layer_recon_steps=2,
            batch_size=2,
            verbose=False,
        )
        self.assertEqual(layer_report["num_layers_after"], 3)
        self.assertEqual(len(model.model.layers), 3)
        kept_layer_indices = list(layer_report["kept_layer_indices"])
        self.assertEqual(len(kept_layer_indices), 3)

        # 2. Dimensions 2 & 1: Joint GQA + FFN pruning on the 3 surviving layers
        joint_report = prune_qwen3_joint(
            model=model,
            token_batches=token_batches,
            target_widths=[512, 384, 512],
            target_kv_heads=[2, 1, 2],
            ffn_recon_steps=2,
            gqa_recon_steps=2,
            batch_size=2,
            verbose=False,
        )
        self.assertEqual(joint_report["target_widths"], [512, 384, 512])
        self.assertEqual(joint_report["target_kv_heads"], [2, 1, 2])
        self.assertEqual(joint_report["target_q_heads"], [4, 2, 4])

        # 3. Save 4-bit g64 quantized pruned checkpoint to a TemporaryDirectory
        specs = extract_qwen3_layer_specs(model)
        pruned_cfg = build_pruned_config(
            base_model="tiny-random-qwen3",
            kept_layer_indices=kept_layer_indices,
            layer_intermediate_sizes=specs["layer_intermediate_sizes"],
            layer_kv_heads=specs["layer_kv_heads"],
            layer_q_heads=specs["layer_q_heads"],
            quantization=None,
            pruning_metadata={"test": "tiny_3d_integration"},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = Path(tmpdir) / "base_meta"
            base_dir.mkdir(parents=True, exist_ok=True)
            (base_dir / "config.json").write_text(
                json.dumps(dataclasses.asdict(args), indent=2) + "\n",
                encoding="utf-8",
            )
            out_dir = Path(tmpdir) / "pruned_q4"

            saved_path = save_pruned_checkpoint(
                model=model,
                tokenizer=tokenizer,
                output_dir=str(out_dir),
                pruned_config=pruned_cfg,
                source_model_path=str(base_dir),
                quantize_bits=4,
                group_size=64,
            )

            # 4. Reload with strict=True inside load_pruned_model and run real forward pass
            reloaded_model, reloaded_tok, reloaded_cfg = load_pruned_model(saved_path)
            self.assertIsNotNone(reloaded_tok)
            self.assertEqual(reloaded_cfg["quantization"]["bits"], 4)
            self.assertEqual(reloaded_cfg["quantization"]["group_size"], 64)

            x = mx.array([[1, 3, 4, 5, 6, 7, 8, 9]], dtype=mx.int32)
            logits = reloaded_model(x)
            mx.eval(logits)

            self.assertEqual(tuple(logits.shape), (1, 8, 512))
            self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))

            fp = inspect_model_footprint(reloaded_model)
            self.assertEqual(fp["num_layers"], 3)
            self.assertEqual(fp["layer_kv_heads"], [2, 1, 2])
            self.assertEqual(sum(fp["layer_kv_heads"]), 5)
            self.assertEqual(fp["layer_intermediate_sizes"], [512, 384, 512])
            avg_ffn = sum(fp["layer_intermediate_sizes"]) / len(fp["layer_intermediate_sizes"])
            self.assertAlmostEqual(avg_ffn, 469.3333333, places=1)
            self.assertTrue(fp["is_quantized"])
            self.assertEqual(fp["quantization_bits"], [4])

    def test_no_ridge_ablation_skips_ridge_on_tiny_qwen3(self) -> None:
        model, args = _build_tiny_random_qwen3()
        token_batches = [
            [1] + [3 + ((seq_i * 13 + tok_i * 5) % (args.vocab_size - 3)) for tok_i in range(15)]
            for seq_i in range(4)
        ]

        report = prune_qwen3_joint(
            model=model,
            token_batches=token_batches,
            target_widths=[512, 384, 384, 512],
            target_kv_heads=[2, 1, 2, 2],
            ffn_recon_steps=0,
            gqa_recon_steps=0,
            batch_size=2,
            verbose=False,
            use_ridge=False,
        )
        self.assertFalse(report["use_ridge"])
        for lr in report["layers"]:
            if lr["gqa"]["pruned"]:
                self.assertFalse(lr["gqa"]["ridge_accepted"])
                self.assertEqual(lr["gqa"]["mse_ridge"], lr["gqa"]["mse_naive"])
            if lr["ffn"]["pruned"]:
                self.assertFalse(lr["ffn"]["ridge_accepted"])
                self.assertEqual(lr["ffn"]["mse_ridge"], lr["ffn"]["mse_naive"])


if __name__ == "__main__":
    unittest.main()

"""Unit tests for Illmined's unified 5-dimensional evaluation suite.

All tests execute cleanly without an Apple Silicon Metal GPU device, verifying
pure scoring/metric/footprint/reporting logic, dataset contracts, mocked runner
helpers, and syntax compilation of every module under ``structural_pruning/``.
"""

from __future__ import annotations

import json
import math
import py_compile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from structural_pruning.eval.benchmarks import _select_balanced_questions
from structural_pruning.eval.fictional_icl import (
    FICTIONAL_ICL_CASES,
    apply_chat_template_safe,
    format_fictional_prompt,
    score_fictional_answer,
    strip_thinking_block,
)
from structural_pruning.eval.metrics import (
    compute_ppl_from_nll,
    compute_repetition_metrics,
    compute_sliding_window_spans,
    estimate_kv_cache_bytes,
    inspect_model_footprint,
)
from structural_pruning.eval.report import (
    evaluate_icl_gate,
    render_markdown_report,
    save_eval_report,
)
from structural_pruning.eval.runner import ALL_SUITES, resolve_suites

REPO_ROOT = Path(__file__).resolve().parents[1]


class _MockQwen3Tokenizer:
    def __init__(self) -> None:
        self.last_kwargs: dict = {}

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
    ) -> str:
        self.last_kwargs = {
            "tokenize": tokenize,
            "add_generation_prompt": add_generation_prompt,
            "enable_thinking": enable_thinking,
        }
        return f"<think_enabled={enable_thinking}>|" + "|".join(m["content"] for m in messages)


class _MockLegacyTokenizer:
    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        return "LEGACY|" + "|".join(m["content"] for m in messages)


class _MockLinear:
    def __init__(self, out_dim: int, in_dim: int, dtype=np.float16, bias: bool = False) -> None:
        self.weight = np.zeros((out_dim, in_dim), dtype=dtype)
        if bias:
            self.bias = np.zeros((out_dim,), dtype=dtype)


class _MockQuantizedLinear:
    """Duck-typed mirror of ``mlx.nn.QuantizedLinear``."""

    def __init__(
        self,
        out_dim: int,
        in_dim: int,
        bits: int = 4,
        group_size: int = 64,
        has_biases: bool = True,
        has_output_bias: bool = False,
    ) -> None:
        assert (in_dim * bits) % 32 == 0
        assert in_dim % group_size == 0
        self.bits = bits
        self.group_size = group_size
        self.weight = np.zeros((out_dim, (in_dim * bits) // 32), dtype=np.uint32)
        self.scales = np.zeros((out_dim, in_dim // group_size), dtype=np.float16)
        self.biases = np.zeros((out_dim, in_dim // group_size), dtype=np.float16) if has_biases else None
        if has_output_bias:
            self.bias = np.zeros((out_dim,), dtype=np.float16)


class _MockAttention:
    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        quantized: bool = False,
    ) -> None:
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        cls = _MockQuantizedLinear if quantized else _MockLinear
        self.q_proj = cls(n_heads * head_dim, hidden_size)
        self.k_proj = cls(n_kv_heads * head_dim, hidden_size)
        self.v_proj = cls(n_kv_heads * head_dim, hidden_size)
        self.o_proj = cls(hidden_size, n_heads * head_dim)
        self.q_norm = SimpleNamespace(weight=np.ones((head_dim,), dtype=np.float16))
        self.k_norm = SimpleNamespace(weight=np.ones((head_dim,), dtype=np.float16))


class _MockMLP:
    def __init__(self, hidden_size: int, intermediate_size: int, quantized: bool = False) -> None:
        cls = _MockQuantizedLinear if quantized else _MockLinear
        self.gate_proj = cls(intermediate_size, hidden_size)
        self.up_proj = cls(intermediate_size, hidden_size)
        self.down_proj = cls(hidden_size, intermediate_size)


class _MockLayer:
    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        intermediate_size: int,
        quantized: bool = False,
    ) -> None:
        self.self_attn = _MockAttention(hidden_size, n_heads, n_kv_heads, head_dim, quantized=quantized)
        self.mlp = _MockMLP(hidden_size, intermediate_size, quantized=quantized)
        self.input_layernorm = SimpleNamespace(weight=np.ones((hidden_size,), dtype=np.float16))
        self.post_attention_layernorm = SimpleNamespace(weight=np.ones((hidden_size,), dtype=np.float16))


class _MockModel:
    def __init__(
        self,
        vocab_size: int = 128,
        hidden_size: int = 128,
        head_dim: int = 32,
        layer_specs: list[tuple[int, int, int]] | None = None,
        quantized: bool = False,
    ) -> None:
        # layer_specs: list of (n_heads, n_kv_heads, intermediate_size)
        layer_specs = layer_specs or [(4, 2, 256), (4, 1, 192)]
        self.args = SimpleNamespace(hidden_size=hidden_size, head_dim=head_dim)
        embed_cls = _MockQuantizedLinear if quantized else _MockLinear
        self.embed_tokens = embed_cls(vocab_size, hidden_size)
        self.layers = [
            _MockLayer(hidden_size, nh, nkv, head_dim, inter, quantized=quantized)
            for nh, nkv, inter in layer_specs
        ]
        self.norm = SimpleNamespace(weight=np.ones((hidden_size,), dtype=np.float16))


class TestFictionalICL(unittest.TestCase):
    def test_cases_structure_and_canonical_zeta_story(self) -> None:
        self.assertEqual(len(FICTIONAL_ICL_CASES), 6)
        languages = {c["language"] for c in FICTIONAL_ICL_CASES}
        self.assertEqual(languages, {"zh", "en"})

        case_ids = [c["case_id"] for c in FICTIONAL_ICL_CASES]
        self.assertEqual(len(case_ids), len(set(case_ids)))
        self.assertEqual(case_ids[0], "zeta_crystal_plague")

        zeta_passage = FICTIONAL_ICL_CASES[0]["passage"]
        for expected_term in ("泽塔星", "晶体瘟疫", "暗影之手", "艾琳博士", "光流盾", "85%"):
            self.assertIn(expected_term, zeta_passage)

        for case in FICTIONAL_ICL_CASES:
            self.assertGreaterEqual(len(case["questions"]), 2)
            self.assertLessEqual(len(case["questions"]), 3)
            for qa in case["questions"]:
                self.assertTrue(qa["question"].strip())
                self.assertGreaterEqual(len(qa["required_fact_groups"]), 2)
                for group in qa["required_fact_groups"]:
                    self.assertTrue(len(group) >= 1)
                    self.assertTrue(all(isinstance(alias, str) and alias.strip() for alias in group))

    def test_strip_thinking_block(self) -> None:
        self.assertEqual(
            strip_thinking_block("<think>internal reasoning</think>\nFinal answer: 85%"),
            "Final answer: 85%",
        )
        self.assertEqual(
            strip_thinking_block("<think>truncated reasoning without close"),
            "",
        )
        self.assertEqual(strip_thinking_block("Plain answer."), "Plain answer.")

    def test_chat_template_safe_and_prompt_formatting(self) -> None:
        qwen_tok = _MockQwen3Tokenizer()
        prompt = format_fictional_prompt("泽塔星发生晶体瘟疫。", "发生了什么？", tokenizer=qwen_tok)
        self.assertFalse(qwen_tok.last_kwargs["enable_thinking"])
        self.assertIn("<think_enabled=False>", prompt)

        legacy_tok = _MockLegacyTokenizer()
        prompt_legacy = apply_chat_template_safe(
            legacy_tok, [{"role": "user", "content": "Hello"}], enable_thinking=False
        )
        self.assertTrue(prompt_legacy.startswith("LEGACY|Hello"))

        fallback_prompt = apply_chat_template_safe(
            None, [{"role": "user", "content": "Hello"}], add_generation_prompt=True
        )
        self.assertIn("User: Hello", fallback_prompt)
        self.assertTrue(fallback_prompt.endswith("Assistant:"))

    def test_score_fictional_answer_variants(self) -> None:
        groups = [["暗影之手"], ["星际调查局", "FIB"], ["85%"]]

        # Full exact hit
        res_full = score_fictional_answer(
            "源头是暗影之手，由星际调查局披露，挽救了85%的服务器。",
            groups,
        )
        self.assertTrue(res_full["exact_pass"])
        self.assertAlmostEqual(res_full["fact_recall"], 1.0)
        self.assertEqual(res_full["missing_groups"], [])

        # Synonym + case-insensitive hit + residual <think> block stripped
        res_syn = score_fictional_answer(
            "<think>Let me check... maybe something else</think>\n是由暗影之手投放的，fib报告指出挽救了85%。",
            groups,
        )
        self.assertTrue(res_syn["exact_pass"])
        self.assertEqual(res_syn["matched_facts"], 3)

        # Partial miss
        res_partial = score_fictional_answer("源头是暗影之手，挽救了85%。", groups)
        self.assertFalse(res_partial["exact_pass"])
        self.assertEqual(res_partial["matched_facts"], 2)
        self.assertAlmostEqual(res_partial["fact_recall"], 2 / 3)
        self.assertEqual(res_partial["missing_groups"], [["星际调查局", "FIB"]])

        # Empty / garbled / unclosed thinking
        res_empty = score_fictional_answer("", groups)
        self.assertFalse(res_empty["exact_pass"])
        self.assertEqual(res_empty["matched_facts"], 0)
        self.assertEqual(res_empty["fact_recall"], 0.0)

        res_unclosed_think = score_fictional_answer("<think>暗影之手 FIB 85%", groups)
        self.assertEqual(res_unclosed_think["matched_facts"], 0)


class TestSlidingWindowAndPPL(unittest.TestCase):
    def test_sliding_window_overlapping_exact_coverage(self) -> None:
        total_len = 25
        spans = compute_sliding_window_spans(total_len=total_len, window_size=8, stride=4)
        scored_indices: list[int] = []
        for start, end, score_offset in spans:
            self.assertGreaterEqual(start, 0)
            self.assertLessEqual(end, total_len)
            self.assertLessEqual(end - start, 8)
            scored_indices.extend(range(start + 1 + score_offset, end))
        # Every token 1..total_len-1 scored exactly once
        self.assertEqual(scored_indices, list(range(1, total_len)))

    def test_sliding_window_non_overlapping_no_double_scoring(self) -> None:
        for total_len in (2, 7, 16, 17, 25):
            spans = compute_sliding_window_spans(total_len=total_len, window_size=8, stride=8)
            scored_indices: list[int] = []
            for start, end, score_offset in spans:
                scored_indices.extend(range(start + 1 + score_offset, end))
            # Zero double-scoring and strictly increasing
            self.assertEqual(len(scored_indices), len(set(scored_indices)))
            self.assertEqual(scored_indices, sorted(scored_indices))
            self.assertTrue(all(1 <= idx < total_len for idx in scored_indices))

    def test_sliding_window_edge_cases(self) -> None:
        self.assertEqual(compute_sliding_window_spans(0, 8, 4), [])
        self.assertEqual(compute_sliding_window_spans(1, 8, 4), [])
        self.assertEqual(compute_sliding_window_spans(5, 8, 4), [(0, 5, 0)])
        with self.assertRaises(ValueError):
            compute_sliding_window_spans(10, 1, 1)
        with self.assertRaises(ValueError):
            compute_sliding_window_spans(10, 8, 9)

    def test_compute_ppl_from_nll(self) -> None:
        self.assertAlmostEqual(compute_ppl_from_nll(0.0, 10), 1.0)
        self.assertAlmostEqual(compute_ppl_from_nll(math.log(12.5) * 40, 40), 12.5, places=6)
        self.assertTrue(math.isinf(compute_ppl_from_nll(10000.0, 10)))
        with self.assertRaises(ValueError):
            compute_ppl_from_nll(1.0, 0)


class TestRepetitionMetrics(unittest.TestCase):
    def test_normal_english_and_chinese_prose(self) -> None:
        en_prose = (
            "During our coastal journey across Maui, we started each morning watching volcanic "
            "sunrises above Haleakala before exploring quiet botanical gardens along the Hana "
            "highway. Local artisans demonstrated traditional wood carving and shared stories "
            "about Polynesian navigation across open ocean currents using stars and swells."
        )
        m_en = compute_repetition_metrics(en_prose)
        self.assertFalse(m_en["is_degenerate_loop"])
        self.assertGreater(m_en["distinct_2"], 0.85)
        self.assertGreater(m_en["distinct_3"], 0.90)

        zh_prose = (
            "清晨的青砾湾笼罩在稀薄的高原薄雾中，微电网调度室内的仪表盘稳定闪烁着绿光。"
            "工程师们核对了夜间低温放电曲线，确认钠钒固态电池组在零下二十八摄氏度下依然保持"
            "高效输出，随后将光伏阵列的并网功率逐步提升至额定水平，保障全镇居民的供暖需求。"
        )
        m_zh = compute_repetition_metrics(zh_prose)
        self.assertFalse(m_zh["is_degenerate_loop"])
        self.assertGreater(m_zh["distinct_2"], 0.85)
        self.assertGreater(m_zh["distinct_3"], 0.90)

    def test_collapsed_loops_detected(self) -> None:
        heading_collapse = "**Introduction**\n" * 30
        self.assertTrue(compute_repetition_metrics(heading_collapse)["is_degenerate_loop"])

        sentence_loop = "The model failed to converge because of layer collapse. " * 10
        self.assertTrue(compute_repetition_metrics(sentence_loop)["is_degenerate_loop"])

        char_flood = "0" * 120
        m_flood = compute_repetition_metrics(char_flood)
        self.assertTrue(m_flood["is_degenerate_loop"])
        self.assertGreater(m_flood["repeated_char_window_ratio"], 0.9)

        zh_loop = "根据报道，光流盾协议阻断了晶体瘟疫的传播。" * 8
        self.assertTrue(compute_repetition_metrics(zh_loop)["is_degenerate_loop"])

    def test_token_ids_mode(self) -> None:
        m = compute_repetition_metrics("ignored", token_ids=[1, 2, 3, 4] * 10)
        self.assertTrue(m["is_degenerate_loop"])
        self.assertGreaterEqual(m["max_4gram_repeat"], 10)


class TestKVCacheAndFootprint(unittest.TestCase):
    def test_estimate_kv_cache_bytes_uniform_and_heterogeneous(self) -> None:
        # Uniform Qwen3-1.7B-like: 28 layers, 8 KV heads, head_dim=128, seq=2048, fp16 (2 bytes)
        uniform = estimate_kv_cache_bytes([8] * 28, head_dim=128, seq_len=2048, dtype_bytes=2)
        expected = 2 * 1 * 2048 * 128 * 2 * (28 * 8)
        self.assertEqual(uniform, expected)

        # Heterogeneous GQA + pruned layer (0 KV heads)
        hetero = estimate_kv_cache_bytes([8, 8, 4, 4, 2, 0], head_dim=128, seq_len=2048, dtype_bytes=2)
        self.assertEqual(hetero, 2 * 2048 * 128 * 2 * 26)

        # Layer-pruned (fewer layers)
        pruned = estimate_kv_cache_bytes([8] * 20, head_dim=128, seq_len=2048, dtype_bytes=2)
        self.assertEqual(pruned * 28, uniform * 20)

    def test_inspect_model_footprint_dense_vs_quantized(self) -> None:
        specs = [(4, 2, 256), (4, 1, 192)]
        dense_model = _MockModel(vocab_size=128, hidden_size=128, head_dim=32, layer_specs=specs, quantized=False)
        quant_model = _MockModel(vocab_size=128, hidden_size=128, head_dim=32, layer_specs=specs, quantized=True)

        fp_dense = inspect_model_footprint(dense_model)
        fp_quant = inspect_model_footprint(quant_model)

        # Logical parameter counts MUST be identical between dense BF16 and 4-bit quantized!
        self.assertEqual(fp_dense["logical_params"], fp_quant["logical_params"])
        self.assertFalse(fp_dense["is_quantized"])
        self.assertTrue(fp_quant["is_quantized"])
        self.assertEqual(fp_quant["quantization_bits"], [4])

        # Physical weight bytes of 4-bit quantized model must be significantly smaller than FP16
        self.assertLess(fp_quant["weight_bytes"], fp_dense["weight_bytes"] * 0.4)

        # Exact per-layer architectural metadata
        self.assertEqual(fp_dense["num_layers"], 2)
        self.assertEqual(fp_dense["head_dim"], 32)
        self.assertEqual(fp_dense["layer_kv_heads"], [2, 1])
        self.assertEqual(fp_dense["layer_intermediate_sizes"], [256, 192])
        self.assertEqual(fp_quant["layer_kv_heads"], [2, 1])
        self.assertEqual(fp_quant["layer_intermediate_sizes"], [256, 192])


class TestReportingAndRunnerHelpers(unittest.TestCase):
    def _sample_results(self, label: str, weight_gb: float, icl_recall: float, ppl: float, decode_tps: float) -> dict:
        return {
            "schema_version": "1.0",
            "model_label": label,
            "timestamp_utc": "2026-12-23T00:00:00Z",
            "fast_mode": True,
            "suites_requested": list(ALL_SUITES),
            "footprint": {
                "logical_params": 1_720_000_000,
                "weight_bytes": int(weight_gb * (1024**3)),
                "weight_gb": weight_gb,
                "num_layers": 28,
                "head_dim": 128,
                "layer_kv_heads": [8] * 28,
                "layer_intermediate_sizes": [6144] * 28,
                "is_quantized": weight_gb < 2.0,
                "quantization_bits": [4] if weight_gb < 2.0 else [],
            },
            "speed_memory": {
                "logical_params": 1_720_000_000,
                "weight_gb": weight_gb,
                "active_mem_gb": weight_gb + 0.2,
                "peak_mem_gb": weight_gb + 0.5,
                "kv_cache_mb_at_2k": 224.0,
                "prefill_ttft_s": 0.40,
                "prefill_tok_s": 1280.0,
                "decode_tok_s": decode_tps,
            },
            "fictional_icl": {
                "num_cases": 3,
                "num_questions": 8,
                "matched_facts": int(round(icl_recall * 20)),
                "total_facts": 20,
                "overall_fact_recall": icl_recall,
                "passed_questions": 8 if icl_recall >= 0.99 else 5,
                "question_pass_rate": 1.0 if icl_recall >= 0.99 else 0.625,
                "loop_count": 0,
                "cases": [
                    {
                        "case_id": "zeta_crystal_plague",
                        "language": "zh",
                        "matched_facts": 7,
                        "total_facts": 7,
                        "fact_recall": 1.0,
                        "passed_questions": 3,
                        "num_questions": 3,
                        "has_loop": False,
                    }
                ],
            },
            "wikitext_ppl": {"ppl": ppl, "scored_tokens": 2048},
            "hellaswag": {"accuracy": 0.65, "accuracy_pct": 65.0, "correct": 13, "total": 20, "offset": 100},
            "open_gen": {
                "num_prompts": 2,
                "mean_distinct_2": 0.88,
                "mean_distinct_3": 0.94,
                "degenerate_loop_count": 0,
                "degenerate_loop_rate": 0.0,
                "samples": [
                    {
                        "question_id": 81,
                        "category": "writing",
                        "generated_tokens": 120,
                        "generated_text": "Aloha from Maui, where volcanic ridges meet turquoise reefs.",
                        "repetition_metrics": {"distinct_2": 0.88, "distinct_3": 0.94, "is_degenerate_loop": False},
                    }
                ],
            },
        }

    def test_render_single_and_baseline_comparison(self) -> None:
        base = self._sample_results("Qwen/Qwen3-1.7B", weight_gb=3.44, icl_recall=0.95, ppl=11.50, decode_tps=55.0)
        cand = self._sample_results("Qwen/Qwen3-1.7B (4-bit)", weight_gb=1.05, icl_recall=0.95, ppl=11.85, decode_tps=120.0)

        md_single = render_markdown_report(base)
        self.assertIn("5-Dimensional Unified Summary", md_single)
        self.assertIn("**PASS**", md_single)
        self.assertNotIn("Baseline Comparison Delta Summary", md_single)

        md_diff = render_markdown_report(cand, baseline=base)
        for token in ("ΔParams%", "ΔWeight%", "ΔKV%", "ΔICL", "ΔPPL", "ΔHellaSwag", "ΔPrefill%", "ΔDecode%"):
            self.assertIn(token, md_diff)
        self.assertIn("**PASS**", md_diff)

        # Degraded candidate must FAIL the ICL gate
        bad = self._sample_results("Pruned-Broken", weight_gb=1.0, icl_recall=0.60, ppl=42.0, decode_tps=150.0)
        gate_bad = evaluate_icl_gate(bad, baseline=base)
        self.assertEqual(gate_bad["status"], "FAIL")

        with tempfile.TemporaryDirectory() as tmpdir:
            base_json, _ = save_eval_report(base, tmpdir, "baseline")
            cand_json, cand_md = save_eval_report(cand, tmpdir, "candidate", baseline_path=base_json)
            self.assertTrue(Path(cand_json).exists())
            self.assertTrue(Path(cand_md).exists())
            saved = json.loads(Path(cand_json).read_text(encoding="utf-8"))
            self.assertEqual(saved["icl_gate"]["status"], "PASS")
            self.assertIn("Baseline Comparison Delta Summary", Path(cand_md).read_text(encoding="utf-8"))

    def test_resolve_suites_and_balanced_questions(self) -> None:
        self.assertEqual(resolve_suites(["all"]), list(ALL_SUITES))
        self.assertEqual(resolve_suites(["fictional_icl,speed_memory", "fictional_icl"]), ["fictional_icl", "speed_memory"])
        with self.assertRaises(ValueError):
            resolve_suites(["nonexistent_suite"])

        qs = [
            {"question_id": 1, "category": "writing"},
            {"question_id": 2, "category": "writing"},
            {"question_id": 3, "category": "reasoning"},
            {"question_id": 4, "category": "reasoning"},
        ]
        picked = _select_balanced_questions(qs, categories=("writing", "reasoning"), max_prompts=2)
        self.assertEqual([q["category"] for q in picked], ["writing", "reasoning"])

    def test_py_compile_all_structural_pruning_modules(self) -> None:
        py_files = sorted((REPO_ROOT / "structural_pruning").rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 7)
        for path in py_files:
            py_compile.compile(str(path), doraise=True)


if __name__ == "__main__":
    unittest.main()

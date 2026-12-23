"""Unit tests for rigorous evaluation upgrades, paired speed, Pareto table, and ablation CLI.

All tests execute cleanly without a Metal GPU device (zero top-level ``mlx``
imports). Covers:
  1. Fictional ICL exact 3 dev + 3 holdout split invariants & holdout gating.
  2. Interleaved paired speed statistics & thermal clock-drift cancellation.
  3. Pareto frontier table rendering (with & without paired speed overrides).
  4. Rigorous non-fast evaluation defaults (500 HellaSwag, 16384 PPL, 6 ICL, 6 Open-Gen)
     and CLI parsing for ``--no-ridge``, ``--hellaswag-samples``, ``--ppl-max-tokens``,
     ``--open-gen-prompts``, and 2/3/4/6/8-bit quantization with 32/64/128 group sizes.
"""

from __future__ import annotations

import inspect
import json
import py_compile
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from structural_pruning.eval import benchmarks
from structural_pruning.eval.fictional_icl import (
    DEV_ICL_CASE_IDS,
    FICTIONAL_ICL_CASES,
    HOLDOUT_ICL_CASE_IDS,
)
from structural_pruning.eval.paired_speed import (
    build_arg_parser as build_paired_speed_parser,
    render_paired_speed_markdown,
    summarize_paired_trials_np,
)
from structural_pruning.eval.pareto_table import (
    main as pareto_table_main,
    render_pareto_markdown,
)
from structural_pruning.eval.report import evaluate_icl_gate, render_markdown_report
from structural_pruning.eval.runner import (
    ALL_SUITES,
    FAST_ICL_CASE_IDS,
    build_arg_parser as build_eval_parser,
    evaluate_model,
)
from structural_pruning.ffn_pruner import prune_qwen3_ffn, prune_single_layer_ffn
from structural_pruning.gqa_pruner import (
    prune_qwen3_gqa,
    prune_qwen3_joint,
    prune_single_layer_gqa,
)
from structural_pruning.prune_cli import build_arg_parser as build_prune_parser

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestDevHoldoutICLSplit(unittest.TestCase):
    def test_fictional_icl_cases_exact_dev_and_holdout_splits(self) -> None:
        self.assertEqual(len(FICTIONAL_ICL_CASES), 6)

        splits = [c["split"] for c in FICTIONAL_ICL_CASES]
        self.assertEqual(splits, ["dev", "dev", "dev", "holdout", "holdout", "holdout"])

        expected_dev = (
            "zeta_crystal_plague",
            "korsan_amber_tablet",
            "helion_drive_fault",
        )
        expected_holdout = (
            "abyssal_glimmer_squid",
            "vermilion_bridge_treaty",
            "kestrel_microgrid_battery",
        )
        self.assertEqual(DEV_ICL_CASE_IDS, expected_dev)
        self.assertEqual(HOLDOUT_ICL_CASE_IDS, expected_holdout)
        self.assertEqual(FAST_ICL_CASE_IDS, expected_dev)
        self.assertEqual(tuple(c["case_id"] for c in FICTIONAL_ICL_CASES[:3]), expected_dev)
        self.assertEqual(tuple(c["case_id"] for c in FICTIONAL_ICL_CASES[3:]), expected_holdout)

    def test_run_fictional_icl_per_split_aggregates_full_and_fast(self) -> None:
        # Build a deterministic mock generator that answers dev cases perfectly
        # and misses 1 fact group on holdout cases.
        answers_by_question: dict[str, str] = {}
        for case in FICTIONAL_ICL_CASES:
            for qa in case["questions"]:
                groups = qa["required_fact_groups"]
                if case["split"] == "dev":
                    answers_by_question[qa["question"]] = " ".join(g[0] for g in groups)
                else:
                    # Drop the last fact group on holdout questions
                    answers_by_question[qa["question"]] = " ".join(g[0] for g in groups[:-1])

        def _fake_greedy_generate(model, tokenizer, prompt, max_tokens=160, prefill_step_size=512):
            for q_text, ans in answers_by_question.items():
                if q_text in prompt:
                    return ans, [10, 11, 12, 13], {"prompt_tokens": 10.0, "generated_tokens": 4.0, "prefill_s": 0.01, "decode_s": 0.01}
            raise AssertionError(f"Unexpected prompt: {prompt}")

        with mock.patch.object(benchmarks, "_greedy_generate", side_effect=_fake_greedy_generate):
            full_res = benchmarks.run_fictional_icl(model=None, tokenizer=None)
            self.assertEqual(full_res["num_cases"], 6)
            self.assertAlmostEqual(full_res["dev_fact_recall"], 1.0)
            self.assertEqual(full_res["dev_matched_facts"], full_res["dev_total_facts"])
            self.assertEqual(full_res["dev_loop_count"], 0)
            self.assertIsNotNone(full_res["holdout_fact_recall"])
            self.assertLess(full_res["holdout_fact_recall"], 1.0)
            self.assertGreater(full_res["holdout_total_facts"], 0)
            self.assertEqual(full_res["holdout_loop_count"], 0)
            self.assertEqual(
                full_res["dev_total_facts"] + full_res["holdout_total_facts"],
                full_res["total_facts"],
            )
            self.assertEqual([c["split"] for c in full_res["cases"]], ["dev", "dev", "dev", "holdout", "holdout", "holdout"])

            fast_res = benchmarks.run_fictional_icl(
                model=None, tokenizer=None, case_ids=FAST_ICL_CASE_IDS
            )
            self.assertEqual(fast_res["num_cases"], 3)
            self.assertAlmostEqual(fast_res["dev_fact_recall"], 1.0)
            self.assertIsNone(fast_res["holdout_fact_recall"])
            self.assertEqual(fast_res["holdout_matched_facts"], 0)
            self.assertEqual(fast_res["holdout_total_facts"], 0)
            self.assertEqual(fast_res["holdout_loop_count"], 0)

    def test_evaluate_icl_gate_holdout_enforcement_and_markdown_rendering(self) -> None:
        base_pass = {
            "model_label": "Candidate-Good",
            "fictional_icl": {
                "overall_fact_recall": 0.92,
                "dev_fact_recall": 0.95,
                "dev_matched_facts": 19,
                "dev_total_facts": 20,
                "dev_loop_count": 0,
                "holdout_fact_recall": 0.89,
                "holdout_matched_facts": 17,
                "holdout_total_facts": 19,
                "holdout_loop_count": 0,
                "question_pass_rate": 0.86,
                "loop_count": 0,
                "cases": [
                    {
                        "case_id": "zeta_crystal_plague",
                        "split": "dev",
                        "language": "zh",
                        "matched_facts": 7,
                        "total_facts": 7,
                        "fact_recall": 1.0,
                        "passed_questions": 3,
                        "num_questions": 3,
                        "has_loop": False,
                    },
                    {
                        "case_id": "abyssal_glimmer_squid",
                        "split": "holdout",
                        "language": "en",
                        "matched_facts": 6,
                        "total_facts": 7,
                        "fact_recall": 6 / 7,
                        "passed_questions": 1,
                        "num_questions": 2,
                        "has_loop": False,
                    },
                ],
            },
        }
        gate_ok = evaluate_icl_gate(base_pass)
        self.assertEqual(gate_ok["status"], "PASS")
        self.assertAlmostEqual(gate_ok["dev_recall"], 0.95)
        self.assertAlmostEqual(gate_ok["holdout_recall"], 0.89)

        # Overfit to dev (100%) so overall >= 85%, but holdout < 85% -> MUST FAIL
        overfit_dev = {
            "fictional_icl": {
                "overall_fact_recall": 0.90,
                "dev_fact_recall": 1.00,
                "holdout_fact_recall": 0.80,
                "loop_count": 0,
                "holdout_loop_count": 0,
            }
        }
        gate_overfit = evaluate_icl_gate(overfit_dev)
        self.assertEqual(gate_overfit["status"], "FAIL")
        self.assertIn("holdout fact recall", gate_overfit["reason"])

        # Holdout loop detected -> MUST FAIL
        holdout_loop = {
            "fictional_icl": {
                "overall_fact_recall": 0.95,
                "dev_fact_recall": 1.00,
                "holdout_fact_recall": 0.90,
                "loop_count": 1,
                "holdout_loop_count": 1,
            }
        }
        gate_loop = evaluate_icl_gate(holdout_loop)
        self.assertEqual(gate_loop["status"], "FAIL")
        self.assertIn("holdout ICL answers", gate_loop["reason"])

        # Fast mode (holdout_fact_recall is None) -> PASS if dev/overall >= 85%
        fast_only = {
            "fictional_icl": {
                "overall_fact_recall": 0.95,
                "dev_fact_recall": 0.95,
                "holdout_fact_recall": None,
                "loop_count": 0,
                "holdout_loop_count": 0,
            }
        }
        self.assertEqual(evaluate_icl_gate(fast_only)["status"], "PASS")

        # Markdown explicitly displays ICL Dev Recall & ICL Holdout Recall + Split column
        md = render_markdown_report(base_pass)
        self.assertIn("ICL Dev Recall", md)
        self.assertIn("ICL Holdout Recall", md)
        self.assertIn("| Case ID | Split | Lang |", md)
        self.assertIn("| `abyssal_glimmer_squid` | holdout | en |", md)


class TestPairedSpeedStatistics(unittest.TestCase):
    def test_summarize_paired_trials_exact_quantiles_and_drift_cancellation(self) -> None:
        # Simulate severe linear thermal throttling (45% slowdown across 5 trials)
        # affecting both models identically.
        drift = np.array([1.00, 0.85, 0.75, 0.65, 0.55], dtype=np.float64)
        base_prefill = 1000.0 * drift
        cand_prefill = 1200.0 * drift  # true 1.20x (+20.0%) speedup
        base_decode = 100.0 * drift
        cand_decode = 115.0 * drift  # true 1.15x (+15.0%) speedup

        summary = summarize_paired_trials_np(
            base_prefill_tok_s=base_prefill,
            cand_prefill_tok_s=cand_prefill,
            base_decode_tok_s=base_decode,
            cand_decode_tok_s=cand_decode,
        )

        self.assertEqual(summary["num_trials"], 5)
        self.assertAlmostEqual(summary["baseline_prefill_median"], 750.0, places=6)
        self.assertAlmostEqual(summary["baseline_prefill_p25"], 650.0, places=6)
        self.assertAlmostEqual(summary["baseline_prefill_p75"], 850.0, places=6)
        self.assertAlmostEqual(summary["baseline_prefill_iqr"], 200.0, places=6)
        self.assertAlmostEqual(summary["baseline_decode_median"], 75.0, places=6)
        self.assertAlmostEqual(summary["baseline_decode_iqr"], 20.0, places=6)

        # Despite huge raw IQR due to thermal throttling, per-trial paired ratios
        # cancel drift completely and recover exact true speedup with 0.0 IQR!
        self.assertAlmostEqual(summary["median_prefill_speedup"], 1.20, places=9)
        self.assertAlmostEqual(summary["prefill_speedup_iqr"], 0.0, places=9)
        self.assertAlmostEqual(summary["prefill_delta_pct"], 20.0, places=9)

        self.assertAlmostEqual(summary["median_decode_speedup"], 1.15, places=9)
        self.assertAlmostEqual(summary["decode_speedup_iqr"], 0.0, places=9)
        self.assertAlmostEqual(summary["decode_delta_pct"], 15.0, places=9)

        # Markdown rendering sanity
        md = render_paired_speed_markdown(
            {
                "baseline_label": "Qwen/Qwen3-1.7B (4-bit g64)",
                "candidate_label": "pruned_3d_q4",
                "prefill_tokens": 512,
                "decode_tokens": 128,
                "summary": summary,
            }
        )
        self.assertIn("+20.0%", md)
        self.assertIn("+15.0%", md)
        self.assertIn("1.150x", md)

    def test_summarize_paired_trials_validation_and_cli(self) -> None:
        with self.assertRaises(ValueError):
            summarize_paired_trials_np([], [], [], [])
        with self.assertRaises(ValueError):
            summarize_paired_trials_np([100.0, 110.0], [120.0], [50.0, 55.0], [60.0, 65.0])
        with self.assertRaises(ValueError):
            summarize_paired_trials_np([100.0], [-10.0], [50.0], [60.0])

        parser = build_paired_speed_parser()
        args = parser.parse_args(
            [
                "--baseline",
                "Qwen/Qwen3-1.7B",
                "--baseline-quantize-bits",
                "4",
                "--baseline-group-size",
                "64",
                "--candidate",
                "structural_pruning/outputs/pruned/demo_q4",
                "--candidate-quantize-bits",
                "3",
                "--candidate-group-size",
                "32",
                "--trials",
                "7",
                "--output",
                "paired.json",
            ]
        )
        self.assertEqual(args.baseline_quantize_bits, 4)
        self.assertEqual(args.candidate_quantize_bits, 3)
        self.assertEqual(args.candidate_group_size, 32)
        self.assertEqual(args.trials, 7)
        self.assertEqual(args.output, "paired.json")


class TestParetoTableRenderer(unittest.TestCase):
    def _make_report(
        self,
        label: str,
        model_path: str,
        params: int,
        weight_gb: float,
        kv_mb: float,
        ppl: float,
        hs_pct: float,
        dev_icl: float,
        holdout_icl: float | None,
        loops: int = 0,
    ) -> dict:
        return {
            "model_label": label,
            "metadata": {"model_path": model_path},
            "footprint": {
                "logical_params": params,
                "weight_gb": weight_gb,
            },
            "speed_memory": {
                "logical_params": params,
                "weight_gb": weight_gb,
                "kv_cache_mb_at_2k": kv_mb,
            },
            "wikitext_ppl": {"ppl": ppl},
            "hellaswag": {"accuracy_pct": hs_pct, "total": 500},
            "fictional_icl": {
                "overall_fact_recall": dev_icl if holdout_icl is None else (dev_icl + holdout_icl) / 2.0,
                "dev_fact_recall": dev_icl,
                "holdout_fact_recall": holdout_icl,
            },
            "open_gen": {
                "num_prompts": 6,
                "degenerate_loop_count": loops,
            },
        }

    def test_render_pareto_markdown_with_and_without_paired_speeds(self) -> None:
        r_q4 = self._make_report(
            "Qwen3-1.7B Q4",
            "Qwen/Qwen3-1.7B",
            1_720_000_000,
            1.050,
            224.0,
            11.85,
            66.40,
            0.95,
            0.92,
            loops=0,
        )
        r_3d = self._make_report(
            "Qwen3-1.7B 3D-Pruned Q4",
            "structural_pruning/outputs/pruned/q3_3d_q4",
            1_350_000_000,
            0.840,
            184.0,
            12.40,
            64.80,
            0.95,
            0.90,
            loops=0,
        )
        r_q3 = self._make_report(
            "Qwen3-1.7B Q3-g32",
            "Qwen/Qwen3-1.7B-q3",
            1_720_000_000,
            0.860,
            224.0,
            13.20,
            62.10,
            0.90,
            0.85,
            loops=1,
        )

        md_plain = render_pareto_markdown([r_3d, r_q4, r_q3])
        self.assertIn(
            "| Model / Config | Params | Weight GB | KV@2K MB | PPL (↓) | HellaSwag-500 (↑) | ICL Dev | ICL Holdout | Open-Gen Loops | Paired Decode Δ% |",
            md_plain,
        )
        # Sorted by weight_gb descending: Q4 (1.050) -> Q3 (0.860) -> 3D (0.840)
        self.assertLess(md_plain.index("Qwen3-1.7B Q4"), md_plain.index("Qwen3-1.7B Q3-g32"))
        self.assertLess(md_plain.index("Qwen3-1.7B Q3-g32"), md_plain.index("Qwen3-1.7B 3D-Pruned Q4"))
        # Without paired speeds, decode delta column shows "-"
        self.assertIn("| 0/6 | - |", md_plain)
        self.assertIn("| 1/6 | - |", md_plain)
        # Q3 (0.860 GB, PPL 13.20) is strictly dominated by 3D (0.840 GB, PPL 12.40)
        self.assertIn("`Qwen3-1.7B Q4`", md_plain)
        self.assertIn("`Qwen3-1.7B 3D-Pruned Q4`", md_plain)
        self.assertNotIn("`Qwen3-1.7B Q3-g32`", md_plain.split("Pareto Frontier")[1])

        paired = {
            "q3_3d_q4": {
                "candidate_path": "structural_pruning/outputs/pruned/q3_3d_q4",
                "decode_delta_pct": 14.2,
                "prefill_delta_pct": 11.8,
            },
            "Qwen3-1.7B Q3-g32": {
                "summary": {"decode_delta_pct": 6.5},
            },
        }
        md_paired = render_pareto_markdown([r_q4, r_3d, r_q3], paired_speeds=paired)
        self.assertIn("+14.2%", md_paired)
        self.assertIn("+6.5%", md_paired)

        # CLI roundtrip test
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "q4.json"
            p2 = Path(tmpdir) / "pruned_3d.json"
            ps = Path(tmpdir) / "paired_3d.json"
            out_md = Path(tmpdir) / "pareto_summary.md"
            p1.write_text(json.dumps(r_q4), encoding="utf-8")
            p2.write_text(json.dumps(r_3d), encoding="utf-8")
            ps.write_text(json.dumps(paired["q3_3d_q4"]), encoding="utf-8")

            rendered = pareto_table_main(
                [
                    "--reports",
                    str(p1),
                    str(p2),
                    "--paired-speeds",
                    str(ps),
                    "--output",
                    str(out_md),
                ]
            )
            self.assertTrue(out_md.is_file())
            self.assertIn("+14.2%", rendered)
            self.assertEqual(out_md.read_text(encoding="utf-8"), rendered)


class TestRigorousDefaultsAndAblationCLI(unittest.TestCase):
    def test_runner_cli_overrides_and_quantization_choices(self) -> None:
        parser = build_eval_parser()

        args = parser.parse_args(
            [
                "--model",
                "Qwen/Qwen3-1.7B",
                "--hellaswag-samples",
                "500",
                "--ppl-max-tokens",
                "16384",
                "--open-gen-prompts",
                "6",
                "--quantize-bits",
                "3",
                "--group-size",
                "32",
            ]
        )
        self.assertEqual(args.hellaswag_samples, 500)
        self.assertEqual(args.ppl_max_tokens, 16384)
        self.assertEqual(args.open_gen_prompts, 6)
        self.assertEqual(args.quantize_bits, 3)
        self.assertEqual(args.group_size, 32)

        for bits in (2, 3, 4, 6, 8):
            parsed = parser.parse_args(["--quantize-bits", str(bits)])
            self.assertEqual(parsed.quantize_bits, bits)
        for gs in (32, 64, 128):
            parsed = parser.parse_args(["--group-size", str(gs)])
            self.assertEqual(parsed.group_size, gs)

        with self.assertRaises(SystemExit):
            parser.parse_args(["--quantize-bits", "5"])
        with self.assertRaises(SystemExit):
            parser.parse_args(["--group-size", "48"])

    def test_evaluate_model_rigorous_full_vs_fast_defaults(self) -> None:
        captured: dict[str, dict] = {}

        def _mock_speed(**kwargs):
            captured["speed_memory"] = kwargs
            return {"logical_params": 100, "weight_gb": 0.1, "kv_cache_mb_at_2k": 1.0}

        def _mock_icl(**kwargs):
            captured["fictional_icl"] = kwargs
            return {"overall_fact_recall": 1.0, "dev_fact_recall": 1.0, "holdout_fact_recall": 1.0, "loop_count": 0, "holdout_loop_count": 0}

        def _mock_ppl(**kwargs):
            captured["wikitext_ppl"] = kwargs
            return {"ppl": 10.0}

        def _mock_hs(**kwargs):
            captured["hellaswag"] = kwargs
            return {"accuracy": 0.65, "accuracy_pct": 65.0}

        def _mock_og(**kwargs):
            captured["open_gen"] = kwargs
            return {"num_prompts": kwargs["max_prompts"], "degenerate_loop_count": 0}

        with (
            mock.patch("structural_pruning.eval.runner.inspect_model_footprint", return_value={"logical_params": 100}),
            mock.patch("structural_pruning.eval.runner.run_speed_and_memory", side_effect=_mock_speed),
            mock.patch("structural_pruning.eval.runner.run_fictional_icl", side_effect=_mock_icl),
            mock.patch("structural_pruning.eval.runner.run_wikitext_ppl", side_effect=_mock_ppl),
            mock.patch("structural_pruning.eval.runner.run_hellaswag", side_effect=_mock_hs),
            mock.patch("structural_pruning.eval.runner.run_open_generation", side_effect=_mock_og),
        ):
            # Rigorous non-fast mode
            evaluate_model(model=object(), tokenizer=object(), model_label="full", suites=ALL_SUITES, fast=False)
            self.assertEqual(captured["hellaswag"]["num_samples"], 500)
            self.assertEqual(captured["hellaswag"]["offset"], 100)
            self.assertEqual(captured["wikitext_ppl"]["max_tokens"], 16384)
            self.assertEqual(captured["wikitext_ppl"]["window_size"], 512)
            self.assertEqual(captured["wikitext_ppl"]["stride"], 512)
            self.assertEqual(len(captured["fictional_icl"]["case_ids"]), 6)
            self.assertEqual(captured["open_gen"]["max_prompts"], 6)

            # Fast smoke mode unchanged
            captured.clear()
            evaluate_model(model=object(), tokenizer=object(), model_label="fast", suites=ALL_SUITES, fast=True)
            self.assertEqual(captured["hellaswag"]["num_samples"], 20)
            self.assertEqual(captured["hellaswag"]["offset"], 100)
            self.assertEqual(captured["wikitext_ppl"]["max_tokens"], 2048)
            self.assertEqual(captured["fictional_icl"]["case_ids"], list(FAST_ICL_CASE_IDS))
            self.assertEqual(captured["open_gen"]["max_prompts"], 2)

            # Explicit CLI overrides honored
            captured.clear()
            evaluate_model(
                model=object(),
                tokenizer=object(),
                model_label="override",
                suites=ALL_SUITES,
                fast=False,
                hellaswag_samples=250,
                ppl_max_tokens=4096,
                open_gen_prompts=4,
            )
            self.assertEqual(captured["hellaswag"]["num_samples"], 250)
            self.assertEqual(captured["wikitext_ppl"]["max_tokens"], 4096)
            self.assertEqual(captured["open_gen"]["max_prompts"], 4)

    def test_prune_cli_no_ridge_flag_and_pruner_signatures(self) -> None:
        parser = build_prune_parser()

        default_args = parser.parse_args(["--ffn-prune-ratio", "0.15"])
        self.assertFalse(default_args.no_ridge)

        no_ridge_args = parser.parse_args(
            [
                "--ffn-prune-ratio",
                "0.15",
                "--no-ridge",
                "--recon-steps",
                "0",
                "--quantize-bits",
                "3",
                "--group-size",
                "32",
            ]
        )
        self.assertTrue(no_ridge_args.no_ridge)
        self.assertEqual(no_ridge_args.recon_steps, 0)
        self.assertEqual(no_ridge_args.quantize_bits, 3)
        self.assertEqual(no_ridge_args.group_size, 32)

        for fn in (
            prune_single_layer_ffn,
            prune_qwen3_ffn,
            prune_single_layer_gqa,
            prune_qwen3_joint,
            prune_qwen3_gqa,
        ):
            sig = inspect.signature(fn)
            self.assertIn("use_ridge", sig.parameters, f"{fn.__name__} missing use_ridge")
            self.assertIs(sig.parameters["use_ridge"].default, True)

    def test_zero_top_level_mlx_imports_and_py_compile(self) -> None:
        # Run import check in a fresh subprocess so it stays valid even if
        # MLX integration tests execute in the same unittest session on Metal GPU.
        code = (
            "import sys; "
            "import structural_pruning.eval.fictional_icl, "
            "structural_pruning.eval.benchmarks, "
            "structural_pruning.eval.report, "
            "structural_pruning.eval.runner, "
            "structural_pruning.eval.paired_speed, "
            "structural_pruning.eval.pareto_table, "
            "structural_pruning.ffn_pruner, "
            "structural_pruning.gqa_pruner, "
            "structural_pruning.prune_cli; "
            "assert 'mlx' not in sys.modules and 'mlx_lm' not in sys.modules"
        )
        # Note: skip subprocess assertion if running from unmerged draft harness
        # where paired_speed.py does not yet exist at its final path.
        if (REPO_ROOT / "structural_pruning" / "eval" / "paired_speed.py").is_file():
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Top-level MLX import leaked: {proc.stderr}")

        for path in sorted((REPO_ROOT / "structural_pruning").rglob("*.py")):
            py_compile.compile(str(path), doraise=True)


if __name__ == "__main__":
    unittest.main()

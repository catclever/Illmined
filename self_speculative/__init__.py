"""Lossless Self-Speculative Decoding for Qwen3 on Apple Silicon (MLX).

Top-level exports are strictly pure-Python / pure-NumPy with ZERO top-level
``mlx`` or ``mlx_lm`` imports so CPU unit tests and tooling run cleanly without
requiring a Metal GPU device.
"""

from .ngram_drafter import (
    NgramDraftProposal,
    SuffixNgramDrafter,
)
from .skip_spec import (
    SKIP_SPEC_SCHEMA_VERSION,
    SkipSpec,
    expected_tokens_per_cycle,
    predicted_speedup,
)
from .verifier import (
    compute_cache_trim_plan,
    sample_from_probs_np,
    softmax_with_temperature_np,
    verify_greedy_np,
    verify_greedy_token_ids,
    verify_rejection_sampling_np,
)

__all__ = [
    "NgramDraftProposal",
    "SKIP_SPEC_SCHEMA_VERSION",
    "SkipSpec",
    "SuffixNgramDrafter",
    "compute_cache_trim_plan",
    "expected_tokens_per_cycle",
    "predicted_speedup",
    "sample_from_probs_np",
    "softmax_with_temperature_np",
    "verify_greedy_np",
    "verify_greedy_token_ids",
    "verify_rejection_sampling_np",
]

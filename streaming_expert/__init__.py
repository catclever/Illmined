"""Weight-Space Dynamic Sparsity: Streaming Dense Prefill & 64-Aligned 4-Bit Micro-Expert Residency.

All modules in ``streaming_expert`` defer ``mlx`` / ``mlx_lm`` imports strictly
inside runtime methods/functions so core clustering, shard I/O, scheduling,
and routing logic remain 100% importable and unit-testable without a Metal GPU.
"""

from __future__ import annotations

from .clustering import (
    ClusterMode,
    KeepPolicy,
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
from .engine import (
    PlaceholderStreamingMLP,
    ResidentSparseMLP,
    RouterAgg,
    StreamingConfig,
    StreamingExpertModel,
    StreamingGenStats,
    get_process_rss_bytes,
)
from .exporter import choose_num_experts, export_streaming_expert_store
from .store import (
    EXPERT_TENSOR_NAMES,
    F_NOCACHE,
    ExpertShardReader,
    infer_dtype_tag_np,
    make_quantized_linear_from_tensors,
    mlx_array_to_raw_np,
    pack_layer_experts_bin,
    raw_np_to_mlx,
)

__all__ = [
    "ClusterMode",
    "EXPERT_TENSOR_NAMES",
    "ExpertShardReader",
    "F_NOCACHE",
    "KeepPolicy",
    "PlaceholderStreamingMLP",
    "ResidentSparseMLP",
    "RouterAgg",
    "StreamingConfig",
    "StreamingExpertModel",
    "StreamingGenStats",
    "blend_multiturn_expert_scores_np",
    "blend_prompt_and_prior_scores_np",
    "choose_num_experts",
    "cluster_ffn_neurons_np",
    "compute_layer_keep_counts_np",
    "compute_output_scale_alpha_np",
    "compute_token_weights_np",
    "export_streaming_expert_store",
    "get_process_rss_bytes",
    "infer_dtype_tag_np",
    "make_quantized_linear_from_tensors",
    "mlx_array_to_raw_np",
    "pack_layer_experts_bin",
    "plan_hot_swap_np",
    "raw_np_to_mlx",
    "score_experts_from_act_sq_np",
    "should_use_dense_turn_prefill",
    "validate_expert_partition",
]

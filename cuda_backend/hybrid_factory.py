"""Unified architecture-dispatch factory for Dual-Emptiness PyTorch/CUDA models.

Routes standard HuggingFace ``config.json`` checkpoints to the appropriate
native Dual-Emptiness adapter with zero runtime dependency on unstable
``transformers`` modeling internals:
  - ``gemma4`` / ``gemma4_text`` -> ``DualEmptinessGemma4Model``
  - ``qwen3_5`` / ``qwen3_5_text`` / ``qwen3_8`` / ``qwen3_8_text``
    -> ``DualEmptinessQwen35Model``
  - ``qwen3`` / ``qwen2`` / ``llama`` / ``seed_oss`` -> ``DualEmptinessTorchModel``

All ``torch`` imports remain strictly lazy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from .kv_cache import TorchKVSparsityConfig
    from .streaming_mlp import OffloadMode, TorchWeightSparsityConfig

GEMMA4_MODEL_TYPES = frozenset({"gemma4", "gemma4_text"})
QWEN35_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_text", "qwen3_8", "qwen3_8_text"})


def detect_model_family(config: Mapping[str, Any]) -> str:
    """Return canonical family key: ``'gemma4'``, ``'qwen3_5'``, or ``'standard'``."""
    outer_type = str(config.get("model_type", "")).strip().lower()
    text_cfg = config.get("text_config")
    inner_type = (
        str(text_cfg.get("model_type", "")).strip().lower()
        if isinstance(text_cfg, Mapping)
        else ""
    )
    for raw in (outer_type, inner_type):
        if raw in GEMMA4_MODEL_TYPES:
            return "gemma4"
        if raw in QWEN35_MODEL_TYPES:
            return "qwen3_5"
    return "standard"


def load_dual_emptiness_model(
    model_path: str | Path,
    *,
    device: str | Any = "auto",
    dtype: str | Any = "auto",
    offload_mode: OffloadMode = "pinned_cpu",
    protect_first: int = 4,
    protect_last: int = 1,
    weight_cfg: TorchWeightSparsityConfig | None = None,
    kv_cfg: TorchKVSparsityConfig | None = None,
    local_files_only: bool = False,
) -> Any:
    """Load any supported HF checkpoint into its native Dual-Emptiness PyTorch model."""
    path_obj = Path(model_path)
    if path_obj.is_dir():
        resolved_dir = path_obj
    else:
        from huggingface_hub import snapshot_download

        resolved_dir = Path(
            snapshot_download(
                repo_id=str(model_path),
                local_files_only=local_files_only,
            )
        )

    config_path = resolved_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"config.json not found in {resolved_dir}")
    config_dict = json.loads(config_path.read_text(encoding="utf-8"))
    family = detect_model_family(config_dict)

    if family == "gemma4":
        from .gemma4_adapter import DualEmptinessGemma4Model

        return DualEmptinessGemma4Model.from_pretrained(
            resolved_dir,
            device=device,
            dtype=dtype,
            offload_mode=offload_mode,
            protect_first=protect_first,
            protect_last=protect_last,
            weight_cfg=weight_cfg,
            kv_cfg=kv_cfg,
            local_files_only=local_files_only,
        )
    if family == "qwen3_5":
        from .qwen35_adapter import DualEmptinessQwen35Model

        return DualEmptinessQwen35Model.from_pretrained(
            resolved_dir,
            device=device,
            dtype=dtype,
            offload_mode=offload_mode,
            protect_first=protect_first,
            protect_last=protect_last,
            weight_cfg=weight_cfg,
            kv_cfg=kv_cfg,
            local_files_only=local_files_only,
        )

    from .model import DualEmptinessTorchModel

    return DualEmptinessTorchModel.from_pretrained(
        resolved_dir,
        device=device,
        dtype=dtype,
        offload_mode=offload_mode,
        protect_first=protect_first,
        protect_last=protect_last,
        weight_cfg=weight_cfg,
        kv_cfg=kv_cfg,
        local_files_only=local_files_only,
    )


__all__ = [
    "GEMMA4_MODEL_TYPES",
    "QWEN35_MODEL_TYPES",
    "detect_model_family",
    "load_dual_emptiness_model",
]

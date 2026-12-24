"""Pure-Python skip-mask specification and throughput modeling for Self-Speculative Decoding.

This module intentionally has ZERO top-level ``mlx`` or ``mlx_lm`` imports so
that configurations, serialization, and analytical speedup models can be
imported and unit-tested cleanly in CPU-only or sandboxed environments.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

SKIP_SPEC_SCHEMA_VERSION = "1.0"


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _select_evenly_spaced_indices(candidates: list[int], count: int) -> list[int]:
    """Select ``count`` strictly distinct, evenly spaced elements from ``candidates``."""
    n = len(candidates)
    if count <= 0 or n == 0:
        return []
    if count >= n:
        return list(candidates)
    # floor((i + 0.5) * n / count) has step n / count >= 1, guaranteeing
    # strictly increasing indices in [0, n - 1] with zero collisions.
    positions = [int((i + 0.5) * n / count) for i in range(count)]
    return [candidates[p] for p in positions]


def _select_deep_biased_indices(
    candidates: list[int],
    count: int,
    power: float = 1.8,
) -> list[int]:
    """Select ``count`` distinct elements biased toward the deeper end of ``candidates``.

    Honors Milestone 1's empirical Qwen3 sensitivity law: shallow layers carry
    high semantic sensitivity while middle-deep layers exhibit higher FFN
    redundancy. Uses a concave quantile mapping ``q^(1 / power)`` to concentrate
    skips in deeper layers while still preserving occasional active layers to
    anchor the residual stream.
    """
    n = len(candidates)
    if count <= 0 or n == 0:
        return []
    if count >= n:
        return list(candidates)

    inv_power = 1.0 / power
    used: set[int] = set()
    chosen_positions: list[int] = []

    for i in range(count):
        q = (i + 0.5) / count
        pos = int(math.floor(n * (q**inv_power)))
        pos = max(0, min(n - 1, pos))
        if pos in used:
            # Scan downward first (toward remaining mid-deep slots), then upward.
            resolved = None
            for delta in range(1, n):
                if pos - delta >= 0 and (pos - delta) not in used:
                    resolved = pos - delta
                    break
                if pos + delta < n and (pos + delta) not in used:
                    resolved = pos + delta
                    break
            assert resolved is not None
            pos = resolved
        used.add(pos)
        chosen_positions.append(pos)

    chosen_positions.sort()
    return [candidates[p] for p in chosen_positions]


def _validate_factory_args(
    num_layers: int,
    skip_ratio: float,
    protect_first: int,
    protect_last: int,
) -> None:
    if not _is_strict_int(num_layers) or num_layers <= 0:
        raise ValueError(f"num_layers must be a positive int, got {num_layers!r}")
    if not isinstance(skip_ratio, (int, float)) or isinstance(skip_ratio, bool):
        raise TypeError(f"skip_ratio must be a float in [0.0, 1.0], got {skip_ratio!r}")
    if not math.isfinite(skip_ratio) or not (0.0 <= float(skip_ratio) <= 1.0):
        raise ValueError(f"skip_ratio must be in [0.0, 1.0], got {skip_ratio!r}")
    if not _is_strict_int(protect_first) or protect_first < 0:
        raise ValueError(f"protect_first must be a non-negative int, got {protect_first!r}")
    if not _is_strict_int(protect_last) or protect_last < 0:
        raise ValueError(f"protect_last must be a non-negative int, got {protect_last!r}")


@dataclass
class SkipSpec:
    """Per-layer independent Attention / MLP block-skip mask for draft passes.

    ``skip_attn[i] == True`` means layer ``i`` skips ``self_attn`` (and does not
    touch ``cache[i]``) during draft forward passes.
    ``skip_mlp[i] == True`` means layer ``i`` skips ``mlp`` during draft forward
    passes. Prefill and verification always execute the full unmodified model.
    """

    num_layers: int
    skip_attn: list[bool]
    skip_mlp: list[bool]
    model_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate mask lengths, strict boolean types, and active-block invariant."""
        if not _is_strict_int(self.num_layers) or self.num_layers <= 0:
            raise ValueError(f"num_layers must be a positive int, got {self.num_layers!r}")

        if not isinstance(self.skip_attn, list):
            raise TypeError(f"skip_attn must be a list[bool], got {type(self.skip_attn).__name__}")
        if not isinstance(self.skip_mlp, list):
            raise TypeError(f"skip_mlp must be a list[bool], got {type(self.skip_mlp).__name__}")

        if len(self.skip_attn) != self.num_layers:
            raise ValueError(
                f"len(skip_attn)={len(self.skip_attn)} does not match num_layers={self.num_layers}"
            )
        if len(self.skip_mlp) != self.num_layers:
            raise ValueError(
                f"len(skip_mlp)={len(self.skip_mlp)} does not match num_layers={self.num_layers}"
            )

        for idx, val in enumerate(self.skip_attn):
            if not isinstance(val, bool):
                raise TypeError(f"skip_attn[{idx}] must be bool, got {type(val).__name__}")
        for idx, val in enumerate(self.skip_mlp):
            if not isinstance(val, bool):
                raise TypeError(f"skip_mlp[{idx}] must be bool, got {type(val).__name__}")

        if not isinstance(self.model_name, str):
            raise TypeError(f"model_name must be str, got {type(self.model_name).__name__}")
        if not isinstance(self.metadata, dict):
            raise TypeError(f"metadata must be dict, got {type(self.metadata).__name__}")

        if all(self.skip_attn) and all(self.skip_mlp):
            raise ValueError(
                "SkipSpec cannot skip all attention and MLP blocks across the entire model; "
                "at least one active block is required."
            )

    @property
    def active_attn_layers(self) -> list[int]:
        """Layer indices whose self-attention block executes during draft."""
        return [i for i, skipped in enumerate(self.skip_attn) if not skipped]

    @property
    def active_mlp_layers(self) -> list[int]:
        """Layer indices whose MLP block executes during draft."""
        return [i for i, skipped in enumerate(self.skip_mlp) if not skipped]

    @property
    def attn_skip_ratio(self) -> float:
        """Fraction of attention blocks skipped during draft."""
        return float(sum(self.skip_attn)) / float(self.num_layers)

    @property
    def mlp_skip_ratio(self) -> float:
        """Fraction of MLP blocks skipped during draft."""
        return float(sum(self.skip_mlp)) / float(self.num_layers)

    def estimated_weight_skip_ratio(
        self,
        attn_weight_frac: float = 0.217,
        mlp_weight_frac: float = 0.783,
    ) -> float:
        """Estimate fraction of transformer-layer weight traffic skipped per draft step.

        Defaults match Qwen3-8B's layer weight split (21.7% Attn, 78.3% MLP).
        """
        if attn_weight_frac < 0.0 or mlp_weight_frac < 0.0:
            raise ValueError("attn_weight_frac and mlp_weight_frac must be non-negative")
        total = float(attn_weight_frac) + float(mlp_weight_frac)
        if total <= 0.0:
            raise ValueError("attn_weight_frac + mlp_weight_frac must be positive")
        return (
            float(attn_weight_frac) * self.attn_skip_ratio
            + float(mlp_weight_frac) * self.mlp_skip_ratio
        ) / total

    @classmethod
    def full_model(cls, num_layers: int, model_name: str = "") -> SkipSpec:
        """Construct a no-skip specification (all Attn and MLP blocks active)."""
        if not _is_strict_int(num_layers) or num_layers <= 0:
            raise ValueError(f"num_layers must be a positive int, got {num_layers!r}")
        return cls(
            num_layers=num_layers,
            skip_attn=[False] * num_layers,
            skip_mlp=[False] * num_layers,
            model_name=model_name,
            metadata={"strategy": "full_model"},
        )

    @classmethod
    def from_layer_indices(
        cls,
        num_layers: int,
        skip_attn_layers: Iterable[int] = (),
        skip_mlp_layers: Iterable[int] = (),
        model_name: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> SkipSpec:
        """Construct a SkipSpec from explicit layer index iterables."""
        if not _is_strict_int(num_layers) or num_layers <= 0:
            raise ValueError(f"num_layers must be a positive int, got {num_layers!r}")

        skip_attn = [False] * num_layers
        for raw_idx in skip_attn_layers:
            if not _is_strict_int(raw_idx):
                raise TypeError(f"skip_attn_layers index must be int, got {raw_idx!r}")
            if not (0 <= raw_idx < num_layers):
                raise ValueError(
                    f"skip_attn_layers index {raw_idx} out of range [0, {num_layers})"
                )
            skip_attn[raw_idx] = True

        skip_mlp = [False] * num_layers
        for raw_idx in skip_mlp_layers:
            if not _is_strict_int(raw_idx):
                raise TypeError(f"skip_mlp_layers index must be int, got {raw_idx!r}")
            if not (0 <= raw_idx < num_layers):
                raise ValueError(
                    f"skip_mlp_layers index {raw_idx} out of range [0, {num_layers})"
                )
            skip_mlp[raw_idx] = True

        return cls(
            num_layers=num_layers,
            skip_attn=skip_attn,
            skip_mlp=skip_mlp,
            model_name=model_name,
            metadata=copy.deepcopy(metadata) if metadata is not None else {},
        )

    @classmethod
    def uniform_middle_mlp_skip(
        cls,
        num_layers: int,
        skip_ratio: float,
        protect_first: int = 4,
        protect_last: int = 2,
        model_name: str = "",
    ) -> SkipSpec:
        """Skip evenly distributed MLP blocks inside ``[protect_first, num_layers - protect_last)``."""
        _validate_factory_args(num_layers, skip_ratio, protect_first, protect_last)
        end = max(protect_first, num_layers - protect_last)
        candidates = list(range(protect_first, end))
        target_count = min(int(round(num_layers * float(skip_ratio))), len(candidates))
        chosen = _select_evenly_spaced_indices(candidates, target_count)
        return cls.from_layer_indices(
            num_layers=num_layers,
            skip_attn_layers=(),
            skip_mlp_layers=chosen,
            model_name=model_name,
            metadata={
                "strategy": "uniform_middle_mlp_skip",
                "requested_skip_ratio": float(skip_ratio),
                "protect_first": protect_first,
                "protect_last": protect_last,
            },
        )

    @classmethod
    def uniform_middle_layer_skip(
        cls,
        num_layers: int,
        skip_ratio: float,
        protect_first: int = 4,
        protect_last: int = 2,
        model_name: str = "",
    ) -> SkipSpec:
        """Skip both Attn and MLP in evenly distributed layers inside ``[protect_first, num_layers - protect_last)``."""
        _validate_factory_args(num_layers, skip_ratio, protect_first, protect_last)
        end = max(protect_first, num_layers - protect_last)
        candidates = list(range(protect_first, end))
        target_count = min(int(round(num_layers * float(skip_ratio))), len(candidates))
        chosen = _select_evenly_spaced_indices(candidates, target_count)
        return cls.from_layer_indices(
            num_layers=num_layers,
            skip_attn_layers=chosen,
            skip_mlp_layers=chosen,
            model_name=model_name,
            metadata={
                "strategy": "uniform_middle_layer_skip",
                "requested_skip_ratio": float(skip_ratio),
                "protect_first": protect_first,
                "protect_last": protect_last,
            },
        )

    @classmethod
    def deep_middle_mlp_skip(
        cls,
        num_layers: int,
        skip_ratio: float,
        protect_first: int = 6,
        protect_last: int = 2,
        model_name: str = "",
    ) -> SkipSpec:
        """Skip MLP blocks biased toward middle-deep layers inside ``[protect_first, num_layers - protect_last)``."""
        _validate_factory_args(num_layers, skip_ratio, protect_first, protect_last)
        end = max(protect_first, num_layers - protect_last)
        candidates = list(range(protect_first, end))
        target_count = min(int(round(num_layers * float(skip_ratio))), len(candidates))
        chosen = _select_deep_biased_indices(candidates, target_count)
        return cls.from_layer_indices(
            num_layers=num_layers,
            skip_attn_layers=(),
            skip_mlp_layers=chosen,
            model_name=model_name,
            metadata={
                "strategy": "deep_middle_mlp_skip",
                "requested_skip_ratio": float(skip_ratio),
                "protect_first": protect_first,
                "protect_last": protect_last,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        self.validate()
        return {
            "schema_version": SKIP_SPEC_SCHEMA_VERSION,
            "num_layers": self.num_layers,
            "skip_attn": list(self.skip_attn),
            "skip_mlp": list(self.skip_mlp),
            "model_name": self.model_name,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SkipSpec:
        """Deserialize and validate from a dictionary."""
        if not isinstance(data, dict):
            raise TypeError(f"Expected dict for SkipSpec.from_dict, got {type(data).__name__}")
        for required in ("num_layers", "skip_attn", "skip_mlp"):
            if required not in data:
                raise KeyError(f"Missing required SkipSpec field: {required!r}")
        return cls(
            num_layers=data["num_layers"],
            skip_attn=list(data["skip_attn"]),
            skip_mlp=list(data["skip_mlp"]),
            model_name=data.get("model_name", ""),
            metadata=copy.deepcopy(data.get("metadata", {})),
        )

    def save_json(self, path: str | Path) -> Path:
        """Persist this SkipSpec to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> SkipSpec:
        """Load and validate a SkipSpec from a JSON file."""
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        return cls.from_dict(data)


def expected_tokens_per_cycle(alpha: float, k: int) -> float:
    """Expected lossless tokens emitted per speculative cycle under i.i.d. acceptance rate ``alpha``.

    Follows Leviathan et al. (2023):
      - ``k == 0`` -> ``1.0``
      - ``alpha == 1.0`` -> ``float(k + 1)``
      - otherwise -> ``(1 - alpha^(k + 1)) / (1 - alpha)``
    """
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
        raise TypeError(f"alpha must be a float in [0.0, 1.0], got {alpha!r}")
    if not math.isfinite(alpha) or not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha!r}")
    if not _is_strict_int(k) or k < 0:
        raise ValueError(f"k must be a non-negative int, got {k!r}")

    if k == 0:
        return 1.0
    a = float(alpha)
    if abs(1.0 - a) < 1e-12:
        return float(k + 1)
    return (1.0 - (a ** (k + 1))) / (1.0 - a)


def predicted_speedup(alpha: float, k: int, c_draft: float, beta_k: float) -> float:
    """Analytical decode wall-clock speedup over 1-token-per-step target decoding.

    ``S = E[tokens | alpha, k] / (k * c_draft + beta_k)``

    where:
      - ``c_draft = T_draft(1) / T_target(1)``
      - ``beta_k = T_verify(k + 1) / T_target(1)``
    """
    if not isinstance(c_draft, (int, float)) or isinstance(c_draft, bool):
        raise TypeError(f"c_draft must be a non-negative float, got {c_draft!r}")
    if not math.isfinite(c_draft) or float(c_draft) < 0.0:
        raise ValueError(f"c_draft must be non-negative and finite, got {c_draft!r}")
    if not isinstance(beta_k, (int, float)) or isinstance(beta_k, bool):
        raise TypeError(f"beta_k must be a positive float, got {beta_k!r}")
    if not math.isfinite(beta_k) or float(beta_k) <= 0.0:
        raise ValueError(f"beta_k must be strictly positive and finite, got {beta_k!r}")

    expected_toks = expected_tokens_per_cycle(alpha, k)
    cycle_cost = float(k) * float(c_draft) + float(beta_k)
    return expected_toks / cycle_cost

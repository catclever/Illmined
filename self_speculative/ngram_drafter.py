"""Zero-cost CPU Suffix / Multi-Order N-gram Prompt-Lookup Drafter.

Implements an O(1)-per-token incremental multi-order n-gram suffix matcher
designed for lossless self-speculative decoding on Apple Silicon (where
4-bit parallel verify overhead ``beta(K)`` makes ``c_draft <= 0.05`` mandatory).

Key invariants:
  - Pure Python standard library only — ZERO ``mlx`` or ``mlx_lm`` imports.
  - Strict no-self-overlap continuation invariant: an n-gram ending at index
    ``idx - 1`` is indexed ONLY when a real continuation token arrives at ``idx``.
    Thus ``_index[n][key]`` always points to a valid historical continuation
    strictly preceding the current suffix.
  - Longest-match-first (``max_ngram`` down to effective ``min_ngram``) with
    most-recent-match priority inside each order.
  - Adaptive draft length scaling by match order and rejection-streak cooldown
    to prevent repeated false-hit verify penalties on low-reuse prompts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class NgramDraftProposal:
    """Draft token proposal produced by ``SuffixNgramDrafter.propose``."""

    draft_tokens: list[int]
    matched_ngram: int
    match_pos: int | None


class SuffixNgramDrafter:
    """Incremental multi-order suffix n-gram drafter with O(1) per-token cost.

    Apple Silicon MLX hardware note (4-bit g64 Qwen3-8B, MLX 0.31.2):
        Parallel target verification sits on a smooth latency curve for
        ``L <= 5`` (``K <= 4`` draft tokens, up to ``~3.07x`` of ``L=1``), then
        hits an ``+85%`` cliff at ``L = 6`` (``K = 5``, ``~5.67x``) where MLX
        switches into its 32-row tiled ``qmm`` kernel (``L=6..32`` all cost
        ``101–114 ms``). Defaulting to ``min_ngram=4, max_draft_tokens=4`` keeps
        every verify pass strictly in the ``L <= 5`` sweet spot while filtering
        out noisy 3-gram false hits.

    Args:
        min_ngram: Minimum suffix length required to emit a draft proposal.
            Default ``4`` avoids noisy 2/3-gram false hits under Apple Silicon
            ``beta(K)`` verify overhead.
        max_ngram: Maximum suffix length checked (longest-match-first).
        max_draft_tokens: Upper bound on tokens proposed per cycle.
            Default ``4`` enforces ``L = K + 1 <= 5``, strictly avoiding the
            ``L = 6`` 32-row tiled ``qmm`` latency cliff on Apple Silicon.
        adaptive_draft_len: When ``True``, scales proposal length by matched
            order (``3 -> min(3, max_draft_tokens)``, ``4 -> min(4, max_draft_tokens)``,
            ``>= 5 -> max_draft_tokens``; orders ``< 3`` use ``min(n, max_draft_tokens)``).
            When ``False``, always allows up to ``max_draft_tokens``.
        rejection_cooldown_steps: When ``observe_outcome`` sees a drafted cycle
            with zero accepted tokens (``k_drafted > 0 and num_accepted == 0``),
            temporarily raises effective ``min_ngram`` by ``+1`` (capped at
            ``max_ngram``) for the next ``rejection_cooldown_steps`` calls to
            ``propose()``. Immediately resets to 0 on any accepted token.
        index_generated: Whether tokens ingested via ``ingest_generated`` are
            also indexed alongside prompt tokens (capturing self-repetition in
            code, lists, and structured prose). Even when ``False``, generated
            tokens are still appended to ``history`` so trailing suffixes can
            match prompt n-grams.
    """

    def __init__(
        self,
        min_ngram: int = 4,
        max_ngram: int = 6,
        max_draft_tokens: int = 4,
        adaptive_draft_len: bool = True,
        rejection_cooldown_steps: int = 2,
        index_generated: bool = True,
    ) -> None:
        if not _is_strict_int(min_ngram) or min_ngram < 1:
            raise ValueError(f"min_ngram must be an int >= 1, got {min_ngram!r}")
        if not _is_strict_int(max_ngram) or max_ngram < min_ngram:
            raise ValueError(
                f"max_ngram must be an int >= min_ngram ({min_ngram}), got {max_ngram!r}"
            )
        if not _is_strict_int(max_draft_tokens) or max_draft_tokens < 0:
            raise ValueError(
                f"max_draft_tokens must be an int >= 0, got {max_draft_tokens!r}"
            )
        if not isinstance(adaptive_draft_len, bool):
            raise TypeError(
                f"adaptive_draft_len must be a bool, got {adaptive_draft_len!r}"
            )
        if not _is_strict_int(rejection_cooldown_steps) or rejection_cooldown_steps < 0:
            raise ValueError(
                "rejection_cooldown_steps must be an int >= 0, "
                f"got {rejection_cooldown_steps!r}"
            )
        if not isinstance(index_generated, bool):
            raise TypeError(f"index_generated must be a bool, got {index_generated!r}")

        self.min_ngram: int = min_ngram
        self.max_ngram: int = max_ngram
        self.max_draft_tokens: int = max_draft_tokens
        self.adaptive_draft_len: bool = adaptive_draft_len
        self.rejection_cooldown_steps: int = rejection_cooldown_steps
        self.index_generated: bool = index_generated

        self.history: list[int] = []
        self._index: dict[int, dict[tuple[int, ...], int]] = {}
        self._indexed_end: int = 0
        self._cooldown_remaining: int = 0

        self._proposals_attempted: int = 0
        self._proposals_hit: int = 0
        self._proposals_missed: int = 0
        self._cooldown_skips: int = 0

        self.reset()

    def reset(self) -> None:
        """Clear all history, n-gram tables, cooldown state, and diagnostics."""
        self.history = []
        self._index = {n: {} for n in range(self.min_ngram, self.max_ngram + 1)}
        self._indexed_end = 0
        self._cooldown_remaining = 0
        self._proposals_attempted = 0
        self._proposals_hit = 0
        self._proposals_missed = 0
        self._cooldown_skips = 0

    def ingest(self, tokens: Sequence[int], *, index: bool = True) -> None:
        """Append ``tokens`` to history and optionally index completed n-grams in O(len(tokens)).

        An n-gram ``history[idx - n : idx]`` is indexed only when a continuation
        token is appended at position ``idx``, ensuring every indexed entry points
        to at least one concrete continuation token strictly prior to the future
        query suffix.
        """
        hist = self.history
        min_n = self.min_ngram
        max_n = self.max_ngram
        index_tables = self._index

        if not index:
            for tok in tokens:
                hist.append(int(tok))
            return

        for tok in tokens:
            idx = len(hist)
            hist.append(int(tok))
            upper_n = min(max_n, idx)
            for n in range(min_n, upper_n + 1):
                key = tuple(hist[idx - n : idx])
                index_tables[n][key] = idx
        self._indexed_end = len(hist)

    def ingest_generated(self, tokens: Sequence[int]) -> None:
        """Append generated tokens to history, indexing them iff ``index_generated`` is True."""
        self.ingest(tokens, index=self.index_generated)

    def _adaptive_limit(self, matched_ngram: int) -> int:
        if not self.adaptive_draft_len:
            return self.max_draft_tokens
        if matched_ngram >= 5:
            return self.max_draft_tokens
        return min(matched_ngram, self.max_draft_tokens)

    def propose(self, k_budget: int) -> NgramDraftProposal:
        """Propose up to ``min(k_budget, adaptive_limit)`` continuation tokens in O(max_ngram).

        Checks n-gram orders from ``max_ngram`` down to ``effective_min_ngram``
        (which is elevated by ``+1`` while rejection cooldown is active).
        """
        if not _is_strict_int(k_budget) or k_budget < 0:
            raise ValueError(f"k_budget must be an int >= 0, got {k_budget!r}")

        if k_budget == 0 or self.max_draft_tokens == 0:
            return NgramDraftProposal(draft_tokens=[], matched_ngram=0, match_pos=None)

        self._proposals_attempted += 1

        in_cooldown = self._cooldown_remaining > 0
        if in_cooldown:
            self._cooldown_remaining -= 1
            effective_min = min(self.max_ngram, self.min_ngram + 1)
        else:
            effective_min = self.min_ngram

        hist = self.history
        hist_len = len(hist)
        cont_limit = hist_len if self.index_generated else self._indexed_end
        index_tables = self._index

        if hist_len >= effective_min:
            upper_n = min(self.max_ngram, hist_len)
            for n in range(upper_n, effective_min - 1, -1):
                suffix = tuple(hist[hist_len - n : hist_len])
                pos = index_tables[n].get(suffix)
                if pos is None or pos >= cont_limit:
                    continue
                draft_len = min(k_budget, self._adaptive_limit(n))
                if draft_len <= 0:
                    continue
                draft_tokens = list(hist[pos : min(pos + draft_len, cont_limit)])
                if draft_tokens:
                    self._proposals_hit += 1
                    return NgramDraftProposal(
                        draft_tokens=draft_tokens,
                        matched_ngram=n,
                        match_pos=pos,
                    )

        # Track misses that would have matched at base min_ngram if not in cooldown.
        if in_cooldown and effective_min > self.min_ngram and hist_len >= self.min_ngram:
            base_suffix = tuple(hist[hist_len - self.min_ngram : hist_len])
            base_pos = index_tables[self.min_ngram].get(base_suffix)
            if base_pos is not None and base_pos < cont_limit:
                self._cooldown_skips += 1

        self._proposals_missed += 1
        return NgramDraftProposal(draft_tokens=[], matched_ngram=0, match_pos=None)

    def observe_outcome(self, k_drafted: int, num_accepted: int) -> None:
        """Update rejection-cooldown state after target verification.

        - If ``k_drafted > 0 and num_accepted == 0``: arm cooldown to
          ``rejection_cooldown_steps``.
        - If ``num_accepted > 0``: immediately clear cooldown to ``0``.
        - If ``k_drafted == 0``: leave cooldown unchanged.
        """
        if not _is_strict_int(k_drafted) or k_drafted < 0:
            raise ValueError(f"k_drafted must be an int >= 0, got {k_drafted!r}")
        if not _is_strict_int(num_accepted) or not (0 <= num_accepted <= k_drafted):
            raise ValueError(
                f"num_accepted must satisfy 0 <= num_accepted <= k_drafted ({k_drafted}), "
                f"got {num_accepted!r}"
            )

        if k_drafted > 0 and num_accepted == 0:
            self._cooldown_remaining = self.rejection_cooldown_steps
        elif num_accepted > 0:
            self._cooldown_remaining = 0

    def get_stats(self) -> dict[str, int]:
        """Return lightweight proposal and cooldown diagnostic counters."""
        return {
            "proposals_attempted": self._proposals_attempted,
            "proposals_hit": self._proposals_hit,
            "proposals_missed": self._proposals_missed,
            "cooldown_skips": self._cooldown_skips,
            "cooldown_remaining": self._cooldown_remaining,
            "history_len": len(self.history),
        }

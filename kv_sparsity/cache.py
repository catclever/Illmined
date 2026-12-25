"""Dynamic sparse and rollback-safe rotating KV caches for Apple Silicon MLX.

Provides:
  1. ``SparseKVCache``:
     Decouples logical RoPE position (``offset`` / ``rope_offset``) from physical
     stored length (``_physical_len`` / ``size()``). Supports per-KV-head
     chronological eviction via ``mx.take_along_axis`` with independent contiguous
     buffer allocation (freeing UMA memory on ``mx.clear_cache()``), historical
     EMA importance tracking across turns/chunks, heterogeneous PyramidKV layer
     lengths, and O(1) trailing ``trim(n)`` rollback for PLD speculative decoding.
  2. ``SafeRotatingKVCache``:
     Fixes ``mlx_lm.models.cache.RotatingKVCache.trim(n)`` circular-buffer
     corruption during speculative decoding WITHOUT falling back to an unbounded
     O(L) ``KVCache``. Maintains strict chronological order with O(1) bounded
     capacity ``max_size + max_rollback + step``, zero-copy slicing for ``keep=0``,
     and 100% mathematical equivalence to ``RotatingKVCache`` at all offsets.
  3. Pure-NumPy reference state machines (``SparseKVBufferNP``,
     ``SafeRotatingBufferStateNP``) and shared mask-spec helpers so every state
     transition is exhaustively unit-testable in CPU-only / sandboxed environments.

Strict lazy MLX imports ONLY — importing this module never imports ``mlx``.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

MaskKind = Literal["none", "causal", "causal_array", "sliding_1d"]


def sparse_kv_mask_spec(
    physical_len: int,
    N: int,
    *,
    return_array: bool = False,
    window_size: int | None = None,
) -> tuple[MaskKind, dict[str, Any]]:
    """Pure-Python attention mask specification for ``SparseKVCache``.

    Shared between CPU unit tests and MLX runtime so mask semantics stay exact.
    """
    if N <= 0:
        raise ValueError(f"N must be >= 1, got {N}")
    if window_size is not None:
        return (
            "causal_array",
            {"N": int(N), "offset": int(physical_len), "window_size": int(window_size)},
        )
    if N == 1:
        return ("none", {})
    if return_array:
        return (
            "causal_array",
            {"N": int(N), "offset": int(physical_len), "window_size": None},
        )
    return ("causal", {})


def safe_rotating_mask_spec(
    buf_len: int,
    max_size: int,
    N: int,
    *,
    window_size: int | None = None,
    return_array: bool = False,
) -> tuple[MaskKind, dict[str, Any]]:
    """Pure-Python attention mask specification for ``SafeRotatingKVCache``.

    Because ``SafeRotatingKVCache`` always returns keys/values in chronological
    order of length ``visible_prev + N`` where ``visible_prev = min(buf_len, max_size - 1)``,
    no circular-buffer roll is ever needed for ``N == 1`` and ``create_causal_mask``
    uses ``offset = visible_prev`` for ``N > 1`` — matching ``RotatingKVCache``
    bit-for-bit at every sequence position.
    """
    if N <= 0:
        raise ValueError(f"N must be >= 1, got {N}")
    if max_size < 1:
        raise ValueError(f"max_size must be >= 1, got {max_size}")

    visible_prev = min(int(buf_len), int(max_size) - 1)
    if N > 1:
        eff_window = int(window_size) if window_size is not None else int(max_size)
        if visible_prev + N > eff_window or return_array:
            return (
                "causal_array",
                {"N": int(N), "offset": visible_prev, "window_size": eff_window},
            )
        return ("causal", {})

    # N == 1
    if window_size is None:
        return ("none", {})
    ret_len = visible_prev + 1
    if ret_len > int(window_size):
        return (
            "sliding_1d",
            {"ret_len": ret_len, "window_size": int(window_size)},
        )
    return ("none", {})


def create_causal_mask_np(
    N: int,
    offset: int = 0,
    window_size: int | None = None,
) -> np.ndarray:
    """Pure-NumPy equivalent of ``mlx_lm.models.base.create_causal_mask``."""
    rinds = np.arange(offset + N, dtype=np.int32)
    linds = np.arange(offset, offset + N, dtype=np.int32) if offset else rinds
    mask = linds[:, None] >= rinds[None, :]
    if window_size is not None:
        mask = mask & (linds[:, None] < rinds[None, :] + int(window_size))
    return mask


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Implementations (CPU-testable state machines)
# ---------------------------------------------------------------------------


class SparseKVBufferNP:
    """Pure-NumPy mirror of ``SparseKVCache`` for deterministic CPU verification."""

    step: int = 256

    def __init__(self, step: int = 256) -> None:
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}")
        self.step = int(step)
        self.keys: np.ndarray | None = None
        self.values: np.ndarray | None = None
        self._rope_offset: int = 0
        self._physical_len: int = 0
        self.ema_scores: np.ndarray | None = None
        self.eviction_count: int = 0
        self.total_evicted_tokens: int = 0
        self.peak_physical_len: int = 0
        self.peak_nbytes: int = 0

    @property
    def offset(self) -> int:
        return self._rope_offset

    @offset.setter
    def offset(self, value: int) -> None:
        self._rope_offset = int(value)

    @property
    def rope_offset(self) -> int:
        return self._rope_offset

    @property
    def physical_len(self) -> int:
        return self._physical_len

    def size(self) -> int:
        return self._physical_len

    def empty(self) -> bool:
        return self.keys is None or self._physical_len == 0

    def is_trimmable(self) -> bool:
        return True

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)

    def update_and_fetch(
        self, keys: np.ndarray, values: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        prev = self._physical_len
        num_steps = int(keys.shape[2])
        if self.keys is None or (prev + num_steps) > int(self.keys.shape[2]):
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            n_steps = (self.step + num_steps - 1) // self.step
            new_k = np.zeros((B, n_kv_heads, n_steps * self.step, k_head_dim), dtype=keys.dtype)
            new_v = np.zeros((B, n_kv_heads, n_steps * self.step, v_head_dim), dtype=values.dtype)
            if self.keys is not None and self.values is not None:
                cur_k = self.keys[..., :prev, :] if prev != self.keys.shape[2] else self.keys
                cur_v = self.values[..., :prev, :] if prev != self.values.shape[2] else self.values
                self.keys = np.concatenate([cur_k, new_k], axis=2)
                self.values = np.concatenate([cur_v, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v

        self._physical_len = prev + num_steps
        self._rope_offset += num_steps
        assert self.keys is not None and self.values is not None
        self.keys[..., prev : self._physical_len, :] = keys
        self.values[..., prev : self._physical_len, :] = values

        if self.ema_scores is not None:
            B, H_kv = int(keys.shape[0]), int(keys.shape[1])
            pad = np.zeros((B, H_kv, num_steps), dtype=np.float32)
            self.ema_scores = np.concatenate([self.ema_scores, pad], axis=-1)

        if self._physical_len > self.peak_physical_len:
            self.peak_physical_len = self._physical_len
        cur_bytes = self.nbytes
        if cur_bytes > self.peak_nbytes:
            self.peak_nbytes = cur_bytes

        return (
            self.keys[..., : self._physical_len, :],
            self.values[..., : self._physical_len, :],
        )

    def evict(
        self,
        keep_indices: np.ndarray,
        kept_scores: np.ndarray | None = None,
    ) -> int:
        if self.keys is None or self.values is None or self._physical_len == 0:
            return 0
        idx = np.asarray(keep_indices, dtype=np.int32)
        prev_len = self._physical_len
        cur_k = self.keys[..., :prev_len, :]
        cur_v = self.values[..., :prev_len, :]

        if idx.ndim == 1:
            new_k = np.take(cur_k, idx, axis=2).copy()
            new_v = np.take(cur_v, idx, axis=2).copy()
        elif idx.ndim == 3:
            idx_4d = idx[..., None]
            new_k = np.take_along_axis(cur_k, idx_4d, axis=2).copy()
            new_v = np.take_along_axis(cur_v, idx_4d, axis=2).copy()
        else:
            raise ValueError(f"keep_indices must be 1D or 3D, got shape {idx.shape}")

        if kept_scores is not None:
            self.ema_scores = np.asarray(kept_scores, dtype=np.float32).copy()
        elif self.ema_scores is not None:
            if idx.ndim == 1:
                self.ema_scores = np.take(self.ema_scores, idx, axis=-1).copy()
            else:
                self.ema_scores = np.take_along_axis(self.ema_scores, idx, axis=-1).copy()

        self.keys = new_k
        self.values = new_v
        self._physical_len = int(new_k.shape[2])
        evicted = max(0, prev_len - self._physical_len)
        self.eviction_count += 1
        self.total_evicted_tokens += evicted
        return evicted

    def trim(self, n: int) -> int:
        n_trim = max(0, min(self._physical_len, self._rope_offset, int(n)))
        self._physical_len -= n_trim
        self._rope_offset -= n_trim
        if self.ema_scores is not None:
            self.ema_scores = self.ema_scores[..., : self._physical_len]
        return n_trim

    def make_mask(
        self,
        N: int,
        return_array: bool = False,
        window_size: int | None = None,
    ) -> Any:
        kind, params = sparse_kv_mask_spec(
            self._physical_len,
            N,
            return_array=return_array,
            window_size=window_size,
        )
        if kind == "none":
            return None
        if kind == "causal":
            return "causal"
        return create_causal_mask_np(
            params["N"],
            offset=params["offset"],
            window_size=params["window_size"],
        )


class SafeRotatingBufferStateNP:
    """Pure-NumPy mirror of ``SafeRotatingKVCache`` for exhaustive CPU testing."""

    def __init__(
        self,
        max_size: int,
        keep: int = 0,
        max_rollback: int = 16,
        step: int = 64,
    ) -> None:
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        if keep < 0 or keep >= max_size:
            raise ValueError(f"keep ({keep}) must satisfy 0 <= keep < max_size ({max_size})")
        if max_rollback < 0:
            raise ValueError(f"max_rollback must be >= 0, got {max_rollback}")
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}")

        self.max_size = int(max_size)
        self.keep = int(keep)
        self.max_rollback = int(max_rollback)
        self.step = int(step)
        self._cap = self.max_size + self.max_rollback
        self._alloc_cap = self._cap + self.step

        self.keys: np.ndarray | None = None
        self.values: np.ndarray | None = None
        self.offset: int = 0
        self._buf_len: int = 0

    def size(self) -> int:
        return min(self._buf_len, self.max_size)

    def empty(self) -> bool:
        return self.keys is None or self._buf_len == 0

    def is_trimmable(self) -> bool:
        return True

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)

    def _compact_pair(
        self,
        cur_k: np.ndarray,
        cur_v: np.ndarray,
        target_len: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        cur_len = int(cur_k.shape[2])
        if cur_len <= target_len:
            return cur_k, cur_v
        if self.keep > 0:
            tail = target_len - self.keep
            k_comp = np.concatenate(
                [cur_k[..., : self.keep, :], cur_k[..., cur_len - tail :, :]],
                axis=2,
            )
            v_comp = np.concatenate(
                [cur_v[..., : self.keep, :], cur_v[..., cur_len - tail :, :]],
                axis=2,
            )
            return k_comp, v_comp
        return cur_k[..., cur_len - target_len :, :], cur_v[..., cur_len - target_len :, :]

    def _slice_return(
        self,
        buf_k: np.ndarray,
        buf_v: np.ndarray,
        prev_buf: int,
        new_buf: int,
        N: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        visible_prev = min(prev_buf, self.max_size - 1)
        if prev_buf <= self.max_size - 1:
            return buf_k[..., :new_buf, :], buf_v[..., :new_buf, :]
        if self.keep == 0:
            ret_len = visible_prev + N
            start = new_buf - ret_len
            return buf_k[..., start:new_buf, :], buf_v[..., start:new_buf, :]
        tail_len = (visible_prev - self.keep) + N
        ret_k = np.concatenate(
            [buf_k[..., : self.keep, :], buf_k[..., new_buf - tail_len : new_buf, :]],
            axis=2,
        )
        ret_v = np.concatenate(
            [buf_v[..., : self.keep, :], buf_v[..., new_buf - tail_len : new_buf, :]],
            axis=2,
        )
        return ret_k, ret_v

    def update_and_fetch(
        self, keys: np.ndarray, values: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        B, n_kv_heads, N, k_dim = keys.shape
        v_dim = values.shape[3]
        prev_buf = self._buf_len

        if prev_buf + N <= self._alloc_cap:
            # Fast path: grow lazily up to _alloc_cap and write in-place.
            if self.keys is None or (prev_buf + N) > int(self.keys.shape[2]):
                cur_cap = 0 if self.keys is None else int(self.keys.shape[2])
                needed = prev_buf + N
                padded = ((needed + self.step - 1) // self.step) * self.step
                target_cap = min(self._alloc_cap, max(needed, padded))
                add_len = target_cap - cur_cap
                new_k = np.zeros((B, n_kv_heads, add_len, k_dim), dtype=keys.dtype)
                new_v = np.zeros((B, n_kv_heads, add_len, v_dim), dtype=values.dtype)
                if self.keys is not None and self.values is not None:
                    self.keys = np.concatenate([self.keys, new_k], axis=2)
                    self.values = np.concatenate([self.values, new_v], axis=2)
                else:
                    self.keys, self.values = new_k, new_v

            assert self.keys is not None and self.values is not None
            self.keys[..., prev_buf : prev_buf + N, :] = keys
            self.values[..., prev_buf : prev_buf + N, :] = values
            self._buf_len = prev_buf + N
            self.offset += N
            return self._slice_return(self.keys, self.values, prev_buf, self._buf_len, N)

        # Compaction path: prev_buf + N exceeds _alloc_cap.
        assert self.keys is not None and self.values is not None or prev_buf == 0
        if N <= self.step and prev_buf > 0:
            assert self.keys is not None and self.values is not None
            comp_k, comp_v = self._compact_pair(
                self.keys[..., :prev_buf, :],
                self.values[..., :prev_buf, :],
                self._cap,
            )
            comp_len = int(comp_k.shape[2])
            buf_k = np.zeros((B, n_kv_heads, self._alloc_cap, k_dim), dtype=keys.dtype)
            buf_v = np.zeros((B, n_kv_heads, self._alloc_cap, v_dim), dtype=values.dtype)
            buf_k[..., :comp_len, :] = comp_k
            buf_v[..., :comp_len, :] = comp_v
            buf_k[..., comp_len : comp_len + N, :] = keys
            buf_v[..., comp_len : comp_len + N, :] = values
            self.keys = buf_k
            self.values = buf_v
            self._buf_len = comp_len + N
            self.offset += N
            return self._slice_return(self.keys, self.values, comp_len, self._buf_len, N)

        # Large chunk path (e.g., prefill chunk N > step):
        # 1. Build exact return tensor of length visible_prev + N.
        visible_prev = min(prev_buf, self.max_size - 1)
        if prev_buf == 0:
            ret_k, ret_v = keys, values
            full_k, full_v = keys, values
        else:
            assert self.keys is not None and self.values is not None
            cur_k = self.keys[..., :prev_buf, :]
            cur_v = self.values[..., :prev_buf, :]
            if prev_buf <= self.max_size - 1:
                ret_k = np.concatenate([cur_k, keys], axis=2)
                ret_v = np.concatenate([cur_v, values], axis=2)
            elif self.keep == 0:
                ret_k = np.concatenate(
                    [cur_k[..., prev_buf - visible_prev :, :], keys], axis=2
                )
                ret_v = np.concatenate(
                    [cur_v[..., prev_buf - visible_prev :, :], values], axis=2
                )
            else:
                tail_prev = visible_prev - self.keep
                ret_k = np.concatenate(
                    [
                        cur_k[..., : self.keep, :],
                        cur_k[..., prev_buf - tail_prev :, :],
                        keys,
                    ],
                    axis=2,
                )
                ret_v = np.concatenate(
                    [
                        cur_v[..., : self.keep, :],
                        cur_v[..., prev_buf - tail_prev :, :],
                        values,
                    ],
                    axis=2,
                )
            full_k = np.concatenate([cur_k, keys], axis=2)
            full_v = np.concatenate([cur_v, values], axis=2)

        # 2. Compact stream down to _cap and store into bounded _alloc_cap buffer.
        stored_k, stored_v = self._compact_pair(full_k, full_v, self._cap)
        stored_len = int(stored_k.shape[2])
        buf_k = np.zeros((B, n_kv_heads, self._alloc_cap, k_dim), dtype=keys.dtype)
        buf_v = np.zeros((B, n_kv_heads, self._alloc_cap, v_dim), dtype=values.dtype)
        buf_k[..., :stored_len, :] = stored_k
        buf_v[..., :stored_len, :] = stored_v
        self.keys = buf_k
        self.values = buf_v
        self._buf_len = stored_len
        self.offset += N
        return ret_k, ret_v

    def trim(self, n: int) -> int:
        n_trim = max(0, min(self.offset, self._buf_len, int(n)))
        self.offset -= n_trim
        self._buf_len -= n_trim
        return n_trim

    def make_mask(
        self,
        N: int,
        window_size: int | None = None,
        return_array: bool = False,
    ) -> Any:
        kind, params = safe_rotating_mask_spec(
            self._buf_len,
            self.max_size,
            N,
            window_size=window_size,
            return_array=return_array,
        )
        if kind == "none":
            return None
        if kind == "causal":
            return "causal"
        if kind == "sliding_1d":
            ret_len = params["ret_len"]
            ws = params["window_size"]
            return np.arange(ret_len, dtype=np.int32) >= (ret_len - ws)
        return create_causal_mask_np(
            params["N"],
            offset=params["offset"],
            window_size=params["window_size"],
        )


# ---------------------------------------------------------------------------
# MLX Runtime Caches (strictly lazy MLX imports)
# ---------------------------------------------------------------------------


class SparseKVCache:
    """MLX KV Cache with decoupled logical RoPE offset and dynamic physical eviction.

    Drop-in compatible with ``mlx_lm`` ``KVCache`` interface:
      - ``offset`` property returns ``rope_offset`` (never decreased by ``evict()``).
      - ``size()`` returns ``_physical_len`` (actual stored tokens).
      - ``make_mask()`` builds masks using ``_physical_len`` (and returns ``"causal"``
        for ``N > 1`` without ``window_size``, enabling heterogeneous PyramidKV
        layer budgets and PLD parallel verify).
      - ``evict(keep_indices, kept_scores)`` compacts ``keys`` and ``values`` into
        independent contiguous MLX buffers so UMA memory is genuinely released on
        ``mx.clear_cache()``.
      - ``trim(n)`` rolls back trailing un-evicted tokens for lossless PLD verify.
    """

    step: int = 256

    def __init__(self, step: int = 256) -> None:
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}")
        self.step = int(step)
        self.keys: Any = None
        self.values: Any = None
        self._rope_offset: int = 0
        self._physical_len: int = 0
        self.ema_scores: Any = None
        self.eviction_count: int = 0
        self.total_evicted_tokens: int = 0
        self.peak_physical_len: int = 0
        self.peak_nbytes: int = 0

    @property
    def offset(self) -> int:
        return self._rope_offset

    @offset.setter
    def offset(self, value: int) -> None:
        self._rope_offset = int(value)

    @property
    def rope_offset(self) -> int:
        return self._rope_offset

    @property
    def physical_len(self) -> int:
        return self._physical_len

    def size(self) -> int:
        return self._physical_len

    def empty(self) -> bool:
        return self.keys is None or self._physical_len == 0

    def is_trimmable(self) -> bool:
        return True

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)

    @property
    def state(self) -> tuple[Any, Any]:
        if self.keys is None or self.values is None:
            return (None, None)
        if self._physical_len == int(self.keys.shape[2]):
            return (self.keys, self.values)
        return (
            self.keys[..., : self._physical_len, :],
            self.values[..., : self._physical_len, :],
        )

    @state.setter
    def state(self, v: tuple[Any, Any]) -> None:
        self.keys, self.values = v
        if self.keys is not None:
            self._physical_len = int(self.keys.shape[2])
            if self._rope_offset < self._physical_len:
                self._rope_offset = self._physical_len
        else:
            self._physical_len = 0

    @property
    def meta_state(self) -> tuple[str, str]:
        return (str(self._rope_offset), str(self._physical_len))

    @meta_state.setter
    def meta_state(self, v: tuple[str, str]) -> None:
        self._rope_offset, self._physical_len = int(v[0]), int(v[1])

    def update_and_fetch(self, keys: Any, values: Any) -> tuple[Any, Any]:
        import mlx.core as mx

        prev = self._physical_len
        num_steps = int(keys.shape[2])

        if self.keys is None or (prev + num_steps) > int(self.keys.shape[2]):
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = int(values.shape[3])
            n_steps = (self.step + num_steps - 1) // self.step
            k_shape = (B, n_kv_heads, n_steps * self.step, k_head_dim)
            v_shape = (B, n_kv_heads, n_steps * self.step, v_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            if self.keys is not None:
                if prev != int(self.keys.shape[2]):
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v

        self._physical_len = prev + num_steps
        self._rope_offset += num_steps
        self.keys[..., prev : self._physical_len, :] = keys
        self.values[..., prev : self._physical_len, :] = values

        if self.ema_scores is not None:
            B, H_kv = int(keys.shape[0]), int(keys.shape[1])
            pad = mx.zeros((B, H_kv, num_steps), dtype=mx.float32)
            self.ema_scores = mx.concatenate([self.ema_scores, pad], axis=-1)

        if self._physical_len > self.peak_physical_len:
            self.peak_physical_len = self._physical_len
        cur_bytes = self.nbytes
        if cur_bytes > self.peak_nbytes:
            self.peak_nbytes = cur_bytes

        return (
            self.keys[..., : self._physical_len, :],
            self.values[..., : self._physical_len, :],
        )

    def evict(
        self,
        keep_indices: Any,
        kept_scores: Any | None = None,
        *,
        evaluate: bool = False,
    ) -> int:
        """Compact KV cache to ``keep_indices`` without altering ``rope_offset``.

        Args:
            keep_indices: ``[B, H_kv, K]`` (per-KV-head) or ``[K]`` (shared)
                int32 MLX array of strictly ascending token positions to keep.
            kept_scores: Optional ``[B, H_kv, K]`` float32 EMA scores aligned
                with ``keep_indices``.
            evaluate: If True, evaluates the newly compacted buffers immediately
                so references to the old buffer can be released right away.

        Returns:
            Number of physical tokens evicted (``prev_len - K``).
        """
        import mlx.core as mx

        if self.keys is None or self.values is None or self._physical_len == 0:
            return 0

        prev_len = self._physical_len
        cur_k = self.keys[..., :prev_len, :]
        cur_v = self.values[..., :prev_len, :]

        if keep_indices.ndim == 1:
            new_k = mx.take(cur_k, keep_indices, axis=2)
            new_v = mx.take(cur_v, keep_indices, axis=2)
        elif keep_indices.ndim == 3:
            idx_4d = mx.expand_dims(keep_indices, axis=-1)
            new_k = mx.take_along_axis(cur_k, idx_4d, axis=2)
            new_v = mx.take_along_axis(cur_v, idx_4d, axis=2)
        else:
            raise ValueError(
                f"keep_indices must be 1D or 3D, got shape {keep_indices.shape}"
            )

        # Force independent contiguous allocations so zero view references remain
        # to the pre-eviction large KV tensor.
        new_k = mx.contiguous(new_k)
        new_v = mx.contiguous(new_v)

        new_ema: Any = None
        if kept_scores is not None:
            new_ema = mx.contiguous(kept_scores.astype(mx.float32))
        elif self.ema_scores is not None:
            if keep_indices.ndim == 1:
                new_ema = mx.contiguous(mx.take(self.ema_scores, keep_indices, axis=-1))
            else:
                new_ema = mx.contiguous(
                    mx.take_along_axis(self.ema_scores, keep_indices, axis=-1)
                )

        # Drop old references before optional eval to minimize peak UMA footprint.
        self.keys = new_k
        self.values = new_v
        self.ema_scores = new_ema
        self._physical_len = int(new_k.shape[2])

        if evaluate:
            if self.ema_scores is not None:
                mx.eval(self.keys, self.values, self.ema_scores)
            else:
                mx.eval(self.keys, self.values)

        evicted = max(0, prev_len - self._physical_len)
        self.eviction_count += 1
        self.total_evicted_tokens += evicted
        return evicted

    def trim(self, n: int) -> int:
        n_trim = max(0, min(self._physical_len, self._rope_offset, int(n)))
        self._physical_len -= n_trim
        self._rope_offset -= n_trim
        if self.ema_scores is not None:
            self.ema_scores = self.ema_scores[..., : self._physical_len]
        return n_trim

    def make_mask(
        self,
        N: int,
        return_array: bool = False,
        window_size: int | None = None,
    ) -> Any:
        from mlx_lm.models.base import create_causal_mask

        kind, params = sparse_kv_mask_spec(
            self._physical_len,
            N,
            return_array=return_array,
            window_size=window_size,
        )
        if kind == "none":
            return None
        if kind == "causal":
            return "causal"
        return create_causal_mask(
            params["N"],
            offset=params["offset"],
            window_size=params["window_size"],
        )


class SafeRotatingKVCache:
    """Bounded O(1)-memory sliding-window KV cache with exact speculative ``trim(n)``.

    Fixes ``mlx_lm.models.cache.RotatingKVCache.trim(n)`` circular-buffer wrap
    corruption when ``offset >= max_size`` during speculative decoding (e.g.,
    Gemma-4 sliding attention layers under PLD) without reverting to an
    unbounded O(L) ``KVCache``.

    Design:
      - Stores tokens strictly in chronological order (optional ``keep`` pinned
        prefix + rolling tail) inside a bounded buffer of capacity
        ``_alloc_cap = max_size + max_rollback + step``.
      - For ``N == 1`` and small verify passes ``N <= step``, writes in-place
        with zero-copy slicing (when ``keep == 0``), compacting back to
        ``max_size + max_rollback`` only once every ``step`` tokens.
      - ``trim(n)`` decrements ``offset`` and ``_buf_len`` in O(1), physically
        excluding rejected draft tokens while the ``max_rollback`` history slack
        guarantees at least ``max_size`` valid historical tokens remain intact
        at all sequence lengths.
    """

    def __init__(
        self,
        max_size: int,
        keep: int = 0,
        max_rollback: int = 16,
        step: int = 64,
    ) -> None:
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        if keep < 0 or keep >= max_size:
            raise ValueError(f"keep ({keep}) must satisfy 0 <= keep < max_size ({max_size})")
        if max_rollback < 0:
            raise ValueError(f"max_rollback must be >= 0, got {max_rollback}")
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}")

        self.max_size = int(max_size)
        self.keep = int(keep)
        self.max_rollback = int(max_rollback)
        self.step = int(step)
        self._cap = self.max_size + self.max_rollback
        self._alloc_cap = self._cap + self.step

        self.keys: Any = None
        self.values: Any = None
        self.offset: int = 0
        self._buf_len: int = 0
        self.peak_nbytes: int = 0

    def size(self) -> int:
        return min(self._buf_len, self.max_size)

    def empty(self) -> bool:
        return self.keys is None or self._buf_len == 0

    def is_trimmable(self) -> bool:
        return True

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)

    @property
    def state(self) -> tuple[Any, Any]:
        if self.keys is None or self.values is None:
            return (None, None)
        return (
            self.keys[..., : self._buf_len, :],
            self.values[..., : self._buf_len, :],
        )

    @state.setter
    def state(self, v: tuple[Any, Any]) -> None:
        self.keys, self.values = v
        if self.keys is not None:
            self._buf_len = int(self.keys.shape[2])
        else:
            self._buf_len = 0

    @property
    def meta_state(self) -> tuple[str, ...]:
        return tuple(
            map(
                str,
                (
                    self.keep,
                    self.max_size,
                    self.max_rollback,
                    self.step,
                    self.offset,
                    self._buf_len,
                ),
            )
        )

    @meta_state.setter
    def meta_state(self, v: tuple[str, ...]) -> None:
        (
            self.keep,
            self.max_size,
            self.max_rollback,
            self.step,
            self.offset,
            self._buf_len,
        ) = map(int, v)
        self._cap = self.max_size + self.max_rollback
        self._alloc_cap = self._cap + self.step

    def _compact_pair(self, cur_k: Any, cur_v: Any, target_len: int) -> tuple[Any, Any]:
        import mlx.core as mx

        cur_len = int(cur_k.shape[2])
        if cur_len <= target_len:
            return cur_k, cur_v
        if self.keep > 0:
            tail = target_len - self.keep
            k_comp = mx.concatenate(
                [cur_k[..., : self.keep, :], cur_k[..., cur_len - tail :, :]],
                axis=2,
            )
            v_comp = mx.concatenate(
                [cur_v[..., : self.keep, :], cur_v[..., cur_len - tail :, :]],
                axis=2,
            )
            return k_comp, v_comp
        return cur_k[..., cur_len - target_len :, :], cur_v[..., cur_len - target_len :, :]

    def _slice_return(
        self,
        buf_k: Any,
        buf_v: Any,
        prev_buf: int,
        new_buf: int,
        N: int,
    ) -> tuple[Any, Any]:
        import mlx.core as mx

        visible_prev = min(prev_buf, self.max_size - 1)
        if prev_buf <= self.max_size - 1:
            return buf_k[..., :new_buf, :], buf_v[..., :new_buf, :]
        if self.keep == 0:
            ret_len = visible_prev + N
            start = new_buf - ret_len
            return buf_k[..., start:new_buf, :], buf_v[..., start:new_buf, :]
        tail_len = (visible_prev - self.keep) + N
        ret_k = mx.concatenate(
            [buf_k[..., : self.keep, :], buf_k[..., new_buf - tail_len : new_buf, :]],
            axis=2,
        )
        ret_v = mx.concatenate(
            [buf_v[..., : self.keep, :], buf_v[..., new_buf - tail_len : new_buf, :]],
            axis=2,
        )
        return ret_k, ret_v

    def update_and_fetch(self, keys: Any, values: Any) -> tuple[Any, Any]:
        import mlx.core as mx

        B, n_kv_heads, N, k_dim = keys.shape
        v_dim = int(values.shape[3])
        prev_buf = self._buf_len

        if prev_buf + N <= self._alloc_cap:
            if self.keys is None or (prev_buf + N) > int(self.keys.shape[2]):
                cur_cap = 0 if self.keys is None else int(self.keys.shape[2])
                needed = prev_buf + N
                padded = ((needed + self.step - 1) // self.step) * self.step
                target_cap = min(self._alloc_cap, max(needed, padded))
                add_len = target_cap - cur_cap
                new_k = mx.zeros((B, n_kv_heads, add_len, k_dim), keys.dtype)
                new_v = mx.zeros((B, n_kv_heads, add_len, v_dim), values.dtype)
                if self.keys is not None:
                    self.keys = mx.concatenate([self.keys, new_k], axis=2)
                    self.values = mx.concatenate([self.values, new_v], axis=2)
                else:
                    self.keys, self.values = new_k, new_v

            self.keys[..., prev_buf : prev_buf + N, :] = keys
            self.values[..., prev_buf : prev_buf + N, :] = values
            self._buf_len = prev_buf + N
            self.offset += N
            if self.nbytes > self.peak_nbytes:
                self.peak_nbytes = self.nbytes
            return self._slice_return(self.keys, self.values, prev_buf, self._buf_len, N)

        if N <= self.step and prev_buf > 0:
            comp_k, comp_v = self._compact_pair(
                self.keys[..., :prev_buf, :],
                self.values[..., :prev_buf, :],
                self._cap,
            )
            comp_len = int(comp_k.shape[2])
            buf_k = mx.zeros((B, n_kv_heads, self._alloc_cap, k_dim), keys.dtype)
            buf_v = mx.zeros((B, n_kv_heads, self._alloc_cap, v_dim), values.dtype)
            buf_k[..., :comp_len, :] = comp_k
            buf_v[..., :comp_len, :] = comp_v
            buf_k[..., comp_len : comp_len + N, :] = keys
            buf_v[..., comp_len : comp_len + N, :] = values
            self.keys = mx.contiguous(buf_k)
            self.values = mx.contiguous(buf_v)
            self._buf_len = comp_len + N
            self.offset += N
            if self.nbytes > self.peak_nbytes:
                self.peak_nbytes = self.nbytes
            return self._slice_return(self.keys, self.values, comp_len, self._buf_len, N)

        # Large chunk path (prefill chunk with N > step).
        visible_prev = min(prev_buf, self.max_size - 1)
        if prev_buf == 0:
            ret_k, ret_v = keys, values
            full_k, full_v = keys, values
        else:
            cur_k = self.keys[..., :prev_buf, :]
            cur_v = self.values[..., :prev_buf, :]
            if prev_buf <= self.max_size - 1:
                ret_k = mx.concatenate([cur_k, keys], axis=2)
                ret_v = mx.concatenate([cur_v, values], axis=2)
            elif self.keep == 0:
                ret_k = mx.concatenate(
                    [cur_k[..., prev_buf - visible_prev :, :], keys], axis=2
                )
                ret_v = mx.concatenate(
                    [cur_v[..., prev_buf - visible_prev :, :], values], axis=2
                )
            else:
                tail_prev = visible_prev - self.keep
                ret_k = mx.concatenate(
                    [
                        cur_k[..., : self.keep, :],
                        cur_k[..., prev_buf - tail_prev :, :],
                        keys,
                    ],
                    axis=2,
                )
                ret_v = mx.concatenate(
                    [
                        cur_v[..., : self.keep, :],
                        cur_v[..., prev_buf - tail_prev :, :],
                        values,
                    ],
                    axis=2,
                )
            full_k = mx.concatenate([cur_k, keys], axis=2)
            full_v = mx.concatenate([cur_v, values], axis=2)

        stored_k, stored_v = self._compact_pair(full_k, full_v, self._cap)
        stored_len = int(stored_k.shape[2])
        buf_k = mx.zeros((B, n_kv_heads, self._alloc_cap, k_dim), keys.dtype)
        buf_v = mx.zeros((B, n_kv_heads, self._alloc_cap, v_dim), values.dtype)
        buf_k[..., :stored_len, :] = stored_k
        buf_v[..., :stored_len, :] = stored_v
        self.keys = mx.contiguous(buf_k)
        self.values = mx.contiguous(buf_v)
        self._buf_len = stored_len
        self.offset += N
        if self.nbytes > self.peak_nbytes:
            self.peak_nbytes = self.nbytes
        return ret_k, ret_v

    def trim(self, n: int) -> int:
        n_trim = max(0, min(self.offset, self._buf_len, int(n)))
        self.offset -= n_trim
        self._buf_len -= n_trim
        return n_trim

    def make_mask(
        self,
        N: int,
        window_size: int | None = None,
        return_array: bool = False,
    ) -> Any:
        import mlx.core as mx
        from mlx_lm.models.base import create_causal_mask

        kind, params = safe_rotating_mask_spec(
            self._buf_len,
            self.max_size,
            N,
            window_size=window_size,
            return_array=return_array,
        )
        if kind == "none":
            return None
        if kind == "causal":
            return "causal"
        if kind == "sliding_1d":
            ret_len = params["ret_len"]
            ws = params["window_size"]
            return mx.arange(ret_len) >= (ret_len - ws)
        return create_causal_mask(
            params["N"],
            offset=params["offset"],
            window_size=params["window_size"],
        )

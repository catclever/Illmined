"""Compact 4-bit g64 micro-expert binary shard storage with macOS ``F_NOCACHE`` + ``os.pread``.

Design invariants:
  - Strict lazy MLX imports: importing this module NEVER imports ``mlx`` so
    binary packing, manifest serialization, and ``os.pread``/``F_NOCACHE``
    round-trips are 100% unit-testable in CPU-only environments.
  - Zero ``ml_dtypes`` dependency: ``bfloat16`` tensors (``scales`` and
    ``biases``) are stored verbatim as raw ``uint16`` bytes (``dtype_tag = "bf16_u16"``)
    and restored via ``mx.array(u16).view(mx.bfloat16)`` with 100% bit-exactness.
  - Zero page-cache pollution on macOS UMA: opens shard file descriptors with
    ``fcntl.fcntl(fd, F_NOCACHE, 1)`` so macOS Unified Buffer Cache does not
    silently pin gigabytes of cold expert shards in RAM.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# macOS <fcntl.h> constant: #define F_NOCACHE 48
F_NOCACHE: int = 48

EXPERT_TENSOR_NAMES: tuple[str, ...] = (
    "gate_w",
    "gate_s",
    "gate_b",
    "up_w",
    "up_s",
    "up_b",
    "down_w",
    "down_s",
    "down_b",
)

_DOWN_TENSOR_NAMES: frozenset[str] = frozenset({"down_w", "down_s", "down_b"})

_DTYPE_TAG_TO_NP: dict[str, np.dtype] = {
    "uint32": np.dtype(np.uint32),
    "uint16": np.dtype(np.uint16),
    "bf16_u16": np.dtype(np.uint16),
    "float16": np.dtype(np.float16),
    "float32": np.dtype(np.float32),
}


def infer_dtype_tag_np(arr: np.ndarray) -> str:
    """Infer canonical serialization ``dtype_tag`` from a NumPy array's dtype."""
    dt = np.dtype(arr.dtype)
    if dt == np.dtype(np.uint32):
        return "uint32"
    if dt == np.dtype(np.uint16):
        return "bf16_u16"
    if dt == np.dtype(np.float16):
        return "float16"
    if dt == np.dtype(np.float32):
        return "float32"
    raise ValueError(f"Unsupported NumPy dtype for expert shard serialization: {dt}")


def mlx_array_to_raw_np(arr: Any) -> tuple[np.ndarray, str]:
    """Convert an MLX array into a C-contiguous NumPy array + ``dtype_tag`` (bit-exact)."""
    import mlx.core as mx

    if arr.dtype == mx.bfloat16:
        raw = np.ascontiguousarray(np.array(arr.view(mx.uint16), copy=False), dtype=np.uint16)
        return raw, "bf16_u16"
    if arr.dtype == mx.uint32:
        raw = np.ascontiguousarray(np.array(arr, copy=False), dtype=np.uint32)
        return raw, "uint32"
    if arr.dtype == mx.uint16:
        raw = np.ascontiguousarray(np.array(arr, copy=False), dtype=np.uint16)
        return raw, "uint16"
    if arr.dtype == mx.float16:
        raw = np.ascontiguousarray(np.array(arr, copy=False), dtype=np.float16)
        return raw, "float16"
    if arr.dtype == mx.float32:
        raw = np.ascontiguousarray(np.array(arr, copy=False), dtype=np.float32)
        return raw, "float32"
    raise ValueError(f"Unsupported MLX dtype for expert shard serialization: {arr.dtype}")


def raw_np_to_mlx(arr: np.ndarray, dtype_tag: str) -> Any:
    """Restore a raw NumPy array into its exact MLX dtype (including ``bf16_u16``)."""
    import mlx.core as mx

    if dtype_tag == "bf16_u16":
        return mx.array(np.ascontiguousarray(arr, dtype=np.uint16)).view(mx.bfloat16)
    if dtype_tag == "uint32":
        return mx.array(np.ascontiguousarray(arr, dtype=np.uint32))
    if dtype_tag == "uint16":
        return mx.array(np.ascontiguousarray(arr, dtype=np.uint16))
    if dtype_tag == "float16":
        return mx.array(np.ascontiguousarray(arr, dtype=np.float16))
    if dtype_tag == "float32":
        return mx.array(np.ascontiguousarray(arr, dtype=np.float32))
    raise ValueError(f"Unsupported dtype_tag {dtype_tag!r}")


def make_quantized_linear_from_tensors(
    weight: Any,
    scales: Any,
    biases: Any | None,
    *,
    group_size: int = 64,
    bits: int = 4,
    mode: str = "affine",
) -> Any:
    """Construct an ``mlx.nn.QuantizedLinear`` directly from pre-quantized tensors.

    Avoids ``QuantizedLinear.__init__``'s dummy random tensor allocation and
    throwaway quantization graph, creating a native frozen ``QuantizedLinear``
    immediately ready for ``mx.quantized_matmul``.
    """
    import mlx.nn as nn

    # Bug Fix (mlx.nn.Module / dict C-type __new__ compatibility):
    #   1. Problem fixed: ``object.__new__(nn.QuantizedLinear)`` raised
    #      ``TypeError: object.__new__(QuantizedLinear) is not safe, use
    #      QuantizedLinear.__new__()`` because ``mlx.nn.Module`` subclasses
    #      Python's C-builtin ``dict``.
    #   2. Resolution logic: Allocate via ``nn.QuantizedLinear.__new__(nn.QuantizedLinear)``
    #      (resolving to ``dict.__new__``), initialize base module state with
    #      ``nn.Module.__init__(ql)``, attach quantized tensors/attributes directly,
    #      and freeze parameters.
    #   3. Caveat: If upstream ``QuantizedLinear`` adds required instance attributes
    #      beyond ``(group_size, bits, mode, weight, scales, biases)``, mirror them here.
    ql = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(ql)
    ql.group_size = int(group_size)
    ql.bits = int(bits)
    ql.mode = str(mode)
    ql.weight = weight
    ql.scales = scales
    ql.biases = biases
    ql.freeze()
    return ql


def pack_layer_experts_bin(
    path: str | Path,
    experts_np_list: Sequence[Mapping[str, np.ndarray]],
    *,
    dtype_tags: Mapping[str, str] | None = None,
    rel_file: str | None = None,
) -> dict[str, Any]:
    """Serialize all ``E`` micro-experts of one transformer layer into a binary shard.

    Each expert ``e`` stores the 9 tensors in ``EXPERT_TENSOR_NAMES`` contiguously
    in C-order so both full-layer sequential streaming (single ``os.pread``) and
    targeted single/multi-expert hot-swapping (exact byte-range ``os.pread``)
    read zero wasted bytes.

    Returns:
        Manifest dictionary describing the layer's binary layout.
    """
    if not experts_np_list:
        raise ValueError("experts_np_list must be non-empty")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Validate tensor names, shapes, and dtypes across all experts from expert 0.
    first = experts_np_list[0]
    tensor_layout: list[dict[str, Any]] = []
    rel_offset = 0

    for name in EXPERT_TENSOR_NAMES:
        if name not in first:
            raise ValueError(f"Expert 0 is missing required tensor {name!r}")
        arr0 = np.ascontiguousarray(first[name])
        tag = str(dtype_tags[name]) if (dtype_tags is not None and name in dtype_tags) else infer_dtype_tag_np(arr0)
        if tag not in _DTYPE_TAG_TO_NP:
            raise ValueError(f"Unknown dtype_tag {tag!r} for tensor {name!r}")
        expected_np_dt = _DTYPE_TAG_TO_NP[tag]
        if arr0.dtype != expected_np_dt:
            arr0 = np.ascontiguousarray(arr0, dtype=expected_np_dt)
        nbytes = int(arr0.nbytes)
        tensor_layout.append(
            {
                "name": name,
                "dtype_tag": tag,
                "shape": [int(d) for d in arr0.shape],
                "rel_offset": rel_offset,
                "nbytes": nbytes,
            }
        )
        rel_offset += nbytes

    expert_byte_len = rel_offset
    experts_meta: list[dict[str, int]] = []
    byte_cursor = 0

    with open(out_path, "wb") as f:
        for e_idx, exp_dict in enumerate(experts_np_list):
            exp_start = byte_cursor
            for spec in tensor_layout:
                name = spec["name"]
                if name not in exp_dict:
                    raise ValueError(f"Expert {e_idx} is missing required tensor {name!r}")
                expected_dt = _DTYPE_TAG_TO_NP[spec["dtype_tag"]]
                arr = np.ascontiguousarray(exp_dict[name], dtype=expected_dt)
                if list(arr.shape) != spec["shape"]:
                    raise ValueError(
                        f"Expert {e_idx} tensor {name!r} shape {list(arr.shape)} "
                        f"does not match expected shape {spec['shape']}"
                    )
                raw = arr.tobytes(order="C")
                if len(raw) != spec["nbytes"]:
                    raise ValueError(
                        f"Expert {e_idx} tensor {name!r} byte length {len(raw)} != {spec['nbytes']}"
                    )
                f.write(raw)
                byte_cursor += len(raw)
            experts_meta.append(
                {
                    "expert_id": int(e_idx),
                    "byte_offset": int(exp_start),
                    "byte_len": int(expert_byte_len),
                }
            )

    return {
        "file": str(rel_file) if rel_file is not None else out_path.name,
        "num_experts": len(experts_np_list),
        "total_bytes": int(byte_cursor),
        "expert_byte_len": int(expert_byte_len),
        "tensor_layout": tensor_layout,
        "experts": experts_meta,
    }


def _coalesce_contiguous_ranges(
    items: Sequence[tuple[int, int, int]],
) -> list[tuple[int, int, list[tuple[int, int, int]]]]:
    """Merge adjacent ``(expert_id, byte_offset, byte_len)`` ranges into single reads."""
    if not items:
        return []
    ordered = sorted(items, key=lambda x: x[1])
    runs: list[tuple[int, int, list[tuple[int, int, int]]]] = []

    run_start = ordered[0][1]
    run_end = run_start + ordered[0][2]
    run_members = [ordered[0]]

    for item in ordered[1:]:
        _, off, length = item
        if off == run_end:
            run_end += length
            run_members.append(item)
        else:
            runs.append((run_start, run_end - run_start, run_members))
            run_start = off
            run_end = off + length
            run_members = [item]

    runs.append((run_start, run_end - run_start, run_members))
    return runs


class ExpertShardReader:
    """Zero-page-cache ``os.pread`` reader for 4-bit micro-expert binary shards.

    Provides:
      - ``read_full_layer_np(layer_idx)`` / ``read_full_layer_mlx(layer_idx)``:
        reads the entire layer shard in ONE contiguous ``os.pread`` call.
      - ``read_experts_np(layer_idx, expert_ids)`` / ``read_experts_mlx(layer_idx, expert_ids)``:
        reads ONLY the requested expert byte slices via targeted ``os.pread``
        (coalescing adjacent expert IDs automatically).
      - Exact I/O telemetry counters (``io_bytes_total``, ``io_calls_total``,
        ``io_time_s_total``, ``reset_io_stats()``).
    """

    def __init__(
        self,
        store_dir: str | Path,
        manifest: dict[str, Any] | None = None,
        *,
        use_f_nocache: bool = True,
    ) -> None:
        self.store_dir = Path(store_dir)
        if manifest is None:
            manifest_path = self.store_dir / "manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Missing manifest.json in {self.store_dir}")
            self.manifest: dict[str, Any] = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
        else:
            self.manifest = manifest

        self.use_f_nocache = bool(use_f_nocache)
        self.f_nocache_active: bool = False
        self._fds: dict[int, int] = {}

        self.io_bytes_total: int = 0
        self.io_calls_total: int = 0
        self.io_time_s_total: float = 0.0

    def __enter__(self) -> ExpertShardReader:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset_io_stats(self) -> None:
        """Reset accumulated SSD read byte, syscall, and latency counters."""
        self.io_bytes_total = 0
        self.io_calls_total = 0
        self.io_time_s_total = 0.0

    def get_io_stats(self) -> dict[str, Any]:
        return {
            "io_bytes_total": int(self.io_bytes_total),
            "io_mb_total": float(self.io_bytes_total) / (1024.0 * 1024.0),
            "io_calls_total": int(self.io_calls_total),
            "io_time_s_total": float(self.io_time_s_total),
            "f_nocache_active": bool(self.f_nocache_active),
        }

    def close(self) -> None:
        """Close all open shard file descriptors."""
        fds = list(self._fds.values())
        self._fds.clear()
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass

    def _layer_spec(self, layer_idx: int) -> dict[str, Any]:
        layers_map = self.manifest.get("layers", {})
        key = str(int(layer_idx))
        if key not in layers_map:
            raise KeyError(
                f"Layer {layer_idx} is not a streaming layer in manifest "
                f"(available: {sorted(int(k) for k in layers_map.keys())})"
            )
        return layers_map[key]

    def _get_fd(self, layer_idx: int) -> int:
        idx = int(layer_idx)
        fd = self._fds.get(idx)
        if fd is not None:
            return fd

        spec = self._layer_spec(idx)
        file_rel = spec["file"]
        shard_path = Path(file_rel)
        if not shard_path.is_absolute():
            shard_path = self.store_dir / shard_path
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing expert shard file: {shard_path}")

        fd = os.open(str(shard_path), os.O_RDONLY)
        if self.use_f_nocache and sys.platform == "darwin":
            try:
                fcntl.fcntl(fd, F_NOCACHE, 1)
                self.f_nocache_active = True
            except OSError:
                # Some virtual/tmp filesystems may reject F_NOCACHE; fall back cleanly.
                pass
        self._fds[idx] = fd
        return fd

    def _pread_exact(self, fd: int, nbytes: int, offset: int) -> bytes:
        """Read exactly ``nbytes`` starting at ``offset`` via ``os.pread``."""
        if nbytes <= 0:
            return b""
        t0 = time.perf_counter()
        chunks: list[bytes] = []
        remaining = int(nbytes)
        cur_offset = int(offset)
        calls = 0
        while remaining > 0:
            data = os.pread(fd, remaining, cur_offset)
            calls += 1
            if not data:
                raise EOFError(
                    f"Unexpected EOF in os.pread at offset {cur_offset} "
                    f"({remaining} bytes remaining)"
                )
            chunks.append(data)
            got = len(data)
            cur_offset += got
            remaining -= got
        dt = time.perf_counter() - t0
        self.io_bytes_total += int(nbytes)
        self.io_calls_total += calls
        self.io_time_s_total += dt
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    @staticmethod
    def _parse_expert_from_mv(
        mv: memoryview,
        base_offset: int,
        tensor_layout: Sequence[dict[str, Any]],
        *,
        copy: bool,
    ) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for spec in tensor_layout:
            start = base_offset + int(spec["rel_offset"])
            end = start + int(spec["nbytes"])
            dt = _DTYPE_TAG_TO_NP[spec["dtype_tag"]]
            arr = np.frombuffer(mv[start:end], dtype=dt).reshape(tuple(spec["shape"]))
            out[spec["name"]] = arr.copy() if copy else arr
        return out

    def _read_full_layer_views(
        self, layer_idx: int
    ) -> tuple[bytes, dict[str, Any], list[dict[str, np.ndarray]]]:
        spec = self._layer_spec(layer_idx)
        fd = self._get_fd(layer_idx)
        total_bytes = int(spec["total_bytes"])
        buf = self._pread_exact(fd, total_bytes, 0)
        mv = memoryview(buf)
        tensor_layout = spec["tensor_layout"]
        experts_views = [
            self._parse_expert_from_mv(
                mv, int(exp_meta["byte_offset"]), tensor_layout, copy=False
            )
            for exp_meta in spec["experts"]
        ]
        return buf, spec, experts_views

    def read_full_layer_np(self, layer_idx: int) -> list[dict[str, np.ndarray]]:
        """Read all ``E`` experts of ``layer_idx`` in one single contiguous ``os.pread``."""
        buf, _, views = self._read_full_layer_views(layer_idx)
        result = [{k: v.copy() for k, v in exp.items()} for exp in views]
        del views, buf
        return result

    def read_experts_np(
        self,
        layer_idx: int,
        expert_ids: Sequence[int],
    ) -> dict[int, dict[str, np.ndarray]]:
        """Read ONLY the requested ``expert_ids`` from disk via targeted ``os.pread``.

        Adjacent expert IDs are automatically coalesced into a single contiguous
        ``os.pread`` without reading a single unwanted byte.
        """
        spec = self._layer_spec(layer_idx)
        num_experts = int(spec["num_experts"])
        unique_ids = sorted({int(e) for e in expert_ids})
        if not unique_ids:
            return {}
        for eid in unique_ids:
            if eid < 0 or eid >= num_experts:
                raise ValueError(
                    f"Expert ID {eid} out of range [0, {num_experts}) for layer {layer_idx}"
                )

        experts_meta = spec["experts"]
        tensor_layout = spec["tensor_layout"]
        fd = self._get_fd(layer_idx)

        ranges = [
            (
                eid,
                int(experts_meta[eid]["byte_offset"]),
                int(experts_meta[eid]["byte_len"]),
            )
            for eid in unique_ids
        ]
        runs = _coalesce_contiguous_ranges(ranges)

        out: dict[int, dict[str, np.ndarray]] = {}
        for run_offset, run_bytes, members in runs:
            buf = self._pread_exact(fd, run_bytes, run_offset)
            mv = memoryview(buf)
            for eid, off, _ in members:
                out[eid] = self._parse_expert_from_mv(
                    mv, off - run_offset, tensor_layout, copy=True
                )
            del mv, buf
        return out

    def _assemble_mlx_tensors(
        self,
        ordered_experts: Sequence[Mapping[str, np.ndarray]],
        tensor_layout: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        """Concatenate expert tensors into native 4-bit MLX arrays without dequantization.

        Concatenates ``gate_*`` and ``up_*`` along ``axis=0`` and ``down_*`` along
        ``axis=1``, converting one projection at a time to keep transient CPU RAM low.
        """
        if not ordered_experts:
            raise ValueError("ordered_experts must be non-empty")

        out: dict[str, Any] = {}
        for spec in tensor_layout:
            name = spec["name"]
            tag = spec["dtype_tag"]
            axis = 1 if name in _DOWN_TENSOR_NAMES else 0
            if len(ordered_experts) == 1:
                cat_np = np.ascontiguousarray(ordered_experts[0][name])
            else:
                cat_np = np.ascontiguousarray(
                    np.concatenate([exp[name] for exp in ordered_experts], axis=axis)
                )
            out[name] = raw_np_to_mlx(cat_np, tag)
            del cat_np
        return out

    def read_full_layer_mlx(self, layer_idx: int) -> dict[str, Any]:
        """Stream an entire layer shard into concatenated native 4-bit MLX arrays."""
        buf, spec, views = self._read_full_layer_views(layer_idx)
        tensors = self._assemble_mlx_tensors(views, spec["tensor_layout"])
        del views, buf
        return tensors

    def read_experts_mlx(
        self,
        layer_idx: int,
        expert_ids: Sequence[int],
    ) -> dict[str, Any]:
        """Read ONLY ``expert_ids`` from SSD and assemble concatenated native 4-bit MLX arrays.

        Preserves the exact order of ``expert_ids`` passed by the caller.
        """
        ids = [int(e) for e in expert_ids]
        if not ids:
            raise ValueError("expert_ids must be non-empty")
        spec = self._layer_spec(layer_idx)
        loaded = self.read_experts_np(layer_idx, ids)
        ordered = [loaded[eid] for eid in ids]
        tensors = self._assemble_mlx_tensors(ordered, spec["tensor_layout"])
        del ordered, loaded
        return tensors

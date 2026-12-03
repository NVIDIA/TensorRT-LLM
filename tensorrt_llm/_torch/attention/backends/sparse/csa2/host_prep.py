# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python wrappers around ``tensorrt_llm.bindings.internal.csa2_host_prep``.

Provides native C++17 host helpers for CSA2 steady-state and context metadata
preparation, attention host-length staging, and unseeded Philox RNG offset
expansion. Every wrapper declines cleanly (returning ``None``, ``0``, or
``False``) when inputs do not match the expected contiguous CPU layout so the
caller can fall back to its Python/NumPy path.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from types import ModuleType
from typing import Protocol

import numpy as np

__all__ = [
    "available",
    "host_lengths",
    "intervals_mapped",
    "logits_block_splits",
    "mirror_uploads",
    "pack_page_table_writes",
    "page_check",
    "rng_offsets",
    "row_changes_tasks",
    "scratch",
]


class _RowRecords(Protocol):
    epoch: np.ndarray
    version: np.ndarray
    live: np.ndarray


class _MirrorBuffer(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...

    def data_ptr(self) -> int: ...

    def stride(self, dim: int) -> int: ...


class _FusedWriteKernel(Protocol):
    FUSED_HEADER_WORDS: int

    def _fused_lanes(self, tables: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...

    def pack_page_table_writes(
        self,
        mirror: _MirrorBuffer,
        tables: np.ndarray,
        tasks: np.ndarray,
        uploads: np.ndarray | None,
        data: np.ndarray | None,
        bad: int,
        *,
        out: Callable[[int], np.ndarray] | None = None,
    ) -> tuple[np.ndarray, tuple[int, int]]: ...


_module: ModuleType | None = None
_available: bool | None = None
_NO_ORDER = np.empty(0, dtype=np.int64)


def _resolve_module() -> ModuleType | None:
    global _module, _available
    if _available is None:
        try:
            from tensorrt_llm.bindings.internal import csa2_host_prep as module
        except ImportError:
            _module = None
            _available = False
        else:
            _module = module
            _available = True
    return _module


def available() -> bool:
    """Return whether the native ``csa2_host_prep`` submodule is available."""
    return _resolve_module() is not None


def logits_block_splits(
    rows: Sequence[int] | np.ndarray,
    positions: Sequence[int] | np.ndarray,
    widths: Sequence[int] | np.ndarray,
    ratio: int,
    num_sms: int,
) -> tuple[int, int] | None:
    """Compute ``(busiest_sm_splits, total_splits)`` for a packed prefill MQA logits launch.

    Returns ``None`` when the caller's NumPy path must decide.
    """
    module = _module if _available else _resolve_module()
    if module is None:
        return None
    try:
        return module.logits_block_splits(rows, positions, widths, ratio, num_sms)
    except (TypeError, OverflowError):
        return None


def intervals_mapped(
    host: np.ndarray,
    host_pools: Sequence[int] | np.ndarray,
    scratch_pools: Sequence[int] | np.ndarray,
    batch_rows: Sequence[int] | np.ndarray,
    row_ids: Sequence[int] | np.ndarray,
    begin: Sequence[int] | np.ndarray,
    counts: Sequence[int] | np.ndarray,
    limit: int,
    bad: int,
    scratch: np.ndarray | None,
) -> bool:
    """Return ``True`` when every page in every interval is mapped across all pools.

    Args:
        host: Contiguous CPU ``int32`` table of shape ``[pools, rows, kv_factor, columns]``.
        host_pools: 1-D integer sequence of host table pool indices to inspect.
        scratch_pools: 1-D integer sequence of compact pool indices matching ``scratch`` axis 0.
        batch_rows: 1-D integer sequence mapping batch row indices to ``host`` axis 1.
        row_ids: 1-D integer sequence of batch row indices for each interval.
        begin: 1-D integer sequence of starting column indices for each interval.
        counts: 1-D integer sequence of column counts for each interval.
        limit: Exclusive valid column bound in ``host``.
        bad: Sentinel page index representing an unmapped page.
        scratch: Optional contiguous CPU ``int32`` array of shape ``[scratch_pools, rows, 2]``
            holding ``[begin, end)`` SWA scratch ranges, or ``None``.
    """
    module = _module if _available else _resolve_module()
    if module is None:
        return False
    try:
        return (
            module.intervals_mapped(
                host,
                host_pools,
                scratch_pools,
                batch_rows,
                row_ids,
                begin,
                counts,
                limit,
                bad,
                scratch,
            )
            == 1
        )
    except (TypeError, OverflowError):
        return False


def page_check(
    starts: Sequence[int] | np.ndarray,
    lengths: Sequence[int] | np.ndarray,
    floors: Sequence[int] | np.ndarray,
    allocated: Sequence[int] | np.ndarray,
    owner_starts: Sequence[int] | np.ndarray,
    owner_ends: Sequence[int] | np.ndarray,
    ratios: np.ndarray,
    group_pools: np.ndarray,
    group_of: np.ndarray,
    batch_rows: Sequence[int] | np.ndarray,
    host: np.ndarray,
    page_count: int,
    block: int,
    bad: int,
) -> int:
    """Return ``1`` when every checked step page is mapped, else ``0`` for Python fallback.

    Args:
        starts: 1-D integer sequence of query write start token positions.
        lengths: 1-D integer sequence of query write lengths.
        floors: 1-D integer sequence of minimum writable SWA token positions.
        allocated: 1-D integer sequence of allocated token capacities per request.
        owner_starts: 1-D integer sequence of compression source start positions.
        owner_ends: 1-D integer sequence of compression source end positions.
        ratios: Contiguous CPU ``int64`` 1-D array of unique compression ratios.
        group_pools: Contiguous CPU ``int64`` 1-D array of host pool indices to check.
        group_of: Contiguous CPU ``int64`` 1-D array mapping each pool entry to its group index.
        batch_rows: 1-D integer sequence of host table row indices for the checked requests.
        host: Contiguous CPU ``int32`` table of shape ``[pools, rows, kv_factor, columns]``.
        page_count: Exclusive valid column bound for page tables.
        block: Tokens per cache block.
        bad: Sentinel page index representing an unmapped page.
    """
    module = _module if _available else _resolve_module()
    if module is None:
        return 0
    try:
        return module.page_check(
            starts,
            lengths,
            floors,
            allocated,
            owner_starts,
            owner_ends,
            ratios,
            group_pools,
            group_of,
            batch_rows,
            host,
            page_count,
            block,
            bad,
        )
    except (TypeError, OverflowError):
        return 0


class _Scratch:
    """Reusable host output buffers owned per cache manager.

    Returned slices are views into these buffers and remain valid until the next
    call to the same helper on the same owner.
    """

    def __init__(self) -> None:
        self.size = 0
        self.data = np.empty(1 << 16, dtype=np.int32)
        self.tasks: dict[Hashable, np.ndarray] = {}
        self.upload_rows = np.empty(0, dtype=np.int64)
        self.refreshed = np.empty(0, dtype=np.int64)
        self.epochs = np.empty(0, dtype=np.int64)
        self.versions = np.empty(0, dtype=np.int64)
        self.live = np.empty(0, dtype=np.int64)
        self.meta = np.empty(0, dtype=np.int32)

    def rows(self, n: int) -> _Scratch:
        if n > self.size:
            self.size = max(n, 2 * self.size, 256)
            self.upload_rows = np.empty(self.size, dtype=np.int64)
            self.refreshed = np.empty(self.size, dtype=np.int64)
            self.epochs = np.empty(self.size, dtype=np.int64)
            self.versions = np.empty(self.size, dtype=np.int64)
            self.live = np.empty(self.size, dtype=np.int64)
            self.meta = np.empty(3 * self.size, dtype=np.int32)
        return self

    def task_buffer(self, key: Hashable, rows: int) -> np.ndarray:
        buffer = self.tasks.get(key)
        if buffer is None or buffer.size < 5 * rows:
            buffer = self.tasks[key] = np.empty(5 * max(rows, 256), dtype=np.int32)
        return buffer


def scratch(owner: object) -> _Scratch:
    """Return the per-owner reusable scratch buffers, creating them on first use."""
    owner_dict = owner.__dict__
    buffers = owner_dict.get("_csa2_host_prep_scratch")
    if buffers is None:
        buffers = _Scratch()
        owner_dict["_csa2_host_prep_scratch"] = buffers
    return buffers


def mirror_uploads(
    owner: object,
    rows: np.ndarray,
    epochs: np.ndarray,
    versions: np.ndarray,
    live: np.ndarray,
    stale: np.ndarray,
    mirror_size: int,
    pools: np.ndarray,
    host: np.ndarray,
) -> (
    tuple[
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    ]
    | None
):
    """Gather stale mirror-row uploads into ``owner``'s scratch buffers.

    Returns ``(upload_rows, data, meta, records)`` or ``None`` when the Python
    fallback must run.
    """
    module = _module if _available else _resolve_module()
    if module is None or not isinstance(rows, np.ndarray) or rows.ndim != 1:
        return None
    n = rows.shape[0]
    buffers = scratch(owner).rows(n)
    while True:
        try:
            k, words = module.mirror_uploads(
                rows,
                epochs,
                versions,
                live,
                stale,
                mirror_size,
                pools,
                host,
                buffers.upload_rows,
                buffers.refreshed,
                buffers.epochs,
                buffers.versions,
                buffers.live,
                buffers.meta,
                buffers.data,
            )
        except (TypeError, OverflowError):
            return None
        if k != -2:
            break
        buffers.data = np.empty(max(words, 2 * buffers.data.size), dtype=np.int32)
    if k < 0:
        return None
    upload_rows = buffers.upload_rows[:n]
    if k == 0:
        return upload_rows, None, None, None
    records = (
        buffers.refreshed[:k],
        buffers.epochs[:k],
        buffers.versions[:k],
        buffers.live[:k],
    )
    return upload_rows, buffers.data[:words], buffers.meta[: 3 * k].reshape(k, 3), records


def row_changes_tasks(
    owner: object,
    key: Hashable,
    records: _RowRecords,
    count: int,
    epochs: np.ndarray,
    versions: np.ndarray,
    live: np.ndarray,
    mirror_rows: np.ndarray,
    upload_rows: np.ndarray,
) -> np.ndarray | None:
    """Build int32 ``[k, 5]`` page-table update tasks into ``owner``'s scratch buffer.

    Returns ``None`` when the Python fallback must run.
    """
    module = _module if _available else _resolve_module()
    if module is None:
        return None
    buffer = scratch(owner).task_buffer(key, records.live.size)
    try:
        k = module.row_changes_tasks(
            records.epoch,
            records.version,
            records.live,
            count,
            epochs,
            versions,
            live,
            mirror_rows,
            upload_rows,
            buffer,
        )
    except (TypeError, OverflowError):
        return None
    if k < 0:
        return None
    return buffer[: 5 * k].reshape(k, 5)


def _is_contiguous(array: np.ndarray, dtype: np.dtype | type, ndim: int) -> bool:
    return (
        isinstance(array, np.ndarray)
        and array.dtype == dtype
        and array.ndim == ndim
        and array.flags.c_contiguous
    )


def pack_page_table_writes(
    kernel: _FusedWriteKernel,
    mirror: _MirrorBuffer,
    tables: np.ndarray,
    tasks: np.ndarray,
    uploads: np.ndarray | None,
    data: np.ndarray | None,
    bad: int,
    out: Callable[[int], np.ndarray] | None,
) -> tuple[np.ndarray, tuple[int, int]] | None:
    """Pack fused page-table write launch descriptors natively, falling back to ``kernel``."""
    task_count, table_count = tasks.shape[0], tables.shape[0]
    upload_count = 0 if uploads is None else uploads.shape[0]
    if (task_count == 0 or table_count == 0) and upload_count == 0:
        return None
    module = _module if _available else _resolve_module()
    if module is None:
        return kernel.pack_page_table_writes(mirror, tables, tasks, uploads, data, bad, out=out)

    order, lanes = (
        kernel._fused_lanes(tables) if table_count else (None, np.zeros((0, 3), dtype=np.int32))
    )
    lane_count = lanes.shape[0]
    header_words = kernel.FUSED_HEADER_WORDS * 2
    tables_at = header_words
    lanes_at = tables_at + tables.size * 2
    tasks_at = lanes_at + lanes.size
    uploads_at = tasks_at + tasks.size
    data_at = uploads_at + (0 if uploads is None else uploads.size)
    words = data_at + (0 if uploads is None or data is None else data.size)
    header = np.array(
        (
            mirror.data_ptr(),
            mirror.stride(0),
            mirror.stride(1),
            task_count,
            table_count,
            upload_count,
            tasks_at * 4,
            tables_at * 4,
            uploads_at * 4,
            data_at * 4,
            bad,
            mirror.shape[0],
            lanes_at * 4,
            lane_count,
            0,
            0,
        ),
        dtype=np.int64,
    )
    uploads_valid = (uploads is None and data is None) or (
        uploads is not None
        and data is not None
        and _is_contiguous(uploads, np.int32, 2)
        and _is_contiguous(data, np.int32, 1)
    )
    if header.size != kernel.FUSED_HEADER_WORDS or not (
        _is_contiguous(tables, np.int64, 2)
        and _is_contiguous(lanes, np.int32, 2)
        and _is_contiguous(tasks, np.int32, 2)
        and uploads_valid
    ):
        return kernel.pack_page_table_writes(mirror, tables, tasks, uploads, data, bad, out=out)

    packed = np.empty(words, dtype=np.int32) if out is None else out(words)
    order_arr = _NO_ORDER if order is None else np.ascontiguousarray(order, dtype=np.int64)
    try:
        ok = module.pack_launch(
            packed,
            header,
            tables,
            order_arr,
            lanes,
            tasks,
            uploads,
            data,
            tables_at,
            lanes_at,
            tasks_at,
            uploads_at,
            data_at,
            words,
        )
    except (TypeError, OverflowError):
        return kernel.pack_page_table_writes(
            mirror, tables, tasks, uploads, data, bad, out=lambda count: packed[:count]
        )
    if not ok:
        return kernel.pack_page_table_writes(mirror, tables, tasks, uploads, data, bad, out=out)
    grid = (max(task_count, upload_count), lane_count + (mirror.shape[0] if upload_count else 0))
    return packed, grid


def host_lengths(
    prompt_lens: Sequence[int] | np.ndarray,
    cached: Sequence[int] | np.ndarray,
    seq_lens_kv: np.ndarray,
    num_contexts: int,
    extra: int,
    out_prompt: np.ndarray,
    out_kv: np.ndarray,
    out_host_kv: np.ndarray,
    out_totals: np.ndarray,
    out_request_types: np.ndarray,
) -> int | None:
    """Populate per-sequence host lengths and return max host KV length, or ``None`` on fallback.

    Args:
        prompt_lens: 1-D integer sequence of prompt lengths (length ``n``).
        cached: 1-D integer sequence of cached token counts per sequence (length ``n``).
        seq_lens_kv: Contiguous CPU ``int32`` 1-D array of current step KV token counts (``[n]``).
        num_contexts: Number of leading context requests (``0 <= num_contexts <= n``).
        extra: Extra reserved KV tokens added only to ``out_host_kv``.
        out_prompt: Contiguous CPU ``int32`` 1-D output buffer (length ``>= n``) for prompt lengths.
        out_kv: Contiguous CPU ``int32`` 1-D output buffer (length ``>= n``) for ``cached + seq_lens_kv``
            without ``extra``.
        out_host_kv: Contiguous CPU ``int32`` 1-D output buffer (length ``>= n``) for
            ``out_kv + extra`` (host reservation lengths).
        out_totals: Contiguous CPU ``int32`` 1-D output buffer (length ``>= 2``) receiving
            ``[sum(out_kv[:num_contexts]), sum(out_kv[num_contexts:n])]``.
        out_request_types: Contiguous CPU ``int32`` 1-D output buffer (length ``>= n``) receiving
            ``0`` for context rows and ``1`` for generation rows.
    """
    module = _module if _available else _resolve_module()
    if module is None:
        return None
    try:
        return module.host_lengths(
            prompt_lens,
            cached,
            seq_lens_kv,
            num_contexts,
            extra,
            out_prompt,
            out_kv,
            out_host_kv,
            out_totals,
            out_request_types,
        )
    except (TypeError, OverflowError):
        return None


def rng_offsets(
    num_tokens: Sequence[int] | np.ndarray,
    mirror: np.ndarray,
    rows: int,
    base: int,
    step: int,
    window: int,
    span: int,
) -> int | None:
    """Populate unseeded Philox offsets into ``mirror`` and return end index, or ``None``."""
    module = _module if _available else _resolve_module()
    if module is None:
        return None
    try:
        return module.rng_offsets(num_tokens, mirror, rows, base, step, window, span)
    except (TypeError, OverflowError):
        return None

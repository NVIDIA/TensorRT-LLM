# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python wrappers around ``tensorrt_llm.bindings.internal.csa2_host_prep``.

Provides native host helpers for CSA2 page-table mapping checks and
attention host-length staging. Every wrapper declines cleanly (returning
``None``, ``0``, or ``False``) when inputs do not match the expected contiguous
CPU layout so the caller can fall back to its Python/NumPy path.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import ModuleType
from typing import Literal

import numpy as np

__all__ = [
    "available",
    "decode_page_changes",
    "host_lengths",
    "intervals_mapped",
    "page_check",
]

_module: ModuleType | None = None
_available: bool | None = None
_IDENTITY_ROWS = np.empty(0, dtype=np.int64)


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


def decode_page_changes(
    current: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    previous: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    rows: slice | np.ndarray,
    block: int,
    window: int,
    max_seq_len: int,
) -> np.ndarray | Literal[False] | None:
    """Classify a steady decode step and return its per-row page-change mask.

    Each snapshot contains int64 starts, capacities and lengths, and uint64
    storage versions, all with shape ``[batch]``. Return False on a discontinuity
    and None when the native path declines. An identity slice keeps the
    existing order. An int64 row map uses -1 for a new request.
    """
    module = _resolve_module() if _available is None else _module
    native = getattr(module, "decode_page_changes", None)
    if native is None:
        return None
    starts, capacities, lengths, versions = current
    old_starts, old_capacities, _, old_versions = previous
    moved = np.empty(starts.size, dtype=np.bool_)
    try:
        status = native(
            starts,
            capacities,
            lengths,
            versions,
            old_starts,
            old_capacities,
            old_versions,
            _IDENTITY_ROWS if isinstance(rows, slice) else rows,
            block,
            window,
            max_seq_len,
            moved,
        )
    except (TypeError, OverflowError):
        return None
    if status == 1:
        return moved
    return False if status == 0 else None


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
    module = _resolve_module() if _available is None else _module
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
    module = _resolve_module() if _available is None else _module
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
    module = _resolve_module() if _available is None else _module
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

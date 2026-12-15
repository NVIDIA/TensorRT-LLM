# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The block-id table a steady MSA decode step keeps from the previous step of the same requests.

``MsaRuntimePolicy.steady_decode_step``: the MSA step metadata keeps, per metadata (one per CUDA graph batch), the
block-id table its last pure-decode prepare() staged, the requests it was built for, copies of the page-index rows it
was built from (``block_id_sources``) and the H2D skip cache's token for the device view it went to
(``h2d_cache.shadow_token``). The next pure-decode step of the same requests then:

* keeps the table when every request's page-index row is unchanged (``block_ids_per_seq_unchanged``), and skips the
  upload and its comparison while the token still holds;
* with ``MsaRuntimePolicy.incremental_block_table``, at a page boundary (or after an eviction, a resume or a rewind)
  updates only the changed columns of a copy of the kept table (``block_id_column_updates``), and stages only those
  columns in the open step-input pack while the token holds;
* rebuilds the table from the KV cache manager (``get_block_ids_per_seq``) in every other case: other requests, another
  manager, a row whose length changed.

Each kept or updated table equals the one ``get_block_ids_per_seq`` would build for the step, and the device view is
written whenever the token does not prove it already holds the previous table. A table handed to a copy is never
modified afterwards (an update writes a new one), so a pending asynchronous copy always reads the values it was given.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch

# How a step's table was obtained.
REBUILT = "rebuilt"
UNCHANGED = "unchanged"
COLUMNS = "columns"

Span = Tuple[int, int, int, np.ndarray]


@dataclass(frozen=True)
class BlockIdStep:
    """One step's block-id table and how it relates to the kept one."""

    # [requests, columns] int32 host table, equal to get_block_ids_per_seq(request_ids).
    table: torch.Tensor
    mode: str
    # COLUMNS: (row, lo, hi, values) per changed row, values == table[row, lo:hi].
    spans: Tuple[Span, ...]
    sources: List[np.ndarray]
    # UNCHANGED / COLUMNS: the skip cache token of the kept table's device view (None: unknown).
    kept_token: Any = None


@dataclass(frozen=True)
class _Kept:
    request_ids: Tuple[int, ...]
    manager: Any
    table: torch.Tensor
    sources: List[np.ndarray]
    token: Any


class SteadyBlockIds:
    """The kept block-id table of one MSA step metadata (see the module docstring).

    Use ``begin`` for the table of a step, upload it with ``upload``, then ``commit``; a step that fails in between
    keeps nothing. ``drop`` forgets the kept table (a step this does not serve).
    """

    def __init__(self, pin: Optional[Callable[[torch.Tensor], torch.Tensor]] = None) -> None:
        self._kept: Optional[_Kept] = None
        self._pending: Optional[Tuple[Tuple[int, ...], Any, BlockIdStep]] = None
        self._pin = pin if pin is not None else (lambda tensor: tensor)
        # Steps per mode, and the block-table columns staged by column updates.
        self.counts = {REBUILT: 0, UNCHANGED: 0, COLUMNS: 0}
        self.columns_staged = 0

    def drop(self) -> None:
        self._kept = None
        self._pending = None

    def begin(self, manager: Any, request_ids: Sequence[int], *, incremental: bool) -> BlockIdStep:
        """The block-id table of a step of ``request_ids`` on ``manager``."""
        ids = tuple(int(request_id) for request_id in request_ids)
        kept, self._kept, self._pending = self._kept, None, None
        step = None
        if kept is not None and kept.request_ids == ids and kept.manager is manager:
            if manager.block_ids_per_seq_unchanged(ids, kept.sources):
                step = BlockIdStep(kept.table, UNCHANGED, (), kept.sources, kept.token)
            elif incremental:
                step = self._column_step(manager, ids, kept)
        if step is None:
            table = manager.get_block_ids_per_seq(list(ids))
            step = BlockIdStep(table, REBUILT, (), manager.block_id_sources(ids))
        self._pending = (ids, manager, step)
        return step

    def _column_step(
        self, manager: Any, ids: Tuple[int, ...], kept: _Kept
    ) -> Optional[BlockIdStep]:
        found = manager.block_id_column_updates(ids, kept.sources)
        old = kept.table.numpy()
        if found is None or old.ndim != 2 or old.shape[0] != len(ids):
            return None
        sources, spans = found
        if any(
            lo < 0 or hi > old.shape[1] or values.shape != (hi - lo,) for _, lo, hi, values in spans
        ):
            return None
        table = old.copy()
        for row, lo, hi, values in spans:
            table[row, lo:hi] = values
        return BlockIdStep(
            self._pin(torch.from_numpy(table)), COLUMNS, tuple(spans), sources, kept.token
        )

    def commit(self, token: Any) -> None:
        """Keep the pending step's table; ``token``: the skip cache token of the device view it went to."""
        if self._pending is None:
            return
        ids, manager, step = self._pending
        self._pending = None
        self._kept = _Kept(ids, manager, step.table, step.sources, token)
        self.counts[step.mode] += 1


class BlockTableWriter:
    """How ``upload`` reaches a device view: the H2D skip cache and step-input pack calls, as callables so the
    bookkeeping can be checked without a device."""

    def __init__(
        self,
        *,
        holds: Callable[[Any, Any], bool],
        copy_if_changed: Callable[[Any, torch.Tensor, bool], bool],
        pack_open: Callable[[], bool],
        pack_copy: Callable[[Any, torch.Tensor], Any],
        note_written: Callable[[Any, torch.Tensor], None],
        token: Callable[[Any], Any],
    ) -> None:
        self.holds = holds
        self.copy_if_changed = copy_if_changed
        self.pack_open = pack_open
        self.pack_copy = pack_copy
        self.note_written = note_written
        self.token = token


def upload(
    tracker: SteadyBlockIds,
    step: BlockIdStep,
    view: Any,
    host: torch.Tensor,
    *,
    pack: bool,
    writer: BlockTableWriter,
) -> bool:
    """Bring the device ``view`` to ``host`` (``step.table`` as staged) and commit the step. True if anything was
    written (as ``copy_h2d_if_changed`` returns).

    ``pack``: the table may land at the step-input pack's flush (nothing reads it on the device before the replay).
    """
    if step.mode == UNCHANGED and writer.holds(view, step.kept_token):
        changed = False
    elif (
        step.mode == COLUMNS and pack and writer.pack_open() and writer.holds(view, step.kept_token)
    ):
        for row, lo, hi, _ in step.spans:
            writer.pack_copy(view[row, lo:hi], host[row, lo:hi])
            tracker.columns_staged += hi - lo
        writer.note_written(view, host)
        changed = True
    else:
        changed = writer.copy_if_changed(view, host, pack)
    tracker.commit(writer.token(view))
    return changed

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which blocks sparse attention selected: the selection source of the least-recently-selected policy.

Where it is counted: in the two-level read state of an attention metadata (``LevelMixBatch.count_selection``,
``attention/backends/sparse/dsa/level_mix.py``), at the one place of each read path that every layer's top-k
selection passes through on its way to attention: ``LevelMixBatch.gather_rows`` for the DSA family (GLM-5.2) and
``Dsv4LevelMixBatch.gather_rows`` / ``defer_rows`` for DeepSeek-V4 (the layers whose compressed rows the indexer
selects). For the generation rows of a step, each selected position adds one to a per-(batch row, block) counter
on the device. The counting is a pair of fixed-shape tensor operations, so a captured CUDA graph replays it; every
graph has a metadata (and a read state) of its own, so the counters of all of a manager's read states are summed
when they are read, as the reader does for its row counts.

A read state counts only while its reader carries a source (``reader.selection_source``): a manager without this
policy allocates nothing and counts nothing.

The read (``selection_counts`` / ``selected_blocks``) copies the counters to the host, which waits for the forward
that was launched last, and zeroes them. A batch row is the position of a request among the generation requests
of its step; when that order changed between two reads the counts of the steps in between cannot be told apart
and are dropped. With the overlap scheduler the forward of the next step may already be launched when the
counters are read, so a read can include that step's selection.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_COUNTS = "_selection_counts"
_SOURCE = "selection_source"


def manager_reports_selection(manager: object) -> bool:
    """Whether the two-level read path of this KV cache manager counts the blocks sparse attention selected.

    True for the DSA family (``DSACacheManagerV2``) and DeepSeek-V4 (``DeepseekV4CacheManager``): their read
    states have the counters this module reads. For the code that decides, while a manager is built, whether the
    least-recently-selected policy can run on it.
    """
    # Imported here: the sparse manager modules import the manager module.
    from ...attention.backends.sparse.deepseek_v4.cache_manager import DeepseekV4CacheManager
    from ...attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2

    return isinstance(manager, (DSACacheManagerV2, DeepseekV4CacheManager))


def selection_source_for(reader: Optional[object]) -> Optional["DsaSelectionSource"]:
    """The selection source over a manager's two-level reader, or None when its read path counts no selection.

    Args:
        reader: What the manager's level-mix runtime attached for its low GPU level: the DSA reader
            (``LevelMixRead``), the DeepSeek-V4 reader (``Dsv4LevelMixRead``), another family's reader, or
            None (no low GPU level).
    """
    if reader is None:
        return None
    from ...attention.backends.sparse.deepseek_v4.level_mix import Dsv4LevelMixRead
    from ...pyexecutor.kv_cache.level_mix_read import LevelMixRead

    return DsaSelectionSource(reader) if isinstance(reader, (LevelMixRead, Dsv4LevelMixRead)) else None


class DsaSelectionSource:
    """``SelectionSource`` over the two-level reader of one KV cache manager (DSA family or DeepSeek-V4)."""

    def __init__(self, reader: object) -> None:
        """
        Args:
            reader: The manager's ``LevelMixRead`` or ``Dsv4LevelMixRead``; its ``batches`` are the read states
                of the manager's attention metadata, one per CUDA graph.
        """
        self._reader = reader
        setattr(reader, _SOURCE, self)
        # A read state that exists already (the manager's runtime creates the source before any metadata, a
        # test may not) gets its counters now, outside any capture.
        for batch in list(getattr(reader, "batches", ())):
            if getattr(batch, _COUNTS, None) is None:
                setattr(batch, _COUNTS, torch.zeros_like(batch.block_table))
        # Request ids of the generation rows of the steps counted since the last read; None once the order
        # changed in between.
        self._rows: Optional[Tuple[int, ...]] = ()
        self.reads = 0
        self.dropped_reads = 0

    def on_generation_step(self, scheduled_batch) -> None:
        """Note the generation rows of the step that just ran."""
        rows = tuple(int(request.py_request_id) for request in scheduled_batch.generation_requests)
        if self._rows == ():
            self._rows = rows
        elif self._rows != rows:
            self._rows = None

    def selection_counts(self, scheduled_batch) -> Dict[int, np.ndarray]:
        """Request id -> per block, how many selected positions fell into it in the steps since the last read.

        One entry per block of the manager's page table (``[max blocks]`` int64). A position is a KV token for
        the DSA family and a compressed row for DeepSeek-V4; every layer and every query row of a request
        counts. Empty when no step was noted since the last read or the order of the rows changed in between.
        """
        rows, self._rows = self._rows, ()
        total = None
        # The counters are created and written inside the forward, which runs in inference mode; the policy
        # reads them from the executor loop, outside it, where such a tensor may not be changed in place.
        with torch.inference_mode():
            for batch in list(self._reader.batches):
                counts = getattr(batch, _COUNTS, None)
                if counts is None:
                    continue
                if rows:
                    part = counts[: len(rows)]
                    total = part.clone() if total is None else total + part
                counts.zero_()
        self.reads += 1
        if rows is None:
            self.dropped_reads += 1
        if not rows or total is None:
            return {}
        total = total.cpu().numpy().astype(np.int64)
        return {request_id: total[row] for row, request_id in enumerate(rows)}

    def selected_blocks(self, scheduled_batch) -> Dict[int, List[int]]:
        """Request id -> blocks that held a selected position in the steps since the last read."""
        return {
            request_id: np.flatnonzero(counts > 0).tolist()
            for request_id, counts in self.selection_counts(scheduled_batch).items()
        }

    def release(self) -> None:
        """Stop counting for this manager's read states."""
        if getattr(self._reader, _SOURCE, None) is self:
            setattr(self._reader, _SOURCE, None)
        for batch in list(getattr(self._reader, "batches", ())):
            if getattr(batch, _COUNTS, None) is not None:
                setattr(batch, _COUNTS, None)

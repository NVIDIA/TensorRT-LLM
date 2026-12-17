# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_IDXQ_FOLD: the index-K decode reader takes the QKV projection itself; the producer runs beside it (exact).

On a pure-decode step whose NVFP4 index-K pages the horizontal producer writes itself (DEP_IDXK_PRODUCER_NVFP4), with
eight queries per request and four index heads, the Q8KV4 decode reader (Q8KV4DecodeIndexerFoldSm100) reads the bf16
projection instead of the producer's index-q: it applies the producer's index-q RMSNorm + RoPE + E4M3 itself and
writes the step's own new index-K rows (the producer's NVFP4 recipe) into a history page it loads when the eight tokens
straddle a page boundary. The horizontal producer then has no consumer before attention, so it launches on a side
stream forked after the reader (the reader is persistent and SM-bound; forked earlier, the producer stretched it) and
runs beside the top-k; attention joins it. Scores, top-k, q, K/V and the index-K pages are bitwise those of producer ->
reader. DEP4 decode ruler (64 rows per rank, 178K contexts): -0.3% step time.
"""

from __future__ import annotations

from ..msa.kernels import nvfp4_index_k as _nik
from . import idxk_nvfp4 as _ik
from . import main_stream as _ms


def install(idxk_producer_nvfp4: bool) -> bool:
    """Switch the fold on (process-wide, before the first forward); returns whether it is on. It needs the producer's
    direct NVFP4 index-K pages (DEP_IDXK_PRODUCER_NVFP4) and installs nothing without them."""
    if not idxk_producer_nvfp4:
        _nik.set_request_split(False)
        return False
    _ik.set_idxq_fold(True)
    # DEP_MAINST prod: the producer on the current stream at the item's widths.
    _ik.set_idxq_fold_stream_hook(lambda rows, side: _ms.stream_for("prod", rows, side))
    on = _ik.idxq_fold()
    # IDX_REQUEST_SPLIT: the fold reader's CTA page ranges from the decode workspace's table (no CTA spans two
    # requests); see nvfp4_index_k.DEP_REQUEST_SPLIT.
    _nik.set_request_split(on)
    return on


def set_join_hook(hook) -> None:
    """Where the layer joins the fold's side stream: ``hook`` = (defer, take) lets the decode call join it (defer(side)
    returns whether it took the join; take() returns the join a call left untaken); None joins before attention."""
    _ik.set_idxq_fold_join(hook)


def status(installed: bool) -> str:
    """The item's state for the rank's engagement line."""
    if installed:
        split = "on" if _nik.request_split_armed() else "off"
        early = f"{_nik.IDX_EARLY_TRIGGER_MIN_ROWS}..{_nik.IDX_EARLY_TRIGGER_MAX_ROWS} rows"
        return (
            f"on (producer on a side stream, joined before attention; IDX_REQUEST_SPLIT {split}; "
            f"IDX_EARLY_TRIGGER {early})"
        )
    return "not installed (needs DEP_IDXK_PRODUCER_NVFP4)"

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``draft_path_sample`` with the walk of a request on one warp (opt-in).

``MUSESPARK_OPEN_DRAFT_WALK_WARP=1`` puts the sampled drafts of the draft head
(``draft_head_sampled``) on ``DraftPathSampleWarp``. The shipped kernel runs, per draft
position, the fused sampler's body on the 16 candidates of a row with a block of 1024
threads. ``_head_sampler/draft_path_sample_warp.cu`` runs the same arithmetic for a row
without a top-k / top-p / min-p filter on one warp: the shuffle-down tree of
``cub::BlockReduce`` for the online softmax, the shipped scan and crossing walk, every
position's Philox uniform drawn up front, and the positions' rows staged in shared memory
once. Tokens, distributions and the ``draft_probs`` scatter are the shipped kernel's bit
for bit.

A request whose row has a filter, a candidate width other than 16, more than 8 positions,
a misaligned buffer or a scaled score that is not finite takes the shipped loop inside the
same kernel. The library is built from the shipped headers on first use, so a job without
the variable never builds it.
"""

from __future__ import annotations

import os

from . import head_sampler
from .draft_path_sample import DraftPathSample

#: Environment variable that puts the sampled drafts on this kernel.
ENV = "MUSESPARK_OPEN_DRAFT_WALK_WARP"


def enabled() -> bool:
    """Whether ``MUSESPARK_OPEN_DRAFT_WALK_WARP`` asks for the warp walk."""
    return os.environ.get(ENV, "").strip().lower() in ("1", "on", "true")


def load_library_agreed(mapping) -> str:
    """The warp library on every rank of ``mapping``'s TP group (collective)."""
    return head_sampler.load_library_agreed(mapping, head_sampler.WARP_SOURCE)


class DraftPathSampleWarp(DraftPathSample):
    """``DraftPathSample`` on the one-warp walk; the contract and the reference are the same."""

    LIBRARY = "musespark_open_draft_walk_warp"

    note = """
    Metadata consumed: none. One launch of the shipped block of a B-row call, the walk of a
    request on one warp. Needs ``draft_path_sample_warp.load_library_agreed``.

    Call site: ``ShardedDraftHeadDFlashWorker._sample_dflash2_block`` under the
    ``draft_head_sampled`` fast path, with ``MUSESPARK_OPEN_DRAFT_WALK_WARP=1``.

    Numerics: bitwise ``DraftPathSample``.

    Not certified: torch.compile.
    """


draft_path_sample_warp = DraftPathSampleWarp()

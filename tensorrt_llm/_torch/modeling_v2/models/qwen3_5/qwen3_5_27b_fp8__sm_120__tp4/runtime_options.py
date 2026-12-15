# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Post-load construction of the objects the opt-in options need.

`build_runtime` runs once, collectively on every TP rank, after the weights are loaded and
before any CUDA graph is captured. Nothing here runs in a forward: the ops it returns are
built, and the forward only launches them. An option that is on but cannot be honored
raises; it is never silently dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch

from .head.reduced_draft_head import ReducedVocabDraftHead, load_draft_vocab
from .ops.comm.host_mailbox_allreduce import HostMailbox
from .ops.gemm.sm120_inproj_ba import BaWorkspace
from .options import Sm120Tp4Options

# in_proj_ba rows per TP4 rank: 12 value heads x (b, a).
BA_OUT_FEATURES = 24


@dataclass
class Sm120Tp4Runtime:
    """The built option objects; a field is None when its option is off."""

    ba_workspace: Optional[BaWorkspace] = None
    host_allreduce: Optional[HostMailbox] = None
    draft_head: Optional[ReducedVocabDraftHead] = None

    def close(self) -> None:
        if self.host_allreduce is not None:
            self.host_allreduce.close()
            self.host_allreduce = None


def build_runtime(
    options: Sm120Tp4Options,
    *,
    mapping,
    hidden_size: int,
    vocab_size: int,
    device: torch.device,
    lm_head_weight: Optional[torch.Tensor],
    speculative: bool,
    broadcast: Callable[[object], object],
    barrier: Callable[[], None],
    all_gather: Optional[Callable[[torch.Tensor], torch.Tensor]],
    allreduce_fallback: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    enable_attention_dp: bool = False,
) -> Sm120Tp4Runtime:
    """Build what `options` asks for.

    ``lm_head_weight`` is this rank's vocab shard ``[vocab/tp, hidden]``; ``broadcast`` and
    ``barrier`` are TP-group collectives over python objects, ``all_gather`` the TP tensor
    all-gather (concatenation on dim 0) the reduced draft head uses at load and in forward;
    ``allreduce_fallback`` is the TP sum the host all-reduce runs above its row limit.
    """
    runtime = Sm120Tp4Runtime()
    if options.ba_kernel:
        runtime.ba_workspace = BaWorkspace(BA_OUT_FEATURES, device)
    if options.host_allreduce:
        runtime.host_allreduce = HostMailbox.create(
            mapping,
            hidden_size,
            options.host_allreduce_max_tokens,
            options.host_allreduce_num_blocks,
            broadcast,
            barrier,
            allreduce_fallback,
            enable_attention_dp=enable_attention_dp,
        )
    if options.draft_vocab_file is not None:
        if not speculative:
            raise ValueError(
                "draft_vocab_file needs MTP or DFlash speculative decoding (no drafter runs)"
            )
        if lm_head_weight is None:
            raise ValueError("draft_vocab_file needs the lm_head weight shard")
        ids = load_draft_vocab(options.draft_vocab_file, vocab_size)
        runtime.draft_head = ReducedVocabDraftHead(
            lm_head_weight,
            ids,
            tp_rank=mapping.tp_rank,
            tp_size=mapping.tp_size,
            vocab_size=vocab_size,
            all_gather=all_gather,
        )
    return runtime

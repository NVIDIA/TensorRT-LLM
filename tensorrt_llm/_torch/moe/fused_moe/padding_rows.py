# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The live-row bound of the next forward on the device, for MoE layers that route padding rows nowhere.

Under attention DP every rank runs the CUDA graph of the fleet's largest batch, so a rank with fewer requests
appends CUDA-graph padding requests, and a rank without requests runs an attention-DP dummy. Their token rows
follow the live rows (``moe_warmup_placement.real_rows_of``) and carry identical inputs, so every padding row on
every rank picks the same experts: at a padded batch of 8 with 5 live requests per rank, ~290 rows land on 8
experts and the ranks that own them pace the step. A model that opts in (``request``) gets, before every forward
outside graph capture, the count of live rows in one int32 on the device (``bound``); its routing gives the rows
at or past it expert -1, which the MoE dispatch drops. The live rows' routes and outputs are unchanged.
"""

from typing import Optional

import torch

_requested = False
_bound: Optional[torch.Tensor] = None


def request() -> None:
    """Keep the device bound up to date from now on (a model calls this at construction)."""
    global _requested
    _requested = True


def active() -> bool:
    return _requested


def bound() -> Optional[torch.Tensor]:
    """int32 [1] on the device: rows of the forward at or past it are padding (-1: none known). ``None``
    until the first forward outside graph capture, so a layer captured before it keeps every row."""
    return _bound


def set_live_rows(requests, draft_len: int) -> None:
    """Write the next forward's live-row count (on the current stream, ordered before the forward)."""
    global _bound
    if not _requested:
        return
    from tensorrt_llm._torch.moe.fused_moe.moe_warmup_placement import real_rows_of

    if _bound is None:
        with torch.inference_mode(False):
            _bound = torch.full(
                (1,),
                -1,
                dtype=torch.int32,
                device=torch.device("cuda", torch.cuda.current_device()),
            )
    _bound.fill_(real_rows_of(requests, draft_len))

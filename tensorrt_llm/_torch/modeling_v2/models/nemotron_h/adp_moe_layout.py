# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-described Ultra ADP4 row layouts using unchanged runtime collectives.

The local padded router/projection/quantization stays unchanged. Only its four
payload prefixes are transported, and expert output is restored to the original
equal-rank layout before the existing reduce-scatter. Engine dummy rows remain
ordinary rows: true zero counts are deliberately outside this helper's scope.
No device values are read to make a dispatch or layout decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm.mapping import Mapping

_MAX_UNPAD_PREFILL_ROWS = 8192


@dataclass(frozen=True)
class AdpMoeLayout:
    """Four positive execution-stage row counts in TP-group rank order."""

    counts: tuple[int, int, int, int]

    def __post_init__(self) -> None:
        if len(self.counts) != 4 or any(
            type(value) is not int or value <= 0 for value in self.counts
        ):
            raise ValueError(
                "Ultra ADP MoE layout requires exactly four positive host integer counts"
            )

    @property
    def max_rows(self) -> int:
        return max(self.counts)

    @property
    def total_rows(self) -> int:
        return sum(self.counts)


def make_adp_moe_layout(counts: Sequence[int], max_num_requests: int) -> AdpMoeLayout | None:
    """Select only large ragged steps, excluding the MTP5 generation envelope.

    Predicates use group-uniform host metadata. Strictly more than25% of
    the original four equal segments must be padding. A generation batch has
    at most six rows per request (target plus up to five MTP draft positions),
    so generation CUDA graphs retain their existing path and tensor shapes.
    This experimental selection is limited to8192 rows per rank; larger
    prefills keep the previously validated padded path.
    """
    if type(max_num_requests) is not int or max_num_requests <= 0:
        raise ValueError("max_num_requests must be a positive host integer")
    if len(counts) != 4:
        raise ValueError("Ultra ADP MoE layout requires exactly four positive host integer counts")
    layout = AdpMoeLayout(tuple(counts))
    if (
        layout.max_rows > _MAX_UNPAD_PREFILL_ROWS
        or layout.max_rows <= 6 * max_num_requests
        or layout.total_rows >= 3 * layout.max_rows
    ):
        return None
    return layout


def gather_compact_moe_payloads(
    payloads: Sequence[torch.Tensor], layout: AdpMoeLayout, mapping: Mapping
) -> list[torch.Tensor]:
    """Gather valid prefixes of padded NVFP4, linear-SF, id and weight tensors.

    Exact runtime ``allgather(...,dim=0,sizes=counts)`` returns rank-ordered
    concatenation with ``sum(counts)`` rows. Uneven sizes use native grouped
    broadcasts; this does not change the downstream reduce-scatter operation.
    """
    if mapping.tp_size != 4 or not mapping.enable_attention_dp:
        raise ValueError(
            "Ultra compact MoE payload transport requires attention DP over four TP-group ranks"
        )
    if len(payloads) != 4:
        raise ValueError("Ultra compact MoE transport requires exactly four payload tensors")
    expected_dtypes = (torch.uint8, torch.uint8, torch.int32, torch.float32)
    device = payloads[0].device
    for payload, dtype in zip(payloads, expected_dtypes, strict=True):
        if payload.ndim != 2 or payload.shape[0] != layout.max_rows or payload.shape[1] <= 0:
            raise ValueError(
                "MoE payloads must be nonempty-column matrices padded to max(counts) rows"
            )
        if payload.dtype != dtype or payload.device != device or not payload.is_cuda:
            raise ValueError(
                "MoE payloads must share one CUDA device and use uint8,uint8,int32,float32 dtypes"
            )
    count = layout.counts[mapping.tp_rank]
    return allgather(
        [payload[:count] for payload in payloads], mapping, dim=0, sizes=list(layout.counts)
    )


def restore_padded_moe_partials(partial: torch.Tensor, layout: AdpMoeLayout) -> torch.Tensor:
    """Restore BF16 expert contributions to the original four equal segments."""
    if partial.ndim != 2 or partial.shape[0] != layout.total_rows or partial.shape[1] <= 0:
        raise ValueError(
            "Compact expert output must have sum(counts) rows and a nonempty hidden dimension"
        )
    if partial.dtype != torch.bfloat16 or not partial.is_cuda:
        raise ValueError("Ultra expert contributions must be BF16 CUDA tensors")
    pieces = partial.split(layout.counts, dim=0)
    return torch.cat(
        [
            F.pad(piece, (0, 0, 0, layout.max_rows - count))
            for piece, count in zip(pieces, layout.counts, strict=True)
        ],
        dim=0,
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Model-owned Lamport exchange for a shared target and draft vocabulary head."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..distributed.ll_exchange import TPGroupExchange
from ..modules.embedding import LMHead
from ..modules.linear import TensorParallelMode

if TYPE_CHECKING:
    from .interface import SpecWorkerBase

_SHARD = 16384
_DRAFT_ROWS = 8
_TARGET_ROWS = _DRAFT_ROWS + 1


class _LogitsGather:
    """Gather FP32 vocabulary columns in rank order on the model's execution stream."""

    def __init__(self, exchange: TPGroupExchange, device: torch.device) -> None:
        self.exchange = exchange
        self.device = device

    def __call__(self, logits: torch.Tensor) -> torch.Tensor | None:
        # The decision is identical on every TP rank and involves no device reads.
        if (
            logits.ndim < 2
            or logits.shape[-1] != _SHARD
            or logits.dtype != torch.float32
            or logits.device != self.device
            or logits.numel() not in (_DRAFT_ROWS * _SHARD, _TARGET_ROWS * _SHARD)
        ):
            return None
        rows = logits.contiguous().view(-1, _SHARD)
        full = self.exchange.allgather(rows)
        return full.view(*logits.shape[:-1], -1)


def bind_tp16_logits_gather(lm_head: LMHead, worker: SpecWorkerBase) -> bool:
    """Bind both logit gathers together at load, keeping NCCL when peer memory is unavailable."""
    if (
        not isinstance(lm_head, LMHead)
        or lm_head.tp_mode != TensorParallelMode.COLUMN
        or lm_head.tp_size != 16
        or not lm_head.gather_output
        or lm_head.gather_output_sizes is not None
        or lm_head.padding_size
        or lm_head.out_features != _SHARD
        or lm_head.output_dtype != torch.float32
        or not lm_head.weight.is_cuda
    ):
        return False

    exchange = TPGroupExchange.create_tp16_allgather(lm_head.mapping, _TARGET_ROWS * _SHARD)
    if exchange is None:
        return False
    # The shared LM head normally produces both gathers. When the worker
    # explicitly requests a shard, it gathers it only before advanced sampling.
    plan = _LogitsGather(exchange, lm_head.weight.device)
    lm_head.logits_gather_op = plan
    worker.enable_draft_logits_gather_op(plan)
    return True

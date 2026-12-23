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

import weakref
from math import prod
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.distributed.ll_exchange import LAMPORT_EMPTY, TPGroupExchange, _PeerBuffers
from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory, TpMnnvlMemory
from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends import AttentionMetadata
    from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM

_RANKS = 16
_SHARD = 16384
_DRAFT_ROWS = 8
_TARGET_ROWS = _DRAFT_ROWS + 1


class _LogitsExchange(TPGroupExchange):
    """Each TP16 worker uses one private channel for both vocabulary gathers."""

    # Four warps poll 16 x 256 words. Up to four programs per SM can reside together on SM103.
    _gather_grid_per_sm = 4


class _ErgoLogitsProcessor(LogitsProcessor):
    """Gather FP32 vocabulary columns of the shared target and draft head in rank order."""

    def __init__(
        self, head: LMHead, exchange: _LogitsExchange, *, allow_context_logits_plan: bool
    ) -> None:
        super().__init__(allow_context_logits_plan=allow_context_logits_plan)
        # The model owns the weights. Do not register a second copy of the head on the processor.
        self._head = weakref.ref(head)
        self.exchange = exchange
        self._device = head.weight.device

    def gather_draft(self, logits: torch.Tensor) -> torch.Tensor | None:
        """The worker can request a shard directly before advanced sampling."""
        if (
            logits.ndim < 2
            or logits.shape[-1] != _SHARD
            or logits.dtype != torch.float32
            or logits.device != self._device
            or logits.numel() not in (_DRAFT_ROWS * _SHARD, _TARGET_ROWS * _SHARD)
        ):
            return None
        return self._gather(logits)

    def _gather(self, logits: torch.Tensor) -> torch.Tensor:
        full = self.exchange.allgather(logits.contiguous().view(-1, _SHARD))
        return full.view(*logits.shape[:-1], -1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: Linear,
        attn_metadata: AttentionMetadata,
        return_context_logits: bool = False,
        *,
        keep_lm_head_dtype: bool = False,
    ) -> torch.Tensor:
        head = self._head()
        if (
            return_context_logits
            and head is not None
            and lm_head is head
            and head.context_logits_workspace is None
            and hidden_states.ndim >= 2
            and prod(hidden_states.shape[:-1]) in (_DRAFT_ROWS, _TARGET_ROWS)
        ):
            return self._gather(head.local_logits(hidden_states))
        return super().forward(
            hidden_states,
            lm_head,
            attn_metadata,
            return_context_logits,
            keep_lm_head_dtype=keep_lm_head_dtype,
        )


def bind_tp16_logits_gather(model: SpecDecOneEngineForCausalLM) -> bool:
    """Bind both logit gathers at load. All ranks retain NCCL if any rank cannot use peer memory."""
    head = model.lm_head
    mapping = head.mapping
    if (
        mapping.tp_size != _RANKS
        or mapping.enable_attention_dp
        or mapping.has_pp()
        or mapping.cp_size != 1
        or not mapping.is_multi_node()
        or mpi_disabled()
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    draft = model.draft_model
    worker = model.spec_worker
    processor = model.logits_processor
    if draft is None or worker is None:
        return False
    comm = TpMnnvlMemory.get_comm(mapping)
    ready = (
        type(processor) is LogitsProcessor
        and draft.logits_processor is processor
        and draft.draft_lm_head is head
        and draft.logit_multiplier == 1.0
        and draft.logit_softcap is None
        and isinstance(head, LMHead)
        and head.tp_mode == TensorParallelMode.COLUMN
        and head.gather_output
        and head.gather_output_sizes is None
        and not head.padding_size
        and head.out_features == _SHARD
        and head.output_dtype == torch.float32
        and head.weight.is_cuda
        and torch.cuda.get_device_capability() == (10, 3)
        and MnnvlMemory.supports_mnnvl()
    )
    if not all(comm.allgather(ready)):
        return False
    # Keep the epoch table private. Another model can issue calls in a different order.
    words = _TARGET_ROWS * _SHARD
    buffers = _PeerBuffers.create_mnnvl(
        mapping, _LogitsExchange.buffer_bytes(_RANKS, words, 1), LAMPORT_EMPTY & 0xFF, comm
    )
    if buffers is None:
        return False
    exchange = None
    try:
        exchange = _LogitsExchange(
            mapping, buffers, _RANKS, words, max_merge_rows=0, num_channels=1
        )
    except (RuntimeError, ValueError) as error:
        logger.warning(f"Logits exchange setup failed: {error}")
    if not all(comm.allgather(exchange is not None)):
        if exchange is not None:
            exchange.close()
        return False
    assert exchange is not None
    owner = _ErgoLogitsProcessor(
        head, exchange, allow_context_logits_plan=processor.allow_context_logits_plan
    )
    model.logits_processor = draft.logits_processor = owner
    worker.enable_draft_logits_gather_op(owner.gather_draft)
    return True

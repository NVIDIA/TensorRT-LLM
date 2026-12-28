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

import os
import weakref
from collections.abc import Callable
from math import prod
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.distributed.ll_exchange import LAMPORT_EMPTY, TPGroupExchange, _PeerBuffers
from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory, TpMnnvlMemory
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modules.embedding import LMHead, _matmul_with_output_dtype
from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.logger import logger

from ..ops.comm.ergo_shard_exchange import (
    HEAD_CHANNELS,
    HEAD_REQUESTS,
    WORLD_REQUESTS,
    WORLDS,
    create_exchange,
    ergo_shard_exchange,
)
from ..ops.gemm.ergo_head_projection import HeadProjection, ergo_head_projection

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends import AttentionMetadata
    from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
    from tensorrt_llm.mapping import Mapping

    from ..ops.comm.ergo_shard_exchange import ShardExchange

_RANKS = 16
_SHARD = 16384
_VOCAB = _RANKS * _SHARD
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


class AttentionDPLogitsProcessor(LogitsProcessor):
    """Project uniform DEP16 or DEP32 decode rows on vocabulary shards. Return every rank its full
    FP32 rows."""

    def __init__(
        self,
        head: LMHead,
        rank: int,
        world: int,
        *,
        allow_context_logits_plan: bool,
        exchange: ShardExchange | None,
        head_plans: dict[tuple[int, int], HeadProjection] | None = None,
    ) -> None:
        super().__init__(allow_context_logits_plan=allow_context_logits_plan)
        self._head = weakref.ref(head)
        self._rank = rank
        self._world = list(range(world))
        first = rank // 4 * 4
        self._tray = list(range(first, first + 4))
        # Peer memory for the row gather and the shard exchange; None keeps NCCL.
        self._exchange = exchange
        # Head kernels of the exchanged projections by (rows, columns); cuBLAS for other shapes.
        self._head_plans = dict(head_plans or {})

    @property
    def uses_peer_memory(self) -> bool:
        """Whether the rows and shards move through peer memory rather than NCCL."""
        return self._exchange is not None

    @property
    def tray_requests(self) -> int:
        """Requests per rank that a projection on the tray's vocabulary quarters takes."""
        return HEAD_REQUESTS

    def _project_shards(
        self,
        hidden_states: torch.Tensor,
        head: LMHead,
        group: list[int],
        width: int,
        beside_exchange: Callable[[], None] | None,
        tray_quarter: bool = False,
    ) -> torch.Tensor:
        """Return this rank's FP32 rows over the whole vocabulary, or with ``tray_quarter`` its
        columns of every member's rows."""
        degree = len(group)
        part = self._rank - group[0]
        columns = head.out_features // degree
        weight = head.weight.narrow(0, part * columns, columns)
        exchange = self._exchange
        if exchange is not None:
            gathered = ergo_shard_exchange(
                exchange, f"head{width}_rows", hidden_states, group[0], degree
            )
            local = ergo_head_projection(self._head_plans, gathered, weight)
            if tray_quarter:
                return local
            if beside_exchange is not None:
                beside_exchange()
            return ergo_shard_exchange(exchange, f"head{width}_cols", local, group[0], degree)
        rows = hidden_states.shape[0]
        local = _matmul_with_output_dtype(
            allgather(hidden_states.contiguous(), None, group), weight, torch.float32
        )
        if beside_exchange is not None:
            beside_exchange()
        # The projection temporaries need not survive the final transpose.
        shards = torch.ops.trtllm.alltoallv_tokens(local, [rows] * degree, group, part)
        return shards.transpose(0, 1).reshape(rows, head.out_features)

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: Linear,
        attn_metadata: AttentionMetadata,
        return_context_logits: bool = False,
        *,
        keep_lm_head_dtype: bool = False,
        beside_exchange: Callable[[], None] | None = None,
        tray_quarter: bool = False,
    ) -> torch.Tensor:
        """``beside_exchange`` is issued between a sharded projection and its exchange, and not
        at all when the call does not shard. ``tray_quarter``: project on the tray at every batch
        and return this rank's FP32 columns of every member's rows (a tray-verified step)."""
        head = self._head()
        n = hidden_states.shape[0]
        # The graph runner agrees on the padded batch and the draft length across all ranks.
        if (
            return_context_logits
            and head is not None
            and lm_head is head
            and attn_metadata is not None
            and attn_metadata.is_cuda_graph
            and not attn_metadata.num_contexts
            and hidden_states.ndim == 2
            and hidden_states.dtype == torch.bfloat16
            and 0 < attn_metadata.num_seqs <= HEAD_REQUESTS
            and n in (attn_metadata.num_seqs * _DRAFT_ROWS, attn_metadata.num_seqs * _TARGET_ROWS)
            and attn_metadata.all_rank_num_tokens is not None
            and len(attn_metadata.all_rank_num_tokens) == len(self._world)
            and all(
                rows == attn_metadata.num_seqs * _TARGET_ROWS
                for rows in attn_metadata.all_rank_num_tokens
            )
        ):
            # Larger batches send more FP32 logits. Keep those transfers on one tray.
            small = attn_metadata.num_seqs <= WORLD_REQUESTS and not tray_quarter
            group = self._world if small else self._tray
            return self._project_shards(
                hidden_states,
                head,
                group,
                n // attn_metadata.num_seqs,
                beside_exchange,
                tray_quarter,
            )
        if tray_quarter:
            raise ValueError(
                "A tray step projects uniform captured attention-DP rows on vocabulary quarters"
            )
        return super().forward(
            hidden_states,
            lm_head,
            attn_metadata,
            return_context_logits,
            keep_lm_head_dtype=keep_lm_head_dtype,
        )


def _tray_head_plans(
    weight: torch.Tensor, mapping: Mapping
) -> dict[tuple[int, int], HeadProjection]:
    """Head kernels of the tray projections of 5-12 requests per rank on every rank, or on none
    (collective). They keep cuBLAS's FP32 bits on these shapes."""
    from cutlass.base_dsl.common import DSLBaseError

    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from .filtered_markov import _COMPILE_ERRORS

    columns = weight.shape[0] // 4
    plans = {}
    try:
        if torch.cuda.get_device_capability(weight.device) == (10, 3):
            for batch in range(WORLD_REQUESTS + 1, HEAD_REQUESTS + 1):
                for width in (_TARGET_ROWS, _DRAFT_ROWS):
                    rows = 4 * width * batch
                    plans[(rows, columns)] = HeadProjection(
                        weight.device, rows, weight.shape[1], columns, get_env_enable_pdl()
                    )
    except (DSLBaseError, *_COMPILE_ERRORS) as exc:
        logger.warning(
            f"DEP{mapping.world_size} tray head projections keep cuBLAS on rank {mapping.rank}: {exc}"
        )
        plans = {}
    if not all(MnnvlMemory.get_comm(mapping).allgather(bool(plans))):
        return {}
    logger.info(
        f"DEP{mapping.world_size} tray head projections of 5-12 requests per rank run the head kernel"
    )
    return plans


def bind_attention_dp_logits(
    model: SpecDecOneEngineForCausalLM,
) -> AttentionDPLogitsProcessor | None:
    """Use the same processor for both DSpark projections on every rank of a DEP16 or DEP32 worker
    and return it. Their rows and shards move through peer memory where every rank can set it up,
    else through NCCL."""
    mapping = model.model_config.mapping
    head, draft, spec = model.lm_head, model.draft_model, model.spec_config
    processor = model.logits_processor
    enabled = (
        not mpi_disabled()
        and not os.environ.get("TRTLLM_FORCE_COMM_METHOD")
        and mapping.world_size == mapping.tp_size in WORLDS
        and mapping.gpus_per_node == 4
        and mapping.enable_attention_dp
        and spec is not None
        and spec.enable_penalty
        and spec.use_rejection_sampling
        and not spec.acceptance_rate_window_size
        and spec.max_draft_len == _DRAFT_ROWS
        and draft is not None
        and draft.logits_processor is processor
        and draft.draft_lm_head is head
        and draft.logit_multiplier == 1.0
        and draft.logit_softcap is None
        and type(processor) is LogitsProcessor
        and isinstance(head, LMHead)
        and head.tp_size == 1
        and head.lora is None
        and head.context_logits_workspace is None
        and head._locality_domain_weight_shards is None
        and head.bias is None
        and head.weight.is_cuda
        and head.weight.is_contiguous()
        and head.weight.shape == (_VOCAB, 8192)
        and head.weight.dtype == torch.bfloat16
        and head.output_dtype == torch.float32
    )
    if not all(MnnvlMemory.get_comm(mapping).allgather(enabled)):
        return None
    assert draft is not None
    exchange = create_exchange(mapping, HEAD_CHANNELS)
    logger.info(
        f"DEP{mapping.world_size} logits shards move through "
        + ("peer memory" if exchange is not None else "NCCL all-to-all")
    )
    bound = AttentionDPLogitsProcessor(
        head,
        mapping.rank,
        mapping.world_size,
        allow_context_logits_plan=processor.allow_context_logits_plan,
        exchange=exchange,
        head_plans=None if exchange is None else _tray_head_plans(head.weight, mapping),
    )
    model.logits_processor = draft.logits_processor = bound
    return bound

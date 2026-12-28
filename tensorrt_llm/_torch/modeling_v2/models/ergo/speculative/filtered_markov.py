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
"""Prepare a slot-indexed ancestral sampler once per DSpark worker."""

from __future__ import annotations

from collections.abc import Callable
from subprocess import CalledProcessError  # nosec B404 - exception type only
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.models.ergo.comm_timeout import CommTimeout
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import GREEDY_TEMPERATURE_THRESHOLD
from tensorrt_llm._torch.speculative.interface import _RNG_SLOT_SPAN
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.logger import logger

from . import DEP16_MAX_BATCH
from .linear_block_verify import draft_rng_offsets, zero_padding_rows_inplace

if TYPE_CHECKING:
    from tensorrt_llm._torch.distributed.ll_exchange import _PeerBuffers
    from tensorrt_llm._torch.speculative.interface import SpecMetadata
    from tensorrt_llm.mapping import Mapping

_VOCAB = 262144
_DIM = 256
_STEPS = 8
_TP = 16
_TIMEOUT = CommTimeout("ErgoFilteredMarkov", 20)
_TRITON_ERRORS = getattr(getattr(triton, "runtime", None), "errors", None)
_COMPILE_ERRORS = (
    ImportError,
    OSError,
    RuntimeError,
    ValueError,
    MemoryError,
    CalledProcessError,
    getattr(_TRITON_ERRORS, "TritonError", RuntimeError),
)


@triton.jit(do_not_specialize_on_alignment=["token"])
def _gather_anchor(token, weight, out, vocab: tl.constexpr, width: tl.constexpr):
    request = tl.program_id(0)
    index = tl.load(token + request).to(tl.int64)
    valid = (index >= 0) & (index < vocab)
    columns = tl.arange(0, width)
    row = tl.where(valid, index, 0)
    values = tl.load(weight + row * width + columns)
    tl.store(out + request * width + columns, tl.where(valid, values, tl.zeros_like(values)))


def _anchor_embedding(previous: torch.Tensor, w1: torch.Tensor) -> torch.Tensor:
    rows = previous.numel()
    anchor = w1.new_empty((rows, _DIM))
    _gather_anchor[(rows,)](previous, w1, anchor, _VOCAB, _DIM, num_warps=1)
    return anchor


def first_bias(
    previous: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The first draft position's anchors and their BF16 Markov logit bias, as ``sample`` makes them."""
    anchor = _anchor_embedding(previous, w1)
    return anchor, torch.nn.functional.linear(anchor, w2)


def _warmup_markov_inputs(w1: torch.Tensor) -> None:
    """Compile each input specialization before the TEP16 ranks start polling one another."""
    slot = torch.ones(1, dtype=torch.int64, device=w1.device)
    if draft_rng_offsets(slot, 0, 1, _STEPS, _STEPS + 1, _RNG_SLOT_SPAN) is None:
        raise ValueError("Cannot prepare Markov random offsets")
    # Verification and drafting share the padding op with different token counts.
    logits = torch.empty((_STEPS + 1, _VOCAB), dtype=torch.float32, device=w1.device)
    for rows in (_STEPS, _STEPS + 1):
        if zero_padding_rows_inplace(logits[:rows], slot, 1, rows) is None:
            raise ValueError("Cannot prepare Markov padding")
    _anchor_embedding(slot, w1)
    _anchor_embedding(slot.int(), w1)


def _supported_weights(w1: torch.Tensor, w2: torch.Tensor) -> bool:
    return w1.device == w2.device and all(
        t.is_cuda
        and t.dtype == torch.bfloat16
        and t.shape == (_VOCAB, _DIM)
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
        for t in (w1, w2)
    )


class FilteredMarkovSampler:
    """Sample eight-token draft blocks with shared BF16 Markov tables.

    A worker owns this plan and orders its calls on the decode stream. The distributed
    launch projects a vocabulary shard on each rank. Without peer buffers each rank
    computes the full projection with cuBLAS and runs one cluster per request at each position.
    """

    def __init__(
        self,
        device: torch.device,
        pdl: bool,
        buffers: _PeerBuffers | None = None,
        rank: int = 0,
        *,
        max_rows: int = 1,
    ) -> None:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute

        from .filtered_markov_kernel import FilteredMarkovKernel

        self.device = device
        self.pdl = pdl
        self.distributed = buffers is not None
        if not 1 <= max_rows <= (1 if self.distributed else DEP16_MAX_BATCH):
            raise ValueError("Unsupported batch limit for the Markov sampler")
        self.max_rows = max_rows
        self.buffers = buffers
        self.start = rank * (_VOCAB // _TP)
        self.control = torch.tensor([1, 0, 0, 0], dtype=torch.int32, device=device)
        self.flag = torch.zeros(1, dtype=torch.int64, device=device)
        self.peers = torch.tensor(
            buffers.peer_ptrs if buffers is not None else [], dtype=torch.int64, device=device
        )
        kernel = FilteredMarkovKernel(
            self.distributed, pdl, GREEDY_TEMPERATURE_THRESHOLD, split_neutral=max_rows > 1
        )
        self._launch: Callable = cute.compile(
            kernel,
            *([cutlass.Int64(0)] * 18),
            *([cutlass.Int32(0)] * 4),
            cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
        )

    @classmethod
    def prepare(
        cls, mapping: Mapping, w1: torch.Tensor, w2: torch.Tensor
    ) -> FilteredMarkovSampler | None:
        """Agree on the layout, transport and compiled launch across the TP group at load."""
        from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
        from tensorrt_llm._torch.distributed.ll_exchange import _PeerBuffers
        from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory, TpMnnvlMemory
        from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

        tp8 = (
            mapping.tp_size == 8
            and not mapping.enable_attention_dp
            and mapping.tp_group_shares_requests
        )
        # DEP32 ranks sample their own requests with the replicated projection, as DEP16's do.
        dep32 = mapping.tp_size == 32 and mapping.enable_attention_dp
        if mapping.world_size != mapping.tp_size or not (tp8 or dep32 or mapping.tp_size == _TP):
            return None
        replicated = tp8 or mapping.enable_attention_dp
        comm = TpMnnvlMemory.get_comm(mapping)
        vote = None
        try:
            usable = (
                IS_CUTLASS_DSL_AVAILABLE
                and not (replicated and torch.are_deterministic_algorithms_enabled())
                and _supported_weights(w1, w2)
                and torch.cuda.get_device_capability(w1.device) == (10, 3)
            )
            capable = (
                usable
                # The sharded bias kernel requires 16 ranks serving the same requests.
                and not replicated
                and not mpi_disabled()
                and mapping.is_multi_node()
                and MnnvlMemory.supports_mnnvl()
                and torch.cuda.get_device_properties(w1.device).multi_processor_count >= 64
            )
            if usable:
                with torch.cuda.device(w1.device):
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "Prepare the ancestral sampler before CUDA graph capture"
                        )
                    try:
                        from cutlass.base_dsl.common import DSLBaseError

                        # Both implementations use these inputs. Decline both on failure
                        # before any peer allocation or rank starts polling.
                        if capable:
                            _warmup_markov_inputs(w1)
                    except _COMPILE_ERRORS as exc:
                        logger.warning(
                            f"Cannot prepare Markov sampling on rank {mapping.tp_rank}: {exc}"
                        )
                        usable = capable = False
            vote = (mapping.tp_rank, usable, capable, get_env_enable_pdl())
        finally:
            ranks = comm.allgather(vote)
        if None in ranks:
            raise RuntimeError("Unexpected error preparing the Markov sampler on a peer")
        if [r[0] for r in ranks] != list(range(mapping.tp_size)) or not all(r[1] for r in ranks):
            return None

        pdl = all(r[3] for r in ranks)

        def compile_plan(buffers: _PeerBuffers | None) -> FilteredMarkovSampler | None:
            # Every rank must use the same sampler, including after a local compile failure.
            compiled = None
            plan = None
            try:
                if buffers is not None:
                    _TIMEOUT.register()
                plan = cls(
                    w1.device,
                    pdl,
                    buffers,
                    mapping.tp_rank if buffers else 0,
                    max_rows=10 if tp8 else (DEP16_MAX_BATCH if replicated else 1),
                )
                compiled = True
            except (DSLBaseError, *_COMPILE_ERRORS) as exc:
                compiled = False
                logger.warning(
                    f"Cannot prepare the Markov sampler on rank {mapping.tp_rank}: {exc}"
                )
            finally:
                # A known failure allows a collective fallback. Unexpected errors abort all ranks.
                results = comm.allgather(compiled)
            if None in results:
                raise RuntimeError("Unexpected error compiling the Markov sampler on a peer")
            return plan if all(results) else None

        with torch.cuda.device(w1.device):
            if all(r[2] for r in ranks):
                # Two epochs of eight BF16 projection rows. Every peer word starts empty.
                buffers = _PeerBuffers.create_mnnvl(mapping, 2 * _STEPS * _VOCAB * 2, 0xFF, comm)
                valid = (
                    buffers is not None
                    and len(set(buffers.peer_ptrs)) == _TP
                    and buffers.peer_ptrs[mapping.tp_rank] == buffers.local_ptr
                )
                if all(comm.allgather(valid)):
                    plan = compile_plan(buffers)
                    if plan is not None:
                        return plan
                if buffers is not None:
                    buffers.close()
                    buffers = None
            logger.info("Using the replicated Markov projection for ancestral sampling")
            return compile_plan(None)

    def _decline_layout(self, operand: str) -> None:
        # A local fallback would leave the other ranks waiting for this rank's bias shard.
        if self.distributed:
            raise RuntimeError(f"Incompatible TP16 Markov sampler {operand} layout")

    def sample(
        self,
        logits: torch.Tensor,
        previous: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        metadata: SpecMetadata,
        params: tuple[torch.Tensor | None, ...],
        first: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | None:
        """Read each request's filters and store each conditional proposal in its live slot.

        The caller owns the private FP32 draft logits after vocabulary gather. Only padding
        can be overwritten. All rank-local addresses are read again for each graph capture.
        ``first`` is ``first_bias(previous, w1, w2)``, made earlier by the caller.
        """
        # The decode window is common to all ranks. Local addresses and strides are not.
        if logits.ndim != 3 or logits.shape[1:] != (_STEPS, _VOCAB):
            return None
        rows = logits.shape[0]
        if not 1 <= rows <= self.max_rows:
            return None
        slots, out = metadata.batch_slot_ids, metadata.draft_probs
        if (
            slots is None
            or out is None
            or out.ndim != 3
            or metadata.dummy_slot_row <= 0
            or out.shape[0] <= metadata.dummy_slot_row
            or out.shape[1:] != (_STEPS, _VOCAB)
            or not _supported_weights(w1, w2)
            or previous.numel() != rows
            or logits.dtype != torch.float32
            or previous.dtype not in (torch.int32, torch.int64)
            or metadata.request_seeds is None
            or metadata.request_offsets is None
        ):
            return self._decline_layout("proposal or weight")
        slots = slots[:rows]
        seeds = metadata.request_seeds[:rows]
        filters = tuple(p for p in params if p is not None)
        if (
            len(filters) != 4
            or not all(
                p.device == self.device
                and p.dtype == dtype
                and p.numel() == rows
                and p.is_contiguous()
                for p, dtype in zip(
                    filters, (torch.float32, torch.int32, torch.float32, torch.float32), strict=True
                )
            )
            or not all(
                x.device == self.device and x.is_contiguous()
                for x in (logits, previous, w1, w2, out, slots, seeds, metadata.request_offsets)
            )
            or seeds.shape != (rows,)
            or slots.shape != (rows,)
            or seeds.dtype != torch.int64
            or out.dtype != torch.float32
            or out.data_ptr() % 16
            or logits.data_ptr() % 16
        ):
            return self._decline_layout("input or output")
        offsets = draft_rng_offsets(
            metadata.request_offsets, 0, rows, _STEPS, metadata.rng_draft_slot(0), _RNG_SLOT_SPAN
        )
        if (
            offsets is None
            or zero_padding_rows_inplace(
                logits.view(rows * _STEPS, _VOCAB), slots, metadata.dummy_slot_row, _STEPS
            )
            is None
        ):
            return self._decline_layout("offset or padding")
        import cuda.bindings.driver as cuda
        import cutlass

        if first is None or self.distributed:
            anchor, bias = _anchor_embedding(previous, w1), None
        else:
            anchor, bias = first
        tokens = logits.new_empty((rows, _STEPS), dtype=torch.int32)
        i64, i32 = cutlass.Int64, cutlass.Int32
        stream = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        args = (
            i64(w1.data_ptr()),
            i64(self.peers.data_ptr()),
            i64(self.buffers.local_ptr if self.buffers is not None else 0),
            i64(self.control.data_ptr()),
            i64(self.flag.data_ptr()),
            *(i64(t.data_ptr()) for t in filters),
            i64(seeds.data_ptr()),
            i64(offsets.data_ptr()),
            i64(slots.data_ptr()),
            i64(out.data_ptr()),
            i64(tokens.data_ptr()),
            i64(_TIMEOUT.timeout_ns),
            i32(self.start),
        )
        if self.distributed:
            self._launch(
                i64(logits.data_ptr()),
                i64(w2[self.start :].data_ptr()),
                i64(anchor.data_ptr()),
                *args,
                i32(0),
                i32(out.size(0)),
                i32(1),
                stream,
            )
        else:
            embeddings = w1.new_empty((2, rows, _DIM))
            for step in range(_STEPS):
                if step or bias is None:
                    bias = torch.nn.functional.linear(anchor, w2)
                anchor = embeddings[step % 2]
                self._launch(
                    i64(logits.data_ptr()),
                    i64(bias.data_ptr()),
                    i64(anchor.data_ptr()),
                    *args,
                    i32(step),
                    # Padding rows can share a scratch slot. Only live slots have a unique writer.
                    i32(metadata.dummy_slot_row if rows > 1 else out.size(0)),
                    i32(rows),
                    stream,
                )
        return tokens

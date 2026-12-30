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
"""Verify and draft temperature-only TP8 blocks on each rank's LM-head columns, exchanging
8-byte epoch-tagged packets through peer memory instead of gathering FP32 logits."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import triton

from tensorrt_llm._torch.modeling_v2.models.ergo.comm_timeout import CommTimeout
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import GREEDY_TEMPERATURE_THRESHOLD
from tensorrt_llm._torch.speculative import logit_edits
from tensorrt_llm._torch.speculative.interface import _RNG_SLOT_SPAN
from tensorrt_llm.logger import logger

from . import sharded_verify as K
from .filtered_markov import _COMPILE_ERRORS, _gather_anchor
from .linear_block_verify import (
    VERIFICATION_FP_OPTIONS,
    draft_rng_offsets,
    zero_padding_rows_inplace,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.speculative.interface import SpecMetadata
    from tensorrt_llm.mapping import Mapping

RANKS = 8
VOCAB = 262144
SHARD = VOCAB // RANKS
DEPTH = 8
WIDTH = 256
TILES = SHARD // 1024
# Largest worker batch capacity the exchange is sized for; larger workers keep the replicated chain.
MAX_ROWS = 16
_TIMEOUT = CommTimeout("ErgoShardedSampling", 20)
_COMPILED: dict[tuple, Callable] = {}


def _regions(cap: int) -> tuple[dict[str, int], int]:
    """Packet offset of each exchange region (two halves each) and the total."""
    from .sharded_markov_kernel import ROW_PACKETS

    sizes = {
        "markov": DEPTH * cap * ROW_PACKETS,
        "stats": cap * K.STATS_PACKETS,
        "masses": cap * K.MASS_PACKETS,
        "emission": cap * K.EMIT_PACKETS,
    }
    offsets, total = {}, 0
    for name, size in sizes.items():
        offsets[name] = total
        total += 2 * size
    return offsets, total


def packet_bytes(cap: int) -> int:
    return 8 * _regions(cap)[1]


class ShardedSampling:
    """Exchange memory, scratch and compiled launches of one rank's sharded chain. A rank writes
    only its own proposal columns; ``gather_proposals`` completes them for a replicated verifier."""

    vocab = VOCAB

    def __init__(
        self,
        rank: int,
        peers: list[int],
        device: torch.device,
        w1: torch.Tensor,
        w2: torch.Tensor,
        *,
        max_rows: int,
        pdl: bool,
        keepalive: object = None,
    ) -> None:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute

        from .sharded_markov_kernel import ShardedDrawKernel, ShardedProbsKernel

        self.rank = rank
        self.device = device
        self.max_rows = max_rows
        self.pdl = pdl
        self._keepalive = keepalive
        self.w1 = w1
        self.w2_shard = w2[rank * SHARD : (rank + 1) * SHARD]
        self.peers = torch.tensor(peers, dtype=torch.int64, device=device)
        self.local = peers[rank]
        self.regions, _ = _regions(max_rows)
        # The exchange epoch: each verification opens the next one in [0, 2^31); the 0xFF fill's tag -1 never matches.
        self.ctl = torch.tensor([1, 0, 0, 0], dtype=torch.int32, device=device)
        rows = 9 * max_rows
        f32 = dict(dtype=torch.float32, device=device)
        i32 = dict(dtype=torch.int32, device=device)
        self.edited = torch.empty((rows, SHARD), **f32)
        self.peaks = torch.empty((rows, SHARD // K.EDIT_TILE), **f32)
        self.probs = torch.empty((rows, SHARD), **f32)
        self.masses = torch.empty((max_rows, TILES * RANKS, 8), **f32)
        self.invalid = torch.empty((max_rows, TILES * RANKS, 8), **i32)
        self.count = torch.empty((max_rows,), **i32)
        self.selected = torch.empty((max_rows,), **f32)
        self.use_residual = torch.empty((max_rows,), **i32)
        # Every position's Markov bias: the proposal launch reads them all after the draws.
        self.bias = torch.empty((DEPTH, max_rows, SHARD), dtype=torch.bfloat16, device=device)
        self.anchor = torch.empty((2, max_rows, WIDTH), dtype=torch.bfloat16, device=device)
        self.tokens = torch.empty((max_rows, DEPTH), **i32)
        # Per position and row: the largest score's bits and its index, from the draw.
        self.stats = torch.empty((DEPTH, max_rows, 2), **i32)
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        key = (pdl, max_rows, device.index)
        for name, kernel_type, words in (
            ("draw", ShardedDrawKernel, 14),
            ("probs", ShardedProbsKernel, 11),
        ):
            if (name, *key) not in _COMPILED:
                kernel = kernel_type(pdl, GREEDY_TEMPERATURE_THRESHOLD, max_rows)
                _COMPILED[(name, *key)] = cute.compile(
                    kernel, *([cutlass.Int64(0)] * words), *([cutlass.Int32(0)] * 3), stream
                )
        self._draw: Callable = _COMPILED[("draw", *key)]
        self._probs: Callable = _COMPILED[("probs", *key)]
        self.compile_kernels()

    @classmethod
    def create(
        cls, mapping: Mapping, w1: torch.Tensor, w2: torch.Tensor, max_rows: int, eligible: bool
    ) -> ShardedSampling | None:
        """Collective over the TP8 group: a vote on ``eligible``, peer memory and compilation."""
        from tensorrt_llm._torch.distributed.ll_exchange import _PeerBuffers
        from tensorrt_llm._torch.distributed.mnnvl_memory import TpMnnvlMemory
        from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

        comm = TpMnnvlMemory.get_comm(mapping)
        votes = comm.allgather((eligible and 1 <= max_rows <= MAX_ROWS, get_env_enable_pdl()))
        if not all(ok for ok, _ in votes):
            return None
        pdl = all(enabled for _, enabled in votes)
        # Eligible ranks run the CuTe DSL Markov sampler already.
        from cutlass.base_dsl.common import DSLBaseError
        from cutlass.utils import HardwareInfo

        from .sharded_markov_kernel import CTAS, DRAW_CTAS, PROBS_CTAS_PER_SM

        buffers = _PeerBuffers.create(mapping, packet_bytes(max_rows), fill=0xFF)
        if buffers is None:
            return None
        plan, compiled = None, None
        try:
            _TIMEOUT.register()
            # A row's draw clusters wait on its clusters on the other ranks; one CTA per SM always fits.
            # If each GPU holds more than (RANKS - 1) / RANKS of the rows, draws finish in any order.
            info = HardwareInfo(w1.device.index)
            resident = info.get_max_active_clusters(DRAW_CTAS)
            # The proposal launch's CTAS CTAs per row and position all fit at once.
            proposals = PROBS_CTAS_PER_SM * info.get_max_active_clusters(1)
            if RANKS * resident > (RANKS - 1) * max_rows and proposals >= CTAS * max_rows * DEPTH:
                plan = cls(
                    mapping.tp_rank,
                    buffers.peer_ptrs,
                    w1.device,
                    w1,
                    w2,
                    max_rows=max_rows,
                    pdl=pdl,
                    keepalive=buffers,
                )
                compiled = True
            else:
                compiled = False
                logger.warning(
                    f"Ergo sharded sampling on rank {mapping.tp_rank}: drafts of {max_rows} rows "
                    f"could stall with {resident} draw clusters or {proposals} proposal CTAs "
                    "resident on a GPU; sampling unsharded"
                )
        except (DSLBaseError, *_COMPILE_ERRORS) as exc:
            compiled = False
            logger.warning(
                f"Cannot prepare the sharded sampling chain on rank {mapping.tp_rank}: {exc}"
            )
        finally:
            # A known failure keeps the replicated chain on every rank; another one stops them all.
            results = comm.allgather(compiled)
        if None in results:
            raise RuntimeError("Unexpected error preparing the sharded sampling chain on a peer")
        return plan if all(results) else None

    def _verify_launches(
        self,
        batch: int,
        logits: torch.Tensor,
        tokens: torch.Tensor,
        slots: torch.Tensor,
        temperatures: torch.Tensor,
        proposals: torch.Tensor,
        lengths: torch.Tensor | None,
        dummy: int,
        penalty,
        edits,
        seed: torch.Tensor,
        offset: torch.Tensor,
        accepted: torch.Tensor,
    ) -> list[tuple]:
        """(kernel, grid, args, options) of every exchange kernel of one verification."""
        rows = 9 * batch
        options = dict(launch_pdl=self.pdl, **VERIFICATION_FP_OPTIONS)
        timeout = _TIMEOUT.timeout_ns
        has_lengths = lengths is not None
        lens = lengths if has_lengths else tokens
        common = dict(CAP=self.max_rows, PDL=self.pdl, num_warps=4)
        shard = dict(NCOL=SHARD, VOCAB=VOCAB, RANKS=RANKS, HAS_LENGTHS=has_lengths)
        return [
            (
                K._shard_edit_rows,
                (rows, SHARD // K.EDIT_TILE),
                (
                    logits,
                    self.edited,
                    slots,
                    tokens,
                    penalty.counts,
                    penalty.prompt_mask,
                    penalty.repetition,
                    penalty.presence,
                    penalty.frequency,
                    penalty.active.view(torch.uint8),
                    edits.bias_ids,
                    edits.bias_values,
                    edits.ban_tokens,
                    edits.ban_valid.view(torch.uint8),
                    edits.ban_prefixes,
                    edits.tail,
                    edits.shift_rows.view(torch.uint8),
                    self.peaks,
                    self.rank * SHARD,
                    penalty.dummy_row + 1,
                    self.ctl,
                ),
                dict(
                    VOCAB=VOCAB,
                    NCOL=SHARD,
                    DRAFT=8,
                    BIASES=logit_edits.MAX_BIAS_TOKENS,
                    RULES=logit_edits.MAX_BAD_WORDS,
                    TAIL=logit_edits._TAIL_LEN,
                    HISTORY=triton.next_power_of_2(logit_edits._TAIL_LEN),
                    TILE=K.EDIT_TILE,
                    PDL=self.pdl,
                    num_warps=16,
                    enable_fp_fusion=True,
                    launch_pdl=self.pdl,
                ),
            ),
            (
                K._shard_stats,
                (rows,),
                (
                    self.edited,
                    self.peaks,
                    temperatures,
                    slots,
                    self.probs,
                    self.peers,
                    self.ctl,
                    self.regions["stats"],
                    self.rank,
                    timeout,
                    dummy,
                    GREEDY_TEMPERATURE_THRESHOLD,
                ),
                dict(
                    NTILES=SHARD // K.EDIT_TILE,
                    NCOL=SHARD,
                    THREADS=K.THREADS,
                    RANKS=RANKS,
                    # Eight warps (two of the 512 lanes per thread) keep more loads in flight.
                    **{**common, "num_warps": 8},
                    **options,
                ),
            ),
            (
                K._shard_masses,
                (TILES, batch),
                (
                    self.probs,
                    proposals,
                    tokens,
                    slots,
                    lens,
                    proposals.shape[0],
                    self.peers,
                    self.ctl,
                    self.regions["masses"],
                    self.rank,
                    timeout,
                ),
                dict(**shard, **common, **options),
            ),
            (
                K._shard_decision,
                (1, batch),
                (
                    self.masses,
                    self.invalid,
                    self.peers,
                    self.ctl,
                    self.regions["masses"],
                    self.rank,
                    timeout,
                    seed,
                    offset,
                    self.count,
                    self.selected,
                    self.use_residual,
                ),
                dict(**common, **options),
            ),
            (
                K._shard_emission_draw,
                (TILES, batch),
                (
                    self.probs,
                    proposals,
                    tokens,
                    slots,
                    lens,
                    proposals.shape[0],
                    self.count,
                    self.selected,
                    self.use_residual,
                    seed,
                    offset,
                    self.peers,
                    self.ctl,
                    self.regions["emission"],
                    self.rank,
                ),
                dict(**shard, **common, **options, TILES=TILES),
            ),
            (
                K._emission_place,
                (batch,),
                (
                    tokens,
                    self.count,
                    accepted,
                    self.peers,
                    self.ctl,
                    self.regions["emission"],
                    self.rank,
                    timeout,
                ),
                dict(VOCAB=VOCAB, RANKS=RANKS, TILES=TILES, **common, launch_pdl=self.pdl),
            ),
        ]

    def compile_kernels(self) -> None:
        """Compile and load every exchange kernel before any launch can wait on a peer. ValueError if a
        kernel that waits within its own launch cannot hold its whole grid on the GPU."""
        from types import SimpleNamespace

        import cuda.bindings.driver as cuda

        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=self.device)

        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        waiting = {
            id(K._shard_stats): 9 * self.max_rows,
            id(K._shard_masses): TILES * self.max_rows,
        }

        def check_resident(kernel, compiled) -> None:
            need = waiting.get(id(kernel))
            if need is None:
                return
            status, per_sm = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                cuda.CUfunction(compiled.function),
                32 * compiled.metadata.num_warps,
                compiled.metadata.shared,
            )
            if status != cuda.CUresult.CUDA_SUCCESS or per_sm * sms < need:
                raise ValueError(
                    f"{kernel.fn.__name__}: a GPU holds {per_sm * sms} of {need} programs at once"
                )

        i32, i64, f32, u8 = torch.int32, torch.int64, torch.float32, torch.uint8
        rules, tail, biases = (
            logit_edits.MAX_BAD_WORDS,
            logit_edits._TAIL_LEN,
            logit_edits.MAX_BIAS_TOKENS,
        )
        penalty = SimpleNamespace(
            dummy_row=1,
            counts=zeros((2, VOCAB), i32),
            prompt_mask=zeros((2, VOCAB // 32), i32),
            repetition=zeros((2,), f32),
            presence=zeros((2,), f32),
            frequency=zeros((2,), f32),
            active=zeros((2,), u8),
        )
        edits = SimpleNamespace(
            bias_ids=zeros((2, biases), i64),
            bias_values=zeros((2, biases), f32),
            ban_tokens=zeros((2, rules), i64),
            ban_valid=zeros((2, rules), u8),
            ban_prefixes=zeros((2, rules, tail), i32),
            tail=zeros((2, tail), i32),
            shift_rows=zeros((2, 1), u8),
        )
        for has_lengths in (True, False):
            launches = self._verify_launches(
                1,
                zeros((9, SHARD), f32),
                zeros((1, 8), i32),
                zeros((1,), i64),
                zeros((9,), f32),
                zeros((2, 8, VOCAB // RANKS), f32),
                zeros((1,), i32) if has_lengths else None,
                1,
                penalty,
                edits,
                zeros((1,), i64),
                zeros((1,), i64),
                zeros((1, 9), i32),
            )
            for kernel, grid, args, options in launches:
                compiled = kernel.warmup(*args, grid=grid, **options)
                compiled._init_handles()
                check_resident(kernel, compiled)

    def verify(
        self,
        logits: torch.Tensor,
        tokens: torch.Tensor,
        metadata: SpecMetadata,
        seed: torch.Tensor,
        offset: torch.Tensor,
        after_exchange: Callable[[], None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Accepted tokens [batch, 9] and counts [batch] from this rank's target columns.
        ``after_exchange`` runs once the last kernel that waits on peers is launched."""
        batch = tokens.shape[0]
        rows = 9 * batch
        if not 1 <= batch <= self.max_rows or logits.shape != (rows, SHARD):
            raise ValueError("Unexpected sharded verification layout")
        tokens = tokens.to(torch.int32).contiguous()
        accepted = tokens.new_empty((batch, 9))
        launches = self._verify_launches(
            batch,
            logits.contiguous(),
            tokens,
            metadata.batch_slot_ids[:batch],
            metadata.temperatures[:rows],
            metadata.draft_probs,
            metadata.draft_prob_lens,
            metadata.dummy_slot_row,
            metadata.penalty_state,
            metadata.logit_edit_state,
            seed,
            offset,
            accepted,
        )
        for kernel, grid, args, options in launches:
            kernel[grid](*args, **options)
        if after_exchange is not None:
            after_exchange()
        return accepted, self.count[:batch].clone()

    def first_position(self, previous: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The first draft position's anchors and Markov bias on this rank's columns, from the
        previous tokens alone."""
        rows = previous.shape[0]
        if not 1 <= rows <= self.max_rows:
            raise ValueError("Unexpected sharded draft layout")
        anchor, bias = self.anchor[0, :rows], self.bias[0, :rows]
        _gather_anchor[(rows,)](previous, self.w1, anchor, VOCAB, WIDTH, num_warps=1)
        torch.mm(anchor, self.w2_shard.t(), out=bias)
        return anchor, bias

    def draft(
        self,
        logits: torch.Tensor,
        previous: torch.Tensor,
        metadata: SpecMetadata,
        temperatures: torch.Tensor,
        first: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Draw eight Markov positions from this rank's draft columns; int32 tokens [batch, 8].
        ``first`` is ``first_position(previous)`` when the caller made it already."""
        rows = logits.shape[0]
        if not 1 <= rows <= self.max_rows or logits.shape[1:] != (DEPTH, SHARD):
            raise ValueError("Unexpected sharded draft layout")
        import cuda.bindings.driver as cuda
        import cutlass

        out = metadata.draft_probs
        slots = metadata.batch_slot_ids[:rows]
        seeds = metadata.request_seeds[:rows]
        logits = logits.contiguous()
        zero_padding_rows_inplace(
            logits.view(rows * DEPTH, SHARD), slots, metadata.dummy_slot_row, DEPTH
        )
        offsets = draft_rng_offsets(
            metadata.request_offsets, 0, rows, DEPTH, metadata.rng_draft_slot(0), _RNG_SLOT_SPAN
        )
        if first is None or first[1].shape[0] != rows:
            self.first_position(previous)
        i64, i32 = cutlass.Int64, cutlass.Int32
        stream = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        capacity = metadata.dummy_slot_row if rows > 1 else out.size(0)
        region = i64(8 * self.regions["markov"])
        for step in range(DEPTH):
            # first_position wrote the bias of position 0.
            bias = self.bias[step, :rows]
            if step:
                torch.mm(self.anchor[step % 2, :rows], self.w2_shard.t(), out=bias)
            self._draw(
                i64(logits.data_ptr()),
                i64(bias.data_ptr()),
                i64(self.w1.data_ptr()),
                i64(self.anchor[(step + 1) % 2].data_ptr()),
                i64(self.peers.data_ptr()),
                i64(self.local),
                i64(self.ctl.data_ptr()),
                i64(temperatures.data_ptr()),
                i64(seeds.data_ptr()),
                i64(offsets.data_ptr()),
                i64(self.tokens.data_ptr()),
                i64(self.stats.data_ptr()),
                i64(_TIMEOUT.timeout_ns),
                region,
                i32(self.rank),
                i32(step),
                i32(rows),
                stream,
            )
        self._probs(
            i64(logits.data_ptr()),
            i64(self.bias.data_ptr()),
            i64(self.peers.data_ptr()),
            i64(self.local),
            i64(self.ctl.data_ptr()),
            i64(temperatures.data_ptr()),
            i64(slots.data_ptr()),
            i64(out.data_ptr()),
            i64(self.stats.data_ptr()),
            i64(_TIMEOUT.timeout_ns),
            region,
            i32(self.rank),
            i32(capacity),
            i32(rows),
            stream,
        )
        return self.tokens[:rows]

    def gather_proposals(
        self, metadata: SpecMetadata, first: int, end: int, mapping: Mapping
    ) -> None:
        """Give every rank all columns of batch rows [first, end) (after sharded drafting)."""
        from tensorrt_llm._torch.distributed.ops import allgather

        probs = metadata.draft_probs
        slots = metadata.batch_slot_ids[first:end]
        rows, depth = end - first, probs.shape[1]
        col0 = self.rank * SHARD
        mine = probs[slots, :, col0 : col0 + SHARD].contiguous()
        every = allgather(mine, mapping, dim=0)
        every = every.view(RANKS, rows, depth, SHARD).permute(1, 2, 0, 3)
        probs[slots, :, :VOCAB] = every.reshape(rows, depth, VOCAB)

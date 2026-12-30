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
"""Greedy and temperature-only target sampling from vocabulary-sharded logits, without gathering
them.

A column-parallel LM head leaves each tensor-parallel rank with the logits of one vocabulary
slice. Each rank reduces its slice to one ``(value, global index)`` candidate per row and the
ranks exchange those instead of the logits; the tokens equal ``torch.argmax`` of the gathered
logits (largest value, ties to the smallest index, the first NaN wins). A temperature-only row
takes the argmax of ``logits / T + G`` (Gumbel-max, an exact draw from ``softmax(logits / T)``)
with i.i.d. Gumbel noise ``G`` keyed by the row's Philox seed and RNG offset and by the global
vocabulary index, so every rank perturbs its columns as the full vocabulary would be.

One launch per call: programs ``(row, chunk)`` write the winner of their chunk; the last program
to finish reduces them per row, stores one 8-byte entry per row into this rank's column of every
rank's exchange slot (:class:`~tensorrt_llm._torch.distributed.peer_buffers.PeerBuffers`), waits
for the entries of all ranks and writes the tokens; ``sample_head``'s GEMV does the same in its last
CTA without storing the logits. An entry holds the value bits, the global index and the launch
counter as a tag; every rank launches the same samplers in the same order,
so the tags agree, and a reader takes only entries of the current launch. Three slots rotate and
each launch zeroes (tag 0) the slot of the launch before.

A launch zeroes only the entries the previous launch of its slot wrote; the Triton exchange uses relaxed
system-scope stores and, on the SM100 family with PDL, launches as a programmatic dependent."""

from __future__ import annotations

import functools
from typing import Optional, Sequence

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ..kernels.blackwell.utils import TRTLLM_ENABLE_PDL
from ..modules.fla.op import gdc_wait_with_memory_clobber
from ..pyexecutor.sampler.ops.vanilla import GREEDY_TEMPERATURE_THRESHOLD

# Rows per launch; sizes the exchange buffer.
MAX_ROWS = 256
_BLOCK = 2048
_NUM_SLOTS = 3
_NUM_WARPS = 8
# Rows of sample_head: the GEMV holds them in one MMA N tile.
HEAD_MAX_ROWS = 8
# Weight rows per tile of the sample_head GEMV, and its largest hidden size (activations in registers).
_HEAD_TILE_ROWS = 16
_HEAD_MAX_K = 5120
_NO_INDEX = 2147483647
# Entry: low word the value bits; high word (launch tag << 18) | global index. Tags run
# 1 .. _TAG_MOD (a multiple of the slot count) and wrap; an index of _INDEX_MASK is no candidate.
_INDEX_BITS = tl.constexpr(18)
_INDEX_MASK = tl.constexpr((1 << 18) - 1)
_TAG_MOD = tl.constexpr((1 << 14) - 1)
_MAX_VOCAB = (1 << 18) - 1


# The exchanges that logged their first launch (once per process).
_PARTIAL_CLEAR_LOGGED: set = set()


def _note_partial_clear(path: str, rank: int, nranks: int) -> None:
    """The engagement line of the partial-clear exchange on ``path``, once per process."""
    if path not in _PARTIAL_CLEAR_LOGGED:
        _PARTIAL_CLEAR_LOGGED.add(path)
        logger.info(
            f"DSpark sharded sampler: the {path} exchange (TP{nranks} rank {rank}) clears only the "
            "previous launch's rows"
            + ("; relaxed-store pushes, PDL launch" if path == "Triton argmax" else "")
        )


@triton.jit
def prefer_argmax(a, a_index, b, b_index):
    """``torch.argmax`` order: NaN first, then the larger value, ties to the smaller index."""
    a_nan = a != a
    b_nan = b != b
    prefer_a = (a_nan & ~b_nan) | (a_nan & b_nan & (a_index < b_index))
    prefer_a = prefer_a | (~a_nan & ~b_nan & ((a > b) | ((a == b) & (a_index < b_index))))
    return tl.where(prefer_a, a, b), tl.where(prefer_a, a_index, b_index)


@triton.jit
def _gumbel_scores(x, vocab_ids, row, temp_ptr, seed_ptr, offset_ptr, greedy_threshold):
    """``x / T + G`` for a sampled row, ``G`` keyed by the row's seed and RNG offset and by each
    global vocabulary index; a greedy row keeps ``x``."""
    temperature = tl.load(temp_ptr + row)
    if temperature > greedy_threshold:
        offset = tl.load(offset_ptr + row).to(tl.uint64)
        zero = tl.zeros(vocab_ids.shape, dtype=tl.uint32)
        bits, _, _, _ = tl.philox(
            tl.load(seed_ptr + row),
            vocab_ids.to(tl.uint32),
            zero + (offset & 0xFFFFFFFF).to(tl.uint32),
            zero + (offset >> 32).to(tl.uint32),
            zero,
        )
        # u = (2k + 1) / 2**24 for 23 random bits k lies strictly inside (0, 1) and u - 1 is
        # exact, so -log(u) = -log1p(u - 1) keeps its precision where u nears 1 (the winners).
        u_minus_1 = (2 * (bits >> 9).to(tl.int32) + 1 - (1 << 24)).to(tl.float32) * (
            1.0 / (1 << 24)
        )
        gumbel = -libdevice.log(-libdevice.log1p(u_minus_1))
        # Correctly rounded: a shard scores each entry as the full vocabulary does.
        scores = libdevice.add_rn(libdevice.div_rn(x, temperature), gumbel)
    else:
        scores = x
    return scores


@triton.jit
def _exchange_tokens(
    part_val_ptr,
    part_idx_ptr,
    state_ptr,
    peers_ptr,
    out_ptr,
    rows,
    num_chunks,
    rank,
    NRANKS: tl.constexpr,
    MAX_ROWS: tl.constexpr,
    ROWS_PAD: tl.constexpr,
    CHUNKS_PAD: tl.constexpr,
    NO_INDEX: tl.constexpr,
):
    """Each row's best candidate of ``[rows, num_chunks]`` goes to every rank's exchange slot (relaxed stores); the
    tokens are the argmax over the ranks' entries. Zeroes only the rows the slot's previous launch wrote."""
    r = tl.arange(0, ROWS_PAD)
    live = r < rows
    c = tl.arange(0, CHUNKS_PAD)
    part_mask = live[:, None] & (c[None, :] < num_chunks)
    part_off = r[:, None] * num_chunks + c[None, :]
    pv = tl.load(part_val_ptr + part_off, mask=part_mask, other=float("-inf"), volatile=True)
    pi = tl.load(part_idx_ptr + part_off, mask=part_mask, other=NO_INDEX, volatile=True)
    cand_val, cand_idx = tl.reduce((pv, pi), 1, prefer_argmax)
    index_field = tl.where(cand_idx == NO_INDEX, _INDEX_MASK, cand_idx).to(tl.uint32).to(tl.uint64)
    value_bits = cand_val.to(tl.uint32, bitcast=True).to(tl.uint64)

    tag = tl.load(state_ptr + 1)
    tag_bits = tag.to(tl.uint64)
    entry = (((tag_bits << _INDEX_BITS) | index_field) << 32 | value_bits).to(
        tl.int64, bitcast=True
    )
    slot = (tag % 3) * (NRANKS * MAX_ROWS)
    # One store per (destination rank, row): [NRANKS, ROWS_PAD] holds an element per thread.
    src = tl.arange(0, NRANKS)
    entry_mask = (src[:, None] < NRANKS) & live[None, :]
    dst_u64 = tl.load(peers_ptr + src).to(tl.uint64)
    dst_addrs = dst_u64[:, None] + ((slot + rank * MAX_ROWS + r)[None, :]).to(tl.uint64) * 8
    _ = tl.inline_asm_elementwise(
        asm="{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\t"
        "@p st.relaxed.sys.global.b64 [$1], $2;\n\tmov.u32 $0, 0;\n\t}",
        constraints="=r,l,l,r",
        args=[
            dst_addrs,
            tl.broadcast_to(entry[None, :], [NRANKS, ROWS_PAD]),
            entry_mask.to(tl.int32),
        ],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    mine = tl.load(peers_ptr + rank).to(tl.uint64).to(tl.pointer_type(tl.int64))
    previous_slot = (tag + 2) % 3
    previous = previous_slot * (NRANKS * MAX_ROWS)
    # The previous launch of that slot wrote rows [0, prev_rows) of every source rank.
    prev_rows = tl.load(state_ptr + 2 + previous_slot)
    if prev_rows <= ROWS_PAD:
        clear_mask = (src[:, None] < NRANKS) & (r[None, :] < prev_rows)
        tl.store(
            mine + previous + src[:, None] * MAX_ROWS + r[None, :],
            tl.zeros([NRANKS, ROWS_PAD], dtype=tl.int64),
            mask=clear_mask,
        )
    else:
        words = tl.arange(0, NRANKS * MAX_ROWS)
        tl.store(mine + previous + words, tl.zeros([NRANKS * MAX_ROWS], dtype=tl.int64))
    tl.store(state_ptr + 2 + tag % 3, rows)

    entry_off = slot + src[:, None] * MAX_ROWS + r[None, :]
    want = tag.to(tl.int64)
    got = tl.load(mine + entry_off, mask=entry_mask, other=0, volatile=True)
    pending = ((got >> (32 + _INDEX_BITS)) & _TAG_MOD) != want
    waiting = tl.sum((pending & entry_mask).to(tl.int32))
    while waiting > 0:
        got = tl.load(mine + entry_off, mask=entry_mask, other=0, volatile=True)
        pending = ((got >> (32 + _INDEX_BITS)) & _TAG_MOD) != want
        waiting = tl.sum((pending & entry_mask).to(tl.int32))
    # Every awaited entry is final: one more load, so all copies of an entry reduce the same bits.
    tl.debug_barrier()
    got = tl.load(mine + entry_off, mask=entry_mask, other=0, volatile=True)
    vals = tl.where(entry_mask, got.to(tl.int32).to(tl.float32, bitcast=True), float("-inf"))
    ids = tl.where(entry_mask, ((got >> 32) & _INDEX_MASK).to(tl.int32), _INDEX_MASK)
    _, token = tl.reduce((vals, ids), 0, prefer_argmax)
    tl.store(out_ptr + r, token.to(out_ptr.dtype.element_ty), mask=live)
    tl.store(state_ptr + 1, tag % _TAG_MOD + 1)
    tl.store(state_ptr, 0)


# One binary for every rank of the group.
@triton.jit(do_not_specialize=["rank", "vocab_offset", "local_vocab", "num_chunks"])
def _sharded_argmax_kernel(
    logits_ptr,
    stride_row,
    temp_ptr,
    seed_ptr,
    offset_ptr,
    part_val_ptr,
    part_idx_ptr,
    state_ptr,
    peers_ptr,
    out_ptr,
    rows,
    local_vocab,
    vocab_offset,
    num_chunks,
    rank,
    greedy_threshold,
    NRANKS: tl.constexpr,
    MAX_ROWS: tl.constexpr,
    ROWS_PAD: tl.constexpr,
    CHUNKS_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    NO_INDEX: tl.constexpr,
    TEMPERATURE: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """``state_ptr``: int32 (arrival ticket, launch tag, each slot's last rows); ``peers_ptr``: every rank's exchange
    buffer (3 slots of ``NRANKS x MAX_ROWS`` int64). ``PDL``: nothing is touched before the wait."""
    if PDL:
        gdc_wait_with_memory_clobber()
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    cols = chunk * BLOCK + tl.arange(0, BLOCK)
    in_vocab = cols < local_vocab
    x = tl.load(
        logits_ptr + row.to(tl.int64) * stride_row + cols, mask=in_vocab, other=float("-inf")
    ).to(tl.float32)
    if TEMPERATURE:
        x = _gumbel_scores(
            x, cols + vocab_offset, row, temp_ptr, seed_ptr, offset_ptr, greedy_threshold
        )
    best, idx = tl.reduce(
        (tl.where(in_vocab, x, float("-inf")), tl.where(in_vocab, cols + vocab_offset, NO_INDEX)),
        0,
        prefer_argmax,
    )
    tl.store(part_val_ptr + row * num_chunks + chunk, best)
    tl.store(part_idx_ptr + row * num_chunks + chunk, idx)
    # The last program to arrive sees every partial (acquire) and runs the exchange.
    ticket = tl.atomic_add(state_ptr, 1, sem="acq_rel", scope="gpu")
    if ticket == rows * num_chunks - 1:
        _exchange_tokens(
            part_val_ptr, part_idx_ptr, state_ptr, peers_ptr, out_ptr, rows, num_chunks, rank,
            NRANKS, MAX_ROWS, ROWS_PAD, CHUNKS_PAD, NO_INDEX,
        )  # fmt: skip


class VocabShardedSampler:
    """Greedy and temperature-only target tokens from a column-parallel LM head's logit shards.

    Owns the exchange buffers of one tensor-parallel group; every rank of the group calls
    :meth:`sample` the same number of times in the same order.
    """

    def __init__(
        self,
        rank: int,
        nranks: int,
        peer_ptrs: Sequence[int],
        local_vocab: int,
        vocab_size: int,
        keepalive: object = None,
    ):
        if nranks & (nranks - 1) or len(peer_ptrs) != nranks or not 0 <= rank < nranks:
            raise ValueError(f"unsupported exchange group: rank {rank} of {nranks}")
        if vocab_size > _MAX_VOCAB:
            raise ValueError(f"vocab_size={vocab_size} exceeds the exchange index field")
        self.rank = rank
        self.nranks = nranks
        self.local_vocab = local_vocab
        self.vocab_offset = rank * local_vocab
        # The last shard of a padded head ends at the real vocabulary.
        self.valid_vocab = min(local_vocab, vocab_size - self.vocab_offset)
        if self.valid_vocab <= 0:
            raise ValueError(f"rank {rank} holds no vocabulary entries")
        self.num_chunks = triton.cdiv(self.valid_vocab, _BLOCK)
        # Sized by the shard width, not its valid part, so every rank runs the same binary.
        self._chunks_pad = triton.next_power_of_2(triton.cdiv(local_vocab, _BLOCK))
        device = torch.device("cuda", torch.cuda.current_device())
        self._peers = torch.tensor(list(peer_ptrs), dtype=torch.int64, device=device)
        # on the SM100 family with PDL, the Triton exchange launches as a programmatic dependent
        self._pdl = is_sm_100f() and TRTLLM_ENABLE_PDL
        # (arrival ticket, launch tag, rows of the last launch of slot 0, 1, 2)
        self._state = torch.tensor([0, 1, 0, 0, 0], dtype=torch.int32, device=device)
        self._part_val = torch.empty(MAX_ROWS * self.num_chunks, dtype=torch.float32, device=device)
        self._part_idx = torch.empty(MAX_ROWS * self.num_chunks, dtype=torch.int32, device=device)
        # sample_head: one candidate per (row, CTA); the parameters of a greedy call are unread.
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        self._head_ctas = min(sms, triton.cdiv(self.valid_vocab, _HEAD_TILE_ROWS))
        self._head_part_val = torch.empty(
            (HEAD_MAX_ROWS, self._head_ctas), dtype=torch.float32, device=device
        )
        self._head_part_idx = torch.empty(
            (HEAD_MAX_ROWS, self._head_ctas), dtype=torch.int32, device=device
        )
        self._head_unread = (
            torch.ones(HEAD_MAX_ROWS, dtype=torch.float32, device=device),
            torch.zeros(HEAD_MAX_ROWS, dtype=torch.int64, device=device),
        )
        # sample_head loads the head rows L2 evict-first (set at build time; the same tokens).
        self.head_evict_first = False
        # The peer allocation and its mappings live as long as the sampler.
        self._keepalive = keepalive

    @staticmethod
    def buffer_bytes(nranks: int) -> int:
        """Bytes of one rank's exchange buffer."""
        return _NUM_SLOTS * nranks * MAX_ROWS * 8

    @classmethod
    def create(
        cls, mapping: Mapping, local_vocab: int, vocab_size: int
    ) -> Optional["VocabShardedSampler"]:
        """The sampler of ``mapping``'s TP group, or None where the exchange is unsupported.

        Collective over the TP group: every rank calls it at the same point.
        """
        from ..distributed.peer_buffers import PeerBuffers

        if (
            mapping.tp_size not in (2, 4, 8)
            or mapping.enable_attention_dp
            or mapping.has_pp()
            or mapping.has_cp()
            or vocab_size > _MAX_VOCAB
        ):
            return None
        buffers = PeerBuffers.create(mapping, cls.buffer_bytes(mapping.tp_size))
        if buffers is None:
            return None
        return cls(
            mapping.tp_rank,
            mapping.tp_size,
            buffers.peer_ptrs,
            local_vocab,
            vocab_size,
            keepalive=buffers,
        )

    def sample(
        self,
        logits: torch.Tensor,
        temperatures: Optional[torch.Tensor] = None,
        seeds: Optional[torch.Tensor] = None,
        offsets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Int64 tokens of every row of the gathered logits, from this rank's ``[rows, >=
        valid_vocab]`` shard; every rank of the group calls it with the same ``rows``.

        Rows take the argmax, or with per-row FP32 ``temperatures`` and int64 Philox ``seeds`` /
        ``offsets``, rows above the greedy threshold draw from ``softmax(logits / T)``.
        """
        rows = logits.shape[0]
        if not 0 < rows <= MAX_ROWS or logits.shape[1] < self.valid_vocab or logits.stride(1) != 1:
            raise ValueError(f"unsupported shard logits {tuple(logits.shape)}")
        sampled = temperatures is not None
        if sampled and (seeds is None or offsets is None):
            raise ValueError("temperature sampling needs each row's seed and offset")
        out = torch.empty((rows,), dtype=torch.int64, device=logits.device)
        _note_partial_clear("Triton argmax", self.rank, self.nranks)
        _sharded_argmax_kernel[(rows, self.num_chunks)](
            logits,
            logits.stride(0),
            # Unread without temperatures.
            temperatures if sampled else self._state,
            seeds if sampled else self._state,
            offsets if sampled else self._state,
            self._part_val,
            self._part_idx,
            self._state,
            self._peers,
            out,
            rows,
            self.valid_vocab,
            self.vocab_offset,
            self.num_chunks,
            self.rank,
            GREEDY_TEMPERATURE_THRESHOLD,
            NRANKS=self.nranks,
            MAX_ROWS=MAX_ROWS,
            # At least one exchange entry per thread: no thread holds a copy of another's.
            ROWS_PAD=max(triton.next_power_of_2(rows), 32 * _NUM_WARPS // self.nranks),
            CHUNKS_PAD=self._chunks_pad,
            BLOCK=_BLOCK,
            NO_INDEX=_NO_INDEX,
            TEMPERATURE=sampled,
            PDL=self._pdl,
            num_warps=_NUM_WARPS,
            launch_pdl=self._pdl,
        )
        return out

    def supports_head(self, weight: torch.Tensor, rows: int) -> bool:
        """Whether :meth:`sample_head` takes ``rows`` rows through this rank's head ``weight``."""
        return (
            head_gemv_available()
            and 0 < rows <= HEAD_MAX_ROWS
            and weight.dtype == torch.bfloat16
            and weight.dim() == 2
            and weight.shape[0] >= self.valid_vocab
            and weight.shape[1] <= _HEAD_MAX_K
            and weight.shape[1] % 256 == 0
            and weight.is_contiguous()
        )

    def sample_head(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        temperatures: Optional[torch.Tensor] = None,
        seeds: Optional[torch.Tensor] = None,
        offsets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """:meth:`sample` of the BF16 logits ``x @ weight.T`` (this rank's head) without storing them: each CTA's best
        ``(score, global index)`` per row, and the last CTA runs the exchange."""
        import cuda.bindings.driver as cuda
        import cutlass

        from ..cute_dsl_utils import graph_safe_cute_tensor

        rows, k = x.shape
        if (
            not self.supports_head(weight, rows)
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
        ):
            raise ValueError(f"unsupported head {tuple(weight.shape)} for rows {tuple(x.shape)}")
        if weight.shape[1] != k:
            raise ValueError(f"rows {tuple(x.shape)} do not match the head {tuple(weight.shape)}")
        sampled = temperatures is not None
        if sampled and (seeds is None or offsets is None):
            raise ValueError("temperature sampling needs each row's seed and offset")
        if not sampled:
            temperatures, seeds = self._head_unread[0][:rows], self._head_unread[1][:rows]
            offsets = seeds
        out = torch.empty((rows,), dtype=torch.int64, device=x.device)
        _note_partial_clear("BF16 head GEMV (sample_head)", self.rank, self.nranks)
        gemv = _compiled_head_gemv(
            rows, weight.shape[0], k, self._head_ctas, sampled, self.nranks, self.head_evict_first
        )
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        gemv(
            *(
                graph_safe_cute_tensor(t)
                for t in (
                    x,
                    weight,
                    temperatures,
                    seeds,
                    offsets,
                    self._head_part_val[:rows],
                    self._head_part_idx[:rows],
                )
            ),
            cutlass.Int32(self.valid_vocab),
            cutlass.Int32(self.vocab_offset),
            stream,
            graph_safe_cute_tensor(self._peers),
            graph_safe_cute_tensor(self._state),
            graph_safe_cute_tensor(out),
            cutlass.Int32(self.rank),
        )
        return out


@functools.lru_cache(maxsize=None)
def head_gemv_available() -> bool:
    """Whether :meth:`VocabShardedSampler.sample_head` can serve on this device: SM107 with the CuTe DSL."""
    from tensorrt_llm._utils import get_sm_version

    from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    return IS_CUTLASS_DSL_AVAILABLE and get_sm_version() == 107


@functools.lru_cache(maxsize=None)
def _compiled_head_gemv(
    rows: int,
    weight_rows: int,
    k: int,
    num_ctas: int,
    sampled: bool,
    exchange_ranks: int,
    evict_first: bool,
):
    """The :class:`BF16HeadSampleGemvKernel` of one call shape with the sampler's exchange, compiled once.
    ``evict_first``: L2 evict-first head rows."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from ..cute_dsl_utils import graph_safe_cute_tensor
    from ..kernels.blackwell.bf16_head_sample_gemv import BF16HeadSampleGemvKernel

    # K per shared-memory slot: the largest that divides K (a multiple of the warps' 256).
    chunk_k = next(c for c in (1280, 1024, 768, 512, 256) if k % c == 0)
    kernel = BF16HeadSampleGemvKernel(
        num_rows=rows,
        k_extent=k,
        num_ctas=num_ctas,
        chunk_k=chunk_k,
        sampled=sampled,
        greedy_threshold=GREEDY_TEMPERATURE_THRESHOLD,
        exchange_ranks=exchange_ranks,
        exchange_rows=MAX_ROWS,
        evict_first=evict_first,
    )
    dev = torch.device("cuda", torch.cuda.current_device())
    args = (
        torch.empty((rows, k), dtype=torch.bfloat16, device=dev),
        torch.empty((weight_rows, k), dtype=torch.bfloat16, device=dev),
        torch.empty((rows,), dtype=torch.float32, device=dev),
        torch.empty((rows,), dtype=torch.int64, device=dev),
        torch.empty((rows,), dtype=torch.int64, device=dev),
        torch.empty((rows, num_ctas), dtype=torch.float32, device=dev),
        torch.empty((rows, num_ctas), dtype=torch.int32, device=dev),
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        kernel,
        *(graph_safe_cute_tensor(t) for t in args),
        cutlass.Int32(0),
        cutlass.Int32(0),
        stream,
        graph_safe_cute_tensor(torch.empty((exchange_ranks,), dtype=torch.int64, device=dev)),
        graph_safe_cute_tensor(torch.empty((5,), dtype=torch.int32, device=dev)),
        graph_safe_cute_tensor(torch.empty((rows,), dtype=torch.int64, device=dev)),
        cutlass.Int32(0),
    )


__all__ = ["VocabShardedSampler", "head_gemv_available", "prefer_argmax"]

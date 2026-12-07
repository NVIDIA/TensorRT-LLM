# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The LM heads' row all-gather and column all-to-all over the attention-DP group as Lamport-word exchanges.

The target head (``vocab_parallel_head.py``) and the draft head (``vocab_parallel_draft_head.py``) move every 4-byte
word as an 8-byte ``(epoch, word)`` LL packet, so each rank receives twice the payload. On DEP32 these exchanges are
bound by the bytes each rank receives (c2 nsys capture: target-head row gather 20.3 / 39.6 us and column all-to-all
23.3 / 34.5 us at b2 / b4, linear in the payload, ~450 GB/s of packets per rank). Here a word travels as itself: every
receive slot holds the empty sentinel 0xFFFFFFFF until written; a reader polls its tile until no word is the sentinel,
takes it and empties it again (``ll_exchange``'s Lamport protocol: ``_ll_word`` / ``_ll_poll``). A payload word equal to
the sentinel can only be a pair of BF16 NaNs (or an FP32 NaN) and travels as another NaN; any finite data moves bit for
bit.

Each block of words has its own epoch (a device counter the program that owns the block advances once per launch);
its parity picks one of two slot halves, so a rank's launch ``e + 2`` writes a half only after every rank emptied it in
launch ``e`` (the same argument as ``LowLatencyAllGather``: a rank starts ``e + 2`` only after receiving every rank's
``e + 1`` words, which each rank sent after finishing ``e``). Every rank issues the same calls with the same shapes; the
grid stays within one wave; the kernels never release their dependents early.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.distributed.ll_exchange import _ll_poll, _ll_word, _PeerBuffers
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

_BLOCK = 256
_EMPTY = 0xFF  # fill byte of an empty receive word (0xFFFFFFFF)


@triton.jit
def _peer_i32(pv, ar, d):
    return tl.sum(tl.where(ar == d, pv, 0)).to(tl.uint64).to(tl.pointer_type(tl.int32))


@triton.jit(do_not_specialize=["rank", "words", "num_blocks"])
def _lamport_allgather_kernel(
    src_ptr,
    out_ptr,
    epochs_ptr,
    peers_ptr,
    words,
    num_blocks,
    rank,
    NRANKS: tl.constexpr,
    SLOT_WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
    WAIT: tl.constexpr,
):
    """``out[s * words + w] = shard of rank s, word w`` for every rank ``s`` (rank-major)."""
    ar = tl.arange(0, NRANKS)
    pv = tl.load(peers_ptr + ar)  # host-written table: ahead of the dependency wait
    if WAIT:
        gdc_wait_with_memory_clobber()
    program = tl.program_id(0)
    stride = tl.num_programs(0)
    for block in range(program, num_blocks, stride):
        epoch = tl.load(epochs_ptr + block)
        half = (epoch & 1).to(tl.int64) * (NRANKS * SLOT_WORDS)
        w = block * BLOCK + tl.arange(0, BLOCK)
        ok = w < words
        lw = _ll_word(tl.load(src_ptr + w, mask=ok, other=0))
        for d in tl.static_range(NRANKS):
            tl.store(_peer_i32(pv, ar, d) + half + rank * SLOT_WORDS + w, lw, mask=ok)
    mine = _peer_i32(pv, ar, rank)
    for block in range(program, num_blocks, stride):
        epoch = tl.load(epochs_ptr + block)
        half = (epoch & 1).to(tl.int64) * (NRANKS * SLOT_WORDS)
        w = block * BLOCK + tl.arange(0, BLOCK)
        ok = w < words
        offs = half + ar[:, None].to(tl.int64) * SLOT_WORDS + w[None, :]
        mask = (ar[:, None] < NRANKS) & ok[None, :]
        got = _ll_poll(mine, offs, mask, True)
        tl.store(out_ptr + ar[:, None].to(tl.int64) * words + w[None, :], got, mask=mask)
        tl.store(epochs_ptr + block, epoch + 1)


@triton.jit(do_not_specialize=["rank", "chunk_words", "num_blocks", "rows"])
def _lamport_alltoall_logits_kernel(
    src_ptr,
    out_ptr,
    epochs_ptr,
    peers_ptr,
    chunk_words,
    num_blocks,
    rank,
    rows,
    row_words,
    width,
    vocab,
    NRANKS: tl.constexpr,
    SLOT_WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDEN: tl.constexpr,
    WAIT: tl.constexpr,
):
    """Chunk ``d`` of ``src`` (``block`` rows x ``width`` BF16 columns of rank ``d``'s rows) goes to rank ``d``;
    chunk ``s`` received from rank ``s`` lands at ``out[r, s * width + c]`` for the first ``rows`` rows, as FP32
    (``WIDEN``: the exact BF16 -> FP32 widening) or BF16 pairs: the logits in vocabulary order."""
    ar = tl.arange(0, NRANKS)
    pv = tl.load(peers_ptr + ar)
    if WAIT:
        gdc_wait_with_memory_clobber()
    program = tl.program_id(0)
    stride = tl.num_programs(0)
    for block in range(program, num_blocks, stride):
        epoch = tl.load(epochs_ptr + block)
        half = (epoch & 1).to(tl.int64) * (NRANKS * SLOT_WORDS)
        w = block * BLOCK + tl.arange(0, BLOCK)
        ok = w < chunk_words
        for d in tl.static_range(NRANKS):
            lw = _ll_word(tl.load(src_ptr + d * chunk_words + w, mask=ok, other=0))
            tl.store(_peer_i32(pv, ar, d) + half + rank * SLOT_WORDS + w, lw, mask=ok)
    mine = _peer_i32(pv, ar, rank)
    for block in range(program, num_blocks, stride):
        epoch = tl.load(epochs_ptr + block)
        half = (epoch & 1).to(tl.int64) * (NRANKS * SLOT_WORDS)
        w = block * BLOCK + tl.arange(0, BLOCK)
        ok = w < chunk_words
        offs = half + ar[:, None].to(tl.int64) * SLOT_WORDS + w[None, :]
        mask = (ar[:, None] < NRANKS) & ok[None, :]
        word = _ll_poll(mine, offs, mask, True)
        r = w // row_words
        c2 = w - r * row_words
        keep = mask & (r < rows)[None, :]
        elem = r[None, :].to(tl.int64) * vocab + ar[:, None] * width + 2 * c2[None, :]
        if WIDEN:
            tl.store(out_ptr + elem, (word << 16).to(tl.float32, bitcast=True), mask=keep)
            tl.store(out_ptr + elem + 1, (word & -65536).to(tl.float32, bitcast=True), mask=keep)
        else:
            tl.store(out_ptr + elem // 2, word, mask=keep)
        tl.store(epochs_ptr + block, epoch + 1)


class _LamportGroup:
    def __init__(self, rank: int, nranks: int, peer_ptrs, max_words: int, keepalive):
        if nranks & (nranks - 1) or len(peer_ptrs) != nranks:
            raise ValueError(f"unsupported group: rank {rank} of {nranks}")
        self.rank = rank
        self.nranks = nranks
        self.max_words = max_words
        device = torch.device("cuda", torch.cuda.current_device())
        self._peers = torch.tensor(list(peer_ptrs), dtype=torch.int64, device=device)
        self._epochs = torch.zeros(triton.cdiv(max_words, _BLOCK), dtype=torch.int32, device=device)
        self._num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        self._keepalive = keepalive
        self._pdl = get_env_enable_pdl()
        self.transport = getattr(keepalive, "transport", "?")

    @staticmethod
    def buffer_bytes(nranks: int, max_words: int) -> int:
        return 2 * nranks * max_words * 4

    def _grid(self, num_blocks: int) -> int:
        # At most one wave: every program is resident while it polls.
        return max(1, min(num_blocks, self._num_sms))


class LamportAllGather(_LamportGroup):
    """``gather(x)`` == ``LowLatencyAllGather.gather(x.view(1, -1))``: every rank's contiguous shard, rank-major."""

    def supports(self, x: torch.Tensor) -> bool:
        nbytes = x.numel() * x.element_size()
        return (
            x.is_cuda
            and x.is_contiguous()
            and nbytes % 4 == 0
            and 0 < nbytes // 4 <= self.max_words
        )

    def gather(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.supports(x):
            return None
        words = x.numel() * x.element_size() // 4
        out = torch.empty((self.nranks * x.numel(),), dtype=x.dtype, device=x.device)
        num_blocks = triton.cdiv(words, _BLOCK)
        _lamport_allgather_kernel[(self._grid(num_blocks),)](
            x.view(-1).view(torch.int32),
            out.view(torch.int32),
            self._epochs,
            self._peers,
            words,
            num_blocks,
            self.rank,
            NRANKS=self.nranks,
            SLOT_WORDS=self.max_words,
            BLOCK=_BLOCK,
            WAIT=self._pdl,
            num_warps=4,
            launch_pdl=self._pdl,
        )
        return out


class LamportAllToAllLogits(_LamportGroup):
    """``exchange_logits(cols, rows, widen)``: the target head's column all-to-all, logits in vocabulary order."""

    def exchange_logits(self, cols: torch.Tensor, rows: int, widen: bool) -> Optional[torch.Tensor]:
        nranks, block, width = cols.shape
        chunk_bytes = block * width * cols.element_size()
        if (
            nranks != self.nranks
            or cols.dtype != torch.bfloat16
            or width % 2
            or chunk_bytes // 4 > self.max_words
            or not cols.is_contiguous()
        ):
            return None
        chunk_words = chunk_bytes // 4
        vocab = nranks * width
        out = torch.empty(
            (rows, vocab), dtype=torch.float32 if widen else torch.bfloat16, device=cols.device
        )
        num_blocks = triton.cdiv(chunk_words, _BLOCK)
        _lamport_alltoall_logits_kernel[(self._grid(num_blocks),)](
            cols.view(torch.int32),
            out if widen else out.view(torch.int32),
            self._epochs,
            self._peers,
            chunk_words,
            num_blocks,
            self.rank,
            rows,
            width // 2,
            width,
            vocab,
            NRANKS=self.nranks,
            SLOT_WORDS=self.max_words,
            BLOCK=_BLOCK,
            WIDEN=widen,
            WAIT=self._pdl,
            num_warps=4,
            launch_pdl=self._pdl,
        )
        return out


def create_lamport(kind, mapping, max_bytes: int):
    """A ``LamportAllGather`` / ``LamportAllToAllLogits`` over ``mapping``'s TP (attention-DP) group with receive
    slots of ``max_bytes`` per source (collective), or None without peer memory."""
    max_words = max_bytes // 4
    buffers = _PeerBuffers.create(
        mapping, kind.buffer_bytes(mapping.tp_size, max_words), fill=_EMPTY
    )
    if buffers is None:
        return None
    return kind(mapping.tp_rank, mapping.tp_size, buffers.peer_ptrs, max_words, buffers)

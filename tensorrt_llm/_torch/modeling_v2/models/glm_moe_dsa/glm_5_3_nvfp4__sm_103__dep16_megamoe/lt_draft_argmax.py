# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The greedy draft token of a vocabulary-parallel MTP draft head in one launch (DEP32: 32-rank attention-DP group).

The draft head (``vocab_parallel_draft_head.py``) projects every rank's draft rows, rank-major
(``[world * R, hidden]``, R rows per rank), through this rank's 1/world slice of the vocabulary. Its sampler then ran
``torch.max`` + two casts + a key pack + a peer-memory all-gather of every rank's keys for every row + ``amax`` over the
ranks + an unpack + a slice of its own rows: ~8 launches per draft pass, and every rank polled ``world * world * R``
keys although it needs only its own R rows.

Here one kernel does it, one program per gathered row:

1. the row's first maximum over this rank's slice (fp32 compare of the BF16 logits, the lowest index on ties, as
   ``torch.max``), packed into the int64 key ``(orderable(value) << 32) | (0xFFFFFFFF - global index)`` of
   ``ll_exchange`` (``orderable`` maps -0.0 to +0.0);
2. the key travels to the row's owner only (rank ``row // R``), as two 8-byte LL packets ``(epoch << 32) | word``
   stored into the owner's receive slot ``[source rank][row % R]`` (two slots by epoch parity);
3. programs ``0 .. R - 1`` poll this rank's slot until the packets of every rank carry the epoch, take the maximum
   key over the ranks and write the token (``0xFFFFFFFF - low word``): the global first maximum, as the built-in
   ``(index, value)`` gather and the draft head's key gather choose it;
4. the last program to finish (an arrival ticket) advances the epoch.

So the tokens are bit for bit the draft head's (and the built-in path's): the same logits, the same per-slice maximum
and index, the same key order. Every rank launches the same calls in the same order (a collective), the grid stays
within one wave (``MAX_PROGRAMS``) so a polling program never waits on an unscheduled one, and the kernel never releases
its dependents early, so the next launch reads the epoch this one wrote. Slot reuse is safe for the reason
``LowLatencyAllGather`` gives: a rank starts launch ``e + 2`` only after receiving every rank's ``e + 1`` packets, which
each rank pushed after it had read its launch-``e`` slot.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

# Rows per rank one launch takes (the receive slot's row stride).
MAX_ROWS_PER_RANK = 32
# Most programs (gathered rows) per launch: within one resident wave on GB300 at this kernel's footprint.
MAX_PROGRAMS = 512
# Widest vocabulary slice one program scans in one tile.
MAX_BLOCK_V = 8192

_LO = tl.constexpr(0xFFFFFFFF)
_NEG_ZERO_BITS = tl.constexpr(-2147483648)
_INT64_MIN = tl.constexpr(-(2**63))


@triton.jit
def _orderable_hi(v):
    """Signed int32 whose order is the float order of ``v`` (fp32), -0.0 taken as +0.0 (``ll_exchange``)."""
    bits = v.to(tl.int32, bitcast=True)
    bits = tl.where(bits == _NEG_ZERO_BITS, 0, bits)
    return tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)


@triton.jit(
    do_not_specialize=["rows_per_rank", "v_shard", "stride_m", "rank", "vocab_offset", "num_rows"]
)
def _draft_argmax_a2a_kernel(
    logits_ptr,
    stride_m,
    v_shard,
    tok_out_ptr,
    state_ptr,
    peers_ptr,
    rows_per_rank,
    num_rows,
    rank,
    vocab_offset,
    NRANKS: tl.constexpr,
    SLOT_ROWS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    WAIT: tl.constexpr,
):
    pv = tl.load(
        peers_ptr + tl.arange(0, NRANKS)
    )  # host-written table: ahead of the dependency wait
    if WAIT:
        gdc_wait_with_memory_clobber()
    row = tl.program_id(0)
    epoch = tl.load(state_ptr, volatile=True)
    slot = (epoch & 1).to(tl.int64) * (NRANKS * SLOT_ROWS * 2)
    tag = epoch.to(tl.uint32, bitcast=True).to(tl.uint64) << 32

    # 1. First maximum of this row over this rank's vocabulary slice.
    cols = tl.arange(0, BLOCK_V)
    x = tl.load(
        logits_ptr + row.to(tl.int64) * stride_m + cols, mask=cols < v_shard, other=-float("inf")
    ).to(tl.float32)
    v, i = tl.max(x, axis=0, return_indices=True, return_indices_tie_break_left=True)
    hi_w = _orderable_hi(v).to(tl.int64) & _LO
    lo_w = (_LO - (i.to(tl.int64) + vocab_offset)) & _LO

    # 2. To the row's owner, as two LL packets.
    owner = row // rows_per_rank
    r = row - owner * rows_per_rank
    ar_n = tl.arange(0, NRANKS)
    dst = tl.sum(tl.where(ar_n == owner, pv, 0)).to(tl.uint64).to(tl.pointer_type(tl.int64))
    off = slot + (rank * SLOT_ROWS + r) * 2
    tl.store(dst + off, (tag | lo_w.to(tl.uint64, bitcast=True)).to(tl.int64, bitcast=True))
    tl.store(dst + off + 1, (tag | hi_w.to(tl.uint64, bitcast=True)).to(tl.int64, bitcast=True))

    # 3. This rank's own rows: every rank's key, then the maximum.
    if row < rows_per_rank:
        mine = tl.sum(tl.where(ar_n == rank, pv, 0)).to(tl.uint64).to(tl.pointer_type(tl.int64))
        offs = slot + (ar_n * SLOT_ROWS + row) * 2
        got_lo = tl.load(mine + offs, volatile=True)
        got_hi = tl.load(mine + offs + 1, volatile=True)
        stale = ((got_lo >> 32).to(tl.int32) != epoch) | ((got_hi >> 32).to(tl.int32) != epoch)
        waiting = tl.sum(stale.to(tl.int32))
        while waiting > 0:
            got_lo = tl.load(mine + offs, volatile=True)
            got_hi = tl.load(mine + offs + 1, volatile=True)
            stale = ((got_lo >> 32).to(tl.int32) != epoch) | ((got_hi >> 32).to(tl.int32) != epoch)
            waiting = tl.sum(stale.to(tl.int32))
        keys = ((got_hi & _LO) << 32) | (got_lo & _LO)
        kmax = tl.max(keys, axis=0)
        tl.store(tok_out_ptr + row, (_LO - (kmax & _LO)).to(tl.int32))

    # 4. The last program advances the epoch (every program read it above). Epoch 0 is never used: zeroed buffers
    # hold epoch-0 packets.
    ticket = tl.atomic_add(state_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if ticket == num_rows - 1:
        nxt = epoch + 1
        nxt = tl.where(nxt == 0, 2, nxt)
        tl.store(state_ptr, nxt)
        tl.store(state_ptr + 1, 0)


class DraftArgmaxExchange:
    """Greedy draft tokens of vocabulary-sliced draft logits over an attention-DP group, one launch per draft pass
    (see the module docstring). Collective: every rank of the group builds it at the same point and makes the same
    calls in the same order."""

    def __init__(self, rank: int, nranks: int, buffers: PeerBuffers):
        if nranks & (nranks - 1) or len(buffers.peer_ptrs) != nranks or not 0 <= rank < nranks:
            raise ValueError(f"unsupported group: rank {rank} of {nranks}")
        self.rank = rank
        self.nranks = nranks
        device = torch.device("cuda", torch.cuda.current_device())
        self._peers = torch.tensor(list(buffers.peer_ptrs), dtype=torch.int64, device=device)
        # Zero-filled receive buffers carry epoch 0, so the first launch's epoch is 1.
        self._state = torch.tensor([1, 0], dtype=torch.int32, device=device)
        self._buffers = buffers
        self._pdl = get_env_enable_pdl()

    @staticmethod
    def buffer_bytes(nranks: int) -> int:
        """One rank's receive buffer: two slots of ``nranks x MAX_ROWS_PER_RANK`` keys, two 8-byte packets each."""
        return 2 * nranks * MAX_ROWS_PER_RANK * 2 * 8

    @property
    def transport(self) -> str:
        return self._buffers.transport.value

    def supports(self, logits: torch.Tensor) -> bool:
        if not (logits.is_cuda and logits.dim() == 2 and logits.stride(-1) == 1):
            return False
        m, v_shard = logits.shape
        return (
            m % self.nranks == 0
            and 1 <= m // self.nranks <= MAX_ROWS_PER_RANK
            and m <= MAX_PROGRAMS
            and 1 <= v_shard <= MAX_BLOCK_V
            and logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
        )

    def argmax(
        self, logits: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """Tokens (int32 [R]) of this rank's own rows ``logits[rank * R : (rank + 1) * R]`` from this rank's
        vocabulary slice ``logits`` [world * R, V_slice] (slice ``rank``); None when the shape is not taken (then no
        rank launches: the shapes agree across the group)."""
        if not self.supports(logits):
            return None
        m, v_shard = logits.shape
        rows = m // self.nranks
        if out is None:
            out = torch.empty(rows, dtype=torch.int32, device=logits.device)
        _draft_argmax_a2a_kernel[(m,)](
            logits,
            logits.stride(0),
            v_shard,
            out,
            self._state,
            self._peers,
            rows,
            m,
            self.rank,
            self.rank * v_shard,
            NRANKS=self.nranks,
            SLOT_ROWS=MAX_ROWS_PER_RANK,
            BLOCK_V=max(16, triton.next_power_of_2(v_shard)),
            WAIT=self._pdl,
            num_warps=4,
            launch_pdl=self._pdl,
        )
        return out


def create_draft_argmax_exchange(mapping) -> Optional[DraftArgmaxExchange]:
    """The exchange of ``mapping``'s attention-DP group (collective), or None without peer memory."""
    buffers = PeerBuffers.create(mapping, DraftArgmaxExchange.buffer_bytes(mapping.tp_size))
    if buffers is None:
        return None
    return DraftArgmaxExchange(mapping.tp_rank, mapping.tp_size, buffers)


_logged = False


def _lt_greedy_draft_tokens(
    self, logits, spec_metadata=None, mapping_lm_head_tp=None, tokens_out=None, vocab_sharded=None
):
    """The draft head's greedy draft sampler with the argmax, key exchange and own-row selection in one launch
    (``DraftArgmaxExchange``); any call it does not take goes to the draft head's sampler unchanged."""
    grp = self._d32_draft_group
    ex = self._lt_draft_argmax
    if mapping_lm_head_tp is grp.mapping and logits.dim() == 2:
        tokens = ex.argmax(logits)
        if tokens is not None:
            global _logged
            if not _logged:
                _logged = True
                from tensorrt_llm.logger import logger

                logger.info(
                    f"modeling_v2 GLM-5.3 SM103 DEP: draft argmax + key all-to-all in one launch "
                    f"({logits.shape[0]} rows x {logits.shape[1]} columns, {ex.nranks} ranks over {ex.transport})"
                )
            return tokens
    kwargs = {}
    if tokens_out is not None:
        kwargs["tokens_out"] = tokens_out
    if vocab_sharded is not None:
        kwargs["vocab_sharded"] = vocab_sharded
    return self._lt_dh_greedy(logits, spec_metadata, mapping_lm_head_tp, **kwargs)


def enable_lt_draft_argmax(model) -> bool:
    """On a model whose spec worker runs the draft head (``vocab_parallel_draft_head``), the draft argmax in one launch.
    Collective over the attention-DP group (every rank calls it at the same point, outside capture)."""
    import types

    worker = getattr(model, "spec_worker", None)
    grp = getattr(worker, "_d32_draft_group", None)
    if worker is None or grp is None or not hasattr(worker, "_d32_builtin_greedy"):
        return False
    mapping = grp.mapping
    if mapping.tp_size & (mapping.tp_size - 1) or mapping.tp_size * MAX_ROWS_PER_RANK < 1:
        return False
    ex = create_draft_argmax_exchange(mapping)
    if ex is None:
        return False
    # The draft head's row all-gather as Lamport words (lt_exchange.py): half the received bytes of the LL packets, same
    # rows.
    from .lt_exchange import LamportAllGather, create_lamport
    from .vocab_parallel_draft_head import _ROWS_SHARD_BYTES

    rows = create_lamport(LamportAllGather, mapping, _ROWS_SHARD_BYTES)
    if rows is not None:
        grp.rows = rows
    worker._lt_draft_argmax = ex
    worker._lt_dh_greedy = worker.greedy_sample_draft_with_tp_gather
    worker.greedy_sample_draft_with_tp_gather = types.MethodType(_lt_greedy_draft_tokens, worker)
    return True

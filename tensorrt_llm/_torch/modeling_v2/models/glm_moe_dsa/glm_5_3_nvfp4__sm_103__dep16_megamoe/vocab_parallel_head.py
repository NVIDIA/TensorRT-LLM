# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target LM head of an attention-DP decode, vocabulary-parallel over the attention-DP group.

Under attention DP every rank keeps the whole BF16 LM head (154,880 x 6144 = 1.9 GB for GLM-5.3) and projects its own
verify rows through all of it: ~0.3 ms of HBM streaming per decode step on GB300 at any batch. Here each rank projects
the rows of every rank through its 1/world slice of the vocabulary and the logits come back to their owners:

    all-gather the rows (padded to the group's largest token count) -> this rank's columns for every rank's rows ->
    all-to-all of the column blocks -> each rank's own rows with every column, in vocabulary order.

Each logit is the same GEMM over the same row and the same weight row as before (the slice of the BF16 weight goes
through the head's own GEMM dispatch), so the logits are bit for bit the full head's; the sampler and the acceptance
are unchanged. Taken only where it is exact and every rank takes it together: a plain BF16 head with no
vocabulary padding, a vocabulary divisible by the group, and decode-sized steps (the group's largest token count,
which every rank knows, at most ``_MAX_ROWS``); every other forward runs the full head.

Both exchanges are one-launch peer-memory exchanges where the group has NVLink-domain peer memory and the step's
blocks fit (``LowLatencyAllGather`` for the rows; ``_ll_alltoall_kernel``, the same LL protocol with a different
chunk per destination, for the column blocks): over the 32 ranks of DEP32 the NCCL all-gather and the NCCL
send / receive all-to-all cost ~0.1 ms per step of the ~0.3 ms the slice saves. NCCL stays the fallback.
"""

from typing import List, Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.distributed.ll_allgather import LowLatencyAllGather
from tensorrt_llm._torch.distributed.ops import alltoall_helix
from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers
from tensorrt_llm._torch.modules.embedding import LMHead, _matmul_with_output_dtype
from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
from tensorrt_llm._torch.modules.logits_cast import widen_logits_to_fp32
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm.logger import logger

# Largest per-rank token count (group-wide) a vocabulary-parallel step takes: decode buckets. Above it (prefill
# chunks) the gathered rows would make the head compute-bound, so the full head runs.
_MAX_ROWS = 256
# Largest row block the peer-memory exchanges take (rows per rank; 64 = DEP32 up to 10 requests per rank, MTP5). At 32
# DEP32 b6 (36 rows) fell back to NCCL: all-gather 106 us + send / receive 40 us per step.
_LL_MAX_BLOCK = 64
_LL_BLOCK_WORDS = 128

_logged = False


@triton.jit(do_not_specialize=["rank"])
def _ll_alltoall_kernel(
    src_ptr,
    out_ptr,
    state_ptr,
    peers_ptr,
    chunk_words,
    num_blocks,
    rank,
    NRANKS: tl.constexpr,
    SLOT_WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """All-to-all of ``NRANKS`` equal chunks (chunk ``d`` of ``src_ptr`` goes to rank ``d``; chunk ``s`` of
    ``out_ptr`` comes from rank ``s``), with ``LowLatencyAllGather``'s protocol: every 4-byte word travels as one 8-byte
    ``(epoch, word)`` packet into the destination's receive slot (two slots by epoch parity, source-rank major), the
    reader polls until every packet of its tile carries the epoch, and the last program advances the epoch."""
    program = tl.program_id(0)
    stride = tl.num_programs(0)
    epoch = tl.load(state_ptr)
    slot = (epoch & 1) * SLOT_WORDS
    tag = epoch.to(tl.uint32).to(tl.uint64) << 32
    for block in range(program, num_blocks, stride):
        w = block * BLOCK + tl.arange(0, BLOCK)
        ok = w < chunk_words
        for peer in tl.static_range(NRANKS):
            words = tl.load(src_ptr + peer * chunk_words + w, mask=ok, other=0)
            packet = (tag | words.to(tl.uint32, bitcast=True).to(tl.uint64)).to(
                tl.int64, bitcast=True
            )
            dst = tl.load(peers_ptr + peer).to(tl.uint64).to(tl.pointer_type(tl.int64))
            tl.store(dst + slot + rank * chunk_words + w, packet, mask=ok)
    tl.debug_barrier()
    mine = tl.load(peers_ptr + rank).to(tl.uint64).to(tl.pointer_type(tl.int64))
    src = tl.arange(0, NRANKS)
    for block in range(program, num_blocks, stride):
        w = block * BLOCK + tl.arange(0, BLOCK)
        ok = w < chunk_words
        offs = slot + src[:, None] * chunk_words + w[None, :]
        mask = (src[:, None] < NRANKS) & ok[None, :]
        got = tl.load(mine + offs, mask=mask, other=0, volatile=True)
        waiting = tl.sum(((((got >> 32).to(tl.int32)) != epoch) & mask).to(tl.int32))
        while waiting > 0:
            got = tl.load(mine + offs, mask=mask, other=0, volatile=True)
            waiting = tl.sum(((((got >> 32).to(tl.int32)) != epoch) & mask).to(tl.int32))
        tl.store(out_ptr + src[:, None] * chunk_words + w[None, :], got.to(tl.int32), mask=mask)
    ticket = tl.atomic_add(state_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if ticket == stride - 1:
        tl.store(state_ptr, epoch + 1)
        tl.store(state_ptr + 1, 0)


@triton.jit(do_not_specialize=["rank", "rows"])
def _ll_alltoall_logits_kernel(
    src_ptr,
    out_ptr,
    state_ptr,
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
):
    """``_ll_alltoall_kernel`` whose receive side writes the logits in their final place: chunk ``s`` (source
    rank ``s``: ``block`` rows x ``width`` BF16 columns, ``row_words`` 32-bit words per row) lands at
    ``out[r, s * width + c]`` for the first ``rows`` rows, as FP32 (``WIDEN``: the exact BF16 -> FP32 widening, the
    high half of each word shifted into place) or as BF16 pairs. The same packets, protocol and epochs as
    ``_ll_alltoall_kernel``; it replaces that kernel's output copy, the permute / reshape and the widening."""
    program = tl.program_id(0)
    stride = tl.num_programs(0)
    epoch = tl.load(state_ptr)
    slot = (epoch & 1) * SLOT_WORDS
    tag = epoch.to(tl.uint32).to(tl.uint64) << 32
    for block in range(program, num_blocks, stride):
        w = block * BLOCK + tl.arange(0, BLOCK)
        ok = w < chunk_words
        for peer in tl.static_range(NRANKS):
            words = tl.load(src_ptr + peer * chunk_words + w, mask=ok, other=0)
            packet = (tag | words.to(tl.uint32, bitcast=True).to(tl.uint64)).to(
                tl.int64, bitcast=True
            )
            dst = tl.load(peers_ptr + peer).to(tl.uint64).to(tl.pointer_type(tl.int64))
            tl.store(dst + slot + rank * chunk_words + w, packet, mask=ok)
    tl.debug_barrier()
    mine = tl.load(peers_ptr + rank).to(tl.uint64).to(tl.pointer_type(tl.int64))
    src = tl.arange(0, NRANKS)
    for block in range(program, num_blocks, stride):
        w = block * BLOCK + tl.arange(0, BLOCK)
        ok = w < chunk_words
        offs = slot + src[:, None] * chunk_words + w[None, :]
        mask = (src[:, None] < NRANKS) & ok[None, :]
        got = tl.load(mine + offs, mask=mask, other=0, volatile=True)
        waiting = tl.sum(((((got >> 32).to(tl.int32)) != epoch) & mask).to(tl.int32))
        while waiting > 0:
            got = tl.load(mine + offs, mask=mask, other=0, volatile=True)
            waiting = tl.sum(((((got >> 32).to(tl.int32)) != epoch) & mask).to(tl.int32))
        r = w // row_words
        c2 = w - r * row_words
        keep = mask & (r < rows)[None, :]
        col = src[:, None] * width + 2 * c2[None, :]
        elem = r[None, :].to(tl.int64) * vocab + col
        word = got.to(tl.int32)
        if WIDEN:
            lo = (word << 16).to(tl.float32, bitcast=True)
            hi = (word & -65536).to(tl.float32, bitcast=True)
            tl.store(out_ptr + elem, lo, mask=keep)
            tl.store(out_ptr + elem + 1, hi, mask=keep)
        else:
            tl.store(out_ptr + elem // 2, word, mask=keep)
    ticket = tl.atomic_add(state_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if ticket == stride - 1:
        tl.store(state_ptr, epoch + 1)
        tl.store(state_ptr + 1, 0)


class _LLAllToAll:
    """Peer-memory all-to-all of ``nranks`` equal chunks of at most ``max_chunk_bytes`` (collective use only)."""

    def __init__(self, rank: int, nranks: int, buffers: PeerBuffers, max_chunk_bytes: int):
        self.rank = rank
        self.nranks = nranks
        self.max_chunk_words = max_chunk_bytes // 4
        device = torch.device("cuda", torch.cuda.current_device())
        self._peers = torch.tensor(list(buffers.peer_ptrs), dtype=torch.int64, device=device)
        self._state = torch.tensor([1, 0], dtype=torch.int32, device=device)
        self._num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        self._buffers = buffers

    @staticmethod
    def buffer_bytes(nranks: int, max_chunk_bytes: int) -> int:
        return 2 * nranks * (max_chunk_bytes // 4) * 8

    def exchange(self, src: torch.Tensor) -> Optional[torch.Tensor]:
        """``src`` [nranks, ...] contiguous (chunk d for rank d) -> [nranks, ...] (chunk s from rank s), or None
        when the chunk is too large (then no rank launches: the shapes agree across the group)."""
        chunk_bytes = src[0].numel() * src.element_size()
        if chunk_bytes % 4 or chunk_bytes // 4 > self.max_chunk_words or not src.is_contiguous():
            return None
        chunk_words = chunk_bytes // 4
        out = torch.empty_like(src)
        blocks = triton.cdiv(chunk_words, _LL_BLOCK_WORDS)
        _ll_alltoall_kernel[(min(blocks, self._num_sms),)](
            src.view(torch.int32),
            out.view(torch.int32),
            self._state,
            self._peers,
            chunk_words,
            blocks,
            self.rank,
            NRANKS=self.nranks,
            SLOT_WORDS=self.nranks * self.max_chunk_words,
            BLOCK=_LL_BLOCK_WORDS,
            num_warps=4,
        )
        return out

    def exchange_logits(self, cols: torch.Tensor, rows: int, widen: bool) -> Optional[torch.Tensor]:
        """``cols`` [nranks, block, width] BF16 (rank d's rows of this rank's columns) -> this rank's ``rows``
        rows of every rank's columns, ``[rows, nranks * width]`` in vocabulary order (FP32 when ``widen``), or None
        when not taken (then no rank launches: the shapes agree across the group)."""
        nranks, block, width = cols.shape
        chunk_bytes = block * width * cols.element_size()
        if (
            cols.dtype != torch.bfloat16
            or width % 2
            or chunk_bytes // 4 > self.max_chunk_words
            or not cols.is_contiguous()
        ):
            return None
        chunk_words = chunk_bytes // 4
        vocab = nranks * width
        out = torch.empty(
            (rows, vocab), dtype=torch.float32 if widen else torch.bfloat16, device=cols.device
        )
        blocks = triton.cdiv(chunk_words, _LL_BLOCK_WORDS)
        _ll_alltoall_logits_kernel[(min(blocks, self._num_sms),)](
            cols.view(torch.int32),
            out if widen else out.view(torch.int32),
            self._state,
            self._peers,
            chunk_words,
            blocks,
            self.rank,
            rows,
            width // 2,
            width,
            vocab,
            NRANKS=self.nranks,
            SLOT_WORDS=self.nranks * self.max_chunk_words,
            BLOCK=_LL_BLOCK_WORDS,
            WIDEN=widen,
            num_warps=4,
        )
        return out


def _plain_bf16_head(lm_head) -> bool:
    return (
        isinstance(lm_head, LMHead)
        and type(getattr(lm_head, "quant_method", None)) is UnquantizedLinearMethod
        and lm_head.weight.dtype == torch.bfloat16
        and lm_head.weight.dim() == 2
        and lm_head.weight.is_contiguous()
        and lm_head.tp_mode is None
        and getattr(lm_head, "padding_size", 0) == 0
        and lm_head.bias is None
        and not getattr(lm_head, "use_custom_cublas_mm", False)
        and not getattr(lm_head, "use_cute_dsl_bf16_gemm", False)
    )


class VocabParallelTargetLogits(LogitsProcessor):
    """``LogitsProcessor`` whose decode forwards of ``target_head`` run vocabulary-parallel over ``mapping``'s
    attention-DP group (see the module docstring); every other call is the base processor's."""

    def __init__(self, target_head: LMHead, mapping, ll_rows=None, ll_cols=None):
        super().__init__()
        self._head = target_head
        self._mapping = mapping
        self._world = mapping.tp_size
        self._group: List[int] = list(mapping.tp_group)
        self._rank = mapping.tp_rank
        self._ll_rows = ll_rows
        self._ll_cols = ll_cols

    def _applies(
        self, hidden_states, lm_head, attn_metadata, return_context_logits
    ) -> Optional[int]:
        """The group's row block (largest per-rank token count) when this call goes vocabulary-parallel, else None.
        Decided from values every rank of the group shares, so every rank decides alike."""
        if lm_head is not self._head or not return_context_logits or attn_metadata is None:
            return None
        counts = getattr(attn_metadata, "all_rank_num_tokens", None)
        if counts is None or len(counts) != self._world:
            return None
        block = max(counts)
        vocab = lm_head.weight.shape[0]
        if block <= 0 or block > _MAX_ROWS or vocab % self._world:
            return None
        if hidden_states.dim() != 2 or hidden_states.shape[0] > block:
            return None
        return block

    def forward(
        self,
        hidden_states,
        lm_head,
        attn_metadata,
        return_context_logits=False,
        *,
        keep_lm_head_dtype=False,
    ):
        block = self._applies(hidden_states, lm_head, attn_metadata, return_context_logits)
        if block is None:
            return super().forward(
                hidden_states,
                lm_head,
                attn_metadata,
                return_context_logits,
                keep_lm_head_dtype=keep_lm_head_dtype,
            )
        rows, hidden = hidden_states.shape
        world = self._world
        if rows < block:
            padded = hidden_states.new_zeros(block, hidden)
            padded[:rows].copy_(hidden_states)
        else:
            padded = hidden_states.contiguous()
        # [world * block, hidden]: rank r's rows at r * block.
        gathered = None
        ll = self._ll_rows is not None and self._ll_cols is not None and block <= _LL_MAX_BLOCK
        if ll:
            flat = self._ll_rows.gather(padded.view(1, -1))
            ll = flat is not None
            if ll:
                gathered = flat.view(world * block, hidden)
        if gathered is None:
            gathered = allgather(padded, self._mapping, dim=0)
        vocab = lm_head.weight.shape[0]
        width = vocab // world
        weight = lm_head.weight[self._rank * width : (self._rank + 1) * width]
        if lm_head._writes_output_dtype():
            cols = _matmul_with_output_dtype(gathered, weight, lm_head.output_dtype)
        else:
            cols = lm_head.quant_method.apply(lm_head, gathered, None, weight=weight)
        # Column block for rank r: its rows, this rank's vocabulary columns. [world, block, width] after the exchange:
        # source rank s holds columns s.
        # The column exchange writes this rank's logits in vocabulary order, widened, in the same launch
        # (no permute copy, no widening kernel); bit for bit the chain below.
        if ll:
            logits = self._ll_cols.exchange_logits(
                cols.view(world, block, width), rows, widen=not keep_lm_head_dtype
            )
            if logits is not None:
                return logits
        recv = (
            self._ll_cols.exchange(cols.view(world, block, width))
            if ll and hasattr(self._ll_cols, "exchange")
            else None
        )
        if recv is None:
            recv = alltoall_helix(list(cols.split(block, dim=0)), self._group)[0]
        logits = recv[:, :rows].permute(1, 0, 2).reshape(rows, vocab)
        global _logged
        if not _logged:
            _logged = True
            logger.info(
                f"modeling_v2 GLM-5.3 SM103 MegaMoE: target LM head vocabulary-parallel over the {world}-rank "
                f"attention-DP group ({width} columns per rank, row block {block})"
            )
        if keep_lm_head_dtype:
            return logits
        return widen_logits_to_fp32(logits)


def enable_vocab_parallel_target_head(model) -> bool:
    """Install ``VocabParallelTargetLogits`` on ``model`` (a one-model speculative decoder under attention DP) for its
    own LM head. Returns whether it was installed."""
    mapping = model.model_config.mapping
    head = getattr(model, "lm_head", None)
    if (
        not mapping.enable_attention_dp
        or mapping.tp_size <= 1
        or mapping.pp_size != 1
        or mapping.cp_size != 1
        or not _plain_bf16_head(head)
        or type(getattr(model, "logits_processor", None)) is not LogitsProcessor
    ):
        return False
    vocab, hidden = head.weight.shape
    ll_rows = ll_cols = None
    if vocab % mapping.tp_size == 0 and mapping.tp_size & (mapping.tp_size - 1) == 0:
        rows_bytes = _LL_MAX_BLOCK * hidden * head.weight.element_size()
        cols_bytes = _LL_MAX_BLOCK * (vocab // mapping.tp_size) * head.weight.element_size()
        # Both exchanges as Lamport words (lt_exchange.py): each rank receives half the bytes of the LL packets.
        from .lt_exchange import LamportAllGather, LamportAllToAllLogits, create_lamport

        lamport_rows = create_lamport(LamportAllGather, mapping, rows_bytes)
        lamport_cols = create_lamport(LamportAllToAllLogits, mapping, cols_bytes)
        if lamport_rows is not None and lamport_cols is not None:
            model.logits_processor = VocabParallelTargetLogits(
                head, mapping, lamport_rows, lamport_cols
            )
            return True
        rows_buf = PeerBuffers.create(
            mapping, LowLatencyAllGather.buffer_bytes(mapping.tp_size, rows_bytes)
        )
        cols_buf = PeerBuffers.create(
            mapping, _LLAllToAll.buffer_bytes(mapping.tp_size, cols_bytes)
        )
        if rows_buf is not None and cols_buf is not None:
            ll_rows = LowLatencyAllGather(
                mapping.tp_rank, mapping.tp_size, rows_buf.peer_ptrs, rows_bytes, keepalive=rows_buf
            )
            ll_cols = _LLAllToAll(mapping.tp_rank, mapping.tp_size, cols_buf, cols_bytes)
        else:
            logger.warning(
                "GLM-5.3 SM103 DEP: no peer memory for the target LM head exchanges; keeping NCCL"
            )
    model.logits_processor = VocabParallelTargetLogits(head, mapping, ll_rows, ll_cols)
    return True

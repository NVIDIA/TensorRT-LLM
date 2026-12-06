# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target tokens of a vocabulary-parallel target head (DEP32) in one launch, no logits exchange.

The target head (``vocab_parallel_head.py``) gathers every rank's verify rows (rank-major, padded to the group's
largest count ``B``), projects them through this rank's 1/world slice of the vocabulary and then sends every rank its
own rows' full-vocabulary logits (an all-to-all, 24-35 us at b2-b4 on DEP32) for the stock sampler
(``fusedSamplingKernel``, ~23 us) or the greedy argmax. For greedy and temperature-only steps one kernel here picks
the tokens from the slices instead, one program per gathered row (several per program above one wave):

1. temperature steps: the programs of this rank's own rows push their temperatures to every rank (8-byte LL packets
   ``(epoch << 32) | bits``), and a program reads its row's temperature from its owner's packet;
2. the row's key over this rank's slice: a greedy row (temperature below the greedy threshold) its first maximum in
   ``torch.argmax`` order (any NaN first, then the largest value, the lowest index on ties, -0.0 equal to +0.0); a
   temperature row the first maximum of ``x / T + G`` (Gumbel-max: an exact draw from softmax(x / T)) with the
   four-draws Philox noise of upstream's ``ll_exchange.fast_gumbel_key`` keyed by a device seed counter (the same on
   every rank), the gathered row and the global vocabulary position, so every rank perturbs its columns as the
   whole vocabulary would be;
3. the int64 key ``(orderable(value) << 32) | (0xFFFFFFFF - global index)`` goes to the row's owner as two LL
   packets (``lt_draft_argmax``'s protocol); the owner's programs take the maximum key over the ranks: the global
   first maximum (greedy rows: bit for bit ``torch.argmax`` of the gathered logits);
4. the last program (an arrival ticket) advances the epoch and the seed.

Greedy tokens are the stock path's bits. Temperature tokens are an exact draw from the same distribution as the stock
sampler's on another random stream: not bitwise, so that mode carries the full numerics gate.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

from .lt_draft_argmax import _orderable_hi

# Rows per rank one launch takes (the receive slots' row stride): DEP32 up to 8 requests per rank at MTP5.
MAX_ROWS_PER_RANK = 48
# Most programs per launch (one resident wave on GB300 at this footprint); more gathered rows loop in a program.
MAX_PROGRAMS = 512
BLOCK_V = 1024

_LO = tl.constexpr(0xFFFFFFFF)
_TOP = tl.constexpr(0x7FFFFFFF)  # a NaN's key word: above +inf's 0x7F800000
_BIG = tl.constexpr(2**30)


@triton.jit
def _row_key(
    logits_ptr,
    stride_m,
    v_shard,
    g,
    temperature,
    seed,
    vocab_offset,
    vocab_full,
    greedy_threshold,
    TEMPERATURE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """(hi, lo) key words of gathered row ``g`` over this rank's slice."""
    row_ptr = logits_ptr + g.to(tl.int64) * stride_m
    lanes = tl.arange(0, BLOCK)
    lane_v = tl.full([BLOCK], float("-inf"), tl.float32)
    lane_i = lanes
    lane_nan = tl.full([BLOCK], _BIG, tl.int32)
    sampled = False
    if TEMPERATURE:
        sampled = temperature >= greedy_threshold
    if sampled:
        inv_t = 1.0 / temperature
        base = (g * vocab_full + vocab_offset) // 4
        q = tl.arange(0, BLOCK // 4)
        for off in range(0, v_shard, BLOCK):
            cols = off + lanes
            x = tl.load(row_ptr + cols, mask=cols < v_shard, other=float("-inf")).to(tl.float32)
            xs = x * inv_t
            u0, u1, u2, u3 = tl.rand4x(seed, base + off // 4 + q)
            u = tl.reshape(tl.join(tl.join(u0, u1), tl.join(u2, u3)), [BLOCK])
            u = tl.minimum(tl.maximum(u, 1e-12), 0.99999994)
            xs = xs - tl.log(-tl.log(u))
            take = xs > lane_v
            lane_v = tl.where(take, xs, lane_v)
            lane_i = tl.where(take, cols, lane_i)
    else:
        for off in range(0, v_shard, BLOCK):
            cols = off + lanes
            x = tl.load(row_ptr + cols, mask=cols < v_shard, other=float("-inf")).to(tl.float32)
            lane_nan = tl.minimum(lane_nan, tl.where(x != x, cols, _BIG))
            take = x > lane_v
            lane_v = tl.where(take, x, lane_v)
            lane_i = tl.where(take, cols, lane_i)
    v = tl.max(lane_v, axis=0)
    i = tl.min(tl.where(lane_v == v, lane_i, _BIG), axis=0)
    first_nan = tl.min(lane_nan, axis=0)
    hi = _orderable_hi(v)
    hi = tl.where(first_nan < _BIG, _TOP, hi)
    i = tl.where(first_nan < _BIG, first_nan, i)
    hi_w = hi.to(tl.int64) & _LO
    lo_w = (_LO - (i.to(tl.int64) + vocab_offset)) & _LO
    return hi_w, lo_w


@triton.jit(
    do_not_specialize=[
        "stride_m",
        "v_shard",
        "block",
        "own_rows",
        "num_rows",
        "rank",
        "vocab_offset",
        "vocab_full",
        "num_programs",
    ]
)
def _th_sample_kernel(
    logits_ptr,
    stride_m,
    v_shard,
    temp_ptr,
    seed_ptr,
    tok_out_ptr,
    state_ptr,
    peers_ptr,
    block,
    own_rows,
    num_rows,
    rank,
    vocab_offset,
    vocab_full,
    greedy_threshold,
    num_programs,
    NRANKS: tl.constexpr,
    SLOT_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    TEMPERATURE: tl.constexpr,
    WAIT: tl.constexpr,
):
    ar_n = tl.arange(0, NRANKS)
    pv = tl.load(peers_ptr + ar_n)  # host-written table: ahead of the dependency wait
    if WAIT:
        gdc_wait_with_memory_clobber()
    pid = tl.program_id(0)
    epoch = tl.load(state_ptr, volatile=True)
    tag = epoch.to(tl.uint32, bitcast=True).to(tl.uint64) << 32
    # Per rank buffer: two parity slots of keys [NRANKS][SLOT_ROWS][2] then two of temperatures [NRANKS][SLOT_ROWS].
    key_slot = (epoch & 1).to(tl.int64) * (NRANKS * SLOT_ROWS * 2)
    temp_base = 2 * NRANKS * SLOT_ROWS * 2
    temp_slot = temp_base + (epoch & 1).to(tl.int64) * (NRANKS * SLOT_ROWS)
    mine = tl.sum(tl.where(ar_n == rank, pv, 0)).to(tl.uint64).to(tl.pointer_type(tl.int64))
    seed = tl.load(seed_ptr)

    # 1. Own rows' temperatures to every rank.
    if TEMPERATURE:
        if pid < block:
            # this rank's padding rows (own_rows .. block) are greedy
            t = tl.load(temp_ptr + pid, mask=pid < own_rows, other=0.0).to(tl.float32)
            t_bits = t.to(tl.uint32, bitcast=True).to(tl.uint64)
            dsts = pv.to(tl.uint64).to(tl.pointer_type(tl.int64))
            tl.store(
                dsts + temp_slot + rank * SLOT_ROWS + pid, (tag | t_bits).to(tl.int64, bitcast=True)
            )

    # 2. Keys of the gathered rows this program owns, to their owners.
    for g in range(pid, num_rows, num_programs):
        owner = g // block
        r = g - owner * block
        temperature = 0.0
        if TEMPERATURE:
            off_t = temp_slot + owner * SLOT_ROWS + r
            pkt = tl.load(mine + off_t, volatile=True)
            while (pkt >> 32).to(tl.int32) != epoch:
                pkt = tl.load(mine + off_t, volatile=True)
            temperature = (pkt & _LO).to(tl.uint32).to(tl.float32, bitcast=True)
        hi_w, lo_w = _row_key(
            logits_ptr,
            stride_m,
            v_shard,
            g,
            temperature,
            seed,
            vocab_offset,
            vocab_full,
            greedy_threshold,
            TEMPERATURE,
            BLOCK,
        )
        dst = tl.sum(tl.where(ar_n == owner, pv, 0)).to(tl.uint64).to(tl.pointer_type(tl.int64))
        off = key_slot + (rank * SLOT_ROWS + r) * 2
        tl.store(dst + off, (tag | lo_w.to(tl.uint64, bitcast=True)).to(tl.int64, bitcast=True))
        tl.store(dst + off + 1, (tag | hi_w.to(tl.uint64, bitcast=True)).to(tl.int64, bitcast=True))

    # 3. This rank's own rows: every rank's key, then the maximum.
    if pid < block:
        offs = key_slot + (ar_n * SLOT_ROWS + pid) * 2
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
        tl.store(tok_out_ptr + pid, (_LO - (kmax & _LO)).to(tl.int32))

    # 4. The last program advances the epoch and the seed (every program read both above). Epoch 0 is never used:
    # zeroed buffers hold epoch-0 packets.
    ticket = tl.atomic_add(state_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if ticket == num_programs - 1:
        nxt = epoch + 1
        nxt = tl.where(nxt == 0, 2, nxt)
        tl.store(state_ptr, nxt)
        tl.store(state_ptr + 1, 0)
        tl.store(seed_ptr, seed + 1)


class ThSampler:
    """Target tokens of the vocabulary-sliced target logits over an attention-DP group, one launch per step (see the
    module docstring). Collective: every rank builds it at the same point and makes the same calls in the same
    order; the seed counter starts at ``seed`` on every rank."""

    def __init__(self, rank: int, nranks: int, buffers, seed: int = 0):
        if nranks & (nranks - 1) or len(buffers.peer_ptrs) != nranks or not 0 <= rank < nranks:
            raise ValueError(f"unsupported group: rank {rank} of {nranks}")
        self.rank = rank
        self.nranks = nranks
        device = torch.device("cuda", torch.cuda.current_device())
        self._peers = torch.tensor(list(buffers.peer_ptrs), dtype=torch.int64, device=device)
        # Zero-filled receive buffers carry epoch 0, so the first launch's epoch is 1.
        self._state = torch.tensor([1, 0], dtype=torch.int32, device=device)
        self._seed = torch.tensor([seed], dtype=torch.int64, device=device)
        self._buffers = buffers
        self._pdl = get_env_enable_pdl()

    @staticmethod
    def buffer_bytes(nranks: int) -> int:
        """Two parity slots of ``nranks x MAX_ROWS_PER_RANK`` keys (two packets each) and of temperatures."""
        return 2 * nranks * MAX_ROWS_PER_RANK * 3 * 8

    @property
    def transport(self) -> str:
        return self._buffers.transport.value

    def supports(self, slice_logits: torch.Tensor, block: int) -> bool:
        if not (slice_logits.is_cuda and slice_logits.dim() == 2 and slice_logits.stride(-1) == 1):
            return False
        m, v_shard = slice_logits.shape
        return (
            m == self.nranks * block
            and 1 <= block <= MAX_ROWS_PER_RANK
            and block <= MAX_PROGRAMS
            and v_shard % 4 == 0
            and slice_logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
        )

    def sample(
        self,
        slice_logits: torch.Tensor,
        block: int,
        temperatures: Optional[torch.Tensor] = None,
        greedy_threshold: float = 1e-4,
        out: Optional[torch.Tensor] = None,
        rows: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """Tokens (int32 [block]) of this rank's rows from this rank's slice ``slice_logits`` [world * block, V_slice]
        (slice ``rank``, rows rank-major). ``temperatures`` [>= rows] fp32 (this rank's ``rows`` real rows; the
        padding rows up to ``block`` are greedy): a temperature step; None: all greedy. None when the shape is not
        taken (then no rank launches)."""
        if not self.supports(slice_logits, block):
            return None
        m, v_shard = slice_logits.shape
        if out is None:
            out = torch.empty(block, dtype=torch.int32, device=slice_logits.device)
        temp = temperatures is not None
        rows = block if rows is None else rows
        if temp:
            assert temperatures.numel() >= rows and temperatures.dtype == torch.float32
        programs = min(m, MAX_PROGRAMS)
        _th_sample_kernel[(programs,)](
            slice_logits,
            slice_logits.stride(0),
            v_shard,
            temperatures if temp else self._seed,
            self._seed,
            out,
            self._state,
            self._peers,
            block,
            rows,
            m,
            self.rank,
            self.rank * v_shard,
            self.nranks * v_shard,
            float(greedy_threshold),
            programs,
            NRANKS=self.nranks,
            SLOT_ROWS=MAX_ROWS_PER_RANK,
            BLOCK=BLOCK_V,
            TEMPERATURE=temp,
            WAIT=self._pdl,
            num_warps=4,
            launch_pdl=self._pdl,
        )
        return out


# --- engine integration ---------------------------------------------------------------------------------------------


def _th_slice(processor, hidden_states, attn_metadata):
    """The target head's gather and slice GEMM without its logits exchange: ``(cols [world * block, V / world], block,
    rows)``, or None where the head would not go vocabulary-parallel through its Lamport row gather (decided from
    values every rank of the group shares)."""
    from tensorrt_llm._torch.modules.embedding import _matmul_with_output_dtype

    head = processor._head
    block = processor._applies(hidden_states, head, attn_metadata, True)
    if (
        block is None
        or block > MAX_ROWS_PER_RANK
        or processor._ll_rows is None
        or processor._ll_cols is None
    ):
        return None
    rows, hidden = hidden_states.shape
    world = processor._world
    if rows < block:
        padded = hidden_states.new_zeros(block, hidden)
        padded[:rows].copy_(hidden_states)
    else:
        padded = hidden_states.contiguous()
    flat = processor._ll_rows.gather(padded.view(1, -1))
    if flat is None:
        return None
    gathered = flat.view(world * block, hidden)
    width = head.weight.shape[0] // world
    weight = head.weight[processor._rank * width : (processor._rank + 1) * width]
    if head._writes_output_dtype():
        cols = _matmul_with_output_dtype(gathered, weight, head.output_dtype)
    else:
        cols = head.quant_method.apply(head, gathered, None, weight=weight)
    return cols, block, rows


def _sharded_logits_class():
    from tensorrt_llm._torch.speculative.vocab_parallel import VocabShardedLogits

    class ThSliceLogits(VocabShardedLogits):
        """This rank's slice of the target logits for every rank's rows (``_th_slice``), handed to the worker in
        place of its own rows' full logits; ``select_tokens`` runs ``ThSampler``, ``gather`` the head's exchange."""

        def __init__(self, sampler, processor, cols, block, rows):
            self.head = None
            self.local = cols
            self._sampler = sampler
            self._processor = processor
            self._block = block
            self._rows = rows

        @property
        def num_rows(self) -> int:
            return self._rows

        def dim(self) -> int:
            return 2

        @property
        def shape(self):
            return torch.Size([self._rows, self.local.shape[1] * self._processor._world])

        def gather(self) -> torch.Tensor:
            world = self._processor._world
            width = self.local.shape[1]
            return self._processor._ll_cols.exchange_logits(
                self.local.view(world, self._block, width), self._rows, widen=True
            )

        def select_tokens(self, spec_metadata) -> torch.Tensor:
            from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import (
                GREEDY_TEMPERATURE_THRESHOLD,
            )

            temps = None
            if not spec_metadata.is_all_greedy_sample:
                temps = spec_metadata.temperatures[: self._rows].float()
            tokens = self._sampler.sample(
                self.local, self._block, temps, GREEDY_TEMPERATURE_THRESHOLD, rows=self._rows
            )
            if tokens is None:
                raise RuntimeError("ThSampler refused a shape its gate accepted")
            global _logged
            if not _logged:
                _logged = True
                from tensorrt_llm.logger import logger

                logger.info(
                    f"modeling_v2 GLM-5.3 SM103 DEP: target tokens sampled on the vocabulary slices "
                    f"({'greedy' if temps is None else 'temperature-only'}, block {self._block})"
                )
            return tokens[: self._rows]

    return ThSliceLogits


_logged = False


def _needs_logits(request) -> bool:
    """Whether ``request`` reads its step's logits: logprobs, prompt logprobs / context logits, generation logits or
    a logits post-processor. Steps sampled on the slices return no logits, so such a request keeps its batch on the
    stock path. (Today the one-model speculative sampler rejects every one of these at admission, so this guard is
    defense in depth: it holds if a later sampler admits them.)"""
    return bool(
        getattr(request, "py_return_log_probs", False)
        or getattr(request, "py_prompt_logprobs", None)
        or getattr(request, "py_return_context_logits", False)
        or getattr(request, "py_return_generation_logits", False)
        or getattr(request, "py_logits_post_processors", None)
    )


_BUILTIN_NORMALIZE = None


def _install_logits_guard() -> None:
    """A request that reads its step's logits (``_needs_logits``) normalizes to neither greedy nor temperature-only.
    The flag is computed once per request at scheduling (``OneModelSamplingParams`` caches it on the request) and the
    attention-DP ranks exchange the batch's sampling mode before the CUDA graph key, so a batch holding such a request
    takes the stock path on every rank together (no device sync); its greedy rows keep the greedy sentinel
    temperature, so the stock sampler still draws their argmax. Idempotent."""
    global _BUILTIN_NORMALIZE
    if _BUILTIN_NORMALIZE is not None:
        return
    import dataclasses

    from tensorrt_llm._torch.speculative.interface import OneModelSamplingParams

    builtin = OneModelSamplingParams._normalize.__func__

    def _normalize(cls, request):
        params = builtin(cls, request)
        if (params.is_greedy or params.is_temperature_only) and _needs_logits(request):
            params = dataclasses.replace(params, is_greedy=False, is_temperature_only=False)
        return params

    OneModelSamplingParams._normalize = classmethod(_normalize)
    _BUILTIN_NORMALIZE = builtin


def enable_th_sampling(model, temperature: bool = False) -> bool:
    """Sample ``model``'s target tokens with ``ThSampler`` on greedy decode-graph steps, and with ``temperature`` also
    on temperature-only ones (off by default: its SPEED-Bench acceptance read -0.74 % vs the stock sampler, within the
    1 % gate but 4 / 4 repeats below the base mean; on until a test powered to 0.5 % settles it) (its target head must
    be the vocabulary-parallel ``VocabParallelTargetLogits`` with Lamport exchanges). The worker then declares
    ``samples_from_vocab_shards``, so the engine syncs the sampling mode over the attention-DP group and captures the
    temperature-only graph variant. Collective (builds the peer buffers). Returns whether it took."""
    from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers

    from .vocab_parallel_head import VocabParallelTargetLogits

    worker = getattr(model, "spec_worker", None)
    processor = getattr(model, "logits_processor", None)
    spec_config = getattr(worker, "spec_config", None)
    if (
        worker is None
        or not isinstance(processor, VocabParallelTargetLogits)
        or processor._ll_rows is None
        or spec_config is None
        or not getattr(worker, "is_mtp_eagle", False)
        or getattr(spec_config, "use_rejection_sampling", False)
        or getattr(spec_config, "use_relaxed_acceptance_for_thinking", False)
        or getattr(spec_config, "enable_penalty", False)
        or getattr(worker, "reads_lm_head_dtype_logits", False)
    ):
        return False
    mapping = processor._mapping
    buffers = PeerBuffers.create(mapping, ThSampler.buffer_bytes(mapping.tp_size))
    if buffers is None:
        return False
    sampler = ThSampler(mapping.tp_rank, mapping.tp_size, buffers)
    _install_logits_guard()
    slice_cls = _sharded_logits_class()
    base = type(worker)

    def _lt_applies(self, hidden_states, lm_head, attn_metadata, spec_metadata) -> bool:
        return bool(
            spec_metadata is not None
            and lm_head is processor._head
            and spec_metadata.is_cuda_graph
            and attn_metadata.num_contexts == 0
            and (
                spec_metadata.is_all_greedy_sample
                or (temperature and spec_metadata.is_all_temperature_only)
            )
            and not spec_metadata.is_ragged_verify
            and not getattr(spec_metadata, "use_rejection_sampling", False)
            and not getattr(spec_metadata, "enable_penalty", False)
            and getattr(spec_metadata, "watermark_config", None) is None
            and getattr(self, "guided_decoder", None) is None
        )

    def target_logits(
        self, hidden_states, lm_head, logits_processor, attn_metadata, spec_metadata, draft_model
    ):
        if logits_processor is processor and _lt_applies(
            self, hidden_states, lm_head, attn_metadata, spec_metadata
        ):
            got = _th_slice(processor, hidden_states, attn_metadata)
            if got is not None:
                cols, block, rows = got
                if sampler.supports(cols, block):
                    return slice_cls(sampler, processor, cols, block, rows)
                # every rank reaches here alike (shapes are group-shared): exchange as the head does
                return slice_cls(sampler, processor, cols, block, rows).gather()
        return base.target_logits(
            self,
            hidden_states,
            lm_head,
            logits_processor,
            attn_metadata,
            spec_metadata,
            draft_model,
        )

    def _forward_impl(self, *args, **kwargs):
        logits = kwargs.get("logits", args[3] if len(args) > 3 else None)
        outputs = base._forward_impl(self, *args, **kwargs)
        if (
            isinstance(logits, slice_cls)
            and isinstance(outputs, dict)
            and outputs.get("logits") is logits
        ):
            # sampled in the forward: no request on these steps reads the logits
            outputs["logits"] = None
        return outputs

    worker.__class__ = type(
        "LtThSampling" + base.__name__,
        (base,),
        {
            "samples_from_vocab_shards": property(lambda self: True),
            "target_logits": target_logits,
            "_forward_impl": _forward_impl,
        },
    )
    worker._lt_th_sampler = sampler
    return True


__all__ = ["MAX_ROWS_PER_RANK", "ThSampler", "enable_th_sampling"]

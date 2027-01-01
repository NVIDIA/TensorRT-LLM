# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Soft-capped vocab-parallel token selection and RNN-Markov block chain for Mistral Large 4.

Extends the shared :class:`VocabParallelHead` with:

* Exact fused tanh soft-capping (``cap * tanh(x / cap)``) inside local shard argmax and
  Gumbel-max sampling reductions via :mod:`ops.dspark.vp_markov_ops`;
* :func:`rnn_markov_chain_tokens` — fused vocab-parallel greedy RNN-Markov block chain
  that keeps the rank-dimensional recurrence replicated across TP ranks while sharding
  ``draft_markov_output`` (``[V / tp, rank]``) and fusing soft-cap + bias add + local
  argmax on each shard.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn.functional as F
import triton

from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.speculative.vocab_parallel import (
    _LOCAL_BLOCK_V,
    _REDUCE_BLOCK_ROWS,
    VocabParallelHead,
    VocabShardedLogits,
    _PairExchange,
    _PairLayout,
    _reduce_pairs_kernel,
    tp_pair_exchange,
)
from tensorrt_llm.logger import logger

from ..ops.dspark.vp_markov_ops import (
    local_argmax_softcap,
    local_sample_softcap,
    rnn_markov_add_local_argmax,
    rnn_markov_reduce_input,
    softcap_params,
    symm_fused_markov_step,
    symm_pair_exchange_reduce,
)

__all__ = [
    "SoftcapVocabParallelHead",
    "SymmPairExchange",
    "VocabShardedLogits",
    "build_symm_pair_exchange",
    "rnn_markov_chain_tokens",
    "shard_argmax_softcap",
    "tp_pair_exchange",
]

_softcap_params = softcap_params
_SYMM_EXCHANGE_MAX_ROWS = 256
_SYMM_EXCHANGE_CACHE: dict[tuple[int, int, int, bool], "SymmPairExchange"] = {}


class SymmPairExchange(_PairExchange):
    """3-slot MNNVL ``symm_mem`` multicast drop-in replacement for ``_PairExchange``.

    Falls back to ``fallback`` when ``rows > max_rows`` or inputs are not CUDA.
    """

    def __init__(
        self,
        tp_size: int,
        tp_rank: int,
        max_rows: int,
        uc_buf: torch.Tensor,
        peer_buffers: list[torch.Tensor],
        peer_ptrs: torch.Tensor,
        state: torch.Tensor,
        multicast_base: int,
        compiled: object,
        fallback: _PairExchange,
        compiled_fused_step0: object = None,
        compiled_fused_stepn: object = None,
    ) -> None:
        super().__init__(fallback.all_reduce, tp_size, tp_rank)
        self.max_rows = max_rows
        self.uc_buf = uc_buf
        self.peer_buffers = peer_buffers
        self.peer_ptrs = peer_ptrs
        self.state = state
        self.multicast_base = multicast_base
        self.compiled = compiled
        self.compiled_fused_step0 = compiled_fused_step0
        self.compiled_fused_stepn = compiled_fused_stepn
        self._fallback = fallback
        self._dummy_tok = torch.empty((max_rows,), dtype=torch.int64, device=uc_buf.device)
        self._dummy_tok_i32 = torch.empty((max_rows, 1), dtype=torch.int32, device=uc_buf.device)
        self._scratch_pairs = torch.empty((max_rows, 2), dtype=torch.float32, device=uc_buf.device)
        self._scratch_tok = torch.empty((max_rows,), dtype=torch.int32, device=uc_buf.device)

    def _uses_symm(self, rows: int, device: torch.device) -> bool:
        return device.type == "cuda" and 0 < rows <= self.max_rows and device == self.uc_buf.device

    def layout(self, rows: int, n_cols: int, device: torch.device) -> _PairLayout:
        if not self._uses_symm(rows, device):
            return self._fallback.layout(rows, n_cols, device)
        max_splits = triton.cdiv(n_cols, _LOCAL_BLOCK_V)
        splits = max(1, min(max_splits, triton.cdiv(256, max(rows, 1))))
        chunk = triton.cdiv(triton.cdiv(n_cols, splits), _LOCAL_BLOCK_V) * _LOCAL_BLOCK_V
        splits = max(1, triton.cdiv(n_cols, chunk))
        # Local-only buffer: no zeroing of other ranks' columns needed.
        buf = torch.empty((rows, 2 * splits), dtype=torch.float32, device=device)
        return _PairLayout(buf, 0, 0, 0, 0, splits, chunk)

    def exchange(self, layout: _PairLayout) -> tuple[torch.Tensor, int]:
        rows = int(layout.buffer.shape[0])
        if layout.zero_width != 0 or not self._uses_symm(rows, layout.buffer.device):
            return self._fallback.exchange(layout)
        out_pairs = torch.empty((rows, 2), dtype=torch.float32, device=layout.buffer.device)
        symm_pair_exchange_reduce(
            self,
            layout.buffer,
            layout.splits,
            out_pairs,
            self._dummy_tok[:rows],
            self._dummy_tok_i32[:rows],
            0,
            0,
        )
        return out_pairs, 1

    def exchange_argmax(
        self, layout: _PairLayout, out_dtype: torch.dtype = torch.int64
    ) -> torch.Tensor:
        """Single-launch MNNVL multicast exchange + exact global argmax token ids."""
        rows = int(layout.buffer.shape[0])
        if rows == 0:
            return torch.empty((0,), dtype=out_dtype, device=layout.buffer.device)
        if layout.zero_width != 0 or not self._uses_symm(rows, layout.buffer.device):
            pairs, n_slots = self._fallback.exchange(layout)
            return _reduce_exchanged_pairs(pairs, rows, n_slots, out_dtype)
        out_tok = torch.empty((rows,), dtype=torch.int64, device=layout.buffer.device)
        symm_pair_exchange_reduce(
            self,
            layout.buffer,
            layout.splits,
            self._scratch_pairs[:rows],
            out_tok,
            self._dummy_tok_i32[:rows],
            0,
            1,
        )
        return out_tok if out_dtype == torch.int64 else out_tok.to(out_dtype)

    def exchange_argmax_into(self, layout: _PairLayout, tokens_i32: torch.Tensor, col: int) -> bool:
        """Single-launch MNNVL exchange storing int32 argmax directly into ``tokens_i32[:, col]``."""
        rows = int(layout.buffer.shape[0])
        if rows == 0:
            return True
        if (
            layout.zero_width != 0
            or not self._uses_symm(rows, layout.buffer.device)
            or tokens_i32.dtype != torch.int32
            or tokens_i32.dim() != 2
            or tokens_i32.stride(1) != 1
        ):
            return False
        symm_pair_exchange_reduce(
            self,
            layout.buffer,
            layout.splits,
            self._scratch_pairs[:rows],
            self._dummy_tok[:rows],
            tokens_i32,
            col,
            2,
        )
        return True

    def fused_markov_step(
        self,
        *,
        do_exchange: bool,
        local_pairs: torch.Tensor,
        splits: int,
        anchor_tok: torch.Tensor,
        tokens_out: torch.Tensor,
        write_col: int,
        emb_w: torch.Tensor,
        state_in: torch.Tensor,
        w_se: torch.Tensor,
        h_proj: torch.Tensor,
        joint_bias: torch.Tensor,
        state_out: torch.Tensor,
        emitted_out: torch.Tensor,
    ) -> None:
        """Launch fused (optional SymmPairExchange) + emb/state gather + W_se GEMV + MarkovGate."""
        symm_fused_markov_step(
            self,
            do_exchange=do_exchange,
            local_pairs=local_pairs,
            splits=splits,
            anchor_tok=anchor_tok,
            tokens_out=tokens_out,
            write_col=write_col,
            emb_w=emb_w,
            state_in=state_in,
            w_se=w_se,
            h_proj=h_proj,
            joint_bias=joint_bias,
            state_out=state_out,
            emitted_out=emitted_out,
        )


def build_symm_pair_exchange(
    mapping,
    fallback: _PairExchange,
    *,
    max_rows: int = _SYMM_EXCHANGE_MAX_ROWS,
    use_pdl: Optional[bool] = None,
) -> Optional[SymmPairExchange]:
    """Build or fetch a cached 3-slot MNNVL ``SymmPairExchange`` for ``mapping``."""
    if (
        mapping is None
        or mapping.tp_size <= 1
        or mapping.tp_size > 32
        or mapping.world_size != mapping.tp_size
        or mapping.enable_attention_dp
        or mapping.has_cp()
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    dev_idx = torch.cuda.current_device()
    if torch.cuda.get_device_capability(dev_idx) not in ((10, 3), (10, 7)):
        return None
    use_pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
    key = (int(mapping.tp_rank), int(mapping.tp_size), int(dev_idx), use_pdl)
    cached = _SYMM_EXCHANGE_CACHE.get(key)
    if cached is not None:
        return cached

    import torch.distributed as dist

    if (
        not dist.is_initialized()
        or dist.get_world_size() != mapping.tp_size
        or dist.get_rank() != mapping.tp_rank
    ):
        return None

    import cutlass
    import cutlass.cute as cute
    import torch.distributed._symmetric_memory as symm_mem
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor

    from ..kernels import _symm_pair_exchange_kernel as _spk

    dev = torch.device("cuda", dev_idx)
    world = int(mapping.tp_size)
    rank = int(mapping.tp_rank)
    group = dist.group.WORLD
    name = getattr(group, "group_name", group)

    def _agree_all(exc: Optional[Exception]) -> bool:
        flag = torch.tensor([1 if exc is None else 0], dtype=torch.int32, device=dev)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
        if bool(flag.item()):
            return True
        logger.warning(
            f"SymmPairExchange unavailable ({exc or 'peer rank failed setup'}); "
            "falling back to AllReduce(AUTO)"
        )
        return False

    uc_buf, alloc_exc = None, None
    try:
        uc_buf = symm_mem.empty((_spk.PING_PONG, max_rows, world, 4), dtype=torch.int32, device=dev)
        uc_buf.fill_(_spk.SENTINEL_I32)
    except Exception as exc:  # noqa: BLE001
        alloc_exc = exc
    if not _agree_all(alloc_exc):
        return None

    peer_buffers = peer_ptrs = state = rdzv_exc = None
    mc = 0
    try:
        handle = symm_mem.rendezvous(uc_buf, group=name)
        peer_buffers = [
            handle.get_buffer(peer, uc_buf.shape, uc_buf.dtype) for peer in range(world)
        ]
        peer_ptrs = torch.tensor(
            [p.data_ptr() for p in peer_buffers], dtype=torch.int64, device=dev
        )
        state = torch.zeros(_spk.STATE_WORDS, dtype=torch.int32, device=dev)
        try:
            mc = int(getattr(handle, "multicast_ptr", 0) or 0)
        except Exception:  # noqa: BLE001
            mc = 0
    except Exception as exc:  # noqa: BLE001
        rdzv_exc = exc
    if not _agree_all(rdzv_exc):
        return None

    agreed = torch.tensor([1 if mc != 0 else 0], dtype=torch.int32, device=dev)
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
    use_mc = bool(agreed.item())
    mc_base = mc if use_mc else 0

    compiled = compiled_fused_step0 = compiled_fused_stepn = compile_exc = None
    try:
        with torch.cuda.device(dev):
            sym_rows, sym_cols = cute.sym_int(), cute.sym_int()
            sym_stride = cute.sym_int64()
            sym_k, sym_k_stride = cute.sym_int(), cute.sym_int64()
            fake_local = make_fake_tensor(
                cutlass.Float32, (sym_rows, sym_cols), stride=(sym_stride, 1), assumed_align=4
            )
            fake_out_p = make_fake_compact_tensor(
                cutlass.Float32, (sym_rows, 2), stride_order=(1, 0), assumed_align=4
            )
            fake_out_t = make_fake_compact_tensor(cutlass.Int64, (sym_rows,), assumed_align=8)
            fake_out_t32 = make_fake_tensor(
                cutlass.Int32, (sym_rows, sym_k), stride=(sym_k_stride, 1), assumed_align=4
            )
            fake_uc = make_fake_compact_tensor(
                cutlass.Int32,
                (_spk.PING_PONG, max_rows, world, 4),
                stride_order=(3, 2, 1, 0),
                assumed_align=16,
            )
            fake_ptrs = make_fake_compact_tensor(cutlass.Int64, (world,), assumed_align=8)
            fake_state = make_fake_compact_tensor(
                cutlass.Int32, (_spk.STATE_WORDS,), assumed_align=4
            )
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            kernel = _spk.SymmPairExchangeKernel(
                tp_rank=rank,
                world_size=world,
                max_rows=max_rows,
                use_multicast=use_mc,
                use_pdl=bool(use_pdl),
            )
            compiled = cute.compile(
                kernel,
                fake_local,
                cutlass.Int32(1),
                fake_out_p,
                fake_out_t,
                fake_out_t32,
                cutlass.Int32(0),
                cutlass.Int32(0),
                fake_uc,
                fake_ptrs,
                fake_state,
                cutlass.Int64(0),
                stream,
                options="--enable-tvm-ffi",
            )

            sym_v = cute.sym_int()
            sym_h_stride = cute.sym_int64()
            fake_emb = make_fake_compact_tensor(
                cutlass.BFloat16,
                (sym_v, _spk.MARKOV_RANK),
                stride_order=(1, 0),
                assumed_align=16,
            )
            fake_st = make_fake_compact_tensor(
                cutlass.BFloat16,
                (sym_rows, _spk.MARKOV_RANK),
                stride_order=(1, 0),
                assumed_align=16,
            )
            fake_wse = make_fake_compact_tensor(
                cutlass.BFloat16,
                (3 * _spk.MARKOV_RANK, 2 * _spk.MARKOV_RANK),
                stride_order=(1, 0),
                assumed_align=16,
            )
            fake_hproj = make_fake_tensor(
                cutlass.BFloat16,
                (sym_rows, 3 * _spk.MARKOV_RANK),
                stride=(sym_h_stride, 1),
                assumed_align=16,
            )
            fake_jbias = make_fake_compact_tensor(
                cutlass.BFloat16, (3 * _spk.MARKOV_RANK,), assumed_align=16
            )
            fake_scratch_tok = make_fake_compact_tensor(cutlass.Int32, (max_rows,), assumed_align=4)
            fused_args = (
                fake_local,
                cutlass.Int32(1),
                fake_out_t,
                fake_out_t32,
                cutlass.Int32(0),
                fake_emb,
                cutlass.Int32(1),
                fake_st,
                fake_wse,
                fake_hproj,
                fake_jbias,
                fake_st,
                fake_st,
                fake_uc,
                fake_ptrs,
                fake_state,
                fake_scratch_tok,
                cutlass.Int64(0),
                stream,
            )
            compiled_fused_step0 = cute.compile(
                _spk.FusedSymmExchangeMarkovGateKernel(
                    tp_rank=rank,
                    world_size=world,
                    max_rows=max_rows,
                    do_exchange=False,
                    use_multicast=use_mc,
                    use_pdl=use_pdl,
                ),
                *fused_args,
                options="--enable-tvm-ffi",
            )
            compiled_fused_stepn = cute.compile(
                _spk.FusedSymmExchangeMarkovGateKernel(
                    tp_rank=rank,
                    world_size=world,
                    max_rows=max_rows,
                    do_exchange=True,
                    use_multicast=use_mc,
                    use_pdl=use_pdl,
                ),
                *fused_args,
                options="--enable-tvm-ffi",
            )
        torch.cuda.synchronize(dev)
    except Exception as exc:  # noqa: BLE001
        compile_exc = exc
    if not _agree_all(compile_exc):
        return None

    ex = SymmPairExchange(
        tp_size=world,
        tp_rank=rank,
        max_rows=max_rows,
        uc_buf=uc_buf,
        peer_buffers=peer_buffers,
        peer_ptrs=peer_ptrs,
        state=state,
        multicast_base=mc_base,
        compiled=compiled,
        fallback=fallback,
        compiled_fused_step0=compiled_fused_step0,
        compiled_fused_stepn=compiled_fused_stepn,
    )
    _SYMM_EXCHANGE_CACHE[key] = ex
    return ex


def _reduce_exchanged_pairs(
    pairs: torch.Tensor,
    rows: int,
    n_slots: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    out = torch.empty((rows,), dtype=out_dtype, device=pairs.device)
    if rows > 0:
        _reduce_pairs_kernel[(triton.cdiv(rows, _REDUCE_BLOCK_ROWS),)](
            pairs,
            pairs.stride(0),
            rows,
            n_slots,
            out,
            BLOCK_ROWS=_REDUCE_BLOCK_ROWS,
            BLOCK_SLOTS=triton.next_power_of_2(n_slots),
            num_warps=4,
        )
    return out


def shard_argmax_softcap(
    local: torch.Tensor,
    col_base: int,
    exchange: _PairExchange,
    out_dtype: torch.dtype = torch.int64,
    softcap: Optional[float] = None,
) -> torch.Tensor:
    """Global argmax over vocab shard logits ``[rows, shard]`` with optional exact soft-cap."""
    assert local.dim() == 2 and local.stride(-1) == 1
    rows, n_cols = local.shape
    layout = exchange.layout(rows, n_cols, local.device)
    if rows > 0:
        local_argmax_softcap(local, col_base, layout, softcap=softcap)
    if isinstance(exchange, SymmPairExchange):
        return exchange.exchange_argmax(layout, out_dtype)
    pairs, n_slots = exchange.exchange(layout)
    return _reduce_exchanged_pairs(pairs, rows, n_slots, out_dtype)


def _default_rnn_markov_gate(
    joint: torch.Tensor, state: Optional[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    gate, candidate, emitted = joint.chunk(3, dim=-1)
    if state is None:
        state = torch.zeros_like(gate)
    gate = torch.sigmoid(gate)
    return gate * state + (1 - gate) * torch.tanh(candidate), torch.tanh(emitted)


# FusedSymmExchangeMarkovGateKernel is a warp-GEMV that re-reads W_se per 4-row tile, so its
# latency scales linearly with num_reqs; keep the fused chain at low batch sizes (<= 16).
_FUSED_MARKOV_MAX_REQS = 16


def _default_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    return F.linear(x, weight, bias)


def rnn_markov_chain_tokens(
    block_logits: torch.Tensor,
    first_prev_tokens: torch.Tensor,
    hidden_states: torch.Tensor,
    markov_embedding: torch.Tensor,
    markov_joint: torch.Tensor,
    markov_joint_bias: torch.Tensor,
    markov_output_rows: torch.Tensor,
    col_base: int,
    exchange: _PairExchange,
    *,
    softcap: Optional[float] = None,
    biased_out: Optional[torch.Tensor] = None,
    need_final_tokens: bool = True,
    linear_fn: Optional[
        Callable[[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor]
    ] = None,
    gate_fn: Optional[
        Callable[[torch.Tensor, Optional[torch.Tensor]], tuple[torch.Tensor, torch.Tensor]]
    ] = None,
    markov_joint_se: Optional[torch.Tensor] = None,
    h_proj: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Vocab-parallel greedy RNN-Markov block chain over shard block logits."""
    num_reqs, block_size, n_cols = block_logits.shape
    device = block_logits.device
    tokens = torch.empty((num_reqs, block_size), dtype=torch.int32, device=device)
    if num_reqs == 0 or block_size == 0:
        return tokens
    assert markov_embedding.is_contiguous() and block_logits.stride(-1) == 1
    _, rank = markov_embedding.shape
    hidden_dim = hidden_states.shape[-1]
    lin = _default_linear if linear_fn is None else linear_fn
    gate = _default_rnn_markov_gate if gate_fn is None else gate_fn

    # Fused MNNVL fast path: pre-projected h_proj + fused
    # SymmPairExchange/reduce_input/W_se/MarkovGate + direct final-token store.
    if (
        markov_joint_se is not None
        and h_proj is not None
        and markov_joint_bias is not None
        and biased_out is None
        and rank == 512
        and device.type == "cuda"
        and block_logits.dtype == torch.bfloat16
        and markov_output_rows.dtype == torch.bfloat16
        and markov_output_rows.is_contiguous()
        and isinstance(exchange, SymmPairExchange)
        and num_reqs <= _FUSED_MARKOV_MAX_REQS
        and exchange._uses_symm(num_reqs, device)
        and exchange.compiled_fused_step0 is not None
        and exchange.compiled_fused_stepn is not None
    ):
        anchor_i64 = (
            first_prev_tokens
            if first_prev_tokens.dtype == torch.int64 and first_prev_tokens.is_contiguous()
            else first_prev_tokens.to(torch.int64).contiguous()
        )
        layout = exchange.layout(num_reqs, n_cols, device)
        pair_buf = layout.buffer
        out_splits = layout.splits

        state_a = torch.empty((num_reqs, rank), dtype=torch.bfloat16, device=device)
        state_b = torch.empty((num_reqs, rank), dtype=torch.bfloat16, device=device)
        emitted = torch.empty((num_reqs, rank), dtype=torch.bfloat16, device=device)
        cur_state = state_a
        next_state = state_b

        for step in range(block_size):
            exchange.fused_markov_step(
                do_exchange=step > 0,
                local_pairs=pair_buf,
                splits=out_splits,
                anchor_tok=anchor_i64,
                tokens_out=tokens,
                write_col=step - 1 if step > 0 else 0,
                emb_w=markov_embedding,
                state_in=cur_state,
                w_se=markov_joint_se,
                h_proj=h_proj[:, step],
                joint_bias=markov_joint_bias,
                state_out=next_state,
                emitted_out=emitted,
            )
            cur_state, next_state = next_state, cur_state
            step_logits = block_logits[:, step]
            local_bias = lin(emitted, markov_output_rows, None)
            rnn_markov_add_local_argmax(
                step_logits,
                local_bias,
                col_base,
                layout,
                softcap=softcap,
                biased_out=None,
            )
        if need_final_tokens:
            exchange.exchange_argmax_into(layout, tokens, block_size - 1)
        return tokens

    joint_in = hidden_states.new_empty((num_reqs, 2 * rank + hidden_dim))
    layout = exchange.layout(num_reqs, n_cols, device)
    use_fused_gate_bias = (
        markov_joint_bias is not None
        and device.type == "cuda"
        and getattr(type(gate), "__name__", "") == "TritonMarkovGate"
    )
    can_direct_final = (
        need_final_tokens
        and isinstance(exchange, SymmPairExchange)
        and layout.zero_width == 0
        and exchange._uses_symm(num_reqs, device)
    )
    state: Optional[torch.Tensor] = None
    pairs: torch.Tensor = first_prev_tokens
    n_slots = 1
    total_steps = block_size + (1 if (need_final_tokens and not can_direct_final) else 0)
    for step in range(total_steps):
        build_input = step < block_size
        step_hidden = hidden_states[:, step] if build_input else hidden_states[:, 0]
        rnn_markov_reduce_input(
            pairs,
            n_slots,
            first_prev_tokens,
            markov_embedding,
            state,
            step_hidden,
            joint_in,
            tokens,
            step,
            from_anchor=step == 0,
            build_input=build_input,
        )
        if not build_input:
            break
        if use_fused_gate_bias:
            joint = lin(joint_in, markov_joint, None)
            state, emitted = gate(joint, state, bias=markov_joint_bias)
        else:
            joint = lin(joint_in, markov_joint, markov_joint_bias)
            state, emitted = gate(joint, state)
        step_logits = block_logits[:, step]
        local_bias = lin(emitted, markov_output_rows, None)
        step_biased = None if biased_out is None else biased_out[:, step]
        rnn_markov_add_local_argmax(
            step_logits,
            local_bias,
            col_base,
            layout,
            softcap=softcap,
            biased_out=step_biased,
        )
        if step + 1 < block_size:
            pairs, n_slots = exchange.exchange(layout)
        elif need_final_tokens:
            if can_direct_final:
                exchange.exchange_argmax_into(layout, tokens, block_size - 1)
            else:
                pairs, n_slots = exchange.exchange(layout)
    return tokens


class SoftcapVocabParallelHead(VocabParallelHead):
    """``VocabParallelHead`` with exact fused tanh soft-capping and RNN-Markov drafting."""

    _h_proj_hook: Optional[Callable[[torch.Tensor], tuple[torch.Tensor, torch.cuda.Event]]] = None
    _pending_h_proj: Optional[torch.Tensor] = None
    _pending_h_proj_event: Optional[torch.cuda.Event] = None
    _pending_h_proj_ptr: int = 0
    _pending_h_proj_numel: int = 0

    def __init__(
        self,
        lm_head: object,
        *,
        softcap: Optional[float] = None,
        gather_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        use_pdl: Optional[bool] = None,
    ) -> None:
        super().__init__(lm_head)
        self._use_pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
        symm_ex = build_symm_pair_exchange(lm_head.mapping, self._exchange, use_pdl=self._use_pdl)
        if symm_ex is not None:
            self._exchange = symm_ex
        self.softcap: Optional[float] = float(softcap) if softcap else None
        self._gather_fn = gather_fn
        self._last_local_hidden: Optional[torch.Tensor] = None
        self._h_proj_hook = None
        self._pending_h_proj = None
        self._pending_h_proj_event = None
        self._pending_h_proj_ptr = 0
        self._pending_h_proj_numel = 0
        if self.softcap is not None:
            logger.info(
                f"Softcap vocab-parallel LM-head token selection: "
                f"tp={lm_head.mapping.tp_size}, shard={self.shard_width}, "
                f"vocab={self.vocab_size}, softcap={self.softcap}, "
                f"symm_exchange={isinstance(self._exchange, SymmPairExchange)}"
            )

    def bind_draft_h_proj(
        self, hook: Optional[Callable[[torch.Tensor], tuple[torch.Tensor, torch.cuda.Event]]]
    ) -> None:
        """Register an async side-stream ``hidden @ W_h^T`` hook overlapped with ``local_logits``."""
        self._h_proj_hook = hook

    def drain_pending_h_proj(self) -> None:
        """Wait for and clear any unconsumed side-stream ``h_proj`` event."""
        ev = self._pending_h_proj_event
        if ev is not None:
            torch.cuda.current_stream().wait_event(ev)
        self._pending_h_proj = None
        self._pending_h_proj_event = None
        self._pending_h_proj_ptr = 0
        self._pending_h_proj_numel = 0

    def maybe_upgrade_symm_exchange(self) -> None:
        """Upgrade ``_exchange`` to :class:`SymmPairExchange` once the process group is ready."""
        if isinstance(self._exchange, SymmPairExchange):
            return
        symm_ex = build_symm_pair_exchange(
            self.lm_head.mapping, self._exchange, use_pdl=self._use_pdl
        )
        if symm_ex is not None:
            self._exchange = symm_ex
            logger.info(
                f"Softcap vocab-parallel LM-head upgraded to SymmPairExchange: "
                f"tp={self.lm_head.mapping.tp_size}, multicast={symm_ex.multicast_base != 0}"
            )

    @property
    def exchange(self) -> _PairExchange:
        """The TP pair exchange backing this vocab-parallel head."""
        return self._exchange

    def local_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's ``[rows, shard]`` logits; remembers ``hidden_states`` for RNN-Markov."""
        self._last_local_hidden = hidden_states
        hook = self._h_proj_hook
        if (
            hook is not None
            and hidden_states.is_cuda
            and hidden_states.ndim == 2
            and hidden_states.shape[0] > 0
            and isinstance(self._exchange, SymmPairExchange)
        ):
            self.drain_pending_h_proj()
            h_proj, ev = hook(hidden_states)
            if h_proj is not None:
                self._pending_h_proj = h_proj
                self._pending_h_proj_event = ev
                self._pending_h_proj_ptr = int(hidden_states.data_ptr())
                self._pending_h_proj_numel = int(hidden_states.numel())
        return self.lm_head.apply_linear(hidden_states, self.lm_head.bias)

    def consume_last_h_proj(self, hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
        """Wait for and return the overlapped ``h_proj`` matching ``hidden_states``, if any."""
        h_proj = self._pending_h_proj
        ev = self._pending_h_proj_event
        matched = (
            h_proj is not None
            and int(hidden_states.data_ptr()) == self._pending_h_proj_ptr
            and int(hidden_states.numel()) == self._pending_h_proj_numel
        )
        if ev is not None:
            torch.cuda.current_stream().wait_event(ev)
        if matched and h_proj.is_cuda and not torch.cuda.is_current_stream_capturing():
            h_proj.record_stream(torch.cuda.current_stream())
        self._pending_h_proj = None
        self._pending_h_proj_event = None
        self._pending_h_proj_ptr = 0
        self._pending_h_proj_numel = 0
        return h_proj if matched else None

    def consume_last_local_hidden(self) -> Optional[torch.Tensor]:
        """Return and clear the hidden states passed to the preceding :meth:`local_logits` call."""
        hidden = self._last_local_hidden
        self._last_local_hidden = None
        return hidden

    def shard_logits(self, hidden_states: torch.Tensor) -> VocabShardedLogits:
        """This rank's target logits of ``hidden_states``, wrapped for a spec worker."""
        local = self.lm_head.apply_linear(hidden_states, self.lm_head.bias)
        return VocabShardedLogits(self, local)

    def gather_logits(self, local: torch.Tensor) -> torch.Tensor:
        """The gathered ``[rows, vocab]`` float32 (optionally soft-capped) logits."""
        if self._gather_fn is not None:
            return self._gather_fn(local)
        logits = allgather(local, self.lm_head.mapping, dim=-1).float()
        if self.softcap is not None:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits

    def argmax(self, local: torch.Tensor, out_dtype: torch.dtype = torch.int64) -> torch.Tensor:
        """Global argmax over the vocab of shard logits ``[rows, shard]``."""
        if self.softcap is None:
            return super().argmax(local, out_dtype=out_dtype)
        return shard_argmax_softcap(
            local, self.col_base, self._exchange, out_dtype, softcap=self.softcap
        )

    def sample(
        self,
        local: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        greedy_threshold: float,
    ) -> torch.Tensor:
        """One temperature-only draw per row of shard logits ``[rows, shard]``."""
        if self.softcap is None:
            return super().sample(local, temperatures, seeds, offsets, greedy_threshold)
        assert local.dim() == 2 and local.stride(-1) == 1
        rows, n_cols = local.shape
        layout = self._exchange.layout(rows, n_cols, local.device)
        if rows > 0:
            local_sample_softcap(
                local,
                self.col_base,
                layout,
                temperatures,
                seeds,
                offsets,
                greedy_threshold,
                softcap=self.softcap,
            )
        if isinstance(self._exchange, SymmPairExchange):
            return self._exchange.exchange_argmax(layout, torch.int64)
        pairs, n_slots = self._exchange.exchange(layout)
        return _reduce_exchanged_pairs(pairs, rows, n_slots, torch.int64)

    def rnn_markov_tokens(
        self,
        local_block: torch.Tensor,
        first_prev_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        markov_embedding: torch.Tensor,
        markov_joint: torch.Tensor,
        markov_joint_bias: torch.Tensor,
        markov_output: torch.Tensor,
        *,
        linear_fn: Optional[
            Callable[[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor]
        ] = None,
        gate_fn: Optional[
            Callable[[torch.Tensor, Optional[torch.Tensor]], tuple[torch.Tensor, torch.Tensor]]
        ] = None,
        markov_joint_se: Optional[torch.Tensor] = None,
        h_proj: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Greedy DSpark RNN-Markov block draft tokens from shard block logits."""
        w_out_rows = (
            markov_output
            if markov_output.shape[0] == self.shard_width
            else markov_output[self.col_base : self.col_base + self.shard_width]
        )
        return rnn_markov_chain_tokens(
            local_block,
            first_prev_tokens,
            hidden_states,
            markov_embedding,
            markov_joint,
            markov_joint_bias,
            w_out_rows,
            self.col_base,
            self._exchange,
            softcap=self.softcap,
            linear_fn=linear_fn,
            gate_fn=gate_fn,
            markov_joint_se=markov_joint_se,
            h_proj=h_proj,
        )

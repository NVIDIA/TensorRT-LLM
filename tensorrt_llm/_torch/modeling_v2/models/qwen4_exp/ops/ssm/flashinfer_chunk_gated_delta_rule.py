# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chunked gated delta rule on FlashInfer's Blackwell kernel: the GDN prefill core.

Wraps the in-tree module callable
``tensorrt_llm._torch.modules.fla.flashinfer_chunk.chunk_gated_delta_rule``
(tier-2 sourcing), the adapter in front of the installed FlashInfer's
``flashinfer.chunk_gated_delta_rule`` (CuTe-DSL tcgen05 kernel on sm_100/103).
One call is: ``g -> exp(g)``, a Triton gather of the indexed pool slots into a
packed ``[N, HV, V, K]`` buffer in the pool's dtype (the sm_100/103 kernel keeps
the state in fp32 inside and reads and writes it in that dtype), the FlashInfer
kernel, and a Triton scatter of the final states back into the same slots.
Call-compatible with the vendored Triton ``chunk_gated_delta_rule``
(``modules/fla/chunk``).

FlashInfer API: ``flashinfer.chunk_gated_delta_rule`` (``flashinfer.gdn_prefill``),
reached through the adapter above. With ``has_initial_state`` the call is the same
sequence in this module, its gather a Triton kernel that writes zeros for a sequence
carrying nothing instead of reading its slot, so the caller need not zero the slot first.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS
from tensorrt_llm._torch.modules.fla.flashinfer_chunk import _aligned_rows
from tensorrt_llm._torch.modules.fla.flashinfer_chunk import (
    chunk_gated_delta_rule as _fi_chunk_gated_delta_rule,
)
from tensorrt_llm._torch.modules.fla.fused_state_io import cast_scatter_fp32_vk_to_vk
from tensorrt_llm.logger import logger

#: qwen3.8-flash-next-nvfp4's Gated DeltaNet at tp1: (H, HV, K, V) -- 16 q/k
#: heads, 48 v heads, head dims 128.
QWEN38_GEOMETRY = (16, 48, 128, 128)
#: Largest recurrent-pool slot count the cache manager allocates for
#: qwen3.8-flash-next-nvfp4.
ENGINE_SLOTS = 461


#: A tp4/tep4 rank's Gated DeltaNet: tp1's 16 key / 48 value heads split four ways, the
#: key-to-value head ratio (3) unchanged. A dep4 rank keeps `QWEN38_GEOMETRY`.
RANK4_GEOMETRY = (4, 12, 128, 128)
#: Per-rank recurrent-pool slot counts of `Qwen4ExpHybridCacheManager` on this checkpoint
#: at bf16 KV and state, KV fraction 0.6, `max_batch_size` 128, `max_seq_len` 9216, TRTLLM
#: MoE and the n-gram table host-resident (the PLE and GDN pools share one slot space). The
#: V2 manager sizes the pool from the rank's memory budget, not from `max_batch_size`; a
#: dep4 rank keeps every GDN head, so it holds fewer slots than a tep4 rank.
TEP4_SLOTS = 1874
DEP4_SLOTS = 850
#: tp4 has no measured count. A tp4 rank's GDN state per slot is a tep4 rank's, so tep4's
#: count stands in for it.
TP4_SLOTS = TEP4_SLOTS
#: GDN layers whose states share one slot page in the stock manager (48 layers, every
#: 4th full attention): the pool one layer receives is a view whose slot stride is 36
#: `[HV, V, K]` states, so a tep4 rank's last slot starts 1.3e10 elements past the base.
PAGE_LAYERS = 36


def _engine_slots(num_seqs: int) -> tuple[int, ...]:
    """`num_seqs` distinct slots of the engine pool, slot 0 and the last live."""
    return ((0, ENGINE_SLOTS - 1) + tuple(i * 13 + 4 for i in range(num_seqs)))[:num_seqs]


def _rank_slots(num_seqs: int, slots: int) -> tuple[int, ...]:
    """`num_seqs` distinct slots of a `slots`-slot pool: the last and the first, then a
    stride-37 walk over the interior (37 is coprime to 1874 - 2 and 850 - 2)."""
    rest = tuple((i * 37 + 4) % (slots - 2) + 1 for i in range(max(num_seqs - 2, 0)))
    picked = ((slots - 1, 0) + rest)[:num_seqs]
    assert len(set(picked)) == num_seqs
    return picked


def _rank_cell(why: str, geometry, seqlens, slots: int, initial, fi_path) -> Cell:
    """The target's call (`PrefillTarget._gdn_core`) at one rank's pool: the stock
    manager's bf16 state page at the member's slot count, the layer's view of it, a
    prefix view of a wider output buffer, `has_initial_state`, `linear_gate`. `fi_path` is
    the FlashInfer kernel the call reaches -- `cp` (the context-parallel pipeline),
    `chunked` or `inplace` -- on every served GPU, or a `{(major, minor): path}` map where
    FlashInfer's SM-count heuristic picks differently."""
    return Cell(
        why=why,
        spec=dict(
            geometry=geometry,
            seqlens=seqlens,
            slots=slots,
            page_layers=PAGE_LAYERS,
            indices=_rank_slots(len(seqlens), slots),
            pool_dtype=torch.bfloat16,
            output="slice",
            initial=initial,
            linear_gate=True,
            fi_path=fi_path,
        ),
    )


#: Elements of a `[V, K]` state plane a gather program copies.
_GATHER_BLOCK = 4096


@triton.jit
def _gather_carried_states_kernel(
    pool_ptr,
    dst_ptr,
    slot_ptr,
    init_ptr,
    stride_ps,
    stride_ph,
    stride_pv,
    stride_pk,
    H: tl.constexpr,
    K: tl.constexpr,
    PLANE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program: `BLOCK` elements of sequence `n`'s head `h` plane, into the packed
    `[N, H, V, K]` buffer: the pool row `slot_ptr[n]` when `init_ptr[n]`, else +0.0 (the
    pool row is not read)."""
    n = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask = i < PLANE
    dst = dst_ptr + (n.to(tl.int64) * H + h) * PLANE + i
    if tl.load(init_ptr + n) != 0:
        slot = tl.load(slot_ptr + n).to(tl.int64)
        src = (
            pool_ptr + slot * stride_ps + h * stride_ph + (i // K) * stride_pv + (i % K) * stride_pk
        )
        tl.store(dst, tl.load(src, mask=mask), mask=mask)
    else:
        tl.store(dst, tl.zeros([BLOCK], dtype=dst_ptr.dtype.element_ty), mask=mask)


def _gather_carried_states(
    pool: torch.Tensor, indices: torch.Tensor, has_initial_state: torch.Tensor
) -> torch.Tensor:
    """`[N, H, V, K]` in the pool's dtype: `pool[indices[n]]` for a carried sequence, zeros
    for a fresh one."""
    num_seqs = indices.shape[0]
    _, h, v, k = pool.shape
    out = torch.empty(num_seqs, h, v, k, dtype=pool.dtype, device=pool.device)
    _gather_carried_states_kernel[(num_seqs, h, triton.cdiv(v * k, _GATHER_BLOCK))](
        pool, out, indices, has_initial_state, *pool.stride(),
        H=h, K=k, PLANE=v * k, BLOCK=_GATHER_BLOCK, num_warps=4,
    )  # fmt: skip
    return out


#: Context tokens up to which a `has_initial_state` call runs in place over the pool: one
#: chunk (64 tokens) a sequence at most, where FlashInfer's chunked kernel is a single
#: launch and its context-parallel pipeline (five launches plus the gather and the scatter)
#: buys nothing.
INPLACE_MAX_TOKENS = 64


@triton.jit
def _zero_fresh_states_kernel(
    pool_ptr,
    slot_ptr,
    init_ptr,
    stride_ps,
    stride_ph,
    stride_pv,
    stride_pk,
    K: tl.constexpr,
    PLANE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program: `BLOCK` elements of sequence `n`'s head `h` plane of the pool row
    `slot_ptr[n]`, zeroed when `init_ptr[n]` is false; a carried sequence's row is not
    touched."""
    n = tl.program_id(0)
    if tl.load(init_ptr + n) == 0:
        h = tl.program_id(1)
        i = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
        slot = tl.load(slot_ptr + n).to(tl.int64)
        dst = (
            pool_ptr + slot * stride_ps + h * stride_ph + (i // K) * stride_pv + (i % K) * stride_pk
        )
        tl.store(dst, tl.zeros([BLOCK], dtype=pool_ptr.dtype.element_ty), mask=i < PLANE)


def _chunk_inplace(
    q, k, v, g, beta, scale, pool, indices, has_initial_state, cu_seqlens, output, linear_gate,
    all_carried=False,
) -> torch.Tensor:  # fmt: skip
    """The short in-place indexed call: the fresh sequences' pool rows zeroed (one launch),
    then FlashInfer's chunked kernel (`use_cp=False`) reading and writing the named rows of
    the pool itself (`state_indices`, `output_state` the pool): no packed copy in or out."""
    import flashinfer

    num_seqs = indices.shape[0]
    _, h, v_dim, k_dim = pool.shape
    # `all_carried`: the caller knows on the host that every sequence carries a state, so
    # the launch that zeroes the fresh ones would touch nothing.
    if not all_carried:
        _zero_fresh_states_kernel[(num_seqs, h, triton.cdiv(v_dim * k_dim, _GATHER_BLOCK))](
            pool, indices, has_initial_state, *pool.stride(),
            K=k_dim, PLANE=v_dim * k_dim, BLOCK=_GATHER_BLOCK, num_warps=4,
        )  # fmt: skip
    q3, k3, v3 = q.squeeze(0).contiguous(), k.squeeze(0).contiguous(), v.squeeze(0).contiguous()
    out = (
        output.squeeze(0)
        if output is not None
        else q3.new_empty(q3.shape[0], v3.shape[1], v3.shape[2])
    )
    flashinfer.chunk_gated_delta_rule(
        q=q3,
        k=k3,
        v=v3,
        g=g.squeeze(0) if linear_gate else torch.exp(g.squeeze(0)),
        beta=beta.squeeze(0).to(torch.float32),
        scale=scale,
        initial_state=pool,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        output=out,
        output_state=pool,
        use_cp=False,
        state_indices=indices,
    )
    return out.unsqueeze(0)


_ASYM_STREAMS: dict[int, torch.cuda.Stream] = {}
_ASYM_STATE_BUFS: dict[int, tuple] = {}
_ASYM_CU_BUFS: OrderedDict[tuple, tuple] = OrderedDict()
_ASYM_LOGGED: set[tuple] = set()
_ASYM_MIN_TOKENS = 10240


#: Opt-in asymmetric 4-chunk context GDN overlap for single-request long chunks (default off;
#: set =1 only for isolated single-sequence prefill benchmarking).
_CTX_GDN_ASYM_CP = os.environ.get("TRTLLM_QWEN4_EXP_CTX_GDN_ASYM_CP", "0") == "1"


def _try_asym_cp_gdn_unbal(q3, k3, v3, g2, beta2, scale, packed, out, final, cu_seqlens) -> bool:
    """Unbalanced 4-chunk asymmetric overlap GDN CP for single-sequence long CTX chunks (SM10x, HV=48, D=128).
    Stage 1 concurrently runs Chunk 0 [0:L0] (L0 ≈ T/3, 48 CTAs) on main_stream and
    TPrecompute + MNPrecompute on Chunks 1&2 [L0:L0+2*Lm] (Lm ≈ 2T/9, 96 CTAs) on side_stream (144/152 SMs).
    Bridge computes exact H_2, H_3 via SM100 fixup (all internal bridge states kept strictly in FP32).
    Stage 2 runs ONE nseq=3 chunk_gated_delta_rule_sm100 on Chunks 1,2,3 (144/152 SMs)."""
    if not _CTX_GDN_ASYM_CP:
        return False
    if cu_seqlens.numel() != 2:
        return False
    T, HV, D = v3.shape
    if (
        T < _ASYM_MIN_TOKENS
        or HV != 48
        or D != 128
        or q3.shape[2] != 128
        or k3.shape[2] != 128
        or q3.dtype != torch.bfloat16
        or k3.dtype != torch.bfloat16
        or v3.dtype != torch.bfloat16
        or not out.is_contiguous()
    ):
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    dev = q3.device
    if torch.cuda.get_device_capability(dev)[0] != 10:
        return False
    L0 = ((T // 3) // 64) * 64
    Lm = (((T - L0) // 3) // 64) * 64
    mid_len = 2 * Lm
    rem_len = T - L0
    if L0 < 64 or Lm < 64 or (T - L0 - mid_len) < 64:
        return False

    from flashinfer.gdn_kernels.blackwell.gdn_cp_prefill import (
        cp_delta_rule_fixup_dsl_sm100,
        cp_delta_rule_mn_precompute_dsl_sm100,
        cp_delta_rule_t_precompute_dsl_sm100,
    )
    from flashinfer.gdn_kernels.blackwell.gdn_prefill import chunk_gated_delta_rule_sm100

    sc = (D**-0.5) if scale is None else float(scale)
    di = dev.index if dev.index is not None else 0
    side_stream = _ASYM_STREAMS.get(di)
    if side_stream is None:
        side_stream = _ASYM_STREAMS[di] = torch.cuda.Stream(device=dev)

    # Per-device FP32 state buffers (shape independent of T -> zero thrashing on variable AgentX chunks)
    st_bufs = _ASYM_STATE_BUFS.get(di)
    if st_bufs is None:
        h1_buf = torch.empty((1, HV, D, D), dtype=torch.float32, device=dev)
        h_s2_in = torch.empty((3, HV, D, D), dtype=torch.float32, device=dev)
        h_s2_out = torch.empty((3, HV, D, D), dtype=torch.float32, device=dev)
        st_bufs = _ASYM_STATE_BUFS[di] = (h1_buf, h_s2_in, h_s2_out)
    h1_buf, h_s2_in, h_s2_out = st_bufs

    bkey = (di, T, L0, Lm)
    cu_bufs = _ASYM_CU_BUFS.get(bkey)
    if cu_bufs is None:
        if len(_ASYM_CU_BUFS) >= 64:
            _ASYM_CU_BUFS.popitem(last=False)
        cu0 = torch.tensor([0, L0], dtype=torch.int32, device=dev)
        cu_mid = torch.tensor([0, mid_len], dtype=torch.int32, device=dev)
        cu_s2 = torch.tensor([0, Lm, 2 * Lm, rem_len], dtype=torch.int32, device=dev)
        cu_bufs = _ASYM_CU_BUFS[bkey] = (cu0, cu_mid, cu_s2)
    else:
        _ASYM_CU_BUFS.move_to_end(bkey)
    cu0, cu_mid, cu_s2 = cu_bufs

    lkey = (di, T)
    if lkey not in _ASYM_LOGGED:
        _ASYM_LOGGED.add(lkey)
        logger.info(
            f"ctx gdn asym 4-chunk CP (fp32 state bridge) engaged: T={T} L0={L0} Lm={Lm} Lt={T - L0 - 2 * Lm}"
        )

    init_fp32 = packed if packed.dtype == torch.float32 else packed.float()
    g2c = g2.contiguous()
    b2c = beta2.contiguous()
    main_stream = torch.cuda.current_stream(dev)
    side_stream.wait_stream(main_stream)

    k_mid = k3[L0 : L0 + mid_len]
    v_mid = v3[L0 : L0 + mid_len]
    g_mid = g2c[L0 : L0 + mid_len]
    b_mid = b2c[L0 : L0 + mid_len]
    cu_mid.record_stream(side_stream)
    k_mid.record_stream(side_stream)
    v_mid.record_stream(side_stream)
    g_mid.record_stream(side_stream)
    b_mid.record_stream(side_stream)
    with torch.cuda.stream(side_stream):
        t_mid = cp_delta_rule_t_precompute_dsl_sm100(
            k_mid,
            b_mid,
            cu_mid,
            mid_len,
            max_seqlen=mid_len,
            _skip_check=True,
            _device=dev,
        )
        tr_mid, st_mid = cp_delta_rule_mn_precompute_dsl_sm100(
            k_mid,
            v_mid,
            t_mid,
            g_mid,
            cu_mid,
            mid_len,
            cp_chunk_len=Lm,
            max_seqlen=mid_len,
            _skip_check=True,
            _device=dev,
        )
        t_mid.record_stream(side_stream)
        tr_mid.record_stream(main_stream)
        st_mid.record_stream(main_stream)

    chunk_gated_delta_rule_sm100(
        q3[:L0],
        k3[:L0],
        v3[:L0],
        g2c[:L0],
        b2c[:L0],
        output=out[:L0],
        cu_seqlens=cu0,
        initial_state=init_fp32,
        output_state=h1_buf,
        scale=sc,
    )

    main_stream.wait_stream(side_stream)
    fixed = cp_delta_rule_fixup_dsl_sm100(
        tr_mid,
        st_mid,
        cu_mid,
        mid_len,
        cp_chunk_len=Lm,
        initial_state=h1_buf,
        output_state=None,
        _skip_check=True,
        _device=dev,
    )
    h_s2_in[0].copy_(h1_buf[0])
    h_s2_in[1:].copy_(fixed)
    chunk_gated_delta_rule_sm100(
        q3[L0:],
        k3[L0:],
        v3[L0:],
        g2c[L0:],
        b2c[L0:],
        output=out[L0:],
        cu_seqlens=cu_s2,
        initial_state=h_s2_in,
        output_state=h_s2_out,
        scale=sc,
    )
    final[0].copy_(h_s2_out[-1].to(packed.dtype))
    return True


def _chunk_carried(
    q, k, v, g, beta, scale, pool, indices, has_initial_state, cu_seqlens, output, linear_gate
) -> torch.Tensor:
    """The in-place indexed call of the adapter, its gather `_gather_carried_states`: the
    packed states in the pool's dtype (the sm_100/103 kernel keeps fp32 inside), FlashInfer's
    kernel (`g` exponentiated first unless `linear_gate`), and the fused scatter of the final
    states into the same slots."""
    import flashinfer

    q3, k3, v3 = q.squeeze(0).contiguous(), k.squeeze(0).contiguous(), v.squeeze(0).contiguous()
    packed = _gather_carried_states(pool, indices, has_initial_state)
    out = (
        output.squeeze(0)
        if output is not None
        else q3.new_empty(q3.shape[0], v3.shape[1], v3.shape[2])
    )
    final = torch.empty_like(packed)
    g2 = g.squeeze(0) if linear_gate else torch.exp(g.squeeze(0))
    beta2 = beta.squeeze(0).to(torch.float32)
    if not _try_asym_cp_gdn_unbal(q3, k3, v3, g2, beta2, scale, packed, out, final, cu_seqlens):
        flashinfer.chunk_gated_delta_rule(
            q=q3,
            k=k3,
            v=v3,
            g=g2,
            beta=beta2,
            scale=scale,
            initial_state=packed,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=False,
            output=out,
            output_state=final,
        )
    cast_scatter_fp32_vk_to_vk(final, pool, indices)
    return out.unsqueeze(0)


def flashinfer_chunk_gdn_inforward_split(
    q, k, v, g, beta, pool, *, cu_seqlens, gather, has_initial_state, main_rows, live,
    tail_tok, cu_tail, tail_slots, stage, stage_rows, stage_idx, output,
    tail_lo=-1, tail_hi=-1,
) -> torch.Tensor:  # fmt: skip
    """A context-only chunk whose planned sequences end with an in-forward snapshot split
    (`GDNMambaMetadata.inforward_split`): what two context iterations compute, the chunk up to
    the snapshot point P and then the tail `[P, prompt end)`, in one forward.

    `cu_seqlens` cuts every planned sequence at P, its tail a sequence of its own that starts
    from zeros (`has_initial_state` false at its row of `gather`) and whose result is
    discarded. The first pass is `_chunk_carried` over those sequences with the final states
    of the real ones (`main_rows`) scattered to their slots `live`: the state at P. That
    state is copied to the staging rows (`tail_slots`, int64, to `stage_rows`) and the tails
    (`tail_tok` rows, `cu_tail`) are recomputed from it THERE by `_chunk_inplace`
    (`stage_idx`: the staging rows in the pool's index dtype), the call a tail iteration of
    its own makes, their outputs replacing the first pass's. Every tail carries a state, so
    the launch that zeroes fresh ones is skipped. When exactly one sequence is split its
    tail is the row slice `[tail_lo, tail_hi)`. Only unaligned gate slices need copies.
    `(-1, -1)` takes the gathers.

    On return each planned slot holds the state at P, which the cache manager commits, and
    `stage[stage_rows]` the state at the prompt end, which it copies back into the slot
    after the commit (`finish_inforward_snapshots`). `g` is the linear gate.
    """
    import flashinfer

    q3, k3, v3 = q.squeeze(0).contiguous(), k.squeeze(0).contiguous(), v.squeeze(0).contiguous()
    g3, beta3 = g.squeeze(0), beta.squeeze(0).to(torch.float32)
    packed = _gather_carried_states(pool, gather, has_initial_state)
    out = output.squeeze(0)
    final = torch.empty_like(packed)
    flashinfer.chunk_gated_delta_rule(
        q=q3,
        k=k3,
        v=v3,
        g=g3,
        beta=beta3,
        scale=None,
        initial_state=packed,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        output=out,
        output_state=final,
    )
    cast_scatter_fp32_vk_to_vk(final.index_select(0, main_rows), pool, live)
    # The slots now hold the state at P and keep it: the tail advances the staged copy.
    stage.index_copy_(0, stage_rows, pool.index_select(0, tail_slots))
    if tail_lo >= 0:
        _chunk_inplace(
            q3[tail_lo:tail_hi].unsqueeze(0), k3[tail_lo:tail_hi].unsqueeze(0),
            v3[tail_lo:tail_hi].unsqueeze(0), _aligned_rows(g3, tail_lo, tail_hi).unsqueeze(0),
            _aligned_rows(beta3, tail_lo, tail_hi).unsqueeze(0),
            None, stage, stage_idx, None, cu_tail, out[tail_lo:tail_hi].unsqueeze(0), True,
            all_carried=True,
        )  # fmt: skip
    else:
        tail_out = _chunk_inplace(
            q3.index_select(0, tail_tok).unsqueeze(0),
            k3.index_select(0, tail_tok).unsqueeze(0),
            v3.index_select(0, tail_tok).unsqueeze(0),
            g3.index_select(0, tail_tok).unsqueeze(0),
            beta3.index_select(0, tail_tok).unsqueeze(0),
            None, stage, stage_idx, None, cu_tail, None, True,
            all_carried=True,
        )  # fmt: skip
        out.index_copy_(0, tail_tok, tail_out.squeeze(0))
    return output


class FlashinferChunkGatedDeltaRule(OpWrapper):
    """Run the gated delta rule over whole sequences, returning `(o, final_state)`.

    Per token `t` and value head, `h` the `[V, K]` state, `q_h`/`k_h` the key
    heads broadcast (value head `i` reads key head `i // (HV // H)`), fp32
    accumulation:

        h *= exp(g[t]);  u = (v[t] - h k_h[t]) * beta[t];  h += u k_h[t]^T
        o[t] = h (scale * q_h[t])

    computed 64 tokens at a time on tensor cores (WY form, bf16 operands) --
    the same recurrence as the Triton op, a different sum. `g` is in log space
    (the adapter exponentiates it), or with `linear_gate` (the
    `has_initial_state` call only) the factor `exp(g)` itself, as
    `gdn_prefill_conv_post(linear_gate=True)` returns it; `scale=None` is `K ** -0.5`;
    `use_qk_l2norm_in_kernel` normalizes q/k first (a Triton `l2norm_fwd`).

    One packed row (`q.shape[0] == 1`) split at `cu_seqlens` (required).
    `initial_state` is required: a pool `[S, HV, V, K]`; sequence `n` starts
    from `initial_state[initial_state_indices[n]]`, or, when `has_initial_state`
    (bool `[N]`) is given and `has_initial_state[n]` is false, from zeros, its
    slot not read (the in-place indexed call only). With
    `inplace_indexed_state_update=True` its final state is written back into
    that slot and `final_state` is `None`; otherwise `output_final_state`
    returns a fresh `[N, HV, V, K]` in the pool's dtype and the pool is not
    written.

    Fusion boundary: gate exponentiation, optional q/k norm, scale, slot
    gather (zeros for a fresh sequence with `has_initial_state`), recurrence,
    output, slot scatter. The conv, q/k/v/g/beta preparation, slot allocation
    and the gated norm on `o` are the caller's.

    Returns `(o, final_state)`: `o` `[1, T, HV, V]` in `q.dtype` (`output`
    itself when given).
    """

    ARCHS = SERVED_ARCHS

    # spec: geometry (H, HV, K, V); seqlens; `slots`-row pool with `indices`
    # (or _engine_slots); pool_dtype (fp32); output (None | "buffer" | "slice", a prefix
    # view of a wider buffer); page_layers (the pool is the layer's view of the stock
    # manager's state page, that many GDN states a slot); fi_path (the FlashInfer kernel
    # reached). Every cell is in place: tp1's at 16/48, then one rank's of tp4/tep4/dep4.
    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"qwen3.8 prefill into output=, 461-slot pool, seqlens {list(s)}",
            spec=dict(
                geometry=QWEN38_GEOMETRY,
                seqlens=s,
                slots=ENGINE_SLOTS,
                indices=_engine_slots(len(s)),
                output="buffer",
            ),
        )
        for s in ((200, 37, 91), (8192,))
    ) + (
        Cell(
            why="qwen3.8 context chunk + 1-token rows [8, 1, 1, 1], 461-slot pool",
            spec=dict(
                geometry=QWEN38_GEOMETRY,
                seqlens=(8, 1, 1, 1),
                slots=ENGINE_SLOTS,
                indices=_engine_slots(4),
            ),
        ),
        Cell(
            why="bf16 pool (mamba_ssm_cache_dtype), 461 slots, seqlens [200, 37, 91]",
            spec=dict(
                geometry=QWEN38_GEOMETRY,
                seqlens=(200, 37, 91),
                slots=ENGINE_SLOTS,
                indices=_engine_slots(3),
                pool_dtype=torch.bfloat16,
            ),
        ),
        Cell(
            why="target call: bf16 pool, has_initial_state [1, 0, 1], seqlens [300, 1024, 500]",
            spec=dict(
                geometry=QWEN38_GEOMETRY,
                seqlens=(300, 1024, 500),
                slots=ENGINE_SLOTS,
                indices=_engine_slots(3),
                pool_dtype=torch.bfloat16,
                output="buffer",
                initial=(True, False, True),
                linear_gate=True,
            ),
        ),
    ) + (
        _rank_cell(
            "tep4 4/12, fresh 8192-token prompt, CP path, 1874-slot bf16 page",
            RANK4_GEOMETRY, (8192,), TEP4_SLOTS, (False,), "cp",
        ),
        _rank_cell(
            "tep4 4/12, [200, 37, 91] carried/fresh/carried, CP path, 1874 slots",
            RANK4_GEOMETRY, (200, 37, 91), TEP4_SLOTS, (True, False, True), "cp",
        ),
        _rank_cell(
            "tp4 4/12, carried 8192-token chunk, CP path, 1874-slot bf16 page",
            RANK4_GEOMETRY, (8192,), TP4_SLOTS, (True,), "cp",
        ),
        _rank_cell(
            "dep4 16/48, carried 512-token prompt, 850-slot bf16 page",
            QWEN38_GEOMETRY, (512,), DEP4_SLOTS, (True,), {(10, 3): "chunked", (10, 7): "cp"},
        ),
        _rank_cell(
            "tep4 4/12 envelope, 8192 rows over 128 seqs of 63/65, chunked path",
            RANK4_GEOMETRY, (63, 65) * 64, TEP4_SLOTS, (True, False) * 64, "chunked",
        ),
        _rank_cell(
            "tep4 4/12, the carried 2-token snapshot chunk, in place, 1874-slot bf16 page",
            RANK4_GEOMETRY, (2,), TEP4_SLOTS, (True,), "inplace",
        ),
        _rank_cell(
            "tep4 4/12, fresh 5 + carried 2 tokens, in place, 1874 slots",
            RANK4_GEOMETRY, (5, 2), TEP4_SLOTS, (False, True), "inplace",
        ),
        _rank_cell(
            "tep4 4/12, one carried 64-token chunk (the in-place bound), 1874 slots",
            RANK4_GEOMETRY, (64,), TEP4_SLOTS, (True,), "inplace",
        ),
        _rank_cell(
            "tep4 4/12, one carried 65-token chunk, past the in-place bound: CP path",
            RANK4_GEOMETRY, (65,), TEP4_SLOTS, (True,), "cp",
        ),
        _rank_cell(
            "dep4 16/48, carried 2 + fresh 30 + carried 1 tokens, in place, 850 slots",
            QWEN38_GEOMETRY, (2, 30, 1), DEP4_SLOTS, (True, False, True), "inplace",
        ),
    )  # fmt: skip

    note = """
    Metadata consumed: none.

    Call site (`PrefillTarget._gdn_core`, every step with context rows, verify steps
    included): the context rows by keyword after
    `gdn_prefill_conv_post(linear_gate=True)` -- q/k already L2-normalized, contiguous
    `[1, T, H, 128]`; `g` the linear decay `exp(g)`; `beta` fp32 -- with `scale=None`,
    the layer's pool as `initial_state` indexed by the context rows' slots,
    `inplace_indexed_state_update=True`, `output_final_state=False`, int64
    `cu_seqlens`, `head_first=False`, `use_qk_l2norm_in_kernel=False`, `output=` a
    prefix view, `has_initial_state` and `linear_gate=True`. Give it context rows
    only: single-token rows are slow here, and belong to FlashInfer's decode kernel
    (`gdn_decode.gated_delta_rule_decode_pretranspose`).

    With `has_initial_state` (`hi_p` / `hi_all`): a fresh sequence's slot is never
    read, and the scatter writes every named slot, so the fresh slots of the
    recurrent pool need no zeroing before this call (the conv pass reads no carry
    for such a sequence and its publish writes the whole conv window). Above
    `INPLACE_MAX_TOKENS` context tokens (the packed path) it is bitwise zeroing the
    fresh slots followed by the plain call, which the test holds; the gather moves
    only the carried sequences' rows. A call of at most `INPLACE_MAX_TOKENS` runs in
    place (below), within the same band of the fp64 reference but not bitwise to the
    plain call, which may take the context-parallel pipeline instead.

    Certified at the 461-slot fp32 pool: three ragged context rows and one
    8192-token row, each into an `output=` buffer, and an 8-token context
    chunk with three one-token rows; and at the 461-slot bf16 pool: three
    ragged context rows, and the target's call (300 + 1024 + 500 tokens,
    the middle one fresh, `has_initial_state`, `linear_gate`, `output=`).

    Certified per rank, as `PrefillTarget._gdn_core` calls it (bf16 pool,
    `has_initial_state`, `linear_gate`, `output=` a prefix view of a wider
    buffer whose tail stays untouched). The pool is the layer's view of the
    stock manager's state page (`PAGE_LAYERS` states a slot), at the
    member's slot count:
      tp4/tep4 (`RANK4_GEOMETRY`, 4 k / 12 v heads), 1874 slots: one fresh
        8192-token prompt, a carried 8192-token chunk, [200, 37, 91]
        carried/fresh/carried, and 8192 rows over 128 sequences of 63/65
        tokens (the envelope: max_num_tokens over max_batch_size).
      dep4 (16 / 48), 850 slots: a carried 512-token prompt.
    The last slot is named at every one: offsets of 1.3e10 (tep4) and
    2.4e10 (dep4) elements, past int32; the gather and the scatter index the
    slot in int64.

    Short calls run in place (`fi_path` `inplace`): a `has_initial_state` call of at most
    `INPLACE_MAX_TOKENS` (64) context tokens zeroes its fresh sequences' pool rows (one
    Triton launch, `_zero_fresh_states_kernel`; a carried row is not touched) and runs
    FlashInfer's chunked kernel with `use_cp=False`, `state_indices` the slots and the
    pool as both `initial_state` and `output_state`: the kernel reads and writes the named
    rows of the (non-compact) pool itself, so neither the packed gather nor the scatter
    runs. That is the 2-token snapshot step of chunked prefill
    (`additional_snapshot_offsets_from_end: [2]`) on every GDN layer. Numerics: the
    chunked kernel's sum, the state read in the pool's
    dtype, kept fp32 inside and rounded once to the pool's dtype on the write, as the
    packed path rounds it on the scatter.

    FlashInfer picks its kernel by `num_seqs x num_v_heads`: on sm_10x the
    context-parallel pipeline (`cp_delta_rule_dsl_sm100`: t precompute, mn
    precompute, fixup, prefill) when that times 4 is below the SM count
    (`should_use_cp_host`), else the chunked kernel. GB300 has 152 SMs, so a
    tp4/tep4 rank (12 v heads) runs CP for 1 to 3 context sequences and the
    chunked kernel from 4; a dep4 rank (48) and tp1 always run the chunked
    one. Both paths take the bf16 packed state. The cells hold the path
    they reach (`fi_path`), and a CP fallback warning fails them.

    Per rank cell against the fp64 reference (bf16 pool), the CP pipeline and
    the chunked kernel alike: o rel-L2 <= 3.77e-3, max abs 7.3e-4; named
    slots' states rel-L2 <= 3.47e-3, max abs 3.9e-3. A value head reading the
    wrong key head at 4/12 gives o rel-L2 1.41, which the band refuses.

    Memory per call: a packed copy of the named slots in and out in the pool's
    dtype (2 x 3 MiB per sequence fp32, half that bf16), `exp(g)` (not with
    `linear_gate`), and the output. q/k/v/beta are not copied when already
    contiguous / fp32.

    JIT and streams: the first call per process and path compiles the
    CuTe-DSL kernels in-process for the device it runs on (the cells ran
    both paths on sm_103), and the installed
    FlashInfer keeps one TMA workspace per device (the CP pipeline also a
    cached initial-state workspace), so two streams must not run this op
    concurrently. Needs CUDA >= 13 torch (FlashInfer raises otherwise).

    Numerics (vs an fp64 recurrence, 1 x 8192 tokens, qwen3.8 geometry): o
    rel-L2 4.06e-3, max abs 1.26e-3; state rel-L2 3.31e-3 -- the Triton op's
    are 4.00e-3 / 1.13e-3 / 3.26e-3. Not bitwise to it. A bf16 pool rounds each
    sequence's state to bf16 once per call, on the scatter. No cold-call
    defect: nothing in the call is autotuned.

    Loud, from the callable: `head_first=True`, `q.shape[0] != 1`, H_q != H_k,
    fp32 q, non-fp32 `g`, `cu_seqlens` or `initial_state` None, in-place
    without indices.

    Not checked: indices distinct and in `[0, S)`; q/k unit-norm (by the
    caller or the flag).

    Not certified: `state_workspace=`, an fp16 pool, `scale` other than the
    default, fp16 operands, K or V other than 128, head layouts other than
    16/48 and 4/12, and what the target never passes:
    `inplace_indexed_state_update=False` (final states returned) and
    `use_qk_l2norm_in_kernel`. At 4/12: 2 context sequences on CP and 4 to
    127 on the chunked kernel (the cells hold 1 and 3, and 128); a dep4 rank
    at more than 512 carried tokens; tp4's own slot count (tep4's stands in)
    and any pool counted on the default target's own engines or under MTP,
    kv_fp8/kv_nvfp4, chunked or reuse;
    a call inside a CUDA graph (the target calls it eagerly).

    Hard limits
      T: max_num_tokens (8192) rows a call is certified at; chunked
         prefill of a longer prompt is one call per chunk.
      slot offsets: past int32 at both members' last slots (certified).
    """

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: Optional[float] = None,
        initial_state: Optional[torch.Tensor] = None,
        initial_state_indices: Optional[torch.Tensor] = None,
        inplace_indexed_state_update: bool = False,
        output_final_state: bool = False,
        cu_seqlens: Optional[torch.Tensor] = None,
        head_first: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        output: Optional[torch.Tensor] = None,
        state_workspace: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        has_initial_state: Optional[torch.Tensor] = None,
        linear_gate: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        assert not linear_gate or has_initial_state is not None, (
            "linear_gate is taken with has_initial_state only"
        )
        if has_initial_state is not None:
            assert (
                inplace_indexed_state_update
                and initial_state_indices is not None
                and not output_final_state
                and not head_first
                and not use_qk_l2norm_in_kernel
                and state_workspace is None
                and cu_seqlens is not None
                and g.dtype == torch.float32
            ), "has_initial_state: the in-place indexed call only, q/k normalized by the caller"
            o = (_chunk_inplace if q.shape[1] <= INPLACE_MAX_TOKENS else _chunk_carried)(
                q, k, v, g, beta, scale, initial_state, initial_state_indices,
                has_initial_state, cu_seqlens, output, linear_gate,
            )  # fmt: skip
            return o, None
        return _fi_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            inplace_indexed_state_update=inplace_indexed_state_update,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            head_first=head_first,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            output=output,
            state_workspace=state_workspace,
        )

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: Optional[float] = None,
        initial_state: Optional[torch.Tensor] = None,
        initial_state_indices: Optional[torch.Tensor] = None,
        inplace_indexed_state_update: bool = False,
        output_final_state: bool = False,
        cu_seqlens: Optional[torch.Tensor] = None,
        head_first: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        output: Optional[torch.Tensor] = None,
        state_workspace: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        has_initial_state: Optional[torch.Tensor] = None,
        linear_gate: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """`(o, final_state, initial_state as the call leaves it)`.

        fp64 token-at-a-time recurrence, rounded once: `o` to `q.dtype`, the
        states to the pool's dtype. `final_state` is `None` on the in-place
        path, as the callable returns it. Mutates nothing; `output`,
        `head_first` and `state_workspace` are ignored (they choose where
        results land)."""
        dt = torch.float64
        _, _, num_k_heads, head_k = q.shape
        num_v_heads = v.shape[2]
        repeats = num_v_heads // num_k_heads
        scale = head_k**-0.5 if scale is None else scale
        bounds = cu_seqlens.tolist()
        slots = initial_state_indices.tolist()
        carried = [True] * len(slots) if has_initial_state is None else has_initial_state.tolist()
        out = torch.zeros(1, q.shape[1], num_v_heads, v.shape[3], dtype=dt, device=q.device)
        finals = []
        for n in range(len(bounds) - 1):
            state = initial_state[slots[n]].to(dt)
            if not carried[n]:
                state = torch.zeros_like(state)
            for t in range(bounds[n], bounds[n + 1]):
                q_t, k_t = q[0, t].to(dt), k[0, t].to(dt)
                if use_qk_l2norm_in_kernel:
                    q_t = q_t / torch.sqrt(q_t.pow(2).sum(-1, keepdim=True) + 1e-6)
                    k_t = k_t / torch.sqrt(k_t.pow(2).sum(-1, keepdim=True) + 1e-6)
                q_t = q_t.repeat_interleave(repeats, dim=0) * scale
                k_t = k_t.repeat_interleave(repeats, dim=0)
                decay = g[0, t].to(dt) if linear_gate else g[0, t].to(dt).exp()
                state = state * decay[:, None, None]
                u = (v[0, t].to(dt) - (state * k_t[:, None, :]).sum(-1)) * beta[0, t].to(dt)[
                    :, None
                ]
                state = state + u[:, :, None] * k_t[:, None, :]
                out[0, t] = (state * q_t[:, None, :]).sum(-1)
            finals.append(state)
        pool = initial_state.clone()
        final_state = None
        if inplace_indexed_state_update:
            for slot, state in zip(slots, finals):
                pool[slot] = state.to(pool.dtype)
        elif output_final_state:
            final_state = torch.stack(finals).to(initial_state.dtype)
        return out.to(q.dtype), final_state, pool


flashinfer_chunk_gated_delta_rule = FlashinferChunkGatedDeltaRule()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bit-identical fused block verification for the Kimi K3.1 SM103 DEP DSpark workers (MXFP4 and NVFP4).

The engine's ``SpecWorkerBase._block_verify`` runs block verification (Sun et al., 2024; see
``tensorrt_llm/_torch/speculative/block_verification.py``) as about 300 small torch launches per
step at K = 6: the lowbias32 hash of ``counter_uniforms`` alone is about 120 int64 elementwise
kernels on one-block grids, and ``block_acceptance_thresholds`` / ``block_verify`` add about 18
launches per draft position. On a DEP decode step these run serially at about 2 us each.

:func:`exact_block_verify` computes the same thresholds and log-weights and uses the engine's
seeded sampler:

* Every floating-point operation is the one the torch path performs, on the same operands and in
  the same order. The kernels are compiled without FMA contraction (``enable_fp_fusion=False``:
  each torch launch rounds on its own) and with libdevice's non-flush-to-zero ``expf`` / ``logf`` /
  ``fdiv_rn`` (``enable_reflect_ftz=False``: the ATen kernels keep subnormals).
* The SM103 K5 path fuses the residual with the qualified ATen row-reduction tree and keeps only
  the native per-warp partial sums. Other reduction geometries use ``torch.sum`` on the FP32 rows.
* The acceptance uniforms are the integer lowbias32 hash of ``counter_uniforms`` (exact by
  construction). The emitted token is drawn by the caller's ``sample_emitted_logits`` (the engine's
  seeded sampler, unchanged) from the bit-identical ``log`` of the same weights.
* The order-free quantities (the ``aminmax`` row-validity test of ``_is_distribution`` and "the
  residual sums to a positive mass") are exact any/all flags.

Every launch shape is static and nothing syncs with the host, so it is CUDA-graph capturable.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ...kernels.spec import block_verify as kernels

#: Enable fused block verification on SM103 DEP generation workers.
ENV = "TRTLLM_K31_DEP_FUSED_VERIFY"
_ENV_ALIAS = "TRTLLM_K31_NV_DEP_FUSED_VERIFY"

#: Vocab elements per program.
BLOCK_V = 4096
#: Largest draft length the kernels are instantiated for.
MAX_DRAFTS = 16
#: Vocab ids must stay below 2**24 (as for the TEP sharded verify).
MAX_VOCAB = 1 << 24

#: Compile options that make Triton's arithmetic match the base path's ATen kernels bit for bit.
EXACT_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)

#: "rows" uses the summation order of a contiguous [B, V] FP32 reduction per draft position.
#: The specialized kernel reproduces those native partial sums for its qualified geometry.
SUM_MODE = "rows"


def enabled() -> bool:
    """Whether ``TRTLLM_K31_DEP_FUSED_VERIFY`` (or its NV alias) asks for the fused verify."""
    for name in (ENV, _ENV_ALIAS):
        val = os.environ.get(name)
        if val is not None:
            return val.strip().lower() in ("1", "true", "yes", "on")
    return False


@triton.jit
def _lookahead_kernel(
    tp_ptr,
    dp_ptr,
    dt_ptr,
    res_ptr,
    qbad_ptr,
    stp_b,
    stp_j,
    sdp_b,
    sdp_j,
    sdt_b,
    B,
    V,
    NCH,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Program (b, j, c): the validity flag of draft row ``q[b, j]`` on chunk c, and for j >= 1 the
    look-ahead residual ``clamp_min(p[b, j] * w[b, j - 1] - q[b, j], 0)`` into ``res[j - 1, b]``."""
    b = tl.program_id(0).to(tl.int64)
    jr = tl.program_id(1)
    c = tl.program_id(2)
    offs = c * BLOCK + tl.arange(0, BLOCK)
    m = offs < V
    tp_b = tp_ptr + b * stp_b
    dp_b = dp_ptr + b * sdp_b
    dt_b = dt_ptr + b * sdt_b
    q = tl.load(dp_b + jr.to(tl.int64) * sdp_j + offs, mask=m, other=0.0)
    # _is_distribution: every entry in [0, 1] (NaN fails).
    bad = ((q < 0.0) | (q > 1.0) | (q != q)) & m
    tl.store(qbad_ptr + (b * K + jr) * NCH + c, tl.max(bad.to(tl.int32), axis=0).to(tl.int8))
    if jr > 0:
        running = tl.full((), 0.0, tl.float32)
        log_w_prev = tl.full((), 0.0, tl.float32)
        for j in tl.static_range(K):
            running = kernels._clamp_max0(
                running + kernels._log_ratio(tp_b, dp_b, dt_b, stp_j, sdp_j, V, j)
            )
            log_w_prev = tl.where(jr - 1 == j, running, log_w_prev)
        w_prev = libdevice.exp(log_w_prev)
        p = tl.load(tp_b + jr.to(tl.int64) * stp_j + offs, mask=m, other=0.0)
        r = kernels._clamp_min0(p * w_prev - q)
        tl.store(res_ptr + ((jr - 1).to(tl.int64) * B + b) * V + offs, r, mask=m)


@triton.jit
def _accept_kernel(
    tp_ptr,
    dp_ptr,
    dt_ptr,
    mass_ptr,
    qbad_ptr,
    seed_ptr,
    off_ptr,
    len_ptr,
    wprev_ptr,
    h_ptr,
    eflag_ptr,
    stp_b,
    stp_j,
    sdp_b,
    sdp_j,
    sdt_b,
    B,
    V,
    NCH,
    K: tl.constexpr,
    KP: tl.constexpr,
    BLOCK: tl.constexpr,
    NCHP: tl.constexpr,
):
    """Program (b, c): thresholds h, the accepted length L (both recomputed identically by every
    chunk), and the positive-mass / NaN flags of the emission residual on chunk c."""
    b = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    tp_b = tp_ptr + b * stp_b
    dp_b = dp_ptr + b * sdp_b
    dt_b = dt_ptr + b * sdt_b
    seed = tl.load(seed_ptr + b).to(tl.int64)
    offset = tl.load(off_ptr + b).to(tl.int64)
    koffs = tl.arange(0, KP)
    coffs = tl.arange(0, NCHP)
    cm = coffs < NCH

    running = tl.full((), 0.0, tl.float32)
    w_vec = tl.zeros([KP], dtype=tl.float32)
    h_vec = tl.zeros([KP], dtype=tl.float32)
    accepted = tl.full((), 0, tl.int32)
    for j in tl.static_range(K):
        running = kernels._clamp_max0(
            running + kernels._log_ratio(tp_b, dp_b, dt_b, stp_j, sdp_j, V, j)
        )
        w_j = libdevice.exp(running)
        w_vec = tl.where(koffs == j, w_j, w_vec)
        if j < K - 1:
            mass = tl.load(mass_ptr + j * B + b)
            denom = (mass + 1.0) - w_j
            nxt = tl.load(qbad_ptr + (b * K + (j + 1)) * NCH + coffs, mask=cm, other=0)
            valid = tl.max(nxt.to(tl.int32), axis=0) == 0
            h_j = tl.where(
                valid & (denom > 0.0),
                libdevice.div_rn(mass, denom),
                tl.where(valid & (denom == 0.0), 1.0, 0.0),
            )
        else:
            h_j = w_j
        h_vec = tl.where(koffs == j, h_j, h_vec)
        u_j = kernels._counter_uniform_f64(seed, offset, tl.full((), j, tl.uint32))
        accepted = tl.where(u_j <= h_j.to(tl.float64), j + 1, accepted)

    L = accepted
    is_bonus = L == K
    Lc = tl.minimum(L, K - 1)
    # w_{L-1} (exp of the same log_w), with w_{-1} = exp(0) = 1. w >= +0 and finite: the masked sum
    # adds only +0.0 to the selected value.
    w_prev = tl.where(L == 0, 1.0, tl.sum(tl.where(koffs == L - 1, w_vec, 0.0), axis=0))
    offs = c * BLOCK + tl.arange(0, BLOCK)
    m = offs < V
    p = tl.load(tp_b + L.to(tl.int64) * stp_j + offs, mask=m, other=0.0)
    q = tl.load(dp_b + Lc.to(tl.int64) * sdp_j + offs, mask=m, other=0.0)
    res = tl.where(is_bonus, p, kernels._clamp_min0(w_prev * p - q))
    any_pos = tl.max(((res > 0.0) & m).to(tl.int32), axis=0)
    any_nan = tl.max(((res != res) & m).to(tl.int32), axis=0)
    tl.store(eflag_ptr + b * NCH + c, (any_pos | (any_nan << 1)).to(tl.int8))
    if c == 0:
        tl.store(len_ptr + b, L)
        tl.store(wprev_ptr + b, w_prev)
        tl.store(h_ptr + b * K + koffs, h_vec, mask=koffs < K)


@triton.jit
def _emit_weights_kernel(
    tp_ptr,
    dp_ptr,
    len_ptr,
    wprev_ptr,
    qbad_ptr,
    eflag_ptr,
    out_ptr,
    stp_b,
    stp_j,
    sdp_b,
    sdp_j,
    V,
    NCH,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    NCHP: tl.constexpr,
):
    """Program (b, c): ``log`` of the emission weights ``where(usable, residual, p[b, L])``."""
    b = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    L = tl.load(len_ptr + b)
    w_prev = tl.load(wprev_ptr + b)
    is_bonus = L == K
    Lc = tl.minimum(L, K - 1)
    coffs = tl.arange(0, NCHP)
    cm = coffs < NCH
    qbad = tl.max(
        tl.load(qbad_ptr + (b * K + Lc) * NCH + coffs, mask=cm, other=0).to(tl.int32), axis=0
    )
    flags = tl.load(eflag_ptr + b * NCH + coffs, mask=cm, other=0).to(tl.int32)
    any_pos = tl.max(flags & 1, axis=0)
    any_nan = tl.max((flags >> 1) & 1, axis=0)
    usable = is_bonus | ((qbad == 0) & (any_pos != 0) & (any_nan == 0))
    offs = c * BLOCK + tl.arange(0, BLOCK)
    m = offs < V
    p = tl.load(tp_ptr + b * stp_b + L.to(tl.int64) * stp_j + offs, mask=m, other=0.0)
    q = tl.load(dp_ptr + b * sdp_b + Lc.to(tl.int64) * sdp_j + offs, mask=m, other=0.0)
    res = tl.where(is_bonus, p, kernels._clamp_min0(w_prev * p - q))
    weights = tl.where(usable, res, p)
    tl.store(out_ptr + b * V + offs, libdevice.log(weights), mask=m)


@triton.jit
def _commit_kernel(
    dt_ptr,
    len_ptr,
    em_ptr,
    acc_ptr,
    num_ptr,
    sdt_b,
    V,
    K: tl.constexpr,
    KP1: tl.constexpr,
):
    """Program b: ``accepted_tokens[b] = [drafts[:L], emitted, -1, ...]`` and ``L + 1``."""
    b = tl.program_id(0).to(tl.int64)
    L = tl.load(len_ptr + b)
    em = tl.load(em_ptr + b).to(tl.int64)
    em = tl.minimum(tl.maximum(em, 0), V - 1)
    s = tl.arange(0, KP1)
    d = tl.load(dt_ptr + b * sdt_b + s, mask=(s < K) & (s < L), other=0).to(tl.int64)
    val = tl.where(s < L, d, tl.where(s == L, em, -1))
    tl.store(acc_ptr + b * (K + 1) + s, val.to(tl.int32), mask=s < K + 1)
    tl.store(num_ptr + b, L + 1)


def serves(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
) -> bool:
    """Whether :func:`exact_block_verify` takes these ``_block_verify`` inputs (else the torch path)."""
    if not (draft_tokens.is_cuda and draft_probs.is_cuda and target_probs.is_cuda):
        return False
    if draft_tokens.dim() != 2 or draft_probs.dim() != 3 or target_probs.dim() != 3:
        return False
    batch, num_drafts = draft_tokens.shape
    vocab = target_probs.shape[-1]
    return (
        1 <= batch
        and 1 <= num_drafts <= MAX_DRAFTS
        and 0 < vocab < MAX_VOCAB
        and draft_tokens.dtype in (torch.int32, torch.int64)
        and draft_tokens.stride(-1) == 1
        and tuple(target_probs.shape) == (batch, num_drafts + 1, vocab)
        and tuple(draft_probs.shape) == (batch, num_drafts, vocab)
        and target_probs.dtype == torch.float32
        and draft_probs.dtype == torch.float32
        and target_probs.stride(-1) == 1
        and draft_probs.stride(-1) == 1
        and draft_probs.device
        == target_probs.device
        == draft_tokens.device
        == seed.device
        == offset.device
        and seed.dim() == 1
        and offset.dim() == 1
        and seed.numel() >= batch
        and offset.numel() >= batch
        and seed.dtype in (torch.int32, torch.int64)
        and offset.dtype in (torch.int32, torch.int64)
        and seed.stride(0) == 1
        and offset.stride(0) == 1
    )


def _row_sum_plan(
    batch: int, drafts: int, vocab: int, device: torch.device, *, wide_k5: bool = False
) -> Optional[tuple[int, int]]:
    # ATen's FP32 reduction order is private and can change between PyTorch builds.
    wide_batch = wide_k5 and 34 <= batch <= 36
    if not (
        (4 <= batch <= 16 or 20 <= batch <= 32 or wide_batch)
        and drafts == 5
        and vocab == 163840
        and SUM_MODE == "rows"
        and str(torch.__version__).startswith("2.15.0a0+fd23299d96.")
    ):
        return None
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) != (10, 3):
        return None
    from ...kernels.spec.dflash2_block_verify import torch_row_sum_plan

    plan = torch_row_sum_plan(
        batch, vocab, props.multi_processor_count, props.max_threads_per_multi_processor
    )
    if plan is None:
        return None
    if 4 <= batch <= 7:
        return (20, 4) if plan == (128, 4, 20) else None
    if 8 <= batch <= 15:
        return (20, 8) if plan == (64, 8, 20) else None
    supported_slices = (17, 18) if wide_batch else (19, 20)
    if plan[:2] != (32, 16) or plan[2] not in supported_slices:
        return None
    return (plan[2], 16)


def _row_sum_slices(
    batch: int, drafts: int, vocab: int, device: torch.device, *, wide_k5: bool = False
) -> int:
    plan = _row_sum_plan(batch, drafts, vocab, device, wide_k5=wide_k5)
    return 0 if plan is None else plan[0]


def _prepare_from_partials(
    draft_tokens, draft_probs, target_probs, seed, offset, slices, reduce_rows: Optional[int] = None
):
    batch, drafts = draft_tokens.shape
    vocab = target_probs.size(-1)
    strides = (*target_probs.stride()[:2], *draft_probs.stride()[:2])
    parts = 4
    if reduce_rows is None:
        reduce_rows = 4 if 4 <= batch <= 7 else (8 if 8 <= batch <= 15 else 16)
    prefix = target_probs.new_empty((batch, drafts))
    partials = target_probs.new_empty((batch, drafts, slices, reduce_rows))
    flags = target_probs.new_empty((batch, drafts, slices, parts), dtype=torch.uint8)
    lengths = target_probs.new_empty((batch,), dtype=torch.int32)
    prev_weights = target_probs.new_empty((batch,))
    usable = target_probs.new_empty((batch,), dtype=torch.uint8)
    thresholds = target_probs.new_empty((batch, drafts))
    logits = target_probs.new_empty((batch, vocab))
    kernels.prefix_weights[(batch,)](
        target_probs,
        draft_probs,
        draft_tokens,
        prefix,
        *strides,
        draft_tokens.stride(0),
        vocab,
        drafts,
        num_warps=1,
        **EXACT_OPTIONS,
    )
    kernels.residual_partials[(slices * parts, drafts, batch)](
        target_probs,
        draft_probs,
        prefix,
        partials,
        flags,
        *strides,
        vocab,
        drafts,
        slices,
        parts,
        reduce_rows,
        num_warps=4,
        **EXACT_OPTIONS,
    )
    kernels.accept_partials[(batch,)](
        partials,
        flags,
        prefix,
        seed,
        offset,
        lengths,
        prev_weights,
        usable,
        thresholds,
        drafts,
        slices,
        parts,
        reduce_rows,
        num_warps=1,
        **EXACT_OPTIONS,
    )
    kernels.emit_log_weights[(triton.cdiv(vocab, 1024), batch)](
        target_probs,
        draft_probs,
        lengths,
        prev_weights,
        usable,
        logits,
        *strides,
        vocab,
        drafts,
        1024,
        num_warps=4,
        **EXACT_OPTIONS,
    )
    return lengths, thresholds, logits


def _prepare_from_rows(draft_tokens, draft_probs, target_probs, seed, offset):
    batch, num_drafts = draft_tokens.shape
    vocab = target_probs.shape[-1]
    device = target_probs.device
    nch = triton.cdiv(vocab, BLOCK_V)
    nchp = triton.next_power_of_2(nch)
    kp = triton.next_power_of_2(num_drafts)
    stp_b, stp_j = target_probs.stride(0), target_probs.stride(1)
    sdp_b, sdp_j = draft_probs.stride(0), draft_probs.stride(1)
    sdt_b = draft_tokens.stride(0)

    lookahead = max(num_drafts - 1, 1)
    res = torch.empty((lookahead, batch, vocab), dtype=torch.float32, device=device)
    qbad = torch.empty((batch, num_drafts, nch), dtype=torch.int8, device=device)
    _lookahead_kernel[(batch, num_drafts, nch)](
        target_probs,
        draft_probs,
        draft_tokens,
        res,
        qbad,
        stp_b,
        stp_j,
        sdp_b,
        sdp_j,
        sdt_b,
        batch,
        vocab,
        nch,
        K=num_drafts,
        BLOCK=BLOCK_V,
        num_warps=8,
        **EXACT_OPTIONS,
    )
    if num_drafts > 1:
        if SUM_MODE == "rows":
            masses = torch.empty((num_drafts - 1, batch), dtype=torch.float32, device=device)
            for j in range(num_drafts - 1):
                torch.sum(res[j], dim=-1, out=masses[j])
        else:
            masses = res.sum(-1)
    else:
        masses = res[0, :, 0]  # never read at K = 1

    accepted_len = torch.empty((batch,), dtype=torch.int32, device=device)
    w_prev = torch.empty((batch,), dtype=torch.float32, device=device)
    thresholds = torch.empty((batch, num_drafts), dtype=torch.float32, device=device)
    eflag = torch.empty((batch, nch), dtype=torch.int8, device=device)
    _accept_kernel[(batch, nch)](
        target_probs,
        draft_probs,
        draft_tokens,
        masses,
        qbad,
        seed,
        offset,
        accepted_len,
        w_prev,
        thresholds,
        eflag,
        stp_b,
        stp_j,
        sdp_b,
        sdp_j,
        sdt_b,
        batch,
        vocab,
        nch,
        K=num_drafts,
        KP=kp,
        BLOCK=BLOCK_V,
        NCHP=nchp,
        num_warps=8,
        **EXACT_OPTIONS,
    )
    log_weights = torch.empty((batch, vocab), dtype=torch.float32, device=device)
    _emit_weights_kernel[(batch, nch)](
        target_probs,
        draft_probs,
        accepted_len,
        w_prev,
        qbad,
        eflag,
        log_weights,
        stp_b,
        stp_j,
        sdp_b,
        sdp_j,
        vocab,
        nch,
        K=num_drafts,
        BLOCK=BLOCK_V,
        NCHP=nchp,
        num_warps=8,
        **EXACT_OPTIONS,
    )
    return accepted_len, thresholds, log_weights


def exact_block_verify(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
    sample_emitted_logits: Callable[[torch.Tensor], torch.Tensor],
    return_thresholds: bool = False,
    *,
    wide_k5: bool = False,
) -> tuple[torch.Tensor, ...]:
    """``block_verify(draft_tokens, draft_probs, target_probs, counter_uniforms(seed, offset, K),
    sample_emitted=lambda w: sample_emitted_logits(w.log()))``, bit for bit.

    Args:
        draft_tokens: ``[B, K]`` int32/int64 draft ids.
        draft_probs: ``[B, K, V]`` FP32 proposal rows (unit stride over the vocab).
        target_probs: ``[B, K + 1, V]`` FP32 target rows (unit stride over the vocab).
        seed, offset: ``[>= B]`` integer RNG state of each request's acceptance slot.
        sample_emitted_logits: ``[B, V]`` log-weights -> ``[B]`` ids: the engine's sampler.
        return_thresholds: also return ``h`` ``[B, K]`` FP32 (testing).
        wide_k5: allow the DEP24 reduction plans for 34 to 36 requests.
    Returns:
        ``accepted_tokens`` ``[B, K + 1]`` int32 and ``num_accepted_tokens`` ``[B]`` int32.
    """
    assert serves(draft_tokens, draft_probs, target_probs, seed, offset)
    batch, num_drafts = draft_tokens.shape
    vocab = target_probs.shape[-1]
    device = target_probs.device
    plan = _row_sum_plan(batch, num_drafts, vocab, device, wide_k5=wide_k5)
    if plan is not None:
        slices, reduce_rows = plan
        accepted_len, thresholds, log_weights = _prepare_from_partials(
            draft_tokens, draft_probs, target_probs, seed, offset, slices, reduce_rows
        )
    else:
        accepted_len, thresholds, log_weights = _prepare_from_rows(
            draft_tokens, draft_probs, target_probs, seed, offset
        )
    emitted = sample_emitted_logits(log_weights)
    if emitted.dim() != 1 or emitted.numel() != batch or emitted.stride(0) != 1:
        emitted = emitted.reshape(batch).contiguous()
    accepted_tokens = torch.empty((batch, num_drafts + 1), dtype=torch.int32, device=device)
    num_accepted = torch.empty((batch,), dtype=torch.int32, device=device)
    _commit_kernel[(batch,)](
        draft_tokens,
        accepted_len,
        emitted,
        accepted_tokens,
        num_accepted,
        draft_tokens.stride(0),
        vocab,
        K=num_drafts,
        KP1=triton.next_power_of_2(num_drafts + 1),
        num_warps=1,
        **EXACT_OPTIONS,
    )
    if return_thresholds:
        return accepted_tokens, num_accepted, thresholds
    return accepted_tokens, num_accepted


def dep_block_verify(
    worker,
    spec_metadata,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
    *,
    wide_k5: bool = False,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """``SpecWorkerBase._block_verify(worker, ...)`` through :func:`exact_block_verify`, or None
    where it does not serve the inputs (the caller then runs the torch path).

    The emitted token goes through ``worker._sample_from_logits`` with exactly the arguments the
    engine's ``sample_emitted`` passes: the request's acceptance-slot ``(seed, offset)``, unit
    temperatures and the mode's no-op filters.
    """
    if not serves(draft_tokens, draft_probs, target_probs, seed, offset):
        return None
    mode = spec_metadata.advanced_sampling_mode

    def sample_emitted_logits(log_weights: torch.Tensor) -> torch.Tensor:
        ones = torch.ones(log_weights.shape[0], dtype=torch.float32, device=log_weights.device)
        return worker._sample_from_logits(
            mode,
            log_weights,
            ones,
            *worker._unfiltered_sampling_params(mode, ones),
            seed=seed,
            offset=offset,
        )

    return exact_block_verify(
        draft_tokens,
        draft_probs,
        target_probs,
        seed,
        offset,
        sample_emitted_logits,
        wide_k5=wide_k5,
    )


__all__ = [
    "ENV",
    "EXACT_OPTIONS",
    "dep_block_verify",
    "enabled",
    "exact_block_verify",
    "serves",
]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 decode attention-residual mix + RMSNorm (+ residual add) with a PDL prologue.

The launchers are :func:`k31_attn_res_rmsnorm`, :func:`k31_attn_res_add_rmsnorm`,
:func:`k31_attn_res_moe_add_rmsnorm` (the two-addend MoE residual update),
:func:`k31_attn_res_mailbox_add_rmsnorm` (the addend polled from the fused latent-MoE tail's
mailbox) and :func:`k31_attn_res_lamport_add_rmsnorm` (the addend read from an MNNVL Lamport
all-reduce workspace, optionally finishing a pushed all-reduce), all on the vectorized kernel at
:func:`fast_cluster_size` CTAs per token. The Lamport helpers are the family's
``kernels/comm/lamport_ar``.

Runs on SM100, SM103 and SM107: the kernels use no tensor-core instructions, at most five named
barriers per CTA and portable cluster sizes.

For ``M`` tokens of hidden size 7168, ``N - 1`` snapshot rows ``block[n]`` and the layer row
``x``, one launch computes, per token,

* ``rsigma_n = rsqrt(mean(v_n^2) + eps)``, ``logit_n = rsigma_n * <v_n, res_w * rms_w>``,
* ``p = softmax(logit)``, ``mixed = bf16(sum_n p_n v_n)``,
* ``out = bf16(bf16(mixed * rsqrt(mean(mixed^2) + out_eps)) * out_w)``,

where ``x`` is the given row, ``bf16(prefix + addend)`` (``trtllm::attn_res_add_rmsnorm_fwd``'s
fused add), or ``bf16(residual + bf16(routed + shared))`` (the MoE residual update of the
previous layer, ``k31_moe_residual_add``); the updated prefix ``x`` is
stored as well in the last two cases, bit-identical to those adds.

The kernels are launched with programmatic dependent launch and do everything that does not
depend on the previous kernel before ``griddepcontrol.wait``: they load the weights and the
snapshot rows (and the prefix sum, which is older than the previous kernel) and reduce the
snapshots' statistics over the cluster. After the wait they only load the dependent
row, reduce its two statistics, finish the softmax and the mix, reduce the output sum of squares
and store. Cluster partials travel by ``st.async`` into every peer's shared memory and are
counted by a per-round mbarrier (one one-way message per round).

:class:`AttnResFastKernel` runs that schedule with a cluster of ``c`` CTAs per token (see
:func:`fast_cluster_size`), one 16-byte vector per thread. It sums the statistics in another
order than the C++ kernels, so the normalized output can differ from theirs by one BF16
rounding step in a small fraction of the elements; the snapshots' share of the softmax and of
the mixture is also folded before the wait.

Snapshot rows and the prefix sum may be read before the wait because they are older than the
previous kernel: the bank rows are written by plain copy kernels (no early trigger) at least one
layer earlier, and the prefix sum before the previous kernel's own predecessor, which waits for
its predecessor before it triggers its dependents.

The fast kernel can take the addend from an MNNVL Lamport workspace (``lamport_addend``): the
result of the two-shot all-reduce that completed last, or (``lamport_finish``) the one-shot
all-reduce whose input every rank pushed, which the kernel then finishes itself (rank-order sum
of the slots, rotation state, re-arm of the previous buffer; :mod:`lamport_ar`) before its
``griddepcontrol.wait``, computing the mix there too, and only stores after it (see
:func:`run_attn_res`).
"""

from __future__ import annotations

import functools
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

from ..comm import lamport_ar as _lam
from ..gemm.mxfp8_lowm_gemm import _bf16x2_inv_scale, _quant_bf16x8_to_e4m3, _ue8m0_of_amax

#: Hidden size the kernel is specialized for.
HIDDEN_SIZE = 7168
#: Candidate counts (snapshots + the layer row) the kernel is instantiated for.
MIN_CANDIDATES, MAX_CANDIDATES = 2, 12
#: Inputs of the layer row: the row itself; ``bf16(prefix + addend)`` (the C++ fused add);
#: ``bf16(residual + bf16(routed + shared))`` (the MoE residual update).
ADD_NONE, ADD_PREFIX, ADD_MOE = 0, 1, 2

#: Early trigger row limit (0: never; the Kimi K3.1 attention-TP decode servers set it at model build): calls
#: of at most that many rows release the dependent grid right after ``griddepcontrol.wait`` instead
#: of after the last store, so the next kernel (a decode projection or the MoE head) can become resident and stream
#: its weights while this one finishes.
#:
#: Why it is safe in the Kimi-K3 decode graph. Since the trigger follows this kernel's own wait,
#: every grid upstream of it has completed when a dependent starts; only this grid may still run.
#: The grids that can start before it completes are its programmatic dependents (under stream
#: capture that includes cross-stream event joins) and, through dependents that trigger before their
#: own wait, theirs: the decode projections (qkvg, q_a / kv_a, latent down, shared gate-up: the
#: family / FlashInfer TGV, chunked TGV and split-K dense GEMMs, or cuBLAS), the MoE front kernel or
#: the MoE head GEMM, the router GEMM, ``k3_kda_fab`` (warp 0) and behind them the KDA MTP decode and
#: the MoE routing / sort / expert kernels. Before their wait these read only weights, weight scales,
#: routing metadata and (KDA decode) the layer's state pool, conv windows and replay rows, and write
#: no global memory: they neither read this kernel's outputs (normed row, updated prefix) nor write
#: what it still reads after its wait (the dependent row, addend, mailbox or Lamport rows). The next
#: attn_res launch, which reads the prefix this kernel stores (and snapshot rows) before its wait, is
#: separated from this one on every path by an MNNVL all-reduce (the o_proj all-reduce between A_pre
#: and A_mid; the latent and shared-expert all-reduces of the MoE block between A_mid and the next
#: layer's A_pre). Those kernels call ``cudaGridDependencySynchronize`` before they trigger, so the
#: next attn_res starts only after this grid completed.
#:
#: The release point does not change any result. With more rows the grid has more CTAs, and a
#: dependent resident beside it early takes SM slots; the register-capped builds (``reg_cap``) keep
#: every cluster of up to 184 tokens resident.
_EARLY_TRIGGER_MAX_M = 0
#: Maximum decode rows for pre-poll / pre-snapshot PDL dependent release on Lamport-finish and
#: post-MoE mailbox calls (at M <= 32, 4-CTA clusters use <= 128 CTAs on 152 SMs).
_PRE_POLL_TRIGGER_MAX_M = 32
#: Opt-out environment toggle for firing ``griddepcontrol.launch_dependents`` before NVLink
#: polling on PDL Lamport-finish calls (default enabled).
_ENV_PRE_POLL_TRIGGER = "TRTLLM_K31_ATTN_RES_PRE_POLL_TRIGGER"
#: Opt-out environment toggle for firing ``griddepcontrol.launch_dependents`` before snapshot
#: reduction and mailbox polling on PDL post-MoE mailbox calls (default enabled).
_ENV_POST_MOE_PRE_POLL = "TRTLLM_K31_ATTN_RES_POST_MOE_PRE_POLL"
#: Opt-out environment toggle for multi-group overlapped dirty-stage clear and parallel rank-slice
#: Lamport polling on PDL Lamport-finish calls (default enabled).
_ENV_LAMPORT_MULTIGROUP = "TRTLLM_K31_ATTN_RES_LAMPORT_MULTIGROUP"


def attn_res_pre_poll_trigger_enabled() -> bool:
    """Whether PDL Lamport-finish calls release dependent grids before NVLink polling."""
    return os.environ.get(_ENV_PRE_POLL_TRIGGER, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def attn_res_post_moe_pre_poll_enabled() -> bool:
    """Whether PDL post-MoE mailbox calls release dependent grids ahead of mailbox polling."""
    return os.environ.get(_ENV_POST_MOE_PRE_POLL, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def attn_res_lamport_multigroup_enabled() -> bool:
    """Whether PDL Lamport-finish calls overlap dirty-buffer clear and parallel polling in helper warps."""
    return os.environ.get(_ENV_LAMPORT_MULTIGROUP, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


@functools.cache
def _default_pdl() -> bool:
    return get_env_enable_pdl()


@functools.cache
def _is_sm103(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (10, 3)


@functools.cache
def _supports_verify_register_cap(device_index: int) -> bool:
    properties = torch.cuda.get_device_properties(device_index)
    return (properties.major, properties.minor, properties.multi_processor_count) == (10, 3, 152)


def lamport_finish_groups(
    cluster: int, finish_world: int, finish_two_shot: bool, *, sm103_verify: bool = False
) -> tuple[int, bool]:
    """``(poll_groups, helper_clear)`` for a Lamport-finish call.

    - One-shot 8-CTA clusters (``M <= 8``) use four groups at ``W = 8``. At ``W = 16``, eight
      rows on SM103 use four groups of four ranks and other shapes use two groups of eight
      ranks. Helpers poll their rank slices while group zero reduces the snapshots.
    - Two-shot 4-CTA clusters (``M = 9..32``) at ``W = 16``: one 128-thread helper group overlaps
      dirty-buffer re-arm with Group 0's snapshot reduction without extra shared memory.
    """
    if finish_world <= 0 or not attn_res_lamport_multigroup_enabled():
        return 1, False
    if cluster == 8 and not finish_two_shot:
        if finish_world == 16:
            return (4 if sm103_verify else 2), True
        if finish_world == 8:
            return 4, True
    if cluster == 4 and finish_two_shot and finish_world == 16:
        return 1, True
    return 1, False


_LOG2E = "0f3FB8AA3B"
_NEG_FLT_MAX = "0fFF7FFFFF"
_HIDDEN_F32 = "0f45E00000"  # 7168.0

# ---------------------------------------------------------------------------
# Inline PTX helpers (fixed instructions: the C++ kernels are built with --use_fast_math)
# ---------------------------------------------------------------------------


def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _asm_se(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _iv(value, *, loc=None, ip=None):
    return Int32(value).ir_value(loc=loc, ip=ip)


def _lv(value, *, loc=None, ip=None):
    return Int64(value).ir_value(loc=loc, ip=ip)


def _fv(value, *, loc=None, ip=None):
    return Float32(value).ir_value(loc=loc, ip=ip)


def _f32_op(text, *args, loc=None, ip=None):
    constraints = "=f," + ",".join("f" for _ in args)
    return Float32(
        _asm(T.f32(), [_fv(a, loc=loc, ip=ip) for a in args], text, constraints, loc=loc, ip=ip)
    )


@dsl_user_op
def _fma(a, b, c, *, loc=None, ip=None):
    return _f32_op("fma.rn.f32 $0, $1, $2, $3;", a, b, c, loc=loc, ip=ip)


@dsl_user_op
def _add(a, b, *, loc=None, ip=None):
    return _f32_op("add.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _add_ftz(a, b, *, loc=None, ip=None):
    return _f32_op("add.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _mul_ftz(a, b, *, loc=None, ip=None):
    return _f32_op("mul.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _zero_f32(*, loc=None, ip=None):
    return Float32(_asm(T.f32(), [], "mov.b32 $0, 0f00000000;", "=f", loc=loc, ip=ip))


@dsl_user_op
def _rsigma(sum_sq, eps, *, loc=None, ip=None):
    """``rsqrtf(sum_sq / 7168 + eps)`` as nvcc --use_fast_math emits it."""
    return _f32_op(
        "{\n.reg .f32 t;\n"
        f"div.approx.ftz.f32 t, $1, {_HIDDEN_F32};\n"
        "add.ftz.f32 t, t, $2;\nrsqrt.approx.ftz.f32 $0, t;\n}",
        sum_sq,
        eps,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _max_ftz(a, b, *, loc=None, ip=None):
    return _f32_op("max.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _neg_flt_max(*, loc=None, ip=None):
    return Float32(_asm(T.f32(), [], f"mov.b32 $0, {_NEG_FLT_MAX};", "=f", loc=loc, ip=ip))


@dsl_user_op
def _rcp_ftz(a, *, loc=None, ip=None):
    return _f32_op("rcp.approx.ftz.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def _round_bf16(a, *, loc=None, ip=None):
    """``float(bf16_rn(a))``."""
    return _f32_op(
        "{\n.reg .b16 t;\ncvt.rn.bf16.f32 t, $1;\ncvt.f32.bf16 $0, t;\n}", a, loc=loc, ip=ip
    )


@dsl_user_op
def _shfl_idx(value, lane: int, *, loc=None, ip=None):
    return Float32(
        _asm_se(
            T.f32(),
            [_fv(value, loc=loc, ip=ip)],
            f"shfl.sync.idx.b32 $0, $1, {lane}, 0x1f, 0xffffffff;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _lds_f32(addr, *, loc=None, ip=None):
    return Float32(
        _asm_se(
            T.f32(), [_iv(addr, loc=loc, ip=ip)], "ld.shared.f32 $0, [$1];", "=f,r", loc=loc, ip=ip
        )
    )


@dsl_user_op
def _bar_sync(barrier_id: int, num_threads: int, *, loc=None, ip=None):
    _asm_se(None, [], f"barrier.cta.sync {barrier_id}, {num_threads};", "", loc=loc, ip=ip)


@dsl_user_op
def _bar_arrive(barrier_id: int, num_threads: int, *, loc=None, ip=None):
    _asm_se(None, [], f"barrier.cta.arrive {barrier_id}, {num_threads};", "", loc=loc, ip=ip)


@dsl_user_op
def _sts_f32(addr, value, *, loc=None, ip=None):
    _asm_se(
        None,
        [_iv(addr, loc=loc, ip=ip), _fv(value, loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_v4_b32(smem_addr, w0, w1, w2, w3, *, loc=None, ip=None):
    _asm_se(
        None,
        [
            _iv(smem_addr, loc=loc, ip=ip),
            _iv(w0, loc=loc, ip=ip),
            _iv(w1, loc=loc, ip=ip),
            _iv(w2, loc=loc, ip=ip),
            _iv(w3, loc=loc, ip=ip),
        ],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_v4_b32(smem_addr, *, loc=None, ip=None):
    res = _asm_se(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(smem_addr, loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _mbar_init(addr, count: int, *, loc=None, ip=None):
    _asm_se(
        None,
        [_iv(addr, loc=loc, ip=ip)],
        f"mbarrier.init.shared::cta.b64 [$0], {count};",
        "r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_mbar_init(*, loc=None, ip=None):
    _asm_se(None, [], "fence.mbarrier_init.release.cluster;", "", loc=loc, ip=ip)


@dsl_user_op
def _mbar_arrive_expect_tx(addr, nbytes: int, *, loc=None, ip=None):
    _asm_se(
        None,
        [_iv(addr, loc=loc, ip=ip)],
        f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], {nbytes};",
        "r",
        loc=loc,
        ip=ip,
    )


_WAIT_LABEL = [0]


@dsl_user_op
def _mbar_wait_cluster(addr, *, loc=None, ip=None):
    """Spin on ``mbarrier.test_wait`` for phase 0 completed by peers' ``st.async`` (cluster acquire)."""
    _WAIT_LABEL[0] += 1
    lab = f"K3AR_WAIT{_WAIT_LABEL[0]}"
    _asm_se(
        None,
        [_iv(addr, loc=loc, ip=ip)],
        "{\n.reg .pred p;\n"
        f"{lab}:\n"
        "mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], 0;\n"
        f"@!p bra {lab};\n}}",
        "r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_async_b32(local_addr, rank, local_mbar, a, *, loc=None, ip=None):
    _asm_se(
        None,
        [
            _iv(local_addr, loc=loc, ip=ip),
            _iv(rank, loc=loc, ip=ip),
            _iv(local_mbar, loc=loc, ip=ip),
            _fv(a, loc=loc, ip=ip),
        ],
        "{\n.reg .b32 ra, rm;\nmapa.shared::cluster.u32 ra, $0, $1;\n"
        "mapa.shared::cluster.u32 rm, $2, $1;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [ra], $3, [rm];\n}",
        "r,r,r,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_async_v2_f32(local_addr, rank, local_mbar, a, b, *, loc=None, ip=None):
    _asm_se(
        None,
        [
            _iv(local_addr, loc=loc, ip=ip),
            _iv(rank, loc=loc, ip=ip),
            _iv(local_mbar, loc=loc, ip=ip),
            _fv(a, loc=loc, ip=ip),
            _fv(b, loc=loc, ip=ip),
        ],
        "{\n.reg .b32 ra, rm;\nmapa.shared::cluster.u32 ra, $0, $1;\n"
        "mapa.shared::cluster.u32 rm, $2, $1;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [ra], {$3, $4}, [rm];\n}",
        "r,r,r,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cluster_arrive_relaxed(*, loc=None, ip=None):
    _asm_se(None, [], "barrier.cluster.arrive.relaxed.aligned;", "", loc=loc, ip=ip)


@dsl_user_op
def _cluster_wait(*, loc=None, ip=None):
    _asm_se(None, [], "barrier.cluster.wait.acquire.aligned;", "", loc=loc, ip=ip)


@dsl_user_op
def _griddepcontrol_wait(*, loc=None, ip=None):
    _asm_se(None, [], "griddepcontrol.wait;", "", loc=loc, ip=ip)


@dsl_user_op
def _griddepcontrol_launch_dependents(*, loc=None, ip=None):
    _asm_se(None, [], "griddepcontrol.launch_dependents;", "", loc=loc, ip=ip)


@dsl_user_op
def _ldg_v4(addr, nc: bool, *, loc=None, ip=None):
    """16-byte global load of four packed bf16x2 words."""
    space = "global.nc" if nc else "global"
    res = _asm_se(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_lv(addr, loc=loc, ip=ip)],
        f"ld.{space}.v4.b32 {{$0, $1, $2, $3}}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _ldg_v4_if(valid, addr, nc: bool, *, loc=None, ip=None):
    """:func:`_ldg_v4` predicated on ``valid != 0`` (zeros otherwise)."""
    space = "global.nc" if nc else "global"
    res = _asm_se(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(valid, loc=loc, ip=ip), _lv(addr, loc=loc, ip=ip)],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $4, 0;\n"
        "mov.b32 $0, 0;\nmov.b32 $1, 0;\nmov.b32 $2, 0;\nmov.b32 $3, 0;\n"
        f"@p ld.{space}.v4.b32 {{$0, $1, $2, $3}}, [$5];\n}}",
        "=&r,=&r,=&r,=&r,r,l",
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _stg_v4_if(valid, addr, words, *, loc=None, ip=None):
    _asm_se(
        None,
        [_iv(valid, loc=loc, ip=ip), _lv(addr, loc=loc, ip=ip)]
        + [_iv(w, loc=loc, ip=ip) for w in words],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $0, 0;\n@p st.global.v4.b32 [$1], {$2, $3, $4, $5};\n}",
        "r,l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _unpack_bf16x2(word, *, loc=None, ip=None):
    """``(float(lo), float(hi))`` of a packed bf16x2 word."""
    res = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [_iv(word, loc=loc, ip=ip)],
        "{\n.reg .b32 t;\nshl.b32 t, $2, 16;\nmov.b32 $0, t;\n"
        "and.b32 t, $2, 0xffff0000;\nmov.b32 $1, t;\n}",
        "=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _pack_bf16x2(lo, hi, *, loc=None, ip=None):
    """bf16x2 word ``{bf16_rn(hi), bf16_rn(lo)}``."""
    return Int32(
        _asm(
            T.i32(),
            [_fv(hi, loc=loc, ip=ip), _fv(lo, loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor(value, offset: int, *, loc=None, ip=None):
    return Float32(
        _asm_se(
            T.f32(),
            [_fv(value, loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {offset}, 0x1f, 0xffffffff;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp_b32(cond, a, b, *, loc=None, ip=None):
    """32-bit ``a if cond != 0 else b``."""
    return Int32(
        _asm_se(
            T.i32(),
            [_iv(cond, loc=loc, ip=ip), _iv(a, loc=loc, ip=ip), _iv(b, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nselp.b32 $0, $2, $3, p;\n}",
            "=r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_b32(value, offset: int, *, loc=None, ip=None):
    return Int32(
        _asm_se(
            T.i32(),
            [_iv(value, loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {offset}, 0x1f, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mx_absmax_bf16x8(w0, w1, w2, w3, *, loc=None, ip=None):
    """|x| max of eight BF16 values (four packed words) as two packed BF16 magnitudes, with the
    ``max.xorsign.abs.bf16x2`` of the MXFP8 quantizer (``mxfp8_lowm_gemm._abs_max_bf16x32``)."""
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
            "{\n.reg .b32 m0, m1;\n"
            "max.xorsign.abs.bf16x2 m0, $1, $2;\n"
            "max.xorsign.abs.bf16x2 m1, $3, $4;\n"
            "max.xorsign.abs.bf16x2 $0, m0, m1;\n}",
            "=r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mx_absmax_bf16x2(a, b, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(a, loc=loc, ip=ip), _iv(b, loc=loc, ip=ip)],
            "max.xorsign.abs.bf16x2 $0, $1, $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _stg_v2_if(valid, addr, w0, w1, *, loc=None, ip=None):
    _asm_se(
        None,
        [
            _iv(valid, loc=loc, ip=ip),
            _lv(addr, loc=loc, ip=ip),
            _iv(w0, loc=loc, ip=ip),
            _iv(w1, loc=loc, ip=ip),
        ],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $0, 0;\n@p st.global.v2.b32 [$1], {$2, $3};\n}",
        "r,l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_u8(addr, value, *, loc=None, ip=None):
    _asm_se(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
        "st.global.u8 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


def _mx_sf_offset(r, g, sf_blocks):
    """Byte offset of the UE8M0 scale of row ``r``, 32-element group ``g`` in the mid-M MXFP8 GEMM's
    ``[K/128][sf_blocks][512 B]`` layout (``mxfp8_lowm_gemm.Mxfp8MidQuantKernel``)."""
    rr = r & 127
    return ((g >> 2) * sf_blocks + (r >> 7)) * 512 + (rr & 31) * 16 + (rr >> 5) * 4 + (g & 3)


@dsl_user_op
def _poll_mailbox_v4(valid, addr, *, loc=None, ip=None):
    """16 bytes of a fused latent-MoE tail mailbox (the local copy of the up-projection's multicast
    all-gather, every empty BF16 lane holds ``-0``), polled until no lane is empty; zeros (no
    access) where ``valid`` is 0.

    The producer stores ``+0`` for a ``-0`` result, so a filled lane never reads as empty; each
    16-byte vector has one writer (the rank that owns its columns). The caller re-arms the vector
    to ``-0`` after ``griddepcontrol.wait`` via :func:`_rearm_mailbox_v4`."""
    res = _asm_se(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(valid, loc=loc, ip=ip), _lv(addr, loc=loc, ip=ip)],
        "{\n.reg .pred pv, pe;\n.reg .b32 t;\n"
        "mov.b32 $0, 0;\nmov.b32 $1, 0;\nmov.b32 $2, 0;\nmov.b32 $3, 0;\n"
        "setp.ne.u32 pv, $4, 0;\n@!pv bra MBX_DONE;\n"
        "MBX_POLL:\n"
        "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$5];\n"
        "and.b32 t, $0, 0xffff;\nsetp.eq.b32 pe, t, 0x8000;\n"
        "and.b32 t, $0, 0xffff0000;\nsetp.eq.or.b32 pe, t, 0x80000000, pe;\n"
        "and.b32 t, $1, 0xffff;\nsetp.eq.or.b32 pe, t, 0x8000, pe;\n"
        "and.b32 t, $1, 0xffff0000;\nsetp.eq.or.b32 pe, t, 0x80000000, pe;\n"
        "and.b32 t, $2, 0xffff;\nsetp.eq.or.b32 pe, t, 0x8000, pe;\n"
        "and.b32 t, $2, 0xffff0000;\nsetp.eq.or.b32 pe, t, 0x80000000, pe;\n"
        "and.b32 t, $3, 0xffff;\nsetp.eq.or.b32 pe, t, 0x8000, pe;\n"
        "and.b32 t, $3, 0xffff0000;\nsetp.eq.or.b32 pe, t, 0x80000000, pe;\n"
        "@pe bra MBX_POLL;\n"
        "MBX_DONE:\n}",
        "=&r,=&r,=&r,=&r,r,l",
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _rearm_mailbox_v4(valid, addr, *, loc=None, ip=None):
    """Re-arm a 16-byte mailbox vector to ``-0`` in every BF16 lane where ``valid != 0``."""
    _asm_se(
        None,
        [_iv(valid, loc=loc, ip=ip), _lv(addr, loc=loc, ip=ip)],
        "{\n.reg .pred p;\n.reg .b32 s;\n"
        "setp.ne.u32 p, $0, 0;\nmov.b32 s, 0x80008000;\n"
        "@p st.global.v4.b32 [$1], {s, s, s, s};\n}",
        "r,l",
        loc=loc,
        ip=ip,
    )


def _lamport_ops():
    """The family's Lamport all-reduce helpers (:mod:`..comm.lamport_ar`)."""
    return _lam


@dsl_user_op
def _selp(cond, a, b, *, loc=None, ip=None):
    """``a if cond != 0 else b``."""
    return Float32(
        _asm(
            T.f32(),
            [_iv(cond, loc=loc, ip=ip), _fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nselp.f32 $0, $2, $3, p;\n}",
            "=f,r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ex2_scaled(x, *, loc=None, ip=None):
    """``exp(x)`` as ``ex2.approx.ftz(x * log2(e))``."""
    return _f32_op(
        f"{{\n.reg .f32 t;\nmul.ftz.f32 t, $1, {_LOG2E};\nex2.approx.ftz.f32 $0, t;\n}}",
        x,
        loc=loc,
        ip=ip,
    )


def _warp_transpose_sum(values, lane):
    """Sums every value over the warp in ``len(values) - 1 + 5 - log2(len)`` shuffles.

    ``len(values)`` must be a power of two <= 32. Afterwards lane ``l`` holds the warp total of
    ``values[l >> (5 - log2(len(values)))]``.
    """
    offset = 16
    while len(values) > 1:
        half = len(values) // 2
        upper = Int32((lane & offset) != 0)
        reduced = []
        for i in range(half):
            mine = _selp(upper, values[i + half], values[i])
            send = _selp(upper, values[i], values[i + half])
            reduced.append(_add(mine, _shfl_xor(send, offset)))
        values = reduced
        offset //= 2
    total = values[0]
    while offset >= 1:
        total = _add(total, _shfl_xor(total, offset))
        offset //= 2
    return total


def _warp_sum(value):
    for offset in (16, 8, 4, 2, 1):
        value = _add(value, _shfl_xor(value, offset))
    return value


def _warp_max(value):
    for offset in (16, 8, 4, 2, 1):
        value = _max_ftz(value, _shfl_xor(value, offset))
    return value


@cute.jit
def _poll_raw_fast_v4(base: Int64, slot_bytes: int, n_ranks: int):
    """Straight-line Lamport poll of ``n_ranks`` 16-byte slots."""
    words = cute.make_rmem_tensor((n_ranks, 4), Int32)
    ready = Int32(0)
    while ready == 0:
        ready = Int32(1)
        for r in cutlass.range_constexpr(n_ranks):
            w = _lam.ld_volatile_v4(base + Int64(r * slot_bytes))
            words[r, 0], words[r, 1], words[r, 2], words[r, 3] = w[0], w[1], w[2], w[3]
            ready = ready & _lam.clean4(*w)
    return words


@cute.jit
def _store_helper_slots_v4(
    base_g: Int64,
    raw_smem: Int32,
    g_other: Int32,
    ltid: Int32,
    g_threads: int,
    slots_per_group: int,
):
    """Poll one helper group's ``slots_per_group`` rank slots and publish raw words to SMEM."""
    w_g = _poll_raw_fast_v4(base_g, HIDDEN_SIZE * 2, slots_per_group)
    for s in cutlass.range_constexpr(slots_per_group):
        slot_idx = g_other * Int32(slots_per_group) + Int32(s)
        off_b = (slot_idx * Int32(g_threads) + ltid) * Int32(16)
        _sts_v4_b32(raw_smem + off_b, w_g[s, 0], w_g[s, 1], w_g[s, 2], w_g[s, 3])


@cute.jit
def _reduce_multigroup_v4(
    w_g0,
    raw_smem: Int32,
    tidx: Int32,
    g_threads: int,
    world: int,
    slots_g0: int,
    chunk: int,
):
    """Rank-order FP32 sum matching ``lamport_ar.poll_reduce_v4`` from Group 0 registers + SMEM."""
    acc = [cutlass.Float32(0.0)] * 8
    for c0 in cutlass.range_constexpr(0, world, chunk):
        part = [cutlass.Float32(0.0)] * 8
        for r in cutlass.range_constexpr(c0, min(c0 + chunk, world)):
            if cutlass.const_expr(r < slots_g0):
                for q in cutlass.range_constexpr(4):
                    part[2 * q], part[2 * q + 1] = _lam.acc_bf16x2(
                        w_g0[r, q], part[2 * q], part[2 * q + 1]
                    )
            else:
                off_b = (Int32(r - slots_g0) * Int32(g_threads) + tidx) * Int32(16)
                sw = _lds_v4_b32(raw_smem + off_b)
                for q in cutlass.range_constexpr(4):
                    part[2 * q], part[2 * q + 1] = _lam.acc_bf16x2(
                        sw[q], part[2 * q], part[2 * q + 1]
                    )
        for i in cutlass.range_constexpr(8):
            acc[i] = _lam.add_f32(acc[i], part[i])
    return acc


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------


@cute.jit
def _snapshot_weights(
    lane, snap_smem, mbar_smem, eps, k: cutlass.Constexpr, parts: cutlass.Constexpr
):
    """Return the snapshot maximum, partition sum, and this lane's softmax weight."""
    nvals = 2 * k
    _mbar_wait_cluster(mbar_smem)

    # Snapshot totals (lane n < k), logits and the snapshot part of the softmax.
    logit = _neg_flt_max()
    if lane < k:
        tot_sq = _zero_f32()
        tot_dot = _zero_f32()
        for j in cutlass.range_constexpr(parts):
            tot_sq = _add(tot_sq, _lds_f32(snap_smem + (j * nvals + 2 * lane) * 4))
            tot_dot = _add(tot_dot, _lds_f32(snap_smem + (j * nvals + 2 * lane + 1) * 4))
        logit = _mul_ftz(tot_dot, _rsigma(tot_sq, eps))
    snap_max = _warp_max(logit)
    weight = _zero_f32()
    if lane < k:
        weight = _ex2_scaled(_add(logit, -snap_max))
    snap_sum = _warp_sum(weight)
    return snap_max, snap_sum, weight


@cute.jit
def _prefix_weights(lane, last_smem, mbar_smem, eps, snap_max, snap_sum, parts: cutlass.Constexpr):
    """Combine the new prefix logit with the snapshot partition."""
    _mbar_wait_cluster(mbar_smem + 8)
    part_sq = _zero_f32()
    part_dot = _zero_f32()
    if lane < parts:
        part_sq = _lds_f32(last_smem + lane * 8)
        part_dot = _lds_f32(last_smem + lane * 8 + 4)
    tot = _warp_transpose_sum([part_sq, part_dot], lane)
    tot_sq = _shfl_idx(tot, 0)
    tot_dot = _shfl_idx(tot, 16)
    last_logit = _mul_ftz(tot_dot, _rsigma(tot_sq, eps))

    # Softmax over all candidates: p_n = exp(logit_n - m_s) * a / den, p_last = b / den.
    new_max = _max_ftz(snap_max, last_logit)
    a = _ex2_scaled(_add(snap_max, -new_max))
    b = _ex2_scaled(_add(last_logit, -new_max))
    inv = _rcp_ftz(_fma(snap_sum, a, b))
    scale = _mul_ftz(a, inv)
    p_last = _mul_ftz(b, inv)
    return scale, p_last


@cute.jit
def _mixed_rms(lane, outsq_smem, mbar_smem, out_eps, parts: cutlass.Constexpr):
    _mbar_wait_cluster(mbar_smem + 16)
    part = _zero_f32()
    if lane < parts:
        part = _lds_f32(outsq_smem + lane * 4)
    out_rs = _rsigma(_warp_sum(part), out_eps)
    return out_rs


class AttnResFastKernel:
    """Vectorized variant: a cluster of ``c`` CTAs per token, one 16-byte vector per thread.

    Each CTA owns ``7168 / c`` contiguous elements and each thread eight of them (one 16-byte
    load per row), so a token's rows are read with ``8 x`` fewer instructions than by the
    per-element layout of the C++ kernels, and the statistics are summed in a different order:
    the results are not bit-identical to the C++ kernels (the updated prefix sum, an elementwise
    add, is). Before ``griddepcontrol.wait`` the snapshots' statistics, logits and their part of
    the softmax and of the mixture (``sum_n exp(logit_n - m) v_n``) are complete; after it the
    kernel reduces two numbers of the layer row (one cluster round), rescales the mixture and
    reduces its sum of squares (a second round).
    """

    def __init__(
        self,
        num_candidates: int,
        add_mode: int,
        use_pdl: bool,
        cluster: int = 4,
        lamport: bool = False,
        finish_world: int = 0,
        finish_chunk: int = 0,
        add_rn: bool = False,
        finish_two_shot: bool = False,
        mailbox: bool = False,
        early_trigger: bool = False,
        two_shot_bits: bool = False,
        write_pre_norm: bool = False,
        pre_poll_trigger: bool = False,
        poll_groups: int = 1,
        helper_clear: bool = False,
        mx_out: bool = False,
        wide_output: bool = False,
        projection_is_prefix: bool = False,
        publish_weights: bool = False,
        compact_verify: bool = False,
    ):
        if not MIN_CANDIDATES <= num_candidates <= MAX_CANDIDATES:
            raise ValueError(f"num_candidates={num_candidates} not in [2, 12]")
        if two_shot_bits and (not finish_world or finish_two_shot):
            raise ValueError("two_shot_bits applies to the one-shot finish")
        # One-shot finish with the two-shot transport's addend: the owner's broadcast word, whose
        # -0 halves are +0 (lamport_ar.finish_two_shot_v4).
        if projection_is_prefix and not (lamport and finish_world > 0 and add_mode == ADD_PREFIX):
            raise ValueError("a new residual block starts with the finished attention projection")
        self.projection_is_prefix = projection_is_prefix
        self.two_shot_bits = two_shot_bits
        if mailbox and (add_mode != ADD_PREFIX or lamport or not add_rn):
            raise ValueError("the mailbox addend is an ADD_PREFIX variant with add_rn, no Lamport")
        # The addend is the fused latent-MoE tail's output in its symmetric mailbox: polled
        # until every BF16 lane has arrived, then re-armed (see _poll_mailbox_v4).
        self.mailbox = mailbox
        if add_mode not in (ADD_NONE, ADD_PREFIX, ADD_MOE) or cluster not in (4, 8):
            raise ValueError(f"add_mode={add_mode} cluster={cluster}")
        if lamport and add_mode != ADD_PREFIX:
            raise ValueError("the Lamport addend is an ADD_PREFIX variant")
        if finish_world and (not lamport or finish_world < 2 or finish_chunk < 1):
            raise ValueError(
                f"the finish needs the Lamport addend, finish_world={finish_world} >= 2 "
                f"and finish_chunk={finish_chunk} >= 1"
            )
        if finish_two_shot and not finish_world:
            raise ValueError("finish_two_shot needs finish_world")
        if add_rn and add_mode != ADD_PREFIX:
            raise ValueError("add_rn selects the rounding of the ADD_PREFIX add")
        if poll_groups not in (1, 2, 4):
            raise ValueError(f"poll_groups={poll_groups} not in (1, 2, 4)")
        if poll_groups > 1:
            if (
                finish_world <= 0
                or finish_two_shot
                or cluster != 8
                or finish_world % poll_groups != 0
            ):
                raise ValueError(
                    f"poll_groups={poll_groups} requires one-shot cluster=8 with finish_world "
                    f"divisible by poll_groups (got finish_world={finish_world}, "
                    f"finish_two_shot={finish_two_shot}, cluster={cluster})"
                )
            helper_clear = True
        if helper_clear and finish_world <= 0:
            raise ValueError("helper_clear requires finish_world > 0")
        self.lamport = lamport
        # Finish: the addend is the pushed all-reduce over ``finish_world`` ranks, which this
        # kernel completes with the one-shot or (``finish_two_shot``) the two-shot transport (0:
        # the result of a finished two-shot all-reduce, polled from its broadcast stage).
        self.finish_world = finish_world
        self.finish_chunk = finish_chunk
        self.finish_two_shot = finish_two_shot
        self.poll_groups = poll_groups
        self.helper_clear = helper_clear
        # bf16(prefix + addend) with a round-to-nearest add (the MoE residual update's
        # arithmetic) instead of the C++ kernels' fast-math add.
        self.add_rn = add_rn
        # A Lamport finish or mailbox consumer polls its self-validating addend and computes the
        # mix before ``griddepcontrol.wait``, holding all global stores (and re-arms / state
        # rotation) until after the wait; without PDL the grid starts after its predecessor anyway.
        self.early_poll = finish_world > 0 or mailbox
        # Release the dependent grid early: before snapshot reduction on mailbox calls and
        # one-shot cluster=8 Lamport-finish calls (``pre_snap_trigger``), before dirty-buffer
        # clear and NVLink polling on other Lamport-finish calls (``pre_poll_trigger``), or right
        # after the self-validating poll otherwise.
        self.pre_poll_trigger = pre_poll_trigger and use_pdl and (finish_world > 0 or mailbox)
        self.pre_snap_trigger = self.pre_poll_trigger and (
            mailbox or (finish_world > 0 and not finish_two_shot and cluster == 8)
        )
        self.early_trigger = (early_trigger or self.pre_poll_trigger) and use_pdl
        self.write_pre_norm = write_pre_norm
        self.wide_output = wide_output
        self.publish_weights = publish_weights
        # MXFP8 copy of the output (E4M3 codes + UE8M0 scales of every 32 elements, the mid-M MXFP8
        # GEMM's activation layout, the bits of its Mxfp8MidQuantKernel). Its three addresses travel in
        # the Lamport / pre-norm arguments, which this variant does not use.
        if mx_out and (
            lamport or write_pre_norm or finish_world or poll_groups > 1 or helper_clear
        ):
            raise ValueError("mx_out excludes the Lamport addend and the pre-norm output")
        self.mx_out = mx_out
        self.defer_operand_loads = compact_verify
        self.buffered_snapshots = 2 if compact_verify and num_candidates == 6 else 0
        self.n = num_candidates
        self.k = num_candidates - 1
        self.c = cluster
        self.add_mode = add_mode
        self.use_pdl = use_pdl
        self.vecs = HIDDEN_SIZE // 8 // cluster  # 16-byte vectors per CTA, one per thread
        self.g_threads = (self.vecs + 31) // 32 * 32
        self.warps = self.g_threads // 32
        self.parts = cluster * self.warps  # warp partials per token
        assert self.parts <= 32
        if poll_groups > 1:
            self.helper_threads = (poll_groups - 1) * self.g_threads
            self.threads = poll_groups * self.g_threads
            self.slots_per_group = finish_world // poll_groups
            self.raw_smem_words = (poll_groups - 1) * self.slots_per_group * self.g_threads * 4
        elif helper_clear:
            self.helper_threads = 128
            self.threads = self.g_threads + 128
            self.slots_per_group = finish_world
            self.raw_smem_words = 0
        else:
            self.helper_threads = 0
            self.threads = self.g_threads
            self.slots_per_group = finish_world
            self.raw_smem_words = self.g_threads * 4 * self.buffered_snapshots
        # Snapshot statistics (sq, dot) per warp, padded to a power of two for the transpose sum.
        self.nvals = 2 * self.k
        self.width = 1 << (self.nvals - 1).bit_length()
        self.shift = 5 - (self.width.bit_length() - 1)

    @cute.jit
    def __call__(
        self,
        layer_addr: Int64,
        add_addr: Int64,
        add2_addr: Int64,
        block_addr: Int64,
        res_addr: Int64,
        rms_addr: Int64,
        out_w_addr: Int64,
        out_addr: Int64,
        upd_addr: Int64,
        lam_mc: Int64,
        lam_rank: Int32,
        m: Int32,
        eps: Float32,
        out_eps: Float32,
        pre_norm_addr: Int64,
        pre_norm_row_bytes: Int64,
        stream: cuda.CUstream,
    ):
        parts, nvals = self.parts, self.nvals
        if cutlass.const_expr(self.raw_smem_words > 0):
            raw_words = self.raw_smem_words

            @cute.struct
            class SharedStorageWithRaw:
                snap: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, parts * nvals], 16]
                last: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, parts * 2], 16]
                outsq: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, parts], 16]
                mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 4], 16]
                raw: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, raw_words], 16]

            self.shared_storage = SharedStorageWithRaw
        else:

            @cute.struct
            class SharedStorage:
                snap: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, parts * nvals], 16]
                last: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, parts * 2], 16]
                outsq: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, parts], 16]
                mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 4], 16]

            self.shared_storage = SharedStorage
        kernel = self.kernel(
            layer_addr,
            add_addr,
            add2_addr,
            block_addr,
            res_addr,
            rms_addr,
            out_w_addr,
            out_addr,
            upd_addr,
            lam_mc,
            lam_rank,
            m,
            eps,
            out_eps,
            pre_norm_addr,
            pre_norm_row_bytes,
        )
        kernel.launch(
            grid=(m * self.c, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(self.c, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        layer_addr: Int64,
        add_addr: Int64,
        add2_addr: Int64,
        block_addr: Int64,
        res_addr: Int64,
        rms_addr: Int64,
        out_w_addr: Int64,
        out_addr: Int64,
        upd_addr: Int64,
        lam_mc: Int64,
        lam_rank: Int32,
        m: Int32,
        eps: Float32,
        out_eps: Float32,
        pre_norm_addr: Int64,
        pre_norm_row_bytes: Int64,
    ):
        c, parts, nvals = self.c, self.parts, self.nvals
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        snap_smem = storage.snap.data_ptr().toint()
        last_smem = storage.last.data_ptr().toint()
        outsq_smem = storage.outsq.data_ptr().toint()
        mbar_smem = storage.mbar.data_ptr().toint()
        raw_smem = Int32(0)
        if cutlass.const_expr(self.raw_smem_words > 0):
            raw_smem = storage.raw.data_ptr().toint()

        token = bidx // c
        rank = bidx - token * c
        if cutlass.const_expr(self.finish_two_shot):
            # The rows this rank owns in the two-shot call go to the first CTA groups.
            token = _lam.two_shot_token(token, m, lam_rank, self.finish_world)
        if tidx == 0:
            for r in cutlass.range_constexpr(3):
                _mbar_init(mbar_smem + r * 8, 1)
            _mbar_arrive_expect_tx(mbar_smem, parts * nvals * 4)
            _mbar_arrive_expect_tx(mbar_smem + 8, parts * 2 * 4)
            _mbar_arrive_expect_tx(mbar_smem + 16, parts * 4)
            _fence_mbar_init()
        _cluster_arrive_relaxed()
        if cutlass.const_expr(self.pre_snap_trigger):
            # Release the dependent grid ahead of snapshot reduction and polling so it can
            # preload static read-only weights in parallel; its own ``griddepcontrol.wait`` still
            # waits for the upstream producer and this grid.
            _griddepcontrol_launch_dependents()

        if cutlass.const_expr(self.helper_clear):
            if tidx >= self.g_threads:
                h_tid = tidx - Int32(self.g_threads)
                cur_h, dirty_h, nbytes_h, dstages_h, c0_h, c1_h, c2_h, c3_h = _lam.lamport_state(
                    add2_addr
                )
                _lam.clear_dirty_stages(
                    add_addr,
                    dirty_h,
                    nbytes_h,
                    dstages_h,
                    c0_h,
                    c1_h,
                    c2_h,
                    c3_h,
                    Int32(bidx * self.helper_threads + h_tid),
                    m * (c * self.helper_threads),
                )
                if cutlass.const_expr(self.poll_groups > 1):
                    W = self.finish_world
                    g_other = h_tid // Int32(self.g_threads)
                    ltid = h_tid - g_other * Int32(self.g_threads)
                    first_rank = (g_other + Int32(1)) * Int32(self.slots_per_group)
                    if ltid < self.vecs:
                        base_g = (
                            _lam.stage_addr(add_addr, cur_h, Int32(0), 1, nbytes_h)
                            + Int64(token * W + first_rank) * (HIDDEN_SIZE * 2)
                            + Int64(rank * self.vecs + ltid) * 16
                        )
                        _store_helper_slots_v4(
                            base_g,
                            raw_smem,
                            g_other,
                            ltid,
                            self.g_threads,
                            self.slots_per_group,
                        )
                _bar_arrive(2, self.threads)
            else:
                self._group0_body(
                    bidx,
                    tidx,
                    warp,
                    lane,
                    rank,
                    token,
                    snap_smem,
                    last_smem,
                    outsq_smem,
                    mbar_smem,
                    raw_smem,
                    layer_addr,
                    add_addr,
                    add2_addr,
                    block_addr,
                    res_addr,
                    rms_addr,
                    out_w_addr,
                    out_addr,
                    upd_addr,
                    lam_mc,
                    lam_rank,
                    m,
                    eps,
                    out_eps,
                    pre_norm_addr,
                    pre_norm_row_bytes,
                )
        else:
            self._group0_body(
                bidx,
                tidx,
                warp,
                lane,
                rank,
                token,
                snap_smem,
                last_smem,
                outsq_smem,
                mbar_smem,
                raw_smem,
                layer_addr,
                add_addr,
                add2_addr,
                block_addr,
                res_addr,
                rms_addr,
                out_w_addr,
                out_addr,
                upd_addr,
                lam_mc,
                lam_rank,
                m,
                eps,
                out_eps,
                pre_norm_addr,
                pre_norm_row_bytes,
            )

    @cute.jit
    def _group0_body(
        self,
        bidx: Int32,
        tidx: Int32,
        warp: Int32,
        lane: Int32,
        rank: Int32,
        token: Int32,
        snap_smem: Int32,
        last_smem: Int32,
        outsq_smem: Int32,
        mbar_smem: Int32,
        raw_smem: Int32,
        layer_addr: Int64,
        add_addr: Int64,
        add2_addr: Int64,
        block_addr: Int64,
        res_addr: Int64,
        rms_addr: Int64,
        out_w_addr: Int64,
        out_addr: Int64,
        upd_addr: Int64,
        lam_mc: Int64,
        lam_rank: Int32,
        m: Int32,
        eps: Float32,
        out_eps: Float32,
        pre_norm_addr: Int64,
        pre_norm_row_bytes: Int64,
    ):
        c, k, parts, nvals = self.c, self.k, self.parts, self.nvals
        warps, shift = self.warps, self.shift
        valid = Int32(1)
        if cutlass.const_expr(self.vecs != self.g_threads):
            valid = Int32(tidx < self.vecs)
        col = Int64(rank * self.vecs + tidx) * 16
        row = Int64(token) * (HIDDEN_SIZE * 2)

        def load(addr, nc):
            if cutlass.const_expr(self.vecs != self.g_threads):
                return _ldg_v4_if(valid, addr, nc)
            return _ldg_v4(addr, nc)

        def unpack(words):
            out = []
            for w in words:
                lo, hi = _unpack_bf16x2(w)
                out.append(lo)
                out.append(hi)
            return out

        # ---- prologue: everything that does not depend on the previous grid ----
        res_w = unpack(load(res_addr + col, True))
        rms_w = unpack(load(rms_addr + col, True))
        out_w = []
        if cutlass.const_expr(not self.defer_operand_loads):
            out_w = load(out_w_addr + col, True)
        plane = Int64(m) * (HIDDEN_SIZE * 2)
        snaps = [load(block_addr + plane * n + row + col, True) for n in range(k)]
        prefix = []
        if cutlass.const_expr(
            self.add_mode != ADD_NONE
            and not self.projection_is_prefix
            and not self.defer_operand_loads
        ):
            prefix = load(layer_addr + row + col, True)
        q = [_mul_ftz(res_w[e], rms_w[e]) for e in range(8)]

        stats = []
        for n in cutlass.range_constexpr(k):
            if cutlass.const_expr(n < self.buffered_snapshots):
                _sts_v4_b32(raw_smem + (n * self.g_threads + tidx) * 16, *snaps[n])
            s_f = unpack(snaps[n])
            sq = _zero_f32()
            dot = _zero_f32()
            for e in cutlass.range_constexpr(8):
                sq = _fma(s_f[e], s_f[e], sq)
                dot = _fma(s_f[e], q[e], dot)
            stats.append(sq)
            stats.append(dot)
        for _ in cutlass.range_constexpr(self.width - nvals):
            stats.append(_zero_f32())
        warp_stat = _warp_transpose_sum(stats, lane)
        pair_lanes = 1 << (shift + 1)
        pair_idx = lane >> (shift + 1)
        sub2 = lane & (pair_lanes - 1)
        is_odd = (lane >> shift) & 1
        partner = _shfl_xor(warp_stat, 1 << shift)
        pair_sq = _selp(is_odd, partner, warp_stat)
        pair_dot = _selp(is_odd, warp_stat, partner)
        _cluster_wait()
        slot = snap_smem + ((rank * warps + warp) * k + pair_idx) * 8
        if cutlass.const_expr(pair_lanes >= c):
            if pair_idx < k:
                if sub2 < c:
                    _st_async_v2_f32(slot, sub2, mbar_smem, pair_sq, pair_dot)
        else:
            if pair_idx < k:
                for step in cutlass.range_constexpr(c // pair_lanes):
                    _st_async_v2_f32(slot, sub2 + step * pair_lanes, mbar_smem, pair_sq, pair_dot)
        if cutlass.const_expr(self.publish_weights):
            # Each CTA already has every warp partial. Warp zero reduces them and reuses their
            # storage after the cluster has finished publishing snapshot statistics.
            if warp == 0:
                peak, total, local_weight = _snapshot_weights(
                    lane, snap_smem, mbar_smem, eps, k, parts
                )
                if lane < k:
                    _sts_f32(snap_smem + lane * 4, local_weight)
                if lane == 0:
                    _sts_f32(snap_smem + k * 4, peak)
                    _sts_f32(snap_smem + (k + 1) * 4, total)
            _bar_sync(5, self.g_threads)
            snap_max = _lds_f32(snap_smem + k * 4)
            snap_sum = _lds_f32(snap_smem + (k + 1) * 4)
            weight = _zero_f32()
            if lane < k:
                weight = _lds_f32(snap_smem + lane * 4)
        else:
            snap_max, snap_sum, weight = _snapshot_weights(
                lane, snap_smem, mbar_smem, eps, k, parts
            )
        premix = [_zero_f32() for _ in range(8)]
        for n in cutlass.range_constexpr(k):
            w_n = _shfl_idx(weight, n)
            if cutlass.const_expr(n < self.buffered_snapshots):
                s_f = unpack(_lds_v4_b32(raw_smem + (n * self.g_threads + tidx) * 16))
            else:
                s_f = unpack(snaps[n])
            for e in cutlass.range_constexpr(8):
                premix[e] = _fma(w_n, s_f[e], premix[e])

        # ---- wait for the previous grid (early_poll: after the mix, before the first store) ----
        if cutlass.const_expr(self.use_pdl and not self.early_poll):
            _griddepcontrol_wait()
            if cutlass.const_expr(self.early_trigger):
                _griddepcontrol_launch_dependents()

        upd_words = []
        arr_old = Int32(0)  # early_poll: thread 0's arrival count (arrive_count / arrive_rotate)
        if cutlass.const_expr(self.add_mode == ADD_PREFIX):
            if cutlass.const_expr(self.lamport and self.finish_world > 0):
                # The addend is the all-reduce whose input every rank pushed into the next call on a
                # Lamport workspace (add_addr: its local unicast base, add2_addr: its state flags,
                # lam_mc: its multicast base, lam_rank: this rank), and this kernel is the call's
                # finish: it reads the rotation state, counts its CTA (the last one advances the
                # state) and re-arms the previous call's buffer. One-shot transport: it sums the
                # token's slot of every rank in rank order like lamport_ar.run_lamport_finish.
                # Two-shot transport: on the token's owner it sums the scatter slots and
                # multicasts the row, elsewhere it polls the broadcast row. Padding threads past
                # the row (valid == 0, e.g. 112..127 at c=8) skip polling and contribute zeros.
                # All of it runs before the wait (the producer released this grid after its own
                # wait, so the state is final and the dirty buffer's readers are done), except
                # the state advance, which follows the wait (below).
                W = self.finish_world
                if cutlass.const_expr(self.helper_clear):
                    cur, _d, nbytes, _s = _lam.ld_volatile_v4(add2_addr)
                    if cutlass.const_expr(self.pre_poll_trigger and not self.pre_snap_trigger):
                        _griddepcontrol_launch_dependents()
                else:
                    cur, dirty, nbytes, dstages, c0, c1, c2, c3 = _lam.lamport_state(add2_addr)
                    if cutlass.const_expr(self.pre_poll_trigger and not self.pre_snap_trigger):
                        # Release the dependent grid (e.g. MoE front) before dirty-buffer re-arm
                        # and NVLink polling so it can preload static read-only weights in parallel
                        # with both; its own ``griddepcontrol.wait`` still waits for the push
                        # producer and this grid.
                        _griddepcontrol_launch_dependents()
                    _lam.clear_dirty_stages(
                        add_addr,
                        dirty,
                        nbytes,
                        dstages,
                        c0,
                        c1,
                        c2,
                        c3,
                        Int32(bidx * self.g_threads + tidx),
                        m * (c * self.g_threads),
                    )
                # Every valid thread polls its slots from the start, while the producer still runs.
                if cutlass.const_expr(self.finish_two_shot):
                    if cutlass.const_expr(self.vecs != self.g_threads):
                        w0, w1, w2, w3 = Int32(0), Int32(0), Int32(0), Int32(0)
                        if valid != 0:
                            w0, w1, w2, w3 = _lam.finish_two_shot_v4(
                                add_addr,
                                lam_mc,
                                cur,
                                nbytes,
                                token,
                                Int32(rank * self.vecs + tidx) * 16,
                                lam_rank,
                                Int32(1),
                                W,
                                self.finish_chunk,
                                HIDDEN_SIZE,
                            )
                        addend = unpack([w0, w1, w2, w3])
                    else:
                        words = _lam.finish_two_shot_v4(
                            add_addr,
                            lam_mc,
                            cur,
                            nbytes,
                            token,
                            Int32(rank * self.vecs + tidx) * 16,
                            lam_rank,
                            Int32(1),
                            W,
                            self.finish_chunk,
                            HIDDEN_SIZE,
                        )
                        addend = unpack(words)
                    if cutlass.const_expr(self.helper_clear):
                        _bar_sync(2, self.threads)
                    else:
                        _bar_sync(1, self.g_threads)
                    if tidx == 0:
                        arr_old = _lam.arrive_count(add2_addr)
                elif cutlass.const_expr(self.poll_groups > 1):
                    S = self.slots_per_group
                    w_g0 = cute.make_rmem_tensor((S, 4), Int32)
                    for s_i in cutlass.range_constexpr(S):
                        for q_i in cutlass.range_constexpr(4):
                            w_g0[s_i, q_i] = Int32(0)
                    if valid != 0:
                        base_0 = (
                            _lam.stage_addr(add_addr, cur, Int32(0), 1, nbytes)
                            + Int64(token * W) * (HIDDEN_SIZE * 2)
                            + Int64(rank * self.vecs + tidx) * 16
                        )
                        polled_0 = _poll_raw_fast_v4(base_0, HIDDEN_SIZE * 2, S)
                        for s_i in cutlass.range_constexpr(S):
                            for q_i in cutlass.range_constexpr(4):
                                w_g0[s_i, q_i] = polled_0[s_i, q_i]
                    _bar_sync(2, self.threads)
                    if tidx == 0:
                        arr_old = _lam.arrive_count(add2_addr)
                    a0 = _zero_f32()
                    a1 = _zero_f32()
                    a2 = _zero_f32()
                    a3 = _zero_f32()
                    a4 = _zero_f32()
                    a5 = _zero_f32()
                    a6 = _zero_f32()
                    a7 = _zero_f32()
                    if valid != 0:
                        acc_v = _reduce_multigroup_v4(
                            w_g0, raw_smem, tidx, self.g_threads, W, S, self.finish_chunk
                        )
                        a0, a1, a2, a3 = acc_v[0], acc_v[1], acc_v[2], acc_v[3]
                        a4, a5, a6, a7 = acc_v[4], acc_v[5], acc_v[6], acc_v[7]
                    acc = [a0, a1, a2, a3, a4, a5, a6, a7]
                    if cutlass.const_expr(self.two_shot_bits):
                        words = [
                            _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[2 * i], acc[2 * i + 1]))
                            for i in range(4)
                        ]
                        addend = unpack([_selp_b32(valid, w, Int32(0)) for w in words])
                    else:
                        addend = [_selp(valid, _round_bf16(a), _zero_f32()) for a in acc]
                else:
                    if cutlass.const_expr(self.vecs != self.g_threads):
                        a0 = _zero_f32()
                        a1 = _zero_f32()
                        a2 = _zero_f32()
                        a3 = _zero_f32()
                        a4 = _zero_f32()
                        a5 = _zero_f32()
                        a6 = _zero_f32()
                        a7 = _zero_f32()
                        if valid != 0:
                            acc_v = _lam.poll_reduce_v4(
                                _lam.stage_addr(add_addr, cur, Int32(0), 1, nbytes)
                                + Int64(token * W) * (HIDDEN_SIZE * 2)
                                + Int64(rank * self.vecs + tidx) * 16,
                                HIDDEN_SIZE * 2,
                                W,
                                self.finish_chunk,
                            )
                            a0, a1, a2, a3 = acc_v[0], acc_v[1], acc_v[2], acc_v[3]
                            a4, a5, a6, a7 = acc_v[4], acc_v[5], acc_v[6], acc_v[7]
                        acc = [a0, a1, a2, a3, a4, a5, a6, a7]
                    else:
                        acc = _lam.poll_reduce_v4(
                            _lam.stage_addr(add_addr, cur, Int32(0), 1, nbytes)
                            + Int64(token * W) * (HIDDEN_SIZE * 2)
                            + Int64(rank * self.vecs + tidx) * 16,
                            HIDDEN_SIZE * 2,
                            W,
                            self.finish_chunk,
                        )
                    if cutlass.const_expr(self.two_shot_bits):
                        words = [
                            _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[2 * i], acc[2 * i + 1]))
                            for i in range(4)
                        ]
                        addend = unpack([_selp_b32(valid, w, Int32(0)) for w in words])
                    else:
                        addend = [_selp(valid, _round_bf16(a), _zero_f32()) for a in acc]
                    # Every thread of this CTA has seen its vectors of every rank, so every
                    # producer CTA that pushed them has read the rotation state (the push address
                    # depends on it); once every CTA of this grid has counted itself, the last one
                    # may advance it. The count is a relaxed atomic issued here whose result thread
                    # 0 reads only after its stores (arrive_rotate below): its round trip overlaps
                    # the mix instead of delaying warp 0 into the cluster rounds.
                    if cutlass.const_expr(self.helper_clear):
                        _bar_sync(2, self.threads)
                    else:
                        _bar_sync(1, self.g_threads)
                    if tidx == 0:
                        arr_old = _lam.arrive_count(add2_addr)
                if cutlass.const_expr(self.early_trigger and not self.pre_poll_trigger):
                    _griddepcontrol_launch_dependents()
            elif cutlass.const_expr(self.mailbox):
                # The addend is the fused MoE tail's [M, 7168] output in the local copy of its
                # multicast mailbox (add_addr), written by every rank's up-projection shard:
                # polled per vector before ``griddepcontrol.wait`` (every empty lane holds ``-0``)
                # and re-armed after the wait alongside the output stores. Threads past the row
                # neither poll nor store (their vector is another thread's).
                addend = unpack(_poll_mailbox_v4(valid, add_addr + row + col))
                if cutlass.const_expr(self.early_trigger and not self.pre_poll_trigger):
                    _griddepcontrol_launch_dependents()
            elif cutlass.const_expr(self.lamport):
                # The addend is the result of the MNNVL all-reduce that completed last on a Lamport
                # workspace (add_addr: its local unicast base, add2_addr: its state flags), finished
                # without the gather: polled from the broadcast stage of the call's buffer (see
                # lamport_ar.poll_result_v4). Threads past the row poll the row's first vector
                # and use zeros.
                off = _selp_b32(valid, Int32(rank * self.vecs + tidx) * 16, Int32(0))
                polled = _lamport_ops().poll_result_v4(
                    add_addr, add2_addr, Int32(token), off, HIDDEN_SIZE
                )
                addend = unpack([_selp_b32(valid, w, Int32(0)) for w in polled])
            else:
                addend = unpack(load(add_addr + row + col, False))
            if cutlass.const_expr(self.projection_is_prefix):
                x = addend
            else:
                if cutlass.const_expr(self.defer_operand_loads):
                    prefix = load(layer_addr + row + col, True)
                pre = unpack(prefix)
                if cutlass.const_expr(self.add_rn):
                    x = [_round_bf16(_add(pre[e], addend[e])) for e in range(8)]
                else:
                    x = [_round_bf16(_add_ftz(pre[e], addend[e])) for e in range(8)]
        elif cutlass.const_expr(self.add_mode == ADD_MOE):
            routed = unpack(load(add_addr + row + col, False))
            shared = unpack(load(add2_addr + row + col, False))
            if cutlass.const_expr(self.defer_operand_loads):
                prefix = load(layer_addr + row + col, True)
            pre = unpack(prefix)
            x = [
                _round_bf16(_add(pre[e], _round_bf16(_add(routed[e], shared[e])))) for e in range(8)
            ]
        else:
            x = unpack(load(layer_addr + row + col, False))
        if cutlass.const_expr(self.add_mode != ADD_NONE):
            upd_words = [_pack_bf16x2(x[2 * i], x[2 * i + 1]) for i in range(4)]
            if cutlass.const_expr(not self.early_poll):
                _stg_v4_if(valid, upd_addr + row + col, upd_words)

        sq = _zero_f32()
        dot = _zero_f32()
        for e in cutlass.range_constexpr(8):
            sq = _fma(x[e], x[e], sq)
            dot = _fma(x[e], q[e], dot)
        # Lanes 0-15 hold the warp's sum of squares, lanes 16-31 its dot product.
        pair = _warp_transpose_sum([sq, dot], lane)
        pair_dot = _shfl_xor(pair, 16)
        if lane < c:
            _st_async_v2_f32(
                last_smem + (rank * warps + warp) * 8,
                lane,
                mbar_smem + 8,
                pair,
                pair_dot,
            )
        if cutlass.const_expr(self.publish_weights):
            if warp == 0:
                snapshot_scale, last_weight = _prefix_weights(
                    lane, last_smem, mbar_smem, eps, snap_max, snap_sum, parts
                )
                if lane == 0:
                    _sts_f32(snap_smem + (k + 2) * 4, snapshot_scale)
                    _sts_f32(snap_smem + (k + 3) * 4, last_weight)
            _bar_sync(5, self.g_threads)
            scale = _lds_f32(snap_smem + (k + 2) * 4)
            p_last = _lds_f32(snap_smem + (k + 3) * 4)
        else:
            scale, p_last = _prefix_weights(
                lane, last_smem, mbar_smem, eps, snap_max, snap_sum, parts
            )
        mixed = [_round_bf16(_fma(p_last, x[e], _mul_ftz(scale, premix[e]))) for e in range(8)]
        out_sq = _zero_f32()
        for e in cutlass.range_constexpr(8):
            out_sq = _fma(mixed[e], mixed[e], out_sq)
        out_sq = _warp_sum(out_sq)
        if lane < c:
            _st_async_b32(outsq_smem + (rank * warps + warp) * 4, lane, mbar_smem + 16, out_sq)
        if cutlass.const_expr(self.publish_weights):
            if warp == 0:
                inv_rms = _mixed_rms(lane, outsq_smem, mbar_smem, out_eps, parts)
                if lane == 0:
                    _sts_f32(snap_smem + (k + 4) * 4, inv_rms)
            _bar_sync(5, self.g_threads)
            out_rs = _lds_f32(snap_smem + (k + 4) * 4)
        else:
            out_rs = _mixed_rms(lane, outsq_smem, mbar_smem, out_eps, parts)

        if cutlass.const_expr(self.defer_operand_loads):
            out_w = load(out_w_addr + col, True)
        w_out = unpack(out_w)
        y = [_mul_ftz(_round_bf16(_mul_ftz(mixed[e], out_rs)), w_out[e]) for e in range(8)]
        words = [_pack_bf16x2(y[2 * i], y[2 * i + 1]) for i in range(4)]
        mixed_words = []
        if cutlass.const_expr(self.write_pre_norm):
            mixed_words = [_pack_bf16x2(mixed[2 * i], mixed[2 * i + 1]) for i in range(4)]
        if cutlass.const_expr(self.early_poll):
            # Every store of this grid follows the wait: its output buffers may reuse memory that
            # the producer, or a grid between it and this one, still reads.
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()
            _stg_v4_if(valid, upd_addr + row + col, upd_words)
        _stg_v4_if(valid, out_addr + row + col, words)
        if cutlass.const_expr(self.wide_output):
            fbits = []
            for j in cutlass.range_constexpr(4):
                fbits.append(words[j] << 16)
                fbits.append(words[j] & Int32(-65536))
            addr = pre_norm_addr + (row + col) * 2
            _stg_v4_if(valid, addr, fbits[:4])
            _stg_v4_if(valid, addr + 16, fbits[4:])

        if cutlass.const_expr(self.mx_out):
            # (pre_norm_addr, lam_mc, lam_rank) = (codes, scales, scale atoms of 128 rows)
            self._store_mx(valid, tidx, rank, token, m, words, pre_norm_addr, lam_mc, lam_rank)
        if cutlass.const_expr(self.write_pre_norm):
            pre_norm_row = Int64(token) * pre_norm_row_bytes
            _stg_v4_if(valid, pre_norm_addr + pre_norm_row + col, mixed_words)
        if cutlass.const_expr(self.mailbox):
            _rearm_mailbox_v4(valid, add_addr + row + col)
        if cutlass.const_expr(self.finish_world > 0):
            # The last CTA to count advances the workspace (its count was issued after the poll).
            if tidx == 0:
                _lam.arrive_rotate(
                    add2_addr,
                    arr_old,
                    m * c,
                    cur,
                    nbytes,
                    m,
                    self.finish_world,
                    HIDDEN_SIZE,
                    not self.finish_two_shot,
                    0,
                )

        # Release at the end unless released early (``early_trigger``).
        if cutlass.const_expr(self.use_pdl and not self.early_trigger):
            _bar_sync(4, self.g_threads)
            _griddepcontrol_launch_dependents()

    @cute.jit
    def _store_mx(
        self,
        valid: Int32,
        tidx: Int32,
        rank: Int32,
        token: Int32,
        m: Int32,
        words,
        q_addr: Int64,
        s_addr: Int64,
        sf_blocks: Int32,
    ):
        """E4M3 codes of this thread's eight BF16 outputs and, from the first of the four lanes of its
        32-element group, the group's UE8M0 scale (padding rows of the scale atoms get 127), exactly as
        ``Mxfp8MidQuantKernel`` quantizes the stored row: the group's |x| max (order-free), the same
        ``_ue8m0_of_amax`` / ``_bf16x2_inv_scale`` / ``_quant_bf16x8_to_e4m3`` instructions."""
        amax = _mx_absmax_bf16x8(words[0], words[1], words[2], words[3])
        amax = _mx_absmax_bf16x2(amax, _shfl_xor_b32(amax, 1))
        amax = _mx_absmax_bf16x2(amax, _shfl_xor_b32(amax, 2))
        e_a = _ue8m0_of_amax(amax)
        inv = _bf16x2_inv_scale(e_a)
        p0, p1 = _quant_bf16x8_to_e4m3(words[0], words[1], words[2], words[3], inv)
        vec = rank * self.vecs + tidx
        _stg_v2_if(valid, q_addr + Int64(token) * HIDDEN_SIZE + Int64(vec) * 8, p0, p1)
        if (tidx & 3) == 0:
            if valid != 0:
                g = vec >> 2
                _stg_u8(s_addr + Int64(_mx_sf_offset(token, g, sf_blocks)), e_a)
                pad = m + token
                while pad < sf_blocks * 128:
                    _stg_u8(s_addr + Int64(_mx_sf_offset(pad, g, sf_blocks)), Int32(127))
                    pad = pad + m


AttnResFastKernel.kernel.set_name_prefix(
    AttnResFastKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------


def fast_cluster_size(
    num_tokens: int,
    num_candidates: int,
    *,
    lamport_finish: bool = False,
    mailbox: bool = False,
) -> int:
    """CTAs per token of :class:`AttnResFastKernel`.

    Lamport-finish and mailbox calls use eight CTAs per token for ``M <= 8`` (at most 64 CTAs,
    leaving SM headroom for pre-poll PDL dependents) and four from 9 tokens on (at ``M = 16``,
    64 CTAs instead of 128 so dependent grids co-reside during polling). Other calls use eight
    CTAs per token for up to 16 tokens across all candidate counts and four from 17 tokens on
    where eight-CTA clusters would exceed one SM wave.
    """
    del num_candidates
    max_c8 = 8 if (lamport_finish or mailbox) else 16
    return 8 if num_tokens <= max_c8 else 4


#: With 56 registers, five 224-thread CTAs fit per SM. The four-CTA clusters for up to 184
#: tokens can run in one wave. The uncapped builds for larger candidate counts use 66–128
#: registers per thread and fit 74–148 tokens in one wave. Attention-TP servers can set the row
#: limit at model build. Zero disables the cap. With no override, reg_cap selects the local
#: SM103 verify shapes.
REG_CAP = 56
REG_CAP_MIN_CANDIDATES = 5
REG_CAP_MIN_TOKENS: int | None = None
#: Zero-spill register cap for 8-CTA-cluster Lamport-finish builds (``finish_world <= 16``, ``N <= 9``):
#: 104 regs x 128 threads = 13,312 regs, leaving 52,224 regs on an SM so a 448-thread ``moe_front`` CTA
#: can co-reside on the same SM when released early.
_FINISH_C8_REG_CAP = 104
#: Zero-spill register cap for multi-group 8-CTA-cluster one-shot Lamport-finish builds
#: (``poll_groups > 1``, ``finish_world <= 16``, ``N <= 9``): 96 regs per thread bounds CTA
#: register footprints to 24,576 regs for 2 groups (256 threads) and 49,152 regs for 4 groups
#: (512 threads).
_FINISH_C8_MG_REG_CAP = 96
#: Zero-spill register cap for 4-CTA-cluster Lamport-finish builds at ``finish_world <= 8`` and ``N <= 9``
#: from ``REG_CAP_MIN_TOKENS`` rows on: 96 regs x 224 threads = 21,504 regs (3 CTAs/SM, 111 tokens in one wave).
_FINISH_C4_W8_REG_CAP = 96


def _use_coefficient_warp(
    rows: int,
    candidates: int,
    cluster: int,
    add_mode: int,
    local_device: int | None,
) -> bool:
    """Whether warp zero publishes the mixing coefficients for a local BF16 verify row."""
    return (
        local_device is not None
        and REG_CAP_MIN_TOKENS is None
        and cluster == 4
        and add_mode == ADD_PREFIX
        and 120 <= rows < 192
        and 4 <= candidates <= 6
        and _supports_verify_register_cap(local_device)
    )


def reg_cap(
    num_tokens: int,
    num_candidates: int,
    cluster: int,
    early_poll: bool,
    finish_world: int = 0,
    poll_groups: int = 1,
    *,
    local_device: int | None = None,
    add_mode: int = ADD_NONE,
) -> int:
    """``maxrregcount`` of the vectorized kernel for this call (0: uncapped)."""
    if (
        early_poll
        and poll_groups > 1
        and cluster == 8
        and 0 < finish_world <= 16
        and num_candidates <= 9
    ):
        return _FINISH_C8_MG_REG_CAP
    if REG_CAP_MIN_TOKENS is None:
        # Five 224-thread CTAs fit on each SM103 SM at 56 registers per thread.
        # Above 184 rows even this build runs a second cluster wave.
        if (
            local_device is not None
            and cluster == 4
            and 120 <= num_tokens <= 184
            and 5 <= num_candidates <= 6
            and (num_tokens > 148 or (num_candidates == 6 and add_mode != ADD_NONE))
            and _supports_verify_register_cap(local_device)
        ):
            return REG_CAP
        return 0
    if REG_CAP_MIN_TOKENS <= 0:
        return 0
    if early_poll:
        if cluster == 8 and 0 < finish_world <= 16 and num_candidates <= 9:
            return _FINISH_C8_REG_CAP
        if (
            cluster == 4
            and 0 < finish_world <= 8
            and num_candidates <= 9
            and num_tokens >= REG_CAP_MIN_TOKENS
        ):
            return _FINISH_C4_W8_REG_CAP
        return 0
    if cluster != 4 or num_candidates < REG_CAP_MIN_CANDIDATES or num_tokens < REG_CAP_MIN_TOKENS:
        return 0
    return REG_CAP


@functools.cache
def _compiled(
    num_candidates: int,
    add_mode: int,
    use_pdl: bool,
    cluster: int,
    lamport: bool = False,
    finish_world: int = 0,
    finish_chunk: int = 0,
    add_rn: bool = False,
    finish_two_shot: bool = False,
    mailbox: bool = False,
    early_trigger: bool = False,
    max_regs: int = 0,
    two_shot_bits: bool = False,
    write_pre_norm: bool = False,
    pre_poll_trigger: bool = False,
    poll_groups: int = 1,
    helper_clear: bool = False,
    mx_out: bool = False,
    wide_output: bool = False,
    projection_is_prefix: bool = False,
    publish_weights: bool = False,
    compact_verify: bool = False,
):
    kernel = AttnResFastKernel(
        num_candidates,
        add_mode,
        use_pdl,
        cluster,
        lamport,
        finish_world,
        finish_chunk,
        add_rn,
        finish_two_shot,
        mailbox,
        early_trigger,
        two_shot_bits,
        write_pre_norm,
        pre_poll_trigger,
        poll_groups,
        helper_clear,
        mx_out,
        wide_output,
        projection_is_prefix,
        publish_weights,
        compact_verify,
    )
    addr = Int64(1 << 20)
    return cute.compile(
        kernel,
        addr,
        addr,
        addr,
        addr,
        addr,
        addr,
        addr,
        addr,
        addr,
        addr,
        Int32(0),
        Int32(1),
        Float32(1e-6),
        Float32(1e-6),
        addr,
        Int64(HIDDEN_SIZE * 2),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        **(
            dict(options=f"--ptxas-options '--maxrregcount={max_regs} --override-directive-values'")
            if max_regs
            else {}
        ),
    )


def run_attn_res(
    layer: torch.Tensor,
    addends: tuple[torch.Tensor, ...],
    block: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    out_weight: torch.Tensor,
    rms_eps: float,
    out_eps: float,
    output: torch.Tensor,
    updated: torch.Tensor | None,
    *,
    use_pdl: bool | None = None,
    lamport_addend: tuple[int, int] | None = None,
    lamport_finish: tuple[int, int, bool, int, int] | None = None,
    add_rn: bool = False,
    mailbox_addend: int | None = None,
    two_shot_bits: bool = False,
    pre_norm_out: torch.Tensor | None = None,
    wide_out: torch.Tensor | None = None,
    mx_out: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    projection_is_prefix: bool = False,
    tep16e2: bool = False,
) -> None:
    """Launch on the current stream (inputs are not validated).

    Args:
        layer: ``bf16 [M, 7168]``: the layer row without addends, else the prefix sum.
        addends: ``()``; ``(addend,)`` for ``bf16(layer + addend)``; ``(routed, shared)`` for
            ``bf16(layer + bf16(routed + shared))`` (all ``bf16 [M, 7168]``).
        block: ``bf16 [N - 1, M, 7168]`` snapshot rows, ``2 <= N <= 12``.
        res_weight, rms_weight: Score projection and its RMSNorm weight, ``bf16 [7168]``.
        out_weight: Weight of the trailing RMSNorm, ``bf16 [7168]``.
        rms_eps, out_eps: Epsilons of the two norms.
        output: ``bf16 [M, 7168]`` normalized mixture.
        updated: ``bf16 [M, 7168]`` updated prefix sum; required with addends.
        use_pdl: Launch with programmatic dependent launch.
        lamport_addend: ``(uc_local, flags)`` device addresses of an MNNVL Lamport workspace
            (``lamport_ar.LamportWorkspace``) instead of ``addends`` (which must be ``()``):
            ``bf16(layer + addend)`` with the ``[M, 7168]`` result of the all-reduce that
            completed last on the workspace, finished without its gather
            (``run_lamport_finish_in_place``), polled from its broadcast stage after
            ``griddepcontrol.wait``; the same bits as the gathered tensor, so the same results.
            The next all-reduce on the workspace re-arms that buffer: it must not start before
            this kernel completed (its producer must trigger only after its own
            ``griddepcontrol.wait``, as the push producers and the C++ kernels do).
        lamport_finish: ``(world, chunk, two_shot, mc_base, rank)`` with ``lamport_addend``: the
            addend is the all-reduce whose input every rank pushed into the next call on the
            workspace (``mc_base``: its multicast base, ``rank``: this rank of ``world``) with
            the one-shot or (``two_shot``) the two-shot transport, and this kernel finishes that
            call as ``lamport_ar.run_lamport_finish`` does (rank-order sums, ``chunk`` ranks per
            partial sum; two-shot: the owner of each row reduces and multicasts it, the others
            poll it), advances the rotation state and re-arms the previous call's buffer, so that
            no finish kernel runs in front of it. The addend has the bits of the finished
            all-reduce. The finish runs before ``griddepcontrol.wait``: as soon as it is resident
            the kernel reads the rotation state, re-arms the previous buffer, polls its slots,
            counts its CTA (a relaxed atomic: every producer CTA that pushed those slots has read
            the state) and computes the mix and the norm; then it waits for the previous grid,
            stores its outputs (which may reuse memory that grids still running read) and the
            last CTA advances the state; it releases its dependents after its stores.
            This is the post-projection half of a collective "sandwich" as two PDL grids: the
            producer (the push GEMM) releases this grid after its own wait, every rank's slots
            are polled while the producer runs, and the kernel boundary leaves the critical path.
            Requires that this grid is launched (programmatically or not) after the producer
            and that the producer triggers only after its own ``griddepcontrol.wait`` (the push
            variants do), so every earlier call on the workspace has completed at launch; with
            the two-shot transport every rank's CTAs must become co-resident (the grid is small:
            ``M * cluster`` CTAs, the owned rows first).
        add_rn: ``bf16(layer + addend)`` with a round-to-nearest FP32 add (the MoE residual
            update's arithmetic) instead of the C++ kernels' fast-math add (one addend).
        mailbox_addend: device address of the fused latent-MoE tail's mailbox rows (the local
            copy of its multicast all-gather, ``bf16 [M, 7168]``, ``-0`` marks an empty lane)
            instead of ``addends`` (which must be ``()``): ``bf16(layer + addend)`` with a
            round-to-nearest add (``add_rn`` is implied: the BF16 add of the tail output to the
            residual), each vector polled after ``griddepcontrol.wait`` and re-armed once read,
            as the tail's copy kernel does. The next tail call on the mailbox must not start
            before this kernel completed (its producers wait before they trigger).
        tep16e2: use the TP16 EP2 projection schedule for multi-request verify.
        two_shot_bits: (with a one-shot ``lamport_finish``) round the summed addend as the
            two-shot transport's owner does before it broadcasts the row (``-0`` halves become
            ``+0``), so the results are those of the two-shot transport with the same ``chunk``;
            the transport then follows the latency, not the bits.
        mx_out: ``(codes, scales, sf_blocks)``: also store the MXFP8 activation of ``output`` for
            the mid-M MXFP8 GEMM (``float8_e4m3fn [M, 7168]`` codes and its ``[56][sf_blocks][512]``
            byte scale layout, rows ``M .. 128 * sf_blocks`` scaled 127), the bits of
            ``mxfp8_lowm_gemm.Mxfp8MidQuantKernel`` on ``output``. Not with a Lamport addend or
            ``pre_norm_out``.
    """
    if use_pdl is None:
        use_pdl = _default_pdl()
    if two_shot_bits and (lamport_finish is None or lamport_finish[2]):
        raise ValueError("two_shot_bits needs a one-shot lamport_finish")
    mailbox = mailbox_addend is not None
    if mailbox:
        if addends or lamport_addend is not None:
            raise ValueError("the mailbox addend replaces addends")
        add_rn = True
    lamport = lamport_addend is not None
    if lamport and addends:
        raise ValueError("pass either addends or lamport_addend")
    if lamport_finish is not None and not lamport:
        raise ValueError("lamport_finish needs lamport_addend")
    add_mode = ADD_PREFIX if lamport or mailbox else len(addends)
    if add_rn and add_mode != ADD_PREFIX:
        raise ValueError("add_rn needs exactly one addend")
    cluster = fast_cluster_size(
        layer.shape[0],
        block.shape[0] + 1,
        lamport_finish=lamport_finish is not None,
        mailbox=mailbox,
    )
    finish_world, finish_chunk, finish_two_shot, lam_mc, lam_rank = (
        lamport_finish if lamport_finish is not None else (0, 0, False, 0, 0)
    )
    write_pre_norm = pre_norm_out is not None
    if write_pre_norm and updated is not None and torch._C._overlaps(pre_norm_out, updated):
        raise ValueError("pre_norm_out and the updated prefix must have separate storage")
    if wide_out is not None and (
        write_pre_norm
        or mx_out is not None
        or wide_out.shape != layer.shape
        or wide_out.dtype != torch.float32
        or wide_out.device != layer.device
        or not wide_out.is_contiguous()
        or wide_out.data_ptr() % 16
        or layer.shape[0] < 1
    ):
        raise ValueError("wide_out requires a separate contiguous aligned FP32 result")

    if mx_out is not None and (lamport or write_pre_norm):
        raise ValueError("mx_out excludes the Lamport addend and pre_norm_out")
    # Four CTAs per row fit in a single wave at 36 rows. At 42 and 48 rows the
    # next wave starts sooner when group zero also clears the dirty buffer.
    wide_verify = (
        tep16e2
        and finish_world == 16
        and finish_two_shot
        and cluster == 4
        and layer.shape[0] in (36, 42, 48)
        and _is_sm103(layer.get_device())
    )
    pre_poll_trigger = (
        use_pdl
        and (layer.shape[0] <= _PRE_POLL_TRIGGER_MAX_M or wide_verify)
        and (
            (finish_world > 0 and attn_res_pre_poll_trigger_enabled())
            or (mailbox and attn_res_post_moe_pre_poll_enabled())
        )
    )
    early_trigger = (use_pdl and layer.shape[0] <= _EARLY_TRIGGER_MAX_M) or pre_poll_trigger
    poll_groups, helper_clear = (
        lamport_finish_groups(
            cluster,
            finish_world,
            finish_two_shot,
            sm103_verify=(
                finish_world == 16
                and not finish_two_shot
                and layer.shape[0] == 8
                and _is_sm103(layer.get_device())
            ),
        )
        if finish_world > 0 and use_pdl and not (wide_verify and layer.shape[0] > 36)
        else (1, False)
    )
    local_device = (
        layer.get_device()
        if use_pdl and not (lamport or mailbox or write_pre_norm or early_trigger)
        else None
    )
    publish_weights = mx_out is None and _use_coefficient_warp(
        layer.shape[0], block.shape[0] + 1, cluster, add_mode, local_device
    )
    max_regs = reg_cap(
        layer.shape[0],
        block.shape[0] + 1,
        cluster,
        finish_world > 0,
        finish_world,
        poll_groups,
        local_device=local_device,
        add_mode=add_mode,
    )
    # Defer weights and retain two snapshot vectors in shared memory when the
    # five-CTA verify schedule would spill them into the local stack.
    compact_verify = (
        REG_CAP_MIN_TOKENS is None
        and local_device is not None
        and max_regs == REG_CAP
        and mx_out is None
        and (block.shape[0] != 4 or add_mode != ADD_NONE or wide_out is None)
    )
    compiled = _compiled(
        block.shape[0] + 1,
        add_mode,
        use_pdl,
        cluster,
        lamport,
        finish_world,
        finish_chunk,
        add_rn,
        finish_two_shot,
        mailbox,
        early_trigger,
        max_regs,
        two_shot_bits,
        write_pre_norm,
        pre_poll_trigger,
        poll_groups,
        helper_clear,
        mx_out is not None,
        wide_out is not None,
        projection_is_prefix,
        publish_weights,
        compact_verify,
    )
    if lamport:
        add_addr, add2_addr = lamport_addend
    elif mailbox:
        add_addr, add2_addr = mailbox_addend, 0
    else:
        add_addr = addends[0].data_ptr() if add_mode >= 1 else 0
        add2_addr = addends[1].data_ptr() if add_mode == 2 else 0
    compiled(
        Int64(layer.data_ptr()),
        Int64(add_addr),
        Int64(add2_addr),
        Int64(block.data_ptr()),
        Int64(res_weight.data_ptr()),
        Int64(rms_weight.data_ptr()),
        Int64(out_weight.data_ptr()),
        Int64(output.data_ptr()),
        Int64(updated.data_ptr() if add_mode else 0),
        Int64(mx_out[1].data_ptr() if mx_out is not None else lam_mc),
        Int32(mx_out[2] if mx_out is not None else lam_rank),
        Int32(layer.shape[0]),
        Float32(rms_eps),
        Float32(out_eps),
        Int64(
            mx_out[0].data_ptr()
            if mx_out is not None
            else (
                wide_out.data_ptr()
                if wide_out is not None
                else pre_norm_out.data_ptr()
                if write_pre_norm
                else 0
            )
        ),
        Int64(pre_norm_out.stride(0) * 2 if write_pre_norm else 0),
        cuda.CUstream(torch.cuda.current_stream(layer.device).cuda_stream),
    )


def k31_attn_res_rmsnorm(
    layer: torch.Tensor,
    block: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    out_weight: torch.Tensor,
    rms_eps: float,
    out_eps: float,
    *,
    pre_norm_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attention-residual mix of ``block`` and ``layer`` followed by RMSNorm.

    ``layer [M, 7168]``, ``block [N - 1, M, 7168]``. The statistics are summed in another order than
    ``trtllm::attn_res_rmsnorm_fwd``'s, so the output can differ from it by one BF16 rounding step in a
    small fraction of the elements. When ``pre_norm_out`` is provided (``bf16 [M, 7168]``, unit
    last-dim stride, 16-byte aligned base and row stride), the pre-RMSNorm mixed residual is stored
    into it alongside the normalized output.
    """
    output = torch.empty_like(layer)
    run_attn_res(
        layer,
        (),
        block,
        res_weight,
        rms_weight,
        out_weight,
        rms_eps,
        out_eps,
        output,
        None,
        pre_norm_out=pre_norm_out,
    )
    return output


def k31_attn_res_add_rmsnorm(
    prefix: torch.Tensor,
    addend: torch.Tensor,
    block: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    out_weight: torch.Tensor,
    rms_eps: float,
    out_eps: float,
    *,
    updated_out: torch.Tensor | None = None,
    pre_norm_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(bf16(prefix + addend), output)``: the residual add, then the mix and RMSNorm.

    The updated prefix is bit-identical to ``trtllm::attn_res_add_rmsnorm_fwd``'s; the output can
    differ from it by one BF16 rounding step in a small fraction of the elements (see
    :func:`k31_attn_res_rmsnorm`).
    """
    output = torch.empty_like(prefix)
    updated = updated_out if updated_out is not None else torch.empty_like(prefix)
    run_attn_res(
        prefix,
        (addend,),
        block,
        res_weight,
        rms_weight,
        out_weight,
        rms_eps,
        out_eps,
        output,
        updated,
        pre_norm_out=pre_norm_out,
    )
    return updated, output


def k31_attn_res_moe_add_rmsnorm(
    prefix: torch.Tensor,
    routed: torch.Tensor,
    shared: torch.Tensor,
    block: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    out_weight: torch.Tensor,
    rms_eps: float,
    out_eps: float,
    *,
    mx_out: tuple[torch.Tensor, torch.Tensor, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(bf16(prefix + bf16(routed + shared)), output)``: the MoE residual update of the previous
    layer (two round-to-nearest BF16 adds, the bits of ``prefix + (routed + shared)`` in torch),
    then the mix and RMSNorm (see :func:`k31_attn_res_rmsnorm`). ``mx_out``: see
    :func:`run_attn_res`."""
    output = torch.empty_like(prefix)
    updated = torch.empty_like(prefix)
    run_attn_res(
        prefix,
        (routed, shared),
        block,
        res_weight,
        rms_weight,
        out_weight,
        rms_eps,
        out_eps,
        output,
        updated,
        mx_out=mx_out,
    )
    return updated, output


def k31_attn_res_mailbox_add_rmsnorm(
    prefix: torch.Tensor,
    mailbox: torch.Tensor,
    block: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    out_weight: torch.Tensor,
    rms_eps: float,
    out_eps: float,
    *,
    updated_out: torch.Tensor | None = None,
    pre_norm_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(bf16(prefix + moe), output)`` with ``moe`` polled from the fused latent-MoE tail's mailbox.

    ``mailbox``: the tail's mailbox (``KimiK3LatentMoETail.forward_to_mailbox``, ``bf16 [1,
    capacity, 7168]``) whose first ``M`` rows the last tail call is filling; every vector is polled
    until all its lanes arrived (an empty lane holds ``-0``) after ``griddepcontrol.wait`` and
    re-armed to ``-0`` once read, which is what the tail's copy kernel does, so the copy, the
    residual add (round-to-nearest, the bits of ``prefix + moe`` in torch) and the mix are one
    launch. The next tail call on the mailbox must not start before this kernel completed.
    Optional ``updated_out`` receives the updated prefix directly (e.g. a snapshot bank slot);
    optional ``pre_norm_out`` receives the pre-RMSNorm mixed residual alongside the normalized
    output.
    """
    output = torch.empty_like(prefix)
    updated = updated_out if updated_out is not None else torch.empty_like(prefix)
    run_attn_res(
        prefix,
        (),
        block,
        res_weight,
        rms_weight,
        out_weight,
        rms_eps,
        out_eps,
        output,
        updated,
        mailbox_addend=mailbox.data_ptr(),
        pre_norm_out=pre_norm_out,
    )
    return updated, output


def k31_attn_res_lamport_add_rmsnorm(
    prefix: torch.Tensor | None,
    uc_local: int,
    flags: int,
    block: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    out_weight: torch.Tensor,
    rms_eps: float,
    out_eps: float,
    finish_world: int,
    finish_chunk: int,
    finish_two_shot: bool,
    mc_base: int,
    rank: int,
    add_rn: bool,
    two_shot_bits: bool = False,
    *,
    tep16e2: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(bf16(prefix + addend), output)``: the mix and RMSNorm of
    :func:`k31_attn_res_add_rmsnorm` with the ``[M, 7168]`` addend read from the MNNVL Lamport
    workspace ``(uc_local, flags)`` (``lamport_ar.LamportWorkspace``: local buffer address and
    rotation-state address).

    A missing prefix starts a residual block with the finished projection itself.

    ``finish_world == 0``: the addend is the result of the two-shot all-reduce that completed last
    on the workspace, finished without its gather (``lamport_ar.run_lamport_finish_in_place``).
    Otherwise the addend is the all-reduce whose input every rank of ``finish_world`` pushed for
    the next call on the workspace (``bf16_ar_push_gemm``), and this kernel finishes it as
    ``lamport_ar.run_lamport_finish`` does (``finish_chunk`` ranks per partial sum, one-shot or
    ``finish_two_shot`` transport, ``mc_base`` the workspace's multicast base, ``rank`` this rank),
    so the finish kernel does not run; the addend has the bits of the finished all-reduce. The
    finish and the mix run before ``griddepcontrol.wait``, the stores after it.
    ``add_rn``: round-to-nearest add (the bits of the torch add) instead of the engine attn_res
    ops' flush-to-zero add; ``two_shot_bits`` (with a one-shot finish): the addend has the
    two-shot transport's bits. See :func:`run_attn_res` for the producer
    ordering rules."""
    shape = block[0] if prefix is None else prefix
    output = torch.empty_like(shape)
    updated = torch.empty_like(shape)
    run_attn_res(
        shape,
        (),
        block,
        res_weight,
        rms_weight,
        out_weight,
        rms_eps,
        out_eps,
        output,
        updated,
        lamport_addend=(uc_local, flags),
        lamport_finish=(
            (finish_world, finish_chunk, finish_two_shot, mc_base, rank) if finish_world else None
        ),
        add_rn=add_rn,
        two_shot_bits=two_shot_bits and bool(finish_world),
        projection_is_prefix=prefix is None,
        tep16e2=tep16e2,
    )
    return updated, output


__all__ = [
    "ADD_NONE",
    "ADD_PREFIX",
    "HIDDEN_SIZE",
    "MAX_CANDIDATES",
    "MIN_CANDIDATES",
    "AttnResFastKernel",
    "attn_res_lamport_multigroup_enabled",
    "attn_res_post_moe_pre_poll_enabled",
    "attn_res_pre_poll_trigger_enabled",
    "fast_cluster_size",
    "k31_attn_res_add_rmsnorm",
    "k31_attn_res_lamport_add_rmsnorm",
    "k31_attn_res_mailbox_add_rmsnorm",
    "k31_attn_res_moe_add_rmsnorm",
    "k31_attn_res_rmsnorm",
    "lamport_finish_groups",
    "run_attn_res",
]

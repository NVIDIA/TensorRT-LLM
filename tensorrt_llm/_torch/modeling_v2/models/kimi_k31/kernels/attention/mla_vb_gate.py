# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused MLA V up-projection and output sigmoid gate (CuTe DSL, SM100 / SM103 / SM107).

Computes, per token ``m`` in ``[0, M)``, head ``h`` in ``[0, H)``, and output channel ``d`` in
``[0, 128)``:

    v[m, h, d]   = bf16(sum_{k=0}^{511} fp32(latent[m, h, k]) * fp32(v_b_proj[h, d, k]))
    out[m, h, d] = bf16(fp32(v[m, h, d]) * fp32(bf16(sigmoid(gate[m, h * 128 + d]))))

The sigmoid and gate multiply execute the exact PTX sequence of
:mod:`..activation.sigmoid_gate_mul`, bit-identical to PyTorch ``v * gate.sigmoid()`` across all
65,536 BF16 gate values (denormals included). The V up-projection accumulates in IEEE FP32
(``fma.rn.f32``) across ``kv_lora_rank = 512`` and rounds once to BF16.

Schedule:
- For ``1 <= M <= TC_MAX_ROWS`` (unless opted out via ``TRTLLM_K31_MLA_VB_GATE_TC=0``),
  :class:`MlaVbGateTCKernel` runs 8 warps (256 threads) per CTA, 8 output channels per CTA
  (16 CTAs per head), splitting ``K = 512`` across warps (64 K per warp, 4 Tensor Core
  ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` instructions per warp). For
  ``17 <= M <= TC_MAX_ROWS`` the grid tiles across 16-token chunks along ``grid.y`` so every
  16-token tile preloads its gate and executes in parallel across SMs, reducing the ``[16, 8]``
  FP32 partials in 4 KiB shared memory before applying the exact BF16 sigmoid gate.
- When the Tensor-Core path is opted out (``TRTLLM_K31_MLA_VB_GATE_TC=0``),
  :class:`MlaVbGateKernel` runs 4 warps (128 threads) per CTA, 2 output channels per warp, spanning
  ``K = 512`` in registers.

Under programmatic dependent launch, weights (and, when ``preload_gate`` is set, the gate and its
sigmoid) load before ``griddepcontrol.wait``; ``griddepcontrol.launch_dependents`` fires right
after the wait so the following ``o_proj`` GEMM can stream its weights while this kernel computes
and stores.
"""

from __future__ import annotations

import functools
import os

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

try:
    from cuda.bindings import driver as cuda
except ImportError:
    from cuda import cuda

#: Specialized MLA dimensions for Kimi K3.1.
KV_LORA_RANK = 512
V_HEAD_DIM = 128
#: Threads and output tiling per CTA.
THREADS = 128
WARPS = THREADS // 32
DIMS_PER_WARP = 2
DIMS_PER_CTA = WARPS * DIMS_PER_WARP
CTAS_PER_HEAD = V_HEAD_DIM // DIMS_PER_CTA
#: Tokens processed per inner-loop chunk (matches 16-value warp transpose reduction).
TOKEN_CHUNK = 8
#: Token tile height of one Tensor-Core m16n8k16 pass.
TC_TILE_ROWS = 16
#: Opt-in override (MXFP8/BF16 gate) of the fused path's row bound (``TC_MAX_ROWS`` and ``MAX_ROWS``):
#: unset = 64 (default). The Tensor-Core kernel tiles any ``M`` over ``grid.y = ceil(M / 16)`` 16-token tiles.
ENV_MLA_VB_GATE_MAX_ROWS = "TRTLLM_K31_NV_MLA_VB_GATE_MAX_ROWS"
_MAX_ROWS_DEFAULT = 64


def _max_rows_env() -> int:
    raw = os.environ.get(ENV_MLA_VB_GATE_MAX_ROWS, "").strip()
    if not raw:
        return _MAX_ROWS_DEFAULT
    rows = int(raw)
    if not 1 <= rows <= 256:
        raise ValueError(f"{ENV_MLA_VB_GATE_MAX_ROWS}={raw!r}: expected a row bound in 1..256")
    return rows


#: Maximum row count served by the Tensor-Core m16n8k16 kernel.
TC_MAX_ROWS = _max_rows_env()
#: Warp and thread counts for the Tensor-Core m16n8k16 kernel (K_slice = 64, 4 MMAs/warp).
TC_WARPS = 8
TC_THREADS = TC_WARPS * 32
#: Maximum row count served by the fused low-M path.
MAX_ROWS = TC_MAX_ROWS
#: Environment opt-out for the Tensor-Core m16n8k16 path (enabled by default for 1 <= M <= TC_MAX_ROWS).
ENV_MLA_VB_GATE_TC = "TRTLLM_K31_MLA_VB_GATE_TC"


def tc_enabled() -> bool:
    """Whether the Tensor-Core ``mma.sync.m16n8k16`` path is enabled for ``1 <= M <= TC_MAX_ROWS``."""
    return os.environ.get(ENV_MLA_VB_GATE_TC, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


_OPTIONS = "--opt-level 2 --enable-tvm-ffi"

# Single-lane exact BF16 sigmoid matching kernels/activation/sigmoid_gate_mul._LANE:
# input $1 is a 32-bit word whose low 16 bits hold the BF16 gate value; output $0 is the FP32
# value of bf16(sigmoid(gate)).
_SIGMOID_F32_ASM = """
{
.reg .b16 g, qh;
.reg .b32 a, t, j, k, r, e, s, d, q, v, w, u;
.reg .pred pf, pi;
cvt.u16.u32 g, $1;
cvt.f32.bf16 a, g;
neg.f32 a, a;
fma.rn.ftz.f32 t, a, 0f3BBB989D, 0f3F000000;
cvt.ftz.sat.f32.f32 t, t;
fma.rm.ftz.f32 j, t, 0f437C0000, 0f4B400001;
add.rn.f32 k, j, 0fCB40007F;
neg.f32 k, k;
fma.rn.ftz.f32 r, a, 0f3FB8AA3B, k;
fma.rn.ftz.f32 r, a, 0f32A57060, r;
ex2.approx.ftz.f32 e, r;
shl.b32 s, j, 23;
fma.rn.f32 d, e, s, 0f3F800000;
setp.lt.f32 pf, d, 0f7E800000;
mul.rn.f32 v, d, 0f3E800000;
selp.b32 v, d, v, pf;
rcp.approx.ftz.f32 w, v;
fma.rn.f32 u, v, w, 0fBF800000;
neg.f32 u, u;
fma.rn.f32 q, w, u, w;
mul.rn.f32 v, q, 0f3E800000;
selp.b32 q, q, v, pf;
setp.eq.f32 pi, d, 0f7F800000;
selp.b32 q, 0, q, pi;
cvt.rn.bf16.f32 qh, q;
cvt.f32.bf16 $0, qh;
}
"""


def _asm(res, operands, text, constraints, side_effects: bool, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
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


@dsl_user_op
def _zero_f32(*, loc=None, ip=None):
    return Float32(_asm(T.f32(), [], "mov.b32 $0, 0f00000000;", "=f", False, loc=loc, ip=ip))


@dsl_user_op
def _fma(a, b, c, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip), _fv(c, loc=loc, ip=ip)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _add(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp(cond, a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_iv(cond, loc=loc, ip=ip), _fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nselp.f32 $0, $2, $3, p;\n}",
            "=f,r,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_f32(value, offset: int, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(value, loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {offset}, 0x1f, 0xffffffff;",
            "=f,f",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_i32(value, offset: int, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(value, loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {offset}, 0x1f, 0xffffffff;",
            "=r,r",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg_v8(addr, evict_first: bool, *, loc=None, ip=None):
    """32-byte (256-bit) global load of 16 BF16 elements (8 packed bf16x2 words)."""
    qualifier = "global.L1::evict_first" if evict_first else "global"
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [_lv(addr, loc=loc, ip=ip)],
        f"ld.{qualifier}.v8.b32 {{$0, $1, $2, $3, $4, $5, $6, $7}}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        True,
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)]


@dsl_user_op
def _ldg_b16_if(valid, addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(valid, loc=loc, ip=ip), _lv(addr, loc=loc, ip=ip)],
            "{\n.reg .pred p;\n.reg .b16 h;\nsetp.ne.u32 p, $1, 0;\nmov.b16 h, 0;\n"
            "@p ld.global.b16 h, [$2];\ncvt.u32.u16 $0, h;\n}",
            "=r,r,l",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _stg_v4(addr, words, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip)] + [_iv(w, loc=loc, ip=ip) for w in words],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _unpack_bf16x2(word, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [_iv(word, loc=loc, ip=ip)],
        "{\n.reg .b32 t;\nshl.b32 t, $2, 16;\nmov.b32 $0, t;\n"
        "and.b32 t, $2, 0xffff0000;\nmov.b32 $1, t;\n}",
        "=f,=f,r",
        False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _sigmoid_bf16_to_f32(g_u16, *, loc=None, ip=None):
    """Exact ``float(bf16(sigmoid(bf16(g_u16))))`` matching ``sigmoid_gate_mul``."""
    return Float32(
        _asm(T.f32(), [_iv(g_u16, loc=loc, ip=ip)], _SIGMOID_F32_ASM, "=f,r", False, loc=loc, ip=ip)
    )


@dsl_user_op
def _bf16_dot_mul_sig_to_u16(dot_f32, sig_f32, *, loc=None, ip=None):
    """``bf16_bits(float(bf16_rn(dot_f32)) * sig_f32)`` in the low 16 bits of an Int32."""
    return Int32(
        _asm(
            T.i32(),
            [_fv(dot_f32, loc=loc, ip=ip), _fv(sig_f32, loc=loc, ip=ip)],
            "{\n.reg .b16 xh, oh;\n.reg .f32 xf, p;\n"
            "cvt.rn.bf16.f32 xh, $1;\ncvt.f32.bf16 xf, xh;\n"
            "mul.rn.f32 p, xf, $2;\ncvt.rn.bf16.f32 oh, p;\ncvt.u32.u16 $0, oh;\n}",
            "=r,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sts_b32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(val, loc=loc, ip=ip)],
        "st.shared.b32 [$0], $1;",
        "r,r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_v4(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(addr, loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        True,
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _ldg_b32_evict(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.global.L1::evict_first.b32 $0, [$1];",
            "=r,l",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg_b32_if(valid, addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(valid, loc=loc, ip=ip), _lv(addr, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nmov.b32 $0, 0;\n"
            "@p ld.global.b32 $0, [$2];\n}",
            "=r,r,l",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [
            _iv(a0, loc=loc, ip=ip),
            _iv(a1, loc=loc, ip=ip),
            _iv(a2, loc=loc, ip=ip),
            _iv(a3, loc=loc, ip=ip),
            _iv(b0, loc=loc, ip=ip),
            _iv(b1, loc=loc, ip=ip),
            _fv(c0, loc=loc, ip=ip),
            _fv(c1, loc=loc, ip=ip),
            _fv(c2, loc=loc, ip=ip),
            _fv(c3, loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        True,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _sts_f32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _fv(val, loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_f32(addr, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_iv(addr, loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _stg_b32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(val, loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_sync(barrier_id: int, num_threads: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.sync {barrier_id}, {num_threads};", "", True, loc=loc, ip=ip)


@dsl_user_op
def _griddepcontrol_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "", True, loc=loc, ip=ip)


@dsl_user_op
def _griddepcontrol_launch_dependents(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "", True, loc=loc, ip=ip)


def _warp_transpose_sum_16(values, lane):
    """Sum 16 FP32 values across a warp in 16 shuffles; lane ``l`` holds ``values[l >> 1]``."""
    offset = 16
    while len(values) > 1:
        half = len(values) // 2
        upper = Int32((lane & offset) != 0)
        reduced = []
        for i in range(half):
            mine = _selp(upper, values[i + half], values[i])
            send = _selp(upper, values[i], values[i + half])
            reduced.append(_add(mine, _shfl_xor_f32(send, offset)))
        values = reduced
        offset //= 2
    total = values[0]
    total = _add(total, _shfl_xor_f32(total, 1))
    return total


class MlaVbGateKernel:
    """Fused BF16 MLA V up-projection (``K=512, D=128``) and exact BF16 sigmoid output gate."""

    def __init__(self, use_pdl: bool, preload_gate: bool, single_chunk: bool):
        self.use_pdl = use_pdl
        self.preload_gate = preload_gate
        self.single_chunk = single_chunk

    @cute.jit
    def __call__(
        self,
        latent: cute.Tensor,
        v_b_proj: cute.Tensor,
        gate: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            out_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, TOKEN_CHUNK * WARPS], 16]

        self.shared_storage = SharedStorage
        m = Int32(latent.shape[0])
        num_heads = Int32(v_b_proj.shape[0])
        gate_row_stride = Int64(gate.stride[0])
        self.kernel(
            latent.iterator.toint(),
            v_b_proj.iterator.toint(),
            gate.iterator.toint(),
            out.iterator.toint(),
            m,
            num_heads,
            gate_row_stride,
        ).launch(
            grid=[num_heads * CTAS_PER_HEAD, 1, 1],
            block=[THREADS, 1, 1],
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        latent_addr: Int64,
        vb_addr: Int64,
        gate_addr: Int64,
        out_addr: Int64,
        m: Int32,
        num_heads: Int32,
        gate_row_stride: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        out_smem = storage.out_buf.data_ptr().toint()

        head = bidx // CTAS_PER_HEAD
        d_tile = bidx - head * CTAS_PER_HEAD
        d_cta = d_tile * DIMS_PER_CTA
        d_warp = d_cta + warp * DIMS_PER_WARP
        col_cta = head * V_HEAD_DIM + d_cta
        k_byte_off = Int64(lane) * 32

        # Preload both weight rows (16 BF16 each = two 256-bit loads/thread) before PDL wait.
        w_base0 = vb_addr + Int64((head * V_HEAD_DIM + d_warp) * KV_LORA_RANK * 2) + k_byte_off
        w_base1 = w_base0 + Int64(KV_LORA_RANK * 2)
        w0_words = _ldg_v8(w_base0, True)
        w1_words = _ldg_v8(w_base1, True)

        # Lane mapping after 16-way warp transpose: lane l holds (r = l >> 2, dw = (l >> 1) & 1).
        r_lane = lane >> 2
        dw_lane = (lane >> 1) & 1
        is_even = Int32((lane & 1) == 0)
        gate_col = Int64(col_cta + warp * DIMS_PER_WARP + dw_lane)

        sig0 = _zero_f32()
        if cutlass.const_expr(self.preload_gate):
            g0_valid = is_even & Int32(r_lane < m)
            g0_addr = gate_addr + (Int64(r_lane) * gate_row_stride + gate_col) * 2
            sig0 = _sigmoid_bf16_to_f32(_ldg_b16_if(g0_valid, g0_addr))

        # Unpack the two weight rows before PDL wait so weights are ready in FP32 registers.
        w0_f = []
        w1_f = []
        for i in cutlass.range_constexpr(8):
            lo0, hi0 = _unpack_bf16x2(w0_words[i])
            w0_f.append(lo0)
            w0_f.append(hi0)
            lo1, hi1 = _unpack_bf16x2(w1_words[i])
            w1_f.append(lo1)
            w1_f.append(hi1)

        if cutlass.const_expr(self.use_pdl):
            _griddepcontrol_wait()
            _griddepcontrol_launch_dependents()

        latent_row_bytes = Int64(num_heads) * (KV_LORA_RANK * 2)
        latent_head_base = latent_addr + Int64(head) * (KV_LORA_RANK * 2) + k_byte_off
        out_row_bytes = Int64(num_heads) * (V_HEAD_DIM * 2)
        out_cta_base = out_addr + Int64(col_cta) * 2

        def _accum_pair(m_base, r_lo, w0_f, w1_f, head_base, row_bytes, m_lim):
            t0 = m_base + r_lo
            t1 = m_base + (r_lo + 1)
            acc00 = _zero_f32()
            acc01 = _zero_f32()
            acc10 = _zero_f32()
            acc11 = _zero_f32()
            if t1 < m_lim:
                a0 = _ldg_v8(head_base + Int64(t0) * row_bytes, False)
                a1 = _ldg_v8(head_base + Int64(t1) * row_bytes, False)
                for i in cutlass.range_constexpr(8):
                    a0_lo, a0_hi = _unpack_bf16x2(a0[i])
                    a1_lo, a1_hi = _unpack_bf16x2(a1[i])
                    acc00 = _fma(a0_lo, w0_f[2 * i], acc00)
                    acc00 = _fma(a0_hi, w0_f[2 * i + 1], acc00)
                    acc01 = _fma(a0_lo, w1_f[2 * i], acc01)
                    acc01 = _fma(a0_hi, w1_f[2 * i + 1], acc01)
                    acc10 = _fma(a1_lo, w0_f[2 * i], acc10)
                    acc10 = _fma(a1_hi, w0_f[2 * i + 1], acc10)
                    acc11 = _fma(a1_lo, w1_f[2 * i], acc11)
                    acc11 = _fma(a1_hi, w1_f[2 * i + 1], acc11)
            elif t0 < m_lim:
                a0 = _ldg_v8(head_base + Int64(t0) * row_bytes, False)
                for i in cutlass.range_constexpr(8):
                    a0_lo, a0_hi = _unpack_bf16x2(a0[i])
                    acc00 = _fma(a0_lo, w0_f[2 * i], acc00)
                    acc00 = _fma(a0_hi, w0_f[2 * i + 1], acc00)
                    acc01 = _fma(a0_lo, w1_f[2 * i], acc01)
                    acc01 = _fma(a0_hi, w1_f[2 * i + 1], acc01)
            return acc00, acc01, acc10, acc11

        if cutlass.const_expr(self.single_chunk):
            accs = []
            for p in cutlass.range_constexpr(TOKEN_CHUNK // 2):
                a00, a01, a10, a11 = _accum_pair(
                    Int32(0), 2 * p, w0_f, w1_f, latent_head_base, latent_row_bytes, m
                )
                accs.extend((a00, a01, a10, a11))

            dot = _warp_transpose_sum_16(accs, lane)
            sig = sig0
            if cutlass.const_expr(not self.preload_gate):
                g_valid = is_even & Int32(r_lane < m)
                g_addr = gate_addr + (Int64(r_lane) * gate_row_stride + gate_col) * 2
                sig = _sigmoid_bf16_to_f32(_ldg_b16_if(g_valid, g_addr))
            out_u16 = _bf16_dot_mul_sig_to_u16(dot, sig)
            hi_u16 = _shfl_xor_i32(out_u16, 2)
            if (lane & 3) == 0:
                packed = out_u16 | (hi_u16 << 16)
                _sts_b32(out_smem + (r_lane * WARPS + warp) * 4, packed)
            _bar_sync(0, THREADS)
            if tidx < TOKEN_CHUNK:
                if tidx < m:
                    row_words = _lds_v4(out_smem + tidx * (WARPS * 4))
                    _stg_v4(out_cta_base + Int64(tidx) * out_row_bytes, row_words)
        else:
            m0 = Int32(0)
            while m0 < m:
                accs = []
                for p in cutlass.range_constexpr(TOKEN_CHUNK // 2):
                    a00, a01, a10, a11 = _accum_pair(
                        m0, 2 * p, w0_f, w1_f, latent_head_base, latent_row_bytes, m
                    )
                    accs.extend((a00, a01, a10, a11))

                dot = _warp_transpose_sum_16(accs, lane)
                sig = sig0
                if cutlass.const_expr(self.preload_gate):
                    if m0 != 0:
                        tok_l = m0 + r_lane
                        g_valid = is_even & Int32(tok_l < m)
                        g_addr = gate_addr + (Int64(tok_l) * gate_row_stride + gate_col) * 2
                        sig = _sigmoid_bf16_to_f32(_ldg_b16_if(g_valid, g_addr))
                else:
                    tok_l = m0 + r_lane
                    g_valid = is_even & Int32(tok_l < m)
                    g_addr = gate_addr + (Int64(tok_l) * gate_row_stride + gate_col) * 2
                    sig = _sigmoid_bf16_to_f32(_ldg_b16_if(g_valid, g_addr))
                out_u16 = _bf16_dot_mul_sig_to_u16(dot, sig)
                hi_u16 = _shfl_xor_i32(out_u16, 2)
                if (lane & 3) == 0:
                    packed = out_u16 | (hi_u16 << 16)
                    _sts_b32(out_smem + (r_lane * WARPS + warp) * 4, packed)
                _bar_sync(0, THREADS)
                if tidx < TOKEN_CHUNK:
                    tok_s = m0 + tidx
                    if tok_s < m:
                        row_words = _lds_v4(out_smem + tidx * (WARPS * 4))
                        _stg_v4(out_cta_base + Int64(tok_s) * out_row_bytes, row_words)
                _bar_sync(0, THREADS)
                m0 = m0 + TOKEN_CHUNK


MlaVbGateKernel.kernel.set_name_prefix(
    MlaVbGateKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class MlaVbGateTCKernel:
    """Tensor-Core ``mma.sync.aligned.m16n8k16`` fused MLA V up-proj + exact BF16 sigmoid gate.

    Grid ``(H * 16, ceil(M / 16), 1)`` (1 CTA per 8 output channels and 16-token tile; ``grid.y=1``
    when ``single_tile=True`` for ``1 <= M <= 16``). Warps split ``K = 512`` evenly (8 warps ->
    ``K_slice = 64``, 4 MMAs/warp; 4 warps -> ``K_slice = 128``, 8 MMAs/warp), preload weights
    (and optionally each tile's gate + sigmoid) before ``griddepcontrol.wait``, release dependents
    right after the wait, accumulate partials via 4 KiB shared memory, and apply the exact BF16
    sigmoid gate multiply.
    """

    def __init__(
        self,
        num_warps: int,
        use_pdl: bool,
        preload_gate: bool,
        single_tile: bool = True,
    ):
        if num_warps not in (4, 8):
            raise ValueError(f"MlaVbGateTCKernel num_warps must be 4 or 8, got {num_warps}")
        self.num_warps = num_warps
        self.threads = num_warps * 32
        self.k_per_warp = KV_LORA_RANK // num_warps
        self.k_iters = self.k_per_warp // 16
        self.use_pdl = use_pdl
        self.preload_gate = preload_gate
        self.single_tile = single_tile

    @cute.jit
    def __call__(
        self,
        latent: cute.Tensor,
        v_b_proj: cute.Tensor,
        gate: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        nw = self.num_warps

        @cute.struct
        class SharedStorage:
            acc: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, nw * 128], 16]

        self.shared_storage = SharedStorage
        m = Int32(latent.shape[0])
        num_heads = Int32(v_b_proj.shape[0])
        gate_row_stride = Int64(gate.stride[0])
        m_tiles = (
            Int32(1)
            if cutlass.const_expr(self.single_tile)
            else (m + (TC_TILE_ROWS - 1)) // TC_TILE_ROWS
        )
        self.kernel(
            latent.iterator.toint(),
            v_b_proj.iterator.toint(),
            gate.iterator.toint(),
            out.iterator.toint(),
            m,
            num_heads,
            gate_row_stride,
        ).launch(
            grid=[num_heads * CTAS_PER_HEAD, m_tiles, 1],
            block=[self.threads, 1, 1],
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        latent_addr: Int64,
        vb_addr: Int64,
        gate_addr: Int64,
        out_addr: Int64,
        m: Int32,
        num_heads: Int32,
        gate_row_stride: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        acc_smem = storage.acc.data_ptr().toint()

        head = bidx // CTAS_PER_HEAD
        d_cta = (bidx - head * CTAS_PER_HEAD) * DIMS_PER_CTA
        col_cta = head * V_HEAD_DIM + d_cta
        m_base = Int32(0) if cutlass.const_expr(self.single_tile) else bidy * TC_TILE_ROWS

        gid = lane >> 2  # 0..7
        tg = lane & 3  # 0..3
        k_warp = warp * self.k_per_warp

        # Preload this warp's B[d_cta + gid, k_warp .. k_warp + k_per_warp] before PDL wait.
        b_row_base = (
            vb_addr + Int64((head * V_HEAD_DIM + d_cta + gid) * KV_LORA_RANK + k_warp + 2 * tg) * 2
        )
        b0_list = []
        b1_list = []
        for ki in cutlass.range_constexpr(self.k_iters):
            off = Int64(ki * 32)
            b0_list.append(_ldg_b32_evict(b_row_base + off))
            b1_list.append(_ldg_b32_evict(b_row_base + off + Int64(16)))

        # Threads 0..127 own the 16x8 output tile (r_out in 0..15, c_out in 0..7).
        r_out = tidx >> 3
        c_out = tidx & 7
        tok_out = r_out if cutlass.const_expr(self.single_tile) else (m_base + r_out)
        sig_pre = _zero_f32()
        if cutlass.const_expr(self.preload_gate):
            if tidx < 128:
                g_valid = Int32(tok_out < m)
                g_addr = gate_addr + (Int64(tok_out) * gate_row_stride + Int64(col_cta + c_out)) * 2
                sig_pre = _sigmoid_bf16_to_f32(_ldg_b16_if(g_valid, g_addr))

        if cutlass.const_expr(self.use_pdl):
            _griddepcontrol_wait()
            _griddepcontrol_launch_dependents()

        # Load A[m_base..m_base+15, head, k_warp..] and accumulate with mma.sync.m16n8k16.
        latent_row_bytes = Int64(num_heads) * (KV_LORA_RANK * 2)
        r0 = gid if cutlass.const_expr(self.single_tile) else (m_base + gid)
        r1 = r0 + Int32(8)
        a_base0 = (
            latent_addr
            + Int64(r0) * latent_row_bytes
            + Int64(head * KV_LORA_RANK + k_warp + 2 * tg) * 2
        )
        a_base1 = a_base0 + Int64(8) * latent_row_bytes
        v_r0 = Int32(r0 < m)
        v_r1 = Int32(r1 < m)

        d0 = _zero_f32()
        d1 = _zero_f32()
        d2 = _zero_f32()
        d3 = _zero_f32()
        for ki in cutlass.range_constexpr(self.k_iters):
            off = Int64(ki * 32)
            a0 = _ldg_b32_if(v_r0, a_base0 + off)
            a1 = _ldg_b32_if(v_r1, a_base1 + off)
            a2 = _ldg_b32_if(v_r0, a_base0 + off + Int64(16))
            a3 = _ldg_b32_if(v_r1, a_base1 + off + Int64(16))
            d0, d1, d2, d3 = _mma_m16n8k16_bf16(
                a0, a1, a2, a3, b0_list[ki], b1_list[ki], d0, d1, d2, d3
            )

        # Publish per-warp [16, 8] FP32 partial into shared memory.
        w_off = warp * 128
        _sts_f32(acc_smem + (w_off + gid * 8 + 2 * tg) * 4, d0)
        _sts_f32(acc_smem + (w_off + gid * 8 + 2 * tg + 1) * 4, d1)
        _sts_f32(acc_smem + (w_off + (gid + 8) * 8 + 2 * tg) * 4, d2)
        _sts_f32(acc_smem + (w_off + (gid + 8) * 8 + 2 * tg + 1) * 4, d3)
        _bar_sync(0, self.threads)

        # Warps 0..3 (threads 0..127) reduce across K-warps, apply gate, pack bf16x2, and store.
        if tidx < 128:
            tot = _lds_f32(acc_smem + tidx * 4)
            for w in cutlass.range_constexpr(1, self.num_warps):
                tot = _add(tot, _lds_f32(acc_smem + (w * 128 + tidx) * 4))
            sig = sig_pre
            if cutlass.const_expr(not self.preload_gate):
                g_valid = Int32(tok_out < m)
                g_addr = gate_addr + (Int64(tok_out) * gate_row_stride + Int64(col_cta + c_out)) * 2
                sig = _sigmoid_bf16_to_f32(_ldg_b16_if(g_valid, g_addr))
            u16 = _bf16_dot_mul_sig_to_u16(tot, sig)
            hi16 = _shfl_xor_i32(u16, 1)
            if (c_out & 1) == 0:
                if tok_out < m:
                    packed = u16 | (hi16 << 16)
                    out_row_bytes = Int64(num_heads) * (V_HEAD_DIM * 2)
                    _stg_b32(
                        out_addr + Int64(tok_out) * out_row_bytes + Int64(col_cta + c_out) * 2,
                        packed,
                    )


MlaVbGateTCKernel.kernel.set_name_prefix(
    MlaVbGateTCKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


_COMPILED_KEYS: set[tuple[bool, bool, bool]] = set()
_COMPILED_TC_KEYS: set[tuple[bool, bool, int, bool]] = set()


def _make_fake_args():
    m = cute.sym_int()
    heads = cute.sym_int()
    cols = cute.sym_int()
    latent_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (m, heads, KV_LORA_RANK), stride_order=(2, 1, 0), assumed_align=32
    )
    vb_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16,
        (heads, V_HEAD_DIM, KV_LORA_RANK),
        stride_order=(2, 1, 0),
        assumed_align=32,
    )
    gate_fake = cute.runtime.make_fake_tensor(
        cutlass.BFloat16, (m, cols), stride=(cute.sym_int64(), 1), assumed_align=2
    )
    out_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (m, cols), stride_order=(1, 0), assumed_align=16
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return latent_fake, vb_fake, gate_fake, out_fake, stream_fake


@functools.cache
def _compile(use_pdl: bool, preload_gate: bool, single_chunk: bool):
    latent_fake, vb_fake, gate_fake, out_fake, stream_fake = _make_fake_args()
    kernel = MlaVbGateKernel(use_pdl, preload_gate, single_chunk)
    compiled = cute.compile(
        kernel, latent_fake, vb_fake, gate_fake, out_fake, stream_fake, options=_OPTIONS
    )
    _COMPILED_KEYS.add((use_pdl, preload_gate, single_chunk))
    return compiled


@functools.cache
def _compile_tc(
    use_pdl: bool,
    preload_gate: bool,
    num_warps: int = TC_WARPS,
    single_tile: bool = True,
):
    latent_fake, vb_fake, gate_fake, out_fake, stream_fake = _make_fake_args()
    kernel = MlaVbGateTCKernel(num_warps, use_pdl, preload_gate, single_tile=single_tile)
    compiled = cute.compile(
        kernel, latent_fake, vb_fake, gate_fake, out_fake, stream_fake, options=_OPTIONS
    )
    _COMPILED_TC_KEYS.add((use_pdl, preload_gate, num_warps, single_tile))
    return compiled


def is_compiled(
    num_tokens: int, *, preload_gate: bool = False, use_pdl: bool | None = None
) -> bool:
    """Whether the variant for ``num_tokens`` is already compiled (safe for CUDA-graph capture)."""
    if use_pdl is None:
        use_pdl = get_env_enable_pdl()
    if tc_enabled() and num_tokens <= TC_MAX_ROWS:
        return (
            bool(use_pdl),
            bool(preload_gate),
            TC_WARPS,
            num_tokens <= TC_TILE_ROWS,
        ) in _COMPILED_TC_KEYS
    return (bool(use_pdl), bool(preload_gate), num_tokens <= TOKEN_CHUNK) in _COMPILED_KEYS


def can_run(
    latent: torch.Tensor,
    v_b_proj: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Whether :func:`mla_vb_gate_into` supports these tensor shapes, dtypes, and alignments."""
    if not (
        latent.is_cuda
        and v_b_proj.is_cuda
        and gate.is_cuda
        and out.is_cuda
        and latent.device == v_b_proj.device == gate.device == out.device
    ):
        return False
    if not (
        latent.dtype is torch.bfloat16
        and v_b_proj.dtype is torch.bfloat16
        and gate.dtype is torch.bfloat16
        and out.dtype is torch.bfloat16
    ):
        return False
    if latent.dim() != 3 or v_b_proj.dim() != 3 or gate.dim() != 2 or out.dim() != 2:
        return False
    m, h, k = latent.shape
    if not (1 <= m <= MAX_ROWS and h >= 1 and k == KV_LORA_RANK):
        return False
    if v_b_proj.shape != (h, V_HEAD_DIM, KV_LORA_RANK):
        return False
    cols = h * V_HEAD_DIM
    if gate.shape != (m, cols) or out.shape != (m, cols):
        return False
    if not (latent.is_contiguous() and v_b_proj.is_contiguous() and out.is_contiguous()):
        return False
    if gate.stride(1) != 1 or gate.stride(0) < cols:
        return False
    if (latent.data_ptr() | v_b_proj.data_ptr()) % 32 != 0 or out.data_ptr() % 16 != 0:
        return False
    return True


def mla_vb_gate_into(
    latent: torch.Tensor,
    v_b_proj: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    *,
    preload_gate: bool = False,
    use_pdl: bool | None = None,
) -> None:
    """Write ``bf16(latent @ v_b_proj^T) * bf16(sigmoid(gate))`` into ``out``.

    Args:
        latent: Contiguous BF16 ``[M, H, 512]`` MLA latent attention output.
        v_b_proj: Contiguous BF16 ``[H, 128, 512]`` V up-projection weights.
        gate: BF16 ``[M, H * 128]`` output gate (contiguous or column slice of a row-major tensor).
        out: Contiguous BF16 ``[M, H * 128]`` output tensor written in-place.
        preload_gate: Load chunk 0's gate and compute its sigmoid before ``griddepcontrol.wait``
            (only valid when ``gate`` was produced before the immediately preceding grid).
        use_pdl: Launch with programmatic dependent launch (default: ``TRTLLM_ENABLE_PDL``).
    """
    if use_pdl is None:
        use_pdl = get_env_enable_pdl()
    if latent.shape[0] > _MAX_ROWS_DEFAULT:
        from tensorrt_llm.logger import logger

        logger.info_once(
            f"Kimi K3.1 MLA: fused V up-projection + gate above {_MAX_ROWS_DEFAULT} rows (MXFP8/BF16 gate; first: "
            f"{latent.shape[0]} rows, bound {MAX_ROWS}, {ENV_MLA_VB_GATE_MAX_ROWS})",
            key="k31_mla_vb_gate_rows",
        )
    if tc_enabled() and latent.shape[0] <= TC_MAX_ROWS:
        _compile_tc(
            bool(use_pdl),
            bool(preload_gate),
            TC_WARPS,
            latent.shape[0] <= TC_TILE_ROWS,
        )(latent.detach(), v_b_proj.detach(), gate.detach(), out.detach())
        return
    single_chunk = latent.shape[0] <= TOKEN_CHUNK
    _compile(bool(use_pdl), bool(preload_gate), single_chunk)(
        latent.detach(), v_b_proj.detach(), gate.detach(), out.detach()
    )


def k31_mla_vb_gate(
    latent: torch.Tensor,
    v_b_proj: torch.Tensor,
    gate: torch.Tensor,
    *,
    preload_gate: bool = False,
) -> torch.Tensor:
    """Return ``bf16(latent @ v_b_proj^T) * bf16(sigmoid(gate))`` as a contiguous BF16 ``[M, H * 128]``."""
    out = torch.empty(
        (latent.shape[0], latent.shape[1] * V_HEAD_DIM),
        dtype=torch.bfloat16,
        device=latent.device,
    )
    if not can_run(latent, v_b_proj, gate, out):
        raise ValueError(
            f"k31_mla_vb_gate: unsupported operands latent={tuple(latent.shape)} "
            f"v_b_proj={tuple(v_b_proj.shape)} gate={tuple(gate.shape)}"
        )
    mla_vb_gate_into(latent, v_b_proj, gate, out, preload_gate=preload_gate)
    return out


__all__ = [
    "CTAS_PER_HEAD",
    "DIMS_PER_CTA",
    "DIMS_PER_WARP",
    "ENV_MLA_VB_GATE_MAX_ROWS",
    "ENV_MLA_VB_GATE_TC",
    "KV_LORA_RANK",
    "MAX_ROWS",
    "MlaVbGateKernel",
    "MlaVbGateTCKernel",
    "TC_MAX_ROWS",
    "TC_THREADS",
    "TC_TILE_ROWS",
    "TC_WARPS",
    "THREADS",
    "TOKEN_CHUNK",
    "V_HEAD_DIM",
    "can_run",
    "is_compiled",
    "k31_mla_vb_gate",
    "mla_vb_gate_into",
    "tc_enabled",
]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Target-local MLA output gate ``attn_output * sigmoid(gate)`` in one CuTe DSL kernel.

Adapted from ``tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.activation.sigmoid_gate_mul``
and ``tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.activation.sigmoid_gate_mul`` for
``hy4_flash_fp8__sm_103__unified`` (no sibling ModelCore imports).

Each element runs the inline-PTX sequence below so the output is bit-identical to the two
PyTorch BF16 kernels ``attn_output * torch.sigmoid(gate)`` used by HuggingFace
``HYV4FlashAttention``:

* ``sigmoid(g) = 1 / (1 + expf(-g))`` in FP32 using the CUDA math library's flush-to-zero
  ``__nv_expf`` (FMA range reduction, ``ex2.approx.ftz``, scale by ``2^j``) with the final
  scaling multiply fused into the ``1 +`` add, then rounded to BF16.
* Branchless correctly rounded reciprocal: for ``d < 2^126``, ``rcp.approx.ftz`` plus one FMA
  correction; for ``2^126 <= d < 2^128``, the same on ``d / 4`` scaled by ``1 / 4``; for
  ``d = inf``, ``0``.
* Product of the two BF16 values in FP32 (exact), rounded to BF16 (round to nearest even),
  preserving denormals (``g`` in roughly ``[-103, -87.3]`` yields a denormal sigmoid).

Layout: ``attn_output`` is contiguous ``[M, N]`` BF16; ``gate`` is contiguous or a column slice
of a row-major tensor (``stride(1) == 1``, ``stride(0) >= N``). Each thread moves 16-byte vectors
(8 BF16 elements) when all three base pointers are 16-byte aligned and the row length (and gate
row stride when strided) are multiples of 8, and single elements otherwise; both paths produce
the same bits. Programmatic dependent launch follows ``TRTLLM_ENABLE_PDL`` (default on).
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

try:
    from cuda.bindings import driver as cuda
except ImportError:
    from cuda import cuda

#: BF16 elements per 16-byte vector.
VEC = 8
_OPTIONS = "--opt-level 2 --enable-tvm-ffi"

# ``__nv_expf`` (flush-to-zero build) and the rest of the per-element sequence, two elements per
# call: $1 holds two BF16 values of attn_output, $2 the two gate values, $0 the two results. The
# constants: 0x3BBB989D = log2(e) / 256, 0x437C0000 = 252, 0x4B400001 = 1.5 * 2^23 + 1,
# 0xCB40007F = -(1.5 * 2^23 + 127), 0x3FB8AA3B / 0x32A57060 = log2(e) split high / low.
_LANE = """
cvt.f32.bf16 a{i}, g{i};
neg.f32 a{i}, a{i};
fma.rn.ftz.f32 t{i}, a{i}, 0f3BBB989D, 0f3F000000;
cvt.ftz.sat.f32.f32 t{i}, t{i};
fma.rm.ftz.f32 j{i}, t{i}, 0f437C0000, 0f4B400001;
add.rn.f32 k{i}, j{i}, 0fCB40007F;
neg.f32 k{i}, k{i};
fma.rn.ftz.f32 r{i}, a{i}, 0f3FB8AA3B, k{i};
fma.rn.ftz.f32 r{i}, a{i}, 0f32A57060, r{i};
ex2.approx.ftz.f32 e{i}, r{i};
shl.b32 s{i}, j{i}, 23;
fma.rn.f32 d{i}, e{i}, s{i}, 0f3F800000;
setp.lt.f32 pf{i}, d{i}, 0f7E800000;
mul.rn.f32 v{i}, d{i}, 0f3E800000;
selp.b32 v{i}, d{i}, v{i}, pf{i};
rcp.approx.ftz.f32 w{i}, v{i};
fma.rn.f32 u{i}, v{i}, w{i}, 0fBF800000;
neg.f32 u{i}, u{i};
fma.rn.f32 q{i}, w{i}, u{i}, w{i};
mul.rn.f32 v{i}, q{i}, 0f3E800000;
selp.b32 q{i}, q{i}, v{i}, pf{i};
setp.eq.f32 pi{i}, d{i}, 0f7F800000;
selp.b32 q{i}, 0, q{i}, pi{i};
cvt.rn.bf16.f32 qh{i}, q{i};
cvt.f32.bf16 q{i}, qh{i};
cvt.f32.bf16 b{i}, x{i};
mul.rn.f32 p{i}, b{i}, q{i};
cvt.rn.bf16.f32 o{i}, p{i};
"""
_PAIR_ASM = (
    "{\n"
    ".reg .b16 x0, x1, g0, g1, qh0, qh1, o0, o1;\n"
    ".reg .b32 a0, a1, t0, t1, j0, j1, k0, k1, r0, r1, e0, e1, s0, s1, d0, d1, q0, q1, b0, b1, "
    "p0, p1, v0, v1, w0, w1, u0, u1;\n"
    ".reg .pred pf0, pf1, pi0, pi1;\n"
    "mov.b32 {x0, x1}, $1;\n"
    "mov.b32 {g0, g1}, $2;\n" + _LANE.format(i=0) + _LANE.format(i=1) + "mov.b32 $0, {o0, o1};\n}"
)


def _asm(res, operands, text, constraints, side_effects, *, loc=None, ip=None):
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


@dsl_user_op
def _gate_mul_pair(xw, gw, *, loc=None, ip=None):
    """Two BF16 results packed in one word from two packed ``attn_output`` and gate values."""
    return Int32(
        _asm(
            T.i32(),
            [Int32(xw).ir_value(loc=loc, ip=ip), Int32(gw).ir_value(loc=loc, ip=ip)],
            _PAIR_ASM,
            "=r,r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_v4(addr, pred, *, loc=None, ip=None):
    """16 bytes at ``addr`` (zeros where ``pred`` is 0, without touching memory)."""
    ty = llvm.StructType.get_literal([T.i32()] * 4)
    res = _asm(
        ty,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
        "{\n.reg .pred p;\nsetp.ne.b32 p, $5, 0;\nmov.b32 $0, 0;\nmov.b32 $1, 0;\n"
        "mov.b32 $2, 0;\nmov.b32 $3, 0;\n@p ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];\n}",
        "=r,=r,=r,=r,l,r",
        True,
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _st_v4(addr, words, pred, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Int32(w).ir_value(loc=loc, ip=ip) for w in words]
        + [Int32(pred).ir_value(loc=loc, ip=ip)],
        "{\n.reg .pred p;\nsetp.ne.b32 p, $5, 0;\n@p st.global.v4.b32 [$0], {$1, $2, $3, $4};\n}",
        "l,r,r,r,r,r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_b16(addr, pred, *, loc=None, ip=None):
    """The 2 bytes at ``addr`` in the low half of a word (0 where ``pred`` is 0)."""
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
            "{\n.reg .pred p;\n.reg .b16 h;\nsetp.ne.b32 p, $2, 0;\nmov.b16 h, 0;\n"
            "@p ld.global.nc.b16 h, [$1];\ncvt.u32.u16 $0, h;\n}",
            "=r,l,r",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_b16(addr, word, pred, *, loc=None, ip=None):
    _asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(word).ir_value(loc=loc, ip=ip),
            Int32(pred).ir_value(loc=loc, ip=ip),
        ],
        "{\n.reg .pred p;\n.reg .b16 h;\nsetp.ne.b32 p, $2, 0;\ncvt.u16.u32 h, $1;\n"
        "@p st.global.b16 [$0], h;\n}",
        "l,r,r",
        True,
        loc=loc,
        ip=ip,
    )


class SigmoidGateMulKernel:
    """``out = attn_output * sigmoid(gate)`` over ``[rows, cols]``, ``vec`` elements per step.

    A step is one 16-byte vector (``vec == 8``) or one element (``vec == 1``). Thread ``t`` of
    CTA ``b`` owns steps ``(b * unroll + u) * threads + t`` for ``u < unroll``: it issues all
    its loads, then computes and stores. Packed gate rows run over all elements as one flat grid;
    ``strided`` (gate rows ``gate_row_stride`` elements apart) assigns CTA ``(r, b)`` to row ``r``.
    """

    def __init__(self, vec: int, strided: bool, threads: int, unroll: int, use_pdl: bool):
        if vec not in (1, VEC):
            raise ValueError(f"vec must be 1 or {VEC}, got {vec}")
        self.vec = vec
        self.strided = strided
        self.threads = threads
        self.unroll = unroll
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        attn_output: cute.Tensor,
        gate: cute.Tensor,
        out: cute.Tensor,
        trigger: Int32,
        stream: cuda.CUstream,
    ):
        rows = attn_output.shape[0]
        cols_v = attn_output.shape[1] // self.vec
        per_cta = self.threads * self.unroll
        steps = cols_v
        grid = [rows, (steps + per_cta - 1) // per_cta, 1]
        if cutlass.const_expr(not self.strided):
            steps = rows * attn_output.shape[1] // self.vec
            grid = [(steps + per_cta - 1) // per_cta, 1, 1]
        self.kernel(
            attn_output.iterator.toint(),
            gate.iterator.toint(),
            out.iterator.toint(),
            steps,
            Int64(gate.stride[0]),
            trigger,
        ).launch(
            grid=grid,
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x_addr: Int64,
        g_addr: Int64,
        out_addr: Int64,
        steps: Int32,
        gate_row_stride: Int64,
        trigger: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        row = Int32(0)
        if cutlass.const_expr(self.strided):
            row, bidx, _ = cute.arch.block_idx()
        step_bytes = 2 * self.vec
        first = bidx * (self.threads * self.unroll) + tidx
        offs = []
        g_offs = []
        oks = []
        for u in cutlass.range_constexpr(self.unroll):
            v = first + u * self.threads
            oks.append(Int32(v < steps))
            if cutlass.const_expr(self.strided):
                offs.append((Int64(row) * steps + Int64(v)) * step_bytes)
                g_offs.append((Int64(row) * gate_row_stride + Int64(v) * self.vec) * 2)
            else:
                offs.append(Int64(v) * step_bytes)
                g_offs.append(Int64(v) * step_bytes)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        xs = []
        gs = []
        for u in cutlass.range_constexpr(self.unroll):
            if cutlass.const_expr(self.vec == VEC):
                xs.append(_ld_v4(x_addr + offs[u], oks[u]))
                gs.append(_ld_v4(g_addr + g_offs[u], oks[u]))
            else:
                xs.append([_ld_b16(x_addr + offs[u], oks[u])])
                gs.append([_ld_b16(g_addr + g_offs[u], oks[u])])
        if cutlass.const_expr(self.use_pdl):
            if trigger != 0:
                cute.arch.griddepcontrol_launch_dependents()

        for u in cutlass.range_constexpr(self.unroll):
            res = [_gate_mul_pair(xw, gw) for xw, gw in zip(xs[u], gs[u])]
            if cutlass.const_expr(self.vec == VEC):
                _st_v4(out_addr + offs[u], res, oks[u])
            else:
                _st_b16(out_addr + offs[u], res[0], oks[u])


SigmoidGateMulKernel.kernel.set_name_prefix(
    SigmoidGateMulKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compile(vec: int, strided: bool, threads: int, unroll: int, use_pdl: bool):
    rows, cols = cute.sym_int(), cute.sym_int()
    x_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (rows, cols), stride_order=(1, 0)
    )
    g_fake = cute.runtime.make_fake_tensor(
        cutlass.BFloat16, (rows, cols), stride=(cute.sym_int64(), 1)
    )
    out_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (rows, cols), stride_order=(1, 0)
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    kernel = SigmoidGateMulKernel(vec, strided, threads, unroll, use_pdl)
    return cute.compile(kernel, x_fake, g_fake, out_fake, Int32(0), stream_fake, options=_OPTIONS)


#: Steps (vectors or elements) up to which the grid is taken for one wave: 1024 CTAs of 128
#: threads, about 7 per SM.
_ONE_WAVE_STEPS = 1024 * 128


def sigmoid_gate_mul_into(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    *,
    threads: int = 128,
    unroll: int = 1,
    use_pdl: bool | None = None,
    trigger: bool | None = None,
) -> None:
    """Write ``attn_output * sigmoid(gate)`` into ``out`` (contiguous, same shape/dtype).

    Compiles once per layout variant (vector vs element steps, packed vs strided gate rows,
    PDL on vs off) on first call outside CUDA-graph capture; later calls only launch.
    ``trigger`` (default: grid at most one wave) is a runtime launch argument, not a variant.
    """
    n = attn_output.numel()
    if n == 0:
        return
    if n >= 2**31:
        raise ValueError("sigmoid_gate_mul indexes elements with 32-bit integers")
    strided = not gate.is_contiguous()
    if strided:
        vec_ok = attn_output.shape[1] % VEC == 0 and gate.stride(0) % VEC == 0
    else:
        vec_ok = n % VEC == 0
    vec_ok = vec_ok and (attn_output.data_ptr() | gate.data_ptr() | out.data_ptr()) % 16 == 0
    vec = VEC if vec_ok else 1
    if use_pdl is None:
        use_pdl = get_env_enable_pdl()
    if trigger is None:
        trigger = n // vec <= _ONE_WAVE_STEPS
    _compile(vec, strided, threads, unroll, use_pdl)(attn_output, gate, out, int(trigger))


def _check(attn_output: torch.Tensor, gate: torch.Tensor) -> None:
    if (
        attn_output.dtype is not torch.bfloat16
        or gate.dtype is not torch.bfloat16
        or attn_output.dim() != 2
        or attn_output.shape != gate.shape
    ):
        raise ValueError("attn_output and gate must be BF16 tensors of one 2D shape")
    if not attn_output.is_cuda or gate.device != attn_output.device:
        raise ValueError("attn_output and gate must be on one CUDA device")
    if not attn_output.is_contiguous():
        raise ValueError("attn_output must be contiguous")
    if not gate.is_contiguous() and (gate.stride(1) != 1 or gate.stride(0) < gate.shape[1]):
        raise ValueError("gate must be contiguous or a column slice of a row-major tensor")


def _sigmoid_gate_mul(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    _check(attn_output, gate)
    out = torch.empty_like(attn_output)
    sigmoid_gate_mul_into(attn_output, gate, out)
    return out


def _gate(rows: int, cols: int, why: str, gate_row_stride: int | None = None) -> Cell:
    return Cell(why=why, spec=dict(rows=rows, cols=cols, gate_row_stride=gate_row_stride))


class SigmoidGateMul(OpWrapper):
    """``attn_output * sigmoid(gate)`` for BF16 ``[M, N]`` in one CuTe DSL kernel.

    Adapted from ``models/kimi_k31/ops/activation/sigmoid_gate_mul.py`` and
    ``models/kimi_k31/kernels/activation/sigmoid_gate_mul.py`` for Hy4-Flash's gated MLA
    layers (12 sparse layers with 32 heads x 256 v_head_dim = 8192; 30 SWA layers with
    64 heads x 256 = 16384; 5 DFly2 draft layers with 32 heads x 256 = 8192) across
    ``tep8`` (widths 1024, 2048), ``tp4``/``tep4`` (widths 2048, 4096), ``tep2`` disagg
    context (widths 4096, 8192), and ``dep4`` (widths 8192, 16384).
    """

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        # Width 1024: sparse TEP8 (4 heads x 256)
        _gate(1, 1024, "sparse tep8 decode B=1: 4 heads x 256"),
        _gate(6, 1024, "sparse tep8 dflash B=1 (1+5 rows): 4 heads x 256"),
        _gate(64, 1024, "sparse tep8 decode B=64: 4 heads x 256"),
        _gate(384, 1024, "sparse tep8 dflash B=64 (64x6 rows): 4 heads x 256"),
        _gate(512, 1024, "sparse tep8 chunked prefill 512 rows: 4 heads x 256"),
        _gate(8192, 1024, "sparse tep8 envelope max 8192 rows: 4 heads x 256"),
        # Width 2048: sparse TP4/TEP4 & DFly2 TEP4 (8 heads x 256); SWA TEP8
        _gate(1, 2048, "sparse tep4/tp4 & swa tep8 decode B=1: 8 heads x 256"),
        _gate(6, 2048, "sparse tep4 & dfly2 B=1 (1+5 rows): 8 heads x 256"),
        _gate(64, 2048, "sparse tep4/tp4 & swa tep8 decode B=64: 8 heads x 256"),
        _gate(384, 2048, "sparse tep4 & dfly2 B=64 (64x6 rows): 8 heads x 256"),
        _gate(512, 2048, "sparse tep4 chunked prefill 512 rows: 8 heads x 256"),
        _gate(5120, 2048, "sparse tep4 max_seq_len 5120 rows: 8 heads x 256"),
        _gate(8192, 2048, "sparse tep4 envelope max 8192 rows: 8 heads x 256"),
        # Width 4096: SWA TP4/TEP4 & sparse TEP2 disagg ctx (16 heads x 256)
        _gate(1, 4096, "swa tep4/tp4 & sparse tep2 decode B=1: 16 heads x 256"),
        _gate(6, 4096, "swa tep4 dflash B=1 (1+5 rows): 16 heads x 256"),
        _gate(64, 4096, "swa tep4/tp4 & sparse tep2 decode B=64: 16 heads x 256"),
        _gate(384, 4096, "swa tep4 dflash B=64 (64x6 rows): 16 heads x 256"),
        _gate(512, 4096, "swa tep4 chunked prefill 512 rows: 16 heads x 256"),
        _gate(5120, 4096, "swa tep4 & sparse tep2 max_seq_len 5120 rows: 16 heads x 256"),
        _gate(8192, 4096, "swa tep4 envelope max 8192 rows: 16 heads x 256"),
        # Width 8192: sparse DEP4 & SWA TEP2 disagg ctx (32 heads x 256)
        _gate(1, 8192, "sparse dep4 & swa tep2 decode B=1: 32 heads x 256"),
        _gate(6, 8192, "sparse dep4 dflash B=1 (1+5 rows): 32 heads x 256"),
        _gate(64, 8192, "sparse dep4 & swa tep2 decode B=64: 32 heads x 256"),
        _gate(384, 8192, "sparse dep4 dflash B=64 (64x6 rows): 32 heads x 256"),
        _gate(512, 8192, "sparse dep4 chunked prefill 512 rows: 32 heads x 256"),
        _gate(8192, 8192, "sparse dep4 envelope max 8192 rows: 32 heads x 256"),
        # Width 16384: SWA DEP4 (64 heads x 256)
        _gate(1, 16384, "swa dep4 decode B=1: 64 heads x 256"),
        _gate(6, 16384, "swa dep4 dflash B=1 (1+5 rows): 64 heads x 256"),
        _gate(64, 16384, "swa dep4 decode B=64: 64 heads x 256"),
        _gate(384, 16384, "swa dep4 dflash B=64 (64x6 rows): 64 heads x 256"),
        _gate(512, 16384, "swa dep4 chunked prefill 512 rows: 64 heads x 256"),
        _gate(5120, 16384, "swa dep4 max_seq_len 5120 rows: 64 heads x 256"),
        _gate(
            8192,
            16384,
            "swa dep4 envelope max 8192 rows (134M elems, multi-wave trigger=0): 64 heads x 256",
        ),
        # Strided column-slice and non-vector-aligned fallback paths
        _gate(
            64,
            4096,
            "strided gate column slice (vec=8, strided=True)",
            gate_row_stride=4096 + 3072,
        ),
        _gate(37, 100, "non-multiple-of-8 width (vec=1, strided=False)"),
        _gate(
            7,
            100,
            "strided non-multiple-of-8 gate slice (vec=1, strided=True)",
            gate_row_stride=256,
        ),
    )

    note = """
    Source: target-local CuTe DSL kernel (SigmoidGateMulKernel, adapted from
    models/kimi_k31/kernels/activation/sigmoid_gate_mul.py), JIT-compiled via
    cutlass.cute (--opt-level 2 --enable-tvm-ffi) on first call per (vec, strided,
    threads, unroll, use_pdl) variant. JIT compilation and execution verified on
    SM_103 (NVIDIA GB300, cc 10.3) across all four (vec, strided) layout variants
    and both PDL on/off. The first call per variant compiles and must execute
    outside CUDA-graph capture; subsequent launches are CUDA-graph capturable.

    Numerics (SM_103): across all 36 CELLS against FP32-accumulated reference,
    min_cos=0.99999690, max_rel_l2=2.526500e-03, max_p999=1.562500e-02,
    max_abs=3.125000e-02, max_ulp_diff=1 BF16 ULP (all inside torch's default
    BF16 tolerance rtol=1.6e-2, atol=1e-5). Bit-identical to PyTorch's two-kernel
    BF16 attn_output * torch.sigmoid(gate) (matching HuggingFace HYV4FlashAttention)
    across all 36 CELLS and all 65,536 BF16 gate encodings (normals, subnormals,
    +-0, +-inf, NaN, and the denormal sigmoid range [-103, -87.3]) on both vec=8
    and vec=1 paths.

    CUDA graphs and invariance (SM_103): CUDA-graph capture and replay verified
    bitwise equal to eager at (1, 1024), (6, 2048), (64, 4096), (384, 8192),
    (64, 16384), and strided (64, 4096) (gate_row_stride=7168). Batch-invariant
    across widths [1024, 2048, 4096, 8192, 16384] for leading rows (1, 6, 37,
    64, 384, 512) vs 8192-row calls. PDL off is bitwise equal to PDL on for both
    single-wave (64 x 4096) and multi-wave (8192 x 16384) grids.

    Preconditions: attn_output and gate must be 2D CUDA BF16 tensors of the same
    shape on the same device; attn_output must be contiguous; gate must be
    contiguous or a row-major column slice (stride(1) == 1 and stride(0) >= cols).
    Invalid inputs raise ValueError loudly in _check, so is_valid adds no extra
    guard. Empty tensors (numel == 0) return an empty BF16 tensor of the same shape.

    Hard limits: sigmoid_gate_mul_into rejects numel >= 2^31 with ValueError
    because per-step indices use signed 32-bit integers (byte offsets use 64-bit
    Int64). At Hy4-Flash's largest width (16384), 2^31 elements is 131072 rows
    (262144 at 8192, 524288 at 4096, 1048576 at 2048, 2097152 at 1024); the
    serving envelope max (8192 x 16384 = 134,217,728 elements, 256 MiB) is 6.25%
    of that limit. No index passes through FP32.

    Uncertified: architectures other than sm_103; dtypes other than bfloat16;
    widths other than 1024, 2048, 4096, 8192, 16384 (and the vec=1 probe width
    100); rows above 8192; non-default launch tuning (threads != 128 or
    unroll != 1).
    """

    def __call__(self, attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return _sigmoid_gate_mul(attn_output, gate)

    def reference(self, attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """FP32-accumulated ``attn_output * sigmoid(gate)``, rounded once to input dtype."""
        return (attn_output.float() * torch.sigmoid(gate.float())).to(attn_output.dtype)

    def is_valid(self, attn_output: torch.Tensor, gate: torch.Tensor) -> None:
        """No additional guard: _check raises ValueError on every unsupported layout/dtype."""
        return None


sigmoid_gate_mul = SigmoidGateMul()

__all__ = ["SigmoidGateMul", "SigmoidGateMulKernel", "sigmoid_gate_mul", "sigmoid_gate_mul_into"]

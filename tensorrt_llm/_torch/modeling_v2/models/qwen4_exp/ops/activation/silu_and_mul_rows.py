# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SiLU-and-mul over the leading `2 * inter` columns of each row, read through the row stride:
the shared expert's activation taken out of its fused gate|up|gate-logit GEMM output.

Tier 5: a Triton kernel. `flashinfer_silu_and_mul` addresses row `t` at `t * 2 * inter`, so
its input must be exactly the gate|up columns, contiguous; here they are the head of a wider
row (the same GEMM also forms the per-token gate logit) and are read in place.
"""

from __future__ import annotations

import functools
import os as _os_sm
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cutlass import Int32, Int64

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS, SM_103, fast_path

#: This checkpoint's shared expert: intermediate 640, the fused GEMM output row 2 * 640 + 8.
_INTER = 640
_WIDTH = 2 * _INTER + 8
_BLOCK = 1024
#: On the GPUs of the `silu_and_mul_multirow` fast path, from this many rows the multi-row
#: kernel runs `_ROWS` x `_COLS` tiles.
_MULTIROW_MIN_ROWS = 4096  # capacity: fixed: a dispatch threshold, not a buffer size
_ROWS = 8
_COLS = 128


@triton.jit
def _silu_and_mul_rows_kernel(x_ptr, out_ptr, stride_x, INTER: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < INTER
    g = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + row * stride_x + INTER + cols, mask=mask, other=0.0).to(tl.float32)
    y = g / (1.0 + tl.exp(-g)) * u
    tl.store(out_ptr + row * INTER + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


_SILU_V4_CACHE: dict = {}
_SILU_V4_BUILT = False
_SILU_V4_ENTRY = None


def _build_silu_v4():
    global _SILU_V4_BUILT, _SILU_V4_ENTRY
    if _SILU_V4_BUILT:
        return _SILU_V4_ENTRY
    _SILU_V4_BUILT = True
    import cuda.bindings.driver as _cuda_sm
    import cutlass as _cut_sm
    import cutlass.cute as _cute_sm

    cuda = _cuda_sm
    cutlass = _cut_sm
    cute = _cute_sm
    from cutlass._mlir.dialects import llvm as _llvm_sm
    from cutlass.cutlass_dsl import T as _T_sm
    from cutlass.cutlass_dsl import dsl_user_op as _uop_sm

    # Expose types in module globals so CuTe DSL's annotation resolver finds them
    # under `from __future__ import annotations`.
    g = globals()
    g["Int64"] = _cut_sm.Int64
    g["Int32"] = _cut_sm.Int32
    g["Float32"] = _cut_sm.Float32
    g["cuda"] = _cuda_sm
    g["cutlass"] = _cut_sm
    g["cute"] = _cute_sm

    @_uop_sm
    def _ldg_v4(addr: _cut_sm.Int64, *, loc=None, ip=None):
        st = _llvm_sm.inline_asm(
            _llvm_sm.StructType.get_literal([_T_sm.i32()] * 4),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.v4.b32 {$0,$1,$2,$3}, [$4];",
            "=r,=r,=r,=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm_sm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return tuple(
            _cut_sm.Int32(_llvm_sm.extractvalue(_T_sm.i32(), st, [i], loc=loc, ip=ip))
            for i in range(4)
        )

    @_uop_sm
    def _stg_v4(
        addr: _cut_sm.Int64,
        w0: _cut_sm.Int32,
        w1: _cut_sm.Int32,
        w2: _cut_sm.Int32,
        w3: _cut_sm.Int32,
        *,
        loc=None,
        ip=None,
    ):
        _llvm_sm.inline_asm(
            None,
            [
                addr.ir_value(loc=loc, ip=ip),
                w0.ir_value(loc=loc, ip=ip),
                w1.ir_value(loc=loc, ip=ip),
                w2.ir_value(loc=loc, ip=ip),
                w3.ir_value(loc=loc, ip=ip),
            ],
            "st.global.v4.b32 [$0], {$1,$2,$3,$4};",
            "l,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm_sm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_uop_sm
    def _bf2_f32(w: _cut_sm.Int32, *, loc=None, ip=None):
        st = _llvm_sm.inline_asm(
            _llvm_sm.StructType.get_literal([_T_sm.f32(), _T_sm.f32()]),
            [w.ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, $2; cvt.f32.bf16 $0, h0; cvt.f32.bf16 $1, h1; }",
            "=f,=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm_sm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cut_sm.Float32(
            _llvm_sm.extractvalue(_T_sm.f32(), st, [0], loc=loc, ip=ip)
        ), _cut_sm.Float32(_llvm_sm.extractvalue(_T_sm.f32(), st, [1], loc=loc, ip=ip))

    @_uop_sm
    def _f32_bf2(a: _cut_sm.Float32, b: _cut_sm.Float32, *, loc=None, ip=None) -> _cut_sm.Int32:
        return _cut_sm.Int32(
            _llvm_sm.inline_asm(
                _T_sm.i32(),
                [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=_llvm_sm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @_uop_sm
    def _silu_mul_f32(
        a: _cut_sm.Float32, u: _cut_sm.Float32, *, loc=None, ip=None
    ) -> _cut_sm.Float32:
        return _cut_sm.Float32(
            _llvm_sm.inline_asm(
                _T_sm.f32(),
                [a.ir_value(loc=loc, ip=ip), u.ir_value(loc=loc, ip=ip)],
                "{ .reg .f32 ng, e, d, s; neg.f32 ng, $1; mul.f32 ng, ng, 0f3FB8AA3B; ex2.approx.ftz.f32 e, ng; add.f32 d, 0f3F800000, e; div.approx.f32 s, $1, d; mul.f32 $0, s, $2; }",  # noqa: E501
                "=f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=_llvm_sm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @_cute_sm.kernel
    def _k(
        x_b: Int64,
        o_b: Int64,
        x_st: Int64,
        rows: Int32,
        INTER: cutlass.Constexpr[int],
        PDL: cutlass.Constexpr[bool],
    ):
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if bidx < rows:
            c0 = Int64(tidx * 8)
            row64 = Int64(bidx)
            gw = _ldg_v4(x_b + (row64 * x_st + c0) * 2)
            uw = _ldg_v4(x_b + (row64 * x_st + Int64(INTER) + c0) * 2)
            ow = []
            for i in cutlass.range_constexpr(4):
                g0, g1 = _bf2_f32(gw[i])
                u0, u1 = _bf2_f32(uw[i])
                ow.append(_f32_bf2(_silu_mul_f32(g0, u0), _silu_mul_f32(g1, u1)))
            _stg_v4(o_b + (row64 * Int64(INTER) + c0) * 2, ow[0], ow[1], ow[2], ow[3])

    @_cute_sm.jit
    def _e(
        xb: Int64,
        ob: Int64,
        xst: Int64,
        rows: Int32,
        st: cuda.CUstream,
        INTER: cutlass.Constexpr[int],
        PDL: cutlass.Constexpr[bool],
    ):
        _k(xb, ob, xst, rows, INTER, PDL).launch(
            grid=(rows, 1, 1), block=(INTER // 8, 1, 1), stream=st, use_pdl=PDL
        )

    _SILU_V4_ENTRY = _e
    return _e


#: Opt-in vectorized SM103 CuTe SiLU-and-mul kernel for inter=640 (default off; set =1 to enable).
_SILU_MUL_V4_ENV = "TRTLLM_QWEN4_EXP_SILU_MUL_V4"


def _silu_mul_v4_enabled() -> bool:
    return _os_sm.environ.get(_SILU_MUL_V4_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


_SILU_V4_CAP_CACHE: dict[int, tuple[int, int]] = {}


def _device_capability(device: torch.device) -> tuple[int, int]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _SILU_V4_CAP_CACHE.get(dev_idx)
    if cap is None:
        cap = tuple(torch.cuda.get_device_capability(device))
        _SILU_V4_CAP_CACHE[dev_idx] = cap
    return cap


def _try_silu_mul_v4(x: torch.Tensor, inter: int):
    if (
        not _silu_mul_v4_enabled()
        or not x.is_cuda
        or _device_capability(x.device) != SM_103
        or x.dtype is not torch.bfloat16
        or inter != 640
        or x.stride(1) != 1
        or (x.stride(0) % 8) != 0
        or (x.data_ptr() % 16) != 0
        or x.shape[0] <= 0
    ):
        return None
    import cuda.bindings.driver as _cuda_sm
    import cutlass as _cut_sm
    import cutlass.cute as _cute_sm

    dev_idx = x.device.index or 0
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl as _g_pdl

    pdl = bool(_g_pdl())
    key = (dev_idx, inter, pdl)
    fn = _SILU_V4_CACHE.get(key)
    if fn is None:
        entry = _build_silu_v4()
        _cut_sm.cuda.initialize_cuda_context(dev_idx)
        st0 = _cuda_sm.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        fn = _cute_sm.compile(
            entry,
            _cut_sm.Int64(1 << 20),
            _cut_sm.Int64(1 << 20),
            _cut_sm.Int64(1800),
            _cut_sm.Int32(384),
            st0,
            inter,
            pdl,
            options="--enable-tvm-ffi",
        )
        _SILU_V4_CACHE[key] = fn

    out = torch.empty((x.shape[0], inter), dtype=x.dtype, device=x.device)
    st = _cuda_sm.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    fn(x.data_ptr(), out.data_ptr(), int(x.stride(0)), int(x.shape[0]), st)
    return out


@triton.jit(do_not_specialize=["rows"])
def _silu_and_mul_multirow_kernel(
    x_ptr, out_ptr, rows, stride_x, INTER: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr
):
    """`_silu_and_mul_rows_kernel`'s arithmetic over a `ROWS` x `BLOCK` tile."""
    r = (tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS))[:, None]
    cols = (tl.program_id(1) * BLOCK + tl.arange(0, BLOCK))[None, :]
    mask = (r < rows) & (cols < INTER)
    g = tl.load(x_ptr + r * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + r * stride_x + INTER + cols, mask=mask, other=0.0).to(tl.float32)
    y = g / (1.0 + tl.exp(-g)) * u
    tl.store(out_ptr + r * INTER + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


@functools.cache
def _multirow_gpu() -> bool:
    """Whether this process's GPU runs the multi-row kernel."""
    return fast_path("silu_and_mul_multirow", torch.cuda.get_device_capability())


class SiluAndMulRows(OpWrapper):
    """`out[t, i] = silu(x[t, i]) * x[t, inter + i]` for `i < inter`: the gate half first, as
    `flashinfer_silu_and_mul` reads it, in fp32 and rounded once to `x`'s dtype. Columns of
    `x` past `2 * inter` are not read. Returns a fresh contiguous `[T, inter]` tensor.

    Fusion boundary: the activation only; the GEMM that forms `x` and the one that reads
    `out` are the caller's.
    """

    ARCHS = SERVED_ARCHS

    CELLS: tuple[Cell, ...] = (
        Cell(why="prefill chunk 16384 rows of the fused 1288-wide output", spec=dict(rows=16384)),
        Cell(why="short prefill step, 128 rows of the fused output", spec=dict(rows=128)),
        Cell(why="zero rows: no launch", spec=dict(rows=0)),
        Cell(why="decode, one request: the shared expert's single row", spec=dict(rows=1)),
        Cell(
            why="decode, 32 rows: a dep4 rank's local share of a 128-request batch",
            spec=dict(rows=32),
        ),
        Cell(why="MTP-7 verify: 128 requests x 8 rows", spec=dict(rows=1024)),
        Cell(why="prefill chunk at max_num_tokens 8192", spec=dict(rows=8192)),
        Cell(why="4097 rows: the multi-row kernel's last tile masked", spec=dict(rows=4097)),
    )

    note = """
    Metadata consumed: none; every row independent. Call sites: the decode and prefill
    targets' MoE block, on the replicated shared expert's fused
    `[gate | up | gate logit | pad]` GEMM output, so inter 640 and the 1288-wide row at
    every member (tp4, tep4, dep4). Decode rows: 1..128 per rank at tp4/tep4, 1..32 local
    at dep4, 1024 at an MTP-7 verify of 128 requests; prefill chunks of up to
    max_num_tokens.

    Preconditions: 2-D `x` with unit column stride, `x.shape[1] >= 2 * inter`; bf16 or fp16.

    Source: Triton, JIT-compiled at first call for the running device; the cells ran that
    path on sm_103 and sm_107. Launch: `(rows, cdiv(inter, 1024))` programs of 4 warps; on
    sm_103 and sm_107 from 4096 rows a multi-row kernel instead, `(cdiv(rows, 8),
    cdiv(inter, 128))` programs of 2 warps over 8 x 128 tiles (the row count is not a
    compile key). Both compute each element with the same fp32 expression, so the switch
    moves no output bit (the test pins it). Row offsets are int64, so no index product
    overflows inside the envelope (2^31 elements of the 1288-wide input is 1.67M rows).

    Numerics: `g / (1 + exp(-g)) * u` in fp32 (Triton's `exp` and division), rounded once;
    bitwise `flashinfer_silu_and_mul` on the same values at every non-empty cell, including
    0, -0, 88 and -100.

    Certified: bf16 at inter 640 on the 1288-wide fused output, 0, 1, 32, 128, 1024, 4097,
    8192 and 16384 rows (on sm_103 and sm_107 the multi-row kernel from 4097); CUDA-graph
    replay at 1, 32 and 128 rows. Not certified: fp16, other widths; row counts between the
    cells run the same kernels but were not driven.
    """

    def __call__(self, x: torch.Tensor, inter: int) -> torch.Tensor:
        rows = x.shape[0]
        _v4 = _try_silu_mul_v4(x, inter)
        if _v4 is not None:
            return _v4
        out = torch.empty((rows, inter), dtype=x.dtype, device=x.device)
        if rows >= _MULTIROW_MIN_ROWS and _multirow_gpu():
            _silu_and_mul_multirow_kernel[(triton.cdiv(rows, _ROWS), triton.cdiv(inter, _COLS))](
                x, out, rows, x.stride(0), INTER=inter, ROWS=_ROWS, BLOCK=_COLS, num_warps=2
            )
        elif rows > 0:
            _silu_and_mul_rows_kernel[(rows, triton.cdiv(inter, _BLOCK))](
                x, out, x.stride(0), INTER=inter, BLOCK=_BLOCK, num_warps=4
            )
        return out

    def reference(self, x: torch.Tensor, inter: int) -> torch.Tensor:
        """fp32; the gate half first."""
        gate, up = x[:, : 2 * inter].float().chunk(2, dim=-1)
        return (F.silu(gate) * up).to(x.dtype)

    def is_valid(self, x: torch.Tensor, inter: int) -> None:
        assert x.dim() == 2 and x.stride(1) == 1, "x [T, width] with unit column stride"
        assert x.shape[1] >= 2 * inter, "x carries the gate and up halves"
        assert x.dtype in (torch.bfloat16, torch.float16), "bf16 / fp16"


silu_and_mul_rows = SiluAndMulRows()

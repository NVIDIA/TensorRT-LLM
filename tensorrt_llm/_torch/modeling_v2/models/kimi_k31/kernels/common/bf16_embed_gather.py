# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vectorized 128-bit BF16 embedding row-gather kernel with PDL (CuTe DSL).

Replaces scalar ``ATen::indexSelectSmallIndex`` for low-M BF16 token embedding lookups
(``1 <= M <= 64``, ``H % 8 == 0``): each thread copies one 16-byte (8 BF16) vector via
``ld.global.nc.v4.b32`` / ``st.global.v4.b32``, producing bitwise-identical output to
``torch.nn.functional.embedding``.
"""

from __future__ import annotations

import functools
from typing import Optional

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.norm import attn_res as _ar

#: Maximum token count served by the vectorized low-M BF16 embedding gather kernel.
MAX_M = 64


def _asm(res, operands, text, constraints, *, side_effects: bool = False, loc=None, ip=None):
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
def _ld_s32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.s32 $0, [$1];",
            "=r,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_s64(addr, *, loc=None, ip=None):
    return Int64(
        _asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.s64 $0, [$1];",
            "=l,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp_i64(cond, a, b, *, loc=None, ip=None):
    return Int64(
        _asm(
            T.i64(),
            [
                Int32(cond).ir_value(loc=loc, ip=ip),
                Int64(a).ir_value(loc=loc, ip=ip),
                Int64(b).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nselp.s64 $0, $2, $3, p;\n}",
            "=l,r,l,l",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _stg_v4(addr, words, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)] + [Int32(w).ir_value(loc=loc, ip=ip) for w in words],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


def threads_for_rows(rows: int, hidden_size: int) -> int:
    """128 threads/CTA (grid ``(M, 7)`` at H=7168) gives optimal latency across M=1..64."""
    del rows, hidden_size
    return 128


class Bf16EmbedGatherKernel:
    """Grid ``(M, ceil(H / (8 * threads)), 1)`` vectorized 128-bit BF16 embedding row gather."""

    def __init__(self, hidden_size: int, ids_bits: int, threads: int = 64, use_pdl: bool = True):
        if hidden_size <= 0 or hidden_size % 8 != 0:
            raise ValueError(f"hidden_size must be a positive multiple of 8; got {hidden_size}")
        if ids_bits not in (32, 64):
            raise ValueError(f"ids_bits must be 32 or 64; got {ids_bits}")
        if threads not in (64, 128):
            raise ValueError(f"threads must be 64 or 128; got {threads}")
        self.hidden_size = hidden_size
        self.num_vecs = hidden_size // 8
        self.row_bytes = hidden_size * 2
        self.ids_bits = ids_bits
        self.threads = threads
        self.col_blocks = (self.num_vecs + threads - 1) // threads
        self.exact_cols = self.num_vecs % threads == 0
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        weight_addr: Int64,
        ids_addr: Int64,
        out_addr: Int64,
        vocab_size: Int64,
        num_rows: Int32,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(weight_addr, ids_addr, out_addr, vocab_size).launch(
            grid=(num_rows, self.col_blocks, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        weight_addr: Int64,
        ids_addr: Int64,
        out_addr: Int64,
        vocab_size: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, col_blk, _ = cute.arch.block_idx()

        if cutlass.const_expr(self.use_pdl):
            _ar._griddepcontrol_wait()
            _ar._griddepcontrol_launch_dependents()

        vec_idx = col_blk * self.threads + tidx
        if cutlass.const_expr(self.ids_bits == 32):
            tok = Int64(_ld_s32(ids_addr + Int64(row) * 4))
        else:
            tok = _ld_s64(ids_addr + Int64(row) * 8)

        tok_ok = Int32((tok >= Int64(0)) & (tok < vocab_size))
        safe_tok = _selp_i64(tok_ok, tok, Int64(0))

        byte_col = Int64(vec_idx) * 16
        src_addr = weight_addr + safe_tok * Int64(self.row_bytes) + byte_col
        dst_addr = out_addr + Int64(row) * Int64(self.row_bytes) + byte_col

        if cutlass.const_expr(self.exact_cols):
            words = _ar._ldg_v4_if(tok_ok, src_addr, True)
            _stg_v4(dst_addr, words)
        else:
            col_ok = Int32(vec_idx < self.num_vecs)
            load_ok = tok_ok & col_ok
            words = _ar._ldg_v4_if(load_ok, src_addr, True)
            _ar._stg_v4_if(col_ok, dst_addr, words)


Bf16EmbedGatherKernel.kernel.set_name_prefix(
    Bf16EmbedGatherKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compiled(hidden_size: int, ids_bits: int, threads: int, use_pdl: bool):
    kernel = Bf16EmbedGatherKernel(hidden_size, ids_bits, threads, use_pdl)
    stream_fake = cuda_drv.CUstream(0)
    addr = Int64(1 << 20)
    return cute.compile(
        kernel,
        addr,
        addr,
        addr,
        Int64(1),
        Int32(1),
        stream_fake,
        options="--opt-level 2",
    )


def can_use_bf16_embed_gather(
    weight: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    max_m: int = MAX_M,
) -> bool:
    """Whether :func:`bf16_embed_gather` serves ``weight[input_ids]``."""
    return (
        weight.is_cuda
        and input_ids.is_cuda
        and weight.ndim == 2
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and weight.shape[0] > 0
        and weight.shape[1] > 0
        and weight.shape[1] % 8 == 0
        and weight.data_ptr() % 16 == 0
        and input_ids.ndim == 1
        and input_ids.is_contiguous()
        and input_ids.dtype in (torch.int32, torch.int64)
        and 1 <= input_ids.shape[0] <= max_m
        and weight.device == input_ids.device
    )


def bf16_embed_gather(
    weight: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    use_pdl: Optional[bool] = None,
    threads: Optional[int] = None,
) -> torch.Tensor:
    """Gather ``weight[input_ids]`` into a contiguous ``[M, H]`` BF16 tensor via 128-bit loads."""
    rows = int(input_ids.shape[0])
    vocab_size, hidden_size = int(weight.shape[0]), int(weight.shape[1])
    if out is None:
        out = torch.empty((rows, hidden_size), dtype=weight.dtype, device=weight.device)
    if rows == 0:
        return out
    ids_bits = 32 if input_ids.dtype == torch.int32 else 64
    eff_pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
    eff_threads = threads_for_rows(rows, hidden_size) if threads is None else int(threads)
    fn = _compiled(hidden_size, ids_bits, eff_threads, eff_pdl)
    fn(
        Int64(weight.data_ptr()),
        Int64(input_ids.data_ptr()),
        Int64(out.data_ptr()),
        Int64(vocab_size),
        Int32(rows),
        cuda_drv.CUstream(torch.cuda.current_stream(out.device).cuda_stream),
    )
    return out


__all__ = [
    "MAX_M",
    "Bf16EmbedGatherKernel",
    "bf16_embed_gather",
    "can_use_bf16_embed_gather",
    "threads_for_rows",
]

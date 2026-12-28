# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Classify the six native SM103 paged MQA scores while their FP32 values are in registers."""

import inspect
from types import FunctionType

import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits.fp8_paged_mqa_logits import (
    FP8MQALogitsKernel,
)


@dsl_user_op
def _store_and_check(address, value, previous, column, limit, *, loc=None, ip=None):
    operands = (address.toint(), value, previous, column, limit)
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [operand.ir_value(loc=loc, ip=ip) for operand in operands],
            """{
                .reg .pred normal, visible;
                .reg .b32 bits;
                setp.lt.s32 visible, $4, $5;
                @visible st.global.f32 [$1], $2;
                testp.normal.f32 normal, $2;
                mov.b32 bits, $2;
                setp.ne.and.u32 normal, bits, 0x80000000, normal;
                selp.s32 $0, $3, 1, normal;
            }""",
            "=r,l,f,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _publish_request_flag(length_address, column, exceptional, stride, *, loc=None, ip=None):
    # The native tile also evaluates padding. A nonnormal value in that padding has no effect
    # on selection. The six valid query positions share the flag of their request.
    operands = (length_address.toint(), column, exceptional, stride)
    llvm.inline_asm(
        None,
        [operand.ir_value(loc=loc, ip=ip) for operand in operands],
        """{
            .reg .u64 target, step;
            .reg .u32 length;
            .reg .pred flagged, in_context;
            setp.ne.s32 flagged, $2, 0;
            @!flagged bra DONE;
            ld.global.u32 length, [$0];
            setp.lt.u32 in_context, $1, length;
            @!in_context bra DONE;
            shl.b64 step, $3, 2;
            add.u64 target, $0, 4;
            red.global.or.b32 [target], 1; add.u64 target, target, step;
            red.global.or.b32 [target], 1; add.u64 target, target, step;
            red.global.or.b32 [target], 1; add.u64 target, target, step;
            red.global.or.b32 [target], 1; add.u64 target, target, step;
            red.global.or.b32 [target], 1; add.u64 target, target, step;
            red.global.or.b32 [target], 1;
            DONE:
        }""",
        "l,r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _FlaggedStores:
    def __init__(self, logits, status, column, limit):
        self.logits = logits
        self.status = status
        self.column = column
        self.limit = limit

    def __setitem__(self, index, value):
        self.status[0] = _store_and_check(
            self.logits.iterator + index, value, self.status[0], self.column, self.limit
        )


def _private_native_kernel():
    # CuTe attaches profiler metadata to the undecorated function. Keep the parent's Python
    # bytecode/globals and give the new kernel its own metadata dictionary.
    native = inspect.unwrap(FP8MQALogitsKernel.kernel)
    entry = FunctionType(
        native.__code__,
        native.__globals__,
        native.__name__,
        native.__defaults__,
        native.__closure__,
    )
    entry.__kwdefaults__ = native.__kwdefaults__
    entry.__annotations__ = native.__annotations__.copy()
    return cute.kernel(entry)


class Fp8PagedMqaWithScoreFlags(FP8MQALogitsKernel):
    """Use the parent's TMA/UMMA pipeline and exact FP32 accumulation for its native k5 tile."""

    # This class owns its decorated entry point and its profiler prefix.
    kernel = _private_native_kernel()

    def _epi_tokens(self, n_valid, advance_umma, *ops):
        column, first_row, stride, logits = ops[11:15]
        status = cute.make_rmem_tensor((1,), cutlass.Int32)
        status[0] = cutlass.Int32(0)
        stores = _FlaggedStores(logits, status, column, cutlass.Int32(stride) - 2)
        for token in range(n_valid):
            self._epi_t_body(token, n_valid, advance_umma, *ops[:14], stores, *ops[15:])
        _publish_request_flag(logits.iterator + first_row + stride - 2, column, status[0], stride)


Fp8PagedMqaWithScoreFlags.kernel.set_name_prefix(
    Fp8PagedMqaWithScoreFlags.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@triton.jit
def _initialize_score_flags(
    lengths, out, counters, pitch, rows: tl.constexpr, CLEAR_COUNTERS: tl.constexpr
):
    row = tl.arange(0, 256)
    tail = out + row.to(tl.int64) * pitch + pitch - 2
    tl.store(tail, tl.load(lengths + row // 6, row < rows, 0), row < rows)
    tl.store(tail + 1, 0, row < rows)
    if CLEAR_COUNTERS:
        tl.store(counters + row, 0)
        tl.store(counters + row + 256, 0)


def initialize_score_flags(
    lengths: torch.Tensor, storage: torch.Tensor, counters: torch.Tensor | None
) -> None:
    _initialize_score_flags[(1,)](
        lengths,
        storage.view(torch.int32),
        storage if counters is None else counters,
        storage.stride(0),
        storage.shape[0],
        counters is not None,
        num_warps=4,
    )

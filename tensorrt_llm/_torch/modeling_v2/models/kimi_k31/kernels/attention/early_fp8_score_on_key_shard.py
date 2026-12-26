# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 FP8 MQA score epilogue for a waiting TP16 key-shard selection."""

from inspect import unwrap
from types import FunctionType

import cutlass.cute as cute

from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits.fp8_paged_mqa_logits import (
    FP8MQALogitsKernel,
)


def _kernel_entry():
    # CuTe attaches the profiler prefix to the underlying function. Give this specialization
    # its own entry while retaining the backend's native score pipeline and globals.
    body = unwrap(FP8MQALogitsKernel.kernel)
    entry = FunctionType(
        body.__code__, body.__globals__, body.__name__, body.__defaults__, body.__closure__
    )
    entry.__annotations__ = body.__annotations__
    entry.__kwdefaults__ = body.__kwdefaults__
    return cute.kernel(entry)


class K31KeyShardFp8LogitsKernel(FP8MQALogitsKernel):
    kernel = _kernel_entry()

    @cute.jit
    def _admit_key_shard(self):
        cute.arch.griddepcontrol_launch_dependents()

    def _epi_tokens(self, n_valid, advance_umma, *operands):
        # The selector waits for this grid before reading the FP32 logits.
        self._admit_key_shard()
        super()._epi_tokens(n_valid, advance_umma, *operands)


K31KeyShardFp8LogitsKernel.kernel.set_name_prefix(
    K31KeyShardFp8LogitsKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)

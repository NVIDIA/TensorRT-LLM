# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Muse Spark Open logits epilogue -- FP32 cast, metap multiplier, tanh soft cap -- as one kernel.

The built-in ``MuseSparkOpenLogitsProcessor`` runs it as five kernels over ``[rows, vocab]``:
the base processor's ``logits.float()``, then ``* multiplier``, ``/ soft_cap``, ``tanh`` and
``soft_cap *``. This kernel computes
``fl32(cap) * tanhf((fl32(x) * fl32(multiplier)) * fl32(1 / fl32(cap)))``, which is torch's
exact operation order (a CUDA division by a CPU scalar multiplies by the fp32 reciprocal),
with libdevice's ``tanhf`` and subnormals kept (Triton links libdevice with flush-to-zero by
default, which flushed subnormal intermediates; the launch turns that off).
"""

from __future__ import annotations

import struct
from typing import Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Elements per program.
BLOCK = 4096

_KERNEL = []


def _kernel():
    """The Triton kernel, built once (libdevice is imported here)."""
    if not _KERNEL:
        from triton.language.extra import libdevice

        @triton.jit
        def _softcap_kernel(
            x_ptr, out_ptr, n, multiplier, inv_soft_cap, soft_cap, BLOCK: tl.constexpr
        ):
            offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
            # torch: x.float() * m, then / c (CUDA multiplies by fl32(1 / fl32(c)) for a
            # CPU-scalar divisor), then tanhf, then c * t. FP32 products do not contract.
            y = (x * multiplier) * inv_soft_cap
            tl.store(out_ptr + offs, soft_cap * libdevice.tanh(y), mask=mask)

        _KERNEL.append(_softcap_kernel)
    return _KERNEL[0]


def fp32(value: float) -> float:
    """``value`` rounded to FP32 (what torch makes of a Python scalar operand)."""
    return struct.unpack("f", struct.pack("f", value))[0]


def constants(multiplier: float, soft_cap: float) -> Tuple[float, float, float]:
    """``fl32(m)``, ``fl32(1 / fl32(cap))`` (one rounding: double then float is exact here), ``fl32(cap)``."""
    return fp32(multiplier), fp32(1.0 / fp32(soft_cap)), fp32(soft_cap)


class Softcap(OpWrapper):
    """``soft_cap * tanh((logits.float() * multiplier) / soft_cap)`` -> FP32, any shape."""

    #: SM_103 (GB300): the in-tree cells re-driven on sm_103a for the gen lever softcap_fused.
    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: Tuple[Cell, ...] = (
        Cell(
            why="every BF16 value once (the head's logits are BF16): bitwise the built-in epilogue",
            spec=dict(kind="all_bf16"),
        ),
        Cell(
            why="FP32 inputs: specials, subnormals and a random sample of bit patterns",
            spec=dict(kind="fp32_sample"),
        ),
        Cell(
            why="a decode step's logits, 32 rows x the 202,048-token vocabulary",
            spec=dict(kind="logits", rows=32),
        ),
        Cell(why="no rows (an empty batch)", spec=dict(kind="logits", rows=0)),
    )

    note = """
    Metadata consumed: none. One Triton launch per call (``BLOCK`` elements per program,
    int64 offsets, 8 warps), no PDL. A non-contiguous input is made contiguous first; the
    output is a fresh contiguous FP32 tensor of the input's shape.

    Numerics: bitwise the built-in five-op chain on every BF16 value and every FP32 value
    (checked over all 2^16 BF16 and all 2^32 FP32 bit patterns when the kernel was measured;
    the in-tree test checks all BF16 values and a sample of FP32 ones). Requires ``enable_reflect_ftz=False``.

    Called by the dep8 target's ``fused_softcap`` (``head.Dep8LogitsProcessor``) on the head's
    logits, and, tabulated on all 65,536 BF16 values, by ``vocab_parallel_head``'s exchange
    epilogue.
    """

    def __call__(self, logits: torch.Tensor, multiplier: float, soft_cap: float) -> torch.Tensor:
        if not logits.is_contiguous():
            logits = logits.contiguous()
        out = torch.empty(logits.shape, dtype=torch.float32, device=logits.device)
        n = logits.numel()
        if n == 0:
            return out
        m, inv, cap = constants(multiplier, soft_cap)
        _kernel()[(triton.cdiv(n, BLOCK),)](
            logits, out, n, m, inv, cap, BLOCK=BLOCK, num_warps=8, enable_reflect_ftz=False
        )
        return out

    def reference(self, logits: torch.Tensor, multiplier: float, soft_cap: float) -> torch.Tensor:
        """The built-in chain, statement for statement (``MuseSparkOpenLogitsProcessor.forward``)."""
        x = logits.float()
        x = x.float() * multiplier
        return soft_cap * torch.tanh(x / soft_cap)

    def is_valid(self, logits: torch.Tensor, multiplier: float, soft_cap: float) -> None:
        if logits.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(f"softcap takes floating logits, got {logits.dtype}")
        if soft_cap == 0:
            raise ValueError("soft_cap 0 divides by zero")


softcap = Softcap()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): same implementation as
# ../../mistral_large_4_nvfp4__sm_107__dep/ops/activation/triton_widen_softcap.py (ARCHS=SM_103 vs
# SM_107 and cached use_pdl parameter); sm_103 and sm_107 targets are maintained independently.
"""The final-logit soft-cap with the fp32 upcast before it, in one pass: ``cap * tanh(x / cap)``
over bf16 lm_head logits that need no vocabulary gather (a full-vocabulary lm_head under
attention DP), written as fp32.

It stands in for the logits processor's ``.float()`` and ``tanh_softcap``'s three ops, and is
bit-identical to them: the upcast is exact, and the soft-cap rounds ``x * fl(1 / cap)``,
libdevice's ``tanhf`` and the product with ``cap`` to fp32 as they do
(``_widen_softcap_kernel``).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import triton

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _widen_softcap_kernel as _kernel,
)

#: The checkpoint's vocabulary and ``softmax_tanh_gating``.
VOCAB_SIZE = 204800
SOFTCAP = 30.0
#: Columns per CTA and warp count tuned for GB300 (152 SMs).
_BLOCK_V = 2048
_NUM_WARPS = 4


class TritonWidenSoftcap(OpWrapper):
    """``torch.tanh(x.float() / cap) * cap`` for bf16 ``[rows, cols]`` ``x``, contiguous; returns
    a new ``[rows, cols]`` fp32 tensor. Rows are independent.

    Bit-identical to the reference: the upcast is a copy, ``x / cap`` with a Python-float ``cap``
    is the multiply by ``fl(1 / cap)`` torch's CUDA kernel applies, and tanh is libdevice's
    ``tanhf``, bypassed for subnormal arguments where ``tanhf`` is the identity.
    """

    ARCHS = frozenset({Arch.SM_103})
    note = """
    Offsets are int64: rows x cols may pass 2^31. ``cap`` is a Python float; ``is_valid`` refuses
    a zero, infinite or nan one, which the op takes and answers with zeros or nan.
    """

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep decode target logits, 1 sequence (4 rows), captured",
            spec=dict(rows=4, cols=VOCAB_SIZE, cap=SOFTCAP, graph=True),
        ),
        Cell(
            why="dep decode draft logits, 1 sequence (3 rows), captured",
            spec=dict(rows=3, cols=VOCAB_SIZE, cap=SOFTCAP, graph=True),
        ),
        Cell(
            why="dep decode target logits, 32 sequences (128 rows), captured",
            spec=dict(rows=128, cols=VOCAB_SIZE, cap=SOFTCAP, graph=True),
        ),
        Cell(
            why="dep mixed step, 8 context and 24 generation requests (104 rows), eager",
            spec=dict(rows=104, cols=VOCAB_SIZE, cap=SOFTCAP, graph=False),
        ),
    )

    def __call__(self, x: torch.Tensor, cap: float, *, use_pdl: bool | None = None) -> torch.Tensor:
        rows, cols = x.shape
        out = x.new_empty((rows, cols), dtype=torch.float32)
        inv_cap = float(np.float32(1.0) / np.float32(cap))
        pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
        _kernel.softcap_gather_kernel[(rows, 1, triton.cdiv(cols, _BLOCK_V))](
            x,
            rows,
            cols,
            out,
            out.stride(0),
            inv_cap,
            float(cap),
            BLOCK_V=_BLOCK_V,
            USE_PDL=pdl,
            num_warps=_NUM_WARPS,
            enable_fp_fusion=False,
            launch_pdl=pdl,
        )
        return out

    def reference(
        self, x: torch.Tensor, cap: float, *, use_pdl: bool | None = None
    ) -> torch.Tensor:
        del use_pdl
        return torch.tanh(x.float() / cap) * cap

    def is_valid(self, x: torch.Tensor, cap: float, *, use_pdl: bool | None = None) -> None:
        del use_pdl
        if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous():
            raise ValueError(
                f"triton_widen_softcap: x must be contiguous 2-D bf16, got {x.dtype} "
                f"{tuple(x.shape)} strides {x.stride()}; the kernel reads row r at r * cols"
            )
        if not (math.isfinite(cap) and cap != 0.0):
            raise ValueError(
                f"triton_widen_softcap: cap must be finite and non-zero, got {cap!r}; "
                "a zero cap zeroes every logit and an infinite or nan one makes them nan"
            )


triton_widen_softcap = TritonWidenSoftcap()

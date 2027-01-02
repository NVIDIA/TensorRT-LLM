# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MLA q_a / kv_a RMSNorm of the decode chain (``kernels/mla/mla_rmsnorm``, FGS consumer and producer build)."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...fgs import SPIN_LIMIT
from ...kernels.mla.mla_rmsnorm import mla_rmsnorm as _mla_rmsnorm

_CHAIN_ROWS = (1, 2, 4, 8, 16, 32, 64)
# Row stride of the fused [q_a 1536 | kv_a 512 | k_pe 64] projection the norms read.
_QKV_A_WIDTH = 2112


class MlaRmsNorm(OpWrapper):
    """Write ``out = x * rsqrt(mean(x^2) + eps) * weight`` (bf16) and return ``out``.

    ``x`` is a row-strided [M, H] view of an FGS slot; ``out`` is the [M, H] slot of the next edge.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        *(
            Cell(
                why=f"q_a norm of the decode chain, M={m}: H 1536 at row stride 2112",
                spec=dict(rows=m, width=1536, column=0),
            )
            for m in _CHAIN_ROWS
        ),
        *(
            Cell(
                why=f"kv_a norm of the decode chain, M={m}: H 512 at column 1536, row stride 2112",
                spec=dict(rows=m, width=512, column=1536),
            )
            for m in _CHAIN_ROWS
        ),
    )
    note = """
    The FGS build of FlashInfer's single-CTA RMSNorm: launched with PDL, the CTA's row tile is TMA-loaded with
    report_valid and re-issued while it holds the bf16 -0.0 sentinel, the output tile leaves through one TMA store
    with -0.0 stored as +0.0. The reduction order is FlashInfer's, so the output equals
    ``flashinfer.norm.rmsnorm`` bit for bit except for the sign of zeros. Only rows whose H fits one CTA (H = 1536
    and 512 here). ``x`` and ``out`` need unit last stride, 16-byte aligned rows and the same shape.
    """

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, eps: float
    ) -> torch.Tensor:
        return _mla_rmsnorm(
            x, weight, out, eps, fgs_consumer=True, fgs_producer=True, fgs_store="tma",
            fgs_spin_limit=SPIN_LIMIT,
        )  # fmt: skip

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, eps: float
    ) -> torch.Tensor:
        """fp32 RMSNorm rounded once to bf16, written into ``out``."""
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
        out.copy_(y.to(out.dtype))
        return out

    def is_valid(
        self, x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, eps: float
    ) -> None:
        assert x.shape[-1] in (512, 1536), "certified for the MLA norms (H 1536 and 512) only"
        assert out.is_contiguous(), "out is a dense slot; the TMA store writes whole rows"
        assert x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0, "x rows must be 16-byte aligned"


mla_rmsnorm = MlaRmsNorm()

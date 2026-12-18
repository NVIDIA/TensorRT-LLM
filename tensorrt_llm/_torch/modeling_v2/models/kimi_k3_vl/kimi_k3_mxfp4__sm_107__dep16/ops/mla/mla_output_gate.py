# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MLA output gate ``o * sigmoid(g)`` (``kernels/mla/mla_output_gate``, one CuTe DSL elementwise kernel)."""

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...fgs import SPIN_LIMIT
from ...kernels.mla.mla_output_gate import mla_output_gate as _mla_output_gate
from ...kernels.mla.mla_output_gate import supported


class MlaOutputGate(OpWrapper):
    """Return ``out = o * sigmoid(g)`` in bf16, rounded as ATen's ``o * g.sigmoid()`` (the sigmoid rounded to bf16
    first). ``out`` None allocates the output. ``fgs`` selects the decode chain's build: ``o`` and ``g`` are FGS
    slots and ``out`` is the next slot (required, not overlapping ``o`` or ``g``)."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        *(
            Cell(
                why=f"decode chain, M={m}: FGS consumer / producer, TMA store",
                spec=dict(rows=m, fgs=True, values="random"),
            )
            for m in (1, 2, 4, 8, 16, 32, 64)
        ),
        *(
            Cell(
                why=f"stock decode, M={m}: decode config",
                spec=dict(rows=m, fgs=False, values="random"),
            )
            for m in (1, 16, 64)
        ),
        *(
            Cell(
                why=f"stock decode and prefill, M={m}: prefill config (fast sigmoid with the exact fallback)",
                spec=dict(rows=m, fgs=False, values="random"),
            )
            for m in (65, 128, 8192)
        ),
        Cell(
            why="every bf16 gate value through the prefill config",
            spec=dict(rows=65, fgs=False, values="every_gate"),
        ),
        Cell(
            why="edge gates (+-0, +-80..104, inf, nan, denormals) and an inf row, decode config",
            spec=dict(rows=2, fgs=False, values="edge"),
        ),
        Cell(
            why="products that are -0.0, chain build: stored as +0.0",
            spec=dict(rows=6, fgs=True, values="negative_zero"),
        ),
    )
    note = """
    ``o`` and ``g`` are contiguous, 32-byte aligned bf16 tensors of one shape; ``out`` may alias ``o`` in the
    stock build. The fast sigmoid (ex2.approx / rcp.approx) of the prefill config falls back to the IEEE formula
    near bf16 rounding midpoints, for g <= -80 and NaN, so every config is bit-identical to ATen. The chain build is
    launched with PDL, TMA-loads o and g with report_valid against the bf16 -0.0 sentinel and stores a TMA tile with
    -0.0 written as +0.0; its numel must be a multiple of the CTA span (2048 for the decode config).
    """

    def __call__(
        self, o: torch.Tensor, g: torch.Tensor, out: Optional[torch.Tensor], fgs: bool
    ) -> torch.Tensor:
        if fgs:
            return _mla_output_gate(
                o, g, out=out, fgs_consumer=True, fgs_producer=True, fgs_store="tma",
                fgs_spin_limit=SPIN_LIMIT,
            )  # fmt: skip
        return _mla_output_gate(o, g, out=out)

    def reference(
        self, o: torch.Tensor, g: torch.Tensor, out: Optional[torch.Tensor], fgs: bool
    ) -> torch.Tensor:
        """``o * bf16(sigmoid(g))`` in fp32, rounded once to bf16 (``out`` and ``fgs`` are not read)."""
        gate = torch.sigmoid(g.float()).to(torch.bfloat16).float()
        return (o.float() * gate).to(torch.bfloat16)

    def is_valid(
        self, o: torch.Tensor, g: torch.Tensor, out: Optional[torch.Tensor], fgs: bool
    ) -> None:
        assert supported(o, g), (
            "o and g must be contiguous, 32-byte aligned bf16 tensors of one shape"
        )
        if fgs:
            assert out is not None and out.data_ptr() not in (o.data_ptr(), g.data_ptr()), (
                "the chain build writes a separate slot"
            )


mla_output_gate = MlaOutputGate()

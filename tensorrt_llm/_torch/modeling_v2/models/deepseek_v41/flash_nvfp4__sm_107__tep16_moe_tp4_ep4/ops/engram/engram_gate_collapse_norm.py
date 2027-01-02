# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Engram gate and the attention entry's collapse norm of a tep16 split step in one launch (SM107, `MAX_ROWS`)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.engram_gate_collapse_norm_sm107 import MAX_ROWS, engram_gate_collapse_norm_fits


def engram_gate_collapse_norm_takes(n: int, hc: int, dim: int) -> bool:
    """Whether a step of `n` rows of `hc` copies of `dim` takes the one launch (shapes only, so every rank decides
    alike): 1..`MAX_ROWS` rows of 4 x 5120."""
    return engram_gate_collapse_norm_fits(n, hc, dim)


class EngramGateCollapseNorm(OpWrapper):
    """`(h, kv, weight_product, eps, pre_mix, norm_weight, norm_eps)` -> `(residual, layer_input)` BF16, with
    `residual = engram_gate_fused(h, kv, ...)` and `layer_input = hc_post_collapse_norm(None, residual, ...)[1]`."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(why="TP16 LL verify step: one request with five drafts (6 rows)", spec=dict(n=6)),
        Cell(why="a single decode row", spec=dict(n=1)),
        Cell(why="five rows", spec=dict(n=5)),
        Cell(why="eight rows: the launch's largest step", spec=dict(n=MAX_ROWS)),
    )
    note = (
        "The two entries' instructions and rounding points; their FP32 sums over d (the gate's three per copy, the "
        "norm's squares) run in another order, so each output is within the two entries' own bands."
    )

    def __call__(
        self,
        h: torch.Tensor,
        kv: torch.Tensor,
        weight_product: torch.Tensor,
        eps: float,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from ...kernels.engram_gate_collapse_norm_sm107 import engram_gate_collapse_norm_sm107

        pre = pre_mix.reshape(h.shape[0], h.shape[1]).to(torch.float32).contiguous()
        return engram_gate_collapse_norm_sm107(
            h, kv, weight_product, eps, pre, norm_weight.reshape(-1), norm_eps
        )

    def reference(
        self,
        h: torch.Tensor,
        kv: torch.Tensor,
        weight_product: torch.Tensor,
        eps: float,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per (token, copy) in float64, the residual rounded to BF16 once, then the collapse norm's float64 reference
        of that BF16 residual."""
        from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (
            hc_post_collapse_norm,
        )

        n, hc, d = h.shape
        hd = h.double()
        key = kv[:, : hc * d].double().view(n, hc, d)
        value = kv[:, hc * d :].double()
        rstd = (hd.square().mean(-1) + eps).rsqrt() * (key.square().mean(-1) + eps).rsqrt()
        dot = (hd * weight_product.double() * key).sum(-1) * rstd * d**-0.5
        g = torch.sigmoid(torch.sign(dot) * dot.abs().clamp(min=1e-6).sqrt())
        residual = (hd + g.unsqueeze(-1) * value.unsqueeze(1)).to(h.dtype)
        pre = pre_mix.reshape(n, hc).to(torch.float32)
        return hc_post_collapse_norm.reference(
            None, residual, None, None, pre, norm_weight, norm_eps
        )

    def is_valid(
        self,
        h: torch.Tensor,
        kv: torch.Tensor,
        weight_product: torch.Tensor,
        eps: float,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> None:
        assert h.dim() == 3 and h.dtype == torch.bfloat16 and h.is_contiguous(), (
            "h is a contiguous bf16 [n, hc, d]"
        )
        n, hc, d = h.shape
        assert engram_gate_collapse_norm_takes(n, hc, d), "1..8 rows of 4 x 5120"
        assert (
            kv.dtype == torch.bfloat16 and kv.is_contiguous() and kv.shape == (n, (hc + 1) * d)
        ), "kv is the gathered WKV output [n, (hc + 1) * d]: the keys, then the shared value"
        assert weight_product.dtype == torch.float32 and weight_product.is_contiguous(), (
            "weight_product is the FP32 q_weight * k_weight"
        )
        assert weight_product.shape == (hc, d) and pre_mix.shape == (n, hc)
        assert norm_weight.shape == (d,) and norm_weight.dtype == torch.bfloat16
        assert all(t.data_ptr() % 16 == 0 for t in (h, kv, weight_product, norm_weight)), (
            "16-byte aligned operands (the launch loads pairs of columns and the pre mix as one vector)"
        )
        assert eps > 0 and norm_eps > 0

    @staticmethod
    def prepare(device: torch.device) -> None:
        """Build the kernel when this device loads the model."""
        from ...kernels.engram_gate_collapse_norm_sm107 import engram_gate_collapse_norm_prime

        engram_gate_collapse_norm_prime(
            device.index if device.index is not None else torch.cuda.current_device()
        )


engram_gate_collapse_norm = EngramGateCollapseNorm()

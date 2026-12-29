# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM's fused top-k routing and NVFP4 activation quantization."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ... import native_ops


class GlmRouteQuantNvfp4(OpWrapper):
    """Write ungrouped top-k routes and linear NVFP4 bytes into the live rows only."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(why="one token", spec=dict(rows=1, topk=8)),
        Cell(why="partial wide generation bucket", spec=dict(rows=120, topk=16)),
    )

    def __call__(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        x: torch.Tensor,
        input_scale: torch.Tensor,
        scaling: float,
        scores: torch.Tensor,
        ids: torch.Tensor,
        packed: torch.Tensor,
        sf: torch.Tensor,
    ) -> None:
        native_ops.glm_rubin_noaux_tc_fp4_quantize_out(
            logits, bias, x, input_scale, 1, 1, ids.shape[1], scaling, scores, ids, packed, sf
        )

    def is_valid(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        x: torch.Tensor,
        input_scale: torch.Tensor,
        scaling: float,
        scores: torch.Tensor,
        ids: torch.Tensor,
        packed: torch.Tensor,
        sf: torch.Tensor,
    ) -> None:
        rows, hidden = x.shape
        assert rows > 0 and hidden % 64 == 0 and x.dtype == torch.bfloat16
        assert logits.shape == (rows, 256) and bias.shape == (256,)
        assert logits.dtype == bias.dtype == scores.dtype == input_scale.dtype == torch.float32
        assert input_scale.numel() == 1 and ids.dtype == torch.int32
        assert ids.shape == scores.shape and ids.shape[0] == rows and 0 < ids.shape[1] <= 32
        assert packed.dtype == sf.dtype == torch.uint8
        assert packed.shape == (rows, hidden // 2) and sf.shape == (rows, hidden // 16)
        for t in (logits, bias, x, input_scale, scores, ids, packed, sf):
            assert t.device == x.device and t.is_contiguous()

    def reference(self, logits, bias, x, input_scale, scaling, scores, ids, packed, sf) -> None:
        values, indices = noaux_tc_op.reference(logits, bias, 1, 1, ids.shape[1], scaling)
        data, scales = fp4_quantize.reference(x, input_scale, 16, False, False)
        scores.copy_(values)
        ids.copy_(indices)
        packed.copy_(data)
        sf.copy_(scales.view_as(sf))


glm_route_quant_nvfp4 = GlmRouteQuantNvfp4()

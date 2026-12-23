# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""BF16 projections for the single-request Ergo TP16 GQA drafter."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from tensorrt_llm._torch.models.modeling_dspark import GQADSparkForCausalLM

_BLOCK = 8
_HIDDEN = 8192
_Q = 512
_KV = 128
_LAYERS = 5


@dataclass(frozen=True)
class _Projection:
    """A Linear low-M dispatcher that also handles the stacked context K/V weights."""

    rows: int
    shape: tuple[int, int]
    device: torch.device
    kernel: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

    def warmup(self) -> None:
        """Load the kernel with the same BF16 shapes and strides as graph capture."""
        x = torch.zeros((self.rows, self.shape[1]), device=self.device, dtype=torch.bfloat16)
        self.kernel(x, x.new_zeros(self.shape).t())

    def takes_rows(self, module: torch.nn.Module | None, rows: int) -> bool:
        return rows == self.rows and torch.cuda.is_current_stream_capturing()

    def apply(
        self,
        module: torch.nn.Module | None,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        force_active: bool = False,
    ) -> torch.Tensor | None:
        x = input_tensor
        if (
            bias is not None
            or x.ndim < 2
            or x.shape[-1] != self.shape[1]
            or weight.shape != self.shape
            or x.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
            or x.device != self.device
            or weight.device != self.device
            or not x.is_contiguous()
            or not weight.is_contiguous()
            or x.data_ptr() % 16
            or weight.data_ptr() % 16
            or not self.takes_rows(module, x.numel() // x.shape[-1])
        ):
            return None
        out = self.kernel(x.view(self.rows, -1), weight.t())
        return out.view(*x.shape[:-1], weight.shape[0])

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        if x.ndim == 2 and not torch.compiler.is_compiling():
            out = self.apply(None, x, weight, bias)
            if out is not None:
                return out
        return F.linear(x, weight, bias)


def bind_projections(drafter: GQADSparkForCausalLM, *, enable_pdl: bool) -> _Projection | None:
    """Bind the loaded BF16 decoder linears and return the context K/V projection.

    The context callable takes activations [9, 8192] and weights [1280, 8192].
    Other sizes and eager forwards retain the ordinary linear operation.
    """
    from tensorrt_llm._torch.modules.linear import Linear, UnquantizedLinearMethod

    mapping = drafter.model_config.mapping
    layers = drafter.model.layers
    config = drafter.config
    device = drafter.fc.weight.device
    if (
        mapping.tp_size != 16
        or mapping.enable_attention_dp
        or drafter.block_size != _BLOCK
        or not drafter.shift_label
        or len(layers) != _LAYERS
        or config.hidden_size != _HIDDEN
        or config.intermediate_size <= 0
        or config.intermediate_size % (64 * mapping.tp_size)
        or device.type != "cuda"
        or torch.cuda.get_device_capability(device) != (10, 3)
    ):
        return None

    try:
        from flashinfer.gemm import mm_bf16
        from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import (
            SplitKTactic,
            run_splitk_dense,
        )
    except ImportError as error:
        from tensorrt_llm.logger import logger

        logger.warning_once(
            f"FlashInfer BF16 kernels are unavailable. Using standard Ergo draft projections ({error}).",
            key="ergo_draft_projections_unavailable",
        )
        return None

    def cluster(
        token_tile: int, stages: int
    ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        tactic = SplitKTactic(64, token_tile, 4, stages)

        def project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            out = x.new_empty((x.shape[0], weight.shape[1]))
            return run_splitk_dense(x, weight, None, out, enable_pdl, tactic)

        return project

    def small(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return mm_bf16(x, weight, pdl=enable_pdl, backend="cute-dsl")

    inter = config.intermediate_size // mapping.tp_size
    qkv = _Projection(_BLOCK, (_Q + 2 * _KV, _HIDDEN), device, cluster(8, 11))
    output = _Projection(_BLOCK, (_HIDDEN, _Q), device, small)
    gate_up = _Projection(_BLOCK, (2 * inter, _HIDDEN), device, small)
    down = _Projection(_BLOCK, (_HIDDEN, inter), device, small)
    context = _Projection(_BLOCK + 1, (2 * _KV * _LAYERS, _HIDDEN), device, cluster(16, 10))
    bindings: list[tuple[Linear, _Projection]] = []
    for layer in layers:
        for module, dispatcher in (
            (layer.self_attn.qkv_proj, qkv),
            (layer.self_attn.o_proj, output),
            (getattr(layer.mlp, "gate_up_proj", None), gate_up),
            (layer.mlp.down_proj, down),
        ):
            if (
                isinstance(module, Linear)
                and isinstance(module.quant_method, UnquantizedLinearMethod)
                and module.bias is None
                and not module.use_custom_cublas_mm
                and module.weight.dtype == torch.bfloat16
                and module.weight.shape == dispatcher.shape
                and getattr(module, "_low_m_gemm_dispatcher", None) is None
            ):
                bindings.append((module, dispatcher))

    # Eager forwards bypass these kernels. Warm each projection once before capture,
    # including the context weight that the drafter stacks on its first forward.
    with torch.cuda.device(device):
        context.warmup()
        for dispatcher in dict.fromkeys(d for _, d in bindings):
            dispatcher.warmup()
    for module, dispatcher in bindings:
        module._low_m_gemm_dispatcher = dispatcher
    return context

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
"""BF16 projections for Ergo GQA draft blocks."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from tensorrt_llm._torch.models.modeling_dspark import GQADSparkForCausalLM
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
    from tensorrt_llm.mapping import Mapping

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


@dataclass(frozen=True)
class DraftMLPSplit:
    """The tray-split draft MLP and the requests per rank of the decode graphs it serves."""

    project: Callable[[GatedMLP, torch.Tensor], torch.Tensor]
    batches: frozenset[int]


def prepare_draft_mlp(draft: GQADSparkForCausalLM, mapping: Mapping) -> DraftMLPSplit | None:
    """Split five replicated draft MLPs across four ranks sharing a local NVLink group. The rows
    and partial sums move through peer memory where every rank can set it up, else through NCCL."""
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
    from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
    from tensorrt_llm._torch.modules.linear import Linear, UnquantizedLinearMethod
    from tensorrt_llm._torch.modules.swiglu import swiglu_2in
    from tensorrt_llm._utils import mpi_disabled

    from ..ops.comm.ergo_reduce_scatter import ergo_reduce_scatter
    from ..ops.comm.ergo_shard_exchange import (
        MLP_CHANNELS,
        MLP_REQUESTS,
        WORLDS,
        create_exchange,
        ergo_shard_exchange,
    )

    def supported(mlp: GatedMLP) -> bool:
        if not isinstance(mlp, GatedMLP) or mlp.activation is not F.silu or mlp.split_gate_up:
            return False
        return all(
            isinstance(proj, Linear)
            and isinstance(proj.quant_method, UnquantizedLinearMethod)
            and proj.tp_size == 1
            and proj.bias is None
            and proj.weight.shape == shape
            and proj.weight.is_cuda
            and proj.weight.dtype == torch.bfloat16
            and proj.weight.is_contiguous()
            for proj, shape in (
                (mlp.gate_up_proj, (32768, _HIDDEN)),
                (mlp.down_proj, (_HIDDEN, 16384)),
            )
        )

    layers = draft.model.layers
    enabled = (
        not mpi_disabled()
        and not os.environ.get("TRTLLM_FORCE_COMM_METHOD")
        and mapping.gpus_per_node == 4
        # The split is tray-local: DEP16 and DEP32 workers run the same four-rank groups.
        and mapping.world_size == mapping.tp_size in WORLDS
        and mapping.enable_attention_dp
        and draft.shift_label
        and draft.block_size == _BLOCK
        and len(layers) == _LAYERS
        and all(supported(layer.mlp) for layer in layers)
    )
    if not all(MnnvlMemory.get_comm(mapping).allgather(enabled)):
        return None
    exchange = create_exchange(mapping, MLP_CHANNELS)
    start = mapping.rank // 4 * 4
    group = list(range(start, start + 4))
    part = mapping.rank - start

    def project(mlp: GatedMLP, x: torch.Tensor) -> torch.Tensor:
        # Each request stays with its owner. The rank-local weight slices are views,
        # so eager execution can still use the full projections.
        if exchange is None:
            inputs = allgather(x, None, group)
        else:
            inputs = ergo_shard_exchange(exchange, "mlp_rows", x, start, 4)
        pair = mlp.gate_up_proj.weight.view(2, 4, 4096, _HIDDEN)[:, part]
        if x.shape[0] == _BLOCK:
            # Preserve the single-request GEMM's rounding on the smaller row count.
            gate, up = F.linear(inputs, pair[0]), F.linear(inputs, pair[1])
        else:
            # Broadcast the same input matrix to both projections without packing the weights.
            gate, up = torch.bmm(inputs.expand(2, -1, -1), pair.transpose(1, 2)).unbind(0)
        mid = swiglu_2in(
            gate,
            up,
            swiglu_limit=mlp.swiglu_limit,
            swiglu_alpha=mlp.swiglu_alpha,
            swiglu_beta=mlp.swiglu_beta,
        )
        del inputs, gate, up
        down = mlp.down_proj.weight[:, part * 4096 : (part + 1) * 4096]
        partial = F.linear(mid, down)
        if exchange is None:
            return ergo_reduce_scatter(partial, None, group, part)
        # The FP32 sum of the members' partials in member order, as ergo_reduce_scatter sums them.
        parts = ergo_shard_exchange(exchange, "mlp_parts", partial, start, 4)
        return parts.sum(dim=0, dtype=torch.float32).to(partial.dtype)

    # Set up the transport (the NCCL subgroup communicator) before CUDA graph capture.
    project(layers[0].mlp, layers[0].mlp.down_proj.weight.new_zeros((_BLOCK, _HIDDEN)))
    if exchange is None:
        return DraftMLPSplit(project, frozenset((*range(1, 11), 14, 16)))
    # The peer-memory transport makes the split faster than the replicated MLP at every batch.
    return DraftMLPSplit(project, frozenset(range(1, MLP_REQUESTS + 1)))

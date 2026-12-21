# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The replicated BF16 shared expert on the SM103 DEP context worker."""

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

from ..gemm.bf16_linear import K31SituMLP

if IS_CUTLASS_DSL_AVAILABLE:
    from ...kernels.moe.shared_gate_situ import prepare_tables, shared_gate_situ


def _fits(x: torch.Tensor, weight: torch.Tensor, tables: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.ndim == 2
        and x.shape[1] == 7168
        and 2048 <= x.shape[0] <= 16384
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.shape == (12288, 7168)
        and x.device == weight.device == tables.device
        and tables.shape == (2 * 65536,)
        and tables.dtype == torch.float32
        and x.is_contiguous()
        and weight.is_contiguous()
        and tables.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and tables.data_ptr() % 16 == 0
    )


def shared_gate_with_situ(
    x: torch.Tensor, weight: torch.Tensor, tables: torch.Tensor
) -> torch.Tensor:
    """BF16 gate/up dot products followed by the model's SiTU on the rounded BF16 operands."""
    return shared_gate_situ(x, weight, tables)


class ContextSharedMLP(K31SituMLP):
    """Shared MLP using a fused BF16 gate/up + SiTU persistent GEMM on SM103 context chunks."""

    _situ_tables = None

    def prepare(self, table_cache: dict) -> None:
        device = self.gate_up_proj.weight.device
        if (
            IS_CUTLASS_DSL_AVAILABLE
            and device.type == "cuda"
            and torch.cuda.get_device_capability(device) == (10, 3)
        ):
            key = (device, self.beta, self.linear_beta)
            if key not in table_cache:
                table_cache[key] = prepare_tables(device, self.beta, self.linear_beta)
            self._situ_tables = table_cache[key]

    def forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        weight = self.gate_up_proj.weight
        tables = self._situ_tables
        if (
            tables is not None
            and not torch.compiler.is_compiling()
            and _fits(x, weight, tables)
            and not torch.cuda.is_current_stream_capturing()
        ):
            return self.down_proj(shared_gate_with_situ(x, weight, tables), reduce=reduce)
        return super().forward(x, reduce=reduce)

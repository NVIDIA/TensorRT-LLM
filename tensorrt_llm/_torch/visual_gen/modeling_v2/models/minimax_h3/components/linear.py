# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn

from tensorrt_llm._torch.distributed import AllReduce
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.bindings.internal.thop import BufferKind
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.mapping import Mapping, MpiTopology
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

from ....catalog.comm.token_sharded_projection import (
    token_sharded_fp8_gather_gemm,
    token_sharded_fp8_gemm_reduce_scatter,
)
from .linear_strategies import H3LinearStrategy, build_linear_strategy
from .projection_weights import load_projection

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_tp import TokenShardedTP


class TensorParallelSubgroup(MpiTopology):
    """A tensor-parallel mapping for the first `size` ranks and their explicit process group."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, size: int, rank: int, group: dist.ProcessGroup | None):
        super().__init__(world_size=size, rank=rank, tp_size=size, gpus_per_node=size)
        self.process_group = group

    @property
    def tp_group_pg(self) -> dist.ProcessGroup:
        if self.process_group is None:
            raise RuntimeError("Tensor-parallel subgroup is not initialized.")
        return self.process_group

    @property
    def tp_group_name(self) -> str:
        return self.tp_group_pg.group_name


class TensorParallelSum(nn.Module):
    """Sum across a TP mapping and supply its GEMM output allocation policy."""

    def __init__(self, mapping: Mapping, strategy: AllReduceStrategy, dtype: torch.dtype | None):
        super().__init__()
        self.mapping = mapping
        self._process_group = None
        self._engine = None
        if mapping.tp_size > 1:
            if isinstance(mapping, TensorParallelSubgroup) and mpi_disabled():
                self._process_group = mapping.tp_group_pg
            else:
                self._engine = AllReduce(mapping=mapping, strategy=strategy, dtype=dtype)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._process_group is not None:
            result = tensor.contiguous().clone()
            dist.all_reduce(result, group=self._process_group)
            return result
        if self._engine is not None:
            return self._engine(tensor)
        return tensor

    def output_allocation(self) -> tuple[int, list[int] | None]:
        if (
            self._engine is not None
            and self._engine.uses_nccl_symmetric_memory_window()
            and isinstance(self.mapping, MpiTopology)
        ):
            return int(BufferKind.NCCL_WINDOW), self.mapping.tp_group
        return int(BufferKind.DEFAULT), None


def shard_bounds(size: int, tp_size: int, rank: int) -> tuple[int, int]:
    chunk, extra = divmod(size, tp_size)
    start = rank * chunk + min(rank, extra)
    return start, start + chunk + (rank < extra)


def projection_shard_bounds(
    width: int, tp_size: int, rank: int, quant_algo: QuantAlgo | None, deferred: bool
) -> tuple[int, int]:
    if tp_size == 1:
        return 0, width
    if deferred:
        if width % tp_size:
            raise ValueError(
                f"Deferred H3 projection width {width} must divide across {tp_size} ranks"
            )
        return shard_bounds(width, tp_size, rank)
    alignment = {QuantAlgo.FP8_BLOCK_SCALES: 128, QuantAlgo.NVFP4: 32}.get(quant_algo, 1)
    if width % alignment:
        raise ValueError(
            f"TP projection width {width} must be divisible by quantization alignment {alignment}"
        )
    start, end = shard_bounds(width // alignment, tp_size, rank)
    return start * alignment, end * alignment


class Linear(nn.Module):
    """H3 projection with rank-local parameters and a load-time resolved GEMM strategy."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        dtype: torch.dtype | None = None,
        mapping: Mapping | None = None,
        tensor_parallel_mode: str | None = None,
        quant_config: QuantConfig | None = None,
        reduce_output: bool = True,
        skip_create_weights_in_init: bool = False,
        force_dynamic_quantization: bool = False,
        allreduce_strategy=AllReduceStrategy.AUTO,
        override_tp_sharding: tuple[int, int] | dict[str, tuple[int, int]] | None = None,
        fused_weight_shard_indices_mapping: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        super().__init__()
        self.dtype = dtype
        self.mapping = mapping or Mapping()
        self.tp_size = self.mapping.tp_size
        self.tp_rank = self.mapping.tp_rank
        self.tp_mode = tensor_parallel_mode
        self.quant_config = quant_config
        self.has_bias = bias
        self.force_dynamic_quantization = force_dynamic_quantization
        self.fused_weight_shard_indices_mapping = fused_weight_shard_indices_mapping
        self.tp_sharding = override_tp_sharding
        if self.tp_mode not in (None, "column", "row"):
            raise ValueError(f"Invalid H3 projection TP mode {self.tp_mode}")
        if self.tp_sharding is None and self.tp_mode and self.tp_size > 1:
            width = in_features if self.tp_mode == "row" else out_features
            self.tp_sharding = projection_shard_bounds(
                width, self.tp_size, self.tp_rank, self.quant_algo, skip_create_weights_in_init
            )
        self.in_features = in_features
        self.out_features = out_features
        if self.tp_sharding is not None:
            ranges = (
                self.tp_sharding.values()
                if isinstance(self.tp_sharding, dict)
                else [self.tp_sharding]
            )
            local_width = sum(stop - start for start, stop in ranges)
            if self.tp_mode == "column":
                self.out_features = local_width
            if self.tp_mode == "row":
                self.in_features = local_width
        self.all_reduce = (
            TensorParallelSum(mapping=self.mapping, strategy=allreduce_strategy, dtype=dtype)
            if self.tp_mode == "row" and self.tp_size > 1 and reduce_output
            else None
        )
        # Set by the loader when the checkpoint carries a calibrated NVFP4 activation scale.
        self.has_static_input_scale = False
        self._strategy: H3LinearStrategy = build_linear_strategy(self)
        self._token_tp: TokenShardedTP | None = None
        self._weights_created = False
        self._weights_transformed = False
        if not skip_create_weights_in_init:
            self.create_weights()

    @property
    def strategy(self) -> H3LinearStrategy:
        return self._strategy

    @property
    def quant_algo(self) -> QuantAlgo | None:
        return self.quant_config.quant_algo if self.quant_config is not None else None

    @property
    def has_any_quant(self) -> bool:
        return self.quant_algo is not None

    @property
    def has_fp8_qdq(self) -> bool:
        return self.quant_algo == QuantAlgo.FP8

    @property
    def has_fp8_block_scales(self) -> bool:
        return self.quant_algo == QuantAlgo.FP8_BLOCK_SCALES

    @property
    def has_nvfp4(self) -> bool:
        return self.quant_algo == QuantAlgo.NVFP4

    @property
    def packed_sm100(self) -> bool:
        return self._strategy.packed_sm100

    def disable_quantization(self) -> None:
        if self.quant_config is None:
            return
        self.quant_config = QuantConfig(kv_cache_quant_algo=self.quant_config.kv_cache_quant_algo)
        self.has_static_input_scale = False
        self._strategy = build_linear_strategy(self)
        if self._weights_created:
            self._parameters.clear()
            self._weights_created = False
            self.create_weights()

    def create_weights(self) -> None:
        if self._weights_created:
            return
        self._strategy.create_weights(self)
        if self.has_bias:
            self.bias = nn.Parameter(
                torch.empty(self.out_features, dtype=self.dtype), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)
        self._weights_created = True
        self._weights_transformed = False

    def load_shard(self, tensor, *, name=None, device=None, span=1):
        if self.tp_size > 1 and self.tp_mode is not None:
            axis = int(self.tp_mode == "row")
            if tensor.ndim > axis and tensor.shape[axis] != 1:
                bounds = (
                    self.tp_sharding[name]
                    if isinstance(self.tp_sharding, dict)
                    else self.tp_sharding
                )
                start, end = bounds
                if start % span or end % span:
                    raise ValueError(
                        f"H3 {self.tp_mode} shard {bounds} splits a quantization block of {span}"
                    )
                tensor = tensor.narrow(axis, start // span, (end - start) // span)
        return tensor.to(device) if device is not None else tensor

    def load_checkpoint(self, name, weights, model_config=None):
        return load_projection(self, name, weights, model_config)

    @torch.no_grad()
    def post_load_weights(self) -> None:
        if self._weights_transformed:
            return
        self._strategy.post_load_weights(self)
        if self._token_tp is not None and self._ce_fp8_eligible:
            weight, scale = self.weight, self.weight_scale
            n, k = weight.shape
            scale_cols = (k // 128 + 3) // 4
            if (
                weight.dtype != torch.float8_e4m3fn
                or not weight.is_contiguous()
                or scale.dtype != torch.int32
                or tuple(scale.shape) != (n, scale_cols)
                or scale.stride() != (1, (n + 3) // 4 * 4)
            ):
                raise ValueError("H3 token-sharded CE needs packed SM100 FP8 projection weights.")
        self._weights_transformed = True

    @property
    def _ce_fp8_eligible(self) -> bool:
        return (
            self.has_fp8_block_scales
            and self.packed_sm100
            and self.dtype == torch.bfloat16
            and self.in_features > 0
            and self.in_features % 128 == 0
        )

    def set_token_tp(self, tp: TokenShardedTP) -> None:
        """Use the H3-owned token layout around this projection's existing GEMM strategy."""
        if self.tp_mode not in ("column", "row") or self.tp_size != tp.tp_size:
            raise ValueError("H3 token-sharded TP requires a projection in the same TP group.")
        self._token_tp = tp
        if self.tp_mode == "row":
            self.all_reduce = None
        if self._ce_fp8_eligible:
            if self.tp_mode == "column":
                tp.note_fp8_gather_operands(self.in_features)
            else:
                tp.note_fp8_row_operands(self.in_features, self.out_features)

    def output_allocation(self) -> tuple[int, list[int] | None]:
        if self.all_reduce is not None:
            return self.all_reduce.output_allocation()
        return int(BufferKind.DEFAULT), None

    @property
    def fp8_low_m_limit(self) -> int:
        return getattr(self._strategy, "fp8_low_m_limit", 0)

    def can_use_ce_reduce_scatter(self, x: torch.Tensor) -> bool:
        """Check the activation dtype and row count before choosing the SwiGLU output format."""
        tp = self._token_tp
        return tp is not None and token_sharded_fp8_gemm_reduce_scatter.can_use(
            tp,
            x,
            eligible=self._ce_fp8_eligible,
            low_m_limit=self.fp8_low_m_limit,
        )

    def forward(self, x: torch.Tensor | tuple) -> torch.Tensor:
        tp = self._token_tp
        if tp is not None and self.tp_mode == "column":
            if not isinstance(x, torch.Tensor):
                raise TypeError("H3 token-sharded column projections require tensor inputs.")
            plan = tp.plan
            if x.ndim not in (2, 3):
                raise ValueError("H3 token-sharded projections require 2D or 3D activations.")
            output_rows = (plan.seq_len,) if x.ndim == 2 else (plan.batch_size, plan.seq_len)
            if token_sharded_fp8_gather_gemm.can_use(
                tp,
                x,
                eligible=self._ce_fp8_eligible,
                low_m_limit=self.fp8_low_m_limit,
            ):
                y = token_sharded_fp8_gather_gemm(tp, x, self.weight, self.weight_scale, self.bias)
                return y.view(*output_rows, -1)
            gathered = tp.all_gather(x.reshape(plan.local_rows, -1))
            x = gathered.view(*output_rows, -1)
        bias = self.bias if self.tp_mode != "row" or self.tp_rank == 0 else None
        if tp is not None and self.tp_mode == "row":
            plan = tp.plan
            local_rows = (
                (plan.batch_size, plan.local_rows)
                if isinstance(x, torch.Tensor) and x.ndim == 3
                else (plan.local_rows,)
            )
            if isinstance(x, torch.Tensor) and self.can_use_ce_reduce_scatter(x):
                y = token_sharded_fp8_gemm_reduce_scatter(
                    tp, x, self.weight, self.weight_scale, self.bias
                )
            else:
                y = tp.reduce_scatter(self._strategy.forward(self, x, bias))
            return y.view(*local_rows, -1)
        y = self._strategy.forward(self, x, bias)
        if self.all_reduce is not None:
            y = self.all_reduce(y)
        return y

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Owner-local GEMM operands on a four-GPU tray.

Kept separate from ``kimi_k31_pro_mxfp4__sm_103__dep/ops/gemm/tray_weights.py`` because NVFP4 DEP
splits KDA verify-group exchange into ``kda_verify_group.py`` and uses MXFP8 tray-sharded weights.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

from tensorrt_llm._dlpack_utils import pack_strided_memory
from tensorrt_llm._torch.distributed.mnnvl_memory import TpMnnvlMemory
from tensorrt_llm._torch.modules.dwdp import vmm
from tensorrt_llm.mapping import Mapping

from ....ops.attention.dsa_prefill_share import disagg_role
from ....ops.gemm.bf16_linear import K31SituMLP, bf16_linear
from .kda_verify_group import GROUP_SIZE, KdaVerifyProjectionGroup, tray_process_group


def enabled(mapping: Mapping | None) -> bool:
    return (
        os.environ.get("TRTLLM_K31_NV_TRAY_TP4_FREE") == "1"
        and mapping is not None
        and mapping.enable_attention_dp
        and mapping.pp_size == mapping.cp_size == 1
        and mapping.tp_size % GROUP_SIZE == 0
        and mapping.gpus_per_node % GROUP_SIZE == 0
        and disagg_role() == "generation"
    )


def _tray_mapping(mapping: Mapping) -> Mapping:
    return Mapping(
        world_size=mapping.world_size,
        rank=mapping.rank,
        gpus_per_node=mapping.gpus_per_node,
        tp_size=GROUP_SIZE,
        pp_size=mapping.world_size // GROUP_SIZE,
    )


class _PackedTrayMemory(TpMnnvlMemory):
    """Reserve a compact virtual address range for the four rank segments."""

    @classmethod
    def new_mnnvl_memory_address(cls, mapping: Mapping, size: int) -> None:
        if cls.get_comm(mapping).Get_size() != GROUP_SIZE:
            raise ValueError("Kimi tray weights require four ranks on the local tray")
        cls.current_start_address = vmm.reserve_va(GROUP_SIZE * size, cls.allocation_granularity)
        cls.current_rank_stride = size
        cls.current_mem_offset = 0
        cls.current_address_comm_size = GROUP_SIZE


class TrayWeights:
    """Keep a peer-readable mapping of each owner's checkpoint shards."""

    def __init__(self, mapping: Mapping) -> None:
        self.group = tray_process_group(mapping)
        self.mapping = _tray_mapping(mapping)
        self.rank = self.mapping.tp_rank
        self.comm = _PackedTrayMemory.get_comm(self.mapping)
        self._allocations = []

    @classmethod
    def get(cls, mapping: Mapping, attrs: dict) -> TrayWeights:
        key = "kimi_k31_nvfp4_tray_weights"
        if key not in attrs:
            attrs[key] = cls(mapping)
        return attrs[key]

    def publish(self, local: torch.Tensor, shards: torch.Tensor | None = None) -> torch.Tensor:
        """Map four contiguous shards, starting each at its owner's physical page boundary."""
        if shards is None:
            page = _PackedTrayMemory.get_allocation_granularity(torch.cuda.current_device())
            shard_bytes = -(-local.nbytes // page) * page
            allocation = _PackedTrayMemory(self.mapping, shard_bytes)
            self._allocations.append(allocation)
            data = allocation.as_torch_strided_tensor(torch.uint8).view(local.dtype)
            shards = data[:, : local.numel()].unflatten(1, local.shape)
        if shards[self.rank].data_ptr() != local.data_ptr():
            shards[self.rank].copy_(local)
        return shards

    def ready(self) -> None:
        """Publish all load-stream writes before any peer starts inference."""
        torch.cuda.synchronize()
        self.comm.barrier()


class TrayDenseMLP(K31SituMLP):
    """Distribute complete BF16 dot products. The GEMM retains its original M, N and K.

    Each logical operand aliases four copies of the same local physical pages. Only the
    owned output channels carry checkpoint values. Each peer receives those channels
    for its own input rows. The activation and the order of accumulation stay local.
    """

    def prepare(self, tray: TrayWeights, hidden: int, inter: int) -> None:
        if self.gate_up_proj.weight.numel():
            return
        self._rank = tray.rank
        self._group = tray.group
        self._comm = tray.comm
        self._exchange = KdaVerifyProjectionGroup(
            tray.mapping,
            max(hidden, inter),
            max(2 * inter, hidden) // GROUP_SIZE,
            self.gate_up_proj.weight.device,
            max_rows=256,
            group=tray.group,
        )
        weight = self.gate_up_proj.weight
        gate_region, gate = self._operand(2 * inter, hidden, weight)
        down_region, down = self._operand(hidden, inter, weight)
        self._regions = (gate_region, down_region)
        self._gate, self._down = gate, down
        for linear, wide in ((self.gate_up_proj, gate), (self.down_proj, down)):
            owned = wide.chunk(GROUP_SIZE)[self._rank]
            linear.out_features, linear.in_features = owned.shape
            linear.weight.data = owned

    @staticmethod
    def _operand(rows: int, cols: int, like: torch.Tensor) -> tuple[vmm.VARegion, torch.Tensor]:
        device = like.device.index
        dtype = like.dtype
        local_rows = rows // GROUP_SIZE
        with vmm.VMMHandle(local_rows * cols * dtype.itemsize, device) as handle:
            region = vmm.VARegion(GROUP_SIZE * handle.size, device)
            for i in range(GROUP_SIZE):
                region.map(i * handle.size, handle.size, handle.handle)
            data = pack_strided_memory(region.va, region.size, region.size, 1, torch.uint8, device)
            data.view(-1)[: handle.size].zero_()
        wide = data.view(-1)[: rows * cols * dtype.itemsize].view(dtype).view(rows, cols)
        return region, wide

    def _project(
        self, x: torch.Tensor, wide: torch.Tensor, counts: list[int], planned: bool
    ) -> torch.Tensor:
        pitch = max(counts)
        columns = wide.shape[0] // GROUP_SIZE
        if not pitch:
            return x.new_empty((0, wide.shape[0]))
        if pitch <= self._exchange.max_rows:
            gathered, outputs = self._exchange.gather(x, counts, columns)
            parts = outputs[self._rank].view(GROUP_SIZE, pitch, columns)
        else:
            local = torch.nn.functional.pad(x, (0, 0, 0, pitch - x.shape[0])).contiguous()
            gathered = x.new_empty((GROUP_SIZE * pitch, x.shape[-1]))
            dist.all_gather_into_tensor(gathered, local, group=self._group)
            parts = x.new_empty((GROUP_SIZE, pitch, columns))
            outputs = None
        for peer, n in enumerate(counts):
            if n:
                inputs = gathered.narrow(0, peer * pitch, n)
                result = self._planned(inputs, wide) if planned else None
                if result is None:
                    result = bf16_linear(inputs, wide, False)
                parts[peer, :n].copy_(result.narrow(1, self._rank * columns, columns))
        if outputs is not None:
            return torch.cat(self._exchange.collect(counts, outputs), dim=-1)
        received = torch.empty_like(parts)
        dist.all_to_all_single(received, parts, group=self._group)
        return received[:, : x.shape[0]].transpose(0, 1).reshape(x.shape[0], wide.shape[0])

    def _run(self, x: torch.Tensor, planned: bool) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1])
        counts = self._comm.allgather(rows.shape[0])
        activated = self.activation(self._project(rows, self._gate, counts, planned))
        return self._project(activated, self._down, counts, planned).reshape(
            *x.shape[:-1], self._down.shape[0]
        )

    def low_m_forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        return self._run(x, planned=True)

    def forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        return self._run(x, planned=False)

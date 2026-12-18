# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MNNVL NVLink inbox all-gather for ``sparse_rs`` candidate packs.

Replaces the NCCL ``allgather(packed, mapping, dim=0)`` of ``[rows, k_local, 2]`` int32 candidate packs
with a double-buffered, epoch-tagged NVLink fabric gather on an independent ``MnnvlMemory`` workspace,
producing the exact same ``[world * rows, k_local, 2]`` int32 bytes in rank order.

Calls on a workspace must form one ordered CUDA execution chain with identical shapes and collective
order on every rank. Consumed inbox words are retired to zero before the next launch, so 32-bit epoch
tags may wrap without matching stale payloads.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._mnnvl_utils import MnnvlMemory
from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm.mapping import Mapping

_WORLD_SIZES = (4, 8)
_PROGRAMS = 128
_BLOCK = 64
_MAX_ROWS = 256
_MAX_K_LOCAL = 128
_PAYLOAD_WORD_BYTES = 8


@triton.jit
def _gather_packs_kernel(
    source,
    data,
    counters,
    output,
    DATA_STRIDE: tl.constexpr,
    SLOT_WORDS: tl.constexpr,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    ELEMENTS: tl.constexpr,
    PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    state = tl.load(counters + program)
    epoch = state.to(tl.uint32) + 1
    epoch = tl.where(epoch == 0, 1, epoch)
    slot_index = ((state >> 32) ^ 1) & 1
    slot = slot_index * WORLD * SLOT_WORDS
    offsets = program * BLOCK + tl.arange(0, BLOCK)
    num_tiles = tl.cdiv(ELEMENTS, PROGRAMS * BLOCK)

    for tile in range(num_tiles):
        index = offsets + tile * PROGRAMS * BLOCK
        mask = index < ELEMENTS
        bits = tl.load(source + index, mask, 0).to(tl.uint32, bitcast=True)
        tagged = (epoch.to(tl.uint64) << 32) | bits.to(tl.uint64)
        for peer in tl.static_range(WORLD):
            target = data + peer * DATA_STRIDE + slot + RANK * SLOT_WORDS + index
            tl.store(target, tagged, mask, cache_modifier=".wt")

    for tile in range(num_tiles):
        index = offsets + tile * PROGRAMS * BLOCK
        mask = index < ELEMENTS
        for peer in tl.static_range(WORLD):
            inbox = data + RANK * DATA_STRIDE + slot + peer * SLOT_WORDS + index
            tagged = tl.load(inbox, mask, 0, volatile=True).to(tl.uint64, bitcast=True)
            while tl.sum((mask & ((tagged >> 32) != epoch)).to(tl.int32), 0) != 0:
                tagged = tl.load(inbox, mask, 0, volatile=True).to(tl.uint64, bitcast=True)
            val = tagged.to(tl.uint32).to(tl.int32, bitcast=True)
            tl.store(output + peer * ELEMENTS + index, val, mask)
            tl.store(inbox, 0, mask, cache_modifier=".wt")

    tl.store(counters + program, (slot_index << 32) | epoch.to(tl.uint64))


class _SparseRsMnnvlMemory(MnnvlMemory):
    """Independent TP allocation for ``sparse_rs`` candidate pack gather."""

    force_fabric_handle = True

    @classmethod
    def comm_split_color_key(cls, mapping: Mapping) -> tuple[int, int]:
        return mapping.pp_rank * mapping.cp_size + mapping.cp_rank, mapping.tp_rank


class SparseRsMnnvlGather:
    """TP4/TP8 MNNVL inbox gather for ``[rows, k_local, 2]`` int32 candidate packs."""

    def __init__(
        self,
        mapping: Mapping,
        max_rows: int = _MAX_ROWS,
        max_k_local: int = _MAX_K_LOCAL,
        programs: int = _PROGRAMS,
    ) -> None:
        if (
            mapping.tp_size not in _WORLD_SIZES
            or mapping.enable_attention_dp
            or mapping.cp_size != 1
        ):
            raise ValueError("SparseRsMnnvlGather requires TP4 or TP8 without attention DP or CP")
        if not all(Distributed.get(mapping).tp_allgather(MnnvlMemory.supports_mnnvl())):
            raise ValueError("SparseRsMnnvlGather requires NVLink MNNVL on every TP rank")
        MnnvlMemory.initialize()
        self.mapping = mapping
        self.world = mapping.tp_size
        self.rank = mapping.tp_rank
        self.device = torch.cuda.current_device()
        self.max_rows = int(max_rows)
        self.max_k_local = int(max_k_local)
        self.programs = int(programs)
        self.slot_words = self.max_rows * self.max_k_local * 2
        self.data_owner = _SparseRsMnnvlMemory(
            mapping, 2 * self.world * self.slot_words * _PAYLOAD_WORD_BYTES
        )
        record = type(self.data_owner).allocated_map[self.data_owner.ptr]
        if record.comm_size != self.world or record.comm_rank != self.rank:
            raise RuntimeError("SparseRsMnnvlGather allocation does not match TP group")
        self.data = self.data_owner.as_torch_strided_tensor(torch.int64)
        self.data[self.rank].zero_()
        self.counters = torch.zeros(self.programs, dtype=torch.uint64, device="cuda")
        torch.cuda.synchronize()
        Distributed.get(mapping).tp_allgather(True)

    def supports(self, packed: torch.Tensor) -> bool:
        return (
            packed.is_cuda
            and packed.device.index == self.device
            and packed.dtype == torch.int32
            and packed.dim() == 3
            and packed.shape[2] == 2
            and packed.is_contiguous()
            and 1 <= packed.shape[0] <= self.max_rows
            and 1 <= packed.shape[1] <= self.max_k_local
        )

    def gather(self, packed: torch.Tensor) -> torch.Tensor:
        """All-gather ``[rows, k_local, 2]`` int32 into ``[world * rows, k_local, 2]`` int32."""
        rows, k_local, _ = packed.shape
        elements = rows * k_local * 2
        output = torch.empty(
            (self.world * rows, k_local, 2), dtype=torch.int32, device=packed.device
        )
        _gather_packs_kernel[(self.programs,)](
            packed.view(-1),
            self.data,
            self.counters,
            output.view(-1),
            self.data.stride(0),
            self.slot_words,
            self.rank,
            self.world,
            elements,
            self.programs,
            _BLOCK,
            num_warps=1,
        )
        return output

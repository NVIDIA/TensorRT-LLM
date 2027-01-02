# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tray-local projection and BF16 row exchange for SM103 DEP generation."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from tensorrt_llm._dlpack_utils import pack_strided_memory
from tensorrt_llm._torch.distributed.initialization import ensure_cutedsl_torch_distributed
from tensorrt_llm._torch.distributed.pg_utils import new_process_group
from tensorrt_llm._torch.modules.dwdp import vmm
from tensorrt_llm._utils import mpi_comm
from tensorrt_llm.mapping import Mapping

from ....kernels.gemm.low_m_gemm import LowMPlan, encode_choice, launch, plan_choice
from ....ops.attention.dsa_prefill_share import disagg_role
from ....ops.gemm.bf16_linear import K31SituMLP
from ....ops.gemm.low_m_linear import k31_low_m_linear

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata

GROUP_SIZE = 4
MAX_ROWS = 256
_GATHER_BLOCKS = 32
_WIDE_GATHER_BLOCKS = 128


# (Full N, K) and generation row counts where cuBLAS preserves its K reduction when
# four equal batches are concatenated and N is narrowed to the owned quarter.
_BATCHED_CUBLAS_ROWS = {
    (49152, 7168): (48, 64, 96, 128, 192, 256),
    (7168, 12288): (128, 192, 256),
    (67584, 7168): (12, 96, 128, 192, 256),
    (7168, 33792): (256,),
}
# Additional equal-batch KDA shapes for five drafts and 17–31 requests per rank.
_KDA_VERIFY_MM_ROWS = {(49152, 7168): range(102, 192, 6), (7168, 12288): range(114, 192, 6)}


def tray_process_group(mapping: Mapping) -> dist.ProcessGroup:
    ensure_cutedsl_torch_distributed(mapping.world_size)
    begin = mapping.tp_rank // GROUP_SIZE * GROUP_SIZE
    ranks = mapping.tp_group[begin : begin + GROUP_SIZE]
    return cast(
        dist.ProcessGroup,
        new_process_group(ranks=ranks, backend="nccl", use_local_synchronization=True),
    )


class TrayExchange:
    """Each GPU produces its output channels for the four ranks' rows.

    The input barrier also retires the previous layer's reads of the projected rows.
    The output barrier publishes this layer's projections and retires its input reads.
    Both barriers and the recurrent consumer are ordered on the calling stream.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        input_width: int,
        shard_width: int,
        device: torch.device,
    ) -> None:
        self.rank = dist.get_rank(group)
        input_size = GROUP_SIZE * MAX_ROWS * input_width
        # Four ready words per input block and four for the output barrier.
        flag_words = (_WIDE_GATHER_BLOCKS + 1) * GROUP_SIZE
        storage = symm_mem.empty(input_size + 2 * flag_words, dtype=torch.bfloat16, device=device)
        self.gathered = storage[:input_size]
        storage[input_size:].view(torch.int32).zero_()
        self.output = symm_mem.empty(
            (GROUP_SIZE * MAX_ROWS, shard_width), dtype=torch.bfloat16, device=device
        )
        self.input_handle = symm_mem.rendezvous(storage, group=group)
        self.output_handle = symm_mem.rendezvous(self.output, group=group)
        self.input_ptrs = tuple(self.input_handle.buffer_ptrs)
        self.input_flags = tuple(p + input_size * storage.element_size() for p in self.input_ptrs)
        self.output_flags = tuple(
            p + _WIDE_GATHER_BLOCKS * GROUP_SIZE * 4 for p in self.input_flags
        )
        self.outputs = [
            self.output_handle.get_buffer(peer, self.output.shape, self.output.dtype)
            for peer in range(GROUP_SIZE)
        ]
        torch.cuda.current_stream(device).synchronize()
        dist.barrier(group=group)

    def gather(
        self, x: torch.Tensor, pitch: int, columns: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Broadcast local BF16 rows. Both GEMM operands and its output reside on this GPU."""
        from ....kernels.comm.kda_verify_exchange import exchange

        x = x.contiguous()
        if x.data_ptr() % 16:
            x = x.clone()
        width = x.shape[1]
        exchange(
            x,
            self.input_ptrs,
            self.input_flags,
            self.rank,
            _WIDE_GATHER_BLOCKS if pitch >= 48 else _GATHER_BLOCKS,
            broadcast=True,
            slot_vectors=pitch * width // 8,
        )
        total = GROUP_SIZE * pitch
        inputs = self.gathered[: total * width].view(total, width)
        parts = self.output.view(-1)[: total * columns].view(GROUP_SIZE, pitch, columns)
        return inputs, parts

    def collect(self, rows: int, pitch: int) -> torch.Tensor:
        from ....kernels.comm.kda_verify_exchange import exchange

        exchange(self.gathered, self.input_ptrs, self.output_flags, self.rank, 1, broadcast=False)
        begin = self.rank * pitch
        return torch.cat([peer[begin : begin + rows] for peer in self.outputs], dim=1)


def enabled(mapping: Mapping | None) -> bool:
    return (
        os.environ.get("TRTLLM_K31_TRAY_TP4_FREE") == "1"
        and mapping is not None
        and mapping.enable_attention_dp
        and mapping.pp_size == mapping.cp_size == 1
        and mapping.tp_size % GROUP_SIZE == mapping.gpus_per_node % GROUP_SIZE == 0
        and disagg_role() == "generation"
    )


class TrayWeights:
    """Exchange activations only. The GEMM reads HBM on its own GPU."""

    def __init__(self, mapping: Mapping, *, online_eplb: bool = False) -> None:
        self.high_batch_kda = not online_eplb and mapping.tp_size != 32
        self.group = tray_process_group(mapping)
        self.rank = dist.get_rank(self.group)
        self.comm = mpi_comm().Split(mapping.rank // GROUP_SIZE, self.rank)
        self.exchanges: dict[tuple[int, int], TrayExchange] = {}
        self._step_rows: list[tuple[int, int, int]] | None = None

    @classmethod
    def get(cls, mapping: Mapping, attrs: dict, *, online_eplb: bool = False) -> TrayWeights:
        key = "kimi_k31_mxfp4_tray_weights"
        if key not in attrs:
            attrs[key] = cls(mapping, online_eplb=online_eplb)
        return attrs[key]

    def exchange(self, inputs: int, outputs: int, device: torch.device) -> TrayExchange:
        shape = (inputs, outputs // GROUP_SIZE)
        if shape not in self.exchanges:
            self.exchanges[shape] = TrayExchange(self.group, *shape, device)
        return self.exchanges[shape]

    @contextmanager
    def step(self, metadata: AttentionMetadata, padded: int) -> Iterator[None]:
        """Exchange actual and padded row counts once for all layers in the text forward."""
        ctx = metadata.num_ctx_tokens
        self._step_rows = self.comm.allgather((ctx, metadata.num_tokens - ctx, padded))
        try:
            yield
        finally:
            self._step_rows = None

    def phase_counts(self, metadata: AttentionMetadata) -> list[tuple[int, int]]:
        if self._step_rows is not None:
            return [(ctx, gen) for ctx, gen, _ in self._step_rows]
        ctx = metadata.num_ctx_tokens
        return self.comm.allgather((ctx, metadata.num_tokens - ctx))

    def padded_counts(self, padded: int) -> list[int]:
        if self._step_rows is not None:
            return [rows[2] for rows in self._step_rows]
        return self.comm.allgather(padded)


class TrayProjection:
    """A row shard with the replicated GEMM's virtual shape and accumulation order."""

    def __init__(self, tray: TrayWeights, rows: int, cols: int, like: torch.Tensor) -> None:
        self.tray = tray
        if rows % (8 * GROUP_SIZE) or cols % 8 or like.dtype != torch.bfloat16:
            raise ValueError("Tray BF16 shards must contain whole 16-byte vectors in every row")
        self.exchange = tray.exchange(cols, rows, like.device)
        shard_bytes = rows // GROUP_SIZE * cols * like.element_size()
        device = like.device.index
        with vmm.VMMHandle(shard_bytes, device) as handle:
            self.region = vmm.VARegion(GROUP_SIZE * handle.size, device)
            for i in range(GROUP_SIZE):
                self.region.map(i * handle.size, handle.size, handle.handle)
            data = pack_strided_memory(
                self.region.va, self.region.size, self.region.size, 1, torch.uint8, device
            ).view(-1)
            data[: handle.size].zero_()
        self.wide = data[: rows * cols * like.element_size()].view(like.dtype).view(rows, cols)
        self.owned = self.wide.chunk(GROUP_SIZE)[tray.rank]

    def project(
        self,
        x: torch.Tensor,
        plan: LowMPlan | None,
        counts: Sequence[int] | None = None,
        *,
        gate_shape: torch.Size | None = None,
    ) -> torch.Tensor:
        if counts is None:
            counts = self.tray.padded_counts(x.shape[0])
        pitch = max(counts)
        if not pitch:
            return x.new_empty((0, self.wide.shape[0]))
        columns = self.owned.shape[0]
        if pitch <= MAX_ROWS:
            inputs, parts = self.exchange.gather(x, pitch, columns)
        else:
            local = torch.nn.functional.pad(x, (0, 0, 0, pitch - x.shape[0])).contiguous()
            inputs = x.new_empty((GROUP_SIZE * pitch, x.shape[1]))
            dist.all_gather_into_tensor(inputs, local, group=self.tray.group)
            parts = x.new_empty((GROUP_SIZE, pitch, columns))
        self._multiply(inputs, parts, counts, plan, gate_shape)
        if pitch <= MAX_ROWS:
            return self.exchange.collect(x.shape[0], pitch)
        received = torch.empty_like(parts)
        dist.all_to_all_single(received, parts, group=self.tray.group)
        return received[:, : x.shape[0]].transpose(0, 1).reshape(x.shape[0], self.wide.shape[0])

    def _multiply(
        self,
        inputs: torch.Tensor,
        parts: torch.Tensor,
        counts: Sequence[int],
        plan: LowMPlan | None,
        gate_shape: torch.Size | None,
    ) -> None:
        pitch, columns = parts.shape[1:]
        dest = parts.view(-1, columns)
        uniform = all(n == pitch for n in counts)
        shape = self.wide.shape
        if uniform:
            if gate_shape is not None and plan_choice(plan, pitch, *gate_shape) is None:
                plan = None
            choice = plan_choice(plan, pitch, *shape)
            if (
                shape == (7168, 33792)
                and pitch in (12, 24, 48, 64, 96, 128, 192)
                and choice is None
            ):
                # The dense down GEMM sums four FP32 partials of 66 K tiles each.
                choice = ("tgvchunk", 64, 6, 66, 132, 198)
            if shape == (7168, 12288) and choice is None:
                if self.tray.high_batch_kda and pitch in (96, 102, 108):
                    # A strided batch retains the replicated o_proj's single FP32 accumulator.
                    torch.bmm(
                        inputs.view(GROUP_SIZE, pitch, -1),
                        self.owned.T.expand(GROUP_SIZE, -1, -1),
                        out=parts,
                    )
                    return
                if pitch == 96:
                    choice = ("tgvchunk", 64, 6)
            if choice and choice[0] in ("tgv", "tgvchunk", "tgvchunkm"):
                # These tactics retain the original K partitions across any number of token tiles.
                launch(*encode_choice(choice), inputs, self.owned, dest, True)
                return
            if choice is None and (
                pitch in _BATCHED_CUBLAS_ROWS.get(tuple(shape), ())
                or (self.tray.high_batch_kda and pitch in _KDA_VERIFY_MM_ROWS.get(tuple(shape), ()))
            ):
                torch.mm(inputs, self.owned.T, out=dest)
                return

        for peer, count in enumerate(counts):
            if count:
                owner_plan = plan
                if gate_shape is not None and plan_choice(plan, count, *gate_shape) is None:
                    owner_plan = None
                operand = inputs.narrow(0, peer * pitch, count)
                result = k31_low_m_linear(operand, self.wide, owner_plan, True)
                parts[peer, :count].copy_(result.narrow(1, self.tray.rank * columns, columns))


class TrayDenseMLP(K31SituMLP):
    """All K channels of the gate, up and down dot products stay on their owner."""

    def prepare(self, tray: TrayWeights, hidden: int, inter: int) -> None:
        if hasattr(self, "_gate"):
            return
        self._gate = TrayProjection(tray, 2 * inter, hidden, self.gate_up_proj.weight)
        self._down = TrayProjection(tray, hidden, inter, self.down_proj.weight)
        for linear, operand in ((self.gate_up_proj, self._gate), (self.down_proj, self._down)):
            linear.weight.data = operand.owned
            linear.out_features, linear.in_features = operand.owned.shape

    def _run(self, x: torch.Tensor, planned: bool) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1])
        counts = self._gate.tray.padded_counts(rows.shape[0])
        plan = self._k31_low_m_plan if planned else None
        activated = self.activation(self._gate.project(rows, plan, counts))
        # The replicated MLP uses its planned down projection only when gate/up was planned.
        return self._down.project(
            activated, plan, counts, gate_shape=self._gate.wide.shape
        ).reshape(*x.shape[:-1], self._down.wide.shape[0])

    def low_m_forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        return self._run(x, True)

    def forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        return self._run(x, False)

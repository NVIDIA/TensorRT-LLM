# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-time agreement and per-ModelCore buffers for SM107 TP4 decode ISS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from tensorrt_llm._torch.distributed.ops import (
    _get_mnnvl_workspace_comm,
    _make_mnnvl_mcast_buffer,
    _mnnvl_device_index,
    _mnnvl_workspace_all_succeeded,
    use_mnnvl_fabric_handle,
)
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_fp8_paged_mqa_logits import (  # noqa: E501
    cute_dsl_fp8_paged_mqa_logits,
)
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ._hist_topk import DG_SCHEDULE_BLOCK_KV, load_dsa_native_ops, shard_capacity
from .tp4_iss import (
    BYPASS,
    LOCAL_BND_WORDS,
    MAX_BATCH,
    MAX_LENGTH,
    MAX_LOCAL_BYPASS,
    MAX_ROWS,
    SHARD_ALIGN,
    STATE_WORDS,
    TOPK,
    WORKSPACE_WORDS,
    tp4_iss_prepare,
    tp4_iss_select,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
        DSAtrtllmAttentionMetadata,
    )

# The scorer schedules pairs of 128-key tiles and needs up to three extra causal columns.
_CAPACITY = ((shard_capacity(MAX_LENGTH, 4) + 3 + 255) // 256) * 256


def supports_mapping(mapping: Mapping) -> bool:
    return (
        mapping.world_size == mapping.tp_size == mapping.moe_tp_size == 4
        and mapping.attn_tp_size == 4
        and mapping.attn_cp_size == 1
        and mapping.moe_ep_size == mapping.pp_size == 1
        and not mapping.is_multi_node()
        and not mapping.has_cp()
        and not mapping.enable_attention_dp
        and list(mapping.tp_group) == list(range(4))
    )


def supports_step(step: dict, rows: int, bypass: int = BYPASS) -> bool:
    """Only host shape and layout facts shared by the TP group may select the protocol."""
    batch = step["num_seqs"]
    return (
        1 <= batch <= MAX_BATCH
        and rows in (batch, 4 * batch)
        and not step["num_contexts"]
        and not step["skip_gen"]
        and step["uniform_decode"]
        and step["sparse_offload_state"] is None
        and bypass < step["max_seq_len"] <= MAX_LENGTH
        and step["tokens_per_block"] in (32, 64)
    )


def _unanimous(ready: bool, error: Exception | None = None, bypass: int = BYPASS) -> bool:
    vote = torch.tensor(
        [-1 if error else int(ready), bypass, -bypass], dtype=torch.int32, device="cuda"
    )
    dist.all_reduce(vote, op=dist.ReduceOp.MIN)
    decision, low_bypass, neg_high_bypass = vote.tolist()
    if decision < 0:
        raise RuntimeError("TP4 ISS native preflight failed on a group member") from error
    return bool(decision and low_bypass == -neg_high_bypass)


def _free_split_comm(comm: Any, owned: bool) -> None:
    if owned and comm is not None and not mpi_disabled():
        comm.Free()


@dataclass(frozen=True)
class Tp4IssWorkspace:
    """One private allocation for the lifetime of the model and its serialized graphs."""

    handle: object
    comm: object
    rank: int
    buffer: torch.Tensor
    state: torch.Tensor
    local_bnd: torch.Tensor
    contexts: torch.Tensor
    pages: torch.Tensor
    schedule: torch.Tensor
    bypass: int = BYPASS
    owns_comm: bool = False
    closed: bool = False

    def close(self) -> None:
        """Release multicast handle before freeing any owned split MPI communicator."""
        if self.closed:
            return
        object.__setattr__(self, "closed", True)
        # McastDeviceMemory holds a non-owning reference to the Fortran MPI_Comm; drop
        # the unicast buffer and handle before freeing the communicator.
        object.__setattr__(self, "buffer", None)
        object.__setattr__(self, "handle", None)
        comm = self.comm
        owns = self.owns_comm
        object.__setattr__(self, "comm", None)
        object.__setattr__(self, "owns_comm", False)
        _free_split_comm(comm, owns)

    def _require_open(self) -> None:
        if self.closed or self.handle is None or self.buffer is None:
            raise RuntimeError("TP4 ISS workspace is closed")

    def accepts_layout(self, md: DSAtrtllmAttentionMetadata, layers: list[int]) -> bool:
        """Converge once per engine cache manager, outside capture."""
        self._require_open()
        error: Exception | None = None
        valid = False
        size = 0
        length = 0
        try:
            pages = md.indexer_k_cache_block_offsets
            size = int(md.tokens_per_block)
            length = int(md.max_seq_len)
            valid = (
                size in (32, 64)
                and self.bypass < length <= MAX_LENGTH
                and pages.device == self.buffer.device
                and pages.ndim == 2
                and pages.dtype == torch.int32
                and pages.stride(1) == 1
                and pages.size(1) * size >= length
                and md.kv_lens_cuda_runtime.ndim == 1
                and md.kv_lens_cuda_runtime.dtype == torch.int32
                and md.kv_lens_cuda_runtime.is_contiguous()
                and md.kv_lens_cuda_runtime.device == self.buffer.device
            )
            for layer in layers:
                pool = md.kv_cache_manager.get_indexer_k_cache_buffers(layer)
                valid = (
                    valid
                    and pool.device == self.buffer.device
                    and pool.dtype == torch.uint8
                    and pool.shape[1:] == (size, 1, 132)
                    and pool.stride(1) == 132
                    and pool.stride(-1) == 1
                )
        except Exception as exc:
            error = exc
        if not _mnnvl_workspace_all_succeeded(self.comm, error is None):
            raise RuntimeError("TP4 ISS layout inspection failed on at least one rank") from error
        vote = torch.tensor(
            [int(valid), size, -size, length, -length], dtype=torch.int32, device=self.buffer.device
        )
        dist.all_reduce(vote, op=dist.ReduceOp.MIN)
        ok, low, neg_high, shortest, neg_longest = vote.tolist()
        return bool(ok and low == -neg_high and shortest == -neg_longest)

    def prepare(
        self, lengths: torch.Tensor, pages: torch.Tensor, next_n: int, page_size: int
    ) -> dict:
        self._require_open()
        batch = lengths.numel()
        contexts = self.contexts[:batch]
        table = self.pages[: batch * (_CAPACITY // page_size)].view(batch, -1)
        tp4_iss_prepare(lengths, pages, contexts, table, self.rank, next_n, page_size, self.bypass)
        self.schedule.copy_(
            get_paged_mqa_logits_metadata(
                contexts.view(batch, 1), DG_SCHEDULE_BLOCK_KV, self.schedule.size(0) - 1
            ),
            non_blocking=True,
        )
        return dict(
            shard_ctx=contexts,
            shard_block_table=table,
            schedule=self.schedule,
            capacity=_CAPACITY,
        )

    def warmup(self, page_size: int) -> None:
        """Exercise schedules, both scorer variants, both cluster widths, and live multicast."""
        self._require_open()
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("TP4 ISS warmup requires an eager step")
        device = self.buffer.device
        lengths = torch.ones(MAX_BATCH, dtype=torch.int32, device=device)
        pages = torch.zeros((MAX_BATCH, 1), dtype=torch.int32, device=device)
        pool = torch.zeros((1, page_size, 1, 132), dtype=torch.uint8, device=device)
        for b in range(1, MAX_BATCH + 1):
            self.prepare(lengths[:b], pages[:b], 1, page_size)
        for n in (1, 4):
            meta = self.prepare(lengths, pages, n, page_size)
            logits = cute_dsl_fp8_paged_mqa_logits(
                torch.zeros((MAX_BATCH, n, 32, 128), dtype=torch.float8_e4m3fn, device=device),
                pool,
                torch.zeros((MAX_BATCH * n, 32), dtype=torch.float32, device=device),
                meta["shard_ctx"],
                meta["shard_block_table"],
                self.schedule,
                _CAPACITY,
            )
            out = torch.empty((MAX_BATCH * n, TOPK), dtype=torch.int32, device=device)
            tp4_iss_select(
                logits,
                lengths,
                out,
                self.buffer,
                self.state,
                self.local_bnd,
                self.rank,
                n,
                self.bypass,
            )
        # Exercise one real L = bypass + 1 multicast exchange on both C=8 (rows=1) and
        # C=4 (rows=9) cluster variants outside capture so dynamic SMEM opt-in attributes,
        # NVLS multicast publication, and cross-rank polling are verified before capture.
        exchange_len = self.bypass + 1
        exchange_cols = -(-exchange_len // page_size)
        for warm_batch in (1, 9):
            exchange_lengths = torch.full(
                (warm_batch,), exchange_len, dtype=torch.int32, device=device
            )
            exchange_pages = torch.zeros(
                (warm_batch, exchange_cols), dtype=torch.int32, device=device
            )
            meta = self.prepare(exchange_lengths, exchange_pages, 1, page_size)
            logits = cute_dsl_fp8_paged_mqa_logits(
                torch.zeros((warm_batch, 1, 32, 128), dtype=torch.float8_e4m3fn, device=device),
                pool,
                torch.zeros((warm_batch, 32), dtype=torch.float32, device=device),
                meta["shard_ctx"],
                meta["shard_block_table"],
                self.schedule,
                _CAPACITY,
            )
            out = torch.empty((warm_batch, TOPK), dtype=torch.int32, device=device)
            tp4_iss_select(
                logits,
                exchange_lengths,
                out,
                self.buffer,
                self.state,
                self.local_bnd,
                self.rank,
                1,
                self.bypass,
            )
        torch.cuda.current_stream(device).synchronize()
        if int(self.state[0].item()) != 0:
            raise RuntimeError(f"TP4 ISS warmup reported device error {int(self.state[0].item())}")

    def converge_warmup(self, page_size: int) -> None:
        """Run warmup on every rank and converge any rank-local failure across the TP group."""
        self._require_open()
        error: Exception | None = None
        try:
            self.warmup(page_size)
        except Exception as exc:
            error = exc
        if not _mnnvl_workspace_all_succeeded(self.comm, error is None):
            raise RuntimeError("TP4 ISS warmup failed on at least one rank") from error


def build_tp4_iss(
    mapping: Mapping,
    *,
    multicast_available: bool,
    comm: Any = None,
    bypass: int = BYPASS,
) -> Tp4IssWorkspace | None:
    """Vote on the existing Lamport world before entering any workspace collective.

    The engine has already established that WORLD is this TP group. Every rank votes before
    entering multicast workspace allocation so an unsupported device or build declines cleanly.
    """
    if not dist.is_initialized() or dist.get_world_size() != 4:
        return None
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("TP4 ISS setup must precede graph capture")
    rank = mapping.tp_rank
    device = torch.device("cuda", torch.cuda.current_device())
    valid_bypass = TOPK <= bypass <= MAX_LOCAL_BYPASS and bypass % SHARD_ALIGN == 0
    ready = (
        valid_bypass
        and supports_mapping(mapping)
        and rank == dist.get_rank()
        and multicast_available
        and device.index == _mnnvl_device_index(mapping)
        and torch.cuda.get_device_capability(device) == (10, 7)
    )
    resident = 0
    error: Exception | None = None
    if ready:
        try:
            ops = load_dsa_native_ops()
            probe = torch.empty(0, device=device, dtype=torch.int32)
            resident = ops.ml4_tp4_iss_capacity(probe, rank)
        except NoTarget:
            ready = False
        except Exception as exc:
            error = exc
    if not _unanimous(ready and resident >= MAX_ROWS, error, bypass=max(bypass, 0)):
        logger.warning(
            f"TP4 ISS declined by group, rank={rank}, resident_rows={resident}, bypass={bypass}"
        )
        return None

    owns_comm = comm is None
    if comm is None:
        comm = _get_mnnvl_workspace_comm(mapping)
    if mpi_disabled():
        size, member = comm.size(), comm.rank()
    else:
        size, member = comm.Get_size(), comm.Get_rank()
    if not _mnnvl_workspace_all_succeeded(comm, size == 4 and member == rank):
        _free_split_comm(comm, owns_comm)
        logger.warning(
            f"TP4 ISS declined by communicator check, rank={rank}, size={size}, member={member}"
        )
        return None

    # Honor the shared MNNVL handle policy and converge every setup exception across the TP group.
    use_fabric = use_mnnvl_fabric_handle(mapping)
    handle: Any = None
    buffer: Any = None
    workspace: Tp4IssWorkspace | None = None
    setup_error: Exception | None = None
    capacity_ok = False
    sms = 0
    try:
        handle = _make_mnnvl_mcast_buffer(
            comm, WORKSPACE_WORDS * 4, mapping, use_fabric_handle=use_fabric
        )
        buffer = handle.get_uc_buffer(rank, (WORKSPACE_WORDS,), torch.int32, 0)
        # Lamport sentinel is 0xFFFFFFFF (-1 in int32); clearPrevious restores -1 after each round.
        buffer.fill_(-1)
        state = torch.zeros(STATE_WORDS, device=device, dtype=torch.int32)
        local_bnd = torch.empty(LOCAL_BND_WORDS, device=device, dtype=torch.int32)
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        workspace = Tp4IssWorkspace(
            handle,
            comm,
            rank,
            buffer,
            state,
            local_bnd,
            torch.empty(MAX_BATCH, device=device, dtype=torch.int32),
            torch.empty(MAX_BATCH * (_CAPACITY // 32), device=device, dtype=torch.int32),
            torch.empty((sms + 1, 2), device=device, dtype=torch.int32),
            bypass=bypass,
            owns_comm=owns_comm,
        )
        torch.cuda.synchronize(device)
        capacity_ok = load_dsa_native_ops().ml4_tp4_iss_capacity(buffer, rank) >= MAX_ROWS
    except Exception as exc:
        setup_error = exc

    if not _mnnvl_workspace_all_succeeded(comm, setup_error is None):
        # Drop local references to buffer/handle before freeing the split communicator so
        # McastDeviceMemory never outlives its non-owning MPI_Comm wrapper.
        buffer = None
        handle = None
        if workspace is not None:
            workspace.close()
        else:
            _free_split_comm(comm, owns_comm)
        raise RuntimeError(
            "TP4 ISS multicast workspace construction failed on at least one rank"
        ) from setup_error
    if not _mnnvl_workspace_all_succeeded(comm, capacity_ok):
        assert workspace is not None
        buffer = None
        handle = None
        workspace.close()
        logger.warning(f"TP4 ISS declined after workspace capacity check, rank={rank}")
        return None

    assert workspace is not None
    logger.info(
        f"SM107 TP4 ISS workspace ready rank={rank}, sms={sms}, resident_rows={resident}, "
        f"use_fabric_handle={use_fabric}, bypass={bypass}, columns={_CAPACITY}, "
        f"workspace_mb={WORKSPACE_WORDS * 4 / (1024 * 1024):.1f}"
    )
    return workspace

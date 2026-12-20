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
"""Exercise DKV admission and live peer reads with two real MPI ranks."""

import pickle
import sys
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from functools import cache
from unittest.mock import patch

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor

from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.pyexecutor.kv_cache.dkv import PeerRegion
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import (
    LlmRequest,
    LlmRequestState,
    LlmRequestType,
    SamplingConfig,
)
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.conversation_params import ConversationParams
from tensorrt_llm.llmapi.llm_args import (
    CapacitySchedulerPolicy,
    ContextChunkingPolicy,
    KvCacheConfig,
)
from tensorrt_llm.mapping import CpType, Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    DataRole,
    KVCacheManager,
    LayerId,
    TokenId,
    _KVCache,
)

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

RANKS = 2
PAGE_TOKENS = 32
BLOCK = PAGE_TOKENS * RANKS
ROW = 576  # FP8 MLA latent bytes per token
PAGE_BYTES = PAGE_TOKENS * ROW
TOKEN_BUDGET = 128

pytestmark = [
    pytest.mark.skipif(torch.cuda.device_count() < RANKS, reason="needs two GPUs"),
    pytest.mark.parametrize("mpi_pool_executor", [RANKS], indirect=True),
    pytest.mark.timeout(120, method="thread"),
]


def _commit(manager: KVCacheManager, tokens: list[int]) -> None:
    with closing(manager.create_kv_cache()) as cache:
        assert cache.resume(torch.cuda.current_stream().cuda_stream)
        cache.capacity = len(tokens)
        cache.commit([TokenId(t) for t in tokens])


def _request(rid: int, tokens: list[int]) -> LlmRequest:
    req = LlmRequest(
        request_id=rid,
        max_new_tokens=1,
        input_tokens=tokens,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
    )
    req.py_conversation_params = ConversationParams(conversation_id=f"c{rid}")
    return req


def _schedule(mapping: Mapping) -> None:
    manager = KVCacheManagerV2(
        kv_cache_config=KvCacheConfig(
            max_tokens=4096, host_cache_size=0, enable_block_reuse=True, enable_partial_reuse=True
        ),
        kv_cache_type=CacheType.SELF,
        num_layers=1,
        num_kv_heads=1,
        head_dim=64,
        tokens_per_block=PAGE_TOKENS,
        max_seq_len=512,
        max_batch_size=3,
        mapping=mapping,
        vocab_size=32000,
        enable_dkv=True,
        is_disagg=mapping.has_cp_ulysses(),
    )
    try:
        dkv = manager.dkv
        assert dkv is not None and dkv.tokens_per_block == PAGE_TOKENS
        assert dkv.all_gather(dkv.rank) == list(range(RANKS))
        prefix = list(range(100))
        _commit(manager.impl, prefix)
        # With a single child every rank can reuse a partial last block.
        probe = _request(0, prefix + [101, 102])
        assert manager.prepare_context(probe)
        assert probe.context_current_position == len(prefix)
        manager.free_resources(probe)

        # The radix lookup skips partial matches at a fanout of 32.
        for i in range(31):
            _commit(manager.impl, prefix[:BLOCK] + [1000 + i] * BLOCK)

        scheduler = KVCacheV2Scheduler(
            max_batch_size=3,
            max_num_tokens=TOKEN_BUDGET,
            kv_cache_manager=manager,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, PAGE_TOKENS),
            enable_recompute_pause=False,
        )
        # The first request fills one iteration. The others contribute the same
        # first block and must both start before either can reuse the other's work.
        active = [
            _request(1, prefix + [777] * 92),
            _request(2, [888] * 96),
            _request(3, [888] * BLOCK + [999] * 26),
        ]
        positions = {1: BLOCK, 2: 0, 3: 0}
        while active:
            contexts = scheduler.schedule_request(active, set()).context_requests
            decisions = [
                (r.py_request_id, r.context_current_position, r.context_chunk_size)
                for r in contexts
            ]
            assert dkv.all_gather(decisions) == [decisions] * RANKS
            uncached_starts = {rid for rid, start, _ in decisions if start == 0}
            if uncached_starts:
                assert uncached_starts == {2, 3}
            assert 0 < sum(size for _, _, size in decisions) <= TOKEN_BUDGET
            batch = ScheduledRequests()
            for req in contexts:
                rid = req.py_request_id
                assert req.context_current_position == positions[rid]
                assert 0 < req.context_chunk_size <= req.context_remaining_length
                positions[rid] += req.context_chunk_size
                batch.append_context_request(req)
            manager.prepare_resources(batch)
            for req in contexts:
                req.move_to_next_context_chunk()
            manager.update_context_resources(batch)
            for req in contexts:
                if req.context_remaining_length == 0:
                    req.state = LlmRequestState.DISAGG_CONTEXT_COMPLETE
                    manager.free_resources(req)
                    active.remove(req)
        assert positions == {1: 192, 2: 96, 3: 90}

        # A prefix on only one rank must never reach a shared forward.
        divergent = [1234] * BLOCK
        if mapping.rank == 0:
            _commit(manager.impl, divergent)
        with pytest.raises(RuntimeError, match="DKV ranks disagree"):
            scheduler.schedule_request([_request(4, divergent + [56])], set())
    finally:
        manager.shutdown()


@contextmanager
def _mapped_pool(
    mapping: Mapping, *, host: bool, verify: bool = True
) -> Iterator[tuple[KVCacheManager, PeerRegion, torch.Tensor]]:
    # Two GPU chunks exercise the mapping stride. A single chunk suffices for eviction.
    quota = (2 if host else 4) << 20
    key = DataRole("key")
    cache_manager = KVCacheManagerV2(
        kv_cache_config=KvCacheConfig(
            max_gpu_total_bytes=quota,
            host_cache_size=8 << 20 if host else 0,
            enable_block_reuse=True,
            enable_partial_reuse=not host,
        ),
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=1,
        num_kv_heads=1,
        head_dim=ROW,
        dtype=DataType.FP8,
        tokens_per_block=PAGE_TOKENS,
        max_seq_len=512,
        max_batch_size=2,
        mapping=mapping,
        enable_dkv=True,
    )
    manager = cache_manager.impl
    try:
        (group,) = manager.pool_group_descs
        base = int(manager.get_mem_pool_base_address(LayerId(0), key))
        size = int(group.num_slots) * PAGE_BYTES
        with cache_manager.map_dkv_pools(verify=verify) as regions:
            (region,) = regions
            assert region.slot_bytes == PAGE_BYTES
            pool = region.tensor()
            assert pool.shape == (RANKS, size)
            assert pool.stride() == (region.stride, 1)
            # A full copy must skip the unmapped gap between the two owners.
            assert pool.clone().is_contiguous()
            torch.cuda.synchronize()
            MPI.COMM_WORLD.Barrier()
            own = convert_to_torch_tensor(TensorWrapper(base, torch.uint8, [size]))
            yield manager, region, own.view(-1, PAGE_TOKENS, ROW)
    finally:
        cache_manager.shutdown()


def _rows(rid: int, length: int) -> torch.Tensor:
    """Replicated reference, distinct for each request and token position."""
    offsets = rid * 131 + torch.arange(length, device="cuda")[:, None] * 7
    return ((torch.arange(ROW, device="cuda") + offsets) % 251 + 1).to(torch.uint8)


def _write(
    mapping: Mapping, cache: _KVCache, own: torch.Tensor, rows: torch.Tensor, start: int = 0
) -> None:
    slots = cache.get_base_page_indices(0)
    for block in range(cache.num_blocks):
        first = block * BLOCK + mapping.rank * PAGE_TOKENS
        lo, hi = max(start, first), min(len(rows), first + PAGE_TOKENS)
        if lo < hi:
            own[int(slots[block]), lo - first : hi - first] = rows[lo:hi]


def _check_rows(
    mapping: Mapping, cache: _KVCache, peers: PeerRegion, expected: torch.Tensor
) -> None:
    """The GPU gather orders each peer's reads after the owner's writes or restore."""
    slots = cache.get_base_page_indices(0)[: cache.num_blocks].tolist()
    local = torch.tensor(slots, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
    gathered = allgather(local, mapping, dim=0)
    assert isinstance(gathered, torch.Tensor)
    tables = gathered.view(RANKS, -1)
    pos = torch.arange(len(expected), device="cuda")
    owner = pos // PAGE_TOKENS % RANKS
    page = tables[owner, pos // BLOCK]
    src = page * PAGE_TOKENS + pos % PAGE_TOKENS
    actual = peers.tensor().view(RANKS, -1, ROW)[owner, src]
    # Keep every reader's mapping alive until all peers finish checking the rows.
    assert MPI.COMM_WORLD.allgather(torch.equal(actual, expected)) == [True] * RANKS


def _partial_reuse(mapping: Mapping) -> None:
    from tensorrt_llm._torch.modules.dwdp import vmm

    stream = torch.cuda.current_stream().cuda_stream
    with (
        _mapped_pool(mapping, host=False) as (manager, peers, own),
        closing(manager.create_kv_cache()) as pad,
    ):
        location = vmm.get_access_desc(torch.cuda.current_device()).location
        flags = [
            vmm.check_cu_result(vmm.cuda.cuMemGetAccess(location, peers.base + rank * peers.stride))
            for rank in range(RANKS)
        ]
        read_only = int(vmm.cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ)
        assert MPI.COMM_WORLD.allgather(flags) == [[read_only] * RANKS] * RANKS

        # Force different local slot IDs for the same logical block.
        assert pad.resume(stream) and pad.resize(BLOCK * (1 + mapping.rank))
        tokens = [TokenId(i) for i in range(300)]
        original = _rows(0, len(tokens))
        with closing(manager.create_kv_cache()) as source:
            assert source.resume(stream)
            source.capacity = len(tokens)
            assert (
                len(set(MPI.COMM_WORLD.allgather(int(source.get_base_page_indices(0)[0])))) == RANKS
            )
            _write(mapping, source, own, original)
            _check_rows(mapping, source, peers, original)
            source.commit(tokens)

        # Diverge inside a page, at a page boundary, at a block boundary, and at the partial tail.
        for rid, match in enumerate((149, 160, 192, 300), start=1):
            prompt = tokens[:match] + [TokenId(1000 + rid)] * 40
            with closing(manager.create_kv_cache(input_tokens=prompt)) as branch:
                assert branch.num_committed_tokens == match
                assert branch.resume(stream)
                branch.capacity = len(prompt)
                expected = _rows(rid, len(prompt))
                expected[:match] = original[:match]
                _write(mapping, branch, own, expected, start=match)
                _check_rows(mapping, branch, peers, expected)

        # The recomputed tails must have used private copies.
        with closing(manager.create_kv_cache(input_tokens=tokens + [TokenId(9999)])) as shared:
            assert shared.num_committed_tokens == len(tokens)
            assert shared.resume(stream)
            _check_rows(mapping, shared, peers, original)


def _host_restore(mapping: Mapping) -> None:
    stream = torch.cuda.current_stream().cuda_stream
    with _mapped_pool(mapping, host=True) as (manager, peers, own):
        tokens = [TokenId(i) for i in range(2 * BLOCK)]
        original = _rows(0, len(tokens))
        with closing(manager.create_kv_cache()) as source:
            assert source.resume(stream)
            source.capacity = len(tokens)
            _write(mapping, source, own, original)
            source.commit(tokens)

        # Occupy and overwrite every GPU slot so only a host restore can recover the rows.
        with closing(manager.create_kv_cache()) as pressure:
            assert pressure.resume(stream)
            assert pressure.resize(len(own) * BLOCK)
            own.zero_()
            torch.cuda.synchronize()

        with closing(manager.create_kv_cache(input_tokens=tokens)) as restored:
            assert restored.num_committed_tokens == len(tokens)
            # Rank 1 starts its restore only once rank 0 is ready to gather. Leave the
            # restore asynchronous so the GPU collective must order the peer read.
            if mapping.rank == 1:
                MPI.COMM_WORLD.Barrier()
            assert restored.resume(stream)
            if mapping.rank == 0:
                MPI.COMM_WORLD.Barrier()
            _check_rows(mapping, restored, peers, original)


def _verification_failure(mapping: Mapping) -> None:
    """A bad read on just one rank must stop both ranks before they use the pool."""
    with (
        pytest.raises(RuntimeError, match="same verify setting"),
        _mapped_pool(mapping, host=False, verify=mapping.rank == 0),
    ):
        pytest.fail("All ranks must agree on verification before mapping")

    tensor = PeerRegion.tensor

    def read(region: PeerRegion) -> torch.Tensor:
        data = tensor(region)
        return torch.zeros_like(data) if mapping.rank == 1 else data

    with (
        patch.object(PeerRegion, "tensor", read),
        pytest.raises(RuntimeError, match="verification read failed on rank 1.*Incorrect data"),
        _mapped_pool(mapping, host=False),
    ):
        pytest.fail("A failed verification cannot expose the pool")


@cache
def _device_fabric_available() -> bool:
    """Check device memory export in the parent before either worker enters a collective."""
    from tensorrt_llm._torch.modules.dwdp import vmm

    cuda = vmm.cuda
    attr = cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED
    fabric = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    for rank in range(RANKS):
        with torch.cuda.device(rank):
            if not vmm.check_cu_result(cuda.cuDeviceGetAttribute(attr, rank)):
                return False
            try:
                granularity = vmm.get_allocation_granularity(rank)
                prop = vmm.get_allocation_prop(rank)
                handle = vmm.check_cu_result(cuda.cuMemCreate(granularity, prop, 0))
            except RuntimeError:
                return False
            try:
                if (
                    cuda.cuMemExportToShareableHandle(handle, fabric, 0)[0]
                    != cuda.CUresult.CUDA_SUCCESS
                ):
                    return False
            finally:
                vmm.release_handle(handle)
    return True


def _run(check: Callable[[Mapping], None], cp_size: int) -> int:
    rank = MPI.COMM_WORLD.Get_rank()
    torch.cuda.set_device(rank)
    check(
        Mapping(
            world_size=RANKS,
            rank=rank,
            tp_size=RANKS // cp_size,
            cp_size=cp_size,
            cp_config={"cp_type": CpType.ULYSSES} if cp_size > 1 else {},
        )
    )
    return rank


@pytest.mark.gpu2
@pytest.mark.parametrize(
    "check, cp_size",
    [
        pytest.param(_schedule, 1, id="scheduler"),
        pytest.param(_schedule, 2, id="scheduler-ulysses"),
        pytest.param(_partial_reuse, 1, id="peer-reads", marks=pytest.mark.post_merge),
        pytest.param(_host_restore, 1, id="host-restore", marks=pytest.mark.post_merge),
        pytest.param(
            _verification_failure, 1, id="verification-failure", marks=pytest.mark.post_merge
        ),
    ],
)
def test_dkv_across_ranks(
    mpi_pool_executor: MPIPoolExecutor, check: Callable[[Mapping], None], cp_size: int
) -> None:
    if check is not _schedule and not _device_fabric_available():
        pytest.skip("Peer reads require device FABRIC memory export and IMEX")
    ranks = mpi_pool_executor.map(_run, [check] * RANKS, [cp_size] * RANKS)
    assert sorted(ranks) == list(range(RANKS))

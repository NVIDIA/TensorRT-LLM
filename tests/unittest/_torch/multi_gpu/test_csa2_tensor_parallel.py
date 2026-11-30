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
"""Two-rank CSA2 and DeepSeek-V4.1 tensor-parallel unit tests.

Run directly under pytest to spawn two local MPI workers, or under
``mpirun -n 2 pytest ...`` (or ``mpirun -n 4`` for the multi-rank indexer
candidate test) to reuse the external MPI communicator.
"""

import pickle
import sys
import traceback
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_EXCEPTION, wait
from unittest.mock import patch

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from utils.util import skip_pre_blackwell

from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

# MPIPoolExecutor retains a manager/worker thread after its first use.
pytestmark = pytest.mark.threadleak(enabled=False)

_NATIVE_CSA2_CAPABILITIES = ((10, 0), (10, 3), (10, 7))
_WORKER_TIMEOUT_SECONDS = 300.0
_PEER_DRAIN_GRACE_SECONDS = 5.0


class _ManagedMpiPool:
    """Module-scoped MPIPoolExecutor wrapper that avoids hanging teardown on a wedged peer."""

    def __init__(self, executor: MPIPoolExecutor, num_workers: int) -> None:
        self.executor = executor
        self.num_workers = num_workers
        self.broken = False
        self._shutdown = False

    def shutdown(self) -> None:
        if not self._shutdown:
            self._shutdown = True
            self.executor.shutdown(wait=not self.broken, cancel_futures=self.broken)


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths
    # Resolve __extra_import_path__ imports, such as test_modeling_deepseekv41's, as pytest does.
    import test_common.magic_import  # noqa: F401


@pytest.fixture(scope="module")
def csa2_tp_executor() -> Iterator[_ManagedMpiPool | None]:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if mpi_world_size() > 1:
        world_size = mpi_world_size()
        if world_size not in (2, 4):
            pytest.skip(f"Requires two or four MPI ranks, got {world_size}")
        if torch.cuda.device_count() < world_size:
            pytest.skip(
                f"Requires at least {world_size} CUDA GPUs, got {torch.cuda.device_count()}"
            )
        torch.cuda.set_device(mpi_rank())
        yield None
        return
    if torch.cuda.device_count() < 2:
        pytest.skip(f"Requires at least 2 CUDA GPUs, got {torch.cuda.device_count()}")
    executor = MPIPoolExecutor(max_workers=2, initializer=_init_worker, initargs=(list(sys.path),))
    pool = _ManagedMpiPool(executor, num_workers=2)
    try:
        actual_num_workers = getattr(executor, "num_workers", 2)
        if actual_num_workers != 2:
            raise RuntimeError(
                "MPIPoolExecutor worker count must match requested pool size: "
                f"requested=2, reported={actual_num_workers}"
            )
        yield pool
    finally:
        pool.shutdown()


def _run_worker(fn: Callable[..., None], *args: object) -> None:
    torch.cuda.set_device(mpi_rank())
    # Synchronize before running so non-collective checks still execute once on each rank.
    mpi_comm().Barrier()
    try:
        fn(*args)
    except Exception:
        traceback.print_exc()
        raise


def _run_on_ranks(
    pool: _ManagedMpiPool | None,
    fn: Callable[..., None],
    *args: object,
) -> None:
    if pool is None:
        _run_worker(fn, *args)
        return
    if pool.broken:
        pytest.fail("MPI worker pool is unusable after an earlier worker hang or timeout")
    futures = [pool.executor.submit(_run_worker, fn, *args) for _ in range(pool.num_workers)]
    done, pending = wait(futures, timeout=_WORKER_TIMEOUT_SECONDS, return_when=FIRST_EXCEPTION)
    if pending and done:
        # Wait briefly for a peer finishing independently, but do not block forever on a wedged collective.
        extra_done, pending = wait(pending, timeout=_PEER_DRAIN_GRACE_SECONDS)
        done |= extra_done
    if pending:
        pool.broken = True
        pool.shutdown()
    first_error: BaseException | None = None
    for future in futures:
        if future not in done:
            continue
        try:
            future.result()
        except BaseException as exc:
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error
    if pending:
        raise TimeoutError(f"MPI workers did not complete within {_WORKER_TIMEOUT_SECONDS:.0f}s")


def _skip_if_any_rank(pool: _ManagedMpiPool | None, reason: str | None) -> None:
    """Agree on skip-or-run across all ranks before entering any collective."""
    if pool is None:
        reasons = [item for item in mpi_comm().allgather(reason) if item is not None]
        if reasons:
            pytest.skip(reasons[0])
    elif reason is not None:
        pytest.skip(reason)


def _all_assigned_devices_match(
    pool: _ManagedMpiPool | None,
    predicate: Callable[[tuple[int, int]], bool],
) -> bool:
    if pool is None:
        return predicate(torch.cuda.get_device_capability(mpi_rank()))
    return all(predicate(torch.cuda.get_device_capability(dev)) for dev in range(pool.num_workers))


def _require_two_ranks(pool: _ManagedMpiPool | None) -> None:
    if pool is None and mpi_world_size() != 2:
        pytest.skip(f"Requires exactly two MPI ranks, got {mpi_world_size()}")


def _require_native_csa2_sm(pool: _ManagedMpiPool | None) -> None:
    supported = _all_assigned_devices_match(pool, lambda cap: cap in _NATIVE_CSA2_CAPABILITIES)
    _skip_if_any_rank(
        pool,
        None if supported else "Native MXFP8 projections require SM100/SM103/SM107",
    )


@torch.inference_mode()
def _run_two_rank_module_projection_parity(quantization: str) -> None:
    from _torch.attention.sparse.csa2.test_module import _native_model

    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.nccl_window_tensor_scope import nccl_window_tensor_scope
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import DataType, SamplingConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    torch.manual_seed(951)
    layout = CSA2Layout((1,), (0,), (0,), index_topk=32, window_size=4)
    tp_mapping = Mapping(world_size=2, rank=mpi_rank(), tp_size=2)
    model, checkpoint = _native_model(
        layout=layout,
        attention_heads=16,
        num_groups=4,
        mapping=tp_mapping,
        projection_quantization=quantization,
    )
    reference, _ = _native_model(
        layout=layout,
        attention_heads=16,
        num_groups=4,
        mapping=Mapping(),
        projection_quantization=quantization,
    )
    reference.load_hf_weights(checkpoint)
    assert model.wq_b.out_features * 2 == reference.wq_b.out_features
    assert model.o_b_proj.in_features * 2 == reference.o_b_proj.in_features
    assert model.o_b_proj.all_reduce is not None
    reductions: list[torch.Size] = []
    native_reduce = model.o_b_proj.all_reduce.forward

    def observe_reduction(*args, **kwargs):
        reductions.append(args[0].shape)
        return native_reduce(*args, **kwargs)

    generator = torch.Generator(device="cuda").manual_seed(952)
    hidden = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
    resources = []

    def fresh_metadata(mapping: Mapping) -> CSA2TrtllmMetadata:
        manager = CSA2CacheManager(
            KvCacheConfig(
                enable_block_reuse=False,
                max_gpu_total_bytes=128 << 20,
                enable_swa_scratch_reuse=True,
                dtype="fp8",
            ),
            CacheType.SELFKONLY,
            num_layers=1,
            tokens_per_block=128,
            max_seq_len=128,
            max_batch_size=1,
            max_input_len=3,
            max_num_tokens=3,
            mapping=mapping,
            dtype=DataType.BF16,
            vocab_size=128,
            layout=layout,
        )
        assert not manager._encoder_replay_enabled
        request = LlmRequest(
            request_id=953,
            max_new_tokens=1,
            input_tokens=[1, 2, 3],
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        resources.append((manager, request))
        assert manager.prepare_context(request)
        assert manager.resize_context(request, request.context_chunk_size)
        manager._stream.synchronize()
        metadata = CSA2TrtllmMetadata(
            max_num_requests=1, max_num_tokens=3, kv_cache_manager=manager
        )
        metadata.request_ids = [request.py_request_id]
        metadata.seq_lens = torch.tensor([3], dtype=torch.int32, device="cpu")
        metadata.num_contexts = 1
        metadata.prompt_lens = [3]
        metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
        metadata.prepare()
        return metadata

    try:
        tp_metadata = fresh_metadata(tp_mapping)
        reference_metadata = fresh_metadata(Mapping())
        # The eager TP=2 O-B all-reduce may return an NCCL window tensor, whose
        # lease must end at a scope rather than at its tensor destructor.
        with (
            patch.object(model.o_b_proj.all_reduce, "forward", observe_reduction),
            nccl_window_tensor_scope(hidden),
        ):
            # Both ranks execute both calls, including any shared startup/tuning
            # collectives. The reference has replicated heads and no TP reduction.
            actual = model(hidden, tp_metadata.csa2_positions, tp_metadata)
            expected = reference(hidden, reference_metadata.csa2_positions, reference_metadata)
            torch.cuda.synchronize()
            assert reductions == [torch.Size([3, 128])]
            # Each TP shard rounds its O-B accumulation to BF16 before summation;
            # the reference rounds once after a full-width accumulation.
            torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.04)
    finally:
        for manager, request in resources:
            manager.free_resources(request)
            manager.shutdown()


def _run_tp_output_projection_uses_requested_allreduce_strategy(strategy: str | None) -> None:
    from _torch.attention.sparse.csa2.test_module import _native_model

    from tensorrt_llm._torch.distributed import AllReduceStrategy
    from tensorrt_llm.mapping import Mapping

    requested = None if strategy is None else AllReduceStrategy.NCCL
    model, _ = _native_model(
        fused=False,
        projection_quantization="bf16",
        mapping=Mapping(world_size=2, rank=mpi_rank(), tp_size=2),
        allreduce_strategy=requested,
    )
    assert model.o_b_proj.all_reduce is not None
    assert model.o_b_proj.all_reduce.strategy == (
        AllReduceStrategy.AUTO if requested is None else requested
    )
    assert not model.o_b_proj.use_fused_gemm_allreduce


@torch.inference_mode()
def _run_multi_rank_candidate_publication_and_reindex(
    count: int, chunk_size: int, mixed: bool
) -> None:
    from _torch.attention.sparse.csa2._utils import _plan_indexer
    from _torch.attention.sparse.csa2.test_indexer import _canonical, _projected, _StridedOwner

    from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import (
        CSA2ForwardState,
        CSA2Layout,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import pack_rows
    from tensorrt_llm.mapping import Mapping

    world_size = mpi_world_size()
    for budget in (8, 32):
        torch.manual_seed(4303)
        layout = CSA2Layout(
            (1, 1),
            (0,),
            (0, 1),
            0,
            candidate_topk_blocks=budget,
            candidate_block_size=8,
            index_topk=32,
        )
        keys = pack_rows(torch.randn(128, 128, device="cuda", dtype=torch.bfloat16), "index")
        manager = _StridedOwner(layout, keys)
        total = count + int(mixed)
        q, _, weights = _projected(total)
        metadata = CSA2TrtllmMetadata(max_num_requests=1 + int(mixed), max_num_tokens=total)
        metadata.kv_cache_manager = manager
        metadata.mapping = Mapping(world_size=world_size, rank=mpi_rank(), tp_size=world_size)
        metadata.csa2_kv_sources = {0: 0, 1: 0}
        metadata.csa2_num_context_requests = 1
        metadata.csa2_request_query_ranges = [(0, count)]
        metadata.csa2_request_start_positions = [59]
        metadata.csa2_request_lengths = [count]
        metadata.csa2_global_max_positions = {0: 128}
        metadata.csa2_global_page_sizes = {0: 128}
        metadata.csa2_global_page_tables = {0: torch.zeros(1, 1, device="cuda", dtype=torch.int32)}
        visible = torch.arange(60, 60 + count, device="cuda", dtype=torch.int32)
        metadata.csa2_visible_lengths = {0: visible, 1: visible}
        metadata.csa2_token_requests = torch.zeros(count, device="cuda", dtype=torch.int64)
        if mixed:
            metadata.csa2_request_query_ranges.append((count, total))
            metadata.csa2_request_start_positions.append(42)
            metadata.csa2_request_lengths.append(1)
            metadata.csa2_global_page_tables[0] = torch.zeros(
                2, 1, device="cuda", dtype=torch.int32
            )
            visible = torch.cat((visible, torch.tensor([43], device="cuda", dtype=torch.int32)))
            metadata.csa2_visible_lengths = {0: visible, 1: visible}
            metadata.csa2_token_requests = torch.cat(
                (metadata.csa2_token_requests, torch.ones(1, device="cuda", dtype=torch.int64))
            )
            # Generation row -> generation request, as metadata prepare maps it.
            metadata.csa2_decode_row_requests = torch.zeros(1, device="cuda", dtype=torch.int32)
        metadata.csa2_indices = {}
        metadata.csa2_candidates = {}
        metadata.csa2_candidate_blocks = {}
        metadata.csa2_candidate_counts = {}
        metadata.indexer_max_chunk_size = chunk_size
        metadata.indexer_q_split_threshold = 0
        _plan_indexer(metadata)
        state = CSA2ForwardState(
            metadata=metadata,
            swa_kv=torch.zeros(total, 512, device="cuda", dtype=torch.bfloat16),
            index_q=q,
            index_weights=weights,
        )
        source = CSA2Indexer(layout, 0, 32, 128)
        source_result = source(state, 0, total).clone()
        # Decode rows publish on the CSA2 side stream; read them as a consumer layer does.
        metadata.wait_candidates(0)
        gathered_candidates = metadata.csa2_candidates[0].clone()
        gathered_blocks = metadata.csa2_candidate_blocks[0].clone()
        gathered_counts = metadata.csa2_candidate_counts[0].clone()
        consumer = CSA2Indexer(layout, 1, 32, 128)
        state.index_q = -q
        shared_calls: list[bool] = []
        original_logits = consumer._sparse_candidate_logits

        def record_shared(*args, **kwargs):
            if kwargs.get("keys") is not None:
                shared_calls.append(True)
            return original_logits(*args, **kwargs)

        with patch.object(consumer, "_sparse_candidate_logits", record_shared):
            consumer_result = consumer(state, 0, total).clone()
        local_count = (mpi_rank() + 1) * count // world_size - mpi_rank() * count // world_size
        # Sparse prefill consumers score the shared prefix once per rank.
        assert len(shared_calls) == int(local_count > 0)
        # Execute the same requests without query splitting, including the rank
        # with zero local Q.
        metadata.mapping = Mapping()
        _plan_indexer(metadata)
        metadata.csa2_indices = {}
        metadata.csa2_candidates = {}
        metadata.csa2_candidate_blocks = {}
        metadata.csa2_candidate_counts = {}
        state.index_q = q
        expected_source = source(state, 0, total).clone()
        metadata.wait_candidates(0)
        expected_candidates = metadata.csa2_candidates[0].clone()
        expected_blocks = metadata.csa2_candidate_blocks[0].clone()
        expected_counts = metadata.csa2_candidate_counts[0].clone()
        state.index_q = -q
        expected_consumer = consumer(state, 0, total).clone()
        torch.testing.assert_close(
            _canonical(source_result), _canonical(expected_source), atol=0, rtol=0
        )
        torch.testing.assert_close(gathered_candidates, expected_candidates, atol=0, rtol=0)
        torch.testing.assert_close(gathered_blocks, expected_blocks, atol=0, rtol=0)
        torch.testing.assert_close(gathered_counts, expected_counts, atol=0, rtol=0)
        torch.testing.assert_close(
            _canonical(consumer_result), _canonical(expected_consumer), atol=0, rtol=0
        )
        assert bool((gathered_candidates >= 0).any(1).all())


def _run_attention_adapter_preserves_model_allreduce_strategy(strategy: str) -> None:
    from _torch.modeling.test_modeling_deepseekv41 import _tiny_v41_model_config

    from tensorrt_llm._torch.distributed import AllReduceStrategy
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41Attention
    from tensorrt_llm.mapping import Mapping

    original, sparse = _tiny_v41_model_config()
    requested = AllReduceStrategy.AUTO if strategy == "AUTO" else AllReduceStrategy.NCCL
    config = ModelConfig(
        pretrained_config=original.pretrained_config,
        sparse_attention_config=sparse,
        mapping=Mapping(world_size=2, rank=mpi_rank(), tp_size=2),
        attn_backend="TRTLLM",
        quant_config=original.quant_config,
        allreduce_strategy=requested,
    )
    attention = DeepseekV41Attention(config, layer_idx=0)
    assert attention.o_b_proj.all_reduce is not None
    assert attention.o_b_proj.all_reduce.strategy == requested
    assert not attention.o_b_proj.use_fused_gemm_allreduce


@skip_pre_blackwell
@pytest.mark.parametrize("quantization", ["bf16", "mxfp8"])
def test_two_rank_module_projection_parity(
    csa2_tp_executor: _ManagedMpiPool | None, quantization: str
) -> None:
    _require_two_ranks(csa2_tp_executor)
    _require_native_csa2_sm(csa2_tp_executor)
    _run_on_ranks(csa2_tp_executor, _run_two_rank_module_projection_parity, quantization)


@skip_pre_blackwell
@pytest.mark.parametrize("strategy", [None, "NCCL"], ids=["default-auto", "explicit-nccl"])
def test_tp_output_projection_uses_requested_allreduce_strategy(
    csa2_tp_executor: _ManagedMpiPool | None, strategy: str | None
) -> None:
    _require_two_ranks(csa2_tp_executor)
    _require_native_csa2_sm(csa2_tp_executor)
    _run_on_ranks(
        csa2_tp_executor,
        _run_tp_output_projection_uses_requested_allreduce_strategy,
        strategy,
    )


@skip_pre_blackwell
@pytest.mark.parametrize("count", [5, 1])
# chunk_size 2 makes the source and consumer layers split queries across ranks differently.
@pytest.mark.parametrize("chunk_size", [16, 2])
@pytest.mark.parametrize("mixed", [False, True])
def test_multi_rank_candidate_publication_and_reindex(
    csa2_tp_executor: _ManagedMpiPool | None,
    count: int,
    chunk_size: int,
    mixed: bool,
) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import _HAS_SPARSE_MQA_LOGITS

    sm100_family = _all_assigned_devices_match(csa2_tp_executor, lambda cap: cap[0] == 10)
    _skip_if_any_rank(
        csa2_tp_executor,
        None if sm100_family else "DeepGEMM sparse MQA logits require SM100 family",
    )
    assert _HAS_SPARSE_MQA_LOGITS, "DeepGEMM sparse MQA logits required on SM100 family"
    _run_on_ranks(
        csa2_tp_executor,
        _run_multi_rank_candidate_publication_and_reindex,
        count,
        chunk_size,
        mixed,
    )


@skip_pre_blackwell
@pytest.mark.parametrize("strategy", ["AUTO", "NCCL"])
def test_attention_adapter_preserves_model_allreduce_strategy(
    csa2_tp_executor: _ManagedMpiPool | None, strategy: str
) -> None:
    _require_two_ranks(csa2_tp_executor)
    _run_on_ranks(
        csa2_tp_executor,
        _run_attention_adapter_preserves_model_allreduce_strategy,
        strategy,
    )

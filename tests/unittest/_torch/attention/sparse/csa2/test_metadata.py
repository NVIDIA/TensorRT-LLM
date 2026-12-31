# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 metadata, bounded replay, decoder boundaries and live device lengths."""

from contextlib import nullcontext
from copy import copy
from functools import partial
from itertools import accumulate
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import (
    CSA2CacheManager,
    CSA2CacheRole,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.compressor import CSA2CompressionBatch
from tensorrt_llm._torch.attention.backends.sparse.csa2.decoder_replay import (
    enter_decoder_replay,
    enter_remote_tail_decoder,
    exit_decoder_replay,
    plan_decoder_replay,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import (
    CSA2IndexerGroup,
    CSA2TrtllmMetadata,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
    INDEX_PAGE_ROWS,
    pack_rows,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._utils import is_blackwell_datacenter
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.math_utils import ceil_div, pad_up

from ._utils import _FakeMetadata, _page_metadata

skip_pre_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
    reason="This test requires Blackwell or newer",
)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_pre_blackwell)])
def test_decoder_swa_slots_skip_reclaimed_encoder_pages(device):
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import kernel

    if device == "cuda" and not (torch.cuda.is_available() and kernel.dsl_available()):
        pytest.skip("CuTe DSL SWA refresh requires CUDA")
    metadata = object.__new__(CSA2TrtllmMetadata)
    metadata.is_cuda_graph = False
    metadata.kv_lens_cuda = torch.zeros(1, device=device)
    metadata.kv_cache_manager = SimpleNamespace(
        tokens_per_block=128,
        layout=SimpleNamespace(window_size=4, compress_ratios=(0, 2, 1, 1)),
    )
    # Encoder pages have already been released, so a decoder-only query pass
    # binds only the decoder layers' tables.
    metadata.csa2_query_layer_start = 2
    metadata._csa2_buffers = {}
    metadata._csa2_swa_page_tables = {
        2: torch.tensor([[2, 3]], dtype=torch.int32, device=device),
        3: torch.tensor([[4, 5]], dtype=torch.int32, device=device),
    }
    metadata.csa2_positions = torch.tensor([128, 129], dtype=torch.int32, device=device)
    metadata.csa2_token_requests = torch.zeros(2, dtype=torch.int64, device=device)
    metadata.csa2_replay_start_positions = torch.zeros(1, dtype=torch.int64, device=device)
    if device == "cuda":
        metadata._csa2_swa_descriptors = metadata._swa_table_descriptors(4)
        metadata._csa2_swa_ratios = metadata._swa_ratio_tensor((0, 2, 1, 1))
    metadata._csa2_swa_resolved = False
    metadata._ensure_swa_slots()
    for layer, pages in ((2, (2, 3)), (3, (4, 5))):
        expected = torch.tensor(
            [
                [pages[p // 128] * 128 + p % 128 for p in range(end - 3, end + 1)]
                for end in (128, 129)
            ]
        )
        torch.testing.assert_close(metadata.csa2_swa_indices[layer].cpu(), expected)
        torch.testing.assert_close(metadata.csa2_swa_write_slots[layer].cpu(), expected[:, -1])
        torch.testing.assert_close(
            metadata.csa2_visible_lengths[layer].cpu(), torch.tensor([129, 130])
        )
    # Layers before the boundary bind no pages and read or write nothing.
    for layer in (0, 1):
        assert (metadata.csa2_swa_indices[layer] == -1).all()
        assert (metadata.csa2_swa_write_slots[layer] == -1).all()


@pytest.fixture
def manager_requests(request):
    """Real CSA2 manager with two prefilled requests; ``request.param`` may set
    ``scratch`` and ``speculative``."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import DataType, SamplingConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DraftTargetDecodingConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    params = getattr(request, "param", {})
    spec_config = (
        DraftTargetDecodingConfig(max_draft_len=4, speculative_model="attention-test-draft")
        if params.get("speculative")
        else None
    )
    manager = CSA2CacheManager(
        KvCacheConfig(
            enable_block_reuse=False,
            max_tokens=4096,
            enable_swa_scratch_reuse=params.get("scratch", True),
            dtype="fp8",
        ),
        CacheType.SELFKONLY,
        layout=CSA2Layout((0, 2, 2, 1), (1, 3), (1, 3)),
        num_layers=4,
        tokens_per_block=128,
        mapping=Mapping(),
        max_seq_len=512,
        max_batch_size=2,
        max_input_len=512,
        max_num_tokens=1024,
        dtype=DataType.BF16,
        vocab_size=1024,
        spec_config=spec_config,
    )
    requests = []
    for request_id in (41, 97):
        llm_request = LlmRequest(
            request_id=request_id,
            max_new_tokens=256,
            input_tokens=list(range(257)),
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        assert manager.prepare_context(llm_request)
        assert manager.resize_context(llm_request, llm_request.context_chunk_size)
        requests.append(llm_request)
    manager._stream.synchronize()
    yield manager, requests
    for llm_request in requests:
        manager.free_resources(llm_request)
    manager.shutdown()


def _values(compressor, rows):
    """The value half of the ratio-two compressor's fused projection."""
    return compressor.wkv_gate(rows)[:, : compressor.head_dim]


def _prepare(metadata, requests, starts, lengths):
    from tensorrt_llm._torch.metadata import KVCacheParams

    metadata.request_ids = [request.py_request_id for request in requests]
    metadata.seq_lens = torch.tensor(lengths, dtype=torch.int32)
    metadata.num_contexts = len(requests)
    metadata.prompt_lens = [257] * len(requests)
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=starts)
    metadata.prepare()


def _swa(metadata, layer):
    """Resolve the SWA slots from the current inputs, as a forward does, and return one layer's."""
    metadata._csa2_swa_resolved = False
    metadata._ensure_swa_slots()
    return (
        metadata.csa2_swa_indices[layer],
        metadata.csa2_swa_write_slots[layer],
        metadata.csa2_visible_lengths[layer],
    )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_manager_metadata_scratch_and_source_capacity(manager_requests):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheRole
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata

    manager, requests = manager_requests
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    _prepare(metadata, requests, [0, 0], [257, 257])
    _assert_swa_cpu_reference(metadata, manager, requests, [0, 0], [257, 257], [0, 0])
    reads, writes, _ = _swa(metadata, 1)
    assert writes[:257].unique().numel() == 257
    # Every query retains its own past, including the beginning of a chunk
    # longer than the 128-token window.
    torch.testing.assert_close(reads[128], writes[1:129])
    assert _swa(metadata, 0)[2].count_nonzero() == 0
    assert metadata.get_compression_batch(3) is None
    assert manager.get_main_buffer(1).stride(0) == 288
    assert manager.get_index_pages(1).shape[1:] == (64, 1, 68)
    metadata.set_source_batch([5, 3], [0, 1])
    _prepare(metadata, requests, [4, 3], [1, 1])
    compression = metadata.get_compression_batch(1)
    assert compression.output_rows == 8
    assert compression.cu_seq_lengths.tolist() == [0, 5, 8]
    assert compression.cu_compressed_lengths.tolist() == [0, 2, 4]
    assert metadata.get_compressed_positions(1).tolist() == [0, 2, 0, 2, 0, 0, 0, 0]
    assert metadata.csa2_main_write_slots[1][4:].tolist() == [-1] * 4
    _prepare(metadata, requests, [0, 1], [1, 1])
    assert metadata.get_compression_batch(1).cu_compressed_lengths.tolist() == [0, 0, 1]
    completed = metadata.csa2_main_write_slots[1].tolist()
    expected_page = manager.get_cache_indices(97, 1, CSA2CacheRole.GLOBAL)[0]
    assert completed == [expected_page * 64, -1]
    # Zero completed ratio-2 groups still prepare partial state and padded slots.
    _prepare(metadata, requests, [0, 0], [1, 1])
    compression = metadata.get_compression_batch(1)
    assert compression.output_rows == 2
    assert compression.cu_seq_lengths.tolist() == [0, 1, 2]
    assert compression.cu_compressed_lengths.tolist() == [0, 0, 0]
    assert metadata.csa2_main_write_slots[1].tolist() == [-1, -1]
    assert metadata.get_compressed_positions(1).tolist() == [0, 0]
    # Consumer and source resolve the same owner pages, without owning extra KV.
    assert manager.get_cache_indices(41, 1, CSA2CacheRole.GLOBAL) == manager.get_cache_indices(
        41, 2, CSA2CacheRole.GLOBAL
    )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_swa_slots_resolve_once_per_forward(manager_requests, monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import kernel

    if not kernel.dsl_available():
        pytest.skip("Counting native resolutions requires the CuTe DSL")
    manager, requests = manager_requests
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    launches = []
    refresh = kernel.refresh_swa_slots
    monkeypatch.setattr(kernel, "refresh_swa_slots", lambda *a: launches.append(refresh(*a)))
    layers = [manager.layout.layer(i) for i in range(len(manager.layout.compress_ratios))]

    def forward():
        metadata.begin_model_forward()
        for layer in layers:
            metadata.enter_layer(layer)

    _prepare(metadata, requests, [0, 0], [257, 257])
    forward()
    forward()
    metadata.on_update_kv_lens()
    metadata.prepare_indexer(1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    # Once per forward, after a KV-length update, and once inside a capture.
    assert len(launches) == 4


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_manager_partial_compression_graph_and_strided_publication(manager_requests):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.compressor import CSA2Compressor
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
        pack_rows,
        store_rows,
    )

    manager, requests = manager_requests
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    metadata = metadata.create_cuda_graph_metadata(2)
    compressor = CSA2Compressor(32, 512, 2, 1e-6).cuda()
    compressor.wkv_gate.weight.normal_(std=0.1)
    torch.manual_seed(472)
    inputs = torch.randn(2, 32, device="cuda", dtype=torch.bfloat16)
    _prepare(metadata, requests, [0, 0], [1, 1])
    manager.get_main_buffer(1).fill_(73)
    manager.get_index_pages(1).fill_(59)
    compression = metadata.get_compression_batch(1)
    write_slots = metadata.csa2_main_write_slots[1]
    global_page_table = metadata.csa2_global_page_tables[1]
    write_slot_mapping = metadata.csa2_main_write_slots

    def forward():
        output = compressor(inputs, compression)
        store_rows(manager.get_main_buffer(1), write_slots, output, "main")
        return output

    for _ in range(3):
        forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = forward()
    ptrs = (
        write_slots.data_ptr(),
        compression.start_positions.data_ptr(),
        global_page_table.data_ptr(),
    )
    previous = {}
    for step in range(4):
        inputs.copy_(torch.randn_like(inputs))
        ordered = requests if step < 2 else requests[::-1]
        _prepare(metadata, ordered, [step, step], [1, 1])
        refreshed = metadata.get_compression_batch(1)
        assert metadata.csa2_main_write_slots is not write_slot_mapping
        write_slot_mapping = metadata.csa2_main_write_slots
        assert ptrs == (
            metadata.csa2_main_write_slots[1].data_ptr(),
            refreshed.start_positions.data_ptr(),
            metadata.csa2_global_page_tables[1].data_ptr(),
        )
        manager.get_main_buffer(1).fill_(73)
        values, gates = compressor.wkv_gate(inputs).float().split(512, dim=-1)
        expected_rows = []
        for row, request in enumerate(ordered):
            request_id = request.py_request_id
            if step % 2:
                old_values, old_gates = previous[request_id]
                weights = torch.stack((old_gates, gates[row])).softmax(0)
                expected_rows.append((torch.stack((old_values, values[row])) * weights).sum(0))
            previous[request_id] = (values[row].clone(), gates[row].clone())
        graph.replay()
        torch.cuda.synchronize()
        if step % 2 == 0:
            assert output.count_nonzero() == 0
            assert torch.all(manager.get_main_buffer(1) == 73)
        else:
            # Native pooling rounds the reduced latent before model RMSNorm.
            expected = torch.stack(expected_rows).to(torch.bfloat16).float()
            expected *= torch.rsqrt(expected.square().mean(-1, keepdim=True) + 1e-6)
            expected = (expected * compressor.norm.weight.float()).to(torch.bfloat16)
            torch.testing.assert_close(output, expected, atol=0.02, rtol=0.02)
            slots = metadata.csa2_main_write_slots[1].long()
            torch.testing.assert_close(manager.get_main_buffer(1)[slots], pack_rows(output, "main"))
        # Main stores must never overwrite the adjacent index bytes.
        assert torch.all(manager.get_index_pages(1) == 59)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_odd_prefix_reuse_compression_matches_fresh():
    from types import SimpleNamespace

    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import (
        CSA2CacheManager,
        CSA2CacheRole,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.compressor import CSA2Compressor
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import BlockReuseConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    manager = CSA2CacheManager(
        KvCacheConfig(
            max_gpu_total_bytes=128 << 20,
            enable_block_reuse=True,
            enable_partial_reuse=True,
            enable_swa_scratch_reuse=True,
            block_reuse_config=BlockReuseConfig(policy="all_reusable"),
            dtype="fp8",
        ),
        CacheType.SELFKONLY,
        # This regression intentionally exercises the retained exact-cache
        # compatibility mode, including persisted FP32 odd-tail state.
        layout=CSA2Layout((2,), (0,), (0,)),
        num_layers=1,
        tokens_per_block=128,
        mapping=Mapping(),
        max_seq_len=512,
        max_batch_size=3,
        max_num_tokens=1024,
        dtype=DataType.BF16,
        vocab_size=8192,
    )
    metadata = CSA2TrtllmMetadata(max_num_requests=3, max_num_tokens=1024, kv_cache_manager=manager)
    compressor = CSA2Compressor(32, 512, 2, 1e-6).cuda()
    compressor.wkv_gate.weight.normal_(std=0.1)
    torch.manual_seed(671)
    hidden = torch.randn(130, 32, dtype=torch.bfloat16, device="cuda")
    tokens = list(range(129))

    def allocate(request_id, prefix, capacity):
        cache = manager._create_kv_cache(request_id, None, prefix)
        assert cache is not None
        assert manager._resume_and_restore(request_id, cache)
        assert cache.resize(capacity)
        manager._stream.synchronize()
        return cache

    def compress(request_id, start, values):
        _prepare(metadata, [SimpleNamespace(py_request_id=request_id)], [start], [len(values)])
        output = compressor(values, metadata.get_compression_batch(0))
        manager.write_swa(0, _swa(metadata, 0)[1], _values(compressor, values).bfloat16())
        manager.write_global(0, metadata.csa2_main_write_slots[0], output, output[:, :128])
        return output

    try:
        first = allocate(501, [], 129)
        compress(501, 0, hidden[:129])
        first.commit(tokens)
        torch.cuda.synchronize()
        manager.free_resources(SimpleNamespace(py_request_id=501))
        left = allocate(502, tokens + [7000], 130)
        right = allocate(503, tokens + [7001], 130)
        reused = left.num_committed_tokens
        assert reused == right.num_committed_tokens
        assert reused in (128, 129)
        print(
            f"CSA2 odd prefix: committed=129, actually_reused={reused}, recomputed={130 - reused}"
        )
        left_pages = manager.get_cache_indices(502, 0, CSA2CacheRole.GLOBAL)
        right_pages = manager.get_cache_indices(503, 0, CSA2CacheRole.GLOBAL)
        assert left_pages[1] != right_pages[1]
        pool = manager.get_buffers(0, CSA2CacheRole.GLOBAL)
        shared_before = pool[left_pages[0]].clone()
        right_before = pool[right_pages[1]].clone()
        continuation = compress(502, reused, hidden[reused:]).clone()
        torch.cuda.synchronize()
        # Publishing the completed odd-boundary pair must not modify either
        # the shared prefix page or another request's private writable suffix.
        torch.testing.assert_close(pool[left_pages[0]], shared_before, atol=0, rtol=0)
        torch.testing.assert_close(pool[right_pages[0]], shared_before, atol=0, rtol=0)
        torch.testing.assert_close(pool[right_pages[1]], right_before, atol=0, rtol=0)
        allocate(504, [], 130)
        fresh = compress(504, 0, hidden)
        torch.testing.assert_close(continuation[0], fresh[64], atol=0.02, rtol=0.02)
        values, gates = compressor.wkv_gate(hidden[128:]).float().split(512, dim=-1)
        expected = (values * gates.softmax(0)).sum(0).bfloat16().float()
        expected *= torch.rsqrt(expected.square().mean() + 1e-6)
        expected = (expected * compressor.norm.weight.float()).bfloat16()
        torch.testing.assert_close(continuation[0], expected, atol=0.02, rtol=0.02)
    finally:
        for request_id in list(manager.kv_cache_map):
            manager.free_resources(SimpleNamespace(py_request_id=request_id))
        manager.shutdown()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("start", [127, 128, 129])
@pytest.mark.parametrize("accepted_drafts", [0, 1, 4])
def test_chain_rewind_preserves_compressor_and_swa(start, accepted_drafts):
    _check_chain_rewind_preserves_compressor_and_swa(start, accepted_drafts, "fp8_ds_mla")


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("start,accepted_drafts", [(127, 0), (128, 1), (129, 4)])
def test_chain_rewind_preserves_ordinary_fp8_swa(start: int, accepted_drafts: int) -> None:
    _check_chain_rewind_preserves_compressor_and_swa(start, accepted_drafts, "fp8")


@torch.inference_mode()
def _check_chain_rewind_preserves_compressor_and_swa(
    start: int, accepted_drafts: int, kv_cache_dtype: str
) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.csa2.compressor import CSA2Compressor
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
        gather_rows,
        pack_rows,
        unpack_rows,
    )
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm.bindings import DataType, SamplingConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DraftTargetDecodingConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    spec = DraftTargetDecodingConfig(max_draft_len=4, speculative_model="attention-test-draft")
    manager = CSA2CacheManager(
        KvCacheConfig(
            max_gpu_total_bytes=128 << 20,
            enable_swa_scratch_reuse=True,
            dtype=kv_cache_dtype,
        ),
        CacheType.SELFKONLY,
        layout=CSA2Layout((2,), (0,), (0,)),
        num_layers=1,
        tokens_per_block=128,
        mapping=Mapping(),
        max_seq_len=512,
        max_batch_size=1,
        max_num_tokens=512,
        dtype=DataType.BF16,
        vocab_size=8192,
        spec_config=spec,
    )
    request = LlmRequest(
        request_id=71,
        max_new_tokens=32,
        input_tokens=list(range(start)),
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=512, kv_cache_manager=manager)
    metadata.is_spec_decoding_enabled = True
    compressor = CSA2Compressor(32, 512, 2, 1e-6).cuda()
    compressor.wkv_gate.weight.normal_(std=0.1)
    torch.manual_seed(719 + start + accepted_drafts)
    hidden = torch.randn(start + 5, 32, device="cuda", dtype=torch.bfloat16)
    projected_swa = []

    def compress(position, values, context=False):
        metadata.request_ids = [71]
        metadata.seq_lens = torch.tensor([len(values)], dtype=torch.int32)
        metadata.num_contexts = int(context)
        metadata.prompt_lens = [start]
        metadata.kv_cache_params = KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=[position]
        )
        metadata.prepare()
        output = compressor(values, metadata.get_compression_batch(0))
        swa = _values(compressor, values).bfloat16()
        projected_swa.append(swa.clone())
        manager.write_swa(0, _swa(metadata, 0)[1], swa)
        manager.write_global(0, metadata.csa2_main_write_slots[0], output, output[:, :128])
        return output

    try:
        assert manager.prepare_context(request)
        assert manager.resize_context(request, start)
        manager._stream.synchronize()
        compress(0, hidden[:start], context=True)
        cache = manager.kv_cache_map[71]
        assert cache.resize(start, start)
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        request.add_new_token(1000, 0)
        request.py_draft_tokens = [1001, 1002, 1003, 1004]
        assert manager.try_allocate_generation(request)
        manager._stream.synchronize()
        compress(start, hidden[start:])
        # The golden token is always retained; accepted_drafts counts only
        # subsequent draft tokens. The final sampled token is not cached yet.
        for offset in range(accepted_drafts + 1):
            request.add_new_token(1100 + offset, 0)
        request.py_num_accepted_draft_tokens = accepted_drafts
        request.py_rewind_len = 4 - accepted_drafts
        scheduled = ScheduledRequests()
        scheduled.generation_requests = [request]
        manager.update_resources(scheduled, metadata, 2)
        accepted_end = start + 1 + accepted_drafts
        assert cache.capacity == accepted_end
        continuation = torch.randn(2, 32, device="cuda", dtype=torch.bfloat16)
        assert cache.resize(accepted_end + 2)
        manager._stream.synchronize()
        actual = compress(accepted_end, continuation)
        pair = (
            torch.cat((hidden[accepted_end - 1 : accepted_end], continuation[:1]))
            if accepted_end % 2
            else continuation
        )
        values, gates = compressor.wkv_gate(pair).float().split(512, dim=-1)
        expected = (values * gates.softmax(0)).sum(0).bfloat16().float()
        expected *= torch.rsqrt(expected.square().mean() + 1e-6)
        expected = (expected * compressor.norm.weight.float()).bfloat16()
        torch.testing.assert_close(actual[0], expected, atol=0.02, rtol=0.02)
        assert torch.count_nonzero(actual[1]) == 0
        # Compare cache preservation against the exact projection inputs at
        # each publication boundary. Re-running GEMM at a different row count
        # can choose a different reduction schedule near BF16 rounding ties.
        retained = torch.cat(
            (projected_swa[0], projected_swa[1][: 1 + accepted_drafts], projected_swa[2][:1])
        )[-128:]
        pool = manager.get_swa_buffer(0)
        slots = _swa(metadata, 0)[0][0]
        if kv_cache_dtype == "fp8":
            assert manager.swa_cache_format == "swa_fp8"
            assert pool.shape[1] == 512
            expected_bytes = (
                retained.float().clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
            )
            retained_slots = slots[-len(retained) :]
            assert (retained_slots >= 0).all()
            torch.testing.assert_close(pool[retained_slots.long()], expected_bytes, atol=0, rtol=0)
            swa_reference = expected_bytes.view(torch.float8_e4m3fn).bfloat16()
        else:
            assert manager.swa_cache_format == "swa"
            assert pool.shape[1] == 528
            swa_reference = unpack_rows(pack_rows(retained, "swa"), 512, "swa")
        gathered = gather_rows(pool, slots, 512, manager.swa_cache_format)
        torch.testing.assert_close(gathered[-len(retained) :], swa_reference, atol=0, rtol=0)
    finally:
        manager.free_resources(request)
        manager.shutdown()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_temporal_prior_identity_rewind_and_replay(manager_requests):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    manager, requests = manager_requests
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=8, kv_cache_manager=manager)
    metadata.is_cuda_graph = True
    resets = []
    metadata.register_indexer_reset(1, lambda: resets.append(True))

    def prepare(ordered, positions):
        metadata.request_ids = [request.py_request_id for request in ordered]
        metadata.seq_lens = torch.ones(2, dtype=torch.int32)
        metadata.num_contexts = 0
        metadata.prompt_lens = [257, 257]
        metadata.kv_cache_params = KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=positions
        )
        metadata.prepare()
        return metadata.prepare_indexer_prior(1, 4)

    prior = prepare(requests, [0, 0])
    assert torch.all(prior == -1)
    assert metadata.csa2_indexer_prior_capacity[1].shape == (8, 4)
    selected = torch.arange(8, device="cuda", dtype=torch.int32).view(2, 4)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        metadata.publish_indexer_prior(1, selected)
    graph.replay()
    prior = prepare(requests, [1, 1])
    torch.testing.assert_close(prior, selected)
    reset_count = len(resets)
    graph.replay()
    prior = prepare(requests[::-1], [2, 2])
    torch.testing.assert_close(prior, selected.flip(0))
    assert len(resets) > reset_count
    graph.replay()
    # A rewind must not carry a rejected/future query's temporal hint.
    assert torch.all(prepare(requests[::-1], [1, 1]) == -1)
    graph.replay()
    old_epoch = manager.request_epoch(requests[0].py_request_id)
    manager.free_resources(requests[0])
    assert manager.prepare_context(requests[0])
    assert manager.resize_context(requests[0], requests[0].context_chunk_size)
    assert manager.request_epoch(requests[0].py_request_id) != old_epoch
    assert torch.all(prepare(requests, [2, 2])[0] == -1)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_retained_metadata_buffers_and_workspace_accounting(manager_requests):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata

    manager, requests = manager_requests
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    for length in (1, 2, 3, 4):
        _prepare(metadata, requests, [0, 0], [length, length])
    eager_keys = [key for key in metadata._csa2_buffers if not key[-1]]
    assert len({key[0] for key in eager_keys}) == len(eager_keys)
    frame = metadata.get_query_tile_metadata(
        torch.zeros(2, 8, 512, device="cuda", dtype=torch.bfloat16), 17
    )
    before = metadata.get_workspace_bytes()
    metadata._csa2_buffers["alias", (), torch.bfloat16, False] = frame.swa_pool.view(-1)
    assert metadata.get_workspace_bytes() == before
    extra = torch.empty(129, device="cuda", dtype=torch.uint8)
    metadata._csa2_buffers["extra", (129,), torch.uint8, False] = extra
    assert metadata.get_workspace_bytes() == before + extra.untyped_storage().nbytes()
    # Exact sum of the graph descriptor allocations: block table (and on SM100/SM103 its
    # masked-page copy), contexts, visible lengths, request contexts, page validity, radix
    # scratch and one schedule. Index rows are read from the owner's cache pages in place,
    # so no page copies are retained.
    table_bytes = 8 if is_blackwell_datacenter() else 4
    expected = 4 * (1 * (table_bytes + 1) + 12 + 80 * 32) + (148 + 1) * 8
    assert metadata.workspace_reservation_bytes(2, 4, 64, 32, 148) == expected


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="CSA2 PrimTS requires SM100, SM103 or SM107",
)
@torch.inference_mode()
def test_prims_ts_metadata_plan_cache_reuse_and_workspace(
    manager_requests: tuple[CSA2CacheManager, list[LlmRequest]],
) -> None:
    from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_metadata import (
        prepare_prims_ts_metadata,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2BackendForwardArgs
    from tensorrt_llm._torch.attention.backends.sparse.csa2.prims_ts import (
        CSA2PrimsTS,
        _PrimsTSMetadata,
    )

    from .test_backend import _backend, _cache_tensors, _decoded_reference, _inputs

    rows, width = 4, 17
    source_rows = [
        [7, 0, -1, 4, 0, 7, -1, 16, 24, 31, 26] + [-1] * 6,
        [0, 8] * 8 + [0],
        [64, 2**32, 2**40, -4] + list(range(13)),
        [-1, 0, 1] + [-1] * 14,
    ]
    page_rows = [[1, 0, 2**61, -1], [0, -1, 2, 3]]
    request_rows, visible_rows = [0, 1, -1, 2], [27, 13, 17, 17]
    for mapped in (False, True):
        selection_storage = torch.full((rows, width + 5), -1, device="cuda", dtype=torch.int64)
        selection = selection_storage[:, :width]
        selection.copy_(torch.tensor(source_rows, device="cuda", dtype=torch.int64))
        storages = [
            torch.full((rows, width + 7), 91, device="cuda", dtype=torch.int32) for _ in range(2)
        ]
        compact = _PrimsTSMetadata(
            storages[0][:, :width],
            torch.full((rows,), -91, device="cuda", dtype=torch.int32),
            storages[1][:, :width],
            torch.full((rows,), -91, device="cuda", dtype=torch.int32),
        )
        inputs = CSA2BackendForwardArgs(
            swa_pool=torch.empty(64, 528, device="cuda", dtype=torch.uint8),
            swa_indices=selection,
            main_pool=torch.empty(64, 288, device="cuda", dtype=torch.uint8),
            topk_indices=selection,
            main_mapping=(
                torch.tensor(page_rows, device="cuda", dtype=torch.int64),
                8,
                25,
                torch.tensor(request_rows, device="cuda"),
                torch.tensor(visible_rows, device="cuda"),
            )
            if mapped
            else None,
        )
        prepare_prims_ts_metadata(inputs, compact)
        for is_main, indices, lengths in (
            (False, compact.indices, compact.lengths),
            (True, compact.extra_indices, compact.extra_lengths),
        ):
            selected = []
            for row, values in enumerate(source_rows):
                physical = []
                for index in values:
                    if is_main and mapped:
                        request = request_rows[row]
                        if not (
                            0 <= request < len(page_rows)
                            and 0 <= index < min(visible_rows[row], 25)
                        ):
                            continue
                        page = page_rows[request][index // 8]
                        if page < 0:
                            continue
                        index = page * 8 + index % 8
                    if 0 <= index < 64:
                        physical.append(index)
                selected.append(physical)
            expected = torch.tensor(
                [values + [-1] * (width - len(values)) for values in selected], dtype=torch.int32
            )
            torch.testing.assert_close(indices.cpu(), expected, atol=0, rtol=0)
            assert lengths.tolist() == [len(values) for values in selected]
        # A SWA-only refresh rewrites the SWA list alone; the MAIN list keeps its contents.
        main_list = (compact.extra_indices.clone(), compact.extra_lengths.clone())
        selection.fill_(-1)
        selection[:, 3] = torch.arange(rows, device="cuda")
        prepare_prims_ts_metadata(inputs, compact, swa_only=True)
        assert compact.lengths.tolist() == [1] * rows
        assert compact.indices[:, 0].tolist() == list(range(rows))
        assert bool((compact.indices[:, 1:] == -1).all())
        torch.testing.assert_close(compact.extra_indices, main_list[0], atol=0, rtol=0)
        torch.testing.assert_close(compact.extra_lengths, main_list[1], atol=0, rtol=0)
        with pytest.raises(ValueError, match="SWA-only"):
            prepare_prims_ts_metadata(
                inputs,
                compact,
                marks=torch.zeros(1, device="cuda", dtype=torch.uint8),
                swa_only=True,
            )
        selection.fill_(-1)
        inputs.main_pool = inputs.topk_indices = inputs.main_mapping = None
        prepare_prims_ts_metadata(inputs, compact)
        assert compact.lengths.tolist() == compact.extra_lengths.tolist() == [0] * rows
        assert bool((compact.indices == -1).all()) and bool((compact.extra_indices == -1).all())
        assert all(bool((storage[:, width:] == 91).all()) for storage in storages)

    torch.manual_seed(493)
    manager, requests = manager_requests
    source = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=8, kv_cache_manager=manager)
    graph_clones = [source.create_cuda_graph_metadata(batch_size) for batch_size in (2, 1)]
    query_tiles = source._csa2_query_tiles
    arenas = source._csa2_prims_ts_arenas
    assert not query_tiles and not arenas
    assert not source.is_cuda_graph
    assert graph_clones[0] is not graph_clones[1]
    for clone in graph_clones:
        assert clone is not source and clone.is_cuda_graph
        assert clone._csa2_query_tiles is query_tiles
        assert clone._csa2_prims_ts_arenas is arenas
    _prepare(source, requests, [0, 0], [1, 1])
    _prepare(graph_clones[0], requests, [0, 0], [1, 1])
    _prepare(graph_clones[1], requests[:1], [0], [1])
    q = torch.randn(2, 64, 512, device="cuda", dtype=torch.bfloat16)
    swa = torch.randn(2, 128, 512, device="cuda", dtype=torch.bfloat16)
    main = torch.randn(2, 512, 512, device="cuda", dtype=torch.bfloat16)
    swa_valid = torch.ones(2, 128, device="cuda", dtype=torch.bool)
    main_valid = torch.ones(2, 512, device="cuda", dtype=torch.bool)
    sink = torch.linspace(-1, 1, 64, device="cuda")
    args = _inputs(q, swa, main, swa_valid, main_valid, sink)
    args.output = torch.empty_like(q).flatten(1)
    frame = graph_clones[0].get_query_tile_metadata(q, 512, kv_input_mode="packed")
    assert next(iter(query_tiles.values())) is frame
    assert frame.fmha_plan_caches["csa2_prims_ts_arenas"] is arenas
    baseline = source.get_workspace_bytes()
    attn = _backend(64, compute_backend="prims_ts")
    CSA2PrimsTS(attn).forward_generation(q.flatten(1), frame, args)
    cache = frame.fmha_plan_caches["csa2_prims_ts"]
    assert len(cache) == 1
    record = next(iter(cache.values()))
    assert record["metadata"]._fields == ("indices", "lengths", "extra_indices", "extra_lengths")
    assert not any(hasattr(frame, name) for name in ("swa_pool", "extra_pool", "shared_pool"))
    arena = record["arena"]
    arena_bytes = frame._workspace_storage_bytes([arena])
    assert arena_bytes == (
        arena["workspace"].untyped_storage().nbytes()
        + 4 * arena["capacity"] * (frame.num_sparse_topk + 2)
    )
    assert frame._workspace_storage_bytes([record]) == arena_bytes
    pointers = tuple(tensor.data_ptr() for tensor in _cache_tensors(cache))
    assert pointers and frame._workspace_storage_bytes([cache]) > 0
    retained = source.get_workspace_bytes()
    assert retained > baseline
    # A new helper must reuse metadata-owned plans rather than plan again.
    helper = CSA2PrimsTS(attn)
    output = helper.forward_generation(q.flatten(1), frame, args)
    assert next(iter(cache.values())) is record
    assert tuple(tensor.data_ptr() for tensor in _cache_tensors(cache)) == pointers
    assert source.get_workspace_bytes() == retained
    torch.testing.assert_close(
        output.view_as(q),
        _decoded_reference(q, args, swa_valid, main_valid, sink),
        atol=0.03,
        rtol=0.03,
    )
    # Count plan aliases once across the root and its retained query frames.
    root_cache = source.fmha_plan_caches["csa2_prims_ts"] = {"tile_alias": cache}
    assert source.get_workspace_bytes() == retained
    extra = torch.empty(129, device="cuda", dtype=torch.uint8)
    root_cache["extra"] = extra
    assert source.get_workspace_bytes() == retained + extra.untyped_storage().nbytes()
    root_cache["extra_alias"] = extra.view(-1)
    assert source.get_workspace_bytes() == retained + extra.untyped_storage().nbytes()

    other_frame = graph_clones[1].get_query_tile_metadata(q[:1], 512, kv_input_mode="packed")
    assert other_frame is not frame
    assert other_frame.fmha_plan_caches["csa2_prims_ts_arenas"] is arenas
    other_args = _inputs(q[:1], swa[:1], main[:1], swa_valid[:1], main_valid[:1], sink)
    other_args.output = torch.empty_like(q[:1]).flatten(1)
    helper.forward_generation(q[:1].flatten(1), other_frame, other_args)
    other_record = next(iter(other_frame.fmha_plan_caches["csa2_prims_ts"].values()))
    assert other_record["arena"] is record["arena"]
    assert len(arenas) == 1
    assert next(iter(arenas.values())) is record["arena"]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        assert graph_clones[0].get_query_tile_metadata(q, 512, kv_input_mode="packed") is frame
        captured = helper.forward_generation(q.flatten(1), frame, args)
    torch.cuda.current_stream().wait_stream(stream)
    assert captured.data_ptr() == args.output.data_ptr()
    assert not source.is_cuda_graph
    _prepare(source, requests, [0, 0], [2, 1])
    eager_q = torch.randn(3, 64, 512, device="cuda", dtype=torch.bfloat16)
    eager = source.get_query_tile_metadata(eager_q, 512, query_start=0, kv_input_mode="packed")
    eager_swa = torch.randn(3, 128, 512, device="cuda", dtype=torch.bfloat16)
    eager_main = torch.randn(3, 512, 512, device="cuda", dtype=torch.bfloat16)
    eager_args = _inputs(
        eager_q,
        eager_swa,
        eager_main,
        torch.ones(3, 128, device="cuda", dtype=torch.bool),
        torch.ones(3, 512, device="cuda", dtype=torch.bool),
        sink,
    )
    eager_args.attention_input_type = AttentionInputType.context_only
    helper.forward_context(eager_q.flatten(1), eager, eager_args)
    eager_record = next(iter(eager.fmha_plan_caches["csa2_prims_ts"].values()))
    assert eager_record["arena"] is record["arena"]
    assert any(tile is frame for tile in query_tiles.values())
    assert frame._csa2_graph_reserved

    # Target/draft field restores retain shared owner tables and their children.
    target_fields = source._cache_dependent_fields()
    assert "_csa2_query_tiles" not in target_fields
    assert "_csa2_prims_ts_arenas" not in target_fields
    retained_tiles = dict(query_tiles)
    for fields in ({}, target_fields):
        source._restore_cache_fields(fields)
        for metadata in (source, *graph_clones):
            assert metadata._csa2_query_tiles is query_tiles
            assert metadata._csa2_prims_ts_arenas is arenas
        assert query_tiles.keys() == retained_tiles.keys()
        assert all(query_tiles[key] is tile for key, tile in retained_tiles.items())
        assert len(arenas) == 1
        assert next(iter(arenas.values())) is record["arena"]
    graph.replay()
    torch.testing.assert_close(
        captured.view_as(q),
        _decoded_reference(q, args, swa_valid, main_valid, sink),
        atol=0.03,
        rtol=0.03,
    )
    assert frame.fmha_plan_caches["csa2_prims_ts"] is cache
    assert tuple(tensor.data_ptr() for tensor in _cache_tensors(cache)) == pointers


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_pageable_metadata_uploads_feed_captured_consumer(manager_requests):
    dtype = torch.int64
    manager, _ = manager_requests
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=8, kv_cache_manager=manager)
    metadata.is_cuda_graph = True
    width, steps = 257, 64
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        buffer = metadata._copy_csa2_tensor(
            "pageable_lifetime", torch.zeros(width, dtype=dtype, device="cpu")
        )
        address = buffer.data_ptr()
        consumed = torch.empty_like(buffer)
        snapshots = torch.empty((steps, width), dtype=dtype, device=buffer.device)
        for _ in range(2):
            torch.add(buffer, 7, out=consumed)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            torch.add(buffer, 7, out=consumed)
        for step in range(steps):
            backing = torch.arange(width, dtype=dtype, device="cpu") + step * width
            if step % 2:
                # Match strided CPU metadata views such as reads[:, -1].
                columns = torch.empty((width, 2), dtype=dtype, device="cpu")
                columns[:, 0].copy_(backing)
                backing = columns
                del columns
                value = backing[:, 0]
                assert value.stride() == (2,)
            else:
                value = backing
            assert not value.is_pinned()
            updated = metadata._copy_csa2_tensor("pageable_lifetime", value)
            assert updated.data_ptr() == address
            del value, backing
            # Encourage immediate pageable allocation reuse before the consumer.
            # This storage is neither retained nor used as a pinned transfer source.
            torch.full((width,), -1, dtype=dtype, device="cpu")
            torch.full((width, 2), -1, dtype=dtype, device="cpu")
            graph.replay()
            snapshots[step].copy_(consumed)
    # No reads or explicit synchronization occurred between queued uploads.
    stream.synchronize()
    expected = torch.arange(steps * width, dtype=dtype, device="cpu").reshape(steps, width) + 7
    torch.testing.assert_close(snapshots.cpu(), expected, atol=0, rtol=0)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_representable_draft_switch_restores_target_fields(manager_requests):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.speculative.interface import (
        prepare_attn_metadata_for_draft_replay,
        restore_attn_metadata_after_draft_replay,
    )
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    target, requests = manager_requests
    draft = CSA2CacheManager(
        KvCacheConfig(max_gpu_total_bytes=128 << 20, dtype="fp8"),
        CacheType.SELFKONLY,
        layout=target.layout,
        num_layers=len(target.layout.compress_ratios),
        tokens_per_block=128,
        mapping=Mapping(),
        max_seq_len=512,
        max_batch_size=2,
        max_num_tokens=1024,
        dtype=DataType.BF16,
        vocab_size=1024,
        is_draft=True,
    )
    try:
        for request in requests:
            assert draft.prepare_context(request)
            assert draft.resize_context(request, request.context_chunk_size)
        draft._stream.synchronize()
        metadata = CSA2TrtllmMetadata(
            max_num_requests=2,
            max_num_tokens=1024,
            kv_cache_manager=target,
            draft_kv_cache_manager=draft,
        )
        _prepare(metadata, requests, [0, 0], [1, 1])
        _assert_swa_cpu_reference(metadata, target, requests, [0, 0], [1, 1], [0, 0])
        target_reads = {
            layer: _swa(metadata, layer)[0].clone()
            for layer in range(len(target.layout.compress_ratios))
        }
        target_pages = dict(metadata._csa2_swa_page_tables)
        target_page_values = {layer: pages.clone() for layer, pages in target_pages.items()}
        target_positions = metadata.csa2_positions
        target_state = metadata.get_compression_batch(1).kv_state
        resets = []
        metadata.register_indexer_reset(1, lambda: resets.append("target"))
        saved = prepare_attn_metadata_for_draft_replay(metadata, draft)
        assert resets == ["target"]
        metadata.register_indexer_reset(1, lambda: resets.append("draft"))
        try:
            assert metadata.kv_cache_manager is draft
            for layer, pages in metadata._csa2_swa_page_tables.items():
                torch.testing.assert_close(
                    target_pages[layer], target_page_values[layer], atol=0, rtol=0
                )
            _assert_swa_cpu_reference(metadata, draft, requests, [0, 0], [1, 1], [0, 0])
        finally:
            restore_attn_metadata_after_draft_replay(metadata, saved)
        assert metadata.kv_cache_manager is target
        _assert_swa_cpu_reference(metadata, target, requests, [0, 0], [1, 1], [0, 0])
        for layer, expected in target_reads.items():
            torch.testing.assert_close(_swa(metadata, layer)[0], expected, atol=0, rtol=0)
        assert metadata.csa2_positions is target_positions
        assert metadata.get_compression_batch(1).kv_state is target_state
        assert resets == ["target", "target"]
        # A later draft switch restores its own cached callback/prior state;
        # contiguous identity must not suppress reset of shared emission state.
        saved = prepare_attn_metadata_for_draft_replay(metadata, draft)
        assert resets[-2:] == ["target", "draft"]
        restore_attn_metadata_after_draft_replay(metadata, saved)
        assert resets[-1] == "target"
        # Legacy direct manager rebinding remains legal: metadata-owned backing
        # is refreshed from the new manager rather than rejected or redirected.
        metadata.draft_kv_cache_manager = None
        for current in (draft, target):
            metadata.kv_cache_manager = current
            _prepare(metadata, requests, [0, 0], [1, 1])
            _assert_swa_cpu_reference(metadata, current, requests, [0, 0], [1, 1], [0, 0])
    finally:
        for request in requests:
            draft.free_resources(request)
        draft.shutdown()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_speculative_contract_rejects_unrepresentable_paths():
    from types import SimpleNamespace

    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager

    def construct(spec):
        return CSA2CacheManager(
            None, None, num_layers=1, tokens_per_block=128, mapping=None, spec_config=spec
        )

    with pytest.raises(NotImplementedError, match="token trees"):
        construct(SimpleNamespace(is_linear_tree=False))
    with pytest.raises(NotImplementedError, match="virtual draft layers"):
        construct(
            SimpleNamespace(
                is_linear_tree=True,
                spec_dec_mode=SimpleNamespace(is_mtp_eagle_one_model=lambda: True),
            )
        )
    manager = object.__new__(CSA2CacheManager)
    with pytest.raises(NotImplementedError, match="relocation indices"):
        manager.update_resources(
            SimpleNamespace(
                generation_requests=[SimpleNamespace(py_num_accepted_draft_tokens_indices=[1, 3])]
            )
        )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "manager_requests",
    [{"scratch": True}, {"scratch": False}],
    indirect=True,
    ids=["scratch", "no_scratch"],
)
def test_batch_page_tables_match_per_request_converters(manager_requests):
    """One device conversion of every per-layer table equals the per-request converters,
    with and without SWA scratch; host allocation queries follow the converted pages."""
    manager, requests = manager_requests
    ids = [request.py_request_id for request in requests]
    specs = list(manager._batch_page_index)
    width = manager.max_blocks_per_seq
    expected = [
        [list(manager.get_cache_indices(request_id, layer, role))[:width] for request_id in ids]
        for layer, role in specs
    ]
    manager.compute_batch_page_tables(ids, 0)
    # The conversion reads a snapshot: rewriting the host rows before it runs
    # does not reach it.
    base = manager.host_kv_cache_block_offsets
    saved = base.clone()
    base.fill_(-1)
    converted = manager._batch_page_tables.cpu().numpy()
    base.copy_(saved)
    for index, spec in enumerate(specs):
        for row, pages in enumerate(expected[index]):
            assert converted[index, row].tolist() == pages + [-1] * (width - len(pages)), spec
    rows, columns = (grid.ravel() for grid in np.indices((len(ids), width + 1)))
    padded = np.pad(converted, ((0, 0), (0, 0), (0, 1)), constant_values=-1)
    np.testing.assert_array_equal(
        manager.batch_pages_allocated(specs, rows, columns, width), padded[:, rows, columns] >= 0
    )
    # The block offsets get the SWA tables converted in place, padding rows unmapped.
    swa = sum(manager.has_swa_cache(layer) for layer in manager.pp_layers)
    offsets = torch.full((swa, len(ids) + 1, 1, width), 7, dtype=torch.int32, device="cuda")
    manager.copy_batch_block_offsets(offsets, ids, 1, 0, len(ids) + 1)
    assert offsets[:, : len(ids), 0].cpu().tolist() == converted[:swa].tolist()
    assert torch.all(offsets[:, len(ids) :] == -1)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_temporal_prefill_seeds_first_decode(manager_requests, monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    manager, requests = manager_requests
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=8, kv_cache_manager=manager)
    _prepare(metadata, requests, [0, 0], [2, 2])
    assert metadata.prepare_indexer_prior(1, 4).shape == (0, 4)
    selected = torch.arange(16, dtype=torch.int32, device="cuda").view(4, 4)
    metadata.publish_indexer_prior(1, selected)
    metadata.seq_lens = torch.ones(2, dtype=torch.int32)
    metadata.num_contexts = 0
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[2, 2])
    metadata.prepare()
    torch.testing.assert_close(metadata.prepare_indexer_prior(1, 4), selected[[1, 3]])
    if torch.cuda.get_device_capability()[0] != 10:
        return  # Native FP4 paged descriptor coverage is validated on SM100.
    manager.get_index_pages(1).zero_()
    assert metadata.prepare_indexer(1) is metadata
    # Index pages are read in place through the owner's block table.
    assert metadata.csa2_indexer_k_cache.data_ptr() == manager.get_index_pages(1).data_ptr()
    valid = metadata.csa2_indexer_valid_pages
    visible_pages = -(-metadata.csa2_indexer_visible_lengths // INDEX_PAGE_ROWS)
    pages = torch.arange(valid.shape[1], device=valid.device)
    assert valid[pages[None, :] < visible_pages[:, None]].all()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_graph_workspace_is_independent_of_context_gather_cap(
    manager_requests: tuple[CSA2CacheManager, list[LlmRequest]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.params import csa2_indexer_logits_budget
    from tensorrt_llm._torch.metadata import KVCacheParams

    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Native FP4 paged descriptors require SM100-family GPUs")
    monkeypatch.setenv("TRTLLM_CSA2_COMPUTE_BACKEND", "trtllm")
    manager, requests = manager_requests
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=8, kv_cache_manager=manager)
    metadata.is_cuda_graph = True
    metadata.request_ids = [request.py_request_id for request in requests]
    metadata.seq_lens = torch.ones(2, dtype=torch.int32)
    metadata.num_contexts = 0
    metadata.prompt_lens = [257, 257]
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0, 0])
    metadata.prepare()
    manager.fp8_ctx_mla_kv_len_cap = 1
    metadata.prepare_indexer(1)
    metadata.prepare_indexer(3)
    arenas = list(metadata._csa2_indexer_workspaces.values())
    assert len(arenas) == 1
    assert arenas[0]["block_table"].shape[0] == metadata.max_num_requests
    expected = metadata._workspace_storage_bytes(arenas)
    assert expected > 0
    from tensorrt_llm._torch.pyexecutor._util import (
        get_attention_workspace_bytes_per_token,
        get_attention_workspace_fixed_bytes,
        get_attention_workspace_is_chunked_prefill_bounded,
    )

    layout = vars(manager.layout).copy()
    layout["sliding_window"] = layout.pop("window_size")
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            **layout, kv_lora_rank=448, qk_rope_head_dim=64, num_attention_heads=64
        ),
        sparse_attention_config=SimpleNamespace(algorithm="csa2", indexer_max_chunk_size=None),
        attn_backend="TRTLLM",
        quant_config=None,
        spec_config=None,
        max_num_tokens=8,
        max_seq_len=512,
    )
    assert not get_attention_workspace_is_chunked_prefill_bounded(model_config)
    # At this power-of-two geometry, eager and graph arenas have equal size.
    # Compare the estimator declaration against real retained GPU storage, plus
    # one prefill group's FP32 logits (padded to 16 rows x 512 columns even
    # under a sub-tile budget) and block maxima. Per attended token, the ratio-1 owner's
    # shared bank stages a BF16 row and a selection word, and one indexer group
    # gathers a 69-byte key; neither depends on the logits budget.
    rate = 512 * 2 + 4 + 69
    logits = 16 * 512
    for budget in (1 << 31, 1024):
        monkeypatch.setenv("TLLM_INDEXER_MQA_LOGITS_ELEM_BUDGET", str(budget))
        assert get_attention_workspace_fixed_bytes(
            model_config,
            Mapping(),
            max_batch_size=2,
            max_num_tokens=8,
            max_seq_len=512,
            enable_cuda_graph=True,
        ) == 2 * expected + 4 * (logits + logits // 8) + 4 * (2 * 512 + 2 * 512 // 8)
        assert get_attention_workspace_bytes_per_token(model_config, Mapping()) == rate

    monkeypatch.setattr(CSA2TrtllmMetadata, "workspace_reservation_bytes", lambda *a, **kw: 0)
    model_config.extra_attrs = {}
    monkeypatch.setenv("TLLM_INDEXER_MQA_LOGITS_ELEM_BUDGET", str(1 << 28))
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    wide = partial(
        get_attention_workspace_fixed_bytes,
        model_config,
        Mapping(),
        max_batch_size=512,
        max_num_tokens=512,
        max_seq_len=1 << 20,
        enable_cuda_graph=False,
    )
    prefill, decode = 1 << 30, 2 << 30
    assert wide() == (prefill + decode) * 9 // 8
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    assert wide() == prefill * 9 // 8
    assert wide(enable_cuda_graph=True) == (prefill + decode) * 9 // 8
    metadata.csa2_request_query_ranges = [(0, 8192)]
    metadata.csa2_num_context_requests = 1
    metadata.csa2_request_start_positions = [253952]
    metadata.csa2_global_max_positions = {1: 131072, 3: 262144}
    manager.indexer_logits_budget = csa2_indexer_logits_budget(model_config)
    metadata._prepare_indexer_plans(lambda _, rows: rows)
    assert [group.hi - group.lo for group in metadata.csa2_indexer_groups[3]] == [1024] * 8
    model_config.modeling_v2_target = object()
    assert wide() == (prefill + decode) * 9 // 8
    model_config.extra_attrs["csa2_context_swa_layer_limit"] = 1
    assert wide() == prefill * 9 // 8


@pytest.fixture
def compressed_prefill_metadata(monkeypatch: pytest.MonkeyPatch) -> CSA2TrtllmMetadata:
    monkeypatch.setattr(CSA2TrtllmMetadata, "indexer_sm", 100)
    metadata = object.__new__(CSA2TrtllmMetadata)
    metadata.is_cuda_graph = False
    metadata.csa2_num_context_requests = 1
    metadata.csa2_request_start_positions = (1_032_192,)
    metadata.csa2_global_max_positions = {0: 524_288}
    return metadata


def _compressed_prefill_groups(
    metadata: CSA2TrtllmMetadata, rank: int, budget: int, *, attention_dp: bool = False
) -> list[CSA2IndexerGroup]:
    # Simulate each rank without an MPI process group or a CUDA device mesh.
    metadata.mapping = SimpleNamespace(
        tp_size=8, tp_rank=rank, cp_size=1, enable_attention_dp=attention_dp
    )
    metadata.kv_cache_manager = SimpleNamespace(
        layout=CSA2Layout((2,), (0,), (0,)), indexer_logits_budget=budget
    )
    metadata._prepare_indexer_plans(lambda _, rows: rows)
    return metadata.csa2_indexer_groups[0]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "budget,count,tiles",
    [
        (1 << 29, 8_225, 2),  # Only the last rank needs a second tile.
        (1 << 23, 16_257, 128),  # Keep the one-row remainder sharded.
        (1_028 * 520_193, 8_194, 2),  # Both row and column padding affect the tile limit.
        (1 << 29, 8192, 1),
    ],
)
def test_compressed_prefill_tiles_fit_last_rank(
    compressed_prefill_metadata: CSA2TrtllmMetadata, budget: int, count: int, tiles: int
) -> None:
    metadata = compressed_prefill_metadata
    metadata.csa2_request_query_ranges = ((0, count),)
    (group,) = _compressed_prefill_groups(metadata, 7, budget)
    assert group.sizes is not None
    assert (group.lo, group.hi) == (7 * count // 8, count)
    width = (metadata.csa2_request_start_positions[0] + count) // 2
    assert group.width == group.keys == width
    assert group.descriptors is not None
    assert group.descriptors.tolist() == [[0, width, 0, group.lo, 0]]
    rows = group.hi - group.lo
    step = min(rows, group.fallback_rows or rows)
    assert ceil_div(rows, step) == tiles
    assert pad_up(step, 4) * pad_up(width, 256) <= budget


@pytest.mark.cpu_only
def test_compressed_prefill_preserves_sharded_peak(
    compressed_prefill_metadata: CSA2TrtllmMetadata,
) -> None:
    metadata = compressed_prefill_metadata
    metadata.csa2_request_start_positions = (491_520,)
    metadata.csa2_request_query_ranges = ((0, 32_768),)
    (group,) = _compressed_prefill_groups(metadata, 7, 1 << 31)
    # Four groups of 8,192 queries already split into 1,024 rows per rank.
    assert group.sizes == [4096] * 8
    assert group.width == 262_144
    assert group.fallback_rows == 1024


@pytest.mark.cpu_only
@pytest.mark.parametrize("with_decode", [False, True])
def test_compressed_prefill_has_one_gather_with_different_rank_budgets(
    compressed_prefill_metadata: CSA2TrtllmMetadata, with_decode: bool
) -> None:
    metadata = compressed_prefill_metadata
    metadata.csa2_request_query_ranges = ((0, 16_304),)
    if with_decode:
        # The native decode path owns the last row.
        metadata.csa2_request_start_positions += (32_768,)
        metadata.csa2_request_query_ranges += ((16_304, 16_305),)
    for rank in (0, 7):
        budget = 1 << 31 if rank == 0 else 1 << 29
        (group,) = _compressed_prefill_groups(metadata, rank, budget)
        assert group.is_prefill
        assert (group.first, group.last, group.sizes) == (0, 16_304, [2038] * 8)
        assert (group.lo, group.hi) == (rank * 2038, (rank + 1) * 2038)
        assert ceil_div(2038, group.fallback_rows or 2038) == (1 if rank == 0 else 2)


@pytest.mark.cpu_only
def test_compressed_prefill_assigns_equal_requests_to_separate_ranks(
    compressed_prefill_metadata: CSA2TrtllmMetadata,
) -> None:
    metadata = compressed_prefill_metadata
    metadata.csa2_num_context_requests = 8
    metadata.csa2_request_start_positions = (1_047_552,) * 8
    metadata.csa2_request_query_ranges = tuple((i * 1024, (i + 1) * 1024) for i in range(8))
    (group,) = _compressed_prefill_groups(metadata, 3, 1 << 29)
    assert group.sizes == [1024] * 8
    assert (group.lo, group.hi) == (3072, 4096)
    assert group.descriptors is not None
    assert group.descriptors.tolist() == [[3, 524_288, 0, 3072, 0]]


@pytest.mark.cpu_only
def test_compressed_prefill_keeps_small_mixed_prefixes_on_one_rank_per_request(
    compressed_prefill_metadata: CSA2TrtllmMetadata,
) -> None:
    metadata = compressed_prefill_metadata
    metadata.csa2_num_context_requests = 8
    metadata.csa2_request_query_ranges = tuple((i * 1024, (i + 1) * 1024) for i in range(8))
    metadata.csa2_request_start_positions = (64_512, 31_744, 15_360, 7_168) * 2
    for rank in (0, 7):
        budget = 1 << 29 if rank == 0 else 1 << 31
        (group,) = _compressed_prefill_groups(metadata, rank, budget)
        assert group.sizes == [1024] * 8
        assert group.descriptors is not None
        width = (metadata.csa2_request_start_positions[rank] + 1024) // 2
        assert group.descriptors.tolist() == [[rank, width, 0, rank * 1024, 0]]

    # A longer first prefix makes the same row split unbalanced.
    metadata.csa2_request_start_positions = (130_048,) + metadata.csa2_request_start_positions[1:]
    (group,) = _compressed_prefill_groups(metadata, 0, 1 << 29)
    assert group.sizes is not None
    assert group.sizes[0] < 1024
    assert sum(group.sizes) == 8192


@pytest.mark.cpu_only
def test_compressed_prefill_balances_packed_prefixes(
    compressed_prefill_metadata: CSA2TrtllmMetadata,
) -> None:
    metadata = compressed_prefill_metadata
    metadata.csa2_num_context_requests = 2
    metadata.csa2_request_start_positions = (1_044_480, 126_976)
    metadata.csa2_request_query_ranges = ((0, 4096), (4096, 8192))
    groups = []
    for rank in range(8):
        (group,) = _compressed_prefill_groups(metadata, rank, 1 << 29)
        groups.append(group)
    sizes = [group.hi - group.lo for group in groups]
    cursor = 0
    for group in groups:
        assert (group.first, group.last, group.sizes) == (0, 8192, sizes)
        assert group.lo == cursor < group.hi
        cursor = group.hi
        descriptors = []
        keys = work = 0
        for request, width in enumerate((524_288, 65_536)):
            start = max(group.lo, request * 4096)
            stop = min(group.hi, (request + 1) * 4096)
            if start < stop:
                descriptors.append([request, width, keys, start, start - group.lo])
                keys += width
                work += (stop - start) * width
        assert group.descriptors is not None
        assert group.descriptors.tolist() == descriptors
        assert group.keys == keys
        ideal = 4096 * (524_288 + 65_536) // 8
        assert abs(work - ideal) <= 524_288
    assert cursor == 8192


@pytest.mark.cpu_only
def test_compressed_prefill_local_tiles_follow_prefix_width(
    compressed_prefill_metadata: CSA2TrtllmMetadata,
) -> None:
    metadata = compressed_prefill_metadata
    metadata.csa2_num_context_requests = 2
    metadata.csa2_request_start_positions = (1_048_572, 0)
    metadata.csa2_request_query_ranges = ((0, 4), (4, 8196))
    (group,) = _compressed_prefill_groups(metadata, 0, 1 << 29)
    assert (group.lo, group.hi, group.fallback_rows) == (0, 580, 8)
    # Only the first tile touches the wide prefix. Its last four rows belong to request 1.
    assert group.score_tiles == [(0, 8, 524_288), (8, 580, 4096)]


@pytest.mark.cpu_only
def test_compressed_prefill_preserves_over_chunk_groups(
    compressed_prefill_metadata: CSA2TrtllmMetadata,
) -> None:
    metadata = compressed_prefill_metadata
    metadata.csa2_request_start_positions = (1_015_806,)
    metadata.csa2_request_query_ranges = ((0, 32_769),)
    groups = _compressed_prefill_groups(metadata, 3, 1 << 29)
    assert len(groups) > 1
    assert all(group.sizes is None for group in groups)
    assert sum(group.hi - group.lo for group in groups) == 32_769


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "count,threshold,attention_dp,graph",
    [
        (8191, 8192, False, False),
        (8192, -1, False, False),
        (8192, 8192, True, False),
        (8192, 8192, False, True),
    ],
)
def test_compressed_prefill_keeps_local_tiles(
    compressed_prefill_metadata: CSA2TrtllmMetadata,
    count: int,
    threshold: int,
    attention_dp: bool,
    graph: bool,
) -> None:
    metadata = compressed_prefill_metadata
    metadata.is_cuda_graph = graph
    metadata.indexer_q_split_threshold = threshold
    metadata.csa2_request_query_ranges = ((0, count),)
    groups = _compressed_prefill_groups(metadata, 3, 1 << 29, attention_dp=attention_dp)
    assert len(groups) == 8
    assert all(group.sizes is None for group in groups)
    assert sum(group.hi - group.lo for group in groups) == count
    if graph:
        for group in groups:
            assert group.descriptors is not None
            assert group.width == group.descriptors[0, 1] == 524_288


@pytest.mark.cpu_only
def test_selection_forward_key_names_one_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native staging, its shared bank and PrimTS's MAIN compaction share a group's first-layer
    work only within one forward: the same request metadata, cache manager, published index
    selections and staging epoch."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import selection_forward_key
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2BackendForwardArgs
    from tensorrt_llm._torch.attention.backends.sparse.csa2.prims_ts import CSA2PrimsTS

    source = SimpleNamespace(kv_cache_manager=object(), csa2_indices={}, _csa2_stage_epoch=3)
    key = selection_forward_key(source)
    assert selection_forward_key(source) == key
    for change in (
        lambda: setattr(source, "csa2_indices", {}),
        lambda: setattr(source, "_csa2_stage_epoch", source._csa2_stage_epoch + 1),
        lambda: setattr(source, "kv_cache_manager", object()),
    ):
        change()
        assert selection_forward_key(source) != key
        key = selection_forward_key(source)
    assert selection_forward_key(SimpleNamespace(**vars(source))) != key
    # PrimTS's MAIN compaction key names the forward the same way.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    pool, selections = torch.zeros(4, 288, dtype=torch.uint8), torch.zeros(2, 8, dtype=torch.int32)
    inputs = CSA2BackendForwardArgs(
        swa_pool=pool,
        swa_indices=selections,
        main_pool=pool,
        topk_indices=selections,
        stage_group=(1, 1, 0),
        state=SimpleNamespace(metadata=source),
    )
    group = CSA2PrimsTS._main_selection_group(inputs, 2)
    assert group[1 : 1 + len(key)] == key


@pytest.mark.cpu_only
@pytest.mark.parametrize("swa_only", [False, True])
@pytest.mark.parametrize("attention_dp", [False, True])
@pytest.mark.parametrize("enable_cuda_graph", [False, True])
@pytest.mark.parametrize("batch,draft_width,tokens,expected", [(2, 1, 8, 2), (8, 6, 32, 32)])
def test_prims_ts_workspace_reservation_honors_packed_sources_and_head_sharding(
    monkeypatch: pytest.MonkeyPatch,
    swa_only: bool,
    attention_dp: bool,
    enable_cuda_graph: bool,
    batch: int,
    draft_width: int,
    tokens: int,
    expected: int,
) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import backend, prims_ts
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_bank import (
        main_bank_reserved_rows,
        main_record_owners_reserved_rows,
        main_records_rows_limit,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import decode_capacity

    assert decode_capacity(batch, draft_width, tokens) == expected
    monkeypatch.setenv("TRTLLM_CSA2_COMPUTE_BACKEND", "auto")
    monkeypatch.setattr(backend, "is_sm_100f", lambda: True)
    monkeypatch.setattr(backend, "get_sm_version", lambda: 100)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=148, major=10, minor=0),
    )
    calls = []
    reserve = prims_ts.workspace_reservation_bytes
    monkeypatch.setattr(prims_ts, "_workspace_capacity", lambda *_: 4096)

    def provider_reserve(
        device: torch.device,
        heads: int,
        width: int,
        queries: int,
        generation_queries: int = 0,
        main_pool_rows: int = 0,
    ) -> int:
        calls.append((device, heads, width, queries, generation_queries, main_pool_rows))
        arena_bytes = 4096 + 4 * queries * (width + 2)
        # Widths with MAIN rows also retain the reserved rows of the device's context MAIN
        # bank and its one-byte row marks, and the selection bank of the largest generation
        # tile with its two INT32 index sets and an INT64 owner slot per MAIN pool row, up to
        # the reserved owner rows.
        bank_bytes = 0
        if width > 128:
            selections = generation_queries * (width - 128)
            bank_bytes = main_bank_reserved_rows() * 513 + 512 * min(
                max(selections, main_bank_reserved_rows()), main_records_rows_limit()
            )
            bank_bytes += 2 * 4 * selections
            bank_bytes += 8 * (min(main_pool_rows, main_record_owners_reserved_rows()) + 1)
        assert (
            reserve(
                device,
                heads,
                width,
                queries,
                generation_queries=generation_queries,
                main_pool_rows=main_pool_rows,
            )
            == arena_bytes + bank_bytes
        )
        return 101

    monkeypatch.setattr(prims_ts, "workspace_reservation_bytes", provider_reserve)
    layout = CSA2Layout((0,), (), ()) if swa_only else CSA2Layout((0, 1), (1,), (1,))
    config_layout = vars(layout).copy()
    config_layout["sliding_window"] = config_layout.pop("window_size")
    config = SimpleNamespace(
        pretrained_config=SimpleNamespace(**config_layout, num_attention_heads=128),
        sparse_attention_config=SimpleNamespace(use_fp8_staging=None),
        spec_config=SimpleNamespace(tokens_per_gen_step=draft_width) if draft_width > 1 else None,
        # PrimTS is the default only on the fp8 KV cache, which the model loader records here.
        extra_attrs={"kv_cache_dtype": "fp8"},
    )
    mapping = SimpleNamespace(enable_attention_dp=attention_dp, tp_size=2)
    kwargs = dict(
        max_batch_size=batch,
        max_num_tokens=tokens,
        max_seq_len=512,
        enable_cuda_graph=enable_cuda_graph,
    )
    automatic = backend.CSA2TrtllmAttention.runtime_workspace_fixed_bytes(config, mapping, **kwargs)
    widths = {128} if swa_only else {128, 640}
    assert {call[2] for call in calls} == widths
    assert len(calls) == len(widths)
    for device, heads, _, queries, generation_queries, main_pool_rows in calls:
        assert device == torch.device("cuda", 0)
        assert heads == (128 if attention_dp else 64)
        assert queries == tokens
        assert generation_queries == expected
        # max_batch_size requests of max_seq_len rows at the KV source's ratio of 1.
        assert main_pool_rows == (0 if swa_only else batch * 512)
    config.sparse_attention_config.use_fp8_staging = True
    native = backend.CSA2TrtllmAttention.runtime_workspace_fixed_bytes(config, mapping, **kwargs)
    assert automatic == native + 101 * len(widths)
    assert len(calls) == len(widths)
    # The other KV dtypes keep the native provider, so they reserve no PrimTS workspace.
    config.sparse_attention_config.use_fp8_staging = None
    for kv_cache_dtype in ("auto", "bfloat16", "fp8_ds_mla"):
        config.extra_attrs["kv_cache_dtype"] = kv_cache_dtype
        assert (
            backend.CSA2TrtllmAttention.runtime_workspace_fixed_bytes(config, mapping, **kwargs)
            == native
        )
    assert len(calls) == len(widths)
    # Where this process cannot run PrimTS, the fp8 KV cache fails at the reservation, before
    # any layer is built.
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import params

    config.extra_attrs["kv_cache_dtype"] = "fp8"
    monkeypatch.setattr(params, "csa2_prims_ts_unsupported_reason", lambda: "unsupported")
    with pytest.raises(RuntimeError, match="unsupported"):
        backend.CSA2TrtllmAttention.runtime_workspace_fixed_bytes(config, mapping, **kwargs)
    assert len(calls) == len(widths)


@pytest.fixture
def replay_metadata(monkeypatch):
    monkeypatch.setenv("TRTLLM_V41_DECODER_BOUNDED_REPLAY", "0")
    manager = _manager(4)
    for request_id in (71, 97):
        cache = manager._create_kv_cache(request_id, None, [])
        assert manager._resume_and_restore(request_id, cache)
        assert cache.resize(32)
    manager._stream.synchronize()
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=64, kv_cache_manager=manager)
    yield manager, metadata
    for request_id in list(manager.kv_cache_map):
        manager.free_resources(SimpleNamespace(py_request_id=request_id))
    manager.shutdown()


def _manager(window):
    return CSA2CacheManager(
        KvCacheConfig(max_gpu_total_bytes=64 << 20, enable_swa_scratch_reuse=True, dtype="fp8"),
        CacheType.SELFKONLY,
        num_layers=5,
        tokens_per_block=128,
        layout=CSA2Layout((0, 2, 2, 2, 1), (1, 4), (1, 2, 4), window_size=window, index_topk=4),
        max_seq_len=512,
        max_batch_size=2,
        max_num_tokens=512,
        mapping=Mapping(),
        dtype=DataType.BF16,
        vocab_size=8192,
    )


def _prepare_replay(metadata, prefixes, suffixes=None, *, decoder=False, ids=None):
    suffixes = [0] * len(prefixes) if suffixes is None else suffixes
    ranges = metadata.kv_cache_manager.get_swa_replay_ranges(prefixes, suffixes, decoder=decoder)
    metadata.request_ids = ids or [71, 97][: len(prefixes)]
    metadata.num_contexts = len(prefixes)
    metadata.seq_lens = torch.tensor([end - start for start, end in ranges], dtype=torch.int32)
    metadata.prompt_lens = [end for _, end in ranges]
    metadata.kv_cache_params = KVCacheParams(
        use_cache=True, num_cached_tokens_per_seq=[start for start, _ in ranges]
    )
    metadata.set_swa_bounded_replay(prefixes, decoder=decoder)
    metadata.prepare()
    return ranges


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_owner_source_selection_and_one_shot_reset(replay_metadata):
    manager, metadata = replay_metadata
    assert _prepare_replay(metadata, [5, 6], [3, 2]) == ((1, 8), (2, 8))
    # Ratio2 replays one raw odd tail plus suffix; ratio1 only projects suffix.
    assert metadata.csa2_global_source_indices[1].tolist() == [3, 4, 5, 6, 11, 12]
    assert metadata.csa2_global_source_indices[4].tolist() == [4, 5, 6, 11, 12]
    compression = metadata.get_compression_batch(1)
    assert compression.start_positions.tolist() == [4, 6]
    assert compression.cu_seq_lengths.tolist() == [0, 4, 6]
    assert compression.cu_compressed_lengths.tolist() == [0, 2, 3]
    assert set(metadata.csa2_global_source_indices) == {1, 4}
    assert [metadata.csa2_kv_sources[layer] for layer in (0, 1, 2, 3, 4)] == [None, 1, 1, 1, 4]
    for layer in range(5):
        reads = _swa(metadata, layer)[0]
        assert reads[0, :-1].tolist() == [-1, -1, -1]
        assert reads[7, :-1].tolist() == [-1, -1, -1]
    hidden = torch.randn(13, 32, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(
        metadata.select_global_source(1, hidden), hidden[[3, 4, 5, 6, 11, 12]]
    )
    with pytest.raises(ValueError, match="external source batch"):
        metadata.select_global_source(1, hidden, hidden)
    # A normal subsequent prepare consumes no stale replay floor or selector.
    metadata.seq_lens = torch.ones(2, dtype=torch.int32)
    metadata.num_contexts = 0
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[8, 8])
    metadata.prepare()
    assert metadata.csa2_replay_mode is None
    assert metadata.csa2_global_source_indices == {}
    assert metadata.csa2_replay_start_positions.tolist() == [0, 0]
    next_hidden = hidden[:2]
    assert metadata.select_global_source(1, next_hidden) is next_hidden


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_replay_graph_updates_values_but_rejects_shape_or_mode_change(replay_metadata):
    _, metadata = replay_metadata
    metadata.is_cuda_graph = True
    _prepare_replay(metadata, [5], [3])
    hidden = torch.randn(7, 32, device="cuda", dtype=torch.bfloat16)
    q = torch.zeros(7, 8, 512, device="cuda", dtype=torch.bfloat16)
    metadata.get_query_tile_metadata(q, 4, query_start=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        metadata.get_query_tile_metadata(q, 4, query_start=0)
        selected = metadata.select_global_source(1, hidden)
        positions = metadata.csa2_positions.clone()
        write_slots = metadata.csa2_main_write_slots[1].clone()
    # Same source/query shape at a different absolute hit position is valid.
    _prepare_replay(metadata, [7], [3], ids=[97])
    hidden.neg_()
    graph.replay()
    torch.testing.assert_close(selected, hidden[3:])
    torch.testing.assert_close(positions, torch.arange(3, 10, dtype=torch.int32, device="cuda"))
    torch.testing.assert_close(write_slots, metadata.csa2_main_write_slots[1])
    with pytest.raises(ValueError, match="fresh graph metadata"):
        metadata.prepare()
    with pytest.raises(ValueError, match="fresh graph metadata"):
        _prepare_replay(metadata, [6], [3])
    with pytest.raises(ValueError, match="fresh graph metadata"):
        _prepare_replay(metadata, [7], decoder=True)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
@pytest.mark.parametrize(
    "decoder_replay,encoder_replay,replay_start",
    [(False, False, 127), (True, False, 127), (True, True, 115)],
)
def test_replay_requires_first_window_row_to_be_physically_writable(
    monkeypatch, decoder_replay, encoder_replay, replay_start
):
    monkeypatch.setenv("TRTLLM_V41_DECODER_BOUNDED_REPLAY", str(int(decoder_replay)))
    monkeypatch.setenv("TRTLLM_V41_ENCODER_REPLAY", str(int(encoder_replay)))
    monkeypatch.setenv("TRTLLM_V41_BOUNDED_REPLAY_TOKENS", "140")
    manager = _manager(128)
    try:
        cache = manager._create_kv_cache(71, None, [])
        assert manager._resume_and_restore(71, cache)
        cache.enable_swa_scratch_reuse = False
        # Layer 0 keeps128..254 without Encoder replay; bounded Encoder replay
        # retains115..254, including the first writable recovery row.
        assert cache.resize(255, 255)
        manager._stream.synchronize()
        first_page = manager.get_cache_indices(71, 0, CSA2CacheRole.SWA)[0]
        assert (first_page >= 0) == encoder_replay
        metadata = CSA2TrtllmMetadata(
            max_num_requests=1, max_num_tokens=140, kv_cache_manager=manager
        )
        assert manager.get_swa_replay_ranges([255]) == ((replay_start, 255),)
        if encoder_replay:
            _prepare_replay(metadata, [255])
            assert metadata.csa2_positions[0].item() == replay_start
            _, write_slots, _ = _swa(metadata, 0)
            assert write_slots[0].item() == first_page * 128 + replay_start
        else:
            with pytest.raises(ValueError, match="reserve the complete replay range"):
                _prepare_replay(metadata, [255])
    finally:
        for request_id in list(manager.kv_cache_map):
            manager.free_resources(SimpleNamespace(py_request_id=request_id))
        manager.shutdown()


@pytest.mark.parametrize("query_width", [1, 3, 17])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("accepted_end", [128, 129, 130])
def test_live_endpoint_refreshes_query_slots_and_compressed_groups(
    monkeypatch, ratio, accepted_end, query_width
):
    # Base scheduler invalidation is orthogonal; exercise the actual CSA2 tensor
    # refresh without native allocations, including an odd ratio-two boundary.
    monkeypatch.setattr(TrtllmAttentionMetadata, "on_update_kv_lens", lambda self: None)
    metadata = CSA2TrtllmMetadata.__new__(CSA2TrtllmMetadata)
    metadata._csa2_ready_for_kv_update = True
    metadata.kv_cache_manager = SimpleNamespace(
        tokens_per_block=128, layout=SimpleNamespace(window_size=128, compress_ratios=(ratio,))
    )
    metadata._csa2_query_lengths = torch.tensor([query_width], dtype=torch.int32)
    metadata._csa2_query_base = torch.tensor([129], dtype=torch.int32)
    metadata._csa2_query_offsets = torch.arange(query_width, dtype=torch.int32)
    metadata.kv_lens_cuda = torch.tensor([accepted_end], dtype=torch.int32)
    metadata.csa2_token_requests = torch.zeros(query_width, dtype=torch.int64)
    metadata.csa2_positions = torch.empty(query_width, dtype=torch.int32)
    metadata.csa2_replay_start_positions = torch.zeros(1, dtype=torch.int64)
    metadata._csa2_swa_page_tables = {0: torch.tensor([[4, 7]], dtype=torch.int32)}
    metadata.is_cuda_graph = False
    metadata._csa2_source_geometry = {0: (torch.tensor([129]), torch.tensor([query_width]))}
    metadata.csa2_main_write_slots = {0: torch.empty(query_width, dtype=torch.int64)}
    metadata._csa2_compressed_positions = {0: torch.empty(query_width, dtype=torch.int32)}
    metadata.csa2_global_page_sizes = {0: 128 // ratio}
    metadata.csa2_global_page_tables = {0: torch.tensor([[9, 12]], dtype=torch.int32)}
    if ratio == 2:
        metadata._csa2_compression = {
            0: CSA2CompressionBatch(
                torch.empty(0),
                torch.empty(0),
                torch.empty(0),
                torch.empty(0),
                torch.empty(1, dtype=torch.int32),
                torch.empty(1, dtype=torch.int32),
                torch.tensor([0, query_width], dtype=torch.int32),
                torch.empty(2, dtype=torch.int32),
                query_width,
                128,
                query_width,
            )
        }
    identities = (metadata.csa2_positions.data_ptr(), metadata.csa2_main_write_slots[0].data_ptr())
    metadata.on_update_kv_lens()
    positions = list(range(accepted_end - query_width, accepted_end))
    assert metadata.csa2_positions.tolist() == positions
    # The layer resolves its SWA slots from the refreshed positions when entered.
    _, writes, visible = _swa(metadata, 0)
    assert writes.tolist() == [[4, 7][p // 128] * 128 + p % 128 for p in positions]
    assert visible.tolist() == [(p + 1) // ratio for p in positions]
    groups = list(range((accepted_end - query_width) // ratio, accepted_end // ratio))
    page_size = 128 // ratio
    assert metadata.csa2_main_write_slots[0].tolist() == [
        [9, 12][g // page_size] * page_size + g % page_size for g in groups
    ] + [-1] * (query_width - len(groups))
    assert metadata._csa2_compressed_positions[0].tolist() == [g * ratio for g in groups] + [0] * (
        query_width - len(groups)
    )
    if ratio == 2:
        batch = metadata._csa2_compression[0]
        assert batch.start_positions.tolist() == [accepted_end - query_width]
        assert batch.kv_lengths.tolist() == [accepted_end]
        assert batch.cu_compressed_lengths.tolist() == [0, len(groups)]
    assert identities == (
        metadata.csa2_positions.data_ptr(),
        metadata.csa2_main_write_slots[0].data_ptr(),
    )


def test_paged_owner_mapping_and_request_reordering():
    pages = _page_metadata(
        torch.tensor([[2, 0], [1, -1]], dtype=torch.int32), torch.tensor([1, 0]), 2, 4
    )
    assert pages.global_slot_tile(0, 0, 2).tolist() == [[2, 3, -1, -1], [4, 5, 0, 1]]
    logical = torch.tensor([[1, 3, -1], [2, 0, 4]], dtype=torch.int32)
    assert pages.global_slot_tile(0, 0, 2, logical).tolist() == [[3, -1, -1], [0, 4, -1]]


def test_invalid_paged_request_does_not_alias_real_request():
    pages = _page_metadata(torch.tensor([[3], [7]]), torch.tensor([-1, 2, 1]), 2, 2)
    assert pages.global_slot_tile(0, 0, 3).tolist() == [[-1, -1], [-1, -1], [14, 15]]


def test_routing_reset_detaches_shallow_clone():
    metadata = _page_metadata(torch.tensor([[0]]), torch.tensor([0]), 1, 1)
    layout = CSA2Layout((1, 1), (0,), (0,))
    metadata.enter_layer(layout.layer(0))
    indices = torch.tensor([[0]])
    metadata.csa2_indices[0] = indices
    clone = copy(metadata)
    clone.reset_routing()
    assert clone.csa2_indices == {} and clone.csa2_candidates == {}
    assert metadata.csa2_indices[0] is indices
    clone.enter_layer(layout.layer(0))
    with pytest.raises(ValueError, match="across forwards"):
        metadata.enter_layer(layout.layer(0))
    metadata.reset_routing()
    assert metadata.csa2_indices == {}


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_staging_excludes_out_of_capacity_rows() -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2BackendForwardArgs

    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Fused CSA2 gather requires SM100-family validation")
    q = torch.empty((2, 32, 512), dtype=torch.bfloat16, device="cuda")
    metadata = CSA2TrtllmMetadata.for_query_tile(q, 17)
    swa = pack_rows(torch.randn(3, 512, dtype=torch.bfloat16, device="cuda"), "swa")
    main = pack_rows(torch.randn(3, 512, dtype=torch.bfloat16, device="cuda"), "main")
    swa_slots = torch.tensor([[0, 3, 2**40, -1], [3, -1, -1, -1]], device="cuda")
    main_slots = torch.tensor([[2, 3], [-1, 3]], device="cuda")
    inputs = CSA2BackendForwardArgs(
        swa_pool=swa, swa_indices=swa_slots, main_pool=main, topk_indices=main_slots
    )
    metadata.stage_selected(inputs)
    assert metadata.prepared_lens.tolist() == [2, 1]
    expected = torch.cat(
        (
            _staging_gather_reference(swa, swa_slots[:, :1], 512, "swa"),
            _staging_gather_reference(main, main_slots[:, :1], 512, "main"),
        ),
        dim=1,
    )
    _assert_staging_bf16_decode(metadata.swa_pool[0, :2], expected[0])
    assert torch.count_nonzero(metadata.swa_pool[1, 0]) == 0


def _staging_gather_reference(pool, slots, dim, cache_format):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import unpack_rows

    valid = (slots >= 0) & (slots < pool.shape[0])
    if pool.shape[0] == 0:
        return torch.zeros((*slots.shape, dim), dtype=torch.bfloat16, device=pool.device)
    selected = pool[torch.where(valid, slots, 0).long()]
    decoded = unpack_rows(selected, dim, cache_format)
    return torch.where(valid[..., None], decoded, 0)


def _assert_staging_bf16_decode(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    finite = torch.isfinite(expected)
    torch.testing.assert_close(
        actual.view(torch.int16)[finite], expected.view(torch.int16)[finite], atol=0, rtol=0
    )


WINDOW = 128


class _LifecycleMetadata(_FakeMetadata):
    num_chunked_ctx_requests: int
    request_ids: list[int]
    csa2_replay_query_rows: torch.Tensor | None
    _get_csa2_buffer = CSA2TrtllmMetadata._get_csa2_buffer
    _copy_host = CSA2TrtllmMetadata._copy_host
    _copy_csa2_tensor = CSA2TrtllmMetadata._copy_csa2_tensor

    @property
    def num_generations(self) -> int:
        return self.num_seqs - self.num_contexts

    def prepare(self):
        super().prepare()
        self._csa2_last_layer = -1
        self.csa2_precomputed_kv_layers = set()
        self.kv_lens_cuda[: self.num_seqs].copy_(
            self.seq_lens + torch.tensor(self.kv_cache_params.num_cached_tokens_per_seq)
        )


@pytest.mark.parametrize(
    "private_decoder,pass_requests,extend_context",
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (False, False, True),
        (True, True, True),
    ],
)
def test_replay_preserves_live_speculative_kv_lifecycle(
    private_decoder, pass_requests, extend_context
) -> None:
    metadata = _LifecycleMetadata([400, 7, 6], 2, [128, 700, 900])
    # The second context row can be a speculative extend request, rather
    # than an ordinary prefill chunk. Only that layout sets this counter.
    metadata.num_chunked_ctx_requests = int(extend_context)
    metadata.request_ids = [10, 11, 12]
    original_params = metadata.kv_cache_params
    metadata.prompt_lens = [400, 7, 700]
    metadata.kv_lens_cuda = torch.cat((metadata.kv_lens_cuda, torch.tensor([-99, -99])))
    metadata.kv_lens_cuda[2] -= 3
    metadata.on_update_kv_lens()
    expected_kv = metadata.kv_lens_cuda.clone()
    positions = metadata.csa2_positions.clone()
    untrimmed_swa = _swa(metadata, 0)[0][400:].clone()
    requests = [SimpleNamespace(py_ced_replay=None) for _ in range(2)] if pass_requests else None
    plan = plan_decoder_replay(metadata, WINDOW, requests, private_decoder=private_decoder)
    if extend_context and not private_decoder:
        assert plan is None
        return
    assert plan is not None
    assert plan.num_encoder_tokens == 413
    assert plan.num_replay_tokens == WINDOW + 7 + 6
    assert plan.replay_num_cached == [400, 700, 900]
    assert plan.swa_floors == [400, 0, 0]
    torch.testing.assert_close(plan.rows, torch.arange(272, 413), atol=0, rtol=0)

    # Encoder handoffs are published after planning and cleared by prepare().
    topk = torch.arange(413 * 3, dtype=torch.int32).reshape(413, 3)
    candidates = torch.arange(413 * 2, dtype=torch.int32).reshape(413, 2)
    metadata.csa2_indices[20] = topk
    metadata.csa2_candidates[20] = candidates
    metadata.csa2_precomputed_kv_layers = {20}
    metadata._csa2_last_layer = 20
    saved_prompt = metadata.prompt_lens
    original_buffer = metadata.kv_lens_cuda
    enter_decoder_replay(metadata, plan)
    assert metadata.prepare_calls == 1
    assert metadata.kv_lens_cuda is original_buffer
    torch.testing.assert_close(metadata.kv_lens_cuda, expected_kv, atol=0, rtol=0)
    torch.testing.assert_close(metadata.csa2_positions, positions[plan.rows], atol=0, rtol=0)
    torch.testing.assert_close(metadata.csa2_indices[20], topk[plan.rows], atol=0, rtol=0)
    torch.testing.assert_close(metadata.csa2_candidates[20], candidates[plan.rows], atol=0, rtol=0)
    assert metadata.csa2_precomputed_kv_layers == {20}
    assert metadata._csa2_last_layer == 20
    assert metadata.csa2_replay_query_rows is plan.rows
    indices = _swa(metadata, 0)[0]
    torch.testing.assert_close((indices[:WINDOW] >= 0).sum(-1), torch.arange(1, WINDOW + 1))
    torch.testing.assert_close(indices[WINDOW - 1], torch.arange(400, 528))
    torch.testing.assert_close(indices[WINDOW:], untrimmed_swa, atol=0, rtol=0)
    assert metadata.prompt_lens == [WINDOW, 7, 700]
    exit_decoder_replay(metadata, plan)
    assert metadata.request_ids == [10, 11, 12] and metadata.num_contexts == 2
    assert metadata.kv_cache_params is original_params
    assert metadata.prompt_lens is saved_prompt
    assert metadata.seq_lens is plan.saved_seq_lens
    assert metadata.seq_lens.tolist() == [400, 7, 6]
    assert metadata.kv_cache_params.num_cached_tokens_per_seq == [128, 700, 900]
    assert metadata.csa2_replay_query_rows is None
    torch.testing.assert_close(metadata.kv_lens_cuda, expected_kv, atol=0, rtol=0)


def test_remote_tail_decoder_masks_only_pre_handoff_context_swa() -> None:
    metadata = _LifecycleMetadata([4, 3], 1, [100, 200])
    metadata.prepare()
    metadata._ensure_swa_slots()
    generation_indices = metadata.csa2_swa_indices[0][4:].clone()
    write_slots = metadata.csa2_swa_write_slots[0].clone()

    enter_remote_tail_decoder(metadata, [102])
    # The next decoder layer resolves the slots against the raised floors.
    metadata._ensure_swa_slots()

    context_indices = metadata.csa2_swa_indices[0][:4]
    assert torch.all(context_indices[context_indices >= 0] >= 102)
    torch.testing.assert_close(metadata.csa2_swa_indices[0][4:], generation_indices, atol=0, rtol=0)
    # The floor hides reads only: rows below it still store their SWA.
    torch.testing.assert_close(metadata.csa2_swa_write_slots[0], write_slots, atol=0, rtol=0)


def _assert_swa_cpu_reference(metadata, manager, requests, starts, lengths, floors, observed=None):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheRole

    positions = torch.tensor(
        [start + i for start, length in zip(starts, lengths) for i in range(length)],
        dtype=torch.int64,
        device="cpu",
    )
    rows = torch.tensor(
        [r for r, length in enumerate(lengths) for _ in range(length)],
        dtype=torch.int64,
        device="cpu",
    )
    window, block = manager.layout.window_size, manager.tokens_per_block
    logical = positions[:, None] - window + 1 + torch.arange(window, device="cpu")
    columns = logical.clamp_min(0) // block
    floor = torch.tensor(floors, dtype=torch.int64, device="cpu")[rows, None]
    for layer, ratio in enumerate(manager.layout.compress_ratios):
        pages = torch.full(
            (len(requests), (manager.max_seq_len + block - 1) // block),
            -1,
            dtype=torch.int32,
            device="cpu",
        )
        for r, request in enumerate(requests):
            entries = manager.get_cache_indices(request.py_request_id, layer, CSA2CacheRole.SWA)
            n = min(len(entries), pages.shape[1])
            pages[r, :n] = torch.tensor(entries[:n], dtype=torch.int32, device="cpu")
        physical = pages[rows[:, None], columns].long()
        reads = torch.where(
            (logical >= floor) & (physical >= 0), physical * block + logical % block, -1
        )
        visible = (positions + 1) // ratio if ratio else torch.zeros_like(positions)
        actual = _swa(metadata, layer) if observed is None else observed[layer]
        for value, expected in zip(actual, (reads, reads[:, -1], visible)):
            torch.testing.assert_close(value.cpu(), expected, atol=0, rtol=0)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_coalesced_uploads_mixed_dtypes_empty_values_and_slab_growth():
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import _CoalescedUploads

    metadata = CSA2TrtllmMetadata.__new__(CSA2TrtllmMetadata)
    vars(metadata).update(
        is_cuda_graph=False, kv_lens_cuda=torch.empty(0, dtype=torch.int32, device="cuda")
    )
    for size in (3, 1000):  # The second round regrows the upload slab.
        values = {
            "odd": np.arange(size, dtype=np.int32),
            "wide": np.arange(2 * size, dtype=np.int64).reshape(size, 2) * 7,
            "empty": np.empty(0, dtype=np.int64),
            "scalar": torch.tensor(size, dtype=torch.int32),
        }
        uploads = _CoalescedUploads(metadata)
        outputs = {key: uploads.copy(key, value) for key, value in values.items()}
        uploads.flush()
        for key, value in values.items():
            expected = torch.as_tensor(np.asarray(value))
            torch.testing.assert_close(outputs[key].cpu(), expected, atol=0, rtol=0)


@pytest.mark.cpu_only
def test_swa_write_interval_validation_preserves_errors():
    def check(pages, starts, lengths, floors, allocated, block):
        rows, columns = CSA2TrtllmMetadata._swa_write_pages(
            starts, lengths, floors, allocated, block, pages.shape
        )
        CSA2TrtllmMetadata._check_written_pages(pages.numpy()[rows, columns] >= 0)

    full = [1 << 30]
    check(torch.tensor([[-1, 7]]), [128], [2], [0], full, 128)  # Historical-only hole.
    check(torch.empty(1, 0, dtype=torch.int32), [0], [0], [0], full, 128)
    # Queries beyond the allocated capacity (overlap reservation) need no page.
    check(torch.tensor([[7, -1]]), [127], [2], [0], [128], 128)
    check(torch.tensor([[7]]), [128], [1], [0], [128], 128)
    check(torch.tensor([[7]]), [256], [3], [0], [128], 128)
    for pages, start, length, floor in (
        ([[7, -1]], 128, 2, 0),
        ([[7]], 128, 1, 0),
        ([[]], 0, 1, 0),
        ([[7, 8]], 127, 2, 128),
        ([[7, 8]], 0, 257, 0),
    ):
        with pytest.raises(ValueError, match="writable SWA pages"):
            check(torch.tensor(pages, dtype=torch.int32), [start], [length], [floor], full, 128)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("queries", [1, 2731, 8192])
@torch.inference_mode()
def test_forward_swa_resolution_matches_cpu_reference(queries):
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import SamplingConfig

    manager = CSA2CacheManager(
        KvCacheConfig(
            enable_block_reuse=False, max_gpu_total_bytes=128 << 20, enable_swa_scratch_reuse=True
        ),
        CacheType.SELFKONLY,
        layout=CSA2Layout((0, 2, 1), (1, 2), (1, 2)),
        num_layers=3,
        tokens_per_block=128,
        mapping=Mapping(),
        max_seq_len=8320,
        max_batch_size=1,
        max_input_len=8192,
        max_num_tokens=8192,
        dtype=DataType.BF16,
        vocab_size=1024,
    )
    request = LlmRequest(
        request_id=314,
        max_new_tokens=1,
        input_tokens=[i % 1024 for i in range(queries)],
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    try:
        assert manager.prepare_context(request)
        assert manager.resize_context(request, request.context_chunk_size)
        manager._stream.synchronize()
        metadata = CSA2TrtllmMetadata(
            max_num_requests=1, max_num_tokens=8192, kv_cache_manager=manager
        )
        metadata.request_ids = [request.py_request_id]
        metadata.seq_lens = torch.tensor([queries], dtype=torch.int32, device="cpu")
        metadata.num_contexts = 1
        metadata.prompt_lens = [queries]
        metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
        metadata.prepare()
        _assert_swa_cpu_reference(metadata, manager, [request], [0], [queries], [0])
        assert metadata._csa2_ready_for_kv_update
    finally:
        manager.free_resources(request)
        manager.shutdown()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("native", [False, True])
@torch.inference_mode()
def test_swa_resolution_integer_outputs_and_graph(monkeypatch, native):
    from types import SimpleNamespace

    from tensorrt_llm._torch.attention.backends.sparse.csa2 import kernel

    if native and not kernel.dsl_available():
        pytest.skip("The native SWA resolution requires the CuTe DSL")
    if not native:
        monkeypatch.setattr(kernel, "dsl_available", lambda: False)
    ratios, window, block = (0, 1, 2), 128, 128
    for count, table_rows, table_width in ((0, 2, 3), (1, 2, 0), (2, 0, 3), (8, 2, 3)):
        positions_host = [0, 131, 129, -1, 257, 260, 256, 9][:count]
        requests_host = [0, 0, 1, 1, -1, 2, 1, 0][:count]
        floors_host = [0, 129][:table_rows]
        # Decoder floors hide positions from reads while writes keep ``floors``.
        read_floors_host = [0, 258][:table_rows]
        pages_host = [[(1 << 25), -1, 7], [3, 4, 5]][:table_rows]
        pages_host = [row[:table_width] for row in pages_host]
        positions = torch.tensor(positions_host, dtype=torch.int32, device="cuda")
        requests = torch.tensor(requests_host, dtype=torch.int64, device="cuda")
        metadata = CSA2TrtllmMetadata.__new__(CSA2TrtllmMetadata)
        vars(metadata).update(
            is_cuda_graph=False,
            _csa2_buffers={},
            kv_lens_cuda=positions,
            kv_cache_manager=SimpleNamespace(
                tokens_per_block=block,
                layout=SimpleNamespace(window_size=window, compress_ratios=ratios),
            ),
            csa2_positions=positions,
            csa2_token_requests=requests,
            csa2_replay_start_positions=torch.tensor(floors_host, dtype=torch.int64, device="cuda"),
            _csa2_swa_read_floors=torch.tensor(read_floors_host, dtype=torch.int64, device="cuda"),
            _csa2_swa_page_tables={
                layer: torch.tensor(pages_host, dtype=torch.int32, device="cuda").reshape(
                    table_rows, table_width
                )
                for layer in (2, 0, 1)
            },
        )

        def bind():
            if native:
                metadata._csa2_swa_descriptors = metadata._swa_table_descriptors(3)
                metadata._csa2_swa_ratios = metadata._swa_ratio_tensor(ratios)

        outputs = [
            tuple(
                torch.full(shape, 91, dtype=torch.int64, device="cuda")
                for shape in ((count, window), (count,), (count,))
            )
            for _ in ratios
        ]

        def resolve_all(force=True):
            if force:
                metadata._csa2_swa_resolved = False
            metadata._ensure_swa_slots()
            for layer, kept in enumerate(outputs):
                for name, out in zip(
                    ("csa2_swa_indices", "csa2_swa_write_slots", "csa2_visible_lengths"), kept
                ):
                    out.copy_(getattr(metadata, name)[layer])

        def check():
            # Independent scalar CPU oracle, including invalid request domains.
            reads, writes = [], []
            for position, request in zip(positions_host, requests_host):
                row = []
                for logical in range(position - window + 1, position + 1):
                    valid = 0 <= request < table_rows and logical >= 0
                    valid = valid and logical >= floors_host[request]
                    valid = valid and logical // block < table_width
                    page = pages_host[request][logical // block] if valid else -1
                    row.append(page * block + logical % block if page >= 0 else -1)
                writes.append(row[-1])
                if 0 <= request < table_rows:
                    floor = read_floors_host[request] - position + window - 1
                    row = [-1] * min(window, max(0, floor)) + row[max(0, floor) :]
                reads.append(row)
            reads = torch.tensor(reads, dtype=torch.int64, device="cpu").reshape(count, window)
            writes = torch.tensor(writes, dtype=torch.int64, device="cpu")
            for kept, ratio in zip(outputs, ratios):
                visible = torch.tensor(
                    [(position + 1) // ratio if ratio else 0 for position in positions_host],
                    dtype=torch.int64,
                    device="cpu",
                )
                for value, expected in zip(kept, (reads, writes, visible)):
                    torch.testing.assert_close(value.cpu(), expected, atol=0, rtol=0)

        bind()
        resolve_all()
        check()
        metadata.is_cuda_graph = True
        bind()
        resolve_all()  # Warm the graph-mode buffers and kernels before capture.
        check()
        if count != 8:
            continue
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            # Eager warmup resolved these inputs; the captured forward clears
            # the flag at its start and records the launch.
            metadata.reset_routing()
            resolve_all(force=False)
        for page in (-1, 13):
            pages_host[0][0] = page
            floors_host[0] = 1 if page < 0 else 0
            requests_host.reverse()
            positions_host[1] += 1
            positions.copy_(torch.tensor(positions_host, dtype=torch.int32, device="cuda"))
            requests.copy_(torch.tensor(requests_host, dtype=torch.int64, device="cuda"))
            metadata.csa2_replay_start_positions.copy_(
                torch.tensor(floors_host, dtype=torch.int64, device="cuda")
            )
            for layer in range(3):
                metadata._csa2_swa_page_tables[layer][0, 0] = page
            for kept in outputs:
                for out in kept:
                    out.fill_(94)
            graph.replay()
            check()


@torch.inference_mode()
def test_indexer_descriptors_expand_pages_and_mask_missing_pages():
    # Descriptor-only high physical IDs must never reach a native cache gather.
    for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        if device == "cuda" and torch.cuda.get_device_capability()[0] < 10:
            continue
        for page_size, columns in ((64, 2), (128, 2), (128, 0)):
            factor = page_size // 64
            source = [[1 << 25, -1], [3, 5]]
            source = [row[:columns] for row in source]
            visibility = [128, 193, 65, 0, 160, 9]
            tokens = [1, 1, 2, 2, -1, 3]
            table = torch.tensor(source, dtype=torch.int32, device=device).reshape(2, columns)
            decode_visible = torch.tensor(visibility, dtype=torch.int64, device=device)
            requests = torch.tensor(tokens, dtype=torch.int64, device=device)
            blocks = torch.full((6, 4), 92, dtype=torch.int32, device=device)
            contexts = torch.full((6, 1), 93, dtype=torch.int32, device=device)
            visible = torch.full((6,), 94, dtype=torch.int32, device=device)
            valid = torch.ones((6, 4), dtype=torch.bool, device=device)
            outputs = (blocks, contexts, visible, valid)
            pointers = [value.data_ptr() for value in outputs]
            originals = [value.clone() for value in (table, decode_visible, requests)]
            page_ids, page_valid = [], []
            for request in range(2):
                ids, allocated = [], []
                for page in range(4):
                    column = page // factor
                    physical = source[request][column] if column < columns else -1
                    allocated.append(physical >= 0)
                    ids.append(physical * factor + page % factor if physical >= 0 else 0)
                page_ids.append(ids)
                page_valid.append(allocated)
            expected_blocks, expected_visible, expected_valid = [], [], []
            for token, end in zip(tokens, visibility):
                request = token - 1
                admitted = 0 <= request < 2
                expected_blocks.append(page_ids[request] if admitted else [0] * 4)
                expected_visible.append(end if admitted else 0)
                expected_valid.append([admitted and page_valid[request][page] for page in range(4)])
            expected = (
                expected_blocks,
                [[max(length, 1)] for length in expected_visible],
                expected_visible,
                expected_valid,
            )
            with torch.inference_mode():
                CSA2TrtllmMetadata._fill_indexer_descriptors(
                    table, requests, decode_visible, 1, factor, *outputs
                )
                if device == "cuda" and page_size == 128 and columns:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        CSA2TrtllmMetadata._fill_indexer_descriptors(
                            table, requests, decode_visible, 1, factor, *outputs
                        )
                    for value in outputs:
                        value.fill_(96)
                    graph.replay()
            for value, reference in zip(outputs, expected):
                torch.testing.assert_close(
                    value.cpu(), torch.tensor(reference, dtype=value.dtype), atol=0, rtol=0
                )
            assert pointers == [value.data_ptr() for value in outputs]
            for value, original in zip((table, decode_visible, requests), originals):
                torch.testing.assert_close(value, original, atol=0, rtol=0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("published_first", [False, True])
def test_swa_table_backing_stays_fixed_across_publication_and_fallback(published_first):
    metadata = CSA2TrtllmMetadata.__new__(CSA2TrtllmMetadata)
    metadata._csa2_buffers = {}
    metadata.kv_lens_cuda = torch.empty(0, dtype=torch.int32)
    metadata.is_cuda_graph = True
    outer = torch.arange(16, dtype=torch.int32).reshape(2, 2, 4)
    published = outer[:, 0, :3]
    host = torch.full((2, 3), 17, dtype=torch.int32)

    def bind(source):
        copies = []
        result = metadata._bind_swa_pages(0, host, source, copies)
        if copies:
            targets, sources = zip(*copies)
            torch._foreach_copy_(targets, sources, non_blocking=True)
        return result

    first = bind(published if published_first else None)
    pointer, stride = first.data_ptr(), first.stride()
    assert (pointer == published.data_ptr()) == published_first
    # Direct fallback refreshes captured backing, even when that backing is an
    # outer-table view rather than the old private contiguous allocation.
    fallback = bind(None)
    assert (fallback.data_ptr(), fallback.stride()) == (pointer, stride)
    torch.testing.assert_close(fallback, host, atol=0, rtol=0)
    other = torch.full((2, 2, 4), 29, dtype=torch.int32)[:, 0, :3]
    normal = bind(other)
    assert (normal.data_ptr(), normal.stride()) == (pointer, stride)
    torch.testing.assert_close(normal, other, atol=0, rtol=0)

    # The native SWA refresh reads a [layers, 4] page-table descriptor at replay
    # time, so graph metadata keeps one descriptor buffer per table binding.
    def rows(tables):
        return [[t.data_ptr(), t.stride(0), t.shape[0], t.shape[1]] for t in tables]

    small = [torch.zeros((1, 4), dtype=torch.int32) for _ in range(2)]
    large = [torch.zeros((8, 4), dtype=torch.int32) for _ in range(2)]
    metadata._csa2_swa_page_tables = dict(enumerate(small))
    first = metadata._swa_table_descriptors(2)
    metadata._csa2_swa_page_tables = dict(enumerate(large))
    second = metadata._swa_table_descriptors(2)
    assert first.data_ptr() != second.data_ptr() and second.tolist() == rows(large)
    metadata._csa2_swa_page_tables = dict(enumerate(small))
    assert metadata._swa_table_descriptors(2).data_ptr() == first.data_ptr()
    # Eager metadata refreshes a single buffer in place before every launch.
    metadata.is_cuda_graph = False
    eager = metadata._swa_table_descriptors(2)
    metadata._csa2_swa_page_tables = dict(enumerate(large))
    assert metadata._swa_table_descriptors(2).data_ptr() == eager.data_ptr()
    assert eager.tolist() == rows(large) and first.tolist() == rows(small)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_swa_fresh_publication_reuses_tables_and_keeps_captured_backing(
    manager_requests, monkeypatch
):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheRole

    manager, requests = manager_requests
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    metadata.is_cuda_graph = True
    # Physical publication order need not equal logical model-layer order.
    order = [2, 0, 3, 1]
    monkeypatch.setattr(manager, "pp_layers", order)
    monkeypatch.setattr(manager, "layer_offsets", {layer: i for i, layer in enumerate(order)})
    manager._init_batch_page_plan()
    conversions = []
    convert = manager.compute_batch_page_tables

    def counted(*args, **kwargs):
        conversions.append(True)
        return convert(*args, **kwargs)

    monkeypatch.setattr(manager, "compute_batch_page_tables", counted)
    # Address-only oracle: model COW remapping under stable request IDs by
    # rewriting layer 0's base SWA pages, without dereferencing synthetic pages.
    base = manager.host_kv_cache_block_offsets
    rows = manager.index_mapper.get_copy_index([r.py_request_id for r in requests], 0, 1).long()
    pool = manager.layer_to_pool_mapping_dict[manager._layer_roles[0, 1, CSA2CacheRole.SWA]]
    saved = base[pool, rows, 0, :2].clone()

    def remap(shift):
        base[pool, rows, 0, 0] = -1
        base[pool, rows, 0, 1] = (1 << 20) + shift

    remap(0)
    _prepare(metadata, requests, [130, 131], [2, 1])
    # The publication converts once and aliases the generic upload.
    assert len(conversions) == 1
    pointers = {
        layer: (value.data_ptr(), value.stride())
        for layer, value in metadata._csa2_swa_page_tables.items()
    }
    for layer, value in metadata._csa2_swa_page_tables.items():
        assert (
            value.data_ptr()
            == metadata.kv_cache_block_offsets[manager.layer_offsets[layer], :2, 0, :4].data_ptr()
        )
    output_pointers = tuple(value.data_ptr() for value in _swa(metadata, 0))
    kept = {layer: tuple(value.clone() for value in _swa(metadata, layer)) for layer in range(4)}

    def refresh_and_resolve():
        metadata.on_update_kv_lens()
        for layer, outputs in kept.items():
            for value, out in zip(_swa(metadata, layer), outputs):
                out.copy_(value)

    for _ in range(3):
        refresh_and_resolve()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        refresh_and_resolve()
    for direct, order, shift in (
        (True, requests, 1),
        (False, requests[::-1], 2),
        (True, requests[::-1], 3),
    ):
        remap(shift)
        conversions.clear()
        if direct:
            metadata.prepare_csa2()
        else:
            _prepare(metadata, order, [130, 131], [2, 1])
        assert len(conversions) == 1
        assert manager._swa_publication is manager._swa_publication_token is None
        assert pointers == {
            layer: (value.data_ptr(), value.stride())
            for layer, value in metadata._csa2_swa_page_tables.items()
        }
        assert output_pointers == tuple(value.data_ptr() for value in _swa(metadata, 0))
        graph.replay()
        _assert_swa_cpu_reference(metadata, manager, order, [130, 131], [2, 1], [0, 0], kept)
    # A valid publication narrower than the old logical page bound must fall
    # back, without shrinking/rebinding the already captured page storage.
    full_offsets = metadata.kv_cache_block_offsets
    metadata.kv_cache_block_offsets = full_offsets[..., :2]
    conversions.clear()
    try:
        _prepare(metadata, requests, [130, 131], [2, 1])
        assert len(conversions) == 2
        assert pointers == {
            layer: (value.data_ptr(), value.stride())
            for layer, value in metadata._csa2_swa_page_tables.items()
        }
        _assert_swa_cpu_reference(metadata, manager, requests, [130, 131], [2, 1], [0, 0])
    finally:
        metadata.kv_cache_block_offsets = full_offsets
        base[pool, rows, 0, :2] = saved


@pytest.mark.cpu_only
@pytest.mark.parametrize("rows,window", [(0, 128), (1, 1), (3, 128), (4096, 128)])
def test_swa_layer_reference_matches_scalar_oracle(rows, window):
    ratios = (0, 2, 1)
    block = 128
    positions = list(range(rows))
    requests_host = torch.tensor([0] * (rows // 2) + [1] * (rows - rows // 2), dtype=torch.int64)
    # Request 1 replays from position 127 only when its queries lie beyond it.
    floors = [0, 127 if rows > 256 else 0]
    page_count = rows // block + 1
    generator = torch.Generator().manual_seed(rows)
    tables = [
        torch.randint(0, 8, (2, page_count), dtype=torch.int32, generator=generator) for _ in ratios
    ]
    if rows > 256:
        # Request 1 starts at floor 127: page 0 is history below the floor, never a write target.
        tables[1][1, 0] = -1
    metadata = CSA2TrtllmMetadata.__new__(CSA2TrtllmMetadata)
    vars(metadata).update(
        is_cuda_graph=False,
        _csa2_buffers={},
        kv_lens_cuda=torch.empty(0, dtype=torch.int32),
        kv_cache_manager=SimpleNamespace(
            tokens_per_block=block,
            layout=SimpleNamespace(window_size=window, compress_ratios=ratios),
        ),
        csa2_positions=torch.tensor(positions, dtype=torch.int32),
        csa2_token_requests=requests_host,
        csa2_replay_start_positions=torch.tensor(floors, dtype=torch.int64),
        _csa2_swa_page_tables=dict(enumerate(tables)),
    )
    for layer, ratio in enumerate(ratios):
        reads, writes, visible = _swa(metadata, layer)
        expected = torch.full((rows, window), -1, dtype=torch.int64)
        for row in range(rows):
            request = int(requests_host[row])
            for column in range(window):
                logical = positions[row] - window + 1 + column
                page = int(tables[layer][request, max(logical, 0) // block])
                if logical >= floors[request] and page >= 0:
                    expected[row, column] = page * block + logical % block
        torch.testing.assert_close(reads, expected, atol=0, rtol=0)
        torch.testing.assert_close(writes, expected[:, -1], atol=0, rtol=0)
        expected_visible = torch.tensor(
            [(pos + 1) // ratio if ratio else 0 for pos in positions], dtype=torch.int64
        )
        torch.testing.assert_close(visible, expected_visible, atol=0, rtol=0)


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu_only),
        pytest.param(
            "cuda",
            marks=[
                skip_pre_blackwell,
                pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
            ],
        ),
    ],
)
def test_swa_refresh_preserves_per_layer_page_domains(device: str) -> None:
    positions_host = [0, 128, 255, -1, 300, 259]
    requests_host = [0, 1, 2, -1, 0, 1]
    floors_host = [0, 129]
    window, block = 128, 128
    pages_host = [
        [[1 << 25, -1, 7], [3, 4, 5]],
        [[9]],
        [[], [], []],
        [],
    ]
    shapes = [(2, 3), (1, 1), (3, 0), (0, 3)]
    ratios = (0, 1, 2, 1)
    positions = torch.tensor(positions_host, dtype=torch.int32, device=device)
    requests = torch.tensor(requests_host, dtype=torch.int64, device=device)
    floors = torch.tensor(floors_host, dtype=torch.int64, device=device)
    layer_inputs = tuple(
        (
            torch.tensor(pages, dtype=torch.int32, device=device).reshape(shape),
            torch.full((len(positions_host), window), 91, dtype=torch.int64, device=device),
            torch.full((len(positions_host),), 92, dtype=torch.int64, device=device),
            torch.full((len(positions_host),), 93, dtype=torch.int64, device=device),
            ratio,
        )
        for pages, shape, ratio in zip(pages_host, shapes, ratios)
    )
    CSA2TrtllmMetadata._refresh_swa_tensor_outputs(
        positions, requests, floors, block, window, layer_inputs
    )
    for (_, reads, writes, visible, ratio), pages, (table_rows, width) in zip(
        layer_inputs, pages_host, shapes
    ):
        expected_rows = []
        for position, request in zip(positions_host, requests_host):
            expected_row = []
            for logical in range(position - window + 1, position + 1):
                valid = 0 <= request < min(table_rows, len(floors_host)) and logical >= 0
                valid = valid and logical >= floors_host[request] and logical // block < width
                page = pages[request][logical // block] if valid else -1
                expected_row.append(page * block + logical % block if page >= 0 else -1)
            expected_rows.append(expected_row)
        expected = torch.tensor(expected_rows, dtype=torch.int64)
        torch.testing.assert_close(reads.cpu(), expected, atol=0, rtol=0)
        torch.testing.assert_close(writes.cpu(), expected[:, -1], atol=0, rtol=0)
        expected_visible = torch.tensor(
            [(position + 1) // ratio if ratio else 0 for position in positions_host],
            dtype=torch.int64,
        )
        torch.testing.assert_close(visible.cpu(), expected_visible, atol=0, rtol=0)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("shared_rows", [None, 1, 127, 128, 257])
def test_native_staging_pools_cover_tma_fetch_window(
    dtype: torch.dtype, shared_rows: int | None
) -> None:
    q = torch.empty(1, 8, 512, device="cuda", dtype=torch.bfloat16)
    metadata = CSA2TrtllmMetadata.for_query_tile(
        q,
        0,
        staging_dtype=dtype,
        context_lengths=[1] if shared_rows is not None else None,
        shared_rows=shared_rows,
    )
    if shared_rows is None:
        assert metadata.swa_pool.shape == (1, 128, 512)
        assert metadata.extra_pool.shape == (1, 1, 512)
    else:
        assert metadata.shared_pool.shape == (shared_rows, 512)
        assert metadata.swa_pool is metadata.extra_pool is metadata.shared_pool
    for pool in (metadata.swa_pool, metadata.extra_pool):
        assert pool.dtype == dtype and pool.is_contiguous()
        # TMA's encoded row domain is larger than these small logical pools.
        # Padding must be mapped memory retained by the view itself.
        backing = pool.untyped_storage()
        available = backing.nbytes() - (pool.data_ptr() - backing.data_ptr())
        assert available >= 128 * 1024
    assert metadata.host_kv_cache_pool_pointers[0, 0].item() == metadata.swa_pool.data_ptr()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_context_tile_cache_retains_latest_and_preserves_graph_and_dtype():
    source = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=64)
    q = torch.zeros(64, 8, 512, dtype=torch.bfloat16, device="cuda")
    generation = source.get_query_tile_metadata(q[:2], 0)
    generation.swa_pool.zero_()
    generation.workspace.resize_(32).fill_(47)
    generation_workspace = generation.workspace
    generation_workspace_pointer = generation.workspace.data_ptr()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert source.get_query_tile_metadata(q[:2], 0) is generation
        captured = generation.swa_pool.view(torch.uint8).clone()
        captured_workspace = generation.workspace.clone()
    generation_pointer = generation.swa_pool.data_ptr()
    source._num_ctx_tokens = source._num_tokens = 64
    source._num_contexts = 2
    source.csa2_request_query_ranges = ((0, 32), (32, 64))
    source.csa2_request_start_positions = (0, 512)
    source.csa2_request_lengths = (32, 32)
    protected = {}
    for heads, extra, dtype in (
        (8, 0, torch.bfloat16),
        (8, 0, torch.float8_e4m3fn),
        (8, 17, torch.bfloat16),
        (16, 0, torch.bfloat16),
    ):
        queries = torch.zeros(64, heads, 512, dtype=torch.bfloat16, device="cuda")
        workspace = None
        high_water = 0
        for count in (16, 7, 12, 16, 5, 48, 9, 48):
            frame = source.get_query_tile_metadata(
                queries[:count], extra, query_start=0, staging_dtype=dtype
            )
            assert frame.swa_pool.dtype == dtype
            assert frame.num_tokens == count and frame.num_ctx_tokens == count
            assert frame.num_contexts == (2 if count > 32 else 1)
            if workspace is None:
                workspace = frame.workspace
            assert frame.workspace is frame.cuda_graph_workspace is workspace
            assert frame.workspace.numel() == high_water
            high_water = max(high_water, 32 + count)
            frame.workspace.resize_(high_water).fill_(count)
            for previous in protected.values():
                assert any(tile is previous for tile in source._csa2_query_tiles.values())
                assert previous.workspace is not frame.workspace
            # Only the latest shape of an eager context family stays resident.
            assert (
                sum(
                    1
                    for key, tile in source._csa2_query_tiles.items()
                    if tile.num_contexts
                    and tile.swa_pool.dtype == dtype
                    and key[1] == heads
                    and key[3] == (extra + 127) // 128 * 128
                )
                == 1
            )
            assert generation.swa_pool.data_ptr() == generation_pointer
            assert generation.workspace is generation_workspace
            assert generation.workspace.data_ptr() == generation_workspace_pointer
            assert frame.workspace is not generation_workspace
            assert source.get_query_tile_metadata(q[:2], 0) is generation
            generation.swa_pool.fill_(count)
            expected = generation.swa_pool.view(torch.uint8).clone()
            graph.replay()
            torch.testing.assert_close(captured, expected, atol=0, rtol=0)
            torch.testing.assert_close(
                captured_workspace, torch.full_like(captured_workspace, 47), atol=0, rtol=0
            )
        protected[(heads, extra, dtype)] = frame
    assert len(protected) == 4


def _swa_starts(plan):
    """First SWA position per request, as the shared compact launch computes it."""
    starts = plan.query_positions[plan.swa_first].long() - plan.window + 1
    return torch.maximum(starts.clamp_min(0), plan.swa_floors)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_shared_context_domains_follow_owner_source_batch_and_replay(manager_requests):
    manager, requests = manager_requests
    source = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    source.set_source_batch([200, 200], [0, 0])
    _prepare(source, requests, [130, 131], [2, 1])
    q = torch.zeros(3, 8, 512, device="cuda", dtype=torch.bfloat16)
    child = source.get_query_tile_metadata(q, 512, query_start=0, layer_idx=1)
    workspace = child.workspace
    workspace.resize_(64).fill_(11)
    first = child.shared_plan
    assert first is not None
    assert first.main_rows == sum(source._csa2_main_domain_counts[1])
    assert first.main_rows >= 200  # source visibility, plus admitted page capacity
    assert first.swa_rows == 257
    assert _swa_starts(first).tolist() == [3, 4]
    assert child.max_num_requests == 2 and child.num_tokens == 3
    assert child.swa_pool.data_ptr() == child.extra_pool.data_ptr() == child.shared_pool.data_ptr()
    assert child.shared_pool.shape == (1 + first.swa_rows + first.main_rows, 512)
    reuse = source.get_query_tile_metadata(q, 512, query_start=0, layer_idx=2)
    assert reuse is child
    assert reuse.shared_plan.main_pages.data_ptr() == first.main_pages.data_ptr()
    assert reuse.shared_plan.swa_pages.data_ptr() != first.swa_pages.data_ptr()
    other_owner = source.get_query_tile_metadata(q, 512, query_start=0, layer_idx=3)
    other_workspace = other_owner.workspace
    other_workspace.resize_(96).fill_(17)
    assert other_workspace is not workspace
    # Pure decoder replay has no newly projected GLOBAL rows, but reads cached C.
    source.set_swa_bounded_replay([142, 142], decoder=True)
    _prepare(source, requests, [2, 2], [140, 140])
    q = torch.zeros(280, 8, 512, device="cuda", dtype=torch.bfloat16)
    child = source.get_query_tile_metadata(q, 512, query_start=0, layer_idx=1)
    assert child.shared_plan is not None and child.shared_plan.main_rows >= 142
    assert child.workspace is child.cuda_graph_workspace is workspace
    assert child.workspace.numel() == 64
    other_owner = source.get_query_tile_metadata(q, 512, query_start=0, layer_idx=3)
    assert other_owner.workspace is other_owner.cuda_graph_workspace is other_workspace
    assert other_workspace.numel() == 96
    torch.testing.assert_close(workspace, torch.full_like(workspace, 11), atol=0, rtol=0)
    torch.testing.assert_close(
        other_workspace, torch.full_like(other_workspace, 17), atol=0, rtol=0
    )
    assert child.max_num_requests == 2 and child.num_tokens == 280
    assert _swa_starts(child.shared_plan).tolist() == [2, 2]
    assert child.shared_pool.shape[0] < q.shape[0] * 640
    # Captured context keeps its existing independent-generation frame.
    source.is_cuda_graph = True
    selected = source.get_query_tile_metadata(q, 512, query_start=0, layer_idx=1)
    assert selected.shared_plan is None and selected.swa_pool.shape == (280, 128, 512)
    assert selected.num_contexts == 0
    assert selected.workspace is not workspace and selected.workspace is not other_workspace


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_shared_context_covers_upward_live_endpoint_inside_published_pages(manager_requests):
    from tensorrt_llm._torch.attention.backends.interface import (
        AttentionForwardArgs,
        AttentionInputType,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2BackendForwardArgs

    from .test_backend import _backend

    manager, requests = manager_requests
    source = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    source.set_source_batch([200, 200], [0, 0])
    _prepare(source, requests, [130, 131], [2, 1])
    source.kv_lens_cuda.fill_(260)
    source.on_update_kv_lens()
    logical = torch.tensor([[110], [111], [112]], dtype=torch.int64, device="cuda")
    slots = source.global_slot_tile(1, 0, 3, logical)
    assert torch.all(slots >= 0)
    manager.get_swa_buffer(1).zero_()
    manager.get_main_buffer(1).zero_()
    manager.write_global(
        1,
        slots.flatten(),
        torch.full((3, 512), 32, device="cuda", dtype=torch.bfloat16),
        torch.zeros(3, 128, device="cuda", dtype=torch.bfloat16),
    )
    q = torch.zeros(3, 8, 512, device="cuda", dtype=torch.bfloat16)
    shared = source.get_query_tile_metadata(q, 512, query_start=0, layer_idx=1)
    assert shared.shared_plan is not None
    assert shared.shared_plan.main_rows > 2 * (200 // 2)
    selected = CSA2TrtllmMetadata.for_query_tile(q, 512, context_lengths=[2, 1])
    backend = _backend(8, kv_cache_dtype="fp8", fp8_staging=False)

    def arguments():
        return AttentionForwardArgs(
            attention_input_type=AttentionInputType.context_only,
            attention_sinks=torch.zeros(8, device="cuda"),
            sparse_backend_args=CSA2BackendForwardArgs(
                swa_cache_format=manager.swa_cache_format,
                swa_pool=manager.get_swa_buffer(1),
                swa_indices=_swa(source, 1)[0],
                main_pool=manager.get_main_buffer(1),
                topk_indices=slots,
                main_logical_indices=logical,
            ),
        )

    expected = backend.forward(q.flatten(1), None, None, selected, forward_args=arguments())
    actual = backend.forward(q.flatten(1), None, None, shared, forward_args=arguments())
    assert actual.abs().max() > 0.1
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_context_owner_tables_wait_for_the_first_owner_layer(manager_requests):
    manager, requests = manager_requests
    # An external source batch keeps the owner tables in prepare.
    reference = CSA2TrtllmMetadata(
        max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager
    )
    reference.set_source_batch([2, 1], [130, 131])
    _prepare(reference, requests, [130, 131], [2, 1])
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    # Metadata that model forwards drive leaves the whole context prepare to the first layer.
    metadata.begin_model_forward()
    _prepare(metadata, requests, [130, 131], [2, 1])
    assert not hasattr(metadata, "csa2_positions")
    # Layer 0 is SWA-only; layer 1 is the first with a KV owner.
    assert metadata.get_compression_batch(0) is None
    torch.testing.assert_close(metadata.csa2_positions, reference.csa2_positions)
    assert not metadata.csa2_global_page_tables
    metadata.get_compression_batch(1)
    for owner in reference.csa2_global_page_tables:
        for name in (
            "csa2_global_page_tables",
            "csa2_main_write_slots",
            "_csa2_compressed_positions",
        ):
            torch.testing.assert_close(
                getattr(metadata, name)[owner], getattr(reference, name)[owner]
            )


# Without SWA scratch the compressor-state pages come from the base page table.
@skip_pre_blackwell
@pytest.mark.parametrize("manager_requests", [{"scratch": False}], indirect=True)
@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_compressor_readiness_uses_current_rows(manager_requests):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheRole

    manager, requests = manager_requests
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    base = manager.host_kv_cache_block_offsets
    row = int(manager.index_mapper.get_copy_index([requests[0].py_request_id], 1, 1)[0])

    def prepare_source(length):
        metadata.set_source_batch([length, 0], [127, 0])
        _prepare(metadata, requests, [4, 4], [1, 1])

    prepare_source(2)  # Source spans logical pages 0 and 1.
    for role in (CSA2CacheRole.COMPRESSOR_KV, CSA2CacheRole.COMPRESSOR_SCORE):
        pool = manager.layer_to_pool_mapping_dict[manager._layer_roles[1, 2, role]]
        saved = int(base[pool, row, 0, 1])
        base[pool, row, 0, 1] = -1
        try:
            with pytest.raises(
                ValueError, match="source rows have no allocated compressor state pages"
            ):
                prepare_source(2)
            prepare_source(0)  # An empty source must not validate unused missing pages.
        finally:
            base[pool, row, 0, 1] = saved
    prepare_source(2)  # A corrected mapping in the next prepare is observed.


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_first_decode_after_context_takes_full_prepare(manager_requests):
    manager, requests = manager_requests
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    # A one-token context chunk (a full prefix hit) and then its first decode
    # step: the context geometry must not be reused for the generation rows.
    _prepare(metadata, requests, [126, 129], [1, 1])
    _prepare_decode_metadata(metadata, requests, [127, 130])
    assert metadata.csa2_num_context_requests == 0
    assert metadata.csa2_decode_row_requests is not None


def _decode_derived_outputs(metadata):
    # SWA outputs are resolved when a forward enters its first layer.
    metadata._ensure_swa_slots()
    outputs = {"positions": metadata.csa2_positions}
    for name in (
        "csa2_swa_indices",
        "csa2_swa_write_slots",
        "csa2_visible_lengths",
        "csa2_main_write_slots",
        "_csa2_compressed_positions",
    ):
        outputs.update({(name, layer): tensor for layer, tensor in getattr(metadata, name).items()})
    for owner, batch in metadata._csa2_compression.items():
        for name in ("start_positions", "kv_lengths", "cu_compressed_lengths"):
            outputs[owner, name] = getattr(batch, name)
    return outputs


def _prepare_decode_metadata(metadata, requests, starts, *, deferred=False):
    from contextlib import nullcontext

    metadata.request_ids = [request.py_request_id for request in requests]
    metadata.seq_lens = torch.ones(len(requests), dtype=torch.int32)
    metadata.num_contexts = 0
    metadata.prompt_lens = [request.prompt_len for request in requests]
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=starts)
    with metadata.defer_cuda_graph_decode_outputs() if deferred else nullcontext():
        metadata.prepare()
    assert not metadata._csa2_defer_decode_outputs


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_steady_decode_refreshes_page_tables_across_pages(manager_requests, monkeypatch):
    manager, requests = manager_requests
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    refreshed = []
    refresh = metadata._refresh_steady_page_tables
    monkeypatch.setattr(
        metadata,
        "_refresh_steady_page_tables",
        lambda *args: refreshed.append(args[2][0]) or refresh(*args),
    )
    # Consecutive steps stay on the steady path; crossing the page at 128
    # re-reads the tables, which must equal a full preparation's.
    for start in range(125, 131):
        starts = [start, start + 3]
        _prepare_decode_metadata(metadata, requests, starts)
        reference = CSA2TrtllmMetadata(
            max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager
        )
        _prepare_decode_metadata(reference, requests, starts)
        observed = _decode_derived_outputs(metadata)
        for name, tensor in _decode_derived_outputs(reference).items():
            torch.testing.assert_close(observed[name], tensor)
        for owner, table in reference.csa2_global_page_tables.items():
            torch.testing.assert_close(metadata.csa2_global_page_tables[owner], table)
    assert refreshed == [128]


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("batch_size", [1, 2])
@torch.inference_mode()
def test_decode_graph_defers_derived_uploads_and_refreshes_all_outputs(
    manager_requests, monkeypatch, batch_size
):
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDA_GRAPH_DUMMY_REQUEST_ID
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import DecoderInputPreparer
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import SamplingConfig

    manager, requests = manager_requests
    reference = CSA2TrtllmMetadata(
        max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager
    )
    base = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    metadata = base.create_cuda_graph_metadata(batch_size)
    copied = []
    copy_host = metadata._copy_host

    def record_copy(key, destination, value):
        copied.append(key)
        return copy_host(key, destination, value)

    monkeypatch.setattr(metadata, "_copy_host", record_copy)
    selected = requests[:batch_size]
    starts = [127] * batch_size
    _prepare_decode_metadata(metadata, selected, starts, deferred=True)
    assert metadata._csa2_deferred_decode_outputs
    inputs = object.__new__(DecoderInputPreparer)
    inputs.guided_decoder = None
    pointers = {
        name: tensor.data_ptr() for name, tensor in _decode_derived_outputs(metadata).items()
    }

    def forward():
        # The real engine's preprocessing is captured ahead of every consumer.
        inputs.preprocess_inputs(
            {"attn_metadata": metadata}, enable_spec_decode=False, runtime_draft_len=0
        )
        return {name: tensor.clone() for name, tensor in _decode_derived_outputs(metadata).items()}

    for _ in range(2):
        forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        observed = forward()
    # Capture only records the clone operations; first replay initializes the
    # captured outputs, exactly as the engine does after its first capture.
    graph.replay()
    _prepare_decode_metadata(reference, selected, starts)
    for name, tensor in _decode_derived_outputs(reference).items():
        torch.testing.assert_close(observed[name], tensor, atol=0, rtol=0)
    # Consecutive decode steps inside the same pages take the upstream steady
    # preparation path. Selected graphs still own every live endpoint refresh.
    for steady_start in (130, 131, 132):
        starts = [steady_start] * batch_size
        _prepare_decode_metadata(reference, selected, starts)
        expected = {
            name: tensor.clone() for name, tensor in _decode_derived_outputs(reference).items()
        }
        copied.clear()
        _prepare_decode_metadata(metadata, selected, starts, deferred=True)
        assert metadata._csa2_deferred_decode_outputs
        if steady_start > 130:
            assert not copied
        for tensor in _decode_derived_outputs(metadata).values():
            tensor.fill_(-997)
        graph.replay()
        for name in expected:
            torch.testing.assert_close(observed[name], expected[name], atol=0, rtol=0)
        assert pointers == {
            name: tensor.data_ptr() for name, tensor in _decode_derived_outputs(metadata).items()
        }

    # Odd/even compression endpoints, page crossing, reorder, recycled IDs,
    # newly admitted padding rows and later replay retain captured addresses.
    for step, start in enumerate((127, 128, 129, 255, 256, 0, 128)):
        if step == 4:
            request_id = requests[1].py_request_id
            epoch = manager.request_epoch(request_id)
            manager.free_resources(requests[1])
            replacement = LlmRequest(
                request_id=request_id,
                max_new_tokens=256,
                input_tokens=list(range(257)),
                sampling_config=SamplingConfig(),
                is_streaming=False,
            )
            requests[1] = replacement
            assert manager.prepare_context(replacement)
            assert manager.resize_context(replacement, replacement.context_chunk_size)
            assert manager.request_epoch(request_id) != epoch
            manager._stream.synchronize()
        elif step == 5:
            manager.free_resources(requests[1])
            dummy = manager.add_dummy_requests(
                [CUDA_GRAPH_DUMMY_REQUEST_ID], token_nums=[1], is_gen=True
            )
            assert dummy is not None
            requests[1] = dummy[0]
            requests[1].is_cuda_graph_dummy = True
            manager._stream.synchronize()
        selected = (requests if step % 2 == 0 else requests[::-1])[:batch_size]
        starts = [
            0 if getattr(request, "is_cuda_graph_dummy", False) else max(0, start - row)
            for row, request in enumerate(selected)
        ]
        _prepare_decode_metadata(reference, selected, starts)
        expected = {
            name: tensor.clone() for name, tensor in _decode_derived_outputs(reference).items()
        }
        _prepare_decode_metadata(metadata, selected, starts, deferred=True)
        assert pointers == {
            name: tensor.data_ptr() for name, tensor in _decode_derived_outputs(metadata).items()
        }
        for tensor in _decode_derived_outputs(metadata).values():
            tensor.fill_(-997)
        graph.replay()
        for name in expected:
            torch.testing.assert_close(observed[name], expected[name], atol=0, rtol=0)
        _assert_swa_cpu_reference(
            metadata, manager, selected, starts, [1] * batch_size, [0] * batch_size
        )

    # Graph metadata used by a direct caller must still be fully initialized.
    _prepare_decode_metadata(metadata, selected, starts)
    assert not metadata._csa2_deferred_decode_outputs
    for name, tensor in _decode_derived_outputs(metadata).items():
        torch.testing.assert_close(tensor, expected[name], atol=0, rtol=0)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "fallback,manager_requests",
    [
        ("eager", {}),
        ("context", {}),
        ("source", {}),
        ("remote_tail", {}),
    ],
    indirect=["manager_requests"],
)
@torch.inference_mode()
def test_decode_graph_deferral_keeps_unsupported_prepare_paths_complete(manager_requests, fallback):
    manager, requests = manager_requests
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    metadata.is_cuda_graph = fallback != "eager"
    metadata.request_ids = [request.py_request_id for request in requests]
    metadata.seq_lens = torch.ones(2, dtype=torch.int32)
    metadata.num_contexts = 2 if fallback == "context" else 0
    metadata.prompt_lens = [257, 257]
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[127, 128])
    if fallback == "source":
        metadata.set_source_batch([1, 1], [127, 128])
    if fallback == "remote_tail":
        metadata.csa2_remote_tail_mode = "decode"
    with metadata.defer_cuda_graph_decode_outputs():
        metadata.prepare()
    assert not metadata._csa2_deferred_decode_outputs
    assert metadata.csa2_positions.tolist() == [127, 128]
    _assert_swa_cpu_reference(metadata, manager, requests, [127, 128], [1, 1], [0, 0])


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("manager_requests", [{"speculative": True}], indirect=True)
@pytest.mark.parametrize("spec_flag", [True, False], ids=["spec_flag", "no_spec_flag"])
@torch.inference_mode()
def test_spec_decode_graph_deferral_matches_full_prepare_after_correction(
    manager_requests, spec_flag
):
    """A deferred verification graph's endpoints after an acceptance correction equal a full
    preparation's (trtllm-gen leaves the spec flag off for linear drafts)."""
    from contextlib import nullcontext

    manager, requests = manager_requests
    width = 5  # max_draft_len 4 + 1

    def prepare(metadata, starts, deferred):
        metadata.is_spec_decoding_enabled = spec_flag
        metadata.request_ids = [request.py_request_id for request in requests]
        metadata.seq_lens = torch.full((len(requests),), width, dtype=torch.int32)
        metadata.num_contexts = 0
        metadata.prompt_lens = [request.prompt_len for request in requests]
        metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=starts)
        with metadata.defer_cuda_graph_decode_outputs() if deferred else nullcontext():
            metadata.prepare()

    reference = CSA2TrtllmMetadata(
        max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager
    )
    base = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    metadata = base.create_cuda_graph_metadata(len(requests))
    # Fresh, steady and page-crossing steps.
    for step, start in enumerate((120, 123, 126, 127, 131, 140)):
        starts = [start, start + 3]
        correction = torch.tensor(
            [-(step % 3), -((step + 1) % 4)], dtype=torch.int32, device="cuda"
        )
        prepare(reference, starts, deferred=False)
        prepare(metadata, starts, deferred=True)
        assert metadata._csa2_deferred_decode_outputs
        for tensor in _decode_derived_outputs(metadata).values():
            tensor.fill_(-997)
        for prepared in (reference, metadata):
            prepared.kv_lens_cuda[: len(requests)] += correction
            prepared.on_update_kv_lens()
        expected = _decode_derived_outputs(reference)
        observed = _decode_derived_outputs(metadata)
        for name, tensor in expected.items():
            torch.testing.assert_close(observed[name], tensor, atol=0, rtol=0)


@pytest.mark.cpu_only
def test_decode_graph_prepare_scope_restores_proof_after_exception():
    metadata = object.__new__(CSA2TrtllmMetadata)
    with pytest.raises(RuntimeError, match="prepare failed"):
        with metadata.defer_cuda_graph_decode_outputs():
            assert metadata._csa2_defer_decode_outputs
            raise RuntimeError("prepare failed")
    assert not metadata._csa2_defer_decode_outputs


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("length", [1, 128, 129, 1024, 8192])
@torch.inference_mode()
def test_context_metadata_omits_decoder_swa_and_preserves_boundary_global(length):
    layout = CSA2Layout(
        (0, 0) + (2,) * 18 + (1,) * 20,
        (2, 8, 14, 20),
        (2, 8, 14, 20),
        candidate_source_layer_id=20,
    )
    manager = CSA2CacheManager(
        KvCacheConfig(max_gpu_total_bytes=512 << 20, enable_block_reuse=False, dtype="fp8"),
        CacheType.SELFKONLY,
        layout=layout,
        context_swa_layer_limit=20,
        num_layers=40,
        tokens_per_block=128,
        mapping=Mapping(),
        max_seq_len=8320,
        max_batch_size=1,
        max_input_len=8192,
        max_num_tokens=8192,
        dtype=DataType.BF16,
        vocab_size=1024,
    )
    request = LlmRequest(
        request_id=71,
        max_new_tokens=1,
        input_tokens=[i % 1024 for i in range(length)],
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    try:
        assert manager.prepare_context(request)
        assert manager.resize_context(request, length)
        manager._stream.synchronize()
        metadata = CSA2TrtllmMetadata(
            max_num_requests=1, max_num_tokens=8192, kv_cache_manager=manager
        )
        metadata.request_ids = [71]
        metadata.seq_lens = torch.tensor([length], dtype=torch.int32)
        metadata.num_contexts = 1
        metadata.prompt_lens = [length]
        metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
        metadata.prepare()
        initial_pointers = {}
        # Exercise normal publication and direct converter fallback on the same
        # live metadata, then its device-side address refresh.
        for direct in (False, True):
            if direct:
                metadata.prepare_csa2()
            metadata.on_update_kv_lens()
            metadata._ensure_swa_slots()
            # Layer 2, the first with a KV owner, prepares the owner tables.
            metadata.get_compression_batch(2)
            assert set(metadata.csa2_swa_indices) == set(range(40))
            assert set(metadata._csa2_swa_page_tables) == set(range(20))
            assert set(metadata.csa2_global_page_tables) == {2, 8, 14, 20}
            positions = torch.arange(length, dtype=torch.int64, device="cuda")
            for layer in range(40):
                reads = metadata.csa2_swa_indices[layer]
                writes = metadata.csa2_swa_write_slots[layer]
                if direct:
                    assert initial_pointers[layer] == (reads.data_ptr(), writes.data_ptr())
                else:
                    initial_pointers[layer] = (reads.data_ptr(), writes.data_ptr())
                if layer >= 20:
                    assert torch.all(reads == -1)
                    assert torch.all(writes == -1)
                    assert reads.untyped_storage().nbytes() == 8
                else:
                    pages = manager.get_cache_indices(71, layer, CSA2CacheRole.SWA)
                    expected = torch.tensor(pages, device="cuda")[positions // 128] * 128
                    expected += positions % 128
                    torch.testing.assert_close(writes, expected)
                    torch.testing.assert_close(reads[:, -1], expected)
                ratio = layout.compress_ratios[layer]
                expected_visible = (
                    (positions + 1) // ratio if ratio else torch.zeros_like(positions)
                )
                torch.testing.assert_close(metadata.csa2_visible_lengths[layer], expected_visible)
            assert torch.all(metadata.csa2_main_write_slots[20] >= 0)
            assert manager.get_main_buffer(20).data_ptr() == manager.get_main_buffer(39).data_ptr()
        metadata.num_contexts = 0
        with pytest.raises(ValueError, match="context-only cache cannot prepare generation"):
            metadata.prepare_csa2()
    finally:
        manager.free_resources(request)
        manager.shutdown()


_UPLOAD_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=[
            skip_pre_blackwell,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
        ],
    ),
]


def _upload_metadata(device):
    metadata = object.__new__(CSA2TrtllmMetadata)
    metadata.is_cuda_graph = False
    metadata.num_sparse_topk = 256
    for name in ("query_lens_host", "kv_lens", "prompt_lens_cpu", "host_request_types"):
        setattr(metadata, name, torch.empty(4, dtype=torch.int32, device="cpu"))
    for name in ("query_lens_device", "kv_lens_cuda", "prompt_lens_cuda"):
        setattr(metadata, name, torch.empty(4, dtype=torch.int32, device=device))
    metadata.host_total_kv_lens = torch.zeros(2, dtype=torch.int32, device="cpu")
    metadata.prepared_cu_q = torch.empty(5, dtype=torch.int32, device=device)
    metadata.prepared_cu_kv = torch.empty(5, dtype=torch.int32, device=device)
    return metadata


@pytest.mark.parametrize("device", _UPLOAD_DEVICES)
def test_context_uploads_refresh_changing_geometry(device):
    metadata = _upload_metadata(device)
    stream = torch.cuda.Stream() if device == "cuda" else None
    observed = []
    with torch.cuda.stream(stream) if stream is not None else nullcontext():
        if stream is not None:
            torch.cuda._sleep(2_000_000)
        for lengths in ([2, 1], [1, 2], [3], [1, 1, 1], [2, 1], [2, 1]):
            metadata._bind_context_tile(list(lengths))
            observed.append(
                (
                    list(lengths),
                    tuple(
                        tensor.clone()
                        for tensor in (
                            metadata.seq_lens_cuda,
                            metadata.kv_lens_cuda_runtime,
                            metadata.prompt_lens_cuda_runtime,
                            metadata.cu_q_seqlens,
                            metadata.cu_kv_seqlens,
                        )
                    ),
                )
            )
    if stream is not None:
        stream.synchronize()
    for lengths, actual in observed:
        kv = [256 + length - 1 for length in lengths]
        expected = [
            lengths,
            kv,
            lengths,
            list(accumulate(lengths, initial=0)),
            list(accumulate(kv, initial=0)),
        ]
        for tensor, values in zip(actual, expected, strict=True):
            torch.testing.assert_close(
                tensor.cpu(), torch.tensor(values, dtype=torch.int32), rtol=0, atol=0
            )


@pytest.mark.parametrize("device", _UPLOAD_DEVICES)
def test_shared_context_uploads_preserve_owners_and_live_positions(device):
    metadata = _upload_metadata(device)
    layout = SimpleNamespace(
        window_size=128,
        compress_ratios=(1, 2),
        layer=lambda index: SimpleNamespace(kv_source=(0, 1, None)[index]),
    )
    metadata.kv_cache_manager = SimpleNamespace(layout=layout, tokens_per_block=128)
    stream = torch.cuda.Stream() if device == "cuda" else None
    observed = []
    with torch.cuda.stream(stream) if stream is not None else nullcontext():
        if stream is not None:
            torch.cuda._sleep(2_000_000)
        for step, lengths in enumerate(([2, 1], [1, 2], [3], [1, 1, 1], [2, 1])):
            requests = len(lengths)
            first_positions = [190 + step * 11 + request * 37 for request in range(requests)]
            floors = [80 + step + request for request in range(requests)]
            positions = [
                start + offset
                for start, length in zip(first_positions, lengths)
                for offset in range(length)
            ]
            metadata._num_ctx_tokens = sum(lengths)
            metadata.csa2_num_context_requests = requests
            metadata.csa2_request_lengths = lengths
            metadata.csa2_positions = torch.tensor(positions, dtype=torch.int32, device=device)
            metadata.csa2_replay_start_positions = torch.tensor(floors, device=device)
            metadata.csa2_token_requests = torch.tensor(
                [request for request, length in enumerate(lengths) for _ in range(length)],
                device=device,
            )
            metadata._csa2_main_domain_counts = {
                owner: [step + owner + request + 1 for request in range(requests)]
                for owner in (0, 1)
            }
            metadata._prepare_shared_tables(metadata._copy_csa2_tensor)
            metadata._csa2_swa_page_tables = {
                layer: torch.full((requests, 2), 20 + layer + step, device=device)
                for layer in (0, 1, 2)
            }
            metadata.csa2_global_page_tables = {
                owner: torch.full((requests, 2), 40 + owner + step, device=device)
                for owner in (0, 1)
            }
            q = torch.empty(sum(lengths), 1, 512, device=device)
            plans = [metadata._shared_context_plan(q, 64, layer) for layer in (0, 1, 2)]
            swa_offsets = list(accumulate((length + 127 for length in lengths), initial=1))
            # Read all owner plans only after the next owner's uploads have been submitted.
            for owner, plan in zip((0, 1, None), plans, strict=True):
                main_counts = (
                    [0] * requests if owner is None else metadata._csa2_main_domain_counts[owner]
                )
                expected = (
                    [max(0, start - 127, floor) for start, floor in zip(first_positions, floors)],
                    swa_offsets,
                    list(accumulate(main_counts, initial=swa_offsets[-1])),
                )
                observed.append(
                    (
                        tuple(
                            value.clone()
                            for value in (
                                torch.maximum(
                                    (
                                        plan.query_positions[plan.swa_first].long()
                                        - plan.window
                                        + 1
                                    ).clamp_min(0),
                                    plan.swa_floors,
                                ),
                                plan.swa_offsets,
                                plan.main_offsets,
                            )
                        ),
                        expected,
                    )
                )
    if stream is not None:
        stream.synchronize()
    for actual, expected in observed:
        for tensor, values in zip(actual, expected, strict=True):
            torch.testing.assert_close(
                tensor.cpu(), torch.tensor(values, dtype=torch.int64), rtol=0, atol=0
            )


def _descriptor_inputs(
    query_count: int,
    request_count: int,
    source_pages: int,
    page_capacity: int,
    step: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Move page holes and request identities without changing captured tensor shapes."""
    table = [
        [
            -1 if (request + page + step) % 4 == 1 else 3 * request + page + 7 * step
            for page in range(source_pages)
        ]
        for request in range(request_count)
    ]
    table[0][0] = 0  # Physical page zero is allocated, not a hole.
    if step % 2 and request_count > 1:
        table[-1] = [-1] * source_pages
    requests = [
        (query + step) % request_count if query < request_count else request_count + query
        for query in range(query_count)
    ]
    if step % 2:
        requests[-1] = -1
        if query_count > 2:
            requests[1] = request_count
    boundaries = (
        0,
        1,
        INDEX_PAGE_ROWS - 1,
        INDEX_PAGE_ROWS,
        INDEX_PAGE_ROWS + 1,
        page_capacity * INDEX_PAGE_ROWS - 1,
        page_capacity * INDEX_PAGE_ROWS,
        page_capacity * INDEX_PAGE_ROWS + 1,
    )
    visible = [boundaries[(query + step) % len(boundaries)] for query in range(query_count)]
    return (
        torch.tensor(table, dtype=torch.int32),
        torch.tensor(requests, dtype=torch.int64),
        torch.tensor(visible, dtype=torch.int64),
    )


def _descriptor_reference(
    table: torch.Tensor,
    token_requests: torch.Tensor,
    decode_visible: torch.Tensor,
    context_requests: int,
    pages_per_source_page: int,
    page_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scalar logical-page oracle, independent of tensor expansion and gather operations."""
    table_rows = table.tolist()
    blocks, contexts, visible_rows, valid_rows = [], [], [], []
    for token_request, length in zip(token_requests.tolist(), decode_visible.tolist(), strict=True):
        request = token_request - context_requests
        request_valid = 0 <= request < len(table_rows)
        visible = length if request_valid else 0
        row_blocks, row_valid = [], []
        for native_page in range(page_capacity):
            source_page, offset = divmod(native_page, pages_per_source_page)
            allocated = (
                request_valid
                and source_page < len(table_rows[request])
                and table_rows[request][source_page] >= 0
            )
            row_blocks.append(
                table_rows[request][source_page] * pages_per_source_page + offset
                if allocated
                else 0
            )
            row_valid.append(allocated)
        blocks.append(row_blocks)
        contexts.append([max(visible, 1)])
        visible_rows.append(visible)
        valid_rows.append(row_valid)
    return (
        torch.tensor(blocks, dtype=torch.int32),
        torch.tensor(contexts, dtype=torch.int32),
        torch.tensor(visible_rows, dtype=torch.int32),
        torch.tensor(valid_rows, dtype=torch.bool),
    )


def _descriptor_storage(query_count: int, page_capacity: int) -> tuple[torch.Tensor, ...]:
    # Spare rows and columns catch accidental writes outside the active descriptor views.
    return (
        torch.full((query_count + 2, page_capacity + 1), -123, dtype=torch.int32, device="cuda"),
        torch.full((query_count + 2, 1), -123, dtype=torch.int32, device="cuda"),
        torch.full((query_count + 2,), -123, dtype=torch.int32, device="cuda"),
        torch.zeros((query_count + 2, page_capacity + 1), dtype=torch.bool, device="cuda"),
    )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "query_count,request_count,source_pages,page_capacity,pages_per_source_page",
    [
        pytest.param(1, 1, 1, 1, 1, id="single"),
        pytest.param(8, 5, 3, 2, 1, id="truncate-source-pages"),
        pytest.param(16, 9, 3, 8, 2, id="pad-native-capacity"),
        pytest.param(32, 12, 3, 9, 4, id="expanded-truncated-pages"),
        pytest.param(4, 3, 70, 257, 4, id="multi-chunk"),
    ],
)
@torch.inference_mode()
def test_indexer_descriptors_follow_live_graph_inputs(
    query_count: int,
    request_count: int,
    source_pages: int,
    page_capacity: int,
    pages_per_source_page: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay changed contents against eager and scalar references with exact integer parity."""
    monkeypatch.setattr("tensorrt_llm._torch.utils.is_piecewise_running", lambda: False)
    eager = CSA2TrtllmMetadata._fill_indexer_descriptors
    captured = CSA2TrtllmMetadata._fill_indexer_descriptors
    host_inputs = _descriptor_inputs(query_count, request_count, source_pages, page_capacity, 0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        inputs = tuple(tensor.cuda() for tensor in host_inputs)
        storage = _descriptor_storage(query_count, page_capacity)
        blocks, contexts, visible, valid = storage
        outputs = (
            blocks[:query_count, :page_capacity],
            contexts[:query_count],
            visible[:query_count],
            valid[:query_count, :page_capacity],
        )
        eager_outputs = tuple(torch.empty_like(tensor) for tensor in outputs)
        for _ in range(3):
            captured(*inputs, 0, pages_per_source_page, *outputs)
    stream.synchronize()
    pointers = tuple(tensor.data_ptr() for tensor in (*inputs, *outputs))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured(*inputs, 0, pages_per_source_page, *outputs)

    previous = None
    changed = False
    for step in range(1, 6):
        host_inputs = _descriptor_inputs(
            query_count, request_count, source_pages, page_capacity, step
        )
        expected = _descriptor_reference(*host_inputs, 0, pages_per_source_page, page_capacity)
        with torch.cuda.stream(stream):
            for tensor, updated in zip(inputs, host_inputs, strict=True):
                tensor.copy_(updated)
            eager(*inputs, 0, pages_per_source_page, *eager_outputs)
            # Every active element must be rewritten on each replay, including
            # invalid requests and masked holes; previous outputs cannot pass.
            for tensor in outputs:
                tensor.fill_(True if tensor.dtype == torch.bool else -777)
            graph.replay()
        stream.synchronize()
        actual = tuple(tensor.cpu() for tensor in outputs)
        for reference, eager_output, output in zip(expected, eager_outputs, actual, strict=True):
            torch.testing.assert_close(eager_output.cpu(), reference, rtol=0, atol=0)
            torch.testing.assert_close(output, reference, rtol=0, atol=0)
        assert pointers == tuple(tensor.data_ptr() for tensor in (*inputs, *outputs))
        for tensor in storage[:-1]:
            assert torch.all(tensor[query_count:] == -123).item()
        assert not storage[-1][query_count:].any().item()
        assert torch.all(blocks[:, page_capacity:] == -123).item()
        assert not valid[:, page_capacity:].any().item()
        if previous is not None:
            changed |= any(
                not torch.equal(left, right) for left, right in zip(actual, previous, strict=True)
            )
        previous = actual
    assert changed, "The graph must observe changing descriptor inputs"


@pytest.mark.cpu_only
def test_graph_clone_post_init_clears_decode_deferral_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = object.__new__(CSA2TrtllmMetadata)
    metadata._csa2_deferred_decode_outputs = True
    clone = copy(metadata)
    monkeypatch.setattr(TrtllmAttentionMetadata, "__post_init__", lambda self: None)
    clone.__post_init__()
    assert not clone._csa2_deferred_decode_outputs
    assert metadata._csa2_deferred_decode_outputs


@pytest.mark.cpu_only
@pytest.mark.parametrize("entrypoint", ["prepare", "prepare_csa2"])
def test_failed_prepare_clears_decode_deferral_state(
    monkeypatch: pytest.MonkeyPatch, entrypoint: str
) -> None:
    metadata = object.__new__(CSA2TrtllmMetadata)
    metadata._csa2_deferred_decode_outputs = True
    metadata.kv_cache_manager = SimpleNamespace()
    metadata.is_cuda_graph = False
    metadata.kv_lens_cuda = torch.empty(0)

    def fail_prepare() -> None:
        raise ValueError("injected prepare failure")

    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", fail_prepare)
    error = ValueError if entrypoint == "prepare" else TypeError
    message = "injected prepare failure" if entrypoint == "prepare" else "CSA2CacheManager"
    with pytest.raises(error, match=message):
        getattr(metadata, entrypoint)()
    assert not metadata._csa2_deferred_decode_outputs


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_selected_decode_prepare_controls_indexer_dispatch(
    manager_requests: tuple[CSA2CacheManager, list[LlmRequest]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, requests = manager_requests
    base = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    # A shallow graph clone must discard any eligibility inherited from its source.
    base._csa2_deferred_decode_outputs = True
    metadata = base.create_cuda_graph_metadata(2)
    assert not metadata._csa2_deferred_decode_outputs
    assert base._csa2_deferred_decode_outputs
    starts = [127, 128]
    calls = []
    eager = CSA2TrtllmMetadata._fill_indexer_descriptors

    def record_refresh(*args: torch.Tensor | int) -> None:
        calls.append(metadata._csa2_deferred_decode_outputs)
        return eager(*args)

    # The same fused dispatcher serves every preparation mode. Graph parity
    # is checked above; isolate per-owner reuse and preparation state here.
    monkeypatch.setattr(metadata, "_fill_indexer_descriptors", record_refresh)
    monkeypatch.setattr("tensorrt_llm._torch.utils.is_piecewise_running", lambda: True)
    monkeypatch.setattr(
        "tensorrt_llm.deep_gemm.get_paged_mqa_logits_metadata",
        lambda lengths, page_size, sm_count: torch.zeros(
            (1,), dtype=torch.int32, device=lengths.device
        ),
    )

    _prepare_decode_metadata(metadata, requests, starts, deferred=True)
    assert metadata._csa2_deferred_decode_outputs
    assert not metadata._csa2_defer_decode_outputs
    metadata.on_update_kv_lens()
    assert metadata.prepare_indexer(1) is metadata
    assert calls == [True]
    # Layers 1 and 2 share an owner. One serial refresh serves both layers.
    metadata.prepare_indexer(1)
    metadata.prepare_indexer(2)
    assert calls == [True]

    _prepare_decode_metadata(metadata, requests, starts)
    assert not metadata._csa2_deferred_decode_outputs
    metadata.on_update_kv_lens()
    metadata.prepare_indexer(1)
    assert calls == [True, False]

    _prepare_decode_metadata(metadata, requests, starts, deferred=True)
    assert metadata._csa2_deferred_decode_outputs
    metadata.set_source_batch([1, 1], starts)
    _prepare_decode_metadata(metadata, requests, starts, deferred=True)
    assert not hasattr(metadata, "_csa2_source_batch")
    assert not metadata._csa2_deferred_decode_outputs
    metadata.on_update_kv_lens()
    metadata.prepare_indexer(1)
    assert calls == [True, False, False]


@pytest.mark.cpu_only
def test_metadata_v2_replay_preserves_live_speculative_kv_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace
    from unittest.mock import patch

    from tensorrt_llm._torch.attention.backends import interface as interface_module
    from tensorrt_llm._torch.attention.backends.sparse.csa2.decoder_replay import DecoderReplayPlan
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import (
        CSA2Layout,
        CSA2MetadataParams,
    )
    from tensorrt_llm._torch.attention.metadata import core as core_module
    from tensorrt_llm._torch.attention.metadata import csa2 as csa2_module
    from tensorrt_llm._torch.attention.metadata.base import build_metadata
    from tensorrt_llm._torch.attention.metadata.batch_inputs import BatchInputs, MetadataConfig
    from tensorrt_llm._torch.attention.metadata.core import TrtllmCoreMetadata
    from tensorrt_llm._torch.attention.metadata.csa2 import CSA2Metadata
    from tensorrt_llm._torch.attention.metadata.sparse import SparseMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    orig_empty = torch.empty

    def cpu_empty(*args: object, **kwargs: object) -> torch.Tensor:
        if kwargs.get("device") == "cuda":
            kwargs = {**kwargs, "device": "cpu"}
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(
        interface_module.AttentionMetadata,
        "get_empty",
        staticmethod(
            lambda buffers, tensor_shape, dtype, cache_name, capture_graph=False: torch.zeros(
                tensor_shape, dtype=dtype
            )
        ),
    )
    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(core_module, "prefer_pinned", lambda: False)
    monkeypatch.setattr(csa2_module, "apply_decoder_swa_floor", lambda meta, starts: None)

    kv_mgr = SimpleNamespace(
        num_pools=1,
        max_blocks_per_seq=16,
        max_seq_len=1024,
        tokens_per_block=128,
        host_kv_cache_block_offsets=torch.zeros((1, 4, 2, 16), dtype=torch.int32),
        copy_batch_block_offsets=lambda *args, **kwargs: None,
        swa_publication_token=object(),
        open_swa_publication=lambda: object(),
    )
    cfg = MetadataConfig(
        max_num_requests=4,
        max_num_tokens=512,
        max_num_sequences=4,
        kv_cache_manager=kv_mgr,
        sparse_metadata_params=CSA2MetadataParams(
            layout=CSA2Layout((0, 1), (1,), (1,), window_size=128)
        ),
    )
    root = build_metadata([TrtllmCoreMetadata, SparseMetadata, CSA2Metadata], cfg)
    core = root.get_metadata(TrtllmCoreMetadata)
    csa2 = root.get_metadata(CSA2Metadata)
    assert core is not None and csa2 is not None
    graph = core.create_cuda_graph_metadata(1).get_metadata(CSA2Metadata)
    assert graph is not None
    assert graph._csa2_query_tiles is csa2._csa2_query_tiles
    assert graph._csa2_family_workspaces is csa2._csa2_family_workspaces
    assert graph._csa2_prims_ts_arenas is csa2._csa2_prims_ts_arenas

    def stub_prepare_csa2(*, swa_publication=None) -> None:
        csa2._csa2_forward_serial = getattr(csa2, "_csa2_forward_serial", 0) + 1
        csa2.csa2_indices = {}
        csa2.csa2_candidates = {}
        csa2.csa2_candidate_blocks = {}
        csa2.csa2_candidate_counts = {}
        csa2._csa2_last_layer = None

    waited = []
    stream = SimpleNamespace(wait_event=waited.append)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    object.__setattr__(csa2, "prepare_csa2", stub_prepare_csa2)
    object.__setattr__(csa2, "_copy_csa2_tensor", lambda name, tensor: tensor)
    object.__setattr__(csa2, "set_decoder_query_boundary", lambda layer: None)

    # Sequence lengths [400, 7, 6], 2 contexts, window 128 -> first context keeps last 128 rows.
    seq_lens = torch.tensor([400, 7, 6], dtype=torch.int)
    kv_offsets = torch.tensor([-2], dtype=torch.int32)
    step = BatchInputs(
        seq_lens=seq_lens,
        num_contexts=2,
        request_ids=[1, 2, 3],
        prompt_lens=[400, 7, 10],
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0, 0, 10]),
        kv_lens_offsets=kv_offsets,
        stage_host=True,
    )
    root.prepare_all(step)
    assert core.kv_lens_cuda_runtime.tolist() == [400, 7, 14]
    assert core.inputs is step

    total_rows = 400 + 7 + 6
    csa2.csa2_indices = {0: torch.arange(total_rows, dtype=torch.int32).unsqueeze(1)}
    csa2.csa2_candidates = {0: torch.arange(total_rows, dtype=torch.int32).unsqueeze(1)}
    csa2.csa2_candidate_blocks = {0: torch.arange(total_rows, dtype=torch.int32).unsqueeze(1)}
    csa2.csa2_candidate_counts = {0: torch.arange(total_rows, dtype=torch.int32)}
    published = object()
    csa2.publish_candidates_event(0, published)
    csa2.csa2_precomputed_kv_layers = {0}
    csa2._csa2_last_layer = 5

    replay_rows = torch.cat(
        [
            torch.arange(400 - 128, 400, dtype=torch.int64),
            torch.arange(400, 407, dtype=torch.int64),
            torch.arange(407, 413, dtype=torch.int64),
        ]
    )
    plan = DecoderReplayPlan(
        rows=replay_rows,
        replay_seq_lens=torch.tensor([128, 7, 6], dtype=torch.int),
        replay_num_cached=[272, 0, 10],
        saved_seq_lens=seq_lens.clone(),
        saved_num_cached=[0, 0, 10],
        replay_prompt_lens=[128, 7, 10],
        saved_prompt_lens=[400, 7, 10],
        num_encoder_tokens=total_rows,
        swa_floors=[272, 0, 0],
    )

    enter_decoder_replay(root, plan, first_layer=1)
    assert waited == [published]
    assert core.seq_lens_cuda.tolist() == [128, 7, 6]

    # Narrowed publications and live speculative KV endpoint (10 + 6 - 2 = 14) are preserved.
    assert csa2.csa2_indices[0].squeeze(1).tolist() == replay_rows.tolist()
    assert csa2.csa2_candidates[0].squeeze(1).tolist() == replay_rows.tolist()
    assert csa2.csa2_candidate_blocks[0].squeeze(1).tolist() == replay_rows.tolist()
    assert csa2.csa2_candidate_counts[0].tolist() == replay_rows.tolist()
    assert core.kv_lens_cuda_runtime.tolist() == [400, 7, 14]
    assert core.num_tokens == 141
    assert csa2.kv_cache_params.num_cached_tokens_per_seq == [272, 0, 10]
    assert csa2.prompt_lens == [128, 7, 10]

    exit_decoder_replay(root, plan)
    assert core.seq_lens_cuda.tolist() == seq_lens.tolist()
    assert core.base_seq_lens_cuda[:3].tolist() == seq_lens.tolist()
    assert core.kv_lens_cuda_runtime.tolist() == [400, 7, 14]
    assert core.inputs is step
    assert core.num_tokens == total_rows
    assert csa2.kv_cache_params.num_cached_tokens_per_seq == [0, 0, 10]
    assert csa2.prompt_lens == [400, 7, 10]
    assert csa2.csa2_replay_query_rows is None

    # Zero-replay-token branch: begin_decoder_replay returns None and exit restores state cleanly.
    zero_plan = replace(
        plan,
        rows=torch.empty((0,), dtype=torch.int64),
        replay_seq_lens=torch.tensor([0, 0, 0], dtype=torch.int),
        replay_num_cached=[400, 7, 16],
        replay_prompt_lens=[0, 0, 10],
    )
    assert csa2.begin_decoder_replay(zero_plan, first_layer=1) is None
    assert core.num_tokens == 0
    assert csa2.csa2_replay_query_rows.numel() == 0
    csa2.exit_decoder_replay(zero_plan)
    assert core.inputs is step
    assert core.num_tokens == total_rows
    assert core.kv_lens_cuda_runtime.tolist() == [400, 7, 14]
    assert csa2.kv_cache_params.num_cached_tokens_per_seq == [0, 0, 10]
    assert csa2.prompt_lens == [400, 7, 10]

    chunk = BatchInputs(
        seq_lens=torch.tensor([32], dtype=torch.int),
        num_contexts=1,
        request_ids=[1],
        prompt_lens=[1024],
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[992]),
    )
    root.prepare_all(chunk)
    csa2.decoder_context_ends = (1024,)
    identity = plan_decoder_replay(root, 128, private_decoder=True)
    assert identity is not None and identity.swa_floors == [896]
    assert identity.num_replay_tokens == identity.num_encoder_tokens == 32
    enter_decoder_replay(root, identity, first_layer=1)
    core.fmha_step_caches["replay"] = {}
    with patch.object(core_module.device_copy, "copy") as copy_buffer:
        exit_decoder_replay(root, identity)
        copy_buffer.assert_not_called()
    assert core.inputs is chunk
    assert core.prompt_lens == [1024]
    assert not core.fmha_step_caches


@pytest.mark.cpu_only
def test_metadata_v2_owner_staging_epoch_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.attention.metadata.base import _Registry
    from tensorrt_llm._torch.attention.metadata.core import TrtllmCoreMetadata
    from tensorrt_llm._torch.attention.metadata.csa2 import CSA2Metadata

    registry = _Registry()
    root = object.__new__(TrtllmCoreMetadata)
    object.__setattr__(root, "_registry", registry)
    owner = object.__new__(CSA2Metadata)
    object.__setattr__(owner, "_registry", registry)
    registry.add(root)
    registry.add(owner)

    root.kv_cache_manager = object()
    root.is_cuda_graph = False
    owner._csa2_stage_epoch = 1
    registry.sealed = True

    tile = object.__new__(CSA2TrtllmMetadata)
    tile.prepared_lens = torch.zeros(4, dtype=torch.int32)
    tile.num_sparse_topk = 16
    tile.is_cuda_graph = False

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    entry1, compact1 = tile._stage_scratch(root, "g_eager", 4, "serial")
    entry2, compact2 = tile._stage_scratch(root, "g_eager", 4, "serial")
    entry3, scale1 = tile._stage_scratch(root, "g_eager", 4, "scale_serial")
    entry4, scale2 = tile._stage_scratch(root, "g_eager", 4, "scale_serial")
    assert compact1 is True and compact2 is False
    assert scale1 is True and scale2 is False
    assert entry1 is entry2 is entry3 is entry4

    # Advancing only the owner's epoch invalidates both serial and scale_serial.
    owner._csa2_stage_epoch = 2
    _, compact3 = tile._stage_scratch(root, "g_eager", 4, "serial")
    _, scale3 = tile._stage_scratch(root, "g_eager", 4, "scale_serial")
    assert compact3 is True and scale3 is True

    # A fresh set of selections also invalidates scratch within the same epoch.
    owner.csa2_indices = {}
    _, compact4 = tile._stage_scratch(root, "g_eager", 4, "serial")
    assert compact4 is True

    # Add a graph-reserved group, then release the eager context tile.
    tile.is_cuda_graph = True
    tile._stage_scratch(root, "g_graph", 4, "serial")
    assert ("g_eager", 4, 16) in owner._csa2_stage_groups
    assert ("g_graph", 4, 16) in owner._csa2_stage_groups
    assert owner._csa2_stage_groups[("g_eager", 4, 16)]["graph_reserved"] is False
    assert owner._csa2_stage_groups[("g_graph", 4, 16)]["graph_reserved"] is True

    eager_tile = SimpleNamespace(
        _csa2_graph_reserved=False, num_sparse_topk=16, workspace=torch.empty(1)
    )
    owner._csa2_query_tiles = {(0, 0, 4, 0, True, 0, 0, 0, 0): eager_tile}
    owner._release_context_tiles()
    assert ("g_eager", 4, 16) not in owner._csa2_stage_groups
    assert ("g_graph", 4, 16) in owner._csa2_stage_groups


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_prims_ts_metadata_main_bank_rows() -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_metadata import (
        prepare_prims_ts_metadata,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2PrimsTSMainBank
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2BackendForwardArgs
    from tensorrt_llm._torch.attention.backends.sparse.csa2.prims_ts import _PrimsTSMetadata

    rows, width, page_size, max_positions, pool_rows = 4, 17, 8, 25, 64
    source_rows = [
        [7, 0, -1, 4, 0, 7, -1, 16, 24, 31, 26] + [-1] * 6,
        [0, 8] * 8 + [0],
        [64, 2**32, 2**40, -4] + list(range(13)),
        [-1, 0, 1] + [-1] * 14,
    ]
    page_rows = [[1, 0, 2**61, -1], [0, -1, 2, 3]]
    request_rows, visible_rows = [0, 1, -1, 2], [27, 13, 17, 17]
    # Request 0 owns fewer bank rows than its visible selections reach.
    base, counts = 3, [6, 13]
    bank = CSA2PrimsTSMainBank(
        offsets=torch.tensor([base, base + 6, base + 19], device="cuda", dtype=torch.int64),
        base=base,
        rows=sum(counts),
        pages=torch.tensor(page_rows, device="cuda", dtype=torch.int64),
        page_size=page_size,
        num_requests=len(counts),
    )
    selection = torch.tensor(source_rows, device="cuda", dtype=torch.int64)

    def compact(
        main_bank: CSA2PrimsTSMainBank | None, marks: torch.Tensor | None = None
    ) -> _PrimsTSMetadata:
        prepared = _PrimsTSMetadata(
            torch.full((rows, width), 91, device="cuda", dtype=torch.int32),
            torch.full((rows,), -91, device="cuda", dtype=torch.int32),
            torch.full((rows, width), 91, device="cuda", dtype=torch.int32),
            torch.full((rows,), -91, device="cuda", dtype=torch.int32),
        )
        inputs = CSA2BackendForwardArgs(
            swa_pool=torch.empty(pool_rows, 528, device="cuda", dtype=torch.uint8),
            swa_indices=selection,
            main_pool=torch.empty(pool_rows, 288, device="cuda", dtype=torch.uint8),
            topk_indices=selection,
            main_mapping=(
                bank.pages,
                page_size,
                max_positions,
                torch.tensor(request_rows, device="cuda"),
                torch.tensor(visible_rows, device="cuda"),
            ),
        )
        prepare_prims_ts_metadata(inputs, prepared, main_bank, marks)
        return prepared

    physical, banked = compact(None), compact(bank)
    # SWA rows are physical either way.
    torch.testing.assert_close(banked.indices, physical.indices, atol=0, rtol=0)
    torch.testing.assert_close(banked.lengths, physical.lengths, atol=0, rtol=0)
    expected = []
    for row, values in enumerate(source_rows):
        bank_rows = []
        request = request_rows[row]
        for index in values:
            # Exactly the selections the physical path keeps, within the request's rows.
            if not (0 <= request < len(page_rows) and 0 <= index < min(visible_rows[row], 25)):
                continue
            page = page_rows[request][index // page_size]
            if page < 0 or not page * page_size + index % page_size < pool_rows:
                continue
            if index < counts[request]:
                bank_rows.append(sum(counts[:request]) + index)
        expected.append(bank_rows)
    assert banked.extra_lengths.tolist() == [len(values) for values in expected]
    torch.testing.assert_close(
        banked.extra_indices.cpu(),
        torch.tensor(
            [values + [-1] * (width - len(values)) for values in expected], dtype=torch.int32
        ),
        atol=0,
        rtol=0,
    )
    # The truncated request drops its selection of logical row 7.
    assert banked.extra_lengths[0] < physical.extra_lengths[0]

    # Marks set exactly the bank rows some selection keeps; other bytes keep their value.
    kept = sorted({row for values in expected for row in values})
    untouched = next(row for row in range(bank.rows) if row not in kept)
    marks = torch.zeros(bank.rows, device="cuda", dtype=torch.uint8)
    marks[untouched] = 7
    marked = compact(bank, marks)
    torch.testing.assert_close(marked.extra_indices, banked.extra_indices, atol=0, rtol=0)
    torch.testing.assert_close(marked.extra_lengths, banked.extra_lengths, atol=0, rtol=0)
    want = torch.zeros(bank.rows, dtype=torch.uint8)
    want[kept] = 1
    want[untouched] = 7
    torch.testing.assert_close(marks.cpu(), want, atol=0, rtol=0)
    for bad in ((None, marks), (bank, marks[:-1]), (bank, marks.to(torch.int32))):
        with pytest.raises(ValueError, match="marks"):
            compact(*bad)

    with pytest.raises(ValueError, match="logical selections"):
        inputs = CSA2BackendForwardArgs(
            swa_pool=torch.empty(pool_rows, 528, device="cuda", dtype=torch.uint8),
            swa_indices=selection,
            main_pool=torch.empty(pool_rows, 288, device="cuda", dtype=torch.uint8),
            topk_indices=selection,
        )
        prepare_prims_ts_metadata(inputs, compact(None), bank)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_prims_ts_main_bank_plan(manager_requests, monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_bank

    manager, requests = manager_requests
    metadata = CSA2TrtllmMetadata(max_num_requests=2, max_num_tokens=1024, kv_cache_manager=manager)
    _prepare(metadata, requests, [0, 0], [3, 2])
    # A MAIN layer's forward first resolves the deferred context owner tables.
    assert metadata._csa2_pending_owner_tables is not None
    metadata.get_compression_batch(1)
    q = torch.zeros(5, 8, 512, device="cuda", dtype=torch.bfloat16)

    def bank(tile: torch.Tensor, width: int, layer_idx: int | None, **kwargs) -> object:
        return metadata.get_query_tile_metadata(
            tile, width, layer_idx=layer_idx, **kwargs
        ).prims_ts_main_bank

    for layer_idx in (1, 2, 3):
        owner = manager.layout.layer(layer_idx).kv_source
        plan = bank(q, 512, layer_idx, query_start=0, kv_input_mode="packed")
        assert plan is not None
        _, _, offsets, swa_rows, main_rows = metadata._csa2_shared_tables[owner]
        assert plan.offsets is offsets and plan.base == 1 + swa_rows
        assert plan.rows == main_rows == sum(metadata._csa2_main_domain_counts[owner]) > 0
        assert offsets[0].item() == plan.base and offsets[-1].item() == plan.base + plan.rows
        assert plan.num_requests == 2 and plan.pages.shape[0] == 2
        assert plan.page_size == metadata.csa2_global_page_sizes[owner]
        # Its queries select at least as many rows as the requests own.
        assert q.shape[0] * 512 >= plan.rows and not plan.selected_only
    # Repeat calls take the tile memo. Layers of different KV owners share one packed tile,
    # so each repeat restores its own layer's bank rather than keeping the last layer's.
    assert manager.layout.layer(1).kv_source != manager.layout.layer(3).kv_source
    for layer_idx in (1, 3, 1):
        owner = manager.layout.layer(layer_idx).kv_source
        again = bank(q, 512, layer_idx, query_start=0, kv_input_mode="packed")
        assert again is not None and again.offsets is metadata._csa2_shared_tables[owner][2]
    # A tile selecting fewer rows than its requests own decodes only those rows.
    narrow = bank(q, 1, 1, query_start=0, kv_input_mode="packed")
    owner_rows = metadata._csa2_shared_tables[manager.layout.layer(1).kv_source][4]
    assert narrow is not None and narrow.selected_only and narrow.rows == owner_rows > q.shape[0]
    # SWA-only layers, MAIN-free widths, staged tiles and partial or unknown tiles
    # keep decoding in the kernel.
    assert bank(q, 512, 0, query_start=0, kv_input_mode="packed") is None
    assert bank(q, 0, 1, query_start=0, kv_input_mode="packed") is None
    assert bank(q, 512, 1, query_start=0) is None
    assert bank(q[:3], 512, 1, query_start=0, kv_input_mode="packed") is None
    assert bank(q, 512, None, query_start=0, kv_input_mode="packed") is None
    # A phase that owns more MAIN rows than the reservation covers keeps its bank up to the
    # bank's row limit, and decodes in the kernel past it.
    monkeypatch.setattr(_prims_ts_bank, "_RESERVED_BANK_BYTES", 512)
    assert metadata._prims_ts_main_bank(q, 512, 1) is not None
    monkeypatch.setattr(_prims_ts_bank, "_MAX_BANK_BYTES", (owner_rows - 1) * 512)
    assert metadata._prims_ts_main_bank(q, 512, 1) is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "heads,main_keys,swa_keys,cluster",
    [(16, 16, 16, 1), (16, 16, 0, 1), (16, 16, 16, 8), (64, 48, 16, 4), (16, 64, 16, 8)],
)
def test_fp8_pre_main_early_pv_layout_covers_rounded_tile(
    heads: int, main_keys: int, swa_keys: int, cluster: int
) -> None:
    """FP8 early MAIN PV rounds up to 32-row MMA tiles; layout tracks and fits that extent."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import direct_decode

    layout = direct_decode.smem_layout(heads, main_keys, swa_keys, cluster, fp8=True)
    expected_early = ((main_keys + 31) // 32) * 32
    assert layout["early_main_rows"] == expected_early
    assert layout["k_rows"] >= expected_early


@pytest.mark.cpu_only
def test_shared_stage_reuse_parity_failure_and_workspace_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host-side shared-stage reuse/parity state machine and SM103 worklist workspace rate."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import kernel as csa2_kernel
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import quantization as csa2_quant
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2BackendForwardArgs

    class _Pool:
        def __init__(self, cols: int, ptr: int):
            self.ndim, self.dtype, self.shape = 2, torch.uint8, (4, cols)
            self.device, self.is_cuda, self._ptr = torch.device("cpu"), True, ptr

        def stride(self, dim: int) -> int:
            return self.shape[1] if dim == 0 else 1

        def data_ptr(self) -> int:
            return self._ptr

    md = object.__new__(CSA2TrtllmMetadata)
    md._num_tokens, md.num_sparse_topk = 2, 256
    md.swa_pool = torch.empty((1, 512), dtype=torch.bfloat16)
    md.shared_pool = torch.empty((16, 512), dtype=torch.float8_e4m3fn)
    md.shared_plan = SimpleNamespace(main_rows=65536)
    swa_idx = torch.zeros((2, 2), dtype=torch.int64)
    topk_idx = torch.zeros((2, 2), dtype=torch.int64)
    logical = torch.zeros((2, 2), dtype=torch.int32)
    swa_pool, main_a, main_b = _Pool(528, 0x1000), _Pool(288, 0x2000), _Pool(288, 0x3000)
    src = SimpleNamespace(csa2_indices=torch.zeros(2), _csa2_stage_epoch=0)
    state = SimpleNamespace(metadata=src)
    calls, fail = [], [False]

    def fake_stage(*_a, **kw):
        calls.append((kw["compact"], kw["reuse_main"], kw["parity"], kw["use_sm103_worklist"]))
        if fail[0]:
            raise RuntimeError("injected staging failure")
        md._csa2_shared_format = "sm103_worklist"

    monkeypatch.setattr(csa2_quant, "_fused_gather_supported", lambda _: False)
    monkeypatch.setattr(csa2_kernel, "can_use_sm103_shared_stage", lambda *a: True)
    monkeypatch.setattr(csa2_kernel, "stage_shared_rows", fake_stage)

    def run(group, pool=main_a):
        args = CSA2BackendForwardArgs(
            swa_pool=swa_pool,
            swa_indices=swa_idx,
            main_pool=pool,
            topk_indices=topk_idx,
            stage_group=group,
            state=state,
        )
        md.stage_selected(args, main_logical=logical)

    # Initial group -> repeated group -> changed index source (same owner) -> epoch & pool changes.
    run((0, 0, 0))
    run((0, 0, 0))
    run((0, 1, 0))
    src._csa2_stage_epoch = 1
    run((0, 1, 0))
    run((0, 2, 0), pool=main_b)
    assert calls == [
        (True, False, 0, True),
        (False, False, 1, True),
        (True, True, 0, True),
        (True, False, 0, True),
        (True, False, 0, True),
    ]
    assert md._csa2_shared_parity == 0 and md._csa2_shared_owner_serial is not None
    # Failure clears published serials before staging so retry compacts fresh and commits on success.
    fail[0] = True
    with pytest.raises(RuntimeError, match="injected staging failure"):
        run((0, 2, 0), pool=main_b)
    assert md._csa2_shared_serial is None and md._csa2_shared_owner_serial is None
    fail[0] = False
    run((0, 2, 0), pool=main_b)
    assert calls[-1] == (True, False, 0, True)
    assert md._csa2_shared_serial is not None and md._csa2_shared_owner_serial is not None

    layout = SimpleNamespace(
        kv_source_layer_ids=(0,),
        index_source_layer_ids=(0,),
        compress_ratios={0: 1},
        index_head_dim=128,
    )
    cfg = SimpleNamespace(
        pretrained_config=None,
        quant_config=None,
        sparse_attention_config=None,
        extra_attrs={"kv_cache_dtype": "fp8"},
    )
    monkeypatch.delenv("TRTLLM_CSA2_DISABLE_SM103_INDEXER", raising=False)
    monkeypatch.setattr(CSA2Layout, "from_hf_config", lambda _: layout)
    monkeypatch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 100)
    sm100_rate = CSA2TrtllmMetadata.context_workspace_bytes_per_token(cfg)
    monkeypatch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 103)
    sm103_rate = CSA2TrtllmMetadata.context_workspace_bytes_per_token(cfg)
    assert sm103_rate - sm100_rate == 8
    monkeypatch.setenv("TRTLLM_CSA2_DISABLE_SM103_INDEXER", "1")
    assert CSA2TrtllmMetadata.context_workspace_bytes_per_token(cfg) == sm100_rate
    monkeypatch.delenv("TRTLLM_CSA2_DISABLE_SM103_INDEXER", raising=False)

    # Escape hatch overrides cached auxiliary support and restores when cleared;
    # indexer and auxiliary capability probes maintain independent cache entries.
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import sm103_support

    monkeypatch.setattr(sm103_support, "_NATIVE_SUPPORT_CACHE", {})
    aux_probes, idx_probes = [0], [0]

    def _aux_probe():
        aux_probes[0] += 1
        return True

    def _idx_probe():
        idx_probes[0] += 1
        return False

    monkeypatch.setattr(torch.ops.trtllm, "csa2_aux_sm103_supported", _aux_probe)
    monkeypatch.setattr(torch.ops.trtllm, "csa2_indexer_sm103_supported", _idx_probe)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    assert csa2_kernel.sm103_aux_supported(0) is True
    assert sm103_support.sm103_indexer_supported(0) is False
    # Second query hits cache and must preserve distinct values without re-probing.
    assert csa2_kernel.sm103_aux_supported(0) is True
    assert sm103_support.sm103_indexer_supported(0) is False
    monkeypatch.setenv("TRTLLM_CSA2_DISABLE_SM103_INDEXER", "1")
    assert csa2_kernel.sm103_aux_supported(0) is False
    monkeypatch.delenv("TRTLLM_CSA2_DISABLE_SM103_INDEXER", raising=False)
    assert csa2_kernel.sm103_aux_supported(0) is True
    assert aux_probes == [1] and idx_probes == [1]

    # Transient probe exceptions fall back without poisoning the support caches.
    flaky_op, flaky_dev = [0], [0]

    def _flaky_probe():
        flaky_op[0] += 1
        if flaky_op[0] == 1:
            raise RuntimeError("transient cuda error")
        return True

    def _flaky_cap(_dev):
        flaky_dev[0] += 1
        if flaky_dev[0] == 1:
            raise RuntimeError("transient capability error")
        return (10, 3)

    monkeypatch.setattr(sm103_support, "_SM103_DEVICE_CACHE", {})
    monkeypatch.setattr(torch.ops.trtllm, "csa2_aux_sm103_supported", _flaky_probe)
    monkeypatch.setattr(torch.cuda, "get_device_capability", _flaky_cap)
    assert csa2_kernel.sm103_aux_supported(0) is False
    assert csa2_kernel.sm103_aux_supported(0) is True
    assert csa2_kernel.sm103_aux_supported(0) is True
    assert sm103_support.is_sm103_device(0) is False
    assert sm103_support.is_sm103_device(0) is True
    assert sm103_support.is_sm103_device(0) is True
    assert flaky_op == [2] and flaky_dev == [2]

    # Fake kernel returns contiguous gathered [N, 512] BF16 metadata on source device.
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        f_src = torch.empty((3, 512), dtype=torch.bfloat16, device="cuda")
        f_idx = torch.empty((2,), dtype=torch.int64, device="cuda")
        f_w = torch.empty((512,), dtype=torch.bfloat16, device="cuda")
        f_out = torch.ops.trtllm.csa2_gather_rmsnorm_bf16_d512_sm103(f_src, f_idx, f_w, 1e-6)
        assert f_out.shape == (2, 512) and f_out.dtype == torch.bfloat16
        assert f_out.device == f_src.device and f_out.is_contiguous()

    # Real replay gather selector across owners and negative branches.
    md.csa2_replay_mode = "encoder"
    md.csa2_positions = torch.arange(6, dtype=torch.int32)
    idx0, idx1 = torch.tensor([1, 4]), torch.tensor([0, 2, 5])
    md.csa2_global_source_indices = {0: idx0, 1: idx1, 2: torch.empty(0, dtype=torch.int64)}
    x6 = torch.empty((6, 4))
    assert md.global_source_gather_indices(0, x6) is idx0
    assert md.global_source_gather_indices(1, x6) is idx1
    assert md.global_source_gather_indices(2, x6) is None
    assert md.global_source_gather_indices(0, x6[:4]) is None
    assert md.global_source_gather_indices(0, x6, x6) is None
    md.csa2_replay_mode = None
    assert md.global_source_gather_indices(0, x6) is None

    # Real can_use_sm103_shared_stage requires 528-byte scaled SWA format, and real
    # stage_shared_rows downgrades when compact=False encounters missing worklist buffers.
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import selection_forward_key

    monkeypatch.undo()
    monkeypatch.setattr(csa2_kernel, "sm103_aux_supported", lambda _: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    big_plan = SimpleNamespace(main_rows=32768)
    assert csa2_kernel.can_use_sm103_shared_stage(
        md.shared_pool, swa_pool, main_a, big_plan, md, 2, "swa"
    )
    assert not csa2_kernel.can_use_sm103_shared_stage(
        md.shared_pool, swa_pool, main_a, big_plan, md, 2, "swa_fp8"
    )
    assert not csa2_kernel.can_use_sm103_shared_stage(
        md.shared_pool, _Pool(512, 0x1000), main_a, big_plan, md, 2, "swa"
    )
    monkeypatch.setattr(csa2_quant, "_fused_gather_supported", lambda _: False)
    monkeypatch.setattr(csa2_kernel, "can_use_sm103_shared_stage", lambda *a: True)
    monkeypatch.setattr(
        csa2_kernel, "_cache_kernels", lambda: SimpleNamespace(SharedDecodeKernel=lambda *a: None)
    )
    launch_tags = []
    monkeypatch.setattr(csa2_kernel, "_launch", lambda key, *a, **kw: launch_tags.append(key[0]))
    monkeypatch.setattr(csa2_kernel, "_ptr", lambda *a, **kw: 0)
    monkeypatch.setattr(csa2_kernel, "_stream", lambda *a, **kw: 0)
    md2 = object.__new__(CSA2TrtllmMetadata)
    md2._num_tokens, md2.num_sparse_topk = 2, 256
    md2.swa_pool = torch.empty((1, 512), dtype=torch.bfloat16)
    md2.shared_pool = torch.empty((6, 512), dtype=torch.float8_e4m3fn)
    md2._csa2_shared_selected = torch.zeros(6, dtype=torch.int32)
    md2._csa2_shared_main_scales = torch.zeros(2, dtype=torch.int32)
    md2.prepared_counter = torch.zeros(1, dtype=torch.uint32)
    md2.prepared_indices = torch.zeros((2, 256), dtype=torch.int32)
    md2.prepared_lens = torch.zeros(2, dtype=torch.int32)
    md2.mla_bmm1_scale = torch.zeros(2, dtype=torch.float32)
    md2.mla_bmm2_scale = torch.zeros(1, dtype=torch.float32)
    md2.shared_plan = SimpleNamespace(
        swa_rows=2,
        main_rows=3,
        swa_pages=torch.zeros((1, 1), dtype=torch.int32),
        main_pages=torch.zeros((1, 1), dtype=torch.int32),
        swa_starts=torch.zeros(1, dtype=torch.int64),
        swa_offsets=torch.zeros(2, dtype=torch.int64),
        main_offsets=torch.zeros(2, dtype=torch.int64),
        swa_page_size=8,
        main_page_size=8,
        num_requests=1,
    )
    md2._csa2_shared_format = "sm103_worklist"
    md2._csa2_shared_serial = ((0, 0, 0), "swa", *selection_forward_key(src), 2)
    md2._csa2_shared_parity = 0
    md2.stage_selected(
        CSA2BackendForwardArgs(
            swa_pool=swa_pool,
            swa_indices=swa_idx,
            main_pool=main_a,
            topk_indices=topk_idx,
            stage_group=(0, 0, 0),
            state=state,
        ),
        main_logical=logical,
        kv_scale_orig_quant=torch.ones(1),
        kv_scale_quant_orig=torch.ones(1),
        q_scale_quant_orig=torch.ones(1),
    )
    assert md2._csa2_shared_format == "fallback"
    assert launch_tags == ["shared_decode"]


@pytest.mark.cpu_only
def test_sm103_gen_fmha_non_sm103_python_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-SM103 capability and missing native op symbol fail closed in gen_fmha Python helpers."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import gen_fmha

    gen_fmha.gen_fmha_device_supported.cache_clear()
    try:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_kw: (10, 0))
        assert not gen_fmha.gen_fmha_device_supported(0)
        assert not gen_fmha.sm103_engine_supported(0)

        # Missing native probe symbol on an SM103-capable device must return False without entering CUDA context.
        gen_fmha.gen_fmha_device_supported.cache_clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_kw: (10, 3))
        monkeypatch.setattr(torch.ops, "trtllm", SimpleNamespace())

        def _forbid_cuda_device(_idx: int):
            raise AssertionError("should not enter CUDA device context when op symbol is missing")

        monkeypatch.setattr(torch.cuda, "device", _forbid_cuda_device)
        assert gen_fmha.gen_fmha_device_supported(0)
        assert not gen_fmha.sm103_engine_supported(0)
    finally:
        gen_fmha.gen_fmha_device_supported.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_sm103_gen_fmha_non_sm103_op_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """On non-SM103 CUDA GPUs, csa2_sparse_gen_fmha fails closed without module-level fused-decode skip."""
    import tensorrt_llm  # noqa: F401
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import gen_fmha

    dev = torch.cuda.current_device()
    if torch.cuda.get_device_capability(dev) != (10, 3):
        assert not torch.ops.trtllm.csa2_sparse_gen_fmha_supported()
        assert not gen_fmha.sm103_engine_supported(dev)
        with pytest.raises(RuntimeError, match="SM103"):
            torch.ops.trtllm.csa2_sparse_gen_fmha(
                torch.zeros((128, 512), device="cuda", dtype=torch.float8_e4m3fn),
                torch.zeros((4, 64, 512), device="cuda", dtype=torch.float8_e4m3fn),
                torch.zeros((4, 128), device="cuda", dtype=torch.int32),
                torch.ones((4,), device="cuda", dtype=torch.int32),
                torch.ones((2,), device="cuda", dtype=torch.float32),
                torch.ones((1,), device="cuda", dtype=torch.float32),
                None,
                torch.empty((4, 64, 512), device="cuda", dtype=torch.bfloat16),
            )
    gen_fmha.gen_fmha_device_supported.cache_clear()
    try:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_kw: (10, 0))
        assert not gen_fmha.gen_fmha_device_supported(dev)
        assert not gen_fmha.sm103_engine_supported(dev)
    finally:
        gen_fmha.gen_fmha_device_supported.cache_clear()

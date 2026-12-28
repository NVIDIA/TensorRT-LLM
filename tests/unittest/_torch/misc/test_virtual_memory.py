# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import gc
from pathlib import Path

import pytest
import torch
from utils.util import get_current_process_gpu_memory

import tensorrt_llm
from tensorrt_llm._torch import virtual_memory
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import \
    KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import (CacheLevel,
                                                      GpuCacheTierConfig,
                                                      KVCacheManagerConfig)


@pytest.fixture(scope="function", autouse=True)
def cuda_sync_fixture():
    """
    Synchronizes CUDA to catch device errors.
    """

    torch.cuda.synchronize()
    yield
    torch.cuda.synchronize()


@pytest.fixture(scope="function", autouse=True)
def clean_cache():
    gc.collect()
    torch.cuda.empty_cache()
    yield
    gc.collect()
    torch.cuda.empty_cache()


def test_basic(process_gpu_memory_info_available):
    memory_usage_begin = get_current_process_gpu_memory()

    alloc_size = 256 * 1024 * 1024
    tag = "test_tag"

    with virtual_memory.scope(tag) as pool:
        tensor = torch.full([alloc_size], 42, dtype=torch.int8, device='cuda')
        memory_usage_materialized = get_current_process_gpu_memory()
        if process_gpu_memory_info_available:
            assert memory_usage_begin + alloc_size == memory_usage_materialized

    assert tensor[0].item() == 42

    torch.cuda.synchronize()
    virtual_memory.release_with_tag(tag)

    memory_usage_released = get_current_process_gpu_memory()
    if process_gpu_memory_info_available:
        assert memory_usage_begin == memory_usage_released

    torch.cuda.synchronize()
    virtual_memory.materialize_with_tag(tag)

    memory_usage_rematerialized = get_current_process_gpu_memory()
    if process_gpu_memory_info_available:
        assert memory_usage_begin + alloc_size == memory_usage_rematerialized

    torch.fill_(tensor, 24)
    assert tensor[0].item() == 24

    del tensor
    del pool

    memory_usage_end = get_current_process_gpu_memory()
    if process_gpu_memory_info_available:
        assert memory_usage_begin == memory_usage_end


@pytest.mark.parametrize("mode", [
    virtual_memory.RestoreMode.DISK, virtual_memory.RestoreMode.NONE,
    virtual_memory.RestoreMode.MEMSET
])
def test_disk_backup_two_cycles(tmp_path: Path,
                                mode: virtual_memory.RestoreMode) -> None:
    tag = "model_weights"
    disk = mode == virtual_memory.RestoreMode.DISK
    if disk:
        import errno
        import fcntl
        import os
        import tempfile

        with tempfile.TemporaryFile(dir=tmp_path) as probe:
            try:
                fcntl.fcntl(probe, fcntl.F_SETFL, os.O_DIRECT)
                os.posix_fallocate(probe.fileno(), 0, 65536)
            except OSError as error:
                if error.errno not in (errno.EINVAL, errno.EOPNOTSUPP,
                                       errno.ENOSYS):
                    raise
                pytest.skip(
                    "Set TMPDIR to a filesystem supporting direct I/O and fallocate"
                )
    directory = tmp_path if disk else tmp_path / "missing"
    with virtual_memory.scope(tag, mode,
                              disk_backup_dir=str(directory)) as pool:
        with virtual_memory.preserve_contents():
            tensor = torch.full((65537, ), 17, dtype=torch.uint8, device="cuda")
    address = tensor.data_ptr()
    for value in (17, 29):
        tensor.fill_(value)
        torch.cuda.synchronize()
        virtual_memory.release_with_tag(tag)
        usage = virtual_memory.backup_bytes([tag])
        if disk:
            assert usage["disk_backup_bytes"] >= tensor.numel()
            assert usage["host_backup_bytes"] == 0
        else:
            assert usage["disk_backup_bytes"] == 0
            assert usage["host_backup_bytes"] >= tensor.numel()
        virtual_memory.materialize_with_tag(tag)
        assert tensor.data_ptr() == address
        assert torch.all(tensor == value).item()
    del tensor, pool
    assert list(tmp_path.iterdir()) == []


def test_rejection_buffers_wake_zeroed_without_backup() -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor_creator import \
        _spec_metadata_scope
    from tensorrt_llm._torch.speculative.interface import SpecMetadata
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, SleepConfig

    tag = ExecutorMemoryType.SPEC_RESOURCES
    sleep = SleepConfig(restore_modes={tag: "CPU"})
    pools = {}
    metadata = SpecMetadata(max_num_requests=2,
                            num_seq_slots=4,
                            max_draft_len=2,
                            max_total_draft_tokens=2,
                            use_rejection_sampling=True,
                            vocab_size=7,
                            draft_vocab_size=3)
    with _spec_metadata_scope(sleep, pools, "scratch"):
        metadata.prepare_rejection_sampling_buffers()
    buffers = (metadata.draft_probs, metadata.batch_slot_ids,
               metadata.full_draft_probs)
    addresses = [tensor.data_ptr() for tensor in buffers]
    for tensor in buffers:
        tensor.fill_(7)
    torch.cuda.synchronize()
    virtual_memory.release_with_tag(tag.value)
    usage = virtual_memory.backup_bytes([tag.value])
    virtual_memory.materialize_with_tag(tag.value)
    assert usage == {"host_backup_bytes": 0, "disk_backup_bytes": 0}
    metadata.prepare_rejection_sampling_buffers()
    for tensor, address in zip((metadata.draft_probs, metadata.batch_slot_ids,
                                metadata.full_draft_probs), addresses):
        assert tensor.data_ptr() == address
        assert torch.count_nonzero(tensor).item() == 0


def test_nested_scope(process_gpu_memory_info_available):
    memory_usage_begin = get_current_process_gpu_memory()

    alloc_size = 256 * 1024 * 1024
    outer_tag = "outer_tag"
    inner_tag = "inner_tag"

    with virtual_memory.scope(outer_tag) as outer_pool:
        outer_tensor = torch.full([alloc_size],
                                  42,
                                  dtype=torch.int8,
                                  device='cuda')

        with virtual_memory.scope(inner_tag) as inner_pool:
            inner_tensor = torch.full([alloc_size],
                                      24,
                                      dtype=torch.int8,
                                      device='cuda')
            memory_usage_both = get_current_process_gpu_memory()
            if process_gpu_memory_info_available:
                assert memory_usage_begin + 2 * alloc_size == memory_usage_both

        # After inner scope exits, allocations resume on the outer scope
        extra_outer = torch.full([alloc_size],
                                 99,
                                 dtype=torch.int8,
                                 device='cuda')

    assert outer_tensor[0].item() == 42
    assert inner_tensor[0].item() == 24
    assert extra_outer[0].item() == 99

    # Release only the inner tag - outer allocations stay materialized
    torch.cuda.synchronize()
    virtual_memory.release_with_tag(inner_tag)

    memory_after_inner_release = get_current_process_gpu_memory()
    if process_gpu_memory_info_available:
        assert memory_after_inner_release == memory_usage_begin + 2 * alloc_size

    assert outer_tensor[0].item() == 42
    assert extra_outer[0].item() == 99

    # Release the outer tag
    torch.cuda.synchronize()
    virtual_memory.release_with_tag(outer_tag)

    memory_after_both_release = get_current_process_gpu_memory()
    if process_gpu_memory_info_available:
        assert memory_after_both_release == memory_usage_begin

    # Re-materialize both tags
    torch.cuda.synchronize()
    virtual_memory.materialize_with_tag(inner_tag)
    virtual_memory.materialize_with_tag(outer_tag)

    memory_rematerialized = get_current_process_gpu_memory()
    if process_gpu_memory_info_available:
        assert memory_rematerialized == memory_usage_begin + 3 * alloc_size

    torch.fill_(outer_tensor, 1)
    torch.fill_(inner_tensor, 2)
    torch.fill_(extra_outer, 3)
    assert outer_tensor[0].item() == 1
    assert inner_tensor[0].item() == 2
    assert extra_outer[0].item() == 3

    del outer_tensor, inner_tensor, extra_outer
    del outer_pool, inner_pool

    memory_usage_end = get_current_process_gpu_memory()
    if process_gpu_memory_info_available:
        assert memory_usage_end == memory_usage_begin


def test_restore():
    alloc_size = 1024 * 1024
    tag = "test_tag"

    with virtual_memory.scope(tag, virtual_memory.RestoreMode.PINNED) as pool:
        tensor = torch.full([alloc_size], 42, dtype=torch.int8, device='cuda')

    assert tensor[0].item() == 42

    torch.cuda.synchronize()
    virtual_memory.release_with_tag(tag)

    torch.cuda.synchronize()

    virtual_memory.materialize_with_tag(tag)
    torch.cuda.synchronize()

    assert tensor[0].item() == 42

    del tensor
    del pool


@pytest.mark.parametrize("is_v2", [True, False])
def test_kv_cache_creator_keeps_v2_manager_metadata(is_v2):
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor._util import _create_kv_cache_manager

    tensors = []
    base_cls = KVCacheManagerV2 if is_v2 else KVCacheManager

    class RecordingManager(base_cls):

        def __init__(self, *args, **kwargs):
            tensors.append(
                torch.full([1024], 42, dtype=torch.int8, device='cuda'))

    model_config = SimpleNamespace(pretrained_config=SimpleNamespace(
        architectures=["LlamaForCausalLM"],
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=32,
        vocab_size=128,
        torch_dtype=torch.bfloat16),
                                   quant_config=None,
                                   sparse_attention_config=None,
                                   disable_mm_encoder=False)
    tag = "kv_cache_creator_metadata"

    with virtual_memory.scope(tag, virtual_memory.RestoreMode.MEMSET) as pool:
        _create_kv_cache_manager(model_engine=None,
                                 kv_cache_manager_cls=RecordingManager,
                                 mapping=Mapping(world_size=1,
                                                 tp_size=1,
                                                 pp_size=1),
                                 kv_cache_config=KvCacheConfig(),
                                 tokens_per_block=4,
                                 max_seq_len=16,
                                 max_batch_size=1,
                                 spec_config=None,
                                 sparse_attention_config=None,
                                 max_num_tokens=16,
                                 max_beam_width=1,
                                 kv_connector_manager=None,
                                 model_config=model_config,
                                 dtype=torch.bfloat16)

    torch.cuda.synchronize()
    virtual_memory.release_with_tag(tag)
    virtual_memory.materialize_with_tag(tag)
    torch.cuda.synchronize()

    # V2 metadata survives a discarding KV restore mode; V1 allocations follow it.
    assert tensors[0][0].item() == (42 if is_v2 else 0)

    tensors.clear()
    del pool


class _KVCacheManagerV2WithColdGpu(KVCacheManagerV2):

    def _build_cache_config(
            self, config: KVCacheManagerConfig) -> KVCacheManagerConfig:
        config = super()._build_cache_config(config)
        gpu_quota = config.cache_tiers[0].quota
        config.cache_tiers = [
            config.cache_tiers[0],
            GpuCacheTierConfig(quota=gpu_quota),
            *config.cache_tiers[1:],
        ]
        return config


@pytest.mark.parametrize("manager_cls,restore_mode", [
    (KVCacheManager, virtual_memory.RestoreMode.NONE),
    (KVCacheManagerV2, virtual_memory.RestoreMode.NONE),
    (KVCacheManagerV2, virtual_memory.RestoreMode.MEMSET),
    (KVCacheManagerV2, virtual_memory.RestoreMode.CPU),
    (_KVCacheManagerV2WithColdGpu, virtual_memory.RestoreMode.CPU),
])
def test_kv_cache_manager(process_gpu_memory_info_available, manager_cls,
                          restore_mode):
    is_v2 = issubclass(manager_cls, KVCacheManagerV2)
    kv_cache_params = {
        "kv_cache_config": KvCacheConfig(max_tokens=1024),
        "kv_cache_type": CacheType.SELF,
        "num_layers": 8,
        "num_kv_heads": 256,
        "head_dim": 64,
        "tokens_per_block": 64,
        "max_seq_len": 1024,
        "max_batch_size": 1,
        "mapping": Mapping(world_size=1, tp_size=1, rank=0),
        "dtype": tensorrt_llm.bindings.DataType.FP8,
    }
    if is_v2:
        # Exercise the static device-side page-index conversion tables too.
        kv_cache_params["head_dim"] = [64, 32] * 4
        kv_cache_params["kv_cache_config"].host_cache_size = (
            0 if restore_mode == virtual_memory.RestoreMode.NONE else 8 << 20
            if restore_mode == virtual_memory.RestoreMode.MEMSET else 1 << 30)

    mgr = manager_cls(**kv_cache_params)
    if is_v2:
        # Warm one-time process-wide native page migration resources.
        mgr.add_dummy_requests([123], token_nums=[128], is_gen=True)
        mgr.release_memory(restore_mode)
        mgr.materialize_memory()
    mgr.shutdown()
    del mgr

    memory_usage_begin = get_current_process_gpu_memory()

    tag = "test_tag"
    cache_size = torch.empty(
        [
            2,  # KV
            8,  # Layers
            256,  # Heads
            1024,  # Tokens
            64,  # Head dim
        ],
        dtype=torch.float8_e4m3fn,
        device='meta')

    alloc_size = cache_size.nelement()
    if is_v2:
        alloc_size = alloc_size * 3 // 4

    metadata = expected_metadata = None
    with virtual_memory.scope(tag, restore_mode) as pool:
        # Mirrors the factory's per-manager metadata preservation scope.
        with (virtual_memory.preserve_contents()
              if is_v2 else contextlib.nullcontext()):
            mgr = manager_cls(**kv_cache_params)
        if is_v2:
            assert mgr._use_per_layer_page_tables
            metadata = mgr._device_attention_op_scales
            expected_metadata = metadata.cpu()
            gpu_levels = [
                CacheLevel(level)
                for level, tier in enumerate(mgr.impl.init_config.cache_tiers)
                if isinstance(tier, GpuCacheTierConfig)
            ]
            alloc_size = sum(stat.total * sum(stat.slot_sizes)
                             for level in gpu_levels
                             for stat in mgr.impl.get_storage_statistics(level))
        memory_usage_materialized = get_current_process_gpu_memory()
        if process_gpu_memory_info_available:
            if is_v2:
                assert memory_usage_materialized >= memory_usage_begin + alloc_size
            else:
                assert memory_usage_materialized == memory_usage_begin + alloc_size

    buffers = mgr.get_buffers(0)
    pointers = [buffer.data_ptr() for buffer in buffers]
    resource = None
    dummy = None
    if is_v2:
        from types import SimpleNamespace

        resource = SimpleNamespace(
            release_memory=lambda tags, manager=mgr: manager.release_memory(
                restore_mode),
            materialize_memory=lambda tags, manager=mgr: manager.
            materialize_memory(),
        )
        dummy = mgr.add_dummy_requests([123], token_nums=[128], is_gen=True)[0]
    for cycle in range(2):
        for buffer in buffers:
            buffer.fill_(cycle + 1)
        torch.cuda.synchronize()
        assert virtual_memory.release_with_tag(tag, resource=resource) > 0
        memory_usage_released = get_current_process_gpu_memory()
        if process_gpu_memory_info_available:
            if is_v2:
                assert memory_usage_materialized - memory_usage_released >= alloc_size
            else:
                assert memory_usage_materialized - memory_usage_released == alloc_size
        assert virtual_memory.materialize_with_tag(tag, resource=resource) > 0
        torch.cuda.synchronize()
        memory_usage_rematerialized = get_current_process_gpu_memory()
        if process_gpu_memory_info_available:
            if is_v2:
                assert memory_usage_rematerialized - memory_usage_released >= alloc_size
            else:
                assert memory_usage_rematerialized - memory_usage_released == alloc_size
        assert [buffer.data_ptr() for buffer in mgr.get_buffers(0)] == pointers
        if is_v2:
            assert metadata is not None and expected_metadata is not None
            assert torch.equal(metadata.cpu(), expected_metadata)
            assert dummy is not None
            assert mgr.kv_cache_map[dummy.py_request_id].is_active
        if restore_mode == virtual_memory.RestoreMode.CPU:
            # Only the held request's pages are preserved.
            assert dummy is not None
            pages = mgr.get_batch_cache_indices([dummy.py_request_id],
                                                layer_idx=0)[0]
            assert pages
            for page in pages:
                assert torch.all(
                    mgr.get_buffers(0)[page].cpu().float() == cycle + 1)
        elif is_v2 or restore_mode == virtual_memory.RestoreMode.MEMSET:
            for buffer in buffers:
                assert torch.all(buffer.cpu().float() == 0)

    del buffer, buffers
    del metadata, expected_metadata
    # Destruction must also be valid while the physical pages are released.
    virtual_memory.release_with_tag(tag, resource=resource)

    mgr.shutdown()
    del dummy, resource
    del mgr
    del pool

    memory_usage_end = get_current_process_gpu_memory()
    if process_gpu_memory_info_available:
        assert memory_usage_begin == memory_usage_end


@pytest.mark.parametrize(
    "restore_mode",
    [virtual_memory.RestoreMode.CPU, virtual_memory.RestoreMode.MEMSET])
def test_cuda_graph(process_gpu_memory_info_available, restore_mode):
    from types import SimpleNamespace

    def work(input: torch.Tensor) -> torch.Tensor:
        intermediate = input + input
        output = input + intermediate
        return output

    g = torch.cuda.CUDAGraph()
    tag = "cuda_graph"

    def make_manager() -> KVCacheManagerV2:
        return KVCacheManagerV2(
            kv_cache_config=KvCacheConfig(max_gpu_total_bytes=4 << 20,
                                          host_cache_size=8 << 20),
            kv_cache_type=CacheType.SELF,
            num_layers=1,
            num_kv_heads=4,
            head_dim=64,
            tokens_per_block=4,
            max_seq_len=16,
            max_batch_size=1,
            mapping=Mapping(world_size=1, tp_size=1, rank=0),
            dtype=tensorrt_llm.bindings.DataType.FLOAT,
        )

    # Warm one-time process-wide native page migration resources (e.g.
    # CudaStreamPool) before measuring GPU memory released by this 4 MiB cache.
    warmup_mgr = make_manager()
    try:
        warmup_mgr.add_dummy_requests([123], token_nums=[4], is_gen=True)
        warmup_mgr.release_memory(restore_mode)
        warmup_mgr.materialize_memory()
    finally:
        warmup_mgr.shutdown()
    del warmup_mgr

    with virtual_memory.scope(tag, restore_mode) as pool:
        with virtual_memory.preserve_contents():
            manager = make_manager()
        hole = manager.add_dummy_requests([122], token_nums=[4], is_gen=True)[0]
        dummy = manager.add_dummy_requests([123], token_nums=[4],
                                           is_gen=True)[0]
        manager.free_resources(hole)
        page = manager.get_batch_cache_indices([dummy.py_request_id],
                                               layer_idx=0)[0][0]
        kv_pool = manager.get_buffers(0)
        assert kv_pool is not None
        pool_address = kv_pool.data_ptr()
        block_offsets = torch.zeros(
            (manager.num_attention_op_pools, 1, 2, manager.max_blocks_per_seq),
            dtype=torch.int32,
            device="cuda")
        manager.copy_batch_block_offsets(block_offsets, [dummy.py_request_id],
                                         1, 0, 1)
        static_output = torch.zeros(1024, dtype=kv_pool.dtype, device="cuda")
        resource = SimpleNamespace(
            release_memory=lambda tags: manager.release_memory(restore_mode),
            materialize_memory=lambda tags: manager.materialize_memory(),
        )

        with torch.cuda.graph(g):
            # Attention offsets index individual K/V pages, while get_buffers groups them by slot.
            static_input = kv_pool.flatten(0, 1).index_select(
                0, block_offsets[0, 0, 0, :1].long()).view(-1)[:1024]
            static_output.copy_(work(static_input))

    kv_pool[page].fill_(1.0)
    g.replay()

    torch.cuda.synchronize()
    assert static_output[0].item() == 3.0

    memory_usage_before = get_current_process_gpu_memory()

    torch.cuda.synchronize()
    virtual_memory.release_with_tag(tag, resource=resource)

    memory_usage_released = get_current_process_gpu_memory()
    if process_gpu_memory_info_available:
        assert memory_usage_released < memory_usage_before

    torch.cuda.synchronize()
    virtual_memory.materialize_with_tag(tag, resource=resource)
    restored_page = manager.get_batch_cache_indices([dummy.py_request_id],
                                                    layer_idx=0)[0][0]
    restored_pool = manager.get_buffers(0)
    assert restored_pool is not None and restored_pool.data_ptr(
    ) == pool_address
    del restored_pool
    # The freed hole forces this test through the changed-slot path.
    assert restored_page != page
    manager.copy_batch_block_offsets(block_offsets, [dummy.py_request_id], 1, 0,
                                     1)

    if restore_mode == virtual_memory.RestoreMode.CPU:
        assert torch.all(kv_pool[restored_page] == 1.0)
    else:
        assert torch.all(kv_pool[restored_page] == 0.0)
    kv_pool[page].fill_(7.0)
    kv_pool[restored_page].fill_(1.0)
    torch.fill_(static_output, 0.0)
    g.replay()

    torch.cuda.synchronize()
    assert static_output[0].item() == 3.0

    del static_input, static_output, block_offsets, kv_pool, g, pool
    manager.shutdown()

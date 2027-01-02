# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Asynchronous uploads remain correct while callers reuse host storage."""

from unittest.mock import Mock

import pytest
import torch

import tensorrt_llm
from tensorrt_llm._torch import host_staging
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping


@pytest.mark.cpu_only
def test_host_staging_cpu_destination():
    store = {}
    source = torch.arange(24).view(4, 6)[:, ::2]
    destination = torch.empty_like(source)
    host_staging.copy_host_to_device(store, "test", destination, source)
    torch.testing.assert_close(destination, source, rtol=0, atol=0)
    assert not store
    host_staging.copy_host_to_device(store, "empty", destination[:0], source[:0])
    assert not store


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("pinned_source", [False, True])
def test_host_staging_retains_inflight_sources(pinned_source):
    store, observed = {}, []
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(2_000_000)
        for iteration, count in enumerate((8, 13, 4, 31, 7, 2, 31)):
            expected = torch.arange(count, dtype=torch.int64) + iteration * 100
            destination = torch.empty(count, dtype=torch.int64, device="cuda")
            if pinned_source:
                source = expected.pin_memory()
            else:
                source = torch.empty(count * 2, dtype=torch.int64)[::2]
                source.copy_(expected)
            host_staging.copy_host_to_device(store, "test", destination, source)
            if not pinned_source:
                source.fill_(-1)
            del source
            observed.append((destination, expected))
    stream.synchronize()
    for actual, expected in observed:
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    if pinned_source:
        assert not store
    else:
        assert len(store) == 1
        ring = next(iter(store.values()))
        assert len(ring["buffers"]) == 2
        assert all(buffer.is_pinned() for buffer in ring["buffers"])
        assert all(buffer.numel() <= 62 for buffer in ring["buffers"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_host_staging_respects_unpinned_policy(monkeypatch):
    monkeypatch.setattr(host_staging, "prefer_pinned", lambda: False)
    source = torch.arange(13, dtype=torch.int32)
    destination = torch.empty_like(source, device="cuda")
    store = {}
    host_staging.copy_host_to_device(store, "test", destination, source)
    torch.testing.assert_close(destination.cpu(), source, rtol=0, atol=0)
    assert not store


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_runner_teardown_finishes_upload_before_pinned_buffer_reuse() -> None:
    runner = object.__new__(DecoderRunner)
    runner._host_uploader = host_staging.HostUploader()
    runner._graphs = Mock()
    if runner._host_uploader._stream is None:
        pytest.skip("pinned staging is disabled")
    reader = torch.cuda.Stream()
    expected = torch.arange(128, dtype=torch.int32)
    # Allocate both slots before the delay: allocation itself may synchronize CUDA.
    for _ in range(2):
        runner._host_uploader.upload("teardown", expected)
    torch.cuda.synchronize()
    with torch.cuda.stream(runner._host_uploader._stream):
        torch.cuda._sleep(200_000_000)
    with torch.cuda.stream(reader):
        observed = runner._host_uploader.upload("teardown", expected).clone()
    uploaded = runner._host_uploader._rings["teardown"][0].uploaded
    assert not uploaded.query(), "the upload completed before teardown was exercised"

    runner.release_graphs()
    assert uploaded.query()
    assert not runner._host_uploader._rings
    del runner
    replacement = torch.empty(expected.shape, dtype=expected.dtype, pin_memory=True)
    replacement.fill_(-1)
    reader.synchronize()

    torch.testing.assert_close(observed.cpu(), expected, rtol=0, atol=0)


_TOKENS_PER_BLOCK = 16
_MAX_SEQ_LEN = 256
_REQUESTS = 4


def _kv_cache_manager() -> KVCacheManager:
    manager = KVCacheManager(
        KvCacheConfig(max_tokens=_REQUESTS * 2 * _MAX_SEQ_LEN),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=1,
        num_kv_heads=1,
        head_dim=64,
        tokens_per_block=_TOKENS_PER_BLOCK,
        max_seq_len=_MAX_SEQ_LEN,
        max_batch_size=_REQUESTS,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=tensorrt_llm.bindings.DataType.HALF,
    )
    manager.add_dummy_requests(list(range(_REQUESTS)), [_MAX_SEQ_LEN // 2] * _REQUESTS)
    return manager


def _metadata(
    manager: KVCacheManager | None, uploader: host_staging.HostUploader | None
) -> TrtllmAttentionMetadata:
    metadata = TrtllmAttentionMetadata(
        max_num_requests=_REQUESTS,
        max_num_tokens=_REQUESTS * 8,
        kv_cache_manager=manager,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
    )
    metadata.host_uploader = uploader
    return metadata


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_cache,use_copier", [(False, False), (True, False), (False, True)])
def test_pending_prompt_length_upload(use_cache: bool, use_copier: bool) -> None:
    """Each batch must see its own prompt length even if both uploads are pending."""
    manager = _kv_cache_manager() if use_cache else None
    try:
        metadata = _metadata(manager, None)
        if not metadata.prompt_lens_cpu.is_pinned():
            pytest.skip("requires asynchronous copies from pinned memory")
        metadata.max_seq_len = _MAX_SEQ_LEN
        metadata.num_contexts = 1
        metadata.request_ids = [0]
        if use_cache:
            metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
        copier = None
        if use_copier:
            copier = device_copy.DeviceCopier(
                device_copy.CopyPlan(), metadata.prompt_lens_cuda.device
            )

        def prepare(length: int) -> torch.Tensor:
            metadata.seq_lens = torch.tensor([length], dtype=torch.int32, pin_memory=True)
            metadata.prompt_lens = [length]
            metadata.prepare()
            return metadata.prompt_lens_cuda_runtime.clone()

        pending = torch.cuda.Event()
        with device_copy.active(copier):
            # First-use allocations can synchronize the stream.
            prepare(3)
            prepare(7)
            torch.cuda.current_stream().synchronize()
            torch.cuda._sleep(1_000_000_000)
            pending.record()
            observed = [prepare(3), prepare(7)]
            assert not pending.query(), "stream drained before host buffer reuse"
        assert [value.item() for value in observed] == [3, 7]
    finally:
        if manager is not None:
            manager.shutdown()


def _prepare(metadata: TrtllmAttentionMetadata, step: int, num_seqs: int) -> None:
    metadata.request_ids = list(range(num_seqs))
    metadata.prompt_lens = [17 + 3 * row + step for row in range(num_seqs)]
    metadata.num_contexts = 0
    metadata.seq_lens = torch.full((num_seqs,), 1 + step % 3, dtype=torch.int)
    metadata.kv_cache_params = KVCacheParams(
        use_cache=True,
        num_cached_tokens_per_seq=[40 + 5 * row + 2 * step for row in range(num_seqs)],
    )
    metadata.prepare()


@pytest.mark.post_merge
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_trtllm_metadata_uploads_match_plain_copies():
    """Metadata prepared through a HostUploader while the host runs ahead of a busy
    stream holds the same device lengths as metadata prepared with plain copies."""
    manager = _kv_cache_manager()
    staged = _metadata(manager, host_staging.HostUploader())
    steps = list(enumerate((2, 4, 3, 4, 1, 4, 2)))
    observed = []
    busy = torch.cuda.Stream()
    with torch.cuda.stream(busy):
        for step, num_seqs in steps:
            # Earlier work still occupies the stream while the host prepares.
            torch.cuda._sleep(1_000_000)
            _prepare(staged, step, num_seqs)
            observed.append(
                (
                    staged.kv_lens_cuda[:num_seqs].clone(),
                    staged.prompt_lens_cuda[:num_seqs].clone(),
                )
            )
    busy.synchronize()
    # Serialize the reference so that no two preparations overlap.
    plain = _metadata(manager, None)
    for (step, num_seqs), (kv_lens, prompt_lens) in zip(steps, observed):
        _prepare(plain, step, num_seqs)
        torch.cuda.synchronize()
        assert torch.equal(kv_lens, plain.kv_lens_cuda[:num_seqs])
        assert torch.equal(prompt_lens, plain.prompt_lens_cuda[:num_seqs])
    manager.shutdown()

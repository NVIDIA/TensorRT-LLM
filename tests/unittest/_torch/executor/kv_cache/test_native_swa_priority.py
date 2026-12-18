# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TLLM_KV_CACHE_MANAGER_V2_NATIVE_SWA_PRIORITY: the SWA endpoint page-priority rule in C++.

The context server gives every new page a priority through ``_swa_endpoint_priority`` (block reuse with
``swa_endpoint_rewind_tokens``): one GIL acquisition and Python call per page, thousands per long prompt.
``SwaEndpointPriority`` is the same rule evaluated in C++ (the rule itself: test_kv_native_swa_priority.py). End to
end: the same request sequence (shared prefixes, chunked prefill, commits, closes, a pool small enough that pages are
evicted by priority) run once with each gives the same reuse lengths, the same page indices and the same pool state.
"""

import hashlib

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import _swa_endpoint_priority
from tensorrt_llm.runtime import kv_cache_manager_v2 as kv

pytestmark = pytest.mark.skipif(
    kv.SwaEndpointPriority is None, reason="the KV cache manager library has no SwaEndpointPriority"
)

_TPB = 16
_WINDOW = 128
_REWIND = 64
_CHUNK = 96


def _replay(native: bool) -> dict:
    """Context-server-like sequence on one manager; returns what a different priority would change."""
    import torch

    layers = [
        kv.AttentionLayerConfig(
            layer_id=0,
            buffers=[
                kv.BufferConfig(role="key", size=4096),
                kv.BufferConfig(role="value", size=4096),
            ],
            sliding_window_size=_WINDOW,
        ),
        kv.AttentionLayerConfig(
            layer_id=1,
            buffers=[
                kv.BufferConfig(role="key", size=4096),
                kv.BufferConfig(role="value", size=4096),
            ],
            sliding_window_size=None,
        ),
    ]
    # Equal slot sizes put both life cycles in one 256-slot pool (2 MiB): sliding-window pages (priority
    # 0 or 70) and full-attention pages (35) compete for the same slots, so eviction order follows the
    # priorities the rule gives.
    mgr = kv.KVCacheManager(
        kv.KVCacheManagerConfig(
            tokens_per_block=_TPB,
            cache_tiers=[kv.GpuCacheTierConfig(quota=2 << 20)],
            layers=layers,
            enable_partial_reuse=False,
        )
    )
    stream = torch.cuda.Stream()
    cs = stream.cuda_stream
    groups = [mgr.get_layer_group_id(0), mgr.get_layer_group_id(1)]
    rng = np.random.default_rng(7)

    # Eight conversations over a pool that holds about two prompts (a prompt is at most 1,200 tokens =
    # 75 blocks per life cycle, the pool 256 slots): each turn appends 40-100 tokens to its
    # conversation, which starts over once it would pass 1,200. Later turns reuse the committed prefix
    # of earlier ones unless it was evicted, and eviction goes by page priority.
    def fresh():
        return rng.integers(1, 30000, size=400).tolist()

    bases = [fresh() for _ in range(8)]
    order = [int(rng.integers(0, 8)) for _ in range(48)]
    digest = hashlib.sha256()
    reused = []
    for request_id, conv in enumerate(order):
        extra = int(rng.integers(40, 101))
        if len(bases[conv]) + extra > 1200:
            bases[conv] = fresh()
        tokens = bases[conv] + rng.integers(1, 30000, size=extra).tolist()
        bases[conv] = tokens
        prompt_length = len(tokens)
        rule = (
            kv.SwaEndpointPriority(prompt_length, _TPB, _REWIND)
            if native
            else _swa_endpoint_priority(prompt_length, _TPB, _REWIND)
        )
        cache = mgr.create_kv_cache(
            kv.ReuseScope(),
            tokens[:-1],
            id=request_id,
            custom_priority_callback=rule,
            expected_prompt_length=prompt_length,
        )
        cache.cuda_stream = cs
        assert cache.resume(cs)
        max_blocks = prompt_length // _TPB + 8
        bufs = []
        for lg in groups:
            buf = np.full(max_blocks, -1, dtype=np.int32)
            cache.set_base_page_index_buf(kv.BeamIndex(0), lg, memoryview(buf))
            bufs.append(buf)
        position = int(cache.num_committed_tokens)
        reused.append(position)
        while position < prompt_length:
            n = min(_CHUNK, prompt_length - position)
            assert cache.resize(position + n), (request_id, position)
            cache.commit(tokens[position : position + n])
            position += n
            assert cache.resize(None, position)
            for buf in bufs:
                digest.update(buf.tobytes())
        cache.stop_committing()
        cache.close()
        stream.synchronize()
    stats = [(s.total, s.free) for s in mgr.get_storage_statistics()]
    mgr.shutdown()
    return {"reused": reused, "pages": digest.hexdigest(), "pools": stats}


def test_same_reuse_and_pages_as_python_callback():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    python = _replay(native=False)
    native = _replay(native=True)
    # The sequence exercises reuse (some turns match committed prefixes) under eviction.
    assert sum(1 for r in python["reused"] if r > 0) >= 2, python["reused"]
    assert native == python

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
"""The start-up assertion for keeping chains on the generation ranks by not releasing their pages (KEEP_ENV,
off by default): the KV cache manager v2 behaviour it relies on is
checked before the pool starts.

Those semantics are the image's C++ (CHECKED_CPP), not this repository's: a new image must be re-checked,
and this check fails loudly -- the pool does not start -- where it behaves otherwise.
What it relies on:
- `release_block_pages` on pages another cache holds too releases this cache's share only, never the slots;
- `close` releases what the cache still holds: once no cache holds a page it is not the pool's any more;
- the Python manager's `release_index_slot` (a held request's IndexMapper row goes back while its pages stay).
The check: those symbols, then a self-test of a few milliseconds on a manager of a few blocks. Cache A commits a chain
of SELF_TEST_BLOCKS full blocks and stays open; cache B, matching its tokens, holds the same pages. A's
release_block_pages of them leaves the pool's unavailable slots as they were (B's share holds them); B's close makes
them unheld; A's close returns the pool to where it started (nothing unavailable that was not before).

`self_test` returns None, or why it failed; `check` raises it."""

import os
from typing import Any, List, Optional

#: The generation side keeps finished chains on its rank by not releasing their pages
KEEP_ENV = "TRTLLM_KV_POOL_KEEP_ON_GEN"
#: The C++ commit whose semantics were checked (the image's): what a failure here asks to re-check
CHECKED_CPP = "keep-semantics-v1"
REQUIRED_NATIVE_MANAGER = ("create_kv_cache", "get_storage_statistics", "shutdown")
REQUIRED_NATIVE_CACHE = (
    "release_block_pages",
    "close",
    "commit",
    "stop_committing",
    "resume",
    "resize",
)
REQUIRED_MODULE = (
    "KVCacheManager",
    "KVCacheManagerConfig",
    "GpuCacheTierConfig",
    "AttentionLayerConfig",
    "BufferConfig",
    "CudaStream",
)
REQUIRED_PY_MANAGER = ("release_index_slot",)
SELF_TEST_TPB = 32
SELF_TEST_BLOCKS = 4
SELF_TEST_PAGE_BYTES = 1024
SELF_TEST_QUOTA = 1 << 20
SELF_TEST_FIRST_TOKEN = 2_000_003


def keep_on() -> bool:
    return os.environ.get(KEEP_ENV, "0").strip() == "1"


def missing_symbols(kv, cache: Any = None, kv_cache_manager: Any = None) -> List[str]:
    """What the native module (a cache of it, the executor's Python manager, when given) lacks of what the keep
    relies on."""
    out = [n for n in REQUIRED_MODULE if not hasattr(kv, n)]
    manager = getattr(kv, "KVCacheManager", None)
    if manager is not None:
        out += [f"KVCacheManager.{n}" for n in REQUIRED_NATIVE_MANAGER if not hasattr(manager, n)]
    if cache is not None:
        out += [f"KvCache.{n}" for n in REQUIRED_NATIVE_CACHE if not hasattr(cache, n)]
    if kv_cache_manager is not None:
        out += [
            f"{type(kv_cache_manager).__name__}.{n}"
            for n in REQUIRED_PY_MANAGER
            if not hasattr(kv_cache_manager, n)
        ]
    return out


def _unavailable(manager) -> int:
    return sum(int(s.unavailable) for s in manager.get_storage_statistics())


def self_test(
    kv=None, stream=None, device: Optional[int] = None, kv_cache_manager: Any = None
) -> Optional[str]:
    """The module doc's check on `kv` (the native tensorrt_llm.runtime.kv_cache_manager_v2 by default) and the
    executor's `kv_cache_manager` (its release_index_slot), when given. None if every check holds, else why not."""
    if kv is None:
        from tensorrt_llm.runtime import kv_cache_manager_v2 as kv
    missing = missing_symbols(kv, kv_cache_manager=kv_cache_manager)
    if missing:
        return f"symbols missing: {missing}"
    if stream is None:
        import torch

        if device is not None:
            torch.cuda.set_device(device)
        stream = kv.CudaStream(torch.cuda.Stream().cuda_stream)
    tpb, blocks = SELF_TEST_TPB, SELF_TEST_BLOCKS
    layer = kv.AttentionLayerConfig(
        layer_id=0, buffers=[kv.BufferConfig(role="key", size=SELF_TEST_PAGE_BYTES)]
    )
    cfg = kv.KVCacheManagerConfig(
        tokens_per_block=tpb,
        cache_tiers=[kv.GpuCacheTierConfig(quota=SELF_TEST_QUOTA)],
        layers=[layer],
        enable_stats=False,
    )
    manager = kv.KVCacheManager(cfg)
    tokens = list(
        range(SELF_TEST_FIRST_TOKEN, SELF_TEST_FIRST_TOKEN + blocks * tpb + 1)
    )  # (a partial last block)
    opened = []
    try:
        base = _unavailable(manager)
        a = manager.create_kv_cache(None, tokens)
        opened.append(a)
        missing = [n for n in missing_symbols(kv, a) if n.startswith("KvCache.")]
        if missing:
            return f"symbols missing: {missing}"
        if not a.resume(stream):
            return "a cache's resume failed"
        n = len(tokens)
        if not a.resize(n + 1, n):
            return f"resize({n + 1}, {n}) failed on a {SELF_TEST_QUOTA}-byte pool"
        a.commit(tokens[int(a.num_committed_tokens) :])
        a.stop_committing()
        b = manager.create_kv_cache(None, tokens)  # holds the committed pages A holds: shared
        opened.append(b)
        if int(b.num_committed_tokens) // tpb != blocks:
            return f"a second cache matched {int(b.num_committed_tokens) // tpb} of the {blocks} committed blocks"
        held = _unavailable(manager)
        if held <= base:
            return f"two open caches hold nothing (unavailable {held}, {base} before)"
        a.release_block_pages(0, 0, blocks)  # A's share of the shared pages
        if _unavailable(manager) != held:
            return (
                f"release_block_pages of pages another cache holds changed the unavailable slots "
                f"({held} -> {_unavailable(manager)}): it released more than its own share"
            )
        opened.remove(b)
        b.close()
        after_b = _unavailable(manager)
        if after_b >= held:
            return f"closing the last holder of {blocks} pages left them unavailable ({held} -> {after_b})"
        opened.remove(a)
        a.close()
        if _unavailable(manager) != base:
            return f"once both caches closed, {_unavailable(manager)} slots are unavailable, {base} before"
    finally:
        for c in opened:
            c.close()
        manager.shutdown()
    return None


def check(kv=None, stream=None, device: Optional[int] = None, kv_cache_manager: Any = None) -> None:
    """`self_test`, raising: the generation side does not start on a KV cache manager that behaves otherwise."""
    why = self_test(kv, stream, device, kv_cache_manager)
    if why is not None:
        raise RuntimeError(
            f"{KEEP_ENV}=1: the KV cache manager v2 does not behave as checked on "
            f"{CHECKED_CPP} ({why}); re-check the keep semantics for this image"
        )

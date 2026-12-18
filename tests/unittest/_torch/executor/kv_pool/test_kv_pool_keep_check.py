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
"""kv_pool/keep_check.py, the start-up assertion for keeping chains on the generation ranks (not releasing
their pages), on CPU: a fake KV cache manager v2 module with the expected semantics
passes; each way of behaving otherwise fails, loudly (`check` raises). The native module's run is the gen side's
start on the image (TRTLLM_KV_POOL_KEEP_ON_GEN=1)."""

__extra_import_path__ = ["."]

import types

import pytest
from dataplane_fakes import load_kv_pool

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import keep_check as kc  # noqa: E402

pytestmark = pytest.mark.cpu_only


class Stats:
    def __init__(self, unavailable):
        self.unavailable = unavailable


def fake_module(faults=()):
    """The expected semantics: committed pages may be held by several caches (a lock each), uncommitted ones by their
    cache only; a slot is unavailable while some cache holds it. `faults` breaks one: release_frees_shared
    (release_block_pages frees the slots another cache holds), close_keeps (close leaves the pages held), no_release
    (a cache lacks release_block_pages), no_stats (the manager lacks get_storage_statistics)."""
    kv = types.SimpleNamespace(
        CudaStream=int,
        GpuCacheTierConfig=lambda quota: quota,
        AttentionLayerConfig=lambda layer_id, buffers: layer_id,
        BufferConfig=lambda role, size: size,
        KVCacheManagerConfig=lambda **kw: kw,
    )

    class Cache:
        def __init__(self, manager, tokens):
            self.m, self.tokens, self.locks, self.own = manager, list(tokens), [], []
            tpb = manager.tpb
            matched = 0
            for b in range(len(tokens) // tpb):
                key = tuple(tokens[: (b + 1) * tpb])
                if key not in manager.committed:
                    break
                manager.holders[key] += 1
                self.locks.append(key)
                matched += 1
            self.num_committed_tokens = matched * tpb

        def resume(self, stream):
            return True

        def resize(self, capacity, history):
            need = -(-capacity // self.m.tpb) - len(self.locks) - len(self.own)
            self.own += [object() for _ in range(max(0, need))]
            return True

        def commit(self, rest):
            tpb = self.m.tpb
            for b in range(len(self.locks), len(self.tokens) // tpb):
                key = tuple(self.tokens[: (b + 1) * tpb])
                self.m.committed.add(key)
                self.m.holders[key] = 1
                self.locks.append(key)
                self.own.pop()
            self.num_committed_tokens = len(self.locks) * tpb

        def stop_committing(self):
            pass

        def close(self):
            if "close_keeps" in faults:
                return
            for key in self.locks:
                self.m.holders[key] -= 1
            self.locks, self.own = [], []

        if "no_release" not in faults:

            def release_block_pages(self, group, begin, end):
                for key in self.locks[begin:end]:
                    self.m.holders[key] = (
                        0 if "release_frees_shared" in faults else self.m.holders[key] - 1
                    )
                self.locks = self.locks[:begin] + self.locks[end:]
                return end - begin

    class Manager:
        def __init__(self, cfg, event_manager=None):
            self.tpb, self.committed, self.holders, self.caches = (
                cfg["tokens_per_block"],
                set(),
                {},
                [],
            )

        def create_kv_cache(self, scope=None, tokens=None):
            c = Cache(self, tokens or [])
            self.caches.append(c)
            return c

        def shutdown(self):
            pass

    def get_storage_statistics(self):
        held = sum(1 for n in self.holders.values() if n > 0) + sum(len(c.own) for c in self.caches)
        return [Stats(held)]

    if "no_stats" not in faults:
        Manager.get_storage_statistics = get_storage_statistics
    kv.KVCacheManager = Manager
    return kv


class PyManager:
    def release_index_slot(self, request_id):
        pass


def test_the_semantics_design_89_read_pass():
    assert kc.self_test(fake_module(), stream=0, kv_cache_manager=PyManager()) is None
    kc.check(fake_module(), stream=0, kv_cache_manager=PyManager())


@pytest.mark.parametrize(
    "fault, says",
    [
        ("release_frees_shared", "released more than its own share"),
        ("close_keeps", "closing the last holder"),
        ("no_release", "KvCache.release_block_pages"),
        ("no_stats", "KVCacheManager.get_storage_statistics"),
    ],
)
def test_a_manager_that_behaves_otherwise_fails_loudly(fault, says):
    why = kc.self_test(fake_module((fault,)), stream=0, kv_cache_manager=PyManager())
    assert why is not None and says in why, why
    with pytest.raises(RuntimeError, match=kc.CHECKED_CPP):
        kc.check(fake_module((fault,)), stream=0, kv_cache_manager=PyManager())


def test_a_python_manager_without_release_index_slot_fails_loudly():
    why = kc.self_test(fake_module(), stream=0, kv_cache_manager=object())
    assert why is not None and "release_index_slot" in why, why


def test_the_switch_is_off_by_default(monkeypatch):
    monkeypatch.delenv(kc.KEEP_ENV, raising=False)
    assert not kc.keep_on()
    monkeypatch.setenv(kc.KEEP_ENV, "1")
    assert kc.keep_on()

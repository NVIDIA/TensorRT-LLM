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
"""A page reused after a close that merged two pending events waits for both producers.

The path at stake: closing a cache whose pages still carry a pending ready event (they were handed out
before the previous owner's work finished) merges each page's two live events -- that ready event and the
closing cache's finish event, on two different streams -- through a temporary stream, and the next owner
of the slot waits for the merged event. If the merge dropped either producer, the next owner could write
the page while the previous ones still read it.

A 32-slot pool forces every allocation onto just-released slots:
  1. cache X on stream S0 (held by a gate) is closed: its slots go back with a pending ready event;
  2. cache 1 on S1 gets exactly those slots (no fresh slot is left), so each page carries that pending event;
  3. S1 is held by a second gate and cache 1 is closed: every page merges its two pending events;
  4. cache 2 on S2 gets the slots again; work recorded on S2 after the resize must wait for S0 and S1.
The check releases S0 first: the marker on S2 must still wait for S1. Each switch combination runs in a
child process (the switches are read once): STREAM_ORDERED_EVENTS, LAZY_SLOT_SCRUB and FAST_PAGES.
Before the gates, one merge on two briefly busy streams makes the manager create its pool of temporary
streams (as in test_stream_ordered_events.py: creating it while a gate holds would make the host wait
until the gate kernel gives up).
"""

import json
import os
import subprocess
import sys
import time
from importlib.util import find_spec

import pytest

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
_ORDERED = "TLLM_KV_CACHE_MANAGER_V2_STREAM_ORDERED_EVENTS"
_LAZY = "TLLM_KV_CACHE_MANAGER_V2_LAZY_SLOT_SCRUB"
_FAST = "TLLM_KV_CACHE_MANAGER_V2_FAST_PAGES"
_TPB = 16
_SLOTS = 32
# Bytes per K / V buffer of a block: 32 slots = 4 MiB, a whole multiple of the GPU allocation granularity.
_BUF = 64 * 1024


def _kv():
    if find_spec("kv_cache_manager_v2") is not None:
        import kv_cache_manager_v2 as kv
    else:
        from tensorrt_llm.runtime import kv_cache_manager_v2 as kv
    return kv


def _introspection():
    try:
        from bindings.internal.batch_manager.kv_cache_manager_v2 import _introspection
    except ImportError:
        from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2 import _introspection
    return _introspection


def _worker() -> dict:
    import numpy as np

    sys.path.insert(0, _TEST_DIR)
    from cuda_test_utils import CachedCudaStream, init_cuda_once
    from kernels import HostGate, keep_stream_busy

    init_cuda_once()
    kv = _kv()
    event = _introspection().CachedCudaEvent
    layers = [
        kv.AttentionLayerConfig(
            layer_id=0,
            buffers=[
                kv.BufferConfig(role="key", size=_BUF),
                kv.BufferConfig(role="value", size=_BUF),
            ],
            sliding_window_size=None,
        )
    ]
    mgr = kv.KVCacheManager(
        kv.KVCacheManagerConfig(
            tokens_per_block=_TPB,
            cache_tiers=[kv.GpuCacheTierConfig(quota=_SLOTS * 2 * _BUF)],
            layers=layers,
            enable_partial_reuse=False,
        )
    )
    lg = mgr.get_layer_group_id(0)
    holders = [CachedCudaStream() for _ in range(3)]
    s0, s1, s2 = (int(h.handle) for h in holders)
    tokens = _SLOTS * _TPB - 8

    def cache_on(stream):
        cache = mgr.create_kv_cache(kv.ReuseScope(), None, expected_prompt_length=tokens)
        cache.cuda_stream = stream
        cache.stop_committing()
        assert cache.resume(stream)
        buf = np.zeros(_SLOTS + 8, dtype=np.int32)
        cache.set_base_page_index_buf(kv.BeamIndex(0), lg, memoryview(buf))
        assert cache.resize(tokens + 8, tokens)
        return cache, buf

    def pending(ev):
        return not ev.query_complete()

    out = {"pool": [s.total for s in mgr.get_storage_statistics()]}
    keep_stream_busy(s0, 200_000_000)
    keep_stream_busy(s1, 200_000_000)
    _introspection().merge_events([event(s0), event(s1)]).synchronize()
    gate0, gate1 = HostGate(), HostGate()
    try:
        gate0.block_stream(s0)
        probe0 = event(s0)
        cache_x, buf_x = cache_on(s0)
        pages_x = sorted(buf_x[: cache_x.num_blocks].tolist())
        cache_x.close()

        cache_1, buf_1 = cache_on(s1)
        pages_1 = sorted(buf_1[: cache_1.num_blocks].tolist())
        gate1.block_stream(s1)
        probe1 = event(s1)
        cache_1.close()

        cache_2, buf_2 = cache_on(s2)
        pages_2 = sorted(buf_2[: cache_2.num_blocks].tolist())
        marker = event(s2)
        time.sleep(0.05)
        out["same_slots"] = pages_x == pages_1 == pages_2 and len(pages_x) == _SLOTS
        out["gates_held"] = pending(probe0) and pending(probe1)
        out["blocked_while_both_held"] = pending(marker)

        gate0.release()
        holders[0].synchronize()
        time.sleep(0.05)
        out["gate1_still_held"] = pending(probe1)
        out["blocked_on_s1_after_s0_done"] = pending(marker)

        gate1.release()
        marker.synchronize()
        out["done_after_both"] = marker.is_closed()
        cache_2.close()
    finally:
        gate0.close()
        gate1.close()
        for h in holders:
            h.synchronize()
    mgr.shutdown()
    return out


_COMBOS = {
    "default": {},
    "fast_off": {_FAST: "0"},
    "stream_ordered": {_ORDERED: "1"},
    "lazy_fast": {_LAZY: "1", _FAST: "1"},
    "all": {_ORDERED: "1", _LAZY: "1", _FAST: "1"},
}


@pytest.mark.parametrize("combo", list(_COMBOS), ids=list(_COMBOS))
def test_reuse_after_merged_close_waits_for_both_producers(combo):
    env = {k: v for k, v in os.environ.items() if k not in (_ORDERED, _LAZY, _FAST)}
    env.update(_COMBOS[combo])
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--worker"],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    r = json.loads([ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")][-1][7:])
    # The setup did what it is meant to: one 32-slot pool, the same slots three times, both gates
    # holding.
    assert r["pool"] == [_SLOTS] and r["same_slots"], r
    assert r["gates_held"] and r["gate1_still_held"], r
    # The ordering under test.
    assert r["blocked_while_both_held"], r
    assert r["blocked_on_s1_after_s0_done"], r
    assert r["done_after_both"], r


if __name__ == "__main__" and "--worker" in sys.argv:
    print("RESULT " + json.dumps(_worker()), flush=True)

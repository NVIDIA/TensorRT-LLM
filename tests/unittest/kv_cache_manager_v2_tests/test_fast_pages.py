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
"""Per-page host fast paths (TLLM_KV_CACHE_MANAGER_V2_FAST_PAGES) leave every observable state unchanged.

The switch is read once per process, so each variant runs in a child process. The child replays one fixed
workload of a disaggregated generation server: admissions of long prompts written into caller-owned page-index
buffers (as the executor's host block-offset table), per-step growth and rewind, closes while the cache stream's
work is still pending (a host gate holds the stream), re-admissions into the slots those closes released, and
admissions refused for lack of pages. The gate makes slot readiness deterministic: every event recorded in a
round is pending until the round ends, and complete after it. The child returns every page index the buffers
hold after each call, every resize result and the storage counts, and the parent compares the variants.

Children run with TLLM_DEBUG_MODE=1 (every debug invariant on the per-page paths is checked, through the cached
flag when the switch is on) and with it off (the production path, where the switch skips the checks' cost).
"""

import hashlib
import json
import os
import random
import subprocess
import sys
from importlib.util import find_spec

import pytest

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
_FAST = "TLLM_KV_CACHE_MANAGER_V2_FAST_PAGES"
_LAZY = "TLLM_KV_CACHE_MANAGER_V2_LAZY_SLOT_SCRUB"
_ORDERED = "TLLM_KV_CACHE_MANAGER_V2_STREAM_ORDERED_EVENTS"
_TPB = 16
_WINDOW = 64
_MAX_BLOCKS = 256


def _kv():
    if find_spec("kv_cache_manager_v2") is not None:
        import kv_cache_manager_v2 as kv
    else:
        from tensorrt_llm.runtime import kv_cache_manager_v2 as kv
    return kv


def _kv_buffers(kv, size):
    return [kv.BufferConfig(role="key", size=size), kv.BufferConfig(role="value", size=size)]


# Bytes per K / V buffer of one block. Different slot sizes give two pool groups, as on the gen server, and both
# pools are whole multiples of the 2 MiB GPU allocation granularity, so they hold exactly the slots asked for
# (with 1 KiB slots the granularity rounds 480 slots up to 2,048 and nothing is ever refused).
_FULL_BUF = 64 * 1024
_SWA_BUF = 32 * 1024
_FULL_SLOTS = 480
_SWA_SLOTS = 64


def _make_manager(kv, full_slots, swa_slots):
    full_buf, swa_buf = _FULL_BUF, _SWA_BUF
    layers = [
        kv.AttentionLayerConfig(
            layer_id=0, buffers=_kv_buffers(kv, swa_buf), sliding_window_size=_WINDOW
        ),
        kv.AttentionLayerConfig(
            layer_id=1, buffers=_kv_buffers(kv, full_buf), sliding_window_size=None
        ),
    ]
    full_bytes, swa_bytes = full_slots * 2 * full_buf, swa_slots * 2 * swa_buf
    total = full_bytes + swa_bytes
    cfg = kv.KVCacheManagerConfig(
        tokens_per_block=_TPB,
        cache_tiers=[kv.GpuCacheTierConfig(quota=total)],
        layers=layers,
        enable_partial_reuse=False,
        initial_pool_ratio=[swa_bytes / total, full_bytes / total],
    )
    return kv.KVCacheManager(cfg)


def _worker() -> dict:
    import numpy as np

    sys.path.insert(0, _TEST_DIR)
    from cuda_test_utils import CachedCudaStream, init_cuda_once
    from kernels import HostGate

    init_cuda_once()
    kv = _kv()
    rng = random.Random(20261121)
    mgr = _make_manager(kv, full_slots=_FULL_SLOTS, swa_slots=_SWA_SLOTS)
    pool_slots = sorted(s.total for s in mgr.get_storage_statistics())
    lg_swa, lg_full = mgr.get_layer_group_id(0), mgr.get_layer_group_id(1)
    holder = CachedCudaStream()
    stream = int(holder.handle)
    log = hashlib.sha256()
    results = []
    active = {}
    next_id = [1]

    def record(tag, rid):
        r = active.get(rid)
        pages = (
            []
            if r is None
            else [
                r["bufs"][0][: r["cache"].num_blocks].tolist(),
                r["bufs"][1][: r["cache"].num_blocks].tolist(),
            ]
        )
        log.update(json.dumps([tag, rid, pages]).encode())

    def admit(length):
        rid = next_id[0]
        next_id[0] += 1
        cache = mgr.create_kv_cache(kv.ReuseScope(), None, id=rid, expected_prompt_length=length)
        cache.cuda_stream = stream
        cache.stop_committing()
        cache.enable_swa_scratch_reuse = False
        assert cache.resume(stream)
        bufs = []
        for lg in (lg_swa, lg_full):
            # Zeros, like the executor's host block-offset table; the core fills the tail with BAD.
            buf = np.zeros(_MAX_BLOCKS, dtype=np.int32)
            cache.set_base_page_index_buf(kv.BeamIndex(0), lg, memoryview(buf))
            bufs.append(buf)
        ok = cache.resize(length + 8, length)
        results.append(["admit", length, bool(ok)])
        if not ok:
            cache.close()
            return None
        active[rid] = {"cache": cache, "bufs": bufs, "cap": length + 8, "hist": length}
        record("admit", rid)
        return rid

    def step():
        for rid in sorted(active):
            r = active[rid]
            c = r["cache"]
            # One target token and 7 draft slots, then the rewind of the rejected drafts; a request
            # whose growth is refused does not run this step (no rewind), as in the scheduler.
            ok = bool(c.enter_decode() and c.resize(r["cap"] + 8))
            results.append(["grow", rid, ok])
            if ok:
                accepted = rng.randint(0, 7)
                cap, hist = r["cap"] + 8 - (7 - accepted), r["hist"] + 1 + accepted
                ok = bool(c.resize(cap, hist))
                results.append(["rewind", rid, ok])
                r["cap"], r["hist"] = (cap, hist) if ok else (r["cap"] + 8, r["hist"])
            record("step", rid)

    def close(rid):
        r = active.pop(rid)
        r["cache"].close()
        results.append(["close", rid])
        heads = [r["bufs"][0][:8].tolist(), r["bufs"][1][:8].tolist()]
        log.update(json.dumps(["close", rid, heads]).encode())

    for _ in range(5):
        admit(rng.randint(600, 1600))
    for _round in range(10):
        gate = HostGate()
        try:
            gate.block_stream(stream)
            # Pending finish events: these closes release slots that the admissions below can only
            # get as not-yet-ready recycled slots, in the order the closes released them.
            for rid in rng.sample(sorted(active), k=min(2, len(active))):
                close(rid)
            for _ in range(3):
                admit(rng.randint(400, 2400))
            for _ in range(3):
                step()
        finally:
            gate.release()
            holder.synchronize()
            gate.close()
    for rid in sorted(active):
        close(rid)
    stats = [[list(s.slot_sizes), s.total, s.free] for s in mgr.get_storage_statistics()]
    mgr.shutdown()
    return {
        "state": log.hexdigest(),
        "results": hashlib.sha256(json.dumps(results).encode()).hexdigest(),
        "num_refused": sum(1 for r in results if r[0] != "close" and r[-1] is False),
        "num_calls": len(results),
        "stats": stats,
        "pool_slots": pool_slots,
    }


def _run(env_on: dict, debug: bool) -> dict:
    drop = (_FAST, _LAZY, _ORDERED, "TLLM_DEBUG_MODE")
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(env_on)
    if debug:
        env["TLLM_DEBUG_MODE"] = "1"
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--worker"],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT ") :])


@pytest.mark.parametrize("debug", [True, False], ids=["debug", "release"])
@pytest.mark.parametrize(
    "others",
    [{}, {_LAZY: "1", _ORDERED: "1"}],
    ids=["alone", "with_lazy_scrub_and_stream_ordered"],
)
def test_fast_pages_same_state(debug, others):
    off = _run({**others, _FAST: "0"}, debug)
    on = _run(dict(others), debug)  # default on
    assert off == on
    # The workload exercises what it is meant to: pools of the intended size, refused admissions and every kind
    # of call.
    swa_slots, full_slots = off["pool_slots"]
    assert abs(full_slots - _FULL_SLOTS) <= _FULL_SLOTS // 20, off["pool_slots"]
    assert abs(swa_slots - _SWA_SLOTS) <= 4, off["pool_slots"]
    assert off["num_refused"] > 0 and off["num_calls"] > 300
    for _sizes, total, free in off["stats"]:
        assert free == total


if __name__ == "__main__" and "--worker" in sys.argv:
    print("RESULT " + json.dumps(_worker()), flush=True)

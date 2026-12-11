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
"""A worker allocation with eviction on the return path CTX thread, against a real KVCMv2 (GPU, CUDA engines).

The CTX rank's KVCMv2 lives on device 0 while the main thread has the last device current, and its GPU tier
is full of evictable committed pages, so the destination a READY asks for is allocated by
``ChainAwayHandle.prepare_return`` on the ``kv-round-trip-return-ctx`` thread with GPU-to-host migrations, and the
thread polls the destination's ready events before it grants the flow. The GEN rank writes the chain back through
the return path engines; the bytes must land in the slots the allocation handed out, and the manager must not be
poisoned.
"""

import gc
import os
import sys
import threading

import numpy as np
import pytest

torch = pytest.importorskip("torch")
kvcm = pytest.importorskip("tensorrt_llm.runtime.kv_cache_manager_v2")
cudart = pytest.importorskip("cuda.bindings.runtime")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from return_path_fakes import (  # noqa: E402
    FakeCtxCore,
    FakeGenCore,
    cfg,
    make_request,
    records,
    transport_return_path,
    wait_poll,
)

_KVCM_TESTS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "kv_cache_manager_v2_tests"
)
sys.path.insert(0, os.path.abspath(_KVCM_TESTS))
from cuda_test_utils import TemporaryCudaStream, init_cuda_once  # noqa: E402
from test_kv_cache_manager_v2 import create_config  # noqa: E402

# The engine is the prebuilt library of the installed package: on a GPU host a missing one fails loudly.
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

TPB = 4
N_BLOCKS = 6
BUF = 8192  # bytes per K / V buffer of one layer and block (create_config default)


def _commit(manager, tokens, tag=None):
    """Commit ``tokens`` and close the cache; with ``tag`` also plan the chain away first."""
    handle = None
    with TemporaryCudaStream([]) as holder:
        kv_cache = manager.create_kv_cache(kvcm.ReuseScope(), tokens)
        assert kv_cache.resume(holder.handle)
        assert kv_cache.resize(len(tokens))
        rest = tokens[kv_cache.num_committed_tokens :]
        if rest:
            kv_cache.commit(rest)
        if tag is not None:
            kv_cache.stop_committing()
            handle = kv_cache.plan_committed_chain_away(tag)
        kv_cache.close()
    holder.take_finish_event().synchronize()
    return handle


def _tokens(start, n):
    return [kvcm.TokenId(start + i) for i in range(n)]


def _gpu_stats(manager):
    return manager.get_storage_statistics(kvcm.GPU_LEVEL)[0]


class _KvcmCtxCore(FakeCtxCore):
    """The core surface return path calls, with the destination from a real worker allocation."""

    def __init__(self, handle, device):
        super().__init__(0)
        self.handle = handle
        self.device = device
        self.dest = None
        self.seen = []  # (thread name, current device) of each take
        self.gen_src = 0
        self.size = BUF

    def ctx_take_destination(self, rid, ordinals, require_ready, prefer_runs):
        self.seen.append((threading.current_thread().name, torch.cuda.current_device()))
        if self.dest is None:
            self.dest = self.handle.prepare_return(kvcm.GPU_LEVEL, [int(o) for o in ordinals])
        return self.dest

    def ctx_build_return_meta(self, rid, gen_rank, dest):
        dst = np.asarray(dest.slot_addresses(0), np.int64)
        n = dst.size
        return records.ReturnMeta(
            rid=rid,
            gen_rank=gen_rank,
            ordinals=np.asarray(dest.ordinals, np.int64),
            src_ptrs=self.gen_src + np.arange(n, dtype=np.int64) * self.size,
            dst_ptrs=dst,
            sizes=np.full(n, self.size, np.int64),
            gen_device_id=self.device,
        )


def _read(addr, n):
    out = np.empty(n, np.uint8)
    (err,) = cudart.cudaMemcpy(
        out.ctypes.data, int(addr), n, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
    )
    assert int(err) == int(cudart.cudaError_t.cudaSuccess)
    return out


def _flip(addr):
    """XOR 0x01 into the byte at device address ``addr``."""
    b = _read(addr, 1)
    b ^= 0x01
    (err,) = cudart.cudaMemcpy(
        int(addr), b.ctypes.data, 1, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
    )
    assert int(err) == int(cudart.cudaError_t.cudaSuccess)


@pytest.mark.parametrize("mode", ["plain", "verify", "verify_corrupt"])
def test_worker_allocation_with_eviction_on_the_return_path_ctx_thread(mode):
    """A worker allocation with eviction serves the return; with VERIFY, its content is checked.

    ``verify``: the content check passes on the worker-allocated slots. ``verify_corrupt``: one byte of the
    first landed slot is flipped after the engines reported the return; the check fails the return
    (``verify_content``); the byte is flipped back before the pages are compared and landed.
    """
    verify_blocks = 0 if mode == "plain" else -1  # TRTLLM_KV_ROUND_TRIP_VERIFY=all
    # The manager lives on device 0: KVCMv2's process-wide CUDA event pool keeps the events it made on the
    # device it ran on, so a manager on another device would leave events that a later manager on device 0
    # (the next GPU test file in the same process) cannot record.
    dev = 0
    other = torch.cuda.device_count() - 1
    prev = torch.cuda.current_device()
    torch.cuda.set_device(dev)
    init_cuda_once()
    gc.collect()
    manager = kvcm.KVCacheManager(
        create_config(
            tokens_per_block=TPB,
            gpu_quota=4 << 20,
            host_quota=64 << 20,
            disk_quota=0,
            num_layers=2,
            window_size=None,
            sink_tokens=0,
        )
    )
    ctx = gen = None
    try:
        handle = _commit(manager, _tokens(0, N_BLOCKS * TPB), tag=7)
        assert handle is not None
        res = handle.away(0, -1, None, True)
        assert int(res["first_away_ordinal"]) == 0
        ords = list(handle.away_ordinals())
        assert len(ords) == N_BLOCKS
        # Fill the GPU tier with evictable committed pages so the allocation must migrate some to host.
        for i in range(1, 400):
            _commit(manager, _tokens(100_000 * i, N_BLOCKS * TPB))
            st = _gpu_stats(manager)
            if st.free < N_BLOCKS and st.evictable >= N_BLOCKS:
                break
        st = _gpu_stats(manager)
        assert st.free < N_BLOCKS <= st.evictable, (st.free, st.evictable)
        # Another device on the main thread: only the return path thread's own binding may make the allocation work.
        torch.cuda.set_device(other)

        core = _KvcmCtxCore(handle, dev)
        core.add_return(7, 1, N_BLOCKS)
        gen_buf = torch.randint(0, 256, (N_BLOCKS * BUF,), dtype=torch.uint8, device=f"cuda:{dev}")
        torch.cuda.synchronize(dev)
        core.gen_src = gen_buf.data_ptr()
        # One process (identity): the GEN copy engine stores straight into the allocated slots, so the pool
        # range only marks the role as able to export; nothing is exported.
        ctx = transport_return_path.ReturnPathTransport(
            "ctx",
            instance_name="ctx",
            instance_rank=0,
            device_id=dev,
            config=cfg(),
            pool_ranges=[(0, (1 << 63) - 1)],
            identity=True,
            verify_blocks=verify_blocks,
        )
        ctx.bind(core, None)
        gen_core = FakeGenCore(0)
        gen = transport_return_path.ReturnPathTransport(
            "gen",
            instance_name="gen",
            instance_rank=0,
            device_id=dev,
            config=cfg(),
            source_ranges=[(gen_buf.data_ptr(), gen_buf.numel())],
            verify_blocks=verify_blocks,
        )
        gen.bind(None, gen_core)
        base = gen_buf.data_ptr()
        gen.set_content_layout(lambda: [(base, BUF, BUF, [(0, BUF)])])
        assert gen.connect_peer("ctx", 0, ctx.local_info())
        flipped = []
        if mode == "verify_corrupt":
            orig = ctx.native_ctx.poll

            def poll():
                out = orig()
                if out:
                    addr = int(core.dest.slot_addresses(0)[0]) + 11
                    with torch.cuda.device(dev):
                        _flip(addr)
                    flipped.append(addr)
                return out

            ctx.native_ctx.poll = poll
        gen.gen_submit(make_request(7, 0, N_BLOCKS))
        out = wait_poll(ctx, 1, timeout=30)
        st = ctx.stats()
        if mode == "verify_corrupt":
            assert [(x[0], x[1], x[3]) for x in out] == [
                (7, records.CtxStatus.FAILED, "verify_content")
            ]
            assert st["verify_content_mismatch"] == 1 and len(flipped) == 1
            with torch.cuda.device(dev):
                _flip(flipped[0])
        else:
            assert [(x[0], x[1]) for x in out] == [(7, records.CtxStatus.DONE)]
            assert st.get("verify_content_mismatch", 0) == 0
        if mode != "plain":
            assert st["verify_content_flows"] == 1 and st.get("verify_content_errors", 0) == 0
        else:
            assert not any(k.startswith("verify_content") for k in st)
        assert gen_core.wait(1) and gen_core.answers == [(7, 0, int(records.Answer.DONE))]
        assert core.seen and all(
            name == "kv-round-trip-return-ctx" and d == dev for name, d in core.seen
        )
        assert ctx.stats().get("ctx_thread_errors", 0) == 0
        dest = out[0][2]
        assert dest is core.dest and dest.num_slots == N_BLOCKS
        ref = gen_buf.cpu().numpy().reshape(N_BLOCKS, BUF)
        # The returned pages are mapped for their own device only.
        with torch.cuda.device(dev):
            for i, addr in enumerate(dest.slot_addresses(0)):
                assert np.array_equal(_read(addr, BUF), ref[i]), i
        landed = handle.land(dest, None, -1, None)
        assert int(landed["landed"]) == N_BLOCKS
        poison_reason = getattr(kvcm, "poison_reason", None)
        if poison_reason is not None:
            assert poison_reason() is None
    finally:
        for t in (gen, ctx):
            if t is not None:
                t.shutdown()
        manager.shutdown()
        torch.cuda.set_device(prev)

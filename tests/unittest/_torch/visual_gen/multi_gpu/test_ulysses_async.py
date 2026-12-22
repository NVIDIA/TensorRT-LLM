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
"""Multi-rank tests for the async Ulysses A2A op.

Exercises the production ``ulysses_a2a_async_prepare`` / ``ulysses_a2a_async_push``
/ ``ulysses_a2a_async_barrier`` chain end-to-end across multiple ranks. Two test
surfaces:

1. ``test_slot_ring_wraparound`` — eager mode (cudaMemcpyBatchAsync path).
   Loops the pair more than ``kNumSlots`` times so the slot ring wraps multiple
   times, asserts byte-exact match vs ``all_to_all_4d`` on every iteration.
   Catches off-by-one slot-reuse bugs.

2. ``test_capture_smoke`` — under-capture mode (per-peer cudaMemcpyAsync path).
   Warms up the slot out-of-capture, then captures a ``torch.cuda.CUDAGraph``
   containing one prepare+async pair, replays it K times with fresh inputs.
   Smoke-tests the cuda_graph path used by the e2e production benchmark.

Run with:
    pytest tests/unittest/_torch/visual_gen/multi_gpu/test_ulysses_async.py -v
"""

import os

os.environ["TLLM_DISABLE_MPI"] = "1"

from typing import Callable

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.distributed import all_to_all_4d
from tensorrt_llm._torch.distributed.pg_utils import new_process_group

from ._worker_pool import run_distributed

# Loop count must comfortably exceed kNumSlots so the ring wraps at least
# twice. kNumSlots is 3 today; 8 iterations = ~2.67 full rotations.
NUM_ITERS = 8


def _slot_ring_logic(rank: int, world_size: int):
    """Loop the async A2A prepare/async pair NUM_ITERS times; assert byte-exact
    match against all_to_all_4d on every iteration.

    Stream pattern mirrors production (parallel.py:_issue_async): Phase 1 on
    the default (compute) stream, Phase 2 on a dedicated side stream gated by
    an event recorded after Phase 1.
    """
    device = torch.device(f"cuda:{rank}")
    torch.manual_seed(1234 + rank)

    # Production-scale shapes (LTX-2 ws=4: H=32, D=128, S_local=720 region).
    B, S_local, H, D = 2, 128, world_size * 8, 128
    pg = dist.group.WORLD
    pg_boxed = pg.boxed()
    side_stream = torch.cuda.Stream(device=device)

    for it in range(NUM_ITERS):
        # Fresh input each iteration (different bytes) so a stale slot would
        # produce a stale value and the byte-exact compare would catch it.
        torch.manual_seed(1000 * it + rank)
        x = torch.randn(B, S_local, H, D, dtype=torch.bfloat16, device=device)

        # Phase 1 on default stream.
        recv_5d, send_h = torch.ops.trtllm.ulysses_a2a_async_prepare(x, pg_boxed)
        ev = torch.cuda.Event()
        ev.record()
        # Phase 2 on side stream.
        with torch.cuda.stream(side_stream):
            ev.wait()
            torch.ops.trtllm.ulysses_a2a_async_push(send_h, pg_boxed)
            torch.ops.trtllm.ulysses_a2a_async_barrier(pg_boxed)
        ev_done = torch.cuda.Event()
        with torch.cuda.stream(side_stream):
            ev_done.record()
        torch.cuda.current_stream().wait_event(ev_done)
        torch.cuda.synchronize()

        # Async op produces [P, B, S_local, H/P, D]; permute to [B, P*S_local, H/P, D]
        # to match the all_to_all_4d output layout.
        async_out = (
            recv_5d.permute(1, 0, 2, 3, 4)
            .contiguous()
            .view(B, world_size * S_local, H // world_size, D)
        )

        ref = all_to_all_4d(x, scatter_dim=2, gather_dim=1, process_group=pg)

        assert torch.equal(async_out, ref), (
            f"rank {rank} iter {it}: async A2A ≠ all_to_all_4d reference "
            f"(slot ring wrap = {it % 3})"
        )


def _capture_smoke_logic(rank: int, world_size: int):
    """Smoke-test the under-capture branch: warm up slots out-of-capture, then
    capture a torch.cuda.CUDAGraph containing one prepare+async pair and replay
    K times with fresh inputs. Exercises the per-peer cudaMemcpyAsync loop
    (production cuda_graph path) instead of the eager cudaMemcpyBatchAsync.
    """
    device = torch.device(f"cuda:{rank}")
    torch.manual_seed(1234 + rank)

    B, S_local, H, D = 2, 128, world_size * 8, 128
    P = world_size
    pg = dist.group.WORLD
    pg_boxed = pg.boxed()
    side_stream = torch.cuda.Stream(device=device)

    # Static buffers (graph captures pointers, not values).
    x_static = torch.randn(B, S_local, H, D, dtype=torch.bfloat16, device=device)
    out_static = torch.empty(B, P * S_local, H // P, D, dtype=torch.bfloat16, device=device)

    # Warmup: must allocate ALL kNumSlots ring entries out-of-capture (allocation
    # is not capture-safe; the cudaStreamIsCapturing guard in getOrAllocSlot
    # enforces this). One warmup call only allocates 1 slot — the captured
    # _prepare advances mNextIdx and would hit an unallocated slot. So warm up
    # >= kNumSlots times. Mirror production's stream pattern (Phase 2 on side
    # stream) so cudaMemcpyBatchAsync sees the steady-state stream context.
    K_NUM_SLOTS = 3  # mirrors AsyncUlyssesOp::kNumSlots
    for _ in range(K_NUM_SLOTS):
        recv_w, sh_w = torch.ops.trtllm.ulysses_a2a_async_prepare(x_static, pg_boxed)
        ev_w = torch.cuda.Event()
        ev_w.record()
        with torch.cuda.stream(side_stream):
            ev_w.wait()
            torch.ops.trtllm.ulysses_a2a_async_push(sh_w, pg_boxed)
            torch.ops.trtllm.ulysses_a2a_async_barrier(pg_boxed)
        ev_w_done = torch.cuda.Event()
        with torch.cuda.stream(side_stream):
            ev_w_done.record()
        torch.cuda.current_stream().wait_event(ev_w_done)
        torch.cuda.synchronize()
        del recv_w, sh_w

    # Capture.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        recv_5d, send_h = torch.ops.trtllm.ulysses_a2a_async_prepare(x_static, pg_boxed)
        ev = torch.cuda.Event()
        ev.record()
        with torch.cuda.stream(side_stream):
            ev.wait()
            torch.ops.trtllm.ulysses_a2a_async_push(send_h, pg_boxed)
            torch.ops.trtllm.ulysses_a2a_async_barrier(pg_boxed)
        ev_done = torch.cuda.Event()
        with torch.cuda.stream(side_stream):
            ev_done.record()
        torch.cuda.current_stream().wait_event(ev_done)
        captured_out = recv_5d.permute(1, 0, 2, 3, 4).contiguous().view(B, P * S_local, H // P, D)
        out_static.copy_(captured_out)

    # Replay K times. K > kNumSlots*2 to exercise wrap-around under capture.
    K = 8
    for it in range(K):
        torch.manual_seed(2000 * it + rank)
        new_x = torch.randn(B, S_local, H, D, dtype=torch.bfloat16, device=device)
        x_static.copy_(new_x)
        g.replay()
        torch.cuda.synchronize()
        ref = all_to_all_4d(new_x, scatter_dim=2, gather_dim=1, process_group=pg)
        assert torch.equal(out_static, ref), (
            f"rank {rank} capture replay {it}: async A2A ≠ all_to_all_4d reference"
        )


def _multi_pg_logic(rank: int, world_size: int):
    """Two distinct PGs spanning the same ranks but with different group_names;
    alternate calls between them; verify each gets its own slot ring and
    byte-exact output vs all_to_all_4d on its own group.
    """
    device = torch.device(f"cuda:{rank}")
    torch.manual_seed(4242 + rank)

    B, S_local, H, D = 2, 64, world_size * 8, 128
    # Two PGs, same membership (all ranks), but new_group assigns distinct
    # group_names — so getOrCreateOp must cache one op per PG-name and
    # set_group_info must register both.
    pg_a = new_process_group(ranks=list(range(world_size)))
    pg_b = new_process_group(ranks=list(range(world_size)))
    assert isinstance(pg_a, dist.ProcessGroup)
    assert isinstance(pg_b, dist.ProcessGroup)
    assert pg_a.group_name != pg_b.group_name, "new_group should yield distinct names"
    pg_a_boxed = pg_a.boxed()
    pg_b_boxed = pg_b.boxed()
    side_stream = torch.cuda.Stream(device=device)

    def _issue(pg_boxed, pg_obj, x):
        recv_5d, send_h = torch.ops.trtllm.ulysses_a2a_async_prepare(x, pg_boxed)
        ev = torch.cuda.Event()
        ev.record()
        with torch.cuda.stream(side_stream):
            ev.wait()
            torch.ops.trtllm.ulysses_a2a_async_push(send_h, pg_boxed)
            torch.ops.trtllm.ulysses_a2a_async_barrier(pg_boxed)
        ev_done = torch.cuda.Event()
        with torch.cuda.stream(side_stream):
            ev_done.record()
        torch.cuda.current_stream().wait_event(ev_done)
        torch.cuda.synchronize()
        async_out = (
            recv_5d.permute(1, 0, 2, 3, 4)
            .contiguous()
            .view(B, world_size * S_local, H // world_size, D)
        )
        ref = all_to_all_4d(x, scatter_dim=2, gather_dim=1, process_group=pg_obj)
        return async_out, ref

    # Alternate between the two PGs for 2*kNumSlots iterations to exercise
    # both slot rings wrapping.
    for it in range(NUM_ITERS):
        torch.manual_seed(3000 * it + rank)
        x = torch.randn(B, S_local, H, D, dtype=torch.bfloat16, device=device)
        pg_boxed, pg_obj, tag = (pg_a_boxed, pg_a, "A") if it % 2 == 0 else (pg_b_boxed, pg_b, "B")
        async_out, ref = _issue(pg_boxed, pg_obj, x)
        assert torch.equal(async_out, ref), (
            f"rank {rank} iter {it} PG={tag}: async A2A ≠ all_to_all_4d reference"
        )


def _slot_memory_logic(rank: int, world_size: int):
    """A slot's send and symmetric receive buffers are outside PyTorch's
    allocator; the op records both in the native memory ledger."""
    device = torch.device(f"cuda:{rank}")

    def recorded():
        labels, counts, sizes, _ = torch.ops.trtllm.get_native_memory_usage(rank)
        usage = dict(zip(labels, zip(counts, sizes)))
        return usage.get("ulysses_a2a_slots", (0, 0))

    def prepare(t):
        torch.ops.trtllm.ulysses_a2a_async_prepare(t, pg_boxed)
        torch.cuda.synchronize()

    B, S_local, H, D = 2, 64, world_size * 8, 128
    x = torch.randn(B, S_local, H, D, dtype=torch.bfloat16, device=device)
    small = x.numel() * x.element_size()
    # A group of its own gets a fresh slot ring, whatever ran in this worker before.
    pg = new_process_group(ranks=list(range(world_size)))
    assert isinstance(pg, dist.ProcessGroup)
    pg_boxed = pg.boxed()
    side_stream = torch.cuda.Stream(device=device)

    def push_and_barrier(send_h):
        ev = torch.cuda.Event()
        ev.record()
        with torch.cuda.stream(side_stream):
            ev.wait()
            torch.ops.trtllm.ulysses_a2a_async_push(send_h, pg_boxed)
            torch.ops.trtllm.ulysses_a2a_async_barrier(pg_boxed)
        ev_done = torch.cuda.Event()
        with torch.cuda.stream(side_stream):
            ev_done.record()
        torch.cuda.current_stream().wait_event(ev_done)
        torch.cuda.synchronize()

    count, size = recorded()
    prepare(x)
    assert recorded() == (count + 1, size + 2 * small)
    # Fill the ring (three slots), then grow every slot in turn.
    prepare(x)
    prepare(x)
    assert recorded() == (count + 3, size + 6 * small)
    big = torch.randn(B, 2 * S_local, H, D, dtype=torch.bfloat16, device=device)
    large = big.numel() * big.element_size()
    # Resizing the first slot drops the old symmetric receive buffer instead of
    # pinning it, and push+barrier still matches all_to_all_4d afterwards.
    prepare(big)
    assert recorded() == (count + 3, size + 4 * small + 2 * large)
    # Any other slot also releases both of its buffers on resize.
    prepare(big)
    assert recorded() == (count + 3, size + 2 * small + 4 * large)
    recv_5d, send_h = torch.ops.trtllm.ulysses_a2a_async_prepare(big, pg_boxed)
    push_and_barrier(send_h)
    async_out = (
        recv_5d.permute(1, 0, 2, 3, 4)
        .contiguous()
        .view(B, world_size * 2 * S_local, H // world_size, D)
    )
    assert torch.equal(async_out, all_to_all_4d(big, scatter_dim=2, gather_dim=1, process_group=pg))
    # Explicit release frees every cached slot and returns the ledger to baseline.
    torch.ops.trtllm.ulysses_a2a_async_release(pg_boxed)
    assert recorded() == (count, size)
    # Releasing an already-released group is idempotent, and subsequent calls
    # re-allocate cleanly (including push+barrier).
    torch.ops.trtllm.ulysses_a2a_async_release(pg_boxed)
    assert recorded() == (count, size)
    recv_small, send_small = torch.ops.trtllm.ulysses_a2a_async_prepare(x, pg_boxed)
    push_and_barrier(send_small)
    assert recorded() == (count + 1, size + 2 * small)
    small_out = (
        recv_small.permute(1, 0, 2, 3, 4)
        .contiguous()
        .view(B, world_size * S_local, H // world_size, D)
    )
    assert torch.equal(small_out, all_to_all_4d(x, scatter_dim=2, gather_dim=1, process_group=pg))
    torch.ops.trtllm.ulysses_a2a_async_release(pg_boxed)
    assert recorded() == (count, size)

    # Capture-aware retirement: if a CUDA graph captures the three slots and a
    # larger eager call resizes them, the old generation stays retired until
    # release so replaying the captured graph still produces exact output.
    pg_cap = new_process_group(ranks=list(range(world_size)))
    assert isinstance(pg_cap, dist.ProcessGroup)
    pg_cap_boxed = pg_cap.boxed()
    cap_count, cap_size = recorded()
    for _ in range(3):
        torch.ops.trtllm.ulysses_a2a_async_prepare(x, pg_cap_boxed)
    torch.cuda.synchronize()
    cap_stream = torch.cuda.Stream(device=device)
    cap_stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(cap_stream):
        with torch.cuda.graph(graph, stream=cap_stream):
            cap_recv, cap_send = torch.ops.trtllm.ulysses_a2a_async_prepare(x, pg_cap_boxed)
            torch.ops.trtllm.ulysses_a2a_async_push(cap_send, pg_cap_boxed)
            torch.ops.trtllm.ulysses_a2a_async_barrier(pg_cap_boxed)
            torch.ops.trtllm.ulysses_a2a_async_prepare(x, pg_cap_boxed)
            torch.ops.trtllm.ulysses_a2a_async_prepare(x, pg_cap_boxed)
    torch.cuda.synchronize()
    # Grow all three slots eagerly: old generation is retired, not freed.
    for _ in range(3):
        torch.ops.trtllm.ulysses_a2a_async_prepare(big, pg_cap_boxed)
    torch.cuda.synchronize()
    assert recorded() == (cap_count + 6, cap_size + 6 * small + 6 * large)
    # Replaying the earlier captured graph remains valid and matches reference.
    graph.replay()
    torch.cuda.synchronize()
    cap_out = (
        cap_recv.permute(1, 0, 2, 3, 4)
        .contiguous()
        .view(B, world_size * S_local, H // world_size, D)
    )
    assert torch.equal(cap_out, all_to_all_4d(x, scatter_dim=2, gather_dim=1, process_group=pg_cap))
    graph.reset()
    torch.ops.trtllm.ulysses_a2a_async_release(pg_cap_boxed)
    assert recorded() == (cap_count, cap_size)


def _worker_report_logic(rank: int, world_size: int):
    """A VisualGen worker's memory report names the Ulysses slots."""
    from tensorrt_llm._torch.memory.monitor import triggers
    from tensorrt_llm._torch.visual_gen.memory_monitor import WorkerMemoryMonitor

    os.environ["TLLM_MEM_MONITOR"] = "1"
    device = torch.device(f"cuda:{rank}")
    pg = new_process_group(ranks=list(range(world_size)))
    x = torch.randn(2, 64, world_size * 8, 128, dtype=torch.bfloat16, device=device)
    monitor = WorkerMemoryMonitor(device_id=rank, rank=rank, world_size=world_size)
    try:
        with monitor.startup():
            torch.ops.trtllm.ulysses_a2a_async_prepare(x, pg.boxed())
            torch.cuda.synchronize()
        monitor.arm()
        report = triggers.report_now(tag="test", rank=rank, device_index=rank, save=False)
        assert report is not None and "Ulysses all-to-all slots" in report, report
    finally:
        monitor.release()
        del os.environ["TLLM_MEM_MONITOR"]


def _run(world_size: int, test_fn: Callable):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Test requires {world_size} GPUs, only {torch.cuda.device_count()} available")
    run_distributed(world_size, test_fn, preload=("tensorrt_llm",))


def test_slot_ring_wraparound():
    """Loop _prepare/_async ≥ 2*kNumSlots iterations on ws=2; assert byte-exact
    match against all_to_all_4d on each iteration (eager mode).
    """
    _run(2, _slot_ring_logic)


def test_capture_smoke():
    """Capture a CUDAGraph containing one _prepare/_async pair on ws=2; replay
    K iterations with fresh inputs; assert byte-exact match against
    all_to_all_4d (per-peer cudaMemcpyAsync path under capture).
    """
    _run(2, _capture_smoke_logic)


def test_multi_pg():
    """Two distinct ProcessGroups on ws=2; alternate _prepare/_async calls
    between them; assert byte-exact match against each group's all_to_all_4d.

    Exercises PG-name caching in ``getOrCreateOp`` and ``set_group_info``
    re-registration across multiple groups — each PG has its own group_name,
    so each must yield its own cached ``AsyncUlyssesOp`` instance + slot ring.
    """
    _run(2, _multi_pg_logic)


def test_slot_memory_is_recorded():
    """Each new slot shows up in the native memory ledger the memory monitor reads."""
    _run(2, _slot_memory_logic)


def test_worker_report_names_the_slots():
    """In full mode a VisualGen worker's report lists the Ulysses slot memory."""
    _run(2, _worker_report_logic)

# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise forced recovery, cached graph lifetimes and concurrent launch threads."""

import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import torch
from tllm_gvr_v2_fused import clear_cache, graph_stats, make, prefill, prefill_topk
from verify_reuse import check_output, inputs


def check_forced(keys: int) -> None:
    """Override only K2's cutoff to trigger K4 without corrupting K1's sample metadata."""
    clear_cache()
    args = inputs(16, keys, seed=83)
    handle = make(*args)
    pipeline = handle.pipeline
    sample, emit = pipeline.sample, pipeline.filter
    threshold = pipeline.engine.thresholds
    counts = pipeline.counts
    forced = torch.empty_like(threshold)
    before = torch.empty_like(counts)

    def sample_and_override():
        sample()
        threshold.copy_(forced)

    def emit_and_snapshot():
        emit()
        before.copy_(counts)

    # All injected operations target fixed addresses. Only their values change on replay.
    pipeline.sample = sample_and_override
    pipeline.filter = emit_and_snapshot
    for phase in ("underflow", "overflow", "mixed", "empty", "mixed"):
        forced.fill_(2.0 if phase == "underflow" else -1.0)
        ends = args[5]
        ends[4:] = keys
        if phase == "mixed":
            ends[4:8] = 513
            forced[8:12] = 2.0
        elif phase == "empty":
            ends[4:] = 512
        ids = handle()
        check_output(ids, args)
        queue = handle.recovery_queue
        tasks = int(queue[0].item())
        expected = [] if phase == "empty" else [2, 3] if phase == "mixed" else [1, 2, 3]
        assert sorted(queue[1 : tasks + 1].tolist()) == expected, (keys, phase, tasks)
        if phase == "underflow":
            assert (before[4:] == 0).all()
        elif phase == "overflow":
            assert (before[4:] < 0).all()
        elif phase == "mixed":
            assert (before[4:8] == 513).all()
            assert (before[8:12] == 0).all()
            assert (before[12:] < 0).all()
    print("Recovery passed", keys, handle.route, graph_stats())
    clear_cache()


def check_lifetime() -> None:
    """Force eviction, arena replacement and explicit release while a handle remains live."""
    clear_cache()
    with patch.object(prefill, "_MAX_PLANS", 2):
        args = inputs(33, 65536, seed=13)
        handle = make(*args)
        handle()
        handle()
        ref = weakref.ref(handle.pipeline)
        for rows in (41, 57, 513):
            incoming = inputs(rows, 65536, seed=rows)
            prefill_topk(*incoming)
            assert graph_stats()["plans"] <= 2
        assert graph_stats()["evictions"] == 3
        check_output(handle(), args)
        clear_cache()
        args[3].copy_(inputs(33, 65536, seed=76)[3])
        check_output(handle(), args)
        assert graph_stats()["plans"] == 0
        del handle
        assert ref() is None
    print("Pinned handle, eviction, growth and cache release passed")


def check_threads(shared: bool) -> None:
    """Overlap two host threads using the same or distinct non-default execution streams."""
    device = torch.cuda.current_device()
    left = torch.cuda.Stream()
    right = left if shared else torch.cuda.Stream()
    barrier = threading.Barrier(2, timeout=120)

    def worker(stream, seed):
        with torch.cuda.device(device), torch.cuda.stream(stream):
            args = inputs(33, 65536, seed=seed)
            handle = make(*args)
            for i in range(4):
                args[3].copy_(inputs(33, 65536, seed=seed + i)[3])
                barrier.wait()
                check_output(handle(), args)
            stats = graph_stats()
            assert stats["replays"] == (3 if prefill._USE_GRAPH else 0), stats
            barrier.wait()
            address = handle.ids.data_ptr()
            clear_cache()
            return address

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = (executor.submit(worker, left, 3), executor.submit(worker, right, 103))
        a, b = [f.result() for f in futures]
        assert a != b
    print("Concurrent launch passed, shared execution stream", shared)


def check_finite_scores() -> None:
    """Keep the strict Top-512 set when doubling a finite dot product would overflow."""
    clear_cache()
    keys = 65533
    generator = torch.Generator(device="cuda").manual_seed(321)
    for qs_byte, ks_byte in (
        (127, 127),
        (247, 127),
        (127, 247),
        (187, 187),
        (143, 143),
        (127, 127),
    ):
        # The best keys contain E2M1 1.5. Other nonzero keys contain E2M1 1.
        # The largest dot product is 1.5 * 2**127. Both weighted scores are finite.
        ids = torch.randperm(keys, device="cuda", generator=generator)
        q = torch.full((16, 32, 64), 0x22, device="cuda", dtype=torch.int8)
        k = torch.zeros((keys, 64), device="cuda", dtype=torch.int8)
        k[ids[:512]] = 0x33
        k[ids[512:1024]] = 0x22
        qs = torch.full((16, 32), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
        qs.view(torch.uint8)[:, :4].fill_(qs_byte)
        ks = torch.empty(keys, device="cuda", dtype=torch.int32)
        ks.view(torch.uint8).fill_(ks_byte)
        w = torch.zeros((16, 32), device="cuda", dtype=torch.float32)
        w[:, 0] = 2.0**-12
        if qs_byte == 143:
            # Halving this subnormal weight would round it to zero.
            w[5, 0] = 2.0**-149
        ends = torch.full((16,), keys, device="cuda", dtype=torch.int32)
        got = prefill_topk(q, qs, w, k, ks, ends)
        expected = ids[:512].int().sort().values.expand(16, -1)
        assert torch.equal(got.sort(1).values, expected), (qs_byte, ks_byte)
    print("Finite high scores and replacement inputs passed")
    clear_cache()


def check_minimum() -> None:
    data = inputs(8, 8192, seed=37)
    args = tuple(x if i in (3, 4) else x[-1:] for i, x in enumerate(data))
    for end in (0, 1, 511, 512, 513, 8192):
        args[-1].fill_(end)
        check_output(prefill_topk(*args), args)
    print("Single row and boundary lengths passed")
    clear_cache()


if __name__ == "__main__":
    check_minimum()
    check_finite_scores()
    check_forced(65536)
    check_forced(524288)
    check_lifetime()
    check_threads(False)
    check_threads(True)

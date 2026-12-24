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


def _pack_tau16(row_tau16: list[int], qb_alloc: int, device: torch.device) -> torch.Tensor:
    """Pack per-row FP16 threshold bits into w_meta[:, 112:116] layout."""
    packed = torch.zeros((qb_alloc, 4), dtype=torch.int64, device=device)
    for row, bits in enumerate(row_tau16):
        qb, q_i = divmod(row, 7)
        word = q_i >> 1
        shift = (q_i & 1) * 16
        packed[qb, word] |= (bits & 0xFFFF) << shift
    return packed.to(torch.int32)


def check_forced(keys: int) -> None:
    """Override Stage-1 tau16 to trigger underflow, overflow, mixed and empty recovery."""
    clear_cache()
    rows = 16
    args = inputs(rows, keys, seed=83)
    handle = make(*args)
    pipeline = handle.pipeline
    sample, stream_filter = pipeline.sample, pipeline.stream_filter
    qb_alloc = pipeline.w_meta.shape[0]
    num_banks = pipeline.num_banks
    span = pipeline.span
    tau_slice = pipeline.w_meta[:, 112:116]
    bank_headers = pipeline.cand_banks[:rows, :num_banks]
    forced = torch.empty_like(tau_slice)
    before = torch.empty_like(bank_headers)

    def sample_and_override(cs):
        sample(cs)
        tau_slice.copy_(forced)

    def filter_and_snapshot(cs):
        stream_filter(cs)
        before.copy_(bank_headers)

    # All injected operations target fixed addresses. Only their values change on replay.
    pipeline.sample = sample_and_override
    pipeline.stream_filter = filter_and_snapshot
    try:
        hi_f16 = 0x7BFF  # +65504.0 (guarantees 0 candidates -> underflow)
        lo_f16 = 0xFBFF  # -65504.0 (guarantees all keys pass -> overflow for keys > capacity)
        for phase in ("underflow", "overflow", "mixed", "empty", "mixed"):
            row_tau = [hi_f16 if phase == "underflow" else lo_f16] * rows
            ends = args[5]
            ends[4:] = keys
            if phase == "mixed":
                ends[4:8] = 513
                for r in range(8, 12):
                    row_tau[r] = hi_f16
            elif phase == "empty":
                ends[4:] = 512
            forced.copy_(_pack_tau16(row_tau, qb_alloc, tau_slice.device))
            ids = handle()
            check_output(ids, args)
            queue = handle.recovery_queue
            tasks = int(queue[0].item())
            if phase == "empty":
                expected = []
            elif phase == "mixed":
                expected = list(range(8, 16))
            else:
                expected = list(range(4, 16))
            assert sorted(queue[1 : tasks + 1].tolist()) == expected, (keys, phase, tasks)
            row_totals = before.sum(dim=1)
            row_overflow = (before > span).any(dim=1)
            if phase == "underflow":
                assert (row_totals[4:] == 0).all()
            elif phase == "overflow":
                assert row_overflow[4:].all()
            elif phase == "mixed":
                assert (row_totals[4:8] == 513).all() and not row_overflow[4:8].any()
                assert (row_totals[8:12] == 0).all()
                assert row_overflow[12:].all()
        print("Recovery passed", keys, handle.route, graph_stats())
    finally:
        del pipeline.sample, pipeline.stream_filter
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
    """Keep the strict Top-512 set when FP16 approximation ranges or subnormal weights trigger guard."""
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
            # Subnormal weight cannot be represented in FP16; must route to exact FP32 fallback.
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

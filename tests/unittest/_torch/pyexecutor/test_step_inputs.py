# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packing a decode step's small input copies into one upload and one scatter launch."""

import threading
import weakref
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.pyexecutor import h2d_cache, step_inputs
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner, KeyType
from tensorrt_llm._torch.pyexecutor.h2d_cache import H2DSkipCache, copy_h2d_if_changed
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.step_inputs import StepInputPack
from tensorrt_llm._torch.speculative.interface import SpecMetadata, SpeculativeDecodingMode


def _scatter_op_registered() -> bool:
    return torch.cuda.is_available() and hasattr(torch.ops.trtllm, "step_inputs_scatter")


pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(
        not _scatter_op_registered(),
        reason="torch.ops.trtllm.step_inputs_scatter is not registered (built from "
        "cpp/tensorrt_llm/thop/minimaxM3/stepInputsScatterOp.cpp)",
    ),
]

# About half a second of GPU time: long enough that work queued behind it is still pending when
# the host checks, short enough for a unit test.
_SLEEP_CYCLES = 1_000_000_000


def _device():
    return torch.device("cuda", torch.cuda.current_device())


@pytest.fixture
def pack():
    """A fresh pack, active for the test body."""
    step_pack = StepInputPack(_device())
    with step_inputs.active(step_pack):
        yield step_pack
        step_inputs.flush()
    torch.cuda.synchronize()


def _host(values, dtype=torch.int32):
    return torch.tensor(values, dtype=dtype).pin_memory()


def _zeros(*shape, dtype=torch.int32):
    return torch.zeros(*shape, dtype=dtype, device="cuda")


# ---------------------------------------------------------------------------
# No active pack
# ---------------------------------------------------------------------------


def test_without_an_active_pack_every_call_is_a_plain_copy():
    dst = _zeros(4)
    d2d_dst = _zeros(4)
    src_dev = torch.arange(4, dtype=torch.int32, device="cuda")

    step_inputs.begin()
    assert not step_inputs.is_open()
    assert step_inputs.copy_(dst, _host([1, 2, 3, 4])) is dst
    step_inputs.copy_(d2d_dst, src_dev)
    torch.cuda.synchronize()
    assert dst.tolist() == [1, 2, 3, 4]
    assert d2d_dst.tolist() == [0, 1, 2, 3]
    step_inputs.flush()
    step_inputs.discard()


def test_an_inactive_pack_is_not_used():
    idle = StepInputPack(_device())
    dst = _zeros(2)

    step_inputs.copy_(dst, _host([3, 4]))
    torch.cuda.synchronize()

    assert dst.tolist() == [3, 4]
    assert not idle.open and idle.staged == []


# ---------------------------------------------------------------------------
# Deferral and ordering
# ---------------------------------------------------------------------------


def test_packed_host_copy_lands_only_at_flush(pack):
    dst = _zeros(4)
    src = _host([1, 2, 3, 4])

    step_inputs.begin()
    assert step_inputs.is_open() and pack.open
    assert step_inputs.copy_(dst, src) is dst
    # The pack snapshots the host bytes at the copy site.
    src.fill_(7)
    torch.cuda.synchronize()
    assert dst.tolist() == [0, 0, 0, 0]

    step_inputs.flush()
    assert not step_inputs.is_open()
    assert pack.staged == []
    torch.cuda.synchronize()
    assert dst.tolist() == [1, 2, 3, 4]


def test_packed_host_copy_into_a_row_strided_2d_slice(pack):
    table = torch.full((4, 6), -1, dtype=torch.int32, device="cuda")
    dst = table[1:3, 2:5]
    assert not dst.is_contiguous() and dst.stride(1) == 1
    expected = table.clone()
    expected[1:3, 2:5] = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)

    step_inputs.begin()
    step_inputs.copy_(dst, _host([[1, 2, 3], [4, 5, 6]]))
    torch.cuda.synchronize()
    assert torch.equal(table, torch.full_like(table, -1))

    step_inputs.flush()
    torch.cuda.synchronize()
    assert torch.equal(table, expected)


def test_packed_host_copy_converts_dtype_on_the_host(pack):
    dst = _zeros(3)

    step_inputs.begin()
    step_inputs.copy_(dst, _host([7, -8, 9], dtype=torch.int64))
    step_inputs.flush()
    torch.cuda.synchronize()

    assert dst.tolist() == [7, -8, 9]


def test_packed_device_copy_lands_only_at_flush(pack):
    dst = _zeros(5)
    src = torch.arange(5, dtype=torch.int32, device="cuda")

    step_inputs.begin()
    step_inputs.copy_(dst, src)
    torch.cuda.synchronize()
    assert dst.tolist() == [0] * 5

    step_inputs.flush()
    torch.cuda.synchronize()
    assert dst.tolist() == [0, 1, 2, 3, 4]


def test_device_copy_reads_what_a_host_copy_of_the_same_pack_wrote(pack):
    """The graph runner copies the engine's freshly uploaded buffers into its static inputs."""
    staged = _zeros(4)
    static = _zeros(1, 8)

    step_inputs.begin()
    step_inputs.copy_(staged, _host([10, 11, 12, 13]))
    step_inputs.copy_(static[:, :4], staged.unsqueeze(0))
    step_inputs.flush()
    torch.cuda.synchronize()

    assert static.tolist() == [[10, 11, 12, 13, 0, 0, 0, 0]]


# The scatter's CTA copies descriptor i with thread t on bytes t, t + 256, ... of it. When the
# second copy starts TAIL bytes before the end of the first (TAIL not a multiple of the warp
# size), its first bytes are the ones the first copy writes last, from other warps: without a
# barrier between descriptors, a warp that finished the first copy early writes (or reads) them
# before a slower warp has written its part of the first copy.
_TAILS = [239, 1000, 4073]


@pytest.mark.parametrize("tail", _TAILS)
@pytest.mark.parametrize("kind", ["host", "device"])
def test_overlapping_destinations_land_in_descriptor_order(pack, kind, tail):
    """The later copy wins on the overlap, as it would eagerly."""
    # Host copies share the 64 KiB staging buffer; device copies are bounded only by memory, and a
    # long first copy lets the warps drift apart.
    n = 24 * 1024 if kind == "host" else 1 << 20
    m = 8 * 1024
    first = torch.full((n,), 1, dtype=torch.uint8)
    second = torch.full((m,), 2, dtype=torch.uint8)
    if kind == "host":
        first, second = first.pin_memory(), second.pin_memory()
    else:
        first, second = first.cuda(), second.cuda()
    start = n - tail
    expected = torch.ones(start + m, dtype=torch.uint8)
    expected[start:] = 2

    mismatches = []
    for trial in range(50):
        buf = torch.zeros(start + m, dtype=torch.uint8, device="cuda")
        step_inputs.begin()
        step_inputs.copy_(buf[:n], first)
        step_inputs.copy_(buf[start:], second)
        step_inputs.flush()
        torch.cuda.synchronize()
        wrong = int((buf.cpu() != expected).sum())
        if wrong:
            mismatches.append((trial, wrong))

    assert not mismatches, f"(trial, overlap bytes where the earlier copy won): {mismatches}"


@pytest.mark.parametrize("tail", _TAILS)
def test_a_device_copy_reads_the_destination_of_an_earlier_device_copy(pack, tail):
    """A chain of device copies: the second reads the bytes the first writes last."""
    n = 1 << 20
    source = torch.randint(1, 256, (n,), dtype=torch.uint8, device="cuda")
    expected = source[n - tail :].clone()

    mismatches = []
    for trial in range(50):
        middle = torch.zeros(n, dtype=torch.uint8, device="cuda")
        out = torch.zeros(tail, dtype=torch.uint8, device="cuda")
        step_inputs.begin()
        step_inputs.copy_(middle, source)
        step_inputs.copy_(out, middle[n - tail :])
        step_inputs.flush()
        torch.cuda.synchronize()
        wrong = int((out != expected).sum())
        if wrong:
            mismatches.append((trial, wrong))

    assert not mismatches, (
        f"(trial, stale bytes read before the first copy wrote them): {mismatches}"
    )


# ---------------------------------------------------------------------------
# Staged tensors stay alive
# ---------------------------------------------------------------------------


def test_a_temporary_device_source_outlives_its_copy(pack):
    """The pack holds the source until the scatter is queued, so its memory is not reused."""
    numel = 1 << 16
    expected = torch.arange(numel, dtype=torch.int32) * 3 + 1
    dst = _zeros(numel)

    step_inputs.begin()
    # The only reference to this source is the one the pack keeps.
    step_inputs.copy_(dst, torch.arange(numel, dtype=torch.int32, device="cuda") * 3 + 1)
    assert len(pack.staged) == 2
    # Churn the allocator with same-sized blocks: a freed source block would be handed out here.
    garbage = [torch.full((numel,), -7, dtype=torch.int32, device="cuda") for _ in range(16)]
    torch.cuda.synchronize()
    step_inputs.flush()
    del garbage
    # Blocks allocated after the flush are ordered behind the scatter on this stream.
    after = [torch.full((numel,), -9, dtype=torch.int32, device="cuda") for _ in range(16)]
    torch.cuda.synchronize()

    assert torch.equal(dst.cpu(), expected)
    del after


def test_a_temporary_destination_view_outlives_its_copy(pack):
    owner = _zeros(8)

    step_inputs.begin()
    step_inputs.copy_(owner.view(2, 4)[1], _host([5, 6, 7, 8]))
    assert len(pack.staged) == 1
    step_inputs.flush()
    torch.cuda.synchronize()

    assert owner.tolist() == [0, 0, 0, 0, 5, 6, 7, 8]


# ---------------------------------------------------------------------------
# Fallbacks
# ---------------------------------------------------------------------------


def test_an_unpackable_copy_flushes_first_and_keeps_order(pack):
    buf = _zeros(8)
    other = _zeros(4)
    later = _zeros(2)

    step_inputs.begin()
    step_inputs.copy_(buf, _host([1] * 8))
    step_inputs.copy_(other, _host([3, 3, 3, 3]))
    # A strided 1-D destination cannot be packed: the pack lands first, then this copy.
    step_inputs.copy_(buf[::2], _host([2, 2, 2, 2]))
    assert step_inputs.is_open()
    torch.cuda.synchronize()
    assert buf.tolist() == [2, 1, 2, 1, 2, 1, 2, 1]
    assert other.tolist() == [3, 3, 3, 3]

    # The pack reopened: later copies are deferred again.
    step_inputs.copy_(later, _host([5, 6]))
    torch.cuda.synchronize()
    assert later.tolist() == [0, 0]
    step_inputs.flush()
    torch.cuda.synchronize()
    assert later.tolist() == [5, 6]


def test_a_device_copy_with_a_dtype_change_is_not_packed(pack):
    dst = _zeros(3, dtype=torch.int64)
    src = torch.tensor([4, 5, 6], dtype=torch.int32, device="cuda")

    step_inputs.begin()
    step_inputs.copy_(dst, src)
    torch.cuda.synchronize()

    assert dst.tolist() == [4, 5, 6]
    assert step_inputs.is_open()


def test_a_copy_larger_than_the_staging_buffer_falls_back_in_order(pack):
    numel = StepInputPack.CAPACITY // 4
    big = _zeros(numel)
    big_values = torch.arange(numel, dtype=torch.int32).pin_memory()

    step_inputs.begin()
    step_inputs.copy_(big[:4], _host([-1, -1, -1, -1]))
    step_inputs.copy_(big, big_values)
    torch.cuda.synchronize()

    # The staged prefix landed before the full copy, which therefore wins.
    assert torch.equal(big.cpu(), big_values)
    assert step_inputs.is_open()


def test_copies_that_together_overflow_the_staging_buffer_all_land(pack):
    # Each copy is a quarter of the staging buffer, so the fourth one does not fit.
    chunk = StepInputPack.CAPACITY // 16
    dsts = [_zeros(chunk) for _ in range(6)]
    values = [torch.full((chunk,), i + 1, dtype=torch.int32).pin_memory() for i in range(6)]

    step_inputs.begin()
    for dst, value in zip(dsts, values):
        step_inputs.copy_(dst, value)
    step_inputs.flush()
    torch.cuda.synchronize()

    for i, dst in enumerate(dsts):
        assert torch.equal(dst.cpu(), values[i]), f"copy {i} did not land"


def test_more_copies_than_descriptors_all_land(pack):
    count = StepInputPack.MAX_DESC + 40
    dst = _zeros(count)

    step_inputs.begin()
    for i in range(count):
        step_inputs.copy_(dst[i : i + 1], _host([i + 1]))
    step_inputs.flush()
    torch.cuda.synchronize()

    assert dst.tolist() == list(range(1, count + 1))


def test_a_row_strided_copy_that_needs_more_descriptors_than_remain_falls_back(pack):
    rows = 8
    table = torch.full((rows, 4), -1, dtype=torch.int32, device="cuda")
    filler = _zeros(StepInputPack.MAX_DESC - 2)
    rows_values = torch.arange(rows * 3, dtype=torch.int32).reshape(rows, 3)

    step_inputs.begin()
    for i in range(filler.numel()):
        step_inputs.copy_(filler[i : i + 1], _host([i + 1]))
    # Two descriptors remain; the slice needs one per row, so it flushes and copies directly.
    step_inputs.copy_(table[:, :3], rows_values.pin_memory())
    step_inputs.flush()
    torch.cuda.synchronize()

    assert filler.tolist() == list(range(1, filler.numel() + 1))
    assert torch.equal(table[:, :3].cpu(), rows_values)
    assert table[:, 3].tolist() == [-1] * rows


def test_mixed_device_copies_past_the_descriptor_limit_all_land(pack):
    count = StepInputPack.MAX_DESC + 10
    src = torch.arange(1, count + 1, dtype=torch.int32, device="cuda")
    dst = _zeros(count)

    step_inputs.begin()
    for i in range(count):
        step_inputs.copy_(dst[i : i + 1], src[i : i + 1])
    step_inputs.flush()
    torch.cuda.synchronize()

    assert torch.equal(dst, src)


def test_begin_on_an_open_pack_issues_it_first(pack):
    dst = _zeros(2)

    step_inputs.begin()
    step_inputs.copy_(dst, _host([8, 9]))
    step_inputs.begin()
    torch.cuda.synchronize()

    assert dst.tolist() == [8, 9]


def test_reusing_a_pinned_staging_buffer_waits_for_its_upload(pack):
    """With every staging buffer in the ring used once, the next pack reuses the first one.

    Its upload is queued behind a long kernel, so rewriting the buffer without waiting would
    upload the newer bytes in place of the older ones.
    """
    ring = StepInputPack.RING
    dsts = [_zeros(4) for _ in range(ring + 1)]
    values = [[i * 10 + j for j in range(4)] for i in range(ring + 1)]

    step_inputs.begin()
    torch.cuda._sleep(_SLEEP_CYCLES)
    step_inputs.copy_(dsts[0], _host(values[0]))
    step_inputs.flush()
    first_upload = pack.events[0]
    for i in range(1, ring):
        step_inputs.begin()
        step_inputs.copy_(dsts[i], _host(values[i]))
        step_inputs.flush()
    assert not first_upload.query(), "the queued kernel finished too early for this check"

    step_inputs.begin()
    assert first_upload.query()
    step_inputs.copy_(dsts[ring], _host(values[ring]))
    step_inputs.flush()
    torch.cuda.synchronize()

    for i, dst in enumerate(dsts):
        assert dst.tolist() == values[i], f"pack {i} uploaded the wrong bytes"


def test_a_copy_while_capturing_is_not_deferred(pack):
    dst = _zeros(3)
    src = torch.tensor([1, 2, 3], dtype=torch.int32, device="cuda")

    step_inputs.begin()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step_inputs.copy_(dst, src)
    step_inputs.flush()
    torch.cuda.synchronize()
    assert dst.tolist() == [0, 0, 0]

    graph.replay()
    torch.cuda.synchronize()
    assert dst.tolist() == [1, 2, 3]


# ---------------------------------------------------------------------------
# Discard
# ---------------------------------------------------------------------------


def test_discard_drops_the_staged_copies(pack):
    dst = _zeros(3)

    step_inputs.begin()
    step_inputs.copy_(dst, _host([1, 2, 3]))
    step_inputs.copy_(dst, torch.ones(3, dtype=torch.int32, device="cuda"))
    step_inputs.discard()
    assert not pack.open and pack.staged == [] and pack.h2d == [] and pack.d2d == []
    step_inputs.flush()
    torch.cuda.synchronize()

    assert dst.tolist() == [0, 0, 0]


def test_after_a_discarded_step_identical_values_are_sent_again(pack):
    """The runner's recovery: discard the pack and clear the skip cache."""
    skip_cache = H2DSkipCache()
    dst = _zeros(3)
    values = _host([4, 5, 6])

    with h2d_cache.active(skip_cache):
        step_inputs.begin()
        assert copy_h2d_if_changed(dst, values, pack=True) is True
        step_inputs.discard()
        torch.cuda.synchronize()
        assert dst.tolist() == [0, 0, 0]
        # Without clearing, the cache would vouch for values that never landed.
        assert copy_h2d_if_changed(dst, values, pack=True) is False
        skip_cache.clear()

        step_inputs.begin()
        assert copy_h2d_if_changed(dst, values, pack=True) is True
        step_inputs.flush()
    torch.cuda.synchronize()

    assert dst.tolist() == [4, 5, 6]


def test_a_metadata_upload_does_not_join_the_stock_pack(pack: StepInputPack) -> None:
    """The stock pack is issued at the replay, so ``copy_metadata_`` copies directly into an open one."""
    dst = _zeros(3)

    step_inputs.begin()
    step_inputs.copy_metadata_(dst, _host([1, 2, 3]))
    assert pack.open and pack.h2d == [] and pack.d2d == []
    torch.cuda.synchronize()
    assert dst.tolist() == [1, 2, 3]


class _PackIssuedAfterPrepare(StepInputPack):
    issue_after_prepare = True


def test_a_metadata_upload_joins_a_pack_issued_after_prepare() -> None:
    step_pack = _PackIssuedAfterPrepare(_device())
    dst = _zeros(3)

    with step_inputs.active(step_pack):
        step_inputs.begin()
        step_inputs.copy_metadata_(dst, _host([1, 2, 3]))
        assert len(step_pack.h2d) == 1
        torch.cuda.synchronize()
        assert dst.tolist() == [0, 0, 0]
        step_inputs.flush()
    torch.cuda.synchronize()

    assert dst.tolist() == [1, 2, 3]


def test_helix_metadata_uploads_join_a_pack_issued_after_prepare() -> None:
    metadata = object.__new__(TrtllmAttentionMetadata)
    metadata.helix_position_offsets = _zeros(4, dtype=torch.int)
    metadata.helix_position_offsets_cpu = _host([0, 0, 0, 0], dtype=torch.int)
    metadata.helix_is_inactive_rank = _zeros(4, dtype=torch.bool)
    metadata.helix_is_inactive_rank_cpu = _host([False, False, False, False], dtype=torch.bool)
    metadata.helix_global_kv_lens = _zeros(4, dtype=torch.int)
    metadata.helix_global_kv_lens_cpu = _host([0, 0, 0, 0], dtype=torch.int)

    step_pack = _PackIssuedAfterPrepare(_device())
    with step_inputs.active(step_pack):
        step_inputs.begin()
        metadata.update_helix_param([9, 15], [False, True])
        assert [dst_ptr for dst_ptr, _, _ in step_pack.h2d] == [
            metadata.helix_position_offsets.data_ptr(),
            metadata.helix_is_inactive_rank.data_ptr(),
            metadata.helix_global_kv_lens.data_ptr(),
        ]
        torch.cuda.synchronize()
        assert metadata.helix_position_offsets[:2].tolist() == [0, 0]
        assert metadata.helix_is_inactive_rank[:2].tolist() == [False, False]
        assert metadata.helix_global_kv_lens[:2].tolist() == [0, 0]
        step_inputs.flush()
    torch.cuda.synchronize()

    assert metadata.helix_position_offsets[:2].tolist() == [9, 15]
    assert metadata.helix_is_inactive_rank[:2].tolist() == [False, True]
    assert metadata.helix_global_kv_lens[:2].tolist() == [10, 16]


def test_spec_batch_slot_ids_join_a_pack_issued_after_prepare() -> None:
    metadata = SpecMetadata(
        max_num_requests=8,
        max_draft_len=1,
        max_total_draft_tokens=1,
        spec_dec_mode=SpeculativeDecodingMode.MTP,
        use_rejection_sampling=True,
    )
    metadata.runtime_draft_len = 1
    metadata.prepare_rejection_sampling_buffers()
    assert metadata.batch_slot_ids is not None
    metadata.batch_slot_ids.fill_(-1)

    slots = [5, 1, 7]
    requests = [
        SimpleNamespace(
            sampling_config=SimpleNamespace(
                temperature=None, top_k=None, top_p=None, min_p=None, seed=None
            ),
            state=LlmRequestState.GENERATION_IN_PROGRESS,
            py_seq_slot=slot,
            py_request_id=100 + idx,
            py_spec_sampling_params=None,
            py_logits_post_processors=None,
        )
        for idx, slot in enumerate(slots)
    ]

    step_pack = _PackIssuedAfterPrepare(_device())
    with step_inputs.active(step_pack):
        step_inputs.begin()
        metadata.populate_sampling_params_for_one_model(requests)
        assert [dst_ptr for dst_ptr, _, _ in step_pack.h2d] == [
            metadata.batch_slot_ids.data_ptr(),
        ]
        torch.cuda.synchronize()
        assert metadata.batch_slot_ids.tolist() == [-1] * 8
        step_inputs.flush()
    torch.cuda.synchronize()

    assert metadata.batch_slot_ids[:3].tolist() == slots
    assert metadata.batch_slot_ids[3:].tolist() == [-1] * 5


def test_skip_cache_copies_join_the_active_pack(pack):
    skip_cache = H2DSkipCache()
    dst = _zeros(3)
    values = _host([4, 5, 6])

    with h2d_cache.active(skip_cache):
        step_inputs.begin()
        assert copy_h2d_if_changed(dst, values, pack=True) is True
        torch.cuda.synchronize()
        assert dst.tolist() == [0, 0, 0]
        # Already staged with these values: the second copy is skipped.
        assert copy_h2d_if_changed(dst, values, pack=True) is False
        step_inputs.flush()
    torch.cuda.synchronize()

    assert dst.tolist() == [4, 5, 6]


# ---------------------------------------------------------------------------
# Isolation between packs
# ---------------------------------------------------------------------------


def test_a_nested_pack_does_not_see_the_outer_pack(pack):
    outer_dst = _zeros(2)
    inner_dst = _zeros(2)
    other = StepInputPack(_device())

    step_inputs.begin()
    step_inputs.copy_(outer_dst, _host([1, 2]))
    with step_inputs.active(other):
        assert not step_inputs.is_open()
        step_inputs.copy_(inner_dst, _host([3, 4]))  # plain copy: the inner pack is closed
        step_inputs.begin()
        step_inputs.copy_(inner_dst, _host([5, 6]))
        torch.cuda.synchronize()
        assert inner_dst.tolist() == [3, 4]
        assert outer_dst.tolist() == [0, 0]
        step_inputs.flush()
    assert step_inputs.is_open() and len(pack.h2d) == 1
    step_inputs.flush()
    torch.cuda.synchronize()

    assert inner_dst.tolist() == [5, 6]
    assert outer_dst.tolist() == [1, 2]


def test_active_none_disables_packing_inside_an_outer_pack(pack):
    dst = _zeros(2)

    step_inputs.begin()
    with step_inputs.active(None):
        assert not step_inputs.is_open()
        step_inputs.copy_(dst, _host([7, 8]))
        torch.cuda.synchronize()
        assert dst.tolist() == [7, 8]
    assert pack.h2d == []


def test_an_open_pack_on_one_thread_is_invisible_to_another(pack):
    mine = _zeros(2)
    theirs = _zeros(2)
    seen = {}

    step_inputs.begin()
    step_inputs.copy_(mine, _host([1, 1]))

    def other_thread():
        seen["open"] = step_inputs.is_open()
        step_inputs.copy_(theirs, _host([2, 2]))
        step_inputs.flush()
        torch.cuda.synchronize()
        seen["theirs"] = theirs.tolist()
        seen["mine"] = mine.tolist()

    thread = threading.Thread(target=other_thread)
    thread.start()
    thread.join()

    assert seen == {"open": False, "theirs": [2, 2], "mine": [0, 0]}
    assert step_inputs.is_open() and len(pack.h2d) == 1
    step_inputs.flush()
    torch.cuda.synchronize()
    assert mine.tolist() == [1, 1]


def test_threads_with_their_own_packs_keep_them_apart():
    packs = [StepInputPack(_device()) for _ in range(2)]
    dsts = [_zeros(4) for _ in range(2)]
    barrier = threading.Barrier(2)
    results = {}

    def worker(index):
        with step_inputs.active(packs[index]):
            step_inputs.begin()
            step_inputs.copy_(dsts[index], _host([index + 1] * 4))
            barrier.wait()
            # Both packs are open with one staged copy each.
            results[index] = (packs[index].open, len(packs[index].h2d))
            barrier.wait()
            step_inputs.flush()
            torch.cuda.synchronize()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results == {0: (True, 1), 1: (True, 1)}
    assert dsts[0].tolist() == [1] * 4
    assert dsts[1].tolist() == [2] * 4


def _random_pack_run(parallel: bool, seed: int, overlap: bool, cpp: bool = False):
    """Stage a fixed random mix of host copies (2-D page-table rows included) and device copies that read a host
    copy's destination; return every destination after the flush."""
    g = torch.Generator().manual_seed(seed)
    pack = StepInputPack(_device(), parallel_scatter=parallel, cpp_scatter=cpp)
    big = _zeros(4096)
    table = torch.zeros((8, 64), dtype=torch.int32, device=_device())
    out = _zeros(256)
    with step_inputs.active(pack):
        step_inputs.begin()
        for k in range(24):
            n = int(torch.randint(1, 64, (1,), generator=g))
            step_inputs.copy_(
                big[k * 128 : k * 128 + n],
                torch.randint(0, 1 << 30, (n,), generator=g, dtype=torch.int32),
            )
        step_inputs.copy_(
            table[:3, :40], torch.randint(0, 1 << 30, (3, 40), generator=g, dtype=torch.int32)
        )
        if overlap:
            # A later host copy overwrites part of an earlier one: order matters, so the serial scatter must run.
            step_inputs.copy_(big[0:4], torch.full((4,), -7, dtype=torch.int32))
        step_inputs.copy_(out[:64], big[:64])
        step_inputs.copy_(out[64:96], big[128:160])
        step_inputs.flush()
    torch.cuda.synchronize()
    return big.cpu(), table.cpu(), out.cpu()


@pytest.mark.parametrize("overlap", [False, True], ids=["disjoint", "overlapping"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_parallel_scatter_writes_what_the_serial_scatter_writes(seed, overlap):
    serial = _random_pack_run(False, seed, overlap)
    parallel = _random_pack_run(True, seed, overlap)
    for a, b in zip(serial, parallel):
        assert torch.equal(a, b)


def _compiled_variants(kernel) -> int:
    """Compiled variants of a Triton kernel on this device, or -1 where this Triton keeps them elsewhere."""
    caches = getattr(kernel, "device_caches", None)
    if not caches:
        return -1
    cache = caches.get(torch.cuda.current_device())
    return len(cache[0]) if cache else 0


@pytest.mark.parametrize("count", [1, 15, 16, 17, 120])  # 120: 240 of the 256 descriptors
def test_parallel_scatter_is_bitwise_for_every_copy_count(count):
    """``first`` (the device copies' descriptor offset) is the step's host-copy count: one compiled variant serves
    every count, so a new count never compiles mid-serving."""
    pack = StepInputPack(_device(), parallel_scatter=True)
    width = 3
    dst = _zeros(count * width)
    mirror = _zeros(count * width)
    g = torch.Generator().manual_seed(count)
    values = torch.randint(
        -(1 << 31), (1 << 31) - 1, (count, width), generator=g, dtype=torch.int32
    )
    with step_inputs.active(pack):
        step_inputs.begin()
        for i in range(count):
            step_inputs.copy_(dst[i * width : (i + 1) * width], values[i])
        for i in range(count):
            step_inputs.copy_(mirror[i * width : (i + 1) * width], dst[i * width : (i + 1) * width])
        assert len(pack.h2d) == count and len(pack.d2d) == count
        step_inputs.flush()
    torch.cuda.synchronize()
    assert torch.equal(dst.cpu(), values.flatten())
    assert torch.equal(mirror.cpu(), values.flatten())
    variants = _compiled_variants(step_inputs._parallel_scatter_kernel)
    assert variants in (-1, 1, 2), variants  # at most one per DEVICE_SRC


@pytest.mark.parametrize("overlap", [False, True], ids=["disjoint", "overlapping"])
@pytest.mark.parametrize("seed", [0])
def test_cpp_scatter_writes_what_the_parallel_scatter_writes_without_triton(
    seed, overlap, monkeypatch
):
    """cpp_scatter: an order-free pack takes the native serial scatter instead of the Triton parallel one."""
    from triton.runtime import jit

    parallel = _random_pack_run(True, seed, overlap)
    launches = []
    run = jit.JITFunction.run

    def counted(fn, *args, **kwargs):
        launches.append(fn)
        return run(fn, *args, **kwargs)

    monkeypatch.setattr(jit.JITFunction, "run", counted)
    native = _random_pack_run(True, seed, overlap, cpp=True)
    monkeypatch.undo()
    for a, b in zip(parallel, native):
        assert torch.equal(a, b)
    assert launches == []


def test_parallel_scatter_only_for_order_free_packs():
    assert step_inputs._parallel_ok([(0, 0, 8), (8, 0, 8)], [])
    assert not step_inputs._parallel_ok([(0, 0, 8), (4, 0, 8)], [])
    # A device copy may read a host copy's destination (the launches run in order) ...
    assert step_inputs._parallel_ok([(0, 0, 8)], [(100, 0, 8)])
    # ... but not another device copy's destination, and device destinations must be disjoint.
    assert not step_inputs._parallel_ok([], [(100, 0, 8), (200, 100, 8)])
    assert not step_inputs._parallel_ok([], [(100, 0, 8), (104, 300, 8)])


def test_parallel_scatter_is_off_by_default():
    assert not StepInputPack(_device()).parallel_scatter


def _graph_case(early=False, epoch=False):
    """A pack with the in-graph prologue and a graph that starts with it and then reads the destinations."""
    pack = StepInputPack(
        _device(), parallel_scatter=True, in_graph=True, early_copy=early, step_epoch=epoch
    )
    a, b, c = _zeros(16), _zeros(16), _zeros(16)
    out = _zeros(48)
    graph = torch.cuda.CUDAGraph()
    with step_inputs.active(pack):
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            assert step_inputs.capture_prologue() is pack
            out.copy_(torch.cat([a, b, c]))
    return pack, graph, (a, b, c), out


def _step(pack, graph, dsts, values, overlap=False, flush=True):
    a, b, c = dsts
    with step_inputs.active(pack):
        step_inputs.begin()
        step_inputs.copy_(a, _host(values[0]))
        step_inputs.copy_(b, _host(values[1]))
        if overlap:
            step_inputs.copy_(a[:4], _host([-1, -2, -3, -4]))
        step_inputs.copy_(c, a)  # a device copy reading a host copy's destination
        if flush:
            step_inputs.flush(in_graph=True)
        else:
            step_inputs.discard()
            step_inputs.flush(in_graph=True)
    graph.replay()
    pack.on_graph_replay()


def test_in_graph_pack_is_issued_by_the_replay():
    pack, graph, dsts, out = _graph_case()
    for step in range(5):
        va = [step * 100 + i for i in range(16)]
        vb = [step * 1000 - i for i in range(16)]
        _step(pack, graph, dsts, (va, vb))
        torch.cuda.synchronize()
        assert out.tolist() == va + vb + va, step
        # Nothing was issued outside the graph: the window carried the copies.
        assert int(pack.ghost[:8].view(torch.int64)[0]) == 2


def test_in_graph_pack_not_order_free_is_issued_eagerly():
    pack, graph, dsts, out = _graph_case()
    va = list(range(16))
    vb = list(range(100, 116))
    _step(pack, graph, dsts, (va, vb), overlap=True)
    torch.cuda.synchronize()
    expect_a = [-1, -2, -3, -4] + va[4:]
    assert out.tolist() == expect_a + vb + expect_a
    # The window was zeroed, so the prologue wrote nothing over the eager result.
    assert not pack.ghost[:16].any()


def test_in_graph_replay_without_a_pack_reapplies_nothing():
    pack, graph, dsts, out = _graph_case()
    _step(pack, graph, dsts, (list(range(16)), list(range(16))))
    torch.cuda.synchronize()
    dsts[0].fill_(7)
    _step(pack, graph, dsts, ([0] * 16, [0] * 16), flush=False)
    torch.cuda.synchronize()
    assert dsts[0].tolist() == [7] * 16


@pytest.mark.parametrize("early", [False, True], ids=["prologue_copy", "early_copy"])
def test_in_graph_pack_lands_every_step(early):
    pack, graph, dsts, out = _graph_case(early)
    assert pack.early_copy is early
    for step in range(6):
        va = [step * 100 + i for i in range(16)]
        vb = [step * 1000 - i for i in range(16)]
        _step(pack, graph, dsts, (va, vb), overlap=step % 2 == 1)
        torch.cuda.synchronize()
        head = [-1, -2, -3, -4] if step % 2 == 1 else []
        expect_a = head + va[len(head) :]
        assert out.tolist() == expect_a + vb + expect_a, step


def _history_run(pack, graph, dsts, out, steps, before_replay=None, before_upload=None):
    """Steps back to back without host syncs; each replay's output is copied to a history row behind it (same
    stream), so a later upload that overwrote the window too early shows up as the wrong step's values."""
    hist = _zeros(steps, out.numel())
    expect = []
    for step in range(steps):
        va = [step * 100 + i for i in range(16)]
        vb = [step * 1000 - i for i in range(16)]
        expect.append(va + vb + va)
        a, b, c = dsts
        with step_inputs.active(pack):
            step_inputs.begin()
            step_inputs.copy_(a, _host(va))
            step_inputs.copy_(b, _host(vb))
            step_inputs.copy_(c, a)
            if before_upload is not None:
                before_upload(step)
            step_inputs.flush(in_graph=True)
        if before_replay is not None:
            before_replay(step)
        graph.replay()
        hist[step].copy_(out)
    torch.cuda.synchronize()
    return hist.tolist(), expect


def test_early_copy_waits_for_the_previous_prologue_before_overwriting_the_window():
    """A slow GPU: the replay of step N (and its prologue) is held back behind a long kernel while the host already
    uploads step N+1; that upload must wait for step N's prologue to consume the window."""
    pack, graph, dsts, out = _graph_case(early=True)
    hist, expect = _history_run(
        pack, graph, dsts, out, 4, before_replay=lambda step: torch.cuda._sleep(_SLEEP_CYCLES // 4)
    )
    assert hist == expect


def test_early_copy_prologue_waits_for_a_slow_upload():
    """A slow copy stream: each step's upload is held back behind a long kernel on the copy stream; the prologue must
    wait for it (staged_ready), and the next host fill must wait for the upload to have read the window."""
    pack, graph, dsts, out = _graph_case(early=True)

    def slow_copy(step):
        with torch.cuda.stream(pack.copy_stream):
            torch.cuda._sleep(_SLEEP_CYCLES // 4)

    hist, expect = _history_run(pack, graph, dsts, out, 4, before_upload=slow_copy)
    assert hist == expect


def test_early_copy_with_a_slow_host():
    """A slow host: the GPU idles between steps (the window lands long before the replay)."""
    import time

    pack, graph, dsts, out = _graph_case(early=True)
    hist, expect = _history_run(
        pack, graph, dsts, out, 3, before_replay=lambda step: time.sleep(0.05)
    )
    assert hist == expect


@pytest.mark.parametrize("early", [False, True], ids=["prologue_copy", "early_copy"])
def test_in_graph_replay_after_quiesce_reapplies_nothing(early):
    pack, graph, dsts, out = _graph_case(early)
    _step(pack, graph, dsts, (list(range(16)), list(range(16))))
    torch.cuda.synchronize()
    dsts[0].fill_(7)
    pack.quiesce_graph_window()
    graph.replay()
    torch.cuda.synchronize()
    assert dsts[0].tolist() == [7] * 16


def test_early_copy_needs_in_graph():
    assert not StepInputPack(_device(), parallel_scatter=True, early_copy=True).early_copy


def test_prologue_op_needs_early_copy_and_is_off_by_default():
    def op(window, epoch, max_desc):
        raise AssertionError("not called")

    assert StepInputPack(_device(), parallel_scatter=True, early_copy=True).prologue_op is None
    assert (
        StepInputPack(_device(), parallel_scatter=True, in_graph=True, prologue_op=op).prologue_op
        is None
    )


def test_in_graph_needs_parallel_scatter_and_is_off_by_default():
    assert not StepInputPack(_device()).in_graph
    assert not StepInputPack(_device(), in_graph=True).in_graph


def test_in_graph_replay_outside_the_pack_context_reapplies_nothing():
    pack, graph, dsts, out = _graph_case()
    _step(pack, graph, dsts, (list(range(16)), list(range(16))))
    torch.cuda.synchronize()
    dsts[0].fill_(7)
    # What the graph runner does for a replay outside the pack's context.
    assert not step_inputs.is_active(pack)
    pack.quiesce_graph_window()
    graph.replay()
    torch.cuda.synchronize()
    assert dsts[0].tolist() == [7] * 16


def test_step_epoch_is_off_by_default_and_needs_in_graph():
    assert StepInputPack(_device(), parallel_scatter=True, in_graph=True).epoch is None
    assert StepInputPack(_device(), parallel_scatter=True, step_epoch=True).epoch is None
    with step_inputs.active(StepInputPack(_device(), parallel_scatter=True, in_graph=True)):
        assert step_inputs.step_epoch() is None
    assert step_inputs.step_epoch() is None


@pytest.mark.parametrize("early", [False, True], ids=["prologue_copy", "early_copy"])
def test_step_epoch_advances_once_per_replay_and_never_resets(early):
    pack, graph, dsts, out = _graph_case(early, epoch=True)
    with step_inputs.active(pack):
        assert step_inputs.step_epoch() is pack.epoch
    torch.cuda.synchronize()
    start = int(pack.epoch.item())  # the warm-up compile launched the prologue once
    assert start == 1
    for step in range(5):
        va = [step * 100 + i for i in range(16)]
        vb = [step * 1000 - i for i in range(16)]
        # A replay with a new pack, one with an eagerly issued pack, and one with nothing to scatter.
        _step(pack, graph, dsts, (va, vb), overlap=step == 2, flush=step != 3)
        torch.cuda.synchronize()
        assert int(pack.epoch.item()) == start + step + 1, step
    # The copies are unchanged by the epoch.
    _step(pack, graph, dsts, (list(range(16)), list(range(16, 32))))
    torch.cuda.synchronize()
    assert out.tolist() == list(range(16)) + list(range(16, 32)) + list(range(16))
    assert int(pack.epoch.item()) == start + 6


def test_step_epoch_is_ordered_before_the_graph_body():
    """A kernel after the prologue in the same graph reads the bumped epoch of its own replay."""
    pack = StepInputPack(_device(), parallel_scatter=True, in_graph=True, step_epoch=True)
    seen = torch.zeros(4, dtype=torch.int64, device="cuda")
    slot = torch.zeros(1, dtype=torch.int64, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with step_inputs.active(pack):
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            step_inputs.capture_prologue()
            seen.index_copy_(0, slot, pack.epoch)
            slot.add_(1)
    torch.cuda.synchronize()
    start = int(pack.epoch.item())
    for _ in range(4):
        with step_inputs.active(pack):
            pack.quiesce_graph_window()
        graph.replay()
    torch.cuda.synchronize()
    assert seen.tolist() == [start + 1, start + 2, start + 3, start + 4]


def test_eager_flush_does_not_advance_the_step_epoch():
    pack = StepInputPack(_device(), parallel_scatter=True, in_graph=True, step_epoch=True)
    torch.cuda.synchronize()
    start = int(pack.epoch.item())
    dst = _zeros(4)
    with step_inputs.active(pack):
        step_inputs.begin()
        step_inputs.copy_(dst, _host([1, 2, 3, 4]))
        step_inputs.flush()
    torch.cuda.synchronize()
    assert dst.tolist() == [1, 2, 3, 4]
    assert int(pack.epoch.item()) == start


@pytest.mark.parametrize("early", [False, True])
def test_graph_window_keeps_temporary_device_sources_until_replay(early):
    pack, graph, (a, b, c), out = _graph_case(early)
    source = torch.arange(16, device="cuda", dtype=a.dtype)
    source_ref = weakref.ref(source)
    with step_inputs.active(pack):
        step_inputs.begin()
        step_inputs.copy_(a, source)
        del source
        step_inputs.flush(in_graph=True)
    assert source_ref() is not None
    overwrite = torch.full((16,), -7, device="cuda", dtype=a.dtype)
    graph.replay()
    pack.on_graph_replay()
    torch.cuda.synchronize()
    assert out[:16].tolist() == list(range(16))
    assert overwrite.eq(-7).all()
    assert source_ref() is None


@pytest.mark.parametrize("early", [False, True])
def test_replay_with_a_different_pack_issues_its_copies_eagerly(early):
    captured, graph, (a, b, c), out = _graph_case(early)
    _step(captured, graph, (a, b, c), (list(range(16)), list(range(16))))
    active = StepInputPack(_device(), parallel_scatter=True, in_graph=True, early_copy=early)
    key = KeyType(batch_size=16, draft_len=0)
    metadata = object()
    runner = object.__new__(CUDAGraphRunner)
    runner.graph_metadata = {key: {"attn_metadata": metadata, "spec_metadata": None}}
    runner.shared_static_tensors = {"input_ids": a, "position_ids": b.view(1, 16)}
    runner.config = SimpleNamespace(use_mrope=False, stage_decode_inputs=False)
    runner._check_strict_buffer_stability = lambda meta: None
    runner._get_num_tokens_for_key = lambda key: 16
    runner._step_input_prologue_keys = {key: captured}
    runner._prologue_copiers = {}
    runner._pre_replay_hooks = []
    runner._post_replay_hooks = []
    runner._hostfunc_graph_keys = set()
    runner.graphs = {key: graph}
    runner.graph_outputs = {key: out}
    inputs = {
        "attn_metadata": metadata,
        "input_ids": torch.full_like(a, 77),
        "position_ids": torch.full_like(b.view(1, 16), 88),
    }
    with step_inputs.active(active):
        step_inputs.begin()
        runner.replay(key, inputs)
    torch.cuda.synchronize()
    assert out[:16].tolist() == [77] * 16
    assert out[16:32].tolist() == [88] * 16

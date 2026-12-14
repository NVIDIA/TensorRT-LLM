# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _torch.moe.features.adaptive_eplb import adaptive_eplb_reference as reference

from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import calibrate
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import AdaptiveMoeLoadBalancer
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.policy import (
    ExpertStatistics,
    RouteTables,
    build_route_tables,
    check_route_row,
    statistics_buffers,
)
from tensorrt_llm.llmapi.llm_args import MoeAdaptiveLoadBalancerConfig

TOP_K = 6
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
# fp4_quantize.into, which the fused (route and quantize) cases compare with, needs SM100 or newer.
needs_fp4_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="needs an SM100 or newer GPU (FP4 quantization)",
)


def _random_layout(rng: random.Random, num_experts: int, num_slots: int, ep_size: int) -> list:
    per_rank, local = num_experts // ep_size, num_slots // ep_size
    layout = [-1] * num_slots
    for expert in range(num_experts):
        layout[(expert // per_rank) * local + expert % per_rank] = expert
    for slot in range(num_slots):
        if layout[slot] < 0 and rng.random() < 0.8:
            layout[slot] = rng.randrange(num_experts)
    return layout


def _random_ids(rng: random.Random, rows: int, num_experts: int, hot: list, wide: bool) -> list:
    ids = [
        rng.choice(hot) if hot and rng.random() < 0.4 else rng.randrange(num_experts)
        for _ in range(rows * TOP_K)
    ]
    bad = (-1, num_experts, num_experts + 7, -100) + (((1 << 32) + 5, -(1 << 40)) if wide else ())
    for i in rng.sample(range(len(ids)), max(1, len(ids) // 100)):
        ids[i] = rng.choice(bad)
    return ids


def _dsv4_case(seed: int) -> tuple:
    rng = random.Random(seed)
    layout = _random_layout(rng, 384, 512, 32)
    shares = [rng.random() if rng.random() > 0.1 else 0.0 for _ in range(512)]
    hot = sorted({e for e in layout if e >= 0 and layout.count(e) > 1})
    ids = [rng.choice(hot) if rng.random() < 0.4 else rng.randrange(384) for _ in range(1800)]
    for i in rng.sample(range(len(ids)), 18):
        ids[i] = rng.choice((-1, 384, 384 + 7))
    return layout, shares, ids


def _tables(counts, starts, slots, cumulative_shares) -> list:
    packed = RouteTables(list(counts), list(starts), list(slots), list(cumulative_shares)).packed()
    table = torch.tensor(packed, dtype=torch.int32, device="cuda")
    return list(table.split([len(counts), len(counts), len(slots), len(slots)]))


def _route(ids, tables, ep_rank, slot_dtype):
    out = torch.empty_like(ids, dtype=slot_dtype)
    torch.ops.trtllm.adaptive_eplb_route_into(ids, *tables, ep_rank, out)
    return out


def _stats(num_experts: int) -> ExpertStatistics:
    on = torch.ones(1, dtype=torch.int32, device="cuda")
    return ExpertStatistics.of(statistics_buffers(1, num_experts, "cuda"), 0, on)


@pytest.mark.cpu_only
def test_build_route_tables():
    layout, m32 = [0, 1, 0, 0, 2, 2], (1 << 32) - 1
    tables = build_route_tables(layout, [-1.0, 7.0, 0.0, 0.0, 0.0, 0.0], 3, 6)
    assert tables[:3] == ([3, 1, 2], [0, 3, 4], [0, 2, 3, 1, 4, 5])
    assert tables.cumulative_shares == [round(2**32 / 3), round(2**33 / 3), m32, m32, 1 << 31, m32]
    skew = build_route_tables(layout, [0.5, 1.0, 0.0, 0.5, 2.0, 2.0], 3, 6)
    assert skew.cumulative_shares == [1 << 31, 1 << 31, m32, m32, 1 << 31, m32]
    layout = [0, 1, 2, 0, 1, 3]
    tables = build_route_tables(layout, None, 4, 6)
    assert tables.counts == [2, 2, 1, 1] and tables.slots == [0, 3, 1, 4, 2, 5]
    assert tables.cumulative_shares == [1 << 31, m32, 1 << 31, m32, m32, m32]
    shares = [0.75, 0.5, 1.0, 0.25, 0.5, 1.0]
    assert build_route_tables(layout, shares, 4, 6).cumulative_shares[0] == 3 << 30
    with pytest.raises(ValueError, match="no copy"):
        build_route_tables([0, 1, 2, 0, 1, 2], None, 4, 6)
    # A layout one slot shorter than the slots leaves a table entry without its slot: the routers would drop
    # picks, so the table every launch reads is refused where it is built.
    with pytest.raises(ValueError, match="route table row"):
        build_route_tables([0, 1, 2, 3, 2], None, 4, 6)


@pytest.mark.cpu_only
def test_check_route_row_judges_every_row_as_the_kernels_validator():
    """build_route_tables' check gives the kernels' validator's verdict and message on random tables,
    each mutated in one entry, random rows and rows of the wrong length."""
    pytest.importorskip("cutlass")
    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.communication.nvlink_domain import (
        adaptive_route,
    )

    def verdict(check, row, experts, slots):
        try:
            check(row, experts, slots)
        except ValueError as error:
            return str(error)

    kernels_check = adaptive_route.validate_adaptive_route_table
    rng, accepted = random.Random(0), []
    for _ in range(400):
        experts, ep_size = rng.choice([(4, 1), (8, 2), (16, 4)])
        slots = experts + ep_size * rng.randrange(3)
        shares = [rng.random() for _ in range(slots)]
        layout = _random_layout(rng, experts, slots, ep_size)
        row = build_route_tables(layout, shares, experts, slots).packed()
        rows = [row, [rng.randrange(-2, slots + 2) for _ in row], row[:-1], row + [0]]
        for i in rng.sample(range(len(row)), 8):
            values = [-1, 0, 1, slots - 1, slots, row[i] - 1, row[i] + 1, -(1 << 31)]
            rows.append(row[:i] + [rng.choice(values)] + row[i + 1 :])
        for candidate in rows:
            ours = verdict(check_route_row, candidate, experts, slots)
            assert ours == verdict(kernels_check, candidate, experts, slots)
            accepted.append(ours is None)
    assert 400 < sum(accepted) < len(accepted) - 1600


@needs_gpu
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
# (384, 576, 64) and (576, 768, 48): tables longer than the kernel's first read of 512 entries.
# The last one has every expert once (no replicas, no shares).
@pytest.mark.parametrize(
    "geometry",
    [
        (384, 512, 32, True),
        (64, 96, 8, True),
        (384, 576, 64, True),
        (576, 768, 48, True),
        (384, 512, 32, False),
    ],
)
def test_route_op_matches_the_reference(id_dtype, slot_dtype, geometry):
    num_experts, num_slots, ep_size, replicas = geometry
    rng = random.Random(num_experts)
    if replicas:
        layout = _random_layout(rng, num_experts, num_slots, ep_size)
        shares = [rng.random() if rng.random() > 0.1 else 0.0 for _ in range(num_slots)]
    else:
        layout = [e if e < num_experts else -1 for e in rng.sample(range(num_slots), num_slots)]
        shares = None
    tables = build_route_tables(layout, shares, num_experts, num_slots)
    device_tables = _tables(*tables)
    hot = [e for e in range(num_experts) if tables.counts[e] > 1]
    for rows in (1, 8, 171, 300, 1100):
        ep_rank = rng.randrange(ep_size)
        ids = _random_ids(rng, rows, num_experts, hot, id_dtype == torch.int64)
        ids_device = torch.tensor(ids, dtype=id_dtype, device="cuda").view(rows, TOP_K)
        got = _route(ids_device, device_tables, ep_rank, slot_dtype)
        assert got.dtype == slot_dtype and tuple(got.shape) == (rows, TOP_K)
        routed = got.view(-1).tolist()
        assert routed == reference.route(ids, *tables, ep_rank)
        # A slot that holds the element's expert, or the sentinel slot.
        for expert, slot in zip(ids, routed):
            assert slot == num_slots or layout[slot] == expert
            assert (slot == num_slots) == (not 0 <= expert < num_experts)


@needs_gpu
def test_route_op_on_unroutable_tables():
    rng = random.Random(11)
    num_experts, num_slots = 384, 512
    counts, starts, slots, _ = build_route_tables(
        _random_layout(rng, num_experts, num_slots, 32), None, num_experts, num_slots
    )
    for expert in rng.sample(range(num_experts), 24):
        kind = rng.randrange(4)
        if kind == 0:
            counts[expert] = 0
        elif kind == 1:
            counts[expert] = -2
        elif kind == 2:
            starts[expert], counts[expert] = num_slots - 1, 3
        else:
            starts[expert] = -4
    cumulative_shares = [rng.randrange(1 << 32) for _ in range(num_slots)]  # not monotone
    device_tables = _tables(counts, starts, slots, cumulative_shares)
    hot = [e for e in range(num_experts) if counts[e] > 1]
    for ep_rank in (0, 13, 31):
        ids = _random_ids(rng, 400, num_experts, hot, True)
        ids_device = torch.tensor(ids, dtype=torch.int64, device="cuda").view(-1, TOP_K)
        got = _route(ids_device, device_tables, ep_rank, torch.int32)
        routed = got.view(-1).tolist()
        assert routed == reference.route(ids, counts, starts, slots, cumulative_shares, ep_rank)
        for expert, slot in zip(ids, routed):
            if 0 <= expert < num_experts and not (
                counts[expert] > 0 and 0 <= starts[expert] <= num_slots - counts[expert]
            ):
                assert slot == num_slots


def _full_share_case(share_of_replica: float) -> tuple[RouteTables, list[int]]:
    """Expert 250 of 256 with two copies (slots 250 and 256), the replica's share
    ``share_of_replica``; on EP rank 4 its 104 picks in split block 1 put ordinal 46 at the
    point 2^32 - 1. Block 0 holds 1024 picks of expert 0 (one copy). -> tables, ids."""
    layout = list(range(256)) + [250]
    shares = [1.0] * 256 + [share_of_replica]
    shares[250] = 1.0 - share_of_replica
    tables = build_route_tables(layout, shares, 256, 257)
    return tables, [0] * reference.SPLIT_BLOCK + [250] * 104


def _point(expert, block, ep_rank, ordinal, picks) -> int:
    step = (1 << 32) // picks
    point = expert * reference.EXPERT_MULTIPLIER + block * reference.BLOCK_MULTIPLIER
    return (point + ep_rank * reference.RANK_MULTIPLIER + ordinal * step) & reference.UINT32_MAX


@pytest.mark.cpu_only
def test_the_reference_keeps_the_largest_point_on_a_full_share_copy():
    """A bound of 2^32 - 1 (a copy whose range reaches 2^32) ends the search: the point 2^32 - 1
    stays on that copy instead of moving to a copy of share 0; a smaller bound still advances."""
    assert _point(250, 1, 4, 46, 104) == reference.UINT32_MAX
    tables, ids = _full_share_case(0.0)
    assert tables.cumulative_shares[tables.starts[250]] == reference.UINT32_MAX
    routed = reference.route(ids, *tables, 4)
    assert routed[reference.SPLIT_BLOCK :] == [250] * 104
    # Control: an even split advances past its bound for about half the picks.
    tables, ids = _full_share_case(0.5)
    routed = reference.route(ids, *tables, 4)[reference.SPLIT_BLOCK :]
    assert sorted(set(routed)) == [250, 256] and abs(routed.count(256) - 52) <= 1


@pytest.mark.cpu_only
def test_the_reference_routes_an_entry_outside_the_slots_to_the_sentinel():
    counts, starts, slots, shares = build_route_tables([0, 1, 2, 3, 1], None, 4, 5)
    for bad in (5, 7, -3):
        broken = list(slots)
        broken[starts[1]] = bad  # a replicated expert's first copy
        broken[starts[2]] = bad  # an expert with one copy
        routed = reference.route([1] * 64 + [2, 2, 0], counts, starts, broken, shares, 0)
        assert routed[-3:] == [5, 5, 0] and set(routed[:64]) <= {5, slots[starts[1] + 1]}


@needs_gpu
def test_route_op_keeps_the_largest_point_on_a_full_share_copy():
    """All 104 picks of the full-share copy stay on it, in the kernel as in the CuTe router; an
    even split is the control."""
    tables, ids = _full_share_case(0.0)
    ids_device = torch.tensor(ids, dtype=torch.int32, device="cuda").view(-1, TOP_K)
    routed = _route(ids_device, _tables(*tables), 4, torch.int32).view(-1).tolist()
    assert routed[reference.SPLIT_BLOCK :] == [250] * 104
    assert routed == reference.route(ids, *tables, 4)
    tables, ids = _full_share_case(0.5)
    routed = _route(ids_device, _tables(*tables), 4, torch.int32).view(-1).tolist()
    assert routed == reference.route(ids, *tables, 4) and 256 in routed


@needs_gpu
@pytest.mark.parametrize("bad", [5, 7, -3])
def test_route_op_routes_an_entry_outside_the_slots_to_the_sentinel(bad):
    """Both selectors (with and without replicated experts) return the sentinel numSlots for a
    table entry whose slot is outside [0, numSlots)."""
    for layout in ([0, 1, 2, 3, 1], [3, 0, 2, 1, 4]):  # with a replica, then experts 0-4 once
        experts = len(set(layout))
        counts, starts, slots, shares = build_route_tables(layout, None, experts, 5)
        broken = list(slots)
        broken[starts[1]] = bad
        ids = [1] * 66 + [2] * 6
        device_ids = torch.tensor(ids, dtype=torch.int32, device="cuda").view(-1, TOP_K)
        tables = _tables(counts, starts, broken, shares)
        routed = _route(device_ids, tables, 0, torch.int32).view(-1).tolist()
        assert routed == reference.route(ids, counts, starts, broken, shares, 0)
        assert 5 in routed and all(0 <= slot <= 5 for slot in routed)


@needs_gpu
def test_the_ops_refuse_ids_without_picks_and_take_an_empty_batch():
    tables = _tables(*build_route_tables([0, 1, 2, 3], None, 4, 4))
    stats = _stats(4)
    for rows in (4, 0):
        ids = torch.zeros(rows, 0, dtype=torch.int32, device="cuda")
        with pytest.raises(RuntimeError, match="top_k > 0"):
            torch.ops.trtllm.adaptive_eplb_route_into(ids, *tables, 0, torch.empty_like(ids))
        with pytest.raises(RuntimeError, match="top_k > 0"):
            torch.ops.trtllm.adaptive_eplb_record(ids, *stats, True)
    empty = torch.zeros(0, TOP_K, dtype=torch.int32, device="cuda")
    torch.ops.trtllm.adaptive_eplb_route_into(empty, *tables, 0, torch.empty_like(empty))
    torch.ops.trtllm.adaptive_eplb_record(empty, *stats, True)
    torch.cuda.synchronize()
    assert int(stats.forwards.item()) == 1 and not stats.rows.any()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_the_ops_launch_on_the_device_of_their_ids():
    """With another device current, the route and the record run on the ids' device."""
    layout, shares, ids = _dsv4_case(3)
    tables = build_route_tables(layout, shares, 384, 512)
    with torch.cuda.device(1):
        packed = torch.tensor(tables.packed(), dtype=torch.int32, device="cuda")
        device_tables = list(packed.split([384, 384, 512, 512]))
        device_ids = torch.tensor(ids, dtype=torch.int32, device="cuda").view(-1, TOP_K)
        on = torch.ones(1, dtype=torch.int32, device="cuda")
        stats = ExpertStatistics.of(statistics_buffers(1, 384, "cuda"), 0, on)
    assert torch.cuda.current_device() == 0
    out = torch.empty_like(device_ids)
    torch.ops.trtllm.adaptive_eplb_route_into(device_ids, *device_tables, 3, out)
    torch.ops.trtllm.adaptive_eplb_record(device_ids, *stats, True)
    torch.cuda.synchronize(1)
    assert out.view(-1).tolist() == reference.route(ids, *tables, 3)
    want_rows, want_forwards = torch.zeros(384), torch.zeros(1, dtype=torch.int64)
    reference.record(device_ids.cpu(), want_rows, want_forwards, torch.ones(1, dtype=torch.int32))
    assert torch.equal(stats.rows.cpu(), want_rows)
    assert stats.forwards.cpu().tolist() == want_forwards.tolist() == [1]  # the first call's count


def _padded_split_case():
    """128 rows, of which a live-row word keeps the first 16 (1 of 8 requests); every row picks
    expert 2, which has two copies of share 1/2 (slots 2 and 16 of 17), once. -> tables, ids, word."""
    layout = list(range(16)) + [2]
    tables = build_route_tables(layout, None, 16, 17)
    ids = torch.tensor([[2, 3, 4, 5, 6, 7]] * 128, dtype=torch.int32)
    return tables, ids, torch.tensor([(8 << 16) | 1], dtype=torch.int32)


@pytest.mark.cpu_only
def test_the_reference_splits_the_live_picks_of_a_padded_bucket_by_their_shares():
    """Padding rows shift no live pick's ordinal: the 16 live picks of expert 2 split 8/8; the
    padding rows take -1."""
    tables, ids, word = _padded_split_case()
    out = torch.full_like(ids, 9)
    counts, starts, slots, shares = (torch.tensor(t, dtype=torch.int64) for t in tables)
    reference.route_into(ids, counts, starts, slots, shares, 3, out, live_row_word=word)
    live = out[:16, 0].tolist()
    assert sorted(set(live)) == [2, 16] and live.count(2) == 8
    assert (out[16:] == -1).all()


@pytest.mark.cpu_only
def test_the_reference_reads_flat_ids_as_one_row_as_the_ops_do():
    """The ops take the last dimension as top_k: flat ids are one row of picks, which a live-row word
    of 1 of 2 requests keeps whole (one row does not divide among 2 requests); ``[rows, top_k]``
    ids keep the first request's row."""
    word = torch.tensor([(2 << 16) | 1], dtype=torch.int32)
    on = torch.ones(1, dtype=torch.int32)
    for ids, want in (([0, 1, 2, 3], [1, 1, 1, 1]), ([[0, 1], [2, 3]], [1, 1, 0, 0])):
        rows, forwards = torch.zeros(4), torch.zeros(1, dtype=torch.int64)
        reference.record(
            torch.tensor(ids, dtype=torch.int32), rows, forwards, on, live_row_word=word
        )
        assert rows.tolist() == want and forwards.tolist() == [1], ids


@needs_gpu
@pytest.mark.parametrize("fused", [False, pytest.param(True, marks=needs_fp4_gpu)])
def test_route_op_splits_the_live_picks_of_a_padded_bucket_by_their_shares(fused):
    """16 live rows padded to 128, one pick of the replicated expert per row: the live picks split
    8/8 between its two copies (the padding rows used to take ordinals and leave 16/0)."""
    tables, ids, word = _padded_split_case()
    ids, word = ids.cuda(), word.cuda()
    weights = torch.rand(128, TOP_K, device="cuda")
    out = torch.full((128, TOP_K), 9, dtype=torch.int32, device="cuda")
    weights_out = torch.full((128, TOP_K), 5.0, device="cuda")
    x = torch.zeros(128, 7168, dtype=torch.bfloat16, device="cuda")
    fp4 = [x.new_empty(128, 7168 // d, dtype=torch.uint8) for d in (2, 16)]
    quantize = (x, torch.ones(1, device="cuda"), *fp4) if fused else ()
    torch.ops.trtllm.adaptive_eplb_route_into(
        ids,
        *_tables(*tables),
        3,
        out,
        weights,
        weights_out,
        None,
        None,
        None,
        True,
        word,
        *quantize,
    )
    live = out[:16, 0].tolist()
    assert sorted(set(live)) == [2, 16] and live.count(2) == 8
    assert (out[16:] == -1).all()
    # The live rows route as a launch of the live rows alone does.
    alone = _route(ids[:16].contiguous(), _tables(*tables), 3, torch.int32)
    assert torch.equal(out[:16], alone)


@needs_gpu
@pytest.mark.parametrize("fused", [False, pytest.param(True, marks=needs_fp4_gpu)])
def test_a_route_in_a_cuda_graph_follows_its_tables(fused):
    rng = random.Random(5)
    buffer = torch.zeros(2 * (384 + 512), dtype=torch.int32, device="cuda")

    def install(layout, shares):
        tables = build_route_tables(layout, shares, 384, 512)
        buffer.copy_(torch.tensor(tables.packed(), dtype=torch.int32))
        return tables

    install(_random_layout(rng, 384, 512, 32), None)
    ids = _random_ids(rng, 256, 384, [], False)
    ids_device = torch.tensor(ids, dtype=torch.int32, device="cuda").view(-1, TOP_K)
    out = torch.empty_like(ids_device, dtype=torch.int64)
    views = buffer.split([384, 384, 512, 512])
    x = torch.zeros(256, 7168, dtype=torch.bfloat16, device="cuda")
    scale = torch.ones(1, device="cuda")
    fp4 = [x.new_empty((256, 7168 // d), dtype=torch.uint8) for d in (2, 16, 2, 16)]
    args = (None, None, None, None, None, True, None, x, scale, *fp4[:2]) if fused else ()
    torch.ops.trtllm.adaptive_eplb_route_into(ids_device, *views, 3, out, *args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops.trtllm.adaptive_eplb_route_into(ids_device, *views, 3, out, *args)
    for _ in range(2):
        tables = install(_random_layout(rng, 384, 512, 32), [rng.random() for _ in range(512)])
        x.normal_()
        graph.replay()
        torch.cuda.synchronize()
        want = reference.route(
            ids, tables.counts, tables.starts, tables.slots, tables.cumulative_shares, 3
        )
        assert out.view(-1).tolist() == want
        if fused:
            torch.ops.trtllm.fp4_quantize.into(x, scale, *fp4[2:], False)
            assert torch.equal(fp4[0], fp4[2]) and torch.equal(fp4[1], fp4[3])


@needs_gpu
@pytest.mark.parametrize("num_experts", [384, 7, 1000])
def test_record_op_matches_torch(num_experts):
    rng = random.Random(num_experts)
    op, expected = _stats(num_experts), _stats(num_experts)
    for step in range(120):
        if step == 60:  # a new window
            for stats in (op, expected):
                stats.rows.zero_()
                stats.forwards.zero_()
        for stats in (op, expected):  # outside a window (flag clear) the op records nothing
            stats.enabled.fill_(int(step % 7 != 6))
        rows = rng.choice((0, 1, 8, 64, 171, 256, 4096 if step % 40 == 0 else 32))
        wide = step % 2 == 1
        first_call = step % 3 != 2  # every third call is a further chunk of the forward
        ids = _random_ids(rng, rows, num_experts, [], wide) if rows else []
        routes = torch.tensor(ids, dtype=torch.int64 if wide else torch.int32, device="cuda")
        routes = routes.view(rows, TOP_K)
        op.record(routes, first_call)
        reference.record(routes, *expected, first_call)
        assert torch.equal(op.rows.view(torch.int32), expected.rows.view(torch.int32))
        assert torch.equal(op.forwards, expected.forwards)


@needs_fp4_gpu
@pytest.mark.parametrize("rows,bucket", [(37, 64), (64, 64), (0, 16), (9000, 9216)])
def test_route_into_op_stages_the_routes_and_records(rows, bucket):
    """Standalone and fused routes stage, count and quantize the same inputs bit for bit."""
    layout, shares, _ = _dsv4_case(1)
    tables = build_route_tables(layout, shares, 384, 512)
    device_tables = _tables(*tables)
    rng = random.Random(rows)
    hot = [e for e in range(384) if tables.counts[e] > 1]
    ids = _random_ids(rng, rows, 384, hot, False) if rows else []
    ids = torch.tensor(ids, dtype=torch.int32, device="cuda").view(rows, TOP_K)
    weights = torch.rand(rows, TOP_K, device="cuda")
    stats, expected = _stats(384), _stats(384)
    x = torch.randn(rows, 7168, device="cuda").bfloat16()
    scale = torch.tensor([99.0], device="cuda")
    fp4 = [x.new_full((rows, 7168 // d), 255, dtype=torch.uint8) for d in (2, 16, 2, 16)]
    for quantize in ((), (x, scale, *fp4[:2])):  # the route alone, then with x in the same launch
        out = torch.full((bucket, TOP_K), 7, dtype=torch.int64, device="cuda")
        weights_out = torch.full((bucket, TOP_K + 2), 5.0, device="cuda")
        torch.ops.trtllm.adaptive_eplb_route_into(
            ids, *device_tables, 3, out, weights, weights_out, *stats, True, None, *quantize
        )
        assert out[:rows].tolist() == _route(ids, device_tables, 3, torch.int64).tolist()
        assert (out[rows:] == -1).all() and torch.equal(weights_out[:rows, :TOP_K], weights)
        assert (weights_out[rows:, :TOP_K] == 0).all() and (weights_out[:, TOP_K:] == 5).all()
        reference.record(ids, *expected)
        assert torch.equal(stats.forwards, expected.forwards)
        assert torch.equal(stats.rows.view(torch.int32), expected.rows.view(torch.int32))
    torch.ops.trtllm.fp4_quantize.into(x, scale, *fp4[2:], False)
    assert torch.equal(fp4[0], fp4[2]) and torch.equal(fp4[1], fp4[3])
    # Without weights the buffer holds exactly the ids' elements (a bucket needs the weights).
    plain = torch.empty(rows, TOP_K, dtype=torch.int32, device="cuda")
    torch.ops.trtllm.adaptive_eplb_route_into(ids, *device_tables, 3, plain)
    assert plain.tolist() == _route(ids, device_tables, 3, torch.int32).tolist()
    if rows < bucket:
        with pytest.raises(RuntimeError, match="exactly"):
            torch.ops.trtllm.adaptive_eplb_route_into(ids, *device_tables, 3, out)


@needs_gpu
@pytest.mark.parametrize("num_experts", [383, 385])
def test_route_into_op_rejects_statistics_of_another_expert_count(num_experts):
    layout, shares, _ = _dsv4_case(1)
    device_tables = _tables(*build_route_tables(layout, shares, 384, 512))
    ids = torch.zeros(8, TOP_K, dtype=torch.int32, device="cuda")
    out = torch.empty(8, TOP_K, dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError, match="one entry per expert"):
        torch.ops.trtllm.adaptive_eplb_route_into(
            ids, *device_tables, 3, out, None, None, *_stats(num_experts), True
        )


@needs_gpu
def test_live_timer_fixed_routes_when_backend_stages_nothing():
    """A bucket whose inputs are read in place returns no route staging; LiveTimer.fixed still
    routes home designs into contiguous buffers under inference mode."""
    seen = []

    def time_decode_steps(tokens, steps, *, warmup, iters, agree=None, probes=None):
        for _ in probes or ():  # every probe's host part staged on this one rank
            agree(None)
        with torch.inference_mode():
            for step in steps:
                ids = step()
                assert ids.shape == (tokens, TOP_K) and ids.is_contiguous()
                seen.append(ids.clone())
        return [1.0] * len(steps), 1.0

    backend = SimpleNamespace(
        slot_id_dtype=torch.int32,
        route_staging=lambda *_: None,
        max_sm_clock_mhz=lambda: 1000,
        prepare_time_decode_steps=lambda tokens, mhz: (
            lambda steps, **kw: time_decode_steps(tokens, steps, **kw)
        ),
    )
    settings = calibrate.Settings(
        designs=4, fixed_designs=2, reps=1, warmup=0, iters=1, holdout_z=3.0
    )
    timer = calibrate.LiveTimer(
        backend, rank=0, num_experts=384, settings=settings, gather=lambda v: [v]
    )
    rng = np.random.default_rng(7)
    homes = SimpleNamespace(ep=32, M=12, T=32, K=TOP_K, tile=256)
    own = calibrate.make_designs(homes, 2, rng)
    padded = np.concatenate([own, np.zeros((*own.shape[:2], 4), int)], 2)
    y = timer.fixed(32, TOP_K, padded)
    assert y.shape == (1, 2, len(calibrate.FIXED_PARTS)) and np.isfinite(y).all()
    assert len(seen) == 2 * len(calibrate.FIXED_PARTS)
    # The slot ids each step hands the launch: the layer step returns the design's forced routes, and
    # the route through the home tables gives the same home slots back. The timer runs the steps in
    # its shuffled order (rep 0, 32 tokens).
    order = np.random.default_rng([0, 32]).permutation(len(seen))
    by_step = {int(step): ids.cpu().long() for step, ids in zip(order, seen)}
    parts = len(calibrate.FIXED_PARTS)
    for design, x in enumerate(padded):
        want = torch.from_numpy(calibrate.forced_routes(x, 0, TOP_K)).long()
        assert want.any()
        assert torch.equal(by_step[parts * design], want)
        assert torch.equal(by_step[parts * design + 1], want)


# ------ Padding rows under a live-row word (was test_adaptive_eplb_live_rows.py) ------------------


def _stage_routes(ids, weights, bucket, word):
    """What the MegaMoE staging holds after trtllm::megamoe_stage_routes of these routes."""
    idx = torch.full((bucket, TOP_K), 7, dtype=ids.dtype, device=ids.device)
    out = torch.full((bucket, TOP_K), 5.0, device=ids.device)
    torch.ops.trtllm.megamoe_stage_routes(ids, weights, idx, out, word)
    return idx, out


def _dropped(routes, count):
    """Dispatch and top-k reduce drop slots outside the unsigned range [0, count)."""
    return (routes < 0) | (routes >= count)


@needs_gpu
@pytest.mark.parametrize(
    "real,requests",
    # 32 rows: R of 8 requests keep 4 R rows; no request or 7 requests (not dividing 32) keep 0 or 32.
    [(8, 8), (5, 8), (0, 8), (0, 0), (3, 7)],
)
@pytest.mark.parametrize("fused", [False, pytest.param(True, marks=needs_fp4_gpu)])
def test_the_route_drops_the_padding_rows_as_the_megamoe_staging_does(real, requests, fused):
    """Under a live-row word the statistics count only the live rows, the live rows route as a
    launch of the live rows alone, and the separate and fused routes stage and count the same rows
    bit for bit."""
    layout, shares, ids = _dsv4_case(2)
    tables = _tables(*build_route_tables(layout, shares, 384, 512))
    ids = torch.tensor(ids[: 32 * TOP_K], dtype=torch.int32, device="cuda").view(32, TOP_K)
    weights = torch.rand(32, TOP_K, device="cuda")
    word = torch.tensor([(requests << 16) | real], dtype=torch.int32, device="cuda")
    slots = torch.full((48, TOP_K), 9, dtype=torch.int32, device="cuda")
    slot_weights = torch.full((48, TOP_K), 3.0, device="cuda")
    routed, recorded, expected = _stats(384), _stats(384), _stats(384)
    x = torch.zeros(32, 7168, dtype=torch.bfloat16, device="cuda")
    quantize = (
        (
            x,
            torch.ones(1, device="cuda"),
            x.new_empty(32, 3584, dtype=torch.uint8),
            x.new_empty(32, 448, dtype=torch.uint8),
        )
        if fused
        else ()
    )
    torch.ops.trtllm.adaptive_eplb_route_into(
        ids, *tables, 3, slots, weights, slot_weights, *routed, True, word, *quantize
    )
    live = reference._live(ids, word)
    plain = torch.zeros_like(ids)
    torch.ops.trtllm.adaptive_eplb_route_into(ids[:live].contiguous(), *tables, 3, plain[:live])
    on_slots, on_weights = _stage_routes(plain, weights, 48, word)
    off_experts, off_weights = _stage_routes(ids, weights, 48, word)
    bits = slot_weights.view(torch.int32)
    assert torch.equal(slots, on_slots) and torch.equal(bits, on_weights.view(torch.int32))
    assert torch.equal(_dropped(slots, 512), _dropped(off_experts, 384))
    assert torch.equal(bits, off_weights.view(torch.int32))
    torch.ops.trtllm.adaptive_eplb_record(ids, *recorded, True, word)
    reference.record(ids.cpu(), *expected, True, word.cpu())
    for stats in (routed, recorded):
        assert torch.equal(stats.rows.view(torch.int32), expected.rows.view(torch.int32))
        assert torch.equal(stats.forwards, expected.forwards)


# ------ Mixed steps on the GPU (was test_adaptive_eplb_mixed_step_gpu.py) -------------------------


EXPERTS, SLOTS, EP_SIZE, EP_RANK = 384, 512, 32, 3


def _layer(server_role=None):
    config = MoeAdaptiveLoadBalancerConfig(num_slots=SLOTS)
    config.setup(ep_rank=EP_RANK, ep_size=EP_SIZE)
    balancer = AdaptiveMoeLoadBalancer(
        ep_rank=EP_RANK, ep_size=EP_SIZE, config=config, mapping=None, server_role=server_role
    )
    layer = balancer.add_layer(EXPERTS, TOP_K, SLOTS // EP_SIZE)
    layer.prepare_device_state(torch.int32, "cuda")
    return balancer, layer


@needs_gpu
@pytest.mark.parametrize("live", [5, 8])
def test_a_route_without_a_staging_counts_the_rows_the_launch_keeps(live):
    """A route that gets no staging (``MEGAMOE_TACTIC_AUTOTUNE=1``) takes the backend's
    ``route_live_row_word``: of 8 decode rows with ``live`` of 8 requests live, it counts ``live``,
    the rows the kernel computes."""
    _, _, ids = _dsv4_case(6)
    ids = torch.tensor(ids[: 8 * TOP_K], dtype=torch.int32, device="cuda").view(8, TOP_K)
    word = torch.tensor([(8 << 16) | live], dtype=torch.int32, device="cuda")
    config = MoeAdaptiveLoadBalancerConfig(num_slots=SLOTS)
    config.setup(ep_rank=EP_RANK, ep_size=EP_SIZE)
    balancer = AdaptiveMoeLoadBalancer(
        ep_rank=EP_RANK, ep_size=EP_SIZE, config=config, mapping=None
    )
    layer = balancer.add_layer(EXPERTS, TOP_K, SLOTS // EP_SIZE)
    asked = []
    layer.prepare_device_state(
        torch.int32,
        "cuda",
        lambda num_tokens, top_k, device: None,  # direct staging off
        lambda num_tokens, device: asked.append(num_tokens) or word,
    )
    balancer.observe_scheduled_batch(8, True, False, lambda start, stop: (0, 0, 0))
    layer.update_statistic_with_local_ids(ids, True, False)
    scales = torch.rand(8, TOP_K, device="cuda")
    layer.route(ids, token_final_scales=scales)
    torch.cuda.synchronize()
    assert asked == [8]
    want_rows = torch.zeros(EXPERTS)
    want_forwards = torch.zeros(1, dtype=torch.int64)
    reference.record(ids[:live].cpu(), want_rows, want_forwards, torch.ones(1, dtype=torch.int32))
    assert torch.equal(layer.statistics.rows.cpu(), want_rows)
    assert int(layer.statistics.forwards.item()) == 1


@needs_gpu
@pytest.mark.parametrize("chunks", [(40,), (2, 38), (25, 15)])
def test_a_mixed_batch_counts_the_generation_rows_of_every_chunk(chunks):
    _, _, ids = _dsv4_case(5)
    ids = torch.tensor(ids[: 40 * TOP_K], dtype=torch.int32, device="cuda").view(40, TOP_K)
    context, stop = 24, 36  # 24 context tokens, 12 generation tokens, 4 padding rows
    balancer, layer = _layer("generation")  # a generation server counts a mixed batch's rows
    balancer.observe_scheduled_batch(
        3, False, False, lambda start, stop: (0, 0, 0), (context, stop)
    )
    routed = []
    for first, part in zip((True, False, False), ids.split(list(chunks))):
        layer.update_statistic_with_local_ids(part, first, False)
        routed.append(layer.route(part))
    torch.cuda.synchronize()
    want_rows = torch.zeros(EXPERTS)
    want_forwards = torch.zeros(1, dtype=torch.int64)
    reference.record(
        ids[context:stop].cpu(), want_rows, want_forwards, torch.ones(1, dtype=torch.int32)
    )
    assert torch.equal(layer.statistics.rows.cpu(), want_rows)
    assert int(layer.statistics.forwards.item()) == 1
    # The route still maps every row, as a generation-only batch's route does.
    _, plain = _layer()
    torch.cuda.synchronize()
    assert torch.equal(torch.cat(routed), plain.route(ids))


# ---------------------------------------------------------------------------------------------------------------------
# The adaptive route of the one-round dispatch router (adaptive_eplb_router_reference.py): the router's own device code
# (_OneRoundRouter._adaptive_counted_rows / _adaptive_pick), launched one warp per token row as the router launches it,
# against the module's plain-integer definition, bit for bit; and the kernels a build without the route compiles.
# ---------------------------------------------------------------------------------------------------------------------

_requires_cute_gpu = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 10
    or importlib.util.find_spec("cutlass") is None,
    reason="needs a Blackwell GPU and the CuTe DSL (cutlass) package",
)
_AR_WORLD, _AR_SLOTS, _AR_EXPERTS, _AR_TOP_K = 32, 512, 384, 6


def _router_route_module():
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[2] / "adaptive_eplb_router_reference.py"
    spec = importlib.util.spec_from_file_location("router_route", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _route_table(rng, zero_one):
    """A packed route table row of 384 experts in 512 slots of 32 GPUs: every expert at home, the 128
    spare slots holding replicas, a share vector with some 0/1 copies (policy.build_route_tables)."""
    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.policy import (
        ExpertGeometry,
        build_route_tables,
    )

    geometry = ExpertGeometry(_AR_EXPERTS, _AR_SLOTS, _AR_WORLD)
    layout = geometry.home_layout().tolist()
    free = [s for s, e in enumerate(layout) if e < 0]
    rng.shuffle(free)
    hot = rng.sample(range(_AR_EXPERTS), 40)
    for slot in free[:96]:
        layout[slot] = rng.choice(hot)
    shares = [rng.random() for _ in range(_AR_SLOTS)]
    by_expert = {}
    for slot, e in enumerate(layout):
        if e >= 0:
            by_expert.setdefault(e, []).append(slot)
    for slots in by_expert.values():
        if len(slots) > 1 and rng.random() < zero_one:
            keep = rng.randrange(len(slots))
            for k, slot in enumerate(slots):
                shares[slot] = 1.0 if k == keep else 0.0
    return build_route_tables(layout, shares, _AR_EXPERTS, _AR_SLOTS).packed()


def _compile_router_probe(rows, staged=False):
    """``staged``: the probe's CTA first stages the route table in shared memory, as the router's push does;
    ``"shares"``: with the cumulative shares too (``adaptive_stages_shares``, as the SM107 token comm stages
    them where they fit). The CTA has the router's production size, so its threads load the staged entries in
    rounds whose last is partial."""
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils
    from cutlass.cutlass_dsl import Int32, Int64

    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.api import ImplDesc, ProblemDesc
    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.communication.nvlink_domain.one_round_router import (
        _OneRoundRouter,
    )

    router = _OneRoundRouter(
        ProblemDesc(
            {
                "world_size": _AR_WORLD,
                "expert_count": _AR_SLOTS,
                "topk": _AR_TOP_K,
                "max_tokens_per_rank": rows,
                "hidden_size": 7168,
                "quant_kind": "nvfp4",
                "apply_topk_at_fc1": True,
            }
        ),
        ImplDesc(
            {
                "token_padding_block": 64,
                "one_round_cta_count": 512 // _AR_WORLD,
                "adaptive_route_experts": _AR_EXPERTS,
            }
        ),
    )
    stage_table = bool(staged)
    if staged == "shares":
        router.adaptive_stages_shares = True
        router._smem_workspace = router._build_smem_workspace()
    threads = router.threads_per_cta
    warps = threads // 32
    # The staged entries do not fill the last round of the CTA's loads: that partial round is read too.
    assert router.adaptive_table_entries % threads != 0, router.adaptive_table_entries

    class Probe:
        @cute.kernel
        def kernel(
            self,
            ids: cute.Tensor,
            out: cute.Tensor,
            tables: Int64,
            stat_rows: Int64,
            forwards: Int64,
            enabled: Int64,
            word: Int64,
            num_tokens: Int32,
            first: Int32,
            ep_rank: Int32,
        ):
            thread_idx, _, _ = cute.arch.thread_idx()
            cta_idx, _, _ = cute.arch.block_idx()
            warp = thread_idx // Int32(32)
            lane = thread_idx % Int32(32)
            adaptive = (tables, stat_rows, forwards, enabled, word, num_tokens, first)
            table = None
            if cutlass.const_expr(stage_table):
                workspace = router.router_smem_workspace
                storage = cutlass.utils.SmemAllocator().allocate(workspace.storage_class())
                table = workspace.tensor(
                    router.smem_adaptive_table_region,
                    # pyrefly: ignore [missing-attribute]  # CuTe allocates the workspace struct.
                    storage.buffer.data_ptr(),
                )
                entries = router._adaptive_table_load(tables, thread_idx, threads)
                router._adaptive_table_store(entries, table, thread_idx, threads)
                cute.arch.sync_threads()
            counted = router._adaptive_counted_rows(adaptive, cta_idx, thread_idx)
            token = cta_idx * Int32(warps) + warp
            if token < Int32(rows):
                if lane < Int32(_AR_TOP_K):
                    raw = ids[token, lane]
                    slot = Int32(-1)
                    if cutlass.Uint64(raw) < cutlass.Uint64(_AR_EXPERTS):
                        slot = router._adaptive_pick(
                            adaptive, counted, Int32(raw), token, ep_rank, table
                        )
                    out[token, lane] = slot

        @cute.jit
        def __call__(
            self,
            ids: cute.Tensor,
            out: cute.Tensor,
            tables: Int64,
            stat_rows: Int64,
            forwards: Int64,
            enabled: Int64,
            word: Int64,
            num_tokens: Int32,
            first: Int32,
            ep_rank: Int32,
            stream,
        ):
            self.kernel(
                ids, out, tables, stat_rows, forwards, enabled, word, num_tokens, first, ep_rank
            ).launch(
                grid=[(rows + warps - 1) // warps, 1, 1], block=[warps * 32, 1, 1], stream=stream
            )

    fake = cute.runtime.make_fake_compact_tensor
    return cute.compile(
        Probe(),
        fake(cutlass.Int64, (rows, _AR_TOP_K), stride_order=(1, 0)),
        fake(cutlass.Int32, (rows, _AR_TOP_K), stride_order=(1, 0)),
        *(Int64(0),) * 5,
        Int32(0),
        Int32(1),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@_requires_cute_gpu
@pytest.mark.parametrize(
    "staged", [False, True, "shares"], ids=["global", "staged", "staged_shares"]
)
@pytest.mark.parametrize("rows", [8, 32, 64, 256])
def test_router_adaptive_route_is_bitwise_its_definition(rows, staged):
    """Slots and statistics of the router's adaptive route equal the reference's, with replicated experts,
    0/1 shares, invalid ids, padding rows past the forward's rows, live-row words and the recording flag; with
    the table read from global memory and from the copy the router stages in shared memory (with or without
    the cumulative shares); and a pick's point on either side of its copy's share bound."""
    import random

    from _torch.moe.features.adaptive_eplb import adaptive_eplb_reference as reference

    rr = _router_route_module()
    rng = random.Random(rows)
    compiled = _compile_router_probe(rows, staged)
    device = torch.device("cuda")
    for case in range(12):
        packed = _route_table(rng, zero_one=0.4 if case % 2 else 0.0)
        table = torch.tensor(packed, dtype=torch.int32, device=device)
        num_tokens = rng.randint(1, rows)
        ids = [[rng.randrange(_AR_EXPERTS) for _ in range(_AR_TOP_K)] for _ in range(rows)]
        for t in range(rows):
            if t >= num_tokens:
                ids[t] = [-1] * _AR_TOP_K
            elif rng.random() < 0.1:
                ids[t][rng.randrange(_AR_TOP_K)] = rng.choice([-1, _AR_EXPERTS, _AR_SLOTS + 3])
        requests = rng.choice([0, 1, 2, 4, num_tokens])
        real = rng.randint(0, requests) if requests else 0
        word = None if case % 3 == 0 else (requests << 16) | real
        enabled = case % 4 != 3
        first = case % 5 != 4
        ep_rank = rng.randrange(_AR_WORLD)

        stat_rows = torch.zeros(_AR_EXPERTS, dtype=torch.float32, device=device)
        forwards = torch.zeros(1, dtype=torch.int64, device=device)
        flag = torch.tensor([1 if enabled else 0], dtype=torch.int32, device=device)
        word_t = torch.tensor(
            [0x7FFFFFFF if word is None else word], dtype=torch.int32, device=device
        )
        out = torch.full((rows, _AR_TOP_K), -7, dtype=torch.int32, device=device)
        ids_t = torch.tensor(ids, dtype=torch.int64, device=device)
        compiled(
            ids_t,
            out,
            table.data_ptr(),
            stat_rows.data_ptr(),
            forwards.data_ptr(),
            flag.data_ptr(),
            word_t.data_ptr(),
            num_tokens,
            1 if first else 0,
            ep_rank,
        )
        torch.cuda.synchronize()

        want_slots = rr.slots_of(ids, ep_rank, packed, _AR_EXPERTS, _AR_SLOTS)
        # The statistics are those the staged route records over the forward's rows (a word that
        # keeps every row reads as 0x7FFF real of 0x7FFF requests).
        want_rows, want_forwards = torch.zeros(_AR_EXPERTS), torch.zeros(1, dtype=torch.int64)
        reference.record(
            torch.tensor(ids[:num_tokens]),
            want_rows,
            want_forwards,
            torch.tensor([int(enabled)]),
            first,
            word_t.cpu(),
        )
        assert out.cpu().tolist() == want_slots, (rows, case)
        assert stat_rows.cpu().tolist() == want_rows.tolist(), (rows, case)
        assert forwards.item() == want_forwards.item(), (rows, case)

    # A pick whose point is its expert's first share bound (the next copy takes it: point >= bound)
    # or one below it (the first copy takes it), with unequal nonzero shares.
    packed = _route_table(random.Random(rows + 1000), zero_one=0.0)
    counts, starts, _, _ = rr.unpack(packed, _AR_EXPERTS, _AR_SLOTS)
    expert = next(e for e in range(_AR_EXPERTS) if counts[e] > 1)
    token, ep_rank = rows - 1, 3
    point = rr.point(expert, token, ep_rank)
    assert 0 < point < 0xFFFFFFFF - 1
    ids = [[expert] + [-1] * (_AR_TOP_K - 1) for _ in range(rows)]
    edge_slots = []
    for bound in (point, point + 1):
        edge = list(packed)
        edge[2 * _AR_EXPERTS + _AR_SLOTS + starts[expert]] = (
            bound - (1 << 32) if bound >> 31 else bound
        )
        out = torch.full((rows, _AR_TOP_K), -7, dtype=torch.int32, device=device)
        # Held until the launch is done: the kernel reads them by address.
        held = (
            torch.tensor(edge, dtype=torch.int32, device=device),
            torch.zeros(_AR_EXPERTS, dtype=torch.float32, device=device),
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.ones(1, dtype=torch.int32, device=device),
            torch.tensor([0x7FFFFFFF], dtype=torch.int32, device=device),
        )
        compiled(
            torch.tensor(ids, dtype=torch.int64, device=device),
            out,
            *(tensor.data_ptr() for tensor in held),
            rows,
            1,
            ep_rank,
        )
        torch.cuda.synchronize()
        assert out.cpu().tolist() == rr.slots_of(ids, ep_rank, edge, _AR_EXPERTS, _AR_SLOTS), bound
        edge_slots.append(out[token, 0].item())
    assert edge_slots[0] != edge_slots[1], edge_slots

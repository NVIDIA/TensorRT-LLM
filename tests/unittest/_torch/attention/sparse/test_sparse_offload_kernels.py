# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the kernels that assemble sparse offload arena rows."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.offload_kernels import (
    SPARSE_ARENA_COVERAGE_MESSAGE,
    check_sparse_offload_tensor,
    gather_sparse_batch_rows,
    gather_sparse_write_slots,
    merge_and_select_verify_history,
    merge_sparse_arena_indices,
    merge_verify_selections,
    remap_verify_slots,
    select_sparse_history_units,
)

_requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _cuda_tensor(value, strided: bool = False) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.int32, device="cuda")
    if not strided:
        return tensor
    storage = torch.full(
        tuple(2 * n for n in tensor.shape), 12345, dtype=torch.int32, device="cuda"
    )
    view = storage[tuple(slice(None, None, 2) for _ in tensor.shape)]
    view.copy_(tensor)
    return view


def _merge_reference(
    topk, requests, batch_rows, active, lengths, history, fetched, writes, unit_tokens
):
    out = torch.full(topk.shape, -1, dtype=torch.int32)
    for query, request in enumerate(requests.tolist()):
        if query >= active or not 0 <= request < min(active, lengths.numel()):
            continue
        row = batch_rows[request].item()
        if not 0 <= row < history.numel():
            continue
        history_units = history[row].item() // unit_tokens
        for k, unit in enumerate(topk[query].tolist()):
            if not 0 <= unit < lengths[request].item():
                continue
            if unit < history_units:
                out[query, k] = fetched[row, k]
            elif unit == history_units:
                out[query, k] = writes[row]
    return out


@_requires_cuda
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("active", [0, 2, 3])
def test_merge_takes_fetched_history_and_the_write_row(strided, active):
    # One-token units: a decode step's kv length is its history plus the token
    # being written, and that token's ordinal equals the history. Batch rows are
    # slots: input positions 0, 1 and 2 sit in rows 2, 3 and 0, and row 1 is free.
    history = torch.tensor([7, 0, 12, 5], dtype=torch.int32)
    batch_rows = torch.tensor([2, 3, 0, -1], dtype=torch.int32)
    lengths = torch.tensor([13, 6, 8], dtype=torch.int32)
    requests = torch.tensor([2, 0, 1], dtype=torch.int32)
    topk = torch.tensor(
        [[7, 6, 0, 8, -1], [12, 0, -1, 11, 13], [0, 1, -1, -1, -1]], dtype=torch.int32
    )
    fetched = torch.arange(4 * 5, dtype=torch.int32).reshape(4, 5) + 100
    writes = torch.tensor([40, 41, 42, 43], dtype=torch.int32)
    out = torch.full((3, 5), 999, dtype=torch.int32, device="cuda")
    merge_sparse_arena_indices(
        _cuda_tensor(topk, strided),
        _cuda_tensor(requests, strided),
        _cuda_tensor(batch_rows, strided),
        _cuda_tensor([active]),
        _cuda_tensor(lengths, strided),
        _cuda_tensor(history, strided),
        _cuda_tensor(fetched, strided),
        _cuda_tensor(writes, strided),
        out,
        unit_tokens=1,
    )
    expected = _merge_reference(
        topk, requests, batch_rows, active, lengths, history, fetched, writes, 1
    )
    torch.testing.assert_close(out.cpu(), expected)
    if active == 3:
        # Query 0 is input position 2, in row 0 with history 7: ordinal 7 is the
        # token being written, and older ordinals come from row 0's fetch.
        assert out[0].tolist() == [40, 101, 102, -1, -1]
        # Query 1 is input position 0, in row 2 with history 12; 13 is past its length.
        assert out[1].tolist() == [42, 111, -1, 113, -1]


@_requires_cuda
@pytest.mark.parametrize("topk_size", [1, 7, 2048])
def test_merge_matches_selection_and_fetch_order(topk_size):
    generator = torch.Generator().manual_seed(7)
    # Rows 1 and 3 are free; positions 0, 1 and 2 sit in rows 4, 0 and 2.
    history = torch.tensor([41, 0, 1, 0, 3000], dtype=torch.int32)
    batch_rows = torch.tensor([4, 0, 2, -1, -1], dtype=torch.int32)
    lengths = torch.tensor([3001, 42, 2], dtype=torch.int32)
    requests = torch.tensor([1, 2, 0], dtype=torch.int32)
    topk = torch.stack(
        [torch.randperm(3001, generator=generator)[:topk_size] for _ in range(3)]
    ).to(torch.int32)
    topk[:, 2::7] = -1
    selected = torch.empty((5, topk_size), dtype=torch.int32, device="cuda")
    select_sparse_history_units(
        _cuda_tensor(topk),
        _cuda_tensor(requests),
        _cuda_tensor(batch_rows),
        _cuda_tensor([3]),
        _cuda_tensor(lengths),
        _cuda_tensor(history),
        selected,
        unit_tokens=1,
    )
    assert (selected[[1, 3]] == -1).all(), "Free rows select nothing"
    # A fetch returns an arena row for every selected history unit, in slot order.
    fetched = torch.where(selected >= 0, selected * 3 + 1, -1)
    writes = _cuda_tensor([5, 6, 7, 8, 9])
    out = torch.empty((3, topk_size), dtype=torch.int32, device="cuda")
    merge_sparse_arena_indices(
        _cuda_tensor(topk),
        _cuda_tensor(requests),
        _cuda_tensor(batch_rows),
        _cuda_tensor([3]),
        _cuda_tensor(lengths),
        _cuda_tensor(history),
        fetched,
        writes,
        out,
        unit_tokens=1,
    )
    expected = _merge_reference(
        topk, requests, batch_rows, 3, lengths, history, fetched.cpu(), writes.cpu(), 1
    )
    torch.testing.assert_close(out.cpu(), expected)


@_requires_cuda
def test_merge_replays_in_a_cuda_graph_with_new_watermarks_and_rows():
    topk = _cuda_tensor([[0, 1, 2, 3], [0, 1, -1, -1]])
    requests = _cuda_tensor([0, 1])
    batch_rows = _cuda_tensor([0, 1, -1])
    active = _cuda_tensor([2])
    history = _cuda_tensor([2, 1, 0])
    lengths = _cuda_tensor([3, 2])
    fetched = _cuda_tensor([[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]])
    writes = _cuda_tensor([7, 8, 9])
    out = torch.empty((2, 4), dtype=torch.int32, device="cuda")
    args = (topk, requests, batch_rows, active, lengths, history, fetched, writes, out)
    merge_sparse_arena_indices(*args, unit_tokens=1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        merge_sparse_arena_indices(*args, unit_tokens=1)
    for row0, hist0, length0, active_count, expected0 in (
        (0, 2, 3, 2, [10, 11, 7, -1]),
        (0, 3, 4, 2, [10, 11, 12, 7]),
        (0, 0, 1, 2, [7, -1, -1, -1]),
        (0, 3, 4, 0, [-1, -1, -1, -1]),
        # The request moved to row 2 between steps: the replay follows the map.
        (2, 1, 3, 2, [30, 9, -1, -1]),
        (-1, 1, 3, 2, [-1, -1, -1, -1]),
    ):
        batch_rows[0] = row0
        history[max(row0, 0)] = hist0
        lengths[0] = length0
        active[0] = active_count
        graph.replay()
        torch.testing.assert_close(out[0].cpu(), torch.tensor(expected0, dtype=torch.int32))


@_requires_cuda
@pytest.mark.parametrize("missing", [False, True], ids=["covered", "missing_fetch"])
def test_merge_coverage_flags_a_live_selection_without_a_row(missing: bool):
    # Request 0 holds two history units and writes its third; request 1's last
    # selection is past its length, so it needs no row.
    topk = _cuda_tensor([[0, 1, 2], [0, -1, 3]])
    requests = _cuda_tensor([0, 1])
    batch_rows = _cuda_tensor([0, 1])
    active = _cuda_tensor([2])
    history = _cuda_tensor([2, 1])
    lengths = _cuda_tensor([3, 2])
    fetched = _cuda_tensor([[10, -1 if missing else 11, -1], [20, -1, -1]])
    writes = _cuda_tensor([7, 8])
    out = torch.empty((2, 3), dtype=torch.int32, device="cuda")
    coverage = _cuda_tensor([0])

    # A failed device assertion would leave the CUDA context unusable, so read the flag.
    with patch.object(torch, "_assert_async") as assert_async:
        merge_sparse_arena_indices(
            topk,
            requests,
            batch_rows,
            active,
            lengths,
            history,
            fetched,
            writes,
            out,
            unit_tokens=1,
            coverage=coverage,
        )

    assert coverage.item() == (0 if missing else 1)
    assert_async.assert_called_once_with(coverage, SPARSE_ARENA_COVERAGE_MESSAGE)
    assert out.tolist() == [[10, -1 if missing else 11, 7], [20, -1, -1]]


@_requires_cuda
@pytest.mark.parametrize(
    "invalid", ["dtype", "width", "requests", "batch_rows", "writes", "lengths", "unit"]
)
def test_merge_rejects_invalid_layout(invalid):
    topk = _cuda_tensor([[0, 1], [1, 0]])
    requests, batch_rows, active, lengths, history = (
        _cuda_tensor([0, 1]),
        _cuda_tensor([0, 1, -1, -1]),
        _cuda_tensor([2]),
        _cuda_tensor([2, 2]),
        _cuda_tensor([1] * 4),
    )
    fetched = _cuda_tensor([[0, 0]] * 4)
    writes = _cuda_tensor([0] * 4)
    unit = 1
    if invalid == "dtype":
        topk = topk.to(torch.int64)
    elif invalid == "width":
        fetched = _cuda_tensor([[0]] * 4)
    elif invalid == "requests":
        requests = requests[:1]
    elif invalid == "batch_rows":
        batch_rows = batch_rows[:2]
    elif invalid == "writes":
        writes = writes[:2]
    elif invalid == "lengths":
        lengths = lengths[:1]
    else:
        unit = 0
    with pytest.raises(ValueError):
        merge_sparse_arena_indices(
            topk,
            requests,
            batch_rows,
            active,
            lengths,
            history,
            fetched,
            writes,
            torch.empty((2, 2), dtype=torch.int32, device="cuda"),
            unit_tokens=unit,
        )


@_requires_cuda
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("count", [1, 3, 300])
def test_gather_reads_each_request_from_its_batch_row(strided, count):
    generator = torch.Generator().manual_seed(count)
    num_rows = max(2 * count, 4)
    values = torch.randint(0, 1 << 20, (num_rows,), generator=generator, dtype=torch.int32)
    rows = torch.randperm(num_rows, generator=generator)[:count].to(torch.int32)
    rows[::3] = -1
    columns = _cuda_tensor(torch.stack((values + 1, values), dim=1), strided)
    out = _cuda_tensor(torch.full((count,), 999, dtype=torch.int32), strided)
    result = gather_sparse_batch_rows(columns[:, 1], _cuda_tensor(rows, strided), out)
    assert result is out
    expected = torch.where(rows >= 0, values[rows.clamp(min=0).long()], -1)
    torch.testing.assert_close(out.cpu(), expected)
    allocated = gather_sparse_batch_rows(columns[:, 1], _cuda_tensor(rows))
    assert allocated.is_contiguous() and allocated.dtype == torch.int32
    torch.testing.assert_close(allocated.cpu(), expected)


@_requires_cuda
def test_gather_replays_with_new_rows_and_ignores_rows_past_the_batch():
    values = _cuda_tensor([10, 11, 12])
    rows = _cuda_tensor([2, 0])
    out = torch.empty(2, dtype=torch.int32, device="cuda")
    gather_sparse_batch_rows(values, rows, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gather_sparse_batch_rows(values, rows, out)
    for new_rows, expected in (([2, 0], [12, 10]), ([1, -1], [11, -1]), ([3, 2], [-1, 12])):
        rows.copy_(_cuda_tensor(new_rows))
        graph.replay()
        assert out.tolist() == expected


@_requires_cuda
@pytest.mark.parametrize("strided", [False, True])
def test_gather_reads_each_requests_row_of_values(strided):
    # A row of write destinations per Batch row, one per unit in flight.
    values = _cuda_tensor([[10, 11, 12], [20, 21, 22], [30, 31, 32], [40, 41, 42]], strided)
    rows = _cuda_tensor([2, -1, 0, 7], strided)
    out = _cuda_tensor(torch.full((4, 3), 999, dtype=torch.int32), strided)
    assert gather_sparse_batch_rows(values, rows, out) is out
    expected = [[30, 31, 32], [-1, -1, -1], [10, 11, 12], [-1, -1, -1]]
    assert out.tolist() == expected
    allocated = gather_sparse_batch_rows(values, rows)
    assert allocated.shape == (4, 3) and allocated.is_contiguous()
    assert allocated.tolist() == expected


@_requires_cuda
@pytest.mark.parametrize("invalid", ["dtype", "ndim", "out", "out_width"])
def test_gather_rejects_invalid_layout(invalid):
    values, rows, out = _cuda_tensor([1, 2]), _cuda_tensor([0, 1]), None
    if invalid == "dtype":
        values = values.to(torch.int64)
    elif invalid == "ndim":
        values = values.view(1, 1, 2)
    elif invalid == "out":
        out = torch.empty(3, dtype=torch.int32, device="cuda")
    else:
        values = values.view(2, 1)
        out = torch.empty((2, 2), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError):
        gather_sparse_batch_rows(values, rows, out)


@_requires_cuda
def test_strided_verify_union_and_overlapping_writes() -> None:
    # A reordered live pair and two invalid rows. Exercise the real selection width
    # and ordinals that would wrap if the sort key were packed into 32 bits.
    topk = torch.full((4, 4, 2048), -1, dtype=torch.int32)
    topk[0, :, :3] = torch.tensor(
        [[3, 1048575, 3], [1048574, 3, 1048576], [4, 3, -1], [4, 1048575, 3]]
    )
    topk[1:, :, :2] = torch.tensor([2, 10])
    lengths = [1048576, 11, 11, 11]
    selected = torch.full((4, 8192), -1, dtype=torch.int32)
    remap = torch.full_like(topk, -1)
    for b, length in enumerate(lengths):
        first = {}
        for i, unit in enumerate(topk[b].flatten().tolist()):
            if 0 <= unit < length:
                canonical = first.setdefault(unit, i)
                selected[b, canonical] = unit
                remap[b].view(-1)[i] = canonical

    indices = _cuda_tensor(topk, strided=True)
    union = _cuda_tensor(torch.zeros_like(selected), strided=True)
    mapping = _cuda_tensor(torch.zeros_like(topk), strided=True)
    units = _cuda_tensor([0] * 4, strided=True)
    merge_verify_selections(
        indices, _cuda_tensor(lengths, strided=True), union, units, mapping, unit_tokens=1
    )
    assert units.tolist() == lengths
    torch.testing.assert_close(union.cpu(), selected)
    torch.testing.assert_close(mapping.cpu(), remap)

    # A shorter graph uses the first two queries of each row, with the
    # original 8192-entry pitch. Its caller clears the unused tail before merge.
    short = torch.full_like(selected[:2], -1, device="cuda")
    prefix = short[:, :4096]
    assert prefix.stride() == (8192, 1)
    short_map = torch.empty_like(indices[:2, :2])
    merge_verify_selections(
        indices[:2, :2], _cuda_tensor(lengths[:2]), prefix, units[:2], short_map, unit_tokens=1
    )
    torch.testing.assert_close(prefix.cpu(), selected[:2, :4096])
    torch.testing.assert_close(short_map.cpu(), remap[:2, :2])
    assert (short[:, 4096:] == -1).all()

    rows = _cuda_tensor([1, 0, -1, 2], strided=True)
    history = _cuda_tensor([10, 1048570], strided=True)
    writes = _cuda_tensor(torch.arange(20).view(2, 10) + 100, strided=True)
    fetched = _cuda_tensor(torch.arange(16384).view(2, 8192), strided=True)
    out = _cuda_tensor(torch.zeros((16, 2048)), strided=True)
    remap_verify_slots(fetched, writes, rows, history, indices, mapping, out, unit_tokens=1)
    assert out[:4, :3].tolist() == [
        [8192, 115, 8192],
        [114, 8192, -1],
        [12288, 8192, -1],
        [12288, 115, 8192],
    ]
    assert out[4:8, :2].tolist() == [[0, 100]] * 4
    assert (out[8:] == -1).all()

    slots = _cuda_tensor([0] * 16, strided=True)
    for start in (0, 4):
        positions = [1048570 + start + i for i in range(4)] + [9, 10, 19, 20] + [0] * 8
        gather_sparse_write_slots(
            writes,
            rows,
            slots,
            q_len=4,
            positions=_cuda_tensor(positions, strided=True),
            history_lengths=history,
        )
        assert (
            slots.tolist() == list(range(110 + start, 114 + start)) + [-1, 100, 109, -1] + [-1] * 8
        )


@pytest.mark.cpu_only
def test_sparse_offload_rejects_negative_strides() -> None:
    device = torch.device("cuda:0")
    fake = SimpleNamespace(
        dtype=torch.int32,
        ndim=2,
        is_cuda=True,
        device=device,
        shape=(2, 4),
        stride=lambda: (4, -1),
        numel=lambda: 8,
    )
    with pytest.raises(ValueError, match="non-negative strides"):
        check_sparse_offload_tensor(fake, "topk_indices", 2, device)
    with pytest.raises(ValueError, match="non-negative strides"):
        check_sparse_offload_tensor(fake, "selected", 2, device, is_output=True)
    # Disjoint interleaved layouts pass; true stride overlap and shifted aliases fail.
    from tensorrt_llm._torch.attention.backends.sparse.offload_kernels import (
        _check_disjoint_outputs,
        _check_sparse_offload_strides,
    )

    base, lanes = torch.zeros(16, dtype=torch.int32), torch.zeros((4, 2), dtype=torch.int32)
    _check_sparse_offload_strides(base.as_strided((3, 2), (2, 3)), "interleaved", is_output=True)
    with pytest.raises(ValueError, match="non-overlapping strides"):
        _check_sparse_offload_strides(base.as_strided((4, 3), (2, 3)), "overlap", is_output=True)
    _check_disjoint_outputs((lanes[:, 0], "lane0"), (lanes[:, 1], "lane1"))
    with pytest.raises(ValueError, match="unsupported overlapping strided layout"):
        _check_disjoint_outputs((lanes[:3, 0], "head"), (lanes[1:, 0], "tail"))
    # Disjoint contiguous strips pass; shifted overlapping strips & input aliases fail.
    strips = torch.zeros((2, 2, 3), dtype=torch.int32)
    o_strips = torch.zeros((2, 6), dtype=torch.int32)
    _check_disjoint_outputs((strips[:, 0, :], "out"), (strips[:, 1, :], "masks_out"))
    with pytest.raises(ValueError, match="unsupported overlapping strided layout"):
        _check_disjoint_outputs((o_strips[:, 0:3], "a"), (o_strips[:, 2:5], "b"))
    with pytest.raises(ValueError, match="must not alias"):
        _check_disjoint_outputs((lanes[:, 0], "out"), inputs=((lanes[:, 0], "in0"),))
    # Packed 8-cell interleaved fallback matches separate buffers without touching scratch tail.
    from contextlib import nullcontext
    from unittest.mock import patch

    import tensorrt_llm._torch.attention.backends.sparse.offload_kernels as ok

    def _f_merge(topk, seq_lens, sel, units, remap, unit_tokens=1):
        sel[0, :2].copy_(topk[0, 0])
        units[0] = 2
        remap[0, 0].copy_(torch.tensor([0, 1], dtype=torch.int32))

    def _f_select(sel, req_idx, rows, active, units, hist, out, unit_tokens=1):
        out.fill_(-1)
        out[0, : sel.shape[1]].copy_(sel[0])

    def _t32(v):
        return torch.tensor(v, dtype=torch.int32)

    packed = torch.full((8,), 99, dtype=torch.int32)
    hp, sp, rp = packed[0::2].view(1, 4), packed[1::2].view(1, 4), packed[5::2].view(1, 1, 2)
    hs, ss, rs = torch.full_like(hp, 99), torch.full_like(sp, 99), torch.full_like(rp, 99)
    tk, sq, rw, ac, hl = _t32([[[2, 3]]]), _t32([4]), _t32([0]), _t32([1]), _t32([4])
    up, us = _t32([0]), _t32([0])

    def _run(topk, h, u, r, s):
        return ok.merge_and_select_verify_history(
            topk, sq, rw, ac, hl, h, u, r, unit_tokens=1, scratch_selected=s, request_indices=rw
        )

    with (
        patch.multiple(
            ok,
            _can_use_native_merge_and_select_verify=lambda *a: False,
            check_sparse_offload_tensor=lambda *a, **kw: None,
            merge_verify_selections=_f_merge,
            select_sparse_history_units=_f_select,
        ),
        patch("torch.cuda.device", return_value=nullcontext()),
    ):
        assert _run(tk, hp, up, rp, sp) and _run(tk, hs, us, rs, ss)
        assert hp.tolist() == hs.tolist() == [[2, 3, -1, -1]]
        assert rp.tolist() == rs.tolist() == [[[0, 1]]] and up.tolist() == us.tolist()
        with pytest.raises(ValueError, match="fallback geometry"):
            _run(tk, hp, up, rp, sp[:, :1])
        with pytest.raises(ValueError, match="must not alias"):
            _run(sp.view(1, 2, 2)[:, :1], hp, up, rp, sp)
    disjoint_calls: list[tuple] = []
    with (
        patch.multiple(
            ok,
            check_sparse_offload_tensor=lambda *a, **kw: None,
            _check_disjoint_outputs=lambda *a, **kw: disjoint_calls.append((a, kw)),
        ),
        patch("torch.cuda.device", return_value=nullcontext()),
    ):
        empty_tk = torch.empty((0, 2), dtype=torch.int32)
        out_buf, m_out = (
            torch.empty((1, 2), dtype=torch.int32),
            torch.empty((1, 2), dtype=torch.int32),
        )
        ok.select_sparse_history_units(empty_tk, rw[:0], rw, ac, up, hl, out_buf, unit_tokens=1)
        assert not disjoint_calls
        ok.select_sparse_history_units(
            empty_tk,
            rw[:0],
            rw,
            ac,
            up,
            hl,
            out_buf,
            unit_tokens=1,
            masks=empty_tk,
            masks_out=m_out,
        )
        assert len(disjoint_calls) == 1 and disjoint_calls[0][1] == {}


@_requires_cuda
def test_verify_kernels_reject_broadcast_overlapping_and_aliased_outputs() -> None:
    topk = torch.zeros((2, 2, 4), dtype=torch.int32, device="cuda")
    lengths = torch.full((2,), 8, dtype=torch.int32, device="cuda")
    selected = torch.empty((2, 8), dtype=torch.int32, device="cuda")
    units = torch.empty((2,), dtype=torch.int32, device="cuda")
    remap = torch.empty((2, 2, 4), dtype=torch.int32, device="cuda")

    # Broadcast / zero-stride output tensors must be rejected.
    with pytest.raises(ValueError, match="zero/broadcast strides"):
        merge_verify_selections(
            topk, lengths, selected[:1].expand(2, 8), units, remap, unit_tokens=1
        )
    with pytest.raises(ValueError, match="zero/broadcast strides"):
        merge_verify_selections(topk, lengths, selected, units[:1].expand(2), remap, unit_tokens=1)
    with pytest.raises(ValueError, match="zero/broadcast strides"):
        merge_verify_selections(
            topk, lengths, selected, units, remap[:, :1].expand(2, 2, 4), unit_tokens=1
        )

    # Overlapping self-strided output views and cross-output aliases must be rejected.
    overlap_base = torch.empty(16, dtype=torch.int32, device="cuda")
    overlap_selected = overlap_base.as_strided((2, 8), (4, 1))
    with pytest.raises(ValueError, match="non-overlapping strides"):
        merge_verify_selections(topk, lengths, overlap_selected, units, remap, unit_tokens=1)
    with pytest.raises(ValueError, match="must not alias"):
        merge_verify_selections(topk, lengths, selected, selected[0, :2], remap, unit_tokens=1)

    # Broadcast read-only inputs remain accepted when outputs are valid.
    merge_verify_selections(topk, lengths[:1].expand(2), selected, units, remap, unit_tokens=1)

    fetched = torch.zeros((2, 8), dtype=torch.int32, device="cuda")
    writes = torch.zeros((2, 10), dtype=torch.int32, device="cuda")
    rows = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    history = torch.tensor([4, 4], dtype=torch.int32, device="cuda")
    out_slots = torch.empty((4, 4), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="zero/broadcast strides"):
        remap_verify_slots(
            fetched, writes, rows, history, topk, remap, out_slots[:1].expand(4, 4), unit_tokens=1
        )
    with pytest.raises(ValueError, match="non-overlapping strides"):
        remap_verify_slots(
            fetched,
            writes,
            rows,
            history,
            topk,
            remap,
            overlap_base.as_strided((4, 4), (2, 1)),
            unit_tokens=1,
        )

    positions = torch.tensor([4, 5, 4, 5], dtype=torch.int32, device="cuda")
    out = torch.empty((4,), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="zero/broadcast strides"):
        gather_sparse_write_slots(
            writes, rows, out[:1].expand(4), q_len=2, positions=positions, history_lengths=history
        )
    # Transposed non-overlapping output views remain valid.
    transposed = torch.empty((4, 4), dtype=torch.int32, device="cuda").transpose(0, 1)
    remap_verify_slots(fetched, writes, rows, history, topk, remap, transposed, unit_tokens=1)


@_requires_cuda
@pytest.mark.parametrize("batch", [1, 4, 32])
@pytest.mark.parametrize("unit_tokens", [1, 16])
def test_merge_verify_selections_cuda_matches_triton_across_shapes_and_graph(
    batch: int, unit_tokens: int
) -> None:
    """Verify native SMEM CUDA merge matches the Triton fallback across shapes and graph replay."""
    from tensorrt_llm._torch.attention.backends.sparse import offload_kernels

    if not offload_kernels._can_use_native_merge_verify(4 * 2048, torch.device("cuda")):
        pytest.skip("Native merge_verify_selections_cuda binding not built or exceeds SMEM")

    q_len, topk_w = 4, 2048
    width = q_len * topk_w
    gen = torch.Generator().manual_seed(100 + batch * 7 + unit_tokens)
    max_ctx = 1_048_576
    seq_lens_vals = []
    for b in range(batch):
        if b == 0:
            seq_lens_vals.append(max_ctx)
        elif b == 1:
            seq_lens_vals.append(0)
        elif b == 2:
            seq_lens_vals.append(-5)
        elif b == 3:
            seq_lens_vals.append(112_003)
        else:
            seq_lens_vals.append(int(torch.randint(1, max_ctx + 1, (1,), generator=gen).item()))
    seq_lens_cpu = torch.tensor(seq_lens_vals, dtype=torch.int32)
    max_units = (max_ctx + unit_tokens - 1) // unit_tokens
    topk_cpu = torch.randint(
        0, max_units + 64, (batch, q_len, topk_w), generator=gen, dtype=torch.int32
    )
    shared = torch.randint(
        0, max(1, min(65_536, max_units)), (1, 1, 1024), generator=gen, dtype=torch.int32
    )
    topk_cpu[:, :, :1024] = shared
    topk_cpu[:, :, 7::19] = -1
    topk_cpu[0, 0, 1500] = max_units - 1
    topk_cpu[0, 2, 1500] = max_units - 1
    topk_cpu[0, 3, 1501] = max_units  # OOB sentinel

    # Non-contiguous views on every tensor (including selected pitch > width and strided lengths/units).
    topk_gpu = _cuda_tensor(topk_cpu, strided=(batch <= 4))
    if batch > 4:
        topk_backing = torch.full((batch, q_len, topk_w + 8), -7, dtype=torch.int32, device="cuda")
        topk_backing[:, :, :topk_w].copy_(topk_cpu.cuda())
        topk_gpu = topk_backing[:, :, :topk_w]
    lengths_gpu = _cuda_tensor(seq_lens_cpu, strided=True)

    sel_cuda_backing = torch.full((batch, width + 64), -9, dtype=torch.int32, device="cuda")
    sel_cuda = sel_cuda_backing[:, :width]
    units_cuda = _cuda_tensor(torch.full((batch,), -9, dtype=torch.int32), strided=True)
    remap_cuda_backing = torch.full(
        (batch, q_len, topk_w + 8), -9, dtype=torch.int32, device="cuda"
    )
    remap_cuda = remap_cuda_backing[:, :, :topk_w]

    sel_triton_backing = torch.full((batch, width + 64), -9, dtype=torch.int32, device="cuda")
    sel_triton = sel_triton_backing[:, :width]
    units_triton = _cuda_tensor(torch.full((batch,), -9, dtype=torch.int32), strided=True)
    remap_triton_backing = torch.full(
        (batch, q_len, topk_w + 8), -9, dtype=torch.int32, device="cuda"
    )
    remap_triton = remap_triton_backing[:, :, :topk_w]

    merge_verify_selections(
        topk_gpu, lengths_gpu, sel_cuda, units_cuda, remap_cuda, unit_tokens=unit_tokens
    )
    offload_kernels._merge_verify_selections_triton(
        topk_gpu, lengths_gpu, sel_triton, units_triton, remap_triton, unit_tokens=unit_tokens
    )

    assert torch.equal(units_cuda, units_triton)
    assert torch.equal(sel_cuda, sel_triton)
    assert torch.equal(remap_cuda, remap_triton)
    assert (sel_cuda_backing[:, width:] == -9).all()
    assert (remap_cuda_backing[:, :, topk_w:] == -9).all()

    # Verify CUDA-graph capture + replay with mutated live inputs stays bit-exact.
    if unit_tokens == 1 and batch in (4, 32):
        sel_cuda.fill_(-9)
        units_cuda.fill_(-9)
        remap_cuda.fill_(-9)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            merge_verify_selections(
                topk_gpu, lengths_gpu, sel_cuda, units_cuda, remap_cuda, unit_tokens=1
            )
        graph.replay()
        assert torch.equal(units_cuda, units_triton)
        assert torch.equal(sel_cuda, sel_triton)
        assert torch.equal(remap_cuda, remap_triton)

        # Mutate seq_lens and topk in place and verify replay picks up updated device data.
        lengths_gpu[0] = 2048
        topk_gpu[0, 0, 0] = 2047
        topk_gpu[0, 1, 0] = 2047
        graph.replay()
        offload_kernels._merge_verify_selections_triton(
            topk_gpu, lengths_gpu, sel_triton, units_triton, remap_triton, unit_tokens=1
        )
        assert torch.equal(units_cuda, units_triton)
        assert torch.equal(sel_cuda, sel_triton)
        assert torch.equal(remap_cuda, remap_triton)


@_requires_cuda
def test_merge_verify_selections_smem_binding_and_triton_fallback() -> None:
    """Verify native SMEM sizing helper and fallback to Triton when SMEM is exceeded."""
    from tensorrt_llm._torch.attention.backends.sparse import offload_kernels
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        merge_verify_selections_smem_bytes,
        merge_verify_selections_smem_limit_bytes,
    )

    if (
        merge_verify_selections_smem_bytes is None
        or merge_verify_selections_smem_limit_bytes is None
    ):
        pytest.skip("Native merge_verify_selections SMEM helpers not built")

    assert merge_verify_selections_smem_bytes(0) == 0
    assert merge_verify_selections_smem_bytes(-1) == 0
    assert merge_verify_selections_smem_bytes(8192) == 131_072
    # Widths beyond the probe table limit return a bounded sentinel.
    assert merge_verify_selections_smem_bytes(1 << 30) > merge_verify_selections_smem_limit_bytes()
    limit = merge_verify_selections_smem_limit_bytes()
    assert limit > 0
    if limit >= 131_072:
        assert merge_verify_selections_smem_bytes(8192) <= limit

    topk = _cuda_tensor([[[3, 1, 3, -1], [1, 5, 2, 0]]])
    lengths = _cuda_tensor([4])
    sel = torch.full((1, 8), -9, dtype=torch.int32, device="cuda")
    units = torch.zeros(1, dtype=torch.int32, device="cuda")
    remap = torch.full((1, 2, 4), -9, dtype=torch.int32, device="cuda")

    with (
        patch.object(offload_kernels, "_can_use_native_merge_verify", return_value=False),
        patch.object(
            offload_kernels,
            "_merge_verify_selections_triton",
            wraps=offload_kernels._merge_verify_selections_triton,
        ) as triton_spy,
    ):
        merge_verify_selections(topk, lengths, sel, units, remap, unit_tokens=1)
    assert triton_spy.call_count == 1
    assert units.tolist() == [4]
    assert sel.tolist() == [[3, 1, -1, -1, -1, -1, 2, 0]]
    assert remap.tolist() == [[[0, 1, 0, -1], [1, -1, 6, 7]]]


@_requires_cuda
@pytest.mark.parametrize(
    "batch,num_rows,active,queries,unit_tokens",
    [
        (4, 8, 3, 4, 1),
        (4, 8, 0, 4, 1),
        (8, 8, 8, 2, 1),
        (32, 32, 24, 4, 1),
        (4, 8, 4, 4, 16),
    ],
)
def test_merge_and_select_verify_history_matches_unfused_and_graph(
    batch: int, num_rows: int, active: int, queries: int, unit_tokens: int
) -> None:
    """Verify fused merge+select matches the unfused path and stays exact under CUDA graph replay."""
    from tensorrt_llm._torch.attention.backends.sparse import offload_kernels

    topk_w = 2048
    selected_width = 4 * topk_w
    live_width = queries * topk_w
    if not offload_kernels._can_use_native_merge_and_select_verify(
        live_width, torch.device("cuda")
    ):
        pytest.skip("Native merge_and_select_verify_history_cuda binding not built or exceeds SMEM")

    gen = torch.Generator().manual_seed(700 + batch * 17 + num_rows * 3 + active + unit_tokens)
    max_ctx = 1_048_576
    max_units = (max_ctx + unit_tokens - 1) // unit_tokens

    # Non-contiguous permutation of live Batch rows with holes and an unmapped active slot (-1).
    perm = torch.randperm(num_rows, generator=gen).tolist()
    batch_rows_list = [-1] * num_rows
    for i in range(min(active, batch)):
        batch_rows_list[i] = perm[i]
    if active >= 3 and batch >= 3:
        # Leave one active request unmapped (-1) to verify exact parity with select_sparse_history_units.
        batch_rows_list[active - 1] = -1
    batch_rows_cpu = torch.tensor(batch_rows_list, dtype=torch.int32)

    seq_lens_vals = []
    for b in range(batch):
        if b == 0:
            seq_lens_vals.append(max_ctx)
        elif b == 1:
            seq_lens_vals.append(0)
        elif b == 2:
            seq_lens_vals.append(-3)
        else:
            seq_lens_vals.append(int(torch.randint(1, max_ctx + 1, (1,), generator=gen).item()))
    seq_lens_cpu = torch.tensor(seq_lens_vals, dtype=torch.int32)

    history_vals = [
        int(torch.randint(0, max_ctx + 1, (1,), generator=gen).item()) for _ in range(num_rows)
    ]
    if batch_rows_list[0] >= 0:
        # Put history just below 1M so topk hits both history (< history_units) and in-flight (>= history_units).
        history_vals[batch_rows_list[0]] = max_ctx - 4 * unit_tokens
    history_cpu = torch.tensor(history_vals, dtype=torch.int32)

    topk_cpu = torch.randint(
        0, max_units + 32, (batch, queries, topk_w), generator=gen, dtype=torch.int32
    )
    shared = torch.randint(
        0, max(1, min(32_768, max_units)), (1, 1, 512), generator=gen, dtype=torch.int32
    )
    topk_cpu[:, :, :512] = shared
    topk_cpu[:, :, 5::17] = -1
    topk_cpu[0, 0, 1000] = max_units - 1  # in-flight (>= history_units)
    topk_cpu[0, 0, 1001] = max_units - 5  # history (< history_units)
    if queries > 1:
        topk_cpu[0, 1, 1001] = max_units - 5  # duplicate across queries

    # Exercise strided views on inputs & outputs.
    topk_backing = torch.full((batch, queries, topk_w + 8), -7, dtype=torch.int32, device="cuda")
    topk_backing[:, :, :topk_w].copy_(topk_cpu.cuda())
    topk_gpu = topk_backing[:, :, :topk_w]
    lengths_gpu = _cuda_tensor(seq_lens_cpu, strided=True)
    batch_rows_gpu = _cuda_tensor(batch_rows_cpu, strided=True)
    active_gpu = _cuda_tensor([active])
    history_gpu = _cuda_tensor(history_cpu, strided=True)

    # Pre-poison outputs to prove fused kernel overwrites every active & inactive Batch row + tail.
    sel_fused_backing = torch.full(
        (num_rows, selected_width + 32), 777, dtype=torch.int32, device="cuda"
    )
    sel_fused = sel_fused_backing[:, :selected_width]
    units_fused = _cuda_tensor(torch.full((batch,), 777, dtype=torch.int32), strided=True)
    remap_fused_backing = torch.full(
        (batch, queries, topk_w + 8), 777, dtype=torch.int32, device="cuda"
    )
    remap_fused = remap_fused_backing[:, :, :topk_w]

    ran = merge_and_select_verify_history(
        topk_gpu,
        lengths_gpu,
        batch_rows_gpu,
        active_gpu,
        history_gpu,
        sel_fused,
        units_fused,
        remap_fused,
        unit_tokens=unit_tokens,
    )
    assert ran is True

    # Reference: unfused merge_verify_selections + select_sparse_history_units.
    scratch_ref = torch.full((batch, selected_width), -1, dtype=torch.int32, device="cuda")
    units_ref = torch.empty((batch,), dtype=torch.int32, device="cuda")
    remap_ref = torch.empty((batch, queries, topk_w), dtype=torch.int32, device="cuda")
    sel_ref = torch.full((num_rows, selected_width), 555, dtype=torch.int32, device="cuda")
    req_idx = torch.arange(batch, dtype=torch.int32, device="cuda")
    merge_verify_selections(
        topk_gpu,
        lengths_gpu,
        scratch_ref[:, :live_width],
        units_ref,
        remap_ref,
        unit_tokens=unit_tokens,
    )
    select_sparse_history_units(
        scratch_ref,
        req_idx,
        batch_rows_gpu,
        active_gpu,
        units_ref,
        history_gpu,
        sel_ref,
        unit_tokens=unit_tokens,
    )

    assert torch.equal(sel_fused, sel_ref)
    assert torch.equal(units_fused, units_ref)
    assert torch.equal(remap_fused, remap_ref)
    assert (sel_fused_backing[:, selected_width:] == 777).all()
    assert (remap_fused_backing[:, :, topk_w:] == 777).all()

    # CUDA-graph capture + replay with mutated active count, batch_rows permutation, and history.
    if batch == 32 and num_rows == 32 and queries == 4 and unit_tokens == 1:
        sel_fused.fill_(333)
        units_fused.fill_(333)
        remap_fused.fill_(333)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            merge_and_select_verify_history(
                topk_gpu,
                lengths_gpu,
                batch_rows_gpu,
                active_gpu,
                history_gpu,
                sel_fused,
                units_fused,
                remap_fused,
                unit_tokens=1,
            )
        # Mutate active count and rotate batch_rows before replay.
        active_gpu.fill_(11)
        rotated = batch_rows_cpu.roll(3)
        batch_rows_gpu.copy_(rotated.cuda())
        history_gpu.copy_(torch.clamp(history_gpu - 128, min=0))
        sel_fused.fill_(444)
        graph.replay()
        merge_verify_selections(
            topk_gpu,
            lengths_gpu,
            scratch_ref[:, :live_width],
            units_ref,
            remap_ref,
            unit_tokens=1,
        )
        select_sparse_history_units(
            scratch_ref,
            req_idx,
            batch_rows_gpu,
            active_gpu,
            units_ref,
            history_gpu,
            sel_ref,
            unit_tokens=1,
        )
        assert torch.equal(sel_fused, sel_ref)
        assert torch.equal(units_fused, units_ref)
        assert torch.equal(remap_fused, remap_ref)


@_requires_cuda
def test_prepare_sparse_offload_updates_rows_under_inference_mode_and_skips_fills() -> None:
    """Verify prepare_sparse_offload refreshes batch_rows in inference_mode and skips verify fills."""
    from tensorrt_llm._torch.attention.backends.sparse.offload import (
        SparseOffloadCacheMixin,
        SparseOffloadState,
    )

    max_batch = 8

    class _DummyBatch:
        def __init__(self) -> None:
            self.max_batch_size = max_batch
            self._hist = torch.zeros(max_batch, dtype=torch.int32, device="cuda")

        def history_lengths(self):
            return self._hist

    class _DummyMgr(SparseOffloadCacheMixin):
        def __init__(self) -> None:
            self._init_sparse_offload(enabled=True, topk=2048, verify_tokens=4, max_input_tokens=10)
            self.max_batch_size = max_batch
            self._stream = torch.cuda.current_stream()
            self._sparse_batch = _DummyBatch()
            self._sparse_batch_prepared = True
            self._sparse_batch_members = {
                100 + i: SimpleNamespace(row=(max_batch - 1 - i)) for i in range(4)
            }
            self._sparse_forward_ids = frozenset(self._sparse_batch_members)

        def get_sparse_batch(self, request_ids):
            return self._sparse_batch

    mgr = _DummyMgr()
    state = SparseOffloadState(
        layers={},
        active_request_count=torch.zeros(1, dtype=torch.int32, device="cuda"),
        batch_rows=torch.full((max_batch,), -1, dtype=torch.int32, device="cuda"),
        selected_history_units=torch.full((max_batch, 8192), -1, dtype=torch.int32, device="cuda"),
        fetched_indices={1: torch.full((max_batch, 1, 8192), -1, dtype=torch.int32, device="cuda")},
        write_indices={1: torch.full((max_batch, 1, 10), -1, dtype=torch.int32, device="cuda")},
        scatter_start_positions=torch.zeros(max_batch, dtype=torch.int32, device="cuda"),
    )
    batch_rows_ptr = state.batch_rows.data_ptr()

    rids = [100, 101, 102, 103]
    mgr.prepare_sparse_offload(state, rids, beam_width=1)
    assert state.batch_rows.tolist() == [7, 6, 5, 4, -1, -1, -1, -1]
    assert state.active_request_count.item() == 4

    state.selected_history_units.fill_(123)
    state.fetched_indices[1].fill_(456)
    state.write_indices[1].fill_(789)
    with torch.inference_mode():
        mgr.prepare_sparse_offload(state, rids[1:] + rids[:1], beam_width=1)
        assert state.batch_rows.tolist() == [6, 5, 4, 7, -1, -1, -1, -1]
    for step_idx in (2, 3):
        perm_rids = rids[step_idx:] + rids[:step_idx]
        mgr.prepare_sparse_offload(state, perm_rids, beam_width=1)
        expected_rows = [mgr._sparse_batch_members[r].row for r in perm_rids] + [-1] * 4
        assert state.batch_rows.tolist() == expected_rows
        assert state.active_request_count.item() == 4

    assert state.batch_rows.data_ptr() == batch_rows_ptr
    assert (state.selected_history_units == 123).all()
    assert (state.fetched_indices[1] == 456).all()
    assert (state.write_indices[1] == 789).all()

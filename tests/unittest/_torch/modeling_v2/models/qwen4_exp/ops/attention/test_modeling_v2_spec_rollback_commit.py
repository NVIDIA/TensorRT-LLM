# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the spec_rollback_commit variant: `spec_rollback_stage` and
`spec_rollback_commit`, every cell through the entry's own reference, bitwise (both are data
movement).

A cell is one verify step at the call site's layout: `n` generation requests of `p` rows, each
request's rows at consecutive positions on pages of their own, int32 `accepted` / `slots` /
`ids` and int64 `pages` / `within` as `SpeculativeRollback` hands them. The index-K planes are
`[pages, 32, 1, 128]` bf16 views addressed through `plane_table`: separate buffers in the tp1
cells, the KV cache manager's coalesced pool (12 planes side by side in a 49152-element page) at
a tep4 rank's measured page count in the default target's. Request 0's rows straddle the pool's first
and last page and it accepts one row, so its rejected rows are restored on the last page, past
2^31 elements from a plane's base. The pools are filled with a NaN pattern `randn` never draws
and the trunk's writes are put at every row's slot, so a whole-pool count shows the commit
wrote nothing else; the n-gram, conv and position pools are compared whole.

The targets' cells (`STAGE_TARGET_CELLS`, `TARGET_CELLS`) add the pools a target's manager
allocates and the two ways its call site runs the pair: the stage copies the pre-step conv rows
out and the commit reads that copy (`conv_prev`), or the stage writes the n-gram stream only
(`conv=False`) and the commit reads the pre-step conv rows in place (`conv_prev` None).
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_rollback_planes import (  # noqa: E501
    plane_table,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.spec_rollback_commit import (  # noqa: E501
    ROW,
    spec_rollback_commit,
    spec_rollback_stage,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "spec_rollback_commit requires a CUDA device"

DEV = "cuda"
TPB = 32
#: The tp1 cells' PLE geometry and plane pool, where a cell does not name its own.
TP1_GEOMETRY = dict(context=2, channels=640, state_len=3, layout="separate", pool_pages=600)
#: `max_seq_len` under MTP: the last position a verify row can hold is one less.
MTP_MAX_SEQ_LEN = 16384
#: The vocabulary the ids are drawn from.
VOCAB = 248320
#: bf16 NaN with a payload: the index pool's fill.
SENTINEL = 0x7FA5
#: The position plane's fill; positions stay below 2^24.
POSITION_FILL = 0x7FA5A5A5
#: One plane's page: `tokens_per_block` 128-wide rows.
PLANE_PAGE = TPB * ROW

_QWEN4_35B_TARGET = "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1"
#: qwen4_35b_a3b_bf16 at tp1 under MTP, as the stock `Qwen4ExpHybridCacheManager` lays its pools
#: out at the gates' options (max_batch_size 64, max_seq_len 5120, tokens_per_block 32, BF16 K/V,
#: block reuse off) and the trunk manager's device quota of an MTP accuracy run (135.07 GiB):
#: the PLE conv state `[slots, hc_count * hidden, (ple_kernel - 1) * ngram_size]` = `[1577, 8192,
#: 9]` bf16 and the n-gram history `[1577, 2]` int64 (the engine's log names 1577 slots), and the
#: 10 attention layers' index-K planes `[pages, 32, 1, 128]` bf16 side by side in one coalesced
#: pool at page stride 40960 elements, 123033 pages at that quota, beside the `[pages, 32, 3]`
#: int32 position plane. The same at MTP depth 1 and 3.
_QWEN4_35B_PLE = dict(state_slots=1577, context=2, channels=8192, state_len=9)
_QWEN4_35B = dict(planes=10, layout="coalesced", pool_pages=123033, **_QWEN4_35B_PLE)

#: The verify steps each target stages beyond the entry's own cells, by target directory. Both
#: of its stage sites (`SpeculativeRollback.begin`, `begin_staged`) hand the slots as int64.
STAGE_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    _QWEN4_35B_TARGET: (
        Cell(
            why="qwen4_35b MTP1 stage: 1 request x 2 rows, the 8192 x 9 PLE conv over 1577 slots",
            spec=dict(_QWEN4_35B_PLE, n=1, p=2, slot_dtype="int64"),
        ),
        Cell(
            why="qwen4_35b MTP1 stage: 64 requests x 2 rows, slots 0 and 1576 among them",
            spec=dict(_QWEN4_35B_PLE, n=64, p=2, slot_dtype="int64"),
        ),
        Cell(
            why="qwen4_35b MTP3 stage: 1 request x 4 rows, the 8192 x 9 PLE conv over 1577 slots",
            spec=dict(_QWEN4_35B_PLE, n=1, p=4, slot_dtype="int64"),
        ),
        Cell(
            why="qwen4_35b MTP3 stage: 64 requests x 4 rows (256, the largest verify step)",
            spec=dict(_QWEN4_35B_PLE, n=64, p=4, slot_dtype="int64"),
        ),
        Cell(
            why="qwen4_35b MTP1 stage of the n-gram stream only (conv=False): 64 requests x 2 rows",
            spec=dict(_QWEN4_35B_PLE, n=64, p=2, slot_dtype="int64", conv=False),
        ),
        Cell(
            why="qwen4_35b MTP3 stage of the n-gram stream only (conv=False): 64 requests x 4 rows",
            spec=dict(_QWEN4_35B_PLE, n=64, p=4, slot_dtype="int64", conv=False),
        ),
    ),
}
STAGE_CELLS = certified_cells(spec_rollback_stage, STAGE_TARGET_CELLS)

#: The verify steps each target commits beyond the entry's own cells, by target directory. The
#: MTP worker hands `accepted` and `slots` as int32.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    _QWEN4_35B_TARGET: (
        Cell(
            why="qwen4_35b MTP1 commit: 1 request x 2 rows, 10 planes of the 123033-page pool",
            spec=dict(_QWEN4_35B, n=1, p=2),
        ),
        Cell(
            why="qwen4_35b MTP1 commit: 64 requests x 2 rows (128), 10 planes, 8192 x 9 conv",
            spec=dict(_QWEN4_35B, n=64, p=2),
        ),
        Cell(
            why="qwen4_35b MTP3 commit: 1 request x 4 rows, 10 planes of the 123033-page pool",
            spec=dict(_QWEN4_35B, n=1, p=4),
        ),
        Cell(
            why="qwen4_35b MTP3 commit: 64 requests x 4 rows (256, the largest verify step)",
            spec=dict(_QWEN4_35B, n=64, p=4),
        ),
        Cell(
            why="qwen4_35b MTP1 commit reading the pre-step conv rows in place: 64 x 2 rows",
            spec=dict(_QWEN4_35B, n=64, p=2, prev_in_pool=True),
        ),
        Cell(
            why="qwen4_35b MTP3 commit reading the pre-step conv rows in place: 64 x 4 rows",
            spec=dict(_QWEN4_35B, n=64, p=4, prev_in_pool=True),
        ),
    ),
}
CELLS = certified_cells(spec_rollback_commit, TARGET_CELLS)


def _seed(why: str) -> int:
    return zlib.crc32(why.encode()) % 2**31


def _geometry(spec: dict) -> dict:
    g = dict(TP1_GEOMETRY, **spec)
    g.setdefault("state_slots", 2 * spec["n"] + 4)
    return g


def _slots(n: int, state_slots: int, gen: torch.Generator, dtype=torch.int32) -> torch.Tensor:
    """`n` distinct recurrent slots; at an engine-sized pool its first and last among them."""
    if state_slots < n + 2 or n < 2:
        picked = torch.randperm(state_slots - 1, generator=gen)[:n] + 1
    else:
        inner = torch.randperm(state_slots - 2, generator=gen)[: n - 2] + 1
        picked = torch.cat([torch.tensor([0, state_slots - 1]), inner])
        picked = picked[torch.randperm(n, generator=gen)]
    return picked.to(DEV, dtype)


def _ple_pools(g: dict, gen: torch.Generator):
    ngram_pool = torch.randint(0, 1 << 40, (g["state_slots"], g["context"]), generator=gen)
    conv_pool = torch.randn(g["state_slots"], g["channels"], g["state_len"], generator=gen)
    return ngram_pool.to(DEV), conv_pool.to(DEV, torch.bfloat16)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t


def _equal(got: torch.Tensor, want: torch.Tensor, what: str) -> None:
    assert got.dtype == want.dtype and got.shape == want.shape, (what, got.shape, want.shape)
    differ = (_bits(got) != _bits(want)).reshape(got.shape[0], -1).any(dim=1)
    assert not bool(differ.any()), f"{what}: {int(differ.sum())} of {got.shape[0]} rows differ"


class _Planes:
    """One rank's index-K planes, every element at `SENTINEL` until a slot is written."""

    def __init__(self, count: int, pages: int, layout: str):
        if layout == "separate":
            self.buffers = [
                torch.empty(pages, TPB, 1, ROW, dtype=torch.bfloat16, device=DEV)
                for _ in range(count)
            ]
            self.views = list(self.buffers)
        else:
            assert layout == "coalesced", layout
            page = torch.empty(pages, count * PLANE_PAGE, dtype=torch.bfloat16, device=DEV)
            self.buffers = [page]
            self.views = [
                page[:, k * PLANE_PAGE : (k + 1) * PLANE_PAGE].view(pages, TPB, 1, ROW)
                for k in range(count)
            ]
        self.fill()

    def fill(self) -> None:
        for b in self.buffers:
            b.view(torch.int16).fill_(SENTINEL)

    def written(self) -> int:
        """Elements anywhere in the pool that no longer hold the fill."""
        total = 0
        for b in self.buffers:
            for chunk in b.view(torch.int16).reshape(b.shape[0], -1).split(8192):
                total += int((chunk != SENTINEL).sum())
        return total

    def rows(self, pages: torch.Tensor, within: torch.Tensor) -> torch.Tensor:
        return torch.stack([v[pages, within].reshape(-1, ROW) for v in self.views])


class _Step:
    """One verify step's staged state, the pools it commits into, and the trunk's writes."""

    def __init__(self, spec: dict, seed: int):
        g = _geometry(spec)
        self.n, self.p, self.count = spec["n"], spec["p"], spec["planes"]
        # The commit reads the pre-step conv rows from the pool (`conv_prev` None).
        self.prev_in_pool = bool(spec.get("prev_in_pool", False))
        self.planes = _Planes(self.count, g["pool_pages"], g["layout"])
        self.position = torch.empty(g["pool_pages"], TPB, 3, dtype=torch.int32, device=DEV)
        self.ptrs, self.strides = plane_table(self.planes.views)
        gen = torch.Generator().manual_seed(seed)
        self.ngram_pool, self.conv_pool = _ple_pools(g, gen)
        self.g = g
        n, p, rows = self.n, self.p, self.n * self.p
        self.accepted = torch.empty(n, dtype=torch.int32, device=DEV)
        self.slots = torch.empty(n, dtype=torch.int32, device=DEV)
        self.pages = torch.empty(rows, dtype=torch.int64, device=DEV)
        self.within = torch.empty(rows, dtype=torch.int64, device=DEV)
        self.stream = torch.empty(n, g["context"] + p, dtype=torch.int64, device=DEV)
        self.conv_prev = torch.empty(
            n, g["channels"], g["state_len"], dtype=torch.bfloat16, device=DEV
        )
        self.conv_x = torch.empty(n, p, g["channels"], dtype=torch.bfloat16, device=DEV)
        self.position_old = torch.empty(rows, 3, dtype=torch.int32, device=DEV)
        self.index_old = torch.empty(self.count, rows, ROW, dtype=torch.bfloat16, device=DEV)
        self.draw(gen)

    def draw(self, gen: torch.Generator) -> None:
        """Draw every staged input into its buffer (in place, so a captured graph re-reads it)
        and put the trunk's writes at the rows' slots of a freshly filled index and position
        pool."""
        g, n, p = self.g, self.n, self.p
        pool_pages = g["pool_pages"]
        accepted = torch.randint(1, p + 1, (n,), generator=gen)
        accepted[0] = 1
        if n > 1:
            accepted[1] = p
        self.accepted.copy_(accepted)
        self.slots.copy_(_slots(n, g["state_slots"], gen))

        # Request 0 straddles its first two blocks, mapped to the pool's first and last page;
        # every other block of every request gets a page of its own.
        starts = torch.randint(0, MTP_MAX_SEQ_LEN - p + 1, (n,), generator=gen)
        starts[0] = TPB - p // 2
        positions = starts[:, None] + torch.arange(p)[None, :]
        blocks = positions // TPB
        free = torch.randperm(pool_pages - 2, generator=gen) + 1
        page_of = {}
        pages = torch.empty(n, p, dtype=torch.int64)
        for i in range(n):
            for t in range(p):
                key = (i, int(blocks[i, t]))
                if key not in page_of:
                    if i == 0:
                        page_of[key] = 0 if int(blocks[i, t]) == 0 else pool_pages - 1
                    else:
                        page_of[key] = int(free[len(page_of)])
                pages[i, t] = page_of[key]
        self.pages.copy_(pages.reshape(-1))
        self.within.copy_((positions % TPB).reshape(-1))

        rows = n * p
        self.stream.copy_(torch.randint(0, 1 << 40, tuple(self.stream.shape), generator=gen))
        self.conv_prev.copy_(torch.randn(tuple(self.conv_prev.shape), generator=gen))
        self.conv_x.copy_(torch.randn(tuple(self.conv_x.shape), generator=gen))
        self.position_old.copy_(torch.randint(0, 1 << 20, (rows, 3), generator=gen))
        self.index_old.copy_(torch.randn(self.count, rows, ROW, generator=gen))

        # What the trunk wrote at every row: kept where the request accepted the row.
        self.planes.fill()
        self.position.fill_(POSITION_FILL)
        trunk = torch.randn(self.count, rows, ROW, generator=gen).to(DEV, torch.bfloat16)
        for k, view in enumerate(self.planes.views):
            view[self.pages, self.within] = trunk[k].reshape(rows, 1, ROW)
        self.position[self.pages, self.within] = torch.randint(
            0, 1 << 20, (rows, 3), generator=gen
        ).to(DEV, torch.int32)

    def call_args(self, index_old=None) -> tuple:
        return (
            self.accepted,
            self.slots,
            self.ngram_pool,
            self.stream,
            self.conv_pool,
            None if self.prev_in_pool else self.conv_prev,
            self.conv_x,
            self.position,
            self.position_old,
            self.pages,
            self.within,
            self.ptrs,
            self.strides,
            self.index_old if index_old is None else index_old,
        )

    def reference(self):
        return spec_rollback_commit.reference(
            self.accepted,
            self.slots,
            self.ngram_pool,
            self.stream,
            self.conv_pool,
            None if self.prev_in_pool else self.conv_prev,
            self.conv_x,
            self.position,
            self.position_old,
            self.pages,
            self.within,
            self.planes.views,
            self.index_old,
        )

    def snapshot(self):
        return self.ngram_pool.clone(), self.conv_pool.clone(), self.position.clone()

    def check(self, ref, before) -> None:
        """The named slots hold `ref`, bit for bit, and nothing else in any pool moved."""
        ngram, conv, pos, index = ref
        ngram_before, conv_before, pos_before = before
        slots = self.slots.long()
        want = ngram_before.clone()
        want[slots] = ngram
        _equal(self.ngram_pool, want, "n-gram pool")
        want = conv_before.clone()
        want[slots] = conv
        _equal(self.conv_pool, want, "PLE conv pool")
        want = pos_before.clone()
        want[self.pages, self.within] = pos
        _equal(self.position, want, "position plane")
        _equal(self.planes.rows(self.pages, self.within), index, "index-K planes")
        rows = self.n * self.p
        assert self.planes.written() == self.count * rows * ROW, (
            "the commit wrote index-K pool elements outside the rows' slots"
        )


@pytest.mark.parametrize("cell", STAGE_CELLS, ids=[c.why for c in STAGE_CELLS])
def test_stage_cells(cell, certifying) -> None:  # noqa: F811
    certifying(spec_rollback_stage)
    spec = cell.spec
    n, p, conv = spec["n"], spec["p"], spec.get("conv", True)
    g = _geometry(spec)
    gen = torch.Generator().manual_seed(_seed(cell.why))
    ngram_pool, conv_pool = _ple_pools(g, gen)
    slots = _slots(n, g["state_slots"], gen, getattr(torch, spec.get("slot_dtype", "int32")))
    ids = torch.randint(0, VOCAB, (n * p,), generator=gen).to(DEV, torch.int32)
    pools_before = ngram_pool.clone(), conv_pool.clone()
    stream, conv_prev = spec_rollback_stage(ngram_pool, conv_pool, slots, ids, p, conv=conv)
    want_stream, want_prev = spec_rollback_stage.reference(
        ngram_pool, conv_pool, slots, ids, p, conv=conv
    )
    _equal(stream, want_stream, "stream")
    if conv:
        _equal(conv_prev, want_prev, "conv_prev")
    else:
        assert conv_prev is None and want_prev is None, "conv=False stages no conv rows"
    _equal(ngram_pool, pools_before[0], "n-gram pool after the stage")
    _equal(conv_pool, pools_before[1], "PLE conv pool after the stage")


@pytest.mark.parametrize("cell", CELLS, ids=[c.why for c in CELLS])
def test_commit_cells(cell, certifying) -> None:  # noqa: F811
    certifying(spec_rollback_commit)
    step = _Step(cell.spec, _seed(cell.why))
    ref = step.reference()
    before = step.snapshot()
    spec_rollback_commit(*step.call_args())
    torch.cuda.synchronize()
    step.check(ref, before)


@pytest.mark.parametrize(
    "spec",
    [
        dict(spec_rollback_commit.CELLS[-1].spec, pool_pages=4096),
        dict(TARGET_CELLS[_QWEN4_35B_TARGET][-1].spec, pool_pages=4096),
    ],
    ids=["tep4-1024-rows", "qwen4_35b-256-rows-prev-in-pool"],
)
def test_commit_graph_replay_rereads_its_inputs(spec) -> None:
    """One graph captured at a call site's largest verify step, replayed after every staged
    input, slot and page is redrawn in place: what the decode target's captured verify step does
    each iteration. The default target's 1024 rows (128 requests x 8, the 10240 x 9 conv state
    over 1874 slots, 12 planes), and qwen4_35b's 256 (64 requests x 4, the 8192 x 9 conv state over
    1577 slots, 10 planes) reading the pre-step conv rows from the pool, which each replay's
    commit rewrites."""
    step = _Step(spec, 4242)
    args = step.call_args()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        spec_rollback_commit(*args)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        spec_rollback_commit(*args)
    for seed in (7, 8):
        step.draw(torch.Generator().manual_seed(seed))
        ref = step.reference()
        before = step.snapshot()
        graph.replay()
        torch.cuda.synchronize()
        step.check(ref, before)


_GUARD_SPEC = dict(n=8, p=4, planes=12)

#: Argument positions in `_Step.call_args()`.
_STREAM, _PAGES, _PTRS, _STRIDES, _INDEX_OLD = 3, 9, 11, 12, 13


def _strided_index_old(step: _Step, args: list) -> None:
    wide = torch.zeros(step.count, step.n * step.p, 2 * ROW, dtype=torch.bfloat16, device=DEV)
    args[_INDEX_OLD] = wide[..., :ROW]


def _narrow_stream(step: _Step, args: list) -> None:
    args[_STREAM] = args[_STREAM][:, :-1].contiguous()


def _int32_pages(step: _Step, args: list) -> None:
    args[_PAGES] = args[_PAGES].to(torch.int32)


def _short_plane_table(step: _Step, args: list) -> None:
    args[_PTRS], args[_STRIDES] = args[_PTRS][:-1], args[_STRIDES][:-1]


@pytest.mark.parametrize(
    "perturb, message",
    [
        (_strided_index_old, "index_old must be the contiguous"),
        (_narrow_stream, "stream must be the contiguous"),
        (_int32_pages, "pages and within must be int64"),
        (_short_plane_table, "the plane table holds 11 planes and index_old 12"),
    ],
    ids=["strided_index_old", "narrow_stream", "int32_pages", "short_plane_table"],
)
def test_guard_refuses_a_misshapen_staged_input(perturb, message) -> None:
    """Each staged tensor the kernel reads by raw offset, one wrong at a time: `is_valid`
    refuses it before the launch, so no pool is written."""
    step = _Step(_GUARD_SPEC, 31)
    before = step.snapshot()
    args = list(step.call_args())
    perturb(step, args)
    with validating(spec_rollback_commit), pytest.raises(AssertionError, match=message):
        spec_rollback_commit(*args)
    torch.cuda.synchronize()
    for got, want, what in zip(step.snapshot(), before, ("n-gram", "conv", "position")):
        _equal(got, want, f"{what} pool after a refused call")

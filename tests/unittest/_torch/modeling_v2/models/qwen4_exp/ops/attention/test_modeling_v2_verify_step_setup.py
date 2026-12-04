# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test: `verify_step_setup` against the composed ops of the decode target's step setup
(`pos3` copy, `cu_seqlens_from_seq_lens`, `SpeculativeRollback.begin`'s slot arithmetic and
`qsa_rollback_gather`), bitwise, eagerly and replayed from a CUDA graph; and every certified
cell against the entry's own reference, bitwise (all six outputs are copies or integer math).

`TARGET_CELLS` holds the calls of targets whose plane count, request count and pool layout the
entry's own cells do not reach. Those cells run over the engine's layout: the index planes as
views of one coalesced pool at its measured page count, every element a NaN pattern `randn`
never draws except at the slots the step's rows name, with the pool's first and last page among
them, so the last is addressed past 2^31 elements from a plane's base."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_rollback_planes import (  # noqa: E501
    ROW,
    plane_table,
    qsa_rollback_gather,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.verify_step_setup import (  # noqa: E501
    verify_step_setup,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.cu_seqlens_from_seq_lens import (  # noqa: E501
    cu_seqlens_from_seq_lens,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "the verify step setup test requires a CUDA device"

DEV = "cuda"
TPB = 32
PAGES = 96
LAYERS = 12
MAX_BLOCKS = 6


def _case(batch, p, seed, negative=False):
    g = torch.Generator().manual_seed(seed)
    rows = batch * p
    full = torch.randint(0, 1 << 20, (3, 1, rows + 5), generator=g).to(DEV, torch.int32)
    position_ids = full[..., :rows]
    seq_lens = torch.full((batch,), p, dtype=torch.int32, device=DEV)
    slots = torch.randint(0, 64, (batch,), generator=g).to(DEV, torch.int32)
    req = torch.arange(batch).repeat_interleave(p).to(DEV, torch.int32)
    starts = torch.randint(0, MAX_BLOCKS * TPB - p - 20, (batch,), generator=g)
    logical = (starts.repeat_interleave(p) + torch.arange(p).repeat(batch)).to(DEV, torch.int64)
    if negative:
        logical[:p] -= starts[0] + 40  # a padded request: negative positions, one page back
    block_table = torch.randint(0, PAGES, (batch + 3, MAX_BLOCKS + 2), generator=g)
    block_table = block_table.to(DEV, torch.int32)[:, :MAX_BLOCKS]
    planes = [
        torch.randn(PAGES, TPB, 1, 128, generator=g).to(DEV, torch.bfloat16) for _ in range(LAYERS)
    ]
    return position_ids, seq_lens, slots, req, logical, block_table, planes


def _reference(position_ids, seq_lens, slots, req, logical, block_table, ptrs, strides):
    pos3 = torch.empty([3, position_ids.shape[-1]], dtype=torch.int32, device=DEV)
    pos3.copy_(torch.reshape(position_ids, [3, -1]))
    qsl = cu_seqlens_from_seq_lens(seq_lens, torch.int64)
    positions = logical.to(torch.long)
    pages = block_table[req.to(torch.long), positions // TPB].to(torch.long)
    within = positions % TPB
    index = qsa_rollback_gather(ptrs, strides, pages, within, LAYERS)
    return pos3, qsl, slots.to(torch.long), pages, within, index


def _bits(t):
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t


@pytest.mark.parametrize("negative", [False, True], ids=["positions", "negative_positions"])
@pytest.mark.parametrize("batch,p", [(1, 4), (17, 8), (255, 2)])
def test_setup_matches_composed_ops(batch, p, negative):
    position_ids, seq_lens, slots, req, logical, block_table, planes = _case(
        batch, p, batch * 7 + p, negative
    )
    ptrs, strides = plane_table(planes)
    ref = _reference(position_ids, seq_lens, slots, req, logical, block_table, ptrs, strides)
    got = verify_step_setup(
        position_ids, seq_lens, slots, req, logical, block_table, TPB, ptrs, strides, LAYERS
    )
    for a, b in zip(got, ref):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(_bits(a), _bits(b))


def test_setup_zero_length_rows_in_segmentation():
    position_ids, seq_lens, slots, req, logical, block_table, planes = _case(6, 2, 5)
    seq_lens.copy_(torch.tensor([2, 2, 2, 2, 2, 2], dtype=torch.int32))
    seq_lens[3:] = 0
    ptrs, strides = plane_table(planes)
    got = verify_step_setup(
        position_ids, seq_lens, slots, req, logical, block_table, TPB, ptrs, strides, LAYERS
    )
    assert torch.equal(got[1], cu_seqlens_from_seq_lens(seq_lens, torch.int64))


def test_setup_cuda_graph_follows_inputs():
    position_ids, seq_lens, slots, req, logical, block_table, planes = _case(8, 4, 11)
    ptrs, strides = plane_table(planes)
    args = (position_ids, seq_lens, slots, req, logical, block_table, TPB, ptrs, strides, LAYERS)
    verify_step_setup(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = verify_step_setup(*args)
    g = torch.Generator().manual_seed(12)
    for _ in range(3):
        logical.add_(torch.randint(0, 3, logical.shape, generator=g).to(DEV))
        position_ids.add_(1)
        for plane in planes:
            plane.copy_(torch.randn(plane.shape, generator=g).to(DEV, torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        ref = _reference(position_ids, seq_lens, slots, req, logical, block_table, ptrs, strides)
        for a, b in zip(out, ref):
            assert torch.equal(_bits(a), _bits(b))


#: bf16 NaN with a payload: the engine pool's fill.
SENTINEL = 0x7FA5

#: qwen4_35b_a3b_bf16's index planes under its MTP engine, as the stock
#: `Qwen4ExpHybridCacheManager` (KV cache manager V2) allocates them at the gates' options
#: (max_seq_len 5120, max_batch_size 64, max_num_tokens 8192, tokens_per_block 32, no block
#: reuse) and the MTP trunk's device quota: the 10 trunk attention layers' `[32, 1, 128]` planes
#: coalesce into one pool, each plane a `[123033, 32, 1, 128]` view at page stride 40960
#: (10 x 4096), and the block table has `max_blocks_per_seq` 164 columns.
QWEN4_35B_A3B_BF16_PLANES = 10
QWEN4_35B_A3B_BF16_POOL_PAGES = 123033
QWEN4_35B_A3B_BF16_TABLE_COLUMNS = 164
#: The engine's mRoPE positions: a `[3, 1, max_num_tokens]` int32 buffer the step's rows slice.
QWEN4_35B_A3B_BF16_MAX_NUM_TOKENS = 8192
#: The graphs' largest batch; with the CUDA-graph padding dummy's, the recurrent slots.
QWEN4_35B_A3B_BF16_MAX_BATCH = 64


def _qwen4_35b_a3b_bf16_spec(requests: int, p: int) -> dict:
    """A verify step of `requests` x `p` rows (`max_draft_len + 1`) over the engine's pool."""
    return dict(
        batch=requests,
        p=p,
        planes=QWEN4_35B_A3B_BF16_PLANES,
        layout="coalesced",
        pool_pages=QWEN4_35B_A3B_BF16_POOL_PAGES,
        table_columns=QWEN4_35B_A3B_BF16_TABLE_COLUMNS,
        max_num_tokens=QWEN4_35B_A3B_BF16_MAX_NUM_TOKENS,
        state_slots=QWEN4_35B_A3B_BF16_MAX_BATCH + 1,
    )


# The calls each target makes, by target directory under `models/`. qwen4_35b_a3b_bf16's
# decode target calls the entry on every captured verify step: 1..64 requests (its graphs'
# batches) of 2 rows (MTP, depth 1) or 4 (MTP3), its 10 trunk planes; 64 x 4 = 256 rows is the
# envelope's largest.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1": (
        Cell(
            why="qwen4_35b bf16 MTP verify 1 x 2 rows, 10 planes, engine pool",
            spec=_qwen4_35b_a3b_bf16_spec(1, 2),
        ),
        Cell(
            why="qwen4_35b bf16 MTP verify 64 x 2 rows, 10 planes, engine pool",
            spec=_qwen4_35b_a3b_bf16_spec(64, 2),
        ),
        Cell(
            why="qwen4_35b bf16 MTP3 verify 1 x 4 rows, 10 planes, engine pool",
            spec=_qwen4_35b_a3b_bf16_spec(1, 4),
        ),
        Cell(
            why="qwen4_35b bf16 MTP3 verify 64 x 4 = 256 rows (largest), engine pool",
            spec=_qwen4_35b_a3b_bf16_spec(64, 4),
        ),
    ),
}

CELLS = certified_cells(verify_step_setup, TARGET_CELLS)


class _EnginePool:
    """The index planes as the engine's pool holds them: plane k at element 4096 k of a
    `planes` x 4096-element page; every element `SENTINEL` until a slot is written."""

    def __init__(self, planes: int, pages: int):
        page = TPB * ROW
        self.pool = torch.empty(pages, planes * page, dtype=torch.bfloat16, device=DEV)
        self.pool.view(torch.int16).fill_(SENTINEL)
        self.planes = [
            self.pool[:, k * page : (k + 1) * page].view(pages, TPB, 1, ROW) for k in range(planes)
        ]
        self.pages = pages


def _engine_case(spec: dict, seed: int, pool: _EnginePool | None = None):
    """A verify step's inputs as the engine hands them, and the pool with its rows' slots written.

    The last request straddles a page boundary into the table's last column; the first (when
    there are two or more) straddles the first page boundary; the others start anywhere. Every
    (request, column) the rows touch is its own physical page, the pool's first and last among
    them. Positions are the mRoPE buffer's, offset by axis so a swapped axis shows (a
    generation row's three are equal), with a per-request delta as an image request has.
    """
    n, p, cols = spec["batch"], spec["p"], spec["table_columns"]
    rows = n * p
    g = torch.Generator().manual_seed(seed)
    end = cols * TPB  # one past the last position the table addresses
    starts = torch.randint(0, end - p + 1, (n,), generator=g)
    starts[-1] = end - TPB - p // 2
    if n > 1:
        starts[0] = TPB - p // 2
    logical = (starts[:, None] + torch.arange(p)[None, :]).reshape(-1)
    req = torch.arange(n).repeat_interleave(p)

    if pool is None:
        pool = _EnginePool(spec["planes"], spec["pool_pages"])
    block_table = torch.randint(
        0, pool.pages, (QWEN4_35B_A3B_BF16_MAX_BATCH, cols), generator=g, dtype=torch.int64
    )
    touched = sorted(set(zip(req.tolist(), (logical // TPB).tolist())))
    physical = torch.cat(
        [torch.tensor([0, pool.pages - 1]), torch.randperm(pool.pages - 2, generator=g) + 1]
    )
    for (r, c), page in zip(touched, physical[: len(touched)].tolist()):
        block_table[r, c] = page
    block_table = block_table.to(DEV, torch.int32)

    delta = -(torch.rand(n, generator=g) * starts).long()  # positions stay non-negative
    coords = logical + delta.repeat_interleave(p)
    buffer = torch.full((3, 1, spec["max_num_tokens"]), -1, dtype=torch.int32)
    buffer[:, 0, :rows] = coords[None, :] + torch.arange(3)[:, None]
    position_ids = buffer.to(DEV)[..., :rows]
    seq_lens = torch.full((n,), p, dtype=torch.int32, device=DEV)
    slots = torch.randperm(spec["state_slots"], generator=g)[:n].to(DEV, torch.int32)
    req = req.to(DEV, torch.int32)
    logical = logical.to(DEV, torch.int64)

    pages = block_table[req.long(), logical // TPB].long()
    within = logical % TPB
    cuda_g = torch.Generator(device=DEV).manual_seed(seed)
    for t in pool.planes:
        t[pages, within] = torch.randn(rows, 1, ROW, generator=cuda_g, device=DEV).to(t.dtype)
    return (position_ids, seq_lens, slots, req, logical, block_table, TPB), pool


def _build(spec: dict, seed: int):
    """`(args, planes)`: `args` the call's first seven arguments, `planes` the tensors its
    plane table is built from (`spec["planes"]` of them)."""
    if spec.get("layout") == "coalesced":
        args, pool = _engine_case(spec, seed)
        return args, pool.planes
    position_ids, seq_lens, slots, req, logical, block_table, planes = _case(
        spec["batch"], spec["p"], seed
    )
    args = (position_ids, seq_lens, slots, req, logical, block_table, TPB)
    return args, planes[: spec["planes"]]


def _assert_far_page(spec: dict, planes, pages) -> None:
    """An engine-pool cell reads the pool's last page, past 2^31 elements from every plane's
    base, where a 32-bit offset would wrap."""
    if spec.get("layout") != "coalesced":
        return
    last = int(pages.max())
    assert last == spec["pool_pages"] - 1, f"the pool's last page is unread ({last})"
    assert last * planes[0].stride(0) >= 2**31


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:56] for c in CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    """Each cell against the entry's reference: the class docstring's outputs in torch indexing."""
    certifying(verify_step_setup)
    spec = cell.spec
    args, planes = _build(spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    num_planes = spec["planes"]
    ptrs, strides = plane_table(planes)

    got = verify_step_setup(*args, ptrs, strides, num_planes)
    want = verify_step_setup.reference(*args, planes, num_planes)

    batch, rows = spec["batch"], spec["batch"] * spec["p"]
    shapes = [(3, rows), (batch + 1,), (batch,), (rows,), (rows,), (num_planes, rows, ROW)]
    dtypes = [torch.int32, torch.int64, torch.int64, torch.int64, torch.int64, torch.bfloat16]
    for a, b, shape, dtype in zip(got, want, shapes, dtypes):
        assert a.dtype == b.dtype == dtype and tuple(a.shape) == tuple(b.shape) == shape
        assert a.is_contiguous()
        assert torch.equal(_bits(a), _bits(b))
    assert not bool((got[5].view(torch.int16) == SENTINEL).any()), "a row read an unwritten slot"
    _assert_far_page(spec, planes, got[3])


_GRAPH_CELLS = [
    c for c in TARGET_CELLS["qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1"] if c.spec["batch"] == 64
]


@pytest.mark.parametrize("cell", _GRAPH_CELLS, ids=[c.why[:56] for c in _GRAPH_CELLS])
def test_cuda_graph_replay_on_an_engine_pool(cell) -> None:
    """Captured at the target's largest batch over the engine pool, as its verify steps are; each
    replay recomputes from a fresh step copied into the captured inputs."""
    spec = cell.spec
    seed = zlib.crc32(cell.why.encode()) % 2**31
    args, pool = _engine_case(spec, seed)
    ptrs, strides = plane_table(pool.planes)
    tail = (ptrs, strides, spec["planes"])
    verify_step_setup(*args, *tail)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = verify_step_setup(*args, *tail)
    for k in range(1, 4):
        fresh, _ = _engine_case(spec, seed + k, pool)
        for captured, new in zip(args[:-1], fresh[:-1]):
            captured.copy_(new)
        graph.replay()
        torch.cuda.synchronize()
        want = verify_step_setup.reference(*args, pool.planes, spec["planes"])
        for a, b in zip(out, want):
            assert torch.equal(_bits(a), _bits(b))

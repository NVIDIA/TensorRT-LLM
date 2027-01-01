# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the cute_dsl_ds_mla_sparse_decode entry.

Against `reference`: the kernel computes in bf16 (query, dequantized keys, P) with fp32
accumulation; the reference is fp32 throughout. Band: relative L2 per (row, head) under 1e-2
and the whole call under 4e-3 -- bf16's 2^-8 relative step, softened by the 512-wide sums;
flash_mla_sparse_decode's band, derived the same way, since the arithmetic is FlashMLA's.

Against flash_mla_sparse_decode, the kernel the targets ran before, on identical inputs (its
query padded to 64 heads): bit-identical wherever the two split a row's selections alike --
FlashMLA's own scheduler output is read back to show the partition is the same -- and, at the
split this entry dispatches, within the same band of each other.

The "1M" cells and `test_bitwise_equal_to_flash_mla_at_1m_where_it_splits_alike` run the 1M
config's pools on the device (`_pool_1m`): every byte 0xFF (NaN as e4m3, as a tile's fp32 scale
and as bf16 rope) but one owner row of the pages 16 decode sequences hold, keys up to 1048576,
those pages at the pool's top so the slots read pass 2**31 bytes; every output row is first
checked finite (a key read from anywhere else turns its row NaN), then gated as above.
"""

import contextlib
import math
import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _ds_mla_sparse_decode_kernel as kernel,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention import (
    cute_dsl_ds_mla_sparse_decode as ds_mla_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_ds_mla_sparse_decode import (  # noqa: E501
    GLOBAL_SPLITS,
    SPLITS,
    CompiledDsMlaSparseDecode,
    _coop_direct_vup_key,
    _coop_direct_vup_modes,
    _pick_low_row_direct_splits,
    build,
    pick_vup_blocks,
    splits_for,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_ds_mla_sparse_decode import (  # noqa: E501
    cute_dsl_ds_mla_sparse_decode as op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_ds_mla_sparse_decode import (  # noqa: E501
    cute_dsl_ds_mla_sparse_decode_vup as vup_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_decode import (  # noqa: E501
    flash_mla_sparse_decode as flash_op,
)
from tensorrt_llm.flash_mla import get_mla_metadata

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401 — needs the path declared above

from ._ds_mla_pool import ds_mla_rows  # noqa: E402


@pytest.fixture(autouse=True)
def _require_cuda(request: pytest.FixtureRequest) -> None:
    if request.node.get_closest_marker("cpu_only") is not None:
        return
    assert torch.cuda.is_available(), "cute_dsl_ds_mla_sparse_decode requires a CUDA device"


SCALE = 128**-0.5
BLOCKS = 2048 // 64  # FlashMLA's 64-token blocks per row
_COMPILED = {}


def _compiled(heads):
    dev = torch.cuda.current_device()
    if (dev, heads) not in _COMPILED:
        _COMPILED[dev, heads] = build(dev, num_heads=heads)
    return _COMPILED[dev, heads]


def _build(spec, seed):
    g = torch.Generator().manual_seed(seed)
    rows, page, owners, pages = spec["rows"], spec["page_size"], spec["owners"], spec["pages"]
    blocks = math.ceil(pages / owners) + 1
    kv = ds_mla_rows(blocks * owners * page, g, nope=spec.get("nope", False))
    kv = kv.view(blocks * owners, page, 1, 656)
    row = 1
    kv_len = spec["kv_len"]
    per_seq = math.ceil(kv_len / page)
    idx = torch.full((rows, spec["topk"]), -1, dtype=torch.int32)
    for r in range(rows):
        blk = torch.randint(0, blocks, (per_seq,), generator=g)
        pos = torch.randperm(kv_len, generator=g)[: min(kv_len, spec["topk"])]
        slots = (blk[pos // page] * owners + row) * page + pos % page
        if spec.get("holes"):
            slots[torch.rand(slots.shape, generator=g) < 0.2] = -1
        idx[r, : slots.numel()] = slots.int()
    heads = spec["heads"]
    q = torch.zeros(rows, spec.get("h_q", heads), 576)
    q[:, :heads] = torch.randn(rows, heads, 576, generator=g)
    if spec.get("nope"):
        q[..., 512:] = 0
    out = torch.full((rows, heads, 512), float("nan"), dtype=torch.bfloat16)
    return q.to(torch.bfloat16).cuda(), kv.cuda(), idx.cuda(), out.cuda()


def _gate(out, ref):
    o, r = out.float(), ref.float()
    per = (o - r).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-30)
    whole = float((o - r).norm() / r.norm().clamp_min(1e-30))
    assert float(per.max()) < 1e-2 and whole < 4e-3, (float(per.max()), whole)


# ---- the 1M config's pools, on the device

#: Pool rows drawn per batch while writing the sequences' pages.
_DRAW_ROWS = 1 << 18
#: The step scratch a `q_offset` cell's views come from.
_STEP_ROWS = 32768


def _lens_1m(kv_len: int) -> list[int]:
    """The 16 decode sequences' key counts: `kv_len`, one 31 keys short, its 1/8, 1/16 and 1/32
    plus one, rows across the sub-chunk sizes, around top-k 2048 and down to one key. At 1048576
    they hold 2364359 keys on 73898 pages, distinct on every 1M pool."""
    spread = (kv_len, kv_len - 31, kv_len // 8 + 1, kv_len // 16 + 1, kv_len // 32 + 1, 16385,
              9217, 4097, 2049, 2048, 2047, 1025, 700, 257, 33, 1)  # fmt: skip
    return [max(1, min(kv_len, n)) for n in spread]


def _draw_rows(n: int, g: torch.Generator, nope: bool) -> torch.Tensor:
    """`ds_mla_rows` drawn on g's device: e4m3 codes, power-of-two tile scales, bf16 rope."""
    dev = g.device
    codes = ((torch.rand(n, 512, generator=g, device=dev) * 2 - 1) * 448).to(torch.float8_e4m3fn)
    scale = torch.exp2(torch.randint(-13, 1, (n, 4), generator=g, device=dev).float())
    rope = torch.zeros(n, 64, device=dev) if nope else torch.randn(n, 64, generator=g, device=dev)
    rope = (rope * 3).to(torch.bfloat16)
    return torch.cat([codes.view(torch.uint8), scale.view(torch.uint8), rope.view(torch.uint8)], 1)


def _pool_1m(spec, g) -> SimpleNamespace:
    """The pool `[blocks * owners, page, 1, 656]`, every byte 0xFF but the owner row (63's last,
    or 35 on a NoPE layer) of the 16 sequences' pages: with `far` the pool's top pages,
    distinct, the first sequence's last page on the top block; else drawn over the pool."""
    dev = g.device
    blocks, owners, page = spec["blocks"], spec["owners"], spec["page_size"]
    lens = _lens_1m(spec["kv_len"])
    counts = [-(-n // page) for n in lens]
    need = sum(counts)
    row = 35 if spec.get("nope") else owners - 1
    pool = torch.full((blocks, owners, page, 656), 0xFF, dtype=torch.uint8, device=dev)
    if spec.get("far"):
        assert need <= blocks, (need, blocks)
        pages = blocks - need + torch.randperm(need, generator=g, device=dev)
        top, last = int((pages == blocks - 1).nonzero()[0, 0]), counts[0] - 1
        pages[[top, last]] = pages[[last, top]]
    else:
        pages = torch.randint(0, blocks, (need,), generator=g, device=dev)
    step = _DRAW_ROWS // page
    for lo in range(0, need, step):
        part = pages[lo : lo + step]
        pool[part, row] = _draw_rows(part.numel() * page, g, spec.get("nope", False)).view(
            -1, page, 656
        )
    first = torch.tensor([0, *counts[:-1]], device=dev).cumsum(0)
    last_slot = (int(pages[counts[0] - 1]) * owners + row) * page + (lens[0] - 1) % page
    return SimpleNamespace(
        kv=pool.view(-1, page, 1, 656), pages=pages, first=first, lens=lens, row=row,
        last_slot=last_slot,
    )  # fmt: skip


def _selections_1m(spec, pool: SimpleNamespace, rows: int, g) -> torch.Tensor:
    """int32 `[rows, topk]` slots of decode rows, row r one of sequence r % 16 at its last
    position p: below topk keys every key 0..p then -1; else topk distinct keys, one in each of
    topk equal strata of [0, p], p itself the last. Each row's valid keys in a random order, -1
    last, each key's slot through its sequence's pages."""
    dev = g.device
    topk, page, owners = spec["topk"], spec["page_size"], spec["owners"]
    req = torch.arange(rows, device=dev) % 16
    pos = torch.tensor(pool.lens, device=dev)[req] - 1
    n_keys = pos[:, None] + 1
    col = torch.arange(topk + 1, device=dev)[None]
    edge = col * n_keys // topk
    draw = (
        edge[:, :-1]
        + (torch.rand(rows, topk, generator=g, device=dev) * (edge[:, 1:] - edge[:, :-1])).long()
    )
    draw[:, -1] = pos
    short = torch.where(col[:, :-1] < n_keys, col[:, :-1], -1)
    sel = torch.where(n_keys > topk, draw, short)
    sel = sel.gather(1, (torch.rand(sel.shape, generator=g, device=dev) + (sel < 0)).argsort(1))
    key = sel.clamp_min(0)
    slot = (pool.pages[pool.first[req][:, None] + key // page] * owners + pool.row) * page
    slot = torch.where(sel >= 0, slot + key % page, -1)
    assert int(slot.max()) < 2**31
    return slot.to(torch.int32)


def _queries_1m(rows: int, spec, g, scratch: int = 0) -> torch.Tensor:
    """bf16 `[rows, h_q, 576]`, the first `heads` heads drawn and the rest zero (rope zero on a
    NoPE layer); with `scratch`, the tail view of a scratch that many rows long."""
    total = max(rows, scratch)
    q = torch.zeros(total, spec["h_q"], 576, dtype=torch.bfloat16, device=g.device)
    q[:, : spec["heads"]] = torch.randn(total, spec["heads"], 576, generator=g, device=g.device)
    if spec.get("nope"):
        q[..., 512:] = 0
    return q[total - rows :]


def _check_1m(q, kv, idx, out) -> None:
    bad = ~torch.isfinite(out.float()).flatten(1).all(1)
    assert not bool(bad.any()), f"{int(bad.sum())} of {out.shape[0]} rows read an unheld byte"
    _gate(out, op.reference(q, kv, idx, SCALE, out))


def _run_1m(spec, seed) -> None:
    """A "1M" cell: per batch, the decode rows' slots over the device pool, `layers` calls into
    a NaN-filled `out` (tail views with `q_offset`, the rows ahead left alone), every row finite
    and in the band; with `captured`, the batch captured, replayed on new queries and slots, and
    the replay bitwise an eager call."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    pool = _pool_1m(spec, g)
    print(
        f"\n  pool of {spec['blocks']} blocks ({pool.kv.numel() / 1e9:.1f} GB), the first "
        f"sequence's last key at slot {pool.last_slot} (byte {pool.last_slot * 656:.4g})"
    )
    compiled = _compiled(spec["heads"])
    scratch = _STEP_ROWS if "q_offset" in spec else 0
    for b in spec.get("graph_batches", (spec["rows"],)):
        idx = _selections_1m(spec, pool, b, g)
        if spec.get("far"):
            assert int(idx.max()) == pool.last_slot, (int(idx.max()), pool.last_slot)
            assert int(idx.max()) * 656 >= 2**31
        q = _queries_1m(b, spec, g, scratch)
        out_buf = torch.full((max(b, scratch), spec["heads"], 512), -1, dtype=torch.int16)
        out_buf = out_buf.cuda().view(torch.bfloat16)
        out = out_buf[out_buf.shape[0] - b :]
        if scratch:
            assert out_buf.shape[0] - b == spec["q_offset"]
        for _ in range(spec["layers"]):
            op(q, pool.kv, idx, SCALE, out, compiled=compiled)
        _check_1m(q, pool.kv, idx, out)
        if scratch:
            ahead = out_buf[: spec["q_offset"]].view(torch.int16)
            assert bool((ahead == -1).all()), "the call wrote ahead of its view"
        if not spec.get("captured"):
            continue
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            op(q, pool.kv, idx, SCALE, out, compiled=compiled)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(spec["layers"]):
                op(q, pool.kv, idx, SCALE, out, compiled=compiled)
        q.copy_(_queries_1m(b, spec, g))
        idx.copy_(_selections_1m(spec, pool, b, g))
        out.view(torch.int16).fill_(-1)
        graph.replay()
        torch.cuda.synchronize()
        _check_1m(q, pool.kv, idx, out)
        eager = op(q, pool.kv, idx, SCALE, torch.empty_like(out), compiled=compiled)
        assert torch.equal(eager.view(torch.int16), out.view(torch.int16)), "replay != eager"
        del graph


def _build_direct(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows, heads, page, owners = spec["rows"], spec["heads"], spec["page_size"], spec["owners"]
    kv_len, topk = spec["kv_len"], spec["topk"]
    blocks = math.ceil(spec["pages"] / owners) + 1
    kv = _draw_rows(blocks * owners * page, g, nope=spec.get("nope", False)).view(
        blocks * owners, page, 1, 656
    )
    per_seq = math.ceil(kv_len / page)
    block_table = torch.randint(
        0, blocks, (rows, per_seq), generator=g, device="cuda", dtype=torch.int32
    )
    req_id = torch.arange(rows, dtype=torch.int32, device="cuda")
    idx = torch.full((rows, topk), -1, dtype=torch.int32, device="cuda")
    for r in range(rows):
        pos = torch.randperm(kv_len, generator=g, device="cuda")[: min(kv_len, topk)].int()
        if spec.get("holes"):
            pos[torch.rand(pos.shape, generator=g, device="cuda") < 0.2] = -1
        idx[r, : pos.numel()] = pos
    q = torch.zeros(rows, spec.get("h_q", heads), 576, device="cuda")
    q[:, :heads] = torch.randn(rows, heads, 576, generator=g, device="cuda")
    if spec.get("nope"):
        q[..., 512:] = 0
    out = torch.full((rows, heads, 512), float("nan"), dtype=torch.bfloat16, device="cuda")
    kw = dict(
        req_id=req_id,
        block_table=block_table,
        block_size=page,
        stride_factor=owners * page,
        layer_id=1,
    )
    return q.to(torch.bfloat16), kv, idx, out, kw


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param(c, marks=[pytest.mark.post_merge] if c.spec.get("large") else [])
        for c in op.CELLS
    ],
    ids=lambda c: c.why[:60],
)
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    spec = cell.spec
    seed = zlib.crc32(cell.why.encode())
    if "blocks" in spec:
        try:
            _run_1m(spec, seed)
        finally:
            torch.cuda.empty_cache()
        return
    if spec.get("direct"):
        q, kv, idx, out, kw = _build_direct(spec, seed)
    else:
        q, kv, idx, out = _build(spec, seed)
        kw = {}
    compiled = _compiled(spec["heads"])
    for _ in range(spec["layers"]):
        op(q, kv, idx, SCALE, out, compiled=compiled, **kw)
    _gate(out, op.reference(q, kv, idx, SCALE, out, **kw))
    if spec.get("captured"):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            op(q, kv, idx, SCALE, out, compiled=compiled, **kw)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(spec["layers"]):
                op(q, kv, idx, SCALE, out, compiled=compiled, **kw)
        if spec.get("direct"):
            q2, kv2, idx2, _, kw2 = _build_direct(spec, seed + 1)
            kw["block_table"].copy_(kw2["block_table"])
        else:
            q2, kv2, idx2, _ = _build(spec, seed + 1)
        q.copy_(q2), kv.copy_(kv2), idx.copy_(idx2)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        _gate(out, op.reference(q, kv, idx, SCALE, out, **kw))


def _flash_mla(q, kv, idx, heads):
    """flash_mla_sparse_decode on the same inputs, the query padded to 64 heads; its output
    and the per-row partition its scheduler chose, as (first block, end block) ranges."""
    rows = q.shape[0]
    q64 = torch.zeros(rows, 64, 576, dtype=q.dtype, device=q.device)
    q64[:, :heads] = q[:, :heads]
    out = torch.empty(rows, heads, 512, dtype=torch.bfloat16, device=q.device)
    meta = get_mla_metadata()[0]
    flash_op(q64, kv, idx, meta, SCALE, out)
    parts = {r: [] for r in range(rows)}
    for b_req, e_req, b_blk, e_blk, *_ in meta.tile_scheduler_metadata.cpu().tolist():
        for r in range(b_req, min(e_req, rows - 1) + 1):
            lo = b_blk if r == b_req else 0
            hi = e_blk if r == e_req else BLOCKS
            if hi > lo:
                parts[r].append((lo, hi))
    return out, {r: sorted(v) for r, v in parts.items()}


def _uniform(ns):
    return [(k * BLOCKS // ns, (k + 1) * BLOCKS // ns) for k in range(ns)]


_ALIGNED = dict(topk=2048, kv_len=9000, page_size=32, owners=63, pages=512, layers=1)


@pytest.mark.parametrize(
    "rows,heads,ns,extra",
    [
        (16, 16, 8, {}),
        (32, 16, 4, {}),
        (64, 16, 2, {}),
        (128, 16, 1, {}),
        (16, 8, 8, {}),
        (32, 8, 4, {}),
        (64, 8, 2, {}),
        (128, 8, 1, {}),
        (64, 16, 2, dict(holes=True)),
        (32, 8, 4, dict(holes=True, kv_len=1500)),
        (16, 16, 8, dict(nope=True)),
        (128, 16, 1, dict(h_q=64)),
    ],
)
def test_bitwise_equal_to_flash_mla_where_it_splits_alike(rows, heads, ns, extra) -> None:
    """FlashMLA's scheduler gives a 2048-selection row 32 blocks + 5 of overhead and every
    partition ceil(37 rows / 152) + 5: at 16, 32, 64 and 128 rows that cuts each row into 8,
    4, 2 and 1 equal parts. Run at that split, this kernel must reproduce FlashMLA's output
    bit for bit: same conversions, same accumulators, same summation orders."""
    if torch.cuda.get_device_properties(0).multi_processor_count != 152:
        pytest.skip("the partitions coincide at these batches on 152 SMs")
    spec = dict(_ALIGNED, rows=rows, heads=heads, **extra)
    q, kv, idx, out = _build(spec, rows * 31 + heads)
    ref_out, parts = _flash_mla(q, kv, idx, heads)
    assert all(p == _uniform(ns) for p in parts.values()), parts[0]
    kernel.launch(_compiled(heads).fns[ns], q, kv, idx, out, SCALE)
    torch.cuda.synchronize()
    diff = int((out.view(torch.int16) != ref_out.view(torch.int16)).sum())
    assert diff == 0, f"{diff} of {out.numel()} outputs differ from FlashMLA's"


@pytest.mark.parametrize(
    "rows,heads,ns,h_q",
    [
        (16, 16, 8, 16),
        (32, 16, 4, 16),
        (64, 16, 2, 16),
        (128, 16, 1, 16),
        (16, 8, 8, 8),
        (32, 8, 4, 8),
        (64, 8, 2, 8),
        (128, 8, 1, 8),
        (16, 16, 8, 64),
    ],
)
def test_bitwise_equal_to_flash_mla_at_1m_where_it_splits_alike(rows, heads, ns, h_q) -> None:
    """At the 1M config's shapes -- the boot pool (74183 blocks, slots past 2**31 bytes, the
    pool's top slot read), keys up to 1048576 down to one, -1 tails -- FlashMLA's scheduler
    still cuts every row of a 16 / 32 / 64 / 128-row batch into 8 / 4 / 2 / 1 equal parts (read
    back from its metadata), and this kernel run at that split reproduces its output bit for
    bit, at 16 and 8 heads and reading 16 of a 64-head query."""
    if torch.cuda.get_device_properties(0).multi_processor_count != 152:
        pytest.skip("the partitions coincide at these batches on 152 SMs")
    spec = dict(op.CELLS[0].spec, **dict(
        topk=2048, kv_len=1048576, page_size=32, owners=63, blocks=74183, far=True,
        heads=heads, h_q=h_q,
    ))  # fmt: skip
    g = torch.Generator(device="cuda").manual_seed(rows * 131 + heads + h_q)
    try:
        pool = _pool_1m(spec, g)
        idx = _selections_1m(spec, pool, rows, g)
        assert int(idx.max()) == pool.last_slot and pool.last_slot * 656 >= 2**31
        q = _queries_1m(rows, spec, g)
        ref_out, parts = _flash_mla(q, pool.kv, idx, heads)
        assert all(p == _uniform(ns) for p in parts.values()), parts[0]
        out = torch.full((rows, heads, 512), float("nan"), dtype=torch.bfloat16, device="cuda")
        kernel.launch(_compiled(heads).fns[ns], q, pool.kv, idx, out, SCALE)
        torch.cuda.synchronize()
        _check_1m(q, pool.kv, idx, out)
        diff = int((out.view(torch.int16) != ref_out.view(torch.int16)).sum())
        assert diff == 0, f"{diff} of {out.numel()} outputs differ from FlashMLA's"
    finally:
        torch.cuda.empty_cache()


@pytest.mark.parametrize("heads", [16, 8])
@pytest.mark.parametrize("rows", [1, 4, 16, 24, 64, 200])
def test_matches_flash_mla_at_the_dispatched_split(rows, heads) -> None:
    """At the split this entry dispatches the partition can differ from FlashMLA's (32
    one-block splits at 1-4 rows, mixed ones at 200): the same arithmetic over a different
    split of the selections. Both stay in the reference band, and in it of each other."""
    spec = dict(_ALIGNED, rows=rows, heads=heads)
    q, kv, idx, out = _build(spec, rows * 7 + heads)
    compiled = _compiled(heads)
    op(q, kv, idx, SCALE, out, compiled=compiled)
    ref_out, _ = _flash_mla(q, kv, idx, heads)
    assert splits_for(rows, compiled) in (*SPLITS, *GLOBAL_SPLITS)
    ref = op.reference(q, kv, idx, SCALE, out)
    _gate(out, ref)
    _gate(ref_out, ref)
    _gate(out, ref_out)


def test_is_valid_refuses_padded_heads_and_strided_queries() -> None:
    spec = dict(_ALIGNED, rows=2, heads=16)
    q, kv, idx, out = _build(spec, 1)
    compiled = _compiled(16)
    op.is_valid(q, kv, idx, SCALE, out, compiled=compiled)
    q64 = torch.zeros(2, 64, 576, dtype=q.dtype, device=q.device)
    out64 = torch.empty(2, 64, 512, dtype=out.dtype, device=out.device)
    with pytest.raises(ValueError, match="heads"):
        op.is_valid(q64, kv, idx, SCALE, out64, compiled=compiled)
    with pytest.raises(ValueError, match="contiguous"):
        op.is_valid(q64[:, :16], kv, idx, SCALE, out, compiled=compiled)


def _small_poisoned_global_inputs(
    rows: int, heads: int, nope: bool, seed: int
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[torch.Tensor],
    torch.Generator,
]:
    """Two legal page owners; every other owner's FP8/scale/BF16 bytes are NaN."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    blocks, owners, page = 67, 63, 32
    pool = torch.full((blocks, owners, page, 656), 255, dtype=torch.uint8, device="cuda")
    legal = []
    for owner in (35 if nope else 62, 49):
        slots = (
            (torch.arange(blocks, device="cuda")[:, None] * owners + owner) * page
            + torch.arange(page, device="cuda")[None]
        ).flatten()
        pool.view(-1, 656)[slots] = _draw_rows(slots.numel(), gen, nope)
        legal.append(slots)
    q_parent = torch.randn(rows + 3, heads, 576, device="cuda", generator=gen).bfloat16()
    if nope:
        q_parent[..., 512:] = 0
    out_parent = torch.full(
        (rows + 3, heads, 512), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    indices = torch.full((rows, 2048), -1, device="cuda", dtype=torch.int32)
    return (
        q_parent[3:],
        pool.view(-1, page, 1, 656),
        indices,
        out_parent[3:],
        out_parent,
        legal,
        gen,
    )


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7, 8, 16])
@pytest.mark.parametrize("nope", [False, True])
def test_global_split_boundaries_and_dynamic_graph(heads: int, rows: int, nope: bool) -> None:
    """Global partials preserve owner, hole, offset and dynamic graph output contracts."""
    q, kv, idx, out, parent, legal, gen = _small_poisoned_global_inputs(rows, heads, nope, 7241)
    fns = kernel._compile_global_variant(heads, 16, torch.cuda.current_device())
    workspace = torch.full((rows, 16, heads, 516), float("nan"), device="cuda", dtype=torch.float32)
    counts = (0, 1, 31, 32, 33, 2047, 2048)
    for start in (0, 4):
        idx.fill_(-1)
        for row in range(rows):
            count = counts[(start + row) % len(counts)]
            columns = torch.randperm(2048, generator=gen, device="cuda")[:count]
            slots = legal[row % 2]
            picks = torch.randperm(slots.numel() - 1, generator=gen, device="cuda")[:count]
            if count:
                picks[-1] = slots.numel() - 1
            idx[row, columns] = slots[picks].int()
        kernel._launch_global(fns, q, kv, idx, out, SCALE, workspace)
        _gate(out, op.reference(q, kv, idx, SCALE, out))
        assert bool(torch.isfinite(out).all())
        assert bool(torch.isnan(parent[:3]).all())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernel._launch_global(fns, q, kv, idx, out, SCALE, workspace)
    for replay in range(100):
        q.copy_(torch.randn(q.shape, generator=gen, device="cuda", dtype=q.dtype))
        if nope:
            q[..., 512:] = 0
        idx.copy_(idx.roll(1, dims=-1))
        slots = legal[replay % 2][:32]
        kv.view(-1, 656)[slots] = _draw_rows(slots.numel(), gen, nope)
        out.fill_(float("nan"))
        workspace.fill_(float("nan"))
        graph.replay()
        _gate(out, op.reference(q, kv, idx, SCALE, out))
        assert bool(torch.isfinite(out).all())
    assert bool(torch.isnan(parent[:3]).all())


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("use_wrapper", [False, True])
def test_global_split_concurrent_graph_workspaces(heads: int, use_wrapper: bool) -> None:
    """A shared compiled variant runs independent stream/graph workspaces without cross-talk."""
    rows = 4
    fns = kernel._compile_global_variant(heads, 16, torch.cuda.current_device())
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
    inputs = [_small_poisoned_global_inputs(rows, heads, False, seed) for seed in (42, 314)]
    workspaces = [
        torch.empty(rows, 16, heads, 516, device="cuda", dtype=torch.float32) for _ in streams
    ]
    for data in inputs:
        q, kv, idx, out, _, legal, _ = data
        idx.copy_(legal[0][:2048].int()[None].expand(rows, -1))
    for stream, graph, data, scratch in zip(streams, graphs, inputs, workspaces):
        q, kv, idx, out, *_ = data
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            if use_wrapper:
                op(q, kv, idx, SCALE, out, compiled=_compiled(heads))
            else:
                kernel._launch_global(fns, q, kv, idx, out, SCALE, scratch)
        with torch.cuda.graph(graph, stream=stream):
            if use_wrapper:
                op(q, kv, idx, SCALE, out, compiled=_compiled(heads))
            else:
                kernel._launch_global(fns, q, kv, idx, out, SCALE, scratch)
    for replay in range(100):
        for stream, graph, data, scratch in zip(streams, graphs, inputs, workspaces):
            q, _, idx, out, _, _, gen = data
            with torch.cuda.stream(stream):
                q.copy_(torch.randn(q.shape, generator=gen, device="cuda", dtype=q.dtype))
                idx.copy_(idx.roll(1, dims=-1))
                out.fill_(float("nan"))
                scratch.fill_(float("nan"))
                graph.replay()
        torch.cuda.synchronize()
        for q, kv, idx, out, parent, *_ in inputs:
            _gate(out, op.reference(q, kv, idx, SCALE, out))
            assert bool(torch.isfinite(out).all())
            assert bool(torch.isnan(parent[:3]).all())


@pytest.mark.post_merge
@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("nope", [False, True])
def test_global_split_at_1m_large_address(heads: int, nope: bool) -> None:
    """The candidate reads a real 1M pool's far owner slots beyond 32-bit byte addresses."""
    rows = 4 if heads == 8 else 16
    spec = dict(
        op.CELLS[0].spec,
        topk=2048,
        kv_len=1048576,
        page_size=32,
        owners=63,
        blocks=74183,
        far=True,
        heads=heads,
        h_q=heads,
        nope=nope,
    )
    gen = torch.Generator(device="cuda").manual_seed(heads * 131 + int(nope))
    try:
        pool = _pool_1m(spec, gen)
        indices = _selections_1m(spec, pool, rows, gen)
        assert int(indices.max()) * 656 > 2**32
        q = _queries_1m(rows, spec, gen)
        out = torch.empty(rows, heads, 512, device="cuda", dtype=torch.bfloat16)
        scratch = torch.empty(rows, 16, heads, 516, device="cuda", dtype=torch.float32)
        fns = kernel._compile_global_variant(heads, 16, torch.cuda.current_device())
        kernel._launch_global(fns, q, pool.kv, indices, out, SCALE, scratch)
        _check_1m(q, pool.kv, indices, out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            kernel._launch_global(fns, q, pool.kv, indices, out, SCALE, scratch)
        q.copy_(_queries_1m(rows, spec, gen))
        indices.copy_(_selections_1m(spec, pool, rows, gen))
        out.fill_(float("nan"))
        scratch.fill_(float("nan"))
        graph.replay()
        _check_1m(q, pool.kv, indices, out)
    finally:
        torch.cuda.empty_cache()


@pytest.mark.parametrize(
    "num_sms,global_fns,global_rows",
    [(212, (None, None), range(1, 9)), (100, (None, None), range(1, 7)), (212, None, ())],
)
def test_global_split_row_gate(num_sms, global_fns, global_rows) -> None:
    """Rows up to GLOBAL_MAX_ROWS run global16 while their CTAs fit in one wave of the SMs;
    every other call keeps the cluster split."""
    compiled = CompiledDsMlaSparseDecode(
        device_index=0, num_heads=8, num_sms=num_sms, fns={}, global_fns=global_fns
    )
    for rows in range(33):
        expected = GLOBAL_SPLITS[0] if rows in global_rows else kernel.pick_splits(rows, num_sms)
        assert splits_for(rows, compiled) == expected
    if num_sms == 212 and global_fns is not None:
        gb300 = CompiledDsMlaSparseDecode(
            device_index=0,
            num_heads=16,
            num_sms=152,
            fns={},
            global_direct_fns={ns: (None, None) for ns in GLOBAL_SPLITS},
        )
        assert _pick_low_row_direct_splits(1, gb300, allow_ns8=True) == 32
        assert _pick_low_row_direct_splits(4, gb300, allow_ns8=True) == 32
        assert _pick_low_row_direct_splits(5, gb300, allow_ns8=True) == 16
        assert _pick_low_row_direct_splits(8, gb300, allow_ns8=True) == 16
        assert _pick_low_row_direct_splits(12, gb300, allow_ns8=True) == 8
        assert _pick_low_row_direct_splits(19, gb300, allow_ns8=True) == 8
        assert _pick_low_row_direct_splits(20, gb300, allow_ns8=True) == 4
        assert _pick_low_row_direct_splits(38, gb300, allow_ns8=True) == 4
        assert _pick_low_row_direct_splits(39, gb300, allow_ns8=True) is None
        assert kernel.pick_splits(15, 152) == 8
        assert kernel.pick_splits(16, 152) == 4
        assert kernel.pick_splits(38, 152) == 4
        assert kernel.pick_splits(40, 152) == 2
        assert pick_vup_blocks(1, 16, 152) == 8
        assert pick_vup_blocks(2, 16, 152) == 8
        assert pick_vup_blocks(4, 16, 152) == 4
        assert pick_vup_blocks(8, 16, 152) == 2
        assert pick_vup_blocks(12, 16, 152) == 2
        assert pick_vup_blocks(4, 8, 152) == 8
        assert pick_vup_blocks(8, 8, 152) == 4
        assert pick_vup_blocks(16, 8, 152) == 2
        assert _coop_direct_vup_modes(4) == ((32, False),)
        assert _coop_direct_vup_modes(8) == ((32, True), (32, False))
        assert _coop_direct_vup_modes(16) == ((32, True),)
        assert _coop_direct_vup_key(4, 4, 32) == (32, False)
        assert _coop_direct_vup_key(4, 8, 16) is None
        assert _coop_direct_vup_key(4, 16, 8) is None
        assert _coop_direct_vup_key(4, 20, 4) is None
        assert _coop_direct_vup_key(8, 1, 32) == (32, True)
        assert _coop_direct_vup_key(8, 4, 32) == (32, False)
        assert _coop_direct_vup_key(8, 8, 16) is None
        assert _coop_direct_vup_key(8, 12, 8) is None
        assert _coop_direct_vup_key(8, 15, 8) is None
        assert _coop_direct_vup_key(8, 16, 8) is None
        assert _coop_direct_vup_key(8, 19, 8) is None
        assert _coop_direct_vup_key(8, 20, 4) is None
        assert _coop_direct_vup_key(16, 4, 32) == (32, True)
        assert _coop_direct_vup_key(16, 8, 16) is None
        assert _coop_direct_vup_key(16, 16, 8) is None
        # SM107 keeps vb=8 for H=16 rows<=8 and gates H=16 coop_direct_vup to SM103.
        assert pick_vup_blocks(5, 16, 212, is_sm103=False) == 8
        assert pick_vup_blocks(8, 16, 212, is_sm103=False) == 8
        assert _coop_direct_vup_key(16, 1, 32, is_sm103=False) is None
        assert _coop_direct_vup_key(16, 4, 32, is_sm103=False) is None


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7, 8, 9, 16])
def test_low_row_wrapper_padded_query_and_graph(heads: int, rows: int) -> None:
    """The actual dispatch reads only real heads of a 64-head query and owns graph scratch."""
    q, kv, idx, out, parent, legal, gen = _small_poisoned_global_inputs(rows, heads, False, 2026)
    q64 = torch.full((rows + 3, 64, 576), float("nan"), device="cuda", dtype=torch.bfloat16)[3:]
    q64[:, :heads] = q
    idx.copy_(legal[0][:2048].int()[None].expand(rows, -1))
    compiled = _compiled(heads)
    graph = torch.cuda.CUDAGraph()
    op(q64, kv, idx, SCALE, out, compiled=compiled)
    with torch.cuda.graph(graph):
        op(q64, kv, idx, SCALE, out, compiled=compiled)
    for replay in range(100):
        q64[:, :heads] = torch.randn(q.shape, device="cuda", generator=gen, dtype=q.dtype)
        idx.copy_(idx.roll(1, dims=-1))
        out.fill_(float("nan"))
        graph.replay()
        _gate(out, op.reference(q64, kv, idx, SCALE, out))
        assert bool(torch.isfinite(out).all())
        assert bool(torch.isnan(q64[:, heads:]).all())
    assert bool(torch.isnan(parent[:3]).all())
    if splits_for(rows, compiled) in SPLITS:
        expected = kernel.launch(
            compiled.fns[kernel.pick_splits(rows, compiled.num_sms)],
            q64,
            kv,
            idx,
            torch.empty_like(out),
            SCALE,
        )
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("cell", vup_op.CELLS, ids=[c.why[:52] for c in vup_op.CELLS])
def test_vup_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    if torch.cuda.get_device_capability() not in ((10, 3), (10, 7)):
        pytest.skip("cute_dsl_ds_mla_sparse_decode_vup requires SM103 or SM107")
    spec = cell.spec
    seed = zlib.crc32(cell.why.encode())
    rows, heads, page, owners = spec["rows"], spec["heads"], spec["page_size"], spec["owners"]
    kv_len, topk = spec["kv_len"], spec["topk"]
    compiled = _compiled(heads)
    g = torch.Generator(device="cuda").manual_seed(seed)
    v_b = (
        (torch.randn(heads, 128, 512, generator=g, device="cuda") * 0.05)
        .to(torch.bfloat16)
        .contiguous()
    )
    out = torch.full((rows, heads, 128), float("nan"), dtype=torch.bfloat16, device="cuda")

    if spec.get("direct"):
        blocks = math.ceil(spec["pages"] / owners) + 1
        kv = _draw_rows(blocks * owners * page, g, nope=False).view(blocks * owners, page, 1, 656)
        per_seq = math.ceil(kv_len / page)
        block_table = torch.randint(
            0, blocks, (rows, per_seq), generator=g, device="cuda", dtype=torch.int32
        )
        req_id = torch.arange(rows, dtype=torch.int32, device="cuda")
        idx = torch.full((rows, topk), -1, dtype=torch.int32, device="cuda")
        for r in range(rows):
            pos = torch.randperm(kv_len, generator=g, device="cuda")[: min(kv_len, topk)].int()
            if spec.get("holes"):
                pos[torch.rand(pos.shape, generator=g, device="cuda") < 0.2] = -1
            idx[r, : pos.numel()] = pos
        q = torch.randn(rows, spec.get("h_q", heads), 576, generator=g, device="cuda").to(
            torch.bfloat16
        )
        kw = dict(
            req_id=req_id,
            block_table=block_table,
            block_size=page,
            stride_factor=owners * page,
            layer_id=1,
        )
    else:
        q, kv, idx, _ = _build(spec, seed)
        kw = {}

    certifying(vup_op)
    for _ in range(spec["layers"]):
        got = vup_op(q, kv, idx, v_b, SCALE, out, compiled=compiled, **kw)
        assert got is out
    _gate(out, vup_op.reference(q, kv, idx, v_b, SCALE, out, **kw))

    if spec.get("captured"):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            vup_op(q, kv, idx, v_b, SCALE, out, compiled=compiled, **kw)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            vup_op(q, kv, idx, v_b, SCALE, out, compiled=compiled, **kw)
        q.copy_(torch.randn(q.shape, generator=g, device="cuda").to(torch.bfloat16))
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        _gate(out, vup_op.reference(q, kv, idx, v_b, SCALE, out, **kw))


def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ai = a.view(torch.int16).to(torch.int32)
    bi = b.view(torch.int16).to(torch.int32)
    ao = torch.where(ai < 0, 0x8000 - (ai & 0xFFFF), ai)
    bo = torch.where(bi < 0, 0x8000 - (bi & 0xFFFF), bi)
    return (ao - bo).abs()


@pytest.mark.parametrize(
    "heads,rows",
    [
        (4, 4),
        (4, 8),
        (4, 16),
        (8, 1),
        (8, 4),
        (8, 8),
        (8, 12),
        (8, 16),
        (16, 4),
        (16, 8),
    ],
)
def test_coop_direct_vup_shared_disjoint_empty_and_graph(heads: int, rows: int) -> None:
    """Single-launch cooperative V-up matches 2-launch and FP32 ref across shared/disjoint/empty
    indices and multi-layer CUDA graph replays."""
    if torch.cuda.get_device_capability() not in ((10, 3), (10, 7)):
        pytest.skip("cute_dsl_ds_mla_sparse_decode_vup requires SM103 or SM107")
    compiled = _compiled(heads)
    g = torch.Generator(device="cuda").manual_seed(rows * 97 + heads * 13)
    page, owners, blocks, layer_id = 32, 63, 72, 1
    kv_len = blocks * page
    pool = torch.full((blocks, owners, page, 656), 0xFF, dtype=torch.uint8, device="cuda")
    pool[:, layer_id] = _draw_rows(blocks * page, g, nope=False).view(blocks, page, 656)
    kv = pool.view(blocks * owners, page, 1, 656)
    block_table = (
        torch.arange(blocks, device="cuda", dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    req_id = torch.arange(rows, dtype=torch.int32, device="cuda")
    v_b = (
        (torch.randn(heads, 128, 512, generator=g, device="cuda") * 0.05)
        .to(torch.bfloat16)
        .contiguous()
    )
    q = torch.randn(rows, heads, 576, generator=g, device="cuda").to(torch.bfloat16)
    out = torch.full((rows, heads, 128), float("nan"), dtype=torch.bfloat16, device="cuda")
    kw = dict(
        req_id=req_id,
        block_table=block_table,
        block_size=page,
        stride_factor=owners * page,
        layer_id=layer_id,
    )

    def _run_2launch(q_in, idx_in):
        ns = _pick_low_row_direct_splits(rows, compiled, allow_ns8=True)
        vb = pick_vup_blocks(rows, heads, compiled.num_sms)
        ws = torch.empty((rows, ns, heads, 516), dtype=torch.float32, device="cuda")
        ref_out = torch.empty((rows, heads, 128), dtype=torch.bfloat16, device="cuda")
        kernel.launch_global_direct_vup(
            compiled.global_direct_fns[ns][0],
            compiled.combine_vup_fns[(ns, vb)],
            q_in,
            kv,
            idx_in,
            v_b.view(heads * 128, 512),
            ref_out,
            SCALE,
            ws,
            **kw,
        )
        return ref_out

    # 1. Shared 90%-overlap next_n=4 verify indices
    idx_shared = torch.empty((rows, 2048), dtype=torch.int32, device="cuda")
    for r in range(rows):
        if r % 4 == 0:
            base = torch.randperm(kv_len, generator=g, device="cuda")[:2048].to(torch.int32)
            idx_shared[r] = base
        else:
            row_idx = base.clone()
            rep = torch.randperm(2048, generator=g, device="cuda")[:204]
            row_idx[rep] = torch.randint(0, kv_len, (204,), generator=g, device="cuda").to(
                torch.int32
            )
            idx_shared[r] = row_idx

    # 2. 0%-disjoint indices across rows
    idx_disjoint = torch.stack(
        [
            torch.randperm(kv_len, generator=g, device="cuda")[:2048].to(torch.int32)
            for _ in range(rows)
        ]
    )

    # 3. Empty row + single-token last-split edge (all other splits empty)
    idx_edge = idx_disjoint.clone()
    idx_edge[0].fill_(-1)
    if rows >= 2:
        idx_edge[1].fill_(-1)
        idx_edge[1, 2047] = 17

    for tag, idx in (("shared", idx_shared), ("disjoint", idx_disjoint), ("edge", idx_edge)):
        out.fill_(float("nan"))
        vup_op(q, kv, idx, v_b, SCALE, out, compiled=compiled, **kw)
        torch.cuda.synchronize()
        assert bool(torch.isfinite(out).all()), f"non-finite output on {tag}"
        if tag == "edge":
            assert bool((out[0] == 0).all()), "all-empty row must produce exact zeros"
        ref_fp32 = vup_op.reference(q, kv, idx, v_b, SCALE, out, **kw)
        _gate(out, ref_fp32)
        ref_2l = _run_2launch(q, idx)
        torch.cuda.synchronize()
        diff = (out.float() - ref_2l.float()).abs()
        rel_l2 = float(diff.norm() / ref_2l.float().norm().clamp_min(1e-30))
        max_ulp = int(_bf16_ulp_diff(out, ref_2l).max())
        denom = out.float().norm() * ref_2l.float().norm()
        cos = 1.0 if float(denom) == 0.0 else float((out.float() * ref_2l.float()).sum() / denom)
        assert max_ulp <= 2 and rel_l2 < 1e-3 and cos >= 0.99999, (tag, max_ulp, rel_l2, cos)

    # 4. Multi-layer CUDA graph capture + mutated replays (verifies monotonic per-row barrier)
    idx_cg = idx_shared.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        vup_op(q, kv, idx_cg, v_b, SCALE, out, compiled=compiled, **kw)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(4):
            vup_op(q, kv, idx_cg, v_b, SCALE, out, compiled=compiled, **kw)
    for _ in range(6):
        q.copy_(torch.randn(q.shape, generator=g, device="cuda").to(torch.bfloat16))
        idx_cg.copy_(idx_cg.roll(64, dims=-1))
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert bool(torch.isfinite(out).all())
        eager = vup_op(q, kv, idx_cg, v_b, SCALE, torch.empty_like(out), compiled=compiled, **kw)
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), eager.view(torch.int16))


@pytest.mark.cpu_only
def test_build_respects_trtllm_enable_pdl_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """build() passes use_pdl=False to every compile helper when TRTLLM_ENABLE_PDL=0."""
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=152),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    monkeypatch.setattr(ds_mla_mod, "_WorkspacePool", lambda *_a, **_kw: SimpleNamespace())

    recorded: dict[str, list[bool]] = {}
    compile_names = (
        "compile_variant",
        "compile_direct_variant",
        "_compile_global_variant",
        "compile_global_direct_variant",
        "compile_coop_direct_vup_variant",
        "compile_combine_vup_variant",
    )

    def _rec(name: str):
        def _fn(*_a, **kw):
            recorded.setdefault(name, []).append(kw["use_pdl"])
            return name

        return _fn

    for name in compile_names:
        monkeypatch.setattr(kernel, name, _rec(name))

    build(0, num_heads=16)

    assert set(recorded) == set(compile_names)
    for name, flags in recorded.items():
        assert flags and all(flag is False for flag in flags), (name, flags)

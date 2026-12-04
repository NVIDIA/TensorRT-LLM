# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the default target's qsa_prefill_compress variant.

The paged state is real: an index-key pool of random raw keys, a position
plane holding `(t, h, w)` for every allocated position, and the engine's
`[slots, width]` table -- at least as many slots as requests, each live row's
pages drawn from a seeded permutation of the pool, `-1` past its allocation,
rows past the batch holding a previous step's plausible page ids. The cos|sin
table is built the way the target builds it at load, `max_position_embeddings`
rows tall.

The `coalesced` cells hold the default target's pool: one rank's measured page count,
the 12 sparse layers' index pages sharing each slot as KV cache manager V2 lays
them out at bf16, the other 11 layers' planes holding a sentinel that must
survive. Those pools are drawn on the device.

`TARGET_CELLS` holds the calls of the targets whose geometry the entry's own cells do not:
qwen4_35b_a3b_bf16's interleaved mRoPE (11, 11, 10) over its own index pools, on text prompts
and on an image's grid coordinates.

Beyond the cells: graph capture and replay at the 32 MTP7 verify blocks, at 128 decode rows over
the tep4 pool and at qwen4_35b_a3b_bf16's 64 x 4 MTP3 verify rows, the wrong-variant control for
image coordinates, and the contiguity guard on `logical_positions`.

A padding row at logical position -1 is deliberately absent: it is an illegal
memory access that poisons the process for every test after it.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_prefill_compress import (  # noqa: E501
    _decode,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_prefill_compress import (
    qsa_prefill_compress as op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "qsa_prefill_compress requires a CUDA device"


def _compare(out: torch.Tensor, ref: torch.Tensor, flips: int = 0) -> None:
    """Bitwise over the whole cache, except for at most `flips` elements, each one bf16 step
    off or, where the rotation cancels to near zero, within 2^-22 of its row's largest |value|.

    The kernel's fp32 norm can be an fp32 ulp from torch's, which flips the bf16 rounding of
    an element sitting exactly on a tie; a cell's `rounding_flips` is how many it may flip.
    The rotation's `first * cos - second * sin` is fused into multiply-adds in the kernel and
    rounded product by product in torch: the two agree to about an fp32 ulp of the products
    (bounded here by two fp32 ulps of the row's largest |value|, which the rotation preserves up
    to sqrt(2)), and a result that cancels to near zero keeps that gap in bf16, many bf16 steps
    of its own tiny magnitude apart (measured: 9.83e-8 against 1.19e-7 at a row max of 2.98 in
    qwen4_35b's 8192-row prefill, 0.03 of the bound). It has to be bitwise otherwise: a pool
    accumulated in bf16 instead of fp32 lands only 0.03125 away, and the nearest wrong variant
    (sequential bf16 pooling) moves 94580 elements of the tep4 8192-row prefill cell. Comparing
    every slot, not just the anchors, is the untouched-slot lock.
    """
    assert out.dtype == ref.dtype, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    # Only the differing elements are widened: a pool-sized int32 copy would not fit beside
    # the target's pool.
    a, b = out.view(torch.int16), ref.view(torch.int16)
    differs = a != b
    count = int(differs.sum())
    if count == 0:
        return
    where = differs.nonzero(as_tuple=True)
    distance = (a[where].int() - b[where].int()).abs()
    far = distance > 1
    if bool(far.any()):
        rows = tuple(index[far] for index in where[:-1])
        scale = ref[rows].float().abs().amax(-1)
        error = (out[where][far].float() - ref[where][far].float()).abs()
        assert bool((error <= scale * 2**-22).all()), (
            f"{int(far.sum())} elements are more than one bf16 step off, by up to "
            f"{float((error / scale).max())} of their row's largest |value|; at most 2^-22 is "
            "a cancelling rotation"
        )
    assert count <= flips, (
        f"{count} elements differ, by up to {int(distance.max())} bf16 steps; at most {flips} may"
    )


DEV = "cuda"
ROTARY_DIM = 64
THETA = 1.0e7
#: The target's table height: the checkpoint's `max_position_embeddings`. A cell's
#: `max_positions` overrides it.
MAX_POSITIONS = 262144
SENTINEL = 0x3C3C


def _cos_sin(max_positions: int = MAX_POSITIONS) -> torch.Tensor:
    """The target's `[max_positions, 2 * pairs]` float32 cos|sin table."""
    exponent = torch.arange(0, ROTARY_DIM, 2, dtype=torch.float64, device=DEV)
    inv_freq = (1.0 / (THETA ** (exponent / ROTARY_DIM))).to(torch.float32)
    positions = torch.arange(max_positions, dtype=torch.float32, device=DEV)
    angles = positions[:, None] * inv_freq[None, :]
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=1).contiguous()


def _coordinates(kind, p: torch.Tensor, r: int):
    """`(t, h, w)` at positions `p` of request `r`, by the cell's `coordinates`.

    None: three distinct synthetic coordinates. `"text"`: `t = h = w = p`, a text prompt's mRoPE
    ids. `("image", prefix, grid_h, grid_w)`: the rope index of Qwen2/3-VL's `get_rope_index`
    for `prefix` text tokens, one image of `grid_h x grid_w` merged patches, then text: an image
    token at `k` into the grid is `(prefix, prefix + k // grid_w, prefix + k % grid_w)`, and the
    text after it resumes at `prefix + max(grid_h, grid_w)`.
    """
    if kind is None:
        return p, (3 * p + 5 * r) % 500, (5 * p + 11 * r) % 500
    if kind == "text":
        return p, p, p
    _, prefix, grid_h, grid_w = kind
    t, h, w = p.clone(), p.clone(), p.clone()
    k = p - prefix
    image = (k >= 0) & (k < grid_h * grid_w)
    t[image] = prefix
    h[image] = prefix + k[image] // grid_w
    w[image] = prefix + k[image] % grid_w
    after = k >= grid_h * grid_w
    resumed = prefix + max(grid_h, grid_w) + k[after] - grid_h * grid_w
    t[after], h[after], w[after] = resumed, resumed, resumed
    return t, h, w


def _build(spec, seed: int):
    """Real caches, table and rows for one cell; returns the op's kwargs and extras."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tpb, head_dim = spec["tokens_per_block"], spec["head_dim"]
    slots, width, pages = spec["slots"], spec["width"], spec["pages"]
    segments = spec["segments"]
    requests = [r for r, (_, n) in enumerate(segments) for _ in range(n)]
    positions = [p for start, n in segments for p in range(start, start + n)]

    table = torch.randint(0, pages, (slots, width), generator=gen, dtype=torch.int32)
    order = torch.randperm(pages, generator=gen).to(torch.int32)
    if spec.get("top_page"):
        # Request 0's last page is the pool's last, so its anchors address the top of the pool.
        last = (segments[0][0] + segments[0][1] - 1) // tpb
        where = int((order == pages - 1).nonzero())
        order[[where, last]] = order[[last, where]]
    coalesced = spec["layout"] == "coalesced"
    index_cache = (
        None  # drawn on the device below
        if coalesced
        else torch.randn(pages, tpb, 1, head_dim, generator=gen).to(torch.bfloat16)
    )
    position_cache = torch.zeros(pages, tpb, 3, dtype=torch.int32)
    used = 0
    for r, (start, n) in enumerate(segments):
        cols = (start + n - 1) // tpb + 1
        table[r] = -1
        table[r, :cols] = order[used : used + cols]
        used += cols
        p = torch.arange(cols * tpb).view(cols, tpb)
        coords = _coordinates(spec.get("coordinates"), p, r)
        position_cache[table[r, :cols].long()] = torch.stack(coords, dim=-1).to(torch.int32)
    assert used <= pages and len(segments) <= slots, "pool or table too small for the batch"
    k_norm_weight = (torch.randn(head_dim, generator=gen) * 0.1).to(torch.bfloat16)

    logical = torch.tensor(positions, dtype=spec["logical_dtype"])
    request = torch.tensor(requests, dtype=spec["request_dtype"])
    table, position_cache = table.to(DEV), position_cache.to(DEV)

    extras = {}
    if coalesced:
        # `roles` layers' index pages per slot; this layer's is `ordinal`, the rest a sentinel.
        roles, ordinal = spec["roles"], spec["ordinal"]
        pool = torch.empty(pages, roles, tpb, 1, head_dim, dtype=torch.bfloat16, device=DEV)
        pool.view(torch.int16).fill_(SENTINEL)
        index_cache = pool[:, ordinal]
        device_gen = torch.Generator(device=DEV).manual_seed(seed)
        index_cache.copy_(
            torch.randn(
                pages, tpb, 1, head_dim, generator=device_gen, device=DEV, dtype=torch.bfloat16
            )
        )
        assert index_cache.stride() == (roles * tpb * head_dim, head_dim, head_dim, 1)
        extras["other_layers"] = (pool, ordinal)
    else:
        index_cache = index_cache.to(DEV)
    if spec["layout"] == "shared_page":
        # An NVFP4 pool's page: `roles` index pages, then the position page. The other
        # index roles hold a sentinel and must survive, as must the position page.
        roles = spec["roles"]
        index_bytes = tpb * head_dim * 2
        page = torch.empty(pages, roles * index_bytes + tpb * 3 * 4, dtype=torch.uint8, device=DEV)
        others = page[:, : (roles - 1) * index_bytes].view(torch.int16)
        others.fill_(SENTINEL)
        shared_index = page[:, (roles - 1) * index_bytes : roles * index_bytes]
        shared_index = shared_index.view(torch.bfloat16).view(pages, tpb, 1, head_dim)
        shared_position = page[:, roles * index_bytes :].view(torch.int32).view(pages, tpb, 3)
        shared_index.copy_(index_cache)
        shared_position.copy_(position_cache)
        assert shared_index.stride(0) == roles * tpb * head_dim + tpb * 3 * 2
        assert shared_position.stride() == (roles * tpb * head_dim // 2 + tpb * 3, 3, 1)
        index_cache, position_cache = shared_index, shared_position
        extras["neighbour"] = (others, others.clone())
        extras["position_page"] = (position_cache, position_cache.clone())
    else:
        assert spec["layout"] in ("plain", "coalesced"), spec["layout"]

    args = dict(
        logical_positions=logical.to(DEV),
        request_indices=request.to(DEV),
        block_table=table,
        index_cache=index_cache,
        position_cache=position_cache,
        k_norm_weight=k_norm_weight.to(DEV),
        cos_sin=_cos_sin(spec.get("max_positions", MAX_POSITIONS)),
        eps=spec["eps"],
        tokens_per_block=tpb,
        compress_ratio=spec["compress_ratio"],
        mrope_section=spec["mrope_section"],
    )
    return args, extras


def _anchors(args) -> int:
    """Distinct anchor slots the rows name."""
    logical = args["logical_positions"].long()
    keyed = args["request_indices"].long() * (1 << 32) + logical
    return int(torch.unique(keyed[(logical + 1) % args["compress_ratio"] == 0]).numel())


def _top_anchor_page(args) -> int:
    """The highest page an anchor row writes."""
    logical = args["logical_positions"].long()
    anchored = (logical + 1) % args["compress_ratio"] == 0
    request = args["request_indices"].long()[anchored]
    pages = args["block_table"].long()[request, logical[anchored] // args["tokens_per_block"]]
    return int(pages.max())


#: qwen4_35b_a3b_bf16's index geometry, from its text_config: index head 128 (`indexer_head_dim`),
#: rotary width 64 (`partial_rotary_factor` 0.25 of `head_dim` 256: 32 cos|sin pairs),
#: `indexer_compress_ratio` 4, `rms_norm_eps` 1e-6, `rope_theta` 1e7, interleaved
#: `mrope_section` [11, 11, 10] (the built-in passes it: `QSAIndexer._fused_rope_inputs`), a
#: cos|sin table `max_position_embeddings` 1048576 rows tall. `qsa_block_table` is
#: `[max_batch_size 64, max_blocks_per_seq 164]` at max_seq_len 5120.
QWEN4_35B_A3B_BF16 = dict(
    head_dim=128,
    tokens_per_block=32,
    slots=64,
    width=164,
    compress_ratio=4,
    eps=1e-6,
    mrope_section=(11, 11, 10),
    max_positions=1 << 20,
    logical_dtype=torch.int64,
    request_dtype=torch.int32,
    layout="coalesced",
)

#: The stock `Qwen4ExpHybridCacheManager`'s index views at the gates' options and logged device
#: quotas (core 150.14 GiB, MTP trunk 135.07 GiB, MTP draft 13.22 GiB): the trunk's 10 attention
#: layers share each slot, layer 3 + 4k at `k x 4096` elements (`[pages, 32, 1, 128]`, page
#: stride 40960); the draft manager's one layer is contiguous. The position plane is its own
#: contiguous `[pages, 32, 3]` int32 pool in both.
QWEN4_35B_A3B_BF16_INDEX_ROLES = 10
QWEN4_35B_A3B_BF16_CORE_PAGES = 138393
QWEN4_35B_A3B_BF16_MTP_PAGES = 123033
QWEN4_35B_A3B_BF16_DRAFT_PAGES = 191488


def _qwen4_35b(segments, pages, ordinal, coordinates="text", roles=10, **overrides) -> dict:
    """qwen4_35b_a3b_bf16's call over one of its index pools: layer ordinal `ordinal` of `roles`."""
    return {
        **QWEN4_35B_A3B_BF16,
        "segments": segments,
        "pages": pages,
        "roles": roles,
        "ordinal": ordinal,
        "coordinates": coordinates,
        **overrides,
    }


#: The calls each target makes, by target directory under `models/`. Rows are bounded by the
#: gates' engine arguments: max_batch_size 64, max_num_tokens 8192, max_seq_len 5120 and MTP
#: depth up to 3 (positions to 5123). Trunk-pool cells put request 0's last page at the pool's
#: top, past 2^31 elements of its base.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1": (
        Cell(
            why="qwen4_35b mRoPE text prefill 8192 rows (5120 + 3072 from 0), core pool, layer 39",
            spec=_qwen4_35b(
                ((0, 5120), (0, 3072)),
                QWEN4_35B_A3B_BF16_CORE_PAGES,
                9,
                top_page=True,
                rounding_flips=2,
            ),
        ),
        Cell(
            why="qwen4_35b mRoPE image prefill 2048 rows: 15 text, a 42 x 48 grid, 17 text, mtp",
            spec=_qwen4_35b(
                ((0, 2048),),
                QWEN4_35B_A3B_BF16_MTP_PAGES,
                0,
                coordinates=("image", 15, 42, 48),
                top_page=True,
                rounding_flips=1,
            ),
        ),
        Cell(
            why="qwen4_35b mRoPE text decode 1 row at 5119 (an anchor), core pool, 64 seats",
            spec=_qwen4_35b(((5119, 1),), QWEN4_35B_A3B_BF16_CORE_PAGES, 5, top_page=True),
        ),
        Cell(
            why="qwen4_35b mRoPE text 64 rows to 5119 over the MTP draft manager's own pool",
            spec=_qwen4_35b(_decode(64, 5119), QWEN4_35B_A3B_BF16_DRAFT_PAGES, 0, roles=1),
        ),
        Cell(
            why="qwen4_35b mRoPE text MTP3 verify 64 x 4 = 256 rows to 5123, mtp pool, layer 39",
            spec=_qwen4_35b(
                tuple((r * (5124 - 4) // 63, 4) for r in range(64)),
                QWEN4_35B_A3B_BF16_MTP_PAGES,
                9,
                top_page=True,
            ),
        ),
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:56] for c in CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    args, extras = _build(cell.spec, seed=zlib.crc32(cell.why.encode()))
    before = args["index_cache"].clone()
    ref = op.reference(**args)
    out = op(**args)
    assert out is args["index_cache"]
    _compare(out, ref, cell.spec.get("rounding_flips", 0))
    changed = (out.view(torch.int16) != before.view(torch.int16)).any(-1).sum()
    assert int(changed) == _anchors(args), "exactly the anchor slots are written"
    if "neighbour" in extras:
        view, saved = extras["neighbour"]
        assert torch.equal(view, saved), "wrote into another index role of the page"
    if "position_page" in extras:
        view, saved = extras["position_page"]
        assert torch.equal(view, saved), "wrote into the position page"
    if "other_layers" in extras:
        pool, ordinal = extras["other_layers"]
        for other in range(pool.shape[1]):
            if other != ordinal:
                plane = pool[:, other].view(torch.int16)
                assert bool((plane == SENTINEL).all()), f"wrote into layer ordinal {other}'s plane"
    if cell.spec.get("top_page"):
        # The pool's last page is written, at an element offset past int32 from the base.
        top = _top_anchor_page(args)
        assert top == cell.spec["pages"] - 1, top
        assert top * out.stride(0) >= 2**31, top * out.stride(0)


def _scene(seed: int, **overrides):
    """Two requests of 64 tokens from 0, the target's call, at the checkpoint geometry."""
    spec = {**op.CELLS[0].spec, "segments": ((0, 64),) * 2, "pages": 4, **overrides}
    return _build(spec, seed=seed)[0]


#: The cell of 32 MTP7 verify blocks (256 rows, two anchors each): the segments, pool and table.
_MTP7_32 = next(c.spec for c in op.CELLS if c.why.startswith("decode MTP7: 32 requests"))
_MTP7_BATCH = {key: _MTP7_32[key] for key in ("segments", "pages", "slots", "rounding_flips")}


#: Captured batches driven at their cell's pool and seed: the 128-request decode over the default
#: target's tep4 pool, and qwen4_35b_a3b_bf16's 64-request MTP3 verify (mRoPE) over its MTP pool.
_GRAPH_CELLS = {
    "tep4_decode_128": next(c for c in op.CELLS if c.why.startswith("tep4 decode: 128 requests")),
    "qwen4_35b_mtp3_256": next(
        c for c in CELLS if c.why.startswith("qwen4_35b mRoPE text MTP3 verify 64 x 4")
    ),
}


@pytest.mark.parametrize("batch", ["mtp7_32", *_GRAPH_CELLS])
def test_cuda_graph_capture_and_replay(batch) -> None:
    """The launch grid is fixed by the row count, so it captures and replays: 32 MTP7
    verify blocks, 128 decode rows over the default target's coalesced tep4 pool, and
    qwen4_35b_a3b_bf16's 64 x 4 MTP3 verify rows under mRoPE, the decode targets' captured
    batches."""
    if batch == "mtp7_32":
        args, flips = _scene(seed=16, **_MTP7_BATCH), _MTP7_BATCH["rounding_flips"]
    else:
        cell = _GRAPH_CELLS[batch]
        args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()))[0]
        flips = cell.spec.get("rounding_flips", 0)
    cache = args["index_cache"]
    before = cache.clone()
    ref = op.reference(**args)
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            cache.copy_(before)
            op(**args)
    torch.cuda.current_stream().wait_stream(warmup)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    cache.copy_(before)
    with torch.cuda.graph(graph):
        op(**args)
    for _ in range(2):
        cache.copy_(before)
        graph.replay()
        torch.cuda.synchronize()
        _compare(cache, ref, flips)


#: qwen4_35b_a3b_bf16's image prefill cell: its prompt and grid.
_IMAGE = next(c for c in CELLS if c.why.startswith("qwen4_35b mRoPE image prefill"))


def test_image_coordinates_need_the_mrope_section() -> None:
    """Wrong-variant control for the mRoPE cells: the image prefill rotated with coordinate 0
    alone (`mrope_section=None`, the NVFP4 target's form) against the interleaved (11, 11, 10).

    Kernel against kernel, so the only difference is the section. An anchor whose group starts
    on text (`t = h = w`), or on the grid's first token (`h = w = t`), is the same bit for bit:
    text reduces mRoPE to plain RoPE exactly. Every other image anchor rotates its 11 `h` pairs
    or its 10 `w` pairs (or both) by a coordinate that is not `t`, and differs. Measured on
    this scene: 504 of the 512 anchors differ, the largest element by 6.5.
    """
    _, prefix, grid_h, grid_w = _IMAGE.spec["coordinates"]
    # The cell's prompt and coordinates over a small contiguous pool: the section, not the pool,
    # is under test.
    spec = {**_IMAGE.spec, "layout": "plain", "pages": 72, "top_page": False}
    args, _ = _build(spec, seed=zlib.crc32(b"qwen4_35b image control"))
    cache = args["index_cache"]
    before = cache.clone()
    with_section = op(**args).clone()
    cache.copy_(before)
    without = op(**dict(args, mrope_section=None))

    logical = args["logical_positions"].long()
    anchors = logical[(logical + 1) % spec["compress_ratio"] == 0]
    tpb = spec["tokens_per_block"]
    pages = args["block_table"][0].long()[anchors // tpb]
    a = with_section[pages, anchors % tpb].view(torch.int16)
    b = without[pages, anchors % tpb].view(torch.int16)
    differs = (a != b).flatten(1).any(-1).cpu()

    k = anchors.cpu() - (spec["compress_ratio"] - 1) - prefix  # each group's first member
    expected = (k > 0) & (k < grid_h * grid_w)
    assert torch.equal(differs, expected), (
        f"{int(differs.sum())} anchors differ; {int(expected.sum())} start on an image token "
        "whose h or w is not its t"
    )
    error = (with_section.float() - without.float()).abs().max().item()
    assert error > 0.25, f"the coordinate-0 form was expected to move image anchors; {error}"


def _strided(tensor: torch.Tensor, dim: int) -> torch.Tensor:
    """The same values as a stride-2 view along `dim` of a zero-filled buffer."""
    shape = list(tensor.shape)
    shape[dim] *= 2
    wide = torch.zeros(shape, dtype=tensor.dtype, device=tensor.device)
    index = [slice(None)] * tensor.dim()
    index[dim] = slice(None, None, 2)
    wide[tuple(index)] = tensor
    return wide[tuple(index)]


def test_guard_refuses_strided_logical_positions() -> None:
    """Shown unguarded first -- accepted and wrong -- then refused: a 1-D operand the
    kernel reads flat (`request_indices` and `k_norm_weight` carry the same
    `is_contiguous` guard). One measured max abs error against the right answer: 4.72;
    the floor below states a bound, not one draw.
    """
    args = _scene(seed=12)
    before = args["index_cache"].clone()
    ref = op.reference(**args)
    bad = dict(args, logical_positions=_strided(args["logical_positions"], 0))
    assert not bad["logical_positions"].is_contiguous()

    out = op(**bad)
    error = (out.float() - ref.float()).abs().max().item()
    assert error > 0.25, (
        f"strided logical_positions was expected to be read wrongly; off by {error}"
    )

    args["index_cache"].copy_(before)
    with pytest.raises(AssertionError, match="logical_positions must be contiguous"):
        with validating(op):
            op(**bad)
    assert torch.equal(args["index_cache"], before), "a refused call still wrote"

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the csa2_sparse_decode entries (fused kernel on the packed pools) against the plain-torch
`csa2_sparse_attn` reference.

`csa2_sparse_decode` (64 heads, generation and context-chunk forms) and `csa2_direct_decode` (8 / 64
heads; rows beyond the kernel's 16 run as chunked launches) accumulate in their own order and round the softmax
probabilities to bf16 in-kernel; the reference rounds them to bf16 too but sums in fp32 in another order. Gate: max abs
difference below 0.08 and mean abs difference below 4e-3 on outputs of magnitude ~1 (a bf16 ulp
of the largest values is 2^-8 ~ 4e-3; the max band is 20 of them).

Also on the same packed pools:

* `csa2_gen_fmha_decode`, stock's `gen_fmha` generation core (E4M3 staging into one bank, GB300 sparse MLA): the query
  and the staged rows are E4M3 at a shared power-of-two scale and the core's probabilities E4M3, so the gate is
  FP8-level: relative RMS below 4e-2 against the reference and against `csa2_sparse_decode` (FP8 query, bf16 staging)
  on outputs of magnitude ~0.1; the MXFP8 epilogue is checked bit for bit against `inverse_rope_mxfp8` of the core's
  own bf16 output, and a staging group's later layer (reusing the first layer's compaction and staged main rows)
  against the same layer staged from scratch;
* `csa2_staged_context`, stock's native FP8 context path of a < 64-head rank (E4M3 staging of every row a query reads,
  trtllm-gen context FMHA): relative RMS below 6e-2 against the fp32 attention over the dequantized rows (E4M3 Q, K and
  probabilities: three roundings of ~2.5% each, measured 2.5-4%); its compressed selections map through the owner's
  page table (`csa2_main_rows`, stock's `_map_global_slots`, checked against a direct page-table walk);
* `csa2_swa_slots`, the per-step SWA window slots and visible lengths of every layer: integer index arithmetic, bit for
  bit against the plain-torch reference.
"""

import pytest
import torch
from _v41_util import DEV

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_gen_fmha import (  # noqa: E501
    csa2_gen_fmha_decode,
    csa2_gen_fmha_supported,
    csa2_gen_fmha_tile,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (  # noqa: E501
    csa2_pack_rows,
    csa2_unpack_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rows_io import (  # noqa: E501
    csa2_row_addr,
    csa2_scatter_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_sparse_decode import (  # noqa: E501
    csa2_direct_decode,
    csa2_direct_decode_supported,
    csa2_sparse_decode,
    csa2_sparse_decode_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_staged_context import (  # noqa: E501
    csa2_main_mapping,
    csa2_main_rows,
    csa2_staged_context,
    csa2_staged_generation,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_swa_slots import (  # noqa: E501
    csa2_swa_slots,
    csa2_swa_table_descriptors,
)
from tensorrt_llm._utils import is_sm_100f

# Gate on the hardware only: on an SM100-family GPU the fused kernel is part of the required engine build, so a
# failed support probe there fails the tests instead of skipping the module.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the fused and direct decode kernels are the SM100 family's",
)
H, D, WIN = 64, 512, 128
GEN_FMHA = pytest.mark.skipif(
    not torch.cuda.is_available() or not csa2_gen_fmha_supported(64, 512, "cuda"),
    reason="the gen_fmha core (SM103)",
)
STAGED = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(),  # 8 heads: stock's native FP8 context path
    reason="stock's native FP8 path (SM100f)",
)


def _build(reqs, ratio, topk, gen, heads=H):
    """reqs: [(history, new rows)] per request. Everything both implementations need, pools included.

    `gen`: the persistent SWA pool also holds this step's own rows (the generation form reads the window
    from it); otherwise only the history before the step (the context form gets the step's rows apart).
    """
    torch.manual_seed(sum(h * 7 + n for h, n in reqs) + ratio)
    nreq = len(reqs)
    maxlen = max(h + n for h, n in reqs)
    nblk = maxlen // 128 + 2
    swa_pool = torch.zeros(nreq * nblk + 3, 128, 528, dtype=torch.uint8, device=DEV)
    swa_table = (
        torch.arange(nreq * nblk, dtype=torch.int32, device=DEV).view(nreq, nblk).flip(1) + 1
    )
    kv, pos, rid, cs = [], [], [], []
    for hist, n in reqs:
        kv.append(
            csa2_unpack_rows(csa2_pack_rows(torch.randn(hist + n, D, device=DEV), "swa"), "swa")
        )
    for r, (hist, n) in enumerate(reqs):
        p = torch.arange(hist, hist + n, device=DEV)
        pos.append(p), rid.append(torch.full_like(p, r)), cs.append(torch.full_like(p, hist))
        lo = max(0, hist - WIN)  # earlier window rows (and, for generation, the step's own rows)
        pp = torch.arange(lo, hist + (n if gen else 0), device=DEV)
        if len(pp) == 0:
            continue
        a = csa2_row_addr(swa_table, torch.full_like(pp, r), pp, 128)
        csa2_scatter_rows(
            swa_pool, a, csa2_pack_rows(kv[r][pp], "swa"), torch.ones_like(a, dtype=torch.bool)
        )
    pos, rid, cs = torch.cat(pos), torch.cat(rid), torch.cat(cs)
    step_kv = torch.cat([kv[r][h:] for r, (h, n) in enumerate(reqs)])
    main_pool = main_table = idx = None
    if ratio:
        rpp = 128 // ratio
        ncomp = maxlen // ratio + 1
        mblk = ncomp // rpp + 2
        main_pool = torch.zeros(nreq * mblk + 3, rpp, 288, dtype=torch.uint8, device=DEV)
        main_table = (
            torch.arange(nreq * mblk, dtype=torch.int32, device=DEV).view(nreq, mblk).flip(1) + 2
        )
        for r in range(nreq):
            rows = torch.arange(ncomp, device=DEV)
            a = csa2_row_addr(main_table, torch.full_like(rows, r), rows, rpp)
            csa2_scatter_rows(
                main_pool,
                a,
                csa2_pack_rows(torch.randn(ncomp, D, device=DEV), "main"),
                torch.ones_like(a, dtype=torch.bool),
            )
        vis = ((pos + 1) // ratio).cpu()
        idx = torch.full((len(pos), topk), -1, dtype=torch.int32)
        for t in range(len(pos)):
            v = int(vis[t])
            k = min(topk, v)
            if k:
                idx[t, :k] = torch.randperm(v)[:k].sort().values.int()
        idx = idx.to(DEV)
    q = torch.randn(len(pos), heads, D, device=DEV).bfloat16()
    sink = torch.randn(heads, device=DEV)
    return dict(
        q=q, sink=sink, pos=pos.int(), rid=rid, cs=cs, swa_pool=swa_pool, swa_table=swa_table,
        main_pool=main_pool, main_table=main_table, idx=idx, step_kv=step_kv,
    )  # fmt: skip


def _check(got, ref):
    err = (got.float() - ref.float()).abs()
    assert err.max() < 0.08 and err.mean() < 4e-3, (float(err.max()), float(err.mean()))


def _args(c, ratio, workspace):
    return (
        workspace, c["q"], c["sink"], c["pos"], c["rid"], c["swa_pool"], c["swa_table"], WIN, D**-0.5,
        c["main_pool"], c["main_table"], c["idx"], ratio,
    )  # fmt: skip


@pytest.mark.parametrize(
    "cell", csa2_sparse_decode.CELLS, ids=[c.why[:44] for c in csa2_sparse_decode.CELLS]
)
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(csa2_sparse_decode)
    s = cell.spec
    c = _build(s["reqs"], s["ratio"], s["topk"], gen=not s["ctx"])
    args = _args(c, s["ratio"], csa2_sparse_decode_workspace(DEV))
    # the context form gets this step's packed window rows and each request's first position
    extra = (csa2_pack_rows(c["step_kv"], "swa"), c["cs"]) if s["ctx"] else ()
    kw = {}
    if "floor" in s:  # per-request first readable position -> per row
        kw["floor"] = torch.tensor(s["floor"], device=DEV)[c["rid"]]
    got = csa2_sparse_decode(*args, *extra, **kw)
    ref = csa2_sparse_decode.reference(*args, *extra, **kw)
    assert got.dtype == torch.bfloat16 and got.shape == c["q"].shape
    _check(got, ref)
    if "floor" in s:  # the floor changes the answer: rows below it are really masked
        unmasked = csa2_sparse_decode(*args, *extra)
        assert (got.float() - unmasked.float()).abs().max() > 0.01


@pytest.mark.parametrize(
    "cell", [c for c in csa2_sparse_decode.CELLS if not c.spec["ctx"]], ids=lambda c: c.why[:44]
)
def test_fp8_query(cell):
    """Generation steps with a unit-scale E4M3 query (stock's FP8 decode query): the reference on the same (exactly
    widened) query within the bf16 band, and the bf16 launch over that widened query within the same band."""
    s = cell.spec
    c = _build(s["reqs"], s["ratio"], s["topk"], gen=True)
    q8 = c["q"].to(torch.float8_e4m3fn)
    c["q"] = q8
    ws = csa2_sparse_decode_workspace(DEV)
    args = _args(c, s["ratio"], ws)
    kw = {"floor": torch.tensor(s["floor"], device=DEV)[c["rid"]]} if "floor" in s else {}
    got = csa2_sparse_decode(*args, **kw)
    assert got.dtype == torch.bfloat16 and got.shape == q8.shape
    _check(got, csa2_sparse_decode.reference(*args, **kw))
    c["q"] = q8.bfloat16()
    _check(got, csa2_sparse_decode(*_args(c, s["ratio"], ws), **kw))


@pytest.mark.parametrize("ratio", [0, 2])
def test_mxfp8_output_feeds_the_o_projection(ratio):
    """`mxfp8_out`: the combine writes the grouped O-A input (inverse RoPE + MXFP8, 8 groups) itself. The O projection
    over it equals the O projection over the bf16 output (which runs the engine's inverse_rope_mxfp8 itself) up to the
    rounding of the MXFP8 values (computed from fp32 in the kernel, from the bf16 output otherwise)."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (
        mxfp8_row_scales,
        mxfp8_swizzled_scales,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_o_projection import (
        csa2_o_a_mxfp8_scales,
        csa2_o_projection,
        requantize_block128,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope import (
        csa2_rope_table,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
        csa2_stock_rope_table,
    )

    c = _build([(300, 8), (1000, 8), (50, 8)], ratio, 64 if ratio else 0, gen=True)
    n = c["q"].shape[0]
    args = _args(c, ratio, csa2_sparse_decode_workspace(DEV))
    cos_sin = csa2_stock_rope_table(csa2_rope_table(64, 4096, 0, 10000.0, 1.0, 32, 1, DEV))
    with validating(csa2_sparse_decode):
        data, scales = csa2_sparse_decode(*args, mxfp8_out=(c["pos"], cos_sin))
    bf16 = csa2_sparse_decode(*args)
    assert data.dtype == torch.float8_e4m3fn and data.shape == (8, n, 4096)
    gen = torch.Generator(device=DEV).manual_seed(ratio)
    q, sc = requantize_block128(
        (torch.randn(8 * 1024, 4096, generator=gen, device=DEV) * 0.05).bfloat16()
    )
    wo_a, wo_a_scale = q.view(8, 1024, 4096), sc.view(8, 8, 32)
    wo_b = (torch.randn(5120, 8192, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    wo_b_s = mxfp8_row_scales(
        torch.randint(121, 127, (160, 256), generator=gen, device=DEV, dtype=torch.uint8),
        (5120, 8192),
    )
    o_args = (c["pos"], cos_sin, wo_a, wo_a_scale, csa2_o_a_mxfp8_scales(wo_a_scale), wo_b,
              mxfp8_swizzled_scales(wo_b_s), torch.ones(1, device=DEV))  # fmt: skip
    via_combine = csa2_o_projection(None, *o_args, att_mxfp8=(data, scales))
    via_bf16 = csa2_o_projection(bf16.reshape(n, -1), *o_args)
    rel = (
        (via_combine.float() - via_bf16.float()).square().mean().sqrt()
        / via_bf16.float().square().mean().sqrt()
    ).item()
    assert rel < 2e-2, rel


@pytest.mark.parametrize(
    "cell", csa2_direct_decode.CELLS, ids=[c.why[:44] for c in csa2_direct_decode.CELLS]
)
def test_direct_decode_certified_cells(cell, certifying):  # noqa: F811
    s = cell.spec
    if not csa2_direct_decode_supported(s["heads"], sum(n for _, n in s["reqs"]), DEV):
        pytest.skip("direct decode unsupported here")
    certifying(csa2_direct_decode)
    c = _build(s["reqs"], s["ratio"], s["topk"], gen=True, heads=s["heads"])
    args = _args(c, s["ratio"], None)[1:]
    kw = {k: s[k] for k in ("cluster16", "smem_carveout", "swa_ready") if k in s}
    if s.get("o_rope"):
        kw.update(q_rope=(c["pos"], _rope_table(8192)), o_rope=True)
    if s.get("swa_ready"):
        # an index source's launch: it exports the slots its selections resolve to
        k64 = -(-s["topk"] // 64) * 64
        kw.update(slots_out=torch.empty(c["q"].shape[0], k64, dtype=torch.int64, device=DEV))
    if s.get("rows_image"):
        # an index source exports its slots and decoded main rows; a later layer of its ratio reads both back
        from tensorrt_llm._torch.attention.backends.sparse.csa2.direct_decode import main_rows_bytes

        n, k64 = c["q"].shape[0], -(-s["topk"] // 64) * 64
        slots = torch.empty(n, k64, dtype=torch.int64, device=DEV)
        image = torch.empty(
            n, main_rows_bytes(s["heads"], WIN, k64, DEV), dtype=torch.uint8, device=DEV
        )
        form = dict(paired_rows=s.get("paired_rows", False), **kw)
        ref = csa2_direct_decode.reference(*args, **kw)
        _check(csa2_direct_decode(*args, slots_out=slots, rows_out=image, **form), ref)
        _check(csa2_direct_decode(*args, main_slots=slots, rows_in=image, **form), ref)
        return
    got = csa2_direct_decode(*args, **kw)
    ref = csa2_direct_decode.reference(*args, **kw)
    assert got.dtype == torch.bfloat16 and got.shape == c["q"].shape
    _check(got, ref)


def _rope_table(positions):
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope import (
        csa2_rope_table,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
        csa2_stock_rope_table,
    )

    return csa2_stock_rope_table(csa2_rope_table(64, positions, 0, 10000.0, 1.0, 32, 1, DEV))


def _step_slots(c, ratio):
    """`csa2_swa_slots` of the fixture's one layer: (reads [n, 128], visible [n])."""
    tables = c["swa_table"].unsqueeze(0).contiguous()
    floors = torch.zeros(tables.shape[1], dtype=torch.int64, device=DEV)
    reads, _, visible = csa2_swa_slots(
        c["pos"], c["rid"], tables, csa2_swa_table_descriptors(tables),
        torch.tensor([ratio], dtype=torch.int32, device=DEV), floors, WIN, 128,
    )  # fmt: skip
    return reads[0], visible[0]


@pytest.mark.parametrize("ratio", [0, 1, 2])
def test_precomputed_window_slots_match_the_derived_ones(ratio):
    """The step's slots from `csa2_swa_slots` give the same attention as the ones the op derives itself
    (tp8 direct decode with 8 heads and the 64-head fused kernel)."""
    reqs = [(300, 4), (1000, 4), (50, 4)]
    for heads in (8, 64):
        if heads == 8 and not csa2_direct_decode_supported(8, 12, DEV):
            continue
        c = _build(reqs, ratio, 64 if ratio else 0, gen=True, heads=heads)
        reads, visible = _step_slots(c, ratio)
        if heads == 64:
            args = _args(c, ratio, csa2_sparse_decode_workspace(DEV))
            op = csa2_sparse_decode
            tail = (None, None)
        else:
            args = _args(c, ratio, None)[1:]
            op = csa2_direct_decode
            tail = ()
        with validating(op):
            got = op(*args, *tail, reads, visible)
        assert torch.equal(got, op(*args, *tail))


@pytest.mark.parametrize("ratio", [0, 2])
def test_direct_decode_rotates_the_query_in_the_launch(ratio):
    """`q_rope`: the launch rotates the projected query itself, as
    `csa2_rope_inplace` followed by the plain launch does."""
    if not csa2_direct_decode_supported(8, 18, DEV):
        pytest.skip("direct decode unsupported here")
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope import (
        csa2_rope_table,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
        csa2_rope_inplace,
        csa2_stock_rope_table,
    )

    reqs = [(300, 6), (1000, 6), (50, 6)]  # 18 rows: a full launch of 16 and a two-row tail
    c = _build(reqs, ratio, 64 if ratio else 0, gen=True, heads=8)
    table = csa2_stock_rope_table(csa2_rope_table(64, 2048, 0, 10000.0, 1.0, 32, 1, DEV))
    args = _args(c, ratio, None)[1:]
    rotated = csa2_rope_inplace(c["q"].clone(), c["pos"], table)
    want = csa2_direct_decode(rotated, *args[1:])
    with validating(csa2_direct_decode):
        got = csa2_direct_decode(c["q"], *args[1:], None, None, (c["pos"], table))
    _check(got, want)
    _check(got, csa2_direct_decode.reference(c["q"], *args[1:], None, None, (c["pos"], table)))


@pytest.mark.parametrize("ratio", [1, 2])
def test_direct_decode_exported_slots_feed_a_later_layer(ratio):
    """`slots_out` / `main_slots` (the engine's index-source / Reuse layers): the launch that maps the selections stores
    the pool rows they resolve to, and a later launch over the same selections reading those rows unmapped attends
    exactly as the mapped launch does (18 rows: a full launch of 16 and a two-row tail)."""
    if not csa2_direct_decode_supported(8, 18, DEV):
        pytest.skip("direct decode unsupported here")
    reqs = [(1500, 6), (300, 6), (40, 6)]
    c = _build(reqs, ratio, 96, gen=True, heads=8)
    args = _args(c, ratio, None)[1:]
    reads, visible = _step_slots(c, ratio)
    want = csa2_direct_decode(*args, reads, visible)
    slots = torch.full(
        (c["q"].shape[0], 128), -2, dtype=torch.int64, device=DEV
    )  # 96 selections padded to 128
    with validating(csa2_direct_decode):
        exported = csa2_direct_decode(*args, reads, visible, slots_out=slots)
    assert torch.equal(exported, want)
    assert int(slots.min()) >= -1 and bool((slots >= 0).any()), (
        "every selection resolves to a row or -1"
    )
    later = torch.randn_like(c["q"])  # another layer's queries over the same selections
    with validating(csa2_direct_decode):
        got = csa2_direct_decode(later, *args[1:], reads, visible, main_slots=slots)
    assert torch.equal(got, csa2_direct_decode(later, *args[1:], reads, visible))


@pytest.mark.parametrize(
    "reqs, side_store",
    [([(3000, 6)], False), ([(3000, 6), (1500, 6)], False), ([(3000, 6)], True)],
    ids=["six_rows", "twelve_rows", "six_rows_side_store"],
)
@torch.inference_mode()
def test_exit_release_qb_feeds_the_early_query_load_in_a_graph(reqs, side_store):
    """The tep8 index source's graph chain: the late Q-B on a side stream, launched with `release_at_exit` and joined by
    an event, feeds the direct decode that loads its query before its dependency wait (`swa_ready`). With `side_store`
    (the tep16 candidate consumer) the Q-B releases early and the step's window rows, stored behind it on the side
    stream with `release_at_exit`, are loaded before the wait too. Replays with new latents and window rows give the
    eager chain's bits (six rows: the `lowm_decode_sm107` part; twelve: the CuTe low-M kernel)."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (
        csa2_mxfp8_linear,
        mxfp8_row_scales,
        mxfp8_swizzled_scales,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_sparse_decode import (
        csa2_direct_decode_sm107_forms,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
        csa2_store_rows,
    )
    from tensorrt_llm._torch.modules.linear import flashinfer_mxfp8_decode_graph_capture

    if not csa2_direct_decode_sm107_forms(8, DEV):
        pytest.skip("the ready-window direct decode is SM107's")
    c = _build(reqs, 2, 512, gen=True, heads=8)
    reads, visible = _step_slots(c, 2)
    n, k = c["q"].shape[0], 1280
    gen = torch.Generator(device=DEV).manual_seed(7)
    w = (torch.randn(8 * D, k, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    blocks = torch.randint(
        121, 127, (8 * D // 32, k // 32), generator=gen, device=DEV, dtype=torch.uint8
    )
    scale = mxfp8_row_scales(blocks, (8 * D, k))
    sw, alpha = mxfp8_swizzled_scales(scale), torch.ones(1, device=DEV)
    x = torch.empty(n, k, dtype=torch.bfloat16, device=DEV)
    rope = (c["pos"], _rope_table(8192))
    attn = (c["sink"], c["pos"], c["rid"], c["swa_pool"], c["swa_table"], WIN, D**-0.5)
    attn += (c["main_pool"], c["main_table"], c["idx"], 2, reads, visible)
    side, fork, done = torch.cuda.Stream(), torch.cuda.Event(), torch.cuda.Event()
    # `side_store`: the step's window rows as the layer stores them, normalized and rotated into their pool rows
    rows_gen = torch.Generator(device=DEV).manual_seed(11)
    kv = torch.empty(n, D, dtype=torch.bfloat16, device=DEV)
    norm = (torch.rand(D, generator=rows_gen, device=DEV).bfloat16() + 0.5, 1e-6)
    slots = csa2_row_addr(c["swa_table"], c["rid"], c["pos"], 128)
    swa = (c["swa_pool"].view(-1, 528), slots, kv, norm, (*rope, 64))

    def qb(release_at_exit):
        q = csa2_mxfp8_linear(
            x, w, scale, sw, alpha, 0, None, None, release_at_exit=release_at_exit, sm107_ll=True
        )
        return q.view(n, 8, D)

    def chain():
        fork.record()
        with torch.cuda.stream(side):
            fork.wait()
            q = qb(release_at_exit=not side_store)
            if side_store:
                csa2_store_rows(swa, None, None, None, release_at_exit=True)
            done.record()
        torch.cuda.current_stream().wait_event(done)
        q.record_stream(torch.cuda.current_stream())
        return csa2_direct_decode(
            q, *attn, q_rope=rope, o_rope=True, swa_ready=True, smem_carveout=0, cluster16=True
        )

    with flashinfer_mxfp8_decode_graph_capture():
        x.copy_(torch.randn(n, k, generator=gen, device=DEV) * 0.25)
        kv.copy_(torch.randn(n, D, generator=rows_gen, device=DEV))
        chain()  # builds the kernels the capture launches
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = chain()
        for _ in range(3):
            x.copy_(torch.randn(n, k, generator=gen, device=DEV) * 0.25)
            kv.copy_(torch.randn(n, D, generator=rows_gen, device=DEV))
            graph.replay()
            q = qb(release_at_exit=False)
            if side_store:
                csa2_store_rows(swa, None, None, None)
            want = csa2_direct_decode(
                q, *attn, q_rope=rope, o_rope=True, smem_carveout=0, cluster16=True
            )
            assert torch.equal(got, want)
            _check(got, csa2_direct_decode.reference(q, *attn, q_rope=rope, o_rope=True))


def test_rejections():
    cell = csa2_sparse_decode.CELLS[1]
    s = cell.spec
    c = _build(s["reqs"], s["ratio"], s["topk"], gen=True)
    ws = csa2_sparse_decode_workspace(DEV)
    args = list(_args(c, s["ratio"], ws))
    csa2_sparse_decode.is_valid(*args)
    csa2_sparse_decode.is_valid(
        *args, c["step_kv"].new_zeros(len(c["pos"]), 528, dtype=torch.uint8), c["cs"]
    )
    with pytest.raises(
        AssertionError, match="go together"
    ):  # step rows without each request's first position
        csa2_sparse_decode.is_valid(
            *args, c["step_kv"].new_zeros(len(c["pos"]), 528, dtype=torch.uint8)
        )
    bad = list(args)
    bad[11] = None  # a main pool with no selected rows is ignored
    with pytest.raises(AssertionError, match="ignored"):
        csa2_sparse_decode.is_valid(*bad)


# ---- csa2_gen_fmha_decode ----


FMHA_TOPK = 512


def _rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).square().mean().sqrt() / b.square().mean().sqrt()).item()


def _fmha_case(spec, seed=0):
    gen = torch.Generator().manual_seed(spec["reqs"] * 31 + seed)
    lo, hi = spec["hist"]
    hist = torch.randint(lo, hi + 1, (spec["reqs"],), generator=gen).tolist()
    return _build([(h, spec["rows"]) for h in hist], spec["ratio"], spec["topk"], gen=True)


def _word(q8):
    return q8.float().abs().amax().reshape(1).view(torch.int32).clone()


def _fmha_args(c, tile, q8, ratio, **kw):
    return (tile, q8, _word(q8), c["sink"], c["pos"], c["rid"], c["swa_pool"], c["swa_table"], WIN, 512**-0.5,
            c["main_pool"], c["main_table"], c["idx"], ratio), kw  # fmt: skip


@GEN_FMHA
@pytest.mark.parametrize(
    "cell", csa2_gen_fmha_decode.CELLS, ids=[c.why[:44] for c in csa2_gen_fmha_decode.CELLS]
)
def test_gen_fmha_cells(cell, certifying):  # noqa: F811
    certifying(csa2_gen_fmha_decode)
    s = cell.spec
    c = _fmha_case(s)
    n = c["q"].shape[0]
    q8 = c["q"].to(torch.float8_e4m3fn)
    tile = csa2_gen_fmha_tile(DEV, n, n, FMHA_TOPK)
    args, kw = _fmha_args(c, tile, q8.clone(), s["ratio"], group=("cell", n))
    ref = csa2_gen_fmha_decode.reference(*args, **kw)
    with validating(csa2_gen_fmha_decode):
        got = csa2_gen_fmha_decode(*args, **kw)
    assert got.dtype == torch.bfloat16 and got.shape == (n, 64, 512)
    assert int(args[2].item()) == 0, "the staging consumes and clears Q's amax word"
    fused = csa2_sparse_decode(
        csa2_sparse_decode_workspace(DEV),
        q8,
        c["sink"],
        c["pos"],
        c["rid"],
        c["swa_pool"],
        c["swa_table"],
        WIN,
        512**-0.5,
        c["main_pool"],
        c["main_table"],
        c["idx"],
        s["ratio"],
    )
    rel, rel_fused = _rel(got, ref), _rel(got, fused)
    print(f"gen_fmha {cell.why}: vs reference {rel:.4f}, vs fused decode {rel_fused:.4f}")
    assert rel < 4e-2 and rel_fused < 4e-2, (rel, rel_fused)


@GEN_FMHA
def test_bf16_query_of_an_eager_step():
    """An eager step's bf16 query (stock projects it in bf16 outside the decode graphs): the scale derivation reads its
    amax and the staging quantizes it at the live scale. Against the reference over the unquantized bf16 query the band
    also carries the query's E4M3 rounding (6e-2); against the E4M3-query launch over the same values, the FP8 band."""
    s = csa2_gen_fmha_decode.CELLS[0].spec
    c = _fmha_case(s, 4)
    n = c["q"].shape[0]
    tile = csa2_gen_fmha_tile(DEV, n, n, FMHA_TOPK)
    args, kw = _fmha_args(c, tile, c["q"].clone(), 2, group="bf16")
    args = (args[0], args[1], None) + args[3:]
    ref = csa2_gen_fmha_decode.reference(*args, **kw)
    with validating(csa2_gen_fmha_decode):
        got = csa2_gen_fmha_decode(*args, **kw)
    fp8, kw8 = _fmha_args(c, tile, c["q"].to(torch.float8_e4m3fn), 2, group="bf16")
    via_fp8 = csa2_gen_fmha_decode(*fp8, **kw8)
    rel, rel_fp8 = _rel(got, ref), _rel(got, via_fp8)
    print(f"gen_fmha bf16 query: vs reference {rel:.4f}, vs the E4M3 query {rel_fp8:.4f}")
    assert rel < 6e-2 and rel_fp8 < 4e-2, (rel, rel_fp8)


@GEN_FMHA
@pytest.mark.parametrize("force_cute", [False, True])
def test_mxfp8_output_is_inverse_rope_mxfp8_of_the_bf16_output(monkeypatch, force_cute):
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import gen_fmha
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import inverse_rope_mxfp8
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope import (
        csa2_rope_table,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
        csa2_stock_rope_table,
    )

    if force_cute:
        monkeypatch.setattr(gen_fmha, "sm103_engine_supported", lambda _device: False)
    s = csa2_gen_fmha_decode.CELLS[0].spec
    c = _fmha_case(s, 1)
    n = c["q"].shape[0]
    q8 = c["q"].to(torch.float8_e4m3fn)
    tile = csa2_gen_fmha_tile(DEV, n, n, FMHA_TOPK)
    cos_sin = csa2_stock_rope_table(csa2_rope_table(64, 8192, 0, 10000.0, 1.0, 32, 1, DEV))
    args, kw = _fmha_args(c, tile, q8.clone(), 2, group="mx")
    # BF16 attention does not touch the counter. Only bank staging can clear it.
    tile.prepared_counter.fill_(37)
    bf16 = csa2_gen_fmha_decode(*args, **kw)
    assert tile.prepared_counter.item() == 0
    tile.prepared_counter.fill_(37)
    args, kw = _fmha_args(c, tile, q8.clone(), 2, group="mx", mxfp8_out=(c["pos"], cos_sin))
    with validating(csa2_gen_fmha_decode):
        data, scales = csa2_gen_fmha_decode(*args, **kw)
    assert tile.prepared_counter.item() == 0
    want_data, want_scales = inverse_rope_mxfp8(bf16.reshape(n, -1), c["pos"], cos_sin, 8)
    assert torch.equal(data.view(torch.uint8), want_data.view(torch.uint8).view(data.shape))
    assert torch.equal(scales.view(torch.uint8), want_scales.view(torch.uint8).reshape(-1))


@GEN_FMHA
def test_group_layers_reuse_the_first_layers_staging():
    """A staging group's later layer (`first=False`: the first layer's compaction, recorded scale bits and, with no
    other group staged in between, its staged main rows) equals that layer staged from scratch; with another group
    staged in between, it restages the main rows and still equals it."""
    s = csa2_gen_fmha_decode.CELLS[0].spec
    c = _fmha_case(s, 2)
    n = c["q"].shape[0]
    q8 = c["q"].to(torch.float8_e4m3fn)
    q8b = (c["q"].float() * 0.5).to(
        torch.float8_e4m3fn
    )  # a second layer's query: another amax, another scale cap
    tile = csa2_gen_fmha_tile(DEV, n, n, FMHA_TOPK)
    a, kw = _fmha_args(c, tile, q8.clone(), 2, group="g", first=True)
    csa2_gen_fmha_decode(*a, **kw)
    b, kw = _fmha_args(c, tile, q8b.clone(), 2, group="g", first=False)
    later = csa2_gen_fmha_decode(*b, **kw)
    b, kw = _fmha_args(c, tile, q8b.clone(), 2, group="fresh", first=True)
    scratch = csa2_gen_fmha_decode(*b, **kw)
    assert torch.equal(later, scratch)
    a, kw = _fmha_args(c, tile, q8.clone(), 2, group="g", first=True)
    csa2_gen_fmha_decode(*a, **kw)
    oc = _fmha_case(s, 4)  # another group stages other main rows (same geometry) in between
    o, kw = _fmha_args(oc, tile, oc["q"].to(torch.float8_e4m3fn), 2, group="other", first=True)
    csa2_gen_fmha_decode(*o, **kw)
    b, kw = _fmha_args(c, tile, q8b.clone(), 2, group="g", first=False)
    assert torch.equal(csa2_gen_fmha_decode(*b, **kw), scratch)


@GEN_FMHA
def test_gen_fmha_rejections():
    s = dict(reqs=8, rows=4, hist=(200, 600), ratio=2, topk=FMHA_TOPK)
    c = _fmha_case(s)
    n = c["q"].shape[0]
    tile = csa2_gen_fmha_tile(DEV, n, n, FMHA_TOPK)
    q8 = c["q"].to(torch.float8_e4m3fn)
    args, _ = _fmha_args(c, tile, q8, 2)
    csa2_gen_fmha_decode.is_valid(*args)
    small = csa2_gen_fmha_tile(DEV, n - 1, n - 1, FMHA_TOPK)
    bad = list(args)
    bad[0] = small
    with pytest.raises(AssertionError, match="rows"):
        csa2_gen_fmha_decode.is_valid(*bad)


# ---- csa2_staged_context ----


def _staged_case(spec):
    hist = spec.get("hist", (0,) * len(spec["lengths"]))
    ratio = 2 if spec["topk"] else 0
    c = _build(list(zip(hist, spec["lengths"])), ratio, spec["topk"], gen=True, heads=spec["heads"])
    nreq = len(spec["lengths"])
    desc = csa2_swa_table_descriptors(c["swa_table"].unsqueeze(0))
    reads, _, _ = csa2_swa_slots(c["pos"], c["rid"], c["swa_table"].unsqueeze(0), desc,
                                 torch.zeros(1, dtype=torch.int32, device=DEV),
                                 torch.zeros(nreq, dtype=torch.int64, device=DEV), WIN, WIN)  # fmt: skip
    main_logical = mapping = None
    if ratio:
        main_logical = c["idx"]
        page = 128 // ratio
        mapping = csa2_main_mapping(
            c["main_table"],
            c["rid"],
            (c["pos"].long() + 1) // ratio,
            ratio,
            c["main_table"].shape[1] * page,
        )
    starts = list(hist)
    args = (c["q"], c["sink"], c["swa_pool"], reads[0], c["main_pool"] if ratio else None, main_logical, mapping,
            list(spec["lengths"]), starts, spec["topk"])  # fmt: skip
    return c, args


@STAGED
@pytest.mark.parametrize(
    "cell", csa2_staged_context.CELLS, ids=[c.why[:44] for c in csa2_staged_context.CELLS]
)
def test_staged_context_cells(cell, certifying):  # noqa: F811
    certifying(csa2_staged_context)
    c, args = _staged_case(cell.spec)
    n, heads = c["q"].shape[:2]
    ref = csa2_staged_context.reference(*args)
    with validating(csa2_staged_context):
        got = csa2_staged_context(*args)
    assert got.dtype == torch.bfloat16 and got.shape == (n, heads, 512)
    rel = _rel(got, ref)
    print(f"staged context {cell.why}: vs reference {rel:.4f}")
    assert rel < 6e-2, rel
    again = csa2_staged_context(*args)
    assert torch.equal(again, got), (
        "a repeated forward over the same rows is the same launch sequence"
    )


@STAGED
def test_staged_context_keeps_the_native_backend_under_a_provider_override(monkeypatch):
    """`TRTLLM_CSA2_COMPUTE_BACKEND=prims_ts` does not reach the operator's stock backend, which it
    builds, from an empty cache, as the native FP8 provider: the cell still matches its reference."""
    import importlib

    staged = importlib.import_module(
        "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_staged_context"
    )
    monkeypatch.setenv("TRTLLM_CSA2_COMPUTE_BACKEND", "prims_ts")
    monkeypatch.setattr(staged, "_BACKENDS", {})
    _, args = _staged_case(csa2_staged_context.CELLS[0].spec)
    assert _rel(csa2_staged_context(*args), csa2_staged_context.reference(*args)) < 6e-2
    (attn,) = staged._BACKENDS.values()
    assert attn.compute_backend == "trtllm" and attn.native_fp8


@STAGED
def test_main_rows_walk_the_page_table():
    c, args = _staged_case(dict(heads=8, lengths=(37, 90), topk=512, hist=(300, 1500)))
    logical = args[5]
    rows = csa2_main_rows(logical, args[6])
    page = 64
    expect = torch.full_like(rows, -1)
    vis = (c["pos"].long() + 1) // 2
    for t in range(rows.shape[0]):
        r = int(c["rid"][t])
        for j in range(logical.shape[1]):
            p = int(logical[t, j])
            if 0 <= p < int(vis[t]):
                expect[t, j] = int(c["main_table"][r, p // page]) * page + p % page
    assert torch.equal(rows, expect)


def _staged_gen_case(spec):
    hist = spec.get("hist", (0,) * len(spec["rows"]))
    ratio = 2 if spec["topk"] else 0
    c = _build(list(zip(hist, spec["rows"])), ratio, spec["topk"], gen=True, heads=spec["heads"])
    nreq = len(spec["rows"])
    desc = csa2_swa_table_descriptors(c["swa_table"].unsqueeze(0))
    reads, _, _ = csa2_swa_slots(
        c["pos"],
        c["rid"],
        c["swa_table"].unsqueeze(0),
        desc,
        torch.zeros(1, dtype=torch.int32, device=DEV),
        torch.zeros(nreq, dtype=torch.int64, device=DEV),
        WIN,
        WIN,
    )
    main_logical = mapping = None
    if ratio:
        main_logical = c["idx"]
        mapping = csa2_main_mapping(
            c["main_table"],
            c["rid"],
            (c["pos"].long() + 1) // ratio,
            ratio,
            c["main_table"].shape[1] * (128 // ratio),
        )
    return c, (
        c["q"],
        c["sink"],
        c["swa_pool"],
        reads[0],
        c["main_pool"] if ratio else None,
        main_logical,
        mapping,
        spec["topk"],
    )


@STAGED
@pytest.mark.parametrize(
    "cell", csa2_staged_generation.CELLS, ids=[c.why[:44] for c in csa2_staged_generation.CELLS]
)
def test_staged_generation_cells(cell, certifying):  # noqa: F811
    certifying(csa2_staged_generation)
    c, args = _staged_gen_case(cell.spec)
    n, heads = c["q"].shape[:2]
    ref = csa2_staged_generation.reference(*args)
    with validating(csa2_staged_generation):
        got = csa2_staged_generation(*args)
    assert got.dtype == torch.bfloat16 and got.shape == (n, heads, 512)
    rel = _rel(got, ref)
    print(f"staged generation {cell.why}: vs reference {rel:.4f}")
    assert rel < 6e-2, rel
    assert torch.equal(csa2_staged_generation(*args), got)
    assert torch.equal(csa2_staged_generation(*args, graph=True), got)


@STAGED
def test_staged_generation_under_a_cuda_graph():
    c, args = _staged_gen_case(dict(heads=8, rows=(4,) * 16, topk=512, hist=(3000,) * 16))
    q = args[0].clone()
    rest = args[1:]
    csa2_staged_generation(q, *rest, graph=True)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = csa2_staged_generation(q, *rest, graph=True)
    q.copy_(args[0] * 0.5)
    g.replay()
    torch.cuda.synchronize()
    want = csa2_staged_generation(args[0] * 0.5, *rest)
    assert _rel(out, want) < 1e-6

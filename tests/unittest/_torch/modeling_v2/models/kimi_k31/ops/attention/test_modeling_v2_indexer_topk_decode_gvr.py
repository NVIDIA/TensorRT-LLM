# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 indexer_topk_decode_gvr entries (deterministic self-sampling GVR).

Each row's selected set must equal the reference's exactly (ties at the K-th score to the smaller
column); a second call must repeat the output, order included. The pool-row entry's rows must equal
its reference's bit for bit.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.indexer_topk_decode_gvr import (  # noqa: E501
    indexer_topk_decode_gvr as op,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.indexer_topk_decode_gvr import (  # noqa: E501
    indexer_topk_decode_gvr_paged as paged_op,
)

__extra_import_path__ = ["../../../..", ".", "../.."]
import _k31_topk_inputs as inputs  # noqa: E402
from _k31_utils import sample_cells  # noqa: E402
from _validating import certifying  # noqa: E402,F401

pytestmark = inputs.on_sm103

#: A boundary and a typical cell of ``op.CELLS`` and of ``paged_op.CELLS``.
_CELLS = sample_cells(op.CELLS, size_key="batch")[:2]
_PAGED_CELLS = sample_cells(paged_op.CELLS, size_key="batch")[:2]


_SPLIT_KV = 256


def _scores(n: int, data: str, gen: torch.Generator) -> torch.Tensor:
    if data == "ties":
        return torch.randint(0, 64, (n,), generator=gen, device="cuda").float()
    # Indexer-like scores: a broad negative bulk with a heavy positive tail.
    bulk = torch.randn(n, generator=gen, device="cuda") * 1.5 - 2.0
    tail = torch.rand(n, generator=gen, device="cuda") < 0.02
    spikes = torch.rand(n, generator=gen, device="cuda") * 6.0
    return torch.where(tail, bulk.abs() + spikes, bulk)


def _build(spec, seed: int) -> dict:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    batch, next_n, k = spec["batch"], spec["next_n"], spec["topk"]
    lo, hi = spec["context_lens"]
    lens = torch.randint(lo, hi + 1, (batch,), generator=gen, device="cuda", dtype=torch.int32)
    width = spec["max_seq_len"]
    stride = -(-width // _SPLIT_KV) * _SPLIT_KV + spec["row_pad"]
    rows = batch * next_n
    base = torch.full((rows, stride), float("nan"), dtype=torch.float32, device="cuda")
    for r in range(rows):
        n = int(lens[r // next_n]) - next_n + r % next_n + 1
        base[r, :n] = _scores(n, spec["data"], gen)
    return dict(
        logits=base[:, :width],
        kv_lens=lens,
        indices=torch.full((rows, k), -5, dtype=torch.int32, device="cuda"),
        next_n=next_n,
        max_seq_len=width,
    )


def _sorted(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t < 0, 2**31 - 1, t).sort(dim=1).values


@pytest.mark.parametrize("cell", _CELLS, ids=[c.why[:48] for c in _CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    args = _build(cell.spec, inputs.seed_of(cell))
    op(**args)
    out = args["indices"].clone()
    ref = torch.empty_like(out)
    op.reference(**dict(args, indices=ref))
    torch.cuda.synchronize()
    assert torch.equal(_sorted(out), _sorted(ref))
    # Deterministic: the same output, order included, on a second call.
    args["indices"].fill_(-5)
    op(**args)
    assert torch.equal(args["indices"], out)


# ---------------------------------------------------------------------------------------------
# indexer_topk_decode_gvr_paged: the decode rows as ordered KV-pool rows
# ---------------------------------------------------------------------------------------------

_BLOCK = 64
_SCALE = 24
_LAYER = 7


def _build_paged(spec, seed: int) -> dict:
    args = _build(spec, seed)
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    batch = spec["batch"]
    width = -(-spec["context_lens"][1] // _BLOCK) + 1
    if spec.get("holes"):
        width = width // 2
    full = torch.randint(
        0, 50_000, (batch + 3, width), generator=gen, dtype=torch.int32, device="cuda"
    )
    if spec.get("holes"):
        full.masked_fill_(torch.rand(full.shape, generator=gen, device="cuda") < 0.05, -1)
    return dict(
        args,
        block_table=full[3:],
        block_size=_BLOCK,
        stride_factor=_SCALE * _BLOCK,
        layer_id=_LAYER,
    )


@pytest.mark.parametrize("cell", _PAGED_CELLS, ids=[c.why[:48] for c in _PAGED_CELLS])
def test_paged_certified_cells(cell, certifying):  # noqa: F811
    certifying(paged_op)
    args = _build_paged(cell.spec, inputs.seed_of(cell))
    paged_op(**args)
    out = args["indices"].clone()
    ref = torch.empty_like(out)
    paged_op.reference(**dict(args, indices=ref))
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


@pytest.mark.parametrize(
    ("batch", "ordinary"),
    [
        (8, False),
        (9, False),
        (19, False),
        (20, False),
        (24, False),
        (25, False),
        (30, False),
        (32, False),
        (24, True),
        (40, True),
        (56, True),
    ],
    ids=[
        "m48-control",
        "m54",
        "m114",
        "m120",
        "m144",
        "m150",
        "m180",
        "m192",
        "ordinary-1024",
        "ordinary-512",
        "ordinary-256",
    ],
)
def test_dep_paged_topk_wide_k5_bitwise_and_graph_replay(
    monkeypatch, batch: int, ordinary: bool
) -> None:
    """Check per-page score bias, equal-score boundaries and exact paged output on graph replay."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dep_paged_topk as dpt

    policy = {"page_balanced_k5": True} if ordinary else {"wide_k5": True}
    next_n = 6
    k = 2048
    max_seq_len = 1_048_590
    stride = ((max_seq_len + 255) // 256) * 256
    rows = batch * next_n
    gen = torch.Generator(device="cuda").manual_seed(8800 + batch)

    # Include a single valid position, the top-k boundary, slab-capacity boundaries (131,073 via
    # 131,078 with next_n=6), the full 1M upper boundary (1,048,576), and dense tie/plateau rows.
    pattern = [
        6,
        2_048,
        2_050,
        16_384,
        16_390,
        65_536,
        131_078,
        270_000,
        300_000,
        1_048_576,
        131_093,
    ]
    lens_list = [pattern[i % len(pattern)] for i in range(batch)]
    kv_lens = torch.tensor(lens_list, dtype=torch.int32, device="cuda")

    base = torch.full((rows, stride), float("nan"), dtype=torch.float32, device="cuda")
    for b, kv in enumerate(lens_list):
        vals = torch.rand((next_n, kv), generator=gen, device="cuda")
        case = b % len(pattern)
        if case == 3:
            vals.mul_(-8).sub_(0.5)
        elif case == 4:
            vals[:, ::3] = -torch.finfo(vals.dtype).max
        elif case == 5:
            vals[:, 9::31] = float("-inf")
        elif case == 6:
            # One high score per page makes the choice of sample positions observable.
            vals[:, ::_BLOCK] += 128
            vals[:, 0] = 1e6
        elif case == 7:
            vals.fill_(1.5)
        elif case == 8:
            # Large positive and negative plateaus with winners beyond the sampled maximum.
            vals.mul_(5).floor_().sub_(8)
            vals[:, 25::1137] = 7
        elif case == 10:
            vals.mul_(7).floor_()
            # More than k higher scores may be absent from the strided sample.
            vals[:, 35::54] = 17
        elif case == 9:
            vals[:, 1::2] += 32
        for rr in range(next_n):
            n = kv - next_n + rr + 1
            base[b * next_n + rr, :n] = vals[rr, :n]
    logits = base[:, :max_seq_len]

    num_blocks = (max_seq_len + _BLOCK - 1) // _BLOCK
    table = torch.randint(
        0, 50_000, (batch, num_blocks), generator=gen, dtype=torch.int32, device="cuda"
    )

    launch_modes = []
    orig_run_varlen = dpt.run_varlen

    def _spy_run_varlen(*args, **kwargs):
        launch_modes.append(
            (kwargs.get("wide_main", False), kwargs.get("balance_page_samples", False))
        )
        return orig_run_varlen(*args, **kwargs)

    monkeypatch.setattr(dpt, "run_varlen", _spy_run_varlen)
    out = torch.full((rows, k), -5, dtype=torch.int32, device="cuda")
    ref = torch.empty_like(out)

    dpt.dep_paged_topk(
        logits,
        kv_lens,
        out,
        next_n,
        max_seq_len,
        table,
        _BLOCK,
        _SCALE * _BLOCK,
        _LAYER,
        **policy,
    )
    dpt.dep_paged_topk.reference(
        logits,
        kv_lens,
        ref,
        next_n,
        max_seq_len,
        table,
        _BLOCK,
        _SCALE * _BLOCK,
        _LAYER,
        **policy,
    )
    torch.cuda.synchronize()
    assert launch_modes == ([(not ordinary, True)] if rows >= 50 else [])
    assert torch.equal(out, ref)

    if rows >= 50:
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
            gvr_topk_decode_host as gvr,
        )

        # The regular and page-balanced launches have separate cache entries.
        sm_count = torch.cuda.get_device_properties(logits.device).multi_processor_count
        plan_args = (rows, stride, k, max_seq_len, next_n, 1, sm_count, 103)
        plan_kwargs = dict(remap=not ordinary, wide_main=not ordinary, split_long_rows=ordinary)
        regular = gvr._varlen_launcher(*plan_args, **plan_kwargs)
        balanced = gvr._varlen_launcher(*plan_args, **plan_kwargs, balance_page_samples=True)
        assert balanced is not regular
        aim, sample_factor = balanced[3][:2]
        expected_stride = (
            (55 if rows > 148 else 13) if ordinary else (27 if rows > sm_count else 13)
        )
        for valid_tokens in (65_536, 131_073, 262_144, 1_048_576):
            sampled_pairs = (sample_factor * valid_tokens // aim) // 8
            assert (valid_tokens // 8) // sampled_pairs == expected_stride
        # Above the 2M cap, balance_page_samples retains the regular plan so sfac * n cannot overflow.
        over_cap = (1 << 21) + 256
        over_regular = gvr._varlen_launcher(
            rows, over_cap, k, over_cap, next_n, 1, sm_count, 103, **plan_kwargs
        )
        over_balanced = gvr._varlen_launcher(
            rows,
            over_cap,
            k,
            over_cap,
            next_n,
            1,
            sm_count,
            103,
            **plan_kwargs,
            balance_page_samples=True,
        )
        assert over_balanced[3] == over_regular[3]

    # Replay the captured pointers with different scores, lengths and physical pages.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dpt.dep_paged_topk(
            logits,
            kv_lens,
            out,
            next_n,
            max_seq_len,
            table,
            _BLOCK,
            _SCALE * _BLOCK,
            _LAYER,
            **policy,
        )
    new_lens = [
        kv
        if kv >= 1_048_576
        else (min(kv, 200_000) if i % 2 == 0 else min(kv, max(kv // 2, 1_024)))
        for i, kv in enumerate(lens_list)
    ]
    logits[:, 1:1_024:2] = 1e5
    table[:, ::17] = -1
    kv_lens.copy_(torch.tensor(new_lens, dtype=torch.int32, device="cuda"))
    out.fill_(-5)
    graph.replay()
    dpt.dep_paged_topk.reference(
        logits,
        kv_lens,
        ref,
        next_n,
        max_seq_len,
        table,
        _BLOCK,
        _SCALE * _BLOCK,
        _LAYER,
        **policy,
    )
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


@pytest.mark.cpu_only
def test_dep_paged_topk_fused_remap_env_live_and_monkeypatch(monkeypatch) -> None:
    """fused_remap_enabled and _legacy_fused_remap track env changes across successive engine
    constructions without latching, while still honoring direct _FUSED_REMAP monkeypatching."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dep_paged_topk as dpt

    monkeypatch.setattr(dpt, "_FUSED_REMAP", None)
    monkeypatch.delenv(dpt._FUSED_REMAP_ENV, raising=False)
    assert dpt.fused_remap_enabled(default=True) is True
    assert dpt.fused_remap_enabled(default=False) is False
    assert dpt._legacy_fused_remap() is False

    monkeypatch.setenv(dpt._FUSED_REMAP_ENV, "1")
    assert dpt.fused_remap_enabled(default=False) is True
    assert dpt._legacy_fused_remap() is True

    monkeypatch.setenv(dpt._FUSED_REMAP_ENV, "0")
    assert dpt.fused_remap_enabled(default=True) is False
    assert dpt._legacy_fused_remap() is False

    # Direct monkeypatch compatibility (used by test_modeling_v2_dep_gen_topk_opt_ins.py).
    monkeypatch.setattr(dpt, "_FUSED_REMAP", True)
    assert dpt._legacy_fused_remap() is True


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103 GPU",
)
def test_bounded_variant2_gvr_graph_replay_and_131073_boundary() -> None:
    """SM103 bounded-local (131,072) adaptive GVR CUDA-graph replay matches full-length Top-K across
    changing device KV lengths straddling 65,536, verifies the 131,073 overlap boundary, and
    regression-tests finite-FP32 +inf scaling overflow (1e38) in the top histogram bin."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dep_paged_topk as dpt

    next_n = 8
    k = 2048
    full_cap = 131_136
    bounded_cap = 131_072
    max_blocks = (full_cap + _BLOCK - 1) // _BLOCK
    g = torch.Generator(device="cuda").manual_seed(17818)
    logits = torch.randn((next_n, full_cap), generator=g, dtype=torch.float32, device="cuda")
    table = torch.arange(max_blocks, dtype=torch.int32, device="cuda").view(1, max_blocks)
    kv_lens = torch.tensor([131_072], dtype=torch.int32, device="cuda")
    out_bounded = torch.full((next_n, k), -5, dtype=torch.int32, device="cuda")
    out_full = torch.full((next_n, k), -5, dtype=torch.int32, device="cuda")

    # Warmup and capture bounded (131,072) graph for single-request verify-8 (adaptive narrow tile).
    dpt.dep_paged_topk(
        logits, kv_lens, out_bounded, next_n, bounded_cap, table, _BLOCK, _SCALE * _BLOCK, _LAYER
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dpt.dep_paged_topk(
            logits,
            kv_lens,
            out_bounded,
            next_n,
            bounded_cap,
            table,
            _BLOCK,
            _SCALE * _BLOCK,
            _LAYER,
        )

    # Replay across the 65,536 tile threshold in both directions plus an 8-row straddling window.
    for length in (4_096, 65_536, 65_540, 100_000, 131_072, 32_768):
        kv_lens.fill_(length)
        out_bounded.fill_(-5)
        out_full.fill_(-5)
        graph.replay()
        dpt.dep_paged_topk(
            logits, kv_lens, out_full, next_n, full_cap, table, _BLOCK, _SCALE * _BLOCK, _LAYER
        )
        torch.cuda.synchronize()
        assert torch.equal(out_bounded.sort(dim=-1).values, out_full.sort(dim=-1).values)

    # Finite-FP32 overflow regression: samples span [0, 1], while x[2149]=1e38 overflows to +inf
    # during histogram scaling. With HIf=NaN in regclus, col 2149 must not be suppressed!
    logits.zero_()
    logits[:, 1] = 1.0
    logits[:, 100:2149] = 2.0
    logits[:, 2149] = 1e38
    kv_lens.fill_(100_000)
    out_bounded.fill_(-5)
    graph.replay()
    torch.cuda.synchronize()
    expected_max_pool_idx = (
        int(table[0, 2149 // _BLOCK].item()) * (_SCALE * _BLOCK) + _LAYER * _BLOCK + (2149 % _BLOCK)
    )
    assert expected_max_pool_idx in out_bounded[-1].tolist()

    # Full-acceptance overlap boundary: last verify row has 131,073 valid keys with column 131,072
    # holding the highest score. Full-length Top-K selects column 131,072 (which variant 0 handles).
    logits.copy_(torch.randn((next_n, full_cap), generator=g, dtype=torch.float32, device="cuda"))
    logits[-1, 131_072] = 1e4
    kv_lens.fill_(131_073)
    out_full.fill_(-5)
    dpt.dep_paged_topk(
        logits, kv_lens, out_full, next_n, full_cap, table, _BLOCK, _SCALE * _BLOCK, _LAYER
    )
    torch.cuda.synchronize()
    expected_pool_idx = (
        int(table[0, 131_072 // _BLOCK].item()) * (_SCALE * _BLOCK)
        + _LAYER * _BLOCK
        + (131_072 % _BLOCK)
    )
    assert expected_pool_idx in out_full[-1].tolist()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103 GPU",
)
def test_probe_sample_max_degen_b_rhi_wraparound_regression() -> None:
    """Finite FP32 counterexample where probe_sample_max enters degen B with rlo = fkey(-1.5)+1:
    without the uint32 wraparound clamp on rhi, bin 191 wraps rhi past 0xFFFFFFFF and emits
    the wrong top-k winners."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dep_paged_topk as dpt

    batch = 30  # 180 rows > 152 SMs -> 512-thread 2-CTA/SM with probe_sample_max=True & stride 27.
    next_n = 6
    rows = batch * next_n
    k = 2048
    n = 65_536
    max_seq_len = 1_048_590
    stride = ((max_seq_len + 255) // 256) * 256
    num_blocks = (max_seq_len + _BLOCK - 1) // _BLOCK

    # Construct the exact finite FP32 pattern on row 5 (length n=65,536):
    # sampled positions (idx % 216 < 8) hold -1.5 (0xbfc00000); unsampled positions alternate
    # between finite positives 0x7f400001 and 0x7f600000 (31,552 each).
    idx = torch.arange(n, device="cuda")
    raw_u32 = torch.where(
        (idx % 216) < 8,
        torch.tensor(0xBFC00000, dtype=torch.int64, device="cuda"),
        torch.where(
            (idx % 2) == 0,
            torch.tensor(0x7F400001, dtype=torch.int64, device="cuda"),
            torch.tensor(0x7F600000, dtype=torch.int64, device="cuda"),
        ),
    ).to(torch.uint32)
    row_vals = raw_u32.view(torch.float32)
    assert bool(torch.isfinite(row_vals).all())

    logits = torch.full((rows, stride), float("nan"), dtype=torch.float32, device="cuda")[
        :, :max_seq_len
    ]
    logits[:, :n] = row_vals.unsqueeze(0)
    kv_lens = torch.full((batch,), n, dtype=torch.int32, device="cuda")
    table = (
        torch.arange(num_blocks, dtype=torch.int32, device="cuda")
        .unsqueeze(0)
        .expand(batch, -1)
        .contiguous()
    )
    out = torch.full((rows, k), -5, dtype=torch.int32, device="cuda")
    ref = torch.empty_like(out)

    dpt.dep_paged_topk(
        logits,
        kv_lens,
        out,
        next_n,
        max_seq_len,
        table,
        _BLOCK,
        _SCALE * _BLOCK,
        _LAYER,
        wide_k5=True,
    )
    dpt.dep_paged_topk.reference(
        logits,
        kv_lens,
        ref,
        next_n,
        max_seq_len,
        table,
        _BLOCK,
        _SCALE * _BLOCK,
        _LAYER,
        wide_k5=True,
    )
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


def test_dep_paged_topk_declared_page_balanced_cell(certifying) -> None:  # noqa: F811
    """Drive the declared DEP20 B40 page_balanced_k5 cell from DepPagedTopk.CELLS through its
    validator and reference."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dep_paged_topk import (
        dep_paged_topk as dep_op,
    )

    b40_cells = [c for c in dep_op.CELLS if c.spec.get("page_balanced_k5")]
    assert len(b40_cells) == 1
    cell = b40_cells[0]
    certifying(dep_op)
    args = _build_paged(cell.spec, inputs.seed_of(cell))
    dep_op(**args, page_balanced_k5=True)
    out = args["indices"].clone()
    ref = torch.empty_like(out)
    dep_op.reference(**dict(args, indices=ref), page_balanced_k5=True)
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


def test_ordinary_page_sampler_preserves_signed_zero_ties_on_replay():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dep_paged_topk import (
        dep_paged_topk,
    )

    batch, width, block_size = 32, 6, 64
    seq = 131078
    rows = batch * width
    stride = (seq + 255) // 256 * 256
    scores = torch.zeros((rows, stride), dtype=torch.float32, device="cuda")[:, :seq]
    scores[:, 1::2] = -0.0
    lengths = torch.full((batch,), seq, dtype=torch.int32, device="cuda")
    n_pages = (seq + block_size - 1) // block_size
    pages = torch.arange(batch * n_pages, dtype=torch.int32, device="cuda").view(batch, n_pages)
    original = torch.empty((rows, 2048), dtype=torch.int32, device="cuda")
    balanced = torch.empty_like(original)
    params = (width, seq, pages, block_size, 24 * block_size, 7)

    def select():
        dep_paged_topk(scores, lengths, original, *params)
        dep_paged_topk(scores, lengths, balanced, *params, page_balanced_k5=True)

    select()
    assert torch.equal(original, balanced)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select()
    for step in (1, 2):
        scores[:, step::67] = step
        lengths.sub_(1)
        pages[:, step::127] = -1
        balanced.fill_(-2)
        graph.replay()
        assert torch.equal(original, balanced)


@pytest.mark.parametrize("envelope,vectors", [(65536, 2), (131072, 4)])
def test_pdl_histogram_keeps_ordered_ties_on_graph_replay(envelope, vectors):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import gvr_topk_decode

    shape = (1024, vectors, 8, 2048)
    old, new = (
        gvr_topk_decode.get_compiled__regclus(
            shape, varlen=True, next_n=8, hint_free=True, adaptive_local=vectors == 4, use_pdl=pdl
        )
        for pdl in (False, True)
    )
    generator = torch.Generator(device="cuda").manual_seed(381)
    scores = torch.randint(-32, 32, (8, envelope), generator=generator, device="cuda").float()
    lens = torch.zeros((1,), dtype=torch.int32, device="cuda")
    hints = torch.zeros((1, 2048), dtype=torch.int32, device="cuda")
    indices = torch.empty((8, 2048), dtype=torch.int32, device="cuda")
    expected = torch.empty_like(indices)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        new(scores, hints, lens, indices, envelope)
    for end in (7, 2048, envelope // 2 + 3, envelope - 2, envelope):
        lens.fill_(end)
        old(scores, hints, lens, expected, envelope)
        indices.fill_(-2)
        graph.replay()
        assert torch.equal(indices, expected)


@pytest.mark.parametrize("envelope", [65_536, 98_304, 131_072])
def test_register_pool_writer_orders_duplicate_scores_and_negative_pages(envelope):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.gvr_topk_decode_regclus import (
        get_compiled__regclus,
    )

    vectors = envelope // (8 * 1024 * 4)
    fn = get_compiled__regclus(
        (1024, vectors, 8, 2048),
        varlen=True,
        next_n=8,
        hint_free=True,
        adaptive_local=vectors == 4,
        use_pdl=True,
        pool_rows=True,
    )
    x = torch.empty((8, envelope), device="cuda", dtype=torch.float32)
    pages = torch.arange(envelope // 64, device="cuda", dtype=torch.int32).flip(0).view(1, -1)
    pages[:, 2::7] = -1
    out = torch.empty((8, 2048), device="cuda", dtype=torch.int32)
    pos = torch.arange(envelope, device="cuda", dtype=torch.int32)
    x.copy_(((pos * 13) % 29).float().expand_as(x))
    length = torch.tensor([envelope - 3], device="cuda", dtype=torch.int32)

    def launch():
        fn(x, pages, length, out, envelope, 192, 64)

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    cases = {0, 2047, 2049, envelope // 2 + 3, envelope - 7, envelope - 3, envelope}
    if envelope > 65_536:
        cases.update(range(65_530, 65_545))
    if envelope == 98_304:
        cases.update(range(32_760, 32_777))
    for actual in sorted(cases):
        length.fill_(actual)
        graph.replay()
        n = (length - 7 + torch.arange(8, device="cuda")).clamp_min(0)
        keep = pos[None, :] < n[:, None]
        sorted_scores = x.masked_fill(~keep, -float("inf"))
        sel = (
            torch.argsort(sorted_scores, dim=-1, descending=True, stable=True)[:, :2048]
            .sort(dim=-1)
            .values
        )
        valid = sel < n[:, None]
        physical = pages[0, sel // 64]
        expected = torch.where(valid & (physical >= 0), physical * 192 + 64 + (sel % 64), -1)
        torch.testing.assert_close(out, expected.int(), rtol=0, atol=0)


@pytest.mark.parametrize("odd_stride", [False, True])
def test_register_pool_writer_keeps_score_vector_alignment_checks(odd_stride):
    n = 65_536
    if odd_stride:
        scores = torch.empty((8, n + 1), device="cuda", dtype=torch.float32)[:, :n]
        message = "row stride.*multiple of 4"
    else:
        scores = torch.empty(8 * n + 1, device="cuda", dtype=torch.float32)[1:].view(8, n)
        message = "base must be 16-byte aligned"
    pages = torch.arange(n // 64, device="cuda", dtype=torch.int32).view(1, -1)
    lengths = torch.tensor([n - 8], device="cuda", dtype=torch.int32)
    indices = torch.empty((8, 2048), device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match=message):
        paged_op(scores, lengths, indices, 8, n, pages, 64, 64, 0)

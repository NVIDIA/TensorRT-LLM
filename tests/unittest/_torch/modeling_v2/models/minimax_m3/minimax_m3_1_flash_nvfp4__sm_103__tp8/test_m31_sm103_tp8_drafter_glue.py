# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash sm_103 tp8 ModelCore's drafter-step pieces (`dspark_drafter_glue`) against the stock
lines they replace, bit for bit, on one sm_103 GPU:

* the folded context advance (the wide advance + the generation rows' seq_lens store + the drafter forward's index
  prelude in one launch) against the fused advance, the seq_lens store and `forward_indices` on its result; with it
  the step-inputs launch's second noise copy (the first layer's residual) against the noise block;
* the target-rows projection on a side stream (fc + hidden_norm, then the context K / V GEMM and k_norm) against the
  drafter's projection and `ctx_kv_project` on the main stream (a Linear fc and an RMSNorm stand in for the drafter);
* the family's later-key merge (with and without PDL), on bf16 and FP8 block keys / values, within a few bf16 ULPs
  of `modeling_dflash.dflash_merge_future_block_attention` on their exact bf16 widening;
* the family's `pdl_clone` (warmed up by this target's `m3_step_nodes`) against `clone`, eager and in a captured
  graph;
* the family's PDL `silu_and_mul` at an odd width against `trtllm::silu_and_mul`, and the drafter MLP hook against the
  stock MLP.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

_FAM = "tensorrt_llm._torch.modeling_v2.models.minimax_m3"
_TP8 = f"{_FAM}.minimax_m3_1_flash_nvfp4__sm_103__tp8"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the ModelCore's kernels run on sm_103",
)


def _mod(name):
    return importlib.import_module(f"{_TP8}.{name}")


def _fam(name):
    return importlib.import_module(f"{_FAM}.{name}")


def _bits(t):
    return t.view(torch.int16) if t.element_size() == 2 else t


def _equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a), _bits(b))


# ---------------------------------------------------------------------------------------------------------------------
# Folded context advance
# ---------------------------------------------------------------------------------------------------------------------


def _advance_case(n, width, page, block, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    slots_n = 2 * n + 2
    dummy = slots_n - 1
    slots = torch.randperm(slots_n - 1, generator=g, device=dev)[:n]
    slots[-1] = dummy  # one padding row
    rows = torch.randperm(n, generator=g, device=dev)
    counts = torch.randint(1, width + 1, (n,), generator=g, device=dev)
    ctx_len = torch.randint(0, page * width, (slots_n,), generator=g, device=dev)
    base = torch.randint(0, 4, (slots_n,), generator=g, device=dev)
    tables = torch.randint(0, 1 << 20, (n, width), generator=g, device=dev, dtype=torch.int32)
    nacc = torch.randint(1, block + 1, (n,), generator=g, device=dev, dtype=torch.int32)
    qpos = torch.randint(0, 1 << 20, (n, block), generator=g, device=dev)
    return SimpleNamespace(
        slots=slots,
        rows=rows,
        nacc=nacc,
        ctx_len=ctx_len,
        max_ctx=page * width - 3,
        dummy=dummy,
        counts=counts,
        base=base,
        tables=tables,
        read=torch.full_like(tables, -1),
        page=page,
        block=block,
        qpos=qpos,
        seq_lens=torch.full((n,), -7, dtype=torch.int32, device=dev),
    )


def _v2_pool(page, layers=2, pages=4):
    """A bound draft pool as KVCacheManagerV2 hands it out: one contiguous view per layer, from that layer's own base
    to the pool's end, so the layers' page counts differ (the page ids in use are below every layer's count)."""
    return [
        torch.zeros(pages + layers - 1 - i, 2, 1, page, 128, dtype=torch.bfloat16, device="cuda")
        for i in range(layers)
    ]


class _StoreDrafter:
    """The drafter attributes the fused context store's support check reads (one KV head, head_dim 128, NeoX RoPE over
    the whole head)."""

    def __init__(self, layers=2, hd=128):
        self._k_norm_stacked = torch.ones(layers * hd, dtype=torch.bfloat16, device="cuda")
        self._k_norm_eps = 1e-6
        self._is_neox = True
        self._num_kv_heads = 1
        self._head_dim = hd
        self._cos_sin = torch.zeros(16, hd, dtype=torch.float32, device="cuda")

    def _get_cos_sin_cache(self):
        return self._cos_sin


def _fold_args(c):
    return (
        c.slots,
        c.rows,
        c.nacc,
        c.ctx_len,
        c.max_ctx,
        c.dummy,
        c.counts,
        c.base,
        c.tables,
        c.read,
        c.page,
        c.block,
    )


def _fold_state(c, out, idx):
    return (out, c.ctx_len, c.read, c.seq_lens, *idx)


def _stock_advance(c, width, page, block):
    """The stock lines the fold replaces: the fused advance, the seq_lens store, then the forward's index prelude on
    its result."""
    adv = _mod("ops.spec_decode.dspark_ctx_advance")
    fwd = _mod("ops.spec_decode.dspark_forward_indices")
    out = adv.advance_ctx_and_read_view(*_fold_args(c))
    c.seq_lens[:] = block + 1
    return out, fwd.forward_indices(out, c.rows, c.qpos, block, width, page)


@pytest.mark.parametrize("n", [1, 8])
def test_prep_fold_matches_the_stock_advance(n):
    """The fold on the side stream + join against the stock lines (the fused advance, the seq_lens store and
    `forward_indices` on its result): the same context lengths, read view, seq_lens and index prelude, eager and
    replayed from a CUDA graph captured with the side stream."""
    adv = _mod("ops.spec_decode.dspark_ctx_advance")
    glue = _mod("dspark_drafter_glue")
    adv.enable_wide_advance(True)
    width, page, block = 4096, 32, 7
    dm = _StoreDrafter()
    kv_buf = _v2_pool(page)
    kw = dict(seq_len_value=block + 1)

    a = _advance_case(n, width, page, block, seed=10 + n)
    b = _advance_case(n, width, page, block, seed=10 + n)
    ref, ref_idx = _stock_advance(a, width, page, block)

    prep = glue.DrafterPrep(embed_type=type(None))
    prep._side = torch.cuda.Stream()
    got, written, join = prep.fold(
        *_fold_args(b), seq_lens=b.seq_lens, query_positions=b.qpos, early=(dm, kv_buf), **kw
    )
    join()
    got_idx = prep.forward_indices(got, b.rows, b.qpos, block, width, page)
    torch.cuda.synchronize()
    assert written
    assert len(got_idx) == len(ref_idx) == 7
    for x, y in zip(_fold_state(b, got, got_idx), _fold_state(a, ref, ref_idx)):
        assert _equal(x, y)
    # The record is consumed by its one reader: the next call computes the prelude itself.
    assert prep._idx is None

    # Captured: the graph replays the side-stream fold, joined before the main stream reads its outputs.
    c = _advance_case(n, width, page, block, seed=20 + n)
    d = _advance_case(n, width, page, block, seed=20 + n)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph):
            out_g, _, join_g = prep.fold(
                *_fold_args(d),
                seq_lens=d.seq_lens,
                query_positions=d.qpos,
                early=(dm, kv_buf),
                **kw,
            )
            join_g()
            idx_g = prep._idx[-1]
            mirror = out_g.clone()  # a main-stream read of the joined output
    # Capture launches nothing: d still holds c's inputs.
    graph.replay()
    ref_c, ref_c_idx = _stock_advance(c, width, page, block)
    torch.cuda.synchronize()
    for x, y in zip(_fold_state(d, out_g, idx_g), _fold_state(c, ref_c, ref_c_idx)):
        assert _equal(x, y)
    assert _equal(mirror, ref_c)


def test_early_prep_fold_declines_where_the_store_would():
    """The early start is taken only where the fused context store takes the step (the worker raises if a store
    declines after an early start): every operand the store declines makes the early call decline, having launched
    nothing, and the engine's fused advance then runs at its place."""
    adv = _mod("ops.spec_decode.dspark_ctx_advance")
    glue = _mod("dspark_drafter_glue")
    store = _mod("ops.spec_decode.dspark_ctx_store")
    adv.enable_wide_advance(True)
    width, page, block = 4096, 32, 7
    prep = glue.DrafterPrep(embed_type=type(None))
    prep._side = torch.cuda.Stream()
    good = [torch.zeros(4, 2, 1, page, 128, dtype=torch.bfloat16, device="cuda")]
    assert store.ctx_store_decline(_StoreDrafter(), _v2_pool(page)) is None
    unsupported = _StoreDrafter()
    unsupported._is_neox = False
    other_page = [
        good[0],
        torch.zeros(8, 2, 1, page // 2, 128, dtype=torch.bfloat16, device="cuda"),
    ]
    cases = [
        (_StoreDrafter(), None, None),  # no draft pool
        (unsupported, good, "NeoX"),  # a drafter the store kernel does not reproduce
        (
            _StoreDrafter(),
            [good[0].float()],
            "torch.float32 cache",
        ),  # a pool dtype the store does not write
        (_StoreDrafter(), other_page, "page layout"),  # layers that differ in page layout
    ]
    for dm, kv_buf, why in cases:
        c = _advance_case(1, width, page, block, seed=5)
        before = (c.ctx_len.clone(), c.read.clone(), c.seq_lens.clone())
        if kv_buf is not None:
            assert why in store.ctx_store_decline(dm, kv_buf)
        got = prep.fold(
            *_fold_args(c),
            seq_lens=c.seq_lens,
            seq_len_value=block + 1,
            query_positions=c.qpos,
            early=(dm, kv_buf),
        )
        torch.cuda.synchronize()
        assert got is None and prep._idx is None
        for x, y in zip((c.ctx_len, c.read, c.seq_lens), before):
            assert _equal(x, y)
    # Block-table capacities the store does not take (not int64).
    c = _advance_case(1, width, page, block, seed=6)
    c.counts = c.counts.int()
    assert (
        prep.fold(
            *_fold_args(c), seq_lens=c.seq_lens, seq_len_value=block + 1, query_positions=c.qpos,
            early=(_StoreDrafter(), good),
        )
        is None
    )  # fmt: skip
    # A pool whose pointer list was never seen outside capture: the store declines in that capture, so does the fold.
    fresh = [torch.zeros(4, 2, 1, page, 128, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
    graph = torch.cuda.CUDAGraph()
    c = _advance_case(1, width, page, block, seed=7)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph):
            got = prep.fold(
                *_fold_args(c), seq_lens=c.seq_lens, seq_len_value=block + 1, query_positions=c.qpos,
                early=(_StoreDrafter(), fresh),
            )  # fmt: skip
    assert got is None


@pytest.mark.parametrize("columns", ["given", "from_counts"])
def test_fused_ctx_store_on_a_v2_pool_is_the_stock_store(columns):
    """The fused context store on a bound pool whose per-layer views differ in page count (KVCacheManagerV2's) writes
    what the stock store writes, bit for bit, in every layer, and nothing past the pages in use; the stock path is
    precompute_context_kv + the accept mask + DFlashWorker._store_context_kv_paged on the family test's tiny drafter
    (MiniMax's partial RoPE)."""
    from _torch.modeling_v2.models.minimax_m3.ops.dspark import (
        test_modeling_v2_dspark_ctx_store as fam,
    )

    store = _mod("ops.spec_decode.dspark_ctx_store")
    model = fam._drafter(0.5)
    for seed in range(2):
        c = fam._case(3, 8, seed, placeholder=True)

        def pool():
            return [
                torch.full(
                    (c["pages"] + fam.LAYERS - 1 - i, 2, fam.KV_HEADS, fam.PAGE, fam.HEAD_DIM),
                    7.0,
                    device="cuda",
                ).bfloat16()
                for i in range(fam.LAYERS)
            ]

        ref, got = pool(), pool()
        assert store.ctx_store_decline(model, got) is None
        fam._stock(model, c, ref)
        kwargs = {}
        if columns == "from_counts":
            kwargs["capacity_counts"] = torch.full(
                (c["rows_total"],), c["ppr"], dtype=torch.int64, device="cuda"
            )
        cols = c["cols"] if columns == "given" else None
        assert store.fused_ctx_store(
            model, c["proj"], c["pos"], c["nacc"], c["rows"], cols, c["table"], got, c["kp1"], **kwargs
        )  # fmt: skip
        torch.cuda.synchronize()
        keep = fam._single_writer(c)
        for layer in range(fam.LAYERS):
            used = slice(0, c["pages"])
            a, b = ref[layer].view(torch.int16), got[layer].view(torch.int16)
            assert torch.equal(a[used][keep[layer]], b[used][keep[layer]]), (
                f"seed {seed} layer {layer}"
            )
            assert torch.equal(a[c["pages"] :], b[c["pages"] :])


def test_step_inputs_residual_copy():
    inputs = _mod("ops.spec_decode.dspark_drafter_inputs")
    glue = _mod("dspark_drafter_glue")
    g = torch.Generator(device="cuda").manual_seed(3)
    n, block, kp1, hidden, vocab = 2, 7, 8, 6144, 512
    table = torch.randn(vocab, hidden, generator=g, device="cuda").bfloat16()
    accepted = torch.randint(0, vocab, (n, kp1), generator=g, device="cuda", dtype=torch.int32)
    nacc = torch.randint(1, kp1 + 1, (n,), generator=g, device="cuda", dtype=torch.int32)
    slots = torch.arange(n, device="cuda")
    ctx_len = torch.randint(0, 1000, (n + 1,), generator=g, device="cuda")
    args = (accepted, nacc, slots, ctx_len, 4096, table, table[5], block, kp1)
    stock = inputs.drafter_inputs(*args)
    dup = inputs.drafter_inputs(*args, noise_copy=True)
    assert len(dup) == 5
    for x, y in zip(dup[:4], stock):
        assert _equal(x, y)
    assert _equal(dup[4], stock[3])
    assert dup[4].data_ptr() != dup[3].data_ptr()

    # The residual hook hands out the copy for the noise block it was written with, once.
    prep = glue.DrafterPrep(embed_type=type(None))
    prep._resid = (dup[3], dup[4], glue._version(dup[3]))
    res = prep.residual_clone(dup[3])
    assert res.data_ptr() == dup[4].data_ptr() and _equal(res, dup[3])
    assert prep._resid is None


# ---------------------------------------------------------------------------------------------------------------------
# Target-rows projection on a side stream
# ---------------------------------------------------------------------------------------------------------------------


class _Shard:
    """A one-rank stand-in for the drafter fc's column shards: partial = the whole fc, gather = identity."""

    def __init__(self, fc):
        self.fc = fc

    def applies(self, fc, rows):
        return fc is self.fc and 0 < rows <= 8

    def partial(self, x):
        return F.linear(x.contiguous(), self.fc.weight)

    def gather(self, y):
        return y


class _Drafter(torch.nn.Module):
    """The pieces of a DSpark drafter the projection and the context K / V projection read."""

    def __init__(self, k_in, hidden, layers, hd, g):
        super().__init__()
        self.fc = torch.nn.Linear(k_in, hidden, bias=False, device="cuda", dtype=torch.bfloat16)
        self.fc.weight.data.copy_(
            torch.randn(hidden, k_in, generator=g, device="cuda") * k_in**-0.5
        )
        self.hidden_norm = torch.nn.RMSNorm(hidden, eps=1e-6, device="cuda", dtype=torch.bfloat16)
        self.hidden_norm.weight.data.copy_(
            1 + 0.1 * torch.randn(hidden, generator=g, device="cuda")
        )
        self._fused_kv_weight = (
            torch.randn(layers * 2 * hd, hidden, generator=g, device="cuda") * hidden**-0.5
        ).bfloat16()
        self._fused_kv_bias = None
        self._num_attn_layers, self._num_kv_heads, self._head_dim = layers, 1, hd
        self._k_norm_eps = 1e-6
        self._k_norm_stacked = (
            1 + 0.1 * torch.randn(layers * hd, generator=g, device="cuda")
        ).bfloat16()
        self._input_ln_eps = None
        self._dflash_fc_shard = _Shard(self.fc)
        self._dflash_fc_split = None

    def project_target_hidden(self, rows):
        return self.hidden_norm(self.fc(rows.to(self.fc.weight.dtype)))


@pytest.mark.parametrize("num_seqs", [1, 2])
def test_target_rows_projection_matches_stock(num_seqs):
    glue = _mod("dspark_drafter_glue")
    store = _mod("ops.spec_decode.dspark_ctx_store")
    g = torch.Generator(device="cuda").manual_seed(num_seqs)
    k1, hidden, layers = 4, 1024, 3
    dm = _Drafter(3 * hidden, hidden, layers, 128, g)
    captured = torch.randn(16, 4 * hidden, generator=g, device="cuda").bfloat16()[:, : 3 * hidden]
    spec = SimpleNamespace(runtime_draft_len=k1 - 1, get_hidden_states=lambda n: captured[:n])
    attn = SimpleNamespace(num_contexts=0, num_seqs=num_seqs, num_ctx_tokens=0)
    worker = SimpleNamespace(_draft_tokens_per_req=k1, _ctx_paged=False, _ctx_kv_buf=None)
    rows = captured[: num_seqs * k1].reshape(-1, captured.shape[-1])

    want = dm.project_target_hidden(rows)
    want_kv = store.ctx_kv_project(dm, want)

    ov = glue.PrepOverlap(torch.cuda.Stream(), kv=False, split=None)
    ov.begin(worker, torch.zeros(num_seqs * k1, device="cuda"), attn, spec, dm)
    assert ov._step is not None
    ov._step.kv_on = (
        True  # the stand-in has no paged cache; run the K / V projection on the side stream too
    )
    ov.finish()
    got = ov.project(dm, rows)
    got_kv = ov._kv_rec[1]
    ov.join()
    ov.end()
    torch.cuda.synchronize()
    assert _equal(got, want)
    assert _equal(got_kv[0], want_kv[0]) and _equal(got_kv[1], want_kv[1])

    # Rows it did not compute take the stock projection.
    ov.begin(worker, torch.zeros(num_seqs * k1, device="cuda"), attn, spec, dm)
    assert ov.project(dm, rows.clone()) is None
    ov.end()


# ---------------------------------------------------------------------------------------------------------------------
# Later-key merge
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "batch,window_right,kv_dtype,pdl",
    [
        (1, 4095, torch.bfloat16, True),
        (16, -1, torch.bfloat16, False),
        (9, 2, torch.float8_e4m3fn, False),
        (24, 4095, torch.float8_e4m3fn, True),
    ],
)
def test_later_key_merge(batch, window_right, kv_dtype, pdl):
    merge = _fam("ops.dspark.later_key_merge")
    from tensorrt_llm._torch.models.modeling_dflash import (
        TRTLLM_GEN_LSE_LN2,
        dflash_merge_future_block_attention,
    )

    g = torch.Generator(device="cuda").manual_seed(batch)
    blk, hq, hkv, hd = 7, 8, 1, 128
    q = torch.randn(batch, blk, hq, hd, generator=g, device="cuda").bfloat16()
    k = torch.randn(batch, blk, hkv, hd, generator=g, device="cuda").to(kv_dtype)
    v = torch.randn(batch, blk, hkv, hd, generator=g, device="cuda").to(kv_dtype)
    out = (torch.randn(batch * blk, hq, hd, generator=g, device="cuda") * 0.05).bfloat16()
    lse = torch.randn(batch * blk, hq, generator=g, device="cuda") * 3 + 2
    scale = hd**-0.5
    kb, vb = k.bfloat16(), v.bfloat16()  # exact for FP8 codes

    # The stock merge on the bf16 widening of the keys / values (exact for FP8 codes), which the kernel reads as the
    # same fp32 values; the two round in different orders, so they agree within a few bf16 ULPs.
    got = out.clone()
    assert merge.merge_later_keys_(got, lse, q, k, v, scale, window_right, pdl)
    torch.cuda.synchronize()
    eager = dflash_merge_future_block_attention(
        out, lse * TRTLLM_GEN_LSE_LN2, q, kb, vb, scale, window_right
    )
    torch.testing.assert_close(got.float(), eager.float(), rtol=2**-6, atol=2**-10)

    # Operands it does not take: nothing written.
    q4 = torch.randn(batch, blk, 4, hd, device="cuda").bfloat16()
    keep = out[:, :4].contiguous()
    assert not merge.merge_later_keys_(
        keep, lse[:, :4].contiguous(), q4, k, v, scale, window_right, pdl
    )
    # A query group of 16 per KV head: declined.
    q16 = torch.randn(batch, blk, 16, hd, device="cuda").bfloat16()
    keep16 = torch.zeros(batch * blk, 16, hd, device="cuda").bfloat16()
    lse16 = torch.zeros(batch * blk, 16, device="cuda")
    assert not merge.merge_later_keys_(keep16, lse16, q16, k, v, scale, window_right, pdl)
    assert not keep16.any()


# ---------------------------------------------------------------------------------------------------------------------
# pdl_clone
# ---------------------------------------------------------------------------------------------------------------------


def test_pdl_clone():
    nodes = _mod("ops.m3_step_nodes")
    copy = _fam("ops.step_copy")
    hidden = 6144
    nodes.warm_up(torch.device("cuda"), hidden, 1)
    x = torch.randn(1, 7, hidden, device="cuda").bfloat16()
    y = copy.pdl_clone(x)
    assert y.data_ptr() != x.data_ptr() and _equal(y, x.clone())
    assert copy.pdl_clone(x.transpose(1, 2)) is None

    src = torch.randn(2, 7, hidden, device="cuda").bfloat16()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = copy.pdl_clone(src)
    src.copy_(torch.randn_like(src))
    graph.replay()
    torch.cuda.synchronize()
    assert _equal(out, src.clone())


# ---------------------------------------------------------------------------------------------------------------------
# silu_and_mul with PDL and the drafter MLP hook
# ---------------------------------------------------------------------------------------------------------------------


def _stock_silu_and_mul():
    """`trtllm::silu_and_mul`, or (without a TensorRT-LLM build) its kernel launched as the op launches it."""
    try:
        import tensorrt_llm._torch.custom_ops  # noqa: F401

        op = torch.ops.trtllm.silu_and_mul
        return lambda x, limit, alpha, beta: op(
            x, swiglu_limit=limit, swiglu_alpha=alpha, swiglu_beta=beta
        )
    except (ImportError, AttributeError, RuntimeError):
        import triton

        from tensorrt_llm._torch.modules.swiglu import silu_and_mul_kernel

        def launch(x, limit, alpha, beta):
            b, n = x.shape
            d = n // 2
            o = torch.empty((b, d), dtype=x.dtype, device=x.device)
            silu_and_mul_kernel[lambda meta: (b, triton.cdiv(d, meta["BLOCK_SIZE"]))](
                o_ptr=o, o_stride=o.stride(0), o_scale_ptr=None, x_ptr=x, x_stride=x.stride(0), d=d,
                swiglu_limit=limit or 0.0, swiglu_alpha=alpha if alpha is not None else 1.0,
                swiglu_beta=beta if beta is not None else 0.0, BLOCK_SIZE=1024, HAS_O_SCALE=False,
                HAS_SWIGLU_LIMIT=limit is not None and limit > 0.0,
            )  # fmt: skip
            return o

        return launch


def test_silu_and_mul_pdl_odd_width():
    """An intermediate width that is not a multiple of 16 elements, so the up half starts unaligned;
    `test_target_silu_and_mul` in the PDL launch tests covers the served widths."""
    act = _fam("ops.activation.m31_silu_and_mul_pdl")
    stock = _stock_silu_and_mul()
    params = (None, None, None)
    x = (torch.randn(3, 2 * 1000, device="cuda") * 4).bfloat16()
    assert _equal(act.silu_and_mul_pdl(x, *params), stock(x, *params))


class _Linear(torch.nn.Module):
    def __init__(self, k, n, g):
        super().__init__()
        self.weight = torch.nn.Parameter(
            (torch.randn(n, k, generator=g, device="cuda") * k**-0.5).bfloat16(),
            requires_grad=False,
        )

    def forward(self, x, all_reduce_params=None, layer_idx=None):
        return F.linear(x, self.weight)


class _GatedMlp(torch.nn.Module):
    """The stock GatedMLP dispatch for a bf16 drafter MLP with the swigluoai activation: gate_up, silu_and_mul,
    down_proj."""

    def __init__(self, hidden, inter, g, stock):
        super().__init__()
        self.gate_up_proj = _Linear(hidden, 2 * inter, g)
        self.down_proj = _Linear(inter, hidden, g)
        self.down_proj.has_fp8_qdq = self.down_proj.has_w4a8_nvfp4_fp8 = False
        self.activation, self.split_gate_up, self.layer_idx = F.silu, False, 0
        self.swiglu_limit, self.swiglu_alpha, self.swiglu_beta = 7.0, 1.702, 1.0
        self._stock = stock

    def _can_fuse_gate_up_swiglu_fp4out(self):
        return False

    _can_fuse_gate_up_swiglu = _can_fuse_swiglu_fp8_quant = _can_fuse_swiglu_nvfp4_quant = (
        _can_fuse_gate_up_swiglu_fp4out
    )

    def forward(self, x, final_all_reduce_params=None):
        h2 = self._stock(
            self.gate_up_proj(x), self.swiglu_limit, self.swiglu_alpha, self.swiglu_beta
        )
        return self.down_proj(
            h2, all_reduce_params=final_all_reduce_params, layer_idx=self.layer_idx
        )


def test_drafter_mlp_hook():
    glue = _mod("dspark_drafter_glue")
    g = torch.Generator(device="cuda").manual_seed(0)
    mlp = _GatedMlp(1024, 2304, g, _stock_silu_and_mul())
    draft_model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=mlp)]))
    installed = {}
    worker = SimpleNamespace(
        enable_drafter_mlp=lambda dm, fn: installed.setdefault("mlp", fn) is not None
    )
    assert glue.DrafterMlp.install(worker, draft_model)
    hook = installed["mlp"]
    x = torch.randn(7, 1024, generator=g, device="cuda").bfloat16()
    assert _equal(hook(mlp, x, None), mlp(x))
    # An MLP it was not installed for keeps the stock forward.
    other = _GatedMlp(1024, 2304, g, _stock_silu_and_mul())
    assert hook(other, x, None) is None

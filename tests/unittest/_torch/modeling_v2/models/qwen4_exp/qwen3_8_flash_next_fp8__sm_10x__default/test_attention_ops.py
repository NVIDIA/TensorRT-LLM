# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for how the FP8 target runs its attention entries: the TP index split, the call
sites and the FP8 KV range probe."""

import math
import types
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (  # noqa: E501
    qsa_sparse_gqa_rowtile__prefill as _module,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_sparse_gqa_rowtile__prefill import (  # noqa: E501
    qsa_sparse_gqa_rowtile as _rtl_op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default import (  # noqa: E501
    pool as P,
)

__extra_import_path__ = ["../../.."]
from _validating import (  # noqa: E402,F401 — needs the path declared above; fixture by name
    assert_within_ulp,
    certifying,
)

assert torch.cuda.is_available(), "the attention entries require a CUDA device"

DEV = "cuda"
#: The element offset a straddling cell's pages lie on both sides of: a 32-bit offset breaks.
_OFFSET_EDGE = 2**31


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    as_int = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[tensor.element_size()]
    return tensor.contiguous().view(as_int)


def _gqa_compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """4 ulp of each (row, head)'s magnitude and 2 ulp of relative RMS in q's dtype, the band of
    every sparse GQA entry here. The kernels round softmax probabilities to the cache dtype
    before P.V, so the error tracks the averaged values rather than the output, and a gated
    output is rounded twice; a page-shifted table or a dropped scale or token falls outside it."""
    assert out.dtype == ref.dtype, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    if out.numel() == 0:
        return
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)


#: NaN's bit pattern per pool dtype, filled through an integer view (not every fill takes e4m3).
_NAN_BITS = {torch.bfloat16: (torch.int16, 0x7FC0), torch.float8_e4m3fn: (torch.uint8, 0x7F)}


def _selected_tokens(positions, seed, compress_ratio, token_topk, shared=False, chunk=None):
    """QSA's expansion layout: a random `min(available, block_topk)`-subset of the complete
    visible groups expanded to their tokens, the incomplete trailing group, then `-1`, front-packed.
    `shared`: every row ranks the groups by one score vector, as real selections overlap."""
    block_topk = token_topk // compress_ratio
    final_topk = token_topk + compress_ratio - 1
    gen = torch.Generator(device=DEV).manual_seed(seed)
    rows = positions.numel()
    visible = positions.long() + 1
    available = visible // compress_ratio
    taken = available.clamp(max=block_topk)
    width = max(block_topk, int(available.max().item()) if rows else 0)
    out = torch.empty(rows, final_topk, dtype=torch.int32, device=DEV)
    column = torch.arange(final_topk, device=DEV)[None, :]
    step = chunk or max(rows, 1)
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        avail, take, vis = available[start:stop], taken[start:stop], visible[start:stop]
        if shared:
            scores = torch.rand(1, width, generator=gen, device=DEV).expand(stop - start, -1)
            gen.manual_seed(seed)
        else:
            scores = torch.rand(stop - start, width, generator=gen, device=DEV)
        group_ids = torch.arange(width, device=DEV)[None, :]
        scores = torch.where(group_ids < avail[:, None], scores, torch.inf)
        chosen = scores.argsort(dim=1)[:, :block_topk]
        group_of_column = (column // compress_ratio).clamp(max=block_topk - 1)
        body = torch.gather(chosen, 1, group_of_column.expand(stop - start, -1))
        body = body * compress_ratio + column % compress_ratio
        in_body = column < (take * compress_ratio)[:, None]
        tail_column = column - (take * compress_ratio)[:, None]
        tail = (avail * compress_ratio)[:, None] + tail_column
        in_tail = ~in_body & (tail_column >= 0) & (tail < vis[:, None])
        out[start:stop] = torch.where(in_body, body, torch.where(in_tail, tail, -1)).to(torch.int32)
    return out


def _straddling_pages(spec, needed: int, edge: int = _OFFSET_EDGE) -> int:
    """Pool size whose last `needed` pages lie on both sides of `edge` elements of the K plane."""
    role_page = spec["kv_heads"] * spec["tokens_per_block"] * spec["head_dim"]
    edge_page = math.ceil((edge - 2 * spec["layer"] * role_page) / (spec["slot_pages"] * role_page))
    return max(edge_page + needed // 2, needed)


def _paged_kv_state(spec, seed, dtype, pool_pages_of, slot_pages=2, layer=0, chunk=None,
                    scratch=False) -> SimpleNamespace:  # fmt: skip
    """The engine's paged K/V: a `[slots, pages]` table over seeded-permuted slots, `-1` past each
    sequence; K and V layer `layer`'s role planes of a NaN `[pool_pages, slot_pages, kv, tpb, D]`
    pool, or with `scratch` two contiguous pools (what `qsa_fp8_pages_to_bf16` writes)."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    tpb, kv, d = spec["tokens_per_block"], spec["kv_heads"], spec["head_dim"]
    segments = list(spec["segments"])
    positions = torch.cat([torch.arange(s, s + n, device=DEV) for s, n in segments])
    req = torch.cat([torch.full((n,), i, device=DEV) for i, (_, n) in enumerate(segments)])
    slots = spec["slots"]
    assert len(segments) <= slots
    slot_of = torch.randperm(slots, generator=torch.Generator().manual_seed(seed))[: len(segments)]
    mapped = [math.ceil((s + n) / tpb) for s, n in segments]
    assert max(mapped) <= spec["pages"]
    needed = sum(mapped) + 7
    pool_pages = pool_pages_of(needed)
    assert pool_pages >= needed
    first = pool_pages - needed
    page_ids = first + torch.randperm(needed, generator=gen, device=DEV).to(torch.int32)
    table = torch.full((slots, spec["pages"]), -1, dtype=torch.int32, device=DEV)
    cursor = 0
    for slot, count in zip(slot_of.tolist(), mapped):
        table[slot, :count] = page_ids[cursor : cursor + count]
        cursor += count
    if scratch:
        k, v = (torch.randn((pool_pages, kv, tpb, d), generator=gen, device=DEV).to(dtype)
                for _ in range(2))  # fmt: skip
    else:
        bits, nan = _NAN_BITS[dtype]
        pool = torch.full((pool_pages, slot_pages, kv, tpb, d), nan, dtype=bits, device=DEV)
        pool = pool.view(dtype)
        for p0 in range(first, pool_pages, chunk or needed):
            p1 = min(p0 + (chunk or needed), pool_pages)
            fresh = torch.randn(p1 - p0, 2, kv, tpb, d, generator=gen, device=DEV)
            pool[p0:p1, 2 * layer : 2 * layer + 2] = fresh.to(dtype)
        k, v = pool[:, 2 * layer], pool[:, 2 * layer + 1]
    rows = slot_of.to(DEV)[req]
    return SimpleNamespace(gen=gen, positions=positions, rows=rows, table=table, k=k, v=v)


TKC_K, TKC_CR, TKC_TOKEN_TOPK = 512, 4, 2048


def _rtl_build(spec, seed):
    trunk = spec["cache_layout"] == "trunk"
    assert trunk or spec["cache_layout"] == "scratch"
    assert spec["cache_dtype"] == torch.bfloat16 and spec["q_layout"] == "qkv_slice"
    st = _paged_kv_state(
        spec, seed, spec["cache_dtype"],
        lambda needed: _straddling_pages(spec, needed, spec["offset_edge"]) if trunk else needed,
        slot_pages=spec.get("slot_pages", 2), layer=spec.get("layer", 0), chunk=1024,
        scratch=not trunk,
    )  # fmt: skip
    rows, kv, d, q_heads = st.positions.numel(), spec["kv_heads"], spec["head_dim"], spec["q_heads"]
    qkv = torch.randn(rows, q_heads + 2 * kv, d, generator=st.gen, device=DEV).to(spec["q_dtype"])
    selected = _selected_tokens(
        st.positions, seed + 3, spec["compress_ratio"], spec["token_topk"],
        shared=spec.get("shared_scores", False), chunk=1024,
    )  # fmt: skip
    return dict(
        q=qkv[:, :q_heads], k_cache=st.k, v_cache=st.v, block_table=st.table,
        selected_tokens=selected, request_indices=st.rows.to(spec["request_dtype"]),
        tokens_per_block=spec["tokens_per_block"], softmax_scale=d**-0.5,
        query_positions=st.positions.to(spec.get("position_dtype", spec["request_dtype"])),
        compress_ratio=spec["compress_ratio"],
    )  # fmt: skip


# `DecodeTarget._attention_block` at the checkpoint's shapes for one rank of a layout.

PRL_DEV, PRL_BF, PRL_F8 = "cuda", torch.bfloat16, torch.float8_e4m3fn
PRL_D, PRL_ROT, PRL_IH, PRL_ID, PRL_TPB, PRL_CR, PRL_HIDDEN, PRL_LAYERS, PRL_LAYER = (
    256, 64, 4, 128, 32, 4, 2560, 12, 5
)  # fmt: skip
PRL_CFG = dict(theta=1.0e7, eps=1e-6, mrope_section1=11, mrope_section2=10, max_positions=262144)
#: (q heads, KV heads, context lengths after the step, rows a request, pool dtype).
PRL_LAYOUTS = {
    "tep4_verify_bf16": (6, 1, (7003,), 4, PRL_BF),
    "tep2_decode_bf16": (12, 1, (4096, 5003, 6150), 1, PRL_BF),
    "dep4_verify_e4m3": (24, 2, (2500, 4100, 6000, 8000), 4, PRL_F8),
}
#: A tep2 rank, kv_fp8, MTP2 verify (3 rows a request) at 90 requests (270 rows).
IDX_LAYOUT = (12, 1, tuple(2400 + 61 * r for r in range(90)), 3, PRL_F8)


def _prl_core(hq, hk):
    c = types.SimpleNamespace(
        **PRL_CFG, head_dim=PRL_D, rotary_dim=PRL_ROT, heads_q=hq, heads_kv=hk
    )
    c.index_heads, c.index_kv_heads, c.index_head_dim = PRL_IH, 1, PRL_ID
    c.token_topk, c.compress_ratio = 2048, PRL_CR
    c.block_topk = c.token_topk // PRL_CR
    c.index_width = (PRL_IH + 1) * PRL_ID
    c.index_scratch_width = c.index_width + PRL_ID
    c.softmax_scale = PRL_D**-0.5
    c.q_width, c.kv_width = hq * PRL_D, hk * PRL_D
    c.qkv_width = c.q_width + 2 * c.kv_width
    c.attn_in_width = c.qkv_width + c.q_width + c.index_scratch_width
    c.attn_in_tail_heads = c.attn_in_width // PRL_D - hq - hk
    c.index_col = c.qkv_width + c.q_width
    c._cos_sin = M.Qwen4ExpDefaultModelingV2._index_rope_table(c, c.theta, PRL_DEV)
    c.tp_sum = lambda x: x
    c._decode_graph_step = True  # the trunk sites run as in a captured decode step
    return c


def _prl_build(hq, hk, ctx, p, kv_dtype, seed):
    g = torch.Generator(device=PRL_DEV).manual_seed(seed)
    core = _prl_core(hq, hk)
    need = [-(-n // PRL_TPB) for n in ctx]
    pages = sum(need) + 16
    perm = torch.randperm(pages, generator=g, device=PRL_DEV).to(torch.int32)
    table = torch.full((max(8, len(ctx)), 8196), -1, dtype=torch.int32, device=PRL_DEV)
    used = 0
    for r, n in enumerate(need):
        table[r, :n] = perm[used : used + n]
        used += n
    roles = torch.randn(pages, 2 * PRL_LAYERS, hk, PRL_TPB, PRL_D, generator=g, device=PRL_DEV)
    roles = roles.to(kv_dtype)
    # Index keys 2..3x larger at 512 groups a request win the block top-k by a 2x margin, so
    # paths a sub-ulp apart in the query select the same tokens.
    scale = 0.25 + 0.75 * torch.rand(pages, PRL_TPB, generator=g, device=PRL_DEV)
    for r, n in enumerate(ctx):
        hot = torch.randperm((n - p) // PRL_CR - 1, generator=g, device=PRL_DEV)[:512]
        token = hot * PRL_CR + PRL_CR - 1
        scale[table[r, token // PRL_TPB].long(), token % PRL_TPB] = 2.0 + torch.rand(
            hot.shape[0], generator=g, device=PRL_DEV
        )
    planes = (
        scale[:, None, :, None, None]
        * torch.randn(PRL_LAYERS, 1, 1, PRL_ID, generator=g, device=PRL_DEV)[None]
    ).to(PRL_BF)
    position = torch.randint(
        0, 8192, (pages, PRL_TPB, 3), generator=g, device=PRL_DEV, dtype=torch.int32
    )
    core._bound = types.SimpleNamespace(
        pools=types.SimpleNamespace(
            kv={PRL_LAYER: P.KvPlanes(roles[:, 2 * PRL_LAYER], roles[:, 2 * PRL_LAYER + 1])},
            index_cache={PRL_LAYER: planes[:, PRL_LAYER]},
            position_cache=position,
        )
    )
    n = len(ctx)
    req = torch.arange(n, device=PRL_DEV, dtype=torch.int32).repeat_interleave(p)
    lens = torch.tensor(ctx, device=PRL_DEV, dtype=torch.int64).repeat_interleave(p)
    logical = lens - p + torch.arange(p, device=PRL_DEV, dtype=torch.int64).repeat(n)
    ids = logical.to(torch.int32).expand(3, n * p).contiguous()
    qsa = (
        req, logical, lens.to(torch.int32), ((logical + 1) // PRL_CR).to(torch.int32),
        torch.empty(n * p, core.block_topk, dtype=torch.int32, device=PRL_DEV),
        torch.zeros(n * p, dtype=torch.int32, device=PRL_DEV), table, PRL_TPB, ids.clone(), ids[0],
        torch.transpose(ids, 0, 1), True,
    )  # fmt: skip
    w = lambda *shape: torch.randn(*shape, generator=g, device=PRL_DEV)  # noqa: E731
    L = types.SimpleNamespace(
        attn_in=(w(core.attn_in_width, PRL_HIDDEN) * 0.02).to(PRL_BF).t(),
        o=(w(PRL_HIDDEN, core.q_width) * 0.02).to(PRL_BF).t(),
        q_norm=(w(PRL_D) * 0.3).to(PRL_BF), k_norm=(w(PRL_D) * 0.3).to(PRL_BF),
        idx_qn=(w(PRL_ID) * 0.3).to(PRL_BF), idx_kn=(w(PRL_ID) * 0.3).to(PRL_BF),
    )  # fmt: skip
    x = w(n * p, PRL_HIDDEN).to(PRL_BF)
    return core, L, x, qsa, (roles, planes, position), p


def test_decode_index_selection_split_over_tp_is_the_replicated_selection(monkeypatch) -> None:
    """The decode index selection split over two attention-TP ranks, gathers emulated in one
    process: split by position or by `_index_split_plan`, the gathered selection and the layer
    over it are bitwise the replicated ones."""
    core, L, x, qsa, pools, p = _prl_build(*IDX_LAYOUT, seed=37)
    rows = x.shape[0]
    monkeypatch.setattr(M, "_INDEX_SPLIT_MIN_REQUESTS", 32)
    # bitwise halves need one scoring kernel for 45 and 90 groups alike (the family's)
    monkeypatch.setattr(M, "_INDEX_SCORES_CUTE_MIN_GROUPS", 1 << 30)
    q8 = qsa[:6] + (qsa[6], qsa[7])
    cache = core._bound.pools.index_cache[PRL_LAYER]
    saved = [t.clone() for t in pools]
    assert M._index_split_rows(None, rows, p) is None
    assert M._index_split_rows(([0, 1], None, 1), rows, p) == (135, 270)
    assert M._index_split_rows(([0, 1], None, 1), 31 * p, p) is None  # below the threshold

    def restore():
        for t, sv in zip(pools, saved):
            t.copy_(sv)

    def layer(target, gather):
        qkv = torch.empty(rows, core.qkv_width, dtype=PRL_BF, device=PRL_DEV)
        scratch = torch.empty(rows, core.index_scratch_width, dtype=PRL_BF, device=PRL_DEV)
        with monkeypatch.context() as m:
            m.setattr(M, "allgather", gather)
            out = M.DecodeTarget._attention_block(
                target, x, PRL_LAYER, L, qkv, scratch, None, qsa,
                {"predicted_tokens_per_seq": p}, False,
            )  # fmt: skip
        torch.cuda.synchronize()
        return out.clone(), scratch

    def select(rank, q, vectors, n, rpr, gather=lambda part, sizes, g_, pg: part, **kw):
        with monkeypatch.context() as m:
            m.setattr(M, "allgather", gather)
            split = None if rank is None else ([0, 1], None, rank)
            return M._decode_index_selection(core, split, q, vectors, n, rpr, PRL_DEV, cache, **kw)

    # The selections are taken over the planes the layer left (its rows' index keys stored).
    full_out, scratch = layer(
        types.SimpleNamespace(core=core, _index_split=None, _kv_probe=None), None
    )
    q = M._index_query(core, scratch)
    full = select(None, q, q8, rows, p)
    halves = [select(rank, q, q8, rows, p) for rank in (0, 1)]
    assert [h.shape[0] for h in halves] == [135, 135]
    assert torch.equal(torch.cat(halves), full), "the halves are bitwise the replicated selection"
    # A draft step's shape: one row a request (each request's last verify row here).
    last = torch.arange(p - 1, rows, p, device=PRL_DEV)
    q1, d8 = q.index_select(0, last), tuple(t.index_select(0, last) for t in q8[:6]) + q8[6:]
    halves1 = [select(rank, q1, d8, last.numel(), 1) for rank in (0, 1)]
    assert [h.shape[0] for h in halves1] == [45, 45]
    assert torch.equal(torch.cat(halves1), select(None, q1, d8, last.numel(), 1))

    lam = object()  # `_index_split_plan` needs a Lamport gather; the emulation below is NCCL's
    plans = [M._index_split_plan(([0, 1], None, r, lam), q8, rows, p) for r in (0, 1)]
    assert all(pl is not None for pl in plans)
    assert torch.equal(plans[0].perm_rows, plans[1].perm_rows)
    perm = plans[0].perm_rows.long()
    assert torch.equal(torch.sort(perm).values, torch.arange(rows, device=PRL_DEV))
    assert torch.equal(plans[0].iq_rows.long()[perm], torch.arange(rows, device=PRL_DEV))
    windows = qsa[3].long()
    by_plan = [int(windows[perm[r * 135 : (r + 1) * 135]].sum()) for r in (0, 1)]
    by_position = [int(windows[r * 135 : (r + 1) * 135].sum()) for r in (0, 1)]
    assert max(by_position) / min(by_position) > 1.1
    assert max(by_plan) / min(by_plan) < 1.01, by_plan
    parts = {}
    for permuted in (False, True):
        qs = q.index_select(0, perm) if permuted else q
        for rank in (0, 1):
            kw = dict(plan=plans[rank], q_permuted=permuted)
            keep = lambda part, sizes, g_, pg, key=(permuted, rank): parts.setdefault(  # noqa: E731
                key, part.clone()
            ).repeat(2, 1)
            select(rank, qs, q8, rows, p, gather=keep, **kw)
        gathered = torch.cat([parts[(permuted, 0)], parts[(permuted, 1)]])
        assert torch.equal(gathered, full.index_select(0, perm))
        for rank in (0, 1):
            kw = dict(plan=plans[rank], q_permuted=permuted)
            got = select(rank, qs, q8, rows, p, gather=lambda *a, g=gathered: g, **kw)
            assert torch.equal(got, full), (permuted, rank)
    restore()

    for rank in (0, 1):
        # By position: this rank's half handed over, the gathered selection back.
        handed = []

        def nccl(part, sizes, group, process_group):
            assert sizes is None and group == [0, 1]
            handed.append(part.clone())
            return torch.cat(halves)

        out, _ = layer(
            types.SimpleNamespace(core=core, _index_split=([0, 1], None, rank), _kv_probe=None),
            nccl,
        )
        restore()
        assert len(handed) == 1 and torch.equal(handed[0], halves[rank])
        assert torch.equal(out, full_out), "the layer over the gathered selection"
        # The plan: the prologue stores the index queries in the permuted order.
        target = types.SimpleNamespace(
            core=core, _index_split=([0, 1], None, rank), _index_plan=plans[rank], _kv_probe=None
        )
        out, scr = layer(target, lambda part, sizes, g_, pg: gathered)
        restore()
        assert torch.equal(M._index_query(core, scr), q.index_select(0, perm))
        assert torch.equal(out, full_out), rank


def _index_pool(n_requests, need, seed, pool_pages, slots):
    """A trunk-like index pool's layer-11 plane and a `[slots, 8196]` table of random pages."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    pages = max(pool_pages, sum(need) + 8)
    pool = torch.randn(pages, 12, 32, 1, 128, generator=gen, device=DEV).to(torch.bfloat16)
    perm = torch.randperm(pages, generator=gen, device=DEV).to(torch.int32)
    table = torch.full((slots, 8196), -1, dtype=torch.int32, device=DEV)
    used = 0
    slot_of = torch.randperm(slots, generator=torch.Generator().manual_seed(seed))[:n_requests]
    for i, k in enumerate(need):
        table[int(slot_of[i]), :k] = perm[used : used + k]
        used += k
    return gen, pool[:, 11], table, slot_of


def _prl_site(monkeypatch, built, prologue, site):
    """One `trunk` (`DecodeTarget._attention_block`) or `draft` (`_mtp_attention_planes`) run
    over the built pools, restored after, with the fused prologue on or off."""
    core, L, x, qsa, pools, p = built
    saved = [t.clone() for t in pools]
    out = scratch = gate = iq = None
    calls, entry = [], M.qwen4_exp_attn_decode_prologue

    def counted(*args, **kwargs):
        calls.append(kwargs["rows_per_request"])
        return entry(*args, **kwargs)

    rows = x.shape[0]
    with monkeypatch.context() as m:
        m.setattr(M, "qwen4_exp_attn_decode_prologue", counted)
        if not prologue:
            m.setattr(M, "_decode_prologue", lambda kv, sparse: False)
        if site == "trunk":
            qkv = torch.empty(rows, core.qkv_width, dtype=PRL_BF, device=PRL_DEV)
            scratch = torch.empty(rows, core.index_scratch_width, dtype=PRL_BF, device=PRL_DEV)
            # The FP8 KV range probe reads the packed K/V on both branches; this is its last layer.
            target = types.SimpleNamespace(core=core, _kv_probe=M._KvRangeProbe(PRL_LAYER))
            out = M.DecodeTarget._attention_block(
                target, x, PRL_LAYER, L, qkv, scratch, None, qsa,
                {"predicted_tokens_per_seq": p}, False,
            )  # fmt: skip
            assert target._kv_probe is None, "the probe reported on its last layer and was dropped"
        else:
            roles, planes, position = pools
            draft = types.SimpleNamespace(
                kv=P.KvPlanes(roles[:, 2 * PRL_LAYER], roles[:, 2 * PRL_LAYER + 1]),
                index_cache=planes[:, PRL_LAYER],
                position_cache=position,
            )
            vectors = (qsa[0], qsa[1], qsa[6], qsa[7], qsa[8], qsa[9], qsa[10])
            qkv, gate, iq = M._mtp_attention_planes(
                core, L, x, draft, vectors, p, True, True, M._decode_projection
            )
    torch.cuda.synchronize()
    if site == "trunk":
        got = dict(out=out, qkv=qkv, iq=M._index_query(core, scratch).clone())
    else:
        got = dict(qkv=qkv.clone(), gate=gate.clone(), iq=iq.clone())
    got.update(calls=calls, planes=[t.clone() for t in pools])
    for t, s in zip(pools, saved):
        t.copy_(s)
    return got


def _site_prologue(case, monkeypatch) -> None:
    """The one-launch prologue against the composition it replaces: v, index keys, coordinates
    and the draft's gate bitwise; rotated values within rounding, since the entry reads the fp32
    table and `fused_qk_norm_rope` takes `__sincosf`."""
    site, layout = case
    hq, hk, ctx, p, kv_dtype = PRL_LAYOUTS[layout]
    built = _prl_build(hq, hk, ctx, p, kv_dtype, seed=len(layout) + (7 if site == "draft" else 0))
    if site == "draft":
        core = built[0]
        core.mtp_theta = 5.0e6
        core._mtp_cos_sin = M.Qwen4ExpDefaultModelingV2._index_rope_table(core, 5.0e6, PRL_DEV)
    fused = _prl_site(monkeypatch, built, True, site)
    composed = _prl_site(monkeypatch, built, False, site)
    assert fused["calls"] == [p] and composed["calls"] == []
    width = (hq + hk) * PRL_D
    assert_within_ulp(fused["qkv"][:, :width], composed["qkv"][:, :width], 2.0, 0.25)
    assert torch.equal(fused["qkv"][:, width:], composed["qkv"][:, width:]), "v"
    if site == "draft":
        assert torch.equal(fused["gate"], composed["gate"]), "the gate columns"
    assert_within_ulp(fused["iq"], composed["iq"], 2.0, 0.25)
    (roles_f, index_f, pos_f), (roles_c, index_c, pos_c) = fused["planes"], composed["planes"]
    assert torch.equal(index_f, index_c), "raw and compressed index keys"
    assert torch.equal(pos_f, pos_c), "coordinates"
    v_f, v_c = roles_f[:, 2 * PRL_LAYER + 1], roles_c[:, 2 * PRL_LAYER + 1]
    assert torch.equal(v_f.view(torch.uint8), v_c.view(torch.uint8)), "the V pool"
    others = [s for s in range(2 * PRL_LAYERS) if s != 2 * PRL_LAYER]
    assert torch.equal(roles_f[:, others].view(torch.uint8), roles_c[:, others].view(torch.uint8))
    k_f, k_c = roles_f[:, 2 * PRL_LAYER], roles_c[:, 2 * PRL_LAYER]
    if kv_dtype == PRL_BF:
        assert_within_ulp(k_f, k_c, 2.0, 0.25)
    else:
        a, b = k_f.view(torch.uint8).int(), k_c.view(torch.uint8).int()
        moved = a != b
        assert moved.float().mean().item() < 1e-3
        if site == "trunk":
            # One bf16 step of k moves an e4m3 rounding by at most one code: the codes'
            # magnitudes are monotonic, a sign may differ only next to zero.
            mag = ((a & 0x7F) - (b & 0x7F)).abs()
            near_zero = ((a & 0x7F) <= 1) & ((b & 0x7F) <= 1)
            assert ((mag <= 1) & (((a ^ b) & 0x80 == 0) | near_zero))[moved].all()
    if site == "trunk":
        # The layer output follows within the selection both paths make from those keys.
        o_f, o_c = fused["out"].float(), composed["out"].float()
        assert ((o_f - o_c).norm() / o_c.norm()).item() < 1e-2


def _site_rowtile_q_in_place(segments, monkeypatch) -> None:
    """q in place on the attention projection row gives the compact row's bits, and the
    lone-row kernel (q's row stride a runtime argument) compiles once for both strides."""
    spec = {**_rtl_op.CELLS[0].spec, "segments": tuple(segments), "slots": 16}
    assert (spec["q_heads"], spec["kv_heads"], spec["head_dim"]) == (6, 1, 256)
    args = _rtl_build(spec, seed=7900 + len(segments))
    q = args["q"]
    rows, heads, d = q.shape
    # A projection row: q | k | v | gate | index planes, wider than the compact row.
    width = (2 * heads + 5) * d
    proj = torch.randn(rows, width, device=DEV).to(q.dtype)
    proj[:, : heads * d].copy_(q.reshape(rows, heads * d))
    in_place = torch.reshape(proj, [rows, width // d, d])[:, :heads]
    assert in_place.stride(0) != q.stride(0) and torch.equal(in_place, q)
    dev = torch.cuda.current_device()
    compact = _rtl_op(**args)
    variants = len(_module._rowtile_lone_kernel.device_caches[dev][0])
    got = _rtl_op(**{**args, "q": in_place})
    assert len(_module._rowtile_lone_kernel.device_caches[dev][0]) == variants, "recompiled"
    assert torch.equal(_bits(got), _bits(compact)), "q in place vs compact"
    _gqa_compare(got, _rtl_op.reference(**args))


def _site_rowtile_scratch_groups(_, monkeypatch) -> None:
    """`_rowtile_scratch_groups`: one launch (None) while the pages fit the scratch, else the
    fewest launches of consecutive requests that fit, each request in exactly one."""
    tpb = 32
    page_bytes = 32 * 256 * 4  # one fp8 K/V head of 256 at 32 tokens a page, widened to bf16
    cap_pages = M._FP8_ROWTILE_MAX_SCRATCH // page_bytes

    def md(q_lens, kv_lens):
        return types.SimpleNamespace(
            num_contexts=len(q_lens),
            tokens_per_block=tpb,
            seq_lens=torch.tensor(q_lens + [1, 1], dtype=torch.int32),
            kv_lens_runtime=torch.tensor(kv_lens + [9, 9], dtype=torch.int32),
        )

    assert M._rowtile_scratch_groups(md([1024] * 4, [68608] * 4), page_bytes) is None
    # Sixteen 1024-token chunks at a 67k prefix: 2144 pages each, 34304 in all, past the cap.
    q_lens, kv_lens = [1024] * 16, [67584 + 1024] * 16
    groups = M._rowtile_scratch_groups(md(q_lens, kv_lens), page_bytes)
    pages = [-(-k // tpb) for k in kv_lens]
    assert sum(pages) > cap_pages and groups is not None and len(groups) > 1
    starts = [0]
    for q in q_lens:
        starts.append(starts[-1] + q)
    first = 0
    for a, b, n in groups:
        assert n <= cap_pages
        last = starts.index(b)
        assert a == starts[first] and n == sum(pages[first:last])
        first = last
    assert first == len(q_lens) and groups[-1][1] == sum(q_lens)
    assert len(groups) == -(-sum(pages) // cap_pages) == 2
    assert [b - a for a, b, _ in groups] == [8192, 8192]
    # Uneven requests: still launches that fit, every page in one.
    q_lens = [512, 4096, 256, 2048, 1024, 6000, 300, 2000]
    kv_lens = [200000, 150000, 180000, 90000, 210000, 120000, 160000, 70000]
    groups = M._rowtile_scratch_groups(md(q_lens, kv_lens), page_bytes)
    assert groups[0][0] == 0 and groups[-1][1] == sum(q_lens)
    assert all(n <= cap_pages for _, _, n in groups)
    assert sum(n for _, _, n in groups) == sum(-(-k // tpb) for k in kv_lens)
    assert all(prev[1] == nxt[0] for prev, nxt in zip(groups, groups[1:]))


def _site_draft_share_chunks(case, monkeypatch) -> None:
    """The IndexShare draft-extend step's context selection (`_score_and_select`, as
    `mtp_forward` calls it) in equal chunks of a lowered score-table bound, `case` =
    (((prefix, rows), ...), bound, chunk rows): bitwise the one-call scores and `_selection`
    the step ran unchunked, block lists and token selection alike."""
    requests, bound, want = case
    tpb, cr, token_topk = 32, 4, TKC_TOKEN_TOPK
    need = [-(-(p + r) // tpb) for p, r in requests]
    rows = sum(r for _, r in requests)
    gen, cache, table, slot_of = _index_pool(len(requests), need, rows, 12000, 64)
    req = torch.cat(
        [torch.full((r,), int(slot_of[i]), dtype=torch.int32) for i, (_, r) in enumerate(requests)]
    ).to(DEV)
    logical = torch.cat([torch.arange(p, p + r, dtype=torch.int64) for p, r in requests]).to(DEV)
    seq_lens = torch.cat([torch.full((r,), p + r, dtype=torch.int32) for p, r in requests]).to(DEV)
    visible = ((logical + 1) // cr).to(torch.int32)
    row_starts = torch.zeros(rows, dtype=torch.int32, device=DEV)
    q = torch.randn(rows, 6, 128, generator=gen, device=DEV).to(torch.bfloat16)[:, :4]
    core = SimpleNamespace(compress_ratio=cr, token_topk=token_topk)
    columns = table.shape[1] * tpb // cr
    # At the engine's bound, `max_seq_len` 262144 (8196 pages of 32) scores 32704 rows a call.
    assert M._score_chunk_rows(core, table, tpb) == 32704

    def topk():
        return torch.full((rows, token_topk // cr), -7, dtype=torch.int32, device=DEV)

    def selected():
        return torch.full((rows, token_topk + cr - 1), -7, dtype=torch.int32, device=DEV)

    one_topk, one = topk(), selected()
    scores = M._context_index_scores(q, cache, table, logical, req, tpb, cr, True)
    M._selection(core, scores, visible, logical, seq_lens, one_topk, row_starts, one)
    del scores

    monkeypatch.setattr(M, "_SCORE_TABLE_ELEMENTS", bound * columns + 1)
    assert M._score_chunk_rows(core, table, tpb) == bound
    calls = []
    scorer = M._context_index_scores

    def counted(q_rows, *args):
        calls.append(q_rows.shape[0])
        return scorer(q_rows, *args)

    monkeypatch.setattr(M, "_context_index_scores", counted)
    chunked_topk, chunked = topk(), selected()
    M._score_and_select(
        core, cache, q, table, logical, req, tpb, visible, seq_lens, chunked_topk, row_starts,
        0, rows, True, chunked,
    )  # fmt: skip
    assert calls == list(want)
    assert torch.equal(chunked_topk, one_topk), "block lists"
    assert torch.equal(chunked, one), "token selection"


def _site_gen_rows_order(rows, monkeypatch) -> None:
    """A mixed step's generation rows through `_score_and_select` with the step's `_RowOrder`:
    past one wave of rows on the wide (65568-column) table the selection launches in that
    order, bitwise the unordered launch, block lists and token selection alike."""
    tpb, cr, token_topk = 32, 4, TKC_TOKEN_TOPK
    gen, cache, table, slot_of = _index_pool(1, [2900], rows, 3000, rows)
    table[:] = table[int(slot_of[0])]  # every request reads the same pages
    req = torch.arange(rows, dtype=torch.int32, device=DEV)
    logical = torch.randint(1, 2900 * tpb - 1, (rows,), generator=gen, device=DEV)
    seq_lens = (logical + 1).to(torch.int32)
    visible = ((logical + 1) // cr).to(torch.int32)
    row_starts = torch.zeros(rows, dtype=torch.int32, device=DEV)
    q = torch.randn(rows, 6, 128, generator=gen, device=DEV).to(torch.bfloat16)[:, :4]
    core = SimpleNamespace(compress_ratio=cr, token_topk=token_topk)
    seen = []
    op = M.qsa_topk_expand_decode

    def spy(*args, row_order=None, **kwargs):
        seen.append(row_order)
        return op(*args, row_order=row_order, **kwargs)

    monkeypatch.setattr(M, "qsa_topk_expand_decode", spy)
    outs = []
    for order in (None, M._RowOrder()):
        topk = torch.full((rows, token_topk // cr), -7, dtype=torch.int32, device=DEV)
        sel = torch.full((rows, token_topk + cr - 1), -7, dtype=torch.int32, device=DEV)
        M._score_and_select(
            core, cache, q, table, logical, req, tpb, visible, seq_lens, topk, row_starts,
            0, rows, False, sel, order,
        )  # fmt: skip
        outs.append((topk, sel))
    assert seen[0] is None and seen[1] is not None, "only the ordered call passes a row order"
    assert torch.equal(outs[0][0], outs[1][0]), "block lists"
    assert torch.equal(outs[0][1], outs[1][1]), "token selection"


_SITE_CASES = [
    *(
        pytest.param(_site_prologue, (site, layout), id=f"{site} prologue {layout}")
        for site in ("trunk", "draft")
        for layout in PRL_LAYOUTS
    ),
    pytest.param(_site_rowtile_q_in_place, [(5000, 2048)], id="rowtile q in place, one request"),
    pytest.param(
        _site_rowtile_q_in_place, [(3000, 1040), (7000, 1043)], id="rowtile q in place, lone group"
    ),
    pytest.param(_site_rowtile_scratch_groups, None, id="rowtile fp8 scratch groups"),
    pytest.param(
        _site_draft_share_chunks,
        (((88064, 900), (40000, 600), (3, 300)), 512, (512, 512, 512, 264)),
        id="draft index share chunks, three requests",
    ),
    pytest.param(
        _site_draft_share_chunks,
        (((250000, 1100),), 512, (384, 384, 332)),
        id="draft index share chunks, 250k",
    ),
    pytest.param(_site_gen_rows_order, 300, id="generation rows in the step's row order"),
]


@pytest.mark.parametrize("check, case", _SITE_CASES)
def test_call_sites(check, case, monkeypatch) -> None:
    """What the target's call sites hand the entries beyond a cell."""
    check(case, monkeypatch)


# ---- the FP8 KV range probe (`TRTLLM_MODELING_V2_VALIDATE` over an fp8 pool) ----------------
# The pool stores K/V at the unit scale, so a magnitude past the e4m3 maximum saturates. The probe
# reports the largest magnitude of the first eager forward's attention layers, once, and never
# reads a tensor under CUDA graph capture.

PROBE_LAST = 11


def _probe_kv(peak: float = 1.0):
    """K and V of one layer, 5 rows x 2 heads x 8 dims, with `peak` as V's largest value."""
    k = torch.linspace(-1.0, 1.0, 80, device=DEV).reshape(5, 2, 8).to(torch.bfloat16)
    v = torch.linspace(-0.5, 0.5, 80, device=DEV).reshape(5, 2, 8).to(torch.bfloat16)
    v[3, 1, 4] = peak
    return k, v


def _probe_forward(probe, peaks):
    """One forward's attention layers 3, 7 and PROBE_LAST; returns each `observe` result."""
    return [
        probe.observe(layer, *_probe_kv(peak)) for layer, peak in zip((3, 7, PROBE_LAST), peaks)
    ]


def test_a_forward_within_the_e4m3_range_is_silent(monkeypatch) -> None:
    logger = Mock()
    monkeypatch.setattr(M, "logger", logger)
    assert _probe_forward(M._KvRangeProbe(PROBE_LAST), (1.0, 300.0, 448.0)) == [True, True, False]
    logger.warning.assert_not_called()


@pytest.mark.parametrize("peak", [-600.0, float("nan")])
def test_a_magnitude_past_the_e4m3_maximum_is_reported_once(monkeypatch, peak) -> None:
    """A negative value counts by its magnitude; a NaN counts as out of range. The oversized value
    is in a middle layer: the report waits for the forward's last one."""
    logger = Mock()
    monkeypatch.setattr(M, "logger", logger)
    assert _probe_forward(M._KvRangeProbe(PROBE_LAST), (1.0, peak, 1.0)) == [True, True, False]
    logger.warning.assert_called_once()
    assert "e4m3 maximum 448" in logger.warning.call_args.args[0]


def test_the_probe_runs_only_when_asked_over_an_fp8_pool() -> None:
    core = SimpleNamespace(quant_mode=M.QM_FP8_KV_CACHE, attn_layers=[3, 7, PROBE_LAST])
    assert (
        M._KvRangeProbe.for_target(
            core,
            True,
        )._last
        == PROBE_LAST
    )
    assert (
        M._KvRangeProbe.for_target(
            core,
            False,
        )
        is None
    )
    for quant_mode in (0, M.QM_NVFP4_KV_CACHE):
        other = SimpleNamespace(quant_mode=quant_mode, attn_layers=core.attn_layers)
        assert (
            M._KvRangeProbe.for_target(
                other,
                True,
            )
            is None
        )


def test_observing_under_capture_reads_nothing(monkeypatch) -> None:
    logger = Mock()
    monkeypatch.setattr(M, "logger", logger)
    probe = M._KvRangeProbe(PROBE_LAST)
    k, v = _probe_kv(1000.0)
    scratch = torch.zeros(1, device=DEV)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        scratch.add_(1)  # warm the allocator off the capture stream
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    kept = []
    with torch.cuda.graph(graph):
        scratch.add_(1)
        # The last layer, with an out-of-range value: a read here would fail the capture (a host
        # sync) and a report would fire.
        kept.append(probe.observe(PROBE_LAST, k, v))
    assert kept == [True], "a captured forward does not end the probe"
    logger.warning.assert_not_called()
    # The first eager forward after capture is what reports.
    assert _probe_forward(probe, (1.0, 1.0, 1000.0)) == [True, True, False]
    logger.warning.assert_called_once()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host and SM107 GPU tests for the sm_107 dep target's context request grouping (`_ctx_workspace`,
`_attn_ctx`, and group-wise V up-projection)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.convert_req_index_to_global import (  # noqa: E501
    convert_req_index_to_global,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_decode import (  # noqa: E501
    flash_mla_sparse_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_prefill import (  # noqa: E501
    flash_mla_sparse_prefill,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.flash_mla import get_mla_metadata

_LAYERS, _TPB, _TOPK, _HEADS = 72, 32, 2048, 64
_LAT_DIM, _NOPE, _TILE, _ROW_BYTES = 576, 512, 128, 656
_SHARED = 35
_SOURCES = [_SHARED if i >= 39 and i % 4 == 3 else i for i in range(_LAYERS)]
_OWNERS = [i for i in range(_LAYERS) if _SOURCES[i] == i]
_WRITTEN = (1, 35, 36)
_RUN = (1, 35, 36, 39)
_SUB = M._CTX_DECODE_ROWS
_HELD, _BLOCKS, _TABLE, _SCALE, _SEED = 8192, 1200, (16, 1024), 128**-0.5, 1077
_AGREE, _FP32_BAND, _SAMPLED = 1e-3, 1e-2, 128


def _cumsum(lens, dev=None) -> torch.Tensor:
    return torch.tensor([0, *lens], dtype=torch.int64, device=dev).cumsum(0)


def _host_step(contexts) -> dict:
    new = [n for _, n in contexts]
    kv = [c + n for c, n in contexts]
    return dict(
        num_contexts=len(contexts),
        num_ctx_tokens=sum(new),
        num_tokens=sum(new),
        ctx_cached_tokens=sum(c for c, _ in contexts),
        cu_ctx_kv=_cumsum(kv),
        host_cu_ctx_new=_cumsum(new).tolist(),
        host_cu_ctx_kv=_cumsum(kv).tolist(),
        skip_ctx=False,
        latent_pool=None,
        latent_kv=None,
        block_table=None,
        tokens_per_block=_TPB,
    )


def _target(held: int):
    target = M.PrefillTarget.__new__(M.PrefillTarget)
    target.core = SimpleNamespace(
        heads=_HEADS,
        kv_lora=_NOPE,
        v_dim=128,
        lat_dim=_LAT_DIM,
        ctx_workspace_rows=held,
        softmax_scale=_SCALE,
        idx_topk=_TOPK,
        _stride_factor=len(_OWNERS) * _TPB,
        _pool_row=[_OWNERS.index(_SOURCES[i]) for i in range(_LAYERS)],
    )
    return target


def _rows_of(view: torch.Tensor, base: torch.Tensor) -> tuple[int, int]:
    assert view.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
    row = base[0].numel() * base.element_size()
    lo = (view.data_ptr() - base.data_ptr()) // row
    return lo, lo + view.shape[0]


@pytest.mark.cpu_only
def test_groups_by_request_kv_and_workspace_rows(monkeypatch) -> None:
    """Host grouping into workspace/decode groups and workspace row sizing up to max_seq_len."""
    monkeypatch.setattr(M, "get_mla_metadata", lambda: (None, None))
    cases = [
        ([(7, 3), (0, 6)], [((0, 9), "workspace", 16)]),
        ([(20, 5), (10, 5)], [((0, 10), "workspace", 40)]),
        ([(31, 10)], [((0, 10), "decode", [(0, 10)])]),
        ([(10, 5), (10, 5), (10, 5)], [((0, 10), "workspace", 30), ((10, 15), "workspace", 15)]),
        (
            [(5, 5), (31, 10), (35, 6), (5, 5)],
            [
                ((0, 5), "workspace", 10),
                ((5, 21), "decode", [(0, 16)]),
                ((21, 26), "workspace", 10),
            ],
        ),
    ]
    for contexts, expected in cases:
        step = _host_step(contexts)
        ctx = _target(40)._ctx_workspace(step, step["num_ctx_tokens"], torch.device("cpu"))
        assert [g.rows for g in ctx.groups] == [rows for rows, _, _ in expected]
        for g, (_, kind, shape) in zip(ctx.groups, expected):
            if kind == "decode":
                assert g.n_kv is None and g.sub_batches == shape
            else:
                assert g.n_kv == shape

    for (cp, cr), tokens, reqs, max_seq, rows in (
        ((False, False), 32768, 16, 32768, 32768),
        ((True, True), 32768, 16, 32768, 1 << 19),
        ((True, True), 16384, 32, 600000, 600000),
        ((True, True), 16384, 32, 1048576, 1 << 20),
        ((True, False), 16384, 32, 2097152, 1 << 20),
    ):
        md = SimpleNamespace(
            runtime_features=SimpleNamespace(chunked_prefill=cp, cache_reuse=cr),
            max_num_tokens=tokens,
            max_num_requests=reqs,
            max_seq_len=max_seq,
        )
        assert M._dep_ctx_workspace_rows(md) == rows


def _dev_rows(n: int, g: torch.Generator, nope: bool) -> torch.Tensor:
    dev = g.device
    codes = ((torch.rand(n, _NOPE, generator=g, device=dev) * 2 - 1) * 448).to(torch.float8_e4m3fn)
    scale = torch.exp2(torch.randint(-10, -3, (n, _NOPE // _TILE), generator=g, device=dev).float())
    rope = (
        torch.zeros(n, _LAT_DIM - _NOPE, device=dev)
        if nope
        else torch.randn(n, _LAT_DIM - _NOPE, generator=g, device=dev) * 0.5
    )
    return torch.cat(
        [
            codes.view(torch.uint8),
            scale.view(torch.uint8),
            rope.to(torch.bfloat16).view(torch.uint8),
        ],
        dim=1,
    )


def _dequant(rows: torch.Tensor) -> torch.Tensor:
    codes = rows[:, :_NOPE].contiguous().view(torch.float8_e4m3fn).float()
    scale = rows[:, _NOPE : _NOPE + 16].contiguous().view(torch.float32)
    nope = (codes.view(-1, _NOPE // _TILE, _TILE) * scale[..., None]).view(-1, _NOPE)
    rope = rows[:, _NOPE + 16 :].contiguous().view(torch.bfloat16)
    return torch.cat([nope.to(torch.bfloat16), rope], dim=1)


def _selections(pos: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    p = pos.long()[:, None]
    col = torch.arange(_TOPK, device=pos.device)[None]
    lo = col * (p + 1) // _TOPK
    hi = (col + 1) * (p + 1) // _TOPK
    draw = torch.minimum(
        lo + (torch.rand(pos.numel(), _TOPK, generator=g, device=pos.device) * (hi - lo)).long(),
        hi - 1,
    )
    draw[:, -1] = pos
    return torch.where(p < _TOPK, torch.where(col <= p, col, -1), draw).to(torch.int32)


@pytest.fixture(scope="module")
def env():
    if not torch.cuda.is_available() or get_sm_version() != 107:
        pytest.skip("sm_107 dep context paths require VR200/SM107")
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(_SEED)
    pool = torch.full(
        (_BLOCKS, len(_OWNERS), _TPB, _ROW_BYTES), 0xFF, dtype=torch.uint8, device=dev
    )
    rows = {layer: _OWNERS.index(layer) for layer in _WRITTEN}
    for layer, row in rows.items():
        pool[:, row] = _dev_rows(_BLOCKS * _TPB, g, nope=layer == _SHARED).view(
            _BLOCKS, _TPB, _ROW_BYTES
        )
    return SimpleNamespace(dev=dev, pool=pool, kv=pool.view(-1, _TPB, 1, _ROW_BYTES), rows=rows)


def _step(env, contexts, seed: int) -> SimpleNamespace:
    dev = env.dev
    g = torch.Generator(device=dev).manual_seed(_SEED + seed)
    kv_lens = [c + n for c, n in contexts]
    pages = [-(-k // _TPB) for k in kv_lens]
    order = torch.randperm(_BLOCKS, generator=g, device=dev).to(torch.int32)
    table = torch.zeros(_TABLE, dtype=torch.int32, device=dev)
    used = 0
    for r, n in enumerate(pages):
        table[r, :n] = order[used : used + n]
        used += n
    req_idx = torch.cat(
        [torch.full((n,), r, dtype=torch.int32, device=dev) for r, (_, n) in enumerate(contexts)]
    )
    pos = torch.cat([torch.arange(c, c + n, device=dev) for c, n in contexts])
    q = (torch.randn(pos.numel(), _HEADS, _LAT_DIM, generator=g, device=dev) * 0.1).to(
        torch.bfloat16
    )
    step = _host_step(contexts)
    step.update(
        cu_ctx_kv=step["cu_ctx_kv"].to(dev),
        block_table=table,
        latent_pool=env.pool,
        latent_kv=env.kv,
    )
    return SimpleNamespace(
        step=step,
        contexts=list(contexts),
        kv_lens=kv_lens,
        tc=pos.numel(),
        req_idx=req_idx,
        topk=_selections(pos, g),
        q=q,
        table=table,
    )


def _decode(env, s, layer: int, lo: int, hi: int, bounds) -> torch.Tensor:
    slots = convert_req_index_to_global(
        s.req_idx[lo:hi],
        s.table,
        s.topk[lo:hi],
        _TPB,
        _TOPK,
        len(_OWNERS) * _TPB,
        _OWNERS.index(layer),
    )
    out = torch.empty(hi - lo, _HEADS, _NOPE, dtype=torch.bfloat16, device=env.dev)
    for a, b in bounds:
        flash_mla_sparse_decode(
            s.q[lo + a : lo + b], env.kv, slots[a:b], get_mla_metadata()[0], _SCALE, out[a:b]
        )
    return out


@pytest.mark.parametrize(
    "contexts, expected_groups, seed",
    [
        ([(1000, 500), (500, 500)], [((0, 1000), "workspace")], 1),
        (
            [(3000, 1000), (2000, 500), (4000, 800)],
            [((0, 1500), "workspace"), ((1500, 2300), "workspace")],
            3,
        ),
        (
            [(1500, 500), (9000, 700), (2000, 300), (12000, 600), (500, 400)],
            [
                ((0, 500), "workspace"),
                ((500, 1200), "decode"),
                ((1200, 1500), "workspace"),
                ((1500, 2100), "decode"),
                ((2100, 2500), "workspace"),
            ],
            4,
        ),
        (
            [(2000, 1000), (9000, 9000)],
            [((0, 1000), "workspace"), ((1000, 10000), "decode")],
            5,
        ),
    ],
    ids=["small_group", "two_ws_groups", "alternating", "decode_two_sub_batches"],
)
def test_ctx_groups_gpu(env, contexts, expected_groups, seed) -> None:
    """Grouped context attention matches standalone prefill/decode bitwise and fp32 within 1e-2."""
    s = _step(env, contexts, seed)
    target = _target(_HELD)
    ctx = target._ctx_workspace(s.step, s.tc, env.dev)
    ws = torch.empty(_HELD, _LAT_DIM, dtype=torch.bfloat16, device=env.dev)
    rows_of_attn = torch.empty(s.tc, 1, device=env.dev)
    out = torch.empty(s.tc, _HEADS, _NOPE, dtype=torch.bfloat16, device=env.dev)

    def capture(L, lat, attn_rows):
        lo, hi = _rows_of(attn_rows, rows_of_attn)
        out[lo:hi].copy_(lat)

    target._v_up = capture
    kinds = ["decode" if g.n_kv is None else "workspace" for g in ctx.groups]
    assert list(zip([g.rows for g in ctx.groups], kinds)) == expected_groups
    new_starts = _cumsum([n for _, n in contexts]).tolist()
    g_cpu = torch.Generator().manual_seed(_SEED + seed)
    rows = torch.randperm(s.tc, generator=g_cpu)[:_SAMPLED].to(env.dev)

    for layer in _RUN:
        src = _SOURCES[layer]
        out.fill_(float("nan"))
        ws.fill_(float("nan"))
        L = SimpleNamespace(kv_source=src, indexer=None if layer == 39 else object())
        target._attn_ctx(s.step, L, s.q, rows_of_attn, s.req_idx, s.topk, ctx, ws)
        assert bool(torch.isfinite(out).all())
        for grp in ctx.groups:
            q0, q1 = grp.rows
            if grp.n_kv is None:
                ref = _decode(env, s, src, q0, q1, grp.sub_batches)
                assert torch.equal(out[q0:q1].view(torch.int16), ref.view(torch.int16))
            else:
                for r in range(len(contexts)):
                    a, b = new_starts[r], new_starts[r + 1]
                    if not q0 <= a < q1:
                        continue
                    p = torch.arange(s.kv_lens[r], device=env.dev)
                    req_kv = _dequant(
                        env.pool[s.table[r, p // _TPB].long(), env.rows[src], p % _TPB]
                    )
                    own = torch.empty(b - a, _HEADS, _NOPE, dtype=torch.bfloat16, device=env.dev)
                    flash_mla_sparse_prefill(s.q[a:b], req_kv, s.topk[a:b], _SCALE, own)
                    assert torch.equal(out[a:b].view(torch.int16), own.view(torch.int16))
        bounds = [(lo, min(lo + _SUB, s.tc)) for lo in range(0, s.tc, _SUB)]
        whole = _decode(env, s, src, 0, s.tc, bounds)
        assert float((out.float() - whole.float()).norm() / whole.float().norm()) <= _AGREE

        # Sampled fp32 exactness check.
        sel = s.topk[rows].long()
        req = s.req_idx[rows].long()
        key = sel.clamp_min(0)
        k = (
            _dequant(
                env.pool[s.table[req[:, None], key // _TPB].long(), env.rows[src], key % _TPB].view(
                    -1, _ROW_BYTES
                )
            )
            .float()
            .view(rows.numel(), _TOPK, _LAT_DIM)
        )
        with true_fp32_matmul():
            logits = (torch.matmul(s.q[rows].float(), k.transpose(1, 2)) * _SCALE).masked_fill(
                ~(sel >= 0)[:, None, :], float("-inf")
            )
            exact = torch.matmul(torch.softmax(logits, -1), k[..., :_NOPE])
        assert float((out[rows].float() - exact).norm() / exact.norm()) < _FP32_BAND


def test_v_projection_by_group_is_bitwise_equal(env) -> None:
    """Group-wise `_v_up` projection inside `_attn_ctx` matches whole-step `bmm_out` bitwise."""
    s = _step(env, [(1500, 500), (9000, 700), (2000, 300), (12000, 600), (500, 400)], seed=6)
    target = _target(_HELD)
    ctx = target._ctx_workspace(s.step, s.tc, env.dev)
    ws = torch.empty(_HELD, _LAT_DIM, dtype=torch.bfloat16, device=env.dev)
    attn = torch.empty(s.tc, _HEADS * 128, dtype=torch.bfloat16, device=env.dev)
    lat = torch.empty(s.tc, _HEADS, _NOPE, dtype=torch.bfloat16, device=env.dev)
    project = target._v_up

    def capture(L, group_lat, rows):
        lo, hi = _rows_of(rows, attn)
        lat[lo:hi].copy_(group_lat)
        project(L, group_lat, rows)

    target._v_up = capture
    whole = torch.empty_like(attn)
    g = torch.Generator(device=env.dev).manual_seed(_SEED + 9)
    v_b_t = torch.transpose(
        (torch.randn(_HEADS, 128, _NOPE, generator=g, device=env.dev) * 0.05).to(torch.bfloat16),
        1,
        2,
    )
    for layer in _RUN:
        L = SimpleNamespace(
            kv_source=_SOURCES[layer], indexer=None if layer == 39 else object(), v_b_t=v_b_t
        )
        attn.fill_(float("nan"))
        target._attn_ctx(s.step, L, s.q, attn, s.req_idx, s.topk, ctx, ws)
        bmm_out(
            torch.transpose(lat, 0, 1),
            v_b_t,
            torch.transpose(whole.view(s.tc, _HEADS, 128), 0, 1),
        )
        assert torch.equal(attn.view(torch.int16), whole.view(torch.int16)), layer

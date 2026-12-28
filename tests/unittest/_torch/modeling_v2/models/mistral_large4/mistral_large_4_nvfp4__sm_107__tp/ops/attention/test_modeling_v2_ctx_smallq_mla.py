# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU dispatch/boundary and SM107 GPU numerical parity tests for SM107 TP4 small-context
direct paged-FP8 MLA."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.attention import (  # noqa: E501
    flash_mla_sparse_ctx as ctx_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.attention.flash_mla_sparse_ctx import (  # noqa: E501
    flash_mla_sparse_ctx as op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_ds_mla_sparse_decode import (  # noqa: E501
    build as build_ds_mla_decode,
)

__extra_import_path__ = ["../../../../.."]
from _validating import validating  # noqa: E402

_OWNERS = 4
_TPB = 32
_TOPK = 2048
_FLASH_HEADS = 64
_LAT_DIM = 576
_NOPE = 512
_TILE = 128
_ROW_BYTES = 656
_SCALE = 128**-0.5

_SM107_SKIP = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires VR200/SM107",
)

_COMPILED_CACHE: dict[tuple[int, int], object] = {}


def _compiled_decode(heads: int):
    dev = torch.cuda.current_device()
    key = (dev, heads)
    if key not in _COMPILED_CACHE:
        _COMPILED_CACHE[key] = build_ds_mla_decode(dev, num_heads=heads)
    return _COMPILED_CACHE[key]


def _make_cpu_target(
    *,
    tp_rank: int = 0,
    tp_size: int = 4,
    enable_attention_dp: bool = False,
    ctx_workspace_rows: int = 1 << 19,
    has_mla_decode: bool = True,
    enabled: bool = True,
) -> M.PrefillTarget:
    target = M.PrefillTarget.__new__(M.PrefillTarget)
    target.core = SimpleNamespace(
        tp_rank=tp_rank,
        tp_size=tp_size,
        enable_attention_dp=enable_attention_dp,
        ctx_workspace_rows=ctx_workspace_rows,
        lat_dim=_LAT_DIM,
        heads=64 // tp_size,
        v_dim=128,
        kv_lora=_NOPE,
        qk_dim=128,
        idx_topk=_TOPK,
        softmax_scale=_SCALE,
        shared_source=[i == 35 for i in range(72)],
        _pool_row=[35 if (i >= 39 and i % 4 == 3) else i for i in range(72)],
        _stride_factor=_OWNERS * _TPB,
        _mla_decode=object() if has_mla_decode else None,
    )
    target._ws_buf = None
    target._gvr_ws = None
    target._ctx_smallq_mla_supported = enabled and tp_size == 4 and not enable_attention_dp
    return target


def _make_step(kv_lens: list[int], *, dev: torch.device = torch.device("cpu")) -> dict:
    cu_kv = torch.tensor([0, *kv_lens], dtype=torch.int64, device=dev).cumsum(0)
    return dict(
        num_contexts=len(kv_lens),
        cu_ctx_kv=cu_kv,
        host_cu_ctx_kv=cu_kv.cpu().tolist(),
    )


# --------------------------------------------------------------------------- CPU unit tests


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "total_kv,expected_threshold",
    [
        (0, 0),
        (-1, 0),
        (1, 256),
        (1023, 256),
        (1024, 257),
        (131072, 384),
        (524288, 768),
        (786432, 1024),
        (1048576, 1024),
    ],
)
def test_threshold_formula_exact_values(total_kv: int, expected_threshold: int) -> None:
    assert M._ctx_smallq_mla_threshold(total_kv) == expected_threshold


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "total_kv,tc,room,expect_direct",
    [
        # K=131072 -> threshold = min(1024, 256 + 131072 // 1024) = 384.
        (131072, 1, 1 << 19, True),
        (131072, 383, 1 << 19, True),
        (131072, 384, 1 << 19, True),
        (131072, 385, 1 << 19, False),
        # K=1048576 -> threshold capped at max_q = 1024 (use room >= 1048576 to isolate in-room).
        (1048576, 1024, 1 << 20, True),
        (1048576, 1025, 1 << 20, False),
        # K=524288 -> threshold = 768, exact room boundary.
        (524288, 768, 1 << 19, True),
        (524288, 769, 1 << 19, False),
        # Zero queries or zero KV never route to direct decode.
        (131072, 0, 1 << 19, False),
        (0, 16, 1 << 19, False),
    ],
)
def test_smallq_threshold_boundaries(
    total_kv: int, tc: int, room: int, expect_direct: bool
) -> None:
    """Verify exact inclusive boundary tc <= min(1024, 256 + total_kv // 1024)."""
    target = _make_cpu_target(ctx_workspace_rows=room, enabled=True)
    assert target._use_ctx_smallq_direct_mla(tc, total_kv) is expect_direct


@pytest.mark.cpu_only
def test_ctx_workspace_direct_vs_workspace_and_overflow_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overflow (total_kv > room) ALWAYS takes precedence over small-Q direct decode."""
    fake_sched = object()
    get_meta_calls = 0

    def _fake_meta():
        nonlocal get_meta_calls
        get_meta_calls += 1
        return (fake_sched, None)

    monkeypatch.setattr(M, "get_mla_metadata", _fake_meta)
    # Keep room small on CPU so torch.empty([room, 576]) is tiny.
    target = _make_cpu_target(ctx_workspace_rows=2048, enabled=True)

    # 1. Small Q in-room (total_kv=1024 -> threshold=257, tc=257): direct paged FP8 path.
    ctx_direct = target._ctx_workspace(_make_step([1024]), tc=257, dev=torch.device("cpu"))
    assert ctx_direct.ws_buf is None
    assert ctx_direct.direct_decode is True
    assert ctx_direct.sub_batches == [(0, 257)]
    assert ctx_direct.sched == {}
    assert get_meta_calls == 0
    # Held workspace buffer is still allocated once on first context step to preserve KV sizing.
    assert target._ws_buf is not None and target._ws_buf.shape == (2048, _LAT_DIM)

    # 2. Just above threshold (tc=258 > 257, total_kv=1024 <= 2048): baseline workspace path.
    ctx_ws = target._ctx_workspace(_make_step([1024]), tc=258, dev=torch.device("cpu"))
    assert ctx_ws.ws_buf is not None and ctx_ws.ws_buf.shape == (1024, _LAT_DIM)
    assert ctx_ws.kept is not None and ctx_ws.kept.shape == (1024, _LAT_DIM)
    assert not getattr(ctx_ws, "direct_decode", False)

    # 3. Overflow (total_kv=2049 > room=2048) even with small tc=1: MUST preserve overflow path.
    ctx_ovf = target._ctx_workspace(_make_step([2049]), tc=1, dev=torch.device("cpu"))
    assert ctx_ovf.ws_buf is None
    assert ctx_ovf.direct_decode is False
    assert ctx_ovf.sub_batches == [(0, 1)]
    assert ctx_ovf.sched == {1: fake_sched}
    assert get_meta_calls == 1


@pytest.mark.cpu_only
def test_non_tp4_adp_and_missing_compiled_mla_decode_bypass() -> None:
    """Only TP4 without ADP and with compiled `_mla_decode` activates small-Q direct MLA."""
    for tp_size in (1, 2, 8, 16):
        t = _make_cpu_target(tp_size=tp_size, enabled=True)
        assert t._use_ctx_smallq_direct_mla(64, 131072) is False

    t_adp = _make_cpu_target(tp_size=4, enable_attention_dp=True, enabled=True)
    assert t_adp._use_ctx_smallq_direct_mla(64, 131072) is False

    t_no_compiled = _make_cpu_target(tp_size=4, has_mla_decode=False, enabled=True)
    assert t_no_compiled._use_ctx_smallq_direct_mla(64, 131072) is False


@pytest.mark.cpu_only
def test_direct_path_skips_dequant_and_shared_layer35_cache_and_uses_unpadded_scratch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct paged-FP8 path never calls dequant/prefill/FlashMLA, leaves ctx.ws untouched on
    layer-35 owner + sharers, and allocates unpadded [rows, heads, 576] fused_q."""
    tc = 64
    heads = 16
    target = _make_cpu_target(ctx_workspace_rows=1024, enabled=True)
    ctx = target._ctx_workspace(_make_step([512]), tc=tc, dev=torch.device("cpu"))
    assert ctx.ws_buf is None and ctx.direct_decode is True

    # Unpadded scratch on direct decode steps vs 64-head zero-padded on workspace/overflow steps.
    s_direct = target._scratch(tc, torch.bfloat16, torch.device("cpu"), pad_heads=False)
    assert tuple(s_direct.fused_q.shape) == (tc, heads, _LAT_DIM)
    s_padded = target._scratch(tc, torch.bfloat16, torch.device("cpu"), pad_heads=True)
    assert tuple(s_padded.fused_q.shape) == (tc, _FLASH_HEADS, _LAT_DIM)
    assert float(s_padded.fused_q[:, heads:].abs().max()) == 0.0

    # Spy on every backend inside flash_mla_sparse_ctx.
    direct_calls: list[dict] = []

    def _fake_cute_decode(q, kv, sel, scale, out, **kwargs):
        direct_calls.append(dict(q_shape=tuple(q.shape), out_shape=tuple(out.shape), **kwargs))
        out.fill_(float(kwargs["layer_id"]))
        return out

    dequant_spy = Mock(side_effect=AssertionError("dequant must not run on direct path"))
    prefill_spy = Mock(side_effect=AssertionError("prefill must not run on direct path"))
    conv_spy = Mock(side_effect=AssertionError("convert_req_index must not run on direct path"))
    flash_dec_spy = Mock(side_effect=AssertionError("flash_decode must not run on direct path"))

    monkeypatch.setattr(ctx_mod, "cute_dsl_ds_mla_sparse_decode", _fake_cute_decode)
    monkeypatch.setattr(ctx_mod, "ds_mla_dequant_gather_tiled", dequant_spy)
    monkeypatch.setattr(ctx_mod, "flash_mla_sparse_prefill", prefill_spy)
    monkeypatch.setattr(ctx_mod, "convert_req_index_to_global", conv_spy)
    monkeypatch.setattr(ctx_mod, "flash_mla_sparse_decode", flash_dec_spy)

    pool = torch.zeros((4, _OWNERS, _TPB, _ROW_BYTES), dtype=torch.uint8)
    latent_kv = pool.view(-1, _TPB, 1, _ROW_BYTES)
    block_table = torch.zeros((1, 16), dtype=torch.int32)
    req_idx = torch.zeros((tc,), dtype=torch.int32)
    sel = torch.full((tc, _TOPK), -1, dtype=torch.int32)
    step = dict(
        latent_pool=pool,
        latent_kv=latent_kv,
        block_table=block_table,
        tokens_per_block=_TPB,
    )

    # Run layer 35 (shared_source owner) and sharers 39 and 43 (kv_source=35).
    for layer_idx in (35, 39, 43):
        L = SimpleNamespace(index=layer_idx, kv_source=35)
        lat_out = torch.empty((tc, heads, _NOPE), dtype=torch.bfloat16)
        target._attn_ctx(step, L, s_direct.fused_q, lat_out, req_idx, sel, ctx)
        assert float(lat_out[0, 0, 0]) == 35.0

    assert len(direct_calls) == 3
    for call in direct_calls:
        assert call["q_shape"] == (tc, heads, _LAT_DIM)
        assert call["out_shape"] == (tc, heads, _NOPE)
        assert call["compiled"] is target.core._mla_decode
        assert call["layer_id"] == 35
        assert call["block_size"] == _TPB
        assert call["stride_factor"] == _OWNERS * _TPB
    assert not hasattr(ctx, "ws")
    dequant_spy.assert_not_called()
    prefill_spy.assert_not_called()
    conv_spy.assert_not_called()
    flash_dec_spy.assert_not_called()


@pytest.mark.cpu_only
def test_overflow_still_calls_convert_and_flash_mla_decode_even_when_smallq_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When total_kv > room, flash_mla_sparse_ctx must use convert_req_index_to_global +
    flash_mla_sparse_decode (NOT cute_dsl_ds_mla_sparse_decode), even with smallq enabled."""
    tc = 16
    heads = 16
    fake_sched = object()
    monkeypatch.setattr(M, "get_mla_metadata", lambda: (fake_sched, None))

    target = _make_cpu_target(ctx_workspace_rows=512, enabled=True)
    ctx = target._ctx_workspace(_make_step([600]), tc=tc, dev=torch.device("cpu"))
    assert ctx.ws_buf is None and ctx.direct_decode is False

    cute_spy = Mock(side_effect=AssertionError("direct cute decode must not run on overflow"))
    conv_spy = Mock(return_value=torch.full((tc, _TOPK), -1, dtype=torch.int32))
    flash_dec_spy = Mock(side_effect=lambda q, kv, s, sc, scale, out: out.fill_(7.0))

    monkeypatch.setattr(ctx_mod, "cute_dsl_ds_mla_sparse_decode", cute_spy)
    monkeypatch.setattr(ctx_mod, "convert_req_index_to_global", conv_spy)
    monkeypatch.setattr(ctx_mod, "flash_mla_sparse_decode", flash_dec_spy)

    pool = torch.zeros((4, _OWNERS, _TPB, _ROW_BYTES), dtype=torch.uint8)
    step = dict(
        latent_pool=pool,
        latent_kv=pool.view(-1, _TPB, 1, _ROW_BYTES),
        block_table=torch.zeros((1, 32), dtype=torch.int32),
        tokens_per_block=_TPB,
    )
    L = SimpleNamespace(index=0, kv_source=0)
    fused_q = torch.zeros((tc, _FLASH_HEADS, _LAT_DIM), dtype=torch.bfloat16)
    lat_out = torch.empty((tc, heads, _NOPE), dtype=torch.bfloat16)
    target._attn_ctx(
        step,
        L,
        fused_q,
        lat_out,
        torch.zeros((tc,), dtype=torch.int32),
        torch.full((tc, _TOPK), -1, dtype=torch.int32),
        ctx,
    )
    cute_spy.assert_not_called()
    conv_spy.assert_called_once()
    flash_dec_spy.assert_called_once()
    assert flash_dec_spy.call_args.args[3] is fake_sched
    assert float(lat_out[0, 0, 0]) == 7.0


@pytest.mark.cpu_only
def test_mixed_context_plus_gen_tail_preserves_slices_and_unpadded_scratch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed step (rows > tc) with small-Q direct context passes exact disjoint [:tc] and [tc:]
    views of fused_q, lat_out, req_idx, and topk_buf without clobbering the GEN tail."""
    tc = 12
    gen = 4
    rows = tc + gen
    heads = 16
    target = _make_cpu_target(ctx_workspace_rows=1024, enabled=True)
    ctx = target._ctx_workspace(_make_step([512]), tc=tc, dev=torch.device("cpu"))
    assert ctx.ws_buf is None and ctx.direct_decode is True

    # pad_heads is False for direct small-Q context, matching DecodeTarget's [rows, heads, 576].
    pad_heads = ctx is not None and not getattr(ctx, "direct_decode", False)
    assert pad_heads is False
    s = target._scratch(rows, torch.bfloat16, torch.device("cpu"), pad_heads=pad_heads)
    assert tuple(s.fused_q.shape) == (rows, heads, _LAT_DIM)

    # Stub upstream ops inside PrefillTarget._attention so we observe exact ctx vs gen slices.
    monkeypatch.setattr(
        M,
        "cute_dsl_fp8_block_scale_linear",
        lambda x, w, ws: torch.zeros((x.shape[0], heads * 128), dtype=torch.bfloat16),
    )
    monkeypatch.setattr(M, "ssmax_scaling_fused_q", lambda *a, **kw: None)
    monkeypatch.setattr(M, "bmm_out", lambda a, b, out: out.zero_())
    monkeypatch.setattr(M, "ds_mla_rope_append", lambda *a, **kw: None)

    ctx_call: dict = {}
    gen_call: dict = {}

    def _fake_ctx_decode(q, kv, sel, scale, out, **kwargs):
        ctx_call.update(
            q_ptr=q.data_ptr(),
            q_shape=tuple(q.shape),
            out_ptr=out.data_ptr(),
            out_shape=tuple(out.shape),
            sel_ptr=sel.data_ptr(),
            req_id=kwargs["req_id"].clone(),
            layer_id=kwargs["layer_id"],
        )
        out.fill_(11.0)
        return out

    def _fake_gen_decode(q, kv, sel, scale, out, **kwargs):
        gen_call.update(
            q_ptr=q.data_ptr(),
            q_shape=tuple(q.shape),
            out_ptr=out.data_ptr(),
            out_shape=tuple(out.shape),
            sel_ptr=sel.data_ptr(),
            req_id=kwargs["req_id"].clone(),
            layer_id=kwargs["layer_id"],
        )
        out.fill_(22.0)
        return out

    monkeypatch.setattr(ctx_mod, "cute_dsl_ds_mla_sparse_decode", _fake_ctx_decode)
    monkeypatch.setattr(M, "cute_dsl_ds_mla_sparse_decode", _fake_gen_decode)

    pool = torch.zeros((4, _OWNERS, _TPB, _ROW_BYTES), dtype=torch.uint8)
    step = dict(
        latent_pool=pool,
        latent_kv=pool.view(-1, _TPB, 1, _ROW_BYTES),
        block_table=torch.zeros((2, 32), dtype=torch.int32),
        tokens_per_block=_TPB,
    )
    L = SimpleNamespace(
        index=39,
        kv_source=35,
        owner=False,
        rope=False,
        nope=128,
        wq=None,
        wq_s=None,
        ssmax_s=None,
        ssmax_b=None,
        k_b=None,
        v_b_t=None,
        indexer=None,
    )
    x = torch.zeros((rows, 6144), dtype=torch.bfloat16)
    pos = torch.arange(rows, dtype=torch.int32)
    req_idx = torch.cat(
        [torch.zeros((tc,), dtype=torch.int32), torch.ones((gen,), dtype=torch.int32)]
    )
    topk_buf = torch.full((rows, _TOPK), -1, dtype=torch.int32)

    target._attention(step, L, x, pos, req_idx, topk_buf, s, ctx, tc, True, True)

    assert ctx_call["q_shape"] == (tc, heads, _LAT_DIM)
    assert gen_call["q_shape"] == (gen, heads, _LAT_DIM)
    assert ctx_call["out_shape"] == (tc, heads, _NOPE)
    assert gen_call["out_shape"] == (gen, heads, _NOPE)
    assert ctx_call["q_ptr"] == s.fused_q[:tc].data_ptr()
    assert gen_call["q_ptr"] == s.fused_q[tc:].data_ptr()
    assert ctx_call["out_ptr"] == s.lat_out[:tc].data_ptr()
    assert gen_call["out_ptr"] == s.lat_out[tc:].data_ptr()
    assert ctx_call["sel_ptr"] == topk_buf[:tc].data_ptr()
    assert gen_call["sel_ptr"] == topk_buf[tc:].data_ptr()
    assert torch.equal(ctx_call["req_id"], torch.zeros((tc,), dtype=torch.int32))
    assert torch.equal(gen_call["req_id"], torch.ones((gen,), dtype=torch.int32))
    assert ctx_call["layer_id"] == 35 and gen_call["layer_id"] == 35
    assert bool((s.lat_out[:tc] == 11.0).all())
    assert bool((s.lat_out[tc:] == 22.0).all())


# --------------------------------------------------------------------------- SM107 GPU tests


def _dev_rows(n: int, g: torch.Generator, *, nope: bool = False) -> torch.Tensor:
    dev = g.device
    codes = ((torch.rand(n, _NOPE, generator=g, device=dev) * 2 - 1) * 448).to(torch.float8_e4m3fn)
    scale = torch.exp2(torch.randint(-10, -3, (n, _NOPE // _TILE), generator=g, device=dev).float())
    rope = (
        torch.zeros(n, _LAT_DIM - _NOPE, dtype=torch.bfloat16, device=dev)
        if nope
        else (torch.randn(n, _LAT_DIM - _NOPE, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    )
    return torch.cat([codes.view(torch.uint8), scale.view(torch.uint8), rope.view(torch.uint8)], 1)


def _selections(
    pos: torch.Tensor, g: torch.Generator, *, scatter_holes: bool = False
) -> torch.Tensor:
    p = pos.long()[:, None]
    col = torch.arange(_TOPK, device=pos.device)[None]
    lo = col * (p + 1) // _TOPK
    hi = (col + 1) * (p + 1) // _TOPK
    draw = torch.minimum(
        lo + (torch.rand(pos.numel(), _TOPK, generator=g, device=pos.device) * (hi - lo)).long(),
        hi - 1,
    )
    draw[:, -1] = pos
    sel = torch.where(p < _TOPK, torch.where(col <= p, col, -1), draw).to(torch.int32)
    if scatter_holes:
        hole_mask = torch.rand(sel.shape, generator=g, device=pos.device) < 0.25
        # Keep the final column valid on non-empty rows so rows remain active unless forced all -1.
        hole_mask[:, -1] = False
        sel = torch.where(hole_mask, torch.full_like(sel, -1), sel)
    return sel


def _build_gpu_fixture(
    *,
    contexts: tuple[tuple[int, int], ...],
    heads: int,
    seed: int,
    pool_row: int = 1,
    nope: bool = False,
    scatter_holes: bool = False,
):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    kv_lens = [c + n for c, n in contexts]
    new_lens = [n for _, n in contexts]
    pages_per = [-(-k // _TPB) for k in kv_lens]
    blocks = sum(pages_per) + 8
    # Poison every non-target owner row with 0xFF (NaN as e4m3, fp32 scale, and bf16 rope).
    pool = torch.full((blocks, _OWNERS, _TPB, _ROW_BYTES), 0xFF, dtype=torch.uint8, device=dev)
    pool[:, pool_row] = _dev_rows(blocks * _TPB, g, nope=nope).view(blocks, _TPB, _ROW_BYTES)
    latent_kv = pool.view(-1, _TPB, 1, _ROW_BYTES)
    order = torch.randperm(blocks, generator=g, device=dev).to(torch.int32)
    table = torch.full((len(contexts), max(pages_per) + 1), -1, dtype=torch.int32, device=dev)
    used = 0
    for r, n_p in enumerate(pages_per):
        table[r, :n_p] = order[used : used + n_p]
        used += n_p
    req_idx = torch.cat(
        [torch.full((n,), r, dtype=torch.int32, device=dev) for r, n in enumerate(new_lens)]
    )
    pos = torch.cat([torch.arange(c, c + n, device=dev) for c, n in contexts])
    tc = pos.numel()
    q_unpadded = (torch.randn(tc, heads, _LAT_DIM, generator=g, device=dev) * 0.1).to(
        torch.bfloat16
    )
    if nope:
        q_unpadded[..., _NOPE:] = 0
    q_padded = torch.zeros(tc, _FLASH_HEADS, _LAT_DIM, dtype=torch.bfloat16, device=dev)
    q_padded[:, :heads] = q_unpadded
    sel = _selections(pos, g, scatter_holes=scatter_holes)
    cu_kv = torch.tensor([0, *kv_lens], dtype=torch.int64, device=dev).cumsum(0)
    step = dict(
        num_contexts=len(contexts),
        cu_ctx_kv=cu_kv,
        host_cu_ctx_kv=cu_kv.cpu().tolist(),
    )
    return SimpleNamespace(
        dev=dev,
        g=g,
        pool=pool,
        latent_kv=latent_kv,
        table=table,
        req_idx=req_idx,
        sel=sel,
        q_unpadded=q_unpadded,
        q_padded=q_padded,
        tc=tc,
        total_kv=sum(kv_lens),
        step=step,
        pool_row=pool_row,
    )


def _assert_parity(got: torch.Tensor, target: torch.Tensor, *, label: str) -> None:
    assert bool(torch.isfinite(got.float()).all()), f"{label}: non-finite output"
    o, r = got.float(), target.float()
    per = (o - r).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-12)
    whole = float((o - r).norm() / r.norm().clamp_min(1e-12))
    assert float(per.max()) < 1e-2 and whole < 4e-3, (
        f"{label}: max_per_row={float(per.max()):.4e}, whole={whole:.4e}"
    )


@_SM107_SKIP
@pytest.mark.parametrize(
    "contexts,seed",
    [
        # Q=1 single-token follow-up over cached prefix (low-row global direct split path).
        (((4095, 1),), 1001),
        # Q=64 multi-request packed contexts.
        (((4096, 32), (2048, 24), (512, 8)), 1002),
        # Q=384 exact default boundary at K=131072 (simulated with smaller KV + tunable base_q).
        (((4096, 200), (3072, 120), (1024, 64)), 1003),
        # Q=1024 max default small-Q ceiling across packed multi-request contexts.
        (((4096, 512), (2048, 384), (1024, 128)), 1004),
    ],
    ids=["Q1", "Q64_packed", "Q384_packed", "Q1024_packed"],
)
def test_sm107_gpu_direct_paged_fp8_matches_reference_and_baseline_prefill(
    contexts: tuple[tuple[int, int], ...], seed: int
) -> None:
    """SM107 GPU parity: direct paged-FP8 context MLA matches BOTH FlashMlaSparseCtxTp.reference
    AND the baseline ds_mla_dequant_gather_tiled + flash_mla_sparse_prefill path across
    H=16, Q in {1, 64, 384, 1024}, and packed multi-request contexts."""
    heads = 16
    fix = _build_gpu_fixture(contexts=contexts, heads=heads, seed=seed, pool_row=1)
    compiled = _compiled_decode(heads)
    held = max(16384, 2 * fix.total_kv)

    # Direct small-Q target (base_q=1024 ensures Q up to 1024 routes direct on synthetic KV sizes).
    direct_target = _make_cpu_target(
        ctx_workspace_rows=held, enabled=True, max_q=1024, base_q=1024, kv_div=1024
    )
    direct_target.core._mla_decode = compiled
    ctx_direct = direct_target._ctx_workspace(fix.step, fix.tc, fix.dev)
    assert ctx_direct.ws_buf is None and ctx_direct.direct_decode is True

    # Baseline default-OFF workspace prefill target.
    base_target = _make_cpu_target(ctx_workspace_rows=held, enabled=False)
    base_target.core._mla_decode = compiled
    ctx_base = base_target._ctx_workspace(fix.step, fix.tc, fix.dev)
    assert ctx_base.ws_buf is not None

    lat_direct = torch.full(
        (fix.tc, heads, _NOPE), float("nan"), dtype=torch.bfloat16, device=fix.dev
    )
    lat_base = torch.full(
        (fix.tc, heads, _NOPE), float("nan"), dtype=torch.bfloat16, device=fix.dev
    )

    with validating(op):
        got_direct = op(
            fix.q_unpadded,
            fix.pool,
            fix.latent_kv,
            fix.table,
            fix.req_idx,
            fix.sel,
            _SCALE,
            lat_direct,
            ctx=ctx_direct,
            kv_source=1,
            shared_source=False,
            pool_row=fix.pool_row,
            tokens_per_block=_TPB,
            stride_factor=_OWNERS * _TPB,
            idx_topk=_TOPK,
            mla_decode=compiled,
        )
        got_base = op(
            fix.q_padded,
            fix.pool,
            fix.latent_kv,
            fix.table,
            fix.req_idx,
            fix.sel,
            _SCALE,
            lat_base,
            ctx=ctx_base,
            kv_source=1,
            shared_source=False,
            pool_row=fix.pool_row,
            tokens_per_block=_TPB,
            stride_factor=_OWNERS * _TPB,
            idx_topk=_TOPK,
            mla_decode=compiled,
        )
    assert got_direct is lat_direct and got_base is lat_base

    # Compare against baseline workspace prefill on ALL rows.
    _assert_parity(got_direct, got_base, label=f"direct_vs_baseline_Q{fix.tc}")

    # Compare against exact FP32 FlashMlaSparseCtxTp.reference on sampled rows (up to 64).
    sample = (
        torch.arange(fix.tc, device=fix.dev)
        if fix.tc <= 64
        else torch.randperm(fix.tc, generator=fix.g, device=fix.dev)[:64]
    )
    ref = op.reference(
        fix.q_unpadded[sample],
        fix.pool,
        fix.latent_kv,
        fix.table,
        fix.req_idx[sample],
        fix.sel[sample],
        _SCALE,
        lat_direct[sample],
        ctx=ctx_direct,
        kv_source=1,
        shared_source=False,
        pool_row=fix.pool_row,
        tokens_per_block=_TPB,
        stride_factor=_OWNERS * _TPB,
        idx_topk=_TOPK,
        mla_decode=compiled,
    )
    _assert_parity(got_direct[sample], ref, label=f"direct_vs_reference_Q{fix.tc}")
    _assert_parity(got_base[sample], ref, label=f"baseline_vs_reference_Q{fix.tc}")


@_SM107_SKIP
def test_sm107_gpu_masked_slots_all_neg1_and_layer35_kv_sharing() -> None:
    """SM107 GPU parity for -1 causal/hole masks, all-(-1) rows, and NoPE layer-35 KV sharing
    across owner + sharer layers (verifying zero workspace dequantization)."""
    heads = 16
    contexts = ((64, 16), (2048, 32), (300, 16))
    fix = _build_gpu_fixture(
        contexts=contexts,
        heads=heads,
        seed=2027,
        pool_row=3,
        nope=True,
        scatter_holes=True,
    )
    # Force row 0 and row 17 to have all -1 slots (zero valid keys -> exact 0 output).
    fix.sel[0].fill_(-1)
    fix.sel[17].fill_(-1)

    compiled = _compiled_decode(heads)
    held = max(16384, 2 * fix.total_kv)

    direct_target = _make_cpu_target(ctx_workspace_rows=held, enabled=True)
    direct_target.core._mla_decode = compiled
    ctx_direct = direct_target._ctx_workspace(fix.step, fix.tc, fix.dev)
    assert ctx_direct.ws_buf is None and ctx_direct.direct_decode is True

    base_target = _make_cpu_target(ctx_workspace_rows=held, enabled=False)
    base_target.core._mla_decode = compiled
    ctx_base = base_target._ctx_workspace(fix.step, fix.tc, fix.dev)
    assert ctx_base.ws_buf is not None and ctx_base.kept is not None

    # Execute layer 35 (shared_source=True) + two sharers (layers 39, 43 reading kv_source=35).
    for layer_idx in (35, 39, 43):
        lat_direct = torch.full(
            (fix.tc, heads, _NOPE), float("nan"), dtype=torch.bfloat16, device=fix.dev
        )
        lat_base = torch.full(
            (fix.tc, heads, _NOPE), float("nan"), dtype=torch.bfloat16, device=fix.dev
        )
        op(
            fix.q_unpadded,
            fix.pool,
            fix.latent_kv,
            fix.table,
            fix.req_idx,
            fix.sel,
            _SCALE,
            lat_direct,
            ctx=ctx_direct,
            kv_source=35,
            shared_source=True,
            pool_row=fix.pool_row,
            tokens_per_block=_TPB,
            stride_factor=_OWNERS * _TPB,
            idx_topk=_TOPK,
            mla_decode=compiled,
        )
        op(
            fix.q_padded,
            fix.pool,
            fix.latent_kv,
            fix.table,
            fix.req_idx,
            fix.sel,
            _SCALE,
            lat_base,
            ctx=ctx_base,
            kv_source=35,
            shared_source=True,
            pool_row=fix.pool_row,
            tokens_per_block=_TPB,
            stride_factor=_OWNERS * _TPB,
            idx_topk=_TOPK,
            mla_decode=compiled,
        )
        # All-(-1) masked rows must produce exact zeros.
        for empty_row in (0, 17):
            assert float(lat_direct[empty_row].abs().max()) == 0.0
            assert float(lat_base[empty_row].abs().max()) == 0.0

        active = torch.tensor(
            [r for r in range(fix.tc) if r not in (0, 17)], device=fix.dev, dtype=torch.long
        )
        _assert_parity(lat_direct[active], lat_base[active], label=f"layer{layer_idx}_vs_base")
        ref = op.reference(
            fix.q_unpadded[active],
            fix.pool,
            fix.latent_kv,
            fix.table,
            fix.req_idx[active],
            fix.sel[active],
            _SCALE,
            lat_direct[active],
            ctx=ctx_direct,
            kv_source=35,
            shared_source=True,
            pool_row=fix.pool_row,
            tokens_per_block=_TPB,
            stride_factor=_OWNERS * _TPB,
            idx_topk=_TOPK,
            mla_decode=compiled,
        )
        _assert_parity(lat_direct[active], ref, label=f"layer{layer_idx}_vs_ref")

    # Baseline populated ctx_base.ws[35] (kept workspace cache), while direct never allocated ws.
    assert 35 in ctx_base.ws
    assert not hasattr(ctx_direct, "ws")


@_SM107_SKIP
def test_sm107_gpu_mixed_context_plus_gen_tail_unpadded_scratch() -> None:
    """SM107 GPU parity on a mixed step (rows = tc + gen) with unpadded [rows, 16, 576] fused_q,
    verifying direct context [:tc] and mixed GEN tail [tc:] both match FP32 reference cleanly."""
    heads = 16
    contexts = ((2048, 32), (1024, 16))
    gen = 8
    fix = _build_gpu_fixture(contexts=contexts, heads=heads, seed=3031, pool_row=2)
    tc = fix.tc
    rows = tc + gen
    compiled = _compiled_decode(heads)

    # Extend block_table and inputs for the GEN tail (reusing valid blocks from req 0/1).
    q_gen = (torch.randn(gen, heads, _LAT_DIM, generator=fix.g, device=fix.dev) * 0.1).to(
        torch.bfloat16
    )
    fused_q = torch.cat([fix.q_unpadded, q_gen], dim=0).contiguous()
    req_gen = torch.arange(gen, dtype=torch.int32, device=fix.dev) % len(contexts)
    req_all = torch.cat([fix.req_idx, req_gen], dim=0).contiguous()
    pos_gen = torch.tensor(
        [1023 if int(r) == 1 else 2047 for r in req_gen.tolist()],
        dtype=torch.int32,
        device=fix.dev,
    )
    sel_gen = _selections(pos_gen, fix.g)
    sel_all = torch.cat([fix.sel, sel_gen], dim=0).contiguous()
    lat_out = torch.full((rows, heads, _NOPE), float("nan"), dtype=torch.bfloat16, device=fix.dev)

    direct_target = _make_cpu_target(ctx_workspace_rows=max(16384, 2 * fix.total_kv), enabled=True)
    direct_target.core._mla_decode = compiled
    ctx_direct = direct_target._ctx_workspace(fix.step, tc, fix.dev)
    assert ctx_direct.ws_buf is None and ctx_direct.direct_decode is True

    # Context slice [:tc] via flash_mla_sparse_ctx direct path.
    with validating(op):
        op(
            fused_q[:tc],
            fix.pool,
            fix.latent_kv,
            fix.table,
            req_all[:tc],
            sel_all[:tc],
            _SCALE,
            lat_out[:tc],
            ctx=ctx_direct,
            kv_source=2,
            shared_source=False,
            pool_row=fix.pool_row,
            tokens_per_block=_TPB,
            stride_factor=_OWNERS * _TPB,
            idx_topk=_TOPK,
            mla_decode=compiled,
        )
    # Mixed GEN tail [tc:] must still be untouched (NaN) before GEN call.
    assert bool(torch.isnan(lat_out[tc:].float()).all())

    # GEN tail slice [tc:] via PrefillTarget._attention's existing cute_dsl_ds_mla_sparse_decode.
    ctx_mod.cute_dsl_ds_mla_sparse_decode(
        fused_q[tc:],
        fix.latent_kv,
        sel_all[tc:],
        _SCALE,
        lat_out[tc:],
        compiled=compiled,
        req_id=req_all[tc:],
        block_table=fix.table,
        block_size=_TPB,
        stride_factor=_OWNERS * _TPB,
        layer_id=fix.pool_row,
    )

    ref_all = op.reference(
        fused_q,
        fix.pool,
        fix.latent_kv,
        fix.table,
        req_all,
        sel_all,
        _SCALE,
        lat_out,
        ctx=ctx_direct,
        kv_source=2,
        shared_source=False,
        pool_row=fix.pool_row,
        tokens_per_block=_TPB,
        stride_factor=_OWNERS * _TPB,
        idx_topk=_TOPK,
        mla_decode=compiled,
    )
    _assert_parity(lat_out[:tc], ref_all[:tc], label="mixed_ctx_vs_ref")
    _assert_parity(lat_out[tc:], ref_all[tc:], label="mixed_gen_vs_ref")

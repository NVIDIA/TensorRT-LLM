# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU wiring and guard tests for ``sm_103__dep`` low-M BF16 fused GEMVs (M <= 16)
and zero-clone ``_dspark_block``.

Shared WKV/IX numerical parity and CUDA-graph replay tests live at family level in
``ops/gemm/test_modeling_v2_ml4_fused_decode_ops.py``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm import (  # noqa: E501
    ml4_bf16_fused_gemv as bf16_gemv,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.ml4_bf16_fused_gemv import (  # noqa: E501
    BF16_FUSED_MAX_TOKENS,
    BF16_FUSED_WIDE_MAX_TOKENS,
)

_EPS = 1e-6


class _FakeCudaTensor(torch.Tensor):
    """Host tensor claiming ``is_cuda=True`` for CPU-only ``DecodeTarget`` dispatch tests."""

    @property
    def is_cuda(self) -> bool:
        return True


def _fake_cuda(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_FakeCudaTensor)


def _aligned_fake_cuda(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Create a 16-byte-aligned fake-CUDA host tensor matching SM103 vector load preconditions."""
    t = torch.zeros(shape, dtype=dtype)
    assert t.data_ptr() % 16 == 0, f"expected 16B-aligned allocation, got {t.data_ptr() % 16}"
    return _fake_cuda(t)


def _make_cpu_decode_target(*, hidden: int = 2048, sparse_layer: bool = False):
    target = M.DecodeTarget.__new__(M.DecodeTarget)
    target._contract_pending = False
    target._latent_stream = None
    target._latent_fork = None
    target._latent_join = None
    target._keys_fork = None
    target._keys_ready = None
    target._latent_ready = None
    target._codes_ready = None
    target.core = SimpleNamespace(
        hidden=hidden,
        kv_lora=512,
        rope_dim=64,
        idx_dim=128,
        idx_heads=32,
        idx_topk=2048,
        heads=64,
        qk_dim=128,
        lat_dim=576,
        eps=_EPS,
        _use_pdl=True,
        _pool_row=[-1 if sparse_layer else 0],
        _rope=SimpleNamespace(
            indexer=_aligned_fake_cuda((128, 64), torch.float32),
            identity=_aligned_fake_cuda((1, 64), torch.float32),
        ),
        _ix_k={True: "compiled_contig", False: "compiled_strided"},
    )
    return target


def _make_cpu_wkv_and_ix_fixtures(rows: int, *, hidden: int = 2048, is_rope: bool = True):
    x = _aligned_fake_cuda((rows, hidden), torch.bfloat16)
    pos = _aligned_fake_cuda((rows,), torch.int32)
    req_idx = _aligned_fake_cuda((rows,), torch.int32)
    wkv_n = 576 if is_rope else 512
    wkv_a = _aligned_fake_cuda((wkv_n, hidden), torch.bfloat16).t()
    kv_norm = _aligned_fake_cuda((512,), torch.bfloat16)
    wk_wp = _aligned_fake_cuda((160, hidden), torch.bfloat16).t()
    k_norm_w = _aligned_fake_cuda((128,), torch.float32)
    k_norm_b = _aligned_fake_cuda((128,), torch.float32)
    ix = SimpleNamespace(
        wk_wp=wk_wp,
        k_norm_w=k_norm_w,
        k_norm_b=k_norm_b,
        rope=is_rope,
    )
    layer = SimpleNamespace(
        index=0,
        rope=is_rope,
        owner=True,
        wkv_a=wkv_a,
        kv_norm=kv_norm,
        indexer=ix,
        can_fused_wkv_append=True,
        can_fused_ix_keys=True,
        can_fused_q_absorb=False,
        can_fused_ix_q=False,
    )
    step = dict(
        block_table=_aligned_fake_cuda((max(1, rows), 4), torch.int32),
        latent_pool=_aligned_fake_cuda((4, 1, 32, 656), torch.uint8),
        ix_pools={0: _aligned_fake_cuda((4, 32, 1, 132), torch.uint8)},
        slot_mapping_fp8=_aligned_fake_cuda((rows,), torch.int64),
        slot_mapping_scale=_aligned_fake_cuda((rows,), torch.int64),
    )
    nope_lat = _aligned_fake_cuda((rows, 576), torch.bfloat16)
    return step, x, pos, req_idx, layer, nope_lat


@pytest.mark.cpu_only
def test_bf16_fused_constants_preserve_tp_contract_and_widen_dep() -> None:
    """``sm_103__tp`` keeps ``BF16_FUSED_MAX_TOKENS == 8`` while wide mode supports ``M <= 16``."""
    assert BF16_FUSED_MAX_TOKENS == 8
    assert BF16_FUSED_WIDE_MAX_TOKENS == 16
    assert M._DEP_BF16_FUSED_BASE_MAX_ROWS == 8
    assert M._DEP_BF16_FUSED_MAX_ROWS == 16
    assert bf16_gemv._resolve_max_tokens(1) == 8
    assert bf16_gemv._resolve_max_tokens(4) == 8
    assert bf16_gemv._resolve_max_tokens(8) == 8
    assert bf16_gemv._resolve_max_tokens(9) == 16
    assert bf16_gemv._resolve_max_tokens(12) == 16
    assert bf16_gemv._resolve_max_tokens(16) == 16


@pytest.mark.cpu_only
@pytest.mark.parametrize("batch", [1, 2, 4, 8])
@pytest.mark.parametrize("is_rope", [True, False])
def test_dep_lowm_wkv_append_dispatch_and_fallbacks(monkeypatch, batch: int, is_rope: bool) -> None:
    """Verify resident ``_append_latent`` dispatches to ``ml4_wkv_a_rmsnorm_rope_append`` for
    ``B in {1, 2, 4}`` (``rows in {4, 8, 16}``) on RoPE & NoPE layers, and falls back to unfused
    ``_latent`` + ``ds_mla_rope_append`` / ``ds_mla_rope_append_arena`` for ``B >= 8`` or
    sparse-offloaded layers."""
    rows = batch * 4
    calls: list[str] = []

    monkeypatch.setattr(
        M,
        "ml4_wkv_a_rmsnorm_rope_append",
        lambda *a, **kw: calls.append(f"fused_wkv(rows={a[0].shape[0]},rope={a[10]})"),
    )
    monkeypatch.setattr(
        M,
        "ds_mla_rope_append",
        lambda *a, **kw: calls.append(f"unfused_append(rows={a[0].shape[0]},rope={a[8]})"),
    )
    monkeypatch.setattr(
        M,
        "ds_mla_rope_append_arena",
        lambda *a, **kw: calls.append(f"arena_append(rows={a[0].shape[0]},rope={a[6]})"),
    )

    # 1. Resident layer: fused for rows <= 16 (B=1,2,4), unfused for B=8 (rows=32).
    target = _make_cpu_decode_target(sparse_layer=False)
    step, x, pos, req_idx, layer, nope_lat = _make_cpu_wkv_and_ix_fixtures(rows, is_rope=is_rope)
    target._latent = lambda x_in, L, nl: (
        calls.append(f"unfused_latent(rows={x_in.shape[0]},rope={L.rope})"),
        nl,
    )[1]

    target._append_latent(step, x, pos, req_idx, layer, nope_lat, sparse=None)
    if rows <= M._DEP_BF16_FUSED_MAX_ROWS:
        assert calls == [f"fused_wkv(rows={rows},rope={is_rope})"]
    else:
        assert calls == [
            f"unfused_latent(rows={rows},rope={is_rope})",
            f"unfused_append(rows={rows},rope={is_rope})",
        ]

    # 2. Sparse-offloaded layer: ALWAYS falls back to unfused _latent + ds_mla_rope_append_arena.
    calls.clear()
    target_sparse = _make_cpu_decode_target(sparse_layer=True)
    target_sparse._latent = lambda x_in, L, nl: (
        calls.append(f"unfused_latent(rows={x_in.shape[0]},rope={L.rope})"),
        nl,
    )[1]
    sparse_step = SimpleNamespace(
        positions=pos,
        write_slots=_aligned_fake_cuda((rows,), torch.int32),
        cache=SimpleNamespace(arena="arena", offsets={0: 0}),
        wait_for_write=lambda idx: calls.append(f"wait_for_write({idx})"),
    )
    target_sparse._append_latent(step, x, pos, req_idx, layer, nope_lat, sparse=sparse_step)
    assert calls == [
        f"unfused_latent(rows={rows},rope={is_rope})",
        "wait_for_write(0)",
        f"arena_append(rows={rows},rope={is_rope})",
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize("batch", [1, 2, 4, 8])
@pytest.mark.parametrize("is_rope", [True, False])
def test_dep_lowm_indexer_keys_dispatch_and_fallbacks(
    monkeypatch, batch: int, is_rope: bool
) -> None:
    """Verify ``_indexer_keys`` dispatches to ``ml4_ix_wk_wp_cache_update`` for ``B in {1, 2, 4}``
    (``rows in {4, 8, 16}``) on RoPE & NoPE indexers (returning ``[rows, 32]`` ``kw_w``) and falls
    back cleanly for ``B >= 8`` (``rows >= 32``) or invalid operand layouts."""
    rows = batch * 4
    calls: list[str] = []

    def fake_fused_ix(*args, **kwargs):
        calls.append(f"fused_ix(rows={args[0].shape[0]},include_wp={kwargs.get('include_wp')})")
        return torch.zeros((args[0].shape[0], 32), dtype=torch.bfloat16)

    def fake_cublas(x_in, w):
        calls.append(f"cublas_ix(rows={x_in.shape[0]})")
        return torch.zeros((x_in.shape[0], 160), dtype=torch.bfloat16)

    def fake_unfused_update(*args, **kwargs):
        calls.append(f"unfused_ix_update(rows={args[8]})")

    monkeypatch.setattr(M, "ml4_ix_wk_wp_cache_update", fake_fused_ix)
    monkeypatch.setattr(M, "cublas_mm", fake_cublas)
    monkeypatch.setattr(M, "cute_dsl_indexer_k_cache_update", fake_unfused_update)

    target = _make_cpu_decode_target(sparse_layer=False)
    step, x, pos, _, layer, _ = _make_cpu_wkv_and_ix_fixtures(rows, is_rope=is_rope)

    kw_w = target._indexer_keys(step, x, pos, layer)
    assert tuple(kw_w.shape) == (rows, 32)
    if rows <= M._DEP_BF16_FUSED_MAX_ROWS:
        assert calls == [f"fused_ix(rows={rows},include_wp=True)"]
    else:
        assert calls == [f"cublas_ix(rows={rows})", f"unfused_ix_update(rows={rows})"]

    # Non-contiguous x must fall back cleanly even when rows <= 16.
    if rows <= M._DEP_BF16_FUSED_MAX_ROWS:
        calls.clear()
        x_nc = _fake_cuda(torch.zeros((rows, 4096), dtype=torch.bfloat16)[:, ::2])
        kw_nc = target._indexer_keys(step, x_nc, pos, layer)
        assert tuple(kw_nc.shape) == (rows, 32)
        assert calls == [f"cublas_ix(rows={rows})", f"unfused_ix_update(rows={rows})"]


@pytest.mark.cpu_only
def test_dep_dspark_block_zero_clone_on_cuda_and_preserves_cpu_input(monkeypatch) -> None:
    """Verify ``_dspark_block`` skips ``.clone()`` on CUDA while preserving CPU non-mutation."""
    clone_calls: list[int] = []
    orig_clone = torch.Tensor.clone

    def spy_clone(self, *args, **kwargs):
        clone_calls.append(1)
        return orig_clone(self, *args, **kwargs)

    # Mock CUDA path ops to verify zero .clone() calls when noise_embedding.is_cuda is True.
    batch, block, hidden = 2, 3, 64
    rows = batch * block
    core = SimpleNamespace(
        heads=4,
        lat_dim=16,
        v_dim=8,
        qk_dim=16,
        nope=8,
        kv_lora=8,
        eps=_EPS,
        softmax_scale=0.5,
        _use_pdl=False,
    )
    layer = SimpleNamespace(
        attn_norm=_fake_cuda(torch.ones(hidden, dtype=torch.bfloat16)),
        q=_fake_cuda(torch.zeros(hidden, 64, dtype=torch.bfloat16)),
        kv_a=_fake_cuda(torch.zeros(hidden, 16, dtype=torch.bfloat16)),
        kv_norm=_fake_cuda(torch.ones(8, dtype=torch.bfloat16)),
        k_b=_fake_cuda(torch.zeros(4, 8, 8, dtype=torch.bfloat16)),
        v_b=_fake_cuda(torch.zeros(4, 8, 8, dtype=torch.bfloat16)),
        out=_fake_cuda(torch.zeros(32, hidden, dtype=torch.bfloat16)),
        ffn_norm=_fake_cuda(torch.ones(hidden, dtype=torch.bfloat16)),
        w13=_fake_cuda(torch.zeros(hidden, 128, dtype=torch.bfloat16)),
        down=_fake_cuda(torch.zeros(64, hidden, dtype=torch.bfloat16)),
        next_norm=_fake_cuda(torch.ones(hidden, dtype=torch.bfloat16)),
    )
    draft = SimpleNamespace(
        _layers=[layer],
        _rope=SimpleNamespace(indexer=None),
        window=16,
        _kv_fork=None,
        _kv_join=None,
        _kv_stream=None,
        _build_fused_kv_buffers=lambda: None,
        _ensure_rope=lambda: None,
        _ensure_kv_stream=lambda dev: None,
    )
    monkeypatch.setattr(M, "flashinfer_rmsnorm", lambda t, w, eps, *, use_pdl=None: t)
    monkeypatch.setattr(
        M,
        "cublas_mm",
        lambda a, b, bias, dt: _fake_cuda(torch.zeros((a.shape[0], b.shape[1]), dtype=a.dtype)),
    )
    monkeypatch.setattr(M, "bmm_out", lambda a, b, out: out)
    monkeypatch.setattr(M, "triton_query_rope_tail", lambda *a, **kw: None)
    monkeypatch.setattr(M, "triton_latent_tail", lambda *a, **kw: a[5])
    monkeypatch.setattr(
        M,
        "_run_parallel_in_capture",
        lambda fn0, fn1, fk, jn, s: (fn0(), fn1()),
    )
    monkeypatch.setattr(
        M,
        "triton_draft_attention",
        lambda q, *a, **kw: _fake_cuda(torch.zeros((batch, block, 4, 8), dtype=q.dtype)),
    )
    monkeypatch.setattr(
        M, "flashinfer_fused_add_rmsnorm", lambda a, r, w, eps, *, use_pdl=None: (a, r)
    )
    monkeypatch.setattr(
        M,
        "flashinfer_silu_and_mul",
        lambda t: _fake_cuda(torch.zeros((t.shape[0], t.shape[1] // 2), dtype=t.dtype)),
    )
    monkeypatch.setattr(torch.Tensor, "clone", spy_clone)

    noise = _fake_cuda(torch.ones((batch, block, hidden), dtype=torch.bfloat16))
    qpos = torch.zeros((batch, block), dtype=torch.int32)
    ctx_kv = [torch.zeros((1, 1, 1, 4, 16), dtype=torch.bfloat16)]
    out = M._dspark_block(
        core, draft, noise, qpos, torch.zeros(batch), torch.zeros(batch), ctx_kv, None
    )
    assert out.shape == (rows, hidden)
    assert clone_calls == [], f"unexpected .clone() calls on CUDA _dspark_block: {len(clone_calls)}"

    # Exercise the CPU branch (`not noise_embedding.is_cuda`): must clone once and never mutate caller's tensor.
    cpu_layer = SimpleNamespace(
        attn_norm=torch.ones(hidden, dtype=torch.bfloat16),
        q=torch.zeros(hidden, 64, dtype=torch.bfloat16),
        kv_a=torch.zeros(hidden, 16, dtype=torch.bfloat16),
        kv_norm=torch.ones(8, dtype=torch.bfloat16),
        k_b=torch.zeros(4, 8, 8, dtype=torch.bfloat16),
        v_b=torch.zeros(4, 8, 8, dtype=torch.bfloat16),
        out=torch.ones(32, hidden, dtype=torch.bfloat16),
        ffn_norm=torch.ones(hidden, dtype=torch.bfloat16),
        w13=torch.zeros(hidden, 128, dtype=torch.bfloat16),
        down=torch.ones(64, hidden, dtype=torch.bfloat16),
        next_norm=torch.ones(hidden, dtype=torch.bfloat16),
    )
    cpu_draft = SimpleNamespace(
        _layers=[cpu_layer],
        window=16,
        _rotate=lambda t, _pos: t,
        _build_fused_kv_buffers=lambda: None,
        _ensure_rope=lambda: None,
    )
    monkeypatch.setattr(
        M,
        "cublas_mm",
        lambda a, b, bias, dt: torch.ones((a.shape[0], b.shape[1]), dtype=a.dtype),
    )
    monkeypatch.setattr(
        M,
        "flashinfer_silu_and_mul",
        lambda t: torch.ones((t.shape[0], t.shape[1] // 2), dtype=t.dtype),
    )
    cpu_noise = torch.full((batch, block, hidden), 2.0, dtype=torch.bfloat16)
    cpu_noise_ref = orig_clone(cpu_noise)
    cpu_ctx_kv = [torch.zeros((1, 1, 1, 4, 16), dtype=torch.bfloat16)]
    cpu_out = M._dspark_block(
        core,
        cpu_draft,
        cpu_noise,
        qpos,
        torch.zeros(batch, dtype=torch.long),
        torch.zeros(batch, dtype=torch.long),
        cpu_ctx_kv,
        None,
    )
    assert cpu_out.shape == (rows, hidden)
    assert clone_calls == [1], (
        f"expected 1 .clone() call on CPU _dspark_block, got {len(clone_calls)}"
    )
    assert torch.equal(cpu_noise, cpu_noise_ref)


@pytest.mark.cpu_only
@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize("rows", [4, 16, 32])
def test_dep_decode_attention_end_to_end_lowm_dispatch(
    monkeypatch, capturing: bool, rows: int
) -> None:
    """End-to-end host trace of ``DecodeTarget._attention`` verifying:
    1. Indexed owner layer dispatches to fused ``ml4_ix_wk_wp_cache_update`` (passing ``[rows, 32]``
       directly into ``ssmax_indexer_q_side_fused``) and fused ``ml4_wkv_a_rmsnorm_rope_append``
       for ``rows <= 16``, and falls back cleanly at ``rows == 32``.
    2. Non-indexed owner layer with ``capturing=True`` (``latent_on_main=True``) uses fused
       ``ml4_wkv_a_rmsnorm_rope_append`` on main stream when ``rows <= 16``.
    """
    events: list[str] = []
    seen_kw_shapes: list[tuple[int, ...]] = []

    class _NoopEvent:
        def record(self, *a, **kw):
            pass

        def wait(self, *a, **kw):
            pass

    monkeypatch.setattr(torch.cuda, "stream", lambda s: pytest.MonkeyPatch().context())
    monkeypatch.setattr(
        M,
        "_run_parallel_in_capture",
        lambda fn0, fn1, fk, jn, s: (fn0(), fn1()),
    )
    monkeypatch.setattr(
        M,
        "ml4_ix_wk_wp_cache_update",
        lambda x_in, *a, **kw: (
            events.append(f"fused_ix({x_in.shape[0]})"),
            _fake_cuda(torch.zeros((x_in.shape[0], 32), dtype=torch.bfloat16)),
        )[1],
    )
    monkeypatch.setattr(
        M,
        "ml4_wkv_a_rmsnorm_rope_append",
        lambda x_in, *a, **kw: events.append(f"fused_wkv({x_in.shape[0]})"),
    )
    monkeypatch.setattr(
        M,
        "cublas_mm",
        lambda x_in, w, *a: (
            events.append(f"cublas({w.shape[1]})"),
            _fake_cuda(torch.zeros((x_in.shape[0], w.shape[1]), dtype=torch.bfloat16)),
        )[1],
    )
    monkeypatch.setattr(
        M,
        "flashinfer_rmsnorm",
        lambda x_in, w, eps, out=None, *, use_pdl=None: (
            events.append("rmsnorm"),
            x_in if out is None else out,
        )[1],
    )
    monkeypatch.setattr(
        M,
        "ds_mla_rope_append",
        lambda *a, **kw: events.append("unfused_wkv_append"),
    )
    monkeypatch.setattr(
        M,
        "cute_dsl_indexer_k_cache_update",
        lambda *a, **kw: events.append("unfused_ix_update"),
    )
    monkeypatch.setattr(
        M,
        "layer_norm_fp8_block_scale_linear",
        lambda x_in, *a, **kw: _fake_cuda(
            torch.zeros((x_in.shape[0], 32 * 128), dtype=torch.bfloat16)
        ),
    )
    monkeypatch.setattr(
        M,
        "ssmax_indexer_q_side_fused",
        lambda q, pos, s, b, tbl, kw_w, ws, q_fp8, weights, **_kw: (
            seen_kw_shapes.append(tuple(kw_w.shape)),
            (q_fp8, weights),
        )[1],
    )
    monkeypatch.setattr(M, "cute_dsl_fp8_paged_mqa_logits", lambda *a, **kw: "logits")
    monkeypatch.setattr(M, "dsa_indexer_topk_decode", lambda *a, **kw: None)
    monkeypatch.setattr(M, "convert_req_index_to_global", lambda *a, **kw: "slots")
    monkeypatch.setattr(M, "ssmax_q_absorb_rope", lambda *a, **kw: None)
    monkeypatch.setattr(M, "flash_mla_sparse_decode", lambda *a, **kw: "lat")
    monkeypatch.setattr(M, "mla_v_up_fp8_block_scale_linear", lambda *a, **kw: "wo_out")

    target = _make_cpu_decode_target(hidden=2048, sparse_layer=False)
    target._keys_fork = _NoopEvent()
    target._keys_ready = _NoopEvent()
    target._latent_fork = _NoopEvent()
    target._latent_join = _NoopEvent()
    target._latent_ready = _NoopEvent()
    target.core.idx_eps = _EPS
    target.core.idx_weight_scale = 1.0
    target.core._max_ctx_len = 1024
    target.core._ix_topk_selector = None
    target.core._stride_factor = 32
    target.core.softmax_scale = 0.5
    target._linear_fp8 = lambda x_in, w, ws: _fake_cuda(
        torch.zeros((x_in.shape[0], 64 * 128), dtype=torch.bfloat16)
    )

    step, x, pos, req_idx, layer, nope_lat = _make_cpu_wkv_and_ix_fixtures(rows, is_rope=True)
    layer.kv_source = 0
    layer.wq = layer.wq_s = layer.k_b = layer.ssmax_s = layer.ssmax_b = layer.v_b_t = None
    layer.wo = layer.wo_s = None
    layer.indexer.q_norm_w = layer.indexer.q_norm_b = None
    layer.indexer.wq_b = layer.indexer.wq_b_s = None
    layer.indexer.ssmax_s = layer.indexer.ssmax_b = None
    step.update(
        num_seqs=rows // 4,
        kv_lens_cuda=torch.full((rows // 4,), 32, dtype=torch.int32),
        indexer_k_cache_block_offsets=torch.zeros((rows // 4, 4), dtype=torch.int32),
        scheduler_metadata_buffer=None,
        radix_aux_indices=None,
        radix_aux_logits=None,
        tokens_per_block=32,
        latent_kv="latent_kv",
    )
    scratch = SimpleNamespace(
        fused_q=_fake_cuda(torch.zeros((rows, 64, 576), dtype=torch.bfloat16)),
        nope_lat=nope_lat,
        sched="sched",
        offload=None,
        topk_len="topk_len",
        s_q=1,
    )
    topk_buf = torch.zeros((rows, 2048), dtype=torch.int32)

    # Case A: Indexed owner layer.
    out = target._attention(step, layer, x, pos, req_idx, topk_buf, scratch, False, capturing)
    assert out == "wo_out"
    assert seen_kw_shapes == [(rows, 32)]
    if rows <= 16:
        assert f"fused_ix({rows})" in events
        assert f"fused_wkv({rows})" in events
        assert "unfused_ix_update" not in events
        assert "unfused_wkv_append" not in events
    else:
        assert f"fused_ix({rows})" not in events
        assert f"fused_wkv({rows})" not in events
        assert "unfused_ix_update" in events
        assert "unfused_wkv_append" in events

    # Case B: Non-indexed owner layer (exercises latent_on_main when capturing=True).
    events.clear()
    layer_no_ix = SimpleNamespace(**vars(layer))
    layer_no_ix.indexer = None
    out2 = target._attention(
        step, layer_no_ix, x, pos, req_idx, topk_buf, scratch, False, capturing
    )
    assert out2 == "wo_out"
    if rows <= 16:
        assert events == [f"fused_wkv({rows})"]
    else:
        assert "unfused_wkv_append" in events
        assert f"fused_wkv({rows})" not in events

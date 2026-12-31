# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for FusedKvNormRopeAppend reference, guards, and SM103 decode M > 16 routing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep import (  # noqa: E501
    modeling as sm103_dep,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tep import (  # noqa: E501
    modeling as sm103_tep,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tp import (  # noqa: E501
    modeling as sm103_tp,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.fused_kv_norm_rope_append import (  # noqa: E501
    DIM_NOPE,
    ROW_BYTES,
    fused_kv_norm_rope_append,
)

pytestmark = pytest.mark.cpu_only


def test_fused_kv_norm_rope_append_reference_and_guards_cpu() -> None:
    """Reference handles RoPE, NoPE, fq=None, and sentinel rows; guards reject invalid shapes."""
    t, heads, owners, blocks, tpb, row = 20, 4, 3, 24, 32, 1
    kv = torch.randn(t, 576, dtype=torch.bfloat16) * 0.5
    kv_norm = torch.ones(DIM_NOPE, dtype=torch.bfloat16)
    fq = torch.randn(t, heads, 576, dtype=torch.bfloat16) * 0.5
    pos = torch.arange(t, dtype=torch.int32)
    req_idx = torch.arange(t, dtype=torch.int32)
    block_table = torch.full((t, 2), -1, dtype=torch.int32)
    block_table[:18, 0] = torch.arange(18, dtype=torch.int32)
    pos[18] = -1
    req_idx[19] = t + 3
    rope_table = torch.zeros(64, 64, dtype=torch.float32)
    rope_table[:, :32] = 1.0  # cos=1, sin=0 -> identity RoPE
    pool = torch.full((blocks, owners, tpb, ROW_BYTES), 0x33, dtype=torch.uint8)

    fused_kv_norm_rope_append.is_valid(
        kv, kv_norm, 1e-5, fq, pos, rope_table, req_idx, block_table, pool, row, True
    )
    pool_rope, fq_rope = fused_kv_norm_rope_append.reference(
        kv, kv_norm, 1e-5, fq, pos, rope_table, req_idx, block_table, pool, row, True
    )
    assert fq_rope is not None and torch.equal(fq_rope, fq)
    # Untouched blocks remain 0x33 (sentinel rows 18 and 19 never write into pool).
    assert bool((pool_rope[18:] == 0x33).all())

    # NoPE with fq=None writes zero rope tail and accepts 512-wide kv.
    pool_nope, fq_nope = fused_kv_norm_rope_append.reference(
        kv[:, :DIM_NOPE],
        kv_norm,
        1e-5,
        None,
        pos,
        rope_table,
        req_idx,
        block_table,
        pool,
        row,
        False,
    )
    assert fq_nope is None
    assert bool((pool_nope[:18, row, :, DIM_NOPE + 16 :].view(torch.bfloat16) == 0).any())

    with pytest.raises(ValueError, match="kv width"):
        fused_kv_norm_rope_append.is_valid(
            kv[:, :DIM_NOPE],
            kv_norm,
            1e-5,
            None,
            pos,
            rope_table,
            req_idx,
            block_table,
            pool,
            row,
            True,
        )
    with pytest.raises(ValueError, match="owner_row"):
        fused_kv_norm_rope_append.is_valid(
            kv, kv_norm, 1e-5, None, pos, rope_table, req_idx, block_table, pool, owners, True
        )
    with pytest.raises(ValueError, match="fq must be 3-D"):
        fused_kv_norm_rope_append.is_valid(
            kv, kv_norm, 1e-5, fq[:, 0, :], pos, rope_table, req_idx, block_table, pool, row, True
        )


def _dummy_layer(rope: bool = True, index: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        index=index,
        owner=True,
        rope=rope,
        indexer=None,
        kv_source=index,
        nope=128,
        can_fused_wkv_append=True,
        wkv_a=torch.zeros(576 if rope else 512, 16, dtype=torch.bfloat16),
        kv_norm=torch.ones(512, dtype=torch.bfloat16),
        wq=torch.zeros(256, 16, dtype=torch.bfloat16),
        wq_s=torch.ones(1),
        wq_s_r128c4=torch.ones(1),
        k_b=torch.zeros(4, 128, 512, dtype=torch.bfloat16),
        v_b=torch.zeros(4, 512, 128, dtype=torch.bfloat16),
        v_b_t=torch.zeros(4, 128, 512, dtype=torch.bfloat16),
        wo=torch.zeros(16, 4 * 128, dtype=torch.bfloat16),
        wo_s=torch.ones(1),
        ssmax_s=torch.ones(4),
        ssmax_b=torch.zeros(4),
    )


def test_sm103_tp_decode_append_latent_uses_fused_only_above_16(monkeypatch) -> None:
    """TP decode: M<=8 single-launch BF16 GEMV, 8<M<=16 ds_mla_rope_append, M>16 fused norm+append."""
    calls: list[str] = []
    monkeypatch.setattr(
        sm103_tp, "ml4_wkv_a_rmsnorm_rope_append", lambda *a, **k: calls.append("bf16_gemv")
    )
    monkeypatch.setattr(
        sm103_tp,
        "cublas_mm",
        lambda x, w: torch.zeros(x.shape[0], w.shape[0], dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        sm103_tp, "fused_kv_norm_rope_append", lambda *a, **k: calls.append(f"fused:{a[3] is None}")
    )
    monkeypatch.setattr(
        sm103_tp, "ds_mla_rope_append", lambda *a, **k: calls.append("legacy_append")
    )

    target = sm103_tp.DecodeTarget.__new__(sm103_tp.DecodeTarget)
    target.core = SimpleNamespace(
        kv_lora=512,
        rope_dim=64,
        hidden=2048,
        eps=1e-5,
        _rope=SimpleNamespace(indexer=torch.zeros(8, 64)),
        _pool_row={0: 0},
        _use_pdl=False,
    )
    target._latent = lambda x, L, nope_lat: torch.zeros(x.shape[0], 576, dtype=torch.bfloat16)
    step = dict(block_table=torch.zeros(32, 2, dtype=torch.int32), latent_pool=torch.zeros(1))
    L = _dummy_layer(rope=True)

    for m, expected in ((8, "bf16_gemv"), (16, "legacy_append"), (17, "fused:True")):
        calls.clear()
        x = torch.zeros(m, 16, dtype=torch.bfloat16)
        pos = torch.zeros(m, dtype=torch.int32)
        req_idx = torch.zeros(m, dtype=torch.int32)
        target._append_latent(step, x, pos, req_idx, L, None)
        assert calls == [expected]


def test_sm103_dep_decode_append_latent_preserves_low_m_and_sparse_arena(monkeypatch) -> None:
    """DEP decode: M<=16 keeps BF16 GEMV, M>16 resident uses fused, sparse arena stays untouched."""
    calls: list[str] = []
    monkeypatch.setattr(
        sm103_dep, "ml4_wkv_a_rmsnorm_rope_append", lambda *a, **k: calls.append("bf16_gemv")
    )
    monkeypatch.setattr(
        sm103_dep,
        "cublas_mm",
        lambda x, w: torch.zeros(x.shape[0], w.shape[0], dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        sm103_dep,
        "fused_kv_norm_rope_append",
        lambda *a, **k: calls.append(f"fused:{a[3] is None}"),
    )
    monkeypatch.setattr(
        sm103_dep, "ds_mla_rope_append", lambda *a, **k: calls.append("legacy_append")
    )
    monkeypatch.setattr(
        sm103_dep, "ds_mla_rope_append_arena", lambda *a, **k: calls.append("sparse_arena")
    )

    target = sm103_dep.DecodeTarget.__new__(sm103_dep.DecodeTarget)
    target.core = SimpleNamespace(
        kv_lora=512,
        rope_dim=64,
        eps=1e-5,
        _rope=SimpleNamespace(indexer=torch.zeros(8, 64)),
        _pool_row={0: 0, 1: -1},
        _use_pdl=False,
    )
    target._latent = lambda x, L, nope_lat: torch.zeros(x.shape[0], 576, dtype=torch.bfloat16)
    step = dict(block_table=torch.zeros(32, 2, dtype=torch.int32), latent_pool=torch.zeros(1))
    L_res = _dummy_layer(rope=True, index=0)
    L_sparse = _dummy_layer(rope=True, index=1)
    fake_sparse = SimpleNamespace(
        wait_for_write=lambda idx: None,
        positions=torch.zeros(32, dtype=torch.int32),
        write_slots=torch.zeros(32, dtype=torch.int32),
        cache=SimpleNamespace(arena=torch.zeros(1), offsets={1: 0}),
    )

    for m, L, sparse, expected in (
        (16, L_res, None, "bf16_gemv"),
        (17, L_res, None, "fused:True"),
        (32, L_sparse, fake_sparse, "sparse_arena"),
    ):
        calls.clear()
        x = torch.zeros(m, 16, dtype=torch.bfloat16)
        pos = torch.zeros(m, dtype=torch.int32)
        req_idx = torch.zeros(m, dtype=torch.int32)
        target._append_latent(step, x, pos, req_idx, L, None, sparse)
        assert calls == [expected]


def test_sm103_tep_and_dep_large_m_attention_rope_fq_with_fused_only_above_16(monkeypatch) -> None:
    """TEP decode (M>16) and DEP non-fused-q (M>128) pass fq into fused_kv_norm_rope_append."""
    tep_calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        sm103_tep,
        "ml4_mx_gemv",
        lambda x, *a, **k: torch.zeros(x.shape[0], 4 * 128, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(sm103_tep, "ssmax_scaling_fused_q", lambda *a, **k: None)
    monkeypatch.setattr(sm103_tep, "bmm_out", lambda *a, **k: None)
    monkeypatch.setattr(
        sm103_tep,
        "cublas_mm",
        lambda x, w: torch.zeros(x.shape[0], w.shape[0], dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        sm103_tep,
        "fused_kv_norm_rope_append",
        lambda *a, **k: tep_calls.append(f"fused:q={a[3] is not None}"),
    )
    monkeypatch.setattr(
        sm103_tep, "ds_mla_rope_append", lambda *a, **k: tep_calls.append("legacy_append")
    )
    monkeypatch.setattr(sm103_tep, "cute_dsl_ds_mla_sparse_decode_vup", lambda *a, **k: None)

    tep = sm103_tep.DecodeTarget.__new__(sm103_tep.DecodeTarget)
    tep.core = SimpleNamespace(
        kv_lora=512,
        rope_dim=64,
        heads=4,
        qk_dim=128,
        v_dim=128,
        eps=1e-5,
        softmax_scale=0.1,
        _rope=SimpleNamespace(indexer=torch.zeros(8, 64)),
        _pool_row={0: 0},
        _use_pdl=False,
        _mla_decode=None,
        _stride_factor=64,
        _vup_split_k=1,
    )
    tep._latent_stream = None
    tep._latent_fork = None
    tep._latent_join = None
    tep._latent = lambda x, L, nope_lat: torch.zeros(x.shape[0], 576, dtype=torch.bfloat16)
    L = _dummy_layer(rope=True, index=0)
    step = dict(
        block_table=torch.zeros(32, 2, dtype=torch.int32),
        latent_pool=torch.zeros(1),
        latent_kv=torch.zeros(1),
        tokens_per_block=32,
        kv_lens_cuda=torch.ones(32, dtype=torch.int32),
    )

    for m, expected in ((16, "legacy_append"), (20, "fused:q=True")):
        tep_calls.clear()
        s = SimpleNamespace(
            fused_q=torch.zeros(m, 4, 576, dtype=torch.bfloat16),
            nope_lat=torch.zeros(m, 576, dtype=torch.bfloat16),
            lat_out=torch.zeros(m, 4, 512, dtype=torch.bfloat16),
            attn_out=torch.zeros(m, 4 * 128, dtype=torch.bfloat16),
        )
        tep._attention(
            step,
            L,
            torch.zeros(m, 16, dtype=torch.bfloat16),
            torch.zeros(m, dtype=torch.int32),
            torch.zeros(m, dtype=torch.int32),
            torch.zeros(m, 4, dtype=torch.int32),
            s,
            skip_gen=True,
        )
        assert tep_calls == [expected]

    # DEP large-M (>128) non-fused-q path: resident uses fused with fq, sparse uses arena.
    dep_calls: list[str] = []
    monkeypatch.setattr(sm103_dep, "ssmax_scaling_fused_q", lambda *a, **k: None)
    monkeypatch.setattr(sm103_dep, "bmm_out", lambda *a, **k: None)
    monkeypatch.setattr(
        sm103_dep,
        "cublas_mm",
        lambda x, w: torch.zeros(x.shape[0], w.shape[0], dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        sm103_dep,
        "fused_kv_norm_rope_append",
        lambda *a, **k: dep_calls.append(f"fused:q={a[3] is not None}"),
    )
    monkeypatch.setattr(
        sm103_dep, "ds_mla_rope_append_arena", lambda *a, **k: dep_calls.append("sparse_arena")
    )
    monkeypatch.setattr(sm103_dep, "convert_req_index_to_global", lambda *a, **k: torch.zeros(1))
    monkeypatch.setattr(
        sm103_dep,
        "flash_mla_sparse_decode",
        lambda *a, **k: torch.zeros(140, 4, 512, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        sm103_dep,
        "mla_v_up_fp8_block_scale_linear",
        lambda *a, **k: torch.zeros(140, 16, dtype=torch.bfloat16),
    )

    dep = sm103_dep.DecodeTarget.__new__(sm103_dep.DecodeTarget)
    dep.core = SimpleNamespace(
        kv_lora=512,
        rope_dim=64,
        heads=4,
        qk_dim=128,
        v_dim=128,
        idx_topk=4,
        eps=1e-5,
        softmax_scale=0.1,
        _rope=SimpleNamespace(indexer=torch.zeros(8, 64)),
        _pool_row={0: 0, 1: -1},
        _use_pdl=False,
        _stride_factor=64,
    )
    dep._latent_stream = None
    dep._latent_fork = None
    dep._latent_join = None
    dep._linear_fp8 = lambda x, w, ws: torch.zeros(x.shape[0], 4 * 128, dtype=torch.bfloat16)
    dep._latent = lambda x, L, nope_lat: torch.zeros(x.shape[0], 576, dtype=torch.bfloat16)
    fake_sparse = SimpleNamespace(
        prepare=lambda idx, async_on_fetch=False: None,
        select=lambda idx: torch.zeros(1),
        wait_for_write=lambda idx: None,
        wait_for_fetch=lambda idx: None,
        positions=torch.zeros(140, dtype=torch.int32),
        write_slots=torch.zeros(140, dtype=torch.int32),
        cache=SimpleNamespace(arena=torch.zeros(1), offsets={1: 0}),
        sched=None,
        _prefetch=None,
    )
    for idx, expected in ((0, "fused:q=True"), (1, "sparse_arena")):
        dep_calls.clear()
        s = SimpleNamespace(
            fused_q=torch.zeros(140, 4, 576, dtype=torch.bfloat16),
            nope_lat=torch.zeros(140, 576, dtype=torch.bfloat16),
            attn_out=torch.zeros(140, 4 * 128, dtype=torch.bfloat16),
            sched=None,
            topk_len=None,
            s_q=1,
            offload=fake_sparse,
        )
        dep._attention(
            step,
            _dummy_layer(rope=True, index=idx),
            torch.zeros(140, 16, dtype=torch.bfloat16),
            torch.zeros(140, dtype=torch.int32),
            torch.zeros(140, dtype=torch.int32),
            torch.zeros(140, 4, dtype=torch.int32),
            s,
            skip_gen=True,
            capturing=False,
        )
        assert dep_calls == [expected]

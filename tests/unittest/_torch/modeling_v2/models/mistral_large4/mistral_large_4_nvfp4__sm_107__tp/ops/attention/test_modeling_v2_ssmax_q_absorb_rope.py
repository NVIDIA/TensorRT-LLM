# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU dispatch/boundary and SM107 GPU numerical tests for ``sm107_tp4_postwq_absorb_rope``."""

from __future__ import annotations

import zlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
    modeling as tp_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.attention.ssmax_q_absorb_rope import (  # noqa: E501
    HEAD_DIM,
    KV_LORA_RANK,
    LAT_DIM,
    LONG_MAX_SEQ_LEN,
    MAX_TOKENS,
    MIN_TOKENS,
    ROPE_DIM,
    _sm107_tp4_postwq_absorb_rope_kernel,
    can_use_postwq_fusion,
    launch_geometry,
    prewarm_postwq_fusion,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.attention.ssmax_q_absorb_rope import (  # noqa: E501
    sm107_tp4_postwq_absorb_rope as op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.gemm.ml4_mx_gemv import (  # noqa: E501
    ml4_mx_gemv,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.gemm.ml4_mx_gemv import (  # noqa: E501
    precompile as precompile_ml4_gemv,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ds_mla_rope_append import (
    TOKEN_BYTES,
    ds_mla_rope_append,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_scaling_fused_q import (  # noqa: E501
    ssmax_scaling_fused_q,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.cute_dsl_fp8_block_scale_linear import (  # noqa: E501
    cute_dsl_fp8_block_scale_linear,
)

__extra_import_path__ = ["../../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

_IS_SM107 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)
_requires_sm107 = pytest.mark.skipif(not _IS_SM107, reason="requires VR200/SM107")

POISON = 0x7FA5


def _seed(text: str) -> int:
    return zlib.crc32(text.encode())


class _FakeCudaTensor:
    """Host-side metadata stand-in for CPU dispatch tests without allocating CUDA memory."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        stride: tuple[int, ...] | None = None,
        ptr: int = 0x100000,
        device: str = "cuda:0",
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self._device = torch.device(device)
        if stride is None:
            st = []
            acc = 1
            for n in reversed(self.shape):
                st.append(acc)
                acc *= n
            self._stride = tuple(reversed(st))
        else:
            self._stride = tuple(stride)
        self._ptr = ptr

    @property
    def is_cuda(self) -> bool:
        return self._device.type == "cuda"

    @property
    def device(self) -> torch.device:
        return self._device

    def dim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    def element_size(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    def data_ptr(self) -> int:
        return self._ptr

    def stride(self, dim: int | None = None):
        if dim is None:
            return self._stride
        return self._stride[dim]

    def is_contiguous(self) -> bool:
        acc = 1
        for n, st in zip(reversed(self.shape), reversed(self._stride)):
            if n > 1 and st != acc:
                return False
            acc *= n
        return True


def _fake_valid_kwargs(
    *,
    enabled: bool = True,
    tp_size: int = 4,
    rows: int = 16,
    heads: int = 16,
    rope: bool = True,
    pos_dtype: torch.dtype = torch.int32,
    s_dtype: torch.dtype = torch.bfloat16,
    b_dtype: torch.dtype = torch.bfloat16,
    kb_stride: tuple[int, ...] | None = None,
    pos_stride: tuple[int, ...] | None = None,
    q_stride: tuple[int, ...] | None = None,
    fq_stride: tuple[int, ...] | None = None,
    s_stride: tuple[int, ...] | None = None,
    b_stride: tuple[int, ...] | None = None,
    q_device: str = "cuda:0",
    kb_device: str = "cuda:0",
    fq_ptr: int = 0x5000000,
    pos_ptr: int = 0x3000000,
    s_ptr: int = 0x4000000,
    b_ptr: int = 0x4100000,
    rope_table_ptr: int = 0x6000000,
    rope_table: _FakeCudaTensor | None = None,
    drop_rope_table: bool = False,
) -> dict:
    nope = ROPE_DIM if rope else HEAD_DIM
    if kb_stride is None:
        kb_stride = (nope * KV_LORA_RANK, KV_LORA_RANK, 1)
    q = _FakeCudaTensor(
        (rows, heads, HEAD_DIM),
        torch.bfloat16,
        stride=q_stride,
        ptr=0x1000000,
        device=q_device,
    )
    k_b = _FakeCudaTensor(
        (heads, nope, KV_LORA_RANK),
        torch.bfloat16,
        stride=kb_stride,
        ptr=0x2000000,
        device=kb_device,
    )
    pos = _FakeCudaTensor((rows,), pos_dtype, stride=pos_stride, ptr=pos_ptr)
    s = _FakeCudaTensor((heads,), s_dtype, stride=s_stride, ptr=s_ptr)
    b = _FakeCudaTensor((heads,), b_dtype, stride=b_stride, ptr=b_ptr)
    fq = _FakeCudaTensor((rows, heads, LAT_DIM), torch.bfloat16, stride=fq_stride, ptr=fq_ptr)
    if drop_rope_table:
        rt = None
    elif rope_table is not None:
        rt = rope_table
    elif rope:
        rt = _FakeCudaTensor((LONG_MAX_SEQ_LEN, ROPE_DIM), torch.float32, ptr=rope_table_ptr)
    else:
        rt = None
    return dict(
        tp_size=tp_size,
        rows=rows,
        heads=heads,
        qk_dim=HEAD_DIM,
        kv_lora=KV_LORA_RANK,
        rope_dim=ROPE_DIM,
        nope=nope,
        rope=rope,
        q=q,
        k_b=k_b,
        pos=pos,
        s=s,
        b=b,
        fused_q=fq,
        rope_table=rt,
    )


def _cpu_can_use_wrapper(orig_can_use):
    """Wrap ``can_use_postwq_fusion`` for CPU unit tests, mapping only ``is_cuda``/``device``."""

    def _wrapped(**kw):
        def _as_cuda(t, ptr):
            if t is None:
                return None
            return _FakeCudaTensor(t.shape, t.dtype, stride=t.stride(), ptr=ptr)

        return orig_can_use(
            enabled=kw["enabled"],
            tp_size=kw["tp_size"],
            rows=kw["rows"],
            heads=kw["heads"],
            qk_dim=kw["qk_dim"],
            kv_lora=kw["kv_lora"],
            rope_dim=kw["rope_dim"],
            nope=kw["nope"],
            rope=kw["rope"],
            q=_as_cuda(kw["q"], 0x1000000),
            k_b=_as_cuda(kw["k_b"], 0x2000000),
            pos=_as_cuda(kw["pos"], 0x3000000),
            s=_as_cuda(kw["s"], 0x4000000),
            b=_as_cuda(kw["b"], 0x4100000),
            fused_q=_as_cuda(kw["fused_q"], 0x5000000),
            rope_table=_as_cuda(kw["rope_table"], 0x6000000),
        )

    return _wrapped


def _make_decode_fixture(
    *,
    tp_size: int = 4,
    heads: int = 16,
    rows: int = 16,
    rope: bool = True,
    owner: bool = True,
    kv_source: int = 2,
    enabled: bool = True,
    pdl: bool = False,
    pos_dtype: torch.dtype = torch.int32,
    with_indexer: bool = False,
):
    nope = ROPE_DIM if rope else HEAD_DIM
    core = SimpleNamespace(
        tp_size=tp_size,
        heads=heads,
        qk_dim=HEAD_DIM,
        kv_lora=KV_LORA_RANK,
        rope_dim=ROPE_DIM,
        lat_dim=LAT_DIM,
        v_dim=HEAD_DIM,
        softmax_scale=HEAD_DIM**-0.5,
        _rope=SimpleNamespace(indexer=torch.zeros((128, ROPE_DIM), dtype=torch.float32)),
        _pool_row={i: i for i in range(72)},
        _mla_decode=object(),
        _stride_factor=63 * 32,
    )
    target = tp_modeling.DecodeTarget.__new__(tp_modeling.DecodeTarget)
    target.core = core
    target._latent_stream = None
    target._latent_fork = None
    target._latent_join = None
    target._keys_fork = None
    target._keys_ready = None
    target._latent_ready = None

    x = torch.zeros((rows, 6144), dtype=torch.bfloat16)
    pos = torch.arange(rows, dtype=pos_dtype)
    req_idx = torch.zeros((rows,), dtype=torch.int32)
    topk_buf = torch.zeros((rows, 2048), dtype=torch.int32)
    scratch = SimpleNamespace(
        attn_out=torch.empty((rows, heads * HEAD_DIM), dtype=torch.bfloat16),
        fused_q=torch.empty((rows, heads, LAT_DIM), dtype=torch.bfloat16),
        nope_lat=torch.zeros((rows, LAT_DIM), dtype=torch.bfloat16),
        lat_out=torch.empty((rows, heads, KV_LORA_RANK), dtype=torch.bfloat16),
    )
    layer = SimpleNamespace(
        index=39 if not owner else kv_source,
        rope=rope,
        nope=nope,
        owner=owner,
        kv_source=kv_source,
        wq=object(),
        wq_s=object(),
        ssmax_s=torch.ones((heads,), dtype=torch.bfloat16),
        ssmax_b=torch.ones((heads,), dtype=torch.bfloat16),
        k_b=torch.zeros((heads, nope, KV_LORA_RANK), dtype=torch.bfloat16),
        v_b=object(),
        v_b_t=object(),
        indexer=SimpleNamespace(rope=True) if with_indexer else None,
    )
    step = dict(
        block_table=object(),
        latent_pool=object(),
        latent_kv=object(),
        tokens_per_block=32,
    )
    return core, target, layer, step, x, pos, req_idx, topk_buf, scratch


# ---------------------------------------------------------------------------
# CPU contract tests: env switches, M/TP/shape boundaries, and dispatch wiring
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_launch_geometry_and_row_boundaries() -> None:
    assert (MIN_TOKENS, MAX_TOKENS) == (9, 64)
    assert launch_geometry(9, 16) == (16, 1, 64, 8)
    assert launch_geometry(16, 16) == (16, 1, 64, 8)
    assert launch_geometry(17, 16) == (32, 1, 64, 8)
    assert launch_geometry(32, 16) == (32, 1, 64, 8)
    assert launch_geometry(33, 16) == (32, 2, 64, 8)
    assert launch_geometry(64, 16) == (32, 2, 64, 8)

    for m, want in (
        (0, False),
        (1, False),
        (8, False),
        (9, True),
        (16, True),
        (17, True),
        (32, True),
        (33, True),
        (64, True),
        (65, False),
        (80, False),
    ):
        for rope in (True, False):
            for pos_dtype in (torch.int32, torch.int64):
                assert (
                    can_use_postwq_fusion(
                        **_fake_valid_kwargs(rows=m, rope=rope, pos_dtype=pos_dtype)
                    )
                    is want
                ), (m, rope, pos_dtype)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case,overrides",
    [
        ("disabled", dict(enabled=False)),
        ("tp8_non_tp4", dict(tp_size=8, heads=8)),
        ("tp16_non_tp4", dict(tp_size=16, heads=4)),
        ("heads_8", dict(heads=8)),
        ("heads_64", dict(heads=64)),
        ("cpu_q", dict(q_device="cpu")),
        ("mismatched_kb_device", dict(kb_device="cuda:1")),
        ("pos_int16", dict(pos_dtype=torch.int16)),
        ("pos_float32", dict(pos_dtype=torch.float32)),
        ("pos_non_contiguous", dict(pos_stride=(2,))),
        ("s_int32_dtype", dict(s_dtype=torch.int32)),
        ("b_int64_dtype", dict(b_dtype=torch.int64)),
        ("s_bool_dtype", dict(s_dtype=torch.bool)),
        ("q_non_unit_last_stride", dict(q_stride=(16 * 256, 256, 2))),
        ("kb_non_unit_last_stride", dict(kb_stride=(64 * 1024, 1024, 2))),
        ("fq_non_unit_last_stride", dict(fq_stride=(16 * 1152, 1152, 2))),
        ("q_negative_dim0_stride", dict(q_stride=(-16 * 128, 128, 1))),
        ("q_negative_dim1_stride", dict(q_stride=(16 * 128, -128, 1))),
        ("kb_negative_dim0_stride", dict(kb_stride=(-64 * 512, 512, 1))),
        ("kb_negative_dim1_stride", dict(kb_stride=(64 * 512, -512, 1))),
        ("fq_negative_dim0_stride", dict(fq_stride=(-16 * 576, 576, 1))),
        ("fq_negative_dim1_stride", dict(fq_stride=(16 * 576, -576, 1))),
        ("s_negative_stride", dict(s_stride=(-1,))),
        ("b_negative_stride", dict(b_stride=(-1,))),
        ("fq_overlaps_q", dict(fq_ptr=0x1000000)),
        ("fq_overlaps_kb", dict(fq_ptr=0x2000000)),
        ("fq_overlaps_pos", dict(fq_ptr=0x3000000)),
        ("fq_overlaps_s", dict(fq_ptr=0x4000000)),
        ("fq_overlaps_b", dict(fq_ptr=0x4100000)),
        ("fq_overlaps_rope_table", dict(rope=True, fq_ptr=0x6000000)),
        ("missing_rope_table", dict(rope=True, drop_rope_table=True)),
        (
            "empty_rope_table",
            dict(
                rope=True,
                rope_table=_FakeCudaTensor((0, ROPE_DIM), torch.float32, ptr=0x6000000),
            ),
        ),
        (
            "non_contiguous_rope_table",
            dict(
                rope=True,
                rope_table=_FakeCudaTensor(
                    (64, ROPE_DIM), torch.float32, stride=(128, 1), ptr=0x6000000
                ),
            ),
        ),
        (
            "bf16_rope_table",
            dict(
                rope=True,
                rope_table=_FakeCudaTensor((64, ROPE_DIM), torch.bfloat16, ptr=0x6000000),
            ),
        ),
    ],
)
def test_can_use_postwq_fusion_rejects_unsupported_shapes_and_layouts(
    case: str, overrides: dict
) -> None:
    assert not can_use_postwq_fusion(**_fake_valid_kwargs(**overrides)), case


@pytest.mark.cpu_only
def test_can_use_postwq_fusion_accepts_strided_kb_and_float_scales() -> None:
    # Strided head/K dims (non-contiguous slice with non-negative strides & unit last stride).
    strided_kb = (128 * 1024, 1024, 1)
    assert can_use_postwq_fusion(**_fake_valid_kwargs(rope=True, kb_stride=strided_kb))
    assert can_use_postwq_fusion(**_fake_valid_kwargs(rope=False, kb_stride=strided_kb))
    for scale_dtype in (torch.bfloat16, torch.float16, torch.float32):
        assert can_use_postwq_fusion(
            **_fake_valid_kwargs(s_dtype=scale_dtype, b_dtype=scale_dtype)
        ), scale_dtype


@pytest.mark.cpu_only
def test_is_valid_rejects_bad_device_dtype_strides_and_overlaps() -> None:
    """CPU metadata check for ``Sm107Tp4PostWqAbsorbRope.is_valid`` guard paths."""

    def _call_is_valid(**overrides) -> None:
        kw = _fake_valid_kwargs(**overrides)
        op.is_valid(
            kw["q"],
            kw["k_b"],
            kw["pos"],
            kw["s"],
            kw["b"],
            kw["fused_q"],
            kw["rope"],
            rope_table=kw["rope_table"],
        )

    # Positive baseline passes is_valid cleanly.
    _call_is_valid()
    _call_is_valid(rope=False)

    for case, overrides in (
        ("cpu_q", dict(q_device="cpu")),
        ("device_mismatch", dict(kb_device="cuda:1")),
        ("s_int32", dict(s_dtype=torch.int32)),
        ("b_int64", dict(b_dtype=torch.int64)),
        ("q_neg_stride0", dict(q_stride=(-16 * 128, 128, 1))),
        ("kb_neg_stride1", dict(kb_stride=(64 * 512, -512, 1))),
        ("fq_neg_stride0", dict(fq_stride=(-16 * 576, 576, 1))),
        ("s_neg_stride", dict(s_stride=(-1,))),
        ("b_neg_stride", dict(b_stride=(-1,))),
        ("overlap_pos", dict(fq_ptr=0x3000000)),
        ("overlap_s", dict(fq_ptr=0x4000000)),
        ("overlap_b", dict(fq_ptr=0x4100000)),
        ("overlap_rope_table", dict(rope=True, fq_ptr=0x6000000)),
    ):
        with pytest.raises(ValueError, match="sm107_tp4_postwq_absorb_rope"):
            _call_is_valid(**overrides)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "enabled,pdl,tp_size,want_prewarm",
    [
        (False, False, 4, False),
        (True, False, 4, True),
        (True, True, 4, True),
        (True, False, 8, False),
    ],
)
def test_precompile_target_gemv_toggles_postwq_prewarm(
    monkeypatch, enabled: bool, pdl: bool, tp_size: int, want_prewarm: bool
) -> None:
    """``_precompile_target_gemv`` invokes ``prewarm_postwq_fusion`` iff TP4 fusion is latched."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(tp_modeling, "precompile_ml4_gemv", Mock())
    monkeypatch.setattr(tp_modeling, "precompile_ml4_ix_q_fused", Mock())
    prewarm_mock = Mock()
    monkeypatch.setattr(tp_modeling, "prewarm_postwq_fusion", prewarm_mock)

    heads = 64 // tp_size
    core = SimpleNamespace(
        max_num_tokens=64,
        tp_size=tp_size,
        heads=heads,
        kv_lora=KV_LORA_RANK,
        qk_dim=HEAD_DIM,
        rope_dim=ROPE_DIM,
    )
    wq = _FakeCudaTensor((heads * HEAD_DIM, 6144), torch.bfloat16)
    s = _FakeCudaTensor((heads,), torch.bfloat16)
    b = _FakeCudaTensor((heads,), torch.bfloat16)
    layer0 = SimpleNamespace(
        wq=wq,
        wq_s=object(),
        wo=object(),
        wo_s=object(),
        mlp_gu=object(),
        mlp_gu_s=object(),
        mlp_dn=object(),
        mlp_dn_s=object(),
        moe=object(),
        indexer=None,
        ssmax_s=s,
        ssmax_b=b,
    )

    tp_modeling._precompile_target_gemv(core, [layer0])
    if want_prewarm:
        prewarm_mock.assert_called_once_with(
            heads,
            wq.device,
            max_num_tokens=64,
            s=s,
            b=b,
            use_pdl=pdl,
        )
    else:
        prewarm_mock.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("rows", (8, 9, 16, 17, 32, 33, 64, 65, 80))
@pytest.mark.parametrize(
    "layer_kind,rope,owner,kv_source",
    [
        ("rope_owner", True, True, 2),
        ("nope_owner_l35", False, True, 35),
        ("nope_sharer_l39", False, False, 35),
    ],
)
def test_decode_target_attention_dispatch_and_owner_q_none(
    monkeypatch,
    rows: int,
    layer_kind: str,
    rope: bool,
    owner: bool,
    kv_source: int,
) -> None:
    """DecodeTarget._attention routes eligible TP4 H=16 M=9..64 to post-Wq fusion with q=None on
    owners, and falls back to ssmax_scaling_fused_q + bmm_out + ds_mla_rope_append(fq) otherwise."""
    del layer_kind
    core, target, layer, step, x, pos, req_idx, topk_buf, scratch = _make_decode_fixture(
        tp_size=4,
        heads=16,
        rows=rows,
        rope=rope,
        owner=owner,
        kv_source=kv_source,
    )

    fused_mock = Mock(return_value=scratch.fused_q)
    ssmax_mock = Mock()
    bmm_mock = Mock()
    append_mock = Mock()
    mla_mock = Mock()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        tp_modeling,
        "ml4_mx_gemv",
        lambda *_a, **_kw: torch.zeros((rows, 16 * HEAD_DIM), dtype=torch.bfloat16),
    )
    monkeypatch.setattr(target, "_latent", lambda *_a, **_kw: torch.zeros((rows, LAT_DIM)))
    monkeypatch.setattr(
        tp_modeling,
        "can_use_postwq_fusion",
        _cpu_can_use_wrapper(tp_modeling.can_use_postwq_fusion),
    )
    monkeypatch.setattr(tp_modeling, "sm107_tp4_postwq_absorb_rope", fused_mock)
    monkeypatch.setattr(tp_modeling, "ssmax_scaling_fused_q", ssmax_mock)
    monkeypatch.setattr(tp_modeling, "bmm_out", bmm_mock)
    monkeypatch.setattr(tp_modeling, "ds_mla_rope_append", append_mock)
    monkeypatch.setattr(tp_modeling, "cute_dsl_ds_mla_sparse_decode_vup", mla_mock)

    target._attention(step, layer, x, pos, req_idx, topk_buf, scratch, skip_gen=True)

    expect_fused = MIN_TOKENS <= rows <= MAX_TOKENS
    if expect_fused:
        fused_mock.assert_called_once()
        assert fused_mock.call_args.kwargs["use_pdl"] is False
        assert fused_mock.call_args.kwargs["rope_table"] is (core._rope.indexer if rope else None)
        ssmax_mock.assert_not_called()
        bmm_mock.assert_not_called()
    else:
        fused_mock.assert_not_called()
        ssmax_mock.assert_called_once()
        bmm_mock.assert_called_once()

    if owner:
        append_mock.assert_called_once()
        passed_q = append_mock.call_args.args[1]
        assert (passed_q is None) if expect_fused else (passed_q is scratch.fused_q)
    else:
        append_mock.assert_not_called()

    mla_mock.assert_called_once()
    assert mla_mock.call_args.kwargs["layer_id"] == core._pool_row[kv_source]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case,tp_size,heads,pos_dtype",
    [
        ("tp8_non_tp4", 8, 8, torch.int32),
        ("tp16_non_tp4", 16, 4, torch.int32),
        ("unsupported_pos_int16", 4, 16, torch.int16),
    ],
)
def test_decode_target_non_tp4_and_bad_pos_dtype_fall_back(
    monkeypatch, case: str, tp_size: int, heads: int, pos_dtype: torch.dtype
) -> None:
    """Non-TP4 layouts and unsupported pos dtypes fall back even when fusion is enabled."""
    del case
    rows = 16
    _, target, layer, step, x, pos, req_idx, topk_buf, scratch = _make_decode_fixture(
        tp_size=tp_size,
        heads=heads,
        rows=rows,
        rope=True,
        owner=True,
        kv_source=2,
        enabled=True,
        pos_dtype=pos_dtype,
    )

    fused_mock = Mock()
    ssmax_mock = Mock()
    bmm_mock = Mock()
    append_mock = Mock()
    mla_mock = Mock()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        tp_modeling,
        "ml4_mx_gemv",
        lambda *_a, **_kw: torch.zeros((rows, heads * HEAD_DIM), dtype=torch.bfloat16),
    )
    monkeypatch.setattr(target, "_latent", lambda *_a, **_kw: torch.zeros((rows, LAT_DIM)))
    monkeypatch.setattr(
        tp_modeling,
        "can_use_postwq_fusion",
        _cpu_can_use_wrapper(tp_modeling.can_use_postwq_fusion),
    )
    monkeypatch.setattr(tp_modeling, "sm107_tp4_postwq_absorb_rope", fused_mock)
    monkeypatch.setattr(tp_modeling, "ssmax_scaling_fused_q", ssmax_mock)
    monkeypatch.setattr(tp_modeling, "bmm_out", bmm_mock)
    monkeypatch.setattr(tp_modeling, "ds_mla_rope_append", append_mock)
    monkeypatch.setattr(tp_modeling, "cute_dsl_ds_mla_sparse_decode_vup", mla_mock)

    target._attention(step, layer, x, pos, req_idx, topk_buf, scratch, skip_gen=True)
    fused_mock.assert_not_called()
    ssmax_mock.assert_called_once()
    bmm_mock.assert_called_once()
    append_mock.assert_called_once()
    assert append_mock.call_args.args[1] is scratch.fused_q


@pytest.mark.cpu_only
def test_prefill_target_attention_never_uses_postwq_fusion(monkeypatch) -> None:
    """``PrefillTarget._attention`` always stays on the original unfused path even when enabled."""
    rows, heads = 16, 16
    core = SimpleNamespace(
        tp_size=4,
        heads=heads,
        qk_dim=HEAD_DIM,
        kv_lora=KV_LORA_RANK,
        rope_dim=ROPE_DIM,
        lat_dim=LAT_DIM,
        v_dim=HEAD_DIM,
        softmax_scale=HEAD_DIM**-0.5,
        _rope=SimpleNamespace(indexer=torch.zeros((128, ROPE_DIM), dtype=torch.float32)),
        _pool_row={2: 2},
        _mla_decode=object(),
        _stride_factor=63 * 32,
    )
    target = tp_modeling.PrefillTarget.__new__(tp_modeling.PrefillTarget)
    target.core = core

    x = torch.zeros((rows, 6144), dtype=torch.bfloat16)
    pos = torch.arange(rows, dtype=torch.int32)
    req_idx = torch.zeros((rows,), dtype=torch.int32)
    topk_buf = torch.zeros((rows, 2048), dtype=torch.int32)
    scratch = SimpleNamespace(
        attn_out=torch.empty((rows, heads * HEAD_DIM), dtype=torch.bfloat16),
        fused_q=torch.empty((rows, 64, LAT_DIM), dtype=torch.bfloat16),
        nope_lat=torch.zeros((rows, LAT_DIM), dtype=torch.bfloat16),
        lat_out=torch.empty((rows, heads, KV_LORA_RANK), dtype=torch.bfloat16),
    )
    layer = SimpleNamespace(
        index=2,
        rope=True,
        nope=ROPE_DIM,
        owner=True,
        kv_source=2,
        wq=object(),
        wq_s=object(),
        ssmax_s=torch.ones((heads,), dtype=torch.bfloat16),
        ssmax_b=torch.ones((heads,), dtype=torch.bfloat16),
        k_b=torch.zeros((heads, ROPE_DIM, KV_LORA_RANK), dtype=torch.bfloat16),
        v_b_t=torch.zeros((heads, KV_LORA_RANK, HEAD_DIM), dtype=torch.bfloat16),
        indexer=None,
    )
    step = dict(
        block_table=object(),
        latent_pool=object(),
        latent_kv=object(),
        tokens_per_block=32,
    )

    fused_mock = Mock()
    ssmax_mock = Mock()
    bmm_mock = Mock()
    append_mock = Mock()
    attn_ctx_mock = Mock()
    monkeypatch.setattr(
        tp_modeling,
        "cute_dsl_fp8_block_scale_linear",
        lambda *_a, **_kw: torch.zeros((rows, heads * HEAD_DIM), dtype=torch.bfloat16),
    )
    monkeypatch.setattr(target, "_latent", lambda *_a, **_kw: torch.zeros((rows, LAT_DIM)))
    monkeypatch.setattr(target, "_attn_ctx", attn_ctx_mock)
    monkeypatch.setattr(tp_modeling, "sm107_tp4_postwq_absorb_rope", fused_mock)
    monkeypatch.setattr(tp_modeling, "ssmax_scaling_fused_q", ssmax_mock)
    monkeypatch.setattr(tp_modeling, "bmm_out", bmm_mock)
    monkeypatch.setattr(tp_modeling, "ds_mla_rope_append", append_mock)

    target._attention(
        step,
        layer,
        x,
        pos,
        req_idx,
        topk_buf,
        scratch,
        ctx=object(),
        tc=rows,
        skip_ctx=True,
        skip_gen=True,
    )
    fused_mock.assert_not_called()
    ssmax_mock.assert_called_once()
    assert bmm_mock.call_count == 2  # K-B absorb + V-up
    append_mock.assert_called_once()
    assert append_mock.call_args.args[1].shape == (rows, heads, LAT_DIM)
    attn_ctx_mock.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.parametrize("rows", (1, 4, 8))
def test_low_m_decode_target_always_falls_back(monkeypatch, rows: int) -> None:
    """``LowMDecodeTarget.forward`` (M<=8) never invokes post-Wq fusion even when enabled."""
    heads = 16
    core, decode, layer, step, _x, pos, req_idx, topk_buf, scratch = _make_decode_fixture(
        tp_size=4,
        heads=heads,
        rows=rows,
        rope=True,
        owner=True,
        kv_source=2,
        enabled=True,
    )
    core.eps = 1e-6
    core._lamport = object()
    core._prepare_iss_step = lambda *_a, **_kw: None
    layer.wo = object()
    layer.wo_s = object()
    layer.ffn_norm = object()
    layer.next_norm = object()
    layer.moe = None
    decode._layers = [layer]
    decode._embed = object()
    decode._norm0 = object()
    decode._moe_layers = {rows: {}}
    decode._check_step_contract = lambda _md: None
    step.update(
        num_tokens=rows,
        num_seqs=1,
        skip_gen=True,
        req_idx_per_token=req_idx,
        topk_indices_buffer=topk_buf,
    )
    decode.step_args = lambda _md: step
    decode._scratch = lambda _r, _dt, _dev: scratch

    low_m = tp_modeling.LowMDecodeTarget(core, decode)

    fused_mock = Mock()
    ssmax_mock = Mock()
    bmm_mock = Mock()
    append_mock = Mock()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        tp_modeling,
        "can_use_postwq_fusion",
        _cpu_can_use_wrapper(tp_modeling.can_use_postwq_fusion),
    )
    monkeypatch.setattr(
        tp_modeling,
        "flashinfer_rmsnorm",
        lambda h, *_a, **_kw: torch.zeros_like(h),
    )
    monkeypatch.setattr(
        tp_modeling,
        "ml4_mx_gemv",
        lambda x_in, w, *_a, **_kw: (
            torch.zeros((rows, heads * HEAD_DIM), dtype=torch.bfloat16)
            if w is layer.wq
            else torch.zeros((rows, 6144), dtype=torch.bfloat16)
        ),
    )
    monkeypatch.setattr(decode, "_latent", lambda *_a, **_kw: torch.zeros((rows, LAT_DIM)))
    monkeypatch.setattr(decode, "_shared_mlp", lambda o, _L: torch.zeros_like(o))
    monkeypatch.setattr(
        tp_modeling,
        "cute_dsl_allreduce_add_rmsnorm",
        lambda partial, *_a, **_kw: torch.zeros_like(partial),
    )
    monkeypatch.setattr(tp_modeling, "sm107_tp4_postwq_absorb_rope", fused_mock)
    monkeypatch.setattr(tp_modeling, "ssmax_scaling_fused_q", ssmax_mock)
    monkeypatch.setattr(tp_modeling, "bmm_out", bmm_mock)
    monkeypatch.setattr(tp_modeling, "ds_mla_rope_append", append_mock)
    monkeypatch.setattr(tp_modeling, "cute_dsl_ds_mla_sparse_decode_vup", Mock())

    hidden = torch.zeros((rows, 6144), dtype=torch.bfloat16)
    out = low_m.forward(object(), inputs_embeds=hidden, position_ids=pos)
    assert out.shape == (rows, 6144)
    fused_mock.assert_not_called()
    ssmax_mock.assert_called_once()
    bmm_mock.assert_called_once()
    append_mock.assert_called_once()
    assert append_mock.call_args.args[1] is scratch.fused_q


@pytest.mark.cpu_only
def test_draft_model_dspark_block_never_uses_postwq_fusion(monkeypatch) -> None:
    """``_dspark_block`` / ``DraftModel`` stays on its dedicated draft path even when enabled."""
    batch, block, hidden = 4, 4, 64  # rows=16 (inside [9, 64])
    heads = 16
    core = SimpleNamespace(
        tp_size=4,
        heads=heads,
        nope=ROPE_DIM,
        rope_dim=ROPE_DIM,
        qk_dim=HEAD_DIM,
        kv_lora=KV_LORA_RANK,
        lat_dim=LAT_DIM,
        v_dim=HEAD_DIM,
        eps=1e-6,
        softmax_scale=HEAD_DIM**-0.5,
        _lamport=object(),
    )
    draft_layer = SimpleNamespace(
        attn_norm=object(),
        q=object(),
        kv_a=object(),
        kv_norm=object(),
        k_b=torch.zeros((heads, ROPE_DIM, KV_LORA_RANK), dtype=torch.bfloat16),
        v_b=torch.zeros((heads, HEAD_DIM, KV_LORA_RANK), dtype=torch.bfloat16),
        out=object(),
        ffn_norm=object(),
        gate_up=object(),
        down=object(),
        next_norm=object(),
    )
    draft = tp_modeling.DraftModel.__new__(tp_modeling.DraftModel)
    torch.nn.Module.__init__(draft)
    object.__setattr__(draft, "_shell", SimpleNamespace(model=core))
    draft._layers = [draft_layer]
    draft.window = 32
    draft._build_fused_kv_buffers = lambda: None
    draft._ensure_rope = lambda: None
    draft._rotate = lambda x, _pos: x
    assert draft.core is core

    fused_mock = Mock()
    bmm_mock = Mock()
    monkeypatch.setattr(tp_modeling, "sm107_tp4_postwq_absorb_rope", fused_mock)
    monkeypatch.setattr(tp_modeling, "bmm_out", bmm_mock)
    monkeypatch.setattr(
        tp_modeling,
        "flashinfer_rmsnorm",
        lambda x_in, *_a, **_kw: torch.zeros_like(x_in),
    )

    def _fake_cublas(x_in, weight, *_a):
        r = x_in.shape[0]
        if weight is draft_layer.q:
            return torch.zeros((r, heads * HEAD_DIM), dtype=torch.bfloat16)
        if weight is draft_layer.kv_a:
            return torch.zeros((r, LAT_DIM), dtype=torch.bfloat16)
        if weight is draft_layer.gate_up:
            return torch.zeros((r, 2 * hidden), dtype=torch.bfloat16)
        return torch.zeros((r, hidden), dtype=torch.bfloat16)

    monkeypatch.setattr(tp_modeling, "cublas_mm", _fake_cublas)
    monkeypatch.setattr(
        tp_modeling,
        "flashinfer_silu_and_mul",
        lambda x_in: torch.zeros((x_in.shape[0], hidden), dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        tp_modeling,
        "cute_dsl_allreduce_add_rmsnorm",
        lambda partial, *_a, **_kw: torch.zeros_like(partial),
    )

    noise = torch.zeros((batch, block, hidden), dtype=torch.bfloat16)
    query_positions = torch.arange(batch * block, dtype=torch.int32).view(batch, block)
    num_ctx = torch.zeros((batch,), dtype=torch.int32)
    cache_idx = torch.zeros((batch,), dtype=torch.int32)
    ctx_kv = [torch.zeros((1, 1, 1, 32, LAT_DIM), dtype=torch.bfloat16)]
    page_table = torch.zeros((batch, 1), dtype=torch.int32)

    out = tp_modeling._dspark_block(
        core, draft, noise, query_positions, num_ctx, cache_idx, ctx_kv, page_table
    )
    assert out.shape == (batch * block, hidden)
    fused_mock.assert_not_called()
    assert bmm_mock.call_count == 2  # K-B absorb + V-up in draft layer


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "with_indexer,owner,rope",
    [
        (False, True, True),
        (True, True, True),
        (True, False, False),
    ],
    ids=["non_indexer_rope_owner", "selecting_rope_owner", "selecting_nope_sharer"],
)
def test_decode_target_capture_event_ordering_with_postwq_fusion(
    monkeypatch, with_indexer: bool, owner: bool, rope: bool
) -> None:
    """Captured non-indexer and selecting layers preserve side-stream event order using the real
    ``can_use_postwq_fusion`` logic (wrapping only device metadata for CPU execution)."""
    rows, heads = 16, 16
    events_log: list[str] = []

    class _FakeEvent:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self) -> None:
            events_log.append(f"record:{self.name}")

        def wait(self) -> None:
            events_log.append(f"wait:{self.name}")

    class _FakeStreamCtx:
        def __enter__(self):
            events_log.append("enter:side")
            return self

        def __exit__(self, *_exc):
            events_log.append("exit:side")

    _, target, layer, step, x, pos, req_idx, topk_buf, scratch = _make_decode_fixture(
        tp_size=4,
        heads=heads,
        rows=rows,
        rope=rope,
        owner=owner,
        kv_source=2 if rope else 35,
        enabled=True,
        with_indexer=with_indexer,
    )
    target._latent_stream = object()
    target._latent_fork = _FakeEvent("latent_fork")
    target._latent_join = _FakeEvent("latent_join")
    target._keys_fork = _FakeEvent("keys_fork")
    target._keys_ready = _FakeEvent("keys_ready")
    target._latent_ready = _FakeEvent("latent_ready")

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: _FakeStreamCtx())
    monkeypatch.setattr(
        tp_modeling,
        "can_use_postwq_fusion",
        _cpu_can_use_wrapper(tp_modeling.can_use_postwq_fusion),
    )
    monkeypatch.setattr(
        target,
        "_indexer_keys",
        lambda *_a, **_kw: (events_log.append("ix_keys"), object())[1],
    )
    monkeypatch.setattr(
        target,
        "_indexer",
        lambda *_a, **kw: events_log.append(
            f"indexer:keys_ready={kw['keys_ready'].name if kw['keys_ready'] is not None else None}"
        ),
    )
    monkeypatch.setattr(
        tp_modeling,
        "ml4_mx_gemv",
        lambda *_a, **_kw: (
            events_log.append("wq"),
            torch.zeros((rows, heads * HEAD_DIM), dtype=torch.bfloat16),
        )[1],
    )
    monkeypatch.setattr(
        target,
        "_latent",
        lambda *_a, **_kw: (events_log.append("latent"), torch.zeros((rows, LAT_DIM)))[1],
    )
    monkeypatch.setattr(
        tp_modeling,
        "sm107_tp4_postwq_absorb_rope",
        lambda *_a, **_kw: (events_log.append("postwq"), scratch.fused_q)[1],
    )
    monkeypatch.setattr(
        tp_modeling,
        "ds_mla_rope_append",
        lambda *a, **_kw: events_log.append(f"append:q_is_none={a[1] is None}"),
    )
    monkeypatch.setattr(
        tp_modeling,
        "cute_dsl_ds_mla_sparse_decode_vup",
        lambda *_a, **_kw: events_log.append("mla"),
    )

    target._attention(step, layer, x, pos, req_idx, topk_buf, scratch, skip_gen=False)

    if not with_indexer:
        assert events_log == [
            "record:latent_fork",
            "latent",
            "record:latent_ready",
            "enter:side",
            "wait:latent_fork",
            "wq",
            "postwq",
            "wait:latent_ready",
            "append:q_is_none=True",
            "record:latent_join",
            "exit:side",
            "wait:latent_join",
            "mla",
        ]
    elif owner:
        assert events_log == [
            "record:keys_fork",
            "enter:side",
            "wait:keys_fork",
            "ix_keys",
            "record:keys_ready",
            "exit:side",
            "record:latent_fork",
            "indexer:keys_ready=keys_ready",
            "enter:side",
            "wait:latent_fork",
            "wq",
            "postwq",
            "latent",
            "append:q_is_none=True",
            "record:latent_join",
            "exit:side",
            "wait:latent_join",
            "mla",
        ]
    else:
        assert events_log == [
            "record:keys_fork",
            "enter:side",
            "wait:keys_fork",
            "ix_keys",
            "record:keys_ready",
            "exit:side",
            "record:latent_fork",
            "indexer:keys_ready=keys_ready",
            "enter:side",
            "wait:latent_fork",
            "wq",
            "postwq",
            "record:latent_join",
            "exit:side",
            "wait:latent_join",
            "mla",
        ]


# ---------------------------------------------------------------------------
# SM107 GPU numerical, boundary, prewarm, PDL, ownership, and CUDA-graph tests
# ---------------------------------------------------------------------------


def _build_gpu(
    spec: dict,
    seed: int,
    *,
    pos_dtype: torch.dtype = torch.int32,
    positions_override: list[int] | None = None,
    strided_kb: bool = False,
    table_len: int = 4096,
    pin_corners: bool = False,
):
    g = torch.Generator(device="cuda").manual_seed(seed)
    tokens, heads, rope = spec["tokens"], spec["heads"], spec["rope"]
    nope = ROPE_DIM if rope else HEAD_DIM
    q = (torch.randn((tokens, heads, HEAD_DIM), device="cuda", generator=g) * 0.5).to(
        torch.bfloat16
    )
    if strided_kb:
        backing = (
            torch.randn((heads, nope + 16, KV_LORA_RANK + 64), device="cuda", generator=g) * 0.05
        ).to(torch.bfloat16)
        k_b = backing[:, :nope, :KV_LORA_RANK]
    else:
        k_b = (torch.randn((heads, nope, KV_LORA_RANK), device="cuda", generator=g) * 0.05).to(
            torch.bfloat16
        )
    if positions_override is not None:
        positions = torch.tensor(positions_override, device="cuda", dtype=pos_dtype)
    else:
        positions = torch.randint(
            0, spec["max_seq_len"], (tokens,), device="cuda", generator=g, dtype=pos_dtype
        )
        if tokens >= 1:
            positions[0] = spec["max_seq_len"] - 1
    s = torch.empty((heads,), device="cuda").uniform_(*spec["s_range"], generator=g).bfloat16()
    b = torch.empty((heads,), device="cuda").uniform_(*spec["b_range"], generator=g).bfloat16()
    if pin_corners and heads >= 4:
        corners = [(sv, bv) for sv in spec["s_range"] for bv in spec["b_range"]]
        s[:4] = torch.tensor([c[0] for c in corners], device="cuda", dtype=torch.bfloat16)
        b[:4] = torch.tensor([c[1] for c in corners], device="cuda", dtype=torch.bfloat16)
    rope_table = None
    if spec.get("apply_rope", False):
        if positions_override is None:
            positions = positions % table_len
            if tokens >= 6:
                positions[0] = 0
                positions[1] = 1
                positions[2] = 31
                positions[3] = 32
                positions[4] = table_len - 1
        angles = torch.rand((table_len, ROPE_DIM // 2), device="cuda", generator=g) * 6.2831853
        cos = angles.cos().to(torch.bfloat16).float()
        sin = angles.sin().to(torch.bfloat16).float()
        rope_table = torch.cat([cos, sin], dim=-1).contiguous()
    fq = torch.full((tokens, heads, LAT_DIM), POISON, dtype=torch.int16, device="cuda").view(
        torch.bfloat16
    )
    return q, k_b, positions, s, b, fq, rope_table


def _unfused_vr200_path(
    q: torch.Tensor,
    k_b: torch.Tensor,
    positions: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    rope: bool,
    *,
    rope_table: torch.Tensor | None,
    owner: bool,
    latent: torch.Tensor | None = None,
    req_idx: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    pool: torch.Tensor | None = None,
    pool_row: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run VR200's original ssmax_scaling_fused_q + bmm_out + (owner) ds_mla_rope_append path."""
    tokens, heads = q.shape[0], q.shape[1]
    nope = ROPE_DIM if rope else HEAD_DIM
    q_work = q.clone()
    fq = torch.full((tokens, heads, LAT_DIM), POISON, dtype=torch.int16, device=q.device).view(
        torch.bfloat16
    )
    ssmax_scaling_fused_q(q_work, positions, s, b, q_work, fq[..., KV_LORA_RANK:], rope)
    bmm_out(
        torch.transpose(q_work[..., :nope], 0, 1),
        k_b,
        torch.transpose(fq[..., :KV_LORA_RANK], 0, 1),
    )
    pool_out = None
    if owner:
        assert latent is not None and req_idx is not None and block_table is not None
        assert pool is not None and rope_table is not None
        pool_out = pool.clone()
        ds_mla_rope_append(
            latent, fq, positions, rope_table, req_idx, block_table, pool_out, pool_row, rope
        )
    return fq, pool_out


def _assert_fused_parity(
    got: torch.Tensor,
    ref: torch.Tensor,
    what: str,
    *,
    exact_tail: bool = False,
) -> None:
    # Absorbed 512-col latent differs from cuBLAS bmm_out only by fp32 accumulation order.
    assert_within_ulp(
        got[..., :KV_LORA_RANK],
        ref[..., :KV_LORA_RANK],
        element_ulp=2.0,
        rms_ulp=1.0,
    )
    if exact_tail:
        # Unrotated SSMax tail (apply_rope=False) and NoPE zero tail must be bit-exact.
        assert torch.equal(
            got[..., KV_LORA_RANK:].contiguous().view(torch.int16),
            ref[..., KV_LORA_RANK:].contiguous().view(torch.int16),
        ), f"{what}: tail bits diverged"
    else:
        # Rotated RoPE tail has no accumulation-order ambiguity (<= 1 bf16 ulp for FMA vs mul/add).
        assert_within_ulp(
            got[..., KV_LORA_RANK:],
            ref[..., KV_LORA_RANK:],
            element_ulp=1.0,
            rms_ulp=1.0,
        )
    cos = float(
        torch.nn.functional.cosine_similarity(
            got.float().reshape(1, -1), ref.float().reshape(1, -1)
        ).item()
    )
    assert cos >= 0.99999, f"{what}: cosine similarity {cos}"


def _fp8_wq_inputs_and_weights(
    tokens: int, n: int, k: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((tokens, k), dtype=torch.bfloat16, device="cuda", generator=g) * 0.5
    w_bf16 = torch.randn((n, k), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
    w_fp8, w_scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(w_bf16, True)
    return x.contiguous(), w_fp8, w_scale


@_requires_sm107
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    spec, seed = cell.spec, _seed(cell.why)
    q, k_b, positions, s, b, fq, rope_table = _build_gpu(spec, seed, pin_corners=True)
    certifying(op)
    q_before = q.clone()
    fq.view(torch.int16).fill_(POISON)
    out = op(q, k_b, positions, s, b, fq, spec["rope"], rope_table=rope_table)
    assert out.data_ptr() == fq.data_ptr()
    assert torch.equal(q.view(torch.int16), q_before.view(torch.int16)), (
        "sm107_tp4_postwq_absorb_rope must not mutate q"
    )
    ref = op.reference(q, k_b, positions, s, b, fq, spec["rope"], rope_table=rope_table)
    exact_tail = not spec.get("apply_rope", False)
    _assert_fused_parity(out, ref, f"{cell.why}: fused vs reference", exact_tail=exact_tail)


@_requires_sm107
def test_prewarm_to_cuda_graph_capture_zero_cache_misses() -> None:
    """``prewarm_postwq_fusion`` leaves zero Triton cache misses across %16==0 and %16!=0 M
    buckets during CUDA-graph capture with a 4096-row RoPE table."""
    device = torch.device("cuda", torch.cuda.current_device())
    kernel = _sm107_tp4_postwq_absorb_rope_kernel

    def _clear_cache() -> None:
        caches = getattr(kernel, "device_caches", None)
        if caches is not None:
            for entry in caches.values():
                entry[0].clear()
            return
        legacy = getattr(kernel, "cache", None)
        if legacy is None:
            pytest.skip("this Triton exposes neither JITFunction.device_caches nor .cache")
        legacy.clear()

    def _cache_size() -> int:
        caches = getattr(kernel, "device_caches", None)
        if caches is not None:
            return sum(len(entry[0]) for entry in caches.values())
        legacy = getattr(kernel, "cache", None)
        if legacy is None:
            pytest.skip("this Triton exposes neither JITFunction.device_caches nor .cache")
        return sum(
            len(entry[0]) if isinstance(entry, tuple) else len(entry) for entry in legacy.values()
        )

    # Clear variants compiled by earlier tests (e.g. test_certified_cells) so they cannot mask a
    # missing prewarm specialization.
    _clear_cache()
    assert _cache_size() == 0

    s = torch.ones((16,), dtype=torch.bfloat16, device=device)
    b = torch.ones((16,), dtype=torch.bfloat16, device=device)
    prewarm_postwq_fusion(16, device, max_num_tokens=MAX_TOKENS, s=s, b=b, use_pdl=False)
    torch.cuda.synchronize()

    before = _cache_size()
    assert before > 0

    table_len = 4096
    rope_table = torch.randn((table_len, ROPE_DIM), dtype=torch.float32, device=device).contiguous()
    kb_rope = torch.randn((16, ROPE_DIM, KV_LORA_RANK), dtype=torch.bfloat16, device=device) * 0.05
    kb_nope = torch.randn((16, HEAD_DIM, KV_LORA_RANK), dtype=torch.bfloat16, device=device) * 0.05

    # Capture one representative CUDA graph and verify zero cache growth across all buckets.
    q_cap = torch.randn((16, 16, HEAD_DIM), dtype=torch.bfloat16, device=device)
    fq_cap = torch.empty((16, 16, LAT_DIM), dtype=torch.bfloat16, device=device)
    pos_cap = torch.arange(16, dtype=torch.int32, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(q_cap, kb_rope, pos_cap, s, b, fq_cap, True, rope_table=rope_table, use_pdl=False)
    graph.replay()
    for m in (9, 12, 16, 17, 24, 32, 33, 48, 64):
        q = torch.randn((m, 16, HEAD_DIM), dtype=torch.bfloat16, device=device)
        fq = torch.empty((m, 16, LAT_DIM), dtype=torch.bfloat16, device=device)
        for pos_dtype in (torch.int32, torch.int64):
            pos = torch.arange(m, dtype=pos_dtype, device=device)
            for rope, kb, rt in ((True, kb_rope, rope_table), (False, kb_nope, None)):
                op(q, kb, pos, s, b, fq, rope, rope_table=rt, use_pdl=False)
    torch.cuda.synchronize()
    after = _cache_size()
    assert after == before, (
        f"CUDA-graph capture triggered Triton recompilation: cache grew {before} -> {after}"
    )


@_requires_sm107
@pytest.mark.parametrize("pos_dtype", (torch.int32, torch.int64))
def test_unrotated_tail_ssmax_5point_rounding_is_bit_exact(pos_dtype: torch.dtype) -> None:
    """With ``apply_rope=False`` (``rope=True, rope_table=None``), the 64-col tail must match
    ``ssmax_scaling_fused_q`` bit-for-bit across pinned ``(s, b)`` corners and 1M positions."""
    tokens = 16
    pos_list = [
        0,
        1,
        2,
        31,
        32,
        127,
        128,
        4095,
        4096,
        32767,
        32768,
        131071,
        262144,
        524287,
        LONG_MAX_SEQ_LEN - 2,
        LONG_MAX_SEQ_LEN - 1,
    ]
    spec = dict(
        s_range=(-0.08, 0.58),
        b_range=(0.9, 1.6),
        max_seq_len=LONG_MAX_SEQ_LEN,
        heads=16,
        tokens=tokens,
        rope=True,
        apply_rope=False,
    )
    q, k_b, positions, s, b, fq, _ = _build_gpu(
        spec,
        seed=5151 + int(pos_dtype == torch.int64),
        pos_dtype=pos_dtype,
        positions_override=pos_list,
        pin_corners=True,
    )
    q_ref = q.clone()
    ref_tail = torch.full((tokens, 16, ROPE_DIM), POISON, dtype=torch.int16, device="cuda").view(
        torch.bfloat16
    )
    ssmax_scaling_fused_q(q_ref, positions, s, b, q_ref, ref_tail, True)

    op(q, k_b, positions, s, b, fq, True, rope_table=None, use_pdl=False)
    torch.cuda.synchronize()
    assert torch.equal(
        fq[..., KV_LORA_RANK:].contiguous().view(torch.int16),
        ref_tail.contiguous().view(torch.int16),
    ), "unrotated SSMax tail diverged from ssmax_scaling_fused_q (5-point bf16 rounding mismatch)"


@_requires_sm107
@pytest.mark.parametrize("pos_dtype", (torch.int32, torch.int64))
def test_rope_1m_position_boundary_and_pinned_corners(pos_dtype: torch.dtype) -> None:
    """Verify RoPE absorption and rotation at ``pos = 1048575`` over a real 1048576-row table
    with pinned ``(s, b)`` corners against VR200's unfused path."""
    tokens = 16
    table_len = LONG_MAX_SEQ_LEN
    pos_list = [
        0,
        1,
        31,
        32,
        1023,
        4095,
        32767,
        65535,
        131071,
        262143,
        524287,
        786431,
        1000000,
        table_len - 3,
        table_len - 2,
        table_len - 1,
    ]
    spec = dict(
        s_range=(-0.08, 0.58),
        b_range=(0.9, 1.6),
        max_seq_len=table_len,
        heads=16,
        tokens=tokens,
        rope=True,
        apply_rope=False,
    )
    q, k_b, positions, s, b, fq, _ = _build_gpu(
        spec,
        seed=1048575 + int(pos_dtype == torch.int64),
        pos_dtype=pos_dtype,
        positions_override=pos_list,
        pin_corners=True,
    )
    # Build a full 1048576-row contiguous fp32 RoPE table (~256 MiB) matching production layout.
    inv_freq = torch.exp(-torch.arange(0, ROPE_DIM // 2, device="cuda", dtype=torch.float32) * 0.25)
    row_idx = torch.arange(table_len, device="cuda", dtype=torch.float32)
    angles = row_idx[:, None] * inv_freq[None, :]
    rope_table = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()
    assert rope_table.shape == (LONG_MAX_SEQ_LEN, ROPE_DIM)

    # Compare against op.reference and unfused ssmax_scaling_fused_q + bmm_out + RoPE rotation.
    q_work = q.clone()
    unfused_fq = torch.full((tokens, 16, LAT_DIM), POISON, dtype=torch.int16, device="cuda").view(
        torch.bfloat16
    )
    ssmax_scaling_fused_q(q_work, positions, s, b, q_work, unfused_fq[..., KV_LORA_RANK:], True)
    bmm_out(
        torch.transpose(q_work[..., :ROPE_DIM], 0, 1),
        k_b,
        torch.transpose(unfused_fq[..., :KV_LORA_RANK], 0, 1),
    )
    p_long = positions.long()
    tail = unfused_fq[..., KV_LORA_RANK:]
    pair = tail.float().reshape(tokens, 16, ROPE_DIM // 2, 2)
    cos = rope_table[p_long, : ROPE_DIM // 2][:, None, :]
    sin = rope_table[p_long, ROPE_DIM // 2 :][:, None, :]
    rot = torch.stack(
        [pair[..., 0] * cos - pair[..., 1] * sin, pair[..., 0] * sin + pair[..., 1] * cos], dim=-1
    )
    unfused_fq[..., KV_LORA_RANK:].copy_(rot.reshape(tail.shape).to(torch.bfloat16))

    op(q, k_b, positions, s, b, fq, True, rope_table=rope_table, use_pdl=False)
    torch.cuda.synchronize()
    _assert_fused_parity(fq, unfused_fq, f"1M RoPE pos=1048575 pos_dtype={pos_dtype}")
    ref = op.reference(q, k_b, positions, s, b, fq, True, rope_table=rope_table)
    _assert_fused_parity(fq, ref, f"1M RoPE vs reference pos_dtype={pos_dtype}")


@_requires_sm107
@pytest.mark.parametrize("tokens", (9, 16, 17, 32, 33, 64))
@pytest.mark.parametrize("pos_dtype", (torch.int32, torch.int64))
@pytest.mark.parametrize(
    "rope,owner,pool_row",
    [
        (True, True, 2),
        (False, True, 35),
        (False, False, 35),
    ],
)
@pytest.mark.parametrize("strided_kb", (False, True))
def test_matches_vr200_unfused_path_across_boundaries_and_ownership(
    tokens: int,
    pos_dtype: torch.dtype,
    rope: bool,
    owner: bool,
    pool_row: int,
    strided_kb: bool,
) -> None:
    """Compare fused post-Wq + owner ds_mla_rope_append(q=None) against VR200 unfused path at
    boundary positions (0, 1, 31, 32, last-valid), strided k_b, int32/int64 positions, NoPE/RoPE,
    and owned vs shared layers."""
    table_len = 2048
    tpb = 32
    pos_list = [0, 1, 31, 32, table_len - 1]
    while len(pos_list) < tokens:
        pos_list.append((len(pos_list) * 97) % table_len)
    spec = dict(
        s_range=(-0.08, 0.58),
        b_range=(0.9, 1.6),
        max_seq_len=table_len,
        heads=16,
        tokens=tokens,
        rope=rope,
        apply_rope=True,
    )
    seed = 700 + tokens * 13 + int(rope) * 3 + int(owner) * 5 + int(strided_kb)
    q, k_b, positions, s, b, fq, rope_table = _build_gpu(
        spec,
        seed,
        pos_dtype=pos_dtype,
        positions_override=pos_list,
        strided_kb=strided_kb,
        table_len=table_len,
        pin_corners=True,
    )
    assert rope_table is not None

    g = torch.Generator(device="cuda").manual_seed(seed + 1000)
    latent = (torch.randn((tokens, LAT_DIM), device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    req_idx = torch.arange(tokens, device="cuda", dtype=torch.int32)
    pages_per_req = table_len // tpb
    num_blocks = tokens + 8
    block_table = torch.zeros((tokens, pages_per_req), device="cuda", dtype=torch.int32)
    for t_i, p_val in enumerate(pos_list):
        block_table[t_i, p_val // tpb] = t_i
    pool_init = torch.randint(
        0, 256, (num_blocks, 36, tpb, TOKEN_BYTES), device="cuda", dtype=torch.uint8, generator=g
    )

    unfused_fq, unfused_pool = _unfused_vr200_path(
        q,
        k_b,
        positions,
        s,
        b,
        rope,
        rope_table=rope_table,
        owner=owner,
        latent=latent,
        req_idx=req_idx,
        block_table=block_table,
        pool=pool_init,
        pool_row=pool_row,
    )

    op(
        q,
        k_b,
        positions,
        s,
        b,
        fq,
        rope,
        rope_table=rope_table if rope else None,
        use_pdl=False,
    )
    # NoPE layers (including layer-35 sharers) must zero the 64-col tail even from POISON.
    if not rope:
        assert torch.count_nonzero(fq[..., KV_LORA_RANK:]) == 0
    _assert_fused_parity(
        fq, unfused_fq, f"tokens={tokens} rope={rope} owner={owner}", exact_tail=not rope
    )

    if owner:
        fused_pool = pool_init.clone()
        ds_mla_rope_append(
            latent, None, positions, rope_table, req_idx, block_table, fused_pool, pool_row, rope
        )
        assert unfused_pool is not None
        assert torch.equal(fused_pool, unfused_pool), (
            "owner latent pool bytes changed when passing q=None to ds_mla_rope_append"
        )


@_requires_sm107
@pytest.mark.parametrize("tokens", (9, 32, 64))
def test_sequential_rope_to_nope_sharer_buffer_reuse_has_zero_stale_tail(tokens: int) -> None:
    """Sequential RoPE owner -> NoPE sharer execution reusing a single ``fused_q`` scratch buffer
    leaves zero stale RoPE tail values after the NoPE layer."""
    spec_rope = dict(
        s_range=(-0.08, 0.58),
        b_range=(0.9, 1.6),
        max_seq_len=4096,
        heads=16,
        tokens=tokens,
        rope=True,
        apply_rope=True,
    )
    spec_nope = dict(spec_rope, rope=False, apply_rope=False)
    q_r, kb_r, pos, s_r, b_r, shared_fq, rope_table = _build_gpu(spec_rope, 3100 + tokens)
    q_n, kb_n, _, s_n, b_n, _, _ = _build_gpu(spec_nope, 4100 + tokens)

    # Layer A (RoPE owner) populates non-zero rotated tail into shared_fq[..., 512:576].
    op(q_r, kb_r, pos, s_r, b_r, shared_fq, True, rope_table=rope_table, use_pdl=False)
    assert torch.count_nonzero(shared_fq[..., KV_LORA_RANK:]) > 0

    # Layer B (NoPE sharer, e.g. layer 39 sharing layer 35 KV) reuses shared_fq in place.
    op(q_n, kb_n, pos, s_n, b_n, shared_fq, False, rope_table=None, use_pdl=False)
    torch.cuda.synchronize()
    assert torch.count_nonzero(shared_fq[..., KV_LORA_RANK:]) == 0, (
        "stale RoPE tail leaked into reused fused_q buffer on subsequent NoPE sharer layer"
    )
    ref_n = op.reference(q_n, kb_n, pos, s_n, b_n, shared_fq, False, rope_table=None)
    _assert_fused_parity(shared_fq, ref_n, f"RoPE->NoPE reuse M={tokens}", exact_tail=True)


@_requires_sm107
@pytest.mark.parametrize(
    "producer,tokens,rope,captured",
    [
        ("ml4_mx_gemv", 16, True, False),
        ("ml4_mx_gemv", 32, True, True),
        ("ml4_mx_gemv", 48, False, True),
        ("cute_dsl_fp8_block_scale_linear", 64, True, False),
        ("cute_dsl_fp8_block_scale_linear", 64, False, True),
    ],
    ids=[
        "gemv_m16_rope_eager",
        "gemv_m32_rope_graph",
        "gemv_m48_nope_graph",
        "mxfp8_m64_rope_eager",
        "mxfp8_m64_nope_graph",
    ],
)
def test_optional_pdl_paired_with_wq_producers_and_cuda_graph(
    producer: str, tokens: int, rope: bool, captured: bool
) -> None:
    """Optional PDL matches non-PDL bits when paired
    behind ``ml4_mx_gemv`` (M<=48), behind ``cute_dsl_fp8_block_scale_linear`` (M=49..64), on NoPE
    (K=128), and inside CUDA-graph capture."""
    n_wq, k_wq = 16 * HEAD_DIM, 6144
    x, w_fp8, w_scale = _fp8_wq_inputs_and_weights(
        tokens, n_wq, k_wq, seed=6000 + tokens + int(rope)
    )
    spec = dict(
        s_range=(-0.08, 0.58),
        b_range=(0.9, 1.6),
        max_seq_len=4096,
        heads=16,
        tokens=tokens,
        rope=rope,
        apply_rope=rope,
    )
    _, k_b, positions, s, b, fq_no_pdl, rope_table = _build_gpu(
        spec, seed=7000 + tokens + int(rope) + int(captured)
    )
    fq_pdl = fq_no_pdl.clone()

    if producer == "ml4_mx_gemv":
        precompile_ml4_gemv(w_fp8, w_scale, tokens, use_pdl=True)
        precompile_ml4_gemv(w_fp8, w_scale, tokens, use_pdl=False)

    def _run_pair(fq_out: torch.Tensor, use_pdl: bool) -> None:
        if producer == "ml4_mx_gemv":
            q_flat = ml4_mx_gemv(x, w_fp8, w_scale, use_pdl=use_pdl)
        else:
            q_flat = cute_dsl_fp8_block_scale_linear(x, w_fp8, w_scale)
        q3 = torch.reshape(q_flat, [tokens, 16, HEAD_DIM])
        op(q3, k_b, positions, s, b, fq_out, rope, rope_table=rope_table, use_pdl=use_pdl)

    del captured
    _run_pair(fq_no_pdl, use_pdl=False)
    _run_pair(fq_pdl, use_pdl=True)

    torch.cuda.synchronize()
    assert torch.equal(fq_pdl.view(torch.int16), fq_no_pdl.view(torch.int16))
    if not rope:
        assert torch.count_nonzero(fq_pdl[..., KV_LORA_RANK:]) == 0


@_requires_sm107
@pytest.mark.parametrize("pos_dtype", (torch.int32, torch.int64))
@pytest.mark.parametrize("rope", (True, False))
def test_dummy_and_out_of_range_positions_do_not_contaminate_live_rows(
    pos_dtype: torch.dtype, rope: bool
) -> None:
    """Padded/dummy rows with negative or out-of-range positions or NaNs never contaminate live
    rows, and table clamping avoids OOB reads inside the op itself."""
    table_len = 2048
    live_rows = 9
    total_rows = 17
    spec = dict(
        s_range=(-0.08, 0.58),
        b_range=(0.9, 1.6),
        max_seq_len=table_len,
        heads=16,
        tokens=total_rows,
        rope=rope,
        apply_rope=rope,
    )
    q, k_b, positions, s, b, fq, rope_table = _build_gpu(
        spec, 991, pos_dtype=pos_dtype, table_len=table_len
    )
    live_fq = torch.full((live_rows, 16, LAT_DIM), POISON, dtype=torch.int16, device="cuda").view(
        torch.bfloat16
    )
    op(q[:live_rows], k_b, positions[:live_rows], s, b, live_fq, rope, rope_table=rope_table)

    # Guarded control for negative and out-of-range positions on dummy tail rows.
    q[live_rows:] = float("nan")
    positions[live_rows] = -1
    positions[live_rows + 1] = -7
    positions[live_rows + 2 :] = table_len + 10000
    op(q, k_b, positions, s, b, fq, rope, rope_table=rope_table)
    torch.cuda.synchronize()
    assert torch.equal(fq[:live_rows].view(torch.int16), live_fq.view(torch.int16))

    # On finite q with negative/OOB positions, verify documented clamping behavior directly.
    q_finite = torch.ones((9, 16, HEAD_DIM), dtype=torch.bfloat16, device="cuda") * 0.25
    pos_oob = torch.tensor(
        [-5, -1, 0, 1, 31, 32, table_len - 1, table_len, table_len + 99],
        dtype=pos_dtype,
        device="cuda",
    )
    fq_oob = torch.full((9, 16, LAT_DIM), POISON, dtype=torch.int16, device="cuda").view(
        torch.bfloat16
    )
    op(q_finite, k_b, pos_oob, s, b, fq_oob, rope, rope_table=rope_table)
    ref_oob = op.reference(q_finite, k_b, pos_oob, s, b, fq_oob, rope, rope_table=rope_table)
    assert torch.isfinite(fq_oob).all()
    _assert_fused_parity(fq_oob, ref_oob, "clamped negative/OOB control", exact_tail=not rope)


@_requires_sm107
@pytest.mark.parametrize(
    "case",
    [
        "cpu_q",
        "cpu_kb",
        "cpu_rope_table",
        "tokens_le_8",
        "tokens_gt_64",
        "padded_m80",
        "unsupported_heads",
        "wrong_kb_k",
        "non_contiguous_positions",
        "bad_s_dtype",
        "bad_b_dtype",
        "non_unit_q_stride",
        "overlap_q",
        "overlap_kb",
        "overlap_pos",
        "overlap_s",
        "overlap_b",
        "overlap_rope_table",
        "bad_rope_table",
    ],
)
def test_guard_refuses(case: str) -> None:
    spec = dict(
        s_range=(-0.08, 0.58),
        b_range=(0.9, 1.6),
        max_seq_len=4096,
        heads=16,
        tokens=16,
        rope=True,
        apply_rope=True,
    )
    q, k_b, positions, s, b, fq, rope_table = _build_gpu(spec, 17)
    if case == "cpu_q":
        q = q.cpu()
    elif case == "cpu_kb":
        k_b = k_b.cpu()
    elif case == "cpu_rope_table":
        assert rope_table is not None
        rope_table = rope_table.cpu()
    elif case == "tokens_le_8":
        q = q[:8]
        positions = positions[:8]
        fq = fq[:8]
    elif case == "tokens_gt_64":
        q = torch.zeros((65, 16, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
        positions = torch.zeros((65,), dtype=torch.int32, device="cuda")
        fq = torch.zeros((65, 16, LAT_DIM), dtype=torch.bfloat16, device="cuda")
    elif case == "padded_m80":
        q = torch.zeros((80, 16, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
        positions = torch.zeros((80,), dtype=torch.int32, device="cuda")
        fq = torch.zeros((80, 16, LAT_DIM), dtype=torch.bfloat16, device="cuda")
    elif case == "unsupported_heads":
        q = torch.zeros((16, 8, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
        k_b = torch.zeros((8, ROPE_DIM, KV_LORA_RANK), dtype=torch.bfloat16, device="cuda")
        s = torch.zeros((8,), dtype=torch.bfloat16, device="cuda")
        b = torch.zeros((8,), dtype=torch.bfloat16, device="cuda")
        fq = torch.zeros((16, 8, LAT_DIM), dtype=torch.bfloat16, device="cuda")
    elif case == "wrong_kb_k":
        k_b = torch.zeros((16, HEAD_DIM, KV_LORA_RANK), dtype=torch.bfloat16, device="cuda")
    elif case == "non_contiguous_positions":
        positions = torch.zeros((32,), dtype=torch.int32, device="cuda")[::2]
    elif case == "bad_s_dtype":
        s = torch.zeros((16,), dtype=torch.int32, device="cuda")
    elif case == "bad_b_dtype":
        b = torch.zeros((16,), dtype=torch.int64, device="cuda")
    elif case == "non_unit_q_stride":
        q = torch.zeros((16, 16, HEAD_DIM, 2), dtype=torch.bfloat16, device="cuda")[..., 0]
    elif case == "overlap_q":
        q = fq[..., :HEAD_DIM]
    elif case == "overlap_kb":
        k_b = fq[0, :, :KV_LORA_RANK].unsqueeze(1).expand(16, ROPE_DIM, KV_LORA_RANK)
    elif case == "overlap_pos":
        positions = fq.view(torch.int32).reshape(-1)[:16]
    elif case == "overlap_s":
        s = fq[0, :, 0]
    elif case == "overlap_b":
        b = fq[0, :, 1]
    elif case == "overlap_rope_table":
        rope_table = fq.view(torch.float32).reshape(-1)[: 16 * ROPE_DIM].view(16, ROPE_DIM)
    elif case == "bad_rope_table":
        rope_table = torch.zeros((64, 32), dtype=torch.float32, device="cuda")
    with validating(op):
        with pytest.raises(ValueError, match="sm107_tp4_postwq_absorb_rope"):
            op(q, k_b, positions, s, b, fq, True, rope_table=rope_table)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wave-2 Track W2-C (QSA b=1..4 low-latency) unit, parity, and PDL CUDA-graph replay tests.

Covers all three W2-C subtasks (each default-OFF opt-in):
  1. Subtask C1: `one_rank_attn_decode_prologue(..., anchor_fp8=True)` bitwise parity against
     `qwen4_exp_attn_decode_prologue(..., anchor_fp8=True)`, unfused `anchor_fp8=False` +
     `index_anchors_to_fp8`, and `reference(..., anchor_fp8=True)` across M=1..4 (TEP8 & TEP4,
     rpr=1 & rpr=4, page boundaries, unmapped rows) + PDL CUDA-graph replay freshness.
  2. Subtask C2: `TRTLLM_QWEN4_EXP_QSA_INDEX_FAST=1` (`_qsa_index_scores_flat_fast_kernel`)
     bitwise parity (`max_diff == 0.0`) against default Triton flat kernel and FP64 reference
     across b=1..4, rpr in {1, 4}, stock & compact C1 index caches, odd/zero visible lengths,
     mixed-request groups, and chained C1 -> C2 PDL CUDA-graph replay.
  3. Subtask C3: `TRTLLM_QWEN4_EXP_QSA_GQA_FAST=1` (`_FastSplitKKernel` + `_FastMergeKernel`)
     strict ULP parity (`<= 4.0` element ULP, `<= 2.0` RMS ULP) against FP32 reference and
     baseline across M=1, 4, 8, 12, 16, heads_q in {3 (TEP8), 6 (TEP4)}, width in {2048, 2051},
     gated & ungated, holes, wide block table (> 4096), and topk -> GQA PDL CUDA-graph replay.
"""

from __future__ import annotations

import contextlib
import inspect
import os

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_index_scores_fp8 import (
    QSA_INDEX_FAST_ENV,
    index_anchors_to_fp8,
    qsa_index_fast_enabled,
    qsa_index_scores_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_paged_sparse_gqa_e4m3_decode import (  # noqa: E501
    QSA_GQA_FAST_ENV,
    qsa_gqa_fast_enabled,
    qsa_paged_sparse_gqa_e4m3_decode,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_topk_expand_decode import (
    qsa_topk_expand_decode,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qwen4_exp_attn_decode_prologue import (  # noqa: E501
    qwen4_exp_attn_decode_prologue as one_rank_prologue,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default.ops.attention.qwen4_exp_attn_decode_prologue__decode import (  # noqa: E501
    qwen4_exp_attn_decode_prologue as packed_prologue,
)

_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != archs.SM_103,
    reason="W2-C GPU tests require SM103 (GB300)",
)
_SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="qsa_paged_sparse_gqa_e4m3_decode is certified on SM103",
)
_BF16_ULP = 2**-7
DEV = "cuda"


@contextlib.contextmanager
def _temp_env(key: str, value: str | None):
    prev = os.environ.get(key)
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev


def _assert_bf16_ulp(
    out: torch.Tensor,
    ref: torch.Tensor,
    *,
    element_ulp: float = 4.0,
    rms_ulp: float = 2.0,
    near_zero_abs: float = 1e-4,
) -> None:
    assert out.shape == ref.shape and out.dtype == torch.bfloat16 and out.is_contiguous()
    assert not torch.isnan(out).any() and not torch.isinf(out).any()
    diff = (out.float() - ref.float()).abs()
    elem_scale = ref.float().abs().clamp(min=near_zero_abs)
    max_ulp = float((diff / (elem_scale * _BF16_ULP)).max().item())
    row_scale = ref.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    got_rms = float(
        (diff.pow(2).mean(dim=-1).sqrt() / (row_scale.squeeze(-1) * _BF16_ULP)).max().item()
    )
    assert max_ulp <= element_ulp and got_rms <= rms_ulp, (
        f"BF16 parity exceeded band: max_ulp={max_ulp:.2f} (<= {element_ulp}), "
        f"rms_ulp={got_rms:.2f} (<= {rms_ulp})"
    )


@pytest.mark.cpu_only
def test_assert_bf16_ulp_rejects_large_small_component_error() -> None:
    """Element-wise BF16 ULP rejects a 20x error on a small component even beside a 1.0 entry."""
    ref = torch.tensor([[1.0, 0.001]], dtype=torch.bfloat16)
    bad = torch.tensor([[1.0, 0.02]], dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="BF16 parity exceeded band"):
        _assert_bf16_ulp(bad, ref, element_ulp=4.0, rms_ulp=2.0)


# =============================================================================
# 1. CPU-only Default-OFF & Signature Contract Tests
# =============================================================================


@pytest.mark.cpu_only
def test_w2c_default_off_invariants(monkeypatch) -> None:
    for env_name in (QSA_INDEX_FAST_ENV, QSA_GQA_FAST_ENV):
        monkeypatch.delenv(env_name, raising=False)
    assert qsa_index_fast_enabled() is False
    assert qsa_gqa_fast_enabled() is False

    for env_name in (QSA_INDEX_FAST_ENV, QSA_GQA_FAST_ENV):
        monkeypatch.setenv(env_name, "0")
    assert qsa_index_fast_enabled() is False
    assert qsa_gqa_fast_enabled() is False

    monkeypatch.setenv(QSA_INDEX_FAST_ENV, "1")
    monkeypatch.setenv(QSA_GQA_FAST_ENV, "1")
    assert qsa_index_fast_enabled() is True
    assert qsa_gqa_fast_enabled() is True

    # C1 default-off signature check on one_rank_attn_decode_prologue
    sig_call = inspect.signature(one_rank_prologue.__call__)
    sig_ref = inspect.signature(one_rank_prologue.reference)
    assert sig_call.parameters["anchor_fp8"].default is False
    assert sig_ref.parameters["anchor_fp8"].default is False


@pytest.mark.cpu_only
def test_c1_is_valid_rejects_anchor_fp8_with_index_scores() -> None:
    proj = torch.zeros(1, 2816, dtype=torch.bfloat16)
    index_q = torch.zeros(1, 4, 128, dtype=torch.bfloat16)
    ids = torch.zeros(3, 1, dtype=torch.int32)
    coords = torch.zeros(1, 3, dtype=torch.int32)
    cos_sin = torch.zeros(16, 64, dtype=torch.float32)
    scores = torch.zeros(1, 32, dtype=torch.float32)
    with pytest.raises(AssertionError, match="anchor_fp8"):
        one_rank_prologue.is_valid(
            proj, index_q, ids, coords, cos_sin, index_scores=scores, anchor_fp8=True
        )


# =============================================================================
# 2. Subtask C1: one_rank_attn_decode_prologue(anchor_fp8=True)
# =============================================================================


def _make_c1_inputs(rows, rpr, hq, hk, pos_list, *, seed=2311, unmapped_idx=None):
    dim, ih, idim, rot, tpb, cr = 256, 4, 128, 64, 32, 4
    pages, width = 128, 16
    qkv_w = (hq + 2 * hk) * dim
    q_w = hq * dim
    idx_w = (ih + 2) * idim
    attn_in_w = qkv_w + q_w + idx_w
    index_col = qkv_w + q_w

    g = torch.Generator(device=DEV).manual_seed(seed)
    req_list = [r // rpr for r in range(rows)]
    if unmapped_idx is not None:
        req_list[unmapped_idx] = 999
    request = torch.tensor(req_list, dtype=torch.int32, device=DEV)
    logical = torch.tensor(pos_list, dtype=torch.int64, device=DEV)
    requests = (rows + rpr - 1) // rpr
    bt = torch.randperm(pages, generator=g, device=DEV).to(torch.int32)
    bt = bt[: requests * width].reshape(requests, width).contiguous()
    ids = torch.stack([logical, logical + 3, logical + 7]).to(torch.int32).contiguous()
    coords = ids.t().contiguous()
    angles = torch.rand(max(pos_list) + 32, rot // 2, generator=g, device=DEV) * 6.28
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=1).contiguous()
    weights = [
        (0.3 * torch.randn(n, generator=g, device=DEV)).to(torch.bfloat16)
        for n in (dim, dim, idim, idim)
    ]
    proj = (2.0 * torch.randn(rows, attn_in_w, generator=g, device=DEV)).to(torch.bfloat16)
    pool = torch.randn(pages, 2, hk, tpb, dim, generator=g, device=DEV).to(torch.float8_e4m3fn)
    index_cache = torch.randn(pages, tpb, 1, idim, generator=g, device=DEV).to(torch.bfloat16)
    position_cache = torch.randint(
        0, max(pos_list) + 1, (pages, tpb, 3), generator=g, device=DEV, dtype=torch.int32
    )
    return dict(
        proj=proj,
        ids=ids,
        coords=coords,
        cos_sin=cos_sin,
        weights=weights,
        pool=pool,
        index_cache=index_cache,
        position_cache=position_cache,
        request=request,
        logical=logical,
        bt=bt,
        tpb=tpb,
        cr=cr,
        hq=hq,
        hk=hk,
        dim=dim,
        ih=ih,
        idim=idim,
        index_col=index_col,
        rot=rot,
        eps=1e-6,
        mrope_s1=11,
        mrope_s2=11,
        qkv_w=qkv_w,
        rpr=rpr,
    )


@_GPU
@pytest.mark.parametrize(
    "hq, rpr, pos_list, unmapped",
    [
        (3, 4, [60, 61, 62, 63], None),
        (3, 4, [61, 62, 63, 64], None),
        (3, 4, [63, 64, 65, 66], None),
        (3, 4, [64, 65, 66, 67], None),
        (6, 4, [93, 94, 95, 96], None),
        (3, 1, [63], None),
        (3, 1, [62], None),
        (3, 1, [63, 95], None),
        (3, 1, [63, 95, 126], None),
        (3, 1, [63, 95, 127, 70], None),
        (6, 1, [63, 95, 126, 70], 2),
        (6, 1, [63, 95, 127, 70], 2),
    ],
)
def test_c1_anchor_fp8_bitwise_parity(hq: int, rpr: int, pos_list: list[int], unmapped):
    rows = len(pos_list)
    unmapped_anchor = unmapped is not None and (pos_list[unmapped] + 1) % 4 == 0
    d = _make_c1_inputs(
        rows, rpr, hq, 1, pos_list, seed=1100 + hq * 10 + rows, unmapped_idx=unmapped
    )

    with _temp_env("TRTLLM_ENABLE_PDL", "1"):
        # 1. one_rank_prologue(anchor_fp8=True)
        proj_1, pool_1 = d["proj"].clone(), d["pool"].clone()
        ic_1, pc_1 = d["index_cache"].clone(), d["position_cache"].clone()
        iq_1 = torch.empty(rows, d["ih"], d["idim"], dtype=torch.bfloat16, device=DEV)
        one_rank_prologue(
            proj_1,
            iq_1,
            d["ids"],
            d["coords"],
            d["cos_sin"],
            *d["weights"],
            pool_1[:, 0],
            pool_1[:, 1],
            ic_1,
            pc_1,
            d["request"],
            d["logical"],
            d["bt"],
            d["tpb"],
            d["cr"],
            num_heads_q=hq,
            num_heads_k=1,
            head_dim=d["dim"],
            index_heads=d["ih"],
            index_head_dim=d["idim"],
            index_q_col=d["index_col"],
            rotary_dim=d["rot"],
            eps=d["eps"],
            mrope_section1=d["mrope_s1"],
            mrope_section2=d["mrope_s2"],
            index_mrope_section1=0,
            index_mrope_section2=0,
            compress_mrope_section=None,
            rows_per_request=rpr,
            anchor_fp8=True,
        )

        # 2. packed_prologue(anchor_fp8=True): must match EVERY byte
        proj_2, pool_2 = d["proj"].clone(), d["pool"].clone()
        qkv_2 = torch.empty(rows, d["qkv_w"], dtype=torch.bfloat16, device=DEV)
        ic_2, pc_2 = d["index_cache"].clone(), d["position_cache"].clone()
        iq_2 = torch.empty(rows, d["ih"], d["idim"], dtype=torch.bfloat16, device=DEV)
        packed_prologue(
            proj_2,
            qkv_2,
            iq_2,
            d["ids"],
            d["coords"],
            d["cos_sin"],
            *d["weights"],
            pool_2[:, 0],
            pool_2[:, 1],
            ic_2,
            pc_2,
            d["request"],
            d["logical"],
            d["bt"],
            d["tpb"],
            d["cr"],
            hq,
            1,
            d["dim"],
            d["ih"],
            d["idim"],
            d["index_col"],
            d["rot"],
            d["eps"],
            d["mrope_s1"],
            d["mrope_s2"],
            rows_per_request=rpr,
            anchor_fp8=True,
        )

        # 3. Unfused baseline (anchor_fp8=False + index_anchors_to_fp8) on mapped rows
        if unmapped is None:
            proj_3, pool_3 = d["proj"].clone(), d["pool"].clone()
            ic_3, pc_3 = d["index_cache"].clone(), d["position_cache"].clone()
            iq_3 = torch.empty(rows, d["ih"], d["idim"], dtype=torch.bfloat16, device=DEV)
            one_rank_prologue(
                proj_3,
                iq_3,
                d["ids"],
                d["coords"],
                d["cos_sin"],
                *d["weights"],
                pool_3[:, 0],
                pool_3[:, 1],
                ic_3,
                pc_3,
                d["request"],
                d["logical"],
                d["bt"],
                d["tpb"],
                d["cr"],
                num_heads_q=hq,
                num_heads_k=1,
                head_dim=d["dim"],
                index_heads=d["ih"],
                index_head_dim=d["idim"],
                index_q_col=d["index_col"],
                rotary_dim=d["rot"],
                eps=d["eps"],
                mrope_section1=d["mrope_s1"],
                mrope_section2=d["mrope_s2"],
                index_mrope_section1=0,
                index_mrope_section2=0,
                compress_mrope_section=None,
                rows_per_request=rpr,
                anchor_fp8=False,
            )
            index_anchors_to_fp8(ic_3, d["bt"], d["request"], d["logical"], d["tpb"], d["cr"])

        # 4. Reference with anchor_fp8=True
        if not unmapped_anchor:
            proj_4, pool_4 = d["proj"].clone(), d["pool"].clone()
            ic_4, pc_4 = d["index_cache"].clone(), d["position_cache"].clone()
            iq_4 = torch.empty(rows, d["ih"], d["idim"], dtype=torch.bfloat16, device=DEV)
            one_rank_prologue.reference(
                proj_4,
                iq_4,
                d["ids"],
                d["coords"],
                d["cos_sin"],
                *d["weights"],
                pool_4[:, 0],
                pool_4[:, 1],
                ic_4,
                pc_4,
                d["request"],
                d["logical"],
                d["bt"],
                d["tpb"],
                d["cr"],
                num_heads_q=hq,
                num_heads_k=1,
                head_dim=d["dim"],
                index_heads=d["ih"],
                index_head_dim=d["idim"],
                index_q_col=d["index_col"],
                rotary_dim=d["rot"],
                eps=d["eps"],
                mrope_section1=d["mrope_s1"],
                mrope_section2=d["mrope_s2"],
                index_mrope_section1=0,
                index_mrope_section2=0,
                compress_mrope_section=None,
                rows_per_request=rpr,
                anchor_fp8=True,
            )
    torch.cuda.synchronize()

    assert torch.equal(pool_1.view(torch.uint8), pool_2.view(torch.uint8))
    assert torch.equal(ic_1.view(torch.uint8), ic_2.view(torch.uint8))
    assert torch.equal(pc_1, pc_2)
    assert torch.equal(iq_1.view(torch.uint8), iq_2.view(torch.uint8))
    assert torch.equal(
        proj_1[:, : (hq + 1) * d["dim"]].contiguous().view(torch.uint8),
        qkv_2[:, : (hq + 1) * d["dim"]].contiguous().view(torch.uint8),
    )

    if unmapped is None:
        assert torch.equal(pool_1.view(torch.uint8), pool_3.view(torch.uint8))
        assert torch.equal(pc_1, pc_3)
        assert torch.equal(iq_1.view(torch.uint8), iq_3.view(torch.uint8))
        assert torch.equal(proj_1.view(torch.uint8), proj_3.view(torch.uint8))
        ic1_8, ic3_8 = ic_1.view(torch.uint8), ic_3.view(torch.uint8)
        anchor_slots = set()
        for r_i, pos in zip(d["request"].tolist(), pos_list):
            if (pos + 1) % d["cr"] == 0:
                pg = int(d["bt"][r_i, pos // d["tpb"]])
                sl = pos % d["tpb"]
                anchor_slots.add((pg, sl))
                assert torch.equal(ic1_8[pg, sl, 0, :128], ic3_8[pg, sl, 0, :128])
        mask_non = torch.ones((ic_1.shape[0], ic_1.shape[1]), dtype=torch.bool, device=DEV)
        for pg, sl in anchor_slots:
            mask_non[pg, sl] = False
        assert torch.equal(ic1_8[mask_non], ic3_8[mask_non])

    if not unmapped_anchor:
        assert torch.equal(pool_1.view(torch.uint8), pool_4.view(torch.uint8))
        assert torch.equal(ic_1.view(torch.uint8), ic_4.view(torch.uint8))
        assert torch.equal(pc_1, pc_4)
        assert torch.equal(iq_1.view(torch.uint8), iq_4.view(torch.uint8))
        assert torch.equal(proj_1.view(torch.uint8), proj_4.view(torch.uint8))


# =============================================================================
# 3. Subtask C2: TRTLLM_QWEN4_EXP_QSA_INDEX_FAST=1
# =============================================================================


def _make_c2_case(
    req_lens: list[int], rpr: int, *, compact: bool, table: int = 4096, seed: int = 42
):
    tpb, cr, dim = 32, 4, 128
    g = torch.Generator(device=DEV).manual_seed(seed)
    n_req = len(req_lens)
    pages_each = [max(seq_len, 0) // tpb + 1 for seq_len in req_lens]
    pool_pages = sum(pages_each) + 4
    bt = torch.full((n_req, table), -1, dtype=torch.int32, device=DEV)
    ids = torch.randperm(pool_pages, generator=g, device=DEV).to(torch.int32)
    cur = 0
    for r, npg in enumerate(pages_each):
        bt[r, :npg] = ids[cur : cur + npg]
        cur += npg
    pos_parts, req_parts = [], []
    for r, seq_len in enumerate(req_lens):
        start = max(seq_len - rpr, 0)
        pos_parts.append(torch.arange(start, start + rpr, device=DEV, dtype=torch.int64))
        req_parts.append(torch.full((rpr,), r, device=DEV, dtype=torch.int32))
    pos = torch.cat(pos_parts)
    req = torch.cat(req_parts)
    rows = pos.numel()
    if compact:
        ic = (
            torch.randn(
                (pool_pages, tpb // cr, 1, dim), generator=g, device=DEV, dtype=torch.float16
            )
            .to(torch.float8_e4m3fn)
            .contiguous()
        )
    else:
        raw = torch.randn((pool_pages, tpb, 2, dim), generator=g, device=DEV, dtype=torch.bfloat16)
        ic = raw[:, :, :1]
        every = torch.cat(
            [
                torch.arange(cr - 1, max(seq_len, rpr), cr, device=DEV, dtype=torch.int64)
                for seq_len in req_lens
                if max(seq_len, rpr) >= cr
            ]
        )
        owners = torch.cat(
            [
                torch.full((max(seq_len, rpr) // cr,), r, device=DEV, dtype=torch.int32)
                for r, seq_len in enumerate(req_lens)
                if max(seq_len, rpr) >= cr
            ]
        )
        if every.numel() > 0:
            index_anchors_to_fp8(ic, bt, owners, every, tpb, cr)
    scratch = torch.randn((rows, 6, dim), generator=g, device=DEV, dtype=torch.bfloat16)
    q = scratch[:, :4]
    return q, ic, bt, pos, req, tpb, cr


@_GPU
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("rpr", [4, 1])
@pytest.mark.parametrize("req_lens", [[110003], [32003, 110007], [2, 19, 32005, 110001]])
@pytest.mark.parametrize("early", [True, False])
def test_c2_index_fast_bitwise_parity(
    compact: bool, rpr: int, req_lens: list[int], early: bool, monkeypatch
):
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (
        qsa_index_scores_fp8 as idx_mod,
    )

    fast_hits = 0
    orig_fast = idx_mod._qsa_index_scores_flat_fast_kernel

    class _SpyKernel:
        def __getitem__(self, grid):
            nonlocal fast_hits
            fast_hits += 1
            return orig_fast[grid]

    monkeypatch.setattr(idx_mod, "_qsa_index_scores_flat_fast_kernel", _SpyKernel())
    q, ic, bt, pos, req, tpb, cr = _make_c2_case(
        req_lens,
        rpr,
        compact=compact,
        table=4096,
        seed=500 + len(req_lens) * 17 + rpr + int(compact),
    )
    max_blocks = bt.shape[1] * tpb // cr
    with _temp_env("TRTLLM_ENABLE_PDL", "1"):
        with _temp_env(QSA_INDEX_FAST_ENV, "0"):
            ref = qsa_index_scores_fp8(q, ic, bt, pos, req, tpb, cr, True, False, rpr, early=early)
        assert fast_hits == 0
        with _temp_env(QSA_INDEX_FAST_ENV, "1"):
            got = qsa_index_scores_fp8(q, ic, bt, pos, req, tpb, cr, True, False, rpr, early=early)
        assert fast_hits == 1
    torch.cuda.synchronize()
    for r in range(q.shape[0]):
        vis = min(max((int(pos[r]) + 1) // cr, 0), max_blocks)
        if vis == 0:
            continue
        assert torch.equal(got[r, :vis].view(torch.int32), ref[r, :vis].view(torch.int32)), (
            f"C2 mismatch compact={compact} rpr={rpr} lens={req_lens} early={early} row={r}"
        )


@_GPU
def test_c2_index_fast_mixed_request_group_and_fp64_reference():
    q, ic, bt, pos, _, tpb, cr = _make_c2_case([1029, 2053], 4, compact=False, table=128, seed=909)
    q4 = q[:4].contiguous()
    pos4 = torch.tensor([1025, 2050, 1027, 2051], dtype=torch.int64, device=DEV)
    req4 = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=DEV)
    with _temp_env("TRTLLM_ENABLE_PDL", "1"):
        with _temp_env(QSA_INDEX_FAST_ENV, "0"):
            ref_triton = qsa_index_scores_fp8(
                q4, ic, bt, pos4, req4, tpb, cr, True, False, 4, early=True
            )
        ref_fp64 = qsa_index_scores_fp8.reference(
            q4, ic, bt, pos4, req4, tpb, cr, True, False, 4, early=True
        )
        with _temp_env(QSA_INDEX_FAST_ENV, "1"):
            got = qsa_index_scores_fp8(q4, ic, bt, pos4, req4, tpb, cr, True, False, 4, early=True)
    torch.cuda.synchronize()
    for r in range(4):
        vis = (int(pos4[r]) + 1) // cr
        assert torch.equal(got[r, :vis].view(torch.int32), ref_triton[r, :vis].view(torch.int32))
        torch.testing.assert_close(got[r, :vis].double(), ref_fp64[r, :vis], rtol=1e-5, atol=1e-5)


@_GPU
def test_c1_c2_chained_pdl_graph_replay_freshness():
    """Rewrite `proj` inside a CUDA graph right before C1 (`anchor_fp8=True`) -> C2 (`QSA_INDEX_FAST=1`)
    under `TRTLLM_ENABLE_PDL=1`: verifies zero stale reads of either `index_q` or the freshly written
    FP8 anchor across 3 graph replays."""
    d = _make_c1_inputs(4, 4, 3, 1, [60, 61, 62, 63], seed=707)
    src_proj = d["proj"].clone()
    work_proj = d["proj"].clone()
    pool = d["pool"].clone()
    ic = d["index_cache"].clone()
    pc = d["position_cache"].clone()
    iq = torch.empty(4, d["ih"], d["idim"], dtype=torch.bfloat16, device=DEV)

    def chain(p_in, p_work, pl, idx_c, pos_c, idx_q):
        p_work.copy_(p_in * 1.0)
        one_rank_prologue(
            p_work,
            idx_q,
            d["ids"],
            d["coords"],
            d["cos_sin"],
            *d["weights"],
            pl[:, 0],
            pl[:, 1],
            idx_c,
            pos_c,
            d["request"],
            d["logical"],
            d["bt"],
            d["tpb"],
            d["cr"],
            num_heads_q=3,
            num_heads_k=1,
            head_dim=d["dim"],
            index_heads=d["ih"],
            index_head_dim=d["idim"],
            index_q_col=d["index_col"],
            rotary_dim=d["rot"],
            eps=d["eps"],
            mrope_section1=d["mrope_s1"],
            mrope_section2=d["mrope_s2"],
            index_mrope_section1=0,
            index_mrope_section2=0,
            compress_mrope_section=None,
            rows_per_request=4,
            anchor_fp8=True,
        )
        return qsa_index_scores_fp8(
            idx_q,
            idx_c,
            d["bt"],
            d["logical"],
            d["request"],
            d["tpb"],
            d["cr"],
            True,
            False,
            4,
            early=True,
        )

    with _temp_env("TRTLLM_ENABLE_PDL", "1"), _temp_env(QSA_INDEX_FAST_ENV, "1"):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            chain(src_proj, work_proj, pool, ic, pc, iq)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = chain(src_proj, work_proj, pool, ic, pc, iq)
        for trial in range(3):
            src_proj.copy_((2.0 * torch.randn(src_proj.shape, device=DEV)).to(torch.bfloat16))
            pool_e, ic_e, pc_e = pool.clone(), ic.clone(), pc.clone()
            wp_e = work_proj.clone()
            iq_e = torch.empty_like(iq)
            graph.replay()
            torch.cuda.synchronize()
            eager = chain(src_proj, wp_e, pool_e, ic_e, pc_e, iq_e)
            torch.cuda.synchronize()
            for r in range(4):
                vis = (int(d["logical"][r]) + 1) // d["cr"]
                assert torch.equal(
                    captured[r, :vis].view(torch.int32), eager[r, :vis].view(torch.int32)
                ), f"C1->C2 replay {trial} row {r} mismatch"


# =============================================================================
# 4. Subtask C3: TRTLLM_QWEN4_EXP_QSA_GQA_FAST=1
# =============================================================================


def _make_c3_case(
    rows: int,
    heads_q: int,
    *,
    width: int = 2051,
    gated: bool = True,
    holes: bool = False,
    bt_width: int = 4096,
    seed: int = 42,
):
    tpb, kv_heads, dim = 32, 1, 256
    rpr = 4 if rows >= 4 else 1
    num_req = (rows + rpr - 1) // rpr
    pages_per_req = 128
    num_pages = max(pages_per_req * num_req + 16, 256)
    g = torch.Generator(device=DEV).manual_seed(seed)
    req = torch.tensor([i // rpr for i in range(rows)], dtype=torch.int32, device=DEV)
    bt = torch.full((num_req, bt_width), -1, dtype=torch.int32, device=DEV)
    perm = torch.randperm(num_pages, generator=g, device=DEV, dtype=torch.int32)
    for r in range(num_req):
        bt[r, :pages_per_req] = perm[r * pages_per_req : (r + 1) * pages_per_req]
    sel = torch.empty((rows, width), dtype=torch.int32, device=DEV)
    for r in range(num_req):
        base_sel = torch.randperm(pages_per_req * tpb, generator=g, device=DEV, dtype=torch.int32)[
            :width
        ]
        for t in range(rpr):
            row = r * rpr + t
            if row < rows:
                s_row = base_sel.clone()
                if holes:
                    s_row[1::2] = -1
                sel[row] = s_row
    fused_heads = heads_q * 2 + 4
    fused = torch.randn((rows, fused_heads * dim), generator=g, device=DEV).to(torch.bfloat16)
    q = fused.view(rows, fused_heads, dim)[:, :heads_q]
    gate = fused[:, heads_q * dim : 2 * heads_q * dim] if gated else None
    pool = torch.randn((num_pages, 2, kv_heads, tpb, dim), generator=g, device=DEV).to(
        torch.float8_e4m3fn
    )
    return q, pool[:, 0], pool[:, 1], bt, sel, req, tpb, dim**-0.5, gate


@_SM103
@pytest.mark.parametrize("heads_q", [3, 6])
@pytest.mark.parametrize("rows", [1, 4, 8, 12, 16])
@pytest.mark.parametrize("width", [2048, 2051])
def test_c3_gqa_fast_ulp_parity(heads_q: int, rows: int, width: int, monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (
        qsa_paged_sparse_gqa_e4m3_decode as gqa_mod,
    )

    fast_hits = 0
    orig_fast_splitk = gqa_mod._compiled_fast_splitk

    def _spy_fast_splitk(*a, **kw):
        nonlocal fast_hits
        fast_hits += 1
        return orig_fast_splitk(*a, **kw)

    monkeypatch.setattr(gqa_mod, "_compiled_fast_splitk", _spy_fast_splitk)
    args = _make_c3_case(
        rows, heads_q, width=width, gated=True, holes=False, seed=800 + rows * 13 + heads_q
    )
    ref = qsa_paged_sparse_gqa_e4m3_decode.reference(*args)
    with _temp_env("TRTLLM_ENABLE_PDL", "1"):
        with _temp_env(QSA_GQA_FAST_ENV, "0"):
            base = qsa_paged_sparse_gqa_e4m3_decode(*args)
        assert fast_hits == 0
        with _temp_env(QSA_GQA_FAST_ENV, "1"):
            got = qsa_paged_sparse_gqa_e4m3_decode(*args)
        assert fast_hits == 1
    torch.cuda.synchronize()
    _assert_bf16_ulp(got, ref, element_ulp=4.0, rms_ulp=2.0)
    _assert_bf16_ulp(got, base, element_ulp=4.0, rms_ulp=2.0)


@_SM103
@pytest.mark.parametrize(
    "gated, holes, bt_width",
    [
        (False, False, 4096),
        (True, True, 4096),
        (True, False, 8192),  # bt_width > _FAST_BT_STAGE fallback
    ],
)
def test_c3_gqa_fast_edge_cases(gated: bool, holes: bool, bt_width: int):
    for heads_q, rows in ((3, 4), (6, 16)):
        args = _make_c3_case(
            rows,
            heads_q,
            width=2051,
            gated=gated,
            holes=holes,
            bt_width=bt_width,
            seed=950 + rows + heads_q + int(gated) + int(holes),
        )
        ref = qsa_paged_sparse_gqa_e4m3_decode.reference(*args)
        with _temp_env("TRTLLM_ENABLE_PDL", "1"), _temp_env(QSA_GQA_FAST_ENV, "1"):
            got = qsa_paged_sparse_gqa_e4m3_decode(*args)
        torch.cuda.synchronize()
        _assert_bf16_ulp(got, ref, element_ulp=4.0, rms_ulp=2.0)


@_SM103
def test_c3_gqa_fast_pdl_graph_replay_reads_selection_after_wait():
    """Chained `qsa_topk_expand_decode` -> `qsa_paged_sparse_gqa_e4m3_decode` under CUDA-graph
    replay with `TRTLLM_ENABLE_PDL=1` and `TRTLLM_QWEN4_EXP_QSA_GQA_FAST=1`."""
    args = _make_c3_case(4, 3, width=2051, gated=True, seed=321)
    q, k, v, bt, _, req, tpb, sc, gate = args
    pos = torch.tensor([3900, 3901, 3902, 3903], dtype=torch.int64, device=DEV)
    ends = ((pos + 1) // 4).to(torch.int32)
    seqlen = (pos + 1).to(torch.int32)
    scores = torch.rand(4, 1024, device=DEV)
    topk = torch.empty(4, 512, dtype=torch.int32, device=DEV)

    def step():
        sel = qsa_topk_expand_decode(scores, ends, pos, seqlen, topk, 4, 2048)
        return qsa_paged_sparse_gqa_e4m3_decode(q, k, v, bt, sel, req, tpb, sc, gate)

    with _temp_env("TRTLLM_ENABLE_PDL", "1"), _temp_env(QSA_GQA_FAST_ENV, "1"):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = step()
        for trial in range(3):
            scores.copy_(torch.rand(scores.shape, device=DEV))
            graph.replay()
            torch.cuda.synchronize()
            eager = step()
            torch.cuda.synchronize()
            assert torch.equal(captured, eager), f"C3 PDL replay {trial} mismatch"

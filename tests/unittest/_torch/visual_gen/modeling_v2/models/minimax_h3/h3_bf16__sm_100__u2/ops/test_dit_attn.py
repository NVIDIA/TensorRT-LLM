# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.kernels import (
    dit_attn_online_sfu_cute as sfu_k,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops import (
    dit_attn,
    dit_attn_online_sfu,
)
from tensorrt_llm._utils import get_sm_version


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


def _make_qk_max(qt: torch.Tensor, kt: torch.Tensor) -> torch.Tensor:
    q_sq = qt.float().pow(2).sum(dim=-1).amax(dim=(0, 1))
    k_sq = kt.float().pow(2).sum(dim=-1).amax(dim=(0, 1))
    pair = torch.stack((q_sq, k_sq), dim=0)
    return torch.stack((pair, pair), dim=0).contiguous()


@pytest.mark.cpu_only
def test_u2_dit_attn_contracts_and_reference() -> None:
    q = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    assert dit_attn.h3_dit_attn_cute.can_use(q, k, v, enabled=False) is False
    assert dit_attn.h3_dit_attn_cute.can_use(q, k, v, causal=True) is False
    with pytest.raises(AssertionError):
        dit_attn_online_sfu.h3_dit_attn_online_sfu.is_valid(q, k, v)
    with pytest.raises(AssertionError):
        dit_attn_online_sfu.h3_dit_attn_hybrid_poly_sfu.is_valid(q, k, v)
    ref_da = dit_attn.h3_dit_attn_cute.reference(q, k, v, valid_seq_len=12)
    ref_sfu = dit_attn_online_sfu.h3_dit_attn_online_sfu.reference(q, k, v, valid_seq_len=12)
    torch.testing.assert_close(ref_da, ref_sfu, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", dit_attn.h3_dit_attn_cute.CELLS, ids=lambda c: c.why)
def test_u2_dit_attn_cute_cells_cuda(cell) -> None:
    torch.manual_seed(1)
    dev = torch.device("cuda")
    tokens, pad, heads, dim = (
        cell.spec["tokens"],
        cell.spec["pad"],
        cell.spec["heads"],
        cell.spec["dim"],
    )
    seq = tokens + pad
    q = torch.randn(1, seq, heads, dim, device=dev, dtype=torch.bfloat16) * 0.25
    k = torch.randn(1, seq, heads, dim, device=dev, dtype=torch.bfloat16) * 0.25
    v = torch.randn(1, seq, heads, dim, device=dev, dtype=torch.bfloat16) * 0.25
    valid_seq_len = tokens if pad > 0 else None
    dit_attn.h3_dit_attn_cute.is_valid(q, k, v, valid_seq_len=valid_seq_len)
    out = dit_attn.h3_dit_attn_cute(q, k, v, valid_seq_len=valid_seq_len)
    ref = dit_attn.h3_dit_attn_cute.reference(q, k, v, valid_seq_len=valid_seq_len)
    torch.testing.assert_close(out[:, :tokens], ref[:, :tokens], atol=2.5e-2, rtol=2.5e-2)


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize(
    "cell", dit_attn_online_sfu.h3_dit_attn_online_sfu.CELLS, ids=lambda c: c.why
)
def test_u2_dit_attn_online_sfu_cells_cuda(cell) -> None:
    torch.manual_seed(2)
    dev = torch.device("cuda")
    tokens, pad, heads, dim = (
        cell.spec["tokens"],
        cell.spec["pad"],
        cell.spec["heads"],
        cell.spec["dim"],
    )
    seq = tokens + pad
    q = torch.randn(1, seq, heads, dim, device=dev, dtype=torch.bfloat16) * 0.25
    k = torch.randn(1, seq, heads, dim, device=dev, dtype=torch.bfloat16) * 0.25
    v = torch.randn(1, seq, heads, dim, device=dev, dtype=torch.bfloat16) * 0.25
    valid_seq_len = tokens if pad > 0 else None
    sfu_k._compiled_sfu.clear()
    dit_attn_online_sfu.h3_dit_attn_online_sfu.is_valid(q, k, v, valid_seq_len=valid_seq_len)
    out = dit_attn_online_sfu.h3_dit_attn_online_sfu(q, k, v, valid_seq_len=valid_seq_len)
    assert len(sfu_k._compiled_sfu) > 0
    ref = dit_attn_online_sfu.h3_dit_attn_online_sfu.reference(q, k, v, valid_seq_len=valid_seq_len)
    torch.testing.assert_close(out[:, :tokens], ref[:, :tokens], atol=2.5e-2, rtol=2.5e-2)


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize(
    "cell", dit_attn_online_sfu.h3_dit_attn_hybrid_poly_sfu.CELLS, ids=lambda c: c.why
)
def test_u2_dit_attn_hybrid_poly_sfu_cells_cuda(cell) -> None:
    torch.manual_seed(3)
    dev = torch.device("cuda")
    tokens, pad, heads, dim = (
        cell.spec["tokens"],
        cell.spec["pad"],
        cell.spec["heads"],
        cell.spec["dim"],
    )
    seq = tokens + pad
    q = torch.randn(1, seq, heads, dim, device=dev, dtype=torch.bfloat16) * 0.25
    k = torch.randn(1, seq, heads, dim, device=dev, dtype=torch.bfloat16) * 0.25
    v = torch.randn(1, seq, heads, dim, device=dev, dtype=torch.bfloat16) * 0.25
    valid_seq_len = tokens if pad > 0 else None

    sfu_k._compiled_hybrid.clear()
    qk_max_norm = _make_qk_max(q, k)
    dit_attn_online_sfu.h3_dit_attn_hybrid_poly_sfu.is_valid(
        q, k, v, valid_seq_len=valid_seq_len, precomputed_qk_max=qk_max_norm
    )
    out = dit_attn_online_sfu.h3_dit_attn_hybrid_poly_sfu(
        q, k, v, valid_seq_len=valid_seq_len, precomputed_qk_max=qk_max_norm
    )
    assert len(sfu_k._compiled_hybrid) > 0
    ref = dit_attn_online_sfu.h3_dit_attn_hybrid_poly_sfu.reference(
        q, k, v, valid_seq_len=valid_seq_len
    )
    torch.testing.assert_close(out[:, :tokens], ref[:, :tokens], atol=2.5e-2, rtol=2.5e-2)

    qh, kh = q.clone(), k.clone()
    qh[:, :, 0, :] *= 40.0
    kh[:, :, 0, :] *= 40.0
    qk_max_ext = _make_qk_max(qh, kh)
    out_ext = dit_attn_online_sfu.h3_dit_attn_hybrid_poly_sfu(
        qh, kh, v, valid_seq_len=valid_seq_len, precomputed_qk_max=qk_max_ext
    )
    ref_ext = dit_attn_online_sfu.h3_dit_attn_hybrid_poly_sfu.reference(
        qh, kh, v, valid_seq_len=valid_seq_len
    )
    torch.testing.assert_close(out_ext[:, :tokens], ref_ext[:, :tokens], atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
def test_u2_dit_attn_cute_multi_wave_pass2_retry_cuda() -> None:
    torch.manual_seed(11)
    dev = torch.device("cuda")
    # 28 heads * (4096 / 256) = 448 tile clusters > SM/2 clusters on SM100, forcing Pass-2 loops.
    q = torch.randn(1, 4096, 28, 128, device=dev, dtype=torch.bfloat16) * 20.0
    k = torch.randn(1, 4096, 28, 128, device=dev, dtype=torch.bfloat16) * 20.0
    v = torch.randn(1, 4096, 28, 128, device=dev, dtype=torch.bfloat16)
    dit_attn.h3_dit_attn_cute.is_valid(q, k, v)
    out = dit_attn.h3_dit_attn_cute(q, k, v)
    assert torch.isfinite(out).all()
    ref = dit_attn.h3_dit_attn_cute.reference(q, k, v)
    assert ((out.float() - ref.float()).norm() / ref.float().norm()).item() < 2e-2

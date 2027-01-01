# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tep16 `csa2_qb_swa_store`: a Reuse layer's Q-B (q_norm folded in) and its SWA cache write in one launch."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # _v41_util
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))  # _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_107__tep16_moe_tp4_ep4.kernels.qb_swa_store_verify import (  # noqa: E402,E501
    ROWS as VERIFY_ROWS,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_107__tep16_moe_tp4_ep4.ops.attention.csa2_qb_swa_store import (  # noqa: E402,E501
    csa2_qb_swa_store,
    csa2_qb_swa_store_takes,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (  # noqa: E402
    _lowm_fits,
    csa2_mxfp8_linear,
    mxfp8_swizzled_scales,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (  # noqa: E402
    csa2_unpack_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (  # noqa: E402
    csa2_store_rows,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="sm_107 (VR200)",
)

N, K, EPS, POSITIONS, POOL_ROWS = 4096, 1280, 1e-6, 4096, 1024


def _decode_graph():
    from tensorrt_llm._torch.modules.linear import flashinfer_mxfp8_decode_graph_capture

    return flashinfer_mxfp8_decode_graph_capture()


def _inputs(m, gen, skip=()):
    x = torch.randn(m, K, generator=gen, device=DEV).bfloat16()
    w = torch.randn(N, K, generator=gen, device=DEV).to(torch.float8_e4m3fn)
    s = torch.randint(118, 124, (N, K // 32), generator=gen, device=DEV, dtype=torch.int32).to(
        torch.uint8
    )
    q_norm = (1 + 0.1 * torch.randn(K, generator=gen, device=DEV)).bfloat16()
    kv = (3 * torch.randn(m, 512, generator=gen, device=DEV)).bfloat16()
    kv_norm = (1 + 0.1 * torch.randn(512, generator=gen, device=DEV)).bfloat16()
    pool = torch.randint(0, 256, (POOL_ROWS, 528), generator=gen, device=DEV, dtype=torch.int32).to(
        torch.uint8
    )
    slots = torch.randperm(POOL_ROWS, generator=gen, device=DEV)[:m].to(torch.int64)
    for r in skip:
        slots[r] = -1
    pos = torch.randint(0, POSITIONS, (m,), generator=gen, device=DEV, dtype=torch.int32)
    ang = torch.rand(POSITIONS, 32, generator=gen, device=DEV) * 6.28
    cos_sin = torch.cat([ang.cos(), ang.sin()], dim=-1).contiguous()  # the engine's [P, 64] layout
    alpha = torch.ones(1, dtype=torch.float32, device=DEV)
    return [
        x,
        w,
        s,
        mxfp8_swizzled_scales(s),
        alpha,
        (q_norm, EPS),
        pool,
        slots,
        kv,
        kv_norm,
        EPS,
        pos,
        cos_sin,
    ]


def _two_entries(args):
    """The two launches (the Q-B, then the cache write) on a copy of the pool."""
    x, w, s, s_sw, alpha, rms, pool, slots, kv, kv_norm, eps, pos, cos_sin = args
    pool = pool.clone()
    q = csa2_mxfp8_linear(x, w, s, s_sw, alpha, 0, None, rms)
    csa2_store_rows((pool, slots, kv, (kv_norm, eps), (pos, cos_sin, 64)), None, None, None)
    return q, pool


def _fused(args):
    args = list(args)
    args[6] = args[6].clone()
    q = csa2_qb_swa_store(*args)
    return q, args[6]


@pytest.mark.parametrize(
    "cell", csa2_qb_swa_store.CELLS, ids=[c.why[:44] for c in csa2_qb_swa_store.CELLS]
)
def test_qb_swa_store_cells(cell, certifying):  # noqa: F811
    certifying(csa2_qb_swa_store)
    m = cell.spec["m"]
    args = _inputs(m, gen_for(cell), cell.spec.get("skip", ()))
    with _decode_graph():
        # one launch wherever the target's Q-B takes the low-M kernel (its row rule); past it, the two entries
        assert csa2_qb_swa_store_takes(m, args[1], args[8], args[6]) == _lowm_fits(m, N, K, args[1])
        q, pool = _fused(args)
        q0, pool0 = _two_entries(args)
    assert torch.equal(pool, pool0)
    if m in VERIFY_ROWS:
        # its Q-B sums in another FP32 order
        assert_within_ulp(q, q0, element_ulp=2, rms_ulp=1)
    else:  # bitwise: the two entries' bits
        assert torch.equal(q, q0)
    # the entry's own reference (the two entries' references), within their bands
    ref_args = list(args)
    ref_args[6] = args[6].clone()
    q_ref = csa2_qb_swa_store.reference(*ref_args)
    err = (q.float() - q_ref.float()).abs()
    if _lowm_fits(
        m, N, K, args[1]
    ):  # (past the low-M rows the Q-B quantizes its activation: the entry's 3% RMS band)
        assert (err <= q_ref.float().abs() * 2**-6 + 1e-2).all()
    else:
        assert (err.square().mean() / q_ref.float().square().mean()).sqrt() < 0.03
    written = args[7] >= 0
    got = csa2_unpack_rows(pool[args[7][written]], "swa", torch.float32)
    want = csa2_unpack_rows(ref_args[6][args[7][written]], "swa", torch.float32)
    assert ((got - want).abs() <= want.abs() * 2**-3 + 1e-6).all()
    untouched = torch.ones(POOL_ROWS, dtype=torch.bool, device=DEV)
    untouched[args[7][written]] = False
    assert torch.equal(pool[untouched], args[6][untouched])

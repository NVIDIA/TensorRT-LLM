# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MLA context path: ``mla_context_append`` over its cells bit for bit against its reference (the whole pool,
so stray writes show, and K), and ``mla_context_fmha`` over its cells against the fp32 causal reference.

The peaked cells force the online-softmax rescale: Q / K nope are U(-2, 2) and every key carries a k_pe ramp along
the sequence that every query sees through constant q rope columns, so the row maximum grows on almost every KV tile.
The FMHA constructor rejects a ``q_stage`` tuning other than 2.
"""

import cutlass
import pytest
import torch
from _mla_dep16_inputs import (
    DV,
    LAT,
    NOPE,
    QKV_A,
    QLORA,
    SCALE,
    D,
    H,
    bits,
    driven_here,
    generator,
    paged_cache,
)

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kernels.k3r_mla_ctx import (
    k3_context_fmha_helpers as fmha_helpers,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.kernels.mla.context_fmha.fmha import (  # noqa: E501
    BlackwellFusedMultiHeadAttentionForward,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.mla.mla_context_append import (  # noqa: E501
    mla_context_append,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.mla.mla_context_fmha import (  # noqa: E501
    mla_context_fmha,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402

pytestmark = pytest.mark.skipif(not driven_here(mla_context_fmha), reason="mla_context_fmha.ARCHS")


def _cu(lens) -> torch.Tensor:
    cu = [0]
    for n in lens:
        cu.append(cu[-1] + n)
    return torch.tensor(cu, dtype=torch.int32, device="cuda")


@pytest.mark.parametrize(
    "cell", mla_context_append.CELLS, ids=[c.why for c in mla_context_append.CELLS]
)
@torch.no_grad()
def test_context_append_cells(cell) -> None:
    spec = cell.spec
    gen = generator(cell.why)
    lens = list(spec["lens"])
    total = sum(lens)
    pool, table = paged_cache(lens, spec["page_size"], gen)
    qkv_a = torch.randn(total, QKV_A, generator=gen, device="cuda").to(torch.bfloat16)
    kv_c = torch.randn(total, LAT, generator=gen, device="cuda").to(torch.bfloat16)
    k = torch.randn(total, H, D, generator=gen, device="cuda").to(torch.bfloat16)
    kv_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    cu = _cu(lens)
    k_pe = qkv_a[:, QLORA + LAT :]
    got_pool, got_k = pool.clone(), k.clone()
    with validating(mla_context_append):
        mla_context_append(kv_c, k_pe, got_k, got_pool, table, kv_lens, cu, max(lens))
    mla_context_append.reference(kv_c, k_pe, k, pool, table, kv_lens, cu, max(lens))
    torch.cuda.synchronize()
    assert torch.equal(bits(got_pool), bits(pool))
    assert torch.equal(bits(got_k), bits(k))


def _fmha_inputs(lens, ramp, gen):
    total = sum(lens)
    if ramp is None:
        q = torch.empty(total, H, D, device="cuda").uniform_(-1, 1, generator=gen)
        k = torch.empty(total, H, D, device="cuda").uniform_(-1, 1, generator=gen)
    else:
        q = torch.empty(total, H, D, device="cuda").uniform_(-2, 2, generator=gen)
        q[..., NOPE:] = 0.5
        k = torch.empty(total, H, D, device="cuda").uniform_(-2, 2, generator=gen)
        pos = torch.cat(
            [torch.arange(n, device="cuda", dtype=torch.float32) / max(n - 1, 1) for n in lens]
        )
        k[..., NOPE:] = (ramp * pos).view(total, 1, 1)
    v = torch.empty(total, H, DV, device="cuda").uniform_(-1, 1, generator=gen)
    return q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)


@pytest.mark.parametrize(
    "cell", mla_context_fmha.CELLS, ids=[c.why for c in mla_context_fmha.CELLS]
)
@torch.no_grad()
def test_context_fmha_cells(cell) -> None:
    spec = cell.spec
    lens = list(spec["lens"])
    q, k, v = _fmha_inputs(lens, spec["contrast"], generator(cell.why))
    out = torch.empty_like(v)
    cu = _cu(lens)
    with validating(mla_context_fmha):
        mla_context_fmha(q, k, v, out, cu, max(lens), SCALE)
    want = mla_context_fmha.reference(q, k, v, out, cu, max(lens), SCALE)
    assert bool(torch.isfinite(out).all())
    # The kernel rounds P to bf16 (2^-8 relative) before P.V and rounds O once more: two bf16 ulps of relative L2.
    rel = float((out.float() - want.float()).norm() / want.float().norm())
    assert rel <= 2 * 2.0**-8, f"relative L2 error {rel:.2e}"


def test_context_fmha_rejects_q_stage_tuning() -> None:
    with pytest.raises(ValueError, match="q_stage must be 2"):
        BlackwellFusedMultiHeadAttentionForward(
            cutlass.Float32, cutlass.Float32, (128, 128), (192, 128), False,
            fmha_helpers.MaskEnum.WINDOW_MASK_INFERENCE, False, True, use_tma_store=False, tuning={"q_stage": 1},
        )  # fmt: skip

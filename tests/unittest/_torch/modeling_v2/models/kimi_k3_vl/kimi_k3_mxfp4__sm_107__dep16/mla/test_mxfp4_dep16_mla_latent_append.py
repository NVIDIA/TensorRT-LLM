# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MLA decode latent append (``ops/mla/mla_latent_append``) over its cells, both builds with ready inputs: the
whole pool (so stray writes show) and fused_q bit for bit against the op's reference on identical copies."""

import pytest
import torch
from _mla_dep16_inputs import (
    LAT,
    NOPE,
    QKV_A,
    QLORA,
    ROW,
    D,
    H,
    bits,
    driven_here,
    generator,
    no_sentinel,
    paged_cache,
)

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.mla.mla_latent_append import (  # noqa: E501
    mla_latent_append,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402

pytestmark = pytest.mark.skipif(
    not driven_here(mla_latent_append), reason="mla_latent_append.ARCHS"
)


@pytest.mark.parametrize(
    "cell", mla_latent_append.CELLS, ids=[c.why for c in mla_latent_append.CELLS]
)
@torch.no_grad()
def test_certified_cells(cell) -> None:
    spec = cell.spec
    gen = generator(cell.why)
    lens, seq_len_q = list(spec["kv_lens"]), spec["seq_len_q"]
    batch = len(lens)
    tokens = batch * seq_len_q
    pool, table = paged_cache(lens, spec["page_size"], gen)
    kv_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    q = no_sentinel(torch.randn(tokens, H * D, generator=gen, device="cuda").to(torch.bfloat16))
    q_pe = q.view(tokens, H, D)[..., NOPE:]
    qkv_a = no_sentinel(torch.randn(tokens, QKV_A, generator=gen, device="cuda").to(torch.bfloat16))
    k_pe = qkv_a[:, QLORA + LAT :]
    kv_c = no_sentinel(torch.randn(tokens, LAT, generator=gen, device="cuda").to(torch.bfloat16))
    fused_q = torch.randn(tokens, H, ROW, generator=gen, device="cuda").to(torch.bfloat16)

    got_pool, got_q = pool.clone(), fused_q.clone()
    with validating(mla_latent_append):
        mla_latent_append(q_pe, kv_c, k_pe, got_q, got_pool, table, kv_lens, spec["fgs"])
    mla_latent_append.reference(q_pe, kv_c, k_pe, fused_q, pool, table, kv_lens, spec["fgs"])
    torch.cuda.synchronize()
    assert torch.equal(bits(got_pool), bits(pool))
    assert torch.equal(bits(got_q), bits(fused_q))
